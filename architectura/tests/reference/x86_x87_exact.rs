//! Concrete execution of the default exact x87 routes
//! (`archsem-x86/semantics/x87_exact.asem`) through the reference interpreter.
//!
//! Every expected value below was observed on an Intel host (64-bit mode,
//! FXRSTOR seed / FXSAVE readback): masked and unmasked IE/OE/UE/PE responses,
//! stack overflow, precision control (including the reserved PC encoding),
//! pending #MF delivery, FXAM of an empty register, FPREM partial reduction,
//! and the FOP/FDP recording policies. The implementation-defined choices are
//! bound to that host's behaviour by [`HostPolicy`].

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::x87_policy::{
    FCOMI_C1_PRESERVED_KEY, FCS_FDS_DEPRECATED_KEY, FDP_EXCEPTION_ONLY_KEY, FOP_COMPATIBILITY_KEY,
    LEGACY_CONTROL_POINTER_KEY, RESERVED_PRECISION_KEY,
};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature,
    Decoder, EnabledFeatures, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    RegisterDesc, RegisterWritePolicy, ResourceLimits,
};

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;
const SEED_FOP: u64 = 0x7ff;
const SEED_FIP: u64 = 0x1111;
const SEED_FDP: u64 = 0x2222;

/// A concrete environment whose implementation-defined x87 choices are the
/// observed host's: FOP compatibility off, FDP only on exceptions, FCS/FDS
/// deprecated, reserved PC = extended, FCOMI keeps C1, ignored legacy
/// controls record nothing.
struct HostPolicy(ConcreteEnvironment);

impl RegisterEnvironment for HostPolicy {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.0.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.0.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for HostPolicy {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.0.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for HostPolicy {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let bits = spec.request.bits;
        let fixed = match spec.request.correlation.map(|key| key.0) {
            Some(FOP_COMPATIBILITY_KEY) => Some(0),
            Some(FDP_EXCEPTION_ONLY_KEY) => Some(1),
            Some(FCS_FDS_DEPRECATED_KEY) => Some(1),
            Some(RESERVED_PRECISION_KEY) => Some(3),
            Some(FCOMI_C1_PRESERVED_KEY) => Some(1),
            Some(LEGACY_CONTROL_POINTER_KEY) => Some(0),
            _ => None,
        };
        match fixed {
            Some(value) => Ok(BitVector::from_u64(value, bits).unwrap()),
            None => self.0.choose(spec, context),
        }
    }
}

impl OpaqueEnvironment for HostPolicy {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.0.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for HostPolicy {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.evaluate_fp(request)
    }
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| DecodeFeature(id as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn physical(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, regmap::ARCH, bits)
}

fn bv(value: u128, bits: u16) -> BitVector {
    BitVector::from_u128(value, bits).unwrap()
}

/// Observable outcome of one instruction.
#[derive(Debug)]
struct Out {
    trapped: bool,
    fsw: u16,
    top: u16,
    ftw: u16,
    fop: u64,
    fip: u64,
    fdp: u64,
    st: [u128; 8],
    memory: Vec<u8>,
}

impl Out {
    /// FSW with TOP folded in, as FXSAVE reports it.
    fn status(&self) -> u16 {
        (self.fsw & !0x3800) | (self.top << 11)
    }
    /// ST(i) under the final TOP.
    fn st(&self, i: usize) -> u128 {
        self.st[(usize::from(self.top) + i) & 7]
    }
}

/// Execute `code` with ST(0..n) = `stack` (TOP = 8 - n), the given control and
/// status words, and 16 bytes of `memory` at RSI = DATA.
fn run(code: &[u8], fcw: u16, fsw: u16, memory: &[u8], stack: &[u128]) -> Out {
    let instruction = IcedX86Decoder
        .decode(code, CODE, &decode_context())
        .expect("decodes")
        .instruction;
    let entry = lookup(X86_SEMANTICS, sem_index(instruction.instruction()).unwrap()).unwrap();
    let top = (8 - stack.len()) & 7;
    let mut env = ConcreteEnvironment::new();
    let mut bytes = [0u8; 16];
    bytes[..memory.len()].copy_from_slice(memory);
    env.initialize_memory_bytes(AddrSpace::Data, &bv(u128::from(DATA), 64), &bytes)
        .unwrap();
    let mut tags = 0xffffu16;
    for p in 0..8 {
        let logical = (p + 8 - top) & 7;
        let value = stack.get(logical).copied().unwrap_or(0);
        env.set_register(physical(regmap::ST_BASE + p as u32, 80), bv(value, 80))
            .unwrap();
        if logical < stack.len() {
            let exponent = (value >> 64) & 0x7fff;
            let significand = value as u64;
            let tag = if exponent == 0 && significand == 0 {
                1
            } else if exponent == 0 || exponent == 0x7fff || significand >> 63 == 0 {
                2
            } else {
                0
            };
            tags = (tags & !(3 << (2 * p))) | (tag << (2 * p));
        }
    }
    let set = |env: &mut ConcreteEnvironment, register: RegisterDesc, value: u128| {
        env.set_register(register, bv(value, register.bits))
            .unwrap();
    };
    set(&mut env, physical(regmap::FPCW, 16), u128::from(fcw));
    set(
        &mut env,
        physical(regmap::FPSW, 16),
        u128::from((fsw & !0x3800) | ((top as u16) << 11)),
    );
    set(&mut env, physical(regmap::X87_TOP, 3), top as u128);
    set(&mut env, physical(regmap::FPTW, 16), u128::from(tags));
    set(
        &mut env,
        regmap::system(regmap::FPU_OP, 16),
        u128::from(SEED_FOP),
    );
    set(
        &mut env,
        regmap::system(regmap::FPU_IP, 64),
        u128::from(SEED_FIP),
    );
    set(
        &mut env,
        regmap::system(regmap::FPU_DP, 64),
        u128::from(SEED_FDP),
    );
    set(&mut env, regmap::system(regmap::FPU_CS, 16), 0);
    set(&mut env, regmap::system(regmap::FPU_DS, 16), 0);
    set(&mut env, regmap::system(regmap::FPU_POINTER_BITS, 8), 64);
    set(
        &mut env,
        regmap::system(regmap::FPU_POINTER_KNOWN_BITS, 8),
        64,
    );
    for n in 0..6 {
        set(&mut env, regmap::system(regmap::SEG_BASE + n, 16), 0x2b);
    }
    set(&mut env, regmap::gpr(regmap::RSI, 64), u128::from(DATA));
    // The x87 unit is available (CR0.EM/TS clear) and reports native #MF
    // (CR0.NE set).
    set(&mut env, regmap::system(regmap::CR_BASE, 64), 0x8005_0033);
    let mut env = HostPolicy(env);

    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut context, &instruction, entry)
    };
    let execution = emitter.finish_vm(control);
    let trapped = match &execution.completion {
        Ok(ReferenceCompletion::Control(_)) => false,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
            assert_eq!(exit.kind.name, "#MF", "{code:02x?}");
            true
        }
        other => panic!("{code:02x?}: {other:?}"),
    };
    let env = &env.0;
    let read = |register: RegisterDesc| {
        let value = env.register(register).expect("register present");
        let limbs = value.limbs();
        u128::from(limbs[0]) | (u128::from(limbs.get(1).copied().unwrap_or(0)) << 64)
    };
    let memory = (0..16)
        .map(|i| {
            env.memory_byte(AddrSpace::Data, &bv(u128::from(DATA + i), 64))
                .unwrap()
        })
        .collect();
    Out {
        trapped,
        fsw: read(physical(regmap::FPSW, 16)) as u16,
        top: read(physical(regmap::X87_TOP, 3)) as u16,
        ftw: read(physical(regmap::FPTW, 16)) as u16,
        fop: read(regmap::system(regmap::FPU_OP, 16)) as u64,
        fip: read(regmap::system(regmap::FPU_IP, 64)) as u64,
        fdp: read(regmap::system(regmap::FPU_DP, 64)) as u64,
        st: core::array::from_fn(|p| read(physical(regmap::ST_BASE + p as u32, 80))),
        memory,
    }
}

const ONE: u128 = 0x3fff_8000_0000_0000_0000;
const THREE: u128 = 0x4000_c000_0000_0000_0000;
const INDEFINITE: u128 = 0xffff_c000_0000_0000_0000;
/// The C0/C2/C3 bits the SDM leaves undefined for arithmetic.
const CC: u16 = 0x4500;

#[test]
fn masked_arithmetic_rounds_and_records_only_fip() {
    // fadd dword [rsi]: 1.0 + 1.0000001f is exact at 64 bits.
    let out = run(
        &[0xd8, 0x06],
        0x037f,
        0,
        &0x3f80_0001u32.to_le_bytes(),
        &[ONE],
    );
    assert_eq!(out.st(0), 0x4000_8000_0080_0000_0000);
    assert_eq!(out.status() & !CC, 0x3800);
    assert_eq!((out.fip, out.fop, out.fdp), (CODE, SEED_FOP, SEED_FDP));
    // Precision control single: the sum rounds to 2.0 with PE, C1 = 0.
    let out = run(
        &[0xd8, 0x06],
        0x007f,
        0,
        &0x3f80_0001u32.to_le_bytes(),
        &[ONE],
    );
    assert_eq!(out.st(0), 0x4000_8000_0000_0000_0000);
    assert_eq!(out.status() & !CC, 0x3820);
}

#[test]
fn precision_control_including_the_reserved_encoding() {
    // fdivrp st(1), st(0): ST(1) = 1 / 3.
    for (fcw, expected, fsw) in [
        (0x007f, 0x3ffd_aaaa_ab00_0000_0000, 0x3a20),
        (0x017f, 0x3ffd_aaaa_aaaa_aaaa_aaab, 0x3a20),
        (0x027f, 0x3ffd_aaaa_aaaa_aaaa_a800, 0x3820),
        (0x037f, 0x3ffd_aaaa_aaaa_aaaa_aaab, 0x3a20),
    ] {
        let out = run(&[0xde, 0xf1], fcw, 0, &[], &[ONE, THREE]);
        assert_eq!(out.st(0), expected, "fcw {fcw:#x}");
        assert_eq!(out.status() & !CC, fsw, "fcw {fcw:#x}");
    }
}

#[test]
fn invalid_operand_masked_and_unmasked() {
    let snan = 0x7fa0_0000u32.to_le_bytes();
    let out = run(&[0xd8, 0x06], 0x037f, 0, &snan, &[ONE]);
    assert_eq!(out.st(0), 0x7fff_e000_0000_0000_0000);
    assert_eq!(out.status() & !CC, 0x3801);
    // Unmasked: destination unchanged, ES/B set, FOP and FDP recorded.
    let out = run(&[0xd8, 0x06], 0x037e, 0, &snan, &[ONE]);
    assert_eq!(out.st(0), ONE);
    assert_eq!(out.status() & !CC, 0xb881);
    assert_eq!((out.fop, out.fdp), (0x006, DATA));
    // faddp st(1), st(0) with an SNaN: no pop, FOP recorded, FDP untouched.
    let out = run(
        &[0xde, 0xc1],
        0x037e,
        0,
        &[],
        &[ONE, 0x7fff_a000_0000_0000_0000],
    );
    assert_eq!(out.top, 6);
    assert_eq!(out.status() & !CC, 0xb081);
    assert_eq!((out.fop, out.fdp), (0x6c1, SEED_FDP));
}

#[test]
fn stack_overflow_masked_and_unmasked() {
    let full = [ONE; 8];
    let out = run(&[0xd9, 0xc0], 0x037f, 0, &[], &full);
    assert_eq!(out.status() & !CC, 0x3a41);
    assert_eq!(out.st(0), INDEFINITE);
    // Every register stays non-empty; R7 now holds the indefinite (special).
    assert_eq!(out.ftw, 2 << 14);
    let out = run(&[0xd9, 0xc0], 0x037e, 0, &[], &full);
    assert_eq!(out.status() & !CC, 0x82c1);
    assert_eq!(out.top, 0);
    assert_eq!(out.fop, 0x1c0);
}

#[test]
fn overflow_and_underflow_responses() {
    let big = 0x7e7f_8000_0000_0000_0000;
    let tiny = 0x017f_8000_0000_0000_0000;
    // fmul st(0), st(0)
    let out = run(&[0xd8, 0xc8], 0x037f, 0, &[], &[big]);
    assert_eq!(out.st(0), 0x7fff_8000_0000_0000_0000);
    assert_eq!(out.status() & !CC, 0x3a28);
    let out = run(&[0xd8, 0xc8], 0x0377, 0, &[], &[big]);
    assert_eq!(out.st(0), 0x5cff_8000_0000_0000_0000);
    assert_eq!(out.status() & !CC, 0xb888);
    let out = run(&[0xd8, 0xc8], 0x0377, 0, &[], &[0x7e7f_8000_0000_0000_0001]);
    assert_eq!(out.st(0), 0x5cff_8000_0000_0000_0002);
    assert_eq!(out.status() & !CC, 0xb8a8);
    let out = run(&[0xd8, 0xc8], 0x037f, 0, &[], &[tiny]);
    assert_eq!(out.st(0), 0);
    assert_eq!(out.status() & !CC, 0x3830);
    let out = run(&[0xd8, 0xc8], 0x036f, 0, &[], &[tiny]);
    assert_eq!(out.st(0), 0x22ff_8000_0000_0000_0000);
    assert_eq!(out.status() & !CC, 0xb890);
}

#[test]
fn memory_store_overflow_suppresses_store_and_pop() {
    let x = 0x40c7_8000_0000_0000_0000; // 2^200
                                        // fst dword [rsi], masked: infinity.
    let out = run(&[0xd9, 0x16], 0x037f, 0, &[], &[x]);
    assert_eq!(&out.memory[..4], &0x7f80_0000u32.to_le_bytes());
    assert_eq!(out.status() & !CC, 0x3a28);
    // fstp dword [rsi], unmasked OE: nothing stored, no pop, no PE.
    let out = run(&[0xd9, 0x1e], 0x0377, 0, &[], &[0x40c7_8000_0000_0000_0001]);
    assert_eq!(&out.memory[..4], &[0, 0, 0, 0]);
    assert_eq!(out.top, 7);
    assert_eq!(out.status() & !CC, 0xb888);
    // fstp dword [rsi] of a tiny inexact value, masked: denormal, popped.
    let out = run(&[0xd9, 0x1e], 0x037f, 0, &[], &[0x3f73_8000_0000_0000_0001]);
    assert_eq!(&out.memory[..4], &0x0000_0200u32.to_le_bytes());
    assert_eq!(out.top, 0);
    // fistp word [rsi] of 1.5 with PE unmasked: stores 2, pops, C1 set.
    let out = run(&[0xdf, 0x1e], 0x035f, 0, &[], &[0x3fff_c000_0000_0000_0000]);
    assert_eq!(&out.memory[..2], &[2, 0]);
    assert_eq!(out.status() & !CC, 0x82a0);
}

#[test]
fn pending_unmasked_exception_delivers_mf_before_waiting_instructions() {
    // FNOP with IE set and unmasked: FSW.ES summarizes it.
    let out = run(&[0xd9, 0xd0], 0x037e, 0x0081, &[], &[ONE]);
    assert!(out.trapped);
    // Waiting instructions test the saved ES flag (SDM Vol. 1 §8.7.1), not
    // the unmasked exception flags; FLDCW and the state loads maintain it.
    let out = run(&[0xd9, 0xd0], 0x037e, 0x0001, &[], &[ONE]);
    assert!(!out.trapped);
    // Masked flags do not trap.
    let out = run(&[0xd9, 0xd0], 0x037f, 0x0001, &[], &[ONE]);
    assert!(!out.trapped);
    assert_eq!(out.fip, CODE);
    // FNSTCW does not wait.
    let out = run(&[0xd9, 0x3e], 0x037e, 0x00c1, &[], &[ONE]);
    assert!(!out.trapped);
    assert_eq!(&out.memory[..2], &0x037eu16.to_le_bytes());
}

#[test]
fn examine_and_partial_remainder() {
    let out = run(&[0xd9, 0xe5], 0x037f, 0, &[], &[]);
    assert_eq!(out.status(), 0x4100);
    // fprem with D = 100: N = 32 + (100 mod 32) = 36, C2 set.
    let out = run(
        &[0xd9, 0xf8],
        0x037f,
        0,
        &[],
        &[0x4063_c000_0000_0000_0000, 0x3fff_8000_0000_0000_0001],
    );
    assert_eq!(out.st(0), 0x403e_ffff_ffd0_0000_0002);
    assert_eq!(out.status(), 0x3400);
    // 7 mod 2 = 1, quotient 3: C1 = Q0, C3 = Q1.
    let out = run(
        &[0xd9, 0xf8],
        0x037f,
        0,
        &[],
        &[0x4001_e000_0000_0000_0000, 0x4000_8000_0000_0000_0000],
    );
    assert_eq!(out.st(0), ONE);
    assert_eq!(out.status(), 0x7200);
}

#[test]
fn ignored_controls_and_ffreep() {
    // FNENI: no state change on this implementation (policy 8906 = 0).
    let out = run(&[0xdb, 0xe0], 0x037f, 0, &[], &[ONE]);
    assert_eq!(out.fip, SEED_FIP);
    // FFREEP st(1): frees ST(1) and pops.
    let out = run(&[0xdf, 0xc1], 0x037f, 0, &[], &[ONE, THREE]);
    assert_eq!(out.top, 7);
    assert_eq!(out.ftw, 0xffff);
    assert_eq!(out.fip, CODE);
}

#[test]
fn square_root_is_correctly_rounded_at_every_precision() {
    // fsqrt; host-observed results (sqrt 2, sqrt 3 at PC=single, and a
    // denormal operand raising DE).
    for (fcw, input, expected, fsw) in [
        (
            0x037f,
            0x4000_8000_0000_0000_0000,
            0x3fff_b504_f333_f9de_6484,
            0x3820,
        ),
        (
            0x007f,
            0x4000_c000_0000_0000_0000,
            0x3fff_ddb3_d700_0000_0000,
            0x3820,
        ),
        (
            0x037f,
            0x0000_0000_0000_0000_0003,
            0x1fe1_9cc4_70a0_4909_73e8,
            0x3822,
        ),
    ] {
        let out = run(&[0xd9, 0xfa], fcw, 0, &[], &[input]);
        assert_eq!(out.st(0), expected, "fcw {fcw:#x} input {input:#x}");
        assert_eq!(out.status() & !CC, fsw, "fcw {fcw:#x} input {input:#x}");
    }
}
