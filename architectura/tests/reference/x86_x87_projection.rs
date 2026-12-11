//! Differential execution of the x87 native-projection programs
//! (`architectura::x86::x87_projection`, `archsem-x86/semantics/x87_projection.asem`)
//! against the default exact routes (`x87_exact.asem`, `x87_state_image.asem`) through the
//! reference interpreter, on randomized machine states in 64-bit and 32-bit
//! protected mode.
//!
//! A projection program leaves part of the instruction to its consumer, so the
//! program side runs in [`Projection`], an environment that supplies exactly
//! what the consumer contract supplies:
//!
//! * TOP is the FSW TOP field; `X87_TOP` reads and writes it at any width.
//! * `x86.x87.stack.read`/`write` address the physical register `idx & 7`; the
//!   `x86.x87.tag.*` intrinsics, `x86.x87.tags.refresh` and
//!   `x86.x87.fnsave.env` compute the consumer's documented results (the last
//!   one under the same Intel Core image policy the exact side binds).
//! * An FP micro-op rounded by FPCW evaluates as the x87 operation under the
//!   current FPCW (RC and PC). Its value and status come from the exact route
//!   itself, run on that one operation (`fadd`/`fsub`/`fmul`/`fdiv st0, st1`,
//!   `fistp`, `frndint`); the consumer's round-to-integral raises no DE, so
//!   `frndint`'s DE is dropped. An integer of at most 64 bits converts
//!   exactly.
//! * After the program, the statuses are ORed into FSW with ES and B for
//!   unmasked exceptions, and C1 follows the consumer's rule: a row with a
//!   rounding op leaves C1 to a choice (not compared), any other stack row
//!   clears it, a state row keeps what the program wrote.
//!
//! The comparison covers the eight physical registers, FTW, FSW (C0/C2/C3
//! where the SDM defines them, C1 per the rule above), FCW, EFLAGS and the
//! memory operand. Stack faults are not part of the projection, so the
//! generated states keep every operand register non-empty and every push
//! target empty; every exception is masked. Pointer registers (FIP, FDP, FOP,
//! FCS, FDS) are not part of the projection either and are not compared.
//!
//! `X87_PROJECTION_CASES` sets the number of random states per form and mode.

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::x87_policy::{
    ENVIRONMENT_RESERVED_FILL_KEY, FCOMI_C1_PRESERVED_KEY, FCS_FDS_DEPRECATED_KEY,
    FDP_EXCEPTION_ONLY_KEY, FOP_COMPATIBILITY_KEY, LEGACY_CONTROL_POINTER_KEY,
    RESERVED_PRECISION_KEY,
};
use architectura::x86::{profile_of, regmap, LONG64, PROT32, REAL16, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    infer_program_effects_for_insn, lookup, run_program_with_limits, AddrSpace, BinaryMode,
    ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FpOp,
    FpUnOp, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState, RegisterDesc,
    RegisterRole, RegisterWritePolicy, ResourceLimits, RoundMode,
};
use iced_x86::Code;

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;
const MEMORY: usize = 112;
const SEED_FOP: u64 = 0x5d9;
const SEED_FIP: u64 = 0x1234_5678;
const SEED_FDP: u64 = 0x9abc_def0;

fn bv(value: u128, bits: u16) -> BitVector {
    BitVector::from_u128(value, bits).unwrap()
}

fn value_of(v: &BitVector) -> u128 {
    let limbs = v.limbs();
    u128::from(limbs[0]) | (u128::from(limbs.get(1).copied().unwrap_or(0)) << 64)
}

fn physical(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, regmap::ARCH, bits)
}

// ───────────────────────────── machine state ─────────────────────────────

/// The observable x87 state of one execution.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Machine {
    /// Physical R0..R7.
    st: [u128; 8],
    fcw: u16,
    /// FSW with TOP in bits 13:11.
    fsw: u16,
    ftw: u16,
    /// CF, PF, AF, ZF, SF, OF.
    flags: [bool; 6],
    memory: [u8; MEMORY],
}

const FLAG_CIDS: [u32; 6] = [
    regmap::CF,
    regmap::PF,
    regmap::AF,
    regmap::ZF,
    regmap::SF,
    regmap::OF,
];

impl Machine {
    fn top(&self) -> u8 {
        ((self.fsw >> 11) & 7) as u8
    }
    fn st(&self, i: u8) -> u128 {
        self.st[usize::from((self.top() + i) & 7)]
    }
}

/// The tag of an 80-bit value: zero 01, special 10 (exponent 0 or 7FFFh, or
/// the integer bit clear), valid 00.
fn class(v: u128) -> u16 {
    let exponent = (v >> 64) & 0x7fff;
    let significand = v as u64;
    if exponent == 0 && significand == 0 {
        1
    } else if exponent == 0 || exponent == 0x7fff || significand >> 63 == 0 {
        2
    } else {
        0
    }
}

fn tag_at(tags: u16, p: u8) -> u16 {
    (tags >> (2 * (p & 7))) & 3
}

fn set_tag(tags: u16, p: u8, tag: u16) -> u16 {
    let shift = 2 * (p & 7);
    (tags & !(3 << shift)) | (tag << shift)
}

// ───────────────────────────── exact route ─────────────────────────────

fn decode_context(mode: architectura_core::CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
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

/// The Intel Core implementation choices (`x87_policy::INTEL_CORE_POLICY`):
/// FOP compatibility off, FDP only on exceptions, FCS/FDS deprecated, reserved
/// PC as extended, FCOMI keeps C1, legacy controls record nothing, and the
/// reserved image halves written as FFFFh. Every other choice is the concrete
/// environment's (zero).
fn policy_choice(spec: &ChoiceSpec) -> Option<u64> {
    match spec.request.correlation.map(|key| key.0) {
        Some(FOP_COMPATIBILITY_KEY) => Some(0),
        Some(FDP_EXCEPTION_ONLY_KEY) => Some(1),
        Some(FCS_FDS_DEPRECATED_KEY) => Some(1),
        Some(RESERVED_PRECISION_KEY) => Some(3),
        Some(FCOMI_C1_PRESERVED_KEY) => Some(1),
        Some(LEGACY_CONTROL_POINTER_KEY) => Some(0),
        Some(ENVIRONMENT_RESERVED_FILL_KEY) => Some(0x1_ffff),
        _ => None,
    }
}

struct Exact(ConcreteEnvironment);

impl RegisterEnvironment for Exact {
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

impl MemoryEnvironment for Exact {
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
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.0.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for Exact {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        match policy_choice(&spec) {
            Some(value) => Ok(BitVector::from_u64(value, spec.request.bits).unwrap()),
            None => self.0.choose(spec, context),
        }
    }
}

impl OpaqueEnvironment for Exact {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.0.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for Exact {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.evaluate_fp(request)
    }
}

/// A concrete environment holding the machine-independent seed: GPRs,
/// segments, the FPU pointer registers and memory.
fn seeded(machine: &Machine) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new();
    env.initialize_memory_bytes(AddrSpace::Data, &bv(u128::from(DATA), 64), &machine.memory)
        .unwrap();
    env.initialize_memory_bytes(AddrSpace::Data, &bv(u128::from(DATA), 32), &machine.memory)
        .unwrap();
    let mut set = |register: RegisterDesc, value: u128| {
        env.set_register(register, bv(value, register.bits))
            .unwrap();
    };
    set(regmap::gpr(regmap::RSI, 64), u128::from(DATA));
    set(regmap::gpr(regmap::RSI, 32), u128::from(DATA));
    for n in 0..6 {
        set(regmap::system(regmap::SEG_BASE + n, 16), 0x2b);
        set(regmap::system(regmap::SEG_BASE + n, 32), 0);
        set(regmap::system(regmap::SEG_BASE + n, 64), 0);
    }
    set(regmap::system(regmap::FPU_OP, 16), u128::from(SEED_FOP));
    set(regmap::system(regmap::FPU_IP, 64), u128::from(SEED_FIP));
    set(regmap::system(regmap::FPU_DP, 64), u128::from(SEED_FDP));
    set(regmap::system(regmap::FPU_CS, 16), 0x23);
    set(regmap::system(regmap::FPU_DS, 16), 0x2b);
    set(regmap::system(regmap::FPU_POINTER_BITS, 8), 64);
    set(regmap::system(regmap::FPU_POINTER_KNOWN_BITS, 8), 64);
    // The x87 unit is available (CR0.EM/TS clear) and reports native #MF
    // (CR0.NE set).
    set(regmap::system(regmap::CR_BASE, 64), 0x8005_0033);
    for (flag, cid) in machine.flags.iter().zip(FLAG_CIDS) {
        set(regmap::flag(cid), u128::from(*flag));
    }
    env
}

fn memory_after(env: &ConcreteEnvironment, bits: u16) -> [u8; MEMORY] {
    core::array::from_fn(|i| {
        env.memory_byte(AddrSpace::Data, &bv(u128::from(DATA) + i as u128, bits))
            .unwrap()
    })
}

fn flags_after(env: &ConcreteEnvironment) -> [bool; 6] {
    FLAG_CIDS.map(|cid| env.register(regmap::flag(cid)).unwrap().low_u64() != 0)
}

fn decode(mode: architectura_core::CpuMode, bytes: &[u8]) -> architectura::x86::decode::IcedInsn {
    IcedX86Decoder
        .decode(bytes, CODE, &decode_context(mode))
        .unwrap_or_else(|e| panic!("{bytes:02x?}: {e}"))
        .instruction
}

fn address_bits(mode: architectura_core::CpuMode) -> u16 {
    if mode == LONG64 {
        64
    } else {
        32
    }
}

/// Run `bytes` through the exact route.
fn exact(mode: architectura_core::CpuMode, bytes: &[u8], machine: &Machine) -> Machine {
    let instruction = decode(mode, bytes);
    let entry = lookup(X86_SEMANTICS, sem_index(instruction.instruction()).unwrap()).unwrap();
    let mut inner = seeded(machine);
    for (p, &value) in machine.st.iter().enumerate() {
        inner
            .set_register(physical(regmap::ST_BASE + p as u32, 80), bv(value, 80))
            .unwrap();
    }
    for (cid, value, bits) in [
        (regmap::FPCW, u128::from(machine.fcw), 16),
        (regmap::FPSW, u128::from(machine.fsw), 16),
        (regmap::FPTW, u128::from(machine.ftw), 16),
        (regmap::X87_TOP, u128::from(machine.top()), 3),
    ] {
        inner
            .set_register(physical(cid, bits), bv(value, bits))
            .unwrap();
    }
    let mut env = Exact(inner);
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode,
            profile: profile_of(mode).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut ctx, &instruction, entry)
    };
    let execution = emitter.finish_vm(control);
    match &execution.completion {
        Ok(ReferenceCompletion::Control(_)) => {}
        other => panic!("exact {bytes:02x?}: {other:?}"),
    }
    let env = &env.0;
    let read = |cid: u32, bits: u16| value_of(env.register(physical(cid, bits)).unwrap());
    let top = read(regmap::X87_TOP, 3) as u16;
    Machine {
        st: core::array::from_fn(|p| read(regmap::ST_BASE + p as u32, 80)),
        fcw: read(regmap::FPCW, 16) as u16,
        fsw: (read(regmap::FPSW, 16) as u16 & !0x3800) | (top << 11),
        ftw: read(regmap::FPTW, 16) as u16,
        flags: flags_after(env),
        memory: memory_after(env, address_bits(mode)),
    }
}

/// A machine whose stack holds `values` from ST(0) up, everything else empty
/// and zero, under `fcw`.
fn small_stack(values: &[u128], fcw: u16) -> Machine {
    let top = 6u8;
    let mut st = [0u128; 8];
    let mut ftw = 0xffff;
    for (i, &v) in values.iter().enumerate() {
        let p = (top + i as u8) & 7;
        st[usize::from(p)] = v;
        ftw = set_tag(ftw, p, class(v));
    }
    Machine {
        st,
        fcw,
        fsw: u16::from(top) << 11,
        ftw,
        flags: [false; 6],
        memory: [0; MEMORY],
    }
}

// ───────────────────────────── the x87 oracle ─────────────────────────────

/// One FPCW-rounded micro-op as the exact route computes it: the value and the
/// FSW exception bits.
fn x87_op(request: &FloatingPointRequest, fcw: u16) -> (BitVector, u8) {
    let fcw = fcw | 0x3f;
    match request {
        FloatingPointRequest::Binary {
            op,
            left,
            right,
            bits: 80,
            round: RoundMode::Dynamic,
        } => {
            let modrm = match op {
                FpOp::Add => 0xc1,
                FpOp::Sub => 0xe1,
                FpOp::Mul => 0xc9,
                FpOp::Div => 0xf1,
                other => panic!("no x87 oracle for {other:?}"),
            };
            let out = exact(
                LONG64,
                &[0xd8, modrm],
                &small_stack(&[value_of(left), value_of(right)], fcw),
            );
            (bv(out.st(0), 80), (out.fsw & 0x3f) as u8)
        }
        FloatingPointRequest::Unary {
            op: FpUnOp::Round(RoundMode::Dynamic),
            value,
            bits: 80,
            round: RoundMode::Dynamic,
        } => {
            let out = exact(LONG64, &[0xd9, 0xfc], &small_stack(&[value_of(value)], fcw));
            // The consumer's round-to-integral reports no DE.
            (bv(out.st(0), 80), (out.fsw & 0x3d) as u8)
        }
        FloatingPointRequest::ToInteger {
            value,
            to_bits,
            signed: true,
            round: RoundMode::Dynamic,
        } => {
            let bytes: &[u8] = match to_bits {
                16 => &[0xdf, 0x1e],
                32 => &[0xdb, 0x1e],
                64 => &[0xdf, 0x3e],
                other => panic!("no fistp at {other} bits"),
            };
            let out = exact(LONG64, bytes, &small_stack(&[value_of(value)], fcw));
            let bytes = usize::from(*to_bits / 8);
            let mut raw = [0u8; 16];
            raw[..bytes].copy_from_slice(&out.memory[..bytes]);
            (
                bv(u128::from_le_bytes(raw), *to_bits),
                (out.fsw & 0x3f) as u8,
            )
        }
        FloatingPointRequest::FromInteger {
            value,
            to_bits: 80,
            signed: true,
            round: RoundMode::Dynamic,
        } if value.bits() <= 64 => {
            let bits = value.bits();
            let raw = value_of(value) as u64;
            let wide = ((raw << (64 - bits)) as i64) >> (64 - bits);
            let magnitude = wide.unsigned_abs();
            let sign = u128::from(wide < 0) << 79;
            let encoded = if magnitude == 0 {
                sign
            } else {
                let lz = magnitude.leading_zeros();
                let exponent = u128::from(16383 + 63 - lz);
                sign | (exponent << 64) | u128::from(magnitude << lz)
            };
            (bv(encoded, 80), 0)
        }
        other => panic!("no x87 oracle for {other:?}"),
    }
}

// ───────────────────────────── the projection side ─────────────────────────────

/// The consumer contract around a projection program (module docs).
struct Projection {
    inner: ConcreteEnvironment,
    st: [u128; 8],
    fcw: u16,
    fsw: u16,
    ftw: u16,
    /// Exception bits of the FPCW-rounded ops.
    status: u8,
    /// A rounding op ran (C1 is then the consumer's choice).
    rounds: bool,
}

fn bits_of(value: u16, offset: u16, bits: u16) -> u128 {
    (u128::from(value) >> offset) & ((1u128 << bits) - 1)
}

impl RegisterEnvironment for Projection {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        let id = register.id;
        if id.role == RegisterRole::Physical && id.arch == regmap::ARCH {
            let offset = id.offset;
            let value = match id.cid {
                regmap::X87_TOP => Some(bits_of(self.fsw, 11, 3)),
                regmap::FPCW => Some(bits_of(self.fcw, offset, register.bits)),
                regmap::FPSW => Some(bits_of(self.fsw, offset, register.bits)),
                regmap::FPTW => Some(bits_of(self.ftw, offset, register.bits)),
                c if (regmap::ST_BASE..regmap::ST_BASE + 8).contains(&c) => {
                    panic!("a projection program read a physical ST register")
                }
                _ => None,
            };
            if let Some(value) = value {
                return Ok(bv(value, register.bits));
            }
        }
        self.inner.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let id = register.id;
        if id.role == RegisterRole::Physical && id.arch == regmap::ARCH {
            let v = value_of(value);
            let place = |word: u16, offset: u16, bits: u16| {
                let mask = (((1u32 << bits) - 1) << offset) as u16;
                (word & !mask) | (((v as u32) << offset) as u16 & mask)
            };
            match id.cid {
                regmap::X87_TOP => {
                    self.fsw = place(self.fsw, 11, 3);
                    return Ok(None);
                }
                regmap::FPCW => {
                    self.fcw = place(self.fcw, id.offset, register.bits);
                    return Ok(None);
                }
                regmap::FPSW => {
                    self.fsw = place(self.fsw, id.offset, register.bits);
                    return Ok(None);
                }
                regmap::FPTW => {
                    self.ftw = place(self.ftw, id.offset, register.bits);
                    return Ok(None);
                }
                c if (regmap::ST_BASE..regmap::ST_BASE + 8).contains(&c) => {
                    panic!("a projection program wrote a physical ST register")
                }
                _ => {}
            }
        }
        self.inner.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for Projection {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for Projection {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for Projection {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let a: Vec<u128> = invocation.arguments.iter().map(value_of).collect();
        let p = |i: usize| (a[i] & 7) as u8;
        let tags = |i: usize| a[i] as u16;
        let one = |v: u16| Ok(vec![bv(u128::from(v), 16)]);
        match invocation.descriptor.identity.name.as_str() {
            "x86.x87.stack.read" => Ok(vec![bv(self.st[usize::from(p(1))], 80)]),
            "x86.x87.stack.write" => {
                self.st[usize::from(p(1))] = a[2];
                Ok(vec![])
            }
            "x86.x87.tag.classify_write" => one(set_tag(tags(0), p(1), class(a[2]))),
            "x86.x87.tag.copy" => one(set_tag(tags(0), p(1), tag_at(tags(0), p(2)))),
            "x86.x87.tag.mark_empty" => one(set_tag(tags(0), p(1), 3)),
            "x86.x87.tags.refresh" => {
                assert_eq!(a.len(), 17);
                let mut out = tags(0);
                for i in 0..8 {
                    let tag = if tag_at(tags(0), p(1 + i)) == 3 {
                        3
                    } else {
                        class(a[9 + i])
                    };
                    out = set_tag(out, p(1 + i), tag);
                }
                one(out)
            }
            "x86.x87.fnsave.env" => {
                // The 32-bit protected-mode environment under the Intel Core
                // policy: FFFFh in the reserved halves, FCS/FDS deprecated
                // (zero), FOP beside FCS.
                let high = 0xffff_0000u128;
                let dwords = [
                    high | a[0],
                    high | a[1],
                    high | a[2],
                    u128::from(SEED_FIP as u32),
                    u128::from(SEED_FOP & 0x7ff) << 16,
                    u128::from(SEED_FDP as u32),
                    high,
                ];
                Ok(dwords.iter().map(|&d| bv(d, 32)).collect())
            }
            other => panic!("unexpected opaque intrinsic {other}"),
        }
    }
}

impl Projection {
    fn evaluate(&mut self, request: &FloatingPointRequest) -> BitVector {
        let exact_integer = matches!(
            request,
            FloatingPointRequest::FromInteger { value, to_bits: 80, .. } if value.bits() <= 64
        );
        let (value, status) = x87_op(request, self.fcw);
        self.status |= status;
        self.rounds |= !exact_integer;
        value
    }
}

impl FloatingPointEnvironment for Projection {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        Ok(self.evaluate(request))
    }
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        Ok((self.evaluate(request), 0))
    }
}

/// How the consumer binds C1 after a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RowKind {
    /// A stack row: C1 is a choice after a rounding op, else cleared.
    Stack,
    /// A state row: C1 is what the program left.
    State,
}

/// Run `program` for `bytes` under the consumer contract.
fn projection(
    mode: architectura_core::CpuMode,
    bytes: &[u8],
    machine: &Machine,
    kind: RowKind,
) -> (Machine, bool) {
    let instruction = decode(mode, bytes);
    let code = instruction.instruction().code();
    let entry = lookup(X86_SEMANTICS, sem_index(instruction.instruction()).unwrap()).unwrap();
    let program = architectura::x86::x87_projection::program_for_code(code, mode)
        .unwrap_or_else(|| panic!("{code:?}: no projection program"));
    infer_program_effects_for_insn(program, &instruction, entry)
        .unwrap_or_else(|e| panic!("{code:?}: effects: {e:?}"));
    let mut env = Projection {
        inner: seeded(machine),
        st: machine.st,
        fcw: machine.fcw,
        fsw: machine.fsw,
        ftw: machine.ftw,
        status: 0,
        rounds: false,
    };
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode,
            profile: profile_of(mode).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        run_program_with_limits(
            program,
            &mut ctx,
            &instruction,
            entry,
            &ResourceLimits::STANDARD,
        )
    };
    let execution = emitter.finish_vm(control);
    match &execution.completion {
        Ok(ReferenceCompletion::Control(_)) => {}
        other => panic!("projection {code:?}: {other:?}"),
    }
    let mut fsw = env.fsw;
    let unmasked = env.status & !(env.fcw as u8) & 0x3f;
    fsw |= u16::from(env.status);
    if unmasked != 0 {
        fsw |= 0x8080;
    }
    if kind == RowKind::Stack && !env.rounds {
        fsw &= !0x0200;
    }
    let machine = Machine {
        st: env.st,
        fcw: env.fcw,
        fsw,
        ftw: env.ftw,
        flags: flags_after(&env.inner),
        memory: memory_after(&env.inner, address_bits(mode)),
    };
    (machine, env.rounds)
}

// ───────────────────────────── random states ─────────────────────────────

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn bit(&mut self) -> bool {
        self.next() & 1 != 0
    }
    /// An 80-bit value of a random class.
    fn value(&mut self) -> u128 {
        let sign = u128::from(self.bit()) << 79;
        let significand = self.next();
        let j = 1u64 << 63;
        let (exponent, significand): (u128, u64) = match self.below(16) {
            // Normals: any exponent, and a band around 1.0 where integers live.
            0..=2 => (1 + u128::from(self.below(0x7ffe)), significand | j),
            3..=5 => (16383 + u128::from(self.below(70)) - 4, significand | j),
            // Small integers and halves.
            6 => {
                let n = self.below(1 << 20) + 1;
                let lz = n.leading_zeros();
                let half = u128::from(self.bit());
                return sign | ((16383 + 63 - u128::from(lz) - half) << 64) | u128::from(n << lz);
            }
            7 => (0, significand & !j | 1),
            8 => (0, significand | j),
            9 => (0, 0),
            10 => (0x7fff, j),
            11 => (0x7fff, j | (1 << 62) | (significand >> 2)),
            12 => (0x7fff, j | ((significand >> 2) | 1)),
            13 => (1 + u128::from(self.below(0x7ffe)), significand & !j),
            14 => (0x7fff, significand & !j),
            _ => (16383 + 60 + u128::from(self.below(8)) - 4, significand | j),
        };
        sign | (exponent << 64) | u128::from(significand)
    }
    /// FPCW: every exception masked, PC 24/53/64, any RC, bit 6 and the
    /// infinity-control bit random.
    fn fcw(&mut self) -> u16 {
        let pc = [0u16, 2, 3][self.below(3) as usize];
        let rc = self.below(4) as u16;
        let x = u16::from(self.bit()) << 12;
        0x3f | 0x40 | (pc << 8) | (rc << 10) | x
    }
    /// FSW: random sticky exceptions, SF and condition codes; no ES/B (every
    /// exception is masked); TOP `top`.
    fn fsw(&mut self, top: u8) -> u16 {
        let random = self.next() as u16;
        (random & (0x007f | 0x4700)) | (u16::from(top) << 11)
    }
}

/// The generated state of one case.
fn machine(rng: &mut Rng, nonempty: &[u8], empty: &[u8]) -> Machine {
    let top = rng.below(8) as u8;
    let mut st = [0u128; 8];
    let mut ftw = 0u16;
    for p in 0..8u8 {
        let v = rng.value();
        st[usize::from(p)] = v;
        let logical = p.wrapping_sub(top) & 7;
        let empty_here = if nonempty.contains(&logical) {
            false
        } else if empty.contains(&logical) {
            true
        } else {
            rng.bit()
        };
        ftw = set_tag(ftw, p, if empty_here { 3 } else { class(v) });
    }
    let mut memory = [0u8; MEMORY];
    for byte in &mut memory {
        *byte = rng.next() as u8;
    }
    Machine {
        st,
        fcw: rng.fcw(),
        fsw: rng.fsw(top),
        ftw,
        flags: core::array::from_fn(|_| rng.bit()),
        memory,
    }
}

// ───────────────────────────── forms ─────────────────────────────

/// What a form compares beyond the registers, FTW, FCW, EFLAGS and memory.
#[derive(Clone, Copy)]
struct Form {
    code: Code,
    /// Encoding (with `[rsi]`/`[esi]` for a memory operand); a register form
    /// takes ST(i) in the low three bits of its last byte.
    bytes: &'static [u8],
    register: bool,
    kind: RowKind,
    /// C0/C2/C3 after the instruction are undefined (SDM).
    cc_undefined: bool,
    /// C1 is not compared: FFREE leaves it undefined (SDM), and for FCMOVcc the
    /// exact route keeps C1 (only a stack underflow clears it) while the
    /// consumer clears C1 on every non-rounding stack row. Neither is a
    /// program output.
    c1_skip: bool,
    /// Logical registers that must be non-empty / empty (no stack fault).
    nonempty: &'static [u8],
    empty: &'static [u8],
    /// Memory operand content generator.
    memory: MemoryShape,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemoryShape {
    Random,
    Integer(usize),
    Bcd,
    State,
}

macro_rules! form {
    ($code:ident, $bytes:expr, reg, $kind:ident, $cc:expr, $c1:expr, $ne:expr, $e:expr, $mem:expr) => {
        Form {
            code: Code::$code,
            bytes: $bytes,
            register: true,
            kind: RowKind::$kind,
            cc_undefined: $cc,
            c1_skip: $c1,
            nonempty: $ne,
            empty: $e,
            memory: $mem,
        }
    };
    ($code:ident, $bytes:expr, mem, $kind:ident, $cc:expr, $c1:expr, $ne:expr, $e:expr, $mem:expr) => {
        Form {
            code: Code::$code,
            bytes: $bytes,
            register: false,
            kind: RowKind::$kind,
            cc_undefined: $cc,
            c1_skip: $c1,
            nonempty: $ne,
            empty: $e,
            memory: $mem,
        }
    };
}

use MemoryShape::{Bcd, Integer, Random, State};

const ALL: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7];

#[rustfmt::skip]
const FORMS: &[Form] = &[
    form!(Fiadd_m16int, &[0xde, 0x06], mem, Stack, true, false, &[0], &[], Integer(2)),
    form!(Fiadd_m32int, &[0xda, 0x06], mem, Stack, true, false, &[0], &[], Integer(4)),
    form!(Fimul_m16int, &[0xde, 0x0e], mem, Stack, true, false, &[0], &[], Integer(2)),
    form!(Fimul_m32int, &[0xda, 0x0e], mem, Stack, true, false, &[0], &[], Integer(4)),
    form!(Fisub_m16int, &[0xde, 0x26], mem, Stack, true, false, &[0], &[], Integer(2)),
    form!(Fisub_m32int, &[0xda, 0x26], mem, Stack, true, false, &[0], &[], Integer(4)),
    form!(Fisubr_m16int, &[0xde, 0x2e], mem, Stack, true, false, &[0], &[], Integer(2)),
    form!(Fisubr_m32int, &[0xda, 0x2e], mem, Stack, true, false, &[0], &[], Integer(4)),
    form!(Fidiv_m16int, &[0xde, 0x36], mem, Stack, true, false, &[0], &[], Integer(2)),
    form!(Fidiv_m32int, &[0xda, 0x36], mem, Stack, true, false, &[0], &[], Integer(4)),
    form!(Fidivr_m16int, &[0xde, 0x3e], mem, Stack, true, false, &[0], &[], Integer(2)),
    form!(Fidivr_m32int, &[0xda, 0x3e], mem, Stack, true, false, &[0], &[], Integer(4)),
    form!(Fcmovb_st0_sti, &[0xda, 0xc0], reg, Stack, true, true, ALL, &[], Random),
    form!(Fcmove_st0_sti, &[0xda, 0xc8], reg, Stack, true, true, ALL, &[], Random),
    form!(Fcmovbe_st0_sti, &[0xda, 0xd0], reg, Stack, true, true, ALL, &[], Random),
    form!(Fcmovu_st0_sti, &[0xda, 0xd8], reg, Stack, true, true, ALL, &[], Random),
    form!(Fcmovnb_st0_sti, &[0xdb, 0xc0], reg, Stack, true, true, ALL, &[], Random),
    form!(Fcmovne_st0_sti, &[0xdb, 0xc8], reg, Stack, true, true, ALL, &[], Random),
    form!(Fcmovnbe_st0_sti, &[0xdb, 0xd0], reg, Stack, true, true, ALL, &[], Random),
    form!(Fcmovnu_st0_sti, &[0xdb, 0xd8], reg, Stack, true, true, ALL, &[], Random),
    form!(Fisttp_m16int, &[0xdf, 0x0e], mem, Stack, true, false, &[0], &[], Random),
    form!(Fisttp_m32int, &[0xdb, 0x0e], mem, Stack, true, false, &[0], &[], Random),
    form!(Fisttp_m64int, &[0xdd, 0x0e], mem, Stack, true, false, &[0], &[], Random),
    form!(Fxtract, &[0xd9, 0xf4], mem, Stack, true, false, &[0], &[7], Random),
    form!(Ffree_sti, &[0xdd, 0xc0], reg, Stack, true, true, &[], &[], Random),
    form!(Ffreep_sti, &[0xdf, 0xc0], reg, Stack, true, true, &[], &[], Random),
    form!(Fbld_m80bcd, &[0xdf, 0x26], mem, Stack, true, false, &[], &[7], Bcd),
    form!(Fbstp_m80bcd, &[0xdf, 0x36], mem, Stack, true, false, &[0], &[], Random),
    form!(Fnstenv_m14byte, &[0x66, 0xd9, 0x36], mem, State, false, false, &[], &[], Random),
    form!(Fnstenv_m28byte, &[0xd9, 0x36], mem, State, false, false, &[], &[], Random),
    form!(Fldenv_m14byte, &[0x66, 0xd9, 0x26], mem, State, false, false, &[], &[], Random),
    form!(Fldenv_m28byte, &[0xd9, 0x26], mem, State, false, false, &[], &[], Random),
    form!(Fnsave_m94byte, &[0x66, 0xdd, 0x36], mem, State, false, false, &[], &[], Random),
    form!(Frstor_m94byte, &[0x66, 0xdd, 0x26], mem, State, false, false, &[], &[], State),
];

/// The memory operand of one case.
fn fill_memory(rng: &mut Rng, shape: MemoryShape, memory: &mut [u8; MEMORY]) {
    match shape {
        MemoryShape::Random => {}
        MemoryShape::Integer(bytes) => {
            let value: i64 = match rng.below(4) {
                0 => 0,
                1 => [
                    i64::from(i16::MIN),
                    i64::from(i16::MAX),
                    i64::from(i32::MIN),
                    i64::from(i32::MAX),
                    -1,
                    1,
                ][rng.below(6) as usize],
                2 => rng.below(1000) as i64 - 500,
                _ => rng.next() as i64,
            };
            memory[..bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
        }
        MemoryShape::Bcd => {
            let invalid = rng.below(8) == 0;
            let mut packed = 0u128;
            for digit in 0..18 {
                let d = if invalid && rng.bit() {
                    10 + rng.below(6)
                } else {
                    rng.below(10)
                };
                packed |= u128::from(d) << (4 * digit);
            }
            if rng.below(4) == 0 {
                packed &= (1 << (4 * rng.below(18))) - 1;
            }
            packed |= u128::from(rng.next() as u8) << 72;
            memory[..10].copy_from_slice(&packed.to_le_bytes()[..10]);
        }
        // The image's environment words are the random bytes; the registers
        // take values of every class.
        MemoryShape::State => {
            for i in 0..8 {
                let v = rng.value();
                memory[14 + 10 * i..24 + 10 * i].copy_from_slice(&v.to_le_bytes()[..10]);
            }
        }
    }
}

/// Values near the conversion boundaries of FISTTP (2^15, 2^31, 2^63) and
/// FBSTP (10^18), with fractions.
fn boundary_value(rng: &mut Rng) -> u128 {
    let sign = u128::from(rng.bit()) << 79;
    let base: u64 = [
        1 << 15,
        1 << 31,
        1 << 63,
        999_999_999_999_999_999,
        1_000_000_000_000_000_000,
    ][rng.below(5) as usize];
    let delta = rng.below(5) as i64 - 2;
    let n = (base as i64).wrapping_add(delta) as u64;
    let n = if n == 0 { 1 } else { n };
    let lz = n.leading_zeros();
    // Up to four fraction bits below the integer part when they fit.
    let frac_bits = lz.min(4) * u32::from(rng.bit());
    let fraction = rng.below(1 << frac_bits);
    let significand = (n << lz) | (fraction << (lz - frac_bits));
    sign | (u128::from(16383 + 63 - lz) << 64) | u128::from(significand)
}

fn cases() -> usize {
    std::env::var("X87_PROJECTION_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(48)
}

/// Bits of FSW compared for `form`.
fn fsw_mask(form: &Form, rounds: bool) -> u16 {
    let mut mask = 0xffffu16;
    if form.cc_undefined {
        mask &= !0x4500;
    }
    if form.c1_skip || (form.kind == RowKind::Stack && rounds) {
        mask &= !0x0200;
    }
    mask
}

fn differential(mode: architectura_core::CpuMode, seed: u64) -> Vec<String> {
    let mut failures = Vec::new();
    let mut rng = Rng(seed);
    for form in FORMS {
        for case in 0..cases() {
            let mut bytes = form.bytes.to_vec();
            if form.register {
                *bytes.last_mut().unwrap() |= rng.below(8) as u8;
            }
            let mut m = machine(&mut rng, form.nonempty, form.empty);
            fill_memory(&mut rng, form.memory, &mut m.memory);
            if matches!(
                form.code,
                Code::Fisttp_m16int
                    | Code::Fisttp_m32int
                    | Code::Fisttp_m64int
                    | Code::Fbstp_m80bcd
            ) && rng.bit()
            {
                let p = usize::from(m.top());
                m.st[p] = boundary_value(&mut rng);
                m.ftw = set_tag(m.ftw, m.top(), class(m.st[p]));
            }
            let expected = exact(mode, &bytes, &m);
            let (actual, rounds) = projection(mode, &bytes, &m, form.kind);
            let mask = fsw_mask(form, rounds);
            let mut diffs = Vec::new();
            if expected.st != actual.st {
                diffs.push(format!(
                    "st exact {:x?} projection {:x?}",
                    expected.st, actual.st
                ));
            }
            if expected.ftw != actual.ftw {
                diffs.push(format!(
                    "ftw exact {:04x} projection {:04x}",
                    expected.ftw, actual.ftw
                ));
            }
            if expected.fsw & mask != actual.fsw & mask {
                diffs.push(format!(
                    "fsw exact {:04x} projection {:04x} (mask {mask:04x})",
                    expected.fsw, actual.fsw
                ));
            }
            if expected.fcw != actual.fcw {
                diffs.push(format!(
                    "fcw exact {:04x} projection {:04x}",
                    expected.fcw, actual.fcw
                ));
            }
            if expected.flags != actual.flags {
                diffs.push(format!(
                    "flags exact {:?} projection {:?}",
                    expected.flags, actual.flags
                ));
            }
            if expected.memory != actual.memory {
                diffs.push(format!(
                    "memory exact {:02x?} projection {:02x?}",
                    &expected.memory[..32],
                    &actual.memory[..32]
                ));
            }
            if !diffs.is_empty() {
                failures.push(format!(
                    "{:?} {mode:?} case {case} {bytes:02x?}\n  in: st {:x?} fcw {:04x} fsw {:04x} ftw {:04x} mem {:02x?}\n  {}",
                    form.code, m.st, m.fcw, m.fsw, m.ftw, &m.memory[..32], diffs.join("\n  ")
                ));
            }
        }
    }
    failures
}

/// Fails with the number of disagreements per form and the first of each.
fn report(failures: Vec<String>) {
    let mut per_form: std::collections::BTreeMap<&str, (usize, &str)> = Default::default();
    for failure in &failures {
        let form = failure.split(' ').next().unwrap_or_default();
        per_form.entry(form).or_insert((0, failure)).0 += 1;
    }
    assert!(
        failures.is_empty(),
        "{} disagreements\n{}",
        failures.len(),
        per_form
            .iter()
            .map(|(form, (count, first))| format!("{form}: {count}\n{first}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn projection_matches_exact_route_long64() {
    report(differential(LONG64, 0x9e37_79b9_7f4a_7c15));
}

#[test]
fn projection_matches_exact_route_prot32() {
    report(differential(PROT32, 0xd1b5_4a32_d192_ed03));
}

/// The harness covers every form the lookup serves.
#[test]
fn every_projection_form_is_exercised() {
    use architectura::x86::x87_projection::program_for_code;
    for mode in [LONG64, PROT32] {
        for &code in architectura::x86::x87_projection::FORMS {
            let program = program_for_code(code, mode).unwrap();
            assert!(
                FORMS.iter().any(|f| f.code == code
                    || core::ptr::eq(program_for_code(f.code, mode).unwrap(), program)),
                "{code:?} not exercised"
            );
        }
    }
    for form in FORMS {
        for mode in [LONG64, PROT32] {
            let decoded = decode(mode, form.bytes);
            assert_eq!(
                decoded.instruction().code(),
                form.code,
                "{:02x?}",
                form.bytes
            );
        }
    }
}

/// Real-address decode mode stores the real-address-mode environment (SDM
/// Vol. 1 Figures 8-10 and 8-12): the linear pointers FCS * 16 + FIP and
/// FDS * 16 + FDP (FCS = FDS = 0 under the consumer's deprecation policy),
/// with FOP beside the upper instruction-pointer bits, not the protected-mode
/// FIP/FCS/FDP/FDS fields.
#[test]
fn real_mode_fnstenv_projection_stores_the_real_address_images() {
    let machine = small_stack(&[], 0x037f);
    let ip = SEED_FIP as u32;
    let dp = SEED_FDP as u32;
    let fop = (SEED_FOP & 0x7ff) as u32;

    // fnstenv [0x2000]: the 14-byte image.
    let (out, _) = projection(REAL16, &[0xd9, 0x36, 0x00, 0x20], &machine, RowKind::State);
    let word = |at: usize| u16::from_le_bytes([out.memory[at], out.memory[at + 1]]);
    assert_eq!(word(6), ip as u16);
    assert_eq!(word(8), ((((ip >> 16) & 0xf) << 12) | fop) as u16);
    assert_eq!(word(10), dp as u16);
    assert_eq!(word(12), (((dp >> 16) & 0xf) << 12) as u16);

    // 66 fnstenv [0x2000]: the 28-byte image, reserved halves FFFFh.
    let (out, _) = projection(
        REAL16,
        &[0x66, 0xd9, 0x36, 0x00, 0x20],
        &machine,
        RowKind::State,
    );
    let dword = |at: usize| u32::from_le_bytes(out.memory[at..at + 4].try_into().unwrap());
    assert_eq!(dword(12), 0xffff_0000 | (ip & 0xffff));
    assert_eq!(dword(16), ((ip >> 16) << 12) | fop);
    assert_eq!(dword(20), 0xffff_0000 | (dp & 0xffff));
    assert_eq!(dword(24), (dp >> 16) << 12);
}
