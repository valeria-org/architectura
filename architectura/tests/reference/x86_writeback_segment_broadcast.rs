//! Concrete long-mode checks for three x86-64 lift defects found by a
//! downstream (Amethyst) review against the host CPU:
//!
//! * 32-bit `CMPXCHG` committed the accumulator on both compare paths. A
//!   32-bit GPR write zero-extends, so a successful compare cleared
//!   `RAX[63:32]` (and a failed register-destination compare cleared the
//!   destination's upper half). The CPU writes the accumulator only on
//!   failure and a register destination only on success.
//! * `MOVS`/`LODS`/`CMPS` read their `DS:[rSI]` source through raw `RSI`, so an
//!   `FS`/`GS` override lost its segment base in 64-bit mode.
//! * `VALIGND`/`VALIGNQ` had no `{1toN}` broadcast branch.
//!
//! The environment aliases the sixteen GPRs onto 64-bit cells with the x86-64
//! write rule (a default 32-bit write zero-extends, 8/16-bit writes merge), so
//! an upper-half clobber is observable.

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceValue,
    RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedInsn, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, run_repeat_program_with_limits, AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec,
    ControlTransferInner, ControlTransferKind, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState, RegisterDesc,
    RegisterRole, RegisterWritePolicy, RepeatProgramPart, ResourceLimits, SemEntry,
    SemanticControl,
};

const VA: u64 = 0x1000;

/// GPRs on 64-bit cells; everything else in a [`ConcreteEnvironment`].
#[derive(Default)]
struct Env {
    gpr: [Option<u64>; 16],
    inner: ConcreteEnvironment,
}

fn gpr_slot(register: RegisterDesc) -> Option<usize> {
    (register.id.role == RegisterRole::Physical && register.id.cid < 16)
        .then_some(register.id.cid as usize)
}

fn mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

impl Env {
    fn set_gpr(&mut self, cid: u32, value: u64) {
        self.gpr[cid as usize] = Some(value);
    }
    fn gpr(&self, cid: u32) -> u64 {
        self.gpr[cid as usize].expect("GPR seeded")
    }
    fn set(&mut self, register: RegisterDesc, value: u64) {
        self.inner
            .set_register(register, BitVector::from_u64(value, register.bits).unwrap())
            .unwrap();
    }
    fn flag(&self, cid: u32) -> bool {
        self.inner
            .register(regmap::flag(cid))
            .expect("flag written or seeded")
            .low_u64()
            != 0
    }
    fn poke(&mut self, address: u64, bytes: &[u8]) {
        self.inner
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(address, 64).unwrap(),
                bytes,
            )
            .unwrap();
    }
    fn peek(&self, address: u64) -> u8 {
        self.inner
            .memory_byte(AddrSpace::Data, &BitVector::from_u64(address, 64).unwrap())
            .expect("memory byte initialized")
    }
    fn peek_u32(&self, address: u64) -> u32 {
        u32::from_le_bytes(std::array::from_fn(|i| self.peek(address + i as u64)))
    }
    /// EVEX needs CR4.OSXSAVE and the AVX-512 XCR0 components.
    fn enable_avx512(&mut self) {
        self.set(regmap::system(regmap::CR_BASE, 64), 0);
        self.set(regmap::system(regmap::CR_BASE + 4, 64), 1 << 18);
        self.set(regmap::system(regmap::XCR0, 64), 0xe7);
    }
}

impl RegisterEnvironment for Env {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        let Some(slot) = gpr_slot(register) else {
            return self.inner.read_register(register);
        };
        let full = self.gpr[slot].ok_or_else(|| {
            EnvironmentError::unsupported("register read", "GPR cell is uninitialized")
        })?;
        let value = (full >> register.id.offset) & mask(register.bits);
        BitVector::from_u64(value, register.bits)
            .map_err(|error| EnvironmentError::failure("register read", error.to_string()))
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let Some(slot) = gpr_slot(register) else {
            return self.inner.write_register(register, value, policy);
        };
        let previous = self.gpr[slot];
        let old = previous.unwrap_or(0);
        let bits = register.bits;
        let offset = register.id.offset;
        let v = value.low_u64() & mask(bits);
        self.gpr[slot] = Some(
            if bits == 32 && offset == 0 && policy != RegisterWritePolicy::Merge {
                v
            } else {
                (old & !(mask(bits) << offset)) | (v << offset)
            },
        );
        Ok(previous.map(|p| BitVector::from_u64((p >> offset) & mask(bits), bits).unwrap()))
    }
}

impl MemoryEnvironment for Env {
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

    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.inner.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for Env {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for Env {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for Env {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(request)
    }
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

fn decode(bytes: &[u8]) -> (IcedInsn, &'static SemEntry) {
    let instruction = IcedX86Decoder
        .decode(bytes, VA, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    (instruction, entry)
}

fn is_set(value: &ReferenceValue) -> bool {
    value.as_bitvector().expect("concrete predicate").low_u64() != 0
}

/// Lift `bytes` in long mode and execute it on `env`, driving a `REP` loop's
/// body and latch until the latch exits.
fn run(bytes: &[u8], env: &mut Env) {
    let (instruction, entry) = decode(bytes);
    let config = ReferenceEmitterConfig {
        sequential_atomics: true,
        ..ReferenceEmitterConfig::default()
    };
    let mut emitter = ReferenceEmitter::new(env, config);
    let mut state = NoState;
    let limits = ResourceLimits::STANDARD;
    macro_rules! context {
        () => {
            LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            }
        };
    }
    let mut control: Result<SemanticControl<ReferenceValue>, _> =
        architectura::x86::lift(&mut context!(), &instruction, entry);
    if let Some(repeat) = control.as_ref().ok().and_then(|c| c.repeat())
        && is_set(repeat.condition())
    {
        let program = repeat.body().clone();
        let parent = program.parent_site.clone().expect("repeat parent site");
        for _ in 0..16 {
            let body = run_repeat_program_with_limits(
                program.body,
                RepeatProgramPart::Body,
                &parent,
                &mut context!(),
                &instruction,
                &program.entry,
                &limits,
            )
            .expect("repeat body lifts");
            assert_eq!(body.kind(), ControlTransferKind::Fallthrough);
            let latch = run_repeat_program_with_limits(
                program.latch,
                RepeatProgramPart::Latch,
                &parent,
                &mut context!(),
                &instruction,
                &program.entry,
                &limits,
            )
            .expect("repeat latch lifts");
            let again = match latch.inner() {
                ControlTransferInner::LoopLatch(pred) => is_set(pred.condition()),
                other => panic!("unexpected latch control {other:?}"),
            };
            control = Ok(latch);
            architectura_core::IrEmitter::commit_effects(&mut emitter);
            if !again {
                break;
            }
        }
    }
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{bytes:02x?} ({}) did not complete: {:?}",
        entry.mnemonic,
        execution.completion
    );
}

fn seed_status_flags(env: &mut Env) {
    for cid in [
        regmap::CF,
        regmap::PF,
        regmap::AF,
        regmap::ZF,
        regmap::SF,
        regmap::OF,
        regmap::DF,
    ] {
        env.set(regmap::flag(cid), 0);
    }
}

// ── CMPXCHG r/m32, r32 ──────────────────────────────────────────────────────

const RAX_HI: u64 = 0xAAAA_BBBB_0000_1234;
const SLOT: u64 = 0x4000;

/// `cmpxchg dword [rdi], ebx` (and with `lock`) on `[rdi] = memory`.
fn cmpxchg_mem(lock: bool, memory: u32) -> Env {
    let mut env = Env::default();
    seed_status_flags(&mut env);
    env.set_gpr(regmap::RAX, RAX_HI);
    env.set_gpr(regmap::RBX, 0xFFFF_EEEE_0000_5678);
    env.set_gpr(regmap::RDI, SLOT);
    env.poke(SLOT, &memory.to_le_bytes());
    let bytes: &[u8] = if lock {
        &[0xF0, 0x0F, 0xB1, 0x1F]
    } else {
        &[0x0F, 0xB1, 0x1F]
    };
    run(bytes, &mut env);
    env
}

#[test]
fn cmpxchg32_memory_success_keeps_the_whole_accumulator() {
    for lock in [false, true] {
        let env = cmpxchg_mem(lock, 0x1234);
        assert_eq!(env.gpr(regmap::RAX), RAX_HI, "lock={lock}: RAX[63:32] kept");
        assert_eq!(env.peek_u32(SLOT), 0x5678, "lock={lock}: memory takes EBX");
        assert!(env.flag(regmap::ZF), "lock={lock}: ZF on success");
    }
}

#[test]
fn cmpxchg32_memory_failure_loads_the_zero_extended_old_value() {
    for lock in [false, true] {
        let env = cmpxchg_mem(lock, 0x9999);
        assert_eq!(
            env.gpr(regmap::RAX),
            0x9999,
            "lock={lock}: EAX <- old, zero-extended"
        );
        assert_eq!(env.peek_u32(SLOT), 0x9999, "lock={lock}: memory unchanged");
        assert!(!env.flag(regmap::ZF), "lock={lock}: ZF clear on failure");
    }
}

/// `cmpxchg ecx, ebx` with `rcx = rcx`.
fn cmpxchg_reg(rcx: u64) -> Env {
    let mut env = Env::default();
    seed_status_flags(&mut env);
    env.set_gpr(regmap::RAX, RAX_HI);
    env.set_gpr(regmap::RBX, 0xFFFF_EEEE_0000_5678);
    env.set_gpr(regmap::RCX, rcx);
    run(&[0x0F, 0xB1, 0xD9], &mut env);
    env
}

#[test]
fn cmpxchg32_register_success_writes_only_the_destination() {
    let env = cmpxchg_reg(0xCCCC_DDDD_0000_1234);
    assert_eq!(env.gpr(regmap::RAX), RAX_HI, "RAX[63:32] kept");
    assert_eq!(env.gpr(regmap::RCX), 0x5678, "ECX <- EBX, zero-extended");
    assert!(env.flag(regmap::ZF));
}

#[test]
fn cmpxchg32_register_failure_writes_only_the_accumulator() {
    let rcx = 0xCCCC_DDDD_0000_9999;
    let env = cmpxchg_reg(rcx);
    assert_eq!(env.gpr(regmap::RAX), 0x9999, "EAX <- ECX, zero-extended");
    assert_eq!(env.gpr(regmap::RCX), rcx, "RCX untouched on failure");
    assert!(!env.flag(regmap::ZF));
}

#[test]
fn cmpxchg_8_16_64_keep_their_merge_and_full_width_rules() {
    // 8-bit success: AL compared; RAX untouched, [rdi] byte <- BL.
    let mut env = Env::default();
    seed_status_flags(&mut env);
    env.set_gpr(regmap::RAX, 0xAAAA_BBBB_CCCC_DD34);
    env.set_gpr(regmap::RBX, 0x77);
    env.set_gpr(regmap::RDI, SLOT);
    env.poke(SLOT, &[0x34]);
    run(&[0x0F, 0xB0, 0x1F], &mut env);
    assert_eq!(env.gpr(regmap::RAX), 0xAAAA_BBBB_CCCC_DD34);
    assert_eq!(env.peek(SLOT), 0x77);
    // 64-bit failure: RAX <- [rdi].
    let mut env = Env::default();
    seed_status_flags(&mut env);
    env.set_gpr(regmap::RAX, 1);
    env.set_gpr(regmap::RBX, 2);
    env.set_gpr(regmap::RDI, SLOT);
    env.poke(SLOT, &0x1122_3344_5566_7788u64.to_le_bytes());
    run(&[0x48, 0x0F, 0xB1, 0x1F], &mut env);
    assert_eq!(env.gpr(regmap::RAX), 0x1122_3344_5566_7788);
}

// ── String sources with an FS/GS override ───────────────────────────────────

const SEG_BASE: u64 = 0x0001_0000;
const SRC: u64 = 0x100;
const DST: u64 = 0x2000;

fn string_env(segment_base: RegisterDesc) -> Env {
    let mut env = Env::default();
    seed_status_flags(&mut env);
    env.set(segment_base, SEG_BASE);
    env.set_gpr(regmap::RAX, 0);
    env.set_gpr(regmap::RCX, 2);
    env.set_gpr(regmap::RSI, SRC);
    env.set_gpr(regmap::RDI, DST);
    // The flat source (wrong) and the segment-relative source (right).
    env.poke(SRC, &[0xEE; 8]);
    env.poke(
        SEG_BASE + SRC,
        &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88],
    );
    env.poke(DST, &[0x00; 8]);
    env
}

fn fs_base() -> RegisterDesc {
    regmap::system(regmap::FS_BASE, 64)
}

fn gs_base() -> RegisterDesc {
    regmap::system(regmap::GS_BASE, 64)
}

#[test]
fn movs_reads_its_source_through_the_fs_base() {
    let mut env = string_env(fs_base());
    run(&[0x64, 0xA4], &mut env); // movsb fs:[rsi] -> es:[rdi]
    assert_eq!(env.peek(DST), 0x11);
    assert_eq!(env.gpr(regmap::RSI), SRC + 1, "RSI steps as an offset");
    assert_eq!(env.gpr(regmap::RDI), DST + 1);
}

#[test]
fn rep_movs_reads_every_element_through_the_gs_base() {
    let mut env = string_env(gs_base());
    run(&[0x65, 0xF3, 0xA4], &mut env); // rep movsb gs:[rsi] -> es:[rdi]
    assert_eq!([env.peek(DST), env.peek(DST + 1)], [0x11, 0x22]);
    assert_eq!(env.gpr(regmap::RCX), 0);
    assert_eq!(env.gpr(regmap::RSI), SRC + 2);
}

#[test]
fn lods_reads_its_source_through_the_gs_base() {
    let mut env = string_env(gs_base());
    run(&[0x65, 0xAD], &mut env); // lodsd gs:[rsi]
    assert_eq!(env.gpr(regmap::RAX), 0x4433_2211);
    assert_eq!(env.gpr(regmap::RSI), SRC + 4);
}

#[test]
fn cmps_reads_its_first_operand_through_the_fs_base() {
    let mut env = string_env(fs_base());
    env.poke(DST, &[0x11]);
    run(&[0x64, 0xA6], &mut env); // cmpsb fs:[rsi], es:[rdi]
    assert!(env.flag(regmap::ZF), "fs:[rsi] (0x11) equals es:[rdi]");
}

#[test]
fn string_sources_without_an_override_stay_flat() {
    let mut env = string_env(fs_base());
    run(&[0xA4], &mut env); // movsb ds:[rsi]
    assert_eq!(env.peek(DST), 0xEE);
}

// ── VALIGND/VALIGNQ {1toN} ──────────────────────────────────────────────────

fn zmm(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 512)
}

fn lanes32(value: &BitVector) -> [u32; 16] {
    std::array::from_fn(|i| (value.limbs()[i / 2] >> ((i % 2) * 32)) as u32)
}

#[test]
fn valignd_broadcast_splats_the_memory_element() {
    // valignd zmm0, zmm1, dword bcst [rax], 3
    let bytes = [0x62, 0xF3, 0x75, 0x58, 0x03, 0x00, 0x03];
    let (instruction, entry) = decode(&bytes);
    assert_eq!(entry.mnemonic, "VALIGND");
    assert!(instruction.is_broadcast());
    let mut env = Env::default();
    env.enable_avx512();
    env.set_gpr(regmap::RAX, SLOT);
    env.poke(SLOT, &0xC0DE_0001u32.to_le_bytes());
    let src1: [u64; 8] = std::array::from_fn(|i| {
        let lo = 0x1000 + 2 * i as u64;
        lo | ((lo + 1) << 32)
    });
    env.inner
        .set_register(zmm(1), BitVector::from_limbs(512, &src1).unwrap())
        .unwrap();
    env.inner
        .set_register(zmm(0), BitVector::zero(512).unwrap())
        .unwrap();
    run(&bytes, &mut env);
    let got = lanes32(env.inner.register(zmm(0)).expect("zmm0 written"));
    // Lane i takes element i + 3 of src1:src2 (src2 in the low half).
    let expected: [u32; 16] = std::array::from_fn(|i| {
        if i + 3 < 16 {
            0xC0DE_0001
        } else {
            0x1000 + (i as u32 + 3 - 16)
        }
    });
    assert_eq!(got, expected);
}

#[test]
fn valignq_broadcast_splats_the_memory_element() {
    // valignq zmm0, zmm1, qword bcst [rax], 1
    let bytes = [0x62, 0xF3, 0xF5, 0x58, 0x03, 0x00, 0x01];
    let (instruction, entry) = decode(&bytes);
    assert_eq!(entry.mnemonic, "VALIGNQ");
    assert!(instruction.is_broadcast());
    let mut env = Env::default();
    env.enable_avx512();
    env.set_gpr(regmap::RAX, SLOT);
    env.poke(SLOT, &0x5EED_0000_C0DE_0002u64.to_le_bytes());
    let src1: [u64; 8] = std::array::from_fn(|i| 0x2000 + i as u64);
    env.inner
        .set_register(zmm(1), BitVector::from_limbs(512, &src1).unwrap())
        .unwrap();
    env.inner
        .set_register(zmm(0), BitVector::zero(512).unwrap())
        .unwrap();
    run(&bytes, &mut env);
    let got = env
        .inner
        .register(zmm(0))
        .expect("zmm0 written")
        .limbs()
        .to_vec();
    let expected: Vec<u64> = (0..8)
        .map(|i| {
            if i + 1 < 8 {
                0x5EED_0000_C0DE_0002
            } else {
                0x2000
            }
        })
        .collect();
    assert_eq!(got, expected);
}
