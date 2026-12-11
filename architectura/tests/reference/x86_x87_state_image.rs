//! Behavioural pins of the x87/SSE state-image routes (FNSTENV/FSTENV,
//! FNSAVE/FSAVE, FLDENV/FRSTOR, FXSAVE/FXSAVE64, FXRSTOR/FXRSTOR64), generated
//! from `archsem-x86/semantics/x87_state_image.asem`, through the reference
//! interpreter.
//!
//! Every decoder form runs on randomized machine states in 64-bit mode, 32-bit
//! protected mode and real-address mode under the flat model, and in 32-bit
//! and real-address decode modes under the architectural segmentation model
//! (random CR0.PE and EFLAGS.VM, so both run-time image formats; random
//! segment bases, limits and attributes, so limit and type faults), with
//! address-size and operand-size overrides. The states cover pending unmasked
//! x87 exceptions, misaligned FXSAVE images, reserved MXCSR bits, every
//! historical implementation choice (8902, 8908, 8909, 8910), the captured pointer
//! precision, the implemented pointer width and the CR4.OSFXSR policy input.
//! Separate field assertions cover both idle-pointer policies in each FX format.
//!
//! The golden digests (`tests/data/x87_state_image_golden.txt`) were recorded
//! from the hand-written Rust routes these programs replaced (`x87_env.rs`,
//! `fxsave.rs`, `fxrestore.rs`), so a digest mismatch is a behavioural change
//! of the default lift. Each digest covers the completion (fall-through,
//! architectural fault kind and error code, or refusal) and the complete
//! reference environment afterwards: every register and memory byte. The
//! FNSTENV/FSTENV summary-bit update is checked separately so the original
//! digest continues to cover the pre-change baseline.

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, PROT32, REAL16, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, CpuMode, DecodeContext,
    DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState,
    NoState, RegisterDesc, RegisterWritePolicy, ResourceLimits, SegmentationModel,
};

#[macro_use]
#[path = "support/shard.rs"]
mod shard;

const CODE: u64 = 0x1000;
/// Memory initialized at every address width: linear MEMORY_START..MEMORY_END.
const MEMORY_START: u64 = 0x1000;
const MEMORY_END: u64 = 0x1800;
const GOLDEN: &str = include_str!("data/x87_state_image_golden.txt");

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
}

fn fnv(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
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

fn bv(value: u128, bits: u16) -> BitVector {
    BitVector::from_u128(
        value & (u128::MAX >> (128 - u32::from(bits).min(128))),
        bits,
    )
    .unwrap()
}

fn physical(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, regmap::ARCH, bits)
}

/// The concrete environment with the case's implementation choices: keyed
/// choices from the case seed, unspecified choices by their order.
struct Case {
    env: ConcreteEnvironment,
    seed: u64,
    fresh: u64,
    zero_idle_pointers: bool,
}

impl RegisterEnvironment for Case {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.env.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.env.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for Case {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.env.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.env.store_memory(address, value, request)
    }
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.env.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for Case {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let bits = spec.request.bits;
        let value = match spec.request.correlation.map(|key| key.0) {
            // The historical digest baseline uses the ordinary FXSAVE/FXRSTOR path
            // and always restores the x87 error pointers.
            Some(8912) => 0,
            Some(architectura::x86::x87_policy::FXRSTOR_POINTERS_ON_EXCEPTION_ONLY_KEY) => 0,
            Some(architectura::x86::x87_policy::FXSAVE_ZERO_IDLE_POINTERS_KEY) => {
                u64::from(self.zero_idle_pointers)
            }
            Some(key) => Rng(self.seed ^ key.wrapping_mul(0x51_7cc1_b727_220a)).next(),
            None => {
                self.fresh += 1;
                Rng(self.seed.rotate_left(17) ^ self.fresh).next()
            }
        };
        let value = u128::from(value) | (u128::from(value.rotate_left(29)) << 64);
        Ok(bv(value, bits))
    }
}

impl OpaqueEnvironment for Case {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.env.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for Case {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.env.evaluate_fp(request)
    }
}

/// One machine setting: decode mode and segmentation model.
#[derive(Clone, Copy, Debug)]
struct Setting {
    name: &'static str,
    mode: CpuMode,
    segmented: bool,
}

const SETTINGS: &[Setting] = &[
    Setting {
        name: "long64",
        mode: LONG64,
        segmented: false,
    },
    Setting {
        name: "prot32",
        mode: PROT32,
        segmented: false,
    },
    Setting {
        name: "real16",
        mode: REAL16,
        segmented: false,
    },
    Setting {
        name: "prot32.seg",
        mode: PROT32,
        segmented: true,
    },
    Setting {
        name: "real16.seg",
        mode: REAL16,
        segmented: true,
    },
];

/// The encodings of one setting: `(label, bytes)`. The memory operand is
/// `[rsi]`/`[esi]`/`[si]` at the mode's address size, plus the `67`
/// address-size override and `66` operand-size override forms.
fn encodings(mode: CpuMode) -> Vec<(String, Vec<u8>)> {
    // ModRM reg field per row; rm = [si] (16-bit address) or [esi]/[rsi].
    // `9B` (WAIT) prefixes the waiting forms; iced decodes it as a separate
    // WAIT, so `run` re-codes those to their FSTENV/FSAVE codes.
    let rows: &[(&str, &[u8], u8, u8)] = &[
        ("fnstenv", &[], 0xd9, 6),
        ("fstenv", &[0x9b], 0xd9, 6),
        ("fldenv", &[], 0xd9, 4),
        ("fnsave", &[], 0xdd, 6),
        ("fsave", &[0x9b], 0xdd, 6),
        ("frstor", &[], 0xdd, 4),
    ];
    // ModRM rm: [si] under 16-bit addressing, [esi]/[rsi] otherwise (64-bit
    // mode's `67` gives [esi]).
    let rm = |address_override: bool| {
        if mode != LONG64 && (mode == REAL16) != address_override {
            4
        } else {
            6
        }
    };
    let mut out = Vec::new();
    for &(name, wait, opcode, reg) in rows {
        for operand_override in [false, true] {
            for address_override in [false, true] {
                let rm = rm(address_override);
                let mut bytes = wait.to_vec();
                if operand_override {
                    bytes.push(0x66);
                }
                if address_override {
                    bytes.push(0x67);
                }
                bytes.push(opcode);
                bytes.push((reg << 3) | rm);
                out.push((
                    format!(
                        "{name}{}{}",
                        if operand_override { ".66" } else { "" },
                        if address_override { ".67" } else { "" }
                    ),
                    bytes,
                ));
            }
        }
    }
    for (name, reg) in [("fxsave", 0u8), ("fxrstor", 1)] {
        for rex in [false, true] {
            if rex && mode != LONG64 {
                continue;
            }
            for address_override in [false, true] {
                let rm = rm(address_override);
                let mut bytes = Vec::new();
                if address_override {
                    bytes.push(0x67);
                }
                if rex {
                    bytes.push(0x48);
                }
                bytes.extend([0x0f, 0xae, (reg << 3) | rm]);
                out.push((
                    format!(
                        "{name}{}{}",
                        if rex { "64" } else { "" },
                        if address_override { ".67" } else { "" }
                    ),
                    bytes,
                ));
            }
        }
    }
    // SS- and FS-relative images (SS faults are #SS; FS has its own base).
    let plain: Vec<_> = out
        .iter()
        .filter(|(label, _)| !label.contains('.'))
        .cloned()
        .collect();
    for (label, bytes) in plain {
        for (segment, prefix) in [("ss", 0x36u8), ("fs", 0x64)] {
            let mut prefixed = bytes.clone();
            let at = usize::from(prefixed.first() == Some(&0x9b));
            prefixed.insert(at, prefix);
            out.push((format!("{label}.{segment}"), prefixed));
        }
    }
    out
}

/// A random 80-bit value, biased toward the tag classes.
fn f80(rng: &mut Rng) -> u128 {
    let sign = u128::from(rng.chance(50)) << 79;
    let significand = u128::from(rng.next());
    match rng.below(8) {
        0 => sign,
        1 => sign | significand >> 1, // denormal / pseudo-denormal
        2 => sign | (0x7fff << 64) | (1 << 63), // infinity
        3 => sign | (0x7fff << 64) | significand, // NaN-ish
        4 => sign | (rng.below(0x7ffe) as u128 + 1) << 64 | (significand & !(1 << 63)), // unnormal
        _ => sign | (rng.below(0x7ffe) as u128 + 1) << 64 | significand | (1 << 63),
    }
}

/// The randomized machine state of one case.
fn machine(rng: &mut Rng, setting: Setting) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new();
    let mut memory = vec![0u8; (MEMORY_END - MEMORY_START) as usize];
    for byte in &mut memory {
        *byte = rng.next() as u8;
    }
    for bits in [16, 32, 64] {
        env.initialize_memory_bytes(
            AddrSpace::Data,
            &bv(u128::from(MEMORY_START), bits),
            &memory,
        )
        .unwrap();
    }
    let set = |env: &mut ConcreteEnvironment, register: RegisterDesc, value: u128| {
        env.set_register(register, bv(value, register.bits))
            .unwrap();
    };
    // The operand offset: aligned, or not, near the middle of memory.
    let offset = 0x1100 + rng.below(0x20) * 16 + if rng.chance(20) { rng.below(16) } else { 0 };
    for bits in [16, 32, 64] {
        set(&mut env, regmap::gpr(regmap::RSI, bits), u128::from(offset));
    }
    for p in 0..8 {
        set(&mut env, physical(regmap::ST_BASE + p, 80), f80(rng));
    }
    let fcw = if rng.chance(60) {
        0x037f
    } else {
        rng.next() & 0xffff
    };
    let fsw = if rng.chance(50) {
        rng.next() & 0x3800
    } else {
        rng.next() & 0xffff
    };
    set(&mut env, physical(regmap::FPCW, 16), u128::from(fcw));
    set(&mut env, physical(regmap::FPSW, 16), u128::from(fsw));
    set(
        &mut env,
        physical(regmap::X87_TOP, 3),
        u128::from(rng.below(8)),
    );
    set(
        &mut env,
        physical(regmap::FPTW, 16),
        u128::from(rng.next() & 0xffff),
    );
    for (cid, bits) in [
        (regmap::FPU_IP, 64),
        (regmap::FPU_DP, 64),
        (regmap::FPU_OP, 16),
        (regmap::FPU_CS, 16),
        (regmap::FPU_DS, 16),
    ] {
        set(&mut env, regmap::system(cid, bits), u128::from(rng.next()));
    }
    let known = rng.pick(&[64, 64, 32, 32, 0, 16, 48]);
    set(
        &mut env,
        regmap::system(regmap::FPU_POINTER_KNOWN_BITS, 8),
        known,
    );
    let implemented = rng.pick(&[64, 64, 48, 32, 1, 17]);
    set(
        &mut env,
        regmap::system(regmap::FPU_POINTER_BITS, 8),
        implemented,
    );
    set(
        &mut env,
        regmap::system(regmap::FPU_RESTORE_SSE, 1),
        u128::from(rng.chance(70)),
    );
    let mask = rng.pick(&[0xffff, 0xffbf, 0x2_ffff, 0, 0xffff_ffff]);
    set(&mut env, regmap::system(regmap::MXCSR_MASK, 32), mask);
    set(
        &mut env,
        regmap::system(regmap::MXCSR, 32),
        u128::from(rng.next() & 0xffff),
    );
    for n in 0..16 {
        let value = u128::from(rng.next()) | (u128::from(rng.next()) << 64);
        set(&mut env, physical(regmap::VEC_BASE + n, 128), value);
    }
    if setting.segmented {
        // Real-address mode, virtual-8086 mode or protected mode at run time.
        let pe = rng.chance(60);
        let vm = pe && rng.chance(30);
        set(
            &mut env,
            regmap::system(regmap::CR_BASE, 64),
            if pe { 0x8005_0033 } else { 0x10 },
        );
        set(
            &mut env,
            regmap::system(regmap::RFLAGS_CONTROL, 64),
            (u128::from(vm) << 17) | 2,
        );
        set(&mut env, regmap::system(regmap::A20M, 1), 0);
        set(&mut env, regmap::system(regmap::EFER_LMA, 1), 0);
        for index in 0..6u32 {
            let base = rng.pick(&[0u128, 0x100, 0x208]);
            let limit = if rng.chance(80) {
                0xffff
            } else {
                u128::from(offset + rng.below(600))
            };
            // Data read/write (or, rarely, read-only or unusable), present.
            let mut attr = 0x93u128 | (u128::from(rng.chance(50)) << 14);
            if rng.chance(8) {
                attr = 0x91;
            }
            if rng.chance(4) {
                attr |= 1 << 16;
            }
            let base_register = match index {
                4 => regmap::system(regmap::FS_BASE, 64),
                5 => regmap::system(regmap::GS_BASE, 64),
                _ => regmap::system(regmap::SEG_CACHE_BASE + index, 32),
            };
            set(&mut env, base_register, base);
            set(
                &mut env,
                regmap::system(regmap::SEG_LIMIT_BASE + index, 32),
                limit,
            );
            set(
                &mut env,
                regmap::system(regmap::SEG_ATTR_BASE + index, 32),
                attr,
            );
        }
    } else {
        // The x87 unit is available (CR0.EM/TS clear) and reports native #MF
        // (CR0.NE set).
        let cr0 = if setting.mode == REAL16 {
            0x30
        } else {
            0x8005_0033
        };
        set(&mut env, regmap::system(regmap::CR_BASE, 64), cr0);
        set(&mut env, regmap::system(regmap::FS_BASE, 64), 0);
        set(&mut env, regmap::system(regmap::GS_BASE, 64), 0);
    }
    env
}

/// The digest input of one case: its completion and final environment.
fn run(setting: Setting, bytes: &[u8], seed: u64) -> String {
    let waits = bytes.first() == Some(&0x9b);
    let bytes = if waits { &bytes[1..] } else { bytes };
    let instruction = match IcedX86Decoder.decode(bytes, CODE, &decode_context(setting.mode)) {
        Ok(decoded) => decoded.instruction,
        Err(error) => return format!("decode error: {error}"),
    };
    let instruction = if waits {
        use iced_x86::Code;
        let mut recoded = instruction.into_instruction();
        let code = match recoded.code() {
            Code::Fnstenv_m14byte => Code::Fstenv_m14byte,
            Code::Fnstenv_m28byte => Code::Fstenv_m28byte,
            Code::Fnsave_m94byte => Code::Fsave_m94byte,
            Code::Fnsave_m108byte => Code::Fsave_m108byte,
            other => panic!("no waiting form of {other:?}"),
        };
        recoded.set_code(code);
        architectura::x86::decode::IcedInsn::try_from(recoded).expect("recoded instruction")
    } else {
        instruction
    };
    let mut rng = Rng(seed);
    let mut case = Case {
        env: machine(&mut rng, setting),
        seed,
        fresh: 0,
        zero_idle_pointers: false,
    };
    let fpsw = physical(regmap::FPSW, 16);
    let stored_environment = matches!(
        instruction.instruction().mnemonic(),
        iced_x86::Mnemonic::Fnstenv | iced_x86::Mnemonic::Fstenv
    );
    let previous_fpsw = stored_environment.then(|| case.env.register(fpsw).unwrap().clone());
    let completion = execute(&mut case, setting, &instruction);
    if let Some(previous) = previous_fpsw.filter(|_| completion == "fallthrough") {
        let current = case.env.register(fpsw).unwrap();
        assert_eq!(current.low_u64(), previous.low_u64() & !0x8080);
        // The pre-change digest recorded the status word before this correction.
        case.env.set_register(fpsw, previous).unwrap();
    }
    format!("{completion}\n{:?}", case.env.state())
}

fn execute(
    case: &mut Case,
    setting: Setting,
    instruction: &architectura::x86::decode::IcedInsn,
) -> String {
    let Some(entry) = sem_index(instruction.instruction()).and_then(|i| lookup(X86_SEMANTICS, i))
    else {
        return "no entry".into();
    };
    let emitter = ReferenceEmitter::new(case, ReferenceEmitterConfig::default());
    let mut emitter = if setting.segmented {
        emitter.with_segmentation_model(SegmentationModel::Architectural)
    } else {
        emitter
    };
    let mut state = NoState;
    let control = {
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: setting.mode,
            profile: profile_of(setting.mode).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut ctx, instruction, entry)
    };
    let refused = control.as_ref().err().map(|error| format!("{error:?}"));
    let execution = emitter.finish_vm(control);
    match (&refused, &execution.completion) {
        (Some(error), _) => {
            if refusal_class(error) == "other" {
                eprintln!("REFUSAL {error}");
            }
            format!("refused {}", refusal_class(error))
        }
        (None, Ok(ReferenceCompletion::Control(_))) => "fallthrough".into(),
        (None, Ok(ReferenceCompletion::ArchitecturalExit(exit))) => {
            format!("exit {} {:?}", exit.kind.name, exit.error_code)
        }
        (None, other) => format!("other {other:?}"),
    }
}

/// A refusal's class without its message text.
fn refusal_class(error: &str) -> &'static str {
    if error.contains("Unsupported") {
        "unsupported"
    } else if error.contains("BackendCapability") {
        "capability"
    } else {
        "other"
    }
}

fn cases() -> u64 {
    std::env::var("X87_STATE_IMAGE_CASES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(48)
}

/// Every `(case id, seed, setting, bytes)`.
fn all_cases() -> Vec<(String, u64, Setting, Vec<u8>)> {
    let mut out = Vec::new();
    for setting in SETTINGS {
        for (label, bytes) in encodings(setting.mode) {
            for n in 0..cases() {
                let id = format!("{}.{label}.{n}", setting.name);
                out.push((id.clone(), fnv(&id), *setting, bytes.clone()));
            }
        }
    }
    out
}

/// Golden digest by case id.
fn golden() -> std::collections::BTreeMap<&'static str, &'static str> {
    GOLDEN
        .lines()
        .filter_map(|line| line.split_once(' '))
        .collect()
}

/// Every golden digest belongs to a generated case, so the parts below run
/// every golden case between them.
#[test]
fn every_golden_case_runs() {
    let ids = all_cases()
        .into_iter()
        .map(|(id, ..)| id)
        .collect::<std::collections::BTreeSet<_>>();
    let missing = golden()
        .into_keys()
        .filter(|id| !ids.contains(*id))
        .collect::<Vec<_>>();
    assert!(
        missing.is_empty(),
        "{} golden cases are not generated, first {:?}",
        missing.len(),
        missing.first()
    );
}

sharded_tests!(default_routes_reproduce_the_golden_digests; part_0, part_1, part_2, part_3);

/// Existing routes reproduce their golden digests. The formerly refused
/// long-mode address overrides match their unprefixed forms at the same offset.
fn default_routes_reproduce_the_golden_digests(mut shard: shard::Shard) {
    let golden = golden();
    let mut failures = Vec::new();
    for (id, seed, setting, bytes) in all_cases() {
        let Some(expected) = golden.get(id.as_str()) else {
            continue;
        };
        if !shard.take() {
            continue;
        }
        let output = run(setting, &bytes, seed);
        let matches_expected = if setting.mode == LONG64 && id.contains(".67.") {
            // These cases use [ESI] with 67h and [RSI] without it. The fixture
            // gives them the same low address under the same seed.
            let unprefixed: Vec<_> = bytes.into_iter().filter(|&byte| byte != 0x67).collect();
            !output.starts_with("refused") && output == run(setting, &unprefixed, seed)
        } else {
            format!("{:016x}", fnv(&output)) == *expected
        };
        if !matches_expected {
            failures.push(id);
        }
    }
    assert!(
        failures.is_empty(),
        "{} state-image cases changed, first {:?}",
        failures.len(),
        failures.first()
    );
}

#[test]
fn fxsave_idle_pointer_policy_only_changes_the_saved_fields() {
    let setting = SETTINGS[0];
    assert_eq!(setting.mode, LONG64);
    let opcode = 0x123;
    let ip = 0x1234_5678_89ab_cdef;
    let dp = 0x4321_7654_fedc_ba98;
    for wide in [false, true] {
        let bytes: &[u8] = if wide {
            &[0x48, 0x0f, 0xae, 0x06]
        } else {
            &[0x0f, 0xae, 0x06]
        };
        let instruction = IcedX86Decoder
            .decode(bytes, CODE, &decode_context(LONG64))
            .unwrap()
            .instruction;
        for pending in [false, true] {
            for zero_idle_pointers in [false, true] {
                let mut case = Case {
                    env: machine(&mut Rng(0), setting),
                    seed: 0,
                    fresh: 0,
                    zero_idle_pointers,
                };
                let base = 0x1100;
                let registers = [
                    (regmap::gpr(regmap::RSI, 64), base),
                    (
                        physical(regmap::FPCW, 16),
                        if pending { 0x37e } else { 0x37f },
                    ),
                    (physical(regmap::FPSW, 16), if pending { 0x8081 } else { 0 }),
                    (regmap::system(regmap::FPU_POINTER_KNOWN_BITS, 8), 64),
                    (regmap::system(regmap::FPU_OP, 16), opcode),
                    (regmap::system(regmap::FPU_IP, 64), ip),
                    (regmap::system(regmap::FPU_DP, 64), dp),
                ];
                for (reg, value) in registers {
                    case.env
                        .set_register(reg, bv(u128::from(value), reg.bits))
                        .unwrap();
                }
                assert_eq!(execute(&mut case, setting, &instruction), "fallthrough");
                let field = |at: u64, len: u64| {
                    (0..len).fold(0u64, |word, i| {
                        let addr = bv(u128::from(base + at + i), 64);
                        let byte = case.env.memory_byte(AddrSpace::Data, &addr).unwrap();
                        word | (u64::from(byte) << (8 * i))
                    })
                };
                let visible = pending || !zero_idle_pointers;
                let len = if wide { 8 } else { 4 };
                let mask = if wide { u64::MAX } else { u64::from(u32::MAX) };
                assert_eq!(field(6, 2) & 0x7ff, if visible { opcode } else { 0 });
                assert_eq!(field(8, len), if visible { ip & mask } else { 0 });
                assert_eq!(field(16, len), if visible { dp & mask } else { 0 });
                for (reg, value) in &registers[4..] {
                    assert_eq!(case.env.register(*reg).unwrap().low_u64(), *value);
                }
            }
        }
    }
}
