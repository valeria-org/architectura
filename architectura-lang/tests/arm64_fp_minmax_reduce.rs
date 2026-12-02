use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    fp_minmax, fp_round, profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    vm, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, DecodedInsn, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    RegisterDesc, RegisterWritePolicy, ResourceLimits, SemProgram,
};
use std::sync::OnceLock;

#[macro_use]
#[path = "support/shard.rs"]
mod shard;
include!("fixtures/arm64_fp_minmax_reduce_forms.rs");
const NAMES: [&str; 8] = [
    "FMINP", "FMAXP", "FMINNMP", "FMAXNMP", "FMINV", "FMAXV", "FMINNMV", "FMAXNMV",
];
const OLD: u128 = 0x123456789abcdef0_fedcba9876543210;
fn bv(v: u128, bits: u16) -> BitVector {
    BitVector::from_u128(v, bits).unwrap()
}
fn vector(n: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, bits)
}
fn context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}
#[derive(Clone, Copy, Debug)]
struct Form {
    kind: usize,
    bits: u16,
    lanes: u16,
    scalar: bool,
    word: u32,
}
fn forms() -> impl Iterator<Item = Form> {
    FORMS.iter().map(|&(kind, bits, lanes, scalar, word)| Form {
        kind,
        bits,
        lanes,
        scalar,
        word,
    })
}
impl Form {
    fn count(self) -> u16 {
        self.lanes
    }
    fn operations(self) -> u8 {
        if self.kind >= 4 {
            (self.lanes - 1) as u8
        } else if self.scalar {
            1
        } else {
            self.lanes as u8
        }
    }
    fn decode(self, d: u32, n: u32, m: u32) -> FarmInsn {
        let clear = 31 | (31 << 5) | if self.scalar { 0 } else { 31 << 16 };
        let word = (self.word & !clear) | d | (n << 5) | if self.scalar { 0 } else { m << 16 };
        let i = Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &context())
            .unwrap()
            .instruction;
        assert!(
            i.mnemonic().name().eq_ignore_ascii_case(NAMES[self.kind]),
            "{self:?}"
        );
        i
    }
    fn program(self, authored: bool) -> &'static SemProgram {
        if !authored {
            return programs::program_for(NAMES[self.kind]).unwrap();
        }
        static PROGRAMS: OnceLock<Vec<SemProgram>> = OnceLock::new();
        &PROGRAMS.get_or_init(|| {
            let unit = Box::leak(Box::new(
                architectura_lang::compile_with_loader(
                    "minmax-reduce.asem",
                    include_str!("../../architectura/semantics/arm64/fp_minmax_reduce.asem"),
                    &architectura_lang::RegisterEnv::new(),
                    &architectura_lang::FileLoader::new(
                        "minmax-reduce.asem",
                        std::path::Path::new(concat!(
                            env!("CARGO_MANIFEST_DIR"),
                            "/../architectura/semantics/arm64/fp_minmax_reduce.asem"
                        )),
                    ),
                )
                .unwrap(),
            ));
            NAMES
                .iter()
                .map(|name| {
                    unit.programs
                        .iter()
                        .find(|p| p.route == *name)
                        .unwrap()
                        .program
                        .as_program()
                })
                .collect()
        })[self.kind]
    }
}
struct Environment {
    state: ConcreteEnvironment,
    afp: Option<bool>,
    suppressed: Option<bool>,
    lanes: u8,
    traces: Vec<fp_minmax::MinMaxTrace>,
    queries: usize,
    trap_fpsr: Option<u32>,
}
impl RegisterEnvironment for Environment {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.state.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(r, v, p)
    }
}
impl MemoryEnvironment for Environment {
    fn load_memory(
        &mut self,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        panic!("no memory")
    }
    fn store_memory(
        &mut self,
        _: &BitVector,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        panic!("no memory")
    }
}
impl ChoiceEnvironment for Environment {
    fn choose(&mut self, _: ChoiceSpec, _: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        panic!("no choices")
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        panic!("min/max reduction uses integer graphs")
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if i.descriptor.identity.name.as_str() == fp_minmax::UNDERFLOW_QUERY_ID {
            assert_eq!(i.arguments.len(), 1);
            assert_eq!(i.arguments[0].bits(), 1);
            let active =
                fp_minmax::underflow_enabled(i.arguments[0].low_u64() != 0, self.suppressed)
                    .map_err(|e| {
                        EnvironmentError::unsupported("guest SME underflow", e.to_string())
                    })?;
            return Ok(vec![bv(active.into(), 1)]);
        }
        if i.descriptor.identity.name.as_str() == fp_round::CONTROL_QUERY_ID {
            assert_eq!(i.arguments.len(), 1);
            assert_eq!(i.arguments[0].bits(), 32);
            self.queries += 1;
            let c = fp_round::controls(i.arguments[0].low_u64() as u32, self.afp, self.suppressed)
                .map_err(|e| EnvironmentError::unsupported("guest FP controls", e.to_string()))?;
            return Ok(vec![bv(c.into(), 3)]);
        }
        assert_eq!(i.descriptor.identity.revision, 1);
        assert!(i.descriptor.outputs.is_empty());
        assert!(matches!(i.arguments.len(), 2 | 3));
        let raw = i.arguments.last().unwrap();
        assert_eq!(raw.bits(), 512);
        let mut words = [0; 8];
        for (lane, word) in words.iter_mut().enumerate() {
            *word = raw.limbs().get(lane).copied().unwrap_or(0);
        }
        let trace = fp_minmax::MinMaxTrace::from_words(words, self.lanes).unwrap();
        self.traces.push(trace);
        let fpcr = self.state.register(regmap::REG_FPCR).unwrap().low_u64() as u32;
        if let Err(e) = trace.accumulate_untrapped(fpcr, 0) {
            if let Some(fpsr) = self.trap_fpsr {
                self.state
                    .set_register(regmap::REG_FPSR, bv(fpsr.into(), 32))
                    .unwrap();
            } else {
                return Err(EnvironmentError::unsupported(
                    "guest FP exception",
                    e.to_string(),
                ));
            }
        }
        Ok(vec![])
    }
}
fn env(
    a: u128,
    b: u128,
    f: Form,
    ctrl: u32,
    afp: Option<bool>,
    suppressed: Option<bool>,
) -> Environment {
    let mut state = ConcreteEnvironment::new();
    // ConcreteEnvironment keys include width. Seed each view consistently.
    for (n, value) in [(0, OLD), (1, a), (2, b)] {
        for bits in [16, 32, 64, 128] {
            state
                .set_register(vector(n, bits), bv(value, bits))
                .unwrap();
        }
    }
    for (r, v) in [(regmap::REG_FPCR, ctrl), (regmap::REG_FPSR, 0xa8000000)] {
        state.set_register(r, bv(v.into(), 32)).unwrap();
    }
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        state.set_register(regmap::flag(cid), bv(1, 1)).unwrap();
    }
    Environment {
        state,
        afp,
        suppressed,
        lanes: f.operations(),
        traces: vec![],
        queries: 0,
        trap_fpsr: None,
    }
}
fn run<E: IrEmitter>(
    e: &mut E,
    i: &FarmInsn,
    p: &SemProgram,
) -> architectura_core::SemanticControl<E::Value> {
    let entry = &ARM64_SEMANTICS[decode::sem_index(i.instruction()).unwrap().get() as usize];
    vm::run(
        p,
        &mut LiftCtx {
            emitter: e,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: i.address(),
            next_va: i.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        i,
        entry,
    )
    .unwrap()
}
fn execute(
    e: &mut Environment,
    f: Form,
    d: u32,
    n: u32,
    m: u32,
    authored: bool,
    replay: bool,
) -> architectura::reference::ReferenceExecution {
    let i = f.decode(d, n, m);
    let mut r = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
    let c = if replay {
        let mut rtl = architectura::ir::RtlEmitter::new();
        let c = run(&mut rtl, &i, f.program(authored));
        let mut fragment = rtl.finish(c);
        fragment.validate().unwrap();
        fragment
            .optimize(architectura::ir::OptimizeConfig::default())
            .unwrap();
        fragment.replay(&mut r).unwrap()
    } else {
        run(&mut r, &i, f.program(authored))
    };
    r.finish_vm(Ok(c))
}
// Independent real-number oracle, with exact H->binary64 and S->binary64 conversions.
fn numeric(raw: u64, bits: u16, flush: bool) -> f64 {
    if flush {
        return 0.0;
    }
    if bits == 32 {
        return f32::from_bits(raw as u32) as f64;
    }
    if bits == 64 {
        return f64::from_bits(raw);
    }
    let exp = (raw >> 10) & 31;
    let frac = raw & 1023;
    let mag = if exp == 0 {
        (frac as f64) * 2f64.powi(-24)
    } else if exp == 31 {
        f64::INFINITY
    } else {
        (1.0 + (frac as f64) / 1024.0) * 2f64.powi(exp as i32 - 15)
    };
    if raw & 32768 != 0 {
        -mag
    } else {
        mag
    }
}
fn lane_oracle(a: u64, b: u64, f: Form, ctrl: u32, afp: bool, suppressed: bool) -> (u64, u64) {
    let (frac, exp) = match f.bits {
        16 => (10, 5),
        32 => (23, 8),
        64 => (52, 11),
        _ => panic!(),
    };
    let sign = 1u64 << (f.bits - 1);
    let inf = ((1u64 << exp) - 1) << frac;
    let quiet = 1u64 << (frac - 1);
    let nan = |x: u64| x & (sign - 1) > inf;
    let snan = |x: u64| nan(x) && x & quiet == 0;
    let sub = |x: u64| x & inf == 0 && x & ((1 << frac) - 1) != 0;
    let ah = afp && ctrl & 2 != 0;
    let fiz = f.bits != 16 && afp && ctrl & 1 != 0;
    let fz = f.bits != 16 && ctrl & (1 << 24) != 0 && !ah;
    let flush = if f.bits == 16 {
        ctrl & (1 << 19) != 0
    } else {
        fz || fiz
    };
    let unpack = |x: u64| if sub(x) && flush { x & sign } else { x };
    let mut bytes = [0u8; 8];
    if fz {
        bytes[2] = if sub(a) { 128 } else { 0 };
        bytes[3] = if sub(b) { 128 } else { 0 };
    }
    let number = f.kind % 4 >= 2;
    let maxi = f.kind % 2 == 1;
    if number {
        bytes[0] = bytes[2];
        bytes[1] = bytes[3];
    }
    let finish = |value, bytes: [u8; 8]| (value, u64::from_le_bytes(bytes));
    let (mut first, mut second) = (a, b);
    if number && !(ah && nan(a) && nan(b)) {
        if nan(a) && !snan(a) && (!nan(b) || snan(b)) {
            first = inf | if maxi { sign } else { 0 };
        } else if nan(b) && !snan(b) && (!nan(a) || snan(a)) {
            second = inf | if maxi { sign } else { 0 };
        }
    }
    first = unpack(first);
    second = unpack(second);
    if !number && ah {
        if first & (sign - 1) == 0 && second & (sign - 1) == 0 && first & sign != second & sign {
            return finish(second, bytes);
        }
        if nan(first) || nan(second) {
            bytes[4] = 1;
            return finish(second, bytes);
        }
    }
    if nan(first) || nan(second) {
        bytes[4] = if snan(first) || snan(second) { 1 } else { 0 };
        let selected = if ah && nan(first) && nan(second) {
            first
        } else {
            [first, second]
                .into_iter()
                .find(|&x| snan(x))
                .or_else(|| [first, second].into_iter().find(|&x| nan(x)))
                .unwrap()
        };
        return finish(
            if ctrl & (1 << 25) != 0 {
                inf | quiet | if ah { sign } else { 0 }
            } else {
                selected | quiet
            },
            bytes,
        );
    }
    let first_value = numeric(first, f.bits, false);
    let second_value = numeric(second, f.bits, false);
    let mut value = if (maxi && first_value > second_value) || (!maxi && first_value < second_value)
    {
        first
    } else {
        second
    };
    if first_value == 0.0 && second_value == 0.0 {
        value = if maxi {
            (first & sign) & (second & sign)
        } else {
            (first & sign) | (second & sign)
        };
    }
    if sub(value) {
        // Ordinary min/max disables FZ on its AH numeric path; number variants
        // retain AH FPRound's output flushing and unconditional UFC followed by IXC.
        if number
            && ah
            && if f.bits == 16 {
                ctrl & (1 << 19) != 0
            } else {
                ctrl & (1 << 24) != 0
            }
        {
            value &= sign;
            bytes[5] = 32;
            bytes[6] = 16;
        } else if ctrl & (1 << 11) != 0 && !suppressed {
            bytes[5] = 8;
        }
    }
    if ah && f.bits != 16 && (sub(first) || sub(second)) {
        bytes[7] = 128;
    }
    finish(value, bytes)
}
fn expected(
    a: u128,
    b: u128,
    f: Form,
    ctrl: u32,
    afp: bool,
    suppressed: bool,
) -> (u128, fp_minmax::MinMaxTrace) {
    let mask = (1u128 << f.bits) - 1;
    let source = |v: u128| {
        (0..f.count())
            .map(|lane| ((v >> (lane * f.bits)) & mask) as u64)
            .collect::<Vec<_>>()
    };
    let a = source(a);
    let b = source(b);
    let mut events = Vec::new();
    let mut binary = |a, b| {
        let (value, trace) = lane_oracle(a, b, f, ctrl, afp, suppressed);
        events.push(trace);
        value
    };
    fn reduce(input: &[u64], binary: &mut impl FnMut(u64, u64) -> u64) -> u64 {
        if input.len() == 1 {
            return input[0];
        }
        let half = input.len() / 2;
        let hi = reduce(&input[half..], binary);
        let lo = reduce(&input[..half], binary);
        binary(lo, hi)
    }
    let result = if f.kind >= 4 {
        reduce(&a, &mut binary) as u128
    } else if f.scalar {
        binary(a[0], a[1]) as u128
    } else {
        let mut result = 0;
        for (lane, pair) in a
            .as_chunks::<2>()
            .0
            .iter()
            .chain(b.as_chunks::<2>().0.iter())
            .enumerate()
        {
            result |= (binary(pair[0], pair[1]) as u128) << (lane as u16 * f.bits);
        }
        result
    };
    assert_eq!(events.len(), usize::from(f.operations()));
    let mut words = [0; 8];
    words[..events.len()].copy_from_slice(&events);
    (
        result,
        fp_minmax::MinMaxTrace::from_words(words, f.operations()).unwrap(),
    )
}
#[allow(clippy::too_many_arguments)] // Explicit operand, control and oracle cases.
fn check(
    a: u128,
    b: u128,
    f: Form,
    ctrl: u32,
    afp: bool,
    suppressed: bool,
    authored: bool,
    replay: bool,
    d: u32,
    n: u32,
    m: u32,
) {
    let (value, trace) = expected(a, b, f, ctrl, afp, suppressed);
    let mut e = env(a, b, f, ctrl, Some(afp), Some(suppressed));
    let r = execute(&mut e, f, d, n, m, authored, replay);
    assert!(
        r.completion.is_ok(),
        "{f:?} {a:x}/{b:x} ctrl={ctrl:x} {:?}",
        r.completion
    );
    assert_eq!(
        e.state.register(vector(d, 128)),
        Some(&bv(value, 128)),
        "{f:?} {a:x}/{b:x} ctrl={ctrl:x}"
    );
    assert_eq!(e.traces, vec![trace], "{f:?} ctrl={ctrl:x}");
    assert_eq!(e.queries, 1);
    assert_eq!(
        e.state.register(regmap::REG_FPSR),
        Some(&bv((0xa8000000 | trace.raised()).into(), 32))
    );
    assert_eq!(
        r.outcome.state_delta.registers.len(),
        1 + usize::from(trace.raised() != 0)
    );
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        assert_eq!(e.state.register(regmap::flag(cid)), Some(&bv(1, 1)));
    }
}
fn samples(bits: u16) -> Vec<u64> {
    let (frac, exp, bias) = match bits {
        16 => (10, 5, 15),
        32 => (23, 8, 127),
        64 => (52, 11, 1023),
        _ => panic!(),
    };
    let inf = ((1u64 << exp) - 1) << frac;
    let mut v = vec![
        0,
        1,
        (1 << frac) - 1,
        1 << frac,
        (bias - 1) << frac,
        bias << frac,
        (bias << frac) | (1 << (frac - 1)),
        inf - 1,
        inf,
        inf | 1,
        inf | (1 << (frac - 1)),
        inf | (1 << (frac - 1)) | 77,
    ];
    v.extend(v.clone().into_iter().map(|x| x | (1 << (bits - 1))));
    v
}
fn pack(values: &[u64], bits: u16) -> u128 {
    values
        .iter()
        .enumerate()
        .fold(0, |v, (lane, x)| v | (*x as u128) << (lane as u16 * bits))
}
sharded_tests!(native_authored_aggregate_portable_and_register_fields_agree;
    part_0, part_1, part_2,
);
fn native_authored_aggregate_portable_and_register_fields_agree(mut shard: shard::Shard) {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let canonical = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    let unit = architectura_lang::compile_with_loader(
        "mask.asem",
        include_str!("../../architectura/semantics/arm64/fp_minmax_reduce.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "mask.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_minmax_reduce.asem"
            )),
        ),
    )
    .unwrap();
    let aggregate = Box::leak(Box::new(
        architectura_lang::compile_with_loader(
            "neon.asem",
            include_str!("../../architectura/semantics/arm64/neon_fp_pairwise_reduce.asem"),
            &architectura_lang::RegisterEnv::new(),
            &architectura_lang::FileLoader::new(
                "neon.asem",
                std::path::Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../architectura/semantics/arm64/neon_fp_pairwise_reduce.asem"
                )),
            ),
        )
        .unwrap(),
    ));
    let loaded = architectura_lang::package::load_package(
        &architectura_lang::package::encode(&architectura_lang::package::build_package(&unit)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    for (kind, &name) in NAMES.iter().enumerate() {
        if !shard.take() {
            continue;
        }
        let f = forms().find(|f| f.kind == kind).unwrap();
        assert_eq!(canonical(f.program(false)), canonical(f.program(true)));
        assert_eq!(
            canonical(f.program(false)),
            canonical(
                &aggregate
                    .programs
                    .iter()
                    .find(|p| p.route == name)
                    .unwrap()
                    .program
                    .as_program()
            )
        );
        let portable = &loaded.iter().find(|p| p.route == name).unwrap().program;
        assert_eq!(
            serde_json::to_value(portable.owned()).unwrap(),
            serde_json::to_value(architectura_lang::package::to_owned_program(
                f.program(false)
            ))
            .unwrap()
        );
    }
    for f in forms() {
        let portable = &loaded
            .iter()
            .find(|p| p.route == NAMES[f.kind])
            .unwrap()
            .program;
        for n in 0..32 {
            if !shard.take() {
                continue;
            }
            for m in 0..if f.scalar { 1 } else { 32 } {
                for d in [0, n, m, 31] {
                    let i = f.decode(d, n, m);
                    let entry = &ARM64_SEMANTICS
                        [decode::sem_index(i.instruction()).unwrap().get() as usize];
                    portable.verify_for_insn(&i, entry).unwrap();
                    let claim = architectura::arm64::coverage::audited_fidelity(entry);
                    assert_eq!(
                        claim.coverage,
                        architectura_core::SemanticCoverage::MixedPartial
                    );
                    assert!(!claim
                        .reasons
                        .contains(architectura_core::FidelityReasons::MISSING_FLAG_DETAIL));
                }
            }
        }
    }
}

sharded_tests!(all_forms_controls_aliases_and_replay_preserve_values_and_ordered_events;
    part_0, part_1, part_2, part_3,
);
fn all_forms_controls_aliases_and_replay_preserve_values_and_ordered_events(
    mut shard: shard::Shard,
) {
    for f in forms() {
        let values = samples(f.bits);
        for rotation in 0..values.len() {
            if !shard.take() {
                continue;
            }
            let a = pack(
                &(0..f.count())
                    .map(|lane| values[(rotation + lane as usize) % values.len()])
                    .collect::<Vec<_>>(),
                f.bits,
            );
            let b = pack(
                &(0..f.count())
                    .map(|lane| values[(rotation * 7 + lane as usize * 3) % values.len()])
                    .collect::<Vec<_>>(),
                f.bits,
            );
            for ctrl in [
                0,
                1,
                2,
                3,
                4,
                7,
                1 << 24,
                1 << 19,
                1 << 25,
                (1 << 24) | 7,
                (1 << 19) | (1 << 25) | 7 | (3 << 22) | (1 << 26),
            ] {
                for (afp, suppressed) in [(false, false), (true, false), (true, true)] {
                    for authored in [false, true] {
                        check(a, b, f, ctrl, afp, suppressed, authored, false, 0, 1, 2);
                    }
                }
            }
            for (d, m) in [(1, 2), (2, 2), (0, 1)] {
                check(
                    a,
                    if m == 1 { a } else { b },
                    f,
                    7,
                    true,
                    false,
                    false,
                    true,
                    d,
                    1,
                    m,
                );
            }
        }
        // NEP cannot request SME state on any pairwise/reduction form.
        if shard.take() {
            let mut e = env(0, 0, f, 4, None, None);
            assert!(execute(&mut e, f, 0, 1, 2, true, false).completion.is_ok());
            assert_eq!(e.state.register(vector(0, 128)), Some(&bv(0, 128)));
        }
    }
}
sharded_tests!(every_half_encoding_is_reduced_with_nan_and_flush_controls;
    part_0, part_1, part_2, part_3, part_4, part_5, part_6, part_7, part_8, part_9, part_10,
    part_11, part_12,
);
fn every_half_encoding_is_reduced_with_nan_and_flush_controls(mut shard: shard::Shard) {
    for f in forms().filter(|f| f.bits == 16 && f.count() == 8) {
        let partners = samples(16);
        for base in (0..65536u64).step_by(8) {
            if !shard.take() {
                continue;
            }
            let a = pack(&(0..8).map(|lane| base + lane).collect::<Vec<_>>(), 16);
            let b = pack(
                &(0..8)
                    .map(|lane| partners[(base as usize + lane) % partners.len()])
                    .collect::<Vec<_>>(),
                16,
            );
            for ctrl in [0, (1 << 19) | (1 << 25) | 7] {
                for authored in [false, true] {
                    check(a, b, f, ctrl, true, false, authored, false, 0, 1, 2);
                }
            }
        }
    }
}
sharded_tests!(every_single_double_exponent_and_subnormal_underflow_matches;
    part_0, part_1, part_2, part_3, part_4,
);
fn every_single_double_exponent_and_subnormal_underflow_matches(mut shard: shard::Shard) {
    for f in forms().filter(|f| f.bits != 16 && f.count() == 128 / f.bits) {
        let frac = if f.bits == 32 { 23 } else { 52 };
        let exps = if f.bits == 32 { 256 } else { 2048 };
        let partners = samples(f.bits);
        for exp in 0..exps {
            if !shard.take() {
                continue;
            }
            let a = pack(
                &(0..f.count())
                    .map(|lane| {
                        ((lane as u64 % 2) << (f.bits - 1))
                            | ((exp as u64) << frac)
                            | [0, 1, (1 << frac) - 1, 1 << (frac - 1)]
                                [(exp as usize + lane as usize) % 4]
                    })
                    .collect::<Vec<_>>(),
                f.bits,
            );
            let b = pack(
                &(0..f.count())
                    .map(|lane| partners[(exp as usize + lane as usize) % partners.len()])
                    .collect::<Vec<_>>(),
                f.bits,
            );
            for ctrl in [0, 1, 2, 1 << 24, (1 << 24) | 2, 1 << 25] {
                for authored in [false, true] {
                    check(a, b, f, ctrl, true, false, authored, false, 0, 1, 2);
                }
            }
        }
    }
    for f in forms() {
        if !shard.take() {
            continue;
        }
        let a = pack(&vec![1; f.count() as usize], f.bits);
        for suppressed in [false, true] {
            let (value, trace) = expected(a, a, f, 1 << 11, true, suppressed);
            let mut e = env(a, a, f, 1 << 11, Some(true), Some(suppressed));
            e.trap_fpsr = Some(0x98000000);
            assert!(execute(&mut e, f, 0, 1, 2, true, true).completion.is_ok());
            assert_eq!(e.state.register(vector(0, 128)), Some(&bv(value, 128)));
            assert_eq!(e.traces, vec![trace]);
            assert_eq!(
                e.state.register(regmap::REG_FPSR),
                Some(&bv(if suppressed { 0xa8000000 } else { 0x98000000 }, 32))
            );
        }
        let mut e = env(a, a, f, 1 << 11, Some(true), None);
        assert!(execute(&mut e, f, 0, 1, 2, false, false)
            .completion
            .is_err());
        assert_eq!(e.state.register(vector(0, 128)), Some(&bv(OLD, 128)));
    }
}
#[test]
fn high_subtree_traps_first_and_results_use_tree_operand_order() {
    let f = forms().find(|f| f.kind == 4 && f.bits == 32).unwrap();
    let a = pack(&[1, 0x3f800000, 0x7f800077, 0x40000000], 32);
    let (_, trace) = expected(a, 0, f, 1 << 24, true, false);
    let events = trace.events().collect::<Vec<_>>();
    assert_eq!(events[0].lane, 0);
    assert_eq!(events[0].stage, fp_minmax::MinMaxStage::InvalidOperation);
    assert_eq!(events[1].lane, 1);
    assert_eq!(events[1].stage, fp_minmax::MinMaxStage::FirstInputDenormal);
    for authored in [false, true] {
        let mut e = env(
            a,
            0,
            f,
            (1 << 24) | (1 << 8) | (1 << 15),
            Some(true),
            Some(false),
        );
        let r = execute(&mut e, f, 0, 1, 2, authored, true);
        assert!(r.completion.is_err());
        assert_eq!(e.traces, vec![trace]);
        let err = e.traces[0]
            .accumulate_untrapped((1 << 8) | (1 << 15), 0)
            .unwrap_err();
        assert_eq!(err.0.lane, 0);
        assert_eq!(err.0.stage, fp_minmax::MinMaxStage::InvalidOperation);
        assert!(r.outcome.state_delta.registers.is_empty());
        assert_eq!(e.state.register(vector(0, 128)), Some(&bv(OLD, 128)));
    }
    // A reduction tree preserves low/high numeric operand order despite its
    // high-first evaluation order. This NaN payload must come from the low half.
    let a = pack(&[0x7fc00077, 0x3f800000, 0x7fc00033, 0x40000000], 32);
    assert_eq!(expected(a, 0, f, 0, true, false).0, 0x7fc00077);
    for authored in [false, true] {
        check(a, 0, f, 0, true, false, authored, true, 0, 1, 2);
    }
    let h = forms()
        .find(|f| f.kind == 4 && f.bits == 16 && f.count() == 8)
        .unwrap();
    let a = pack(
        &[1, 0x3c00, 0x7c11, 0x4000, 0x7c22, 0x4400, 0x7c33, 0x4800],
        16,
    );
    let (value, trace) = expected(a, 0, h, 0, true, false);
    assert_eq!(value, 0x7e11);
    assert_eq!(
        trace.events().map(|e| e.lane).collect::<Vec<_>>(),
        [0, 1, 3]
    );
    for authored in [false, true] {
        check(a, 0, h, 0, true, false, authored, true, 0, 1, 2);
    }
}
