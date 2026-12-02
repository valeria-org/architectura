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
include!("fixtures/arm64_fp_minmax_forms.rs");
const NAMES: [&str; 4] = ["FMIN", "FMAX", "FMINNM", "FMAXNM"];
const OLD: u128 = 0x123456789abcdef0_fedcba9876543210;
const SOURCE: u128 = 0xa557013579bdf246_2468ace0013579bd;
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
    lanes: Option<u16>,
    zero: bool,
    word: u32,
}
fn forms() -> impl Iterator<Item = Form> {
    FORMS.iter().map(|&(kind, bits, lanes, zero, word)| Form {
        kind,
        bits,
        lanes,
        zero,
        word,
    })
}
impl Form {
    fn count(self) -> u16 {
        self.lanes.unwrap_or(1)
    }
    fn decode(self, d: u32, n: u32, m: u32) -> FarmInsn {
        let clear = 31 | (31 << 5) | if self.zero { 0 } else { 31 << 16 };
        let word = (self.word & !clear) | d | (n << 5) | if self.zero { 0 } else { m << 16 };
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
                    "mask-compare.asem",
                    include_str!("../../architectura/semantics/arm64/fp_minmax.asem"),
                    &architectura_lang::RegisterEnv::new(),
                    &architectura_lang::FileLoader::new(
                        "mask-compare.asem",
                        std::path::Path::new(concat!(
                            env!("CARGO_MANIFEST_DIR"),
                            "/../architectura/semantics/arm64/fp_minmax.asem"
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
        panic!("mask comparison uses integer graphs")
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
        assert_eq!(i.arguments.len(), 3);
        assert_eq!(i.arguments[2].bits(), 512);
        let mut words = [0; 8];
        for (lane, word) in words.iter_mut().enumerate() {
            *word = i.arguments[2].limbs().get(lane).copied().unwrap_or(0);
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
        lanes: f.count() as u8,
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
    let number = f.kind >= 2;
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
    let mut result = 0;
    let mut words = [0; 8];
    let mask = (1u128 << f.bits) - 1;
    for lane in 0..f.count() {
        let (value, trace) = lane_oracle(
            ((a >> (lane * f.bits)) & mask) as u64,
            ((b >> (lane * f.bits)) & mask) as u64,
            f,
            ctrl,
            afp,
            suppressed,
        );
        result |= (value as u128) << (lane * f.bits);
        words[lane as usize] = trace;
    }
    if f.lanes.is_none() && afp && !suppressed && ctrl & 4 != 0 {
        result |= a & !mask;
    }
    (
        result,
        fp_minmax::MinMaxTrace::from_words(words, f.count() as u8).unwrap(),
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
sharded_tests!(every_half_encoding_matches_nan_policy_signed_zeros_and_numeric_selection;
    part_0, part_1, part_2, part_3, part_4, part_5, part_6, part_7, part_8, part_9, part_10,
    part_11, part_12, part_13,
);
fn every_half_encoding_matches_nan_policy_signed_zeros_and_numeric_selection(
    mut shard: shard::Shard,
) {
    let partners = samples(16);
    for f in forms().filter(|f| f.bits == 16 && f.lanes == Some(8)) {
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
            for ctrl in [0, 2, (1 << 19) | 7 | (1 << 26), (1 << 25) | 7] {
                for authored in [false, true] {
                    check(a, b, f, ctrl, true, false, authored, false, 0, 1, 2);
                }
            }
        }
    }
}
sharded_tests!(all_single_double_exponents_and_exact_numeric_results_match;
    part_0, part_1, part_2, part_3,
);
fn all_single_double_exponents_and_exact_numeric_results_match(mut shard: shard::Shard) {
    for f in forms().filter(|f| f.bits != 16 && f.lanes == Some(128 / f.bits)) {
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
            for ctrl in [0, 1, 2, 3, 1 << 24, (1 << 24) | 2, (1 << 24) | 3] {
                for authored in [false, true] {
                    check(a, b, f, ctrl, true, false, authored, false, 0, 1, 2);
                }
            }
        }
    }
}
sharded_tests!(all_forms_nan_pairs_controls_parent_merges_aliases_and_replay_agree;
    part_0, part_1, part_2, part_3, part_4, part_5, part_6,
);
fn all_forms_nan_pairs_controls_parent_merges_aliases_and_replay_agree(mut shard: shard::Shard) {
    for f in forms() {
        let values = samples(f.bits);
        for (index, &raw) in values.iter().enumerate() {
            if !shard.take() {
                continue;
            }
            let mut a = pack(
                &(0..f.count())
                    .map(|lane| values[(index + lane as usize) % values.len()])
                    .collect::<Vec<_>>(),
                f.bits,
            );
            let b = pack(
                &(0..f.count())
                    .map(|lane| values[(index * 7 + lane as usize) % values.len()])
                    .collect::<Vec<_>>(),
                f.bits,
            );
            if f.lanes.is_none() {
                a |= SOURCE & !((1u128 << f.bits) - 1);
            }
            for ctrl in [
                0,
                1,
                2,
                3,
                4,
                7,
                (1 << 24) | 4,
                (1 << 24) | 2,
                (1 << 19) | 7,
                (3 << 22) | (1 << 25) | (1 << 26) | 7,
            ] {
                for afp in [false, true] {
                    for suppressed in [false, true] {
                        for authored in [false, true] {
                            check(
                                a,
                                b,
                                f,
                                ctrl,
                                afp,
                                suppressed,
                                authored,
                                index == 0,
                                0,
                                1,
                                2,
                            );
                        }
                    }
                }
            }
            for authored in [false, true] {
                for d in [1, 2] {
                    check(a, b, f, 7, true, false, authored, true, d, 1, 2);
                    check(a, a, f, 7, true, false, authored, true, d, 1, 1);
                }
            }
            if f.lanes.is_none() {
                for &other in &values {
                    for ctrl in [0, 2, 1 << 25, (1 << 25) | 2, 1 << 24, (1 << 24) | 2] {
                        for authored in [false, true] {
                            check(
                                raw.into(),
                                other.into(),
                                f,
                                ctrl,
                                true,
                                false,
                                authored,
                                false,
                                0,
                                1,
                                2,
                            );
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn exact_underflow_sme_suppression_and_enabled_exceptions_precede_writes() {
    for f in forms() {
        for authored in [false, true] {
            for ctrl in [0, 1, 2, 4, 7] {
                for afp in [None, Some(false), Some(true)] {
                    let mut e = env(0, 0, f, ctrl, afp, None);
                    let r = execute(&mut e, f, 0, 1, 2, authored, true);
                    let relevant = ctrl
                        & if f.bits == 16 { 6 } else { 7 }
                        & if f.lanes.is_some() { 3 } else { 7 };
                    let fails = relevant != 0
                        && (afp.is_none() || (afp == Some(true) && relevant & 4 != 0));
                    assert_eq!(
                        r.completion.is_err(),
                        fails,
                        "{f:?} ctrl={ctrl} afp={afp:?}"
                    );
                    if fails {
                        assert!(r.outcome.state_delta.registers.is_empty());
                    }
                }
            }
            // An exact denormal result needs guest SME state only when UFE is set.
            for suppressed in [None, Some(false), Some(true)] {
                let mut e = env(1, 1, f, 1 << 11, Some(false), suppressed);
                let r = execute(&mut e, f, 0, 1, 2, authored, true);
                assert_eq!(r.completion.is_err(), suppressed != Some(true));
                if suppressed == Some(true) {
                    assert_eq!(
                        e.state.register(regmap::REG_FPSR),
                        Some(&bv(0xa8000000, 32))
                    );
                } else {
                    assert!(r.outcome.state_delta.registers.is_empty());
                }
            }
            let frac = match f.bits {
                16 => 10,
                32 => 23,
                _ => 52,
            };
            let exps: u64 = match f.bits {
                16 => 31,
                32 => 255,
                _ => 2047,
            };
            for (a, b, ctrl, flag) in [
                (((exps << frac) | 1) as u128, 0, 0, 1),
                (1, 1, 0, 8),
                (1, 0, 1 << 24, 128),
                (1, 1, 2, 128),
                (1, 1, (1 << 24) | 2, 16),
            ] {
                if flag == 128 && f.bits == 16 {
                    continue;
                }
                if flag == 16 && (f.kind < 2 || f.bits == 16) {
                    continue;
                }
                for trap_fpsr in [None, Some(0x98000000)] {
                    let mut e = env(a, b, f, ctrl | (flag << 8), Some(true), Some(false));
                    e.trap_fpsr = trap_fpsr;
                    let r = execute(&mut e, f, 0, 1, 2, authored, true);
                    assert_eq!(
                        r.completion.is_err(),
                        trap_fpsr.is_none(),
                        "{f:?} ctrl={ctrl} flag={flag}"
                    );
                    if let Some(fpsr) = trap_fpsr {
                        assert_eq!(
                            e.state.register(regmap::REG_FPSR),
                            Some(&bv(fpsr.into(), 32))
                        );
                    } else {
                        assert!(r.outcome.state_delta.registers.is_empty());
                        assert_eq!(e.state.register(vector(0, 128)), Some(&bv(OLD, 128)));
                    }
                }
            }
        }
    }
}
sharded_tests!(native_authored_portable_and_register_fields_agree; part_0, part_1, part_2, part_3);
/// `fp_minmax.asem` is the one source of FMIN/FMAX/FMINNM/FMAXNM (the scalar
/// FP aggregate no longer carries a second copy), so the generated native
/// program, a fresh compile of the source, and its portable package must all
/// be the same program.
fn native_authored_portable_and_register_fields_agree(mut shard: shard::Shard) {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let canonical = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    let unit = architectura_lang::compile_with_loader(
        "mask.asem",
        include_str!("../../architectura/semantics/arm64/fp_minmax.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "mask.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_minmax.asem"
            )),
        ),
    )
    .unwrap();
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
            for m in 0..if f.zero { 1 } else { 32 } {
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
#[test]
fn literal_alt_nan_number_flush_and_duplicate_unpack_traces_are_architectural() {
    let min = forms()
        .find(|f| f.kind == 0 && f.bits == 32 && f.lanes.is_none())
        .unwrap();
    let max = forms()
        .find(|f| f.kind == 1 && f.bits == 32 && f.lanes.is_none())
        .unwrap();
    let nm = forms()
        .find(|f| f.kind == 2 && f.bits == 32 && f.lanes.is_none())
        .unwrap();
    let nx = forms()
        .find(|f| f.kind == 3 && f.bits == 32 && f.lanes.is_none())
        .unwrap();
    assert_eq!(
        lane_oracle(0, 0x80000000, min, 0, true, false),
        (0x80000000, 0)
    );
    assert_eq!(lane_oracle(0, 0x80000000, max, 0, true, false), (0, 0));
    assert_eq!(lane_oracle(0x80000000, 0, max, 2, true, false), (0, 0));
    assert_eq!(
        lane_oracle(0x7fc00077, 0x7f800033, min, 2 | (1 << 25), true, false),
        (0x7f800033, 1 << 32)
    );
    assert_eq!(
        lane_oracle(0x7fc00077, 0x7f800033, nm, 2, true, false),
        (0x7fc00077, 1 << 32)
    );
    assert_eq!(
        lane_oracle(0x7fc00077, 0x7f800033, nm, 2 | (1 << 25), true, false),
        (0xffc00000, 1 << 32)
    );
    assert_eq!(
        lane_oracle(0x7fc00077, 1, nm, 1 << 24, true, false),
        (0, 0x80008000)
    );
    assert_eq!(
        lane_oracle(1, 1, nm, (1 << 24) | 2, true, false),
        (0, 0x8010200000000000)
    );
    assert_eq!(
        lane_oracle(1, 1, min, (1 << 24) | 2, true, false),
        (1, 0x8000000000000000)
    );
    for f in [min, max, nm, nx] {
        for authored in [false, true] {
            check(
                SOURCE & !0xffffffff,
                0,
                f,
                4,
                true,
                false,
                authored,
                true,
                0,
                1,
                2,
            );
        }
    }
    for authored in [false, true] {
        // UFE alone cannot trap the NM AH output-flush UFC; normal accumulation
        // still includes UFC, IXC and late IDC. Suppressed exact UF omits UFC.
        check(
            1,
            1,
            nm,
            (1 << 24) | 2 | (1 << 11),
            true,
            false,
            authored,
            true,
            0,
            1,
            2,
        );
        check(
            1,
            1,
            min,
            2 | (1 << 11),
            true,
            true,
            authored,
            true,
            0,
            1,
            2,
        );
    }
    let half = Form { bits: 16, ..min };
    assert_eq!(
        lane_oracle(0x7e77, 0x7c33, half, 2, true, false),
        (0x7c33, 1 << 32)
    );
}
