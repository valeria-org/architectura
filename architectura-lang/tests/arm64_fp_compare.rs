use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    fp_compare, fp_round, profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    vm, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, DecodedInsn, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    OperandView, RegisterDesc, RegisterWritePolicy, ResourceLimits, SemProgram,
};
use std::sync::OnceLock;

#[macro_use]
#[path = "support/shard.rs"]
mod shard;
const NAMES: [&str; 4] = ["FCMP", "FCMPE", "FCCMP", "FCCMPE"];
fn bv(v: u128, b: u16) -> BitVector {
    BitVector::from_u128(v, b).unwrap()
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
    bits: u16,
    kind: usize,
    zero: bool,
    cond: u32,
    fallback: u32,
}
impl Form {
    fn word(self, n: u32, m: u32) -> u32 {
        let width = match self.bits {
            16 => 3,
            32 => 0,
            64 => 1,
            _ => panic!(),
        } << 22;
        let signal = if self.kind % 2 == 1 { 16 } else { 0 };
        if self.kind < 2 {
            0x1e202000 | width | signal | (n << 5) | if self.zero { 8 } else { m << 16 }
        } else {
            0x1e200400 | width | signal | (n << 5) | (m << 16) | (self.cond << 12) | self.fallback
        }
    }
    fn decode(self, n: u32, m: u32) -> FarmInsn {
        let i = Farm64Decoder
            .decode(&self.word(n, m).to_le_bytes(), 0x1000, &context())
            .unwrap()
            .instruction;
        assert!(i.mnemonic().name().eq_ignore_ascii_case(NAMES[self.kind]));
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
                    "compare.asem",
                    include_str!("../../architectura/semantics/arm64/fp_compare.asem"),
                    &architectura_lang::RegisterEnv::new(),
                    &architectura_lang::FileLoader::new(
                        "compare.asem",
                        std::path::Path::new(concat!(
                            env!("CARGO_MANIFEST_DIR"),
                            "/../architectura/semantics/arm64/fp_compare.asem"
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
    traces: Vec<fp_compare::CompareTrace>,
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
        panic!("FP comparisons must use their integer graphs")
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if i.descriptor.identity.name.as_str() == fp_round::CONTROL_QUERY_ID {
            assert_eq!(i.descriptor.identity.revision, 0);
            assert_eq!(i.arguments.len(), 1);
            assert_eq!(i.arguments[0].bits(), 32);
            assert_eq!(
                i.arguments[0].low_u64() & 4,
                0,
                "comparisons have no NEP merge"
            );
            self.queries += 1;
            let c = fp_round::controls(i.arguments[0].low_u64() as u32, self.afp, None)
                .map_err(|e| EnvironmentError::unsupported("guest FP controls", e.to_string()))?;
            return Ok(vec![bv(c.into(), 3)]);
        }
        assert!(i
            .descriptor
            .identity
            .name
            .as_str()
            .starts_with("aarch64.fc"));
        assert_eq!(i.descriptor.identity.revision, 1);
        assert_eq!(i.arguments.len(), 4);
        assert_eq!(i.arguments[0].bits(), 1);
        assert_eq!(i.arguments[1].bits(), i.arguments[2].bits());
        assert_eq!(i.arguments[3].bits(), 128);
        assert!(i.descriptor.outputs.is_empty());
        let packed = u128::from(i.arguments[3].low_u64())
            | u128::from(i.arguments[3].limbs().get(1).copied().unwrap_or(0)) << 64;
        if i.arguments[0].low_u64() == 0 {
            assert_eq!(packed, 0);
        }
        let trace = fp_compare::CompareTrace::from_packed(packed).unwrap();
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
        Ok(Vec::new())
    }
}
#[allow(clippy::too_many_arguments)] // Independent operand, control and guest-state inputs.
fn env(
    a: u64,
    b: u64,
    ctrl: u32,
    afp: Option<bool>,
    initial: u32,
    bits: u16,
    n: u32,
    m: u32,
) -> Environment {
    let mut state = ConcreteEnvironment::new();
    for (num, raw) in [(n, a), (m, b)] {
        state
            .set_register(
                RegisterDesc::physical(regmap::VEC_BASE + num, regmap::ARCH, bits),
                bv(raw.into(), bits),
            )
            .unwrap();
    }
    for (r, v) in [(regmap::REG_FPCR, ctrl), (regmap::REG_FPSR, 0xa8000000)] {
        state.set_register(r, bv(v.into(), 32)).unwrap();
    }
    for (bit, cid) in [
        (3, regmap::N),
        (2, regmap::Z),
        (1, regmap::C),
        (0, regmap::V),
    ] {
        state
            .set_register(regmap::flag(cid), bv(((initial >> bit) & 1).into(), 1))
            .unwrap();
    }
    Environment {
        state,
        afp,
        traces: Vec::new(),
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
    n: u32,
    m: u32,
    authored: bool,
    replay: bool,
) -> architectura::reference::ReferenceExecution {
    let i = f.decode(n, m);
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
// Independent real-number ordering: H converts exactly to binary64; S and D
// use defined IEEE comparisons after raw NaN classification and guest flushing.
fn numeric(raw: u64, bits: u16, flush: bool) -> f64 {
    if bits == 32 {
        return if flush {
            0.0
        } else {
            f32::from_bits(raw as u32) as f64
        };
    }
    if bits == 64 {
        return if flush { 0.0 } else { f64::from_bits(raw) };
    }
    if flush {
        return 0.0;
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
fn predicate(cond: u32, nzcv: u32) -> bool {
    let n = nzcv & 8 != 0;
    let z = nzcv & 4 != 0;
    let c = nzcv & 2 != 0;
    let v = nzcv & 1 != 0;
    match cond {
        0 => z,
        1 => !z,
        2 => c,
        3 => !c,
        4 => n,
        5 => !n,
        6 => v,
        7 => !v,
        8 => c && !z,
        9 => !c || z,
        10 => n == v,
        11 => n != v,
        12 => !z && n == v,
        13 => z || n != v,
        14 | 15 => true,
        _ => panic!(),
    }
}
fn oracle(a: u64, b: u64, f: Form, ctrl: u32, afp: bool, initial: u32) -> (u32, u32) {
    if f.kind >= 2 && !predicate(f.cond, initial) {
        return (f.fallback, 0);
    }
    let (frac, exp) = match f.bits {
        16 => (10, 5),
        32 => (23, 8),
        64 => (52, 11),
        _ => panic!(),
    };
    let mask = (1u64 << (f.bits - 1)) - 1;
    let inf = ((1 << exp) - 1) << frac;
    let nan = |x: u64| x & mask > inf;
    let snan = |x: u64| nan(x) && x & (1 << (frac - 1)) == 0;
    let sub = |x: u64| x & inf == 0 && x & ((1 << frac) - 1) != 0;
    let ah = f.bits != 16 && afp && ctrl & 2 != 0;
    let fiz = f.bits != 16 && afp && ctrl & 1 != 0;
    let fz = f.bits != 16 && ctrl & (1 << 24) != 0 && !ah;
    let flush = if f.bits == 16 {
        ctrl & (1 << 19) != 0
    } else {
        fz || fiz
    };
    let mut trace = if fz {
        (if sub(a) { 128 } else { 0 }) | (if sub(b) { 128 << 8 } else { 0 })
    } else {
        0
    };
    if nan(a) || nan(b) {
        if snan(a) || snan(b) || f.kind % 2 == 1 {
            trace |= 1 << 16;
        }
        return (3, trace);
    }
    let a = numeric(a, f.bits, sub(a) && flush);
    let b = numeric(b, f.bits, sub(b) && flush);
    // Values for post-AH IDC are tested separately from the value conversion.
    // The raw source encodings are retained by the caller below.
    let flags = if a == b {
        6
    } else if a < b {
        8
    } else {
        2
    };
    (flags, trace)
}
fn expected(a: u64, b: u64, f: Form, ctrl: u32, afp: bool, initial: u32) -> (u32, u32) {
    let (flags, mut trace) = oracle(a, b, f, ctrl, afp, initial);
    if f.bits != 16
        && afp
        && ctrl & 2 != 0
        && ctrl & 1 == 0
        && flags != 3
        && (f.kind < 2 || predicate(f.cond, initial))
    {
        let frac = if f.bits == 32 { 23 } else { 52 };
        let exp = if f.bits == 32 { 8 } else { 11 };
        let inf = ((1u64 << exp) - 1) << frac;
        let sub = |x: u64| x & inf == 0 && x & ((1 << frac) - 1) != 0;
        if sub(a) || sub(b) {
            trace |= 128 << 24;
        }
    }
    (flags, trace)
}
#[allow(clippy::too_many_arguments)] // Independent operand, control and replay cases.
fn check(
    a: u64,
    b: u64,
    f: Form,
    ctrl: u32,
    afp: bool,
    initial: u32,
    authored: bool,
    replay: bool,
) {
    let b = if f.zero { 0 } else { b };
    let (flags, trace) = expected(a, b, f, ctrl, afp, initial);
    let mut e = env(a, b, ctrl, Some(afp), initial, f.bits, 0, 1);
    let r = execute(&mut e, f, 0, 1, authored, replay);
    assert!(
        r.completion.is_ok(),
        "{f:?} {a:x}/{b:x} ctrl={ctrl:x} {:?}",
        r.completion
    );
    for (bit, cid) in [
        (3, regmap::N),
        (2, regmap::Z),
        (1, regmap::C),
        (0, regmap::V),
    ] {
        assert_eq!(
            e.state.register(regmap::flag(cid)),
            Some(&bv(((flags >> bit) & 1).into(), 1)),
            "{f:?} {a:x}/{b:x} ctrl={ctrl:x} AFP={afp}"
        );
    }
    let trace = fp_compare::CompareTrace::from_packed(trace.into()).unwrap();
    assert_eq!(e.traces, vec![trace]);
    assert_eq!(e.queries, 1);
    assert_eq!(
        e.state.register(regmap::REG_FPSR),
        Some(&bv((0xa8000000 | trace.raised()).into(), 32))
    );
    assert_eq!(
        r.outcome.state_delta.registers.len(),
        4 + usize::from(trace.raised() != 0)
    );
}

fn samples(bits: u16) -> Vec<u64> {
    let (frac, exp, bias) = match bits {
        16 => (10, 5, 15),
        32 => (23, 8, 127),
        64 => (52, 11, 1023),
        _ => panic!(),
    };
    let infinity = ((1u64 << exp) - 1) << frac;
    let mut v = vec![
        0,
        1,
        (1 << frac) - 1,
        1 << frac,
        (bias - 1) << frac,
        bias << frac,
        (bias << frac) | (1 << (frac - 1)),
        infinity - 1,
        infinity,
        infinity | 1,
        infinity | (1 << (frac - 1)),
        infinity | (1 << (frac - 1)) | 77,
    ];
    v.extend(v.clone().into_iter().map(|x| x | (1 << (bits - 1))));
    v
}
sharded_tests!(every_half_encoding_observes_nan_ordering_fz16_and_ignores_ah_fiz_ahp;
    part_0, part_1, part_2, part_3, part_4,
);
fn every_half_encoding_observes_nan_ordering_fz16_and_ignores_ah_fiz_ahp(mut shard: shard::Shard) {
    let partners = samples(16);
    for raw in 0..=65535u64 {
        if !shard.take() {
            continue;
        }
        for ctrl in [0, (1 << 19) | 7 | (1 << 26)] {
            let b = partners[raw as usize % partners.len()];
            for kind in 0..2 {
                for authored in [false, true] {
                    let f = Form {
                        bits: 16,
                        kind,
                        zero: false,
                        cond: 14,
                        fallback: 0,
                    };
                    check(raw, b, f, ctrl, true, 15, authored, false);
                }
            }
        }
    }
}
sharded_tests!(single_double_all_exponents_and_nan_flush_controls_match_numeric_ordering;
    part_0, part_1, part_2, part_3, part_4,
);
fn single_double_all_exponents_and_nan_flush_controls_match_numeric_ordering(
    mut shard: shard::Shard,
) {
    for bits in [32, 64] {
        let frac = if bits == 32 { 23 } else { 52 };
        let exps = if bits == 32 { 256 } else { 2048 };
        let partners = samples(bits);
        for exp in 0..exps {
            if !shard.take() {
                continue;
            }
            for sign in 0..2u64 {
                for fraction in [0, 1, 1 << (frac - 1), (1 << frac) - 1] {
                    let a = (sign << (bits - 1)) | (exp << frac) | fraction;
                    let b = partners[((exp as usize) + (fraction as usize)) % partners.len()];
                    for ctrl in [0, 2, 3, 1 << 24, (1 << 24) | 1, (1 << 24) | 2] {
                        for kind in 0..2 {
                            for authored in [false, true] {
                                let f = Form {
                                    bits,
                                    kind,
                                    zero: false,
                                    cond: 14,
                                    fallback: 0,
                                };
                                check(a, b, f, ctrl, true, 15, authored, false);
                            }
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn all_conditions_initial_flags_and_fallback_values_observe_predication() {
    for bits in [16, 32, 64] {
        let v = samples(bits);
        for kind in 2..4 {
            for cond in 0..16 {
                for initial in 0..16 {
                    for fallback in 0..16 {
                        let f = Form {
                            bits,
                            kind,
                            zero: false,
                            cond,
                            fallback,
                        };
                        let a = v[(cond + fallback) as usize % v.len()];
                        let b = v[(initial + fallback + 3) as usize % v.len()];
                        for authored in [false, true] {
                            check(
                                a,
                                b,
                                f,
                                2,
                                true,
                                initial,
                                authored,
                                (cond + initial + fallback) % 61 == 0,
                            );
                        }
                    }
                }
            }
        }
    }
}
sharded_tests!(nan_and_flush_cross_product_preserves_ordered_ioc_and_both_idc_paths;
    part_0, part_1, part_2, part_3,
);
fn nan_and_flush_cross_product_preserves_ordered_ioc_and_both_idc_paths(mut shard: shard::Shard) {
    for bits in [16, 32, 64] {
        let v = samples(bits);
        for (ia, &a) in v.iter().enumerate() {
            for (ib, &b) in v.iter().enumerate() {
                if !shard.take() {
                    continue;
                }
                for ctrl in [
                    0,
                    1,
                    2,
                    3,
                    7,
                    1 << 24,
                    (1 << 24) | 1,
                    (1 << 24) | 2,
                    (1 << 24) | 3,
                    1 << 19,
                    1 << 26,
                    (3 << 22) | (1 << 25),
                ] {
                    for afp in [false, true] {
                        for kind in 0..4 {
                            for authored in [false, true] {
                                let f = Form {
                                    bits,
                                    kind,
                                    zero: false,
                                    cond: 0,
                                    fallback: 10,
                                };
                                check(
                                    a,
                                    b,
                                    f,
                                    ctrl,
                                    afp,
                                    if (ia + ib) % 2 == 0 { 4 } else { 0 },
                                    authored,
                                    (ia + ib + kind) % 37 == 0,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn every_register_pair_zero_form_and_profile_admission_preserve_shapes() {
    for bits in [16, 32, 64] {
        for kind in 0..4 {
            for zero in [false, true] {
                if kind >= 2 && zero {
                    continue;
                }
                let f = Form {
                    bits,
                    kind,
                    zero,
                    cond: 14,
                    fallback: 0,
                };
                for n in 0..32 {
                    for m in 0..32 {
                        if zero && m != 0 {
                            continue;
                        }
                        let i = f.decode(n, m);
                        assert_eq!(i.operand_count(), if kind < 2 { 2 } else { 4 });
                        assert!(matches!(i.operand(0),OperandView::Register(r) if r.bits==bits));
                        assert!(decode::decoder_profile_supported(i.instruction()));
                        let entry = &ARM64_SEMANTICS
                            [decode::sem_index(i.instruction()).unwrap().get() as usize];
                        f.program(false).verify_for_insn(&i, entry).unwrap();
                    }
                }
                for raw in samples(bits) {
                    for authored in [false, true] {
                        check(raw, 0, f, 0, false, 15, authored, true);
                    }
                }
            }
        }
    }
}
#[test]
fn enabled_ioc_and_early_or_late_idc_fail_before_flags_and_preserve_guest_continuation() {
    for bits in [16, 32, 64] {
        let frac = match bits {
            16 => 10,
            32 => 23,
            _ => 52,
        };
        let exp = match bits {
            16 => 31,
            32 => 255,
            _ => 2047,
        };
        let infinity = exp << frac;
        for (a, b, ctrl, flag) in [
            (infinity | 1, 0, 2, 1),
            (infinity | (1 << (frac - 1)), 0, 2, 1),
            (1, 0, 1 << 24, 128),
            (0, 1, 1 << 24, 128),
            (1, 0, 2, 128),
            (0, 1, 2, 128),
        ] {
            if flag == 128 && bits == 16 {
                continue;
            }
            for kind in 0..4 {
                if a == infinity | (1 << (frac - 1)) && kind % 2 == 0 {
                    continue;
                }
                for authored in [false, true] {
                    for trap_fpsr in [None, Some(0x98000000)] {
                        let f = Form {
                            bits,
                            kind,
                            zero: false,
                            cond: 14,
                            fallback: 0,
                        };
                        let mut e = env(a, b, ctrl | (flag << 8), Some(true), 15, bits, 0, 1);
                        e.trap_fpsr = trap_fpsr;
                        let r = execute(&mut e, f, 0, 1, authored, true);
                        assert_eq!(r.completion.is_err(), trap_fpsr.is_none());
                        if let Some(fpsr) = trap_fpsr {
                            assert_eq!(
                                e.state.register(regmap::REG_FPSR),
                                Some(&bv(fpsr.into(), 32))
                            );
                        } else {
                            assert!(r.outcome.state_delta.registers.is_empty());
                            for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                                assert_eq!(e.state.register(regmap::flag(cid)), Some(&bv(1, 1)));
                            }
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn absent_guest_controls_are_required_only_for_active_sd_comparisons() {
    for bits in [16, 32, 64] {
        for kind in 0..4 {
            for (ctrl, initial) in [(0, 0), (4, 0), (7, 0), (7, 4), (1 << 26, 4), (3 << 22, 4)] {
                let f = Form {
                    bits,
                    kind,
                    zero: false,
                    cond: 0,
                    fallback: 10,
                };
                for authored in [false, true] {
                    let mut e = env(0, 0, ctrl, None, initial, bits, 0, 1);
                    let r = execute(&mut e, f, 0, 1, authored, true);
                    let fails = bits != 16 && ctrl & 3 != 0 && (kind < 2 || initial & 4 != 0);
                    assert_eq!(
                        r.completion.is_err(),
                        fails,
                        "{f:?} ctrl={ctrl:x} initial={initial}"
                    );
                    if fails {
                        assert!(r.outcome.state_delta.registers.is_empty());
                    }
                }
            }
        }
    }
}
#[test]
fn native_authored_portable_and_claims_agree_without_generic_fp_predicates() {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let canonical = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    let unit = architectura_lang::compile_with_loader(
        "compare.asem",
        include_str!("../../architectura/semantics/arm64/fp_compare.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "compare.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_compare.asem"
            )),
        ),
    )
    .unwrap();
    let bytes =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&bytes, &ResourceLimits::STANDARD).unwrap();
    for (kind, &name) in NAMES.iter().enumerate() {
        let f = Form {
            bits: 64,
            kind,
            zero: false,
            cond: 14,
            fallback: 0,
        };
        assert_eq!(canonical(f.program(false)), canonical(f.program(true)));
        let portable = &loaded.iter().find(|p| p.route == name).unwrap().program;
        assert_eq!(
            serde_json::to_value(portable.owned()).unwrap(),
            serde_json::to_value(architectura_lang::package::to_owned_program(
                f.program(false)
            ))
            .unwrap()
        );
        for bits in [16, 32, 64] {
            let f = Form { bits, ..f };
            let i = f.decode(0, 1);
            let entry =
                &ARM64_SEMANTICS[decode::sem_index(i.instruction()).unwrap().get() as usize];
            portable.verify_for_insn(&i, entry).unwrap();
            let claim = architectura::arm64::coverage::audited_fidelity(entry);
            assert_eq!(
                claim.coverage,
                architectura_core::SemanticCoverage::MixedPartial
            );
            assert!(!claim
                .reasons
                .contains(architectura_core::FidelityReasons::MISSING_FLAG_DETAIL));
            let mut e = architectura::ir::RtlEmitter::new();
            let c = run(&mut e, &i, f.program(false));
            let fragment = e.finish(c);
            fragment.validate().unwrap();
            assert!(!fragment.nodes.iter().any(|n|matches!(n,architectura::ir::Node::Intrinsic {descriptor,..} | architectura::ir::Node::IntrinsicMulti {descriptor,..} if descriptor.identity.name.as_str().starts_with("fp.cmp"))));
        }
    }
}

#[test]
fn fixed_nan_denormal_and_zero_results_match_architectural_literals() {
    // width, signaling, inputs, FPCR, NZCV, first/second/IOC/post-AH trace.
    for (bits, kind, a, b, ctrl, flags, trace) in [
        (16, 0, 1, 0, 1 << 19, 6, 0u32),
        (16, 1, 0x7e00, 0, 7 | (1 << 26), 3, 1 << 16),
        (32, 0, 0x80000000, 0, 0, 6, 0),
        (32, 0, 0x7f800000, 0x7f800000, 0, 6, 0),
        (32, 0, 1, 0, 2, 2, 0x80000000),
        (32, 0, 1, 0, 3, 6, 0),
        (32, 0, 1, 0x80000001, 1 << 24, 6, 0x8080),
        (32, 0, 1, 0x7f800001, 1 << 24, 3, 0x10080),
        (32, 0, 1, 0x7f800001, 2, 3, 0x10000),
        (32, 0, 1, 0x7fc00000, 2, 3, 0),
        (32, 1, 1, 0x7fc00000, 2, 3, 0x10000),
        (64, 0, 1, 0, 2, 2, 0x80000000),
        (64, 0, 1, 0x7ff0000000000001, 1 << 24, 3, 0x10080),
    ] {
        for authored in [false, true] {
            let f = Form {
                bits,
                kind,
                zero: false,
                cond: 14,
                fallback: 0,
            };
            let mut e = env(a, b, ctrl, Some(true), 15, bits, 0, 1);
            let r = execute(&mut e, f, 0, 1, authored, true);
            assert!(r.completion.is_ok());
            for (bit, cid) in [
                (3, regmap::N),
                (2, regmap::Z),
                (1, regmap::C),
                (0, regmap::V),
            ] {
                assert_eq!(
                    e.state.register(regmap::flag(cid)),
                    Some(&bv(((flags >> bit) & 1) as u128, 1))
                );
            }
            assert_eq!(
                e.traces,
                vec![fp_compare::CompareTrace::from_packed(trace as u128).unwrap()]
            );
        }
    }
    // An alias is unpacked twice, including both ordinary FZ IDC stages.
    for bits in [16, 32, 64] {
        for kind in 0..4 {
            for ctrl in [0, 2, 1 << 24] {
                for raw in samples(bits) {
                    for authored in [false, true] {
                        let f = Form {
                            bits,
                            kind,
                            zero: false,
                            cond: 14,
                            fallback: 0,
                        };
                        let (flags, trace) = expected(raw, raw, f, ctrl, true, 15);
                        let mut e = env(raw, raw, ctrl, Some(true), 15, bits, 0, 0);
                        let r = execute(&mut e, f, 0, 0, authored, true);
                        assert!(r.completion.is_ok());
                        for (bit, cid) in [
                            (3, regmap::N),
                            (2, regmap::Z),
                            (1, regmap::C),
                            (0, regmap::V),
                        ] {
                            assert_eq!(
                                e.state.register(regmap::flag(cid)),
                                Some(&bv(((flags >> bit) & 1).into(), 1))
                            );
                        }
                        assert_eq!(
                            e.traces,
                            vec![fp_compare::CompareTrace::from_packed(trace.into()).unwrap()]
                        );
                    }
                }
            }
        }
    }
}
