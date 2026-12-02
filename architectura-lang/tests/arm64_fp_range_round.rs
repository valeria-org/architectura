use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    fp_round, profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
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
fn bv(v: u128, b: u16) -> BitVector {
    BitVector::from_u128(v, b).unwrap()
}
fn vector(n: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, 128)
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

const NAMES: [&str; 4] = ["FRINT32X", "FRINT32Z", "FRINT64X", "FRINT64Z"];
const SHAPES: [(u16, Option<u16>); 5] = [
    (32, None),
    (64, None),
    (32, Some(2)),
    (32, Some(4)),
    (64, Some(2)),
];
#[derive(Clone, Copy, Debug)]
struct Form {
    bits: u16,
    lanes: Option<u16>,
    kind: usize,
}
impl Form {
    fn word(self, d: u32, n: u32) -> u32 {
        let base = if let Some(lanes) = self.lanes {
            [0x2e21e800, 0x0e21e800, 0x2e21f800, 0x0e21f800][self.kind]
                | if self.bits == 64 { 1 << 22 } else { 0 }
                | if lanes * self.bits == 128 { 1 << 30 } else { 0 }
        } else {
            [0x1e28c000, 0x1e284000, 0x1e29c000, 0x1e294000][self.kind]
                | if self.bits == 64 { 1 << 22 } else { 0 }
        };
        base | d | (n << 5)
    }
    fn decode(self, d: u32, n: u32) -> FarmInsn {
        let i = Farm64Decoder
            .decode(&self.word(d, n).to_le_bytes(), 0x1000, &context())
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
            let u = Box::leak(Box::new(
                architectura_lang::compile_with_loader(
                    "range-round.asem",
                    include_str!("../../architectura/semantics/arm64/fp_range_round.asem"),
                    &architectura_lang::RegisterEnv::new(),
                    &architectura_lang::FileLoader::new(
                        "range-round.asem",
                        std::path::Path::new(concat!(
                            env!("CARGO_MANIFEST_DIR"),
                            "/../architectura/semantics/arm64/fp_range_round.asem"
                        )),
                    ),
                )
                .unwrap_or_else(|d| panic!("{}", d.render())),
            ));
            NAMES
                .into_iter()
                .map(|name| {
                    u.programs
                        .iter()
                        .find(|p| p.route == name)
                        .unwrap()
                        .program
                        .as_program()
                })
                .collect()
        })[self.kind]
    }
}
fn raw128(v: &BitVector) -> u128 {
    v.low_u64() as u128 | (v.limbs().get(1).copied().unwrap_or(0) as u128) << 64
}
struct Environment {
    state: ConcreteEnvironment,
    afp: Option<bool>,
    suppressed: Option<bool>,
    queries: usize,
    traces: Vec<fp_round::RoundTrace>,
    trap_fpsr: Option<u32>,
    lanes: u8,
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
        panic!("round-to-integral must not use FP primitives")
    }
}

impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if i.descriptor.identity.name.as_str() == fp_round::CONTROL_QUERY_ID {
            assert_eq!(i.descriptor.identity.revision, 0);
            assert!(i.descriptor.registers.is_empty());
            assert_eq!(i.arguments.len(), 1);
            assert_eq!(i.arguments[0].bits(), 32);
            self.queries += 1;
            let c = fp_round::controls(i.arguments[0].low_u64() as u32, self.afp, self.suppressed)
                .map_err(|e| EnvironmentError::unsupported("guest FP controls", e.to_string()))?;
            return Ok(vec![bv(c.into(), 3)]);
        }
        assert!(i
            .descriptor
            .identity
            .name
            .as_str()
            .starts_with("aarch64.frint"));
        assert_eq!(i.descriptor.identity.revision, 1);
        assert_eq!(i.arguments.len(), 2);
        assert_eq!(i.arguments[1].bits(), 128);
        let lanes = self.lanes;
        let trace = fp_round::RoundTrace::from_packed(raw128(&i.arguments[1]), lanes).unwrap();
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
fn env(source: u128, ctrl: u32, afp: Option<bool>, suppressed: Option<bool>) -> Environment {
    let mut state = ConcreteEnvironment::new();
    for (r, v) in [
        (vector(0), bv(0xabcddcba_deadbeef_12345678_76543210, 128)),
        (vector(1), bv(source, 128)),
        (regmap::system(regmap::FPCR, 32), bv(u128::from(ctrl), 32)),
        (regmap::system(regmap::FPSR, 32), bv(0xa8000000, 32)),
    ] {
        state.set_register(r, v).unwrap();
    }
    for (n, value) in [(0, 0xabcddcba_deadbeef_12345678_76543210u128), (1, source)] {
        for bits in [16, 32, 64] {
            state
                .set_register(
                    RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, bits),
                    bv(value & ((1u128 << bits) - 1), bits),
                )
                .unwrap();
        }
    }
    Environment {
        state,
        afp,
        suppressed,
        queries: 0,
        traces: Vec::new(),
        trap_fpsr: None,
        lanes: 1,
    }
}
fn run<E: IrEmitter>(
    e: &mut E,
    i: &FarmInsn,
    p: &SemProgram,
) -> architectura_core::SemanticControl<E::Value> {
    let index = decode::sem_index(i.instruction()).unwrap().get() as usize;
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
        &ARM64_SEMANTICS[index],
    )
    .unwrap()
}
fn execute(
    e: &mut Environment,
    f: Form,
    alias: bool,
    authored: bool,
    replay: bool,
) -> architectura::reference::ReferenceExecution {
    e.lanes = f.lanes.unwrap_or(1) as u8;
    let i = f.decode(u32::from(alias), 1);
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

// Independent numeric oracle: binary32 inputs are exact in binary64.
// Defined host integral rounding is compared against INTEGER range endpoints,
// avoiding a rounded f64 representation of 2^63-1. Extreme casts saturate to
// i128 endpoints, both outside every allowed range. NaNs/Inf are classified first.
fn lane_oracle(raw: u64, f: Form, ctrl: u32, afp: bool) -> (u64, u16) {
    let (frac, exp, bias) = if f.bits == 32 {
        (23, 8, 127)
    } else {
        (52, 11, 1023)
    };
    let size = if f.kind < 2 { 32 } else { 64 };
    let sign = 1u64 << (f.bits - 1);
    let mag = raw & (sign - 1);
    let exponent = mag >> frac;
    let fraction = mag & ((1 << frac) - 1);
    let sentinel = sign | ((bias + size - 1) as u64) << frac;
    if exponent == (1 << exp) - 1 {
        return (sentinel, 1 << 8);
    }
    let ah = afp && ctrl & 2 != 0;
    let subnormal = exponent == 0 && fraction != 0;
    let fz = ctrl & (1 << 24) != 0 && !ah;
    let idc = if subnormal && fz { 128 } else { 0 };
    if subnormal && (fz || (afp && ctrl & 1 != 0)) {
        return (raw & sign, idc);
    }
    let value = if f.bits == 32 {
        f32::from_bits(raw as u32) as f64
    } else {
        f64::from_bits(raw)
    };
    let mode = if f.kind.is_multiple_of(2) {
        (ctrl >> 22) & 3
    } else {
        3
    };
    let rounded = match mode {
        0 => value.round_ties_even(),
        1 => value.ceil(),
        2 => value.floor(),
        _ => value.trunc(),
    };
    let integer = rounded as i128;
    let limit = 1i128 << (size - 1);
    if integer < -limit || integer > limit - 1 {
        return (sentinel, idc | (1 << 8));
    }
    let result = if rounded == 0.0 {
        raw & sign
    } else if f.bits == 32 {
        (rounded as f32).to_bits() as u64
    } else {
        rounded.to_bits()
    };
    (result, idc | if value != rounded { 16 << 8 } else { 0 })
}
fn expected(
    source: u128,
    parent: u128,
    f: Form,
    ctrl: u32,
    afp: bool,
    suppressed: bool,
) -> (u128, u128, u32) {
    let mut result = if f.lanes.is_none() && afp && ctrl & 4 != 0 && !suppressed {
        parent
    } else {
        0
    };
    let mut trace = 0;
    let mut flags = 0;
    let mask = (1u128 << f.bits) - 1;
    for l in 0..f.lanes.unwrap_or(1) {
        let (out, event) = lane_oracle(((source >> (l * f.bits)) & mask) as u64, f, ctrl, afp);
        result = (result & !(mask << (l * f.bits))) | ((out as u128) << (l * f.bits));
        trace |= (event as u128) << (16 * l);
        flags |= (event & 255) as u32 | (event >> 8) as u32;
    }
    (result, trace, flags)
}
#[allow(clippy::too_many_arguments)] // Explicit operand, control and oracle cases.
fn check(
    f: Form,
    source: u128,
    ctrl: u32,
    afp: bool,
    suppressed: bool,
    alias: bool,
    authored: bool,
    replay: bool,
) {
    let mut e = env(source, ctrl, Some(afp), Some(suppressed));
    let parent = raw128(e.state.register(vector(u32::from(alias))).unwrap());
    let (out, trace, flags) = expected(source, parent, f, ctrl, afp, suppressed);
    let result = execute(&mut e, f, alias, authored, replay);
    assert!(result.completion.is_ok(), "{f:?} {:?}", result.completion);
    assert_eq!(
        e.state.register(vector(u32::from(alias))),
        Some(&bv(out, 128)),
        "{f:?} src={source:x} ctrl={ctrl:x} AFP={afp}"
    );
    assert_eq!(
        e.state.register(regmap::REG_FPSR),
        Some(&bv((0xa8000000u32 | flags).into(), 32)),
        "{f:?} src={source:x} ctrl={ctrl:x}"
    );
    assert_eq!(
        e.traces,
        vec![fp_round::RoundTrace::from_packed(trace, f.lanes.unwrap_or(1) as u8).unwrap()]
    );
    assert_eq!(e.queries, 1);
    assert_eq!(
        result.outcome.state_delta.registers.len(),
        1 + usize::from(flags != 0)
    );
}

fn samples(bits: u16, size: u32) -> Vec<u64> {
    let (frac, exp, bias) = if bits == 32 {
        (23, 8, 127)
    } else {
        (52, 11, 1023)
    };
    let sign = 1u64 << (bits - 1);
    let inf = ((1u64 << exp) - 1) << frac;
    let mut v = vec![
        0,
        1,
        (1 << frac) - 1,
        1 << frac,
        inf - 1,
        inf,
        inf | 1,
        inf | (1 << (frac - 1)),
        inf | (1 << (frac - 1)) | 77,
    ];
    for x in [0.25f64, 0.5, 0.75, 1.0, 1.5, 2.5, 3.5] {
        v.push(if bits == 32 {
            (x as f32).to_bits() as u64
        } else {
            x.to_bits()
        });
    }
    let bound = ((bias + size - 1) as u64) << frac;
    for delta in -5i64..=5 {
        v.push(bound.wrapping_add_signed(delta));
    }
    let limit = (1u128 << (size - 1)) as f64;
    for delta in [
        -2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0,
    ] {
        let x = limit + delta;
        v.push(if bits == 32 {
            (x as f32).to_bits() as u64
        } else {
            x.to_bits()
        });
    }
    let neg = v.iter().map(|x| x | sign).collect::<Vec<_>>();
    v.extend(neg);
    v.sort_unstable();
    v.dedup();
    v
}
sharded_tests!(signed_range_edges_nan_flush_and_guest_control_cross_product_matches_numeric_oracle;
    part_0, part_1, part_2, part_3,
);
fn signed_range_edges_nan_flush_and_guest_control_cross_product_matches_numeric_oracle(
    mut shard: shard::Shard,
) {
    for (bits, lanes) in SHAPES {
        for kind in 0..4 {
            let v = samples(bits, if kind < 2 { 32 } else { 64 });
            for (ordinal, raw) in v.iter().copied().enumerate() {
                if !shard.take() {
                    continue;
                }
                let source = (0..lanes.unwrap_or(1)).fold(0, |x, l| {
                    x | (v[(ordinal + l as usize) % v.len()] as u128) << (bits * l)
                });
                let source = if lanes.is_none() {
                    raw as u128 | 0x98765432_abcd1234_00000000_00000000
                } else {
                    source
                };
                for mode in 0..4 {
                    for options in [
                        0,
                        1,
                        2,
                        4,
                        7,
                        1 << 24,
                        1 << 25,
                        1 << 26,
                        (1 << 24) | 1,
                        (1 << 24) | 2,
                        (1 << 24) | 7,
                        (1 << 25) | 7,
                    ] {
                        for afp in [false, true] {
                            for authored in [false, true] {
                                check(
                                    Form { bits, lanes, kind },
                                    source,
                                    (mode << 22) | options,
                                    afp,
                                    ordinal % 3 == 0,
                                    ordinal % 2 == 0,
                                    authored,
                                    ordinal % 17 == 0 && mode == 0 && options == 7 && afp,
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
fn every_single_double_exponent_and_sign_covers_fractional_and_range_transitions() {
    for (bits, frac, exp_bits, lanes) in [(32, 23, 8, 4), (64, 52, 11, 2)] {
        for exp in 0..(1u64 << exp_bits) {
            for (ordinal, fraction) in [
                0,
                1,
                (1 << (frac - 1)) - 1,
                1 << (frac - 1),
                (1 << frac) - 1,
            ]
            .into_iter()
            .enumerate()
            {
                let raw = (exp << frac) | fraction;
                let source = (0..lanes).fold(0, |x, l| {
                    x | ((raw | if l % 2 == 0 { 0 } else { 1 << (bits - 1) }) as u128) << (bits * l)
                });
                for kind in 0..4 {
                    let ctrl = ((exp as u32 + ordinal as u32) % 4) << 22;
                    check(
                        Form {
                            bits,
                            lanes: Some(lanes),
                            kind,
                        },
                        source,
                        ctrl,
                        true,
                        false,
                        ordinal % 2 == 0,
                        false,
                        exp % 512 == 0 && ordinal == 0,
                    );
                }
            }
        }
    }
}
#[test]
fn fixed_known_results_distinguish_range_rounding_invalid_and_inexact() {
    // Values around the signed 32-bit boundary are exactly representable in D.
    for (kind, value, mode, result, flags) in [
        (0, 2147483647.5f64, 0, -2147483648.0f64, 1),
        (0, 2147483647.5, 2, 2147483647.0, 16),
        (0, -2147483648.25, 3, -2147483648.0, 16),
        (0, -2147483648.25, 2, -2147483648.0, 1),
        (1, -2147483648.25, 2, -2147483648.0, 16),
        (1, 1.5, 1, 1.0, 16),
        (2, 9223372036854775808.0, 0, -9223372036854775808.0, 1),
        (3, -9223372036854775808.0, 0, -9223372036854775808.0, 0),
    ] {
        for authored in [false, true] {
            let f = Form {
                bits: 64,
                lanes: None,
                kind,
            };
            let mut e = env(value.to_bits() as u128, mode << 22, None, None);
            let r = execute(&mut e, f, false, authored, true);
            assert!(r.completion.is_ok());
            assert_eq!(
                e.state.register(vector(0)),
                Some(&bv(result.to_bits() as u128, 128))
            );
            assert_eq!(
                e.state.register(regmap::REG_FPSR),
                Some(&bv((0xa8000000u32 | flags).into(), 32))
            );
        }
    }
}
#[test]
fn enabled_ioc_ixc_idc_precede_writes_and_guest_fpsr_survives_continuation() {
    for (bits, lanes) in SHAPES {
        let frac = if bits == 32 { 23 } else { 52 };
        let exp = if bits == 32 { 255 } else { 2047 };
        let half = if bits == 32 {
            0x3f000000
        } else {
            0x3fe0000000000000
        };
        for kind in 0..4 {
            for (raw, ctrl, flag) in [
                (exp << frac, 2, 1),
                ((exp << frac) | 1, 2, 1),
                ((exp << frac) | (1 << (frac - 1)), 2, 1),
                (half, 2, 16),
                (1, 1 << 24, 128),
            ] {
                for authored in [false, true] {
                    for trap_fpsr in [None, Some(0x98000000)] {
                        let f = Form { bits, lanes, kind };
                        let mut e = env(raw, ctrl | (flag << 8), Some(true), Some(false));
                        e.trap_fpsr = trap_fpsr;
                        let old = e.state.register(vector(0)).unwrap().clone();
                        let r = execute(&mut e, f, false, authored, true);
                        assert_eq!(r.completion.is_err(), trap_fpsr.is_none());
                        if let Some(fpsr) = trap_fpsr {
                            assert_eq!(
                                e.state.register(regmap::REG_FPSR),
                                Some(&bv(fpsr.into(), 32))
                            );
                        } else {
                            assert!(r.outcome.state_delta.registers.is_empty());
                            assert_eq!(e.state.register(vector(0)), Some(&old));
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn every_register_encoding_retains_shapes_and_exact_profile_admission() {
    for (bits, lanes) in SHAPES {
        for kind in 0..4 {
            for d in 0..32 {
                for n in 0..32 {
                    let f = Form { bits, lanes, kind };
                    let i = f.decode(d, n);
                    assert_eq!(i.vector_shape(), lanes.map(|l| (bits, l)));
                    assert!(decode::decoder_profile_supported(i.instruction()));
                }
            }
        }
    }
}
#[test]
fn missing_bindings_and_sticky_flags_preserve_architectural_state() {
    for (bits, lanes) in SHAPES {
        for kind in 0..4 {
            let f = Form { bits, lanes, kind };
            for (ctrl, afp, suppressed, fails) in [
                (0, None, None, false),
                (1, None, None, true),
                (2, None, None, true),
                (4, Some(false), None, false),
                (4, Some(true), None, lanes.is_none()),
                (7, Some(true), Some(true), false),
            ] {
                for authored in [false, true] {
                    let mut e = env(0, ctrl, afp, suppressed);
                    let old = e.state.register(vector(0)).unwrap().clone();
                    let r = execute(&mut e, f, false, authored, true);
                    assert_eq!(r.completion.is_err(), fails);
                    if fails {
                        assert!(r.outcome.state_delta.registers.is_empty());
                        assert_eq!(e.state.register(vector(0)), Some(&old));
                    }
                }
            }
            for authored in [false, true] {
                let mut e = env(1, 0, None, None);
                e.state
                    .set_register(regmap::REG_FPSR, bv(0xa800009f, 32))
                    .unwrap();
                let r = execute(&mut e, f, false, authored, true);
                assert!(r.completion.is_ok());
                assert_eq!(
                    e.state.register(regmap::REG_FPSR),
                    Some(&bv(0xa800009f, 32))
                );
                assert_eq!(r.outcome.state_delta.registers.len(), 1);
            }
        }
    }
}
#[test]
fn native_authored_portable_packages_and_explicit_partial_claims_agree() {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let unit = architectura_lang::compile_with_loader(
        "range-round.asem",
        include_str!("../../architectura/semantics/arm64/fp_range_round.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "range-round.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_range_round.asem"
            )),
        ),
    )
    .unwrap();
    let bytes =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&bytes, &ResourceLimits::STANDARD).unwrap();
    let canonical = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    for (bits, lanes) in SHAPES {
        for kind in 0..4 {
            let f = Form { bits, lanes, kind };
            let i = f.decode(0, 1);
            let index = decode::sem_index(i.instruction()).unwrap().get() as usize;
            let entry = &ARM64_SEMANTICS[index];
            assert_eq!(canonical(f.program(false)), canonical(f.program(true)));
            loaded
                .iter()
                .find(|p| p.route == entry.mnemonic)
                .unwrap()
                .program
                .verify_for_insn(&i, entry)
                .unwrap();
            let claim = architectura::arm64::coverage::audited_fidelity(entry);
            assert_eq!(
                claim.coverage,
                architectura_core::SemanticCoverage::MixedPartial
            );
            assert!(claim
                .reasons
                .contains(architectura_core::FidelityReasons::MISSING_ARCHITECTURAL_STATE));
            assert!(!claim
                .reasons
                .contains(architectura_core::FidelityReasons::MISSING_FLAG_DETAIL));
            let mut e = architectura::ir::RtlEmitter::new();
            let control = run(&mut e, &i, f.program(false));
            let fragment = e.finish(control);
            fragment.validate().unwrap();
            assert!(!fragment.nodes.iter().any(|n| matches!(
                n,
                architectura::ir::Node::FpBinOp { .. }
                    | architectura::ir::Node::FpFma { .. }
                    | architectura::ir::Node::FpFmaStatus { .. }
            )));
            assert!(fragment.nodes.iter().any(|n| matches!(n,architectura::ir::Node::WriteRegCond { reg,.. } if reg.id==regmap::REG_FPSR.id)));
        }
    }
}
