#[path = "fixtures/arm64_admission.rs"]
mod arm64_admission;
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

const NAMES: [&str; 7] = [
    "FRINTN", "FRINTA", "FRINTP", "FRINTM", "FRINTZ", "FRINTI", "FRINTX",
];
const SHAPES: [(u16, Option<u16>); 8] = [
    (16, None),
    (32, None),
    (64, None),
    (16, Some(4)),
    (16, Some(8)),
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
            [
                0x0e218800, 0x2e218800, 0x0ea18800, 0x0e219800, 0x0ea19800, 0x2ea19800, 0x2e219800,
            ][self.kind]
                | if self.bits == 16 {
                    0x580000
                } else if self.bits == 64 {
                    1 << 22
                } else {
                    0
                }
                | if lanes * self.bits == 128 { 1 << 30 } else { 0 }
        } else {
            [
                0x1e244000, 0x1e264000, 0x1e24c000, 0x1e254000, 0x1e25c000, 0x1e27c000, 0x1e274000,
            ][self.kind]
                | if self.bits == 16 {
                    3 << 22
                } else if self.bits == 64 {
                    1 << 22
                } else {
                    0
                }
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
                    "round.asem",
                    include_str!("../../architectura/semantics/arm64/fp_round.asem"),
                    &architectura_lang::RegisterEnv::new(),
                    &architectura_lang::FileLoader::new(
                        "round.asem",
                        std::path::Path::new(concat!(
                            env!("CARGO_MANIFEST_DIR"),
                            "/../architectura/semantics/arm64/fp_round.asem"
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

// Independent oracle uses exactly representable binary64 inputs and defined
// ceil/floor/trunc/tie rounding, rather than the program's encoding arithmetic.
fn lane_oracle(raw: u64, f: Form, ctrl: u32, afp: bool) -> (u64, u16) {
    let (frac, exp, bias) = match f.bits {
        16 => (10, 5, 15),
        32 => (23, 8, 127),
        _ => (52, 11, 1023),
    };
    let sign = 1u64 << (f.bits - 1);
    let magnitude = raw & (sign - 1);
    let exponent = magnitude >> frac;
    let fraction = magnitude & ((1 << frac) - 1);
    let ah = afp && ctrl & 2 != 0;
    if exponent == (1 << exp) - 1 {
        if fraction == 0 {
            return (raw, 0);
        }
        let quiet = 1u64 << (frac - 1);
        let out = if ctrl & (1 << 25) != 0 {
            (((1 << exp) - 1) << frac) | quiet | if ah { sign } else { 0 }
        } else {
            raw | quiet
        };
        return (out, if fraction & quiet == 0 { 1 << 8 } else { 0 });
    }
    let subnormal = exponent == 0 && fraction != 0;
    let fz = ctrl & (1 << 24) != 0 && !ah;
    let flush = if f.bits == 16 {
        ctrl & (1 << 19) != 0
    } else {
        fz || (afp && ctrl & 1 != 0)
    };
    let idc = if f.bits != 16 && subnormal && fz {
        128
    } else {
        0
    };
    if subnormal && flush {
        return (raw & sign, idc);
    }
    let value = match f.bits {
        16 => {
            let significand = fraction + if exponent == 0 { 0 } else { 1 << frac };
            let e = (if exponent == 0 { 1 } else { exponent }) as i32 - bias - frac;
            let x = significand as f64 * 2f64.powi(e);
            if raw & sign != 0 {
                -x
            } else {
                x
            }
        }
        32 => f32::from_bits(raw as u32) as f64,
        _ => f64::from_bits(raw),
    };
    let mode = match f.kind {
        0 => 0,
        1 => 4,
        2 => 1,
        3 => 2,
        4 => 3,
        _ => (ctrl >> 22) & 3,
    };
    let rounded = match mode {
        0 => value.round_ties_even(),
        1 => value.ceil(),
        2 => value.floor(),
        3 => value.trunc(),
        _ => value.round(),
    };
    let result = if rounded == 0.0 {
        raw & sign
    } else {
        match f.bits {
            16 => {
                let n = rounded.abs() as u64;
                let e = 63 - n.leading_zeros() as u64;
                let sig = if e <= 10 {
                    n << (10 - e)
                } else {
                    n >> (e - 10)
                };
                ((e + 15) << 10) | (sig & 1023) | if rounded < 0.0 { sign } else { 0 }
            }
            32 => (rounded as f32).to_bits() as u64,
            _ => rounded.to_bits(),
        }
    };
    (
        result,
        idc | if f.kind == 6 && value != rounded {
            16 << 8
        } else {
            0
        },
    )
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
        Some(&bv((0xa8000000 | flags).into(), 32)),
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
sharded_tests!(every_half_encoding_matches_independent_numeric_oracle_for_all_seven_modes;
    part_0, part_1, part_2, part_3,
);
fn every_half_encoding_matches_independent_numeric_oracle_for_all_seven_modes(
    mut shard: shard::Shard,
) {
    for kind in 0..7 {
        for start in (0..65536u32).step_by(8) {
            if !shard.take() {
                continue;
            }
            let source = (0..8).fold(0, |v, i| v | ((start + i) as u128) << (16 * i));
            let ctrl = ((start / 8) % 4) << 22 | if start & 16 != 0 { 2 | (1 << 26) } else { 0 };
            for authored in [false, true] {
                check(
                    Form {
                        bits: 16,
                        lanes: Some(8),
                        kind,
                    },
                    source,
                    ctrl,
                    true,
                    false,
                    start & 8 != 0,
                    authored,
                    start % 8192 == 0,
                );
            }
        }
    }
}
sharded_tests!(shapes_controls_nan_flush_ties_alias_and_parent_merging_cross_product;
    part_0, part_1, part_2, part_3,
);
fn shapes_controls_nan_flush_ties_alias_and_parent_merging_cross_product(mut shard: shard::Shard) {
    for (bits, lanes) in SHAPES {
        let (frac, exp, bias) = match bits {
            16 => (10, 5, 15),
            32 => (23, 8, 127),
            _ => (52, 11, 1023),
        };
        let inf = ((1u64 << exp) - 1) << frac;
        let sign = 1u64 << (bits - 1);
        let one = (bias as u64) << frac;
        let half = ((bias - 1) as u64) << frac;
        let samples = [
            0,
            sign,
            1,
            sign | 1,
            (1 << frac) - 1,
            1 << frac,
            half - 1,
            half,
            half + 1,
            one - 1,
            one,
            one + 1,
            one + (1 << (frac - 1)),
            one + (1 << (frac - 1)) + (1 << frac),
            inf - 1,
            inf,
            sign | inf,
            inf | 1,
            sign | inf | 7,
            inf | (1 << (frac - 1)) | 31,
            sign | inf | (1 << (frac - 1)) | 31,
        ];
        for kind in 0..7 {
            for (ordinal, raw) in samples.into_iter().enumerate() {
                if !shard.take() {
                    continue;
                }
                let source = (0..lanes.unwrap_or(1)).fold(0, |v, l| {
                    v | ((if lanes.is_none() {
                        raw
                    } else {
                        samples[(ordinal + l as usize) % samples.len()]
                    }) as u128)
                        << (l * bits)
                });
                for mode in 0..4 {
                    for options in [
                        0,
                        1,
                        2,
                        4,
                        7,
                        1 << 19,
                        1 << 24,
                        1 << 25,
                        1 << 26,
                        (1 << 24) | 1,
                        (1 << 24) | 2,
                        (1 << 24) | 7,
                        (1 << 19) | (1 << 25) | 7,
                    ] {
                        let ctrl = (mode << 22) | options;
                        for afp in [false, true] {
                            for authored in [false, true] {
                                check(
                                    Form { bits, lanes, kind },
                                    source,
                                    ctrl,
                                    afp,
                                    ordinal % 3 == 0,
                                    ordinal % 2 == 0,
                                    authored,
                                    // Direct execution covers the full cross-product.
                                    // Sample replay across each shape/program and both
                                    // alias/merge paths; the exponent and exception tests
                                    // separately replay every rounding mode and flag stage.
                                    ordinal % 11 == 0
                                        && mode == (ordinal % 4) as u32
                                        && options == 7
                                        && afp,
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
fn enabled_exception_stages_fail_before_writes_and_guest_accumulation_is_preserved() {
    for (bits, lanes) in SHAPES {
        let frac = match bits {
            16 => 10,
            32 => 23,
            _ => 52,
        };
        let exponent = match bits {
            16 => 31,
            32 => 255,
            _ => 2047,
        };
        for (kind, source, control, flag) in [
            (6, ((exponent as u64) << frac) | 1, 2, 1),
            (
                6,
                (if bits == 16 {
                    14
                } else if bits == 32 {
                    126
                } else {
                    1022
                }) << frac,
                2,
                16,
            ),
            (0, 1, 1 << 24, 128),
        ] {
            if flag == 128 && bits == 16 {
                continue;
            }
            for authored in [false, true] {
                for replay in [false, true] {
                    for trap_fpsr in [None, Some(0x98000000)] {
                        let f = Form { bits, lanes, kind };
                        let mut e = env(
                            source as u128,
                            control | (flag << 8),
                            Some(true),
                            Some(false),
                        );
                        e.trap_fpsr = trap_fpsr;
                        let old = e.state.register(vector(0)).unwrap().clone();
                        let r = execute(&mut e, f, false, authored, replay);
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
fn missing_guest_controls_fail_before_all_architectural_writes() {
    for (bits, lanes) in SHAPES {
        for (ctrl, afp, suppressed, fails) in [
            (0, None, None, false),
            (1, None, None, bits != 16),
            (2, None, None, true),
            (4, Some(false), None, false),
            (4, Some(true), None, lanes.is_none()),
            (7, Some(true), Some(true), false),
        ] {
            for kind in 0..7 {
                for authored in [false, true] {
                    let f = Form { bits, lanes, kind };
                    let mut e = env(0, ctrl, afp, suppressed);
                    let old = e.state.register(vector(0)).unwrap().clone();
                    let r = execute(&mut e, f, false, authored, true);
                    assert_eq!(r.completion.is_err(), fails, "{f:?} ctrl={ctrl}");
                    if fails {
                        assert!(r.outcome.state_delta.registers.is_empty());
                        assert_eq!(e.state.register(vector(0)), Some(&old));
                    }
                }
            }
        }
    }
}
#[test]
fn every_register_encoding_retains_shapes_and_profile_admission() {
    for (bits, lanes) in SHAPES {
        for kind in 0..7 {
            let f = Form { bits, lanes, kind };
            for d in 0..32 {
                for n in 0..32 {
                    let i = f.decode(d, n);
                    assert_eq!(i.vector_shape(), lanes.map(|l| (bits, l)));
                    assert!(decode::decoder_profile_supported(i.instruction()));
                }
            }
        }
    }
    // LLVM MC 21: SVE FRINTN/FRINTX and scalar H FADD/FSQRT.
    for raw in [0x6580a020u32, 0x65c6a440, 0x1ee22820, 0x1ee1c020] {
        let i = Farm64Decoder
            .decode(&raw.to_le_bytes(), 0x1000, &context())
            .unwrap()
            .instruction;
        arm64_admission::assert_admitted(&i);
    }
}

sharded_tests!(all_single_double_exponents_and_signs_cover_integral_transition_and_carries;
    part_0, part_1,
);
fn all_single_double_exponents_and_signs_cover_integral_transition_and_carries(
    mut shard: shard::Shard,
) {
    for (bits, frac, exp_bits, lanes) in [(32, 23, 8, 4), (64, 52, 11, 2)] {
        let sign = 1u64 << (bits - 1);
        let mask = (1u64 << frac) - 1;
        for exp in 0..(1u64 << exp_bits) {
            if !shard.take() {
                continue;
            }
            for (ordinal, fraction) in [
                0,
                1,
                (1 << (frac - 1)) - 1,
                1 << (frac - 1),
                (1 << (frac - 1)) + 1,
                mask,
            ]
            .into_iter()
            .enumerate()
            {
                let raw = (exp << frac) | fraction;
                let source = (0..lanes).fold(0, |v, l| {
                    v | ((raw | if l % 2 != 0 { sign } else { 0 }) as u128) << (bits * l)
                });
                for kind in [(exp as usize + ordinal) % 6, 6] {
                    for mode in 0..4 {
                        check(
                            Form {
                                bits,
                                lanes: Some(lanes),
                                kind,
                            },
                            source,
                            mode << 22,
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
}

#[test]
fn preexisting_sticky_flags_avoid_writes_and_h_ignores_fiz_ahp() {
    for (bits, lanes) in SHAPES {
        for kind in 0..7 {
            let f = Form { bits, lanes, kind };
            for authored in [false, true] {
                let mut e = env(1, 0, None, None);
                e.state
                    .set_register(regmap::REG_FPSR, bv(0xa800009f, 32))
                    .unwrap();
                let result = execute(&mut e, f, false, authored, true);
                assert!(result.completion.is_ok());
                assert_eq!(
                    e.state.register(regmap::REG_FPSR),
                    Some(&bv(0xa800009f, 32))
                );
                assert_eq!(result.outcome.state_delta.registers.len(), 1);
            }
        }
    }
    // H FIZ and AHP must have no effect without even requiring an AFP binding.
    for ctrl in [0, 1, 1 << 26, (1 << 26) | 1] {
        let f = Form {
            bits: 16,
            lanes: None,
            kind: 2,
        };
        let mut e = env(1, ctrl, None, None);
        let result = execute(&mut e, f, false, false, true);
        assert!(result.completion.is_ok());
        assert_eq!(e.state.register(vector(0)), Some(&bv(0x3c00, 128)));
    }
}
#[test]
fn native_authored_portable_packages_and_explicit_partial_claims_agree() {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let unit = architectura_lang::compile_with_loader(
        "round.asem",
        include_str!("../../architectura/semantics/arm64/fp_round.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "round.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_round.asem"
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
        for kind in 0..7 {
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
