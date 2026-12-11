//! Value/parent-state oracles for the modeled part of reciprocal semantics.
//! FPSR/trap handling is an explicit no-effect or injected-failure fixture.
#[path = "fixtures/arm64_admission.rs"]
mod arm64_admission;
use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    RegisterEnvironment,
};
use architectura_core::{
    vm, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    OperandView, RegisterDesc, RegisterWritePolicy, ResourceLimits, RoundMode, SemProgram,
};
use std::sync::OnceLock;

#[macro_use]
#[path = "support/shard.rs"]
mod shard;
#[path = "fixtures/arm64_estimate_cases.rs"]
mod estimate_fixtures;
#[path = "fixtures/arm64_reciprocal_cases.rs"]
mod fixtures;
#[path = "fixtures/arm64_refinement_status_cases.rs"]
mod refinement_status_fixtures;
#[path = "fixtures/arm64_rsqrts_cases.rs"]
mod rsqrts_fixtures;
#[path = "fixtures/arm64_fp_status_cases.rs"]
mod status_fixtures;

fn vector(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + cid, regmap::ARCH, bits)
}
fn bv(raw: u128, bits: u16) -> BitVector {
    BitVector::from_u128(raw, bits).unwrap()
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
    estimate: bool,
    exponent: bool,
    sqrt: bool,
    bits: u16,
    lanes: Option<u16>,
}
impl Form {
    fn row(self) -> usize {
        if self.estimate {
            if self.sqrt {
                513
            } else {
                512
            }
        } else if self.exponent {
            509
        } else if self.sqrt {
            511
        } else {
            510
        }
    }
    fn word(self, d: u32, n: u32, m: u32) -> u32 {
        if self.estimate {
            let base = if self.lanes.is_some() {
                0x0ea1_d800
            } else {
                0x5ea1_d800
            };
            return base
                | (if self.sqrt { 1 << 29 } else { 0 })
                | u32::from(self.bits == 64) << 22
                | (if self.lanes == Some(4) || self.lanes == Some(2) && self.bits == 64 {
                    1 << 30
                } else {
                    0
                })
                | n << 5
                | d;
        }
        let base = if self.exponent {
            0x5ea1_f800
        } else if self.lanes.is_some() {
            0x0e20_fc00
        } else {
            0x5e20_fc00
        };
        base | (if self.sqrt { 1 << 23 } else { 0 })
            | u32::from(self.bits == 64) << 22
            | (if self.lanes == Some(4) || self.lanes == Some(2) && self.bits == 64 {
                1 << 30
            } else {
                0
            })
            | (if self.exponent { 0 } else { m << 16 })
            | n << 5
            | d
    }
    fn decode(self, d: u32, n: u32, m: u32) -> FarmInsn {
        Farm64Decoder
            .decode(&self.word(d, n, m).to_le_bytes(), 0x1000, &context())
            .unwrap()
            .instruction
    }
    fn native(self) -> &'static SemProgram {
        if self.estimate {
            if self.sqrt {
                &programs::FRSQRTE
            } else {
                &programs::FRECPE
            }
        } else if self.exponent {
            &programs::FRECPX
        } else if self.sqrt {
            &programs::FRSQRTS
        } else {
            &programs::FRECPS
        }
    }
    fn authored(self) -> &'static SemProgram {
        if self.estimate {
            static EST: OnceLock<Vec<SemProgram>> = OnceLock::new();
            return &EST.get_or_init(|| {
                let unit = Box::leak(Box::new(
                    architectura_lang::compile_with_loader(
                        "estimates.asem",
                        include_str!("../../architectura/semantics/arm64/fp_estimates.asem"),
                        &architectura_lang::RegisterEnv::new(),
                        &architectura_lang::FileLoader::new(
                            "estimates.asem",
                            std::path::Path::new(concat!(
                                env!("CARGO_MANIFEST_DIR"),
                                "/../architectura/semantics/arm64/fp_estimates.asem"
                            )),
                        ),
                    )
                    .unwrap_or_else(|d| panic!("{}", d.render())),
                ));
                ["FRECPE", "FRSQRTE"]
                    .into_iter()
                    .map(|route| {
                        unit.programs
                            .iter()
                            .find(|p| p.route == route)
                            .unwrap()
                            .program
                            .as_program()
                    })
                    .collect()
            })[usize::from(self.sqrt)];
        }
        static PROGRAMS: OnceLock<Vec<SemProgram>> = OnceLock::new();
        &PROGRAMS.get_or_init(|| {
            let unit = Box::leak(Box::new(
                architectura_lang::compile_with_loader(
                    "reciprocal.asem",
                    include_str!("../../architectura/semantics/arm64/fp_reciprocal.asem"),
                    &architectura_lang::RegisterEnv::new(),
                    &architectura_lang::FileLoader::new(
                        "reciprocal.asem",
                        std::path::Path::new(concat!(
                            env!("CARGO_MANIFEST_DIR"),
                            "/../architectura/semantics/arm64/fp_reciprocal.asem"
                        )),
                    ),
                )
                .unwrap_or_else(|d| panic!("{}", d.render())),
            ));
            ["FRECPX", "FRECPS", "FRSQRTS"]
                .into_iter()
                .map(|route| {
                    unit.programs
                        .iter()
                        .find(|p| p.route == route)
                        .unwrap()
                        .program
                        .as_program()
                })
                .collect()
        })[if self.exponent {
            0
        } else if self.sqrt {
            2
        } else {
            1
        }]
    }
}
const FORMS: [Form; 7] = [
    Form {
        estimate: false,
        exponent: true,
        sqrt: false,
        bits: 32,
        lanes: None,
    },
    Form {
        estimate: false,
        exponent: true,
        sqrt: false,
        bits: 64,
        lanes: None,
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: false,
        bits: 32,
        lanes: None,
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: false,
        bits: 64,
        lanes: None,
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: false,
        bits: 32,
        lanes: Some(2),
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: false,
        bits: 32,
        lanes: Some(4),
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: false,
        bits: 64,
        lanes: Some(2),
    },
];
const RSQRT_FORMS: [Form; 5] = [
    Form {
        estimate: false,
        exponent: false,
        sqrt: true,
        bits: 32,
        lanes: None,
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: true,
        bits: 64,
        lanes: None,
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: true,
        bits: 32,
        lanes: Some(2),
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: true,
        bits: 32,
        lanes: Some(4),
    },
    Form {
        estimate: false,
        exponent: false,
        sqrt: true,
        bits: 64,
        lanes: Some(2),
    },
];

const ESTIMATE_FORMS: [Form; 10] = [
    Form {
        estimate: true,
        exponent: false,
        sqrt: false,
        bits: 32,
        lanes: None,
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: false,
        bits: 64,
        lanes: None,
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: false,
        bits: 32,
        lanes: Some(2),
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: false,
        bits: 32,
        lanes: Some(4),
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: false,
        bits: 64,
        lanes: Some(2),
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: true,
        bits: 32,
        lanes: None,
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: true,
        bits: 64,
        lanes: None,
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: true,
        bits: 32,
        lanes: Some(2),
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: true,
        bits: 32,
        lanes: Some(4),
    },
    Form {
        estimate: true,
        exponent: false,
        sqrt: true,
        bits: 64,
        lanes: Some(2),
    },
];

struct Environment {
    state: ConcreteEnvironment,
    control: u32,
    markers: usize,
    fail_marker: bool,
    rpres: Option<bool>,
    queries: usize,
    traces: Vec<u128>,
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
        a: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &BitVector,
        v: &BitVector,
        r: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.store_memory(a, v, r)
    }
}
impl ChoiceEnvironment for Environment {
    fn choose(&mut self, _: ChoiceSpec, _: ChoiceContext) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported("choice", "not used"))
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if i.descriptor.identity.name.as_str()
            == architectura::arm64::fp_estimate::PRECISION_QUERY_ID
        {
            self.queries += 1;
            assert_eq!(i.arguments.len(), 1);
            assert_eq!(i.arguments[0].bits(), 1);
            assert_eq!(i.descriptor.outputs.len(), 1);
            assert!(i.descriptor.registers.is_empty());
            let increased = architectura::arm64::fp_estimate::increased_precision(
                i.arguments[0].low_u64() != 0,
                self.rpres,
            )
            .map_err(|error| EnvironmentError::unsupported("FEAT_RPRES", error.to_string()))?;
            return Ok(vec![bv(u128::from(increased), 1)]);
        }
        if i.descriptor.identity.name.as_str() == architectura::arm64::fp_round::CONTROL_QUERY_ID {
            // The fixtures model FEAT_AFP outside streaming mode: NEP merges.
            assert_eq!(i.arguments.len(), 1);
            let fpcr = i.arguments[0].low_u64() as u32;
            assert_eq!(fpcr, self.control);
            let controls =
                architectura::arm64::fp_round::controls(fpcr, Some(true), Some(false)).unwrap();
            return Ok(vec![bv(u128::from(controls), 3)]);
        }
        assert!(matches!(
            i.descriptor.identity.name.as_str(),
            "aarch64.frecpx.effects"
                | "aarch64.frecps.effects"
                | "aarch64.frsqrts.effects"
                | "aarch64.frecpe.effects"
                | "aarch64.frsqrte.effects"
        ));
        assert!(i.descriptor.outputs.is_empty());
        assert_eq!(i.descriptor.registers.len(), 2);
        self.markers += 1;
        if self.fail_marker {
            return Err(EnvironmentError::failure("FP state", "injected trap"));
        }
        let refinement = matches!(
            i.descriptor.identity.name.as_str(),
            "aarch64.frecps.effects" | "aarch64.frsqrts.effects"
        );
        if refinement
            || matches!(
                i.descriptor.identity.name.as_str(),
                "aarch64.frecpx.effects" | "aarch64.frecpe.effects" | "aarch64.frsqrte.effects"
            )
        {
            use architectura::arm64::fp_exception::{
                ExceptionTrace, RefinementTrace, TRACE_REVISION,
            };
            assert_eq!(i.descriptor.identity.revision, TRACE_REVISION);
            assert_eq!(i.arguments.len(), if refinement { 3 } else { 2 });
            let argument = i.arguments.last().unwrap();
            let packed = argument.low_u64() as u128
                | (argument.limbs().get(1).copied().unwrap_or(0) as u128) << 64;
            self.traces.push(packed);
            let old = self.state.register(regmap::REG_FPSR).unwrap().low_u64() as u32;
            let result = if refinement {
                RefinementTrace::from_packed(packed, (argument.bits() / 32) as u8)
                    .unwrap()
                    .accumulate_untrapped(self.control, old)
                    .map_err(|e| e.to_string())
            } else {
                ExceptionTrace::from_packed(packed, (argument.bits() / 32) as u8)
                    .unwrap()
                    .accumulate_untrapped(self.control, old)
                    .map_err(|e| e.to_string())
            };
            if let Err(error) = result {
                if let Some(fpsr) = self.trap_fpsr {
                    self.state
                        .set_register(regmap::REG_FPSR, bv(u128::from(fpsr), 32))
                        .unwrap();
                } else {
                    return Err(EnvironmentError::unsupported(
                        "guest FP trap policy",
                        error.to_string(),
                    ));
                }
            }
        }
        Ok(vec![])
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, r: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        self.evaluate_fp_with_status(r).map(|(value, _)| value)
    }
    fn evaluate_fp_with_status(
        &mut self,
        r: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        use architectura::reference::softfloat::{
            self, FloatFormat, FmaSigns, FpControl, NanPropagation, Rounding, SubnormalPolicy,
        };
        let FloatingPointRequest::FusedMultiplyAdd {
            left,
            right,
            addend,
            bits,
            round,
        } = r
        else {
            panic!("unexpected FP primitive {r:?}")
        };
        let inf = if *bits == 32 {
            0x7f80_0000
        } else {
            0x7ff0_0000_0000_0000
        };
        let mag = if *bits == 32 {
            0x7fff_ffff
        } else {
            0x7fff_ffff_ffff_ffff
        };
        // NaNs and infinities belong to the bit graph, never these two FMAs.
        assert!(left.low_u64() & mag < inf);
        assert!(right.low_u64() & mag < inf);
        let resolved = if *round == RoundMode::Dynamic {
            [
                RoundMode::Nearest,
                RoundMode::Up,
                RoundMode::Down,
                RoundMode::Zero,
            ][((self.state.register(regmap::REG_FPCR).unwrap().low_u64() >> 22) & 3) as usize]
        } else {
            *round
        };
        let control = FpControl {
            round: Rounding::try_from(resolved).unwrap(),
            subnormal: SubnormalPolicy::IEEE,
            nan: NanPropagation::IN_ORDER,
        };
        let (result, flags) = softfloat::fused_multiply_add(
            FloatFormat::for_width(*bits).unwrap(),
            left.low_u64(),
            right.low_u64(),
            addend.low_u64(),
            FmaSigns::ADD,
            control,
        );
        Ok((bv(u128::from(result), *bits), flags.bits()))
    }
}
fn environment(values: [u128; 3], control: u32, fail_marker: bool) -> Environment {
    let mut state = ConcreteEnvironment::new();
    for (cid, raw) in values.into_iter().enumerate().chain(std::iter::once((
        31,
        0xdead_beef_0123_4567_89ab_cdef_cafe_babe,
    ))) {
        for bits in [32, 64, 128] {
            state
                .set_register(
                    vector(cid as u32, bits),
                    bv(
                        raw & if bits == 128 {
                            u128::MAX
                        } else {
                            (1u128 << bits) - 1
                        },
                        bits,
                    ),
                )
                .unwrap();
        }
    }
    state
        .set_register(
            regmap::system(regmap::FPCR, 32),
            bv(u128::from(control), 32),
        )
        .unwrap();
    state
        .set_register(regmap::system(regmap::FPSR, 32), bv(0x0800_009f, 32))
        .unwrap();
    state
        .set_register(regmap::gpr(0, 64), bv(0xdead_beef, 64))
        .unwrap();
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        state
            .set_register(regmap::flag(cid), bv(u128::from(cid & 1), 1))
            .unwrap();
    }
    Environment {
        state,
        control,
        markers: 0,
        fail_marker,
        rpres: None,
        queries: 0,
        traces: Vec::new(),
        trap_fpsr: None,
    }
}
fn run<E: IrEmitter>(
    emitter: &mut E,
    insn: &FarmInsn,
    program: &SemProgram,
) -> architectura_core::SemanticControl<E::Value> {
    let entry = &ARM64_SEMANTICS[decode::sem_index(insn.instruction()).unwrap().get() as usize];
    vm::run(
        program,
        &mut LiftCtx {
            emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        insn,
        entry,
    )
    .unwrap()
}
fn execute(
    env: &mut Environment,
    insn: &FarmInsn,
    program: &SemProgram,
    replay: bool,
) -> ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let control = if replay {
        let mut rtl = architectura::ir::RtlEmitter::new();
        let control = run(&mut rtl, insn, program);
        let mut fragment = rtl.finish(control);
        fragment.validate().unwrap();
        fragment
            .optimize(architectura::ir::OptimizeConfig::default())
            .unwrap();
        fragment
            .replay_with_values(&mut emitter)
            .unwrap()
            .into_control()
    } else {
        run(&mut emitter, insn, program)
    };
    emitter.finish_vm(Ok(control))
}
#[allow(clippy::too_many_arguments)] // Explicit operand, control and oracle cases.
fn check(
    form: Form,
    a: u64,
    b: u64,
    expected: u64,
    control: u32,
    ordinal: usize,
    replay: bool,
    authored: bool,
) {
    check_bound(
        form, a, b, expected, control, ordinal, replay, authored, None,
    );
}
#[allow(clippy::too_many_arguments)] // Explicit operand, control and oracle cases.
fn check_bound(
    form: Form,
    a: u64,
    b: u64,
    expected: u64,
    control: u32,
    ordinal: usize,
    replay: bool,
    authored: bool,
    rpres: Option<bool>,
) {
    let mask = if form.bits == 32 {
        u32::MAX as u128
    } else {
        u64::MAX as u128
    };
    let pack = |x: u64| {
        (0..form.lanes.unwrap_or(1)).fold(0u128, |v, l| v | u128::from(x) << (l * form.bits))
    };
    let mut values = [
        0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
        0xa5a5_1234_89ab_cdef_0123_4567_89ab_cdef,
        0x9696_dead_beef_cafe_f0f0_1111_2222_3333,
    ];
    let active = (1u128
        .checked_shl(u32::from(form.bits * form.lanes.unwrap_or(1)))
        .unwrap_or(0))
    .wrapping_sub(1);
    values[1] = (values[1] & !active) | pack(a);
    values[2] = (values[2] & !active) | pack(b);
    let d = (ordinal % 3) as u32;
    let n = 1;
    let m = 2;
    let parent = if form.exponent || form.estimate {
        values[d as usize]
    } else {
        values[n as usize]
    };
    let want = if form.lanes.is_none() && control & 4 != 0 {
        (parent & !mask) | u128::from(expected)
    } else {
        pack(expected)
    };
    let mut env = environment(values, control, false);
    env.rpres = rpres;
    let insn = form.decode(d, n, m);
    let outcome = execute(
        &mut env,
        &insn,
        if authored {
            form.authored()
        } else {
            form.native()
        },
        replay,
    );
    assert!(
        matches!(outcome.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        outcome.completion
    );
    assert_eq!(
        env.state.register(vector(d, 128)),
        Some(&bv(want, 128)),
        "{form:?} a={a:016x} b={b:016x} ctrl={control:08x} ordinal={ordinal} replay={replay}"
    );
    for cid in 0..3 {
        if cid != d {
            assert_eq!(
                env.state.register(vector(cid, 128)),
                Some(&bv(values[cid as usize], 128))
            );
        }
    }
    assert_eq!(env.markers, 1);
    assert_eq!(env.queries, usize::from(form.estimate && form.bits == 32));
    assert_eq!(outcome.outcome.state_delta.registers.len(), 1);
    assert!(outcome.outcome.state_delta.memory.is_empty());
    assert_eq!(
        env.state.register(vector(31, 128)),
        Some(&bv(0xdead_beef_0123_4567_89ab_cdef_cafe_babe, 128))
    );
    assert_eq!(
        env.state.register(regmap::system(regmap::FPCR, 32)),
        Some(&bv(u128::from(control), 32))
    );
    assert_eq!(
        env.state.register(regmap::system(regmap::FPSR, 32)),
        Some(&bv(0x0800_009f, 32))
    );
    assert_eq!(
        env.state.register(regmap::gpr(0, 64)),
        Some(&bv(0xdead_beef, 64))
    );
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        assert_eq!(
            env.state.register(regmap::flag(cid)),
            Some(&bv(u128::from(cid & 1), 1))
        );
    }
}
fn px(raw: u64, bits: u16, control: u32) -> u64 {
    let (f, e) = if bits == 32 { (23, 8) } else { (52, 11) };
    let sign = raw & (1u64 << (bits - 1));
    let exp = (raw >> f) & ((1 << e) - 1);
    let fraction = raw & ((1u64 << f) - 1);
    if exp == (1 << e) - 1 && fraction != 0 {
        if control & (1 << 25) != 0 {
            ((1u64 << e) - 1) << f
                | 1u64 << (f - 1)
                | if control & 2 != 0 {
                    1u64 << (bits - 1)
                } else {
                    0
                }
        } else {
            raw | 1u64 << (f - 1)
        }
    } else {
        sign | (if exp == 0 {
            (1u64 << e) - 2
        } else {
            ((1u64 << e) - 1) ^ exp
        }) << f
    }
}
#[test]
fn reciprocal_all_register_forms_and_optional_boundaries_are_correct() {
    let ctx = context();
    for form in FORMS.into_iter().chain(RSQRT_FORMS).chain(ESTIMATE_FORMS) {
        for d in 0..32 {
            for n in 0..32 {
                for m in 0..if form.exponent || form.estimate {
                    1
                } else {
                    32
                } {
                    let insn = Farm64Decoder
                        .decode(&form.word(d, n, m).to_le_bytes(), 0x1000, &ctx)
                        .unwrap()
                        .instruction;
                    assert_eq!(
                        decode::sem_index(insn.instruction()).unwrap().get() as usize,
                        form.row()
                    );
                    assert_eq!(insn.vector_shape(), form.lanes.map(|l| (form.bits, l)));
                    assert_eq!(
                        insn.operand_count(),
                        if form.exponent || form.estimate { 2 } else { 3 }
                    );
                    for (i, cid) in [(0, d), (1, n), (2, m)] {
                        if i < insn.operand_count() {
                            assert_eq!(
                                insn.operand(i),
                                OperandView::Register(vector(
                                    cid,
                                    if form.lanes.is_some() { 128 } else { form.bits }
                                ))
                            );
                        }
                    }
                }
            }
        }
    }
    for raw in [
        0x5ef9_f800u32,
        0x5ef9_d800,
        0x7ef9_d800,
        0x0ef9_d800,
        0x4ef9_d800,
        0x2ef9_d800,
        0x6ef9_d800,
        0x5e40_3c00,
        0x0e40_3c00,
        0x4e40_3c00,
        0x5ec0_3c00,
        0x0ec0_3c00,
        0x4ec0_3c00,
    ] {
        let insn = Farm64Decoder
            .decode(&raw.to_le_bytes(), 0x1000, &ctx)
            .unwrap()
            .instruction;
        arm64_admission::assert_admitted(&insn);
    }
}
#[test]
fn frecpx_exhausts_exponent_classes_signs_payloads_and_scalar_merge() {
    for bits in [32, 64] {
        let (f, e) = if bits == 32 { (23, 8) } else { (52, 11) };
        for exp in 0..1u64 << e {
            for sign in [0, 1u64 << (bits - 1)] {
                for frac in [0, 1, 1u64 << (f - 1), (1u64 << f) - 1] {
                    let raw = sign | exp << f | frac;
                    for mode in 0..4 {
                        let ctrl = (u32::from(mode & 1 != 0) << 1)
                            | (u32::from(mode & 2 != 0) << 25)
                            | if exp & 1 != 0 { 4 } else { 0 };
                        let form = Form {
                            estimate: false,
                            exponent: true,
                            sqrt: false,
                            bits,
                            lanes: None,
                        };
                        let expected = px(raw, bits, ctrl);
                        check(
                            form,
                            raw,
                            0,
                            expected,
                            ctrl,
                            (exp as usize + mode) % 3,
                            false,
                            false,
                        );
                        if exp % 127 == 0 {
                            check(form, raw, 0, expected, ctrl, mode, true, true);
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn frecps_exact_rational_fixtures_prove_single_rounding_and_directed_modes() {
    for (ordinal, &(bits, a, b, expected)) in fixtures::FINITE_CASES.iter().enumerate() {
        let forms: Vec<_> = FORMS
            .into_iter()
            .filter(|f| !f.exponent && f.bits == bits)
            .collect();
        for mode in 0..4 {
            let ctrl = ((mode as u32) << 22) | if ordinal & 1 != 0 { 4 } else { 0 };
            let form = forms[(ordinal + mode) % forms.len()];
            for authored in [false, true] {
                check(form, a, b, expected[mode], ctrl, ordinal, false, authored);
            }
            if ordinal % 17 == 0 {
                check(form, a, b, expected[mode], ctrl, ordinal, true, false);
            }
        }
    }
}
#[test]
fn frecps_nan_priorities_signed_zero_infinity_and_flush_controls_match_arm_rules() {
    for (ordinal, &(bits, a, b, control, expected)) in fixtures::SPECIAL_CASES.iter().enumerate() {
        let forms: Vec<_> = FORMS
            .into_iter()
            .filter(|f| !f.exponent && f.bits == bits)
            .collect();
        for mode in 0..4 {
            let ctrl = control | ((mode as u32) << 22) | if ordinal & 1 != 0 { 4 } else { 0 };
            check(
                forms[(ordinal + mode) % forms.len()],
                a,
                b,
                expected[mode],
                ctrl,
                ordinal,
                false,
                false,
            );
            if ordinal % 127 == 0 {
                check(
                    forms[(ordinal + mode) % forms.len()],
                    a,
                    b,
                    expected[mode],
                    ctrl,
                    ordinal,
                    true,
                    true,
                );
            }
        }
    }
}
#[test]
fn reciprocal_state_failure_precedes_every_destination_write() {
    for form in FORMS.into_iter().chain(RSQRT_FORMS).chain(ESTIMATE_FORMS) {
        for replay in [false, true] {
            for authored in [false, true] {
                let values = [
                    0xabcdef00_12345678_09080706_05040302,
                    0x40000000_40000000_40000000_40000000,
                    0x3f800000_3f800000_3f800000_3f800000,
                ];
                let mut env = environment(values, 4, true);
                let insn = form.decode(0, 1, 2);
                let result = execute(
                    &mut env,
                    &insn,
                    if authored {
                        form.authored()
                    } else {
                        form.native()
                    },
                    replay,
                );
                assert!(result.completion.is_err());
                assert_eq!(env.markers, 1);
                assert_eq!(
                    env.state.register(vector(0, 128)),
                    Some(&bv(values[0], 128))
                );
                assert!(result.outcome.state_delta.registers.is_empty());
                assert!(result.outcome.state_delta.memory.is_empty());
            }
        }
    }
}
#[test]
fn reciprocal_authored_packages_generated_rust_and_partial_claims_are_consistent() {
    let unit = architectura_lang::compile_with_loader(
        "reciprocal.asem",
        include_str!("../../architectura/semantics/arm64/fp_reciprocal.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "reciprocal.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_reciprocal.asem"
            )),
        ),
    )
    .unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    let rust = architectura_lang::emit::render_module(
        "architectura/semantics/arm64/fp_reciprocal.asem",
        &unit,
    )
    .unwrap();
    assert!(rust.contains("FpFmaEx"));
    assert!(rust.contains("ControlReg"));
    assert!(rust.contains("Nearest"));
    assert!(rust.contains("DecodedOperand"));
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let bytes = |p: &SemProgram| {
        let mut encoder = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut encoder).unwrap();
        encoder.as_bytes().to_vec()
    };
    for form in FORMS.into_iter().chain(RSQRT_FORMS) {
        let insn = form.decode(0, 1, 2);
        let entry = &ARM64_SEMANTICS[form.row()];
        loaded
            .iter()
            .find(|p| p.route == entry.mnemonic)
            .unwrap()
            .program
            .verify_for_insn(&insn, entry)
            .unwrap();
        assert_eq!(bytes(form.native()), bytes(form.authored()));
        assert_eq!(
            architectura::arm64::coverage::audited_fidelity(entry).coverage,
            architectura_core::SemanticCoverage::MixedPartial
        );
        let reasons = architectura::arm64::coverage::audited_fidelity(entry).reasons;
        assert!(reasons.contains(architectura_core::FidelityReasons::MISSING_FAULT_DETAIL));
        assert!(!reasons.contains(architectura_core::FidelityReasons::MISSING_FLAG_DETAIL));
        assert!(architectura::arm64::coverage::modeled_with_opaque_boundary(
            entry.mnemonic
        ));
    }
}

#[test]
fn frecps_distinct_vector_lanes_and_aliases_match_independent_fixtures() {
    distinct_vector_lanes(&FORMS, fixtures::FINITE_CASES, 7);
}

#[test]
fn frsqrts_distinct_vector_lanes_and_aliases_match_independent_fixtures() {
    distinct_vector_lanes(&RSQRT_FORMS, rsqrts_fixtures::FINITE_CASES, 97);
}

fn distinct_vector_lanes(forms: &[Form], fixtures: &[(u16, u64, u64, [u64; 4])], stride: usize) {
    for form in forms.iter().copied().filter(|f| f.lanes.is_some()) {
        let cases: Vec<_> = fixtures.iter().filter(|case| case.0 == form.bits).collect();
        for offset in (0..cases.len()).step_by(stride) {
            for rounding in 0..4 {
                let mut first = 0u128;
                let mut second = 0u128;
                let mut want = 0u128;
                for lane in 0..form.lanes.unwrap() {
                    let (_, a, b, outputs) = cases[(offset + usize::from(lane) * 11) % cases.len()];
                    first |= u128::from(*a) << (lane * form.bits);
                    second |= u128::from(*b) << (lane * form.bits);
                    want |= u128::from(outputs[rounding]) << (lane * form.bits);
                }
                // Nonzero upper bits must be cleared by Q=0 forms.
                if form.bits * form.lanes.unwrap() == 64 {
                    first |= 0xdead_beef_1234_5678u128 << 64;
                    second |= 0xcafe_babe_8765_4321u128 << 64;
                }
                let control = (rounding as u32) << 22;
                for destination in 0..3 {
                    for authored in [false, true] {
                        for replay in [false, true] {
                            let mut env = environment([u128::MAX, first, second], control, false);
                            let insn = form.decode(destination, 1, 2);
                            let outcome = execute(
                                &mut env,
                                &insn,
                                if authored {
                                    form.authored()
                                } else {
                                    form.native()
                                },
                                replay,
                            );
                            assert!(
                                matches!(outcome.completion, Ok(ReferenceCompletion::Control(_))),
                                "{:?}",
                                outcome.completion
                            );
                            assert_eq!(env.state.register(vector(destination,128)),Some(&bv(want,128)),"{form:?} offset={offset} rounding={rounding} alias={destination} authored={authored} replay={replay}");
                            assert_eq!(env.markers, 1);
                        }
                    }
                }
            }
        }
    }
}

sharded_tests!(frsqrts_exact_rational_fixtures_cover_fused_halving_and_all_exponents;
    part_0, part_1,
);
fn frsqrts_exact_rational_fixtures_cover_fused_halving_and_all_exponents(mut shard: shard::Shard) {
    for (ordinal, &(bits, a, b, expected)) in rsqrts_fixtures::FINITE_CASES.iter().enumerate() {
        if !shard.take() {
            continue;
        }
        let forms: Vec<_> = RSQRT_FORMS.into_iter().filter(|f| f.bits == bits).collect();
        for mode in 0..4 {
            let ctrl = (mode as u32) << 22 | if ordinal & 1 != 0 { 4 } else { 0 };
            let form = forms[(ordinal + mode) % forms.len()];
            for authored in [false, true] {
                check(form, a, b, expected[mode], ctrl, ordinal, false, authored);
            }
            if ordinal % 127 == 0 {
                check(form, a, b, expected[mode], ctrl, ordinal, true, false);
            }
        }
    }
}

#[test]
fn frsqrts_overflow_before_halving_regressions_reject_double_rounding() {
    for &(bits, a, b, expected, naive) in rsqrts_fixtures::DOUBLE_ROUND_CASES {
        assert_ne!(
            expected, naive,
            "fixture must distinguish intermediate rounding"
        );
        for form in RSQRT_FORMS.into_iter().filter(|f| f.bits == bits) {
            for (mode, &value) in expected.iter().enumerate() {
                for authored in [false, true] {
                    for replay in [false, true] {
                        check(
                            form,
                            a,
                            b,
                            value,
                            (mode as u32) << 22,
                            mode,
                            replay,
                            authored,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn frsqrts_nan_signed_zero_infinity_and_tiny_flush_controls_match_arm() {
    for (ordinal, &(bits, a, b, control, expected)) in
        rsqrts_fixtures::SPECIAL_CASES.iter().enumerate()
    {
        let forms: Vec<_> = RSQRT_FORMS.into_iter().filter(|f| f.bits == bits).collect();
        for mode in 0..4 {
            let ctrl = control | (mode as u32) << 22 | if ordinal & 1 != 0 { 4 } else { 0 };
            let form = forms[(ordinal + mode) % forms.len()];
            check(form, a, b, expected[mode], ctrl, ordinal, false, false);
            if ordinal % 127 == 0 {
                check(form, a, b, expected[mode], ctrl, ordinal, true, true);
            }
        }
    }
}
sharded_tests!(estimates_match_rational_buckets_all_exponents_and_exceptional_controls;
    part_0, part_1, part_2,
);
fn estimates_match_rational_buckets_all_exponents_and_exceptional_controls(
    mut shard: shard::Shard,
) {
    for (ordinal, &(bits, sqrt, raw, ctrl, rpres, expected)) in
        estimate_fixtures::CASES.iter().enumerate()
    {
        if !shard.take() {
            continue;
        }
        let forms: Vec<_> = ESTIMATE_FORMS
            .iter()
            .copied()
            .filter(|f| f.bits == bits && f.sqrt == sqrt)
            .collect();
        let form = forms[ordinal % forms.len()];
        for authored in [false, true] {
            check_bound(
                form,
                raw,
                0,
                expected,
                ctrl | if ordinal % 2 == 0 { 4 } else { 0 },
                ordinal,
                false,
                authored,
                Some(rpres),
            );
            if ordinal % 257 == 0 {
                check_bound(
                    form,
                    raw,
                    0,
                    expected,
                    ctrl,
                    ordinal,
                    true,
                    authored,
                    Some(rpres),
                );
            }
        }
    }
}
#[test]
fn estimates_require_guest_precision_before_effects_only_for_s_with_ah() {
    for form in ESTIMATE_FORMS {
        for replay in [false, true] {
            for authored in [false, true] {
                let values = [
                    0xabcdef00_12345678_09080706_05040302,
                    0x40000000_40000000_40000000_40000000,
                    0,
                ];
                let mut env = environment(values, 2, false);
                let result = execute(
                    &mut env,
                    &form.decode(0, 1, 2),
                    if authored {
                        form.authored()
                    } else {
                        form.native()
                    },
                    replay,
                );
                if form.bits == 32 {
                    assert!(result.completion.is_err());
                    assert_eq!(env.markers, 0);
                    assert_eq!(env.queries, 1);
                    assert!(result.outcome.state_delta.registers.is_empty());
                    assert_eq!(
                        env.state.register(vector(0, 128)),
                        Some(&bv(values[0], 128))
                    );
                } else {
                    assert!(result.completion.is_ok());
                    assert_eq!(env.queries, 0);
                    assert_eq!(env.markers, 1);
                }
            }
        }
    }
}
#[test]
fn estimate_packages_and_native_programs_match_and_remain_partial() {
    let unit = architectura_lang::compile_with_loader(
        "estimates.asem",
        include_str!("../../architectura/semantics/arm64/fp_estimates.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "estimates.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_estimates.asem"
            )),
        ),
    )
    .unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let bytes = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    for form in ESTIMATE_FORMS {
        let insn = form.decode(0, 1, 2);
        let entry = &ARM64_SEMANTICS[form.row()];
        loaded
            .iter()
            .find(|p| p.route == entry.mnemonic)
            .unwrap()
            .program
            .verify_for_insn(&insn, entry)
            .unwrap();
        assert_eq!(bytes(form.native()), bytes(form.authored()));
        let mut emitter = architectura::ir::RtlEmitter::new();
        let control = run(&mut emitter, &insn, form.native());
        let fragment = emitter.finish(control);
        fragment.validate().unwrap();
        assert!(!fragment.nodes.iter().any(|n| matches!(
            n,
            architectura::ir::Node::FpBinOp { .. }
                | architectura::ir::Node::FpFma { .. }
                | architectura::ir::Node::FpFmaStatus { .. }
        )));

        assert_eq!(
            architectura::arm64::coverage::audited_fidelity(entry).coverage,
            architectura_core::SemanticCoverage::MixedPartial
        );
        assert!(architectura::arm64::coverage::modeled_with_opaque_boundary(
            entry.mnemonic
        ));
    }
}
#[test]
fn estimate_distinct_lanes_aliases_and_optimized_replay_match_the_oracle() {
    for form in ESTIMATE_FORMS.into_iter().filter(|f| f.lanes.is_some()) {
        for (ctrl, rpres) in [
            (0, false),
            (2, false),
            (2, true),
            (1 << 22, false),
            (2 | (1 << 25), true),
        ] {
            let cases: Vec<_> = estimate_fixtures::CASES
                .iter()
                .filter(|c| c.0 == form.bits && c.1 == form.sqrt && c.3 == ctrl && c.4 == rpres)
                .collect();
            for offset in (0..cases.len()).step_by(257) {
                let mut source = 0u128;
                let mut want = 0u128;
                for lane in 0..form.lanes.unwrap() {
                    let c = cases[(offset + usize::from(lane) * 11) % cases.len()];
                    source |= u128::from(c.2) << (lane * form.bits);
                    want |= u128::from(c.5) << (lane * form.bits);
                }
                if form.bits * form.lanes.unwrap() == 64 {
                    source |= 0xdead_beef_1234_5678u128 << 64;
                }
                for destination in 0..2 {
                    for authored in [false, true] {
                        for replay in [false, true] {
                            let mut env = environment([u128::MAX, source, 0], ctrl, false);
                            env.rpres = Some(rpres);
                            let result = execute(
                                &mut env,
                                &form.decode(destination, 1, 2),
                                if authored {
                                    form.authored()
                                } else {
                                    form.native()
                                },
                                replay,
                            );
                            assert!(result.completion.is_ok(), "{:?}", result.completion);
                            assert_eq!(
                                env.state.register(vector(destination, 128)),
                                Some(&bv(want, 128)),
                                "{form:?} offset={offset} ctrl={ctrl:x} RPRES={rpres}"
                            );
                            assert_eq!(env.queries, usize::from(form.bits == 32));
                            assert_eq!(env.markers, 1);
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn root_estimates_cover_positive_odd_exponents_numerically() {
    for (ordinal, &(bits, raw, expected)) in estimate_fixtures::ROOT_POSITIVE_ODD_EXPONENTS
        .iter()
        .enumerate()
    {
        let forms: Vec<_> = ESTIMATE_FORMS
            .iter()
            .copied()
            .filter(|f| f.bits == bits && f.sqrt)
            .collect();
        for authored in [false, true] {
            check_bound(
                forms[ordinal % forms.len()],
                raw,
                0,
                expected,
                0,
                ordinal,
                false,
                authored,
                None,
            );
            if ordinal % 257 == 0 {
                check_bound(
                    forms[ordinal % forms.len()],
                    raw,
                    0,
                    expected,
                    0,
                    ordinal,
                    true,
                    authored,
                    None,
                );
            }
        }
    }
}
fn status_forms(kind: u8, bits: u16) -> Vec<Form> {
    FORMS
        .into_iter()
        .chain(ESTIMATE_FORMS)
        .filter(|f| {
            f.bits == bits
                && match kind {
                    0 => f.exponent,
                    1 => f.estimate && !f.sqrt,
                    2 => f.estimate && f.sqrt,
                    _ => false,
                }
        })
        .collect()
}
fn packed_status(word: u32, lanes: u16) -> u128 {
    (0..lanes).fold(0, |packed, lane| packed | u128::from(word) << (32 * lane))
}
fn status_source(form: Form, raw: u64) -> u128 {
    let mut source = (0..form.lanes.unwrap_or(1)).fold(0, |packed, lane| {
        packed | u128::from(raw) << (form.bits * lane)
    });
    if form.bits * form.lanes.unwrap_or(1) < 128 {
        source |= 0xdead_beef_1234_5678u128 << 64;
    }
    source
}

sharded_tests!(refinement_sticky_status_matches_independent_rational_oracles; part_0, part_1);
fn refinement_sticky_status_matches_independent_rational_oracles(mut shard: shard::Shard) {
    for (ordinal, &(bits, root, a, b, ctrl, word)) in
        refinement_status_fixtures::STATUS_CASES.iter().enumerate()
    {
        if !shard.take() {
            continue;
        }
        let forms: Vec<_> = FORMS
            .into_iter()
            .filter(|f| !f.exponent)
            .chain(RSQRT_FORMS)
            .filter(|f| f.sqrt == root && f.bits == bits)
            .collect();
        let form = forms[ordinal % forms.len()];
        let control = ctrl | if ordinal % 2 == 0 { 4 } else { 0 };
        let values = [u128::MAX, status_source(form, a), status_source(form, b)];
        let initial = [0, 0xa800_0040, 0x0800_009f][ordinal % 3];
        let raised = (0..4).fold(0, |bits, byte| bits | ((word >> (byte * 8)) & 255));
        let expected = initial | raised;
        for authored in [false, true] {
            for replay in [false, true]
                .into_iter()
                .filter(|replay| !*replay || ordinal % 257 == 0)
            {
                let destination = (ordinal % 3) as u32; // includes both source aliases
                let mut env = environment(values, control, false);
                env.state
                    .set_register(regmap::REG_FPSR, bv(u128::from(initial), 32))
                    .unwrap();
                let result = execute(
                    &mut env,
                    &form.decode(destination, 1, 2),
                    if authored {
                        form.authored()
                    } else {
                        form.native()
                    },
                    replay,
                );
                assert!(
                    result.completion.is_ok(),
                    "{form:?} a={a:x} b={b:x} ctrl={control:x} {:?}",
                    result.completion
                );
                assert_eq!(
                    env.traces,
                    [packed_status(word, form.lanes.unwrap_or(1))],
                    "{form:?} a={a:x} b={b:x} ctrl={control:x}"
                );
                assert_eq!(
                    env.state.register(regmap::REG_FPSR),
                    Some(&bv(u128::from(expected), 32)),
                    "{form:?} a={a:x} b={b:x} ctrl={control:x}"
                );
                assert_eq!(
                    result.outcome.state_delta.registers.len(),
                    1 + usize::from(initial != expected)
                );
                assert!(result.outcome.state_delta.memory.is_empty());
                for source in [1, 2] {
                    if destination != source {
                        assert_eq!(
                            env.state.register(vector(source, 128)),
                            Some(&bv(values[source as usize], 128))
                        );
                    }
                }
                assert_eq!(
                    env.state.register(regmap::REG_FPCR),
                    Some(&bv(u128::from(control), 32))
                );
            }
        }
    }
}

#[test]
fn refinement_enabled_flags_preserve_fault_boundary_and_guest_policy() {
    for form in FORMS.into_iter().filter(|f| !f.exponent).chain(RSQRT_FORMS) {
        let (f, e, bias) = if form.bits == 32 {
            (23, 8, 127)
        } else {
            (52, 11, 1023)
        };
        let inf = ((1u64 << e) - 1) << f;
        let one = bias << f;
        let two = (bias + 1) << f;
        for (a, b, control, flag) in [
            (inf | 7, one, 0, 1),
            (inf - 1, inf - 1, 0, 4),
            (1, 1, 0, 16),
            (1, two, 1 << 24, 128),
            (two, 1, 1 << 24, 128),
        ] {
            for initial in [0u32, 0x0800_009f] {
                for authored in [false, true] {
                    for replay in [false, true] {
                        let values = [u128::MAX, status_source(form, a), status_source(form, b)];
                        let enabled = control | (flag << 8);
                        let mut env = environment(values, enabled, false);
                        env.state
                            .set_register(regmap::REG_FPSR, bv(u128::from(initial), 32))
                            .unwrap();
                        let insn = form.decode(1, 1, 2);
                        let program = if authored {
                            form.authored()
                        } else {
                            form.native()
                        };
                        let result = execute(&mut env, &insn, program, replay);
                        assert!(
                            result.completion.is_err(),
                            "{form:?} a={a:x} b={b:x} flag={flag:x}"
                        );
                        assert!(result.outcome.state_delta.registers.is_empty());
                        assert_eq!(
                            env.state.register(vector(1, 128)),
                            Some(&bv(values[1], 128))
                        );
                        assert_eq!(
                            env.state.register(regmap::REG_FPSR),
                            Some(&bv(u128::from(initial), 32))
                        );
                        let mut env = environment(values, enabled, false);
                        env.trap_fpsr = Some(0x5800_0080);
                        assert!(execute(&mut env, &insn, program, replay).completion.is_ok());
                        assert_eq!(
                            env.state.register(regmap::REG_FPSR),
                            Some(&bv(0x5800_0080, 32))
                        );
                        // AH suppresses every enabled event, including flags from
                        // the dynamic FMA which is evaluated but not selected.
                        let mut env = environment(values, enabled | 2, false);
                        env.state
                            .set_register(regmap::REG_FPSR, bv(u128::from(initial), 32))
                            .unwrap();
                        assert!(execute(&mut env, &insn, program, replay).completion.is_ok());
                        assert_eq!(env.traces, [0]);
                        assert_eq!(
                            env.state.register(regmap::REG_FPSR),
                            Some(&bv(u128::from(initial), 32))
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn refinement_mixed_lane_traces_preserve_unpack_and_rounding_order() {
    for root in [false, true] {
        let form = Form {
            estimate: false,
            exponent: false,
            sqrt: root,
            bits: 32,
            lanes: Some(4),
        };
        for (control, first, second, words) in [
            (
                0,
                [0x7f800007, 0x7f7fffff, 1, 0],
                [0x3f800000, 0x7f7fffff, 1, 0x7f800000],
                [0x00010000, 0x10040000, 0x10000000, 0],
            ),
            (
                1 << 24,
                [1, 0x3f800000, 1, 0x7f800007],
                [1, 1, 0x7f800000, 0x3f800000],
                [0x8080, 0x8000, 0x80, 0x10000],
            ),
        ] {
            let pack = |xs: [u32; 4]| {
                xs.into_iter()
                    .enumerate()
                    .fold(0u128, |v, (i, x)| v | u128::from(x) << (32 * i))
            };
            for authored in [false, true] {
                for replay in [false, true] {
                    let mut env =
                        environment([u128::MAX, pack(first), pack(second)], control, false);
                    env.state
                        .set_register(regmap::REG_FPSR, bv(0xa8000040, 32))
                        .unwrap();
                    let result = execute(
                        &mut env,
                        &form.decode(2, 1, 2),
                        if authored {
                            form.authored()
                        } else {
                            form.native()
                        },
                        replay,
                    );
                    assert!(result.completion.is_ok());
                    assert_eq!(env.traces, [pack(words)]);
                }
            }
        }
    }
}

#[test]
fn status_fma_replay_uses_updated_control_and_keeps_exact_fusion() {
    fn emit<E: IrEmitter>(e: &mut E) {
        let ctrl = regmap::system(regmap::FPCR, 32);
        e.reg(ctrl);
        let a = e.imm(0x3f800001, 32);
        let b = e.imm(0x3f7ffffe, 32);
        let c = e.imm(0xbf800000, 32);
        let (value, status) = e.fp_fma_ex_status(a.clone(), b, c.clone(), 32, RoundMode::Nearest);
        e.write_reg(vector(0, 32), value);
        e.write_reg(vector(31, 32), status);
        for index in 0..2 {
            e.note_rounding_source(vm::RoundSrc::ControlReg(ctrl.id));
            let (value, status) =
                e.fp_fma_ex_status(a.clone(), a.clone(), c.clone(), 32, RoundMode::Dynamic);
            e.write_reg(vector(1 + index, 32), value);
            e.write_reg(regmap::system(regmap::FPSR, 32), status);
            let changed = e.imm(1 << 22, 32);
            e.write_reg(ctrl, changed);
        }
    }
    for replay in [false, true] {
        let mut env = environment([0; 3], 0, false);
        let mut e = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        let control = if replay {
            let mut rtl = architectura::ir::RtlEmitter::new();
            emit(&mut rtl);
            let mut fragment = rtl.finish_legacy(architectura_core::ControlEffect::FallThrough);
            fragment
                .optimize(architectura::ir::OptimizeConfig::default())
                .unwrap();
            fragment.replay(&mut e).unwrap()
        } else {
            emit(&mut e);
            architectura_core::SemanticControl::fallthrough(
                architectura_core::DecodeTransitionIntent::Preserve,
                architectura_core::SemanticFidelity::exact(
                    architectura_core::ObservableFacets::REGISTERS,
                    architectura_core::DeterminismClass::Deterministic,
                ),
            )
            .unwrap()
        };
        let result = e.finish_vm(Ok(control));
        assert!(result.completion.is_ok());
        for (reg, raw) in [
            (vector(0, 32), 0xa8800000),
            (vector(31, 32), 0),
            (vector(1, 32), 0x34800000),
            (vector(2, 32), 0x34800001),
            (regmap::system(regmap::FPSR, 32), 16),
        ] {
            assert_eq!(env.state.register(reg), Some(&bv(raw, 32)));
        }
    }
}
#[test]
fn reciprocal_sticky_fpsr_and_ordered_traces_match_independent_classification() {
    for (ordinal, &(bits, kind, raw, ctrl, word)) in
        status_fixtures::STATUS_CASES.iter().enumerate()
    {
        let forms = status_forms(kind, bits);
        let form = forms[ordinal % forms.len()];
        let control = ctrl | if ordinal % 2 == 0 { 4 } else { 0 };
        let source = status_source(form, raw);
        let trace = packed_status(word, form.lanes.unwrap_or(1));
        let raised = (0..4).fold(0u32, |bits, byte| bits | ((word >> (8 * byte)) & 255));
        let initial = if ordinal % 3 == 0 {
            0
        } else if ordinal % 3 == 1 {
            0xa800_0040
        } else {
            0x0800_009f
        };
        let expected = initial | raised;
        for authored in [false, true] {
            for replay in [false, true]
                .into_iter()
                .filter(|replay| !*replay || ordinal % 257 == 0)
            {
                let destination = (ordinal % 2) as u32;
                let mut env = environment([u128::MAX, source, 0], control, false);
                env.rpres = Some(ordinal % 2 == 0);
                env.state
                    .set_register(regmap::REG_FPSR, bv(u128::from(initial), 32))
                    .unwrap();
                let result = execute(
                    &mut env,
                    &form.decode(destination, 1, 2),
                    if authored {
                        form.authored()
                    } else {
                        form.native()
                    },
                    replay,
                );
                assert!(result.completion.is_ok(), "{:?}", result.completion);
                assert_eq!(env.traces, [trace], "{form:?} raw={raw:x} ctrl={control:x}");
                assert_eq!(
                    env.state.register(regmap::REG_FPSR),
                    Some(&bv(u128::from(expected), 32)),
                    "{form:?} raw={raw:x} ctrl={control:x}"
                );
                assert_eq!(
                    result.outcome.state_delta.registers.len(),
                    1 + usize::from(initial != expected)
                );
                assert!(result.outcome.state_delta.memory.is_empty());
                if destination != 1 {
                    assert_eq!(env.state.register(vector(1, 128)), Some(&bv(source, 128)));
                }
                assert_eq!(
                    env.state.register(regmap::REG_FPCR),
                    Some(&bv(u128::from(control), 32))
                );
            }
        }
    }
}
#[test]
fn reciprocal_enabled_exception_boundaries_preserve_guest_accumulation_policy() {
    for form in FORMS
        .into_iter()
        .filter(|f| f.exponent)
        .chain(ESTIMATE_FORMS)
    {
        let f = if form.bits == 32 { 23 } else { 52 };
        let e = if form.bits == 32 { 8 } else { 11 };
        let snan = (((1u64 << e) - 1) << f) | 7;
        for replay in [false, true] {
            for authored in [false, true] {
                let values = [
                    0x12345678_abcdef00_09080706_05040302,
                    status_source(form, snan),
                    0,
                ];
                let control = 0x100 | 4;
                let mut env = environment(values, control, false);
                env.state
                    .set_register(regmap::REG_FPSR, bv(0xa800_0040, 32))
                    .unwrap();
                let result = execute(
                    &mut env,
                    &form.decode(0, 1, 2),
                    if authored {
                        form.authored()
                    } else {
                        form.native()
                    },
                    replay,
                );
                assert!(result.completion.is_err());
                assert_eq!(env.markers, 1);
                assert_eq!(env.traces, [packed_status(0x100, form.lanes.unwrap_or(1))]);
                assert!(result.outcome.state_delta.registers.is_empty());
                assert_eq!(
                    env.state.register(vector(0, 128)),
                    Some(&bv(values[0], 128))
                );
                assert_eq!(
                    env.state.register(regmap::REG_FPSR),
                    Some(&bv(0xa800_0040, 32))
                );
                // A deliberately declared deferred-trap fixture selects arbitrary
                // guest accumulation. The typed sticky path must not overwrite it.
                let mut env = environment(values, control, false);
                env.trap_fpsr = Some(0x5800_0080);
                let result = execute(
                    &mut env,
                    &form.decode(0, 1, 2),
                    if authored {
                        form.authored()
                    } else {
                        form.native()
                    },
                    replay,
                );
                assert!(result.completion.is_ok());
                assert_eq!(
                    env.state.register(regmap::REG_FPSR),
                    Some(&bv(0x5800_0080, 32))
                );
            }
        }
    }
}
#[test]
fn reciprocal_vector_trace_keeps_lane_order_and_unconditional_ufc_ignores_ufe() {
    let form = ESTIMATE_FORMS[3];
    for (control, lanes, expected_words) in [
        (
            0,
            [1u64, 0x7f800007, 0, 0x3f800123],
            [0x00100400u32, 0x100, 0x200, 0],
        ),
        (
            1 << 24,
            [1, 0x7f7fffff, 0x7f800007, 0x3f800123],
            [0x280, 0x08000000, 0x100, 0],
        ),
    ] {
        let source = lanes
            .into_iter()
            .enumerate()
            .fold(0u128, |x, (i, v)| x | u128::from(v) << (32 * i));
        let trace = expected_words
            .into_iter()
            .enumerate()
            .fold(0u128, |x, (i, v)| x | u128::from(v) << (32 * i));
        for destination in 0..2 {
            for authored in [false, true] {
                for replay in [false, true] {
                    let mut env = environment([u128::MAX, source, 0], control | 0x800, false);
                    env.state.set_register(regmap::REG_FPSR, bv(0, 32)).unwrap();
                    let result = execute(
                        &mut env,
                        &form.decode(destination, 1, 2),
                        if authored {
                            form.authored()
                        } else {
                            form.native()
                        },
                        replay,
                    );
                    assert!(result.completion.is_ok(), "{:?}", result.completion);
                    assert_eq!(env.traces, [trace]);
                    let expected = if control == 0 { 0x17 } else { 0x8b };
                    assert_eq!(
                        env.state.register(regmap::REG_FPSR),
                        Some(&bv(expected, 32))
                    );
                }
            }
        }
    }
}
#[test]
fn every_reciprocal_exception_enable_bit_requires_a_guest_policy_even_when_sticky() {
    for kind in 0..3 {
        for bits in [32, 64] {
            for flag in [1u32, 2, 4, 16, 128] {
                let sample = status_fixtures::STATUS_CASES.iter().find(|c| {
                    c.0 == bits
                        && c.1 == kind
                        && c.3 & 2 == 0
                        && (0..3).any(|stage| (c.4 >> (8 * stage)) & flag != 0)
                });
                let Some(&(_, _, raw, ctrl, word)) = sample else {
                    continue;
                };
                for form in status_forms(kind, bits) {
                    for initial in [0u32, 0x0800_009f] {
                        for replay in [false, true] {
                            for authored in [false, true] {
                                let control = ctrl | (flag << 8);
                                let values = [u128::MAX, status_source(form, raw), 0];
                                let mut env = environment(values, control, false);
                                env.state
                                    .set_register(regmap::REG_FPSR, bv(u128::from(initial), 32))
                                    .unwrap();
                                let result = execute(
                                    &mut env,
                                    &form.decode(0, 1, 2),
                                    if authored {
                                        form.authored()
                                    } else {
                                        form.native()
                                    },
                                    replay,
                                );
                                assert!(result.completion.is_err(), "{form:?} enabled={flag:x}");
                                assert_eq!(
                                    env.traces,
                                    [packed_status(word, form.lanes.unwrap_or(1))]
                                );
                                assert!(result.outcome.state_delta.registers.is_empty());
                                assert_eq!(
                                    env.state.register(vector(0, 128)),
                                    Some(&bv(values[0], 128))
                                );
                                assert_eq!(
                                    env.state.register(regmap::REG_FPSR),
                                    Some(&bv(u128::from(initial), 32))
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
fn reciprocal_ah_suppresses_traps_and_unused_enable_bits_do_not_block() {
    for form in FORMS
        .into_iter()
        .filter(|f| f.exponent)
        .chain(ESTIMATE_FORMS)
    {
        let f = if form.bits == 32 { 23 } else { 52 };
        let e = if form.bits == 32 { 8 } else { 11 };
        let bias = if form.bits == 32 { 127 } else { 1023 };
        for (raw, ah) in [
            ((((1u64 << e) - 1) << f) | 7, true),
            (1, true),
            ((bias << f) | 12345, false),
        ] {
            for authored in [false, true] {
                for replay in [false, true] {
                    let control = 0x9f00 | if ah { 2 } else { 0 };
                    let mut env =
                        environment([u128::MAX, status_source(form, raw), 0], control, false);
                    env.rpres = Some(true);
                    env.state
                        .set_register(regmap::REG_FPSR, bv(0xf123_4567, 32))
                        .unwrap();
                    let result = execute(
                        &mut env,
                        &form.decode(0, 1, 2),
                        if authored {
                            form.authored()
                        } else {
                            form.native()
                        },
                        replay,
                    );
                    assert!(result.completion.is_ok());
                    assert_eq!(env.traces, [0]);
                    assert_eq!(
                        env.state.register(regmap::REG_FPSR),
                        Some(&bv(0xf123_4567, 32))
                    );
                    assert_eq!(result.outcome.state_delta.registers.len(), 1);
                }
            }
        }
    }
}
