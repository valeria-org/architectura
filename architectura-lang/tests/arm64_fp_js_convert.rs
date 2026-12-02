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
    OperandView, RegisterDesc, RegisterWritePolicy, ResourceLimits, SemProgram,
};
use std::sync::OnceLock;
mod oracle {
    include!("fixtures/arm64_js_convert_cases.rs");
}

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
fn decode(d: u32, n: u32) -> FarmInsn {
    let i = Farm64Decoder
        .decode(
            &(0x1e7e0000 | (n << 5) | d).to_le_bytes(),
            0x1000,
            &context(),
        )
        .unwrap()
        .instruction;
    assert!(i.mnemonic().name().eq_ignore_ascii_case("FJCVTZS"));
    i
}
fn program(authored: bool) -> &'static SemProgram {
    if !authored {
        return &programs::FJCVTZS;
    }
    static PROGRAM: OnceLock<SemProgram> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let unit = Box::leak(Box::new(
            architectura_lang::compile_with_loader(
                "js.asem",
                include_str!("../../architectura/semantics/arm64/fp_js_convert.asem"),
                &architectura_lang::RegisterEnv::new(),
                &architectura_lang::FileLoader::new(
                    "js.asem",
                    std::path::Path::new(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../architectura/semantics/arm64/fp_js_convert.asem"
                    )),
                ),
            )
            .unwrap(),
        ));
        unit.programs
            .iter()
            .find(|p| p.route == "FJCVTZS")
            .unwrap()
            .program
            .as_program()
    })
}
struct Environment {
    state: ConcreteEnvironment,
    afp: Option<bool>,
    traces: Vec<fp_round::RoundTrace>,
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
        panic!("FJCVTZS must use its integer graph")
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
            assert_eq!(i.arguments[0].low_u64() & 4, 0, "FJCVTZS has no NEP merge");
            self.queries += 1;
            let c = fp_round::controls(i.arguments[0].low_u64() as u32, self.afp, None)
                .map_err(|e| EnvironmentError::unsupported("guest FP controls", e.to_string()))?;
            return Ok(vec![bv(c.into(), 3)]);
        }
        assert_eq!(
            i.descriptor.identity.name.as_str(),
            "aarch64.fjcvtzs.effects"
        );
        assert_eq!(i.descriptor.identity.revision, 1);
        assert_eq!(i.arguments.len(), 2);
        assert_eq!(i.arguments[0].bits(), 64);
        assert_eq!(i.arguments[1].bits(), 128);
        assert!(i.descriptor.outputs.is_empty());
        let packed = u128::from(i.arguments[1].low_u64())
            | u128::from(i.arguments[1].limbs().get(1).copied().unwrap_or(0)) << 64;
        let trace = fp_round::RoundTrace::from_packed(packed, 1).unwrap();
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
fn env(raw: u64, ctrl: u32, afp: Option<bool>, d: u32, n: u32) -> Environment {
    let mut state = ConcreteEnvironment::new();
    for (r, v) in [
        (regmap::gpr(d, 64), bv(0xdeadbeef_76543210, 64)),
        (regmap::gpr(d, 32), bv(0x76543210, 32)),
        (
            RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, 64),
            bv(raw.into(), 64),
        ),
        (
            RegisterDesc::physical(regmap::VEC_BASE + n, regmap::ARCH, 128),
            bv(raw.into(), 128),
        ),
        (regmap::REG_FPCR, bv(ctrl.into(), 32)),
        (regmap::REG_FPSR, bv(0xa8000000, 32)),
    ] {
        state.set_register(r, v).unwrap();
    }
    for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
        state.set_register(regmap::flag(cid), bv(1, 1)).unwrap();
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
    d: u32,
    n: u32,
    authored: bool,
    replay: bool,
) -> architectura::reference::ReferenceExecution {
    let i = decode(d, n);
    let mut r = ReferenceEmitter::new(e, ReferenceEmitterConfig::default());
    let c = if replay {
        let mut rtl = architectura::ir::RtlEmitter::new();
        let c = run(&mut rtl, &i, program(authored));
        let mut fragment = rtl.finish(c);
        fragment.validate().unwrap();
        fragment
            .optimize(architectura::ir::OptimizeConfig::default())
            .unwrap();
        fragment.replay(&mut r).unwrap()
    } else {
        run(&mut r, &i, program(authored))
    };
    r.finish_vm(Ok(c))
}
#[allow(clippy::too_many_arguments)] // Explicit operand, control and oracle cases.
fn check(
    raw: u64,
    ctrl: u32,
    afp: bool,
    out: u32,
    z: bool,
    trace: u16,
    d: u32,
    n: u32,
    authored: bool,
    replay: bool,
) {
    let mut e = env(raw, ctrl, Some(afp), d, n);
    let r = execute(&mut e, d, n, authored, replay);
    assert!(
        r.completion.is_ok(),
        "source={raw:x} ctrl={ctrl:x} {:?}",
        r.completion
    );
    if d != 31 {
        assert_eq!(
            e.state.register(regmap::gpr(d, 64)),
            Some(&bv(out.into(), 64)),
            "source={raw:x} ctrl={ctrl:x} AFP={afp}"
        );
    } else {
        assert_eq!(
            e.state.register(regmap::gpr(d, 64)),
            Some(&bv(0xdeadbeef_76543210, 64))
        );
    }
    for (cid, value) in [
        (regmap::N, 0),
        (regmap::Z, u128::from(z)),
        (regmap::C, 0),
        (regmap::V, 0),
    ] {
        assert_eq!(
            e.state.register(regmap::flag(cid)),
            Some(&bv(value, 1)),
            "flag={cid:x} source={raw:x} ctrl={ctrl:x} AFP={afp}"
        );
    }
    let flags = u32::from((trace & 255) | (trace >> 8));
    assert_eq!(
        e.state.register(regmap::REG_FPSR),
        Some(&bv((0xa8000000 | flags).into(), 32))
    );
    assert_eq!(
        e.traces,
        vec![fp_round::RoundTrace::from_packed(trace.into(), 1).unwrap()]
    );
    assert_eq!(e.queries, 1);
    assert_eq!(
        r.outcome.state_delta.registers.len(),
        4 + usize::from(d != 31) + usize::from(flags != 0)
    );
}

#[test]
fn every_exponent_modulo_range_nan_and_control_case_matches_exact_rational_oracle() {
    for (ordinal, &(raw, ctrl, afp, out, z, trace)) in oracle::CASES.iter().enumerate() {
        for authored in [false, true] {
            check(raw, ctrl, afp, out, z, trace, 0, 1, authored, false);
            if ordinal % 257 == 0 {
                check(raw, ctrl, afp, out, z, trace, 1, 1, authored, true);
                check(raw, ctrl, afp, out, z, trace, 31, 31, authored, true);
            }
        }
    }
}
#[test]
fn known_js_results_z_and_exception_priority_do_not_depend_on_host_casts() {
    for (raw, out, z, trace) in [
        (0, 0, true, 0),
        (1 << 63, 0, false, 0),
        (0x3ff8000000000000, 1, false, 16 << 8),
        (0xbff8000000000000, 0xffffffff, false, 16 << 8),
        (0x41dfffffffc00000, 0x7fffffff, true, 0),
        (0x41dfffffffe00000, 0x7fffffff, false, 16 << 8),
        (0x41e0000000000000, 0x80000000, false, 1 << 8),
        (0xc1e0000000000000, 0x80000000, true, 0),
        (0xc1e0000000080000, 0x80000000, false, 16 << 8),
        (0x41e0000000080000, 0x80000000, false, 1 << 8),
        (0x41f0000000100000, 1, false, 1 << 8),
        (0x7fefffffffffffff, 0, false, 1 << 8),
        (0x7ff0000000000000, 0, false, 1 << 8),
        (0x7ff0000000000001, 0, false, 1 << 8),
        (0x7ff8000000000000, 0, false, 1 << 8),
    ] {
        for authored in [false, true] {
            check(
                raw,
                7 | (3 << 22) | (1 << 25),
                true,
                out,
                z,
                trace,
                0,
                1,
                authored,
                true,
            );
        }
    }
}
#[test]
fn all_register_encodings_keep_w_d_shape_and_profile_admission() {
    for d in 0..32 {
        for n in 0..32 {
            let i = decode(d, n);
            assert_eq!(i.operand_count(), 2);
            assert!(matches!(i.operand(0),OperandView::Register(r) if r.bits==32));
            assert!(matches!(i.operand(1),OperandView::Register(r) if r.bits==64));
            assert!(decode::decoder_profile_supported(i.instruction()));
            for authored in [false, true] {
                check(
                    0x4000000000000000,
                    0,
                    false,
                    2,
                    true,
                    0,
                    d,
                    n,
                    authored,
                    false,
                );
            }
        }
    }
}
#[test]
fn enabled_exceptions_precede_gpr_and_nzcv_writes_and_guest_status_survives() {
    for (raw, ctrl, flag) in [
        (0x7ff8000000000000, 2, 1),
        (0x7ff0000000000001, 2, 1),
        (0x41e0000000000000, 2, 1),
        (0x3fe0000000000000, 2, 16),
        (1, 1 << 24, 128),
    ] {
        for authored in [false, true] {
            for d in [0, 31] {
                for trap_fpsr in [None, Some(0x98000000)] {
                    let mut e = env(raw, ctrl | (flag << 8), Some(true), d, 1);
                    e.trap_fpsr = trap_fpsr;
                    let r = execute(&mut e, d, 1, authored, true);
                    assert_eq!(r.completion.is_err(), trap_fpsr.is_none());
                    if let Some(fpsr) = trap_fpsr {
                        assert_eq!(
                            e.state.register(regmap::REG_FPSR),
                            Some(&bv(fpsr.into(), 32))
                        );
                    } else {
                        assert!(r.outcome.state_delta.registers.is_empty());
                        assert_eq!(
                            e.state.register(regmap::gpr(d, 64)),
                            Some(&bv(0xdeadbeef_76543210, 64))
                        );
                        for cid in [regmap::N, regmap::Z, regmap::C, regmap::V] {
                            assert_eq!(e.state.register(regmap::flag(cid)), Some(&bv(1, 1)));
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn irrelevant_controls_need_no_guest_binding_and_sticky_flags_avoid_extra_writes() {
    for (ctrl, afp, fails) in [
        (0, None, false),
        (4, None, false),
        (1 << 26, None, false),
        (1 << 19, None, false),
        (3 << 22, None, false),
        (1, None, true),
        (2, None, true),
        (7, Some(false), false),
        (7, Some(true), false),
    ] {
        for authored in [false, true] {
            let mut e = env(0, ctrl, afp, 0, 1);
            let r = execute(&mut e, 0, 1, authored, true);
            assert_eq!(r.completion.is_err(), fails);
            if fails {
                assert!(r.outcome.state_delta.registers.is_empty());
            }
        }
    }
    for authored in [false, true] {
        let mut e = env(1, 0, None, 0, 1);
        e.state
            .set_register(regmap::REG_FPSR, bv(0xa800009f, 32))
            .unwrap();
        let r = execute(&mut e, 0, 1, authored, true);
        assert!(r.completion.is_ok());
        assert_eq!(
            e.state.register(regmap::REG_FPSR),
            Some(&bv(0xa800009f, 32))
        );
        assert_eq!(r.outcome.state_delta.registers.len(), 5);
    }
}
#[test]
fn native_authored_and_portable_programs_agree_with_partial_claim() {
    use architectura_core::canonical::{CanonicalEncode, CanonicalEncoder};
    let canonical = |p: &SemProgram| {
        let mut e = CanonicalEncoder::new(1 << 20).unwrap();
        p.encode_canonical(&mut e).unwrap();
        e.as_bytes().to_vec()
    };
    let unit = architectura_lang::compile_with_loader(
        "js.asem",
        include_str!("../../architectura/semantics/arm64/fp_js_convert.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "js.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_js_convert.asem"
            )),
        ),
    )
    .unwrap();
    assert_eq!(canonical(program(false)), canonical(program(true)));
    let bytes =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&bytes, &ResourceLimits::STANDARD).unwrap();
    let i = decode(0, 1);
    let entry = &ARM64_SEMANTICS[decode::sem_index(i.instruction()).unwrap().get() as usize];
    let portable = &loaded
        .iter()
        .find(|p| p.route == "FJCVTZS")
        .unwrap()
        .program;
    portable.verify_for_insn(&i, entry).unwrap();
    assert_eq!(
        serde_json::to_value(portable.owned()).unwrap(),
        serde_json::to_value(architectura_lang::package::to_owned_program(program(false))).unwrap()
    );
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
}
