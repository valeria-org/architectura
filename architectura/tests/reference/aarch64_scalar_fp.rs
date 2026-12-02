#[path = "fixtures/arm64_fp_state.rs"]
mod arm64_fp_state;
use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment,
    OpaqueInvocation, ReferenceEmitterConfig, ReferenceProgramInput, RegisterEnvironment,
};
use architectura_core::{
    BinaryMode, ChoiceContext, ChoiceSpec, Cond, DecodedImmediate, FlowClass, InsnView,
    MemoryAccessRequest, NoState, OperandView, RegisterDesc, RegisterWritePolicy, RoundMode,
};

#[derive(Default)]
struct RecordingEnvironment {
    concrete: ConcreteEnvironment,
    fp: Vec<FloatingPointRequest>,
    opaque: Vec<String>,
    opaque_arguments: Vec<Vec<BitVector>>,
}

impl RegisterEnvironment for RecordingEnvironment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.concrete.read_register(register)
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for RecordingEnvironment {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.load_memory(address, request)
    }

    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for RecordingEnvironment {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "these scalar-FP tests contain no architectural choice",
        ))
    }
}

impl OpaqueEnvironment for RecordingEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let name = invocation.descriptor.identity.name.as_str();
        self.opaque.push(name.to_owned());
        self.opaque_arguments.push(invocation.arguments.to_vec());
        invocation
            .descriptor
            .outputs
            .iter()
            .map(|output| {
                BitVector::from_u64(0, output.bits)
                    .map_err(|error| EnvironmentError::failure("opaque", error.to_string()))
            })
            .collect()
    }
}

impl FloatingPointEnvironment for RecordingEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.fp.push(request.clone());
        let value = match request {
            FloatingPointRequest::Compare {
                predicate: architectura_core::FpCmp::Olt,
                ..
            } => 1,
            _ => 0,
        };
        BitVector::from_u64(value, request.output_bits())
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))
    }
}

struct ScalarInsn {
    operands: Vec<OperandView>,
    width: u16,
    predicate: Option<Cond>,
}

impl InsnView for ScalarInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        self.width
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        4
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1004
    }

    fn predicate(&self) -> Option<Cond> {
        self.predicate
    }
}

fn gpr(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(number, regmap::ARCH, bits)
}

fn fpreg(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, bits)
}

fn immediate(value: u64, bits: u16) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, bits).unwrap())
}

fn execute(environment: &mut RecordingEnvironment, instruction: &ScalarInsn, mnemonic: &str) {
    arm64_fp_state::initialize(&mut environment.concrete);
    let program = programs::program_for(mnemonic).expect("AArch64 scalar-FP program");
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .expect("AArch64 scalar-FP table row");
    let mut state = NoState;
    let execution = execute_sem_program(
        environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: instruction,
            entry,
        },
    );
    assert!(
        execution.completion.is_ok(),
        "{mnemonic} reference execution failed: {:?}",
        execution.completion
    );
}

#[test]
fn directed_fcvt_modes_reach_the_independent_fp_boundary_exactly() {
    for (mnemonic, round, signed) in [
        ("FCVTAS", RoundMode::NearestAway, true),
        ("FCVTAU", RoundMode::NearestAway, false),
        ("FCVTNS", RoundMode::Nearest, true),
        ("FCVTNU", RoundMode::Nearest, false),
        ("FCVTMS", RoundMode::Down, true),
        ("FCVTMU", RoundMode::Down, false),
        ("FCVTPS", RoundMode::Up, true),
        ("FCVTPU", RoundMode::Up, false),
        ("FCVTZS", RoundMode::Zero, true),
        ("FCVTZU", RoundMode::Zero, false),
    ] {
        let mut environment = RecordingEnvironment::default();
        environment
            .concrete
            .set_register(fpreg(1, 32), BitVector::from_u64(0x3fc0_0000, 32).unwrap())
            .unwrap();
        let instruction = ScalarInsn {
            operands: vec![
                OperandView::Register(gpr(0, 32)),
                OperandView::Register(fpreg(1, 32)),
            ],
            width: 32,
            predicate: None,
        };
        execute(&mut environment, &instruction, mnemonic);
        assert!(matches!(
            environment.fp.as_slice(),
            [FloatingPointRequest::ToInteger {
                to_bits: 32,
                signed: got_signed,
                round: got_round,
                ..
            }] if *got_signed == signed && *got_round == round
        ));
    }
}

#[test]
fn fpcr_selected_precision_and_integer_converts_remain_dynamic() {
    let mut environment = RecordingEnvironment::default();
    environment
        .concrete
        .set_register(
            fpreg(1, 64),
            BitVector::from_u64(0x3ff0_0000_0000_0000, 64).unwrap(),
        )
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(fpreg(0, 32)),
                OperandView::Register(fpreg(1, 64)),
            ],
            width: 32,
            predicate: None,
        },
        "FCVT",
    );
    assert!(matches!(
        environment.fp.as_slice(),
        [FloatingPointRequest::Convert {
            from_bits: 64,
            to_bits: 32,
            round: RoundMode::Dynamic,
            ..
        }]
    ));

    let mut environment = RecordingEnvironment::default();
    environment
        .concrete
        .set_register(gpr(1, 64), BitVector::from_u64(u64::MAX, 64).unwrap())
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(fpreg(0, 32)),
                OperandView::Register(gpr(1, 64)),
            ],
            width: 32,
            predicate: None,
        },
        "SCVTF",
    );
    assert!(matches!(
        environment.fp.as_slice(),
        [FloatingPointRequest::FromInteger {
            to_bits: 32,
            signed: true,
            round: RoundMode::Dynamic,
            ..
        }]
    ));
}

#[test]
fn fixed_point_converts_cross_the_reference_boundary_with_their_scale() {
    for (mnemonic, destination, source, fbits, boundary) in [
        ("SCVTF", fpreg(0, 32), gpr(1, 32), 8, "aarch64.scvtf.fixed"),
        ("UCVTF", fpreg(2, 64), gpr(3, 64), 16, "aarch64.ucvtf.fixed"),
        (
            "FCVTZS",
            gpr(4, 32),
            fpreg(5, 32),
            7,
            "aarch64.fcvtzs.fixed",
        ),
        (
            "FCVTZU",
            gpr(6, 64),
            fpreg(7, 64),
            32,
            "aarch64.fcvtzu.fixed",
        ),
    ] {
        let mut environment = RecordingEnvironment::default();
        environment
            .concrete
            .set_register(source, BitVector::from_u64(0x1234, source.bits).unwrap())
            .unwrap();
        execute(
            &mut environment,
            &ScalarInsn {
                operands: vec![
                    OperandView::Register(destination),
                    OperandView::Register(source),
                    immediate(fbits, 6),
                ],
                width: destination.bits,
                predicate: None,
            },
            mnemonic,
        );
        assert!(environment.fp.is_empty());
        assert_eq!(environment.opaque, [boundary]);
        assert_eq!(environment.opaque_arguments.len(), 1);
        assert_eq!(environment.opaque_arguments[0].len(), 2);
        assert_eq!(environment.opaque_arguments[0][1].low_u64(), fbits);
        assert_eq!(environment.opaque_arguments[0][1].bits(), 6);
    }
}

#[test]
fn frint_static_dynamic_and_exact_forms_stay_distinct() {
    for (mnemonic, result, marker, trace) in [
        ("FRINTN", 2.0f64, "aarch64.frintn.effects", 0),
        ("FRINTA", 2.0f64, "aarch64.frinta.effects", 0),
        ("FRINTI", 1.0f64, "aarch64.frinti.effects", 0),
        ("FRINTX", 1.0f64, "aarch64.frintx.exact.effects", 0x1000),
    ] {
        let mut environment = RecordingEnvironment::default();
        environment
            .concrete
            .set_register(regmap::REG_FPCR, BitVector::from_u64(2 << 22, 32).unwrap())
            .unwrap();
        environment
            .concrete
            .set_register(
                fpreg(1, 64),
                BitVector::from_u64(0x3ff8_0000_0000_0000, 64).unwrap(),
            )
            .unwrap();
        execute(
            &mut environment,
            &ScalarInsn {
                operands: vec![
                    OperandView::Register(fpreg(0, 64)),
                    OperandView::Register(fpreg(1, 64)),
                ],
                width: 64,
                predicate: None,
            },
            mnemonic,
        );
        assert!(environment.fp.is_empty());
        assert_eq!(
            environment
                .concrete
                .register(fpreg(0, 128))
                .unwrap()
                .low_u64(),
            result.to_bits()
        );
        assert_eq!(environment.opaque, ["aarch64.fp.round.controls", marker]);
        assert_eq!(
            environment.opaque_arguments.last().unwrap()[1].low_u64(),
            trace
        );
    }
}

#[test]
fn fccmp_false_path_copies_immediate_nzcv() {
    let mut environment = RecordingEnvironment::default();
    for register in [fpreg(0, 64), fpreg(1, 64)] {
        environment
            .concrete
            .set_register(register, BitVector::zero(64).unwrap())
            .unwrap();
    }
    environment
        .concrete
        .set_register(regmap::flag(regmap::Z), BitVector::from_u64(1, 1).unwrap())
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(fpreg(0, 64)),
                OperandView::Register(fpreg(1, 64)),
                immediate(0b1010, 4),
            ],
            width: 64,
            predicate: Some(Cond::Ne),
        },
        "FCCMP",
    );
    for (cid, expected) in [
        (regmap::N, 1),
        (regmap::Z, 0),
        (regmap::C, 1),
        (regmap::V, 0),
    ] {
        assert_eq!(
            environment
                .concrete
                .register(regmap::flag(cid))
                .unwrap()
                .low_u64(),
            expected
        );
    }
    assert!(environment.fp.is_empty());
    assert_eq!(
        environment.opaque,
        ["aarch64.fp.round.controls", "aarch64.fccmp.quiet.effects"]
    );
}

#[test]
fn fjcvtzs_uses_one_correlated_result_and_writes_exact_flags() {
    let mut environment = RecordingEnvironment::default();
    environment
        .concrete
        .set_register(
            fpreg(1, 64),
            BitVector::from_u64(0x41d0_0000_0000_0000, 64).unwrap(),
        )
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(gpr(0, 32)),
                OperandView::Register(fpreg(1, 64)),
            ],
            width: 32,
            predicate: None,
        },
        "FJCVTZS",
    );
    assert_eq!(
        environment.opaque,
        ["aarch64.fp.round.controls", "aarch64.fjcvtzs.effects"]
    );
    // The W0 result lands as the zero-extended X0 write.
    assert_eq!(
        environment.concrete.register(gpr(0, 64)).unwrap().low_u64(),
        0x4000_0000
    );
    for (cid, expected) in [
        (regmap::N, 0),
        (regmap::Z, 1),
        (regmap::C, 0),
        (regmap::V, 0),
    ] {
        assert_eq!(
            environment
                .concrete
                .register(regmap::flag(cid))
                .unwrap()
                .low_u64(),
            expected
        );
    }
}
