//! Independent value-oracle checks for AArch64 absolute floating-point compares.
//!
//! The reference environment implements only the small IEEE subset these tests
//! need. This keeps the oracle independent from the semantic program while also
//! proving that the instruction-level FPCR/FPSR/trap marker executes once.

#[path = "fixtures/arm64_fp_state.rs"]
mod arm64_fp_state;
use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment,
    OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion, ReferenceEmitterConfig,
    ReferenceProgramInput, RegisterEnvironment,
};
use architectura_core::{
    BinaryMode, ChoiceContext, ChoiceSpec, FlowClass, FpCmp, FpUnOp, InsnView, MemoryAccessRequest,
    NoState, OperandView, RegisterDesc, RegisterWritePolicy,
};

#[derive(Default)]
struct FpEnvironment {
    concrete: ConcreteEnvironment,
    opaque_calls: Vec<String>,
}

impl RegisterEnvironment for FpEnvironment {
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

impl MemoryEnvironment for FpEnvironment {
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

impl ChoiceEnvironment for FpEnvironment {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "absolute compare has no architectural choice",
        ))
    }
}

impl OpaqueEnvironment for FpEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.opaque_calls
            .push(invocation.descriptor.identity.name.to_string());
        invocation
            .descriptor
            .outputs
            .iter()
            .map(|output| {
                BitVector::zero(output.bits)
                    .map_err(|error| EnvironmentError::failure("opaque", error.to_string()))
            })
            .collect()
    }
}

impl FloatingPointEnvironment for FpEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let value = match request {
            FloatingPointRequest::Unary {
                op: FpUnOp::Abs,
                value,
                bits,
                ..
            } => {
                let signless = match bits {
                    32 => value.low_u64() & 0x7fff_ffff,
                    64 => value.low_u64() & 0x7fff_ffff_ffff_ffff,
                    _ => {
                        return Err(EnvironmentError::unsupported(
                            "floating point",
                            "test oracle supports binary32/binary64 absolute value",
                        ));
                    }
                };
                return BitVector::from_u64(signless, *bits).map_err(|error| {
                    EnvironmentError::failure("floating point", error.to_string())
                });
            }
            FloatingPointRequest::Compare {
                predicate,
                left,
                right,
                bits,
            } => {
                let passed = match bits {
                    32 => {
                        let left = f32::from_bits(left.low_u64() as u32);
                        let right = f32::from_bits(right.low_u64() as u32);
                        match predicate {
                            FpCmp::Oge => left >= right,
                            FpCmp::Ogt => left > right,
                            _ => {
                                return Err(EnvironmentError::unsupported(
                                    "floating point",
                                    "test oracle supports OGE/OGT",
                                ));
                            }
                        }
                    }
                    64 => {
                        let left = f64::from_bits(left.low_u64());
                        let right = f64::from_bits(right.low_u64());
                        match predicate {
                            FpCmp::Oge => left >= right,
                            FpCmp::Ogt => left > right,
                            _ => {
                                return Err(EnvironmentError::unsupported(
                                    "floating point",
                                    "test oracle supports OGE/OGT",
                                ));
                            }
                        }
                    }
                    _ => {
                        return Err(EnvironmentError::unsupported(
                            "floating point",
                            "test oracle supports binary32/binary64 comparison",
                        ));
                    }
                };
                u64::from(passed)
            }
            _ => {
                return Err(EnvironmentError::unsupported(
                    "floating point",
                    "unexpected FP hook in absolute-compare oracle",
                ));
            }
        };
        BitVector::from_u64(value, request.output_bits())
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))
    }
}

struct CompareInsn {
    operands: [OperandView; 3],
    width: u16,
    shape: Option<(u16, u16)>,
}

impl InsnView for CompareInsn {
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

    fn vector_shape(&self) -> Option<(u16, u16)> {
        self.shape
    }
}

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn packed_u32(values: &[u32]) -> BitVector {
    let mut result = BitVector::zero(32 * values.len() as u16).unwrap();
    for (lane, value) in values.iter().copied().enumerate() {
        result = insert_element(
            &result,
            &BitVector::from_u64(u64::from(value), 32).unwrap(),
            lane as u32,
        )
        .unwrap();
    }
    result
}

fn execute(
    mnemonic: &str,
    instruction: &CompareInsn,
    source_values: [(RegisterDesc, BitVector); 2],
) -> FpEnvironment {
    let mut environment = FpEnvironment::default();
    for (register, value) in source_values {
        environment.concrete.set_register(register, value).unwrap();
    }
    arm64_fp_state::initialize(&mut environment.concrete);
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"));
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: programs::program_for(mnemonic).expect("absolute-compare program"),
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
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} reference execution failed: {:?}",
        execution.completion
    );
    environment
}

#[test]
fn packed_facge_facgt_compare_absolute_values_and_reject_nan() {
    let destination = vector(0, 128);
    let left = vector(1, 128);
    let right = vector(2, 128);
    let instruction = CompareInsn {
        operands: [
            OperandView::Register(destination),
            OperandView::Register(left),
            OperandView::Register(right),
        ],
        width: 128,
        shape: Some((32, 4)),
    };
    let left_values = [
        (-3.0_f32).to_bits(),
        2.0_f32.to_bits(),
        (-0.0_f32).to_bits(),
        f32::NAN.to_bits(),
    ];
    let right_values = [
        2.0_f32.to_bits(),
        (-4.0_f32).to_bits(),
        0.0_f32.to_bits(),
        1.0_f32.to_bits(),
    ];

    for (mnemonic, expected, marker) in [
        ("FACGE", [u32::MAX, 0, u32::MAX, 0], "aarch64.facge.effects"),
        ("FACGT", [u32::MAX, 0, 0, 0], "aarch64.facgt.effects"),
    ] {
        let environment = execute(
            mnemonic,
            &instruction,
            [
                (left, packed_u32(&left_values)),
                (right, packed_u32(&right_values)),
            ],
        );
        assert_eq!(
            environment.concrete.register(destination),
            Some(&packed_u32(&expected))
        );
        assert_eq!(
            environment.opaque_calls,
            ["aarch64.fp.round.controls", marker]
        );
    }
}

#[test]
fn scalar_facge_facgt_publish_the_exact_low_mask() {
    let destination = vector(0, 64);
    let left = vector(1, 64);
    let right = vector(2, 64);
    let instruction = CompareInsn {
        operands: [
            OperandView::Register(destination),
            OperandView::Register(left),
            OperandView::Register(right),
        ],
        width: 64,
        shape: None,
    };
    for (mnemonic, expected) in [("FACGE", u64::MAX), ("FACGT", 0)] {
        let environment = execute(
            mnemonic,
            &instruction,
            [
                (left, BitVector::from_u64((-5.0_f64).to_bits(), 64).unwrap()),
                (right, BitVector::from_u64(5.0_f64.to_bits(), 64).unwrap()),
            ],
        );
        assert_eq!(
            environment.concrete.register(vector(0, 128)),
            Some(&BitVector::from_u128(u128::from(expected), 128).unwrap())
        );
    }
}
