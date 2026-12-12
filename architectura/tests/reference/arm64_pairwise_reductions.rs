//! Independent concrete checks for fixed-width AArch64 AdvSIMD pairwise and
//! across-vector reductions.
//!
//! The integer expectations are computed directly from signed/unsigned lane
//! values. The binary32 add/min/max oracle is independent of the semantic
//! programs. Scalar FADDP also checks binary16 and binary64 hardware witnesses.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST};
use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment,
    OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion, ReferenceEmitterConfig,
    ReferenceProgramInput, RegisterEnvironment,
};
use architectura_core::{
    BinaryMode, ChoiceContext, ChoiceSpec, FlowClass, FpOp, InsnView, MemoryAccessRequest, NoState,
    OpKind, OperandView, Pattern, RegisterDesc, RegisterWritePolicy, RoundMode, SemEntry,
};

#[path = "fixtures/arm64_fp_state.rs"]
mod arm64_fp_state;
#[derive(Default)]
struct PairwiseEnvironment {
    concrete: ConcreteEnvironment,
    fp_calls: Vec<FloatingPointRequest>,
    opaque_arguments: Vec<Vec<BitVector>>,
    opaque_calls: Vec<String>,
}

impl RegisterEnvironment for PairwiseEnvironment {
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

impl MemoryEnvironment for PairwiseEnvironment {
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

impl ChoiceEnvironment for PairwiseEnvironment {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "fixed AdvSIMD pairwise reductions contain no architectural choice",
        ))
    }
}

impl OpaqueEnvironment for PairwiseEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.opaque_calls
            .push(invocation.descriptor.identity.name.to_string());
        self.opaque_arguments.push(invocation.arguments.to_vec());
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

impl FloatingPointEnvironment for PairwiseEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.fp_calls.push(request.clone());
        if matches!(
            request,
            FloatingPointRequest::Binary {
                op: FpOp::Add,
                bits: 16 | 64,
                ..
            }
        ) {
            let fpcr = self.concrete.read_register(regmap::REG_FPCR)?.low_u64() as u32;
            return architectura::reference::aarch64::evaluate_fp(request, fpcr)
                .map(|(bits, _)| bits);
        }
        let FloatingPointRequest::Binary {
            op,
            left,
            right,
            bits: 32,
            round: RoundMode::Dynamic,
        } = request
        else {
            return Err(EnvironmentError::unsupported(
                "floating point",
                "pairwise oracle supports dynamic binary32 operations only",
            ));
        };
        let left = left.low_u64() as u32;
        let right = right.low_u64() as u32;
        let result = fp32_binary(*op, left, right)?;
        BitVector::from_u64(u64::from(result), 32)
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))
    }
}

const QUIET_NAN: u32 = 0x7fc0_0000;

fn fp32_binary(op: FpOp, left_bits: u32, right_bits: u32) -> Result<u32, EnvironmentError> {
    let left = f32::from_bits(left_bits);
    let right = f32::from_bits(right_bits);
    let result = match op {
        FpOp::Add => (left + right).to_bits(),
        FpOp::Max => fp32_minmax(left_bits, right_bits, false, false),
        FpOp::Min => fp32_minmax(left_bits, right_bits, true, false),
        FpOp::MaxNm => fp32_minmax(left_bits, right_bits, false, true),
        FpOp::MinNm => fp32_minmax(left_bits, right_bits, true, true),
        _ => {
            return Err(EnvironmentError::unsupported(
                "floating point",
                "unexpected FP opcode in pairwise oracle",
            ));
        }
    };
    Ok(result)
}

fn fp32_minmax(left_bits: u32, right_bits: u32, minimum: bool, number: bool) -> u32 {
    let left = f32::from_bits(left_bits);
    let right = f32::from_bits(right_bits);
    match (left.is_nan(), right.is_nan()) {
        (true, true) => return QUIET_NAN,
        (true, false) if number => return right_bits,
        (false, true) if number => return left_bits,
        (true, _) | (_, true) => return QUIET_NAN,
        _ => {}
    }

    if left == right {
        if left == 0.0 {
            // Maximum chooses +0 if either operand is +0; minimum chooses -0
            // if either operand is -0.
            return if minimum {
                left_bits | right_bits
            } else {
                left_bits & right_bits
            };
        }
        return left_bits;
    }
    if (minimum && left < right) || (!minimum && left > right) {
        left_bits
    } else {
        right_bits
    }
}

struct VectorInsn {
    operands: Vec<OperandView>,
    shape: (u16, u16),
}

impl InsnView for VectorInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        match self.operands[0] {
            OperandView::Register(register) => register.bits,
            _ => unreachable!("test destination is a register"),
        }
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
        Some(self.shape)
    }
}

fn vector(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, bits)
}

fn packed(register_bits: u16, element_bits: u16, elements: &[u64]) -> BitVector {
    let mut result = BitVector::zero(register_bits).unwrap();
    for (lane, element) in elements.iter().copied().enumerate() {
        result = insert_element(
            &result,
            &BitVector::from_u64(element, element_bits).unwrap(),
            lane as u32,
        )
        .unwrap();
    }
    result
}

fn execute(
    environment: &mut PairwiseEnvironment,
    instruction: &impl InsnView,
    mnemonic: &'static str,
) {
    arm64_fp_state::initialize(&mut environment.concrete);
    let program = programs::program_for(mnemonic).expect("pairwise/reduction program");
    let entry =
        SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default()).program(program);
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
            entry: &entry,
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} reference execution failed: {:?}",
        execution.completion
    );
}

#[test]
fn signed_pairwise_long_and_accumulate_match_lane_oracle_and_clear_q0_upper() {
    let destination = vector(0, 128);
    let source = vector(1, 128);
    let instruction = VectorInsn {
        operands: vec![
            OperandView::Register(destination),
            OperandView::Register(source),
        ],
        shape: (16, 4),
    };
    let source_lanes = [0x7f, 0x01, 0x80, 0xff, 0x7f, 0x7f, 0x80, 0x80];

    let mut environment = PairwiseEnvironment::default();
    environment
        .concrete
        .set_register(source, packed(128, 8, &source_lanes))
        .unwrap();
    execute(&mut environment, &instruction, "SADDLP");
    assert_eq!(
        environment.concrete.register(destination),
        Some(&packed(
            128,
            16,
            &[0x0080, 0xff7f, 0x00fe, 0xff00, 0, 0, 0, 0],
        ))
    );

    let old = [0x0001, 0x8000, 0xffff, 0x0100];
    environment
        .concrete
        .set_register(destination, packed(128, 16, &old))
        .unwrap();
    execute(&mut environment, &instruction, "SADALP");
    assert_eq!(
        environment.concrete.register(destination),
        Some(&packed(
            128,
            16,
            &[0x0081, 0x7f7f, 0x00fd, 0x0000, 0, 0, 0, 0],
        ))
    );
}

#[test]
fn unsigned_pairwise_long_uses_zero_extension() {
    let destination = vector(2, 128);
    let source = vector(3, 128);
    let instruction = VectorInsn {
        operands: vec![
            OperandView::Register(destination),
            OperandView::Register(source),
        ],
        shape: (16, 4),
    };
    let mut environment = PairwiseEnvironment::default();
    environment
        .concrete
        .set_register(
            source,
            packed(128, 8, &[0x7f, 0x01, 0x80, 0xff, 0x7f, 0x7f, 0x80, 0x80]),
        )
        .unwrap();
    execute(&mut environment, &instruction, "UADDLP");
    assert_eq!(
        environment.concrete.register(destination),
        Some(&packed(
            128,
            16,
            &[0x0080, 0x017f, 0x00fe, 0x0100, 0, 0, 0, 0],
        ))
    );
}

#[test]
fn scalar_addp_reduces_the_two_source_d_lanes() {
    let destination = vector(11, 64);
    let source = vector(12, 128);
    let instruction = VectorInsn {
        operands: vec![
            OperandView::Register(destination),
            OperandView::Register(source),
        ],
        shape: (64, 2),
    };
    let mut environment = PairwiseEnvironment::default();
    environment
        .concrete
        .set_register(source, packed(128, 64, &[u64::MAX, 2]))
        .unwrap();
    execute(&mut environment, &instruction, "ADDP");
    assert_eq!(
        environment.concrete.register(vector(11, 128)),
        Some(&BitVector::from_u64(1, 128).unwrap()),
        "scalar ADDP adds lanes modulo 64 bits"
    );
}

#[test]
fn fp_vector_pairwise_preserves_nan_family() {
    let vector_destination = vector(4, 128);
    let left = vector(5, 128);
    let right = vector(6, 128);
    let vector_instruction = VectorInsn {
        operands: vec![
            OperandView::Register(vector_destination),
            OperandView::Register(left),
            OperandView::Register(right),
        ],
        shape: (32, 2),
    };

    let mut max = PairwiseEnvironment::default();
    max.concrete
        .set_register(
            left,
            packed(128, 32, &[QUIET_NAN.into(), 3.0f32.to_bits().into()]),
        )
        .unwrap();
    max.concrete
        .set_register(
            right,
            packed(128, 32, &[1.0f32.to_bits().into(), 2.0f32.to_bits().into()]),
        )
        .unwrap();
    execute(&mut max, &vector_instruction, "FMAXP");
    assert_eq!(
        max.concrete.register(vector_destination),
        Some(&packed(
            128,
            32,
            &[u64::from(QUIET_NAN), u64::from(2.0f32.to_bits()), 0, 0],
        ))
    );
    assert!(max.fp_calls.is_empty());
    assert_eq!(
        max.opaque_calls,
        [
            "aarch64.fp.round.controls",
            "aarch64.fp.minmax.underflow_enabled",
            "aarch64.fp.minmax.underflow_enabled",
            "aarch64.fmaxp.vector.effects"
        ]
    );

    let mut max_number = PairwiseEnvironment::default();
    max_number
        .concrete
        .set_register(
            left,
            packed(128, 32, &[QUIET_NAN.into(), 3.0f32.to_bits().into()]),
        )
        .unwrap();
    max_number
        .concrete
        .set_register(
            right,
            packed(128, 32, &[1.0f32.to_bits().into(), 2.0f32.to_bits().into()]),
        )
        .unwrap();
    execute(&mut max_number, &vector_instruction, "FMAXNMP");
    assert_eq!(
        max_number.concrete.register(vector_destination),
        Some(&packed(
            128,
            32,
            &[
                u64::from(3.0f32.to_bits()),
                u64::from(2.0f32.to_bits()),
                0,
                0
            ],
        ))
    );
    assert!(max_number.fp_calls.is_empty());
}

#[test]
fn decoded_scalar_faddp_clears_the_rest_of_q_with_nep_off_and_on() {
    // Each M5 Pro witness adds 1.5 + 2.25. Distinct dirty bits distinguish
    // zero-extension from merging with either the source or old destination.
    for (word, lo, hi, sum) in [
        (0x5e30_d820_u32, 0x3333_3333_4080_3e00, 0x4444, 0x4380),
        (0x7e30_d820, 0x4010_0000_3fc0_0000, 0x4444, 0x4070_0000),
        (
            0x7e70_d820,
            0x3ff8_0000_0000_0000,
            0x4002_0000_0000_0000,
            0x400e_0000_0000_0000,
        ),
    ] {
        let bytes = word.to_le_bytes();
        let native = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE).decode();
        let instruction = architectura::arm64::decode::FarmInsn::try_from(native).unwrap();
        for fpcr in [0, 1 << 2] {
            let mut env = PairwiseEnvironment::default();
            for (reg, value) in [
                (regmap::REG_FPCR, BitVector::from_u64(fpcr, 32).unwrap()),
                (vector(0, 128), packed(128, 64, &[u64::MAX; 2])),
                (vector(1, 128), packed(128, 64, &[lo, hi])),
                (vector(1, 64), BitVector::from_u64(lo, 64).unwrap()),
                (
                    vector(1, 32),
                    BitVector::from_u64(u64::from(lo as u32), 32).unwrap(),
                ),
            ] {
                env.concrete.set_register(reg, value).unwrap();
            }
            execute(&mut env, &instruction, "FADDP");
            assert_eq!(
                env.concrete.register(vector(0, 128)),
                Some(&packed(128, 64, &[sum, 0]))
            );
            assert_eq!(env.fp_calls.len(), 1);
            assert_eq!(env.opaque_calls, ["aarch64.faddp.scalar.effects"]);
        }
    }
}

#[test]
fn fp_across_vector_uses_recursive_pairwise_tree_and_keeps_number_semantics_distinct() {
    let destination = vector(9, 32);
    let source = vector(10, 128);
    let instruction = VectorInsn {
        operands: vec![
            OperandView::Register(destination),
            OperandView::Register(source),
        ],
        shape: (32, 4),
    };
    let values = [
        u64::from(QUIET_NAN),
        u64::from(4.0f32.to_bits()),
        u64::from(2.0f32.to_bits()),
        u64::from(3.0f32.to_bits()),
    ];

    let mut propagating = PairwiseEnvironment::default();
    propagating
        .concrete
        .set_register(source, packed(128, 32, &values))
        .unwrap();
    execute(&mut propagating, &instruction, "FMAXV");
    assert_eq!(
        propagating.concrete.register(vector(9, 128)),
        Some(&BitVector::from_u128(u128::from(QUIET_NAN), 128).unwrap())
    );

    let mut number = PairwiseEnvironment::default();
    number
        .concrete
        .set_register(source, packed(128, 32, &values))
        .unwrap();
    execute(&mut number, &instruction, "FMAXNMV");
    assert_eq!(
        number.concrete.register(vector(9, 128)),
        Some(&BitVector::from_u128(u128::from(4.0f32.to_bits()), 128).unwrap())
    );
    assert!(number.fp_calls.is_empty());
    assert_eq!(
        number.opaque_calls,
        [
            "aarch64.fp.round.controls",
            "aarch64.fp.minmax.underflow_enabled",
            "aarch64.fp.minmax.underflow_enabled",
            "aarch64.fp.minmax.underflow_enabled",
            "aarch64.fmaxnmv.effects"
        ]
    );
    // A signaling NaN in the high subtree distinguishes the recursive tree
    // from a left fold: the tree returns 2.0; a left fold finishes with NaN.
    let mut tree = PairwiseEnvironment::default();
    tree.concrete
        .set_register(
            source,
            packed(
                128,
                32,
                &[
                    2.0f32.to_bits().into(),
                    QUIET_NAN.into(),
                    3.0f32.to_bits().into(),
                    0x7f80_0033,
                ],
            ),
        )
        .unwrap();
    execute(&mut tree, &instruction, "FMAXNMV");
    assert_eq!(
        tree.concrete.register(vector(9, 128)).unwrap().low_u64(),
        u64::from(2.0f32.to_bits())
    );
    let trace = tree.opaque_arguments.last().unwrap().last().unwrap();
    let words = std::array::from_fn(|n| trace.limbs().get(n).copied().unwrap_or(0));
    let trace = architectura::arm64::fp_minmax::MinMaxTrace::from_words(words, 3).unwrap();
    let invalid = trace.events().find(|event| event.flag == 1).unwrap();
    assert_eq!(
        invalid.lane, 0,
        "the high subtree executes before the low subtree"
    );
}
