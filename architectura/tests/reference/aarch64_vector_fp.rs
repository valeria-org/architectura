use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment,
    OpaqueInvocation, ReferenceEmitterConfig, ReferenceProgramInput, RegisterEnvironment,
};
use architectura_core::{
    BinaryMode, ChoiceContext, ChoiceSpec, FlowClass, FpOp, FpUnOp, InsnView, MemoryAccessRequest,
    NoState, OpaqueFaultBehavior, OpaqueIntrinsic, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
    OperandView, RegisterDesc, RegisterWritePolicy, RoundMode,
};

#[derive(Default)]
struct VectorFpEnvironment {
    concrete: ConcreteEnvironment,
    requests: Vec<FloatingPointRequest>,
    opaque: Vec<String>,
    opaque_descriptors: Vec<OpaqueIntrinsic>,
    arm_mul_nan: bool,
    fail_fp_state: bool,
}

fn environment_value(value: u64, bits: u16) -> Result<BitVector, EnvironmentError> {
    BitVector::from_u64(value, bits)
        .map_err(|error| EnvironmentError::failure("vector fp oracle", error.to_string()))
}

impl RegisterEnvironment for VectorFpEnvironment {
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

impl MemoryEnvironment for VectorFpEnvironment {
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

impl ChoiceEnvironment for VectorFpEnvironment {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "fixed vector FP contains no architectural choice",
        ))
    }
}

impl OpaqueEnvironment for VectorFpEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        if invocation.descriptor.identity.name == "aarch64.fp.round.controls" {
            let fpcr = invocation.arguments[0].low_u64();
            // This oracle uses FEAT_AFP with Streaming SVE disabled.
            let controls = ((fpcr >> 1) & 3) | ((fpcr & 1) << 2);
            return Ok(vec![environment_value(controls, 3)?]);
        }
        if self.fail_fp_state {
            return Err(EnvironmentError::failure("FP state", "injected FP trap"));
        }
        self.opaque
            .push(invocation.descriptor.identity.name.to_string());
        self.opaque_descriptors.push(invocation.descriptor.clone());
        invocation
            .descriptor
            .outputs
            .iter()
            .map(|output| environment_value(0, output.bits))
            .collect()
    }
}

/// Independent binary64→binary32 round-to-odd evaluator. It first identifies
/// the representable neighbor toward zero using the host's IEEE nearest-even
/// cast, then jams any discarded information into the retained significand LSB.
/// Exact values, infinities, zeros, and NaNs retain their ordinary conversion.
fn f64_to_f32_odd(bits: u64) -> u32 {
    let sign = ((bits >> 63) as u32) << 31;
    let magnitude_bits = bits & 0x7fff_ffff_ffff_ffff;
    let magnitude = f64::from_bits(magnitude_bits);
    if magnitude == 0.0 || !magnitude.is_finite() {
        return (magnitude as f32).to_bits() | sign;
    }

    let nearest = magnitude as f32;
    if f64::from(nearest).to_bits() == magnitude.to_bits() {
        return nearest.to_bits() | sign;
    }
    let nearest_bits = nearest.to_bits();
    let toward_zero = if f64::from(nearest) > magnitude {
        nearest_bits - 1
    } else {
        nearest_bits
    };
    sign | (toward_zero | 1)
}

/// Exact binary16→binary32 widening from the encoded fields. This deliberately
/// does not use the archsem implementation or a host half-precision type.
fn f16_to_f32(bits: u16) -> u32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let fraction = bits & 0x03ff;
    match (exponent, fraction) {
        (0, 0) => sign,
        (0, mut fraction) => {
            let mut unbiased = -14_i32;
            while fraction & 0x0400 == 0 {
                fraction <<= 1;
                unbiased -= 1;
            }
            fraction &= 0x03ff;
            sign | (((unbiased + 127) as u32) << 23) | (u32::from(fraction) << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7f80_0000 | (u32::from(fraction) << 13),
        _ => {
            let widened_exponent = i32::from(exponent) - 15 + 127;
            sign | ((widened_exponent as u32) << 23) | (u32::from(fraction) << 13)
        }
    }
}

fn round_shift_nearest_even(value: u32, shift: u32) -> u32 {
    let quotient = value >> shift;
    let remainder_mask = (1_u32 << shift) - 1;
    let remainder = value & remainder_mask;
    let halfway = 1_u32 << (shift - 1);
    quotient + u32::from(remainder > halfway || (remainder == halfway && quotient & 1 != 0))
}

/// IEEE binary32→binary16 round-to-nearest-even, including gradual underflow,
/// tie-to-even carry, overflow, infinities, and quiet-NaN payload truncation.
fn f32_to_f16_nearest_even(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x007f_ffff;
    if exponent == 0xff {
        if fraction == 0 {
            return sign | 0x7c00;
        }
        let payload = ((fraction >> 13) as u16 | 0x0200) & 0x03ff;
        return sign | 0x7c00 | payload.max(1);
    }

    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let significand = fraction | 0x0080_0000;
        let rounded = round_shift_nearest_even(significand, (14 - half_exponent) as u32);
        return sign | rounded as u16;
    }

    let rounded_fraction = round_shift_nearest_even(fraction, 13);
    if rounded_fraction == 0x0400 {
        let carried_exponent = half_exponent + 1;
        if carried_exponent >= 0x1f {
            sign | 0x7c00
        } else {
            sign | ((carried_exponent as u16) << 10)
        }
    } else {
        sign | ((half_exponent as u16) << 10) | rounded_fraction as u16
    }
}

fn convert(value: &BitVector, from_bits: u16, to_bits: u16, round: RoundMode) -> Option<u64> {
    match (from_bits, to_bits, round) {
        (16, 32, _) => Some(u64::from(f16_to_f32(value.low_u64() as u16))),
        (32, 16, _) => Some(u64::from(f32_to_f16_nearest_even(value.low_u64() as u32))),
        (32, 64, _) => Some(f64::from(f32::from_bits(value.low_u64() as u32)).to_bits()),
        (64, 32, RoundMode::Odd) => Some(u64::from(f64_to_f32_odd(value.low_u64()))),
        (64, 32, _) => Some(u64::from(
            (f64::from_bits(value.low_u64()) as f32).to_bits(),
        )),
        _ => None,
    }
}

fn mulx(left: u64, right: u64, bits: u16) -> Option<u64> {
    match bits {
        32 => {
            let left = f32::from_bits(left as u32);
            let right = f32::from_bits(right as u32);
            let result =
                if (left == 0.0 && right.is_infinite()) || (right == 0.0 && left.is_infinite()) {
                    f32::from_bits((left.to_bits() ^ right.to_bits()) & (1 << 31) | 0x4000_0000)
                } else {
                    left * right
                };
            Some(u64::from(result.to_bits()))
        }
        64 => {
            let left = f64::from_bits(left);
            let right = f64::from_bits(right);
            let result =
                if (left == 0.0 && right.is_infinite()) || (right == 0.0 && left.is_infinite()) {
                    f64::from_bits(
                        (left.to_bits() ^ right.to_bits()) & (1 << 63) | 0x4000_0000_0000_0000,
                    )
                } else {
                    left * right
                };
            Some(result.to_bits())
        }
        _ => None,
    }
}

fn mul(left: u64, right: u64, bits: u16) -> Option<u64> {
    match bits {
        32 => Some(u64::from(
            (f32::from_bits(left as u32) * f32::from_bits(right as u32)).to_bits(),
        )),
        64 => Some((f64::from_bits(left) * f64::from_bits(right)).to_bits()),
        _ => None,
    }
}

impl FloatingPointEnvironment for VectorFpEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.requests.push(request.clone());
        let result = match request {
            FloatingPointRequest::Convert {
                value,
                from_bits,
                to_bits,
                round,
            } => convert(value, *from_bits, *to_bits, *round),
            FloatingPointRequest::Binary {
                op: FpOp::MulX,
                left,
                right,
                bits,
                ..
            } => mulx(left.low_u64(), right.low_u64(), *bits),
            FloatingPointRequest::Binary {
                op: FpOp::Mul,
                left,
                right,
                bits,
                ..
            } => {
                if self.arm_mul_nan {
                    let (infinity, quiet) = match bits {
                        32 => (0x7f80_0000, 0x0040_0000),
                        64 => (0x7ff0_0000_0000_0000, 0x0008_0000_0000_0000),
                        _ => unreachable!(),
                    };
                    let sign = 1_u64 << (bits - 1);
                    let a = left.low_u64();
                    let b = right.low_u64();
                    let nan = |x: u64| x & !sign > infinity;
                    // Arm's ordinary NaN selection: first signalling NaN,
                    // then first quiet NaN; quiet the selected payload.
                    let selected = [a, b]
                        .into_iter()
                        .find(|x| nan(*x) && x & quiet == 0)
                        .or_else(|| [a, b].into_iter().find(|x| nan(*x)));
                    selected.map(|x| x | quiet).or_else(|| {
                        if (a & !sign == 0 && b & !sign == infinity)
                            || (b & !sign == 0 && a & !sign == infinity)
                        {
                            Some(infinity | quiet)
                        } else {
                            mul(a, b, *bits)
                        }
                    })
                } else {
                    mul(left.low_u64(), right.low_u64(), *bits)
                }
            }
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: 32,
                ..
            } => Some(value.low_u64() ^ (1 << 31)),
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: 64,
                ..
            } => Some(value.low_u64() ^ (1 << 63)),
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 32,
                ..
            } => Some(u64::from(
                f32::from_bits(left.low_u64() as u32)
                    .mul_add(
                        f32::from_bits(right.low_u64() as u32),
                        f32::from_bits(addend.low_u64() as u32),
                    )
                    .to_bits(),
            )),
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 64,
                ..
            } => Some(
                f64::from_bits(left.low_u64())
                    .mul_add(
                        f64::from_bits(right.low_u64()),
                        f64::from_bits(addend.low_u64()),
                    )
                    .to_bits(),
            ),
            _ => None,
        }
        .ok_or_else(|| {
            EnvironmentError::unsupported(
                "floating point",
                format!("request outside vector-FP oracle: {request:?}"),
            )
        })?;
        environment_value(result, request.output_bits())
    }
}

struct VectorInsn {
    operands: Vec<OperandView>,
    shape: Option<(u16, u16)>,
    lanes: Vec<Option<(u16, u32)>>,
    width: u16,
}

impl InsnView for VectorInsn {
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

    fn operand_lane(&self, index: usize) -> Option<(u16, u32)> {
        self.lanes.get(index).copied().flatten()
    }
}

fn vreg(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, bits)
}

fn vector_instruction(
    registers: &[u32],
    shape: (u16, u16),
    indexed_lane: Option<(u16, u32)>,
) -> VectorInsn {
    VectorInsn {
        operands: registers
            .iter()
            .map(|number| OperandView::Register(vreg(*number, 128)))
            .collect(),
        shape: Some(shape),
        lanes: (0..registers.len())
            .map(|index| (index == 2).then_some(indexed_lane).flatten())
            .collect(),
        width: shape.0 * shape.1,
    }
}

fn scalar_indexed_instruction(registers: [u32; 3], bits: u16, lane: u32) -> VectorInsn {
    VectorInsn {
        operands: vec![
            OperandView::Register(vreg(registers[0], bits)),
            OperandView::Register(vreg(registers[1], bits)),
            OperandView::Register(vreg(registers[2], 128)),
        ],
        shape: None,
        lanes: vec![None, None, Some((bits, lane))],
        width: bits,
    }
}

fn set_scalar_indexed_parent(environment: &mut VectorFpEnvironment, bits: u16, low: u64) {
    environment
        .concrete
        .set_register(regmap::REG_FPCR, BitVector::zero(32).unwrap())
        .unwrap();
    environment
        .concrete
        .set_register(vreg(0, bits), BitVector::from_u64(low, bits).unwrap())
        .unwrap();
    environment
        .concrete
        .set_register(vreg(0, 128), pack64([low, u64::MAX]))
        .unwrap();
}

fn assert_fp_state_boundary(environment: &VectorFpEnvironment, expected_name: &str) {
    assert_eq!(environment.opaque, [expected_name]);
    assert_eq!(
        environment.opaque_descriptors.len(),
        1,
        "one instruction must execute exactly one FP state marker"
    );
    let descriptor = &environment.opaque_descriptors[0];
    assert_eq!(descriptor.identity.name, expected_name);
    assert_eq!(descriptor.registers.len(), 2);
    assert!(descriptor.registers.iter().any(|effect| {
        effect.target == OpaqueRegisterTarget::Slice(regmap::REG_FPCR)
            && effect.effect == OpaqueRegisterEffectKind::Read
    }));
    assert!(descriptor.registers.iter().any(|effect| {
        effect.target == OpaqueRegisterTarget::Slice(regmap::REG_FPSR)
            && effect.effect == OpaqueRegisterEffectKind::ConservativeClobber
    }));
    assert!(matches!(&descriptor.faults, OpaqueFaultBehavior::Unknown));
    assert!(descriptor.volatile);
}

fn execute(environment: &mut VectorFpEnvironment, instruction: &VectorInsn, mnemonic: &str) {
    let program = programs::program_for(mnemonic).expect("AArch64 vector-FP program");
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .expect("AArch64 vector-FP table row");
    let verification = program
        .verify_for_insn(instruction, entry)
        .unwrap_or_else(|error| panic!("{mnemonic} failed verification: {error}"));
    assert!(verification.obligations.is_empty());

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

fn pack32(lanes: [u32; 4]) -> BitVector {
    BitVector::from_limbs(
        128,
        &[
            u64::from(lanes[0]) | (u64::from(lanes[1]) << 32),
            u64::from(lanes[2]) | (u64::from(lanes[3]) << 32),
        ],
    )
    .unwrap()
}

fn pack16(lanes: [u16; 8]) -> BitVector {
    let limb = |base: usize| {
        u64::from(lanes[base])
            | (u64::from(lanes[base + 1]) << 16)
            | (u64::from(lanes[base + 2]) << 32)
            | (u64::from(lanes[base + 3]) << 48)
    };
    BitVector::from_limbs(128, &[limb(0), limb(4)]).unwrap()
}

fn pack64(lanes: [u64; 2]) -> BitVector {
    BitVector::from_limbs(128, &lanes).unwrap()
}

fn register_lanes(environment: &VectorFpEnvironment, number: u32) -> [u64; 2] {
    let value = environment.concrete.register(vreg(number, 128)).unwrap();
    [value.limbs()[0], value.limbs()[1]]
}

#[test]
fn fnmul_rounds_product_before_negation_and_handles_parent_merge_and_aliases() {
    for bits in [32, 64] {
        let values: Vec<(u64, u64)> = if bits == 32 {
            vec![
                (1.5_f32.to_bits().into(), 2.0_f32.to_bits().into()),
                ((-0.0_f32).to_bits().into(), 1.0_f32.to_bits().into()),
                (0.0_f32.to_bits().into(), (-1.0_f32).to_bits().into()),
                (f32::INFINITY.to_bits().into(), (-2.0_f32).to_bits().into()),
                (1, 1.0_f32.to_bits().into()),
                (f32::MAX.to_bits().into(), 2.0_f32.to_bits().into()),
                (0x3f80_0001, 0x3f80_0001),
            ]
        } else {
            vec![
                (1.5_f64.to_bits(), 2.0_f64.to_bits()),
                ((-0.0_f64).to_bits(), 1.0_f64.to_bits()),
                (0.0_f64.to_bits(), (-1.0_f64).to_bits()),
                (f64::INFINITY.to_bits(), (-2.0_f64).to_bits()),
                (1, 1.0_f64.to_bits()),
                (f64::MAX.to_bits(), 2.0_f64.to_bits()),
                (0x3ff0_0000_0000_0001, 0x3ff0_0000_0000_0001),
            ]
        };
        for (a, b) in values {
            for rd in [0, 1, 2, 31] {
                for control in [0, 2, 4, 6] {
                    let mut env = VectorFpEnvironment::default();
                    let parent =
                        (0x9876_5432_10fe_dcba_u128 << 64) | 0x7654_3210_0000_0000 | u128::from(a);
                    for (number, value) in [
                        (0, u128::MAX),
                        (1, parent),
                        (2, u128::from(b)),
                        (31, u128::MAX),
                    ] {
                        env.concrete
                            .set_register(
                                vreg(number, 128),
                                BitVector::from_u128(value, 128).unwrap(),
                            )
                            .unwrap();
                    }
                    env.concrete
                        .set_register(vreg(1, bits), BitVector::from_u64(a, bits).unwrap())
                        .unwrap();
                    env.concrete
                        .set_register(vreg(2, bits), BitVector::from_u64(b, bits).unwrap())
                        .unwrap();
                    env.concrete
                        .set_register(regmap::REG_FPCR, BitVector::from_u64(control, 32).unwrap())
                        .unwrap();
                    let insn = VectorInsn {
                        operands: [rd, 1, 2]
                            .map(|n| OperandView::Register(vreg(n, bits)))
                            .to_vec(),
                        shape: None,
                        lanes: vec![None; 3],
                        width: bits,
                    };
                    execute(&mut env, &insn, "FNMUL");
                    let expected_low = mul(a, b, bits).unwrap() ^ (1 << (bits - 1));
                    let low_mask = (1_u128 << bits) - 1;
                    let expected = u128::from(expected_low)
                        | if control & 4 != 0 {
                            parent & !low_mask
                        } else {
                            0
                        };
                    assert_eq!(
                        env.concrete.register(vreg(rd, 128)).unwrap(),
                        &BitVector::from_u128(expected, 128).unwrap(),
                        "bits={bits} rd={rd} control={control}"
                    );
                    assert!(
                        matches!(&env.requests[0], FloatingPointRequest::Binary { op: FpOp::Mul, round: RoundMode::Dynamic, left, right, .. } if left.low_u64() == a && right.low_u64() == b)
                    );
                    assert!(
                        matches!(&env.requests[1], FloatingPointRequest::Unary { op: FpUnOp::Neg, value, .. } if value.low_u64() == mul(a, b, bits).unwrap())
                    );
                    assert_fp_state_boundary(&env, "aarch64.fnmul.effects");
                }
            }
        }
    }
}

#[test]
fn fnmul_nan_signs_and_fp_trap_precede_destination_commit() {
    for bits in [32, 64] {
        let (one, infinity, quiet, sign) = if bits == 32 {
            (0x3f80_0000, 0x7f80_0000, 0x0040_0000, 1_u64 << 31)
        } else {
            (
                0x3ff0_0000_0000_0000,
                0x7ff0_0000_0000_0000,
                0x0008_0000_0000_0000,
                1_u64 << 63,
            )
        };
        for (a, b, product) in [
            (infinity | quiet | 7, one, infinity | quiet | 7),
            (
                one,
                sign | infinity | quiet | 9,
                sign | infinity | quiet | 9,
            ),
            (infinity | 3, one, infinity | quiet | 3),
            (
                infinity | quiet | 7,
                sign | infinity | 9,
                sign | infinity | quiet | 9,
            ),
            (0, infinity, infinity | quiet),
        ] {
            for ah in [0, 2] {
                let mut env = VectorFpEnvironment {
                    arm_mul_nan: true,
                    ..Default::default()
                };
                env.concrete
                    .set_register(vreg(1, bits), BitVector::from_u64(a, bits).unwrap())
                    .unwrap();
                env.concrete
                    .set_register(vreg(2, bits), BitVector::from_u64(b, bits).unwrap())
                    .unwrap();
                env.concrete
                    .set_register(vreg(1, 128), BitVector::zero(128).unwrap())
                    .unwrap();
                env.concrete
                    .set_register(vreg(0, 128), BitVector::ones(128).unwrap())
                    .unwrap();
                env.concrete
                    .set_register(regmap::REG_FPCR, BitVector::from_u64(ah, 32).unwrap())
                    .unwrap();
                let insn = VectorInsn {
                    operands: [0, 1, 2]
                        .map(|n| OperandView::Register(vreg(n, bits)))
                        .to_vec(),
                    shape: None,
                    lanes: vec![None; 3],
                    width: bits,
                };
                execute(&mut env, &insn, "FNMUL");
                assert_eq!(
                    env.concrete.register(vreg(0, 128)).unwrap().low_u64(),
                    if ah == 0 { product ^ sign } else { product }
                );
            }
        }
        let mut env = VectorFpEnvironment {
            fail_fp_state: true,
            ..Default::default()
        };
        for n in [0, 1, 2] {
            env.concrete
                .set_register(vreg(n, bits), BitVector::from_u64(one, bits).unwrap())
                .unwrap();
        }
        let before = BitVector::ones(128).unwrap();
        env.concrete
            .set_register(vreg(0, 128), before.clone())
            .unwrap();
        env.concrete
            .set_register(vreg(1, 128), before.clone())
            .unwrap();
        env.concrete
            .set_register(regmap::REG_FPCR, BitVector::zero(32).unwrap())
            .unwrap();
        let insn = VectorInsn {
            operands: [0, 1, 2]
                .map(|n| OperandView::Register(vreg(n, bits)))
                .to_vec(),
            shape: None,
            lanes: vec![None; 3],
            width: bits,
        };
        let mut state = NoState;
        let result = execute_sem_program(
            &mut env,
            ReferenceEmitterConfig::default(),
            ReferenceProgramInput {
                program: &programs::FNMUL,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: profile_of(A64).unwrap(),
                insn_va: 0x1000,
                next_va: 0x1004,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
                insn: &insn,
                entry: ARM64_SEMANTICS
                    .iter()
                    .find(|e| e.mnemonic == "FNMUL")
                    .unwrap(),
            },
        );
        assert!(result.completion.is_err());
        assert!(result.outcome.state_delta.registers.is_empty());
        assert_eq!(env.concrete.register(vreg(0, 128)).unwrap(), &before);
    }
}

#[test]
fn widening_and_narrowing_have_exact_lane_bits_and_half_behavior() {
    // Binary16 widening covers zeros, the minimum subnormal, infinity, qNaN,
    // ordinary/max normals, and a negative subnormal across both source halves.
    let half_source = pack16([
        0x0000, 0x8000, 0x0001, 0x7c00, 0x7e01, 0x3e00, 0x7bff, 0x8001,
    ]);
    let mut half_low = VectorFpEnvironment::default();
    half_low
        .concrete
        .set_register(vreg(1, 128), half_source.clone())
        .unwrap();
    execute(
        &mut half_low,
        &vector_instruction(&[0, 1], (32, 4), None),
        "FCVTL",
    );
    assert_eq!(
        register_lanes(&half_low, 0),
        [0x8000_0000_0000_0000, 0x7f80_0000_3380_0000]
    );

    let mut half_high = VectorFpEnvironment::default();
    half_high
        .concrete
        .set_register(vreg(1, 128), half_source)
        .unwrap();
    execute(
        &mut half_high,
        &vector_instruction(&[0, 1], (32, 4), None),
        "FCVTL2",
    );
    assert_eq!(
        register_lanes(&half_high, 0),
        [0x3fc0_0000_7fc0_2000, 0xb380_0000_477f_e000]
    );

    // Binary32→binary16 nearest-even: signed zeros, an exact normal halfway
    // tie (toward even 1.0), and infinity. Q=0 clears the physical upper half.
    let mut half_narrow = VectorFpEnvironment::default();
    half_narrow
        .concrete
        .set_register(
            vreg(1, 128),
            pack32([0, 0x8000_0000, 0x3f80_1000, 0x7f80_0000]),
        )
        .unwrap();
    execute(
        &mut half_narrow,
        &vector_instruction(&[0, 1], (16, 4), None),
        "FCVTN",
    );
    assert_eq!(register_lanes(&half_narrow, 0), [0x7c00_3c00_8000_0000, 0]);

    // The high form preserves four old half lanes and covers qNaN payload
    // truncation, exact minimum subnormal, a subnormal halfway tie to zero, and
    // an ordinary negative normal.
    let mut half_narrow_high = VectorFpEnvironment::default();
    half_narrow_high
        .concrete
        .set_register(
            vreg(0, 128),
            pack16([
                0x1111, 0x2222, 0x3333, 0x4444, 0xaaaa, 0xbbbb, 0xcccc, 0xdddd,
            ]),
        )
        .unwrap();
    half_narrow_high
        .concrete
        .set_register(
            vreg(1, 128),
            pack32([0x7fc1_2345, 0x3380_0000, 0x3300_0000, 0xbfc0_0000]),
        )
        .unwrap();
    execute(
        &mut half_narrow_high,
        &vector_instruction(&[0, 1], (16, 8), None),
        "FCVTN2",
    );
    assert_eq!(
        register_lanes(&half_narrow_high, 0),
        [0x4444_3333_2222_1111, 0xbe00_0000_0001_7e09]
    );

    let source = pack32([0, 0x8000_0000, 0x7f80_0000, 0x7fc1_2345]);

    let mut low_widen = VectorFpEnvironment::default();
    low_widen
        .concrete
        .set_register(vreg(1, 128), source.clone())
        .unwrap();
    execute(
        &mut low_widen,
        &vector_instruction(&[0, 1], (64, 2), None),
        "FCVTL",
    );
    assert_eq!(register_lanes(&low_widen, 0), [0, 0x8000_0000_0000_0000]);
    assert_eq!(low_widen.opaque, ["aarch64.fcvtl.effects"]);

    let mut high_widen = VectorFpEnvironment::default();
    high_widen
        .concrete
        .set_register(vreg(1, 128), source)
        .unwrap();
    execute(
        &mut high_widen,
        &vector_instruction(&[0, 1], (64, 2), None),
        "FCVTL2",
    );
    assert_eq!(register_lanes(&high_widen, 0)[0], f64::INFINITY.to_bits());
    // FCVTL2 widens a quiet NaN by shifting its payload into the wider
    // fraction (FPConvert with FPCR.DN = 0). The expectation is spelled out
    // rather than computed with `f64::from`: release builds constant-fold that
    // conversion to the canonical NaN, which drops the payload.
    assert_eq!(register_lanes(&high_widen, 0)[1], 0x7ff8_2468_a000_0000);

    // Exactly halfway between 1.0f32 and its successor: nearest-even chooses
    // 1.0, while signed zero must retain its sign and Q=0 must clear upper 64.
    let halfway = (1.0_f64 + 2.0_f64.powi(-24)).to_bits();
    let mut narrow = VectorFpEnvironment::default();
    narrow
        .concrete
        .set_register(vreg(1, 128), pack64([halfway, (-0.0_f64).to_bits()]))
        .unwrap();
    narrow
        .concrete
        .set_register(vreg(0, 128), BitVector::ones(128).unwrap())
        .unwrap();
    execute(
        &mut narrow,
        &vector_instruction(&[0, 1], (32, 2), None),
        "FCVTN",
    );
    assert_eq!(
        register_lanes(&narrow, 0),
        [
            u64::from(1.0_f32.to_bits()) | (u64::from((-0.0_f32).to_bits()) << 32),
            0
        ]
    );
    assert!(narrow.requests.iter().all(|request| matches!(
        request,
        FloatingPointRequest::Convert {
            round: RoundMode::Dynamic,
            ..
        }
    )));

    // The `2` form preserves old low lanes and inserts converted Inf/qNaN in
    // the upper half. This also pins the exact old-destination snapshot.
    let mut narrow_high = VectorFpEnvironment::default();
    narrow_high
        .concrete
        .set_register(
            vreg(0, 128),
            pack32([0x1122_3344, 0x5566_7788, 0xdead_beef, 0xcafe_babe]),
        )
        .unwrap();
    let nan64 = f64::NAN.to_bits();
    narrow_high
        .concrete
        .set_register(vreg(1, 128), pack64([f64::INFINITY.to_bits(), nan64]))
        .unwrap();
    execute(
        &mut narrow_high,
        &vector_instruction(&[0, 1], (32, 4), None),
        "FCVTN2",
    );
    assert_eq!(
        register_lanes(&narrow_high, 0),
        [
            0x5566_7788_1122_3344,
            u64::from(f32::INFINITY.to_bits())
                | (u64::from((f64::from_bits(nan64) as f32).to_bits()) << 32),
        ]
    );
}

#[test]
fn fcvtxn_rounds_to_odd_and_preserves_low_half_in_the_two_form() {
    let halfway = (1.0_f64 + 2.0_f64.powi(-24)).to_bits();
    let mut low = VectorFpEnvironment::default();
    low.concrete
        .set_register(vreg(1, 128), pack64([halfway, (-0.0_f64).to_bits()]))
        .unwrap();
    execute(
        &mut low,
        &vector_instruction(&[0, 1], (32, 2), None),
        "FCVTXN",
    );
    assert_eq!(
        register_lanes(&low, 0),
        [0x8000_0000_3f80_0001, 0],
        "inexact halfway result is jammed to an odd retained significand"
    );
    assert!(low.requests.iter().all(|request| matches!(
        request,
        FloatingPointRequest::Convert {
            round: RoundMode::Odd,
            ..
        }
    )));

    // Values far below the binary32 subnormal range are inexact, so round-to-
    // odd jams them to the signed minimum subnormal instead of zero.
    let mut underflow = VectorFpEnvironment::default();
    underflow
        .concrete
        .set_register(vreg(1, 128), pack64([1, 0x8000_0000_0000_0001]))
        .unwrap();
    execute(
        &mut underflow,
        &vector_instruction(&[0, 1], (32, 2), None),
        "FCVTXN",
    );
    assert_eq!(register_lanes(&underflow, 0), [0x8000_0001_0000_0001, 0]);

    let mut high = VectorFpEnvironment::default();
    high.concrete
        .set_register(vreg(0, 128), pack32([1, 2, 3, 4]))
        .unwrap();
    high.concrete
        .set_register(
            vreg(1, 128),
            pack64([f64::INFINITY.to_bits(), f64::NAN.to_bits()]),
        )
        .unwrap();
    execute(
        &mut high,
        &vector_instruction(&[0, 1], (32, 4), None),
        "FCVTXN2",
    );
    let result = register_lanes(&high, 0);
    assert_eq!(result[0], 0x0000_0002_0000_0001);
    assert_eq!(result[1] as u32, f32::INFINITY.to_bits());
    assert!(f32::from_bits((result[1] >> 32) as u32).is_nan());
    assert_eq!(high.opaque, ["aarch64.fcvtxn2.effects"]);

    // Scalar FCVTXN explicitly clears its full Q parent with NEP disabled.
    let mut scalar = VectorFpEnvironment::default();
    scalar
        .concrete
        .set_register(regmap::REG_FPCR, BitVector::zero(32).unwrap())
        .unwrap();
    scalar
        .concrete
        .set_register(vreg(0, 128), BitVector::ones(128).unwrap())
        .unwrap();
    scalar
        .concrete
        .set_register(vreg(1, 64), BitVector::from_u64(halfway, 64).unwrap())
        .unwrap();
    execute(
        &mut scalar,
        &VectorInsn {
            operands: vec![
                OperandView::Register(vreg(0, 32)),
                OperandView::Register(vreg(1, 64)),
            ],
            shape: None,
            lanes: vec![None, None],
            width: 32,
        },
        "FCVTXN",
    );
    assert_eq!(register_lanes(&scalar, 0), [0x3f80_0001, 0]);
    assert_eq!(scalar.opaque, ["aarch64.fcvtxn.scalar.effects"]);
}

#[test]
fn scalar_fcvtxn_merges_old_destination_and_traps_before_parent_commit() {
    let cases: [(u64, u32); 7] = [
        (0x3ff0_0000_0000_0000, 0x3f80_0000),
        (0x3ff0_0000_1000_0000, 0x3f80_0001),
        (0x8000_0000_0000_0000, 0x8000_0000),
        (1, 1),
        (0x8000_0000_0000_0001, 0x8000_0001),
        (0x7fef_ffff_ffff_ffff, 0x7f7f_ffff),
        (0x7ff0_0000_0000_0000, 0x7f80_0000),
    ];
    for (input, expected) in cases {
        for rd in [0, 1, 31] {
            for rounding in 0..4 {
                for nep in [0, 4] {
                    for fail in [false, true] {
                        let mut env = VectorFpEnvironment {
                            fail_fp_state: fail,
                            ..Default::default()
                        };
                        let control = nep | 2 | (rounding << 22);
                        env.concrete
                            .set_register(
                                regmap::REG_FPCR,
                                BitVector::from_u64(control, 32).unwrap(),
                            )
                            .unwrap();
                        env.concrete
                            .set_register(
                                regmap::REG_FPSR,
                                BitVector::from_u64(0x0800_0125, 32).unwrap(),
                            )
                            .unwrap();
                        let source = pack64([input, 0x1122_3344_5566_7788]);
                        let before = if rd == 1 {
                            source.clone()
                        } else {
                            pack64([0xaabb_ccdd_eeff_9876, 0xfedc_ba98_7654_3210])
                        };
                        env.concrete
                            .set_register(vreg(1, 64), BitVector::from_u64(input, 64).unwrap())
                            .unwrap();
                        env.concrete
                            .set_register(vreg(1, 128), source.clone())
                            .unwrap();
                        env.concrete
                            .set_register(vreg(rd, 128), before.clone())
                            .unwrap();
                        let insn = VectorInsn {
                            operands: vec![
                                OperandView::Register(vreg(rd, 32)),
                                OperandView::Register(vreg(1, 64)),
                            ],
                            shape: None,
                            lanes: vec![None; 2],
                            width: 32,
                        };
                        let mut state = NoState;
                        let result = execute_sem_program(
                            &mut env,
                            ReferenceEmitterConfig::default(),
                            ReferenceProgramInput {
                                program: &programs::FCVTXN,
                                arch: &ARM64_MANIFEST,
                                mode: A64,
                                profile: profile_of(A64).unwrap(),
                                insn_va: 0x1000,
                                next_va: 0x1004,
                                image: None,
                                binary_mode: BinaryMode::Image,
                                arch_state: &mut state,
                                insn: &insn,
                                entry: ARM64_SEMANTICS
                                    .iter()
                                    .find(|e| e.mnemonic == "FCVTXN")
                                    .unwrap(),
                            },
                        );
                        if fail {
                            assert!(result.completion.is_err());
                            assert!(result.outcome.state_delta.registers.is_empty());
                            assert_eq!(env.concrete.register(vreg(rd, 128)), Some(&before));
                        } else {
                            assert!(result.completion.is_ok(), "{:?}", result.completion);
                            let upper = if nep != 0 { before.limbs()[1] } else { 0 };
                            let low = u64::from(expected)
                                | if nep != 0 {
                                    before.low_u64() & 0xffff_ffff_0000_0000
                                } else {
                                    0
                                };
                            assert_eq!(register_lanes(&env, rd), [low, upper]);
                            assert_fp_state_boundary(&env, "aarch64.fcvtxn.scalar.effects");
                        }
                        if rd != 1 {
                            assert_eq!(env.concrete.register(vreg(1, 128)), Some(&source));
                        }
                        assert_eq!(
                            env.concrete.register(regmap::REG_FPCR).unwrap().low_u64(),
                            control
                        );
                        assert_eq!(
                            env.concrete.register(regmap::REG_FPSR).unwrap().low_u64(),
                            0x0800_0125
                        );
                        assert_eq!(env.requests.len(), 1);
                        assert!(matches!(
                            env.requests[0],
                            FloatingPointRequest::Convert {
                                round: RoundMode::Odd,
                                ..
                            }
                        ));
                    }
                }
            }
        }
    }
}

#[test]
fn fmulx_special_case_and_indexed_fmla_fmls_aliasing_are_concrete() {
    let mut mulx_environment = VectorFpEnvironment::default();
    mulx_environment
        .concrete
        .set_register(
            vreg(1, 128),
            pack32([0, 0x8000_0000, 3.0_f32.to_bits(), 4.0_f32.to_bits()]),
        )
        .unwrap();
    mulx_environment
        .concrete
        .set_register(
            vreg(2, 128),
            pack32([
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                f32::INFINITY.to_bits(),
            ]),
        )
        .unwrap();
    execute(
        &mut mulx_environment,
        &vector_instruction(&[0, 1, 2], (32, 4), Some((32, 3))),
        "FMULX",
    );
    assert_eq!(
        register_lanes(&mulx_environment, 0),
        [
            u64::from(2.0_f32.to_bits()) | (u64::from((-2.0_f32).to_bits()) << 32),
            u64::from(f32::INFINITY.to_bits()) | (u64::from(f32::INFINITY.to_bits()) << 32),
        ]
    );
    assert_eq!(mulx_environment.opaque, ["aarch64.fmulx.effects"]);

    for (mnemonic, expected) in [
        ("FMLA", [5.0_f32.to_bits(), 10.0_f32.to_bits()]),
        ("FMLS", [(-3.0_f32).to_bits(), (-6.0_f32).to_bits()]),
    ] {
        let mut environment = VectorFpEnvironment::default();
        // Vd == Vn: both accumulator and multiplicand must observe the old V0.
        environment
            .concrete
            .set_register(
                vreg(0, 128),
                pack32([1.0_f32.to_bits(), 2.0_f32.to_bits(), 0, 0]),
            )
            .unwrap();
        environment
            .concrete
            .set_register(vreg(2, 128), pack32([0, 0, 0, 4.0_f32.to_bits()]))
            .unwrap();
        execute(
            &mut environment,
            &vector_instruction(&[0, 0, 2], (32, 2), Some((32, 3))),
            mnemonic,
        );
        assert_eq!(
            register_lanes(&environment, 0),
            [u64::from(expected[0]) | (u64::from(expected[1]) << 32), 0],
            "{mnemonic} must use pre-write Vd/Vn and clear Q=0 upper bits"
        );
        assert_eq!(
            environment.opaque,
            [format!("aarch64.{}.effects", mnemonic.to_lowercase())]
        );
    }
}

#[test]
fn scalar_indexed_fmul_and_fmulx_select_nonzero_lanes_before_scalar_routing() {
    let cases = vec![
        (
            "FMUL",
            32,
            3,
            u64::from(3.0_f32.to_bits()),
            pack32([
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                4.0_f32.to_bits(),
            ]),
            u64::from(12.0_f32.to_bits()),
            "aarch64.fmul.effects",
        ),
        (
            "FMUL",
            64,
            1,
            1.5_f64.to_bits(),
            pack64([11.0_f64.to_bits(), (-2.0_f64).to_bits()]),
            (-3.0_f64).to_bits(),
            "aarch64.fmul.effects",
        ),
        (
            "FMULX",
            32,
            3,
            u64::from(0.0_f32.to_bits()),
            pack32([
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                f32::INFINITY.to_bits(),
            ]),
            u64::from(2.0_f32.to_bits()),
            "aarch64.fmulx.effects",
        ),
        (
            "FMULX",
            64,
            1,
            (-0.0_f64).to_bits(),
            pack64([1.0_f64.to_bits(), f64::INFINITY.to_bits()]),
            (-2.0_f64).to_bits(),
            "aarch64.fmulx.effects",
        ),
    ];

    for (mnemonic, bits, lane, left, indexed, expected, marker) in cases {
        let mut environment = VectorFpEnvironment::default();
        // Vd == Vn makes the read-before-write snapshot observable as well as
        // pinning that scalar indexed execution still emits one scalar result.
        set_scalar_indexed_parent(&mut environment, bits, left);
        environment
            .concrete
            .set_register(vreg(2, 128), indexed)
            .unwrap();
        execute(
            &mut environment,
            &scalar_indexed_instruction([0, 0, 2], bits, lane),
            mnemonic,
        );
        assert_eq!(
            register_lanes(&environment, 0),
            [expected, 0],
            "{mnemonic} must select indexed lane {lane}"
        );
        assert_eq!(environment.requests.len(), 1);
        assert!(matches!(
            &environment.requests[0],
            FloatingPointRequest::Binary {
                op: FpOp::Mul | FpOp::MulX,
                bits: request_bits,
                ..
            } if *request_bits == bits
        ));
        assert_fp_state_boundary(&environment, marker);
    }
}

#[test]
fn scalar_indexed_fmla_fmls_snapshot_aliases_and_select_nonzero_lanes() {
    let cases = vec![
        (
            "FMLA",
            32,
            3,
            u64::from(2.0_f32.to_bits()),
            pack32([
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                4.0_f32.to_bits(),
            ]),
            u64::from(10.0_f32.to_bits()),
            "aarch64.fmla.effects",
        ),
        (
            "FMLA",
            64,
            1,
            3.0_f64.to_bits(),
            pack64([11.0_f64.to_bits(), 2.0_f64.to_bits()]),
            9.0_f64.to_bits(),
            "aarch64.fmla.effects",
        ),
        (
            "FMLS",
            32,
            3,
            u64::from(2.0_f32.to_bits()),
            pack32([
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                4.0_f32.to_bits(),
            ]),
            u64::from((-6.0_f32).to_bits()),
            "aarch64.fmls.effects",
        ),
        (
            "FMLS",
            64,
            1,
            3.0_f64.to_bits(),
            pack64([11.0_f64.to_bits(), 2.0_f64.to_bits()]),
            (-3.0_f64).to_bits(),
            "aarch64.fmls.effects",
        ),
    ];

    for (mnemonic, bits, lane, old_destination, indexed, expected, marker) in cases {
        let mut environment = VectorFpEnvironment::default();
        // Vd == Vn: both the accumulator and multiplicand must observe the old
        // scalar before the sole destination write.
        set_scalar_indexed_parent(&mut environment, bits, old_destination);
        environment
            .concrete
            .set_register(vreg(2, 128), indexed)
            .unwrap();
        execute(
            &mut environment,
            &scalar_indexed_instruction([0, 0, 2], bits, lane),
            mnemonic,
        );
        assert_eq!(
            register_lanes(&environment, 0),
            [expected, 0],
            "{mnemonic} must snapshot Vd/Vn and select indexed lane {lane}"
        );
        assert_eq!(
            environment
                .requests
                .iter()
                .filter(|request| matches!(request, FloatingPointRequest::FusedMultiplyAdd { .. }))
                .count(),
            1
        );
        assert_fp_state_boundary(&environment, marker);
    }
}
