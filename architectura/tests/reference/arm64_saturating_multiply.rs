//! Independent concrete checks for fixed-width AArch64 signed saturating
//! doubling multiply-high, multiply-long, and accumulate/subtract families.
//!
//! Expected values use ordinary `i128` scalar arithmetic. They deliberately do
//! not reuse the semantic programs' widening, shift, select, or saturation
//! graph, so extrema and rounding-order bugs remain independently observable.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST};
use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, FlowClass, InsnView, NoState, OpKind, OperandView, Pattern, RegisterDesc, SemEntry,
};

#[derive(Clone)]
struct SaturatingMultiplyInsn {
    operands: Vec<OperandView>,
    shape: Option<(u16, u16)>,
    width: u16,
    lanes: Vec<Option<(u16, u32)>>,
}

impl InsnView for SaturatingMultiplyInsn {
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

fn simd(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, bits)
}

fn vector_instruction(
    destination: RegisterDesc,
    left: RegisterDesc,
    right: RegisterDesc,
    shape: (u16, u16),
    lane: Option<(u16, u32)>,
) -> SaturatingMultiplyInsn {
    SaturatingMultiplyInsn {
        operands: vec![destination, left, right]
            .into_iter()
            .map(OperandView::Register)
            .collect(),
        shape: Some(shape),
        width: destination.bits,
        lanes: vec![None, None, lane],
    }
}

fn scalar_instruction(
    destination: RegisterDesc,
    left: RegisterDesc,
    right: RegisterDesc,
    lane: Option<(u16, u32)>,
) -> SaturatingMultiplyInsn {
    SaturatingMultiplyInsn {
        operands: vec![destination, left, right]
            .into_iter()
            .map(OperandView::Register)
            .collect(),
        shape: None,
        width: destination.bits,
        lanes: vec![None, None, lane],
    }
}

fn mask(bits: u16) -> u128 {
    if bits == 128 {
        u128::MAX
    } else {
        (1_u128 << bits) - 1
    }
}

fn signed(value: u64, bits: u16) -> i128 {
    let value = u128::from(value) & mask(bits);
    let sign = 1_u128 << (bits - 1);
    if value & sign == 0 {
        value as i128
    } else {
        (value as i128) - (1_i128 << bits)
    }
}

fn encoded(value: i128, bits: u16) -> u64 {
    ((value as u128) & mask(bits)) as u64
}

fn signed_saturate(value: i128, bits: u16) -> (i128, bool) {
    let minimum = -(1_i128 << (bits - 1));
    let maximum = (1_i128 << (bits - 1)) - 1;
    (
        value.clamp(minimum, maximum),
        value < minimum || value > maximum,
    )
}

fn high_lane(left: u64, right: u64, bits: u16, round: bool) -> (u64, bool) {
    let mut exact = 2 * signed(left, bits) * signed(right, bits);
    if round {
        exact += 1_i128 << (bits - 1);
    }
    let shifted = exact >> bits;
    let (result, saturated) = signed_saturate(shifted, bits);
    (encoded(result, bits), saturated)
}

fn high_mac_lane(
    accumulator: u64,
    left: u64,
    right: u64,
    bits: u16,
    subtract: bool,
) -> (u64, bool) {
    let accumulator = signed(accumulator, bits) << bits;
    let product = 2 * signed(left, bits) * signed(right, bits);
    let exact = if subtract {
        accumulator - product
    } else {
        accumulator + product
    };
    let rounded = (exact + (1_i128 << (bits - 1))) >> bits;
    let (result, saturated) = signed_saturate(rounded, bits);
    (encoded(result, bits), saturated)
}

fn long_product_lane(left: u64, right: u64, narrow_bits: u16) -> (u64, bool) {
    let wide_bits = narrow_bits * 2;
    let exact = 2 * signed(left, narrow_bits) * signed(right, narrow_bits);
    let (result, saturated) = signed_saturate(exact, wide_bits);
    (encoded(result, wide_bits), saturated)
}

fn long_mac_lane(
    accumulator: u64,
    left: u64,
    right: u64,
    narrow_bits: u16,
    subtract: bool,
) -> (u64, bool) {
    let wide_bits = narrow_bits * 2;
    let (product, product_saturated) = long_product_lane(left, right, narrow_bits);
    let exact = if subtract {
        signed(accumulator, wide_bits) - signed(product, wide_bits)
    } else {
        signed(accumulator, wide_bits) + signed(product, wide_bits)
    };
    let (result, accumulator_saturated) = signed_saturate(exact, wide_bits);
    (
        encoded(result, wide_bits),
        product_saturated || accumulator_saturated,
    )
}

fn packed(register_bits: u16, element_bits: u16, elements: &[u64]) -> BitVector {
    let mut result = BitVector::zero(register_bits).expect("valid register width");
    for (lane, element) in elements.iter().copied().enumerate() {
        result = insert_element(
            &result,
            &BitVector::from_u64(element, element_bits).expect("element fits declared width"),
            lane as u32,
        )
        .expect("lane fits register");
    }
    result
}

fn execute(
    mnemonic: &'static str,
    instruction: &SaturatingMultiplyInsn,
    registers: &[(RegisterDesc, BitVector)],
) -> ConcreteEnvironment {
    let program = programs::program_for(mnemonic).expect("saturating multiply program");
    let entry =
        SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default()).program(program);
    let verification = program
        .verify_for_insn(instruction, &entry)
        .unwrap_or_else(|error| panic!("{mnemonic} verification failed: {error}"));
    assert!(verification.obligations.is_empty(), "{mnemonic}");

    let mut environment = ConcreteEnvironment::new();
    for (register, value) in registers {
        environment
            .set_register(*register, value.clone())
            .expect("test register width matches value");
    }
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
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
        "{mnemonic} concrete execution failed: {:?}",
        execution.completion
    );
    environment
}

fn fpsr(environment: &ConcreteEnvironment) -> u64 {
    environment
        .register(regmap::REG_FPSR)
        .expect("FPSR written")
        .low_u64()
}

#[test]
fn multiply_high_handles_minimum_product_negative_rounding_ties_and_q0_zeroing() {
    let destination = simd(0, 128);
    let left = simd(1, 128);
    let right = simd(2, 128);
    let left_lanes = [
        0x8000, 0xffff, 0xffff, 0xffff, 0x4000, 0x7fff, 0x8000, 0x1234,
    ];
    let right_lanes = [
        0x8000, 0x4000, 0x3fff, 0x4001, 0x4000, 0x7fff, 0x7fff, 0xedcc,
    ];

    for (mnemonic, round) in [("SQDMULH", false), ("SQRDMULH", true)] {
        let mut saturated = false;
        let expected = left_lanes
            .iter()
            .copied()
            .zip(right_lanes)
            .map(|(a, b)| {
                let (value, lane_saturated) = high_lane(a, b, 16, round);
                saturated |= lane_saturated;
                value
            })
            .collect::<Vec<_>>();
        let instruction = vector_instruction(destination, left, right, (16, 8), None);
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (destination, packed(128, 16, &[0xaaaa; 8])),
                (left, packed(128, 16, &left_lanes)),
                (right, packed(128, 16, &right_lanes)),
                (regmap::REG_FPSR, BitVector::from_u64(0x125, 32).unwrap()),
            ],
        );
        assert_eq!(
            environment.register(destination),
            Some(&packed(128, 16, &expected)),
            "{mnemonic}"
        );
        assert!(saturated, "minimum × minimum must saturate");
        assert_eq!(fpsr(&environment), 0x0800_0125, "{mnemonic} QC");
    }

    assert_eq!(high_lane(0xffff, 0x4000, 16, false).0, 0xffff);
    assert_eq!(
        high_lane(0xffff, 0x4000, 16, true).0,
        0,
        "negative exact half rounds toward positive infinity"
    );
    assert_eq!(high_lane(0xffff, 0x3fff, 16, true).0, 0);
    assert_eq!(high_lane(0xffff, 0x4001, 16, true).0, 0xffff);

    let q0 = vector_instruction(destination, left, right, (16, 4), None);
    let expected = left_lanes[..4]
        .iter()
        .copied()
        .zip(right_lanes[..4].iter().copied())
        .map(|(a, b)| high_lane(a, b, 16, true).0)
        .collect::<Vec<_>>();
    let environment = execute(
        "SQRDMULH",
        &q0,
        &[
            (destination, packed(128, 16, &[0xaaaa; 8])),
            (left, packed(128, 16, &left_lanes)),
            (right, packed(128, 16, &right_lanes)),
            (regmap::REG_FPSR, BitVector::zero(32).unwrap()),
        ],
    );
    assert_eq!(
        environment.register(destination),
        Some(&packed(128, 16, &expected)),
        "Q=0 clears every physical upper-half lane"
    );
}

#[test]
fn rounding_high_mac_uses_combined_accumulator_and_boundary_index() {
    let destination = simd(3, 128);
    let left = simd(4, 128);
    let right = simd(5, 128);
    let accumulator = [0x7fff, 0x8000, 0, 0xffff, 0x4000, 0xc000, 0x1234, 0xedcc];
    let left_lanes = [
        0x4000, 0x4000, 0xffff, 0xffff, 0x7fff, 0x8000, 0x2000, 0xe000,
    ];
    let right_lanes = [
        0x4000, 0x4000, 0x3fff, 0x4001, 0x7fff, 0x8000, 0x2000, 0x4000,
    ];

    for indexed in [false, true] {
        for (mnemonic, subtract) in [("SQRDMLAH", false), ("SQRDMLSH", true)] {
            let mut saturated = false;
            let expected = accumulator
                .iter()
                .copied()
                .zip(left_lanes)
                .enumerate()
                .map(|(lane, (acc, a))| {
                    let b = if indexed {
                        right_lanes[7]
                    } else {
                        right_lanes[lane]
                    };
                    let (value, lane_saturated) = high_mac_lane(acc, a, b, 16, subtract);
                    saturated |= lane_saturated;
                    value
                })
                .collect::<Vec<_>>();
            let instruction = vector_instruction(
                destination,
                left,
                right,
                (16, 8),
                indexed.then_some((16, 7)),
            );
            let environment = execute(
                mnemonic,
                &instruction,
                &[
                    (destination, packed(128, 16, &accumulator)),
                    (left, packed(128, 16, &left_lanes)),
                    (right, packed(128, 16, &right_lanes)),
                    (regmap::REG_FPSR, BitVector::from_u64(0x125, 32).unwrap()),
                ],
            );
            assert_eq!(
                environment.register(destination),
                Some(&packed(128, 16, &expected)),
                "{mnemonic} indexed={indexed}"
            );
            assert!(saturated, "{mnemonic} accumulator overflow case");
            assert_eq!(fpsr(&environment), 0x0800_0125, "{mnemonic}");
        }
    }

    let scalar_destination = simd(6, 32);
    let scalar_left = simd(7, 32);
    let scalar_right = simd(8, 128);
    let scalar_right_lanes = [0, 1, 0x3fff_ffff, 0x4000_0000];
    let scalar = scalar_instruction(scalar_destination, scalar_left, scalar_right, Some((32, 3)));
    let (expected, saturated) = high_mac_lane(0x7fff_ffff, 0x4000_0000, 0x4000_0000, 32, false);
    assert!(saturated);
    let environment = execute(
        "SQRDMLAH",
        &scalar,
        &[
            (
                scalar_destination,
                BitVector::from_u64(0x7fff_ffff, 32).unwrap(),
            ),
            (scalar_left, BitVector::from_u64(0x4000_0000, 32).unwrap()),
            (scalar_right, packed(128, 32, &scalar_right_lanes)),
            (regmap::REG_FPSR, BitVector::zero(32).unwrap()),
        ],
    );
    assert_eq!(
        environment.register(simd(6, 128)),
        Some(&BitVector::from_u64(expected, 128).unwrap())
    );
    assert_eq!(fpsr(&environment), 1 << 27);
}

#[test]
fn multiply_long_observes_both_saturation_points_across_low_high_and_indexed_forms() {
    let destination = simd(9, 128);
    let left = simd(10, 128);
    let right = simd(11, 128);
    let left_lanes = [
        0x8000, 0x8000, 0xffff, 0x4000, 0x8000, 0x8000, 0x0002, 0x7fff,
    ];
    let right_lanes = [
        0x8000, 0x8000, 0x4000, 0xffff, 0x8000, 0x8000, 0x0003, 0x8000,
    ];
    let accumulator = [0x8000_0000, 0x7fff_ffff, 0x4000_0000, 0xc000_0000];

    for (mnemonic, high, accumulate) in [
        ("SQDMULL", false, None),
        ("SQDMULL2", true, None),
        ("SQDMLAL", false, Some(false)),
        ("SQDMLAL2", true, Some(false)),
        ("SQDMLSL", false, Some(true)),
        ("SQDMLSL2", true, Some(true)),
    ] {
        for indexed in [false, true] {
            let base = usize::from(high) * 4;
            let mut saturated = false;
            let expected = (0..4)
                .map(|lane| {
                    let a = left_lanes[base + lane];
                    let b = if indexed {
                        right_lanes[7]
                    } else {
                        right_lanes[base + lane]
                    };
                    let (value, lane_saturated) = match accumulate {
                        Some(subtract) => long_mac_lane(accumulator[lane], a, b, 16, subtract),
                        None => long_product_lane(a, b, 16),
                    };
                    saturated |= lane_saturated;
                    value
                })
                .collect::<Vec<_>>();
            let instruction = vector_instruction(
                destination,
                left,
                right,
                (32, 4),
                indexed.then_some((16, 7)),
            );
            let environment = execute(
                mnemonic,
                &instruction,
                &[
                    (destination, packed(128, 32, &accumulator)),
                    (left, packed(128, 16, &left_lanes)),
                    (right, packed(128, 16, &right_lanes)),
                    (regmap::REG_FPSR, BitVector::from_u64(0x125, 32).unwrap()),
                ],
            );
            assert_eq!(
                environment.register(destination),
                Some(&packed(128, 32, &expected)),
                "{mnemonic} indexed={indexed}"
            );
            assert!(saturated, "{mnemonic} must hit an adversarial saturation");
            assert_eq!(fpsr(&environment), 0x0800_0125, "{mnemonic}");
        }
    }

    let dst64 = simd(12, 64);
    let lhs32 = simd(13, 32);
    let rhs32 = simd(14, 32);
    let scalar = scalar_instruction(dst64, lhs32, rhs32, None);
    let (expected, saturated) = long_product_lane(0x8000_0000, 0x8000_0000, 32);
    assert!(saturated, "32-bit minimum product needs the 65th bit");
    let environment = execute(
        "SQDMULL",
        &scalar,
        &[
            (lhs32, BitVector::from_u64(0x8000_0000, 32).unwrap()),
            (rhs32, BitVector::from_u64(0x8000_0000, 32).unwrap()),
            (regmap::REG_FPSR, BitVector::zero(32).unwrap()),
        ],
    );
    assert_eq!(
        environment.register(simd(12, 128)),
        Some(&BitVector::from_u64(expected, 128).unwrap())
    );
    assert_eq!(fpsr(&environment), 1 << 27);

    let rhs_indexed = simd(15, 128);
    let rhs_lanes = [0, 1, 0x7fff_ffff, 0x8000_0000];
    let indexed = scalar_instruction(dst64, lhs32, rhs_indexed, Some((32, 3)));
    for (mnemonic, accumulator, subtract) in [
        ("SQDMLAL", 0x7fff_ffff_ffff_ffff, false),
        ("SQDMLSL", 0x8000_0000_0000_0000, true),
    ] {
        let (expected, saturated) =
            long_mac_lane(accumulator, 0x8000_0000, rhs_lanes[3], 32, subtract);
        assert!(saturated);
        let environment = execute(
            mnemonic,
            &indexed,
            &[
                (dst64, BitVector::from_u64(accumulator, 64).unwrap()),
                (lhs32, BitVector::from_u64(0x8000_0000, 32).unwrap()),
                (rhs_indexed, packed(128, 32, &rhs_lanes)),
                (regmap::REG_FPSR, BitVector::zero(32).unwrap()),
            ],
        );
        assert_eq!(
            environment.register(simd(12, 128)),
            Some(&BitVector::from_u64(expected, 128).unwrap()),
            "scalar indexed {mnemonic}"
        );
        assert_eq!(fpsr(&environment), 1 << 27);
    }

    let fitting = scalar_instruction(dst64, lhs32, rhs32, None);
    let environment = execute(
        "SQDMULL",
        &fitting,
        &[
            (lhs32, BitVector::from_u64(1, 32).unwrap()),
            (rhs32, BitVector::from_u64(2, 32).unwrap()),
            (regmap::REG_FPSR, BitVector::from_u64(0x125, 32).unwrap()),
        ],
    );
    assert_eq!(fpsr(&environment), 0x125, "non-saturating QC remains clear");
}

#[test]
fn destination_source_and_index_aliases_snapshot_before_the_write() {
    let register = simd(16, 128);
    let lanes = [
        0x8000, 0x8000, 0xffff, 0x4000, 0x2000, 0xe000, 0x7fff, 0x8000,
    ];
    let original = packed(128, 16, &lanes);

    let high_alias = vector_instruction(register, register, register, (16, 8), Some((16, 7)));
    let expected = lanes
        .iter()
        .copied()
        .map(|accumulator| high_mac_lane(accumulator, accumulator, lanes[7], 16, false).0)
        .collect::<Vec<_>>();
    let environment = execute(
        "SQRDMLAH",
        &high_alias,
        &[
            (register, original.clone()),
            (regmap::REG_FPSR, BitVector::zero(32).unwrap()),
        ],
    );
    assert_eq!(
        environment.register(register),
        Some(&packed(128, 16, &expected)),
        "high multiply-accumulate must use the original aliased index and accumulator"
    );

    let long_alias = vector_instruction(register, register, register, (32, 4), Some((16, 7)));
    let expected = (0..4)
        .map(|lane| {
            let accumulator = lanes[lane * 2] | (lanes[lane * 2 + 1] << 16);
            long_mac_lane(accumulator, lanes[4 + lane], lanes[7], 16, false).0
        })
        .collect::<Vec<_>>();
    let environment = execute(
        "SQDMLAL2",
        &long_alias,
        &[
            (register, original),
            (regmap::REG_FPSR, BitVector::zero(32).unwrap()),
        ],
    );
    assert_eq!(
        environment.register(register),
        Some(&packed(128, 32, &expected)),
        "long high-half multiply-accumulate must snapshot all aliased views"
    );
}
