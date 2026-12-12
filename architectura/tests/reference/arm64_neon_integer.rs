//! Independent concrete checks for common fixed-width AArch64 Advanced-SIMD
//! integer programs. These intentionally exercise signed extrema, saturation,
//! sticky FPSR.QC, and shift-count boundaries rather than merely inspecting the
//! emitted action vocabulary.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, DecodedImmediate, FlowClass, InsnView, NoState, OperandView, RegisterDesc,
    SemProgram,
};

#[derive(Clone)]
struct NeonInsn {
    operands: Vec<OperandView>,
    shape: (u16, u16),
}

impl InsnView for NeonInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        self.shape.0 * self.shape.1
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

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn fpsr() -> RegisterDesc {
    regmap::REG_FPSR
}

fn adjusted_shift_oracle(name: &str, bits: u16, value: u64, count: u64) -> (u64, bool) {
    let signed = name.starts_with('S');
    let rounding = name.contains('R');
    let saturating = name.contains('Q');
    let shift = count as u8 as i8;
    let value = if signed {
        i128::from(((value << (64 - bits)) as i64) >> (64 - bits))
    } else {
        i128::from(value)
    };
    let lower = if signed { -(1_i128 << (bits - 1)) } else { 0 };
    let upper = if signed {
        (1_i128 << (bits - 1)) - 1
    } else {
        i128::from(low_mask(bits))
    };
    if shift >= bits as i8 {
        return if saturating && value != 0 {
            (
                if value < 0 { lower } else { upper } as u64 & low_mask(bits),
                true,
            )
        } else {
            (0, false)
        };
    }
    let raw = if shift >= 0 {
        value << shift
    } else {
        let right = -(i16::from(shift));
        if right > bits as i16 {
            if !rounding && value < 0 {
                -1
            } else {
                0
            }
        } else {
            (value + if rounding { 1_i128 << (right - 1) } else { 0 }) >> right
        }
    };
    let out = if saturating {
        raw.clamp(lower, upper)
    } else {
        raw
    };
    (out as u64 & low_mask(bits), saturating && out != raw)
}

#[allow(clippy::too_many_arguments)] // Independent shape, operand and status cases.
fn check_adjusted_shift(
    name: &str,
    bits: u16,
    count: usize,
    scalar: bool,
    alias: u32,
    data: &[u64],
    counts: &[u64],
    immediate_count: Option<u64>,
    status: u64,
) {
    let view_bits = if scalar { bits } else { 128 };
    let rd = match alias {
        1 => 1,
        2 => 2,
        3 => 31,
        _ => 0,
    };
    let (rn, rm) = if alias == 3 { (31, 31) } else { (1, 2) };
    let effective_counts = if alias == 3 { data } else { counts };
    let insn = NeonInsn {
        operands: vec![
            OperandView::Register(vector(rd, view_bits)),
            OperandView::Register(vector(rn, view_bits)),
            immediate_count
                .map(immediate)
                .unwrap_or(OperandView::Register(vector(rm, view_bits))),
        ],
        shape: (bits, count as u16),
    };
    let mut expected = vec![0; usize::from(128 / bits)];
    let mut qc = false;
    for lane in 0..count {
        let (out, saturated) = adjusted_shift_oracle(
            name,
            bits,
            data[lane],
            immediate_count.unwrap_or(effective_counts[lane]),
        );
        expected[lane] = out;
        qc |= saturated;
    }
    let mut initial = vec![
        (vector(rn, 128), packed(data, bits)),
        (fpsr(), BitVector::from_u64(status, 32).unwrap()),
    ];
    if rn != rm {
        initial.push((vector(rm, 128), packed(counts, bits)));
    }
    if scalar {
        initial.push((
            vector(rn, bits),
            BitVector::from_u64(data[0], bits).unwrap(),
        ));
        if rn != rm {
            initial.push((
                vector(rm, bits),
                BitVector::from_u64(counts[0], bits).unwrap(),
            ));
        }
    }
    let env = execute(name, programs::program_for(name).unwrap(), &insn, &initial);
    assert_eq!(env.register(vector(rd, 128)), Some(&packed(&expected, bits)), "{name} bits={bits} count={count} scalar={scalar} alias={alias} immediate={immediate_count:?}");
    assert_eq!(
        env.register(fpsr()).unwrap().low_u64(),
        status | (u64::from(qc) << 27),
        "{name} QC"
    );
}

#[test]
fn adjusted_shifts_match_every_byte_value_and_count() {
    for name in ["SRSHL", "URSHL", "SQSHL", "UQSHL", "SQRSHL", "UQRSHL"] {
        for start in (0..65536).step_by(16) {
            let data = (start..start + 16)
                .map(|x| (x & 255) as u64)
                .collect::<Vec<_>>();
            let counts = (start..start + 16)
                .map(|x| (x >> 8) as u64)
                .collect::<Vec<_>>();
            check_adjusted_shift(name, 8, 16, false, 0, &data, &counts, None, 0x125);
        }
    }
}

#[test]
fn adjusted_shifts_cover_all_count_bytes_at_wider_extrema() {
    for bits in [16, 32, 64] {
        let sign = 1_u64 << (bits - 1);
        let samples = [
            0,
            1,
            2,
            sign - 1,
            sign,
            sign + 1,
            low_mask(bits) - 1,
            low_mask(bits),
        ];
        let lanes = usize::from(128 / bits);
        for byte in 0..256 {
            let counts = vec![(low_mask(bits) & !255) | byte; lanes];
            for data in samples.chunks(lanes) {
                for name in ["SRSHL", "URSHL", "SQSHL", "UQSHL", "SQRSHL", "UQRSHL"] {
                    check_adjusted_shift(name, bits, lanes, false, 0, data, &counts, None, 0x125);
                }
            }
        }
    }
}

#[test]
fn adjusted_shifts_cover_aliases_scalar_forms_inactive_lanes_and_immediates() {
    for bits in [8, 16, 32, 64] {
        let sign = 1_u64 << (bits - 1);
        let samples = [
            0,
            1,
            2,
            sign - 1,
            sign,
            sign + 1,
            low_mask(bits) - 1,
            low_mask(bits),
        ];
        let full = usize::from(128 / bits);
        let boundaries = [
            0,
            1,
            bits - 1,
            bits,
            bits + 1,
            127,
            255,
            254,
            256 - (bits - 1),
            256 - bits,
            255 - bits,
            128,
        ];
        for scalar in [false, true] {
            for active in [64, 128] {
                if scalar && active == 128 || !scalar && bits == 64 && active == 64 {
                    continue;
                }
                let lanes = if scalar {
                    1
                } else {
                    usize::from(active / bits)
                };
                for rotation in 0..samples.len() {
                    let data = (0..full)
                        .map(|lane| {
                            if lane < lanes {
                                samples[(lane + rotation) % 8]
                            } else {
                                sign
                            }
                        })
                        .collect::<Vec<_>>();
                    for &byte in &boundaries {
                        let counts = vec![(low_mask(bits) & !255) | u64::from(byte); full];
                        for name in ["SRSHL", "URSHL", "SQSHL", "UQSHL", "SQRSHL", "UQRSHL"] {
                            if scalar && bits != 64 && !name.contains('Q') {
                                continue;
                            }
                            for alias in 0..4 {
                                check_adjusted_shift(
                                    name,
                                    bits,
                                    lanes,
                                    scalar,
                                    alias,
                                    &data,
                                    &counts,
                                    None,
                                    if rotation % 2 == 0 {
                                        0x125
                                    } else {
                                        0x0800_0125
                                    },
                                );
                            }
                        }
                    }
                    for shift in 0..u64::from(bits) {
                        for name in ["SQSHL", "UQSHL"] {
                            for alias in [0, 1] {
                                check_adjusted_shift(
                                    name,
                                    bits,
                                    lanes,
                                    scalar,
                                    alias,
                                    &data,
                                    &vec![0; full],
                                    Some(shift),
                                    0x125,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn saturation_oracle(name: &str, source: u64, old: u64, bits: u16) -> (u64, bool) {
    let signed = |x: u64| i128::from(((x << (64 - bits)) as i64) >> (64 - bits));
    let signed_min = -(1_i128 << (bits - 1));
    let signed_max = (1_i128 << (bits - 1)) - 1;
    let (raw, lower, upper) = match name {
        "SQABS" => (signed(source).abs(), signed_min, signed_max),
        "SQNEG" => (-signed(source), signed_min, signed_max),
        "SUQADD" => (i128::from(source) + signed(old), signed_min, signed_max),
        "USQADD" => (
            signed(source) + i128::from(old),
            0,
            i128::from(low_mask(bits)),
        ),
        _ => unreachable!(),
    };
    let clamped = raw.clamp(lower, upper);
    (clamped as u64 & low_mask(bits), raw != clamped)
}

#[allow(clippy::too_many_arguments)] // Independent shape, operand and status cases.
fn check_two_operand_saturation(
    name: &str,
    bits: u16,
    count: usize,
    scalar: bool,
    alias: bool,
    source: &[u64],
    old: &[u64],
    status: u64,
) {
    let rd = if alias { 31 } else { 0 };
    let view_bits = if scalar { bits } else { 128 };
    let insn = NeonInsn {
        operands: vec![
            OperandView::Register(vector(rd, view_bits)),
            OperandView::Register(vector(31, view_bits)),
        ],
        shape: (bits, count as u16),
    };
    let mut expected = vec![0; usize::from(128 / bits)];
    let mut saturated = false;
    for lane in 0..count {
        let (value, sat) = saturation_oracle(
            name,
            source[lane],
            if alias { source[lane] } else { old[lane] },
            bits,
        );
        expected[lane] = value;
        saturated |= sat;
    }
    let mut initial = vec![
        (vector(31, 128), packed(source, bits)),
        (fpsr(), BitVector::from_u64(status, 32).unwrap()),
    ];
    if !alias {
        initial.push((vector(rd, 128), packed(old, bits)));
    }
    if scalar {
        initial.push((
            vector(31, bits),
            BitVector::from_u64(source[0], bits).unwrap(),
        ));
        if !alias {
            initial.push((vector(rd, bits), BitVector::from_u64(old[0], bits).unwrap()));
        }
    }
    let environment = execute(name, programs::program_for(name).unwrap(), &insn, &initial);
    assert_eq!(
        environment.register(vector(rd, 128)),
        Some(&packed(&expected, bits)),
        "{name} bits={bits} count={count} scalar={scalar} alias={alias}"
    );
    assert_eq!(
        environment.register(fpsr()).unwrap().low_u64(),
        status | (u64::from(saturated) << 27),
        "{name} sticky QC"
    );
    if !alias {
        assert_eq!(
            environment.register(vector(31, 128)),
            Some(&packed(source, bits))
        );
    }
}

#[test]
fn unary_and_mixed_saturation_cover_extrema_arrangements_aliases_and_sticky_qc() {
    for bits in [8, 16, 32, 64] {
        let minimum = 1_u64 << (bits - 1);
        let samples = [
            0,
            1,
            2,
            minimum - 1,
            minimum,
            minimum + 1,
            low_mask(bits) - 1,
            low_mask(bits),
        ];
        let full = usize::from(128 / bits);
        for scalar in [false, true] {
            for active in [64, 128] {
                if scalar && active == 128 || !scalar && bits == 64 && active == 64 {
                    continue;
                }
                let count = if scalar {
                    1
                } else {
                    usize::from(active / bits)
                };
                for rotation in 0..samples.len() {
                    // Inactive source lanes include the saturating unary input.
                    let mut source = vec![minimum; full];
                    let mut old = vec![low_mask(bits); full];
                    for lane in 0..count {
                        source[lane] = samples[(lane + rotation) % samples.len()];
                        old[lane] = samples[(lane * 3 + rotation * 5) % samples.len()];
                    }
                    for name in ["SQABS", "SQNEG", "SUQADD", "USQADD"] {
                        for alias in [false, true] {
                            for status in [0x125, 0x0800_0125] {
                                check_two_operand_saturation(
                                    name, bits, count, scalar, alias, &source, &old, status,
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
fn unary_and_mixed_saturation_match_all_byte_inputs_and_pairs() {
    for name in ["SQABS", "SQNEG", "SUQADD", "USQADD"] {
        let total = if matches!(name, "SQABS" | "SQNEG") {
            256
        } else {
            65536
        };
        for start in (0..total).step_by(16) {
            let source = (start..start + 16)
                .map(|x| (x & 255) as u64)
                .collect::<Vec<_>>();
            let old = (start..start + 16)
                .map(|x| (x >> 8) as u64)
                .collect::<Vec<_>>();
            check_two_operand_saturation(name, 8, 16, false, false, &source, &old, 0x11);
        }
    }
}

fn immediate(value: u64) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, 8).expect("small NEON immediate"))
}

fn low_mask(bits: u16) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn packed(values: &[u64], elem_bits: u16) -> BitVector {
    let total_bits = elem_bits * u16::try_from(values.len()).expect("small lane count");
    let mut result = BitVector::zero(total_bits).expect("valid packed width");
    for (lane, value) in values.iter().copied().enumerate() {
        let element =
            BitVector::from_u64(value & low_mask(elem_bits), elem_bits).expect("valid lane width");
        result = insert_element(&result, &element, lane as u32).expect("lane in range");
    }
    result
}

fn execute(
    mnemonic: &str,
    program: &'static SemProgram,
    insn: &impl InsnView,
    registers: &[(RegisterDesc, BitVector)],
) -> ConcreteEnvironment {
    let mut environment = ConcreteEnvironment::new();
    for (register, value) in registers {
        environment
            .set_register(*register, value.clone())
            .expect("test register width matches its value");
    }
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} table row"));
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry,
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    environment
}

#[test]
fn reductions_and_sha1h_clear_the_scalar_destinations_q_parent() {
    let low = 0xff06_0504_0302_0180u64;
    let high = 0xffff_ffff_0000_0002u64;
    let widened_sum = i64::from(low as i32) + i64::from((low >> 32) as i32) + 2 - 1;
    let registers = [
        (
            vector(0, 128),
            BitVector::from_limbs(128, &[u64::MAX; 2]).unwrap(),
        ),
        (
            vector(1, 128),
            BitVector::from_limbs(128, &[low, high]).unwrap(),
        ),
        (vector(1, 64), BitVector::from_u64(low, 64).unwrap()),
        (
            vector(1, 32),
            BitVector::from_u64(low as u32 as u64, 32).unwrap(),
        ),
    ];
    for (name, program, word, expected) in [
        ("ADDV", &programs::ADDV, 0x0e31_b820_u32, 0x94),
        ("SMAXV", &programs::SMAXV, 0x0e30_a820, 6),
        ("SMINV", &programs::SMINV, 0x0e31_a820, 0x80),
        ("UMAXV", &programs::UMAXV, 0x2e30_a820, 0xff),
        ("UMINV", &programs::UMINV, 0x2e31_a820, 1),
        ("UADDLV", &programs::UADDLV, 0x2e30_3820, 0x194),
        ("SADDLV", &programs::SADDLV, 0x4eb0_3820, widened_sum as u64),
        (
            "SHA1H",
            &programs::SHA1H,
            0x5e28_0820,
            u64::from((low as u32).rotate_left(30)),
        ),
    ] {
        let bytes = word.to_le_bytes();
        let decoded = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE).decode();
        let insn = architectura::arm64::decode::FarmInsn::try_from(decoded).unwrap();
        let env = execute(name, program, &insn, &registers);
        assert_eq!(
            env.register(vector(0, 128)).unwrap().limbs(),
            [expected, 0],
            "{name}"
        );
    }
}

#[test]
fn scalar_saturating_arithmetic_and_element_moves_write_all_of_q() {
    let registers = [
        (
            vector(0, 128),
            BitVector::from_limbs(128, &[u64::MAX; 2]).unwrap(),
        ),
        (vector(0, 16), BitVector::from_u64(0xffff, 16).unwrap()),
        (
            vector(1, 128),
            BitVector::from_limbs(128, &[0x4000, 0xcd00_0000_0000_0000]).unwrap(),
        ),
        (vector(1, 16), BitVector::from_u64(0x4000, 16).unwrap()),
        (vector(2, 16), BitVector::from_u64(0x4001, 16).unwrap()),
        (fpsr(), BitVector::zero(32).unwrap()),
    ];
    for (name, word, expected, saturated) in [
        ("SQADD", 0x5e62_0c20_u32, 0x7fff, true),
        ("SQXTN", 0x5e21_4820, 0x7f, true),
        ("SQSHRN", 0x5f0d_9420, 0x7f, true),
        ("SQDMULL", 0x5e62_d020, 0x2000_8000, false),
        ("SQDMULH", 0x5e62_b420, 0x2000, false),
        ("SQRDMULH", 0x7e62_b420, 0x2001, false),
        ("SQRDMLAH", 0x7e42_8420, 0x2000, false),
        ("MOV", 0x5e1f_0420, 0xcd, false),
    ] {
        let bytes = word.to_le_bytes();
        let decoded = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE).decode();
        let insn = architectura::arm64::decode::FarmInsn::try_from(decoded).unwrap();
        let env = execute(
            name,
            programs::program_for(name).unwrap(),
            &insn,
            &registers,
        );
        assert_eq!(
            env.register(vector(0, 128)).unwrap().limbs(),
            [expected, 0],
            "{name}"
        );
        assert_eq!(
            env.register(fpsr()).unwrap().low_u64(),
            u64::from(saturated) << 27,
            "{name} QC"
        );
    }
}

fn binary_insn(dst: RegisterDesc, a: RegisterDesc, b: RegisterDesc) -> NeonInsn {
    NeonInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(a),
            OperandView::Register(b),
        ],
        shape: (8, 16),
    }
}

fn polynomial_product(a: u8, b: u8) -> u8 {
    // Multiply polynomial coefficients independently in a wide Rust integer.
    let mut product = 0_u16;
    for i in 0..8 {
        for j in 0..8 {
            if (a & (1 << i)) != 0 && (b & (1 << j)) != 0 {
                product ^= 1 << (i + j);
            }
        }
    }
    product as u8
}

#[test]
fn polynomial_byte_multiply_matches_every_byte_pair() {
    let dst = vector(0, 128);
    let a = vector(1, 128);
    let b = vector(2, 128);
    let insn = binary_insn(dst, a, b);
    for left in 0..=255_u64 {
        for base in (0..=255_u64).step_by(16) {
            let rhs = (base..base + 16).collect::<Vec<_>>();
            let expected = rhs
                .iter()
                .map(|&right| u64::from(polynomial_product(left as u8, right as u8)))
                .collect::<Vec<_>>();
            let environment = execute(
                "PMUL",
                &programs::PMUL,
                &insn,
                &[(a, packed(&[left; 16], 8)), (b, packed(&rhs, 8))],
            );
            assert_eq!(
                environment.register(dst),
                Some(&packed(&expected, 8)),
                "left={left:x}, rhs_base={base:x}"
            );
        }
    }
}

#[test]
fn polynomial_byte_multiply_snapshots_aliases_and_clears_q0_high_half() {
    for lanes in [8, 16] {
        for (dst_id, a_id, b_id) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (0, 1, 1), (1, 1, 1)] {
            let dst = vector(dst_id, 128);
            let a = vector(a_id, 128);
            let b = vector(b_id, 128);
            let lhs = [
                0, 1, 0x80, 0xff, 0x57, 0x83, 0x55, 0xaa, 3, 5, 7, 11, 13, 17, 19, 23,
            ];
            let rhs = if a_id == b_id {
                lhs
            } else {
                [
                    0xff, 0x80, 2, 0xff, 0x83, 0x57, 0xaa, 0x55, 23, 19, 17, 13, 11, 7, 5, 3,
                ]
            };
            let mut initial = vec![
                (dst, BitVector::from_u128(u128::MAX, 128).unwrap()),
                (a, packed(&lhs, 8)),
            ];
            if a_id != b_id {
                initial.push((b, packed(&rhs, 8)));
            }
            let insn = NeonInsn {
                operands: vec![
                    OperandView::Register(dst),
                    OperandView::Register(a),
                    OperandView::Register(b),
                ],
                shape: (8, lanes),
            };
            let mut expected = [0_u64; 16];
            for i in 0..usize::from(lanes) {
                expected[i] = u64::from(polynomial_product(lhs[i] as u8, rhs[i] as u8));
            }
            let environment = execute("PMUL", &programs::PMUL, &insn, &initial);
            assert_eq!(environment.register(dst), Some(&packed(&expected, 8)));
        }
    }
}

#[test]
fn pairwise_minmax_matches_signed_and_unsigned_oracles_with_all_aliases() {
    // All six legal arrangements, signed extrema, alternating values, and
    // alias combinations; Q=0 must clear a previously nonzero high half.
    for elem_bits in [8_u16, 16, 32] {
        for active_bits in [64_u16, 128] {
            let lanes = usize::from(active_bits / elem_bits);
            let mask = low_mask(elem_bits);
            let edge = 1_u64 << (elem_bits - 1);
            let a = (0..lanes)
                .map(|i| [0, mask, edge, edge - 1, 1, edge + 1, 17, 3][i % 8])
                .collect::<Vec<_>>();
            let b = (0..lanes)
                .map(|i| [mask, 0, edge - 1, edge, 2, edge - 2, 9, 5][i % 8])
                .collect::<Vec<_>>();
            for (dst_id, a_id, b_id) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (0, 1, 1), (1, 1, 1)] {
                let dst = vector(dst_id, 128);
                let lhs = vector(a_id, 128);
                let rhs = vector(b_id, 128);
                let actual_b = if a_id == b_id { &a } else { &b };
                let left = packed(&a, elem_bits).zero_extend(128).unwrap();
                let right = packed(actual_b, elem_bits).zero_extend(128).unwrap();
                let mut initial = vec![
                    (dst, BitVector::from_u128(u128::MAX, 128).unwrap()),
                    (lhs, left),
                ];
                if a_id != b_id {
                    initial.push((rhs, right));
                }
                let insn = NeonInsn {
                    operands: vec![
                        OperandView::Register(dst),
                        OperandView::Register(lhs),
                        OperandView::Register(rhs),
                    ],
                    shape: (elem_bits, lanes as u16),
                };
                for (mnemonic, signed, maximum) in [
                    ("SMAXP", true, true),
                    ("SMINP", true, false),
                    ("UMAXP", false, true),
                    ("UMINP", false, false),
                ] {
                    let signed_value = |v: u64| (v << (64 - elem_bits)) as i64 >> (64 - elem_bits);
                    let expected = a
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .chain(actual_b.as_chunks::<2>().0.iter())
                        .map(|pair| {
                            let greater = if signed {
                                signed_value(pair[0]) > signed_value(pair[1])
                            } else {
                                pair[0] > pair[1]
                            };
                            if greater == maximum {
                                pair[0]
                            } else {
                                pair[1]
                            }
                        })
                        .collect::<Vec<_>>();
                    let environment = execute(
                        mnemonic,
                        programs::program_for(mnemonic).unwrap(),
                        &insn,
                        &initial,
                    );
                    assert_eq!(
                        environment.register(dst),
                        Some(&packed(&expected, elem_bits).zero_extend(128).unwrap()),
                        "{mnemonic} {elem_bits}/{active_bits} alias={dst_id}/{a_id}/{b_id}"
                    );
                }
            }
        }
    }
}

#[test]
fn abs_minmax_and_saturation_match_independent_i8_reference() {
    let dst = vector(0, 128);
    let lhs = vector(1, 128);
    let rhs = vector(2, 128);
    let a = [
        0x00, 0x01, 0x7f, 0x80, 0xff, 0x78, 0xc8, 0x0a, 0x81, 0x40, 0xc0, 0xfe, 0x55, 0xaa, 0x7e,
        0x82,
    ];
    let b = [
        0x00, 0xff, 0x01, 0xff, 0x80, 0x78, 0x64, 0x14, 0x7f, 0x40, 0xc0, 0x02, 0xaa, 0x55, 0x7e,
        0x82,
    ];

    let unary = NeonInsn {
        operands: vec![OperandView::Register(dst), OperandView::Register(lhs)],
        shape: (8, 16),
    };
    let abs_expected: Vec<_> = a
        .iter()
        .map(|value| (*value as u8 as i8).wrapping_abs() as u8 as u64)
        .collect();
    let environment = execute("ABS", &programs::ABS, &unary, &[(lhs, packed(&a, 8))]);
    assert_eq!(environment.register(dst), Some(&packed(&abs_expected, 8)));

    let binary = binary_insn(dst, lhs, rhs);
    for (mnemonic, program, signed, maximum) in [
        ("SMAX", &programs::SMAX, true, true),
        ("UMAX", &programs::UMAX, false, true),
        ("SMIN", &programs::SMIN, true, false),
        ("UMIN", &programs::UMIN, false, false),
    ] {
        let expected: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(left, right)| {
                if signed {
                    let left = *left as u8 as i8;
                    let right = right as u8 as i8;
                    (if maximum {
                        left.max(right)
                    } else {
                        left.min(right)
                    }) as u8 as u64
                } else if maximum {
                    u64::from((*left as u8).max(right as u8))
                } else {
                    u64::from((*left as u8).min(right as u8))
                }
            })
            .collect();
        let environment = execute(
            mnemonic,
            program,
            &binary,
            &[(lhs, packed(&a, 8)), (rhs, packed(&b, 8))],
        );
        assert_eq!(
            environment.register(dst),
            Some(&packed(&expected, 8)),
            "{mnemonic}"
        );
    }

    for (mnemonic, program, signed, subtract) in [
        ("SQADD", &programs::SQADD, true, false),
        ("UQADD", &programs::UQADD, false, false),
        ("SQSUB", &programs::SQSUB, true, true),
        ("UQSUB", &programs::UQSUB, false, true),
    ] {
        let expected: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(left, right)| {
                if signed {
                    let left = *left as u8 as i8;
                    let right = right as u8 as i8;
                    let result = if subtract {
                        left.saturating_sub(right)
                    } else {
                        left.saturating_add(right)
                    };
                    result as u8 as u64
                } else {
                    let result = if subtract {
                        (*left as u8).saturating_sub(right as u8)
                    } else {
                        (*left as u8).saturating_add(right as u8)
                    };
                    u64::from(result)
                }
            })
            .collect();
        let environment = execute(
            mnemonic,
            program,
            &binary,
            &[
                (lhs, packed(&a, 8)),
                (rhs, packed(&b, 8)),
                (fpsr(), BitVector::from_u64(0x125, 32).unwrap()),
            ],
        );
        assert_eq!(
            environment.register(dst),
            Some(&packed(&expected, 8)),
            "{mnemonic}"
        );
        assert_eq!(
            environment.register(fpsr()).map(BitVector::low_u64),
            Some(0x0800_0125),
            "{mnemonic} sticky-sets FPSR.QC"
        );
    }

    // A non-saturating execution preserves an already-clear QC bit and every
    // unrelated FPSR bit.
    let zeros = [0_u64; 16];
    let environment = execute(
        "SQADD",
        &programs::SQADD,
        &binary,
        &[
            (lhs, packed(&zeros, 8)),
            (rhs, packed(&zeros, 8)),
            (fpsr(), BitVector::from_u64(0x125, 32).unwrap()),
        ],
    );
    assert_eq!(
        environment.register(fpsr()).map(BitVector::low_u64),
        Some(0x125)
    );
}

#[test]
fn q0_forms_use_low_64_bits_and_clear_the_upper_half() {
    let dst = vector(0, 128);
    let lhs = vector(1, 128);
    let rhs = vector(2, 128);
    let a = [
        250, 2, 127, 128, 10, 20, 30, 40, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
    ];
    let b = [
        10, 3, 1, 255, 40, 30, 20, 10, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55,
    ];
    let binary = NeonInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(lhs),
            OperandView::Register(rhs),
        ],
        shape: (8, 8),
    };
    let mut saturated_expected = vec![0_u64; 16];
    for lane in 0..8 {
        saturated_expected[lane] = u64::from((a[lane] as u8).saturating_add(b[lane] as u8));
    }
    let environment = execute(
        "UQADD",
        &programs::UQADD,
        &binary,
        &[
            (lhs, packed(&a, 8)),
            (rhs, packed(&b, 8)),
            (fpsr(), BitVector::zero(32).unwrap()),
        ],
    );
    assert_eq!(
        environment.register(dst),
        Some(&packed(&saturated_expected, 8))
    );

    let insert = NeonInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(lhs),
            immediate(3),
        ],
        shape: (8, 8),
    };
    let mut insert_expected = vec![0_u64; 16];
    for lane in 0..8 {
        insert_expected[lane] = u64::from((a[lane] as u8 & 0x07) | ((b[lane] as u8) << 3));
    }
    let environment = execute(
        "SLI",
        &programs::SLI,
        &insert,
        &[(dst, packed(&a, 8)), (lhs, packed(&b, 8))],
    );
    assert_eq!(
        environment.register(dst),
        Some(&packed(&insert_expected, 8))
    );
}

#[test]
fn halving_rounding_and_insert_shifts_match_widened_reference() {
    let dst = vector(0, 128);
    let lhs = vector(1, 128);
    let rhs = vector(2, 128);
    let a = [
        0x80, 0x7f, 0xff, 0x01, 0x40, 0xc0, 0xfe, 0x02, 0x00, 0x55, 0xaa, 0x78, 0x88, 0x10, 0xf0,
        0x81,
    ];
    let b = [
        0x80, 0x7f, 0x01, 0xff, 0x40, 0xc0, 0x02, 0xfe, 0xff, 0xaa, 0x55, 0x78, 0x88, 0xf0, 0x10,
        0x7f,
    ];
    let binary = binary_insn(dst, lhs, rhs);

    for (mnemonic, program, signed, rounded) in [
        ("SHADD", &programs::SHADD, true, false),
        ("UHADD", &programs::UHADD, false, false),
        ("SRHADD", &programs::SRHADD, true, true),
        ("URHADD", &programs::URHADD, false, true),
    ] {
        let expected: Vec<_> = a
            .iter()
            .zip(b)
            .map(|(left, right)| {
                if signed {
                    let sum = i16::from(*left as u8 as i8)
                        + i16::from(right as u8 as i8)
                        + i16::from(rounded);
                    ((sum >> 1) as i8) as u8 as u64
                } else {
                    let sum = u16::from(*left as u8) + u16::from(right as u8) + u16::from(rounded);
                    u64::from((sum >> 1) as u8)
                }
            })
            .collect();
        let environment = execute(
            mnemonic,
            program,
            &binary,
            &[(lhs, packed(&a, 8)), (rhs, packed(&b, 8))],
        );
        assert_eq!(
            environment.register(dst),
            Some(&packed(&expected, 8)),
            "{mnemonic}"
        );
    }

    for shift in [1_u32, 3, 8] {
        let shifted = NeonInsn {
            operands: vec![
                OperandView::Register(dst),
                OperandView::Register(lhs),
                immediate(u64::from(shift)),
            ],
            shape: (8, 16),
        };
        for (mnemonic, program, signed) in [
            ("SRSHR", &programs::SRSHR, true),
            ("URSHR", &programs::URSHR, false),
        ] {
            let expected: Vec<_> = a
                .iter()
                .map(|value| {
                    let rounding = 1_u16 << (shift - 1);
                    if signed {
                        let widened = i16::from(*value as u8 as i8) + rounding as i16;
                        ((widened >> shift) as i8) as u8 as u64
                    } else {
                        u64::from(((u16::from(*value as u8) + rounding) >> shift) as u8)
                    }
                })
                .collect();
            let environment = execute(mnemonic, program, &shifted, &[(lhs, packed(&a, 8))]);
            assert_eq!(
                environment.register(dst),
                Some(&packed(&expected, 8)),
                "{mnemonic} #{shift}"
            );
        }

        for (mnemonic, program, left) in [
            ("SLI", &programs::SLI, true),
            ("SRI", &programs::SRI, false),
        ] {
            if left && shift == 8 {
                continue; // SLI's architectural immediate range is 0..esize-1.
            }
            let old = &a;
            let source = &b;
            let expected: Vec<_> = old
                .iter()
                .zip(source)
                .map(|(old, source)| {
                    let old = *old as u8;
                    let source = *source as u8;
                    if left {
                        let low_mask = if shift == 0 { 0 } else { (1_u16 << shift) - 1 } as u8;
                        u64::from((old & low_mask) | source.wrapping_shl(shift))
                    } else {
                        let high_mask = if shift == 8 {
                            u8::MAX
                        } else {
                            u8::MAX << (8 - shift)
                        };
                        let shifted_source = if shift == 8 { 0 } else { source >> shift };
                        u64::from((old & high_mask) | shifted_source)
                    }
                })
                .collect();
            let environment = execute(
                mnemonic,
                program,
                &shifted,
                &[(dst, packed(old, 8)), (lhs, packed(source, 8))],
            );
            assert_eq!(
                environment.register(dst),
                Some(&packed(&expected, 8)),
                "{mnemonic} #{shift}"
            );
        }
    }

    let sli_zero = NeonInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(lhs),
            immediate(0),
        ],
        shape: (8, 16),
    };
    let environment = execute(
        "SLI",
        &programs::SLI,
        &sli_zero,
        &[(dst, packed(&a, 8)), (lhs, packed(&b, 8))],
    );
    assert_eq!(
        environment.register(dst),
        Some(&packed(&b, 8)),
        "SLI #0 replaces every lane without a shift-by-width"
    );
}

#[test]
fn signed_low_and_unsigned_high_shift_left_long_select_exact_source_halves() {
    let dst = vector(0, 128);
    let low_source = vector(1, 64);
    let all_source = vector(2, 128);
    let low = [0x80, 0x7f, 0xff, 0x01, 0x40, 0xc0, 0x55, 0xaa];
    let all = [
        1, 2, 3, 4, 5, 6, 7, 8, 0x80, 0x7f, 0xff, 0x01, 0x40, 0xc0, 0x55, 0xaa,
    ];
    let shift = 3_u32;

    let sshll = NeonInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(low_source),
            immediate(u64::from(shift)),
        ],
        shape: (16, 8),
    };
    let signed_expected: Vec<_> = low
        .iter()
        .map(|value| u64::from((i16::from(*value as u8 as i8) << shift) as u16))
        .collect();
    let environment = execute(
        "SSHLL",
        &programs::SSHLL,
        &sshll,
        &[(low_source, packed(&low, 8))],
    );
    assert_eq!(
        environment.register(dst),
        Some(&packed(&signed_expected, 16))
    );

    let ushll2 = NeonInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(all_source),
            immediate(u64::from(shift)),
        ],
        shape: (16, 8),
    };
    let unsigned_expected: Vec<_> = all[8..]
        .iter()
        .map(|value| u64::from(u16::from(*value as u8) << shift))
        .collect();
    let environment = execute(
        "USHLL2",
        &programs::USHLL2,
        &ushll2,
        &[(all_source, packed(&all, 8))],
    );
    assert_eq!(
        environment.register(dst),
        Some(&packed(&unsigned_expected, 16))
    );
}

#[test]
fn cmtst_matches_an_independent_per_lane_intersection_oracle() {
    let dst = vector(0, 128);
    let lhs = vector(1, 128);
    let rhs = vector(2, 128);
    let left = [
        0x00, 0x01, 0x80, 0x55, 0xaa, 0xf0, 0x0f, 0x33, 0xcc, 0x7f, 0x40, 0x04, 0x08, 0x10, 0x20,
        0xff,
    ];
    let right = [
        0xff, 0x02, 0x80, 0xaa, 0x55, 0x0f, 0xf0, 0x0c, 0x30, 0x80, 0x40, 0x02, 0x18, 0x01, 0x60,
        0x00,
    ];
    let expected: Vec<_> = left
        .iter()
        .zip(right)
        .map(|(a, b)| if a & b != 0 { 0xff } else { 0 })
        .collect();
    let environment = execute(
        "CMTST",
        &programs::CMTST,
        &binary_insn(dst, lhs, rhs),
        &[(lhs, packed(&left, 8)), (rhs, packed(&right, 8))],
    );
    assert_eq!(environment.register(dst), Some(&packed(&expected, 8)));
}
