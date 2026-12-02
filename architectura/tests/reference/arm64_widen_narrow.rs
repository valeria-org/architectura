//! Independent concrete checks for fixed-width AArch64 AdvSIMD widening,
//! high-narrowing, saturating-narrowing, and multiply-long programs.
//!
//! Expected values are computed lane-by-lane with ordinary Rust integer
//! arithmetic. They do not reuse the semantic program's operation graph.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST};
use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, DecodedImmediate, FlowClass, InsnView, NoState, OpKind, OperandView, Pattern,
    RegisterDesc, SemEntry,
};

#[macro_use]
#[path = "support/shard.rs"]
mod shard;

#[derive(Clone)]
struct WidenInsn {
    operands: Vec<OperandView>,
    shape: Option<(u16, u16)>,
    width: u16,
    lanes: Vec<Option<(u16, u32)>>,
}

impl InsnView for WidenInsn {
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

fn vector(number: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, 128)
}

/// A scalar SIMD&FP register view (`Bn`/`Hn`/`Sn`/`Dn`), which lives in the
/// vector bank; a 32-bit register in the GPR bank would take the
/// zero-extending X write contract instead.
fn scalar(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, bits)
}

fn mask(bits: u16) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn signed(value: u64, bits: u16) -> i64 {
    let value = value & mask(bits);
    if bits == 64 {
        value as i64
    } else {
        ((value << (64 - bits)) as i64) >> (64 - bits)
    }
}

fn packed(register_bits: u16, element_bits: u16, elements: &[u64]) -> BitVector {
    let mut result = BitVector::zero(register_bits).expect("valid register width");
    for (lane, element) in elements.iter().copied().enumerate() {
        result = insert_element(
            &result,
            &BitVector::from_u64(element & mask(element_bits), element_bits)
                .expect("valid element width"),
            lane as u32,
        )
        .expect("lane fits register");
    }
    result
}

fn vector_insn(operands: Vec<RegisterDesc>, shape: (u16, u16)) -> WidenInsn {
    WidenInsn {
        operands: operands.into_iter().map(OperandView::Register).collect(),
        shape: Some(shape),
        width: 128,
        lanes: vec![None; 3],
    }
}

fn absolute_difference(a: u64, b: u64, bits: u16, is_signed: bool) -> u64 {
    let (a, b) = if is_signed {
        (i128::from(signed(a, bits)), i128::from(signed(b, bits)))
    } else {
        (i128::from(a), i128::from(b))
    };
    (a - b).unsigned_abs() as u64
}

#[test]
fn absolute_difference_all_arrangements_wrap_accumulators_and_snapshot_aliases() {
    use architectura::reference::extract_element;
    let families = [
        ("SABD", true, false, false, false),
        ("UABD", false, false, false, false),
        ("SABA", true, false, false, true),
        ("UABA", false, false, false, true),
        ("SHSUB", true, false, false, false),
        ("UHSUB", false, false, false, false),
        ("SABDL", true, true, false, false),
        ("UABDL", false, true, false, false),
        ("SABDL2", true, true, true, false),
        ("UABDL2", false, true, true, false),
        ("SABAL", true, true, false, true),
        ("UABAL", false, true, false, true),
        ("SABAL2", true, true, true, true),
        ("UABAL2", false, true, true, true),
    ];
    for (name, is_signed, long, high, accumulate) in families {
        for narrow in [8_u16, 16, 32] {
            for active in [64_u16, 128] {
                if long && active == 64 {
                    continue;
                }
                let wide = if long { narrow * 2 } else { narrow };
                let count = active / wide;
                let offset = if high { count } else { 0 };
                let maximum = mask(narrow);
                let midpoint = 1 << (narrow - 1);
                let samples = [
                    midpoint,
                    midpoint - 1,
                    maximum,
                    0,
                    1,
                    maximum - 1,
                    midpoint + 1,
                    midpoint - 2,
                    7,
                    13,
                    maximum - 11,
                    midpoint + 9,
                    23,
                    maximum - 3,
                    midpoint - 4,
                    29,
                ];
                for (rd, rn, rm) in [(0, 1, 2), (1, 1, 2), (2, 1, 2), (0, 1, 1), (31, 31, 31)] {
                    for rotation in 0..samples.len() {
                        let mut initial = [0, 1, 2, 31]
                            .into_iter()
                            .map(|number| {
                                let values = (0..128 / narrow)
                                    .map(|i| {
                                        samples[(usize::from(i) + rotation + number as usize * 3)
                                            % samples.len()]
                                    })
                                    .collect::<Vec<_>>();
                                (vector(number), packed(128, narrow, &values))
                            })
                            .collect::<Vec<_>>();
                        // A saturated-looking old accumulator must wrap and
                        // leave FPSR unchanged; it must not set sticky QC.
                        if rd != rn && rd != rm {
                            initial
                                .iter_mut()
                                .find(|(r, _)| *r == vector(rd))
                                .unwrap()
                                .1 = BitVector::ones(128).unwrap();
                        }
                        let cell = |number| {
                            &initial
                                .iter()
                                .find(|(r, _)| *r == vector(number))
                                .unwrap()
                                .1
                        };
                        let expected = (0..count)
                            .map(|lane| {
                                let a = extract_element(cell(rn), u32::from(lane + offset), narrow)
                                    .unwrap()
                                    .low_u64();
                                let b = extract_element(cell(rm), u32::from(lane + offset), narrow)
                                    .unwrap()
                                    .low_u64();
                                let old = if accumulate {
                                    extract_element(cell(rd), u32::from(lane), wide)
                                        .unwrap()
                                        .low_u64()
                                } else {
                                    0
                                };
                                let difference = if matches!(name, "SHSUB" | "UHSUB") {
                                    let a = if is_signed {
                                        i128::from(signed(a, narrow))
                                    } else {
                                        i128::from(a)
                                    };
                                    let b = if is_signed {
                                        i128::from(signed(b, narrow))
                                    } else {
                                        i128::from(b)
                                    };
                                    ((a - b) >> 1) as u64
                                } else {
                                    absolute_difference(a, b, narrow, is_signed)
                                };
                                old.wrapping_add(difference) & mask(wide)
                            })
                            .collect::<Vec<_>>();
                        let fp_status = if rotation % 2 == 0 { 0x11 } else { 0x0800_0011 };
                        initial.push((
                            regmap::REG_FPSR,
                            BitVector::from_u64(fp_status, 32).unwrap(),
                        ));
                        let mut insn =
                            vector_insn(vec![vector(rd), vector(rn), vector(rm)], (wide, count));
                        insn.width = active;
                        let env = execute(name, &insn, &initial);
                        assert_eq!(env.register(vector(rd)), Some(&packed(128, wide, &expected)), "{name} narrow={narrow} active={active} rd={rd} rn={rn} rm={rm} rotation={rotation}");
                        assert_eq!(
                            env.register(regmap::REG_FPSR),
                            Some(&BitVector::from_u64(fp_status, 32).unwrap())
                        );
                        for source in [rn, rm] {
                            if source != rd {
                                assert_eq!(
                                    env.register(vector(source)),
                                    Some(
                                        &initial
                                            .iter()
                                            .find(|(r, _)| *r == vector(source))
                                            .unwrap()
                                            .1
                                    )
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
fn absolute_difference_matches_every_byte_pair_at_narrow_and_wide_destinations() {
    for (name, is_signed, wide, accumulate) in [
        ("SABD", true, 8, false),
        ("UABD", false, 8, false),
        ("SABA", true, 8, true),
        ("UABA", false, 8, true),
        ("SHSUB", true, 8, false),
        ("UHSUB", false, 8, false),
        ("SABDL", true, 16, false),
        ("UABDL", false, 16, false),
        ("SABAL", true, 16, true),
        ("UABAL", false, 16, true),
    ] {
        let count = 128 / wide;
        let insn = vector_insn(vec![vector(0), vector(1), vector(2)], (wide, count));
        for first in (0..65536_u32).step_by(usize::from(count)) {
            let pairs = (first..first + u32::from(count))
                .map(|pair| (u64::from(pair >> 8), u64::from(pair & 255)))
                .collect::<Vec<_>>();
            let a = pairs.iter().map(|&(a, _)| a).collect::<Vec<_>>();
            let b = pairs.iter().map(|&(_, b)| b).collect::<Vec<_>>();
            let expected = pairs
                .iter()
                .map(|&(a, b)| {
                    let old = if accumulate { mask(wide) } else { 0 };
                    let difference = if matches!(name, "SHSUB" | "UHSUB") {
                        let a = if is_signed {
                            i128::from(signed(a, 8))
                        } else {
                            i128::from(a)
                        };
                        let b = if is_signed {
                            i128::from(signed(b, 8))
                        } else {
                            i128::from(b)
                        };
                        ((a - b) >> 1) as u64
                    } else {
                        absolute_difference(a, b, 8, is_signed)
                    };
                    old.wrapping_add(difference) & mask(wide)
                })
                .collect::<Vec<_>>();
            let env = execute(
                name,
                &insn,
                &[
                    (vector(0), BitVector::ones(128).unwrap()),
                    (vector(1), packed(128, 8, &a)),
                    (vector(2), packed(128, 8, &b)),
                ],
            );
            assert_eq!(
                env.register(vector(0)),
                Some(&packed(128, wide, &expected)),
                "{name} pair batch={first}"
            );
        }
    }
}

#[test]
fn shift_accumulate_matches_widened_oracle_at_all_counts_and_aliases() {
    for elem in [8_u16, 16, 32, 64] {
        for active in [64_u16, 128] {
            if elem == 64 && active == 64 {
                continue;
            }
            let count = usize::from(active / elem);
            for alias in [false, true] {
                let dst = vector(0);
                let src = vector(if alias { 0 } else { 1 });
                let source = (0..count)
                    .map(|i| [mask(elem), 1 << (elem - 1), 0, (1 << (elem - 1)) - 1][i % 4])
                    .collect::<Vec<_>>();
                let old = if alias {
                    source.clone()
                } else {
                    (0..count)
                        .map(|i| (mask(elem) - i as u64) & mask(elem))
                        .collect::<Vec<_>>()
                };
                for shift in 1..=elem {
                    let insn = WidenInsn {
                        operands: vec![
                            OperandView::Register(dst),
                            OperandView::Register(src),
                            OperandView::Immediate(
                                DecodedImmediate::try_from_u64(u64::from(shift), 8).unwrap(),
                            ),
                        ],
                        shape: Some((elem, count as u16)),
                        width: active,
                        lanes: vec![None; 3],
                    };
                    let mut initial = vec![(dst, packed(128, elem, &old))];
                    if !alias {
                        initial.push((src, packed(128, elem, &source)));
                    }
                    for (name, is_signed, rounded) in [
                        ("SSRA", true, false),
                        ("USRA", false, false),
                        ("SRSRA", true, true),
                        ("URSRA", false, true),
                    ] {
                        let expected = old
                            .iter()
                            .zip(&source)
                            .map(|(&acc, &value)| {
                                let v = if is_signed {
                                    i128::from(signed(value, elem))
                                } else {
                                    i128::from(value)
                                };
                                let rounded_value = if rounded {
                                    v + (1_i128 << (shift - 1))
                                } else {
                                    v
                                };
                                acc.wrapping_add((rounded_value >> shift) as u64) & mask(elem)
                            })
                            .collect::<Vec<_>>();
                        let environment = execute(name, &insn, &initial);
                        assert_eq!(
                            environment.register(dst),
                            Some(&packed(128, elem, &expected)),
                            "{name}/{elem}/{active} shift={shift} alias={alias}"
                        );
                    }
                }
            }
        }
    }
    // Scalar D forms have no arrangement and still clear the vector parent.
    for shift in [1_u64, 32, 64] {
        for (name, is_signed, rounded) in [
            ("SSRA", true, false),
            ("USRA", false, false),
            ("SRSRA", true, true),
            ("URSRA", false, true),
        ] {
            let insn = WidenInsn {
                operands: vec![
                    OperandView::Register(scalar(0, 64)),
                    OperandView::Register(scalar(1, 64)),
                    OperandView::Immediate(DecodedImmediate::try_from_u64(shift, 8).unwrap()),
                ],
                shape: None,
                width: 64,
                lanes: vec![None; 3],
            };
            let source = u64::MAX;
            let v = if is_signed {
                -1_i128
            } else {
                i128::from(source)
            };
            let result = 17_u64.wrapping_add(
                ((v + if rounded { 1_i128 << (shift - 1) } else { 0 }) >> shift) as u64,
            );
            let environment = execute(
                name,
                &insn,
                &[
                    (scalar(0, 64), BitVector::from_u64(17, 64).unwrap()),
                    (scalar(1, 64), BitVector::from_u64(source, 64).unwrap()),
                ],
            );
            assert_eq!(
                environment.register(vector(0)),
                Some(&BitVector::from_u128(u128::from(result), 128).unwrap())
            );
        }
    }
}

#[test]
fn fixed_shift_long_selects_halves_and_retains_signed_bit_patterns() {
    for narrow in [8_u16, 16, 32] {
        let wide = narrow * 2;
        let count = usize::from(128 / wide);
        let samples = if narrow == 8 {
            (0..256).collect::<Vec<u64>>()
        } else {
            vec![
                0,
                1,
                mask(narrow),
                1 << (narrow - 1),
                (1 << (narrow - 1)) - 1,
                mask(narrow) - 1,
                0x1234,
                0x7654,
            ]
        };
        for batch in samples.chunks(count) {
            let low = (0..count)
                .map(|i| batch[i % batch.len()])
                .collect::<Vec<_>>();
            let high = low.iter().map(|&x| x ^ mask(narrow)).collect::<Vec<_>>();
            let source = packed(128, narrow, &[low.clone(), high.clone()].concat());
            for (name, upper) in [("SHLL", false), ("SHLL2", true)] {
                for (rd, rn) in [(0, 1), (1, 1), (31, 31)] {
                    let insn = WidenInsn {
                        operands: vec![
                            OperandView::Register(vector(rd)),
                            OperandView::Register(vector(rn)),
                            OperandView::Immediate(
                                DecodedImmediate::try_from_u64(u64::from(narrow), 8).unwrap(),
                            ),
                        ],
                        shape: Some((wide, count as u16)),
                        width: 128,
                        lanes: vec![None; 3],
                    };
                    let expected = if upper { &high } else { &low }
                        .iter()
                        .map(|&x| x << narrow)
                        .collect::<Vec<_>>();
                    let fp_status = if rd == rn { 0x11 } else { 0x0800_0011 };
                    let mut initial = vec![
                        (vector(rn), source.clone()),
                        (
                            regmap::REG_FPSR,
                            BitVector::from_u64(fp_status, 32).unwrap(),
                        ),
                    ];
                    if rd != rn {
                        initial.push((vector(rd), BitVector::ones(128).unwrap()));
                    }
                    let env = execute(name, &insn, &initial);
                    assert_eq!(
                        env.register(vector(rd)),
                        Some(&packed(128, wide, &expected)),
                        "{name} narrow={narrow} rd={rd}"
                    );
                    assert_eq!(
                        env.register(regmap::REG_FPSR),
                        Some(&BitVector::from_u64(fp_status, 32).unwrap())
                    );
                }
            }
        }
    }
}

#[test]
fn shift_narrow_matches_rounding_carry_and_preserves_the_correct_half() {
    for narrow in [8_u16, 16, 32] {
        let wide = narrow * 2;
        let source_count = usize::from(128 / wide);
        for alias in [false, true] {
            let dst = vector(0);
            let src = vector(if alias { 0 } else { 1 });
            let values = (0..source_count)
                .map(|i| [mask(wide), 1 << (wide - 1), 0x55, 0][i % 4])
                .collect::<Vec<_>>();
            let source = packed(128, wide, &values);
            let old = if alias {
                source.clone()
            } else {
                BitVector::from_u128(u128::MAX, 128).unwrap()
            };
            for shift in 1..=narrow {
                for (name, high, rounded) in [
                    ("SHRN", false, false),
                    ("SHRN2", true, false),
                    ("RSHRN", false, true),
                    ("RSHRN2", true, true),
                ] {
                    let insn = WidenInsn {
                        operands: vec![
                            OperandView::Register(dst),
                            OperandView::Register(src),
                            OperandView::Immediate(
                                DecodedImmediate::try_from_u64(u64::from(shift), 8).unwrap(),
                            ),
                        ],
                        shape: Some((narrow, (if high { 128 } else { 64 }) / narrow)),
                        width: if high { 128 } else { 64 },
                        lanes: vec![None; 3],
                    };
                    let result = values
                        .iter()
                        .map(|&v| {
                            (((u128::from(v) + if rounded { 1_u128 << (shift - 1) } else { 0 })
                                >> shift) as u64)
                                & mask(narrow)
                        })
                        .collect::<Vec<_>>();
                    let low_result = packed(128, narrow, &result).low_u64();
                    let expected = if high {
                        (u128::from(low_result) << 64) | u128::from(old.low_u64())
                    } else {
                        u128::from(low_result)
                    };
                    let mut initial = vec![(dst, old.clone())];
                    if !alias {
                        initial.push((src, source.clone()));
                    }
                    let environment = execute(name, &insn, &initial);
                    assert_eq!(
                        environment.register(dst),
                        Some(&BitVector::from_u128(expected, 128).unwrap()),
                        "{name}/{wide} shift={shift} alias={alias}"
                    );
                }
            }
        }
    }
}

fn execute(
    mnemonic: &'static str,
    instruction: &WidenInsn,
    registers: &[(RegisterDesc, BitVector)],
) -> ConcreteEnvironment {
    let program = programs::program_for(mnemonic).expect("widen/narrow program");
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

#[test]
fn add_sub_wide_selects_low_or_high_narrow_lanes() {
    let destination = vector(0);
    let wide = vector(1);
    let narrow = vector(2);
    let instruction = vector_insn(vec![destination, wide, narrow], (16, 8));
    let wide_lanes: [u64; 8] = [
        0x0001, 0x7fff, 0x8000, 0xffff, 0x1234, 0xff00, 0x00ff, 0xaaaa,
    ];
    let narrow_lanes = [
        0x01, 0x7f, 0x80, 0xff, 0x40, 0xc0, 0x02, 0xfe, 0x10, 0xf0, 0x7e, 0x82, 0x55, 0xaa, 0x00,
        0xff,
    ];

    for (mnemonic, signed_narrow, subtract, high) in [
        ("SADDW", true, false, false),
        ("UADDW", false, false, false),
        ("SSUBW", true, true, false),
        ("USUBW", false, true, false),
        ("SADDW2", true, false, true),
        ("UADDW2", false, false, true),
        ("SSUBW2", true, true, true),
        ("USUBW2", false, true, true),
    ] {
        let expected = (0..8)
            .map(|lane| {
                let narrow = narrow_lanes[lane + usize::from(high) * 8];
                let narrow = if signed_narrow {
                    signed(narrow, 8) as u64
                } else {
                    narrow
                };
                if subtract {
                    wide_lanes[lane].wrapping_sub(narrow) & 0xffff
                } else {
                    wide_lanes[lane].wrapping_add(narrow) & 0xffff
                }
            })
            .collect::<Vec<_>>();
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (wide, packed(128, 16, &wide_lanes)),
                (narrow, packed(128, 8, &narrow_lanes)),
            ],
        );
        assert_eq!(
            environment.register(destination),
            Some(&packed(128, 16, &expected)),
            "{mnemonic}"
        );
    }
}

fn high_narrow_lane(left: u64, right: u64, wide_bits: u16, subtract: bool, round: bool) -> u64 {
    let wide_mask = mask(wide_bits);
    let narrow_bits = wide_bits / 2;
    let arithmetic = if subtract {
        left.wrapping_sub(right)
    } else {
        left.wrapping_add(right)
    } & wide_mask;
    let rounding = if round { 1_u64 << (narrow_bits - 1) } else { 0 };
    (arithmetic.wrapping_add(rounding) & wide_mask) >> narrow_bits
}

#[test]
fn high_narrow_wraps_before_extracting_and_preserves_only_second_form_low_half() {
    let destination = vector(3);
    let left = vector(4);
    let right = vector(5);
    let left_lanes = [
        0xffff, 0xff80, 0x7fff, 0x8000, 0x00ff, 0x0100, 0x1234, 0xabcd,
    ];
    let right_lanes = [
        0x0001, 0x0080, 0x0001, 0xffff, 0x0001, 0x0080, 0x4321, 0x1111,
    ];
    let old = [
        0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee,
        0xee,
    ];

    for (mnemonic, subtract, round, high) in [
        ("ADDHN", false, false, false),
        ("SUBHN", true, false, false),
        ("RADDHN", false, true, false),
        ("RSUBHN", true, true, false),
        ("ADDHN2", false, false, true),
        ("SUBHN2", true, false, true),
        ("RADDHN2", false, true, true),
        ("RSUBHN2", true, true, true),
    ] {
        let result = left_lanes
            .iter()
            .copied()
            .zip(right_lanes)
            .map(|(a, b)| high_narrow_lane(a, b, 16, subtract, round))
            .collect::<Vec<_>>();
        let mut expected = if high { old[..8].to_vec() } else { Vec::new() };
        expected.extend(result);
        if !high {
            expected.extend([0; 8]);
        }
        let instruction = vector_insn(
            vec![destination, left, right],
            if high { (8, 16) } else { (8, 8) },
        );
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (destination, packed(128, 8, &old)),
                (left, packed(128, 16, &left_lanes)),
                (right, packed(128, 16, &right_lanes)),
            ],
        );
        assert_eq!(
            environment.register(destination),
            Some(&packed(128, 8, &expected)),
            "{mnemonic}"
        );
    }
}

#[derive(Clone, Copy)]
enum SaturatingKind {
    Signed,
    Unsigned,
    SignedToUnsigned,
}

fn saturating_narrow_lane(value: u64, wide_bits: u16, kind: SaturatingKind) -> (u64, bool) {
    let narrow_bits = wide_bits / 2;
    match kind {
        SaturatingKind::Signed => {
            let value = signed(value, wide_bits);
            let minimum = -(1_i64 << (narrow_bits - 1));
            let maximum = (1_i64 << (narrow_bits - 1)) - 1;
            (
                value.clamp(minimum, maximum) as u64 & mask(narrow_bits),
                value < minimum || value > maximum,
            )
        }
        SaturatingKind::Unsigned => {
            let value = value & mask(wide_bits);
            let maximum = mask(narrow_bits);
            (value.min(maximum), value > maximum)
        }
        SaturatingKind::SignedToUnsigned => {
            let value = signed(value, wide_bits);
            let maximum = mask(narrow_bits) as i64;
            (value.clamp(0, maximum) as u64, value < 0 || value > maximum)
        }
    }
}

#[test]
fn saturating_narrows_clamp_every_lane_sticky_set_qc_and_handle_scalar_forms() {
    let destination = vector(6);
    let source = vector(7);
    let signed_source = [
        0x0000, 0x007f, 0x0080, 0x00ff, 0xff80, 0xff7f, 0xffff, 0x1234,
    ];
    let unsigned_source = [
        0x0000, 0x00ff, 0x0100, 0xffff, 0x0080, 0x0001, 0x1234, 0x00fe,
    ];
    let old = [
        0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee,
        0xee,
    ];

    for (mnemonic, kind, high) in [
        ("SQXTN", SaturatingKind::Signed, false),
        ("UQXTN", SaturatingKind::Unsigned, false),
        ("SQXTUN", SaturatingKind::SignedToUnsigned, false),
        ("SQXTN2", SaturatingKind::Signed, true),
        ("UQXTN2", SaturatingKind::Unsigned, true),
        ("SQXTUN2", SaturatingKind::SignedToUnsigned, true),
    ] {
        let source_lanes = match kind {
            SaturatingKind::Unsigned => &unsigned_source,
            SaturatingKind::Signed | SaturatingKind::SignedToUnsigned => &signed_source,
        };
        let narrowed = source_lanes
            .iter()
            .copied()
            .map(|value| saturating_narrow_lane(value, 16, kind).0)
            .collect::<Vec<_>>();
        let mut expected = if high { old[..8].to_vec() } else { Vec::new() };
        expected.extend(narrowed);
        if !high {
            expected.extend([0; 8]);
        }
        let instruction = vector_insn(
            vec![destination, source],
            if high { (8, 16) } else { (8, 8) },
        );
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (destination, packed(128, 8, &old)),
                (source, packed(128, 16, source_lanes)),
                (regmap::REG_FPSR, BitVector::from_u64(0x125, 32).unwrap()),
            ],
        );
        assert_eq!(
            environment.register(destination),
            Some(&packed(128, 8, &expected)),
            "{mnemonic}"
        );
        assert_eq!(
            environment
                .register(regmap::REG_FPSR)
                .map(BitVector::low_u64),
            Some(0x0800_0125),
            "{mnemonic} sticky-sets FPSR.QC"
        );
    }

    let fitting = [
        0x0000, 0x0001, 0x007f, 0xff80, 0xffff, 0x0040, 0xffc0, 0x0002,
    ];
    let instruction = vector_insn(vec![destination, source], (8, 8));
    let environment = execute(
        "SQXTN",
        &instruction,
        &[
            (source, packed(128, 16, &fitting)),
            (regmap::REG_FPSR, BitVector::from_u64(0x125, 32).unwrap()),
        ],
    );
    assert_eq!(
        environment
            .register(regmap::REG_FPSR)
            .map(BitVector::low_u64),
        Some(0x125),
        "a non-saturating narrow preserves a clear QC bit and unrelated FPSR state"
    );

    for (mnemonic, kind, destination_bits, source_bits, source_value, expected) in [
        ("SQXTN", SaturatingKind::Signed, 8, 16, 0x0080, 0x7f),
        ("UQXTN", SaturatingKind::Unsigned, 16, 32, 0x1_0000, 0xffff),
        (
            "SQXTUN",
            SaturatingKind::SignedToUnsigned,
            32,
            64,
            u64::MAX,
            0,
        ),
    ] {
        let dst = scalar(20, destination_bits);
        let src = scalar(21, source_bits);
        let instruction = WidenInsn {
            operands: vec![OperandView::Register(dst), OperandView::Register(src)],
            shape: None,
            width: destination_bits,
            lanes: vec![None; 2],
        };
        assert_eq!(
            saturating_narrow_lane(source_value, source_bits, kind).0,
            expected
        );
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (src, BitVector::from_u64(source_value, source_bits).unwrap()),
                (regmap::REG_FPSR, BitVector::zero(32).unwrap()),
            ],
        );
        assert_eq!(
            environment.register(dst),
            Some(&BitVector::from_u64(expected, destination_bits).unwrap()),
            "scalar {mnemonic}"
        );
        assert_eq!(
            environment
                .register(regmap::REG_FPSR)
                .map(BitVector::low_u64),
            Some(1 << 27),
            "scalar {mnemonic} sets QC"
        );
    }
}

#[test]
fn multiply_long_covers_vector_high_indexed_and_scalar_profiles() {
    let destination = vector(8);
    let left = vector(9);
    let right = vector(10);
    let left_bytes = [
        0x80, 0x7f, 0xff, 0x02, 0x10, 0xf0, 0x55, 0xaa, 0x03, 0xfd, 0x40, 0xc0, 0x7e, 0x82, 0x01,
        0xff,
    ];
    let right_bytes = [
        0x02, 0x02, 0x80, 0xff, 0x10, 0x10, 0xaa, 0x55, 0xfe, 0x02, 0x04, 0xfc, 0x82, 0x7e, 0xff,
        0x03,
    ];
    let instruction = vector_insn(vec![destination, left, right], (16, 8));
    for (mnemonic, is_signed, high) in [
        ("SMULL", true, false),
        ("UMULL", false, false),
        ("SMULL2", true, true),
        ("UMULL2", false, true),
    ] {
        let base = usize::from(high) * 8;
        let expected = (0..8)
            .map(|lane| {
                let a = left_bytes[base + lane];
                let b = right_bytes[base + lane];
                if is_signed {
                    (signed(a, 8) * signed(b, 8)) as u64 & 0xffff
                } else {
                    (a * b) & 0xffff
                }
            })
            .collect::<Vec<_>>();
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (left, packed(128, 8, &left_bytes)),
                (right, packed(128, 8, &right_bytes)),
            ],
        );
        assert_eq!(
            environment.register(destination),
            Some(&packed(128, 16, &expected)),
            "{mnemonic}"
        );
    }

    let left_halves = [
        0x8000, 0x7fff, 0xffff, 0x0002, 0x0010, 0xfff0, 0x5555, 0xaaaa,
    ];
    let right_halves = [
        0x0002, 0x0003, 0x8000, 0xffff, 0x0010, 0x0100, 0x0004, 0x0005,
    ];
    for (mnemonic, is_signed, high) in [("SMULL", true, false), ("UMULL2", false, true)] {
        let mut instruction = vector_insn(vec![destination, left, right], (32, 4));
        instruction.lanes[2] = Some((16, 3));
        let base = usize::from(high) * 4;
        let expected = (0..4)
            .map(|lane| {
                let a = left_halves[base + lane];
                let b = right_halves[3];
                if is_signed {
                    (signed(a, 16) * signed(b, 16)) as u64 & 0xffff_ffff
                } else {
                    (a * b) & 0xffff_ffff
                }
            })
            .collect::<Vec<_>>();
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (left, packed(128, 16, &left_halves)),
                (right, packed(128, 16, &right_halves)),
            ],
        );
        assert_eq!(
            environment.register(destination),
            Some(&packed(128, 32, &expected)),
            "indexed {mnemonic}"
        );
    }

    for (mnemonic, left_value, right_value, expected) in [
        ("SMULL", 0xffff_fffe, 3, (-6_i64) as u64),
        ("UMULL", u64::from(u32::MAX), 2, 0x1_ffff_fffe),
    ] {
        let dst = scalar(0, 64);
        let lhs = scalar(1, 32);
        let rhs = scalar(2, 32);
        let instruction = WidenInsn {
            operands: vec![
                OperandView::Register(dst),
                OperandView::Register(lhs),
                OperandView::Register(rhs),
            ],
            shape: None,
            width: 64,
            lanes: vec![None; 3],
        };
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (lhs, BitVector::from_u64(left_value, 32).unwrap()),
                (rhs, BitVector::from_u64(right_value, 32).unwrap()),
            ],
        );
        assert_eq!(
            environment.register(dst),
            Some(&BitVector::from_u64(expected, 64).unwrap()),
            "scalar {mnemonic}"
        );
    }
}

const SHIFT_NARROW_FAMILIES: [&str; 6] = [
    "SQSHRN", "UQSHRN", "SQRSHRN", "UQRSHRN", "SQSHRUN", "SQRSHRUN",
];

fn saturating_shift_oracle(name: &str, bits: u16, value: u64, shift: u16) -> (u64, bool) {
    let source_bits = if name == "SQSHLU" { bits } else { 2 * bits };
    let source = if name.starts_with('U') {
        i128::from(value & mask(source_bits))
    } else {
        i128::from(signed(value, source_bits))
    };
    let shifted = if name == "SQSHLU" {
        source << shift
    } else {
        (source
            + if name.contains("RSH") {
                1_i128 << (shift - 1)
            } else {
                0
            })
            >> shift
    };
    let unsigned_dest = name.starts_with('U') || name.contains("SHRUN") || name == "SQSHLU";
    let lower = if unsigned_dest {
        0
    } else {
        -(1_i128 << (bits - 1))
    };
    let upper = if unsigned_dest {
        i128::from(mask(bits))
    } else {
        (1_i128 << (bits - 1)) - 1
    };
    let clamped = shifted.clamp(lower, upper);
    (clamped as u64 & mask(bits), clamped != shifted)
}

#[allow(clippy::too_many_arguments)]
fn check_saturating_shift(
    name: &'static str,
    bits: u16,
    shift: u16,
    shape: Option<(u16, u16)>,
    high: bool,
    alias: bool,
    number: u32,
    values: &[u64],
    status: u64,
) {
    let source_bits = if name == "SQSHLU" { bits } else { 2 * bits };
    let count = shape.map_or(1, |(_, lanes)| if high { lanes / 2 } else { lanes });
    let dst = if shape.is_some() {
        vector(number)
    } else {
        scalar(number, bits)
    };
    let src_number = if alias { number } else { (number + 1) % 32 };
    let src = if shape.is_some() {
        vector(src_number)
    } else {
        scalar(src_number, source_bits)
    };
    let source_parent = packed(128, source_bits, values);
    let old_parent = if alias {
        source_parent.clone()
    } else {
        BitVector::ones(128).unwrap()
    };
    let mut initial = vec![
        (vector(number), old_parent.clone()),
        (regmap::REG_FPSR, BitVector::from_u64(status, 32).unwrap()),
    ];
    if !alias {
        initial.push((vector(src_number), source_parent.clone()));
    }
    if shape.is_none() {
        initial.push((src, BitVector::from_u64(values[0], source_bits).unwrap()));
    }
    let mut expected = if high {
        BitVector::from_u64(old_parent.low_u64(), 128).unwrap()
    } else {
        BitVector::zero(if shape.is_some() { 128 } else { bits }).unwrap()
    };
    let mut qc = false;
    for lane in 0..count {
        let (out, saturated) =
            saturating_shift_oracle(name, bits, values[usize::from(lane)], shift);
        qc |= saturated;
        expected = insert_element(
            &expected,
            &BitVector::from_u64(out, bits).unwrap(),
            u32::from(lane + if high { count } else { 0 }),
        )
        .unwrap();
    }
    let insn = WidenInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(src),
            OperandView::Immediate(DecodedImmediate::try_from_u64(u64::from(shift), 8).unwrap()),
        ],
        shape,
        width: shape.map_or(bits, |(b, n)| b * n),
        lanes: vec![None; 3],
    };
    let environment = execute(name, &insn, &initial);
    assert_eq!(
        environment.register(dst),
        Some(&expected),
        "{name} bits={bits} shift={shift} shape={shape:?} alias={alias}"
    );
    assert_eq!(
        environment
            .register(regmap::REG_FPSR)
            .map(BitVector::low_u64),
        Some(status | (u64::from(qc) << 27)),
        "{name} QC bits={bits} shift={shift}"
    );
    if !alias {
        assert_eq!(
            environment.register(src),
            if shape.is_some() {
                Some(&source_parent)
            } else {
                initial.iter().find(|(r, _)| *r == src).map(|(_, v)| v)
            }
        );
    }
}

sharded_tests!(saturating_shift_narrow_exhausts_every_halfword_and_shift;
    part_0, part_1, part_2, part_3,
);
fn saturating_shift_narrow_exhausts_every_halfword_and_shift(mut shard: shard::Shard) {
    for name in SHIFT_NARROW_FAMILIES {
        for shift in 1..=8 {
            if !shard.take() {
                continue;
            }
            for first in (0..65536_u32).step_by(8) {
                let values = (first..first + 8).map(u64::from).collect::<Vec<_>>();
                check_saturating_shift(
                    name,
                    8,
                    shift,
                    Some((8, 8)),
                    false,
                    false,
                    0,
                    &values,
                    if first & 8 == 0 { 0x125 } else { 0x0800_0125 },
                );
            }
        }
    }
}

#[test]
fn saturating_shift_narrow_boundaries_aliases_scalars_and_preserved_halves() {
    for base_name in SHIFT_NARROW_FAMILIES {
        for bits in [8_u16, 16, 32] {
            let source_bits = 2 * bits;
            for shift in 1..=bits {
                let halfway = 1_i128 << (shift - 1);
                let dest_sign = 1_i128 << (bits - 1);
                let upper = if base_name.starts_with('U') || base_name.contains("SHRUN") {
                    i128::from(mask(bits))
                } else {
                    dest_sign - 1
                };
                let mut samples = vec![
                    0,
                    1,
                    mask(source_bits),
                    mask(source_bits) - 1,
                    1 << (source_bits - 1),
                    (1 << (source_bits - 1)) - 1,
                ];
                // All threshold sides, including negative ties that round to
                // zero and signed/unsigned overflow after retaining carry.
                for raw in [0, upper, upper + 1, -dest_sign, -dest_sign - 1] {
                    for delta in [-halfway - 1, -halfway, -halfway + 1, -1, 0, 1, halfway] {
                        samples.push(((raw << shift) + delta) as u64 & mask(source_bits));
                    }
                }
                for form in 0..3 {
                    let high = form == 1;
                    let name: &'static str = if high {
                        match base_name {
                            "SQSHRN" => "SQSHRN2",
                            "UQSHRN" => "UQSHRN2",
                            "SQRSHRN" => "SQRSHRN2",
                            "UQRSHRN" => "UQRSHRN2",
                            "SQSHRUN" => "SQSHRUN2",
                            _ => "SQRSHRUN2",
                        }
                    } else {
                        base_name
                    };
                    let count = if form == 2 { 1 } else { 64 / bits };
                    let shape = if form == 2 {
                        None
                    } else {
                        Some((bits, if high { 128 / bits } else { 64 / bits }))
                    };
                    for first in 0..samples.len() {
                        let values = (0..if form == 2 { 128 / source_bits } else { count })
                            .map(|i| samples[(first + usize::from(i)) % samples.len()])
                            .collect::<Vec<_>>();
                        for alias in [false, true] {
                            for status in [0x125, 0x0800_0125] {
                                check_saturating_shift(
                                    name,
                                    bits,
                                    shift,
                                    shape,
                                    high,
                                    alias,
                                    if alias { 31 } else { 0 },
                                    &values,
                                    status,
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
fn signed_to_unsigned_left_shift_all_bytes_and_wide_immediates() {
    for bits in [8_u16, 16, 32, 64] {
        let samples = [
            0,
            1,
            2,
            (1 << (bits - 1)) - 1,
            1 << (bits - 1),
            (1 << (bits - 1)) + 1,
            mask(bits) - 1,
            mask(bits),
        ];
        for shift in 0..bits {
            for form in 0..3 {
                if bits == 64 && form == 0 {
                    continue;
                }
                let shape = if form == 2 {
                    None
                } else {
                    Some((bits, (64_u16 << form) / bits))
                };
                let count = 128 / bits;
                let rotations = if bits == 8 { 256 } else { samples.len() };
                for first in 0..rotations {
                    let values = (0..count)
                        .map(|i| {
                            if bits == 8 {
                                (first as u64 + u64::from(i)) & 255
                            } else {
                                samples[(first + usize::from(i)) % samples.len()]
                            }
                        })
                        .collect::<Vec<_>>();
                    for alias in [false, true] {
                        for status in [0x125, 0x0800_0125] {
                            check_saturating_shift(
                                "SQSHLU",
                                bits,
                                shift,
                                shape,
                                false,
                                alias,
                                if alias { 31 } else { 0 },
                                &values,
                                status,
                            );
                        }
                    }
                }
            }
        }
    }
}
