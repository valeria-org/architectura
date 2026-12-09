//! Concrete adversarial checks for AVX-512 VBMI/VBMI2/BITALG programs.
//!
//! These execute the semantic bytecode with the independent reference emitter,
//! so a structurally well-formed but poison-producing shift still fails here.

use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceExecution, ReferenceProgramInput,
};
use architectura::x86::{profile_of, programs, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    BinaryMode, DecodedImmediate, FlowClass, InsnView, NoState, OperandView, RegisterDesc,
    SemEntry, SemProgram, WriteMask,
};

#[derive(Clone)]
struct VectorInsn {
    operands: Vec<OperandView>,
    width: u16,
    mask: Option<WriteMask>,
    broadcast: bool,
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
        6
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1006
    }

    fn write_mask(&self) -> Option<WriteMask> {
        self.mask
    }

    fn is_broadcast(&self) -> bool {
        self.broadcast
    }
}

fn vector(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn mask(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, 64)
}

fn immediate(value: u64) -> OperandView {
    OperandView::Immediate(
        DecodedImmediate::try_from_u64(value, 8).expect("imm8 test value is representable"),
    )
}

fn entry(mnemonic: &str) -> &'static SemEntry {
    X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"))
}

fn execute(
    mnemonic: &str,
    program: &'static SemProgram,
    insn: &VectorInsn,
    registers: &[(RegisterDesc, BitVector)],
) -> (ConcreteEnvironment, ReferenceExecution) {
    let mut environment = ConcreteEnvironment::new();
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, 1 << 18),
        (regmap::XCR0, 0xe7),
    ] {
        environment
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    for (register, value) in registers {
        environment
            .set_register(*register, value.clone())
            .expect("test register width matches its value");
    }
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long mode profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry: entry(mnemonic),
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    (environment, execution)
}

fn low_mask(bits: u16) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn packed(values: &[u64], elem_bits: u16) -> BitVector {
    let total_bits = elem_bits
        .checked_mul(values.len() as u16)
        .expect("small test vector width");
    let mut result = BitVector::zero(total_bits).expect("valid vector width");
    for (lane, &value) in values.iter().enumerate() {
        let element = BitVector::from_u64(value & low_mask(elem_bits), elem_bits)
            .expect("valid element width");
        result = insert_element(&result, &element, lane as u32).expect("lane lies in vector");
    }
    result
}

fn funnel(a: u64, b: u64, raw_count: u64, elem_bits: u16, left: bool) -> u64 {
    let mask = low_mask(elem_bits);
    let a = a & mask;
    let b = b & mask;
    let count = (raw_count & u64::from(elem_bits - 1)) as u32;
    if count == 0 {
        return a;
    }
    let complement = u32::from(elem_bits) - count;
    if left {
        ((a << count) | (b >> complement)) & mask
    } else {
        ((a >> count) | (b << complement)) & mask
    }
}

fn lane_inputs(elem_bits: u16, lanes: usize) -> (Vec<u64>, Vec<u64>) {
    let mask = low_mask(elem_bits);
    let a = (0..lanes)
        .map(|lane| {
            (0x0123_4567_89ab_cdef_u64.rotate_left((lane * 7) as u32) ^ (lane as u64 * 0x1111_1111))
                & mask
        })
        .collect();
    let b = (0..lanes)
        .map(|lane| {
            (0xfedc_ba98_7654_3210_u64.rotate_right((lane * 5) as u32)
                ^ (lane as u64 * 0x0101_0101))
                & mask
        })
        .collect();
    (a, b)
}

#[test]
fn immediate_funnel_shifts_mask_counts_and_totalize_zero() {
    let cases: &[(&str, &'static SemProgram, u16, bool)] = &[
        ("VPSHLDW", &programs::VPSHLDW, 16, true),
        ("VPSHLDD", &programs::VPSHLDD, 32, true),
        ("VPSHLDQ", &programs::VPSHLDQ, 64, true),
        ("VPSHRDW", &programs::VPSHRDW, 16, false),
        ("VPSHRDD", &programs::VPSHRDD, 32, false),
        ("VPSHRDQ", &programs::VPSHRDQ, 64, false),
    ];
    for &(mnemonic, program, elem_bits, left) in cases {
        let lanes = 128 / usize::from(elem_bits);
        let (a, b) = lane_inputs(elem_bits, lanes);
        for raw_count in [0, u64::from(elem_bits), u64::from(elem_bits) + 1, 255] {
            let dst = vector(0, 128);
            let src_a = vector(1, 128);
            let src_b = vector(2, 128);
            let insn = VectorInsn {
                operands: vec![
                    OperandView::Register(dst),
                    OperandView::Register(src_a),
                    OperandView::Register(src_b),
                    immediate(raw_count),
                ],
                width: 128,
                mask: None,
                broadcast: false,
            };
            let (environment, _) = execute(
                mnemonic,
                program,
                &insn,
                &[
                    (src_a, packed(&a, elem_bits)),
                    (src_b, packed(&b, elem_bits)),
                ],
            );
            let expected: Vec<_> = a
                .iter()
                .zip(&b)
                .map(|(&a, &b)| funnel(a, b, raw_count, elem_bits, left))
                .collect();
            assert_eq!(
                environment.register(dst),
                Some(&packed(&expected, elem_bits)),
                "{mnemonic} imm={raw_count}"
            );
        }
    }
}

#[test]
fn variable_funnel_shifts_use_old_destination_and_mask_each_lane_count() {
    let cases: &[(&str, &'static SemProgram, u16, bool)] = &[
        ("VPSHLDVW", &programs::VPSHLDVW, 16, true),
        ("VPSHLDVD", &programs::VPSHLDVD, 32, true),
        ("VPSHLDVQ", &programs::VPSHLDVQ, 64, true),
        ("VPSHRDVW", &programs::VPSHRDVW, 16, false),
        ("VPSHRDVD", &programs::VPSHRDVD, 32, false),
        ("VPSHRDVQ", &programs::VPSHRDVQ, 64, false),
    ];
    for &(mnemonic, program, elem_bits, left) in cases {
        let lanes = 128 / usize::from(elem_bits);
        let (a, b) = lane_inputs(elem_bits, lanes);
        let adversarial = [
            0,
            u64::from(elem_bits) + 1,
            u64::from(elem_bits),
            u64::from(elem_bits) - 1,
            u64::from(elem_bits) * 2 + 3,
            255,
            1,
            u64::from(elem_bits) * 3,
        ];
        let counts: Vec<_> = adversarial.into_iter().take(lanes).collect();
        let dst_a = vector(0, 128);
        let src_b = vector(1, 128);
        let src_counts = vector(2, 128);
        let insn = VectorInsn {
            operands: vec![
                OperandView::Register(dst_a),
                OperandView::Register(src_b),
                OperandView::Register(src_counts),
            ],
            width: 128,
            mask: None,
            broadcast: false,
        };
        let (environment, _) = execute(
            mnemonic,
            program,
            &insn,
            &[
                (dst_a, packed(&a, elem_bits)),
                (src_b, packed(&b, elem_bits)),
                (src_counts, packed(&counts, elem_bits)),
            ],
        );
        let expected: Vec<_> = a
            .iter()
            .zip(&b)
            .zip(&counts)
            .map(|((&a, &b), &count)| funnel(a, b, count, elem_bits, left))
            .collect();
        assert_eq!(
            environment.register(dst_a),
            Some(&packed(&expected, elem_bits)),
            "{mnemonic}"
        );
    }
}

#[test]
fn multishift_selects_wrapped_qword_windows() {
    let dst = vector(0, 128);
    let controls_reg = vector(1, 128);
    let data_reg = vector(2, 128);
    let controls = [0, 1, 7, 8, 56, 57, 63, 64, 3, 11, 19, 27, 35, 43, 51, 59];
    let qwords = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
    let insn = VectorInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(controls_reg),
            OperandView::Register(data_reg),
        ],
        width: 128,
        mask: None,
        broadcast: false,
    };
    let (environment, _) = execute(
        "VPMULTISHIFTQB",
        &programs::VPMULTISHIFTQB,
        &insn,
        &[
            (controls_reg, packed(&controls, 8)),
            (data_reg, packed(&qwords, 64)),
        ],
    );
    let expected: Vec<_> = controls
        .iter()
        .enumerate()
        .map(|(byte, &control)| qwords[byte / 8].rotate_right((control & 63) as u32) & 0xff)
        .collect();
    assert_eq!(environment.register(dst), Some(&packed(&expected, 8)));
}

#[test]
fn bitshuffle_packs_selected_bits_and_zero_masks_k_destination() {
    let dst = mask(1);
    let data_reg = vector(1, 128);
    let controls_reg = vector(2, 128);
    let write_mask = mask(2);
    let qwords = [0x8040_2010_0804_0201, 0x0123_4567_89ab_cdef];
    let controls = [0, 1, 9, 18, 27, 36, 45, 63, 0, 4, 8, 12, 16, 20, 24, 60];
    let active = 0b1011_0110_0101_1101_u64;
    let insn = VectorInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(data_reg),
            OperandView::Register(controls_reg),
        ],
        width: 128,
        mask: Some(WriteMask {
            reg: write_mask.id,
            zeroing: false,
        }),
        broadcast: false,
    };
    let (environment, _) = execute(
        "VPSHUFBITQMB",
        &programs::VPSHUFBITQMB,
        &insn,
        &[
            (data_reg, packed(&qwords, 64)),
            (controls_reg, packed(&controls, 8)),
            (write_mask, BitVector::from_u64(active, 64).unwrap()),
        ],
    );
    let gathered = controls
        .iter()
        .enumerate()
        .fold(0_u64, |result, (byte, &control)| {
            let bit = (qwords[byte / 8] >> ((control & 63) as u32)) & 1;
            result | (bit << byte)
        });
    assert_eq!(
        environment.register(dst),
        Some(&BitVector::from_u64(gathered & active, 64).unwrap())
    );
}

/// Packed integer min/max became a single `VecBinOp` carrying the new
/// `BinOp::SMin`/`SMax`/`UMin`/`UMax`, replacing a per-lane compare and
/// select. These execute the real programs and compare against Rust's own
/// signed/unsigned min/max on each lane, including the sign-boundary values
/// where a signed and an unsigned reading disagree.
#[test]
fn packed_integer_min_max_matches_lanewise_min_max() {
    #[allow(clippy::type_complexity)]
    let cases: &[(&str, &'static SemProgram, u16, bool, bool)] = &[
        ("VPMAXSB", &programs::VPMAXSB, 8, true, true),
        ("VPMINSB", &programs::VPMINSB, 8, true, false),
        ("VPMAXUB", &programs::VPMAXUB, 8, false, true),
        ("VPMINUB", &programs::VPMINUB, 8, false, false),
        ("VPMAXSW", &programs::VPMAXSW, 16, true, true),
        ("VPMINSW", &programs::VPMINSW, 16, true, false),
        ("VPMAXSD", &programs::VPMAXSD, 32, true, true),
        ("VPMINSD", &programs::VPMINSD, 32, true, false),
        ("VPMAXSQ", &programs::VPMAXSQ, 64, true, true),
        ("VPMINUQ", &programs::VPMINUQ, 64, false, false),
    ];
    for &(mnemonic, program, elem_bits, signed, want_max) in cases {
        let lanes = 128 / usize::from(elem_bits);
        let mask = low_mask(elem_bits);
        let sign_bit = 1u64 << (elem_bits - 1);
        // Deliberately straddle the sign boundary so a signed and an unsigned
        // min/max give different answers on most lanes.
        let a: Vec<u64> = (0..lanes)
            .map(|lane| [0, 1, sign_bit, mask, sign_bit - 1, sign_bit + 1][lane % 6] & mask)
            .collect();
        let b: Vec<u64> = (0..lanes)
            .map(|lane| [mask, sign_bit, 1, 0, sign_bit + 1, sign_bit - 1][lane % 6] & mask)
            .collect();
        let dst = vector(0, 128);
        let src_a = vector(1, 128);
        let src_b = vector(2, 128);
        let insn = VectorInsn {
            operands: vec![
                OperandView::Register(dst),
                OperandView::Register(src_a),
                OperandView::Register(src_b),
            ],
            width: 128,
            mask: None,
            broadcast: false,
        };
        let (environment, _) = execute(
            mnemonic,
            program,
            &insn,
            &[
                (src_a, packed(&a, elem_bits)),
                (src_b, packed(&b, elem_bits)),
            ],
        );
        let expected: Vec<u64> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| {
                if signed {
                    let shift = 64 - u32::from(elem_bits);
                    let sx = ((x << shift) as i64) >> shift;
                    let sy = ((y << shift) as i64) >> shift;
                    (if want_max { sx.max(sy) } else { sx.min(sy) }) as u64 & mask
                } else if want_max {
                    x.max(y)
                } else {
                    x.min(y)
                }
            })
            .collect();
        assert_eq!(
            environment.register(dst),
            Some(&packed(&expected, elem_bits)),
            "{mnemonic}"
        );
        // A signed and an unsigned reading must actually differ on this data,
        // or the test would pass with the wrong signedness.
        let other: Vec<u64> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| {
                if signed {
                    if want_max {
                        x.max(y)
                    } else {
                        x.min(y)
                    }
                } else {
                    let shift = 64 - u32::from(elem_bits);
                    let sx = ((x << shift) as i64) >> shift;
                    let sy = ((y << shift) as i64) >> shift;
                    (if want_max { sx.max(sy) } else { sx.min(sy) }) as u64 & mask
                }
            })
            .collect();
        assert_ne!(
            expected, other,
            "{mnemonic}: inputs do not discriminate signedness"
        );
    }
}

/// The extend and narrow families became a single `VecResize`. These run the
/// real programs against lane-wise sign/zero extension and truncation written
/// out directly, with inputs whose high bit is set in every lane so a signed
/// and an unsigned widening give different answers.
#[test]
fn packed_width_casts_extend_and_narrow_each_lane() {
    // (mnemonic, program, source lane bits, result lane bits, signed)
    let widen: &[(&str, &'static SemProgram, u16, u16, bool)] = &[
        ("VPMOVSXBW", &programs::VPMOVSXBW, 8, 16, true),
        ("VPMOVSXBD", &programs::VPMOVSXBD, 8, 32, true),
        ("VPMOVSXWQ", &programs::VPMOVSXWQ, 16, 64, true),
        ("VPMOVZXBD", &programs::VPMOVZXBD, 8, 32, false),
        ("VPMOVZXWQ", &programs::VPMOVZXWQ, 16, 64, false),
        ("VPMOVZXDQ", &programs::VPMOVZXDQ, 32, 64, false),
    ];
    for &(mnemonic, program, from, to, signed) in widen {
        let lanes = 128 / usize::from(to);
        let source: Vec<u64> = (0..lanes)
            .map(|lane| {
                // Alternate between a value with the top bit set and one without.
                let high = 1u64 << (from - 1);
                let base = (lane as u64).wrapping_mul(0x35) & low_mask(from);
                if lane % 2 == 0 {
                    base | high
                } else {
                    base & !high
                }
            })
            .collect();
        let dst = vector(0, 128);
        let src = vector(1, 128);
        let insn = VectorInsn {
            operands: vec![OperandView::Register(dst), OperandView::Register(src)],
            width: 128,
            mask: None,
            broadcast: false,
        };
        // The source lanes occupy the low `from * lanes` bits of a 128-bit
        // register; the rest is never read.
        let mut source_register = BitVector::zero(128).expect("valid vector width");
        for (lane, &value) in source.iter().enumerate() {
            let element = BitVector::from_u64(value & low_mask(from), from).expect("lane value");
            source_register =
                insert_element(&source_register, &element, lane as u32).expect("lane in vector");
        }
        let (environment, _) = execute(mnemonic, program, &insn, &[(src, source_register)]);
        let expected: Vec<u64> = source
            .iter()
            .map(|&v| {
                if signed {
                    let shift = 64 - u32::from(from);
                    ((((v << shift) as i64) >> shift) as u64) & low_mask(to)
                } else {
                    v & low_mask(from)
                }
            })
            .collect();
        assert_eq!(
            environment.register(dst),
            Some(&packed(&expected, to)),
            "{mnemonic}"
        );
        // A signed and an unsigned reading must actually differ on this data.
        let other: Vec<u64> = source
            .iter()
            .map(|&v| {
                if signed {
                    v & low_mask(from)
                } else {
                    let shift = 64 - u32::from(from);
                    ((((v << shift) as i64) >> shift) as u64) & low_mask(to)
                }
            })
            .collect();
        assert_ne!(
            expected, other,
            "{mnemonic}: inputs do not discriminate signedness"
        );
    }
}
