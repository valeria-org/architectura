//! Scalar polynomial-division CRC oracle and exhaustive NZCV transition checks.
use architectura::arm64::decode::Farm64Decoder;
use architectura::arm64::{
    profile_of, programs, regmap, A64, ARM64_FEATURE_FLAGM, ARM64_FEATURE_FLAGM2, ARM64_MANIFEST,
    ARM64_SEMANTICS,
};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, DecodeContext, DecodedImmediate, Decoder, DecoderFailureKind, EnabledFeatures,
    FlowClass, InsnView, NoDecodeState, NoState, OperandView, RegisterDesc, ResourceLimits,
};

#[macro_use]
#[path = "support/shard.rs"]
mod shard;

#[test]
fn decoding_flag_instructions_tracks_the_aarch64_ts_feature_level() {
    let unchanged_nzcv = [0xeb00_03ff_u32, 0xeb1f_001f]; // Unconditional base SUBS forms.
    let flagm = [0xd500_401f_u32, 0xba03_8405, 0x3a00_080d, 0x3a00_480d];
    let flagm2 = [0xd500_405f_u32, 0xd500_403f];
    for (level, features) in [
        (0, &[][..]), // QEMU cortex-a53, neoverse-n1, and a64fx.
        (1, &[ARM64_FEATURE_FLAGM][..]),
        (2, &[ARM64_FEATURE_FLAGM2][..]), // QEMU max, cortex-a710, and neoverse-n2.
    ] {
        let context = DecodeContext::for_manifest(
            &ARM64_MANIFEST,
            A64,
            EnabledFeatures::try_from_iter(features.iter().copied(), &ResourceLimits::STANDARD)
                .unwrap(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        for (minimum, words) in [(0, &unchanged_nzcv[..]), (1, &flagm[..]), (2, &flagm2[..])] {
            for word in words {
                let result = Farm64Decoder.decode(&word.to_le_bytes(), 0x1000, &context);
                if level >= minimum {
                    assert!(result.is_ok(), "{word:08x}, TS={level}");
                } else {
                    assert!(
                        matches!(result, Err(error) if error.kind == DecoderFailureKind::InvalidEncoding),
                        "{word:08x}, TS={level}"
                    );
                }
            }
        }
    }
}

struct ScalarInsn {
    operands: Vec<OperandView>,
    width: u16,
}
impl InsnView for ScalarInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }
    fn operand(&self, i: usize) -> OperandView {
        self.operands[i].clone()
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
}
fn imm(value: u64) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, 8).unwrap())
}
fn execute(
    name: &str,
    insn: &ScalarInsn,
    initial: &[(RegisterDesc, BitVector)],
) -> ConcreteEnvironment {
    let program = programs::program_for(name).unwrap();
    let entry = ARM64_SEMANTICS.iter().find(|e| e.mnemonic == name).unwrap();
    let verification = program.verify_for_insn(insn, entry).unwrap();
    assert!(verification.obligations.is_empty(), "{name}");
    let mut environment = ConcreteEnvironment::new();
    for (register, value) in initial {
        environment.set_register(*register, value.clone()).unwrap();
    }
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry,
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{name}: {:?}",
        execution.completion
    );
    environment
}

// Long division in the forward polynomial representation, independent of the
// reflected bit-at-a-time recurrence used by the programs.
fn polynomial_crc(acc: u32, data: u64, bits: u32, castagnoli: bool) -> u32 {
    let polynomial = (1_u128 << 32) | if castagnoli { 0x1edc_6f41 } else { 0x04c1_1db7 };
    let mut dividend = (u128::from(acc.reverse_bits()) << bits)
        ^ (u128::from(data.reverse_bits() >> (64 - bits)) << 32);
    for degree in (32..32 + bits).rev() {
        if dividend & (1_u128 << degree) != 0 {
            dividend ^= polynomial << (degree - 32);
        }
    }
    (dividend as u32).reverse_bits()
}
const CRC_NAMES: [[&str; 4]; 2] = [
    ["CRC32B", "CRC32H", "CRC32W", "CRC32X"],
    ["CRC32CB", "CRC32CH", "CRC32CW", "CRC32CX"],
];
fn check_crc(castagnoli: bool, size: usize, acc: u32, data: u64) {
    let name = CRC_NAMES[usize::from(castagnoli)][size];
    let bits = 8 << size;
    let input_width = if bits == 64 { 64 } else { 32 };
    let dst = regmap::gpr(0, 32);
    let first = regmap::gpr(1, 32);
    let second = regmap::gpr(2, input_width);
    let insn = ScalarInsn {
        operands: vec![
            OperandView::Register(dst),
            OperandView::Register(first),
            OperandView::Register(second),
        ],
        width: 32,
    };
    let expected = polynomial_crc(acc, data, bits, castagnoli);
    let mut initial = vec![
        (first, BitVector::from_u64(u64::from(acc), 32).unwrap()),
        (second, BitVector::from_u64(data, input_width).unwrap()),
    ];
    initial.extend(flag_cells(0b1011));
    let environment = execute(name, &insn, &initial);
    assert_eq!(
        environment
            .register(regmap::gpr(0, 64))
            .map(BitVector::low_u64),
        Some(u64::from(expected)),
        "{name} acc={acc:08x} data={data:016x}"
    );
    assert_eq!(flags(&environment), 0b1011, "CRC preserves NZCV");
    for (reg, val) in &initial {
        assert_eq!(environment.register(*reg), Some(val));
    }
}
sharded_tests!(crc_exhausts_byte_pairs_and_halfwords_against_polynomial_division;
    part_0, part_1, part_2,
);
fn crc_exhausts_byte_pairs_and_halfwords_against_polynomial_division(mut shard: shard::Shard) {
    for castagnoli in [false, true] {
        for data in 0..=255 {
            if !shard.take() {
                continue;
            }
            for acc in 0..=255 {
                check_crc(castagnoli, 0, 0x5a5a_0000 | acc, data | 0xabcd_ef00);
            }
        }
        for high in 0..=255 {
            if !shard.take() {
                continue;
            }
            for low in 0..=255 {
                let data = (high << 8) | low;
                check_crc(castagnoli, 1, 0x1234_5678, data | 0xa5a5_0000);
            }
        }
    }
}
#[test]
fn crc_all_widths_cover_basis_vectors_random_combinations_and_standard_check_values() {
    for castagnoli in [false, true] {
        for size in 0..4 {
            let bits = 8 << size;
            check_crc(castagnoli, size, 0, 0);
            check_crc(castagnoli, size, u32::MAX, u64::MAX);
            for i in 0..32 {
                check_crc(castagnoli, size, 1 << i, 0);
            }
            for i in 0..bits {
                check_crc(castagnoli, size, 0, 1 << i);
            }
            let mut value = 0x1234_5678_9abc_def0_u64;
            for _ in 0..512 {
                value ^= value << 13;
                value ^= value >> 7;
                value ^= value << 17;
                check_crc(castagnoli, size, (value >> 32) as u32, value);
            }
        }
        let mut crc = u32::MAX;
        for byte in b"123456789" {
            check_crc(castagnoli, 0, crc, u64::from(*byte));
            crc = polynomial_crc(crc, u64::from(*byte), 8, castagnoli);
        }
        assert_eq!(!crc, if castagnoli { 0xe306_9283 } else { 0xcbf4_3926 });
        let wide_crc = polynomial_crc(u32::MAX, u64::from_le_bytes(*b"12345678"), 64, castagnoli);
        assert_eq!(
            polynomial_crc(wide_crc, u64::from(b'9'), 8, castagnoli),
            crc
        );
    }
}
const FLAG_CIDS: [u32; 4] = [regmap::N, regmap::Z, regmap::C, regmap::V];
fn flag_cells(nzcv: u8) -> Vec<(RegisterDesc, BitVector)> {
    FLAG_CIDS
        .into_iter()
        .enumerate()
        .map(|(i, cid)| {
            (
                regmap::flag(cid),
                BitVector::from_u64(u64::from((nzcv >> (3 - i)) & 1), 1).unwrap(),
            )
        })
        .collect()
}
fn flags(environment: &ConcreteEnvironment) -> u8 {
    FLAG_CIDS.into_iter().fold(0, |flags, cid| {
        (flags << 1) | environment.register(regmap::flag(cid)).unwrap().low_u64() as u8
    })
}
#[test]
fn carry_and_external_format_transitions_exhaust_all_nzcv_states() {
    for old in 0..16_u8 {
        let z = old & 4 != 0;
        let c = old & 2 != 0;
        let v = old & 1 != 0;
        for (name, expected) in [
            ("CFINV", old ^ 2),
            ("AXFLAG", (u8::from(z || v) << 2) | (u8::from(c && !v) << 1)),
            (
                "XAFLAG",
                (u8::from(!c && !z) << 3)
                    | (u8::from(z && c) << 2)
                    | (u8::from(c || z) << 1)
                    | u8::from(!c && z),
            ),
        ] {
            let mut initial = flag_cells(old);
            initial.push((regmap::gpr(0, 64), BitVector::ones(64).unwrap()));
            let environment = execute(
                name,
                &ScalarInsn {
                    operands: vec![],
                    width: 64,
                },
                &initial,
            );
            assert_eq!(flags(&environment), expected, "{name}/{old:04b}");
            assert_eq!(
                environment.register(regmap::gpr(0, 64)),
                Some(&BitVector::ones(64).unwrap())
            );
        }
    }
}
#[test]
fn rotate_mask_insert_exhausts_controls_and_old_and_new_nzcv() {
    let register = regmap::gpr(0, 64);
    for shift in 0..64_u32 {
        for mask in 0..16_u8 {
            let insn = ScalarInsn {
                operands: vec![
                    OperandView::Register(register),
                    imm(u64::from(shift)),
                    imm(u64::from(mask)),
                ],
                width: 64,
            };
            for old in 0..16_u8 {
                for new in 0..16_u8 {
                    let value = (0xa5a5_5a5a_c3c3_3c30 | u64::from(new)).rotate_left(shift);
                    let mut initial = flag_cells(old);
                    initial.push((register, BitVector::from_u64(value, 64).unwrap()));
                    let environment = execute("RMIF", &insn, &initial);
                    assert_eq!(
                        flags(&environment),
                        (old & !mask) | (new & mask),
                        "shift={shift} mask={mask} old={old} new={new}"
                    );
                    assert_eq!(
                        environment.register(register),
                        Some(&BitVector::from_u64(value, 64).unwrap())
                    );
                }
            }
        }
    }
}
#[test]
fn setf_exhausts_low_value_and_extra_overflow_bit_preserving_carry() {
    let register = regmap::gpr(0, 32);
    for (name, bits) in [("SETF8", 8), ("SETF16", 16)] {
        let insn = ScalarInsn {
            operands: vec![OperandView::Register(register)],
            width: 32,
        };
        for low in 0..1_u32 << (bits + 1) {
            let value = low | (0xffff_ffff << (bits + 1));
            for carry in 0..2 {
                let old = 0b1101 | (carry << 1);
                let mut initial = flag_cells(old);
                initial.push((register, BitVector::from_u64(u64::from(value), 32).unwrap()));
                let environment = execute(name, &insn, &initial);
                let n = (low >> (bits - 1)) & 1;
                let z = u32::from(low & ((1 << bits) - 1) == 0);
                let v = ((low >> bits) ^ n) & 1;
                assert_eq!(
                    flags(&environment),
                    ((n << 3) | (z << 2) | u32::from(carry << 1) | v) as u8,
                    "{name}/{low:x}"
                );
                assert_eq!(
                    environment.register(register),
                    Some(&BitVector::from_u64(u64::from(value), 32).unwrap())
                );
            }
        }
    }
}
