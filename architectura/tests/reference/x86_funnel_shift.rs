//! Concrete execution checks for `SHLD`/`SHRD`, the scalar users of the
//! `FunnelShift` micro-op.
//!
//! The model is written straight from the architectural description — shift the
//! `2w`-bit concatenation and keep one half — using `u128` so it shares no code
//! with the micro-op's own lowering. The interesting counts are the ones the
//! modulo-width definition does *not* cover on its own: zero, and a count equal
//! to the operand size, which only the 16-bit form can reach.

use architectura_core::{
    BinaryMode, DecodedImmediate, FlowClass, InsnView, NoState, OperandView, SemEntry, SemProgram,
    WriteMask,
};

use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura::x86::{profile_of, programs, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};

#[derive(Clone)]
struct ShiftInsn {
    operands: Vec<OperandView>,
    width: u16,
}

impl InsnView for ShiftInsn {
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
    fn write_mask(&self) -> Option<WriteMask> {
        None
    }
    fn is_broadcast(&self) -> bool {
        false
    }
}

fn entry(mnemonic: &str) -> &'static SemEntry {
    X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"))
}

fn program(mnemonic: &str) -> &'static SemProgram {
    programs::program_for(mnemonic).unwrap_or_else(|| panic!("{mnemonic} has no resolved program"))
}

fn mask(bits: u16) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// `SHLD`: keep the high `bits` of `(dst:src) << count`.
/// `SHRD`: keep the low `bits` of `(src:dst) >> count`.
fn double_shift(dst: u64, src: u64, count: u32, bits: u16, left: bool) -> u64 {
    let m = u128::from(mask(bits));
    let dst = u128::from(dst) & m;
    let src = u128::from(src) & m;
    let w = u32::from(bits);
    if left {
        let concat = (dst << w) | src;
        ((concat << count) >> w) as u64 & mask(bits)
    } else {
        let concat = (src << w) | dst;
        (concat >> count) as u64 & mask(bits)
    }
}

fn run(mnemonic: &str, bits: u16, dst: u64, src: u64, count: u64) -> u64 {
    let d = regmap::gpr(regmap::RAX, bits);
    let s = regmap::gpr(regmap::RBX, bits);
    let insn = ShiftInsn {
        operands: vec![
            OperandView::Register(d),
            OperandView::Register(s),
            OperandView::Immediate(
                DecodedImmediate::try_from_u64(count, 8).expect("imm8 count is representable"),
            ),
        ],
        width: bits,
    };
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(d, BitVector::from_u64(dst & mask(bits), bits).unwrap())
        .unwrap();
    environment
        .set_register(s, BitVector::from_u64(src & mask(bits), bits).unwrap())
        .unwrap();
    if bits == 32 {
        environment
            .set_register(
                regmap::gpr(regmap::RAX, 64),
                BitVector::from_u64(dst & mask(bits), 64).unwrap(),
            )
            .unwrap();
        environment
            .set_register(
                regmap::gpr(regmap::RBX, 64),
                BitVector::from_u64(src & mask(bits), 64).unwrap(),
            )
            .unwrap();
    }
    for flag in [
        regmap::CF,
        regmap::PF,
        regmap::AF,
        regmap::ZF,
        regmap::SF,
        regmap::OF,
    ] {
        environment
            .set_register(regmap::flag(flag), BitVector::from_u64(0, 1).unwrap())
            .unwrap();
    }
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: program(mnemonic),
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long mode profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &insn,
            entry: entry(mnemonic),
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    environment
        .register(if bits == 32 {
            regmap::gpr(regmap::RAX, 64)
        } else {
            d
        })
        .unwrap_or_else(|| panic!("{mnemonic} did not write its destination"))
        .low_u64()
        & mask(bits)
}

#[test]
fn double_shifts_match_the_concatenated_shift() {
    let values: &[(u64, u64)] = &[
        (0, 0),
        (u64::MAX, 0),
        (0, u64::MAX),
        (0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
        (0x8000_0000_0000_0001, 0x5555_5555_5555_5555),
    ];
    for &bits in &[32u16, 64] {
        // The count is masked to five bits below 64-bit operands and six bits
        // at 64. Every count here is therefore strictly below the width, which
        // is the range the architecture defines for these sizes.
        let counts: Vec<u64> = (0..u64::from(bits))
            .step_by(if bits == 64 { 7 } else { 3 })
            .collect();
        for &(dst, src) in values {
            for &count in &counts {
                for (mnemonic, left) in [("SHLD", true), ("SHRD", false)] {
                    let got = run(mnemonic, bits, dst, src, count);
                    let want = double_shift(dst, src, count as u32, bits, left);
                    assert_eq!(
                        got, want,
                        "{mnemonic} w={bits} dst={dst:#x} src={src:#x} count={count}"
                    );
                }
            }
        }
    }
}

/// A count of zero must leave the destination alone. The `FunnelShift` micro-op
/// reduces its count modulo the width, so zero is the case its two shift
/// amounts would otherwise both over-shift.
#[test]
fn a_zero_count_leaves_the_destination_unchanged() {
    for &bits in &[32u16, 64] {
        for &(dst, src) in &[
            (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64),
            (0, u64::MAX),
        ] {
            for mnemonic in ["SHLD", "SHRD"] {
                assert_eq!(
                    run(mnemonic, bits, dst, src, 0),
                    dst & mask(bits),
                    "{mnemonic} w={bits} with a zero count"
                );
            }
        }
    }
}

/// The 16-bit forms mask the count to five bits, so a count equal to the
/// operand size is reachable and architecturally defined — it yields the source
/// in both directions. Modulo-width would fold it to zero, so the semantics
/// selects it explicitly; this is the check that the selection is there.
#[test]
fn a_count_equal_to_the_operand_size_yields_the_source() {
    for &(dst, src) in &[(0x1234u64, 0xabcdu64), (0, 0xffff), (0xffff, 0)] {
        for mnemonic in ["SHLD", "SHRD"] {
            assert_eq!(
                run(mnemonic, 16, dst, src, 16),
                src & mask(16),
                "{mnemonic} w=16 count=16 dst={dst:#x} src={src:#x}"
            );
            // And the neighbouring in-range counts still follow the ordinary rule.
            for count in [1u64, 8, 15] {
                assert_eq!(
                    run(mnemonic, 16, dst, src, count),
                    double_shift(dst, src, count as u32, 16, mnemonic == "SHLD"),
                    "{mnemonic} w=16 count={count}"
                );
            }
        }
    }
}
