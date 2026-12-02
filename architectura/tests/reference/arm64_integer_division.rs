//! Independent concrete checks for AArch64's total integer-division contract.
//!
//! The target-neutral `UDiv`/`SDiv` actions are deliberately partial so LLVM-like
//! consumers cannot receive poison. These tests exercise the architecture
//! programs around divisor zero and signed `MIN / -1`, where AArch64 still
//! produces an ordinary result.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, FlowClass, InsnView, NoState, OperandView, RegisterDesc, SemProgram,
};

struct DivisionInsn {
    operands: [OperandView; 3],
    bits: u16,
}

impl InsnView for DivisionInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        self.bits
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

fn gpr(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(index, regmap::ARCH, bits)
}

fn execute(
    mnemonic: &str,
    program: &'static SemProgram,
    bits: u16,
    dividend: u64,
    divisor: u64,
) -> BitVector {
    let destination = gpr(0, bits);
    let left = gpr(1, bits);
    let right = gpr(2, bits);
    let instruction = DivisionInsn {
        operands: [
            OperandView::Register(destination),
            OperandView::Register(left),
            OperandView::Register(right),
        ],
        bits,
    };
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(left, BitVector::from_u64(dividend, bits).unwrap())
        .unwrap();
    environment
        .set_register(right, BitVector::from_u64(divisor, bits).unwrap())
        .unwrap();
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"));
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
            insn: &instruction,
            entry,
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic}/{bits} crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    // A 32-bit destination is written as its zero-extended 64-bit parent, so
    // read the parent and take the low `bits`.
    let written = environment
        .register(gpr(0, 64))
        .cloned()
        .expect("division writes its destination");
    BitVector::from_u64(written.low_u64() & (u64::MAX >> (64 - bits)), bits).unwrap()
}

#[test]
fn udiv_returns_zero_for_zero_and_preserves_normal_quotients() {
    for (bits, dividend, divisor, expected) in [
        (64, u64::MAX, 0, 0),
        (64, u64::MAX, 3, u64::MAX / 3),
        (32, 0xffff_fffe, 0, 0),
        (32, 0xffff_fffe, 2, 0x7fff_ffff),
    ] {
        assert_eq!(
            execute("UDIV", &programs::UDIV, bits, dividend, divisor),
            BitVector::from_u64(expected, bits).unwrap(),
            "UDIV/{bits} {dividend:#x} / {divisor:#x}"
        );
    }
}

#[test]
fn sdiv_handles_zero_signed_min_and_round_toward_zero() {
    for (bits, dividend, divisor, expected) in [
        (64, 0x8000_0000_0000_0000, u64::MAX, 0x8000_0000_0000_0000),
        (64, (-7_i64) as u64, 2, (-3_i64) as u64),
        (64, 7, (-2_i64) as u64, (-3_i64) as u64),
        (64, 0x8000_0000_0000_0000, 0, 0),
        (32, 0x8000_0000, 0xffff_ffff, 0x8000_0000),
        (32, 0xffff_fff9, 2, 0xffff_fffd),
        (32, 7, 0xffff_fffe, 0xffff_fffd),
        (32, 0x8000_0000, 0, 0),
    ] {
        assert_eq!(
            execute("SDIV", &programs::SDIV, bits, dividend, divisor),
            BitVector::from_u64(expected, bits).unwrap(),
            "SDIV/{bits} {dividend:#x} / {divisor:#x}"
        );
    }
}
