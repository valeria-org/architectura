//! Concrete regression checks for AArch64 shifted-register binary forms.
//!
//! The modifier is decoded metadata owned by the instruction view. Architectura's
//! ARM64 layer must apply it to Rm before the table row's primary operation.

use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura_core::{
    BinaryMode, FlowClass, InsnView, LiftCtx, NoState, OperandView, RegisterDesc, RegisterShift,
    RegisterShiftKind,
};

struct ShiftedInsn {
    operands: [OperandView; 3],
    bits: u16,
    shift: Option<RegisterShift>,
}

impl InsnView for ShiftedInsn {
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

    fn operand_register_shift(&self, index: usize) -> Option<RegisterShift> {
        (index == 2).then_some(self.shift).flatten()
    }
}

fn gpr(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(index, regmap::ARCH, bits)
}

#[allow(clippy::too_many_arguments)]
fn execute(
    mnemonic: &str,
    bits: u16,
    destination: u32,
    left_register: u32,
    right_register: u32,
    shift: Option<RegisterShift>,
    left: u64,
    right: u64,
) -> (u64, RegisterDesc) {
    let destination = gpr(destination, bits);
    let left_desc = gpr(left_register, bits);
    let right_desc = gpr(right_register, bits);
    let instruction = ShiftedInsn {
        operands: [
            OperandView::Register(destination),
            OperandView::Register(left_desc),
            OperandView::Register(right_desc),
        ],
        bits,
        shift,
    };
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(left_desc, BitVector::from_u64(left, bits).unwrap())
        .unwrap();
    if right_desc != left_desc {
        environment
            .set_register(right_desc, BitVector::from_u64(right, bits).unwrap())
            .unwrap();
    } else {
        assert_eq!(left, right, "aliased sources have one architectural value");
    }
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"));
    let mut state = NoState;
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::arm64::lift(&mut context, &instruction, entry)
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic}/{bits} crossed a reference boundary: {:?}",
        execution.completion
    );
    // A 32-bit destination is written as its zero-extended 64-bit parent, so
    // read the parent and take the low `bits`.
    let value = environment
        .register(RegisterDesc::new(destination.id, 64))
        .unwrap_or_else(|| panic!("{mnemonic} did not write its destination"))
        .low_u64()
        & (u64::MAX >> (64 - bits));
    (value, destination)
}

fn shift(kind: RegisterShiftKind, amount: u32) -> Option<RegisterShift> {
    Some(RegisterShift::new(kind, amount))
}

#[test]
fn inverted_logical_operations_invert_after_shifting() {
    let x = 0x0123_4567_89ab_cdef_u64;
    let (orn, _) = execute("ORN", 64, 10, 2, 2, shift(RegisterShiftKind::Ror, 30), x, x);
    assert_eq!(orn, x | !x.rotate_right(30));
    assert_ne!(
        orn,
        u64::MAX,
        "the regression must not collapse to X2 | !X2"
    );

    let (bic, destination) = execute(
        "BIC",
        32,
        11,
        1,
        10,
        shift(RegisterShiftKind::Lsl, 1),
        0xf0f0_8001,
        0x8000_0001,
    );
    assert_eq!(bic, u64::from(0xf0f0_8001_u32 & !0x0000_0002_u32));
    assert_eq!(destination.bits, 32);
    assert_eq!(
        ARM64_MANIFEST.register_file.write_rules.gpr_zero_extend_to,
        Some(64),
        "the 32-bit write zero-extends into the architectural X register"
    );

    let left = 0x55aa_00ff_1234_5678_u64;
    let right = 0x0102_0304_0506_0708_u64;
    let (eon, _) = execute(
        "EON",
        64,
        3,
        4,
        5,
        shift(RegisterShiftKind::Lsl, 7),
        left,
        right,
    );
    assert_eq!(eon, left ^ !right.wrapping_shl(7));
}

#[test]
fn logical_right_shifts_are_width_correct_and_zero_counts_are_identity() {
    let left = 0x1111_2222_3333_4444_u64;
    let right = 0xf123_4567_89ab_cdef_u64;
    let (orr, _) = execute(
        "ORR",
        64,
        6,
        7,
        8,
        shift(RegisterShiftKind::Lsr, 9),
        left,
        right,
    );
    assert_eq!(orr, left | (right >> 9));

    let (and, _) = execute(
        "AND",
        64,
        9,
        10,
        11,
        shift(RegisterShiftKind::Asr, 12),
        left,
        right,
    );
    assert_eq!(and, left & ((right as i64 >> 12) as u64));

    let (zero, _) = execute(
        "ORN",
        64,
        12,
        13,
        14,
        shift(RegisterShiftKind::Ror, 0),
        left,
        right,
    );
    assert_eq!(zero, left | !right);
}

#[test]
fn unshifted_controls_aliasing_and_add_sub_forms_preserve_prestate() {
    let left = 0x0f0f_f0f0_aaaa_5555_u64;
    let right = 0x1234_5678_9abc_def0_u64;
    for (mnemonic, expected) in [
        ("ORN", left | !right),
        ("BIC", left & !right),
        ("EON", left ^ !right),
    ] {
        let (actual, _) = execute(mnemonic, 64, 0, 1, 2, None, left, right);
        assert_eq!(actual, expected, "{mnemonic} unshifted control");
    }

    let (aliased, _) = execute(
        "ORN",
        64,
        2,
        2,
        3,
        shift(RegisterShiftKind::Lsl, 1),
        left,
        right,
    );
    assert_eq!(aliased, left | !right.wrapping_shl(1));

    let (add, _) = execute(
        "ADD",
        64,
        0,
        1,
        2,
        shift(RegisterShiftKind::Lsr, 5),
        left,
        right,
    );
    assert_eq!(add, left.wrapping_add(right >> 5));

    let wleft = 0x8000_0001_u32;
    let wright = 0xffff_fff0_u32;
    let (sub, _) = execute(
        "SUB",
        32,
        4,
        4,
        5,
        shift(RegisterShiftKind::Asr, 0),
        u64::from(wleft),
        u64::from(wright),
    );
    assert_eq!(sub, u64::from(wleft.wrapping_sub(wright)));
}
