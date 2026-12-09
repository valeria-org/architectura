//! Scalar x86 shift, rotate and double-shift programs.
//!
//! The programs are authored in `semantics/x86/scalar_shifts_bitops.asem` and
//! generated into `generated/scalar_shifts_bitops_programs.rs`; dispatch
//! resolves through that module. The names below keep the public statics the
//! hand-written programs used to define, and the tests check the generated
//! programs against an SDM reference at adversarial counts.
//!
//! The programs make every shift amount total before emitting the operation.
//! `Select` is not lazy for all consumers, so an unselected shift-by-width or
//! `count - 1` underflow would still be an invalid authored candidate.
//! Undefined architectural outputs, including OF for a masked count above one,
//! are explicit produced-value choices, never target-IR poison.

// Intel SDM Vol. 2, RCL/RCR/ROL/ROR, SAL/SAR/SHL/SHR, SHLD, and SHRD:
// https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html

pub use super::generated_scalar_shifts_bitops_programs::{
    RCL, RCR, ROL, ROR, SAR as SAR_RIGHT, SHL as SHL_LEFT, SHLD as SHLD_LEFT, SHR as SHR_RIGHT,
    SHRD as SHRD_RIGHT,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use architectura_core::vm::SemProgram;
    use architectura_core::{BinOp as Bin, CmpOp};

    use crate::record::{ActionRecorder, ConvertKind, SemanticAction, ValueRef};
    use architectura_core::{
        dispatch, BinaryMode, ChoiceKind, ChoiceScope, ControlTransferKind, FlowClass, InsnView,
        LiftCtx, NoState, OpKind, OperandView, Pattern, RegisterDesc, RegisterId, SemEntry,
    };

    use crate::x86::{profile_of, regmap, LONG64, X86_MANIFEST};

    struct MockInsn {
        ops: Vec<OperandView>,
        width: u16,
    }

    impl InsnView for MockInsn {
        fn operand_count(&self) -> usize {
            self.ops.len()
        }

        fn operand(&self, index: usize) -> OperandView {
            self.ops[index].clone()
        }

        fn operand_width(&self) -> u16 {
            self.width
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            3
        }

        fn address(&self) -> u64 {
            0x1000
        }

        fn next_address(&self) -> u64 {
            0x1003
        }
    }

    fn reg(cid: u32, bits: u16) -> OperandView {
        OperandView::Register(RegisterDesc::physical(cid, regmap::ARCH, bits))
    }

    fn immediate(value: u64, bits: u16) -> OperandView {
        OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(value, bits)
                .expect("test immediate fits its declared width"),
        )
    }

    fn record(
        mnemonic: &'static str,
        program: &'static SemProgram,
        width: u16,
        count: u64,
    ) -> ActionRecorder {
        let operands = if mnemonic == "SHLD" || mnemonic == "SHRD" {
            vec![
                reg(regmap::RAX, width),
                reg(regmap::RBX, width),
                immediate(count, 8),
            ]
        } else {
            vec![reg(regmap::RAX, width), immediate(count, 8)]
        };
        let insn = MockInsn {
            ops: operands,
            width,
        };
        let entry = SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, Default::default())
            .program(program);
        let mut recorder = ActionRecorder::new();
        let profile = profile_of(LONG64).unwrap();
        let mut state = NoState;
        let effect = {
            let mut ctx = LiftCtx {
                emitter: &mut recorder,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile,
                insn_va: 0x1000,
                next_va: 0x1003,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            dispatch(&mut ctx, &insn, &entry).expect("valid shift semantics")
        };
        assert_eq!(effect.kind(), ControlTransferKind::Fallthrough);
        recorder
    }

    fn mask(bits: u16) -> u128 {
        if bits >= 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        }
    }

    fn signed(value: u128, bits: u16) -> i128 {
        let value = value & mask(bits);
        if bits == 128 || value & (1u128 << (bits - 1)) != 0 {
            (value | !mask(bits)) as i128
        } else {
            value as i128
        }
    }

    type Values = HashMap<RegisterId, (u128, u16)>;
    type Temps = HashMap<u32, (u128, u16)>;

    fn value_of(value: &ValueRef, temps: &Temps, regs: &Values, high_choices: bool) -> (u128, u16) {
        match value {
            ValueRef::Temp(temp) => *temps.get(temp).expect("temporary must be defined"),
            ValueRef::Imm { value, bits } => (u128::from(*value) & mask(*bits), *bits),
            ValueRef::WideImm { limbs, bits } => {
                let lo = u128::from(limbs.first().copied().unwrap_or(0));
                let hi = u128::from(limbs.get(1).copied().unwrap_or(0)) << 64;
                ((lo | hi) & mask(*bits), *bits)
            }
            ValueRef::Reg(reg) => {
                let value = regs.get(&reg.id).map_or(0, |(value, _)| *value);
                (value & mask(reg.bits), reg.bits)
            }
            ValueRef::Choice(spec) => {
                let bits = spec.request.bits;
                let vary = high_choices && spec.request.kind == ChoiceKind::Unspecified;
                (if vary { mask(bits) } else { 0 }, bits)
            }
        }
    }

    /// Execute the recorder's eager action stream.  Every authored shift and
    /// subtraction is checked before evaluation, including unselected candidates.
    fn evaluate(recorder: &ActionRecorder, initial: Values, high_choices: bool) -> Values {
        // Recorder register references name the value observed when the action was
        // emitted.  Keep instruction inputs immutable while collecting writes.
        let inputs = initial.clone();
        let mut outputs = initial;
        let mut temps = Temps::new();
        for action in &recorder.actions {
            match action {
                SemanticAction::Choice { .. } => {}
                SemanticAction::BinOp {
                    dst,
                    op,
                    a,
                    b,
                    bits,
                } => {
                    let (mut lhs, _) = value_of(a, &temps, &inputs, high_choices);
                    let (mut rhs, _) = value_of(b, &temps, &inputs, high_choices);
                    lhs &= mask(*bits);
                    rhs &= mask(*bits);
                    let result = match op {
                        Bin::Add => lhs.wrapping_add(rhs),
                        Bin::Sub => {
                            assert!(lhs >= rhs, "authored subtraction underflow: {lhs} - {rhs}");
                            lhs - rhs
                        }
                        Bin::And => lhs & rhs,
                        Bin::Or => lhs | rhs,
                        Bin::Xor => lhs ^ rhs,
                        Bin::Shl => {
                            assert!(
                                rhs < u128::from(*bits),
                                "authored shift-left overshift: {rhs} >= {bits}"
                            );
                            lhs << rhs
                        }
                        Bin::LShr => {
                            assert!(
                                rhs < u128::from(*bits),
                                "authored logical-right overshift: {rhs} >= {bits}"
                            );
                            lhs >> rhs
                        }
                        Bin::AShr => {
                            assert!(
                                rhs < u128::from(*bits),
                                "authored arithmetic-right overshift: {rhs} >= {bits}"
                            );
                            (signed(lhs, *bits) >> rhs) as u128
                        }
                        Bin::URem => {
                            assert_ne!(rhs, 0, "authored remainder by zero");
                            lhs % rhs
                        }
                        Bin::Rol => {
                            assert!(
                                rhs < u128::from(*bits),
                                "authored rotate-left overshift: {rhs} >= {bits}"
                            );
                            (lhs << rhs) | (lhs >> (u128::from(*bits) - rhs))
                        }
                        Bin::Ror => {
                            assert!(
                                rhs < u128::from(*bits),
                                "authored rotate-right overshift: {rhs} >= {bits}"
                            );
                            (lhs >> rhs) | (lhs << (u128::from(*bits) - rhs))
                        }
                        other => panic!("unexpected shift-test binop: {other:?}"),
                    } & mask(*bits);
                    temps.insert(*dst, (result, *bits));
                }
                SemanticAction::UnOp { dst, op, a, bits } => {
                    let (input, _) = value_of(a, &temps, &inputs, high_choices);
                    let result = match op {
                        architectura_core::UnOp::Not => !input,
                        architectura_core::UnOp::Popcnt => {
                            u128::from((input & mask(*bits)).count_ones())
                        }
                        other => panic!("unexpected shift-test unop: {other:?}"),
                    };
                    temps.insert(*dst, (result & mask(*bits), *bits));
                }
                SemanticAction::Compare { dst, op, a, b } => {
                    let (lhs, lhs_bits) = value_of(a, &temps, &inputs, high_choices);
                    let (rhs, rhs_bits) = value_of(b, &temps, &inputs, high_choices);
                    assert_eq!(lhs_bits, rhs_bits, "comparison width mismatch");
                    let result = match op {
                        CmpOp::Eq => lhs == rhs,
                        CmpOp::Ne => lhs != rhs,
                        CmpOp::ULt => lhs < rhs,
                        CmpOp::ULe => lhs <= rhs,
                        CmpOp::UGt => lhs > rhs,
                        CmpOp::UGe => lhs >= rhs,
                        CmpOp::SLt => signed(lhs, lhs_bits) < signed(rhs, rhs_bits),
                        CmpOp::SLe => signed(lhs, lhs_bits) <= signed(rhs, rhs_bits),
                        CmpOp::SGt => signed(lhs, lhs_bits) > signed(rhs, rhs_bits),
                        CmpOp::SGe => signed(lhs, lhs_bits) >= signed(rhs, rhs_bits),
                        other => panic!("unexpected comparison: {other:?}"),
                    };
                    temps.insert(*dst, (u128::from(result), 1));
                }
                SemanticAction::Convert {
                    dst,
                    kind,
                    a,
                    to_bits,
                } => {
                    let (input, input_bits) = value_of(a, &temps, &inputs, high_choices);
                    let result = match kind {
                        ConvertKind::Trunc | ConvertKind::Zext => input,
                        ConvertKind::Sext => signed(input, input_bits) as u128,
                    } & mask(*to_bits);
                    temps.insert(*dst, (result, *to_bits));
                }
                SemanticAction::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } => {
                    let (condition, _) = value_of(cond, &temps, &inputs, high_choices);
                    let (yes, yes_bits) = value_of(if_true, &temps, &inputs, high_choices);
                    let (no, no_bits) = value_of(if_false, &temps, &inputs, high_choices);
                    assert_eq!(yes_bits, no_bits, "select width mismatch");
                    temps.insert(*dst, (if condition != 0 { yes } else { no }, yes_bits));
                }
                SemanticAction::WriteReg { reg, value, .. } => {
                    let (value, _) = value_of(value, &temps, &inputs, high_choices);
                    outputs.insert(reg.id, (value & mask(reg.bits), reg.bits));
                }
                SemanticAction::WriteRegCond {
                    reg, value, cond, ..
                } => {
                    let (cond, _) = value_of(cond, &temps, &inputs, high_choices);
                    if cond != 0 {
                        let (value, _) = value_of(value, &temps, &inputs, high_choices);
                        outputs.insert(reg.id, (value & mask(reg.bits), reg.bits));
                    }
                }
                other => panic!("unexpected shift-test action: {other:?}"),
            }
        }
        outputs
    }

    const OLD_FLAGS: [(u32, u128); 6] = [
        (regmap::CF, 1),
        (regmap::OF, 0),
        (regmap::SF, 1),
        (regmap::ZF, 0),
        (regmap::AF, 1),
        (regmap::PF, 0),
    ];

    fn initial(width: u16, dst: u128, src: u128) -> Values {
        let mut regs = Values::new();
        regs.insert(
            regmap::gpr(regmap::RAX, width).id,
            (dst & mask(width), width),
        );
        regs.insert(
            regmap::gpr(regmap::RBX, width).id,
            (src & mask(width), width),
        );
        for (cid, value) in OLD_FLAGS {
            regs.insert(regmap::flag(cid).id, (value, 1));
        }
        regs
    }

    fn result(regs: &Values, width: u16) -> u128 {
        regs[&regmap::gpr(regmap::RAX, width).id].0
    }

    fn flag(regs: &Values, cid: u32) -> u128 {
        regs[&regmap::flag(cid).id].0
    }

    fn old_flag(cid: u32) -> u128 {
        OLD_FLAGS.iter().find(|(id, _)| *id == cid).unwrap().1
    }

    fn counts(width: u16) -> Vec<u64> {
        let boundary = if width == 64 { 63 } else { 31 };
        let mut counts = vec![
            0,
            1,
            u64::from(width - 1),
            u64::from(width),
            u64::from(width + 1),
            boundary,
            boundary + 1,
        ];
        counts.sort_unstable();
        counts.dedup();
        counts
    }

    fn masked_count(width: u16, count: u64) -> u32 {
        (count & if width == 64 { 0x3f } else { 0x1f }) as u32
    }

    fn msb(value: u128, width: u16) -> u128 {
        (value >> (width - 1)) & 1
    }

    fn parity(value: u128) -> u128 {
        u128::from((value as u8).count_ones().is_multiple_of(2))
    }

    fn arithmetic_right(value: u128, count: u32, width: u16) -> u128 {
        if count >= u32::from(width) {
            if msb(value, width) != 0 {
                mask(width)
            } else {
                0
            }
        } else {
            ((signed(value, width) >> count) as u128) & mask(width)
        }
    }

    #[test]
    fn scalar_shifts_match_sdm_reference_at_adversarial_counts() {
        let dst = 0xd3a5_f00d_89ab_cdefu128;
        for width in [8u16, 16, 32, 64] {
            for count in counts(width) {
                let n = masked_count(width, count);
                for (mnemonic, program) in [
                    ("SHL", &SHL_LEFT),
                    ("SAL", &SHL_LEFT),
                    ("SHR", &SHR_RIGHT),
                    ("SAR", &SAR_RIGHT),
                ] {
                    let rec = record(mnemonic, program, width, count);
                    let low = evaluate(&rec, initial(width, dst, 0), false);
                    let high = evaluate(&rec, initial(width, dst, 0), true);
                    let original = dst & mask(width);
                    let expected = match mnemonic {
                        "SHL" | "SAL" if n >= u32::from(width) => 0,
                        "SHL" | "SAL" => (original << n) & mask(width),
                        "SHR" if n >= u32::from(width) => 0,
                        "SHR" => original >> n,
                        "SAR" => arithmetic_right(original, n, width),
                        _ => unreachable!(),
                    };
                    assert_eq!(result(&low, width), expected, "{mnemonic}/{width}/{count}");
                    assert_eq!(result(&high, width), expected, "{mnemonic}/{width}/{count}");

                    if n == 0 {
                        for cid in [
                            regmap::CF,
                            regmap::OF,
                            regmap::SF,
                            regmap::ZF,
                            regmap::AF,
                            regmap::PF,
                        ] {
                            assert_eq!(
                                flag(&low, cid),
                                old_flag(cid),
                                "{mnemonic}/{width}/{count}/flag{cid}"
                            );
                            assert_eq!(
                                flag(&high, cid),
                                old_flag(cid),
                                "{mnemonic}/{width}/{count}/flag{cid}"
                            );
                        }
                        continue;
                    }

                    for (cid, expected_flag) in [
                        (regmap::SF, msb(expected, width)),
                        (regmap::ZF, u128::from(expected == 0)),
                        (regmap::PF, parity(expected)),
                    ] {
                        assert_eq!(
                            flag(&low, cid),
                            expected_flag,
                            "{mnemonic}/{width}/{count}/flag{cid}"
                        );
                        assert_eq!(
                            flag(&high, cid),
                            expected_flag,
                            "{mnemonic}/{width}/{count}/flag{cid}"
                        );
                    }
                    assert_ne!(
                        flag(&low, regmap::AF),
                        flag(&high, regmap::AF),
                        "AF must be unspecified: {mnemonic}/{width}/{count}"
                    );

                    // Intel leaves logical-shift CF unspecified at or above
                    // the operand width. SAR shifts out copies of the sign bit.
                    let cf_defined = mnemonic == "SAR" || n < u32::from(width);
                    if cf_defined {
                        let expected_cf = match mnemonic {
                            "SHL" | "SAL" => (original >> (u32::from(width) - n)) & 1,
                            _ if n >= u32::from(width) => msb(original, width),
                            _ => (original >> (n - 1)) & 1,
                        };
                        assert_eq!(
                            flag(&low, regmap::CF),
                            expected_cf,
                            "{mnemonic}/{width}/{count}/CF"
                        );
                        assert_eq!(
                            flag(&high, regmap::CF),
                            expected_cf,
                            "{mnemonic}/{width}/{count}/CF"
                        );
                    } else {
                        assert_ne!(
                            flag(&low, regmap::CF),
                            flag(&high, regmap::CF),
                            "CF must be unspecified: {mnemonic}/{width}/{count}"
                        );
                    }

                    if n != 1 {
                        assert_ne!(
                            flag(&low, regmap::OF),
                            flag(&high, regmap::OF),
                            "OF must be unspecified: {mnemonic}/{width}/{count}"
                        );
                        continue;
                    }
                    let expected_of = match mnemonic {
                        "SHL" | "SAL" => msb(expected, width) ^ flag(&low, regmap::CF),
                        "SHR" => msb(original, width),
                        "SAR" => 0,
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        flag(&low, regmap::OF),
                        expected_of,
                        "{mnemonic}/{width}/{count}/OF"
                    );
                    assert_eq!(
                        flag(&high, regmap::OF),
                        expected_of,
                        "{mnemonic}/{width}/{count}/OF"
                    );
                }
            }
        }
    }

    #[test]
    fn double_shifts_match_sdm_reference_and_scope_overshift_choices() {
        let dst = 0x91a5_f00d_89ab_cdefu128;
        let src = 0x6e52_1234_7654_3210u128;
        for width in [16u16, 32, 64] {
            for count in counts(width) {
                let n = masked_count(width, count);
                for (mnemonic, program) in [("SHLD", &SHLD_LEFT), ("SHRD", &SHRD_RIGHT)] {
                    let rec = record(mnemonic, program, width, count);
                    let low = evaluate(&rec, initial(width, dst, src), false);
                    let high = evaluate(&rec, initial(width, dst, src), true);
                    let original = dst & mask(width);
                    let source = src & mask(width);
                    if n == 0 {
                        assert_eq!(result(&low, width), original);
                        assert_eq!(result(&high, width), original);
                        for cid in [
                            regmap::CF,
                            regmap::OF,
                            regmap::SF,
                            regmap::ZF,
                            regmap::AF,
                            regmap::PF,
                        ] {
                            assert_eq!(flag(&low, cid), old_flag(cid));
                            assert_eq!(flag(&high, cid), old_flag(cid));
                        }
                    } else if n > u32::from(width) {
                        assert_ne!(
                            result(&low, width),
                            result(&high, width),
                            "result must be unspecified: {mnemonic}/{width}/{count}"
                        );
                        for cid in [
                            regmap::CF,
                            regmap::OF,
                            regmap::SF,
                            regmap::ZF,
                            regmap::AF,
                            regmap::PF,
                        ] {
                            assert_ne!(
                                flag(&low, cid),
                                flag(&high, cid),
                                "flag {cid} must be unspecified: {mnemonic}/{width}/{count}"
                            );
                        }
                    } else {
                        let expected = if mnemonic == "SHLD" {
                            ((original << n) | (source >> (u32::from(width) - n))) & mask(width)
                        } else {
                            (original >> n) | ((source << (u32::from(width) - n)) & mask(width))
                        };
                        assert_eq!(result(&low, width), expected, "{mnemonic}/{width}/{count}");
                        assert_eq!(result(&high, width), expected, "{mnemonic}/{width}/{count}");
                        let expected_cf = if mnemonic == "SHLD" {
                            (original >> (u32::from(width) - n)) & 1
                        } else {
                            (original >> (n - 1)) & 1
                        };
                        for (cid, expected_flag) in [
                            (regmap::CF, expected_cf),
                            (regmap::SF, msb(expected, width)),
                            (regmap::ZF, u128::from(expected == 0)),
                            (regmap::PF, parity(expected)),
                        ] {
                            assert_eq!(
                                flag(&low, cid),
                                expected_flag,
                                "{mnemonic}/{width}/{count}/flag{cid}"
                            );
                            assert_eq!(
                                flag(&high, cid),
                                expected_flag,
                                "{mnemonic}/{width}/{count}/flag{cid}"
                            );
                        }
                        assert_ne!(flag(&low, regmap::AF), flag(&high, regmap::AF));
                        if n == 1 {
                            let expected_of = msb(original, width) ^ msb(expected, width);
                            assert_eq!(flag(&low, regmap::OF), expected_of);
                            assert_eq!(flag(&high, regmap::OF), expected_of);
                        } else {
                            assert_ne!(flag(&low, regmap::OF), flag(&high, regmap::OF));
                        }
                    }
                }
            }
        }

        // There is no encoded 8-bit SHLD/SHRD, but even a malformed decoder view
        // must not make an unselected candidate poison a backend.
        for count in counts(8) {
            for (mnemonic, program) in [("SHLD", &SHLD_LEFT), ("SHRD", &SHRD_RIGHT)] {
                let rec = record(mnemonic, program, 8, count);
                let _ = evaluate(&rec, initial(8, dst, src), false);
                let _ = evaluate(&rec, initial(8, dst, src), true);
            }
        }
    }

    fn rotate_reference(value: u128, width: u16, count: u32, left: bool) -> u128 {
        if count == 0 {
            return value & mask(width);
        }
        if left {
            ((value << count) | (value >> (u32::from(width) - count))) & mask(width)
        } else {
            ((value >> count) | (value << (u32::from(width) - count))) & mask(width)
        }
    }

    #[test]
    fn rotates_match_sdm_masked_and_modulo_count_rules() {
        let dst = 0xd3a5_f00d_89ab_cdefu128;
        for width in [8u16, 16, 32, 64] {
            for count in counts(width) {
                let masked = masked_count(width, count);
                let effective = masked % u32::from(width);
                for (mnemonic, program, left) in [("ROL", &ROL, true), ("ROR", &ROR, false)] {
                    let rec = record(mnemonic, program, width, count);
                    let low = evaluate(&rec, initial(width, dst, 0), false);
                    let high = evaluate(&rec, initial(width, dst, 0), true);
                    let expected = rotate_reference(dst & mask(width), width, effective, left);
                    assert_eq!(result(&low, width), expected, "{mnemonic}/{width}/{count}");
                    assert_eq!(result(&high, width), expected, "{mnemonic}/{width}/{count}");
                    for cid in [regmap::SF, regmap::ZF, regmap::AF, regmap::PF] {
                        assert_eq!(flag(&low, cid), old_flag(cid));
                        assert_eq!(flag(&high, cid), old_flag(cid));
                    }
                    if masked == 0 {
                        assert_eq!(flag(&low, regmap::CF), old_flag(regmap::CF));
                        assert_eq!(flag(&low, regmap::OF), old_flag(regmap::OF));
                        assert_eq!(flag(&high, regmap::CF), old_flag(regmap::CF));
                        assert_eq!(flag(&high, regmap::OF), old_flag(regmap::OF));
                    } else {
                        let expected_cf = if left {
                            expected & 1
                        } else {
                            msb(expected, width)
                        };
                        assert_eq!(flag(&low, regmap::CF), expected_cf);
                        assert_eq!(flag(&high, regmap::CF), expected_cf);
                        if masked == 1 {
                            let expected_of = if left {
                                msb(expected, width) ^ expected_cf
                            } else {
                                msb(expected, width) ^ ((expected >> (width - 2)) & 1)
                            };
                            assert_eq!(flag(&low, regmap::OF), expected_of);
                            assert_eq!(flag(&high, regmap::OF), expected_of);
                        } else {
                            assert_ne!(flag(&low, regmap::OF), flag(&high, regmap::OF));
                        }
                    }
                }
            }
        }
    }

    fn rotate_carry_reference(
        value: u128,
        old_cf: u128,
        width: u16,
        count: u32,
        left: bool,
    ) -> (u128, u128) {
        if count == 0 {
            return (value & mask(width), old_cf);
        }
        let field_bits = width + 1;
        let field_mask = mask(field_bits);
        let field = ((old_cf & 1) << width) | (value & mask(width));
        let rotated = if left {
            ((field << count) | (field >> (u32::from(field_bits) - count))) & field_mask
        } else {
            ((field >> count) | (field << (u32::from(field_bits) - count))) & field_mask
        };
        (rotated & mask(width), (rotated >> width) & 1)
    }

    #[test]
    fn carry_rotates_match_sdm_and_preserve_all_unaffected_flags() {
        let dst = 0xd3a5_f00d_89ab_cdefu128;
        for width in [8u16, 16, 32, 64] {
            for count in counts(width) {
                let masked = masked_count(width, count);
                let effective = masked % u32::from(width + 1);
                for (mnemonic, program, left) in [("RCL", &RCL, true), ("RCR", &RCR, false)] {
                    let rec = record(mnemonic, program, width, count);
                    let low = evaluate(&rec, initial(width, dst, 0), false);
                    let high = evaluate(&rec, initial(width, dst, 0), true);
                    let (expected, expected_cf) = rotate_carry_reference(
                        dst & mask(width),
                        old_flag(regmap::CF),
                        width,
                        effective,
                        left,
                    );
                    assert_eq!(result(&low, width), expected, "{mnemonic}/{width}/{count}");
                    assert_eq!(result(&high, width), expected, "{mnemonic}/{width}/{count}");
                    for cid in [regmap::SF, regmap::ZF, regmap::AF, regmap::PF] {
                        assert_eq!(flag(&low, cid), old_flag(cid));
                        assert_eq!(flag(&high, cid), old_flag(cid));
                    }
                    if effective == 0 {
                        assert_eq!(flag(&low, regmap::CF), old_flag(regmap::CF));
                        assert_eq!(flag(&low, regmap::OF), old_flag(regmap::OF));
                        assert_eq!(flag(&high, regmap::CF), old_flag(regmap::CF));
                        assert_eq!(flag(&high, regmap::OF), old_flag(regmap::OF));
                    } else {
                        assert_eq!(flag(&low, regmap::CF), expected_cf);
                        assert_eq!(flag(&high, regmap::CF), expected_cf);
                        if masked == 1 {
                            let expected_of = if left {
                                msb(expected, width) ^ expected_cf
                            } else {
                                msb(dst, width) ^ old_flag(regmap::CF)
                            };
                            assert_eq!(flag(&low, regmap::OF), expected_of);
                            assert_eq!(flag(&high, regmap::OF), expected_of);
                        } else {
                            assert_ne!(flag(&low, regmap::OF), flag(&high, regmap::OF));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn undefined_outputs_are_scoped_poison_free_choices_and_dispatch_is_exact() {
        for (mnemonic, program) in [
            ("SHL", &SHL_LEFT),
            ("SAL", &SHL_LEFT),
            ("SHR", &SHR_RIGHT),
            ("SAR", &SAR_RIGHT),
            ("SHLD", &SHLD_LEFT),
            ("SHRD", &SHRD_RIGHT),
            ("ROL", &ROL),
            ("ROR", &ROR),
            ("RCL", &RCL),
            ("RCR", &RCR),
        ] {
            let rec = record(
                mnemonic,
                program,
                if mnemonic.starts_with("SH") && mnemonic.len() == 4 {
                    16
                } else {
                    8
                },
                3,
            );
            let choices: Vec<_> = rec
                .actions
                .iter()
                .filter_map(|action| match action {
                    SemanticAction::Choice { spec } => Some(&spec.request),
                    _ => None,
                })
                .collect();
            let (unspecified, profiles): (Vec<_>, Vec<_>) = choices
                .into_iter()
                .partition(|request| request.kind == ChoiceKind::Unspecified);
            assert!(
                !unspecified.is_empty(),
                "{mnemonic} must expose undefined outputs as choices"
            );
            assert!(unspecified.iter().all(|request| {
                request.kind == ChoiceKind::Unspecified
                    && request.scope == ChoiceScope::ProducedValue
                    && request.correlation.is_none()
            }));
            let expected_keys: &[u64] = match mnemonic {
                "SHL" | "SAL" | "SHR" | "SAR" => &[8715, 8726],
                "SHLD" | "SHRD" => &[8723],
                "ROL" | "ROR" => &[8722],
                "RCL" | "RCR" => &[8725],
                _ => unreachable!(),
            };
            let mut keys: Vec<_> = profiles
                .into_iter()
                .map(|request| {
                    assert_eq!(request.kind, ChoiceKind::ImplementationDefined);
                    assert_eq!(request.scope, ChoiceScope::MachineProfile);
                    request.correlation.expect("profile choice key").0
                })
                .collect();
            keys.sort_unstable();
            assert_eq!(keys.as_slice(), expected_keys, "{mnemonic}");
            assert!(crate::x86::programs::program_for(mnemonic).is_some());
        }
    }
}
