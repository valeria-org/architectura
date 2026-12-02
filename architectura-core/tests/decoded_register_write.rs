use architectura_core::vm::{EffectSpecRef, ImmExpr, MicroOpRef, RegRef, SemProgram};
use architectura_core::{
    FlowClass, FormRegisterWriteExtension, InsnView, OperandView, RegisterDesc, RegisterId,
    SemEntry,
};

struct RegisterInsn {
    operand: OperandView,
}

impl InsnView for RegisterInsn {
    fn operand_count(&self) -> usize {
        1
    }

    fn operand(&self, index: usize) -> OperandView {
        assert_eq!(index, 0);
        self.operand.clone()
    }

    fn operand_width(&self) -> u16 {
        32
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        1
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1001
    }
}

static VALID: SemProgram = SemProgram::new(
    1,
    &[
        MicroOpRef::Const {
            dst: 0,
            val: ImmExpr::Lit(0),
            w: ImmExpr::Lit(32),
        },
        MicroOpRef::WriteReg {
            reg: RegRef::DecodedOperand {
                operand: 0,
                parent_bits: 64,
                extension: FormRegisterWriteExtension::ZeroExtend,
            },
            src: 0,
            w: ImmExpr::Lit(32),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ],
);

#[test]
fn decoded_register_parent_policy_is_admitted_for_a_matching_register() {
    let insn = RegisterInsn {
        operand: OperandView::Register(RegisterDesc::new(RegisterId::physical(0, 0), 32)),
    };
    VALID
        .verify_for_insn(&insn, &SemEntry::nop("RDSSPD"))
        .expect("32-bit decoded register write may zero-extend to a 64-bit parent");
}

#[test]
fn decoded_register_parent_policy_rejects_a_narrow_parent() {
    static INVALID: SemProgram = SemProgram::new(
        1,
        &[
            MicroOpRef::Const {
                dst: 0,
                val: ImmExpr::Lit(0),
                w: ImmExpr::Lit(32),
            },
            MicroOpRef::WriteReg {
                reg: RegRef::DecodedOperand {
                    operand: 0,
                    parent_bits: 16,
                    extension: FormRegisterWriteExtension::ZeroExtend,
                },
                src: 0,
                w: ImmExpr::Lit(32),
            },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ],
    );
    let insn = RegisterInsn {
        operand: OperandView::Register(RegisterDesc::new(RegisterId::physical(0, 0), 32)),
    };
    let errors = INVALID
        .verify_for_insn(&insn, &SemEntry::nop("RDSSPD"))
        .expect_err("a parent narrower than the decoded register must be rejected");
    assert!(errors.contains(|kind| matches!(
        kind,
        architectura_core::VerifyErrorKind::DecodedRegisterParentTooNarrow {
            operand: 0,
            parent_bits: 16,
            operand_bits: 32,
        }
    )));
}
