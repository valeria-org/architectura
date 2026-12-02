use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── scalar integer: moves ──
    SemEntry::sem("MOV", Pattern::Move, OpKind::None, F::None),
    SemEntry::sem("MVN", Pattern::Unary, un(UnOp::Not), F::None),
    SemEntry::sem("MOVZ", Pattern::Move, OpKind::None, F::None),
    // MOVN writes ~(imm<<shift): the complement is in the pattern, not the
    // decoder, so it is a Unary NOT of the immediate (like MVN).
    SemEntry::sem("MOVN", Pattern::Unary, un(UnOp::Not), F::None),
    // MOVK merges a 16-bit field into the existing register (read-modify-write);
    // a plain Move would clobber the other bits — procedural.
    SemEntry::native("MOVK"),
    // ── scalar integer: arithmetic / logic (three-operand) ──
    SemEntry::sem("ADD", Pattern::Binary, bin(BinOp::Add), F::None),
    SemEntry::sem("ADDS", Pattern::Binary, bin(BinOp::Add), F::Add),
    SemEntry::sem("ADC", Pattern::Binary, bin(BinOp::Add), F::None).carry_in(),
    SemEntry::sem("ADCS", Pattern::Binary, bin(BinOp::Add), F::Add).carry_in(),
    SemEntry::sem("SUB", Pattern::Binary, bin(BinOp::Sub), F::None),
    SemEntry::sem("SUBS", Pattern::Binary, bin(BinOp::Sub), F::Sub),
    SemEntry::sem("SBC", Pattern::Native, bin(BinOp::Sub), F::None).carry_in(),
    SemEntry::sem("SBCS", Pattern::Native, bin(BinOp::Sub), F::Sub).carry_in(),
    SemEntry::sem("NGC", Pattern::Native, bin(BinOp::Sub), F::None).carry_in(),
    SemEntry::sem("NGCS", Pattern::Native, bin(BinOp::Sub), F::Sub).carry_in(),
    SemEntry::sem("AND", Pattern::Binary, bin(BinOp::And), F::None),
    SemEntry::sem("ANDS", Pattern::Binary, bin(BinOp::And), F::Logic),
    SemEntry::sem("ORR", Pattern::Binary, bin(BinOp::Or), F::None),
    SemEntry::sem("ORN", Pattern::Binary, bin(BinOp::OrNot), F::None),
    SemEntry::sem("EOR", Pattern::Binary, bin(BinOp::Xor), F::None),
    SemEntry::sem("EON", Pattern::Binary, bin(BinOp::Xnor), F::None),
    // BIC/BICS = Rn & ~Rm (BICS also sets N/Z from the result).
    SemEntry::sem("BIC", Pattern::Binary, bin(BinOp::AndNot), F::None),
    SemEntry::sem("BICS", Pattern::Binary, bin(BinOp::AndNot), F::Logic),
    // ── scalar integer: multiply / divide ──
    SemEntry::sem("MUL", Pattern::Binary, bin(BinOp::Mul), F::None),
    SemEntry::native("MADD"),
    SemEntry::native("MSUB"),
    SemEntry::native("MNEG"), // -(Xn*Xm)
    SemEntry::sem("UMULL", Pattern::Multiply, bin(BinOp::MulWideU), F::None),
    SemEntry::sem("SMULL", Pattern::Multiply, bin(BinOp::MulWideS), F::None),
    SemEntry::native("UMULH"), // high 64 of 64×64 — not the low-half Multiply
    SemEntry::native("SMULH"),
    SemEntry::native("UMADDL"), // widening multiply-ADD (4-operand)
    SemEntry::native("SMADDL"),
    SemEntry::native("UMSUBL"),
    SemEntry::native("SMSUBL"),
    SemEntry::native("UMNEGL"),
    SemEntry::native("SMNEGL"),
    SemEntry::sem("UDIV", Pattern::Binary, bin(BinOp::UDiv), F::None),
    SemEntry::sem("SDIV", Pattern::Binary, bin(BinOp::SDiv), F::None),
    // ── scalar integer: shifts / rotates (three-operand register form) ──
    SemEntry::sem("LSL", Pattern::Binary, bin(BinOp::Shl), F::None),
    SemEntry::sem("LSR", Pattern::Binary, bin(BinOp::LShr), F::None),
    SemEntry::sem("ASR", Pattern::Binary, bin(BinOp::AShr), F::None),
    SemEntry::sem("ROR", Pattern::Binary, bin(BinOp::Ror), F::None),
    // ── scalar integer: bit ops ──
    SemEntry::sem("CLZ", Pattern::Unary, un(UnOp::Clz), F::None),
    SemEntry::native("CLS"),
    SemEntry::sem("RBIT", Pattern::Unary, un(UnOp::BitReverse), F::None),
    SemEntry::native("REV"),
    SemEntry::native("EXTR"),
    SemEntry::sem("NEG", Pattern::Unary, un(UnOp::Neg), F::None),
    // ── scalar integer: compare / test ──
    SemEntry::sem("CMP", Pattern::Compare, bin(BinOp::Sub), F::Sub),
    SemEntry::sem("CMN", Pattern::Compare, bin(BinOp::Add), F::Add),
    SemEntry::sem("TST", Pattern::Test, bin(BinOp::And), F::Logic),
    SemEntry::native("CCMP"),
    SemEntry::native("CCMN"),
    // ── scalar integer: conditional select / set ──
    SemEntry::sem("CSEL", Pattern::CondSelect, OpKind::None, F::None),
    SemEntry::native("CSINC"),
    SemEntry::native("CSINV"),
    SemEntry::native("CSNEG"),
    SemEntry::native("CINC"), // cond ? Xn+1 : Xn — no second source operand
    SemEntry::native("CNEG"), // cond ? -Xn : Xn
    SemEntry::sem("CSET", Pattern::CondSet, OpKind::Zext, F::None),
    SemEntry::sem("CSETM", Pattern::CondSet, OpKind::Sext, F::None),
    // ── scalar integer: bitfield ──
    // The raw `UBFM`/`SBFM`/`BFM` have no program: farm64 always
    // alias-resolves them to the forms below (`UBFX`/`SBFX`/`LSL`/`SXTB`/…), which
    // are all ported, so these base mnemonics are never actually decoded here.
    SemEntry::native("UBFM"),
    SemEntry::native("SBFM"),
    SemEntry::native("BFM"),
    // Alias forms farm64 actually emits (generated from bitfield.asem).
    SemEntry::native("UBFX"),
    SemEntry::native("SBFX"),
    SemEntry::native("UBFIZ"),
    SemEntry::native("SBFIZ"),
    SemEntry::native("BFI"),
    SemEntry::native("BFXIL"),
    SemEntry::sem("SXTB", Pattern::Unary, OpKind::Sext, F::None).narrow(8),
    SemEntry::sem("SXTH", Pattern::Unary, OpKind::Sext, F::None).narrow(16),
    SemEntry::sem("SXTW", Pattern::Unary, OpKind::Sext, F::None).narrow(32),
    SemEntry::sem("UXTB", Pattern::Unary, OpKind::Zext, F::None).narrow(8),
    SemEntry::sem("UXTH", Pattern::Unary, OpKind::Zext, F::None).narrow(16),
    // farm64 canonicalizes the architectural UXTW bitfield alias to UBFX;
    // its UXTW mnemonic enum has no emitted fixed-width instruction form.
    // ── scalar integer: address generation ──
    SemEntry::sem("ADR", Pattern::Lea, OpKind::None, F::None),
    SemEntry::sem("ADRP", Pattern::Lea, OpKind::None, F::None),
];
