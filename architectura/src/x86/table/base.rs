use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // --- arithmetic + logic ---
    SemEntry::sem("ADD", Pattern::BinaryRmw, bin(BinOp::Add), F::Add).atomic(),
    SemEntry::sem("SUB", Pattern::BinaryRmw, bin(BinOp::Sub), F::Sub).atomic(),
    SemEntry::sem("ADC", Pattern::BinaryRmw, bin(BinOp::Add), F::Add)
        .atomic()
        .carry_in(),
    SemEntry::sem("SBB", Pattern::BinaryRmw, bin(BinOp::Sub), F::Sub)
        .atomic()
        .carry_in(),
    SemEntry::native("XADD").atomic(),
    SemEntry::sem("CMP", Pattern::Compare, bin(BinOp::Sub), F::Sub),
    SemEntry::native("CMPXCHG").atomic(),
    SemEntry::sem("INC", Pattern::IncDec, bin(BinOp::Add), F::Add)
        .atomic()
        .carry_preserved(),
    SemEntry::sem("DEC", Pattern::IncDec, bin(BinOp::Sub), F::Sub)
        .atomic()
        .carry_preserved(),
    SemEntry::sem("NEG", Pattern::Unary, un(UnOp::Neg), F::Sub).atomic(),
    SemEntry::native("AADD"),
    SemEntry::native("AAND"),
    SemEntry::native("AOR"),
    SemEntry::native("AXOR"),
    SemEntry::native("CMPccXADD"),
    SemEntry::sem("AND", Pattern::BinaryRmw, bin(BinOp::And), F::Logic).atomic(),
    SemEntry::sem("OR", Pattern::BinaryRmw, bin(BinOp::Or), F::Logic).atomic(),
    SemEntry::sem("XOR", Pattern::BinaryRmw, bin(BinOp::Xor), F::Logic).atomic(),
    SemEntry::sem("TEST", Pattern::Test, bin(BinOp::And), F::Logic),
    SemEntry::sem("NOT", Pattern::Unary, un(UnOp::Not), F::None).atomic(),
    SemEntry::native("BT"),
    SemEntry::native("BTR").atomic(),
    SemEntry::native("BTS").atomic(),
    SemEntry::native("BTC").atomic(),
    SemEntry::native("BSF"),
    SemEntry::native("BSR"),
    // F::Logic would wrongly derive PF from POPCNT's result.  The exact POPCNT,
    // LZCNT, and TZCNT values and instruction-specific flags are supplied by the
    // verified shadow programs in `programs.rs`; these table rows deliberately
    // retain F::None so the generic unary path cannot add a second flag recipe.
    SemEntry::sem("POPCNT", Pattern::Unary, un(UnOp::Popcnt), F::None),
    // --- data movement, stack, condition-code ---
    SemEntry::sem("MOV", Pattern::Move, OpKind::None, F::None),
    SemEntry::sem("MOVZX", Pattern::LoadExtend, OpKind::Zext, F::None),
    SemEntry::sem("MOVSX", Pattern::LoadExtend, OpKind::Sext, F::None),
    SemEntry::sem("MOVSXD", Pattern::LoadExtend, OpKind::Sext, F::None),
    SemEntry::sem("CBW", Pattern::Unary, OpKind::Sext, F::None).narrow(8),
    SemEntry::sem("CWDE", Pattern::Unary, OpKind::Sext, F::None).narrow(16),
    SemEntry::sem("CDQE", Pattern::Unary, OpKind::Sext, F::None).narrow(32),
    SemEntry::native("CWD"),
    SemEntry::native("CDQ"),
    SemEntry::native("CQO"),
    SemEntry::sem("BSWAP", Pattern::Unary, un(UnOp::Bswap), F::None),
    SemEntry::native("MOVBE"),
    // MOVDIRI m,r: x86 order is op0=dest(mem), op1=src(reg) — Move (write op0
    // = read op1), NOT Store (which is ARM op0=value/op1=mem order).
    SemEntry::sem("MOVDIRI", Pattern::Move, OpKind::None, F::None),
    SemEntry::native("MOVDIR64B"),
    SemEntry::sem("XCHG", Pattern::Xchg, OpKind::None, F::None).atomic(),
    SemEntry::sem("PUSH", Pattern::Push, OpKind::None, F::None),
    SemEntry::sem("POP", Pattern::Pop, OpKind::None, F::None),
    SemEntry::sem("LEA", Pattern::Lea, OpKind::None, F::None),
    SemEntry::native("LEAVE"),
    SemEntry::native("ENTER"),
    SemEntry::sem("SETcc", Pattern::CondSet, OpKind::None, F::None),
    SemEntry::sem("CMOVcc", Pattern::CondSelect, OpKind::None, F::None),
    // --- shift / rotate ---
    SemEntry::sem("SHL", Pattern::ShiftRmw, bin(BinOp::Shl), F::None),
    SemEntry::sem("SAL", Pattern::ShiftRmw, bin(BinOp::Shl), F::None),
    SemEntry::sem("SHR", Pattern::ShiftRmw, bin(BinOp::LShr), F::None),
    SemEntry::sem("SAR", Pattern::ShiftRmw, bin(BinOp::AShr), F::None),
    SemEntry::sem("ROL", Pattern::ShiftRmw, bin(BinOp::Rol), F::None),
    SemEntry::sem("ROR", Pattern::ShiftRmw, bin(BinOp::Ror), F::None),
    SemEntry::native("RCL"),
    SemEntry::native("RCR"),
    SemEntry::native("SHLD"),
    SemEntry::native("SHRD"),
    // --- MUL/DIV + BMI1/BMI2/ABM + AMD TBM ---
    SemEntry::native("MUL"),
    SemEntry::native("IMUL"),
    SemEntry::native("DIV"),
    SemEntry::native("IDIV"),
    // ANDN = (~src1) & src2 — the inverted first operand makes it procedural.
    SemEntry::native("ANDN"),
    SemEntry::native("BEXTR"),
    SemEntry::native("BLSI"),
    SemEntry::native("BLSMSK"),
    SemEntry::native("BLSR"),
    SemEntry::native("BZHI"),
    SemEntry::sem("TZCNT", Pattern::Unary, un(UnOp::Ctz), F::None),
    SemEntry::sem("LZCNT", Pattern::Unary, un(UnOp::Clz), F::None),
    SemEntry::native("PDEP"),
    SemEntry::native("PEXT"),
    SemEntry::native("MULX"),
    SemEntry::sem("RORX", Pattern::Binary, bin(BinOp::Ror), F::None),
    SemEntry::sem("SARX", Pattern::Binary, bin(BinOp::AShr), F::None),
    SemEntry::sem("SHRX", Pattern::Binary, bin(BinOp::LShr), F::None),
    SemEntry::sem("SHLX", Pattern::Binary, bin(BinOp::Shl), F::None),
    SemEntry::native("BLCFILL"),
    SemEntry::native("BLCI"),
    SemEntry::native("BLCIC"),
    SemEntry::native("BLCMSK"),
    SemEntry::native("BLCS"),
    SemEntry::native("BLSFILL"),
    SemEntry::native("BLSIC"),
    SemEntry::native("T1MSKC"),
    SemEntry::native("TZMSK"),
    // --- control transfers (side effects modeled as programs in programs.rs) ---
    SemEntry::native("CALL"),
    SemEntry::native("RET"),
    SemEntry::native("LOOP"),
    SemEntry::native("LOOPE"),
    SemEntry::native("LOOPNE"),
    // --- strings / flag-control / misc ---
    SemEntry::native("MOVS"),
    SemEntry::native("STOS"),
    SemEntry::native("LODS"),
    SemEntry::native("SCAS"),
    SemEntry::native("CMPS"),
    // REP/REPE/REPNE are decoded prefix metadata. The base row's program
    // returns a repeat effect when that metadata is present; synthetic
    // `REP <mnemonic>` rows would be unreachable from the decoder.
    // Flag set/clear ops have no operands and write a specific flag to a
    // constant — procedural, not a Move.
    SemEntry::native("CLC"),
    SemEntry::native("STC"),
    SemEntry::native("CMC"),
    SemEntry::native("CLD"),
    SemEntry::native("STD"),
    SemEntry::native("SAHF"),
    SemEntry::native("LAHF"),
    SemEntry::native("PUSHF"),
    SemEntry::native("PUSHFD"),
    SemEntry::native("PUSHFQ"),
    SemEntry::native("POPF"),
    SemEntry::native("POPFD"),
    SemEntry::native("POPFQ"),
    SemEntry::sys("STAC", &[]),
    SemEntry::sys("CLAC", &[]),
    SemEntry::nop("NOP"),
    // PAUSE is a scheduling hint: source-form-preserving recompilers must
    // retain it, never silently lower it to an ordinary NOP.
    SemEntry::preserve_form("PAUSE"),
    SemEntry::sys("PREFETCH", &[]),
    SemEntry::sys("LFENCE", &[]),
    SemEntry::sys("SFENCE", &[]),
    SemEntry::sys("MFENCE", &[]),
    SemEntry::nop("UD2"),
    SemEntry::sys("INT3", &[]),
    SemEntry::sys("INT", &[]),
    SemEntry::sys("INTO", &[]),
];
