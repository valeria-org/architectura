use super::*;

pub(super) const ENTRIES: &[SemEntry] = &[
    // ── AVX-512 opmask register ops ──
    // The mask registers `k0`..`k7` are ordinary 64-bit registers here, so their
    // bitwise ALU ops are the 3-operand `Binary`/`Move`/`Unary` patterns. All four
    // width suffixes (`B`/`W`/`D`/`Q`) share the same semantics (upper mask bits
    // are 0), differing only by mnemonic. Flag-setting (`KORTEST`/`KTEST`) and
    // shifts (`KSHIFTL`/`KSHIFTR`) are `Native` programs.
    SemEntry::sem("KMOVB", Pattern::Move, OpKind::None, F::None),
    SemEntry::sem("KMOVW", Pattern::Move, OpKind::None, F::None),
    SemEntry::sem("KMOVD", Pattern::Move, OpKind::None, F::None),
    SemEntry::sem("KMOVQ", Pattern::Move, OpKind::None, F::None),
    SemEntry::sem("KANDB", Pattern::Binary, bin(BinOp::And), F::None),
    SemEntry::sem("KANDW", Pattern::Binary, bin(BinOp::And), F::None),
    SemEntry::sem("KANDD", Pattern::Binary, bin(BinOp::And), F::None),
    SemEntry::sem("KANDQ", Pattern::Binary, bin(BinOp::And), F::None),
    // `KANDN` = `~src1 & src2` — the operand order is swapped vs archsem's
    // `AndNot(a,b)=a&~b`, so it needs a program (like x86 `PANDN`), not the pattern.
    SemEntry::native("KANDNB"),
    SemEntry::native("KANDNW"),
    SemEntry::native("KANDND"),
    SemEntry::native("KANDNQ"),
    SemEntry::sem("KORB", Pattern::Binary, bin(BinOp::Or), F::None),
    SemEntry::sem("KORW", Pattern::Binary, bin(BinOp::Or), F::None),
    SemEntry::sem("KORD", Pattern::Binary, bin(BinOp::Or), F::None),
    SemEntry::sem("KORQ", Pattern::Binary, bin(BinOp::Or), F::None),
    SemEntry::sem("KXORB", Pattern::Binary, bin(BinOp::Xor), F::None),
    SemEntry::sem("KXORW", Pattern::Binary, bin(BinOp::Xor), F::None),
    SemEntry::sem("KXORD", Pattern::Binary, bin(BinOp::Xor), F::None),
    SemEntry::sem("KXORQ", Pattern::Binary, bin(BinOp::Xor), F::None),
    SemEntry::sem("KXNORB", Pattern::Binary, bin(BinOp::Xnor), F::None),
    SemEntry::sem("KXNORW", Pattern::Binary, bin(BinOp::Xnor), F::None),
    SemEntry::sem("KXNORD", Pattern::Binary, bin(BinOp::Xnor), F::None),
    SemEntry::sem("KXNORQ", Pattern::Binary, bin(BinOp::Xnor), F::None),
    SemEntry::sem("KADDB", Pattern::Binary, bin(BinOp::Add), F::None),
    SemEntry::sem("KADDW", Pattern::Binary, bin(BinOp::Add), F::None),
    SemEntry::sem("KADDD", Pattern::Binary, bin(BinOp::Add), F::None),
    SemEntry::sem("KADDQ", Pattern::Binary, bin(BinOp::Add), F::None),
    SemEntry::sem("KNOTB", Pattern::Unary, un(UnOp::Not), F::None),
    SemEntry::sem("KNOTW", Pattern::Unary, un(UnOp::Not), F::None),
    SemEntry::sem("KNOTD", Pattern::Unary, un(UnOp::Not), F::None),
    SemEntry::sem("KNOTQ", Pattern::Unary, un(UnOp::Not), F::None),
    // KSHIFTL/R (shift-by-imm) + KORTEST (flag test) are Native programs.
    SemEntry::native("KSHIFTLB"),
    SemEntry::native("KSHIFTLW"),
    SemEntry::native("KSHIFTLD"),
    SemEntry::native("KSHIFTLQ"),
    SemEntry::native("KSHIFTRB"),
    SemEntry::native("KSHIFTRW"),
    SemEntry::native("KSHIFTRD"),
    SemEntry::native("KSHIFTRQ"),
    SemEntry::native("KORTESTB"),
    SemEntry::native("KORTESTW"),
    SemEntry::native("KORTESTD"),
    SemEntry::native("KORTESTQ"),
];
