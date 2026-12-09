//! Symbolic schematic and dataflow-graph rendering for a compiled program.
//!
//! `archsemc build` answers "what table does this source produce"; this module
//! answers "what does this program *do*". It re-reads the verified micro-op
//! stream and prints it as folded, architecturally named expressions — `N <-
//! %cond ? %r <s 0 : imm(op2)[3]` instead of a `Select`/`WriteFlag` slot pair —
//! and emits the same dataflow as Graphviz DOT or JSON for external tooling.
//!
//! # Honesty
//!
//! The renderer is a *view*, never an authority: it reads what the canonical
//! verifier already accepted and changes nothing. Two rules keep the view from
//! claiming more than it knows.
//!
//! * **Every op appears.** A variant this module has no symbolic form for is
//!   printed structurally and counted, and the header then reports the program
//!   as `partial`. Nothing is silently dropped, so a reader can never mistake an
//!   unrendered op for an absent one.
//! * **Folding is conservative.** A value is inlined into its consumer only when
//!   the program has exactly one definition and exactly one read of it in the
//!   same block. An op whose slot use this module does not model (via
//!   [`crate::cleanup`]'s whitelist, which treats an unknown op as reading
//!   everything) disables folding for the whole program rather than risk
//!   printing a value in a place it is not actually consumed.
//!
//! Architectural naming is presentation metadata only. Register names come from
//! the source unit's own `register` declarations — a `.asem` file can only name
//! a register it declared, so that map is complete — and flag/condition spelling
//! comes from a small per-namespace table below, defaulting to the canonical
//! architecture-neutral names.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use architectura_core::opaque::OpaqueIntrinsicTemplateRef;
use architectura_core::vm::{
    AtomicEventSpec, BuildPred, FenceSpec, MemoryOrderingSource, RoundSrc,
};
use architectura_core::vm::{
    CondSrc, EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef, Slot, TargetSpecRef,
};
use architectura_core::{BinOp, CmpOp, Cond, Flag, FpUnOp, RegisterId, RegisterRole, UnOp};

use crate::lower::{CompiledProgram, CompiledUnit};

/// What to emit for a program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    /// The human-readable symbolic schematic.
    Schematic,
    /// Graphviz DOT of the dataflow graph.
    Dot,
    /// The same graph as JSON, for external tooling.
    Json,
}

impl Format {
    /// Parse an `--emit` value.
    #[must_use]
    pub fn parse(value: &str) -> Option<Format> {
        match value {
            "schematic" | "text" => Some(Format::Schematic),
            "dot" | "graph" => Some(Format::Dot),
            "json" => Some(Format::Json),
            _ => None,
        }
    }
}

/// Architecture-specific spelling for flags, conditions, and named registers.
pub struct Naming {
    namespace: String,
    registers: BTreeMap<RegisterId, String>,
}

impl Naming {
    /// Derive naming from a compiled unit: its module namespace (`arm64` in
    /// `arm64.conditional_ops`) selects the flag/condition table, and its
    /// `register` declarations supply every name a program in it can use.
    #[must_use]
    pub fn for_unit(unit: &CompiledUnit) -> Naming {
        let namespace = unit
            .module
            .split('.')
            .next()
            .unwrap_or(unit.module.as_str())
            .to_string();
        Naming {
            namespace,
            registers: unit.register_names.clone(),
        }
    }

    /// The namespace whose spelling table is in use.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    fn is_arm64(&self) -> bool {
        matches!(self.namespace.as_str(), "arm64" | "aarch64")
    }

    fn is_x86(&self) -> bool {
        matches!(self.namespace.as_str(), "x86" | "x86_64" | "amd64")
    }

    fn flag(&self, flag: Flag) -> &'static str {
        if self.is_arm64() {
            match flag {
                Flag::Zero => return "Z",
                Flag::Sign => return "N",
                Flag::Carry => return "C",
                Flag::Overflow => return "V",
                // ARM64 has no parity or aux-carry; fall through to the
                // neutral name rather than invent a spelling for it.
                _ => {}
            }
        } else if self.is_x86() {
            match flag {
                Flag::Zero => return "ZF",
                Flag::Sign => return "SF",
                Flag::Carry => return "CF",
                Flag::Overflow => return "OF",
                Flag::Parity => return "PF",
                Flag::AuxCarry => return "AF",
                _ => {}
            }
        }
        match flag {
            Flag::Zero => "zero",
            Flag::Sign => "sign",
            Flag::Carry => "carry",
            Flag::Overflow => "overflow",
            Flag::Parity => "parity",
            Flag::AuxCarry => "aux-carry",
            _ => "flag?",
        }
    }

    fn cond(&self, cond: Cond) -> &'static str {
        if self.is_arm64() {
            match cond {
                Cond::Eq => return "EQ",
                Cond::Ne => return "NE",
                Cond::ULt => return "LO",
                Cond::UGe => return "HS",
                Cond::ULe => return "LS",
                Cond::UGt => return "HI",
                Cond::SLt => return "LT",
                Cond::SGe => return "GE",
                Cond::SLe => return "LE",
                Cond::SGt => return "GT",
                Cond::Neg => return "MI",
                Cond::Pos => return "PL",
                Cond::Ovf => return "VS",
                Cond::NoOvf => return "VC",
                Cond::Always => return "AL",
                _ => {}
            }
        } else if self.is_x86() {
            match cond {
                Cond::Eq => return "E",
                Cond::Ne => return "NE",
                Cond::ULt => return "B",
                Cond::UGe => return "AE",
                Cond::ULe => return "BE",
                Cond::UGt => return "A",
                Cond::SLt => return "L",
                Cond::SGe => return "GE",
                Cond::SLe => return "LE",
                Cond::SGt => return "G",
                Cond::Neg => return "S",
                Cond::Pos => return "NS",
                Cond::Ovf => return "O",
                Cond::NoOvf => return "NO",
                Cond::ParityEven => return "PE",
                Cond::ParityOdd => return "PO",
                _ => {}
            }
        }
        match cond {
            Cond::Eq => "eq",
            Cond::Ne => "ne",
            Cond::ULt => "ult",
            Cond::UGe => "uge",
            Cond::ULe => "ule",
            Cond::UGt => "ugt",
            Cond::SLt => "slt",
            Cond::SGe => "sge",
            Cond::SLe => "sle",
            Cond::SGt => "sgt",
            Cond::Neg => "neg",
            Cond::Pos => "pos",
            Cond::Ovf => "ovf",
            Cond::NoOvf => "no-ovf",
            Cond::ParityEven => "parity-even",
            Cond::ParityOdd => "parity-odd",
            Cond::Always => "always",
        }
    }

    fn register(&self, id: RegisterId) -> String {
        if let Some(name) = self.registers.get(&id) {
            return name.clone();
        }
        // Undeclared: show the identity rather than invent a spelling.
        let role = match id.role {
            RegisterRole::Physical => "reg",
            RegisterRole::Flag => "flag",
            RegisterRole::System => "sys",
            _ => "reg?",
        };
        if id.offset == 0 {
            format!("{role}#{:#x}@{}", id.cid, id.arch)
        } else {
            format!("{role}#{:#x}@{}+{}", id.cid, id.arch, id.offset)
        }
    }

    fn reg_ref(&self, reg: &RegRef) -> String {
        match reg {
            RegRef::Named(id) => self.register(*id),
            RegRef::Indexed {
                base,
                index,
                count,
                index_bits,
            } => format!("{}[%s{index}:{index_bits}]/{count}", self.register(*base)),
            RegRef::DecodedOperand {
                operand,
                parent_bits,
                ..
            } => format!("reg(op{operand}):{parent_bits}"),
            RegRef::StackPointer => "SP".to_string(),
            _ => "reg?".to_string(),
        }
    }

    /// A computed bank member: `BANK[offset]/count`.
    fn computed(&self, base: RegisterId, offset: &ImmExprRef<'_>, count: u16) -> String {
        format!("{}[{}]/{count}", self.register(base), imm(offset, 0))
    }
}

// ---------------------------------------------------------------------------
// Immediate expressions
// ---------------------------------------------------------------------------

/// Binding power of an atom. Higher binds tighter.
const ATOM: u8 = 9;

fn imm_prec(expr: &ImmExprRef<'_>) -> u8 {
    // The bit-index fold below rewrites this shape into a postfix form, which
    // binds like an atom. Deciding otherwise here would wrap `imm(op2)[3]` in
    // the parentheses its `And` node would have needed.
    if bit_index(expr).is_some() {
        return ATOM;
    }
    match expr {
        ImmExprRef::Mul(..) | ImmExprRef::Div(..) => 6,
        ImmExprRef::Add(..) | ImmExprRef::Sub(..) => 5,
        ImmExprRef::Shl(..) | ImmExprRef::Shr(..) => 4,
        ImmExprRef::And(..) => 3,
        ImmExprRef::Xor(..) => 2,
        _ => ATOM,
    }
}

fn render_lit(value: i64) -> String {
    if (-1024..=1024).contains(&value) {
        format!("{value}")
    } else if value < 0 {
        format!("-{:#x}", value.unsigned_abs())
    } else {
        format!("{value:#x}")
    }
}

/// Render an immediate expression, parenthesized against a `parent` operator's
/// binding power.
///
/// Matched exhaustively on purpose: a new immediate form in the core vocabulary
/// should fail this build rather than reach a reader as a `Debug` blob.
fn imm(expr: &ImmExprRef<'_>, parent: u8) -> String {
    if let Some((base, bit)) = bit_index(expr) {
        return format!("{}[{bit}]", imm(base, ATOM));
    }

    let text = match expr {
        ImmExprRef::Lit(value) => render_lit(*value),
        ImmExprRef::DstWidth => "W".to_string(),
        ImmExprRef::DstWidthX2 => "2W".to_string(),
        ImmExprRef::HalfDst => "W/2".to_string(),
        ImmExprRef::OperandWidth(op) => format!("width(op{op})"),
        ImmExprRef::ImmOfOperand(op) => format!("imm(op{op})"),
        ImmExprRef::SystemRegisterSelectorOfOperand(op) => format!("sysreg(op{op})"),
        ImmExprRef::OperandRegNum(op) => format!("regnum(op{op})"),
        ImmExprRef::ElemBits => "E".to_string(),
        ImmExprRef::LaneCount => "L".to_string(),
        ImmExprRef::OperandLane(op) => format!("lane(op{op})"),
        ImmExprRef::OperandLaneBits(op) => format!("lane_bits(op{op})"),
        ImmExprRef::OperandShift(op) => format!("shift(op{op})"),
        ImmExprRef::MemScale(op) => format!("scale(op{op})"),
        ImmExprRef::MemDisp(op) => format!("disp(op{op})"),
        ImmExprRef::MemIndexWidth(op) => format!("index_width(op{op})"),
        ImmExprRef::Lane => "i".to_string(),
        ImmExprRef::InsnAddr => "pc".to_string(),
        ImmExprRef::NextAddr => "pc.next".to_string(),
        ImmExprRef::EntryNarrowBits => "entry.narrow_bits".to_string(),
        ImmExprRef::StackWidth => "stack_w".to_string(),
        ImmExprRef::AddrWidth => "addr_w".to_string(),
        ImmExprRef::AddressSize => "addr_size".to_string(),
        ImmExprRef::EmbeddedRounding => "er".to_string(),
        ImmExprRef::OperandRegisterShiftAmount(i) => format!("shift_amount(op{i})"),
        ImmExprRef::OperandRegisterExtendAmount(i) => format!("extend_amount(op{i})"),
        ImmExprRef::InsnWord => "insn.word".to_string(),
        ImmExprRef::GuestAddrWidth => "guest_addr_w".to_string(),
        ImmExprRef::X86FpuOpcode => "fop".to_string(),
        ImmExprRef::MemSegment(i) => format!("seg(op{i})"),
        ImmExprRef::OperandVectorWidth(i) => format!("op{i}.vw"),
        ImmExprRef::OuterLane(depth) => format!("i.outer{depth}"),
        ImmExprRef::Mask(bits) => format!("mask({})", imm(bits, 0)),
        ImmExprRef::Add(a, b) => infix_imm(expr, a, "+", b),
        ImmExprRef::Sub(a, b) => infix_imm(expr, a, "-", b),
        ImmExprRef::Mul(a, b) => infix_imm(expr, a, "*", b),
        ImmExprRef::Div(a, b) => infix_imm(expr, a, "/", b),
        ImmExprRef::Shl(a, b) => infix_imm(expr, a, "<<", b),
        ImmExprRef::Shr(a, b) => infix_imm(expr, a, ">>", b),
        ImmExprRef::And(a, b) => infix_imm(expr, a, "&", b),
        ImmExprRef::Xor(a, b) => infix_imm(expr, a, "^", b),
    };
    if imm_prec(expr) < parent {
        format!("({text})")
    } else {
        text
    }
}

/// `(x >> k) & 1` selects one encoded bit. The bit-index form is how the
/// architecture manuals write it, and these dominate flag and field decoding.
fn bit_index<'a>(expr: &'a ImmExprRef<'a>) -> Option<(&'a ImmExprRef<'a>, i64)> {
    let ImmExprRef::And(left, right) = expr else {
        return None;
    };
    if !matches!(right, ImmExprRef::Lit(1)) {
        return None;
    }
    match left {
        ImmExprRef::Shr(base, ImmExprRef::Lit(bit)) => Some((base, *bit)),
        other => Some((other, 0)),
    }
}

fn infix_imm(
    parent: &ImmExprRef<'_>,
    left: &ImmExprRef<'_>,
    operator: &str,
    right: &ImmExprRef<'_>,
) -> String {
    let prec = imm_prec(parent);
    format!("{} {operator} {}", imm(left, prec), imm(right, prec + 1))
}

// ---------------------------------------------------------------------------
// Operator spelling
// ---------------------------------------------------------------------------

/// An integer binary op as infix text, or `None` if it reads better as a call.
fn binop_infix(op: BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::UDiv => "/u",
        BinOp::SDiv => "/s",
        BinOp::URem => "%u",
        BinOp::SRem => "%s",
        BinOp::And => "&",
        BinOp::Or => "|",
        BinOp::Xor => "^",
        BinOp::Shl => "<<",
        BinOp::LShr => ">>u",
        BinOp::AShr => ">>s",
        _ => return None,
    })
}

fn binop_call(op: BinOp) -> String {
    match op {
        BinOp::AndNot => "andnot".to_string(),
        BinOp::OrNot => "ornot".to_string(),
        BinOp::Xnor => "xnor".to_string(),
        BinOp::Rol => "rol".to_string(),
        BinOp::Ror => "ror".to_string(),
        BinOp::SMin => "smin".to_string(),
        BinOp::SMax => "smax".to_string(),
        BinOp::UMin => "umin".to_string(),
        BinOp::UMax => "umax".to_string(),
        BinOp::AddSatS => "add_sat.s".to_string(),
        BinOp::AddSatU => "add_sat.u".to_string(),
        BinOp::SubSatS => "sub_sat.s".to_string(),
        BinOp::SubSatU => "sub_sat.u".to_string(),
        BinOp::MulWideU => "mul_wide.u".to_string(),
        BinOp::MulWideS => "mul_wide.s".to_string(),
        other => format!("{other:?}").to_lowercase(),
    }
}

fn binop_prec(op: BinOp) -> u8 {
    match op {
        BinOp::Mul | BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem => 6,
        BinOp::Add | BinOp::Sub => 5,
        BinOp::Shl | BinOp::LShr | BinOp::AShr => 4,
        BinOp::And => 3,
        BinOp::Xor | BinOp::Or => 2,
        _ => ATOM,
    }
}

fn cmp_infix(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "==",
        CmpOp::Ne => "!=",
        CmpOp::ULt => "<u",
        CmpOp::ULe => "<=u",
        CmpOp::UGt => ">u",
        CmpOp::UGe => ">=u",
        CmpOp::SLt => "<s",
        CmpOp::SLe => "<=s",
        CmpOp::SGt => ">s",
        CmpOp::SGe => ">=s",
        _ => "cmp?",
    }
}

fn unop_text(op: UnOp, operand: &str) -> String {
    match op {
        UnOp::Not => format!("~{operand}"),
        UnOp::Neg => format!("-{operand}"),
        UnOp::Popcnt => format!("popcnt({operand})"),
        UnOp::Clz => format!("clz({operand})"),
        UnOp::Ctz => format!("ctz({operand})"),
        UnOp::Bswap => format!("bswap({operand})"),
        UnOp::BitReverse => format!("rbit({operand})"),
        other => format!("{}({operand})", format!("{other:?}").to_lowercase()),
    }
}

// ---------------------------------------------------------------------------
// Slot-use analysis
// ---------------------------------------------------------------------------

/// How wide a folded expression may get before it takes a line of its own.
/// Wide enough for a full idiom — `%cond ? ((a ^ b) & (a ^ r)) <s 0 : imm(op2)[0]`
/// — and no wider, so no line folds into an unreadable term.
const FOLD_WIDTH: usize = 64;

/// How wide an atom may be before repeating it at every use costs more than
/// naming it once. `op0`, `X30`, `imm(op2)[3]` repeat well;
/// `cond_holds(insn.cond)` four times does not.
const ATOM_INLINE_WIDTH: usize = 12;

/// How a value reaches the point that uses it.
#[derive(Clone)]
struct Value {
    text: String,
    /// Operator count in `text`. Zero marks an atom — an operand read, a
    /// constant, a register — which repeats at each use without duplicating work.
    cost: usize,
    /// Binding power of the outermost operator in `text`.
    prec: u8,
}

impl Value {
    fn atom(text: String) -> Value {
        Value {
            text,
            cost: 0,
            prec: ATOM,
        }
    }

    /// This value as a sub-expression of an operator with binding power `parent`.
    fn nested(&self, parent: u8) -> String {
        if self.prec < parent {
            format!("({})", self.text)
        } else {
            self.text.clone()
        }
    }
}

#[derive(Default)]
struct Analysis {
    def_count: HashMap<Slot, usize>,
    def_block: HashMap<Slot, usize>,
    read_count: HashMap<Slot, usize>,
    read_blocks: HashMap<Slot, BTreeSet<usize>>,
    /// An op whose reads this module does not model: it may read any slot, so
    /// no read count can be trusted for folding.
    pins_all: bool,
    /// An op whose writes this module does not model: it may define any slot,
    /// so no definition count can be trusted either.
    clobbers_all: bool,
    unknown: usize,
}

impl Analysis {
    fn scan(&mut self, ops: &[MicroOpRef<'_>], block: usize, next_block: &mut usize) {
        for op in ops {
            match writes_of(op) {
                Some(dsts) => {
                    for dst in dsts {
                        *self.def_count.entry(dst).or_default() += 1;
                        self.def_block.entry(dst).or_insert(block);
                    }
                }
                None => self.clobbers_all = true,
            }
            match reads_of(op) {
                Some(sources) => {
                    for slot in sources {
                        *self.read_count.entry(slot).or_default() += 1;
                        self.read_blocks.entry(slot).or_default().insert(block);
                    }
                }
                None => self.pins_all = true,
            }
            if !is_rendered(op) {
                self.unknown += 1;
            }
            for body in crate::cleanup::bodies(op) {
                *next_block += 1;
                let inner = *next_block;
                self.scan(body, inner, next_block);
            }
        }
    }

    /// Whether a value may be folded into its consumer instead of taking a line.
    fn foldable(&self, slot: Slot, block: usize, atom: bool, width: usize) -> bool {
        if self.clobbers_all || self.def_count.get(&slot).copied().unwrap_or(0) != 1 {
            return false;
        }
        let reads = self.read_count.get(&slot).copied().unwrap_or(0);
        // A value nothing reads always takes a line: an unread value is an
        // authoring error the compiler can be told to reject, so hiding it is
        // the one thing this renderer must not do.
        if !self.pins_all && reads == 0 {
            return false;
        }
        // An atom (an operand read, a constant, a register) duplicates no
        // operator and is invariant across blocks, so repeating a short one at
        // each use reads better than a name. A long atom repeated several times
        // does not, so it falls back to the one-read rule.
        if atom {
            return width <= ATOM_INLINE_WIDTH || (!self.pins_all && reads == 1);
        }
        if self.pins_all {
            return false;
        }
        reads == 1
            && self.def_block.get(&slot).copied() == Some(block)
            && self
                .read_blocks
                .get(&slot)
                .is_some_and(|blocks| blocks.len() == 1 && blocks.contains(&block))
    }
}

/// The slots an op reads, extending [`crate::cleanup`]'s whitelist with the
/// terminal effects a schematic has to show. `None` keeps that module's
/// conservative meaning: this op may read anything.
fn reads_of(op: &MicroOpRef<'_>) -> Option<Vec<Slot>> {
    if let Some((sources, _)) = crate::cleanup::pure_shape(op) {
        return Some(sources);
    }
    if let MicroOpRef::Return(spec) = op {
        return terminal_reads(spec);
    }
    crate::cleanup::effect_reads(op).or_else(|| extra_shape(op).map(|(reads, _)| reads))
}

fn terminal_reads(spec: &EffectSpecRef<'_>) -> Option<Vec<Slot>> {
    Some(match spec {
        EffectSpecRef::FallThrough | EffectSpecRef::Trap { .. } | EffectSpecRef::Stop(_) => {
            vec![]
        }
        EffectSpecRef::ConditionalTrap { cond, .. } => vec![*cond],
        EffectSpecRef::Jump(target) => target_reads(target),
        EffectSpecRef::Branch { cond, taken, .. } => {
            let mut slots = vec![*cond];
            slots.extend(target_reads(taken));
            slots
        }
        EffectSpecRef::Call { target, link, .. } => {
            let mut slots = target_reads(target);
            slots.push(*link);
            slots
        }
        EffectSpecRef::CallNextInstruction { target, .. } => target_reads(target),
        EffectSpecRef::Ret(slot) => slot.iter().copied().collect(),
        EffectSpecRef::RetMode(slot, _) => vec![*slot],
        // A `Rep` carries whole sub-programs, but each is verified with its own
        // slot array, so the only slot it reads *here* is the entry condition.
        EffectSpecRef::Rep { cond, .. } | EffectSpecRef::LoopLatch { cond } => vec![*cond],
        EffectSpecRef::Switch { value, .. } => vec![*value],
        _ => return None,
    })
}

fn target_reads(target: &TargetSpecRef<'_>) -> Vec<Slot> {
    match target {
        TargetSpecRef::Indirect(slot) | TargetSpecRef::IndirectMode(slot, _) => vec![*slot],
        _ => vec![],
    }
}

/// Whether this module has a symbolic form for the op. Anything else is printed
/// structurally and counted, so the header can say the rendering is partial.
///
/// Kept as one list rather than derived from the printer's `match`, because a
/// variant that quietly reaches the fallback arm is exactly what the count is
/// there to surface.
fn is_rendered(op: &MicroOpRef<'_>) -> bool {
    use MicroOpRef as M;
    matches!(
        op,
        // sources
        M::ReadOp { .. }
            | M::Const { .. }
            | M::ReadReg { .. }
            | M::ReadRegComputed { .. }
            | M::ReadFlag { .. }
            | M::ReadWriteMask { .. }
            | M::EffAddr { .. }
            | M::EffOffset { .. }
            | M::MemBase { .. }
            | M::MemIndex { .. }
            | M::EvalCond { .. }
            | M::Choice { .. }
            // integer values
            | M::BinOp { .. }
            | M::UnOp { .. }
            | M::Cmp { .. }
            | M::Select { .. }
            | M::Zext { .. }
            | M::Sext { .. }
            | M::Trunc { .. }
            | M::Snapshot { .. }
            | M::FunnelShift { .. }
            // floating point
            | M::FpBinOp { .. }
            | M::FpBinOpEx { .. }
            | M::FpUnary { .. }
            | M::FpUnaryEx { .. }
            | M::FpFma { .. }
            | M::FpFmaEx { .. }
            | M::FpCompare { .. }
            | M::FpConvert { .. }
            | M::FpConvertEx { .. }
            | M::FpToInt { .. }
            | M::FpToIntEx { .. }
            | M::IntToFp { .. }
            | M::IntToFpEx { .. }
            // vectors
            | M::VExtract { .. }
            | M::VInsert { .. }
            | M::VBroadcast { .. }
            | M::VShuffle { .. }
            | M::Lut { .. }
            | M::VecBinOp { .. }
            | M::VecUnOp { .. }
            | M::VecCompare { .. }
            | M::VecReduce { .. }
            | M::VecShiftVar { .. }
            | M::VecResize { .. }
            | M::VecFunnelShift { .. }
            | M::VecFpBinOp { .. }
            | M::VecFpBinOpEx { .. }
            | M::VecFpUnary { .. }
            | M::VecFpUnaryEx { .. }
            | M::VecFpCompare { .. }
            | M::VecFpFma { .. }
            | M::VecFpFmaEx { .. }
            | M::VecIntToFp { .. }
            | M::VecIntToFpEx { .. }
            | M::VecFpToInt { .. }
            | M::VecFpToIntEx { .. }
            | M::VecFpConvertEx { .. }
            // entry-parameterized
            | M::BinOpEntry { .. }
            | M::UnOpEntry { .. }
            | M::ExtendEntry { .. }
            | M::VecBinOpEntry { .. }
            | M::VecUnOpEntry { .. }
            | M::EmitFlagsEntry { .. }
            // memory
            | M::Load { .. }
            | M::LoadTry { .. }
            | M::LoadCond { .. }
            | M::LoadContract { .. } | M::LoadContractCond { .. }
            | M::Store { .. }
            | M::StoreCond { .. }
            | M::ProbeWrite { .. }
            | M::StoreContract { .. } | M::StoreContractCond { .. }
            | M::SegmentAddress { .. }
            | M::OperandGuestBase { .. }
            | M::LoadLinear { .. }
            | M::StoreLinear { .. }
            | M::AtomicRmw { .. }
            | M::AtomicCmpxchg { .. }
            | M::LoadExcl { .. }
            | M::StoreExcl { .. }
            | M::StoreExclCond { .. }
            | M::StructuredLoad { .. }
            | M::StructuredStore { .. }
            | M::VectorTableLookup { .. }
            // effects
            | M::WriteOp { .. }
            | M::WriteMasked { .. }
            | M::WriteWriteMask { .. }
            | M::WriteReg { .. }
            | M::WriteRegCond { .. }
            | M::WriteRegComputed { .. }
            | M::WriteRegCondComputed { .. }
            | M::ApplyWritebackCond { .. }
            | M::WriteFlag { .. }
            | M::EmitFlags { .. }
            | M::TrapIf { .. }
            | M::TrapIfCode { .. }
            | M::Require { .. }
            | M::Fault { .. }
            | M::ApplyWriteback { .. }
            | M::Fence { .. }
        | M::ClearReservation { .. }
            | M::Transaction { .. }
            | M::Progress { .. }
            | M::Commit
            // opaque execution
            | M::OpaqueIntrinsic { .. }
            | M::Intrinsic { .. }
            // blocks and terminal
            | M::StaticIf { .. }
            | M::Unroll { .. }
            | M::VLoop { .. }
            | M::Return(_)
    )
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// One rendered statement, before column alignment.
struct Line {
    depth: usize,
    /// `%name` for a value definition; empty for an effect or block delimiter.
    name: String,
    /// The type annotation, when the op carries a width.
    ty: String,
    body: String,
    note: String,
}

struct Printer<'a> {
    naming: &'a Naming,
    slot_names: &'a BTreeMap<u16, String>,
    /// Prefix for unnamed slots. An embedded sub-program has its own slot
    /// array, so `%s2` there is not `%s2` here; the prefix says which.
    scope: &'a str,
    analysis: Analysis,
    values: HashMap<Slot, Value>,
    /// Each defined slot's rendered width, kept even for folded values.
    types: HashMap<Slot, String>,
    lines: Vec<Line>,
}

impl Printer<'_> {
    /// The text a consumer should use for `slot`, at binding power `parent`.
    fn use_slot(&self, slot: Slot, parent: u8) -> String {
        match self.values.get(&slot) {
            Some(value) => value.nested(parent),
            None => self.slot_name(slot),
        }
    }

    fn slot_name(&self, slot: Slot) -> String {
        match self.slot_names.get(&slot) {
            Some(name) => format!("%{name}"),
            None => format!("%{}s{slot}", self.scope),
        }
    }

    fn cost_of(&self, slot: Slot) -> usize {
        self.values.get(&slot).map_or(0, |value| value.cost)
    }

    fn type_of(&self, slot: Slot) -> Option<String> {
        self.types.get(&slot).filter(|ty| !ty.is_empty()).cloned()
    }

    fn push(&mut self, depth: usize, name: &str, ty: &str, body: String, note: &str) {
        self.lines.push(Line {
            depth,
            name: name.to_string(),
            ty: ty.to_string(),
            body,
            note: note.to_string(),
        });
    }

    /// Record a computed value: fold it into its consumer, or give it a line.
    fn define(&mut self, dst: Slot, block: usize, depth: usize, ty: &str, value: Value) {
        // Kept whether or not the value is folded, so a consumer that carries no
        // width of its own (a `Select`) can still be annotated.
        self.types.insert(dst, ty.to_string());
        let atom = value.cost == 0;
        let width = value.text.chars().count();
        if width <= FOLD_WIDTH && self.analysis.foldable(dst, block, atom, width) {
            self.values.insert(dst, value);
            return;
        }
        let unread = !self.analysis.pins_all
            && self.analysis.read_count.get(&dst).copied().unwrap_or(0) == 0;
        let name = self.slot_name(dst);
        self.push(
            depth,
            &name,
            ty,
            value.text,
            if unread { "unread" } else { "" },
        );
        self.values.insert(dst, Value::atom(name));
    }

    fn block(
        &mut self,
        ops: &[MicroOpRef<'_>],
        block: usize,
        next_block: &mut usize,
        depth: usize,
    ) {
        for op in ops {
            self.op(op, block, next_block, depth);
        }
    }

    fn op(&mut self, op: &MicroOpRef<'_>, block: usize, next_block: &mut usize, depth: usize) {
        use MicroOpRef as M;
        match op {
            // ---- sources -------------------------------------------------
            M::ReadOp { dst, op: index, w } => {
                let ty = imm(w, 0);
                self.define(*dst, block, depth, &ty, Value::atom(format!("op{index}")));
            }
            M::Const { dst, val, w } => {
                let ty = imm(w, 0);
                // A constant is an atom in the slot graph but its *text* can be
                // an expression (`W >> 3`), so it keeps that expression's
                // binding power or a consumer would print `&op2 + W >> 3`.
                self.define(
                    *dst,
                    block,
                    depth,
                    &ty,
                    Value {
                        text: imm(val, 0),
                        cost: 0,
                        prec: imm_prec(val),
                    },
                );
            }
            M::ReadReg { dst, reg, w } => {
                let ty = imm(w, 0);
                let text = self.naming.reg_ref(reg);
                self.define(*dst, block, depth, &ty, Value::atom(text));
            }
            M::ReadRegComputed {
                dst,
                base,
                offset,
                count,
                w,
            } => {
                let ty = imm(w, 0);
                let text = self.naming.computed(*base, offset, *count);
                self.define(*dst, block, depth, &ty, Value::atom(text));
            }
            M::ReadFlag { dst, flag } => {
                let text = self.naming.flag(*flag).to_string();
                self.define(*dst, block, depth, "1", Value::atom(text));
            }
            M::ReadWriteMask { dst, w } => {
                let ty = imm(w, 0);
                self.define(
                    *dst,
                    block,
                    depth,
                    &ty,
                    Value::atom("write_mask".to_string()),
                );
            }
            M::EffAddr { dst, op: index } => {
                let text = format!("&op{index}");
                self.define(*dst, block, depth, "addr_w", Value::atom(text));
            }
            M::EffOffset { dst, op: index } => {
                let text = format!("offset(op{index})");
                self.define(*dst, block, depth, "addr_w", Value::atom(text));
            }
            M::MemBase { dst, op: index } => {
                let text = format!("base(op{index})");
                self.define(*dst, block, depth, "addr_w", Value::atom(text));
            }
            M::MemIndex { dst, op: index } => {
                let text = format!("index(op{index})");
                self.define(*dst, block, depth, "addr_w", Value::atom(text));
            }
            M::EvalCond { dst, cond } => {
                let text = match cond {
                    CondSrc::Lit(cond) => self.naming.cond(*cond).to_string(),
                    CondSrc::InsnPredicate => "cond_holds(insn.cond)".to_string(),
                    other => format!("cond_holds({other:?})"),
                };
                self.define(*dst, block, depth, "1", Value::atom(text));
            }
            M::Choice { dst, w, request } => {
                let ty = imm(w, 0);
                let text = format!("choice({:?})", request.kind);
                self.define(*dst, block, depth, &ty, Value::atom(text));
            }

            // ---- computed values -----------------------------------------
            M::BinOp {
                dst,
                op: operator,
                a,
                b,
                w,
            } => {
                let ty = imm(w, 0);
                let value = self.binary(*a, *b, *operator);
                self.define(*dst, block, depth, &ty, value);
            }
            M::UnOp {
                dst,
                op: operator,
                a,
                w,
            } => {
                let ty = imm(w, 0);
                let operand = self.use_slot(*a, ATOM);
                let cost = self.cost_of(*a) + 1;
                self.define(
                    *dst,
                    block,
                    depth,
                    &ty,
                    Value {
                        text: unop_text(*operator, &operand),
                        cost,
                        prec: ATOM,
                    },
                );
            }
            M::Cmp {
                dst,
                op: operator,
                a,
                b,
            } => {
                let left = self.use_slot(*a, 8);
                let right = self.use_slot(*b, 8);
                let cost = self.cost_of(*a) + self.cost_of(*b) + 1;
                self.define(
                    *dst,
                    block,
                    depth,
                    "1",
                    Value {
                        text: format!("{left} {} {right}", cmp_infix(*operator)),
                        cost,
                        prec: 7,
                    },
                );
            }
            M::Select { dst, cond, a, b } => {
                let predicate = self.use_slot(*cond, 7);
                let then = self.use_slot(*a, 7);
                let els = self.use_slot(*b, 7);
                let cost = self.cost_of(*cond) + self.cost_of(*a) + self.cost_of(*b) + 1;
                // A select carries no width of its own; both arms are already
                // verified to share one, so either arm's annotation is exact.
                let ty = self
                    .type_of(*a)
                    .or_else(|| self.type_of(*b))
                    .unwrap_or_default();
                self.define(
                    *dst,
                    block,
                    depth,
                    &ty,
                    Value {
                        text: format!("{predicate} ? {then} : {els}"),
                        cost,
                        prec: 1,
                    },
                );
            }
            M::Zext { dst, a, w } => self.convert(*dst, *a, w, "zext", block, depth),
            M::Sext { dst, a, w } => self.convert(*dst, *a, w, "sext", block, depth),
            M::Trunc { dst, a, w } => self.convert(*dst, *a, w, "trunc", block, depth),
            M::Snapshot { dst, a, w } => self.convert(*dst, *a, w, "snapshot", block, depth),
            M::Load { dst, addr, w } => {
                // Not foldable: a load is an architectural memory event whose
                // position in the stream is observable.
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let name = self.slot_name(*dst);
                self.push(depth, &name, &ty, format!("load mem[{address}]"), "");
                self.values.insert(*dst, Value::atom(name));
            }
            M::LoadContract {
                dst,
                addr,
                w,
                contract,
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let name = self.slot_name(*dst);
                let mut note = format!("{:?} {:?}", contract.volatility, contract.ordering);
                if contract.privilege != architectura_core::MemoryPrivilegePolicy::Current {
                    note.push_str(&format!(" {:?}", contract.privilege));
                }
                self.push(depth, &name, &ty, format!("load mem[{address}]"), &note);
                self.values.insert(*dst, Value::atom(name));
            }

            // ---- effects --------------------------------------------------
            M::WriteOp { op: index, src } => {
                let value = self.use_slot(*src, 0);
                self.push(depth, "", "", format!("op{index} <- {value}"), "");
            }
            M::WriteMasked {
                op: index,
                src,
                elem_bits,
                lanes,
            } => {
                let value = self.use_slot(*src, 0);
                let note = format!("{} x {}", imm(lanes, 0), imm(elem_bits, 0));
                self.push(depth, "", "", format!("op{index} <-{{k}} {value}"), &note);
            }
            M::WriteWriteMask { src, .. } => {
                let value = self.use_slot(*src, 0);
                self.push(depth, "", "", format!("write_mask <- {value}"), "");
            }
            M::WriteRegCond { reg, src, cond, .. } => {
                let value = self.use_slot(*src, 0);
                let predicate = self.use_slot(*cond, 0);
                self.push(
                    depth,
                    "",
                    "",
                    format!("{} <- {} if {}", self.naming.reg_ref(reg), value, predicate),
                    "",
                );
            }
            M::ApplyWritebackCond { op: index, cond } => {
                let predicate = self.use_slot(*cond, 0);
                self.push(
                    depth,
                    "",
                    "",
                    format!("writeback op{index} if {predicate}"),
                    "",
                );
            }
            M::WriteReg { reg, src, .. } => {
                let value = self.use_slot(*src, 0);
                let target = self.naming.reg_ref(reg);
                self.push(depth, "", "", format!("{target} <- {value}"), "");
            }
            M::WriteRegComputed {
                base,
                offset,
                count,
                src,
                ..
            } => {
                let value = self.use_slot(*src, 0);
                let target = self.naming.computed(*base, offset, *count);
                self.push(depth, "", "", format!("{target} <- {value}"), "");
            }
            M::WriteRegCondComputed {
                base,
                offset,
                count,
                src,
                cond,
                ..
            } => {
                let value = self.use_slot(*src, 0);
                let predicate = self.use_slot(*cond, 0);
                let target = self.naming.computed(*base, offset, *count);
                self.push(
                    depth,
                    "",
                    "",
                    format!("{target} <- {value} if {predicate}"),
                    "",
                );
            }
            M::WriteFlag { flag, src } => {
                let value = self.use_slot(*src, 0);
                let target = self.naming.flag(*flag);
                self.push(depth, "", "", format!("{target} <- {value}"), "");
            }
            M::Store { addr, src } => {
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*src, 0);
                self.push(depth, "", "", format!("mem[{address}] <- {value}"), "");
            }
            M::StoreContract {
                addr,
                src,
                contract,
            } => {
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*src, 0);
                let mut note = format!("{:?} {:?}", contract.volatility, contract.ordering);
                if contract.privilege != architectura_core::MemoryPrivilegePolicy::Current {
                    note.push_str(&format!(" {:?}", contract.privilege));
                }
                self.push(depth, "", "", format!("mem[{address}] <- {value}"), &note);
            }
            M::StoreCond { addr, src, cond } => {
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*src, 0);
                let predicate = self.use_slot(*cond, 0);
                self.push(
                    depth,
                    "",
                    "",
                    format!("mem[{address}] <- {value} if {predicate}"),
                    "",
                );
            }
            M::ProbeWrite { addr, cond, w } => {
                let address = self.use_slot(*addr, 0);
                let text = match cond {
                    Some(cond) => {
                        let predicate = self.use_slot(*cond, 0);
                        format!("probe_write mem[{address}] if {predicate}")
                    }
                    None => format!("probe_write mem[{address}]"),
                };
                self.push(depth, "", "", text, &imm(w, 0));
            }
            M::EmitFlags {
                kind,
                result,
                a,
                b,
                w,
            } => {
                let left = self.use_slot(*a, 0);
                let right = self.use_slot(*b, 0);
                let value = self.use_slot(*result, 0);
                let note = imm(w, 0);
                let kind = format!("{kind:?}").to_lowercase();
                self.push(
                    depth,
                    "",
                    "",
                    format!("flags <- {kind}({left}, {right}) of {value}"),
                    &note,
                );
            }
            M::ApplyWriteback { op: index } => {
                self.push(depth, "", "", format!("writeback op{index}"), "");
            }
            M::TrapIf { cond, kind } => {
                let predicate = self.use_slot(*cond, 0);
                let name = kind.name;
                self.push(depth, "", "", format!("trap {name} if {predicate}"), "");
            }
            M::Fault { kind } => {
                let name = kind.name;
                self.push(depth, "", "", format!("fault {name}"), "");
            }
            M::Commit => self.push(depth, "", "", "commit".to_string(), ""),

            // ---- blocks ---------------------------------------------------
            M::StaticIf { pred, then, els } => {
                let guard = build_pred(*pred, self.naming);
                self.push(depth, "", "", format!("static if {guard} {{"), "");
                *next_block += 1;
                let inner = *next_block;
                self.block(then, inner, next_block, depth + 1);
                if els.is_empty() {
                    self.push(depth, "", "", "}".to_string(), "");
                } else {
                    self.push(depth, "", "", "} else {".to_string(), "");
                    *next_block += 1;
                    let inner = *next_block;
                    self.block(els, inner, next_block, depth + 1);
                    self.push(depth, "", "", "}".to_string(), "");
                }
            }
            M::Unroll { count, body } => {
                let bound = imm(count, 0);
                self.push(depth, "", "", format!("static for i in 0..{bound} {{"), "");
                *next_block += 1;
                let inner = *next_block;
                self.block(body, inner, next_block, depth + 1);
                self.push(depth, "", "", "}".to_string(), "");
            }
            M::VLoop {
                count,
                count_bits,
                max,
                active,
                body,
            } => {
                let bound = self.use_slot(*count, 0);
                let live = self.use_slot(*active, 0);
                let ceiling = imm(max, 0);
                self.push(
                    depth,
                    "",
                    "",
                    format!("for i in 0..{bound}:{count_bits} while {live} {{"),
                    &format!("max {ceiling}"),
                );
                *next_block += 1;
                let inner = *next_block;
                self.block(body, inner, next_block, depth + 1);
                self.push(depth, "", "", "}".to_string(), "");
            }

            // ---- terminal -------------------------------------------------
            // A `Rep` is a driver-instantiated loop over two whole sub-programs
            // (`REP MOVS`). They are verified independently, each with its own
            // slot array, so they are rendered as nested programs rather than
            // dumped as one structural blob.
            M::Return(EffectSpecRef::Rep { cond, body, latch }) => {
                let predicate = self.use_slot(*cond, 0);
                self.push(depth, "", "", format!("end rep while {predicate} {{"), "");
                self.subprogram(body, "rep.", depth + 1);
                self.push(depth, "", "", "} latch {".to_string(), "");
                self.subprogram(latch, "latch.", depth + 1);
                self.push(depth, "", "", "}".to_string(), "");
            }
            M::Return(spec) => {
                let text = self.terminal(spec);
                self.push(depth, "", "", format!("end {text}"), "");
            }

            // ---- floating point -------------------------------------------
            M::FpBinOp {
                dst,
                op: operator,
                a,
                b,
                w,
            } => {
                let ty = imm(w, 0);
                let text = format!(
                    "f{}({}, {})",
                    lower_debug(operator),
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                self.value(
                    *dst,
                    block,
                    depth,
                    &ty,
                    text,
                    self.cost_of(*a) + self.cost_of(*b) + 1,
                );
            }
            M::FpBinOpEx {
                dst,
                status,
                op: operator,
                a,
                b,
                w,
                round,
            } => {
                let ty = imm(w, 0);
                let text = format!(
                    "f{}({}, {})",
                    lower_debug(operator),
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the exception
                    // status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::FpUnary {
                dst,
                op: operator,
                a,
                w,
            } => {
                let ty = imm(w, 0);
                let text = format!("{}({})", fp_unop(*operator), self.use_slot(*a, 0));
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::FpUnaryEx {
                dst,
                status,
                op: operator,
                a,
                w,
                round,
            } => {
                let ty = imm(w, 0);
                let text = format!("{}({})", fp_unop(*operator), self.use_slot(*a, 0));
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::FpFma { dst, a, b, c, w } => {
                let ty = imm(w, 0);
                let text = format!(
                    "fma({}, {}, {})",
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0),
                    self.use_slot(*c, 0)
                );
                let cost = self.cost_of(*a) + self.cost_of(*b) + self.cost_of(*c) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::FpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                w,
                round,
            } => {
                let ty = imm(w, 0);
                let text = format!(
                    "fma({}, {}, {})",
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0),
                    self.use_slot(*c, 0)
                );
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::FpCompare {
                dst,
                status,
                pred,
                a,
                b,
                w,
            } => {
                let text = format!(
                    "fcmp.{}({}, {})",
                    lower_debug(pred),
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                let note = imm(w, 0);
                match status {
                    Some(status) => self.multi(depth, &[*dst, *status], "1", text, &note),
                    None => self.noted(*dst, block, depth, "1", text, &note),
                }
            }
            M::FpConvert {
                dst,
                status,
                a,
                from,
                to,
            } => {
                let ty = imm(to, 0);
                let text = format!("fcvt({}) from f{}", self.use_slot(*a, 0), imm(from, 0));
                match status {
                    // An exact conversion still reports the exceptions it
                    // raised; the second output is that status.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, ""),
                    None => self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1),
                }
            }
            M::FpConvertEx {
                dst,
                status,
                a,
                from,
                to,
                round,
            } => {
                let ty = imm(to, 0);
                let text = format!("fcvt({}) from f{}", self.use_slot(*a, 0), imm(from, 0));
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::FpToInt { dst, a, to, signed } => {
                let ty = imm(to, 0);
                let text = format!("fptoint.{}({})", sign_suffix(*signed), self.use_slot(*a, 0));
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::FpToIntEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => {
                let ty = imm(to, 0);
                let text = format!("fptoint.{}({})", sign_suffix(*signed), self.use_slot(*a, 0));
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::IntToFp { dst, a, to, signed } => {
                let ty = imm(to, 0);
                let text = format!("inttofp.{}({})", sign_suffix(*signed), self.use_slot(*a, 0));
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::IntToFpEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => {
                let ty = imm(to, 0);
                let text = format!("inttofp.{}({})", sign_suffix(*signed), self.use_slot(*a, 0));
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }

            // ---- vector lanes ---------------------------------------------
            M::VExtract {
                dst,
                vec,
                lane,
                elem_bits,
            } => {
                let ty = imm(elem_bits, 0);
                let text = format!("{}[{}]", self.use_slot(*vec, ATOM), imm(lane, 0));
                self.value(*dst, block, depth, &ty, text, self.cost_of(*vec) + 1);
            }
            M::VInsert {
                dst,
                vec,
                elem,
                lane,
            } => {
                let text = format!(
                    "{} with [{}] = {}",
                    self.use_slot(*vec, ATOM),
                    imm(lane, 0),
                    self.use_slot(*elem, 0)
                );
                let ty = self.type_of(*vec).unwrap_or_default();
                let cost = self.cost_of(*vec) + self.cost_of(*elem) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::VBroadcast {
                dst,
                scalar,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!("broadcast({})", self.use_slot(*scalar, 0));
                self.value(*dst, block, depth, &ty, text, self.cost_of(*scalar) + 1);
            }
            M::VShuffle { dst, a, b, mask } => {
                let text = format!(
                    "shuffle({}, {}, {} lane(s))",
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0),
                    mask.len()
                );
                let ty = self.type_of(*a).unwrap_or_default();
                let cost = self.cost_of(*a) + self.cost_of(*b) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::Lut {
                dst,
                idx,
                table,
                elem_bits,
            } => {
                let ty = imm(elem_bits, 0);
                let text = format!("lut[{}]", self.use_slot(*idx, 0));
                let note = format!("{}-entry table", table.len());
                self.noted(*dst, block, depth, &ty, text, &note);
            }
            M::VecBinOp {
                dst,
                op: operator,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.{}({}, {})",
                    binop_call(*operator),
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                let cost = self.cost_of(*a) + self.cost_of(*b) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::VecUnOp {
                dst,
                op: operator,
                a,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!("v.{}", unop_text(*operator, &self.use_slot(*a, ATOM)));
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::VecCompare {
                dst,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.cmp {} {} {}",
                    self.use_slot(*a, 8),
                    cmp_infix(*pred),
                    self.use_slot(*b, 8)
                );
                let cost = self.cost_of(*a) + self.cost_of(*b) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::VecReduce {
                dst,
                kind,
                a,
                elem_bits,
                lanes,
            } => {
                let text = format!("v.reduce.{}({})", lower_debug(kind), self.use_slot(*a, 0));
                let note = vector_ty(lanes, elem_bits);
                self.noted(*dst, block, depth, &imm(elem_bits, 0), text, &note);
            }
            M::VecShiftVar {
                dst,
                a,
                count,
                signed,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.shift.{}({}, {})",
                    sign_suffix(*signed),
                    self.use_slot(*a, 0),
                    self.use_slot(*count, 0)
                );
                let cost = self.cost_of(*a) + self.cost_of(*count) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::VecResize {
                dst,
                a,
                from,
                to,
                lanes,
                signed,
            } => {
                let ty = vector_ty(lanes, to);
                let text = format!(
                    "v.resize.{}({}) from {}",
                    sign_suffix(*signed),
                    self.use_slot(*a, 0),
                    imm(from, 0)
                );
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::VecFpBinOp {
                dst,
                op: operator,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.f{}({}, {})",
                    lower_debug(operator),
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                let cost = self.cost_of(*a) + self.cost_of(*b) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::VecFpBinOpEx {
                dst,
                status,
                op: operator,
                a,
                b,
                elem_bits,
                lanes,
                round,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.f{}({}, {})",
                    lower_debug(operator),
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the packed value and the one
                    // exception status the whole vector raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::VecFpUnary {
                dst,
                op: operator,
                a,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!("v.{}", fp_unop_call(*operator, &self.use_slot(*a, 0)));
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::VecFpUnaryEx {
                dst,
                status,
                op: operator,
                a,
                elem_bits,
                lanes,
                round,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!("v.{}", fp_unop_call(*operator, &self.use_slot(*a, 0)));
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::VecFpCompare {
                dst,
                status,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.fcmp.{}({}, {})",
                    lower_debug(pred),
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                let cost = self.cost_of(*a) + self.cost_of(*b) + 1;
                match status {
                    // Two outputs, one execution: the packed mask and the one
                    // exception status the whole vector raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, ""),
                    None => self.value(*dst, block, depth, &ty, text, cost),
                }
            }
            M::VecFpFma {
                dst,
                a,
                b,
                c,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.fma({}, {}, {})",
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0),
                    self.use_slot(*c, 0)
                );
                let cost = self.cost_of(*a) + self.cost_of(*b) + self.cost_of(*c) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::VecFpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                elem_bits,
                lanes,
                round,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.fma({}, {}, {})",
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0),
                    self.use_slot(*c, 0)
                );
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::VecIntToFp {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.inttofp.{}({})",
                    sign_suffix(*signed),
                    self.use_slot(*a, 0)
                );
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::VecIntToFpEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round,
            } => {
                let ty = vector_ty(lanes, to);
                let text = format!(
                    "v.inttofp.{}({}) from {}",
                    sign_suffix(*signed),
                    self.use_slot(*a, 0),
                    imm(from, 0)
                );
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::VecFpToInt {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.fptoint.{}({})",
                    sign_suffix(*signed),
                    self.use_slot(*a, 0)
                );
                self.value(*dst, block, depth, &ty, text, self.cost_of(*a) + 1);
            }
            M::VecFpToIntEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round,
            } => {
                let ty = vector_ty(lanes, to);
                let text = format!(
                    "v.fptoint.{}({}) from f{}",
                    sign_suffix(*signed),
                    self.use_slot(*a, 0),
                    imm(from, 0)
                );
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::VecFpConvertEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                round,
            } => {
                let ty = vector_ty(lanes, to);
                let text = format!("v.fcvt({}) from f{}", self.use_slot(*a, 0), imm(from, 0));
                let note = round_note(self.naming, *round);
                match status {
                    // Two outputs, one execution: the value and the
                    // exception status it raised.
                    Some(status) => self.multi(depth, &[*dst, *status], &ty, text, &note),
                    None => self.noted(*dst, block, depth, &ty, text, &note),
                }
            }
            M::FunnelShift {
                dst,
                hi,
                lo,
                count,
                left,
                w,
            } => {
                let ty = imm(w, 0);
                let text = format!(
                    "funnel.{}({}, {}, {})",
                    if *left { "left" } else { "right" },
                    self.use_slot(*hi, 0),
                    self.use_slot(*lo, 0),
                    self.use_slot(*count, 0)
                );
                let cost = self.cost_of(*hi) + self.cost_of(*lo) + self.cost_of(*count) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }
            M::VecFunnelShift {
                dst,
                hi,
                lo,
                count,
                left,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.funnel.{}({}, {}, {})",
                    if *left { "left" } else { "right" },
                    self.use_slot(*hi, 0),
                    self.use_slot(*lo, 0),
                    self.use_slot(*count, 0)
                );
                let cost = self.cost_of(*hi) + self.cost_of(*lo) + self.cost_of(*count) + 1;
                self.value(*dst, block, depth, &ty, text, cost);
            }

            // ---- entry-parameterized (the operator comes from the SemEntry) --
            M::BinOpEntry { dst, a, b, w } => {
                let ty = imm(w, 0);
                let text = format!(
                    "entry.op({}, {})",
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                self.value(*dst, block, depth, &ty, text, 1);
            }
            M::UnOpEntry { dst, a, w } => {
                let ty = imm(w, 0);
                let text = format!("entry.op({})", self.use_slot(*a, 0));
                self.value(*dst, block, depth, &ty, text, 1);
            }
            M::ExtendEntry { dst, a, w } => {
                let ty = imm(w, 0);
                let text = format!("entry.extend({})", self.use_slot(*a, 0));
                self.value(*dst, block, depth, &ty, text, 1);
            }
            M::VecBinOpEntry {
                dst,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!(
                    "v.entry.op({}, {})",
                    self.use_slot(*a, 0),
                    self.use_slot(*b, 0)
                );
                self.value(*dst, block, depth, &ty, text, 1);
            }
            M::VecUnOpEntry {
                dst,
                a,
                elem_bits,
                lanes,
            } => {
                let ty = vector_ty(lanes, elem_bits);
                let text = format!("v.entry.op({})", self.use_slot(*a, 0));
                self.value(*dst, block, depth, &ty, text, 1);
            }
            M::EmitFlagsEntry { result, a, b, w } => {
                let left = self.use_slot(*a, 0);
                let right = self.use_slot(*b, 0);
                let value = self.use_slot(*result, 0);
                let note = imm(w, 0);
                self.push(
                    depth,
                    "",
                    "",
                    format!("flags <- entry.kind({left}, {right}) of {value}"),
                    &note,
                );
            }

            // ---- memory beyond a plain load/store ---------------------------
            M::LoadContractCond {
                dst,
                addr,
                cond,
                w,
                contract,
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let predicate = self.use_slot(*cond, 0);
                let name = self.slot_name(*dst);
                self.push(
                    depth,
                    &name,
                    &ty,
                    format!("load mem[{address}] if {predicate}"),
                    &memory_contract_note(contract),
                );
                self.values.insert(*dst, Value::atom(name));
                self.types.insert(*dst, ty);
            }
            M::StoreContractCond {
                addr,
                src,
                cond,
                contract,
            } => {
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*src, 0);
                let predicate = self.use_slot(*cond, 0);
                self.push(
                    depth,
                    "",
                    "",
                    format!("mem[{address}] <- {value} if {predicate}"),
                    &memory_contract_note(contract),
                );
            }
            M::LoadTry {
                dst,
                fault,
                addr,
                cond,
                w,
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let predicate = self.use_slot(*cond, 0);
                let name = self.slot_name(*dst);
                let failed = self.slot_name(*fault);
                self.push(
                    depth,
                    &name,
                    &ty,
                    format!("load mem[{address}] if {predicate}; fault -> {failed}"),
                    "access faults continue execution",
                );
                self.values.insert(*dst, Value::atom(name));
                self.types.insert(*dst, ty);
                self.values.insert(*fault, Value::atom(failed));
                self.types.insert(*fault, "1".into());
            }
            M::LoadCond { dst, addr, cond, w } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let predicate = self.use_slot(*cond, 0);
                let name = self.slot_name(*dst);
                self.push(
                    depth,
                    &name,
                    &ty,
                    format!("load mem[{address}] if {predicate}"),
                    "",
                );
                self.values.insert(*dst, Value::atom(name));
                self.types.insert(*dst, ty);
            }
            M::OperandGuestBase {
                dst,
                op: index,
                bytes,
                access,
                w,
            } => {
                // Not foldable: the extent check may fault.
                let ty = imm(w, 0);
                let name = self.slot_name(*dst);
                let note = format!(
                    "{} {} byte(s), checked once",
                    lower_debug(access),
                    imm(bytes, 0)
                );
                self.push(depth, &name, &ty, format!("linear &op{index}"), &note);
                self.values.insert(*dst, Value::atom(name));
                self.types.insert(*dst, ty);
            }
            M::SegmentAddress {
                dst,
                segment,
                offset,
                data,
                access,
                stack,
                guard,
                code,
                w,
            } => {
                // Not foldable: the limit and attribute check may fault.
                let ty = imm(w, 0);
                let offset = self.use_slot(*offset, 0);
                let name = self.slot_name(*dst);
                let mut body = format!("linear {}:[{offset}]", lower_debug(segment));
                if let Some(guard) = guard {
                    body.push_str(&format!(" if {}", self.use_slot(*guard, 0)));
                }
                let mut note = format!("{} {}", lower_debug(access), imm(data, 0));
                if *stack {
                    note.push_str(", stack");
                }
                if let Some(code) = code {
                    note.push_str(&format!(", error code {}", self.use_slot(*code, 0)));
                }
                self.push(depth, &name, &ty, body, &note);
                self.values.insert(*dst, Value::atom(name));
                self.types.insert(*dst, ty);
            }
            M::LoadLinear { dst, addr, cond, w } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let name = self.slot_name(*dst);
                let body = match cond {
                    Some(cond) => {
                        let predicate = self.use_slot(*cond, 0);
                        format!("load linear[{address}] if {predicate}")
                    }
                    None => format!("load linear[{address}]"),
                };
                self.push(depth, &name, &ty, body, "untranslated");
                self.values.insert(*dst, Value::atom(name));
                self.types.insert(*dst, ty);
            }
            M::StoreLinear { addr, src, cond } => {
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*src, 0);
                let body = match cond {
                    Some(cond) => {
                        let predicate = self.use_slot(*cond, 0);
                        format!("linear[{address}] <- {value} if {predicate}")
                    }
                    None => format!("linear[{address}] <- {value}"),
                };
                self.push(depth, "", "", body, "untranslated");
            }
            M::TrapIfCode { cond, kind, code } => {
                let predicate = self.use_slot(*cond, 0);
                let code = self.use_slot(*code, 0);
                let name = kind.name;
                self.push(
                    depth,
                    "",
                    "",
                    format!("trap {name} if {predicate}"),
                    &format!("error code {code}"),
                );
            }
            M::Require { cond, reason } => {
                let predicate = self.use_slot(*cond, 0);
                self.push(
                    depth,
                    "",
                    "",
                    format!("require {predicate}"),
                    &format!("else unsupported: {reason}"),
                );
            }
            M::AtomicRmw {
                dst,
                op: operator,
                addr,
                val,
                w,
                event,
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*val, 0);
                let text = format!("atomic.{}(mem[{address}], {value})", lower_debug(operator));
                let note = atomic_note(event);
                self.effect_value(*dst, depth, &ty, text, &note);
            }
            M::LoadExcl {
                dst,
                addr,
                w,
                event,
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let note = atomic_note(event);
                self.effect_value(*dst, depth, &ty, format!("load.excl mem[{address}]"), &note);
            }
            M::StoreExcl {
                dst,
                addr,
                src,
                w,
                event,
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*src, 0);
                let note = atomic_note(event);
                self.effect_value(
                    *dst,
                    depth,
                    &ty,
                    format!("store.excl mem[{address}] <- {value}"),
                    &note,
                );
            }
            M::StoreExclCond {
                dst,
                addr,
                src,
                cond,
                w,
                event,
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let value = self.use_slot(*src, 0);
                let predicate = self.use_slot(*cond, 0);
                self.effect_value(
                    *dst,
                    depth,
                    &ty,
                    format!("store.excl mem[{address}] <- {value} when {predicate}"),
                    &atomic_note(event),
                );
            }
            M::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                w,
                event,
                writeback_on_failure,
                ..
            } => {
                let ty = imm(w, 0);
                let address = self.use_slot(*addr, 0);
                let want = self.use_slot(*expected, 0);
                let new = self.use_slot(*desired, 0);
                let mut note = atomic_note(event);
                if *writeback_on_failure {
                    note.push_str(", writes back on failure");
                }
                self.multi(
                    depth,
                    &[*old, *ok],
                    &ty,
                    format!("cmpxchg(mem[{address}], {want}, {new})"),
                    &note,
                );
            }
            M::StructuredLoad {
                list,
                mem,
                interleave,
                replicate,
            } => {
                let mut note = String::new();
                if *interleave {
                    note.push_str("interleaved ");
                }
                if *replicate {
                    note.push_str("replicating");
                }
                self.push(
                    depth,
                    "",
                    "",
                    format!("op{list} <- structured.load mem[op{mem}]"),
                    note.trim(),
                );
            }
            M::StructuredStore {
                list,
                mem,
                interleave,
            } => {
                self.push(
                    depth,
                    "",
                    "",
                    format!("mem[op{mem}] <- structured.store op{list}"),
                    if *interleave { "interleaved" } else { "" },
                );
            }
            M::VectorTableLookup {
                dst,
                table,
                indices,
                preserve_out_of_range,
            } => {
                self.push(
                    depth,
                    "",
                    "",
                    format!("op{dst} <- tbl(op{table}, op{indices})"),
                    if *preserve_out_of_range {
                        "out-of-range lanes preserved"
                    } else {
                        "out-of-range lanes zeroed"
                    },
                );
            }
            M::Fence { request } => {
                let note = fence_note(request);
                self.push(depth, "", "", "fence".to_string(), &note);
            }
            M::ClearReservation { reservation } => {
                self.push(
                    depth,
                    "",
                    "",
                    "clear reservation".to_string(),
                    &format!("local monitor {}", reservation.0),
                );
            }
            M::Transaction { model } => {
                self.push(depth, "", "", format!("transaction {model:?}"), "");
            }
            M::Progress { model } => {
                self.push(depth, "", "", format!("progress {model:?}"), "");
            }

            // ---- opaque execution -------------------------------------------
            M::OpaqueIntrinsic {
                dsts,
                args,
                w,
                descriptor,
            } => {
                let ty = imm(w, 0);
                let arguments = args
                    .iter()
                    .map(|slot| self.use_slot(*slot, 0))
                    .collect::<Vec<_>>()
                    .join(", ");
                let (name, revision, volatile) = opaque_identity(descriptor);
                let text = format!("opaque {name}@{revision}({arguments})");
                self.multi(
                    depth,
                    dsts,
                    &ty,
                    text,
                    if volatile { "volatile" } else { "" },
                );
            }
            M::Intrinsic {
                dsts,
                name,
                args,
                w,
                volatile,
                ..
            } => {
                let ty = imm(w, 0);
                let arguments = args
                    .iter()
                    .map(|slot| self.use_slot(*slot, 0))
                    .collect::<Vec<_>>()
                    .join(", ");
                self.multi(
                    depth,
                    dsts,
                    &ty,
                    format!("intrinsic {name:?}({arguments})"),
                    if *volatile { "volatile" } else { "" },
                );
            }

            // ---- anything this module has no symbolic form for -------------
            other => {
                self.push(depth, "", "", format!("{other:?}"), "unrendered");
            }
        }
    }

    /// A computed value that may fold into its consumer.
    fn value(
        &mut self,
        dst: Slot,
        block: usize,
        depth: usize,
        ty: &str,
        text: String,
        cost: usize,
    ) {
        self.define(
            dst,
            block,
            depth,
            ty,
            Value {
                text,
                cost,
                prec: ATOM,
            },
        );
    }

    /// A value carrying a note — a rounding source, a lane shape, a table size.
    /// Always takes a line: folding it into a consumer would drop the note, and
    /// the note is usually the part that distinguishes two otherwise equal ops.
    fn noted(
        &mut self,
        dst: Slot,
        _block: usize,
        depth: usize,
        ty: &str,
        text: String,
        note: &str,
    ) {
        let name = self.slot_name(dst);
        self.push(depth, &name, ty, text, note);
        self.values.insert(dst, Value::atom(name));
        self.types.insert(dst, ty.to_string());
    }

    /// A value produced by an architectural event (a load, an atomic). Never
    /// folded: the event's position in the stream is observable.
    fn effect_value(&mut self, dst: Slot, depth: usize, ty: &str, text: String, note: &str) {
        let name = self.slot_name(dst);
        self.push(depth, &name, ty, text, note);
        self.values.insert(dst, Value::atom(name));
        self.types.insert(dst, ty.to_string());
    }

    /// One execution with several outputs — an opaque intrinsic, a
    /// compare-exchange. Rendered as one line naming every destination, because
    /// that is what it is: not one line per result.
    fn multi(&mut self, depth: usize, dsts: &[Slot], ty: &str, text: String, note: &str) {
        let names: Vec<String> = dsts.iter().map(|slot| self.slot_name(*slot)).collect();
        self.push(depth, &names.join(", "), ty, text, note);
        for (slot, name) in dsts.iter().zip(names) {
            self.values.insert(*slot, Value::atom(name));
            self.types.insert(*slot, ty.to_string());
        }
    }

    /// Render an embedded sub-program inline, at `depth`.
    ///
    /// It gets its own analysis and its own value environment: its slots are a
    /// separate array from the enclosing program's, and the enclosing program's
    /// authored names do not describe them, so they print as bare `%sN`.
    fn subprogram(&mut self, program: &SemProgramRef<'_>, scope: &str, depth: usize) {
        let mut analysis = Analysis::default();
        let mut blocks = 0usize;
        analysis.scan(program.ops, 0, &mut blocks);
        let names = BTreeMap::new();
        let mut inner = Printer {
            naming: self.naming,
            slot_names: &names,
            scope,
            analysis,
            values: HashMap::new(),
            types: HashMap::new(),
            lines: Vec::new(),
        };
        let mut blocks = 0usize;
        inner.block(program.ops, 0, &mut blocks, depth);
        self.lines.append(&mut inner.lines);
    }

    fn terminal(&self, spec: &EffectSpecRef<'_>) -> String {
        match spec {
            EffectSpecRef::FallThrough => "fall-through".to_string(),
            EffectSpecRef::Trap { kind, .. } => format!("trap {}", kind.name),
            EffectSpecRef::ConditionalTrap { cond, kind, .. } => {
                format!("trap {} if {}", kind.name, self.use_slot(*cond, 0))
            }
            EffectSpecRef::Jump(target) => format!("jump {}", self.target(target)),
            EffectSpecRef::Branch { cond, taken, .. } => {
                format!(
                    "branch {} -> {}",
                    self.use_slot(*cond, 0),
                    self.target(taken)
                )
            }
            EffectSpecRef::Call { target, link, .. } => format!(
                "call {} link {}",
                self.target(target),
                self.use_slot(*link, 0)
            ),
            EffectSpecRef::CallNextInstruction { target, .. } => {
                format!("call {} link next-instruction", self.target(target))
            }
            EffectSpecRef::Ret(Some(slot)) => format!("ret {}", self.use_slot(*slot, 0)),
            EffectSpecRef::Ret(None) => "ret".to_string(),
            EffectSpecRef::RetMode(slot, mode) => {
                format!("ret {} ({mode:?})", self.use_slot(*slot, 0))
            }
            EffectSpecRef::Stop(reason) => format!("stop {reason:?}"),
            EffectSpecRef::LoopLatch { cond } => {
                format!("loop-latch {}", self.use_slot(*cond, 0))
            }
            EffectSpecRef::Switch {
                value,
                cases,
                default,
            } => format!(
                "switch {} over {} case(s), default {}",
                self.use_slot(*value, 0),
                cases.len(),
                imm(default, 0)
            ),
            other => format!("{other:?}"),
        }
    }

    fn target(&self, target: &TargetSpecRef<'_>) -> String {
        match target {
            TargetSpecRef::Direct(address) => imm(address, 0),
            TargetSpecRef::Indirect(slot) => self.use_slot(*slot, 0),
            TargetSpecRef::DirectMode(address, mode) => format!("{} ({mode:?})", imm(address, 0)),
            TargetSpecRef::IndirectMode(slot, mode) => {
                format!("{} ({mode:?})", self.use_slot(*slot, 0))
            }
            other => format!("{other:?}"),
        }
    }

    fn binary(&self, a: Slot, b: Slot, operator: BinOp) -> Value {
        let cost = self.cost_of(a) + self.cost_of(b) + 1;
        match binop_infix(operator) {
            Some(symbol) => {
                let prec = binop_prec(operator);
                Value {
                    text: format!(
                        "{} {symbol} {}",
                        self.use_slot(a, prec),
                        self.use_slot(b, prec + 1)
                    ),
                    cost,
                    prec,
                }
            }
            None => Value {
                text: format!(
                    "{}({}, {})",
                    binop_call(operator),
                    self.use_slot(a, 0),
                    self.use_slot(b, 0)
                ),
                cost,
                prec: ATOM,
            },
        }
    }

    fn convert(
        &mut self,
        dst: Slot,
        a: Slot,
        w: &ImmExprRef<'_>,
        name: &str,
        block: usize,
        depth: usize,
    ) {
        let ty = imm(w, 0);
        let operand = self.use_slot(a, 0);
        let cost = self.cost_of(a) + 1;
        self.define(
            dst,
            block,
            depth,
            &ty,
            Value {
                text: format!("{name}({operand})"),
                cost,
                prec: ATOM,
            },
        );
    }
}

fn memory_contract_note(contract: &architectura_core::vm::MemoryContractSpec) -> String {
    let group = |group: Option<architectura_core::AtomicGroupMembership>| {
        group
            .map(|g| {
                format!(
                    " group {} member {}/{}",
                    g.group.0, g.member_index, g.member_count
                )
            })
            .unwrap_or_default()
    };
    let atomicity = match contract.atomicity {
        architectura_core::Atomicity::NonAtomic => "non-atomic".to_string(),
        architectura_core::Atomicity::Atomic(access) => format!(
            "atomic {:?} {:?}/{:?} {:?}{}",
            access.unit,
            access.scope,
            access.domain,
            access.interleaving,
            group(access.group)
        ),
        architectura_core::Atomicity::GuestDefined {
            policy,
            group: members,
        } => format!(
            "guest atomicity {:?}:{}{}",
            policy.architecture,
            policy.selector,
            group(members)
        ),
        _ => "unknown atomicity".to_string(),
    };
    format!(
        "{:?} {:?} {:?} {:?}; {atomicity}",
        contract.space, contract.volatility, contract.ordering, contract.privilege
    )
}

/// A `static if` guard as the decoded-instruction question it asks. These
/// choose which body is *emitted*, so they read as questions about the
/// encoding, not as runtime conditions.
fn build_pred(pred: BuildPred, naming: &Naming) -> String {
    match pred {
        BuildPred::DstWidthEq(bits) => format!("W == {bits}"),
        BuildPred::ElemBitsEq(bits) => format!("element width == {bits}"),
        BuildPred::DstWidthNe(bits) => format!("W != {bits}"),
        BuildPred::DstWidthGe(bits) => format!("W >= {bits}"),
        BuildPred::DstWidthLe(bits) => format!("W <= {bits}"),
        BuildPred::OperandIsMemory(op) => format!("op{op} is memory"),
        BuildPred::OperandIsImmediate(op) => format!("op{op} is immediate"),
        BuildPred::OperandIsSystemRegister(op) => format!("op{op} is a system register"),
        BuildPred::OperandIsRegister(op) => format!("op{op} is a register"),
        BuildPred::OperandHasWriteback(op) => format!("op{op} has base writeback"),
        BuildPred::OperandsSameRegister { left, right } => {
            format!("register(op{left}) == register(op{right})")
        }
        BuildPred::OperandImmZero(op) => format!("imm(op{op}) == 0"),
        BuildPred::OperandRegisterShiftIs { op, kind } => {
            format!("op{op} is {}-shifted", lower_debug(&kind))
        }
        BuildPred::OperandRegisterExtendIs { op, kind } => {
            format!("op{op} is {}-extended", lower_debug(&kind))
        }
        BuildPred::OperandRegisterIs { op, id } => {
            format!("register(op{op}) == {}", naming.register(id))
        }
        BuildPred::MemoryBaseIs { op, id } => {
            format!("base(op{op}) == {}", naming.register(id))
        }
        BuildPred::OperandRegisterInRange { op, first, count } => {
            format!("register(op{op}) in {}..+{count}", naming.register(first))
        }
        BuildPred::WritebackOverlapsRegister { register, memory } => {
            format!("register(op{register}) overlaps writeback(op{memory})")
        }
        BuildPred::OperandImmBit { op, bit } => format!("imm(op{op})[{bit}]"),
        BuildPred::OperandWidthGe { op, n } => format!("width(op{op}) >= {n}"),
        BuildPred::OperandCountGe(n) => format!("operand count >= {n}"),
        BuildPred::OperandHasLane(op) => format!("op{op} is lane-indexed"),
        BuildPred::HasPredicate => "insn has a predicate".to_string(),
        BuildPred::HasRepPrefix => "insn has REP".to_string(),
        BuildPred::HasRepNePrefix => "insn has REPNE".to_string(),
        BuildPred::IsVector => "insn is vector".to_string(),
        BuildPred::LaneEven => "lane is even".to_string(),
        BuildPred::HasBroadcast => "insn has a broadcast".to_string(),
        BuildPred::HasEmbeddedRounding => "insn has embedded rounding".to_string(),
        BuildPred::MaskZeroing => "write mask is zeroing".to_string(),
        BuildPred::HasWriteMask => "insn has a write mask".to_string(),
        BuildPred::LongMode => "long mode".to_string(),
        BuildPred::LegacyMode16 => "16-bit mode".to_string(),
        BuildPred::PredicateIs(cond) => {
            format!("predicate is {}", crate::parser::condition_name(cond))
        }
        BuildPred::EntryCarryIn => "entry.carry_in".to_string(),
        BuildPred::EntryIsExtend => "entry.is_extend".to_string(),
        BuildPred::EntryHasNarrow => "entry.has_narrow".to_string(),
        // `BuildPred` is `#[non_exhaustive]`, so a guard added upstream reaches
        // a reader structurally rather than not at all.
        other => format!("{other:?}"),
    }
}

/// Where a rounded operation gets its mode. Never dropped from a rendering: a
/// static mode and a control-register mode are different instructions, and
/// naming the register is the only way a reader can tell which one this is.
fn round_note(naming: &Naming, round: RoundSrc) -> String {
    match round {
        RoundSrc::Static(mode) => format!("round {}", lower_debug(&mode)),
        RoundSrc::ControlReg(id) => format!("round per {}", naming.register(id)),
        RoundSrc::Operand(op) => format!("round per op{op}"),
        RoundSrc::Embedded => "round per embedded decorator".to_string(),
        RoundSrc::EmbeddedWithControlReg(id) => {
            format!(
                "round per embedded decorator ({} mode)",
                naming.register(id)
            )
        }
    }
}

/// `Debug` spelling, lowercased — the op vocabularies are single words
/// (`Add`, `Oeq`, `SMax`), so this is their conventional short name.
fn lower_debug<T: core::fmt::Debug>(value: &T) -> String {
    format!("{value:?}").to_lowercase()
}

fn sign_suffix(signed: bool) -> &'static str {
    if signed {
        "s"
    } else {
        "u"
    }
}

fn vector_ty(lanes: &ImmExprRef<'_>, elem_bits: &ImmExprRef<'_>) -> String {
    format!("{} x {}", imm(lanes, 0), imm(elem_bits, 0))
}

fn fp_unop(op: FpUnOp) -> String {
    match op {
        FpUnOp::Sqrt => "fsqrt".to_string(),
        FpUnOp::Neg => "fneg".to_string(),
        FpUnOp::Abs => "fabs".to_string(),
        FpUnOp::Round(mode) => format!("fround.{}", lower_debug(&mode)),
        other => lower_debug(&other),
    }
}

fn fp_unop_call(op: FpUnOp, operand: &str) -> String {
    format!("{}({operand})", fp_unop(op))
}

/// A fence's kind, ordering, and scope — the whole point of a fence micro-op is
/// which barrier it is. Fields the request leaves unknown are dropped rather
/// than printed as `unknown`, so what is left is what the program actually says.
fn fence_note(request: &FenceSpec) -> String {
    let (source, request) = match request {
        FenceSpec::Explicit(request) => ("", request),
        FenceSpec::Instruction { fallback } => ("per insn, else ", fallback),
    };
    let parts = [
        lower_debug(&request.kind),
        lower_debug(&request.ordering),
        format!("{} scope", lower_debug(&request.scope)),
        format!("{} domain", lower_debug(&request.domain)),
        format!("{} access", lower_debug(&request.access)),
        format!("{} completion", lower_debug(&request.completion)),
    ];
    let stated: Vec<&str> = parts
        .iter()
        .map(String::as_str)
        .filter(|part| !part.starts_with("unknown"))
        .collect();
    if stated.is_empty() {
        format!("{source}unspecified")
    } else {
        format!("{source}{}", stated.join(", "))
    }
}

/// The memory operand and ordering an atomic event is bound to.
fn atomic_note(event: &AtomicEventSpec) -> String {
    let ordering = match event.ordering {
        MemoryOrderingSource::Explicit(ordering) => lower_debug(&ordering),
        MemoryOrderingSource::Instruction => "insn-ordering".to_string(),
    };
    format!("op{}, {ordering}", event.memory_operand)
}

/// Name, revision, and volatility of an opaque descriptor, whichever
/// representation the program carries it in.
fn opaque_identity(descriptor: &OpaqueIntrinsicTemplateRef<'_>) -> (String, u32, bool) {
    match descriptor {
        OpaqueIntrinsicTemplateRef::Borrowed(spec) => (
            spec.identity.name.to_string(),
            spec.identity.revision,
            spec.volatile,
        ),
        OpaqueIntrinsicTemplateRef::Owned(spec) => (
            spec.identity.name.clone(),
            spec.identity.revision,
            spec.volatile,
        ),
    }
}

/// Slot shape for variants outside [`crate::cleanup`]'s whitelist, as
/// `(reads, writes)`.
///
/// That module's whitelist exists to decide what may be *deleted*, so it stays
/// deliberately small; this one only decides what may be *folded into one
/// printed line*, so it can cover more without touching compilation. Every entry
/// is read straight off the variant's fields — an op that is not listed still
/// falls back to "reads everything", which costs folding, never correctness.
fn extra_shape(op: &MicroOpRef<'_>) -> Option<(Vec<Slot>, Vec<Slot>)> {
    use MicroOpRef as M;
    Some(match op {
        M::FpBinOpEx {
            dst, status, a, b, ..
        } => {
            let mut writes = vec![*dst];
            writes.extend(status.iter().copied());
            (vec![*a, *b], writes)
        }
        M::FpUnaryEx { dst, a, .. }
        | M::FpConvertEx { dst, a, .. }
        | M::FpToIntEx { dst, a, .. }
        | M::IntToFpEx { dst, a, .. }
        | M::VecFpUnaryEx { dst, a, .. }
        | M::VecIntToFpEx { dst, a, .. }
        | M::VecFpToIntEx { dst, a, .. }
        | M::VecFpConvertEx { dst, a, .. }
        | M::VecResize { dst, a, .. }
        | M::UnOpEntry { dst, a, .. }
        | M::ExtendEntry { dst, a, .. }
        | M::VecUnOpEntry { dst, a, .. } => (vec![*a], vec![*dst]),
        M::VecFpBinOpEx { dst, a, b, .. }
        | M::BinOpEntry { dst, a, b, .. }
        | M::VecBinOpEntry { dst, a, b, .. } => (vec![*a, *b], vec![*dst]),
        M::FpFmaEx { dst, a, b, c, .. } | M::VecFpFmaEx { dst, a, b, c, .. } => {
            (vec![*a, *b, *c], vec![*dst])
        }
        M::FunnelShift {
            dst, hi, lo, count, ..
        }
        | M::VecFunnelShift {
            dst, hi, lo, count, ..
        } => (vec![*hi, *lo, *count], vec![*dst]),
        M::AtomicRmw { dst, addr, val, .. } => (vec![*addr, *val], vec![*dst]),
        M::LoadExcl { dst, addr, .. } => (vec![*addr], vec![*dst]),
        M::StoreExcl { dst, addr, src, .. } => (vec![*addr, *src], vec![*dst]),
        M::StoreExclCond {
            dst,
            addr,
            src,
            cond,
            ..
        } => (vec![*addr, *src, *cond], vec![*dst]),
        M::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            ..
        } => (vec![*addr, *expected, *desired], vec![*old, *ok]),
        M::OpaqueIntrinsic { dsts, args, .. } | M::Intrinsic { dsts, args, .. } => {
            (args.to_vec(), dsts.to_vec())
        }
        // Structured vector memory and the table lookup name decoded operands,
        // not slots, so they read and write nothing in the slot array.
        M::StructuredLoad { .. } | M::StructuredStore { .. } | M::VectorTableLookup { .. } => {
            (vec![], vec![])
        }
        // A block op defines nothing itself; its body's slot use is counted by
        // the recursive walk. Saying so is what lets a program containing a
        // `static if` or a loop fold at all — without it the block op reads as
        // "may define anything", which disables folding everywhere.
        M::StaticIf { .. } | M::Unroll { .. } => (vec![], vec![]),
        M::VLoop { count, active, .. } => (vec![*count, *active], vec![]),
        M::OperandGuestBase { dst, .. } => (vec![], vec![*dst]),
        M::SegmentAddress {
            dst,
            offset,
            guard,
            code,
            ..
        } => {
            let mut reads = vec![*offset];
            reads.extend(*guard);
            reads.extend(*code);
            (reads, vec![*dst])
        }
        M::LoadLinear {
            dst, addr, cond, ..
        } => {
            let mut reads = vec![*addr];
            reads.extend(*cond);
            (reads, vec![*dst])
        }
        M::StoreLinear { addr, src, cond } => {
            let mut reads = vec![*addr, *src];
            reads.extend(*cond);
            (reads, vec![])
        }
        M::TrapIfCode { cond, code, .. } => (vec![*cond, *code], vec![]),
        M::Require { cond, .. } => (vec![*cond], vec![]),
        _ => return None,
    })
}

/// The slots an op defines, extending [`crate::cleanup::writes`] the same way
/// [`extra_shape`] extends its read model. `None` means "may define anything".
fn writes_of(op: &MicroOpRef<'_>) -> Option<Vec<Slot>> {
    if let Some(dst) = crate::cleanup::writes(op) {
        return Some(dst.into_iter().collect());
    }
    extra_shape(op).map(|(_, writes)| writes)
}

/// Render the symbolic schematic for one program.
#[must_use]
pub fn schematic(unit: &CompiledUnit, program: &CompiledProgram, naming: &Naming) -> String {
    let ops = program.program.ops();
    let mut analysis = Analysis::default();
    let mut counter = 0usize;
    analysis.scan(ops, 0, &mut counter);
    let unknown = analysis.unknown;
    let summary = summarize(ops, naming);

    let mut printer = Printer {
        naming,
        slot_names: &program.slot_names,
        scope: "",
        analysis,
        values: HashMap::new(),
        types: HashMap::new(),
        lines: Vec::new(),
    };
    let mut counter = 0usize;
    printer.block(ops, 0, &mut counter, 1);

    let mut out = String::new();
    let route = if program.routed {
        format!("route {:?}", program.route)
    } else {
        "internal subprogram".to_string()
    };
    let _ = writeln!(
        out,
        "program {}    {}    {} · {} slot(s), {} top-level op(s)",
        program.symbol,
        route,
        unit.module,
        program.program.slot_count(),
        ops.len()
    );
    for (label, text) in summary.rows() {
        let _ = writeln!(out, "  {label:<9}{text}");
    }
    if unknown > 0 {
        let _ = writeln!(
            out,
            "  {:<9}partial — {unknown} op(s) shown structurally, marked `unrendered`",
            "render"
        );
    } else {
        let _ = writeln!(out, "  {:<9}complete", "render");
    }
    out.push('\n');

    let name_width = printer
        .lines
        .iter()
        .map(|line| line.name.chars().count())
        .max()
        .unwrap_or(0);
    let ty_width = printer
        .lines
        .iter()
        .map(|line| line.ty.chars().count())
        .max()
        .unwrap_or(0);
    for line in &printer.lines {
        let indent = "  ".repeat(line.depth);
        let mut text = if line.name.is_empty() && line.ty.is_empty() {
            format!("{indent}{}", line.body)
        } else {
            format!(
                "{indent}{:<name_width$} : {:<ty_width$} = {}",
                line.name, line.ty, line.body
            )
        };
        if !line.note.is_empty() {
            let width = text.chars().count();
            text.push_str(&" ".repeat(72usize.saturating_sub(width)));
            let _ = write!(text, " // {}", line.note);
        }
        let _ = writeln!(out, "{}", text.trim_end());
    }
    out
}

// ---------------------------------------------------------------------------
// Interface summary
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Summary {
    operand_reads: BTreeSet<u8>,
    operand_writes: BTreeSet<u8>,
    /// Ranked by architectural order (N Z C V, not alphabetical).
    flag_reads: BTreeSet<(u8, String)>,
    flag_writes: BTreeSet<(u8, String)>,
    register_reads: BTreeSet<String>,
    register_writes: BTreeSet<String>,
    memory: BTreeSet<&'static str>,
    terminals: BTreeSet<String>,
}

impl Summary {
    fn rows(&self) -> Vec<(&'static str, String)> {
        let mut rows = Vec::new();
        let mut reads: Vec<String> = self
            .operand_reads
            .iter()
            .map(|op| format!("op{op}"))
            .collect();
        reads.extend(self.register_reads.iter().cloned());
        reads.extend(self.flag_reads.iter().map(|(_, name)| name.clone()));
        if !reads.is_empty() {
            rows.push(("reads", reads.join("  ")));
        }
        let mut writes: Vec<String> = self
            .operand_writes
            .iter()
            .map(|op| format!("op{op}"))
            .collect();
        writes.extend(self.register_writes.iter().cloned());
        writes.extend(self.flag_writes.iter().map(|(_, name)| name.clone()));
        if !writes.is_empty() {
            rows.push(("writes", writes.join("  ")));
        }
        rows.push((
            "memory",
            if self.memory.is_empty() {
                "none".to_string()
            } else {
                self.memory.iter().copied().collect::<Vec<_>>().join("  ")
            },
        ));
        if !self.terminals.is_empty() {
            rows.push((
                "control",
                self.terminals
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("  "),
            ));
        }
        rows
    }
}

fn summarize(ops: &[MicroOpRef<'_>], naming: &Naming) -> Summary {
    let mut summary = Summary::default();
    walk_summary(ops, naming, &mut summary);
    summary
}

fn walk_summary(ops: &[MicroOpRef<'_>], naming: &Naming, summary: &mut Summary) {
    use MicroOpRef as M;
    for op in ops {
        match op {
            M::ReadOp { op: index, .. }
            | M::EffAddr { op: index, .. }
            | M::EffOffset { op: index, .. }
            | M::MemBase { op: index, .. }
            | M::MemIndex { op: index, .. } => {
                summary.operand_reads.insert(*index);
            }
            M::WriteOp { op: index, .. } | M::WriteMasked { op: index, .. } => {
                summary.operand_writes.insert(*index);
            }
            M::ReadFlag { flag, .. } => {
                summary
                    .flag_reads
                    .insert((flag_rank(*flag), naming.flag(*flag).to_string()));
            }
            M::WriteFlag { flag, .. } => {
                summary
                    .flag_writes
                    .insert((flag_rank(*flag), naming.flag(*flag).to_string()));
            }
            M::EvalCond { .. } => {
                // Which flags a predicate reads depends on the condition the
                // instruction encodes, so name the predicate, not a flag set.
                summary.flag_reads.insert((u8::MAX, "cond".to_string()));
            }
            M::EmitFlags { .. } | M::EmitFlagsEntry { .. } => {
                summary
                    .flag_writes
                    .insert((u8::MAX, "(entry-demanded)".to_string()));
            }
            M::ReadReg { reg, .. } => {
                summary.register_reads.insert(naming.reg_ref(reg));
            }
            M::WriteReg { reg, .. } | M::WriteRegCond { reg, .. } => {
                summary.register_writes.insert(naming.reg_ref(reg));
            }
            M::ReadRegComputed {
                base,
                offset,
                count,
                ..
            } => {
                summary
                    .register_reads
                    .insert(naming.computed(*base, offset, *count));
            }
            M::WriteRegComputed {
                base,
                offset,
                count,
                ..
            }
            | M::WriteRegCondComputed {
                base,
                offset,
                count,
                ..
            } => {
                summary
                    .register_writes
                    .insert(naming.computed(*base, offset, *count));
            }
            M::Load { .. }
            | M::LoadTry { .. }
            | M::LoadCond { .. }
            | M::LoadContract { .. }
            | M::LoadContractCond { .. }
            | M::LoadLinear { .. } => {
                summary.memory.insert("load");
            }
            M::Store { .. }
            | M::StoreCond { .. }
            | M::StoreContract { .. }
            | M::StoreContractCond { .. }
            | M::StoreLinear { .. } => {
                summary.memory.insert("store");
            }
            M::ProbeWrite { .. } => {
                summary.memory.insert("write-probe");
            }
            M::LoadExcl { .. } | M::StoreExcl { .. } | M::StoreExclCond { .. } => {
                summary.memory.insert("exclusive");
            }
            M::AtomicRmw { .. } | M::AtomicCmpxchg { .. } => {
                summary.memory.insert("atomic");
            }
            M::StructuredLoad { .. } | M::StructuredStore { .. } => {
                summary.memory.insert("structured");
            }
            M::Fence { .. } => {
                summary.memory.insert("fence");
            }
            M::ClearReservation { .. } => {
                summary.memory.insert("local reservation clear");
            }
            M::Return(spec) => {
                summary.terminals.insert(terminal_label(spec));
            }
            _ => {}
        }
        for body in crate::cleanup::bodies(op) {
            walk_summary(body, naming, summary);
        }
    }
}

/// Architectural order for the interface summary: N Z C V, then the x86-only
/// flags. Alphabetical order would print ARM64's NZCV as `C N V Z`.
fn flag_rank(flag: Flag) -> u8 {
    match flag {
        Flag::Sign => 0,
        Flag::Zero => 1,
        Flag::Carry => 2,
        Flag::Overflow => 3,
        Flag::Parity => 4,
        Flag::AuxCarry => 5,
        _ => 6,
    }
}

fn terminal_label(spec: &EffectSpecRef<'_>) -> String {
    match spec {
        EffectSpecRef::FallThrough => "fall-through".to_string(),
        EffectSpecRef::Trap { .. } => "trap".to_string(),
        EffectSpecRef::ConditionalTrap { .. } => "conditional-trap".to_string(),
        EffectSpecRef::Jump(_) => "jump".to_string(),
        EffectSpecRef::Branch { .. } => "branch".to_string(),
        EffectSpecRef::Call { .. } | EffectSpecRef::CallNextInstruction { .. } => {
            "call".to_string()
        }
        EffectSpecRef::Ret(_) | EffectSpecRef::RetMode(_, _) => "ret".to_string(),
        EffectSpecRef::Rep { .. } => "rep".to_string(),
        EffectSpecRef::LoopLatch { .. } => "loop-latch".to_string(),
        EffectSpecRef::Switch { .. } => "switch".to_string(),
        EffectSpecRef::Stop(_) => "stop".to_string(),
        other => format!("{other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Dataflow graph
// ---------------------------------------------------------------------------

/// What a graph node stands for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NodeKind {
    /// A value with no slot inputs: an operand read, a constant, a register.
    Source,
    /// A computed value.
    Value,
    /// An architectural effect: a write, a store, a fault, the terminal.
    Sink,
    /// An op this module has no symbolic form for.
    Unknown,
}

impl NodeKind {
    fn as_str(self) -> &'static str {
        match self {
            NodeKind::Source => "source",
            NodeKind::Value => "value",
            NodeKind::Sink => "sink",
            NodeKind::Unknown => "unknown",
        }
    }
}

struct Node {
    id: usize,
    kind: NodeKind,
    label: String,
    /// The slots this node defines. Usually one; an opaque intrinsic or a
    /// compare-exchange is one execution with several outputs.
    dsts: Vec<Slot>,
    /// `None` when the op's reads are not modeled — the node is drawn with no
    /// incoming edges and flagged, never with guessed ones.
    srcs: Option<Vec<Slot>>,
    cluster: usize,
}

struct Cluster {
    id: usize,
    parent: Option<usize>,
    label: String,
}

struct Graph {
    nodes: Vec<Node>,
    clusters: Vec<Cluster>,
    /// `(from_node, to_node, slot)`.
    edges: Vec<(usize, usize, Slot)>,
    /// Slots read before anything in this program defined them.
    undefined: BTreeSet<Slot>,
}

struct GraphBuilder<'a> {
    naming: &'a Naming,
    slot_names: &'a BTreeMap<u16, String>,
    graph: Graph,
    last_def: HashMap<Slot, usize>,
}

impl GraphBuilder<'_> {
    fn slot_name(&self, slot: Slot) -> String {
        match self.slot_names.get(&slot) {
            Some(name) => format!("%{name}"),
            None => format!("%s{slot}"),
        }
    }

    fn walk(&mut self, ops: &[MicroOpRef<'_>], cluster: usize) {
        for op in ops {
            let bodies = crate::cleanup::bodies(op);
            if bodies.is_empty() {
                self.node(op, cluster);
                continue;
            }
            // A block op becomes a cluster; the op itself still gets a node in
            // the enclosing block so its own inputs stay visible as edges.
            let id = self.graph.clusters.len();
            let label = self.block_label(op);
            self.graph.clusters.push(Cluster {
                id,
                parent: Some(cluster),
                label,
            });
            self.node(op, cluster);
            for body in bodies {
                self.walk(body, id);
            }
        }
    }

    fn block_label(&self, op: &MicroOpRef<'_>) -> String {
        match op {
            MicroOpRef::StaticIf { pred, .. } => {
                format!("static if {}", build_pred(*pred, self.naming))
            }
            MicroOpRef::Unroll { count, .. } => format!("static for i in 0..{}", imm(count, 0)),
            MicroOpRef::VLoop { max, .. } => format!("loop (max {})", imm(max, 0)),
            other => format!("{other:?}"),
        }
    }

    fn node(&mut self, op: &MicroOpRef<'_>, cluster: usize) {
        let dsts = writes_of(op).unwrap_or_default();
        let srcs = reads_of(op);
        let kind = if !is_rendered(op) {
            NodeKind::Unknown
        } else if dsts.is_empty() {
            NodeKind::Sink
        } else if srcs.as_ref().is_some_and(Vec::is_empty) {
            NodeKind::Source
        } else {
            NodeKind::Value
        };
        let id = self.graph.nodes.len();
        let label = self.label(op, &dsts);
        self.graph.nodes.push(Node {
            id,
            kind,
            label,
            dsts: dsts.clone(),
            srcs: srcs.clone(),
            cluster,
        });
        if let Some(srcs) = srcs {
            for slot in srcs {
                match self.last_def.get(&slot) {
                    Some(from) => self.graph.edges.push((*from, id, slot)),
                    None => {
                        self.graph.undefined.insert(slot);
                    }
                }
            }
        }
        for dst in dsts {
            self.last_def.insert(dst, id);
        }
    }

    /// A node label: the op's own name, then the slots it defines.
    fn label(&self, op: &MicroOpRef<'_>, dsts: &[Slot]) -> String {
        let head = self.mnemonic(op);
        if dsts.is_empty() {
            return head;
        }
        let names: Vec<String> = dsts.iter().map(|slot| self.slot_name(*slot)).collect();
        format!("{}\n{head}", names.join(", "))
    }

    /// What the op *is*, in architectural terms, without its operands.
    ///
    /// The schematic folds operands into one expression per line; a graph node
    /// must not, because the edges already carry them. So this is the op's name
    /// and shape only — and it covers the same vocabulary [`is_rendered`] lists,
    /// so a node label never degrades to a `Debug` blob while the schematic
    /// reports the program as fully rendered.
    fn mnemonic(&self, op: &MicroOpRef<'_>) -> String {
        use MicroOpRef as M;
        match op {
            // sources
            M::ReadOp { op: index, w, .. } => format!("op{index} : {}", imm(w, 0)),
            M::Const { val, w, .. } => format!("{} : {}", imm(val, 0), imm(w, 0)),
            M::ReadReg { reg, w, .. } => format!("{} : {}", self.naming.reg_ref(reg), imm(w, 0)),
            M::ReadRegComputed {
                base,
                offset,
                count,
                w,
                ..
            } => format!(
                "{} : {}",
                self.naming.computed(*base, offset, *count),
                imm(w, 0)
            ),
            M::ReadFlag { flag, .. } => self.naming.flag(*flag).to_string(),
            M::ReadWriteMask { .. } => "write_mask".to_string(),
            M::EffAddr { op: index, .. } => format!("&op{index}"),
            M::EffOffset { op: index, .. } => format!("offset(op{index})"),
            M::MemBase { op: index, .. } => format!("base(op{index})"),
            M::MemIndex { op: index, .. } => format!("index(op{index})"),
            M::EvalCond { cond, .. } => match cond {
                CondSrc::Lit(cond) => format!("cond {}", self.naming.cond(*cond)),
                CondSrc::InsnPredicate => "cond insn.cond".to_string(),
                other => format!("cond {other:?}"),
            },
            M::Choice { request, w, .. } => {
                format!("choice({:?}) : {}", request.kind, imm(w, 0))
            }

            // integer values
            M::BinOp { op: o, w, .. } => format!(
                "{} : {}",
                binop_infix(*o).map_or_else(|| binop_call(*o), str::to_string),
                imm(w, 0)
            ),
            M::UnOp { op: o, w, .. } => format!("{} : {}", unop_text(*o, "x"), imm(w, 0)),
            M::Cmp { op: o, .. } => cmp_infix(*o).to_string(),
            M::Select { .. } => "select".to_string(),
            M::Zext { w, .. } => format!("zext : {}", imm(w, 0)),
            M::Sext { w, .. } => format!("sext : {}", imm(w, 0)),
            M::Trunc { w, .. } => format!("trunc : {}", imm(w, 0)),
            M::Snapshot { w, .. } => format!("snapshot : {}", imm(w, 0)),
            M::FunnelShift { left, w, .. } => format!(
                "funnel.{} : {}",
                if *left { "left" } else { "right" },
                imm(w, 0)
            ),

            // floating point
            M::FpBinOp { op: o, w, .. } => format!("f{} : {}", lower_debug(o), imm(w, 0)),
            M::FpBinOpEx {
                op: o, w, round, ..
            } => format!(
                "f{} : {} ({})",
                lower_debug(o),
                imm(w, 0),
                round_note(self.naming, *round)
            ),
            M::FpUnary { op: o, w, .. } => format!("{} : {}", fp_unop(*o), imm(w, 0)),
            M::FpUnaryEx {
                op: o, w, round, ..
            } => format!(
                "{} : {} ({})",
                fp_unop(*o),
                imm(w, 0),
                round_note(self.naming, *round)
            ),
            M::FpFma { w, .. } => format!("fma : {}", imm(w, 0)),
            M::FpFmaEx { w, round, .. } => {
                format!("fma : {} ({})", imm(w, 0), round_note(self.naming, *round))
            }
            M::FpCompare { pred, w, .. } => format!("fcmp.{} : {}", lower_debug(pred), imm(w, 0)),
            M::FpConvert { from, to, .. } => format!("fcvt : f{} -> f{}", imm(from, 0), imm(to, 0)),
            M::FpConvertEx {
                from, to, round, ..
            } => format!(
                "fcvt : f{} -> f{} ({})",
                imm(from, 0),
                imm(to, 0),
                round_note(self.naming, *round)
            ),
            M::FpToInt { to, signed, .. } => {
                format!("fptoint.{} : {}", sign_suffix(*signed), imm(to, 0))
            }
            M::FpToIntEx {
                to, signed, round, ..
            } => format!(
                "fptoint.{} : {} ({})",
                sign_suffix(*signed),
                imm(to, 0),
                round_note(self.naming, *round)
            ),
            M::IntToFp { to, signed, .. } => {
                format!("inttofp.{} : {}", sign_suffix(*signed), imm(to, 0))
            }
            M::IntToFpEx {
                to, signed, round, ..
            } => format!(
                "inttofp.{} : {} ({})",
                sign_suffix(*signed),
                imm(to, 0),
                round_note(self.naming, *round)
            ),

            // vectors
            M::VExtract {
                lane, elem_bits, ..
            } => format!("[{}] : {}", imm(lane, 0), imm(elem_bits, 0)),
            M::VInsert { lane, .. } => format!("insert [{}]", imm(lane, 0)),
            M::VBroadcast {
                elem_bits, lanes, ..
            } => format!("broadcast : {}", vector_ty(lanes, elem_bits)),
            M::VShuffle { mask, .. } => format!("shuffle : {} lane(s)", mask.len()),
            M::Lut {
                table, elem_bits, ..
            } => format!("lut : {}-entry, {}", table.len(), imm(elem_bits, 0)),
            M::VecBinOp {
                op: o,
                elem_bits,
                lanes,
                ..
            } => format!("v.{} : {}", binop_call(*o), vector_ty(lanes, elem_bits)),
            M::VecUnOp {
                op: o,
                elem_bits,
                lanes,
                ..
            } => format!("v.{} : {}", unop_text(*o, "x"), vector_ty(lanes, elem_bits)),
            M::VecCompare {
                pred,
                elem_bits,
                lanes,
                ..
            } => format!(
                "v.cmp {} : {}",
                cmp_infix(*pred),
                vector_ty(lanes, elem_bits)
            ),
            M::VecReduce {
                kind,
                elem_bits,
                lanes,
                ..
            } => format!(
                "v.reduce.{} : {}",
                lower_debug(kind),
                vector_ty(lanes, elem_bits)
            ),
            M::VecShiftVar {
                signed,
                elem_bits,
                lanes,
                ..
            } => format!(
                "v.shift.{} : {}",
                sign_suffix(*signed),
                vector_ty(lanes, elem_bits)
            ),
            M::VecResize {
                from,
                to,
                lanes,
                signed,
                ..
            } => format!(
                "v.resize.{} : {} -> {}",
                sign_suffix(*signed),
                imm(from, 0),
                vector_ty(lanes, to)
            ),
            M::VecFunnelShift {
                left,
                elem_bits,
                lanes,
                ..
            } => format!(
                "v.funnel.{} : {}",
                if *left { "left" } else { "right" },
                vector_ty(lanes, elem_bits)
            ),
            M::VecFpBinOp {
                op: o,
                elem_bits,
                lanes,
                ..
            } => format!("v.f{} : {}", lower_debug(o), vector_ty(lanes, elem_bits)),
            M::VecFpBinOpEx {
                op: o,
                elem_bits,
                lanes,
                round,
                ..
            } => format!(
                "v.f{} : {} ({})",
                lower_debug(o),
                vector_ty(lanes, elem_bits),
                round_note(self.naming, *round)
            ),
            M::VecFpUnary {
                op: o,
                elem_bits,
                lanes,
                ..
            } => format!("v.{} : {}", fp_unop(*o), vector_ty(lanes, elem_bits)),
            M::VecFpUnaryEx {
                op: o,
                elem_bits,
                lanes,
                round,
                ..
            } => format!(
                "v.{} : {} ({})",
                fp_unop(*o),
                vector_ty(lanes, elem_bits),
                round_note(self.naming, *round)
            ),
            M::VecFpCompare {
                pred,
                elem_bits,
                lanes,
                ..
            } => format!(
                "v.fcmp.{} : {}",
                lower_debug(pred),
                vector_ty(lanes, elem_bits)
            ),
            M::VecFpFma {
                elem_bits, lanes, ..
            } => format!("v.fma : {}", vector_ty(lanes, elem_bits)),
            M::VecFpFmaEx {
                elem_bits,
                lanes,
                round,
                ..
            } => format!(
                "v.fma : {} ({})",
                vector_ty(lanes, elem_bits),
                round_note(self.naming, *round)
            ),
            M::VecIntToFp {
                elem_bits,
                lanes,
                signed,
                ..
            } => format!(
                "v.inttofp.{} : {}",
                sign_suffix(*signed),
                vector_ty(lanes, elem_bits)
            ),
            M::VecIntToFpEx {
                to,
                lanes,
                signed,
                round,
                ..
            } => format!(
                "v.inttofp.{} : {} ({})",
                sign_suffix(*signed),
                vector_ty(lanes, to),
                round_note(self.naming, *round)
            ),
            M::VecFpToInt {
                elem_bits,
                lanes,
                signed,
                ..
            } => format!(
                "v.fptoint.{} : {}",
                sign_suffix(*signed),
                vector_ty(lanes, elem_bits)
            ),
            M::VecFpToIntEx {
                to,
                lanes,
                signed,
                round,
                ..
            } => format!(
                "v.fptoint.{} : {} ({})",
                sign_suffix(*signed),
                vector_ty(lanes, to),
                round_note(self.naming, *round)
            ),
            M::VecFpConvertEx {
                from,
                to,
                lanes,
                round,
                ..
            } => format!(
                "v.fcvt : f{} -> {} ({})",
                imm(from, 0),
                vector_ty(lanes, to),
                round_note(self.naming, *round)
            ),

            // entry-parameterized
            M::BinOpEntry { w, .. } => format!("entry.op : {}", imm(w, 0)),
            M::UnOpEntry { w, .. } => format!("entry.op : {}", imm(w, 0)),
            M::ExtendEntry { w, .. } => format!("entry.extend : {}", imm(w, 0)),
            M::VecBinOpEntry {
                elem_bits, lanes, ..
            }
            | M::VecUnOpEntry {
                elem_bits, lanes, ..
            } => format!("v.entry.op : {}", vector_ty(lanes, elem_bits)),
            M::EmitFlagsEntry { .. } => "flags entry.kind".to_string(),

            // memory
            M::Load { w, .. } => format!("load : {}", imm(w, 0)),
            M::LoadTry { w, .. } => format!("load (fault reporting) : {}", imm(w, 0)),
            M::LoadCond { w, .. } => format!("load (cond) : {}", imm(w, 0)),
            M::LoadContract { w, .. } => format!("load (contract) : {}", imm(w, 0)),
            M::LoadContractCond { w, .. } => format!("load (cond, contract) : {}", imm(w, 0)),
            M::OperandGuestBase {
                op: index,
                access,
                w,
                ..
            } => {
                format!("linear &op{index}: {} : {}", lower_debug(access), imm(w, 0))
            }
            M::SegmentAddress {
                segment, access, w, ..
            } => format!(
                "linear {}: {} : {}",
                lower_debug(segment),
                lower_debug(access),
                imm(w, 0)
            ),
            M::LoadLinear { cond: None, w, .. } => format!("load linear : {}", imm(w, 0)),
            M::LoadLinear {
                cond: Some(_), w, ..
            } => {
                format!("load linear (cond) : {}", imm(w, 0))
            }
            M::StoreLinear { cond: None, .. } => "store linear".to_string(),
            M::StoreLinear { cond: Some(_), .. } => "store linear (cond)".to_string(),
            M::StoreContractCond { .. } => "store (cond, contract)".to_string(),
            M::Store { .. } => "store".to_string(),
            M::StoreCond { .. } => "store (cond)".to_string(),
            M::StoreContract { .. } => "store (contract)".to_string(),
            M::ProbeWrite { cond: None, w, .. } => format!("probe_write : {}", imm(w, 0)),
            M::ProbeWrite {
                cond: Some(_), w, ..
            } => {
                format!("probe_write (cond) : {}", imm(w, 0))
            }
            M::AtomicRmw { op: o, w, .. } => format!("atomic.{} : {}", lower_debug(o), imm(w, 0)),
            M::AtomicCmpxchg { w, .. } => format!("cmpxchg : {}", imm(w, 0)),
            M::LoadExcl { w, .. } => format!("load.excl : {}", imm(w, 0)),
            M::StoreExcl { w, .. } => format!("store.excl : {}", imm(w, 0)),
            M::StoreExclCond { w, .. } => format!("guarded store.excl : {}", imm(w, 0)),
            M::StructuredLoad { list, mem, .. } => {
                format!("structured.load op{list} <- mem[op{mem}]")
            }
            M::StructuredStore { list, mem, .. } => {
                format!("structured.store mem[op{mem}] <- op{list}")
            }
            M::VectorTableLookup {
                dst,
                table,
                indices,
                ..
            } => format!("tbl op{dst} <- op{table}[op{indices}]"),

            // effects
            M::WriteOp { op: index, .. } => format!("op{index} <-"),
            M::WriteMasked { op: index, .. } => format!("op{index} <- masked"),
            M::WriteWriteMask { .. } => "write_mask <-".to_string(),
            M::WriteReg { reg, .. } | M::WriteRegCond { reg, .. } => {
                format!("{} <-", self.naming.reg_ref(reg))
            }
            M::WriteRegComputed {
                base,
                offset,
                count,
                ..
            }
            | M::WriteRegCondComputed {
                base,
                offset,
                count,
                ..
            } => format!("{} <-", self.naming.computed(*base, offset, *count)),
            M::WriteFlag { flag, .. } => format!("{} <-", self.naming.flag(*flag)),
            M::EmitFlags { kind, .. } => format!("flags {}", lower_debug(kind)),
            M::ApplyWriteback { op: index } | M::ApplyWritebackCond { op: index, .. } => {
                format!("writeback op{index}")
            }
            M::TrapIf { kind, .. } => format!("trap {} if", kind.name),
            M::TrapIfCode { kind, .. } => format!("trap {} (error code) if", kind.name),
            M::Require { reason, .. } => format!("require ({reason})"),
            M::Fault { kind } => format!("fault {}", kind.name),
            M::Fence { request } => format!("fence {}", fence_note(request)),
            M::ClearReservation { reservation } => format!("clear reservation {}", reservation.0),
            M::Transaction { model } => format!("transaction {model:?}"),
            M::Progress { model } => format!("progress {model:?}"),
            M::Commit => "commit".to_string(),

            // opaque execution
            M::OpaqueIntrinsic { descriptor, w, .. } => {
                let (name, revision, volatile) = opaque_identity(descriptor);
                format!(
                    "opaque {name}@{revision} : {}{}",
                    imm(w, 0),
                    if volatile { " (volatile)" } else { "" }
                )
            }
            M::Intrinsic {
                name, w, volatile, ..
            } => format!(
                "intrinsic {name:?} : {}{}",
                imm(w, 0),
                if *volatile { " (volatile)" } else { "" }
            ),

            // blocks and terminal
            M::StaticIf { pred, .. } => format!("static if {}", build_pred(*pred, self.naming)),
            M::Unroll { count, .. } => format!("static for 0..{}", imm(count, 0)),
            M::VLoop { max, .. } => format!("loop (max {})", imm(max, 0)),
            M::Return(spec) => format!("end {}", terminal_label(spec)),

            // Deliberately the raw form: an op with no symbolic name must look
            // unrendered, not like something this module understood.
            other => format!("{other:?}").chars().take(80).collect(),
        }
    }
}

fn build_graph<'a>(program: &'a CompiledProgram, naming: &'a Naming) -> Graph {
    let mut builder = GraphBuilder {
        naming,
        slot_names: &program.slot_names,
        graph: Graph {
            nodes: Vec::new(),
            clusters: vec![Cluster {
                id: 0,
                parent: None,
                label: String::new(),
            }],
            edges: Vec::new(),
            undefined: BTreeSet::new(),
        },
        last_def: HashMap::new(),
    };
    builder.walk(program.program.ops(), 0);
    builder.graph
}

fn dot_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

/// A Graphviz identifier that is stable for a program symbol.
fn dot_ident(symbol: &str) -> String {
    symbol
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .collect()
}

/// Render the program's dataflow as Graphviz DOT.
#[must_use]
pub fn dot(unit: &CompiledUnit, program: &CompiledProgram, naming: &Naming) -> String {
    let graph = build_graph(program, naming);
    let mut out = String::new();
    let _ = writeln!(out, "digraph {} {{", dot_ident(&program.symbol));
    let _ = writeln!(
        out,
        "  graph [rankdir=LR, fontname=\"monospace\", labelloc=t, label=\"{} - {}\"];",
        dot_escape(&program.symbol),
        dot_escape(&unit.module)
    );
    let _ = writeln!(
        out,
        "  node [shape=box, fontname=\"monospace\", style=filled, fillcolor=white];"
    );
    let _ = writeln!(out, "  edge [fontname=\"monospace\", fontsize=9];");

    for cluster in &graph.clusters {
        let members: Vec<&Node> = graph
            .nodes
            .iter()
            .filter(|node| node.cluster == cluster.id)
            .collect();
        if members.is_empty() {
            continue;
        }
        let indent = if cluster.parent.is_some() {
            let _ = writeln!(out, "  subgraph cluster_{} {{", cluster.id);
            let _ = writeln!(
                out,
                "    label=\"{}\"; style=dashed; color=gray50;",
                dot_escape(&cluster.label)
            );
            "    "
        } else {
            "  "
        };
        for node in members {
            let (shape, fill) = match node.kind {
                NodeKind::Source => ("box", "\"#dbe7ff\""),
                NodeKind::Value => ("box", "white"),
                NodeKind::Sink => ("doubleoctagon", "\"#ffe9d6\""),
                NodeKind::Unknown => ("box", "\"#ffd6d6\""),
            };
            let _ = writeln!(
                out,
                "{indent}n{} [label=\"{}\", shape={shape}, fillcolor={fill}];",
                node.id,
                dot_escape(&node.label)
            );
            if node.srcs.is_none() {
                let _ = writeln!(
                    out,
                    "{indent}n{}_reads [label=\"reads: not modeled\", shape=note, fillcolor=\"#ffd6d6\"];",
                    node.id
                );
                let _ = writeln!(
                    out,
                    "{indent}n{}_reads -> n{} [style=dotted];",
                    node.id, node.id
                );
            }
        }
        if cluster.parent.is_some() {
            let _ = writeln!(out, "  }}");
        }
    }

    // A slot read before this program defined it (a subprogram's inherited input).
    for slot in &graph.undefined {
        let _ = writeln!(
            out,
            "  s{slot}_in [label=\"%s{slot} (undefined here)\", style=dashed];"
        );
    }

    for (from, to, slot) in &graph.edges {
        // A node that defines exactly this slot already names it in its own
        // label; only a multi-output edge needs to say which output it carries.
        let labelled = graph.nodes[*from].dsts != [*slot];
        if labelled {
            let _ = writeln!(out, "  n{from} -> n{to} [label=\"%s{slot}\"];");
        } else {
            let _ = writeln!(out, "  n{from} -> n{to};");
        }
    }
    out.push_str("}\n");
    out
}

/// Render the program's dataflow as JSON text.
#[must_use]
pub fn json(unit: &CompiledUnit, program: &CompiledProgram, naming: &Naming) -> String {
    let graph = build_graph(program, naming);
    let unrendered = graph
        .nodes
        .iter()
        .filter(|node| node.kind == NodeKind::Unknown)
        .count();

    let mut writer = JsonWriter::new();
    writer.begin_object();
    writer.field_str("module", &unit.module);
    writer.field_str("namespace", naming.namespace());
    writer.field_str("program", &program.symbol);
    writer.field_str("route", &program.route);
    writer.field_bool("routed", program.routed);
    writer.field_u64("slots", u64::from(program.program.slot_count()));

    writer.begin_object_field("slot_names");
    for (slot, name) in &program.slot_names {
        let key = slot.to_string();
        writer.field_str(&key, name);
    }
    writer.end_object();

    writer.begin_array_field("blocks");
    for cluster in &graph.clusters {
        writer.begin_array_object();
        writer.field_usize("id", cluster.id);
        writer.field_opt_usize("parent", cluster.parent);
        writer.field_str("label", &cluster.label);
        writer.end_object();
    }
    writer.end_array();

    writer.begin_array_field("nodes");
    for node in &graph.nodes {
        writer.begin_array_object();
        writer.field_usize("id", node.id);
        writer.field_str("kind", node.kind.as_str());
        writer.field_str("label", &node.label);
        writer.field_u16_slice("dsts", &node.dsts);
        // `null` means the op's reads are not modeled — distinct from
        // `[]`, which means it genuinely reads nothing.
        writer.field_opt_u16_slice("srcs", node.srcs.as_deref());
        writer.field_usize("block", node.cluster);
        writer.end_object();
    }
    writer.end_array();

    writer.begin_array_field("edges");
    for (from, to, slot) in &graph.edges {
        writer.begin_array_object();
        writer.field_usize("from", *from);
        writer.field_usize("to", *to);
        writer.field_u64("slot", u64::from(*slot));
        writer.end_object();
    }
    writer.end_array();

    writer.begin_array_field("undefined_slots");
    for slot in &graph.undefined {
        writer.array_u64(u64::from(*slot));
    }
    writer.end_array();

    writer.field_usize("unrendered", unrendered);
    writer.end_object();
    writer.finish()
}

/// The program's dataflow as a JSON document, so a caller rendering several
/// programs can collect them into one array.
#[cfg(feature = "serde")]
#[must_use]
pub fn json_value(
    unit: &CompiledUnit,
    program: &CompiledProgram,
    naming: &Naming,
) -> serde_json::Value {
    serde_json::from_str(&json(unit, program, naming))
        .expect("schematic::json always produces valid JSON")
}

/// Minimal dependency-free pretty JSON writer for [`json`].
struct JsonWriter {
    out: String,
    depth: usize,
    needs_comma: Vec<bool>,
}

impl JsonWriter {
    fn new() -> Self {
        Self {
            out: String::new(),
            depth: 0,
            needs_comma: Vec::new(),
        }
    }

    fn finish(mut self) -> String {
        self.out.push('\n');
        self.out
    }

    fn push_indent(&mut self) {
        for _ in 0..self.depth {
            self.out.push_str("  ");
        }
    }

    fn before_entry(&mut self) {
        if let Some(flag) = self.needs_comma.last_mut() {
            if *flag {
                self.out.push(',');
            }
            self.out.push('\n');
            *flag = true;
        }
        self.push_indent();
    }

    fn write_key(&mut self, key: &str) {
        self.before_entry();
        write_json_str(&mut self.out, key);
        self.out.push_str(": ");
    }

    fn begin_object(&mut self) {
        self.out.push('{');
        self.depth += 1;
        self.needs_comma.push(false);
    }

    fn begin_array_object(&mut self) {
        self.before_entry();
        self.begin_object();
    }

    fn begin_object_field(&mut self, key: &str) {
        self.write_key(key);
        self.begin_object();
    }

    fn end_object(&mut self) {
        let had_items = self.needs_comma.pop().unwrap_or(false);
        self.depth -= 1;
        if had_items {
            self.out.push('\n');
            self.push_indent();
        }
        self.out.push('}');
    }

    fn begin_array_field(&mut self, key: &str) {
        self.write_key(key);
        self.out.push('[');
        self.depth += 1;
        self.needs_comma.push(false);
    }

    fn end_array(&mut self) {
        let had_items = self.needs_comma.pop().unwrap_or(false);
        self.depth -= 1;
        if had_items {
            self.out.push('\n');
            self.push_indent();
        }
        self.out.push(']');
    }

    fn field_str(&mut self, key: &str, value: &str) {
        self.write_key(key);
        write_json_str(&mut self.out, value);
    }

    fn field_bool(&mut self, key: &str, value: bool) {
        self.write_key(key);
        self.out.push_str(if value { "true" } else { "false" });
    }

    fn field_u64(&mut self, key: &str, value: u64) {
        self.write_key(key);
        let _ = write!(self.out, "{value}");
    }

    fn field_usize(&mut self, key: &str, value: usize) {
        self.write_key(key);
        let _ = write!(self.out, "{value}");
    }

    fn field_opt_usize(&mut self, key: &str, value: Option<usize>) {
        self.write_key(key);
        match value {
            Some(v) => {
                let _ = write!(self.out, "{v}");
            }
            None => self.out.push_str("null"),
        }
    }

    fn array_u64(&mut self, value: u64) {
        self.before_entry();
        let _ = write!(self.out, "{value}");
    }

    fn write_u16_array(&mut self, values: &[u16]) {
        if values.is_empty() {
            self.out.push_str("[]");
            return;
        }
        self.out.push('[');
        self.depth += 1;
        for (idx, value) in values.iter().enumerate() {
            if idx > 0 {
                self.out.push(',');
            }
            self.out.push('\n');
            self.push_indent();
            let _ = write!(self.out, "{value}");
        }
        self.depth -= 1;
        self.out.push('\n');
        self.push_indent();
        self.out.push(']');
    }

    fn field_u16_slice(&mut self, key: &str, values: &[u16]) {
        self.write_key(key);
        self.write_u16_array(values);
    }

    fn field_opt_u16_slice(&mut self, key: &str, values: Option<&[u16]>) {
        self.write_key(key);
        match values {
            Some(slice) => self.write_u16_array(slice),
            None => self.out.push_str("null"),
        }
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod json_writer_tests {
    use super::write_json_str;

    #[test]
    fn json_string_escaping_handles_control_chars_and_quotes() {
        let mut out = String::new();
        write_json_str(&mut out, "a\"b\\c\n\r\t\x08\x0c\x01");
        assert_eq!(out, r#""a\"b\\c\n\r\t\b\f\u0001""#);
    }
}
