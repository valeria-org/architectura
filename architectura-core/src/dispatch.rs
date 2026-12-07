//! Table-driven dispatch. A [`SemEntry`] names a mnemonic (for export/debug), the
//! [`Pattern`] that lifts it, the neutral op it applies, and its flag behavior.
//! For built-in architectures the decoder adapter turns its own dense mnemonic
//! enum into a [`SemIndex`] with one array read; custom architectures load the
//! table from RON keyed by interned mnemonic.

use crate::control::SemanticControl;
use crate::ctx::LiftCtx;
use crate::decoder::InsnView;
use crate::emitter::IrEmitter;
use crate::flags::FlagBehavior;
use crate::lift::{LiftError, UnsupportedSemanticsReason, ValidatedInsn};
use crate::limits::ResourceLimits;
use crate::ops::{BinOp, CmpOp, FpOp, UnOp};
use crate::register::RegisterId;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// The shared semantic shape a table row declares. Core runs no instruction
/// for a pattern: rows lift through architecture-authored programs, and the
/// pattern (with `op`/`flags`) is the row's declarative classification and the
/// parameterization those programs read through the `*Entry` micro-ops.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum Pattern {
    /// x86 two-operand read-modify-write: `dst = dst OP src`.
    BinaryRmw,
    /// ARM three-operand: `dst = src1 OP src2`.
    Binary,
    /// `dst = src` (register/immediate/memory source handled uniformly).
    Move,
    /// Alias of [`Pattern::Move`] whose source is a memory operand (`LDR`).
    Load,
    /// `dst = zext/sext(narrow load)` (`LDRB`, `MOVZX`).
    LoadExtend,
    /// `[mem] = src` (`STR`).
    Store,
    /// Subtract for flags only, no writeback (`CMP`).
    Compare,
    /// AND for flags only, no writeback (`TEST`, `TST`).
    Test,
    /// `dst = OP(dst)` — a single-operand read-modify-write (`NEG`, `NOT`, `BSWAP`,
    /// `RBIT`, `REV`). `NEG` sets subtraction flags against zero.
    Unary,
    /// `dst = dst ± 1` with carry preserved (`INC`, `DEC`). `op` selects Add/Sub.
    IncDec,
    /// `dst = cond ? src : dst` (`CMOVcc`, `CSEL`).
    CondSelect,
    /// `dst = zext/sext(cond)` (`SETcc`, `CSET`, `CSETM`). `op` = Zext or Sext.
    CondSet,
    /// `dst = effective_address(mem)` — no access, no flags (`LEA`, `ADR`).
    Lea,
    /// Exchange two operands (`XCHG`).
    Xchg,
    /// Widening multiply `dst(2n) = OP(src1(n), src2(n))` (`UMULL`, `SMULL`). `op`
    /// = MulWideU or MulWideS.
    Multiply,
    /// Shift/rotate value `dst = shift(dst, count)`; exact CF/OF is L3, so these
    /// entries carry `flags = None` and tabulate only the value.
    ShiftRmw,
    /// Stack push.
    Push,
    /// Stack pop.
    Pop,
    /// No operation.
    Nop,
    /// System/barrier/privileged op whose semantics are an authored opaque
    /// boundary (`CPUID`, `RDTSC`, `WRMSR`, `INVLPG`, `YIELD`).
    Opaque,
    /// An L3 procedural instruction (`DIV`, x87 stack, `REP` strings, `BFM`,
    /// `TBL`) lifted only by an architecture program.
    Native,
}

/// The neutral operation an entry applies.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum OpKind {
    None,
    Bin(BinOp),
    Un(UnOp),
    Fp(FpOp),
    Cmp(CmpOp),
    /// Sign-extend (for [`Pattern::LoadExtend`] / [`Pattern::CondSet`]).
    Sext,
    /// Zero-extend.
    Zext,
    /// The architecture provides a native floating-point identity for the
    /// whole instruction implemented by this row's program. The row mnemonic
    /// names the operation. The mask is the union of control-register bits
    /// affecting its value, cumulative status and traps across those forms.
    /// The architecture's decoded-form query can narrow that mask.
    NativeFp {
        control_register: RegisterId,
        control_mask: u32,
    },
}

/// One semantic-table row.
///
/// `Serialize` (behind the `serde` feature) makes the whole declarative table
/// machine-readable — the `isa export` deliverable. `Deserialize` is deliberately
/// *not* derived: the fields are `&'static` (built-in tables); the custom-arch
/// RON-load path uses an owned mirror type.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SemEntry {
    /// Mnemonic string — present only for export/debug, never on the hot path.
    pub mnemonic: &'static str,
    pub pattern: Pattern,
    pub op: OpKind,
    pub flags: FlagBehavior,
    /// LOCK-able (x86) / atomic memory op.
    pub atomic: bool,
    /// Reads a carry-in flag (`ADC`/`SBB`/`ADC`/`SBC`).
    pub carry_in: bool,
    /// Leaves the carry flag untouched even though the flag family would write
    /// it (`INC`/`DEC`). The flag engine drops `Flag::Carry` from the demand, so
    /// the program neither reads nor writes CF; modelling the preservation as a
    /// read-then-restore instead would publish a carry DEPENDENCY the hardware
    /// instruction does not have, and consumers that track flag liveness would
    /// carry it.
    pub carry_preserved: bool,
    /// Source width for [`Pattern::LoadExtend`] (0 when unused).
    pub narrow_bits: u16,
    /// Implicit clobber set declared by an [`Pattern::Opaque`] row (empty
    /// otherwise).
    pub clobbers: &'static [RegisterId],
    /// Orthogonal semantic coverage/determinism/facet/evidence declaration.
    /// `Unknown` is honest until an architecture row explicitly qualifies it.
    pub fidelity: crate::SemanticFidelity,
    /// Whether a recompiler may lower, must retain the exact decoded form, or
    /// must reject this instruction before it mutates target IR.
    pub recompilation: crate::RecompilationDisposition,
    /// A micro-op program that fully defines this instruction's semantics. When
    /// present, [`dispatch`] runs the [`vm`](crate::vm) interpreter; without
    /// one, [`dispatch`] refuses the row.
    pub program: Option<&'static crate::vm::SemProgram>,
}

impl SemEntry {
    /// The terse table constructor: `SemEntry::sem("ADD", BinaryRmw, Bin(Add), Add)`.
    pub const fn sem(
        mnemonic: &'static str,
        pattern: Pattern,
        op: OpKind,
        flags: FlagBehavior,
    ) -> Self {
        SemEntry {
            mnemonic,
            pattern,
            op,
            flags,
            atomic: false,
            carry_in: false,
            carry_preserved: false,
            narrow_bits: 0,
            clobbers: &[],
            fidelity: crate::SemanticFidelity::UNKNOWN,
            recompilation: crate::RecompilationDisposition::Lower,
            program: None,
        }
    }
    pub const fn atomic(mut self) -> Self {
        self.atomic = true;
        self
    }
    pub const fn carry_in(mut self) -> Self {
        self.carry_in = true;
        self
    }

    /// Mark the entry as carry-preserving (`INC`/`DEC`): see
    /// [`Self::carry_preserved`].
    pub const fn carry_preserved(mut self) -> Self {
        self.carry_preserved = true;
        self
    }
    pub const fn narrow(mut self, bits: u16) -> Self {
        self.narrow_bits = bits;
        self
    }
    pub const fn clobbering(mut self, clobbers: &'static [RegisterId]) -> Self {
        self.clobbers = clobbers;
        self
    }
    /// Attach a validated machine-readable fidelity declaration.
    pub const fn fidelity(mut self, fidelity: crate::SemanticFidelity) -> Self {
        self.fidelity = fidelity;
        self
    }

    /// Attach an adapter-facing recompilation contract.
    pub const fn recompilation(mut self, disposition: crate::RecompilationDisposition) -> Self {
        self.recompilation = disposition;
        self
    }
    /// Attach a micro-op [`SemProgram`](crate::vm::SemProgram) — the data path
    /// that overrides the pattern/native-provider path for this entry.
    pub const fn program(mut self, prog: &'static crate::vm::SemProgram) -> Self {
        self.program = Some(prog);
        self
    }

    /// A `NOP` entry.
    pub const fn nop(mnemonic: &'static str) -> Self {
        SemEntry::sem(mnemonic, Pattern::Nop, OpKind::None, FlagBehavior::None)
    }

    /// An L3 procedural entry — lifted by the architecture's native provider.
    pub const fn native(mnemonic: &'static str) -> Self {
        SemEntry::sem(mnemonic, Pattern::Native, OpKind::None, FlagBehavior::None)
    }

    /// A form-preservation boundary. An adapter that cannot retain the original
    /// decoded form must reject it rather than turn it into a pure no-op. The
    /// row lifts only through an `@preserve_form` program.
    pub const fn preserve_form(mnemonic: &'static str) -> Self {
        SemEntry::sem(mnemonic, Pattern::Opaque, OpKind::None, FlagBehavior::None)
            .recompilation(crate::RecompilationDisposition::PreserveForm)
    }

    /// An opaque system entry with a clobber set. It lifts only through an
    /// authored program; without one, dispatch refuses it.
    pub const fn sys(mnemonic: &'static str, clobbers: &'static [RegisterId]) -> Self {
        SemEntry::sem(mnemonic, Pattern::Opaque, OpKind::None, FlagBehavior::None)
            .clobbering(clobbers)
    }
}

/// A dense index into a [`SemEntry`] table (the discriminant of the decoder's
/// mnemonic enum, resolved at build time).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SemIndex(u16);

impl SemIndex {
    pub const fn new(index: u16) -> Self {
        Self(index)
    }

    pub const fn get(self) -> u16 {
        self.0
    }
}

/// Look up an entry by index; `None` when out of range (unmodeled mnemonic).
pub fn lookup(table: &'static [SemEntry], idx: SemIndex) -> Option<&'static SemEntry> {
    table.get(idx.0 as usize)
}

/// Resolve a semantic-table row without collapsing an out-of-range index into
/// an untyped `None`.
pub fn lookup_checked(
    table: &'static [SemEntry],
    idx: SemIndex,
) -> Result<&'static SemEntry, LiftError> {
    lookup(table, idx).ok_or_else(|| {
        LiftError::unsupported(
            format!("<semantic-index:{}>", idx.0),
            UnsupportedSemanticsReason::MissingTableEntry,
        )
    })
}

/// Lift one instruction through its semantic entry.
///
/// This is a fallible trust boundary: the decoded instruction is snapshotted
/// and validated before any emitter method is called, and malformed semantic
/// programs return typed diagnostics rather than panicking.
pub fn dispatch<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    dispatch_checked(ctx, insn, entry)
}

/// Explicitly named checked alias of [`dispatch`].
pub fn dispatch_checked<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    dispatch_with_limits(ctx, insn, entry, &ResourceLimits::STANDARD)
}

/// Checked dispatch under caller-selected resource limits: run the entry's
/// micro-op program, or refuse the row before any emitter mutation.
pub fn dispatch_with_limits<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let insn = ValidatedInsn::new(ctx.arch, ctx.mode, &ctx.profile, insn, limits)?;
    insn.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
    entry
        .fidelity
        .validate()
        .map_err(crate::ControlValidationError::from)?;
    if let Some(prog) = entry.program {
        return crate::vm::run_with_limits(prog, ctx, &insn, entry, limits);
    }
    let reason = match entry.pattern {
        Pattern::Native => UnsupportedSemanticsReason::NativeProviderUnavailable,
        _ => UnsupportedSemanticsReason::MissingProgram,
    };
    Err(LiftError::unsupported(entry.mnemonic, reason))
}
