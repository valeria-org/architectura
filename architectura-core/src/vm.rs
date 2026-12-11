//! # The micro-op VM — instruction semantics as pure data
//!
//! A [`SemProgram`] is a short list of typed [`MicroOp`]s over a value-slot
//! array. [`run`] interprets one by calling the *exact same* [`LiftCtx`] /
//! [`IrEmitter`] methods the hand-written L1/L2 patterns and L3 handlers call —
//! so a program **emits** (neutral RTL, LLVM, or a recorded action stream), it
//! does not compute concrete numbers. The program is `const` data today and a
//! serialized blob for custom architectures; an entire ISA becomes a manifest +
//! a mnemonic→program table, both Rust-free.
//!
//! This defines the core op set + the indexed
//! [`MicroOpRef::EmitFlags`]/[`MicroOpRef::EvalCond`] macro-ops +
//! [`MicroOpRef::TrapIf`] (guarded faults) + multi-output
//! [`MicroOpRef::OpaqueIntrinsic`] +
//! scoped [`MicroOpRef::Choice`] + emit-time [`MicroOpRef::StaticIf`]/[`MicroOpRef::Unroll`].
//! It covers x86-64 and AArch64 completely; VLOOP / LL-SC / FP-rounding /
//! delay-slots are additive extensions (see the Architectura Book).
//!
//! The control-flow rule is unchanged from the base design: the VM **never emits
//! target-IR branches**. Runtime value choice → [`MicroOpRef::Select`]; emit-time
//! choice → [`MicroOpRef::StaticIf`]; fixed repetition → [`MicroOpRef::Unroll`];
//! genuine transfers → [`MicroOpRef::Return`] a [`crate::control::ControlEffect`]. The one guarded
//! exception is [`MicroOpRef::TrapIf`].

use smallvec::SmallVec;
use std::collections::{BTreeMap, HashSet};

use crate::choice::{ChoiceRequestRef, ChoiceTemplateRef};
use crate::cond::Cond;
use crate::control::{
    ControlCaseConstant, ControlDelayPlan, ControlLink, ControlLinkValue, ControlSchedule,
    ControlTarget, ControlTransfer, ControlTrap, DecodeTransitionIntent, DelaySlotCommitPolicy,
    LinkTiming, SemanticControl, StaticRepeat, Target, TrapImmediate, TrapImmediateRole,
    TrapImmediateSource, TrapPayload, UnresolvedControlReason, UnresolvedControlTarget,
};
use crate::ctx::LiftCtx;
use crate::decoder::InsnView;
use crate::emitter::IrEmitter;
use crate::fault::FaultKindRef;
use crate::flags::{ArithKind, Flag, FlagDemand};
use crate::form::FormRegisterWriteExtension;
use crate::lift::{BackendCapabilityError, LiftError, ValidatedInsn};

use crate::limits::{checked_cost, ResourceKind, ResourceLimits};
use crate::memory::{
    AtomicAccess, Atomicity, CompareExchangeFailureOrdering, FenceRequest, MemoryEventContract,
    MemoryEventDescriptor, MemoryEventInputs, MemoryEventKind, MemoryOrdering, ReservationAction,
};
use crate::opaque::OpaqueIntrinsicTemplateRef;
use crate::operand::OperandView;
use crate::ops::{BinOp, CmpOp, FpCmp, FpOp, FpUnOp, ReduceKind, UnOp};
use crate::provenance::{
    PcDerivedConstantOrigin, ProgramCounterBase, ProgramCounterDependencies, SemanticOperandRole,
    SemanticOperandSite, SemanticPathElement, SemanticProgramIdentityRef, SemanticSite,
    SemanticSiteRef, SemanticSiteRefinement,
};
use crate::register::{RegisterDesc, RegisterId, RegisterRole};
use crate::segmentation::SegmentAccess;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[path = "vm_cursor.rs"]
mod cursor;
pub use cursor::{CursorStep, OpaqueRequest, ProgramCursor};

/// An index into a program's value-slot array.
pub type Slot = u16;

/// Structural provenance segment used when a CFG driver instantiates one
/// static repeat subprogram from a parent instruction terminal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RepeatProgramPart {
    Body,
    Latch,
}

impl RepeatProgramPart {
    const fn path_element(self) -> SemanticPathElement {
        match self {
            Self::Body => SemanticPathElement::RepBody,
            Self::Latch => SemanticPathElement::RepLatch,
        }
    }
}

/// An **emit-time** integer: a build-time constant resolved against the decoded
/// instruction when the program runs. Widths, shift amounts, and mask positions
/// are `ImmExpr`s, so one program serves every operand width of a mnemonic.
///
/// Recursion uses `&'static` (const-constructible, `Copy`); the custom-arch
/// deserialize path uses an owned mirror, exactly as [`SemEntry`](crate::SemEntry)
/// derives only `Serialize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub enum ImmExprRef<'a> {
    /// A literal.
    Lit(i64),
    /// The instruction's dominant operand width (`operand_width()`).
    DstWidth,
    /// Twice the dominant width (`DIV` intermediate).
    DstWidthX2,
    /// Half the dominant width.
    HalfDst,
    /// The natural width of operand `i`.
    OperandWidth(u8),
    /// The full vector width of operand `i` after embedded broadcast expansion
    /// (`InsnView::operand_vector_bits(i)`), falling back to `OperandWidth(i)`.
    OperandVectorWidth(u8),
    /// The immediate *value* encoded in operand `i` (`UBFX`/`BFI`/`CCMP` fields).
    ImmOfOperand(u8),
    /// The lossless encoded identity of a system-register operand. Unlike
    /// [`ImmExprRef::ImmOfOperand`], this accepts only
    /// [`OperandView::SystemRegister`] and never reads the selected state.
    SystemRegisterSelectorOfOperand(u8),
    /// The register **number** (`cid`) of operand `i`, or 0 if not a register.
    /// Lets a program recover a register index — e.g. x87 `ST(i)` = `OperandRegNum
    /// - ST_BASE`.
    OperandRegNum(u8),
    /// The SIMD element width in bits from [`InsnView::vector_shape`], or the
    /// dominant operand width for a scalar op (so a 1-lane fallback is exact).
    ElemBits,
    /// The SIMD lane count from [`InsnView::vector_shape`], or `1` for scalar.
    LaneCount,
    /// The lane index of an element-indexed operand `i` (`Vn.S[2]`→`2`), else `0`.
    OperandLane(u8),
    /// The element width of an element-indexed operand `i` (`Vn.S[2]`→`32`), else `0`.
    OperandLaneBits(u8),
    /// The left-shift applied to operand `i` (`MOVK`'s `LSL #16`), else `0`.
    OperandShift(u8),
    /// The index *scale* of memory operand `i` (`[base+idx*4]`→`4`), else `1`.
    MemScale(u8),
    /// The signed displacement of memory operand `i`, else `0`.
    MemDisp(u8),
    /// The bit-width of memory operand `i`'s *vector index register* (`vm64y`→256,
    /// `vm64x`→128), else `0`. Distinguishes an AVX2 gather's element count when the
    /// destination width alone can't (`VPGATHERQD` writes an xmm dest from a 128- or
    /// 256-bit index register). Pairs with [`MicroOpRef::MemIndex`].
    MemIndexWidth(u8),
    /// The current [`MicroOpRef::Unroll`]/[`MicroOpRef::VLoop`] lane index.
    Lane,
    /// This instruction's own virtual address (PC-relative branch targets).
    InsnAddr,
    /// The virtual address of the next instruction (fall-through / PC bias).
    NextAddr,
    /// `entry.narrow_bits` — the fixed source width for `LoadExtend` (`LDRB`).
    EntryNarrowBits,
    /// The stack slot width / address width for the current CPU mode.
    StackWidth,
    /// The instruction's address width: the mode's, or the address size the
    /// instruction pins ([`InsnView::required_address_bits`]: string pointers,
    /// `LOOP`/`JrCXZ` counts). In a program that forms addresses from an
    /// operand's [`MicroOpRef::EffAddr`]/[`MicroOpRef::EffOffset`] and pins no
    /// address size, it is the width those values have
    /// ([`crate::memory_offset_bits`]), so offset arithmetic on them stays at
    /// their width. That differs from the mode's only for x86 `67` in 16-bit
    /// code, where it is 32.
    AddrWidth,
    /// The address size of the instruction's memory operand
    /// ([`crate::memory_address_size`]): 16, 32 or 64, the width its effective
    /// address is formed and wraps at; [`Self::AddrWidth`] for an instruction
    /// with no general-register-addressed memory operand. x86 `BT m, r` forms
    /// the bit-string word's offset at this size.
    AddressSize,
    Add(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    Sub(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    Mul(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    Shl(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    /// Right shift (`a >> b`) — e.g. byte size = `Shr(DstWidth, Lit(3))`.
    Shr(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    /// Bitwise and (`a & b`) — e.g. a shuffle lane `And(Shr(imm,2*Lane), Lit(3))`.
    And(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    /// Bitwise xor (`a ^ b`) — e.g. `REV` reverses a lane group via `Lane ^ (epc-1)`.
    Xor(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    /// Integer division (`a / b`, 0 if `b == 0`) — e.g. elements-per-container
    /// `Div(Lit(64), ElemBits)` for `REV64`.
    Div(&'a ImmExprRef<'a>, &'a ImmExprRef<'a>),
    /// `(1 << n) - 1` — a low-bit mask of width `n`.
    Mask(&'a ImmExprRef<'a>),
    /// The instruction's embedded static-rounding decorator as a 3-bit
    /// selector ([`embedded_rounding_selector`]): bits `[1:0]` name the mode
    /// (0 nearest-even, 1 toward −∞, 2 toward +∞, 3 toward zero — the encoding
    /// [`RoundSrc::Operand`] decodes and x86 `EVEX.RC` carries) and `4` means
    /// no decorator, so the dynamic control register rounds. This is how a
    /// program hands the encoded rounding control to an opaque intrinsic
    /// input (`OpaqueInputRole::RoundingControl`); FP micro-ops take it
    /// through [`RoundSrc::Embedded`] instead.
    EmbeddedRounding,
    /// The amount of the shifted-register modifier on operand `i`
    /// ([`InsnView::operand_register_shift`]), or `0` when it has none.
    OperandRegisterShiftAmount(u8),
    /// The post-extension left shift of the extended-register modifier on
    /// operand `i` ([`InsnView::operand_register_extension`]), or `0` when it
    /// has none.
    OperandRegisterExtendAmount(u8),
    /// The raw 32-bit instruction word: the first four bytes of
    /// [`InsnView::encoding`] read little-endian (an A64 instruction word).
    /// The verifier rejects a view that does not retain its encoding.
    InsnWord,
    /// The width of a guest (linear) data address in this lift
    /// ([`crate::LiftCtx::guest_address_bits`]): the mode's address width,
    /// widened to 32 bits in a mode with segmentation semantics.
    GuestAddrWidth,
    /// The x87 FPU opcode (FOP) of this instruction: `((escape & 7) << 8) |
    /// modrm`, read from [`InsnView::encoding`] after skipping legacy
    /// prefixes (and REX in 64-bit mode). The verifier rejects a view whose
    /// encoding is absent or is not an x87 escape.
    X86FpuOpcode,
    /// The segment register of memory operand `i` as `0..=5` (`ES`, `CS`,
    /// `SS`, `DS`, `FS`, `GS`): its override, else `DS` (3), and `DS` for a
    /// non-memory operand.
    MemSegment(u8),
    /// The lane index of an *enclosing* [`MicroOpRef::Unroll`]/
    /// [`MicroOpRef::VLoop`]: `OuterLane(1)` is the lane of the loop directly
    /// around the innermost one (whose own index is [`Self::Lane`]),
    /// `OuterLane(2)` the one around that, and so on. The verifier rejects a
    /// depth of `0` or one that names no enclosing loop.
    OuterLane(u8),
}

/// Emit-time expression embedded in a statically authored program.
pub type ImmExpr = ImmExprRef<'static>;

/// A register a program names directly.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum RegRef {
    /// A directly named architectural register (`RAX`, `NZCV`, an MSR).
    Named(RegisterId),
    /// An indexed register bank (x87 `ST(i)`, SPARC window). The `index` slot
    /// holds a runtime bank offset `0..count`; a read lowers to a `SELECT`-tree
    /// gather over the `count` physical registers `base.cid + 0..count`, a write
    /// to a per-register `SELECT`-RMW (proposal §6.2). `index` is `index_bits`
    /// wide (for the `index == k` comparisons).
    Indexed {
        base: RegisterId,
        index: Slot,
        count: u16,
        index_bits: u16,
    },
    /// A register selected by an explicit decoded instruction operand.  Unlike
    /// `WriteOp`, this form carries the exact parent-register contract needed
    /// when the decoded register is narrower than its architectural parent.
    DecodedOperand {
        operand: u8,
        parent_bits: u16,
        extension: FormRegisterWriteExtension,
    },
    /// The architecture's stack pointer (`RSP`/`SP`), from the manifest — lets
    /// `Push`/`Pop` templates be arch-generic.
    StackPointer,
    /// One register of a bank re-based from a decoded operand's register
    /// number: operand `operand` names a register with `cid` in `[from_cid,
    /// from_cid + count)` (same architecture and role as `base`, offset 0),
    /// and the access goes to exactly one register,
    /// `base.cid + ((cid - from_cid) ^ xor)`. x86 `MMn` decodes as its own
    /// register number but is stored in the x87 physical register `R(n)`
    /// (Cyrix EMMI's partner register is `R(n ^ 1)`). The verifier rejects an
    /// instruction whose operand is not such a register.
    RebasedOperand {
        operand: u8,
        base: RegisterId,
        from_cid: u32,
        count: u16,
        xor: u16,
    },
    /// A directly named register whose write is a plain register write: no
    /// stack-pointer segment-size merge and no flag-demand suppression. Reads
    /// are those of [`Self::Named`]. x86 task switches load `ESP` whole.
    Raw(RegisterId),
}

/// Where a condition predicate comes from.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum CondSrc {
    Lit(Cond),
    /// The instruction's own predicate (ARM `B.cond`, `CSEL` cond field).
    InsnPredicate,
    /// A condition-code operand (`CCMP #cond`).
    Operand(u8),
}

/// An **emit-time** predicate over the decoded instruction — the guard of a
/// [`MicroOpRef::StaticIf`]. Chooses which body to *emit*; nothing runtime.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum BuildPred {
    /// The dominant operand width equals `n` (8-bit `DIV`/`MUL` special form).
    DstWidthEq(u16),
    DstWidthNe(u16),
    /// The dominant operand width is `>= n` / `<= n`.
    DstWidthGe(u16),
    DstWidthLe(u16),
    /// Operand `i` is a memory reference.
    OperandIsMemory(u8),
    /// Operand `i` is an immediate.
    OperandIsImmediate(u8),
    /// Operand `i` is an architecture-qualified system-register selector.
    OperandIsSystemRegister(u8),
    /// Operand `i` is an immediate equal to 0 (e.g. `EXTR`/shift-by-0 forms).
    OperandImmZero(u8),
    /// Bit `bit` of operand `op`'s immediate value is set — emit-time specialization
    /// on an imm8 control byte (`PCMPxSTR` aggregation/polarity/output, `ROUND`
    /// mode, `CMPPS` predicate). `false` if operand `op` is not an immediate.
    OperandImmBit {
        op: u8,
        bit: u16,
    },
    /// Operand `i` is a register.
    OperandIsRegister(u8),
    /// Operand `op` names this architecture-qualified register identity. Width
    /// is ignored so aliases such as WZR/XZR select the same static arm.
    OperandRegisterIs {
        op: u8,
        id: RegisterId,
    },
    /// The decoded memory operand uses this architectural base register.
    MemoryBaseIs {
        op: u8,
        id: RegisterId,
    },
    /// Operand names a register in `[first.cid, first.cid + count)` with the
    /// same architecture, role, and slice offset. Width aliases are ignored.
    OperandRegisterInRange {
        op: u8,
        first: RegisterId,
        count: u32,
    },
    /// The memory operand has writeback and its base names the same register
    /// identity as the register operand, including architecture/role/offset.
    WritebackOverlapsRegister {
        register: u8,
        memory: u8,
    },
    /// Operand `op`'s width is at least `n` bits — distinguishes forms that share a
    /// mnemonic but differ by which operand is the wide one (`MOVD xmm, r/m32` vs
    /// `MOVD r/m32, xmm`; the xmm side is ≥128 bits).
    OperandWidthGe {
        op: u8,
        n: u16,
    },
    /// The instruction has at least `n` operands.
    OperandCountGe(u8),
    /// The instruction carries a condition predicate.
    HasPredicate,
    /// The instruction carries a `REP`/`REPNE` string-repeat prefix.
    HasRepPrefix,
    /// The instruction carries a `REPNE`/`REPNZ` prefix.
    HasRepNePrefix,
    /// The instruction has a SIMD arrangement ([`InsnView::vector_shape`] is
    /// `Some`) — i.e. a packed vector form rather than a scalar one. Lets a
    /// shared mnemonic (`ADD`) branch between its scalar and per-lane bodies.
    IsVector,
    /// The current [`MicroOpRef::Unroll`]/[`MicroOpRef::VLoop`] lane index is even —
    /// an emit-time split for two-source interleaves (`ZIP`/`TRN`: even lanes
    /// come from `Vn`, odd from `Vm`).
    LaneEven,
    /// Operand `i` is element-indexed (`Vn.S[2]`) — [`InsnView::operand_lane`] is
    /// `Some`. Distinguishes `DUP`/`INS` element forms from their general (GP-reg)
    /// forms.
    OperandHasLane(u8),
    /// The AVX-512 embedded-broadcast decorator is present ([`InsnView::
    /// is_broadcast`]) — the memory source is one element splat to all lanes.
    HasBroadcast,
    /// An AVX-512 embedded static-rounding decorator (`{rn-sae}`/…) is present
    /// ([`InsnView::embedded_rounding`]) — the FP op rounds statically, not by
    /// `MXCSR`, and suppresses exceptions (SAE).
    HasEmbeddedRounding,
    /// This encoding suppresses floating-point exceptions, so the operation
    /// raises nothing and leaves the status register alone.
    ///
    /// True for the EVEX `{sae}` decorator ([`InsnView::suppresses_all_exceptions`])
    /// *and* for EVEX `{er}`, because EVEX.b static rounding implies SAE — the two
    /// decorators are spelled separately but a program asking "does this raise"
    /// wants one answer, not a disjunction it has to remember to write. An MVEX
    /// static rounding does not imply SAE; there only `SSS[2]` suppresses
    /// ([`suppresses_all_exceptions`]).
    SuppressAllExceptions,
    /// The EVEX write-mask carries the zeroing `{z}` decorator (rather than merge)
    /// — [`InsnView::write_mask`]`().zeroing`. For the rare op whose masking is not
    /// a plain per-lane blend (`VPCOMPRESS` register form, whose write split point
    /// is runtime), this picks the masked-off fallback (0 vs old destination).
    MaskZeroing,
    /// The instruction carries an EVEX write-mask decorator.
    HasWriteMask,
    /// The execution mode is 64-bit ([`InsnView::mode_addr_bits`] is 64) — x86
    /// long mode, AArch64 A64. The one place mode legitimately reaches a
    /// program: an instruction whose *architectural* effect set differs by mode
    /// (`VZEROUPPER`/`VZEROALL` touch `ymm0-15` in 64-bit mode and `ymm0-7`
    /// otherwise, where the upper eight registers do not exist). Everything
    /// mode-dependent that is merely a *width* — addresses, the stack, the PC —
    /// stays in the mode profile the shared helpers read, never here.
    LongMode,
    /// The execution mode has 16-bit defaults ([`InsnView::mode_addr_bits`]
    /// is 16) — the x86 lift mode that hosts real-address, 16-bit protected
    /// and virtual-8086 code. Only there can the processor be in real-address
    /// or virtual-8086 mode (a 32-bit default code segment implies CR0.PE = 1
    /// and EFLAGS.VM = 0), so only there does a program read the CR0/EFLAGS
    /// state that tells those modes apart.
    LegacyMode16,
    /// The decoded instruction predicate ([`InsnView::predicate`]) is exactly
    /// this condition. False for an instruction without a predicate. This is
    /// how one program selects a per-condition primitive whose condition must
    /// be static — the condition of an atomic [`AtomicOp::CompareAdd`]
    /// (`CMPccXADD`) cannot be a runtime value, because the event itself
    /// evaluates it against the memory it reads.
    ///
    /// [`AtomicOp::CompareAdd`]: crate::AtomicOp::CompareAdd
    PredicateIs(Cond),
    /// A Knights Corner MVEX decorator test over [`InsnView::mvex`]: the
    /// `MVEX.SSS` swizzle/conversion, the eviction hint, or the literal SAE bit.
    /// False for every non-MVEX view.
    Mvex(MvexPred),
    /// `entry.carry_in` — the instruction folds in the carry flag (`ADC`/`SBB`).
    EntryCarryIn,
    /// `entry.op` is an extend (`Sext`/`Zext`) rather than a unary op.
    EntryIsExtend,
    /// `entry.narrow_bits` is set (a fixed narrow source width).
    EntryHasNarrow,
    /// Operand is memory with a pre/post-index base writeback. This tests
    /// decoded form metadata, independently of register overlap.
    OperandHasWriteback(u8),
    /// Compare architecture-qualified decoded register identities, ignoring
    /// width aliases. Non-register operands do not compare equal.
    OperandsSameRegister {
        left: u8,
        right: u8,
    },
    /// SIMD element width, or dominant scalar width when no vector shape exists.
    ElemBitsEq(u16),
    /// Operand `op` carries a shifted-register modifier of exactly `kind`
    /// ([`InsnView::operand_register_shift`]). False without one.
    OperandRegisterShiftIs {
        op: u8,
        kind: crate::decoder::RegisterShiftKind,
    },
    /// Operand `op` carries an extended-register modifier of exactly `kind`
    /// ([`InsnView::operand_register_extension`]). False without one.
    OperandRegisterExtendIs {
        op: u8,
        kind: crate::decoder::RegisterExtendKind,
    },
}

/// The decorator a [`BuildPred::Mvex`] tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MvexPred {
    /// The `MVEX.SSS` selector is exactly this swizzle/conversion.
    Transform(crate::decoder::MvexTransform),
    /// The memory operand carries the `MVEX.EH` eviction hint.
    EvictionHint,
    /// The register form's static-rounding override also suppresses all
    /// exceptions (`{rn-sae}`, `{sae}`, …), as opposed to `{rn}` alone.
    SuppressAllExceptions,
}

impl MvexPred {
    /// Evaluate this test against one instruction view.
    pub fn holds(self, insn: &dyn InsnView) -> bool {
        insn.mvex().is_some_and(|mvex| match self {
            Self::Transform(transform) => mvex.transform == Some(transform),
            Self::EvictionHint => mvex.eviction_hint,
            Self::SuppressAllExceptions => mvex.suppress_all_exceptions,
        })
    }
}

/// A control-transfer destination named by a program.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[non_exhaustive]
pub enum TargetSpecRef<'a> {
    /// An absolute virtual address computed from an [`ImmExpr`] (a PC-relative
    /// branch is `Direct(Add(NextAddr, Lit(off)))`).
    Direct(ImmExprRef<'a>),
    /// An indirect target: a value computed into a slot (register/memory branch).
    Indirect(Slot),
    /// Same as [`TargetSpecRef::Direct`] but the target selects a new CPU mode
    /// (ARM/Thumb interworking, far jumps) — resolved by the driver.
    DirectMode(ImmExprRef<'a>, crate::control::ModeSwitch),
    /// Same as [`TargetSpecRef::Indirect`] but the target selects a CPU mode
    /// known only at run time (x86 far transfers, whose mode follows the code
    /// segment descriptor the selector names) — resolved by the driver.
    IndirectMode(Slot, crate::control::ModeSwitch),
}

/// Control target embedded in a statically authored program.
pub type TargetSpec = TargetSpecRef<'static>;

/// The memory contract an instruction states for one access, where the
/// address space's defaults are not the whole truth: which space, whether
/// the access is volatile, and its ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MemoryContractSpec {
    pub space: crate::AddrSpace,
    pub volatility: crate::MemoryVolatility,
    pub ordering: crate::MemoryOrdering,
    /// Ordered accesses must retain their atomicity contract: an unconditional
    /// guarantee or an explicit guest policy that resolves it from guest state.
    pub atomicity: crate::Atomicity,
    #[cfg_attr(feature = "serde", serde(default))]
    pub privilege: crate::MemoryPrivilegePolicy,
}

impl MemoryContractSpec {
    /// Validate the fields that do not depend on decoded widths or guest state.
    pub fn validate(self) -> Result<(), crate::MemoryValidationError> {
        let mut request =
            crate::MemoryAccessRequest::new(self.space, 64, 8, 8, crate::MemoryEndian::Little);
        request.volatility = self.volatility;
        request.ordering = self.ordering;
        request.atomicity = self.atomicity;
        request.privilege = self.privilege;
        request.validate()
    }
    /// The request for `space` at `data_bits`, with this contract's volatility,
    /// ordering, atomicity, and guest permission regime applied.
    pub fn request<E: IrEmitter>(
        self,
        ctx: &LiftCtx<'_, E>,
        data_bits: u16,
    ) -> crate::MemoryAccessRequest {
        let mut request = ctx.explicit_memory_request(self.space, data_bits);
        request.volatility = self.volatility;
        request.ordering = self.ordering;
        request.atomicity = self.atomicity;
        request.privilege = self.privilege;
        request
            .validated()
            .unwrap_or_else(|error| panic!("invalid contracted memory request: {error}"))
    }
}

/// Exact-width canonical switch case embedded in a semantic program.
///
/// Small constants remain inline; wider constants borrow exactly
/// `ceil(bits / 64)` little-endian limbs. Const constructors enforce the
/// representation invariant, while the verifier applies caller resource
/// limits before execution.
#[derive(Clone, Copy, Debug)]
pub struct ControlCaseSpecRef<'a> {
    value: ControlCaseValueRef<'a>,
    target: ImmExprRef<'a>,
}

#[cfg(feature = "serde")]
impl serde::Serialize for ControlCaseSpecRef<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        struct ValueWire<'a>(ControlCaseValueRef<'a>);
        struct LimbsWire<'a>(ControlCaseValueRef<'a>);

        impl serde::Serialize for ValueWire<'_> {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                use serde::ser::SerializeStruct;
                let mut wire = serializer.serialize_struct("ControlCaseConstant", 2)?;
                let bits = match self.0 {
                    ControlCaseValueRef::Inline { bits, .. }
                    | ControlCaseValueRef::Limbs { bits, .. } => bits,
                };
                wire.serialize_field("bits", &bits)?;
                wire.serialize_field("limbs", &LimbsWire(self.0))?;
                wire.end()
            }
        }

        impl serde::Serialize for LimbsWire<'_> {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                use serde::ser::SerializeSeq;
                let bits = match self.0 {
                    ControlCaseValueRef::Inline { bits, .. }
                    | ControlCaseValueRef::Limbs { bits, .. } => bits,
                };
                let count = usize::from(bits).div_ceil(64);
                let mut sequence = serializer.serialize_seq(Some(count))?;
                match self.0 {
                    ControlCaseValueRef::Inline { value, .. } => {
                        sequence.serialize_element(&value)?;
                        for _ in 1..count {
                            sequence.serialize_element(&0_u64)?;
                        }
                    }
                    ControlCaseValueRef::Limbs { limbs, .. } => {
                        for limb in limbs {
                            sequence.serialize_element(limb)?;
                        }
                    }
                }
                sequence.end()
            }
        }

        let mut wire = serializer.serialize_struct("ControlCaseSpecRef", 2)?;
        wire.serialize_field("value", &ValueWire(self.value))?;
        wire.serialize_field("target", &self.target)?;
        wire.end()
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
enum ControlCaseValueRef<'a> {
    Inline { bits: u16, value: u64 },
    Limbs { bits: u16, limbs: &'a [u64] },
}

impl<'a> ControlCaseSpecRef<'a> {
    pub const fn u64(value: u64, bits: u16, target: ImmExprRef<'a>) -> Self {
        assert!(bits >= 1 && bits <= ControlCaseConstant::MAX_BITS);
        assert!(bits >= 64 || value < (1_u64 << bits));
        Self {
            value: ControlCaseValueRef::Inline { bits, value },
            target,
        }
    }

    pub const fn limbs(bits: u16, limbs: &'a [u64], target: ImmExprRef<'a>) -> Self {
        assert!(bits >= 1 && bits <= ControlCaseConstant::MAX_BITS);
        let count = (bits as usize).div_ceil(64);
        assert!(limbs.len() == count);
        if !bits.is_multiple_of(64) {
            let mask = (1_u64 << (bits % 64)) - 1;
            assert!(limbs[count - 1] & !mask == 0);
        }
        Self {
            value: ControlCaseValueRef::Limbs { bits, limbs },
            target,
        }
    }

    pub const fn bits(self) -> u16 {
        match self.value {
            ControlCaseValueRef::Inline { bits, .. } | ControlCaseValueRef::Limbs { bits, .. } => {
                bits
            }
        }
    }

    pub const fn target(self) -> ImmExprRef<'a> {
        self.target
    }

    /// The case constant as little-endian 64-bit limbs, exactly
    /// `ceil(bits / 64)` of them. This is the representation a code
    /// generator needs to spell the case back out.
    pub fn value_limbs(self) -> Vec<u64> {
        match self.value {
            ControlCaseValueRef::Inline { value, .. } => vec![value],
            ControlCaseValueRef::Limbs { limbs, .. } => limbs.to_vec(),
        }
    }

    pub fn materialize(
        self,
        limits: &ResourceLimits,
    ) -> Result<ControlCaseConstant, crate::ControlValidationError> {
        match self.value {
            ControlCaseValueRef::Inline { bits, value } => {
                ControlCaseConstant::try_u64(value, bits, limits)
            }
            ControlCaseValueRef::Limbs { bits, limbs } => {
                ControlCaseConstant::try_new(bits, limbs, limits)
            }
        }
    }
}

/// Exact-width case embedded in a statically authored program.
pub type ControlCaseSpec = ControlCaseSpecRef<'static>;

/// Authored source of a terminal trap payload.
///
/// This is deliberately limited to architectural trap immediates. It records
/// whether the value is implicit in the instruction or comes from an encoded
/// operand without attempting to model exception-table dispatch, privilege
/// checks, stack frames, or any other architecture/OS entry mechanism.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum TrapPayloadSpec {
    /// The trap carries no architectural immediate.
    #[default]
    None,
    /// A fixed immediate implied by the instruction encoding.
    Implicit {
        role: TrapImmediateRole,
        value: u64,
        bits: u16,
    },
    /// The immediate is read exactly from decoded operand `operand`.
    EncodedOperand {
        role: TrapImmediateRole,
        operand: u8,
        bits: u16,
    },
}

impl TrapPayloadSpec {
    pub const fn implicit(role: TrapImmediateRole, value: u64, bits: u16) -> Self {
        Self::Implicit { role, value, bits }
    }

    pub const fn encoded_operand(role: TrapImmediateRole, operand: u8, bits: u16) -> Self {
        Self::EncodedOperand {
            role,
            operand,
            bits,
        }
    }

    pub const fn implicit_vector(value: u64) -> Self {
        Self::implicit(TrapImmediateRole::Vector, value, 8)
    }

    pub const fn encoded_vector(operand: u8) -> Self {
        Self::encoded_operand(TrapImmediateRole::Vector, operand, 8)
    }
}

/// The terminal control effect a program returns.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[non_exhaustive]
pub enum EffectSpecRef<'a> {
    /// Continue to the next instruction (a PC-operand write upgrades this to an
    /// indirect jump, mirroring the pattern handlers' `finish`).
    FallThrough,
    /// Leave the routine on a trap (`UD2`, `INT`, `BRK`, `SVC`).
    Trap {
        kind: FaultKindRef<'a>,
        payload: TrapPayloadSpec,
    },
    /// Trap when the 1-bit `cond` slot is true; otherwise continue to the next
    /// instruction. This describes architectural conditional traps such as
    /// x86 `INTO`, not an emitter-side guarded data operation.
    ConditionalTrap {
        cond: Slot,
        kind: FaultKindRef<'a>,
        payload: TrapPayloadSpec,
    },
    /// Unconditional transfer.
    Jump(TargetSpecRef<'a>),
    /// Conditional transfer on a 1-bit `cond` slot, with optional delay-slot
    /// metadata (MIPS/SPARC; `0`/[`crate::control::AnnulRule::None`] otherwise). Fall-through is
    /// the instruction's `next_address()`.
    Branch {
        cond: Slot,
        taken: TargetSpecRef<'a>,
        delay_slots: u8,
        annul: crate::control::AnnulRule,
    },
    /// Call: transfer to `target`. `link` is the initialized value slot consumed
    /// by exactly one authored architectural write on every path to this
    /// terminal; the verifier binds that write to the control metadata.
    Call {
        target: TargetSpecRef<'a>,
        link: Slot,
        timing: LinkTiming,
    },
    /// Return; `Some(slot)` is the computed return address (ARM64 `X30`), `None`
    /// when it is popped from the stack (x86 `RET`).
    Ret(Option<Slot>),
    /// Return to the computed address in `slot`, landing in the CPU mode named
    /// by the [`ModeSwitch`](crate::control::ModeSwitch) (x86 far `RET`, whose
    /// popped selector names the code segment and therefore the mode).
    RetMode(Slot, crate::control::ModeSwitch),
    /// A driver-instantiated runtime loop (`REP` strings): while `cond` holds,
    /// re-run `body`.
    Rep {
        cond: Slot,
        body: &'a SemProgramRef<'a>,
        latch: &'a SemProgramRef<'a>,
    },
    /// Return the post-iteration predicate of a driver-instantiated loop.
    LoopLatch { cond: Slot },
    /// A jump table: `value` selects among `cases` (`(match_value, target VA)`),
    /// else `default`. Target VAs are emit-time [`ImmExpr`]s.
    Switch {
        value: Slot,
        cases: &'a [ControlCaseSpecRef<'a>],
        default: ImmExprRef<'a>,
    },
    /// Execution stops here and nothing follows: the machine halts (EVM
    /// `STOP`/`RETURN` end the message call), waits, or cannot architecturally
    /// reach this point.
    Stop(crate::ControlStopReason),
    /// Call whose architectural link is the next instruction's address,
    /// recorded as [`ControlLinkValue::NextInstruction`]: no authored link
    /// write is bound to it (x86 CALL saves the return address through its own
    /// stack stores, or not at all on paths that do not push). The return
    /// continuation is the next instruction, as for [`Self::Call`].
    CallNextInstruction {
        target: TargetSpecRef<'a>,
        timing: LinkTiming,
    },
}

/// Terminal effect embedded in a statically authored program.
pub type EffectSpec = EffectSpecRef<'static>;

/// Where a floating-point rounding mode comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RoundSrc {
    /// A per-instruction static override.
    Static(crate::ops::RoundMode),
    /// The architectural floating-point control register (MXCSR/FPCR/`frm`/x87
    /// FPCW) — the value is runtime, so this resolves to
    /// [`crate::ops::RoundMode::Dynamic`].
    ///
    /// The register is named whole: no field is extracted here, and the
    /// program's recorded effects carry a read of the entire register. The
    /// operation's contract is therefore "produce the result this control
    /// register directs", which for x87 FPCW is rounding per RC *and*
    /// significand narrowing per PC. Consumers that resolve the mode must read
    /// the register this names, since [`crate::ops::RoundMode::Dynamic`] alone
    /// no longer says which one it was.
    ControlReg(RegisterId),
    /// A rounding field encoded in operand `i` (an immediate 0..3 → IEEE modes).
    Operand(u8),
    /// The AVX-512 embedded static-rounding decorator (`{rn-sae}`/…) attached to
    /// the instruction; resolves via [`InsnView::embedded_rounding`], falling back
    /// to [`crate::ops::RoundMode::Dynamic`] when absent.
    Embedded,
    /// Embedded static rounding (`{er}`) combined with an architectural FP
    /// control register (such as x86 `MXCSR`) whose non-rounding mode bits
    /// (`DAZ`/`FTZ`) still govern the operation. Resolves rounding via
    /// [`InsnView::embedded_rounding`] and records a read of the control
    /// register in effect summaries and IR capture.
    EmbeddedWithControlReg(RegisterId),
}

/// Where an atomic event obtains its guest-memory ordering.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum MemoryOrderingSource {
    Explicit(MemoryOrdering),
    Instruction,
}

/// Static event metadata shared by RMW, compare-exchange, and LL/SC micro-ops.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AtomicEventSpec {
    pub memory_operand: u8,
    /// Guest permission regime, independent of atomic ordering.
    #[cfg_attr(
        feature = "serde",
        serde(
            default = "atomic_current_privilege",
            skip_serializing_if = "atomic_is_current_privilege"
        )
    )]
    pub privilege: crate::MemoryPrivilegePolicy,
    pub ordering: MemoryOrderingSource,
    pub access: AtomicAccess,
    pub reservation: ReservationAction,
}

#[cfg(feature = "serde")]
fn atomic_current_privilege() -> crate::MemoryPrivilegePolicy {
    crate::MemoryPrivilegePolicy::Current
}
#[cfg(feature = "serde")]
fn atomic_is_current_privilege(p: &crate::MemoryPrivilegePolicy) -> bool {
    *p == crate::MemoryPrivilegePolicy::Current
}

impl AtomicEventSpec {
    pub const fn new(
        memory_operand: u8,
        ordering: MemoryOrderingSource,
        access: AtomicAccess,
        reservation: ReservationAction,
    ) -> Self {
        Self {
            memory_operand,
            privilege: crate::MemoryPrivilegePolicy::Current,
            ordering,
            access,
            reservation,
        }
    }
}

impl AtomicEventSpec {
    pub const fn with_privilege(mut self, privilege: crate::MemoryPrivilegePolicy) -> Self {
        self.privilege = privilege;
        self
    }
}

/// Where a compare-exchange obtains its failure-path read ordering.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum CompareExchangeFailureOrderingSource {
    Explicit(CompareExchangeFailureOrdering),
    Instruction,
}

/// A statically authored fence or decoder-supplied architecture barrier. The
/// fallback is retained when imported decode metadata is incomplete.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum FenceSpec {
    Explicit(FenceRequest),
    Instruction { fallback: FenceRequest },
}

impl FenceSpec {
    pub(crate) fn resolve(self, insn: Option<&dyn InsnView>) -> FenceRequest {
        match self {
            Self::Explicit(request) => request,
            Self::Instruction { fallback } => {
                insn.and_then(InsnView::fence_request).unwrap_or(fallback)
            }
        }
    }
}

/// One micro-op. Slots are named by index; widths/immediates are [`ImmExpr`]s.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[non_exhaustive]
pub enum MicroOpRef<'a> {
    /// `dst ← operand[op]` materialized at width `w` (register/imm/memory).
    ReadOp {
        dst: Slot,
        op: u8,
        w: ImmExprRef<'a>,
    },
    /// `operand[op] ← src` (applies write-back rules; a PC write is tracked).
    WriteOp {
        op: u8,
        src: Slot,
    },
    /// Like [`MicroOpRef::WriteOp`] but honors an AVX-512 write-mask
    /// ([`InsnView::write_mask`]): element lane `i` (of `lanes` lanes, `elem_bits`
    /// wide) takes `src[i]` when mask bit `i` is set, else `0` (`{z}`) or the old
    /// destination lane. With no mask it is exactly `WriteOp` — safe for the SSE/
    /// VEX forms that share a mnemonic with the maskable EVEX one.
    WriteMasked {
        op: u8,
        src: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// `dst ← the AVX-512 write-mask register's value` (all-ones if unmasked). Lets
    /// a `VPSCATTER` predicate each lane's store on its `{k}` bit.
    ReadWriteMask {
        dst: Slot,
        w: ImmExprRef<'a>,
    },
    /// `write-mask register ← src` — used to zero the mask on a gather/scatter's
    /// completion (a no-op when the instruction carries no `{k}`).
    WriteWriteMask {
        src: Slot,
        w: ImmExprRef<'a>,
    },
    /// `dst ← effective_address(operand[op])`.
    EffAddr {
        dst: Slot,
        op: u8,
    },
    /// `dst ← the offset of memory operand[op]`: its effective address without
    /// any segment base ([`crate::LiftCtx::effective_offset`]), as wide as
    /// [`MicroOpRef::EffAddr`]. Under the flat model this omits the `FS`/`GS`
    /// base; under the architectural model the two agree. x86 `LEA`.
    EffOffset {
        dst: Slot,
        op: u8,
    },
    /// Apply the pre/post-index update carried by memory `operand[op]`.
    ///
    /// [`MicroOpRef::EffAddr`] is deliberately side-effect free so a program that
    /// emits multiple accesses from one decoded memory operand can place this
    /// exactly once, after its final potentially faulting memory event.
    ApplyWriteback {
        op: u8,
    },
    /// Apply decoded address writeback only when the one-bit predicate is true.
    /// A false predicate performs no architectural register write.
    ApplyWritebackCond {
        op: u8,
        cond: Slot,
    },
    /// `dst ← the base register value of memory operand[op]` (0 if none). Lets a
    /// gather build per-lane addresses from a *vector* index (which `EffAddr`
    /// cannot fold). Pair with [`MicroOpRef::MemIndex`] + `ImmExprRef::MemScale`/`MemDisp`.
    MemBase {
        dst: Slot,
        op: u8,
    },
    /// `dst ← the index register value of memory operand[op]` (0 if none) — the
    /// full vector-index register for `VPGATHER*`/`VPSCATTER*`.
    MemIndex {
        dst: Slot,
        op: u8,
    },
    /// `dst ← val` at width `w`.
    Const {
        dst: Slot,
        val: ImmExprRef<'a>,
        w: ImmExprRef<'a>,
    },
    /// Materialize one architectural choice observation at width `w`.
    Choice {
        dst: Slot,
        w: ImmExprRef<'a>,
        request: ChoiceTemplateRef<'a>,
    },

    ReadReg {
        dst: Slot,
        reg: RegRef,
        w: ImmExprRef<'a>,
    },
    WriteReg {
        reg: RegRef,
        src: Slot,
        w: ImmExprRef<'a>,
    },
    /// Guard the complete register commit, including parent and policy effects.
    WriteRegCond {
        reg: RegRef,
        src: Slot,
        cond: Slot,
        w: ImmExprRef<'a>,
    },
    ReadFlag {
        dst: Slot,
        flag: Flag,
    },
    WriteFlag {
        flag: Flag,
        src: Slot,
    },
    BinOp {
        dst: Slot,
        op: BinOp,
        a: Slot,
        b: Slot,
        w: ImmExprRef<'a>,
    },
    UnOp {
        dst: Slot,
        op: UnOp,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    Cmp {
        dst: Slot,
        op: CmpOp,
        a: Slot,
        b: Slot,
    },
    Zext {
        dst: Slot,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    Sext {
        dst: Slot,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    Trunc {
        dst: Slot,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    /// A by-value snapshot: `dst` is a fresh value equal to `a` observed at this
    /// point, decoupled from any later write to architectural storage that `a`
    /// may alias. This gives a source-level `let` true by-value semantics
    /// without the historical `Const{0} + BinOp::Or` materialization, and keeps
    /// the neutral event graph free of a misleading arithmetic node.
    Snapshot {
        dst: Slot,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    Load {
        dst: Slot,
        addr: Slot,
        w: ImmExprRef<'a>,
    },
    /// Predicated load: `dst ← [addr]` at width `w` when `cond` (a 1-bit slot) is
    /// set, else `dst ← 0`; a false predicate touches no memory and never faults
    /// (`VMASKMOV` loads, `VMOVDQU32 {k}{z}` loads). The read dual of `StoreCond`.
    LoadCond {
        dst: Slot,
        addr: Slot,
        cond: Slot,
        w: ImmExprRef<'a>,
    },
    /// Guarded load returning an architectural access fault in `fault` (one
    /// bit), without terminating execution. False guards return zero/false.
    LoadTry {
        dst: Slot,
        fault: Slot,
        addr: Slot,
        cond: Slot,
        w: ImmExprRef<'a>,
    },
    /// `dst ← [addr]` at width `w` under an explicit memory contract.
    ///
    /// The same dataflow as [`Self::Load`], but the instruction states the
    /// access's volatility and ordering itself instead of taking the address
    /// space's defaults: a CIL `volatile.` read is an acquire, an AArch64
    /// `LDAR` likewise. The space is named so the contract is complete.
    LoadContract {
        dst: Slot,
        addr: Slot,
        w: ImmExprRef<'a>,
        contract: MemoryContractSpec,
    },
    /// `[addr] ← src` under an explicit memory contract; see
    /// [`Self::LoadContract`].
    StoreContract {
        addr: Slot,
        src: Slot,
        contract: MemoryContractSpec,
    },
    /// Conditional explicit-contract load. A false predicate suppresses the
    /// access, its faults and ordering edges, and produces zero. Contract
    /// privilege, volatility, ordering and atomicity remain intact.
    LoadContractCond {
        dst: Slot,
        addr: Slot,
        cond: Slot,
        w: ImmExprRef<'a>,
        contract: MemoryContractSpec,
    },
    /// Conditional explicit-contract store. A false predicate suppresses the
    /// entire access and its ordering/fault effects, without touching memory.
    StoreContractCond {
        addr: Slot,
        src: Slot,
        cond: Slot,
        contract: MemoryContractSpec,
    },
    Store {
        addr: Slot,
        src: Slot,
    },
    /// Predicated store: `src → [addr]` only when `cond` (a 1-bit slot) is set;
    /// a false predicate touches no memory (`VPSCATTER`, masked vector stores).
    StoreCond {
        addr: Slot,
        src: Slot,
        cond: Slot,
    },
    /// Write-permission probe: faults exactly as a `w`-bit store to `[addr]`
    /// would (translation, protection, segment and limit checks) but
    /// transfers no data and changes no memory. With `cond` (a 1-bit slot)
    /// the probe happens only when the predicate is set; a false predicate
    /// touches no memory and never faults. This states "the whole operand
    /// faults as a write" for bytes an instruction does not write (`FXSAVE`
    /// reserved fields, masked-off `VEXTRACT*` lanes, `ENTER`'s stack top).
    ProbeWrite {
        addr: Slot,
        cond: Option<Slot>,
        w: ImmExprRef<'a>,
    },
    Select {
        dst: Slot,
        cond: Slot,
        a: Slot,
        b: Slot,
    },
    FpBinOp {
        dst: Slot,
        op: FpOp,
        a: Slot,
        b: Slot,
        w: ImmExprRef<'a>,
    },
    /// Funnel shift: shift the `2*w`-bit concatenation `hi:lo` by `count` and
    /// keep one `w`-bit half. `left` keeps the high half (x86 `SHLD`, AVX-512
    /// `VPSHLDV`, `llvm.fshl`); otherwise the low half (`SHRD`, `VPSHRDV`,
    /// `llvm.fshr`).
    ///
    /// `count` is taken modulo `w`, so a count of `w` is the identity on `hi`
    /// (`left`) or `lo` (right) rather than an over-shift. `Rol`/`Ror` are the
    /// degenerate case where `hi` and `lo` are the same value; this is the same
    /// argument one level up, and it replaces a zero-extend to double width, a
    /// pair of shifts and an `or` at every use.
    FunnelShift {
        dst: Slot,
        hi: Slot,
        lo: Slot,
        count: Slot,
        left: bool,
        w: ImmExprRef<'a>,
    },
    /// Element-wise funnel shift over `lanes` lanes — the packed form of
    /// [`MicroOpRef::FunnelShift`] (`VPSHLDVW`/`VPSHRDVQ`). `count` is a vector
    /// of per-lane counts.
    VecFunnelShift {
        dst: Slot,
        hi: Slot,
        lo: Slot,
        count: Slot,
        left: bool,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Fused multiply-add: `dst = a*b + c` (single rounding).
    FpFma {
        dst: Slot,
        a: Slot,
        b: Slot,
        c: Slot,
        w: ImmExprRef<'a>,
    },
    /// Fused multiply-add with an explicit rounding source (`VFMADD*{er}`).
    FpFmaEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        b: Slot,
        c: Slot,
        w: ImmExprRef<'a>,
        round: RoundSrc,
    },
    /// FP binary op with an explicit rounding source and an IEEE exception-status
    /// output (`status` slot). The must-add of proposal §5.5.
    FpBinOpEx {
        dst: Slot,
        status: Option<Slot>,
        op: FpOp,
        a: Slot,
        b: Slot,
        w: ImmExprRef<'a>,
        round: RoundSrc,
    },
    AtomicRmw {
        dst: Slot,
        op: crate::ops::AtomicOp,
        addr: Slot,
        val: Slot,
        w: ImmExprRef<'a>,
        event: AtomicEventSpec,
    },
    /// Load-linked: `dst ← [addr]` and arm the reservation monitor (ARM `LDXR`,
    /// RISC-V `LR`, PPC `lwarx`).
    LoadExcl {
        dst: Slot,
        addr: Slot,
        w: ImmExprRef<'a>,
        event: AtomicEventSpec,
    },
    /// Store-conditional: `[addr] ← src` iff the reservation holds; `dst` ← the
    /// 1-bit success (ARM `STXR`, RISC-V `SC`, PPC `stwcx.`).
    StoreExcl {
        dst: Slot,
        addr: Slot,
        src: Slot,
        w: ImmExprRef<'a>,
        event: AtomicEventSpec,
    },
    /// A guarded store-exclusive. A false predicate leaves the reservation
    /// intact, suppresses memory effects and faults, and produces failure.
    StoreExclCond {
        dst: Slot,
        addr: Slot,
        src: Slot,
        cond: Slot,
        w: ImmExprRef<'a>,
        event: AtomicEventSpec,
    },
    /// Compare-and-swap: `dst_old ← [addr]`, and if it equaled `expected`,
    /// `[addr] ← desired`; `dst_ok` ← the 1-bit success (`CMPXCHG`, `CAS`).
    /// A writeback-on-failure event checks write access before reading and
    /// also writes the observed value when the comparison fails.
    AtomicCmpxchg {
        old: Slot,
        ok: Slot,
        addr: Slot,
        expected: Slot,
        desired: Slot,
        w: ImmExprRef<'a>,
        event: AtomicEventSpec,
        failure_ordering: CompareExchangeFailureOrderingSource,
        #[cfg_attr(feature = "serde", serde(skip_serializing_if = "core::ops::Not::not"))]
        writeback_on_failure: bool,
    },
    /// A memory fence / barrier.
    Fence {
        request: FenceSpec,
    },
    /// Clear a named local reservation monitor without a memory access or fence.
    ClearReservation {
        reservation: crate::ReservationId,
    },
    /// Select restartable rollback or ordered partial-progress visibility.
    /// This region-wide preamble entry must precede [`MicroOpRef::Progress`]
    /// and every observable effect.
    Transaction {
        model: crate::TransactionModel,
    },
    /// Qualify whether program order is exact or only a canonical guaranteed
    /// prefix of architecture-permitted partial progress. A canonical prefix
    /// requires a preceding progressive transaction declaration.
    Progress {
        model: crate::ProgressModel,
    },
    /// Commit preceding effects for subsequent exceptional exits. Verification
    /// rejects a checkpoint with no pending observable effect since region
    /// entry or the preceding commit.
    Commit,

    // ── Floating point: unary, conversion, and comparison ──
    /// `dst ← fpop(a)` (`FSQRT`, `FABS`, `FNEG`, `FRINT`).
    FpUnary {
        dst: Slot,
        op: FpUnOp,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    /// Unary FP op with an explicit rounding source (`VSQRTP*{er}`).
    FpUnaryEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        op: FpUnOp,
        a: Slot,
        w: ImmExprRef<'a>,
        round: RoundSrc,
    },
    /// FP width conversion (`CVTSS2SD`, `FCVT`) from `from` to `to` bits.
    ///
    /// Rounding-free: this is the form for a conversion that is exact for every
    /// input, so there is no rounding mode to name. It still carries a status
    /// slot, because exactness is not exception-freedom — a widening conversion
    /// rounds nothing and yet an sNaN operand raises Invalid and a subnormal one
    /// raises Denormal (`CVTPS2PD`, SIMD Floating-Point Exceptions: Invalid,
    /// Denormal). Giving it a `RoundSrc` to reach [`Self::FpConvertEx`] would
    /// assert a rounding dependency the operation does not have.
    FpConvert {
        dst: Slot,
        /// One IEEE status for this operation. `None` means the program does not
        /// model FP exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        from: ImmExprRef<'a>,
        to: ImmExprRef<'a>,
    },
    /// FP width conversion with an explicit architectural rounding source.
    FpConvertEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        from: ImmExprRef<'a>,
        to: ImmExprRef<'a>,
        round: RoundSrc,
    },
    /// FP → integer with an explicit rounding source (`CVTPS2DQ` = MXCSR vs
    /// `CVTTPS2DQ` = truncate). `signed` picks the target signedness.
    FpToIntEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        to: ImmExprRef<'a>,
        signed: bool,
        round: RoundSrc,
    },
    /// FP → integer (`CVTTSS2SI`, `FCVTZS`); `signed` picks the rounding target.
    FpToInt {
        dst: Slot,
        a: Slot,
        to: ImmExprRef<'a>,
        signed: bool,
    },
    /// Integer → FP (`CVTSI2SS`, `SCVTF`).
    IntToFp {
        dst: Slot,
        a: Slot,
        to: ImmExprRef<'a>,
        signed: bool,
    },
    /// Integer → FP conversion with an explicit architectural rounding source.
    IntToFpEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        to: ImmExprRef<'a>,
        signed: bool,
        round: RoundSrc,
    },
    /// FP comparison → 1-bit result (`UCOMISS` lane, `FCMP`). Flag scatter is
    /// then ordinary `WriteFlag`s.
    FpCompare {
        dst: Slot,
        /// One IEEE status for this comparison — for a packed compare, the
        /// union across lanes. A comparison rounds nothing, but it still
        /// raises: IEEE 754 §5.11 makes an sNaN operand invalid for every
        /// predicate and a qNaN operand invalid for the signalling ones, which
        /// is `MXCSR.IE`. `None` means the program does not model FP exception
        /// status, not that the comparison raises none.
        status: Option<Slot>,
        pred: FpCmp,
        a: Slot,
        b: Slot,
        w: ImmExprRef<'a>,
    },

    // ── Vector / SIMD ──
    /// Extract lane `lane` (`elem_bits` wide) from a packed value.
    VExtract {
        dst: Slot,
        vec: Slot,
        lane: ImmExprRef<'a>,
        elem_bits: ImmExprRef<'a>,
    },
    /// Insert `elem` at lane `lane`, returning the updated vector.
    VInsert {
        dst: Slot,
        vec: Slot,
        elem: Slot,
        lane: ImmExprRef<'a>,
    },
    /// Splat `scalar` (`elem_bits` wide) across `lanes` lanes.
    VBroadcast {
        dst: Slot,
        scalar: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Fixed cross-lane shuffle by a constant byte `mask` (`PSHUFB`, `TBL`, `VPERM`).
    VShuffle {
        dst: Slot,
        a: Slot,
        b: Slot,
        mask: &'a [u8],
    },
    /// Constant byte-table lookup: `dst ← table[slot(idx)]`, zero-extended to
    /// `elem_bits`. `table.len()` is a power of two. Lowers to a `Cmp`/`Select`
    /// tree in the IR (an S-box; AES `SubBytes`, SM4/DES, etc.) — not an intrinsic.
    Lut {
        dst: Slot,
        idx: Slot,
        table: &'a [u8],
        elem_bits: ImmExprRef<'a>,
    },
    /// Element-wise binary op over `lanes` lanes of `elem_bits` (packed add/mul/…).
    VecBinOp {
        dst: Slot,
        op: BinOp,
        a: Slot,
        b: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Element-wise unary op over `lanes` lanes of `elem_bits` (packed neg/not/…).
    ///
    /// The explicit-operation sibling of [`Self::VecUnOpEntry`]: it carries its
    /// `op` directly instead of resolving it from the ambient dispatch entry.
    VecUnOp {
        dst: Slot,
        op: UnOp,
        a: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Element-wise compare → a per-lane all-ones/all-zeros mask (NEON `CMEQ`/
    /// `CMGT`/…). `pred` is applied per lane; unsigned/signed choose `U*`/`S*`.
    VecCompare {
        dst: Slot,
        pred: CmpOp,
        a: Slot,
        b: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Cross-lane reduction → an `elem_bits`-wide scalar (NEON `ADDV`/`SMAXV`/
    /// `UMAXV`/`SMINV`/`UMINV`); the whole vector folds to one lane.
    VecReduce {
        dst: Slot,
        kind: ReduceKind,
        a: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Per-lane variable shift by a signed count (NEON `SSHL`/`USHL`): `count >= 0`
    /// shifts left, `< 0` shifts right (arithmetic when `signed`, else logical).
    VecShiftVar {
        dst: Slot,
        a: Slot,
        count: Slot,
        signed: bool,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Element-wise FP binary op over `lanes` lanes (packed `FADD`/`FMUL`/… — NEON
    /// `Vd.<T>`, the per-lane form of [`MicroOpRef::FpBinOp`]). A shared FP mnemonic
    /// (`FADD Sd` vs `FADD Vd.4S`) branches on [`InsnView::vector_shape`].
    VecFpBinOp {
        dst: Slot,
        op: FpOp,
        a: Slot,
        b: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Element-wise FP unary op over `lanes` lanes (packed `FSQRT`/`FNEG`/`FABS`/
    /// `FRINTN` — the per-lane form of [`MicroOpRef::FpUnary`]).
    VecFpUnary {
        dst: Slot,
        op: FpUnOp,
        a: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Element-wise FP binary op with an explicit rounding source — the packed
    /// form of [`MicroOpRef::FpBinOpEx`] (`VADDPS`, `VDIVPS`).
    ///
    /// Carries an optional `status` slot reporting **one IEEE status for the
    /// whole vector**: the union of what every lane raised.
    ///
    /// That was an open question for as long as it was asked in the abstract —
    /// one status per lane, or one per vector? — and the destination settles it.
    /// MXCSR has a single set of six sticky bits and no per-lane storage, and
    /// AArch64 `FPSR` is the same, so a per-lane status has nowhere to be
    /// written no matter what a micro-op could carry. The union is also what
    /// [`FpExceptionFlags::insert`](crate::FpExceptionFlags::insert) documents
    /// itself as being for.
    ///
    /// `None` means the program does not model FP exception status, not that
    /// the operation raises none.
    ///
    /// It exists because the rounding source is not optional information:
    /// `addps.pdf`'s EVEX Operation reads
    /// `IF (VL = 512) AND (EVEX.b = 1) THEN … EVEX.RC; ELSE … MXCSR.RC;`, and
    /// the plain [`VecFpBinOp`] has nowhere to say `MXCSR.RC`. A program using
    /// it recorded no MXCSR read at all, which in a conservative may-effect
    /// summary is the unsound direction.
    ///
    /// [`VecFpUnaryEx`]: MicroOpRef::VecFpUnaryEx
    /// [`VecFpFmaEx`]: MicroOpRef::VecFpFmaEx
    /// [`VecFpConvertEx`]: MicroOpRef::VecFpConvertEx
    /// [`VecFpToIntEx`]: MicroOpRef::VecFpToIntEx
    /// [`VecIntToFpEx`]: MicroOpRef::VecIntToFpEx
    /// [`VecFpBinOp`]: MicroOpRef::VecFpBinOp
    VecFpBinOpEx {
        dst: Slot,
        status: Option<Slot>,
        op: FpOp,
        a: Slot,
        b: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        round: RoundSrc,
    },
    /// Element-wise FP unary op with an explicit rounding source — the packed
    /// form of [`MicroOpRef::FpUnaryEx`] (`VROUNDPS`, `VSQRTPS {er}`).
    VecFpUnaryEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        op: FpUnOp,
        a: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        round: RoundSrc,
    },
    /// Element-wise fused multiply-add with an explicit rounding source — the
    /// packed form of [`MicroOpRef::FpFmaEx`] (`VFMADD132PS {er}`).
    VecFpFmaEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        b: Slot,
        c: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        round: RoundSrc,
    },
    /// Element-wise FP width conversion with an explicit rounding source — the
    /// packed form of [`MicroOpRef::FpConvertEx`] (`VCVTPD2PS`). Source lanes
    /// are `from` bits and results `to` bits.
    VecFpConvertEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        from: ImmExprRef<'a>,
        to: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        round: RoundSrc,
    },
    /// Element-wise FP → integer with an explicit rounding source — the packed
    /// form of [`MicroOpRef::FpToIntEx`]. `CVTPS2DQ` rounds by MXCSR where
    /// `CVTTPS2DQ` truncates, which is why the plain toward-zero
    /// [`MicroOpRef::VecFpToInt`] cannot express both.
    VecFpToIntEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        from: ImmExprRef<'a>,
        to: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        signed: bool,
        round: RoundSrc,
    },
    /// Element-wise integer → FP with an explicit rounding source — the packed
    /// form of [`MicroOpRef::IntToFpEx`].
    VecIntToFpEx {
        dst: Slot,
        /// One IEEE status for this operation — for a packed op, the union
        /// across lanes. `None` means the program does not model FP
        /// exception status, not that the operation raises none.
        status: Option<Slot>,
        a: Slot,
        from: ImmExprRef<'a>,
        to: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        signed: bool,
        round: RoundSrc,
    },
    /// Element-wise width cast over `lanes` lanes: each `from` -bit lane of `a`
    /// becomes a `to` -bit lane of `dst` (`VPMOVSXBD`, `VPMOVZXWQ`, `VPMOVDB`).
    /// `signed` picks sign- over zero-extension when widening; a narrowing cast
    /// (`to < from`) truncates and ignores `signed`.
    ///
    /// The source vector is `from * lanes` wide and the result `to * lanes`, so
    /// unlike the other `Vec*` ops the two are different widths — which is why
    /// this could not be expressed as a `VecUnOp`, and why the extend and
    /// narrow families were per-lane `extract → cast → insert` loops.
    VecResize {
        dst: Slot,
        a: Slot,
        from: ImmExprRef<'a>,
        to: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        signed: bool,
    },
    /// Element-wise integer→FP convert over `lanes` lanes (packed `SCVTF`/`UCVTF
    /// Vd.<T>`, the per-lane form of [`MicroOpRef::IntToFp`]); source and result share
    /// the lane width `elem_bits`.
    VecIntToFp {
        dst: Slot,
        a: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        signed: bool,
    },
    /// Element-wise FP→integer convert (toward zero) over `lanes` lanes (packed
    /// `FCVTZS`/`FCVTZU Vd.<T>`, the per-lane form of [`MicroOpRef::FpToInt`]); source
    /// and result share the lane width `elem_bits`.
    VecFpToInt {
        dst: Slot,
        a: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
        signed: bool,
    },
    /// Element-wise FP compare over `lanes` lanes → a per-lane all-ones/all-zeros
    /// mask (NEON `FCMEQ`/`FCMGT`/`FCMGE`/`FCMLT`/`FCMLE`), the FP counterpart of
    /// [`MicroOpRef::VecCompare`].
    VecFpCompare {
        dst: Slot,
        /// One IEEE status for this comparison — for a packed compare, the
        /// union across lanes. A comparison rounds nothing, but it still
        /// raises: IEEE 754 §5.11 makes an sNaN operand invalid for every
        /// predicate and a qNaN operand invalid for the signalling ones, which
        /// is `MXCSR.IE`. `None` means the program does not model FP exception
        /// status, not that the comparison raises none.
        status: Option<Slot>,
        pred: FpCmp,
        a: Slot,
        b: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Element-wise fused multiply-add over `lanes` lanes: `dst[i] = a[i]*b[i]+c[i]`
    /// with one rounding (NEON `FMLA`/`FMLS`), the per-lane form of
    /// [`MicroOpRef::FpFma`].
    VecFpFma {
        dst: Slot,
        a: Slot,
        b: Slot,
        c: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// Structured vector load (NEON `LD1`–`LD4`/`LD1R`). `list` is a `MultiReg`
    /// operand of `n` consecutive vector registers; `mem` a memory operand. The
    /// element size/lane count come from [`InsnView::vector_shape`]. `interleave`
    /// de-interleaves across the registers (`LD2`–`LD4`, element `s` of register
    /// `r` at memory index `s*n+r`); otherwise the registers are consecutive
    /// (`LD1`). `replicate` loads one element per register and broadcasts (`LD1R`).
    StructuredLoad {
        list: u8,
        mem: u8,
        interleave: bool,
        replicate: bool,
    },
    /// Structured vector store (NEON `ST1`–`ST4`) — the inverse of
    /// [`MicroOpRef::StructuredLoad`] (no replicate form).
    StructuredStore {
        list: u8,
        mem: u8,
        interleave: bool,
    },
    /// Byte-indexed lookup through a decoded register list. `table` is one to
    /// four fixed-width vector registers concatenated in list order; every byte
    /// lane of `indices` selects from that logical table. Out-of-range lanes
    /// become zero, or retain the corresponding old `dst` byte when
    /// `preserve_out_of_range` is set. The interpreter snapshots every source
    /// before the final destination write, so legal operand aliases are exact.
    VectorTableLookup {
        dst: u8,
        table: u8,
        indices: u8,
        preserve_out_of_range: bool,
    },

    /// The shared flag engine, invoked by [`ArithKind`] index — a flag-setting
    /// add is *one* op, not a re-encoding of the carry math. ISA polarity (ARM's
    /// NOT-borrow carry) is the manifest's job, so `Sub` is already correct for
    /// both x86 and ARM.
    EmitFlags {
        kind: ArithKind,
        result: Slot,
        a: Slot,
        b: Slot,
        w: ImmExprRef<'a>,
    },
    /// The shared condition evaluator.
    EvalCond {
        dst: Slot,
        cond: CondSrc,
    },

    // ── Entry-parameterized ops: the operation/flags/extend come from the
    //    dispatching [`SemEntry`](crate::SemEntry), so one program template serves
    //    every instruction of a pattern (`ADD`/`SUB`/`AND`/… share one BinaryRmw). ──
    /// `dst = binop(entry.op, a, b)`.
    BinOpEntry {
        dst: Slot,
        a: Slot,
        b: Slot,
        w: ImmExprRef<'a>,
    },
    /// `dst = vec_binop(entry.op, a, b)` — the per-lane form of [`MicroOpRef::BinOpEntry`], so
    /// one template gives a shared mnemonic (`ADD`/`SUB`/`MUL`/…) correct packed
    /// semantics whenever [`InsnView::vector_shape`] reports a SIMD arrangement.
    VecBinOpEntry {
        dst: Slot,
        a: Slot,
        b: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// `dst = unop(entry.op, a)`.
    UnOpEntry {
        dst: Slot,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    /// `dst = vec_unop(entry.op, a)` — the per-lane form of [`MicroOpRef::UnOpEntry`], so a
    /// shared unary mnemonic (`NEG Xd` vs `NEG Vd.4S`) folds correctly per lane
    /// whenever [`InsnView::vector_shape`] reports a SIMD arrangement.
    VecUnOpEntry {
        dst: Slot,
        a: Slot,
        elem_bits: ImmExprRef<'a>,
        lanes: ImmExprRef<'a>,
    },
    /// `dst = sext/zext(a)` chosen by `entry.op` (`Sext` vs `Zext`).
    ExtendEntry {
        dst: Slot,
        a: Slot,
        w: ImmExprRef<'a>,
    },
    /// The shared flag engine driven by `entry.flags` (no-op if `FlagBehavior::None`).
    EmitFlagsEntry {
        result: Slot,
        a: Slot,
        b: Slot,
        w: ImmExprRef<'a>,
    },

    /// Compatibility-only string intrinsic. This preserves the historical
    /// serialized schema but can express only a name, uniform output width,
    /// storage-level clobbers, and volatility. New production programs use
    /// [`MicroOpRef::OpaqueIntrinsic`] so memory/fault/control/choice/fidelity
    /// contracts are authored explicitly.
    Intrinsic {
        dsts: &'a [Slot],
        name: &'a str,
        args: &'a [Slot],
        w: ImmExprRef<'a>,
        clobbers: &'a [RegisterId],
        volatile: bool,
    },
    /// One structured opaque invocation. `dsts` receive results of uniform
    /// runtime width `w`; exact input widths come from verified source slots.
    /// All results are produced by one [`IrEmitter::opaque_intrinsic`] call.
    OpaqueIntrinsic {
        dsts: &'a [Slot],
        args: &'a [Slot],
        w: ImmExprRef<'a>,
        descriptor: OpaqueIntrinsicTemplateRef<'a>,
    },
    /// Raise `kind` iff the 1-bit `cond` slot is set (guarded fault).
    TrapIf {
        cond: Slot,
        kind: FaultKindRef<'a>,
    },
    /// Raise `kind` unconditionally (an emitter-level fault annotation — e.g.
    /// `DIV` #DE reported unconditionally rather than gated on a runtime condition).
    Fault {
        kind: FaultKindRef<'a>,
    },

    /// **Emit-time** branch: emit `then` or `els` by `pred` (width/mode/opkind).
    StaticIf {
        pred: BuildPred,
        then: &'a [MicroOpRef<'a>],
        els: &'a [MicroOpRef<'a>],
    },
    /// **Emit-time** fixed-count loop over `body`; [`ImmExprRef::Lane`] is the index.
    Unroll {
        count: ImmExprRef<'a>,
        body: &'a [MicroOpRef<'a>],
    },
    /// A **vector-length-agnostic** loop (SVE/RVV): emit-time unroll to the static
    /// maximum lane count `max`, but each lane's `active` slot is set to the
    /// runtime predicate `lane < count` so the body masks inactive lanes with a
    /// `SELECT`. Bridges "runtime element count" to straight-line, branch-free
    /// emission (proposal §5.3). `count` is `count_bits` wide.
    VLoop {
        count: Slot,
        count_bits: u16,
        max: ImmExprRef<'a>,
        active: Slot,
        body: &'a [MicroOpRef<'a>],
    },
    /// Raise `kind` iff the 1-bit `cond` is set, reporting the 32-bit `code`
    /// as the fault's architectural error code when the emitter retains error
    /// codes ([`LiftCtx::trap_with_error_code`]); otherwise a plain guarded
    /// fault, as the Rust lifters degrade.
    TrapIfCode {
        cond: Slot,
        kind: FaultKindRef<'a>,
        code: Slot,
    },
    /// Continue only if the 1-bit `cond` holds; otherwise execution stops as
    /// unsupported ([`IrEmitter::require`]). A modeled-domain restriction, not
    /// an architectural fault. Running a program that contains one requires
    /// [`IrEmitter::preserves_requirements`].
    Require {
        cond: Slot,
        reason: &'a str,
    },
    /// `dst ←` the linear address of `offset` (its producer's width) in
    /// `segment` for a `data`-bit `access`, checked against the segment's
    /// cached limit and attributes under the architectural segmentation
    /// model ([`LiftCtx::segment_linear_address_with_error_code`]); under the
    /// flat model, `offset` zero-extended. `stack` marks an implicit
    /// stack-pointer-relative access, `guard` a guarded access that faults
    /// only when set, and `code` the fault's 32-bit error code. The result
    /// is an untagged (linear) address at width `w`.
    SegmentAddress {
        dst: Slot,
        segment: crate::Segment,
        offset: Slot,
        data: ImmExprRef<'a>,
        access: SegmentAccess,
        stack: bool,
        guard: Option<Slot>,
        code: Option<Slot>,
        w: ImmExprRef<'a>,
    },
    /// `dst ← [addr]` at width `w`, where `addr` is already a linear address
    /// used as-is: no segment translation or check, whatever its provenance.
    /// With `cond` the load is predicated like [`Self::LoadCond`].
    LoadLinear {
        dst: Slot,
        addr: Slot,
        cond: Option<Slot>,
        w: ImmExprRef<'a>,
    },
    /// `[addr] ← src` with `addr` an untranslated linear address; see
    /// [`Self::LoadLinear`].
    StoreLinear {
        addr: Slot,
        src: Slot,
        cond: Option<Slot>,
    },
    /// `dst ←` the guest base address of decoded memory operand `op` for a
    /// handler that forms field addresses `base + k` itself
    /// ([`LiftCtx::operand_guest_base`]): the operand's whole `bytes`-byte
    /// extent is checked once for `access`, and the result is an untagged
    /// linear address at width `w`, so later accesses through it are not
    /// translated again.
    OperandGuestBase {
        dst: Slot,
        op: u8,
        bytes: ImmExprRef<'a>,
        access: SegmentAccess,
        w: ImmExprRef<'a>,
    },
    /// [`Self::ReadReg`] of bank member `base.cid + offset`, with `offset` an
    /// emit-time expression resolved per instruction (and per lane): the
    /// access is one [`RegRef::Named`] register, never a select over the
    /// bank. The verifier proves `0 <= offset < count` for a concrete
    /// instruction; the whole bank is the op's static footprint.
    ReadRegComputed {
        dst: Slot,
        base: RegisterId,
        offset: ImmExprRef<'a>,
        count: u16,
        w: ImmExprRef<'a>,
    },
    /// [`Self::WriteReg`] of bank member `base.cid + offset`; see
    /// [`Self::ReadRegComputed`].
    WriteRegComputed {
        base: RegisterId,
        offset: ImmExprRef<'a>,
        count: u16,
        src: Slot,
        w: ImmExprRef<'a>,
    },
    /// [`Self::WriteRegCond`] of bank member `base.cid + offset`; see
    /// [`Self::ReadRegComputed`].
    WriteRegCondComputed {
        base: RegisterId,
        offset: ImmExprRef<'a>,
        count: u16,
        src: Slot,
        cond: Slot,
        w: ImmExprRef<'a>,
    },
    /// Terminal control effect.
    Return(EffectSpecRef<'a>),
}

/// Micro-op embedded in a statically authored semantic program.
pub type MicroOp = MicroOpRef<'static>;

/// A whole instruction's semantics as data.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct SemProgramRef<'a> {
    /// Number of value slots the program uses.
    pub n_slots: u16,
    pub ops: &'a [MicroOpRef<'a>],
    /// Optional identity stable across dispatch entries. When absent, execution
    /// uses the selected [`crate::SemEntry`] mnemonic as an entry-scoped
    /// fallback; it never formats the program or a micro-op for identity.
    pub(crate) identity: Option<&'a str>,
    /// Authored revision of this semantic contract.
    pub(crate) revision: crate::SemanticProgramRevision,
    /// Optional execute-once phase partition for a non-delay compound
    /// instruction. Verification requires a complete partition of `ops`.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub(crate) compound: Option<crate::CompoundInstructionSpecRef<'a>>,
    /// Optional authored fidelity declaration. When present, execution
    /// derives the instruction's [`crate::SemanticFidelity`] from it and from
    /// the choices the selected path executes, instead of taking the dispatch
    /// entry's.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub(crate) fidelity: Option<ProgramFidelity>,
    /// The program is a preserved-form opaque boundary
    /// ([`SemProgramRef::with_preserved_form`]).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "core::ops::Not::not")
    )]
    pub(crate) preserved_form: bool,
}

/// A program's authored fidelity declaration ([`SemProgramRef::with_fidelity`]).
///
/// [`Self::Exact`] claims exact coverage of every observable facet. Per run,
/// its determinism follows the [`MicroOpRef::Choice`] ops the selected path
/// executes: none is [`crate::DeterminismClass::Deterministic`], any
/// `environment` choice is [`crate::DeterminismClass::EnvironmentInput`], and
/// otherwise [`crate::DeterminismClass::ArchitecturalChoice`], with the union of
/// their kinds. With `error_codes`, the program raises faults whose error codes
/// are part of the contract, so an emitter that drops them
/// ([`IrEmitter::preserves_fault_error_codes`] false) adds
/// [`crate::FidelityReasons::MISSING_FAULT_DETAIL`].
///
/// [`Self::Fixed`] reports one authored record for every run, whatever path
/// executes; verification requires it to be a valid
/// [`crate::SemanticFidelity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ProgramFidelity {
    /// Exact coverage derived per run from the executed choices; `reasons`
    /// are authored qualifications joined into every run's record.
    Exact {
        error_codes: bool,
        #[cfg_attr(
            feature = "serde",
            serde(default, skip_serializing_if = "crate::FidelityReasons::is_empty_ref")
        )]
        reasons: crate::FidelityReasons,
    },
    /// One fixed record for every run.
    Fixed(crate::SemanticFidelity),
}

impl ProgramFidelity {
    /// Exact coverage; faults carry no error-code contract.
    pub const EXACT: Self = Self::Exact {
        error_codes: false,
        reasons: crate::FidelityReasons::NONE,
    };
    /// Exact coverage of faults that report architectural error codes.
    pub const EXACT_WITH_ERROR_CODES: Self = Self::Exact {
        error_codes: true,
        reasons: crate::FidelityReasons::NONE,
    };

    /// The fixed record, when this declaration does not derive per run.
    pub const fn fixed(self) -> Option<crate::SemanticFidelity> {
        match self {
            Self::Exact { .. } => None,
            Self::Fixed(fidelity) => Some(fidelity),
        }
    }

    /// The fidelity of one run that executed choices of `kinds`, on an
    /// emitter that does (`codes_preserved`) or does not retain error codes.
    pub fn derive(
        self,
        kinds: crate::ChoiceKinds,
        codes_preserved: bool,
    ) -> crate::SemanticFidelity {
        let (error_codes, reasons) = match self {
            Self::Exact {
                error_codes,
                reasons,
            } => (error_codes, reasons),
            Self::Fixed(fidelity) => return fidelity,
        };
        let determinism = if kinds.is_empty() {
            crate::DeterminismClass::Deterministic
        } else if kinds.contains(crate::ChoiceKinds::ENVIRONMENT) {
            crate::DeterminismClass::EnvironmentInput
        } else {
            crate::DeterminismClass::ArchitecturalChoice
        };
        let reasons = if error_codes && !codes_preserved {
            reasons.union(crate::FidelityReasons::MISSING_FAULT_DETAIL)
        } else {
            reasons
        };
        crate::SemanticFidelity::exact(crate::ObservableFacets::ALL, determinism)
            .with_choice_kinds(kinds)
            .with_reasons(reasons)
    }
}

impl<'a> SemProgramRef<'a> {
    pub const fn new(n_slots: u16, ops: &'a [MicroOpRef<'a>]) -> Self {
        SemProgramRef {
            n_slots,
            ops,
            identity: None,
            revision: crate::SemanticProgramRevision::DEFAULT,
            compound: None,
            fidelity: None,
            preserved_form: false,
        }
    }

    /// Give this program an identity that is stable across dispatch entries.
    /// Verification checks the canonical-name and resource contracts before
    /// execution.
    pub const fn with_identity(mut self, identity: &'a str) -> Self {
        self.identity = Some(identity);
        self
    }

    /// Set the authored semantic-contract revision.
    pub const fn with_revision(mut self, revision: crate::SemanticProgramRevision) -> Self {
        self.revision = revision;
        self
    }

    /// Declare the ordered execute-once phases of a non-delay compound
    /// instruction.
    pub const fn with_compound_members(mut self, members: &'a [crate::CompoundMemberSpec]) -> Self {
        self.compound = Some(crate::CompoundInstructionSpecRef::new(members));
        self
    }

    /// Declare this program's fidelity; see [`ProgramFidelity`].
    pub const fn with_fidelity(mut self, fidelity: ProgramFidelity) -> Self {
        self.fidelity = Some(fidelity);
        self
    }

    pub const fn fidelity(&self) -> Option<ProgramFidelity> {
        self.fidelity
    }

    /// Declare this program the preserved-form boundary of a
    /// [`crate::RecompilationDisposition::PreserveForm`] row. Verification
    /// requires exactly `[OpaqueIntrinsic { dsts: [], args: [], .. },
    /// Return(FallThrough)]` in a root program. Execution then admits the form
    /// through [`crate::preflight_preserved_opaque_form`] with that zero-operand
    /// descriptor and runs it with no semantic site, one `opaque_intrinsic` and a
    /// fall-through.
    pub const fn with_preserved_form(mut self) -> Self {
        self.preserved_form = true;
        self
    }

    pub const fn preserved_form(&self) -> bool {
        self.preserved_form
    }

    pub const fn explicit_identity(&self) -> Option<&'a str> {
        self.identity
    }

    pub const fn revision(&self) -> crate::SemanticProgramRevision {
        self.revision
    }

    pub const fn compound_instruction(&self) -> Option<crate::CompoundInstructionSpecRef<'a>> {
        self.compound
    }
}

/// Statically authored semantic program.
pub type SemProgram = SemProgramRef<'static>;

// ───────────────────────── the interpreter ─────────────────────────

/// Per-run environment: the value slots, the current unroll lane, the last
/// PC-operand write (which upgrades a `FallThrough` to an indirect jump), and the
/// [`SemEntry`](crate::SemEntry)-derived parameters that let one shared program
/// template serve every instruction of a pattern (the `*Entry` ops read these).
#[derive(Clone)]
struct Env<V> {
    /// Architecture-owned preambles have instruction origin without body sites.
    record_op_sites: bool,
    /// The status-flag demand this run interprets under: the consumer's for an
    /// ordinary instruction, [`FlagDemand::ALL`] for a repeat body or latch.
    flag_demand: FlagDemand,
    /// Addresses of the leaf micro-ops this run skips: pure ops whose results
    /// reach only flag writes the demand suppresses. See [`demand_dead_ops`].
    dead_ops: HashSet<usize>,
    slots: SmallVec<[Option<V>; 32]>,
    /// Exact semantic width of each materialized slot. `Store` deliberately has
    /// no width field, so preserving producer widths here lets the interpreter
    /// synthesize its memory contract without changing the authored MicroOp.
    slot_bits: SmallVec<[Option<u16>; 32]>,
    lane: i64,
    /// The lanes of the loops enclosing the innermost one, outermost first
    /// ([`ImmExprRef::OuterLane`]). Entering a loop pushes the then-current
    /// lane, so the bottom entry is the top level's (unused) lane `0`.
    outer_lanes: SmallVec<[i64; 4]>,
    pc_write: Option<V>,
    e_bin: BinOp,
    e_un: UnOp,
    e_arith: Option<ArithKind>,
    e_ext_sext: bool,
    e_is_extend: bool,
    e_carry_in: bool,
    e_carry_preserved: bool,
    e_narrow: u16,
    stack: RegisterDesc,
    stack_width: u16,
    addr_bits: u16,
    /// [`ImmExprRef::AddressSize`].
    address_size: u16,
    /// [`ImmExprRef::GuestAddrWidth`].
    guest_addr_bits: u16,
    limits: ResourceLimits,
    /// Segment provenance of address slots, maintained only under the
    /// architectural segmentation model (see [`SegTag`]).
    seg_tags: SmallVec<[Option<SegTag>; 32]>,
    /// The instruction's implicit-offset segment
    /// ([`InsnView::implicit_address_segment`]): under the architectural
    /// model an untagged address is an offset in it when present.
    implicit_segment: Option<crate::Segment>,
    /// Operands this run's program writes (bit `i` = operand `i`), computed
    /// only under the architectural segmentation model: a read of such a
    /// memory operand is the first access of a read-modify-write and is
    /// checked for write access (a read-only destination segment faults
    /// before the read).
    written_operands: u64,
    pending_alignment: Option<crate::MemoryAlignmentRequirement>,
}

/// The operands `ops` writes (bit `i` = operand `i`), through the static
/// branches this instruction selects and every loop body.
fn written_operands<V: Clone>(ops: &[MicroOpRef<'_>], insn: &dyn InsnView, env: &Env<V>) -> u64 {
    let mut mask = 0;
    for op in ops {
        match *op {
            MicroOpRef::WriteOp { op, .. } | MicroOpRef::WriteMasked { op, .. } => {
                mask |= 1u64 << op.min(63);
            }
            MicroOpRef::StaticIf { pred, then, els } => {
                let body = if build_pred(pred, insn, env) {
                    then
                } else {
                    els
                };
                mask |= written_operands(body, insn, env);
            }
            MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => {
                mask |= written_operands(body, insn, env);
            }
            _ => {}
        }
    }
    mask
}

/// Whether an address slot is already linear or is a segment offset. A slot is tagged where the
/// architecture defines the relation: the address (or base) of a memory operand is
/// an offset in that operand's segment, and a value read through the
/// architectural stack pointer is an offset in the stack segment. Flat x86
/// VSIB offsets also carry a tag when they use FS or GS. Offset
/// arithmetic (`add`/`sub` of an untagged displacement, width fits, and a
/// select between equally tagged offsets) keeps the tag; every other
/// producer clears it. An access through an untagged address is an offset in
/// the instruction's implicit segment when it declares one, else linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SegTag {
    Segment(crate::Segment),
    /// An implicit stack-pointer-relative offset (SS, B-bit address size).
    Stack,
    /// An address whose segment translation has already been applied.
    Linear,
}

impl<V: Clone> Env<V> {
    fn get(&self, s: Slot) -> V {
        self.slots[s as usize]
            .clone()
            .expect("micro-op read an unwritten slot (program bug)")
    }
    fn bits(&self, s: Slot) -> u16 {
        self.slot_bits[s as usize].expect("micro-op used a slot without a verified semantic width")
    }
    fn set(&mut self, s: Slot, v: V, bits: u16) {
        self.slots[s as usize] = Some(v);
        self.slot_bits[s as usize] = Some(bits);
        self.seg_tags[s as usize] = None;
    }
    fn tag(&self, s: Slot) -> Option<SegTag> {
        self.seg_tags[s as usize]
    }
    fn set_tag(&mut self, s: Slot, tag: Option<SegTag>) {
        self.seg_tags[s as usize] = tag;
    }
}

impl<V> Env<V> {
    /// Enter a loop body: the current lane becomes the innermost outer lane.
    /// Returns the lane to hand back to [`Self::exit_loop`].
    fn enter_loop(&mut self) -> i64 {
        self.outer_lanes.push(self.lane);
        self.lane
    }

    /// Leave a loop body entered with [`Self::enter_loop`].
    fn exit_loop(&mut self, saved: i64) {
        self.outer_lanes.pop();
        self.lane = saved;
    }

    /// [`ImmExprRef::OuterLane`]`(depth)`.
    fn outer_lane(&self, depth: u8) -> i64 {
        outer_lane_index(depth, self.outer_lanes.len())
            .map(|index| self.outer_lanes[index])
            .expect("verified OuterLane depth names an enclosing loop")
    }
}

/// Where [`ImmExprRef::OuterLane`]`(depth)` sits in an enclosing-lane stack of
/// `len` entries whose bottom entry is the top level's (non-loop) lane: `None`
/// for depth `0` or a depth that names no enclosing loop.
pub(crate) fn outer_lane_index(depth: u8, len: usize) -> Option<usize> {
    len.checked_sub(usize::from(depth))
        .filter(|&index| depth > 0 && index > 0)
}

/// Apply the manifest's SIMD write rule ([`crate::WriteRules::vec_zero_extend_to`])
/// to an operand write: a result narrower than a full-width SIMD destination
/// zero-extends into it. AArch64 names the 128-bit `V` register for a Q=0
/// (64-bit) arrangement, and the architecture clears bits 127:64 on that write;
/// programs therefore compute at the active extent and leave the clearing here.
/// General-purpose destinations follow `gpr_zero_extend_to` in
/// [`LiftCtx::write_dst`] instead, and an equal-width write is unchanged.
pub(crate) fn widen_simd_write<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    operand: usize,
    value: E::Value,
    bits: u16,
) -> E::Value {
    let Some(target) = ctx.arch.register_file.write_rules.vec_zero_extend_to else {
        return value;
    };
    let OperandView::Register(desc) = insn.operand(operand) else {
        return value;
    };
    let simd_bank = desc.id.role == crate::RegisterRole::Physical
        && ctx
            .arch
            .register_file
            .bank_of(desc.id)
            // A bank may expose larger overlapping storage (AArch64 Z) while
            // still containing the fixed-width SIMD parent (AArch64 V).
            .is_some_and(|bank| bank.widths.contains(&target));
    if simd_bank && desc.bits == target && bits < target {
        ctx.emitter.zext(value, target)
    } else {
        value
    }
}

/// Whether `ops` (in any static branch or loop body) takes a decoded operand's
/// effective address or offset.
fn forms_operand_addresses(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter().any(|op| match *op {
        MicroOpRef::EffAddr { .. } | MicroOpRef::EffOffset { .. } => true,
        MicroOpRef::StaticIf { then, els, .. } => {
            forms_operand_addresses(then) || forms_operand_addresses(els)
        }
        MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => {
            forms_operand_addresses(body)
        }
        _ => false,
    })
}

/// The address size ([`crate::memory_address_size`]) and effective-address
/// width ([`crate::memory_offset_bits`]) of the instruction's general-register
/// addressed data-memory operands, the largest of each; `None` without one.
fn memory_operand_widths(insn: &dyn InsnView, mode_bits: u16) -> Option<(u16, u16)> {
    (0..insn.operand_count())
        .filter_map(|i| match insn.operand(i) {
            OperandView::Memory(memory) if memory.space == crate::AddrSpace::Data => {
                let size = crate::memory_address_size(&memory, mode_bits);
                matches!(size, 16 | 32 | 64)
                    .then(|| (size, crate::memory_offset_bits(&memory, mode_bits)))
            }
            _ => None,
        })
        .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)))
}

fn initial_env<V>(
    ops: &[MicroOpRef<'_>],
    n_slots: u16,
    arch: &crate::ArchManifest,
    profile: &crate::ModeProfile,
    insn: &dyn crate::InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Env<V> {
    use crate::dispatch::OpKind;
    let (e_bin, e_un, e_ext_sext) = match entry.op {
        OpKind::Bin(x) => (x, UnOp::Not, false),
        OpKind::Un(u) => (BinOp::Add, u, false),
        OpKind::Sext => (BinOp::Add, UnOp::Not, true),
        _ => (BinOp::Add, UnOp::Not, false),
    };
    let mut slots = SmallVec::new();
    slots.resize_with(n_slots as usize, || None);
    let mut slot_bits = SmallVec::new();
    slot_bits.resize(n_slots as usize, None);
    let pinned = insn
        .required_address_bits()
        .filter(|bits| matches!(*bits, 16 | 32 | 64));
    let memory = memory_operand_widths(insn, profile.addr_bits);
    let mut addr_bits = pinned.unwrap_or(profile.addr_bits);
    // Offset arithmetic on an operand's effective address happens at the
    // address's own width, which is never narrowed (`67` in 16-bit code keeps a
    // 32-bit address). An instruction that pins its address size keeps it for
    // its pointer registers.
    if let Some((_, offset_bits)) =
        memory.filter(|_| pinned.is_none() && forms_operand_addresses(ops))
    {
        addr_bits = addr_bits.max(offset_bits);
    }
    let address_size = memory.map_or(addr_bits, |(size, _)| size);
    Env {
        record_op_sites: true,
        flag_demand: FlagDemand::ALL,
        dead_ops: HashSet::new(),
        slots,
        slot_bits,
        lane: 0,
        outer_lanes: SmallVec::new(),
        pc_write: None,
        e_bin,
        e_un,
        e_arith: entry.flags.arith_kind(),
        e_ext_sext,
        e_is_extend: matches!(entry.op, OpKind::Sext | OpKind::Zext),
        e_carry_in: entry.carry_in,
        e_carry_preserved: entry.carry_preserved,
        e_narrow: entry.narrow_bits,
        stack: arch.stack_model.sp,
        stack_width: profile.stack_width,
        addr_bits,
        address_size,
        guest_addr_bits: crate::segmentation::profile_guest_address_bits(profile),
        limits: *limits,
        seg_tags: smallvec::smallvec![None; n_slots as usize],
        implicit_segment: insn.implicit_address_segment(),
        written_operands: 0,
        pending_alignment: None,
    }
}

/// The identity of one authored micro-op for the lifetime of a run: its
/// address in the (borrowed or static) program. Structured ops recurse into
/// their bodies, so an address names one op regardless of how many times an
/// `Unroll`/`VLoop` executes it.
pub(crate) fn op_address(op: &MicroOpRef<'_>) -> usize {
    op as *const MicroOpRef<'_> as usize
}

/// One emit-time execution instance of a leaf micro-op, flattened exactly as
/// [`exec`] will run it (static branches resolved, unrolled and vector loops
/// expanded), reduced to what dead-slot elimination needs.
struct SlotUse {
    /// `None` for the pseudo-instances that model loop machinery.
    addr: Option<usize>,
    /// An observable effect (memory, a demanded flag or register write, a
    /// fault, a fence, an intrinsic, control) or a slot the loop machinery
    /// materializes: never skipped.
    root: bool,
    defs: SmallVec<[Slot; 2]>,
    uses: SmallVec<[Slot; 4]>,
}

/// Micro-ops this run may skip: pure ops whose results reach only status-flag
/// writes the demand suppresses.
///
/// Suppressing a `WriteFlag` (or an `EmitFlagsEntry`, or a register write naming
/// a declared flag register) removes the write, not the authored computation
/// feeding it: a shift's carry extraction, a parity popcount, the count-is-zero
/// merges. This backward liveness pass over the flattened instance sequence
/// finds those computations. An op is skipped only when *every* instance of it
/// is dead, and a kept op's inputs are live in every instance, so a skipped
/// producer can never be read by an executed consumer.
///
/// Under [`FlagDemand::ALL`] nothing is suppressed and the analysis is not run.
fn demand_dead_ops<E: IrEmitter>(
    prog: &SemProgramRef<'_>,
    ctx: &LiftCtx<'_, E>,
    insn: &dyn InsnView,
    env: &mut Env<E::Value>,
) -> HashSet<usize> {
    let demand = env.flag_demand;
    if demand.is_all() {
        return HashSet::new();
    }
    let mut instances = Vec::new();
    let saved = env.lane;
    flatten_slot_uses(prog.ops, ctx, insn, env, demand, &mut instances);
    env.lane = saved;
    let n_slots = usize::from(prog.n_slots);
    let seen: HashSet<usize> = instances.iter().filter_map(|i| i.addr).collect();
    // Fixed point: an op kept in any instance executes in every instance, so
    // its inputs become live there too.
    let mut forced: HashSet<usize> = HashSet::new();
    loop {
        let mut kept: HashSet<usize> = HashSet::new();
        let mut live = vec![false; n_slots];
        for inst in instances.iter().rev() {
            let forced_here = inst.addr.is_some_and(|a| forced.contains(&a));
            let needed = inst.root
                || forced_here
                || inst
                    .defs
                    .iter()
                    .any(|&d| live.get(usize::from(d)).copied().unwrap_or(true));
            if !needed {
                continue;
            }
            if let Some(a) = inst.addr {
                kept.insert(a);
            }
            for &d in &inst.defs {
                if let Some(l) = live.get_mut(usize::from(d)) {
                    *l = false;
                }
            }
            for &u in &inst.uses {
                if let Some(l) = live.get_mut(usize::from(u)) {
                    *l = true;
                }
            }
        }
        if kept == forced {
            return seen.difference(&kept).copied().collect();
        }
        forced = kept;
    }
}

fn flatten_slot_uses<'p, E: IrEmitter>(
    ops: &'p [MicroOpRef<'p>],
    ctx: &LiftCtx<'_, E>,
    insn: &dyn InsnView,
    env: &mut Env<E::Value>,
    demand: FlagDemand,
    out: &mut Vec<SlotUse>,
) {
    for op in ops {
        match *op {
            MicroOpRef::StaticIf { pred, then, els } => {
                let body = if build_pred(pred, insn, env) {
                    then
                } else {
                    els
                };
                flatten_slot_uses(body, ctx, insn, env, demand, out);
            }
            MicroOpRef::Unroll { count, body } => {
                let n = resolve(count, insn, env);
                let saved = env.enter_loop();
                for i in 0..n {
                    env.lane = i;
                    flatten_slot_uses(body, ctx, insn, env, demand, out);
                }
                env.exit_loop(saved);
            }
            MicroOpRef::VLoop {
                count,
                max,
                active,
                body,
                ..
            } => {
                let n = resolve(max, insn, env);
                // The loop reads its count once and materializes `active`
                // before every iteration, neither of which is an authored op.
                out.push(SlotUse {
                    addr: None,
                    root: true,
                    defs: SmallVec::new(),
                    uses: SmallVec::from_slice(&[count]),
                });
                let saved = env.enter_loop();
                for i in 0..n {
                    env.lane = i;
                    out.push(SlotUse {
                        addr: None,
                        root: true,
                        defs: SmallVec::from_slice(&[active]),
                        uses: SmallVec::new(),
                    });
                    flatten_slot_uses(body, ctx, insn, env, demand, out);
                }
                env.exit_loop(saved);
            }
            _ => out.push(classify_leaf(op, ctx, insn, env, demand)),
        }
    }
}

fn target_uses(target: TargetSpecRef<'_>, uses: &mut SmallVec<[Slot; 4]>) {
    match target {
        TargetSpecRef::Indirect(slot) | TargetSpecRef::IndirectMode(slot, _) => uses.push(slot),
        TargetSpecRef::Direct(_) | TargetSpecRef::DirectMode(_, _) => {}
    }
}

/// Rounding sources name a mode, an operand immediate or a control register,
/// never a program slot.
fn round_src_slot(round: RoundSrc) -> Option<Slot> {
    match round {
        RoundSrc::Static(_)
        | RoundSrc::ControlReg(_)
        | RoundSrc::Operand(_)
        | RoundSrc::Embedded
        | RoundSrc::EmbeddedWithControlReg(_) => None,
    }
}

/// Classify one leaf micro-op for dead-slot elimination: whether it is an
/// effect that must execute under `demand`, the slots it defines, and the
/// slots it reads.
fn classify_leaf<E: IrEmitter>(
    op: &MicroOpRef<'_>,
    ctx: &LiftCtx<'_, E>,
    insn: &dyn InsnView,
    env: &Env<E::Value>,
    demand: FlagDemand,
) -> SlotUse {
    let LeafSlots { effect, defs, uses } = leaf_slots(op, insn);
    let root = match effect {
        LeafEffect::Pure => false,
        LeafEffect::Root => true,
        LeafEffect::WriteNamedReg { id, w } => {
            let desc = RegisterDesc::new(id, width(w, insn, env));
            !ctx.flag_write_suppressed_with_demand(desc, demand)
        }
        LeafEffect::WriteFlag(flag) => demand.contains(flag),
        LeafEffect::EmitFlags => !demand.is_empty(),
    };
    SlotUse {
        addr: Some(op_address(op)),
        root,
        defs,
        uses,
    }
}

/// What a leaf micro-op does besides defining and reading slots.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LeafEffect<'a> {
    /// A pure computation: unobservable when nothing reads its results.
    Pure,
    /// An observable effect (memory, a fault, a fence, an intrinsic, control,
    /// an operand read that may load memory or touch a system register, a
    /// read of a system-role register): always executes.
    Root,
    /// A write of a named register: an effect unless the consumer's flag
    /// demand suppresses it (a declared flag register).
    WriteNamedReg { id: RegisterId, w: ImmExprRef<'a> },
    /// A conceptual-flag write: an effect when the flag is demanded.
    WriteFlag(Flag),
    /// The shared flag engine: an effect when any flag is demanded.
    EmitFlags,
}

/// The slot signature of one leaf micro-op: its effect class, the slots it
/// defines, and the slots it reads. Conservative wherever the interpreter's
/// behaviour depends on the decoded form. Structured ops (`StaticIf`,
/// `Unroll`, `VLoop`) are not leaves.
pub(crate) struct LeafSlots<'a> {
    pub(crate) effect: LeafEffect<'a>,
    pub(crate) defs: SmallVec<[Slot; 2]>,
    pub(crate) uses: SmallVec<[Slot; 4]>,
}

pub(crate) fn leaf_slots<'a>(op: &MicroOpRef<'a>, insn: &dyn InsnView) -> LeafSlots<'a> {
    let mut defs: SmallVec<[Slot; 2]> = SmallVec::new();
    let mut uses: SmallVec<[Slot; 4]> = SmallVec::new();
    let mut effect = LeafEffect::Pure;
    match *op {
        MicroOpRef::ReadOp { dst, op, .. } => {
            if matches!(
                insn.operand(usize::from(op)),
                crate::OperandView::Memory(_) | crate::OperandView::SystemRegister(_)
            ) {
                effect = LeafEffect::Root;
            }
            defs.push(dst);
        }
        MicroOpRef::WriteOp { src, .. }
        | MicroOpRef::WriteMasked { src, .. }
        | MicroOpRef::WriteWriteMask { src, .. } => {
            effect = LeafEffect::Root;
            uses.push(src);
        }
        MicroOpRef::ApplyWriteback { .. }
        | MicroOpRef::Fence { .. }
        | MicroOpRef::ClearReservation { .. }
        | MicroOpRef::Transaction { .. }
        | MicroOpRef::Progress { .. }
        | MicroOpRef::Commit
        | MicroOpRef::Fault { .. } => effect = LeafEffect::Root,
        MicroOpRef::ReadWriteMask { dst, .. }
        | MicroOpRef::EffAddr { dst, .. }
        | MicroOpRef::EffOffset { dst, .. }
        | MicroOpRef::MemBase { dst, .. }
        | MicroOpRef::MemIndex { dst, .. }
        | MicroOpRef::Const { dst, .. }
        | MicroOpRef::Choice { dst, .. }
        | MicroOpRef::ReadFlag { dst, .. } => defs.push(dst),
        MicroOpRef::ReadReg { dst, reg, .. } => {
            match reg {
                RegRef::Named(id) | RegRef::Raw(id) => {
                    if id.role == RegisterRole::System {
                        effect = LeafEffect::Root;
                    }
                }
                RegRef::Indexed { index, .. } => uses.push(index),
                RegRef::StackPointer
                | RegRef::DecodedOperand { .. }
                | RegRef::RebasedOperand { .. } => {}
            }
            defs.push(dst);
        }
        MicroOpRef::WriteReg { reg, src, w } => {
            effect = match reg {
                RegRef::Named(id) => LeafEffect::WriteNamedReg { id, w },
                RegRef::Indexed { index, .. } => {
                    uses.push(index);
                    LeafEffect::Root
                }
                RegRef::StackPointer
                | RegRef::DecodedOperand { .. }
                | RegRef::RebasedOperand { .. }
                | RegRef::Raw(_) => LeafEffect::Root,
            };
            uses.push(src);
        }
        MicroOpRef::ReadRegComputed { dst, base, .. } => {
            if base.role == RegisterRole::System {
                effect = LeafEffect::Root;
            }
            defs.push(dst);
        }
        // The member, and so whether a flag-demand suppresses the write, is
        // known only per lane: always execute.
        MicroOpRef::WriteRegComputed { src, .. } => {
            effect = LeafEffect::Root;
            uses.push(src);
        }
        MicroOpRef::WriteRegCondComputed { src, cond, .. } => {
            effect = LeafEffect::Root;
            uses.extend_from_slice(&[src, cond]);
        }
        MicroOpRef::WriteRegCond { reg, src, cond, w } => {
            uses.extend_from_slice(&[src, cond]);
            effect = match reg {
                RegRef::Named(id) => LeafEffect::WriteNamedReg { id, w },
                RegRef::Indexed { index, .. } => {
                    uses.push(index);
                    LeafEffect::Root
                }
                RegRef::StackPointer
                | RegRef::DecodedOperand { .. }
                | RegRef::RebasedOperand { .. }
                | RegRef::Raw(_) => LeafEffect::Root,
            };
        }
        MicroOpRef::ApplyWritebackCond { cond, .. } => {
            effect = LeafEffect::Root;
            uses.push(cond);
        }
        MicroOpRef::WriteFlag { flag, src } => {
            effect = LeafEffect::WriteFlag(flag);
            uses.push(src);
        }
        MicroOpRef::BinOp { dst, a, b, .. }
        | MicroOpRef::Cmp { dst, a, b, .. }
        | MicroOpRef::FpBinOp { dst, a, b, .. }
        | MicroOpRef::VShuffle { dst, a, b, .. }
        | MicroOpRef::VecBinOp { dst, a, b, .. }
        | MicroOpRef::VecCompare { dst, a, b, .. }
        | MicroOpRef::VecFpBinOp { dst, a, b, .. } => {
            defs.push(dst);
            uses.extend_from_slice(&[a, b]);
        }
        // A compare's IEEE status is a second definition: a program that
        // accumulates it (into MXCSR, say) reads it even when the predicate
        // result feeds only an undemanded flag, so the compare must execute.
        MicroOpRef::FpCompare {
            dst, status, a, b, ..
        }
        | MicroOpRef::VecFpCompare {
            dst, status, a, b, ..
        } => {
            defs.push(dst);
            defs.extend(status);
            uses.extend_from_slice(&[a, b]);
        }
        MicroOpRef::UnOp { dst, a, .. }
        | MicroOpRef::Zext { dst, a, .. }
        | MicroOpRef::Sext { dst, a, .. }
        | MicroOpRef::Trunc { dst, a, .. }
        | MicroOpRef::Snapshot { dst, a, .. }
        | MicroOpRef::FpUnary { dst, a, .. }
        | MicroOpRef::FpToInt { dst, a, .. }
        | MicroOpRef::IntToFp { dst, a, .. }
        | MicroOpRef::VecUnOp { dst, a, .. }
        | MicroOpRef::VecReduce { dst, a, .. }
        | MicroOpRef::VecFpUnary { dst, a, .. }
        | MicroOpRef::VecResize { dst, a, .. }
        | MicroOpRef::VecIntToFp { dst, a, .. }
        | MicroOpRef::VecFpToInt { dst, a, .. }
        | MicroOpRef::UnOpEntry { dst, a, .. }
        | MicroOpRef::VecUnOpEntry { dst, a, .. }
        | MicroOpRef::ExtendEntry { dst, a, .. } => {
            defs.push(dst);
            uses.push(a);
        }
        MicroOpRef::FpConvert { dst, status, a, .. } => {
            defs.push(dst);
            defs.extend(status);
            uses.push(a);
        }
        MicroOpRef::FpUnaryEx {
            dst,
            status,
            a,
            round,
            ..
        }
        | MicroOpRef::FpConvertEx {
            dst,
            status,
            a,
            round,
            ..
        }
        | MicroOpRef::FpToIntEx {
            dst,
            status,
            a,
            round,
            ..
        }
        | MicroOpRef::IntToFpEx {
            dst,
            status,
            a,
            round,
            ..
        }
        | MicroOpRef::VecFpUnaryEx {
            dst,
            status,
            a,
            round,
            ..
        }
        | MicroOpRef::VecFpConvertEx {
            dst,
            status,
            a,
            round,
            ..
        }
        | MicroOpRef::VecFpToIntEx {
            dst,
            status,
            a,
            round,
            ..
        }
        | MicroOpRef::VecIntToFpEx {
            dst,
            status,
            a,
            round,
            ..
        } => {
            defs.push(dst);
            defs.extend(status);
            uses.push(a);
            uses.extend(round_src_slot(round));
        }
        MicroOpRef::FpFmaEx {
            dst,
            status,
            a,
            b,
            c,
            round,
            ..
        }
        | MicroOpRef::VecFpFmaEx {
            dst,
            status,
            a,
            b,
            c,
            round,
            ..
        } => {
            defs.push(dst);
            defs.extend(status);
            uses.extend_from_slice(&[a, b, c]);
            uses.extend(round_src_slot(round));
        }
        MicroOpRef::FpBinOpEx {
            dst,
            status,
            a,
            b,
            round,
            ..
        } => {
            defs.push(dst);
            defs.extend(status);
            uses.extend_from_slice(&[a, b]);
            uses.extend(round_src_slot(round));
        }
        MicroOpRef::VecFpBinOpEx {
            dst,
            status,
            a,
            b,
            round,
            ..
        } => {
            defs.push(dst);
            defs.extend(status);
            uses.extend_from_slice(&[a, b]);
            uses.extend(round_src_slot(round));
        }
        MicroOpRef::FpFma { dst, a, b, c, .. } => {
            defs.push(dst);
            uses.extend_from_slice(&[a, b, c]);
        }
        MicroOpRef::Select { dst, cond, a, b } => {
            defs.push(dst);
            uses.extend_from_slice(&[cond, a, b]);
        }
        MicroOpRef::FunnelShift {
            dst, hi, lo, count, ..
        }
        | MicroOpRef::VecFunnelShift {
            dst, hi, lo, count, ..
        } => {
            defs.push(dst);
            uses.extend_from_slice(&[hi, lo, count]);
        }
        MicroOpRef::VecShiftVar { dst, a, count, .. } => {
            defs.push(dst);
            uses.extend_from_slice(&[a, count]);
        }
        MicroOpRef::VExtract { dst, vec, .. } => {
            defs.push(dst);
            uses.push(vec);
        }
        MicroOpRef::VInsert { dst, vec, elem, .. } => {
            defs.push(dst);
            uses.extend_from_slice(&[vec, elem]);
        }
        MicroOpRef::VBroadcast { dst, scalar, .. } => {
            defs.push(dst);
            uses.push(scalar);
        }
        MicroOpRef::Lut { dst, idx, .. } => {
            defs.push(dst);
            uses.push(idx);
        }
        MicroOpRef::Load { dst, addr, .. }
        | MicroOpRef::LoadContract { dst, addr, .. }
        | MicroOpRef::LoadExcl { dst, addr, .. } => {
            effect = LeafEffect::Root;
            defs.push(dst);
            uses.push(addr);
        }
        MicroOpRef::LoadCond {
            dst, addr, cond, ..
        }
        | MicroOpRef::LoadContractCond {
            dst, addr, cond, ..
        } => {
            effect = LeafEffect::Root;
            defs.push(dst);
            uses.extend_from_slice(&[addr, cond]);
        }
        MicroOpRef::LoadTry {
            dst,
            fault,
            addr,
            cond,
            ..
        } => {
            effect = LeafEffect::Root;
            defs.extend_from_slice(&[dst, fault]);
            uses.extend_from_slice(&[addr, cond]);
        }
        MicroOpRef::Store { addr, src } | MicroOpRef::StoreContract { addr, src, .. } => {
            effect = LeafEffect::Root;
            uses.extend_from_slice(&[addr, src]);
        }
        MicroOpRef::StoreCond { addr, src, cond }
        | MicroOpRef::StoreContractCond {
            addr, src, cond, ..
        } => {
            effect = LeafEffect::Root;
            uses.extend_from_slice(&[addr, src, cond]);
        }
        MicroOpRef::ProbeWrite { addr, cond, .. } => {
            effect = LeafEffect::Root;
            uses.push(addr);
            uses.extend(cond);
        }
        MicroOpRef::LoadLinear {
            dst, addr, cond, ..
        } => {
            effect = LeafEffect::Root;
            defs.push(dst);
            uses.push(addr);
            uses.extend(cond);
        }
        MicroOpRef::StoreLinear { addr, src, cond } => {
            effect = LeafEffect::Root;
            uses.extend_from_slice(&[addr, src]);
            uses.extend(cond);
        }
        MicroOpRef::TrapIfCode { cond, code, .. } => {
            effect = LeafEffect::Root;
            uses.extend_from_slice(&[cond, code]);
        }
        MicroOpRef::Require { cond, .. } => {
            effect = LeafEffect::Root;
            uses.push(cond);
        }
        MicroOpRef::SegmentAddress {
            dst,
            offset,
            guard,
            code,
            ..
        } => {
            // Segment checks may fault.
            effect = LeafEffect::Root;
            defs.push(dst);
            uses.push(offset);
            uses.extend(guard);
            uses.extend(code);
        }
        MicroOpRef::OperandGuestBase { dst, .. } => {
            effect = LeafEffect::Root;
            defs.push(dst);
        }
        MicroOpRef::AtomicRmw { dst, addr, val, .. } => {
            effect = LeafEffect::Root;
            defs.push(dst);
            uses.extend_from_slice(&[addr, val]);
        }
        MicroOpRef::StoreExcl { dst, addr, src, .. } => {
            effect = LeafEffect::Root;
            defs.push(dst);
            uses.extend_from_slice(&[addr, src]);
        }
        MicroOpRef::StoreExclCond {
            dst,
            addr,
            src,
            cond,
            ..
        } => {
            effect = LeafEffect::Root;
            defs.push(dst);
            uses.extend_from_slice(&[addr, src, cond]);
        }
        MicroOpRef::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            ..
        } => {
            effect = LeafEffect::Root;
            defs.extend_from_slice(&[old, ok]);
            uses.extend_from_slice(&[addr, expected, desired]);
        }
        MicroOpRef::EmitFlagsEntry { result, a, b, .. }
        | MicroOpRef::EmitFlags { result, a, b, .. } => {
            effect = LeafEffect::EmitFlags;
            uses.extend_from_slice(&[result, a, b]);
        }
        MicroOpRef::BinOpEntry { dst, a, b, .. } | MicroOpRef::VecBinOpEntry { dst, a, b, .. } => {
            defs.push(dst);
            uses.extend_from_slice(&[a, b]);
        }
        MicroOpRef::VecFpFma { dst, a, b, c, .. } => {
            defs.push(dst);
            uses.extend_from_slice(&[a, b, c]);
        }
        MicroOpRef::EvalCond { dst, .. } => defs.push(dst),
        // Operand-addressed structured memory and table forms: effects on
        // architectural state that name no program slot.
        MicroOpRef::StructuredLoad { .. }
        | MicroOpRef::StructuredStore { .. }
        | MicroOpRef::VectorTableLookup { .. } => effect = LeafEffect::Root,
        MicroOpRef::Intrinsic { dsts, args, .. }
        | MicroOpRef::OpaqueIntrinsic { dsts, args, .. } => {
            effect = LeafEffect::Root;
            defs.extend_from_slice(dsts);
            uses.extend_from_slice(args);
        }
        MicroOpRef::TrapIf { cond, .. } => {
            effect = LeafEffect::Root;
            uses.push(cond);
        }
        MicroOpRef::Return(spec) => {
            effect = LeafEffect::Root;
            match spec {
                EffectSpecRef::FallThrough
                | EffectSpecRef::Trap { .. }
                | EffectSpecRef::Stop(_) => {}
                EffectSpecRef::ConditionalTrap { cond, .. }
                | EffectSpecRef::LoopLatch { cond }
                | EffectSpecRef::Rep { cond, .. } => uses.push(cond),
                EffectSpecRef::Jump(target) => target_uses(target, &mut uses),
                EffectSpecRef::Branch { cond, taken, .. } => {
                    uses.push(cond);
                    target_uses(taken, &mut uses);
                }
                EffectSpecRef::Call { target, link, .. } => {
                    uses.push(link);
                    target_uses(target, &mut uses);
                }
                EffectSpecRef::CallNextInstruction { target, .. } => {
                    target_uses(target, &mut uses);
                }
                EffectSpecRef::Ret(slot) => uses.extend(slot),
                EffectSpecRef::RetMode(slot, _) => uses.push(slot),
                EffectSpecRef::Switch { value, .. } => uses.push(value),
            }
        }
        MicroOpRef::StaticIf { .. } | MicroOpRef::Unroll { .. } | MicroOpRef::VLoop { .. } => {
            unreachable!("structured ops are flattened before classification")
        }
    }
    LeafSlots { effect, defs, uses }
}

pub(crate) struct InstructionExecutionChoicePlan<'p> {
    pub(crate) requests: Vec<ChoiceRequestRef<'p>>,
    pub(crate) persistent_requests: Vec<ChoiceRequestRef<'p>>,
    pub(crate) has_repeat: bool,
    /// Kinds of every choice on the selected path ([`ProgramFidelity`]).
    pub(crate) choice_kinds: crate::ChoiceKinds,
}

pub(crate) fn collect_instruction_execution_choices<'p, E: IrEmitter>(
    prog: &SemProgramRef<'p>,
    ctx: &LiftCtx<'_, E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> InstructionExecutionChoicePlan<'p> {
    struct ScanContext<'a> {
        arch: &'a crate::ArchManifest,
        profile: &'a crate::ModeProfile,
        insn: &'a dyn InsnView,
        entry: &'a crate::dispatch::SemEntry,
        limits: &'a ResourceLimits,
        /// Kinds of every choice the selected path executes.
        kinds: core::cell::Cell<crate::ChoiceKinds>,
    }

    fn scan_program<'p, V: Clone>(
        prog: &SemProgramRef<'p>,
        context: &ScanContext<'_>,
        requests: &mut BTreeMap<crate::ChoiceKey, ChoiceRequestRef<'p>>,
        persistent_requests: &mut BTreeMap<
            (crate::ChoiceScope, crate::ChoiceKey),
            ChoiceRequestRef<'p>,
        >,
        has_repeat: &mut bool,
    ) {
        let mut env = initial_env::<V>(
            prog.ops,
            prog.n_slots,
            context.arch,
            context.profile,
            context.insn,
            context.entry,
            context.limits,
        );
        let _ = scan_ops(
            prog.ops,
            context,
            &mut env,
            requests,
            persistent_requests,
            has_repeat,
        );
    }

    fn scan_ops<'p, V: Clone>(
        ops: &'p [MicroOpRef<'p>],
        context: &ScanContext<'_>,
        env: &mut Env<V>,
        requests: &mut BTreeMap<crate::ChoiceKey, ChoiceRequestRef<'p>>,
        persistent_requests: &mut BTreeMap<
            (crate::ChoiceScope, crate::ChoiceKey),
            ChoiceRequestRef<'p>,
        >,
        has_repeat: &mut bool,
    ) -> bool {
        for op in ops {
            match *op {
                MicroOpRef::Choice { w, request, .. } => {
                    let request = request.resolve(width(w, context.insn, env));
                    context.kinds.set(
                        context
                            .kinds
                            .get()
                            .union(crate::ChoiceKinds::from_kind(request.kind)),
                    );
                    if request.scope == crate::ChoiceScope::InstructionExecution {
                        let key = request
                            .correlation
                            .expect("verified instruction-execution choice carries a key");
                        if let Some(existing) = requests.get(&key) {
                            debug_assert_eq!(*existing, request);
                        } else {
                            requests.insert(key, request);
                        }
                    } else if request.scope.is_persistent() {
                        let key = request
                            .correlation
                            .expect("verified persistent choice carries a key");
                        if let Some(existing) = persistent_requests.get(&(request.scope, key)) {
                            debug_assert_eq!(*existing, request);
                        } else {
                            persistent_requests.insert((request.scope, key), request);
                        }
                    }
                }
                MicroOpRef::StaticIf { pred, then, els } => {
                    let selected = if build_pred(pred, context.insn, env) {
                        then
                    } else {
                        els
                    };
                    if scan_ops(
                        selected,
                        context,
                        env,
                        requests,
                        persistent_requests,
                        has_repeat,
                    ) {
                        return true;
                    }
                }
                MicroOpRef::Unroll { count, body } => {
                    let count = resolve(count, context.insn, env);
                    let saved = env.enter_loop();
                    for lane in 0..count {
                        env.lane = lane;
                        if scan_ops(
                            body,
                            context,
                            env,
                            requests,
                            persistent_requests,
                            has_repeat,
                        ) {
                            env.exit_loop(saved);
                            return true;
                        }
                    }
                    env.exit_loop(saved);
                }
                MicroOpRef::VLoop { max, body, .. } => {
                    let count = resolve(max, context.insn, env);
                    let saved = env.enter_loop();
                    for lane in 0..count {
                        env.lane = lane;
                        if scan_ops(
                            body,
                            context,
                            env,
                            requests,
                            persistent_requests,
                            has_repeat,
                        ) {
                            env.exit_loop(saved);
                            return true;
                        }
                    }
                    env.exit_loop(saved);
                }
                MicroOpRef::Return(EffectSpecRef::Rep { body, latch, .. }) => {
                    *has_repeat = true;
                    scan_program::<V>(body, context, requests, persistent_requests, has_repeat);
                    scan_program::<V>(latch, context, requests, persistent_requests, has_repeat);
                    return true;
                }
                MicroOpRef::Return(_) | MicroOpRef::Fault { .. } => return true,
                _ => {}
            }
        }
        false
    }

    let mut requests = BTreeMap::new();
    let mut persistent_requests = BTreeMap::new();
    let mut has_repeat = false;
    let context = ScanContext {
        arch: ctx.arch,
        profile: &ctx.profile,
        insn,
        entry,
        limits,
        kinds: core::cell::Cell::new(crate::ChoiceKinds::NONE),
    };
    scan_program::<E::Value>(
        prog,
        &context,
        &mut requests,
        &mut persistent_requests,
        &mut has_repeat,
    );
    InstructionExecutionChoicePlan {
        requests: requests.into_values().collect(),
        persistent_requests: persistent_requests.into_values().collect(),
        has_repeat,
        choice_kinds: context.kinds.get(),
    }
}

/// Validate the lift context, snapshot the decoded instruction, verify the
/// semantic program, and interpret it. Every trust-boundary failure is returned
/// through [`LiftError`] before an emitter method is called.
pub fn run<E: IrEmitter>(
    prog: &SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    run_with_limits(prog, ctx, insn, entry, &ResourceLimits::STANDARD)
}

/// Validate and interpret a semantic program under caller-selected resource
/// limits. Validation, concrete program verification, and fidelity admission
/// all complete before the first semantic emitter call.
pub fn run_with_limits<E: IrEmitter>(
    prog: &SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    run_with_optional_prologue(prog, None, ctx, insn, entry, limits)
}

/// Interpret an instruction and its architecture-selected guard together.
///
/// The prologue consists of literal-width value operations, named register
/// reads, and guarded faults, with implicit fallthrough. Both programs are
/// verified before opening the instruction boundary. The prologue runs once,
/// before decoder memory alignment and every operation of the instruction.
/// Preserved-form and compound programs have their own execution boundaries
/// and cannot be combined with this prologue.
pub fn run_with_prologue_with_limits<E: IrEmitter>(
    prog: &SemProgram,
    prologue: &SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    run_with_optional_prologue(prog, Some(prologue), ctx, insn, entry, limits)
}

fn run_with_optional_prologue<E: IrEmitter>(
    prog: &SemProgram,
    prologue: Option<&SemProgram>,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let (insn, entry) = prepare_program_with_prologue(prog, prologue, ctx, insn, entry, limits)?;
    if let Some(descriptor) = preserved_form_descriptor(prog, limits) {
        run_preserved_form(ctx, descriptor);
        return ControlTransfer::fallthrough(DecodeTransitionIntent::Preserve, entry.fidelity)
            .map_err(Into::into);
    }
    if let Some(prologue) = prologue {
        run_instruction_prologue(prog, prologue, ctx, &insn, &entry, limits);
    }
    let control = run_verified(prog, ctx, &insn, &entry, limits).map_err(LiftError::from)?;
    if let Some(parent) = control
        .repeat()
        .and_then(|repeat| repeat.body().parent_site.as_ref())
    {
        ctx.emitter
            .arm_repeat_instruction_execution(parent.as_ref());
    }
    Ok(control)
}

fn prepare_program<E: IrEmitter>(
    prog: &SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<(ValidatedInsn, crate::dispatch::SemEntry), LiftError> {
    prepare_program_with_prologue(prog, None, ctx, insn, entry, limits)
}

fn prepare_program_with_prologue<E: IrEmitter>(
    prog: &SemProgram,
    prologue: Option<&SemProgram>,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<(ValidatedInsn, crate::dispatch::SemEntry), LiftError> {
    let mut insn = ValidatedInsn::new(ctx.arch, ctx.mode, &ctx.profile, insn, limits)?;
    insn.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
    let report = prog.verify_for_insn_with_limits(&insn, entry, limits)?;
    if let Some(prologue) = prologue {
        verify_instruction_prologue(prog, &report, prologue, &insn, entry, limits)?;
    }
    entry
        .fidelity
        .validate()
        .map_err(crate::ControlValidationError::from)?;
    preflight_program_disposition(&*ctx.emitter, prog, entry, limits)?;
    if report.requires_guarded_register_writes && !ctx.emitter.preserves_guarded_register_writes() {
        return Err(BackendCapabilityError::new("guarded-register commits")
            .with_detail("the verified program contains a conditional architectural write")
            .into());
    }
    // Architectural segmentation guards every access with a limit/attribute
    // fault, whether or not the authored program has a TrapIf of its own.
    if (report.requires_guarded_faults || ctx.segmentation_active() || prologue.is_some())
        && !ctx.emitter.preserves_guarded_faults()
    {
        return Err(BackendCapabilityError::new("guarded-fault control")
            .with_detail("the verified program contains TrapIf or segment checks")
            .into());
    }
    if report.requires_fault_reporting_loads {
        ctx.emitter.preflight_fault_reporting_load()?;
        if ctx.segmentation_active() {
            return Err(
                BackendCapabilityError::new("segmented fault-reporting load")
                    .with_detail("reporting segment faults requires an integrated memory binding")
                    .into(),
            );
        }
    }
    preflight_atomics(&report, ctx.emitter)?;
    for request in &report.fence_requests {
        ctx.emitter.preflight_fence_request(request)?;
    }
    for &reservation in &report.reservation_clears {
        ctx.emitter.preflight_reservation_clear(reservation)?;
    }
    for &policy in &report.guest_atomicity_policies {
        ctx.emitter.preflight_guest_atomicity(policy)?;
    }
    for descriptor in &report.opaque_intrinsics {
        ctx.emitter.preflight_opaque_contract(descriptor)?;
    }
    preflight_requirements(&report, ctx, &mut insn)?;
    let instruction_choices =
        collect_instruction_execution_choices(prog, ctx, &insn, entry, limits);
    if instruction_choices.has_repeat
        && !instruction_choices.requests.is_empty()
        && !ctx.emitter.supports_instruction_execution_choice_groups()
    {
        return Err(
            BackendCapabilityError::new("instruction-execution choice groups")
                .with_detail(
                    "the verified repeat root/body/latch group contains a keyed instruction choice",
                )
                .into(),
        );
    }
    ctx.emitter
        .predeclare_persistent_choices(&instruction_choices.persistent_requests)?;
    ctx.emitter.begin_instruction();
    if instruction_choices.has_repeat {
        ctx.emitter
            .predeclare_instruction_execution_choices(&instruction_choices.requests);
    }
    let mut entry = *entry;
    entry.fidelity = program_fidelity(prog, ctx, &entry, instruction_choices.choice_kinds);
    if prologue.is_some() {
        entry.fidelity.facets = entry
            .fidelity
            .facets
            .union(crate::ObservableFacets::REGISTERS)
            .union(crate::ObservableFacets::FAULTS);
    }
    ctx.emitter
        .set_recompilation_disposition(entry.recompilation);
    ctx.emitter.set_semantic_fidelity(entry.fidelity);
    Ok((insn, entry))
}

fn verify_instruction_prologue(
    prog: &SemProgram,
    report: &crate::VerifyReport,
    prologue: &SemProgram,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<(), LiftError> {
    use ImmExprRef::Lit;
    use MicroOpRef as M;

    let invalid = |reason| {
        LiftError::from(crate::vm_verify::single_error(
            crate::VerifyErrorKind::InvalidInstructionPrologue { reason },
        ))
    };
    if prog.preserved_form() || prog.compound_instruction().is_some() {
        return Err(BackendCapabilityError::new("instruction prologue")
            .with_detail("preserved-form and compound programs have separate execution boundaries")
            .into());
    }
    if prologue.preserved_form() || prologue.compound_instruction().is_some() {
        return Err(invalid(
            "the prologue cannot define a form or compound boundary",
        ));
    }
    let guard = prologue.verify_for_insn_with_limits(insn, entry, limits)?;
    if !prologue
        .ops
        .iter()
        .any(|op| matches!(op, M::TrapIf { .. } | M::TrapIfCode { .. }))
        || prologue.ops.iter().any(|op| {
            !matches!(
                op,
                M::Const {
                    val: Lit(_),
                    w: Lit(_),
                    ..
                } | M::ReadReg {
                    reg: RegRef::Named(_),
                    w: Lit(_),
                    ..
                } | M::BinOp { w: Lit(_), .. }
                    | M::UnOp { w: Lit(_), .. }
                    | M::Cmp { .. }
                    | M::Zext { w: Lit(_), .. }
                    | M::Sext { w: Lit(_), .. }
                    | M::Trunc { w: Lit(_), .. }
                    | M::Snapshot { w: Lit(_), .. }
                    | M::Select { .. }
                    | M::TrapIf { .. }
                    | M::TrapIfCode { .. }
            )
        })
    {
        return Err(invalid(
            "expected straight-line register reads, literal-width calculations and guarded faults",
        ));
    }
    checked_cost(
        ResourceKind::ProgramOps,
        limits.program_ops,
        [report.authored_ops, guard.authored_ops],
    )?;
    checked_cost(
        ResourceKind::ExpansionOps,
        limits.expansion_ops,
        [report.expansion_ops, guard.expansion_ops],
    )?;
    Ok(())
}

/// The fidelity one run reports: the program's authored declaration derived
/// for the choices its selected path executes ([`ProgramFidelity::derive`]),
/// else the dispatch entry's.
pub(crate) fn program_fidelity<E: IrEmitter>(
    prog: &SemProgramRef<'_>,
    ctx: &LiftCtx<E>,
    entry: &crate::dispatch::SemEntry,
    choice_kinds: crate::ChoiceKinds,
) -> crate::SemanticFidelity {
    match prog.fidelity() {
        Some(declared) => declared.derive(choice_kinds, ctx.emitter.preserves_fault_error_codes()),
        None => entry.fidelity,
    }
}

/// The zero-operand descriptor of a verified preserved-form program
/// ([`SemProgramRef::with_preserved_form`]); `None` for any other program.
pub(crate) fn preserved_form_descriptor(
    prog: &SemProgramRef<'_>,
    limits: &ResourceLimits,
) -> Option<crate::OpaqueIntrinsic> {
    if !prog.preserved_form() {
        return None;
    }
    let Some(MicroOpRef::OpaqueIntrinsic { descriptor, .. }) = prog.ops.first() else {
        unreachable!("a verified preserved-form program opens with its opaque boundary");
    };
    Some(
        descriptor
            .materialize_with_limits(&[], &[], limits)
            .expect("verified preserved-form descriptor must materialize"),
    )
}

/// Admit `entry`'s recompilation disposition for `prog` before any emitter
/// lifecycle callback: a preserved-form program through its dedicated
/// zero-operand boundary, every other program as an ordinary lowering.
pub(crate) fn preflight_program_disposition<E: IrEmitter>(
    emitter: &E,
    prog: &SemProgramRef<'_>,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<(), LiftError> {
    match preserved_form_descriptor(prog, limits) {
        Some(descriptor) => crate::preflight_preserved_opaque_form(
            emitter,
            entry.mnemonic,
            entry.recompilation,
            &descriptor,
            limits,
        ),
        None => {
            crate::preflight_recompilation_disposition(emitter, entry.mnemonic, entry.recompilation)
        }
    }
}

/// Execute an admitted preserved-form boundary: no semantic site and one
/// zero-argument `opaque_intrinsic`; the caller then falls through.
pub(crate) fn run_preserved_form<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    descriptor: crate::OpaqueIntrinsic,
) {
    ctx.emitter.set_semantic_site(None);
    ctx.emitter.set_terminal_semantic_site(None);
    let outputs = ctx.emitter.opaque_intrinsic(descriptor, &[]);
    debug_assert!(outputs.is_empty(), "a preserved form produced a value");
}

/// Preflight the modeled-domain requirements and encoding-derived leaves a
/// verified program raises. A program reading an encoding-derived leaf on a
/// view without an encoding takes the bytes from the code image
/// ([`ValidatedInsn::retain_image_encoding`]).
pub(crate) fn preflight_requirements<E: IrEmitter>(
    report: &crate::VerifyReport,
    ctx: &LiftCtx<E>,
    insn: &mut ValidatedInsn,
) -> Result<(), LiftError> {
    if report.requires_requirements && !ctx.emitter.preserves_requirements() {
        return Err(BackendCapabilityError::new("modeled-domain requirements")
            .with_detail("the verified program contains Require")
            .into());
    }
    if (report.requires_insn_word || report.requires_x86_fpu_opcode)
        && let Some(image) = ctx.image
    {
        insn.retain_image_encoding(image);
    }
    let insn: &dyn InsnView = insn;
    if report.requires_insn_word && insn_word(insn).is_none() {
        return Err(BackendCapabilityError::new("instruction encoding")
            .with_detail("the program reads InsnWord but the view retains no encoding")
            .into());
    }
    if report.requires_x86_fpu_opcode && x86_fpu_opcode(insn).is_none() {
        return Err(BackendCapabilityError::new("instruction encoding")
            .with_detail("the program reads X86FpuOpcode but the view has no x87 escape encoding")
            .into());
    }
    Ok(())
}

pub(crate) fn preflight_atomics<E: IrEmitter>(
    report: &crate::VerifyReport,
    emitter: &E,
) -> Result<(), crate::BackendCapabilityError> {
    if report.requires_general_atomics {
        emitter.preflight_atomic_contract()?;
    }
    if report.requires_unprivileged_atomics {
        emitter.preflight_unprivileged_atomic_contract()?;
    }
    if report.requires_unprivileged_exclusives {
        emitter.preflight_unprivileged_exclusive_contract()?;
    }
    Ok(())
}

/// Validate and execute a static repeat body or latch while extending the
/// parent instruction terminal's semantic provenance path.
///
/// Emitted sites retain the parent program identity and are rooted at
/// `parent.path() + RepBody/RepLatch`; child operations then append their own
/// `Op(...)` path. This prevents loop expansion from manufacturing unrelated
/// provenance roots.
pub fn run_repeat_program_with_limits<E: IrEmitter>(
    prog: &SemProgram,
    part: RepeatProgramPart,
    parent: &SemanticSite,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let mut insn = ValidatedInsn::new(ctx.arch, ctx.mode, &ctx.profile, insn, limits)?;
    insn.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
    let report = prog.verify_for_insn_with_limits(&insn, entry, limits)?;
    entry
        .fidelity
        .validate()
        .map_err(crate::ControlValidationError::from)?;
    crate::preflight_recompilation_disposition(&*ctx.emitter, entry.mnemonic, entry.recompilation)?;
    if report.requires_guarded_register_writes && !ctx.emitter.preserves_guarded_register_writes() {
        return Err(BackendCapabilityError::new("guarded-register commits")
            .with_detail("the verified program contains a conditional architectural write")
            .into());
    }
    if report.requires_guarded_faults && !ctx.emitter.preserves_guarded_faults() {
        return Err(BackendCapabilityError::new("guarded-fault control")
            .with_detail("the verified repeat subprogram contains TrapIf")
            .into());
    }
    if report.requires_fault_reporting_loads {
        ctx.emitter.preflight_fault_reporting_load()?;
        if ctx.segmentation_active() {
            return Err(
                BackendCapabilityError::new("segmented fault-reporting load")
                    .with_detail("reporting segment faults requires an integrated memory binding")
                    .into(),
            );
        }
    }
    preflight_atomics(&report, ctx.emitter)?;
    for request in &report.fence_requests {
        ctx.emitter.preflight_fence_request(request)?;
    }
    for &reservation in &report.reservation_clears {
        ctx.emitter.preflight_reservation_clear(reservation)?;
    }
    for &policy in &report.guest_atomicity_policies {
        ctx.emitter.preflight_guest_atomicity(policy)?;
    }
    for descriptor in &report.opaque_intrinsics {
        ctx.emitter.preflight_opaque_contract(descriptor)?;
    }
    preflight_requirements(&report, ctx, &mut insn)?;

    // A verified root at nesting depth N needs at most `2*N - 1` path
    // elements. The parent contributes its complete terminal path and one
    // relationship element. Check the composed maximum before emitter mutation.
    let path_limit = limits.nesting_depth.saturating_mul(2).saturating_add(3);
    let composed_path = u64::try_from(parent.path().len())
        .unwrap_or(u64::MAX)
        .saturating_add(report.max_nesting_depth.saturating_mul(2));
    if composed_path > path_limit {
        return Err(crate::LimitExceeded::new(
            crate::ResourceKind::NestingDepth,
            path_limit,
            composed_path,
        )
        .into());
    }
    debug_assert!(parent.validate_with_limits(limits).is_ok());
    if !ctx
        .emitter
        .can_continue_repeat_instruction_execution(parent.as_ref())
    {
        return Err(
            BackendCapabilityError::new("static repeat instruction continuation")
                .with_detail("the repeat child does not belong to the emitter's active root")
                .into(),
        );
    }
    ctx.emitter.set_semantic_fidelity(entry.fidelity);
    ctx.emitter
        .set_recompilation_disposition(entry.recompilation);
    let mut hooks = StaticHooks;
    into_static_effect(
        run_borrowed_verified_with_prefix(
            prog,
            ctx,
            &insn,
            entry,
            &mut hooks,
            limits,
            Some((parent, part)),
        ),
        entry.fidelity,
        limits,
    )
    .map_err(Into::into)
}

/// Explicitly named checked alias of [`run`]. Decoder/context validation and
/// semantic verification both complete before any emitter method is called.
pub fn run_checked<E: IrEmitter>(
    prog: &SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    run(prog, ctx, insn, entry)
}

fn run_verified<E: IrEmitter>(
    prog: &SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, crate::ControlValidationError> {
    let mut hooks = StaticHooks;
    into_static_effect(
        run_borrowed_verified(prog, ctx, insn, entry, &mut hooks, limits),
        entry.fidelity,
        limits,
    )
}

fn run_instruction_prologue<E: IrEmitter>(
    prog: &SemProgram,
    prologue: &SemProgram,
    ctx: &mut LiftCtx<E>,
    insn: &ValidatedInsn,
    entry: &crate::dispatch::SemEntry,
    limits: &ResourceLimits,
) {
    let mut env = initial_env::<E::Value>(
        prologue.ops,
        prologue.n_slots,
        ctx.arch,
        &ctx.profile,
        insn,
        entry,
        limits,
    );
    env.record_op_sites = false;
    let identity = SemanticProgramIdentityRef::try_new(
        prog.explicit_identity().unwrap_or(entry.mnemonic),
        prog.revision(),
        limits,
    )
    .expect("verified semantic program identity must remain valid");
    let mut site = SemanticExecutionSite {
        identity,
        path: SmallVec::new(),
    };
    ctx.emitter.set_semantic_site(None);
    let effect = exec(
        prologue.ops,
        ctx,
        insn,
        entry,
        &mut env,
        &mut StaticHooks,
        &mut site,
    );
    debug_assert!(
        effect.is_none(),
        "verified prologue has no explicit terminal"
    );
}

pub(crate) trait RuntimeHooks<'p, E: IrEmitter> {
    fn choice(&mut self, emitter: &mut E, request: ChoiceRequestRef<'p>) -> E::Value;
    fn fault(&mut self, emitter: &mut E, kind: FaultKindRef<'p>);
    fn trap_if(&mut self, emitter: &mut E, cond: E::Value, kind: FaultKindRef<'p>);
    /// [`Self::trap_if`] reporting `code` as the fault's error code when the
    /// emitter retains error codes, else the plain guarded fault.
    fn trap_if_with_error_code(
        &mut self,
        emitter: &mut E,
        cond: E::Value,
        kind: FaultKindRef<'p>,
        code: E::Value,
    );
    fn require(&mut self, emitter: &mut E, cond: E::Value, reason: &'p str);
}

struct StaticHooks;

impl<E: IrEmitter> RuntimeHooks<'static, E> for StaticHooks {
    fn choice(&mut self, emitter: &mut E, request: ChoiceRequestRef<'static>) -> E::Value {
        emitter.choice(request)
    }

    fn fault(&mut self, emitter: &mut E, kind: FaultKindRef<'static>) {
        emitter.fault(kind);
    }

    fn trap_if(&mut self, emitter: &mut E, cond: E::Value, kind: FaultKindRef<'static>) {
        emitter.trap_if(cond, kind);
    }

    fn trap_if_with_error_code(
        &mut self,
        emitter: &mut E,
        cond: E::Value,
        kind: FaultKindRef<'static>,
        code: E::Value,
    ) {
        if emitter.preserves_fault_error_codes() {
            emitter.trap_if_with_error_code(cond, kind, code);
        } else {
            emitter.trap_if(cond, kind);
        }
    }

    fn require(&mut self, emitter: &mut E, cond: E::Value, reason: &'static str) {
        emitter.require(cond, reason);
    }
}

pub(crate) enum VmControlEffect<'p, V> {
    FallThrough,
    Jump {
        target: Target<V>,
    },
    Branch {
        cond: V,
        taken: Target<V>,
        fallthrough: u64,
        delay_slots: u8,
        annul: crate::AnnulRule,
    },
    Call {
        target: Target<V>,
        return_to: u64,
        link: ControlLinkValue<V>,
        timing: LinkTiming,
    },
    Return {
        target: Option<V>,
        mode: crate::ModeSwitch,
    },
    Trap {
        kind: FaultKindRef<'p>,
        payload: TrapPayload,
    },
    ConditionalTrap {
        cond: V,
        kind: FaultKindRef<'p>,
        payload: TrapPayload,
        fallthrough: ControlTarget<V>,
    },
    Rep {
        cond: V,
        body: &'p SemProgramRef<'p>,
        latch: &'p SemProgramRef<'p>,
        entry: crate::SemEntry,
        parent_site: Box<SemanticSite>,
    },
    LoopLatch {
        cond: V,
    },
    Switch {
        value: V,
        cases: Vec<(ControlCaseConstant, u64)>,
        default: u64,
    },
    Stop {
        reason: crate::ControlStopReason,
    },
}

fn into_static_effect<V: Clone>(
    effect: VmControlEffect<'static, V>,
    fidelity: crate::SemanticFidelity,
    limits: &ResourceLimits,
) -> Result<SemanticControl<V>, crate::ControlValidationError> {
    let transfer = match effect {
        VmControlEffect::FallThrough => {
            ControlTransfer::fallthrough(DecodeTransitionIntent::Preserve, fidelity)?
        }
        VmControlEffect::Jump { target } => {
            let (target, context) = unified_target(target);
            ControlTransfer::jump(
                target,
                context,
                ControlSchedule::InstructionBoundary,
                fidelity,
            )?
        }
        VmControlEffect::Branch {
            cond,
            taken,
            fallthrough,
            delay_slots,
            annul,
        } => {
            let (taken, taken_context) = unified_target(taken);
            let delay = match (delay_slots, annul) {
                (0, crate::AnnulRule::None) => ControlDelayPlan::None,
                (0, _) => {
                    return Err(crate::ControlValidationError::LegacyControl(
                        "annulment requires at least one delay slot",
                    ))
                }
                (count, crate::AnnulRule::None) => {
                    ControlDelayPlan::always(count, DelaySlotCommitPolicy::PerInstruction)?
                }
                (count, crate::AnnulRule::AnnulIfNotTaken) => {
                    ControlDelayPlan::taken_only(count, DelaySlotCommitPolicy::PerInstruction)?
                }
            };
            ControlTransfer::branch(
                cond,
                taken,
                taken_context,
                ControlTarget::Direct(fallthrough),
                DecodeTransitionIntent::Preserve,
                delay,
                fidelity,
            )?
        }
        VmControlEffect::Call {
            target,
            return_to,
            link,
            timing,
        } => {
            let (target, target_context) = unified_target(target);
            ControlTransfer::call_target(
                target,
                target_context,
                Some((
                    ControlTarget::Direct(return_to),
                    DecodeTransitionIntent::Preserve,
                    fidelity,
                )),
                ControlLink::new(link, timing),
                ControlSchedule::InstructionBoundary,
                fidelity,
            )?
        }
        VmControlEffect::Return {
            target: Some(target),
            mode,
        } => ControlTransfer::resolved_return(
            ControlTarget::Indirect(target),
            unified_mode(mode),
            ControlSchedule::InstructionBoundary,
            fidelity,
        )?,
        VmControlEffect::Return { target: None, .. } => ControlTransfer::unresolved_return(
            UnresolvedControlTarget::new(UnresolvedControlReason::MissingTargetValue),
            fidelity,
        )?,
        VmControlEffect::Trap { kind, payload } => {
            ControlTransfer::trap(ControlTrap::new(kind, payload), fidelity)?
        }
        VmControlEffect::ConditionalTrap {
            cond,
            kind,
            payload,
            fallthrough,
        } => ControlTransfer::conditional_trap(
            cond,
            ControlTrap::new(kind, payload),
            fallthrough,
            DecodeTransitionIntent::Preserve,
            fidelity,
        )?,
        VmControlEffect::Rep {
            cond,
            body,
            latch,
            entry,
            parent_site,
        } => ControlTransfer::repeat_loop(
            cond,
            StaticRepeat {
                body,
                latch,
                entry,
                parent_site: Some(*parent_site),
            },
            ControlTarget::NextInstruction,
            DecodeTransitionIntent::Preserve,
            fidelity,
        )?,
        VmControlEffect::LoopLatch { cond } => ControlTransfer::loop_latch(cond),
        VmControlEffect::Stop { reason } => {
            ControlTransfer::stop(crate::ControlStop::new(reason), fidelity)?
        }
        VmControlEffect::Switch {
            value,
            cases,
            default,
        } => {
            let cases = cases
                .into_iter()
                .map(|(value, target)| {
                    (
                        value,
                        ControlTarget::Direct(target),
                        DecodeTransitionIntent::Preserve,
                    )
                })
                .collect();
            ControlTransfer::switch(
                value,
                cases,
                (
                    ControlTarget::Direct(default),
                    DecodeTransitionIntent::Preserve,
                ),
                fidelity,
                limits,
            )?
        }
    };
    transfer.validate_constructed_with_widths(limits, |_| None)?;
    Ok(transfer)
}

fn unified_target<V>(target: Target<V>) -> (ControlTarget<V>, DecodeTransitionIntent) {
    match target {
        Target::Direct { va, mode } => (ControlTarget::Direct(va), unified_mode(mode)),
        Target::Indirect { value, mode } => (ControlTarget::Indirect(value), unified_mode(mode)),
    }
}

const fn unified_mode(mode: crate::ModeSwitch) -> DecodeTransitionIntent {
    match mode {
        crate::ModeSwitch::Same => DecodeTransitionIntent::Preserve,
        crate::ModeSwitch::To(mode) => DecodeTransitionIntent::ToMode(mode),
        crate::ModeSwitch::AddressBit { bit, set, clear } => {
            DecodeTransitionIntent::TargetAddressBit { bit, set, clear }
        }
        crate::ModeSwitch::Dynamic => DecodeTransitionIntent::Dynamic,
    }
}

pub(crate) fn run_borrowed_verified<'p, E, H>(
    prog: &SemProgramRef<'p>,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    hooks: &mut H,
    limits: &ResourceLimits,
) -> VmControlEffect<'p, E::Value>
where
    E: IrEmitter,
    H: RuntimeHooks<'p, E>,
{
    run_borrowed_verified_with_prefix(prog, ctx, insn, entry, hooks, limits, None)
}

pub(crate) fn run_borrowed_verified_with_prefix<'p, E, H>(
    prog: &SemProgramRef<'p>,
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    hooks: &mut H,
    limits: &ResourceLimits,
    prefix: Option<(&SemanticSite, RepeatProgramPart)>,
) -> VmControlEffect<'p, E::Value>
where
    E: IrEmitter,
    H: RuntimeHooks<'p, E>,
{
    let mut env = initial_env::<E::Value>(
        prog.ops,
        prog.n_slots,
        ctx.arch,
        &ctx.profile,
        insn,
        entry,
        limits,
    );
    // A repeat instruction's body and latch are separate runs that communicate
    // through the architectural flags the body writes and the latch reads, so
    // the consumer's per-instruction demand must not reach inside them.
    env.flag_demand = if prefix.is_some() {
        FlagDemand::ALL
    } else {
        ctx.flag_demand()
    };
    env.dead_ops = demand_dead_ops(prog, ctx, insn, &mut env);
    if ctx.segmentation_active() {
        env.written_operands = written_operands(prog.ops, insn, &env);
    }
    let root_identity = SemanticProgramIdentityRef::try_new(
        prog.explicit_identity().unwrap_or(entry.mnemonic),
        prog.revision(),
        limits,
    )
    .expect("verified semantic program identity must remain valid");
    let identity = prefix.map_or(root_identity, |(parent, _)| parent.program().as_ref());
    let mut path = SmallVec::new();
    if let Some((parent, part)) = prefix {
        path.extend_from_slice(parent.path());
        path.push(part.path_element());
    }
    let mut site = SemanticExecutionSite { identity, path };
    ctx.emitter.set_semantic_site(None);
    ctx.emitter.set_terminal_semantic_site(None);
    ctx.emitter
        .set_compound_instruction(prog.compound_instruction());
    if prefix.is_none() {
        start_memory_alignment(ctx, insn, hooks, &mut env);
    }
    let effect = match exec(prog.ops, ctx, insn, entry, &mut env, hooks, &mut site) {
        Some(effect) => effect,
        None => {
            let mut terminal_path = site.path.clone();
            terminal_path.push(SemanticPathElement::ImplicitTerminal);
            let terminal_site =
                install_terminal_site(ctx.emitter, identity, &terminal_path, limits);
            finish(EffectSpecRef::FallThrough, insn, entry, &env, terminal_site)
        }
    };
    ctx.emitter.set_semantic_site(None);
    effect
}

fn start_memory_alignment<'p, E, H>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    hooks: &mut H,
    env: &mut Env<E::Value>,
) where
    E: IrEmitter,
    H: RuntimeHooks<'p, E>,
{
    let Some(requirement) = insn.memory_alignment() else {
        return;
    };
    if insn.memory_alignment_on_operand_use() {
        env.pending_alignment = Some(requirement);
    } else {
        emit_memory_alignment_guard(ctx, insn, hooks, requirement);
    }
}

/// The alignment check uses the operand's linear address. The program's
/// individual memory accesses check segment limits and permissions.
fn emit_memory_alignment_guard<'p, E, H>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    hooks: &mut H,
    requirement: crate::MemoryAlignmentRequirement,
) where
    E: IrEmitter,
    H: RuntimeHooks<'p, E>,
{
    let operand = usize::from(requirement.operand);
    let address = ctx.operand_guest_address_unchecked(insn, operand);
    // Every admitted alignment is at most 128 bytes, so the low byte decides.
    let low = ctx.emitter.trunc(address, 8);
    let mask = ctx.emitter.imm(u64::from(requirement.bytes - 1), 8);
    let offset = ctx.emitter.binop(BinOp::And, low, mask, 8);
    let zero = ctx.emitter.imm(0, 8);
    let mut misaligned = ctx.emitter.compare(CmpOp::Ne, offset, zero);
    if let Some(waiver) = requirement.waiver {
        let bits = waiver.register.bits;
        let value = ctx.emitter.reg(waiver.register);
        let bit = ctx.emitter.imm(1u64 << waiver.bit, bits);
        let selected = ctx.emitter.binop(BinOp::And, value, bit, bits);
        let clear = ctx.emitter.imm(0, bits);
        let enforced = ctx.emitter.compare(CmpOp::Eq, selected, clear);
        misaligned = ctx.emitter.binop(BinOp::And, misaligned, enforced, 1);
    }
    if let Some(lanes @ 1..=64) = insn.memory_alignment_mask_lanes()
        && let Some(mask) = insn.write_mask()
    {
        let writemask = ctx.emitter.reg(RegisterDesc::new(mask.reg, 64));
        let lanes = ctx.emitter.imm(u64::MAX >> (64 - lanes), 64);
        let enabled = ctx.emitter.binop(BinOp::And, writemask, lanes, 64);
        let zero = ctx.emitter.imm(0, 64);
        let active = ctx.emitter.compare(CmpOp::Ne, enabled, zero);
        misaligned = ctx.emitter.binop(BinOp::And, misaligned, active, 1);
    }
    hooks.trap_if(ctx.emitter, misaligned, requirement.fault);
}

/// Run a slice of ops; `Some` once a `RETURN` (or a static-if/unroll body that
/// returned) fires, `None` if the slice ran to completion.
fn exec<'p, E: IrEmitter, H: RuntimeHooks<'p, E>>(
    ops: &'p [MicroOpRef<'p>],
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    env: &mut Env<E::Value>,
    hooks: &mut H,
    site: &mut SemanticExecutionSite<'_>,
) -> Option<VmControlEffect<'p, E::Value>> {
    exec_indexed(ops, ctx, insn, entry, env, hooks, site, 0)
}

#[allow(clippy::too_many_arguments)]
fn exec_indexed<'p, E: IrEmitter, H: RuntimeHooks<'p, E>>(
    ops: &'p [MicroOpRef<'p>],
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    env: &mut Env<E::Value>,
    hooks: &mut H,
    site: &mut SemanticExecutionSite<'_>,
    index_base: usize,
) -> Option<VmControlEffect<'p, E::Value>> {
    for (op_index, op) in ops.iter().enumerate() {
        if env.dead_ops.contains(&op_address(op)) {
            continue;
        }
        site.path.push(SemanticPathElement::Op(
            u32::try_from(op_index + index_base).expect("verified program-op index must fit u32"),
        ));
        let operand = semantic_operand_site(*op);
        let lane = semantic_lane(*op, insn, env, &site.path);
        let pc_derived_constant = semantic_pc_derived_constant(*op, insn, env);
        if env.record_op_sites {
            install_site(
                ctx.emitter,
                site.identity,
                &site.path,
                operand,
                lane,
                pc_derived_constant,
                &env.limits,
            );
        }
        if let Some(requirement) = env.pending_alignment
            && operand.is_some_and(|site| site.index() == requirement.operand)
        {
            env.pending_alignment = None;
            emit_memory_alignment_guard(ctx, insn, hooks, requirement);
        }
        match resolve_computed_register(*op, insn, env) {
            MicroOpRef::ReadOp { dst, op, w } => {
                let bits = width(w, insn, env);
                let access = if env.written_operands & (1u64 << op.min(63)) != 0 {
                    SegmentAccess::Write
                } else {
                    SegmentAccess::Read
                };
                let v = ctx.read_operand_with_access(insn, op as usize, bits, access);
                env.set(dst, v, bits);
            }
            MicroOpRef::WriteOp { op, src } => {
                let v = widen_simd_write(ctx, insn, op as usize, env.get(src), env.bits(src));
                let wrote_pc = ctx.write_dst(insn, op as usize, v.clone());
                if wrote_pc {
                    env.pc_write = Some(v);
                }
            }
            MicroOpRef::WriteMasked {
                op,
                src,
                elem_bits,
                lanes,
            } => {
                let computed = env.get(src);
                let v = match insn.write_mask() {
                    Some(wm) => {
                        let eb = width(elem_bits, insn, env);
                        let n = width(lanes, insn, env);
                        let total = eb.saturating_mul(n);
                        let mask = ctx.emitter.reg(RegisterDesc::new(wm.reg, 64));
                        // The merged destination's old value: the first
                        // access of a destination operand.
                        let old = ctx.read_operand_with_access(
                            insn,
                            op as usize,
                            total,
                            SegmentAccess::Write,
                        );
                        ctx.emitter
                            .mask_blend(computed, old, mask, eb, n, wm.zeroing)
                    }
                    None => computed,
                };
                let wrote_pc = ctx.write_dst(insn, op as usize, v.clone());
                if wrote_pc {
                    env.pc_write = Some(v);
                }
            }
            MicroOpRef::EffAddr { dst, op } => {
                // The context forms the address at the operand's address size
                // and zero-extends it, never narrowing, to the mode's width
                // (`LiftCtx::effective_address_bits`). That is the value's
                // width; recording it at a narrower attribute (`AddrWidth` of a
                // string instruction under `67`) would declare a 16-bit input
                // to an opaque intrinsic that actually receives 32 bits.
                let v = ctx.effective_address(insn, op as usize);
                let bits = ctx.effective_address_bits(insn, op as usize);
                env.set(dst, v, bits);
                env.set_tag(dst, operand_segment_tag(ctx, insn, op));
            }
            MicroOpRef::EffOffset { dst, op } => {
                // As `EffAddr`, without the flat model's FS/GS base. Under the
                // architectural model the offset is the same value, and it
                // stays an offset in the operand's segment.
                let v = ctx.effective_offset(insn, op as usize);
                let bits = ctx.effective_address_bits(insn, op as usize);
                env.set(dst, v, bits);
                env.set_tag(dst, operand_segment_tag(ctx, insn, op));
            }
            MicroOpRef::ApplyWriteback { op } => match insn.operand(op as usize) {
                OperandView::Memory(memory) => ctx.apply_writeback(&memory),
                _ => unreachable!("verified ApplyWriteback operand must be memory"),
            },
            MicroOpRef::ApplyWritebackCond { op, cond } => match insn.operand(op as usize) {
                OperandView::Memory(memory) => ctx.apply_writeback_cond(&memory, env.get(cond)),
                _ => unreachable!("verified conditional writeback operand must be memory"),
            },
            MicroOpRef::MemBase { dst, op } => {
                let OperandView::Memory(memory) = insn.operand(op as usize) else {
                    unreachable!("verified MemBase operand must be memory");
                };
                let (v, bits) = match memory.base {
                    Some(base) => (ctx.read_address_register(base), base.bits),
                    None => (ctx.emitter.imm(0, env.addr_bits), env.addr_bits),
                };
                env.set(dst, v, bits);
                let tag = operand_segment_tag(ctx, insn, op).or_else(|| {
                    let segment = memory.segment?;
                    (insn.mvex().is_none()
                        && memory.index.is_some_and(|(index, _)| index.bits > 64)
                        && matches!(segment, crate::Segment::Fs | crate::Segment::Gs)
                        && ctx.arch.addressing.segment_base(segment).is_some())
                    .then_some(SegTag::Segment(segment))
                });
                env.set_tag(dst, tag);
            }
            MicroOpRef::MemIndex { dst, op } => {
                let (v, bits) = match insn.operand(op as usize) {
                    OperandView::Memory(mv) => match mv.index {
                        Some((r, _)) => (ctx.read_address_register(r), r.bits),
                        None => (ctx.emitter.imm(0, env.addr_bits), env.addr_bits),
                    },
                    _ => unreachable!("verified MemIndex operand must be memory"),
                };
                env.set(dst, v, bits);
            }
            MicroOpRef::Const { dst, val, w } => {
                let bits = width(w, insn, env);
                let n = resolve(val, insn, env);
                let v = if n < 0 {
                    ctx.emitter.imm_signed(n, bits)
                } else {
                    ctx.emitter.imm(n as u64, bits)
                };
                env.set(dst, v, bits);
            }
            MicroOpRef::Choice { dst, w, request } => {
                let bits = width(w, insn, env);
                let v = hooks.choice(ctx.emitter, request.resolve(bits));
                env.set(dst, v, bits);
            }
            MicroOpRef::ReadReg { dst, reg, w } => {
                let bits = width(w, insn, env);
                let v = match reg {
                    RegRef::Named(id) | RegRef::Raw(id) => {
                        ctx.emitter.reg(RegisterDesc::new(id, bits))
                    }
                    RegRef::RebasedOperand {
                        operand,
                        base,
                        from_cid,
                        xor,
                        ..
                    } => ctx.emitter.reg(RegisterDesc::new(
                        rebased_register(insn, operand, base, from_cid, xor),
                        bits,
                    )),
                    RegRef::StackPointer => ctx.emitter.reg(RegisterDesc::new(env.stack.id, bits)),
                    RegRef::Indexed {
                        base,
                        index,
                        count,
                        index_bits,
                    } => {
                        let bank = crate::IndexedRegisterBank::new(base, count, index_bits, bits)
                            .expect("verified indexed register bank remains valid");
                        ctx.emitter.read_indexed_register(bank, env.get(index))
                    }
                    RegRef::DecodedOperand {
                        operand,
                        parent_bits,
                        ..
                    } => ctx.read_decoded_register_parent(insn, usize::from(operand), parent_bits),
                };
                env.set(dst, v, bits);
                if ctx.segmentation_active() {
                    env.set_tag(dst, register_segment_tag(ctx, insn, reg));
                }
            }
            MicroOpRef::ReadRegComputed { .. }
            | MicroOpRef::WriteRegComputed { .. }
            | MicroOpRef::WriteRegCondComputed { .. } => {
                unreachable!("computed register ops are resolved to named ones above")
            }
            MicroOpRef::WriteReg { reg, src, w } => {
                let bits = width(w, insn, env);
                let v = env.get(src);
                match reg {
                    RegRef::Named(id) => {
                        let desc = RegisterDesc::new(id, bits);
                        // A program that names a declared flag register by
                        // storage is subject to the same consumer demand as
                        // `WriteFlag`; `DF` and other non-conceptual flag-role
                        // registers are never suppressed.
                        if id == env.stack.id && ctx.segmentation_active() {
                            // An implicit stack-pointer update by name (LEAVE's
                            // `SP <- BP`) is sized by the stack segment like
                            // `RegRef::StackPointer`.
                            ctx.write_stack_pointer(desc, v);
                        } else if !ctx.flag_write_suppressed_with_demand(desc, env.flag_demand) {
                            ctx.emitter.write_reg(desc, v);
                        }
                    }
                    RegRef::StackPointer => {
                        ctx.write_stack_pointer(RegisterDesc::new(env.stack.id, bits), v)
                    }
                    RegRef::Raw(id) => ctx.emitter.write_reg(RegisterDesc::new(id, bits), v),
                    RegRef::RebasedOperand {
                        operand,
                        base,
                        from_cid,
                        xor,
                        ..
                    } => ctx.emitter.write_reg(
                        RegisterDesc::new(
                            rebased_register(insn, operand, base, from_cid, xor),
                            bits,
                        ),
                        v,
                    ),
                    RegRef::Indexed {
                        base,
                        index,
                        count,
                        index_bits,
                    } => {
                        let bank = crate::IndexedRegisterBank::new(base, count, index_bits, bits)
                            .expect("verified indexed register bank remains valid");
                        ctx.emitter.write_indexed_register(bank, env.get(index), v);
                    }
                    RegRef::DecodedOperand {
                        operand,
                        parent_bits,
                        extension,
                    } => {
                        let wrote_pc = ctx.write_decoded_register(
                            insn,
                            usize::from(operand),
                            v,
                            parent_bits,
                            extension,
                        );
                        if wrote_pc {
                            env.pc_write = Some(env.get(src));
                        }
                    }
                }
            }
            MicroOpRef::WriteRegCond { reg, src, cond, w } => {
                let bits = width(w, insn, env);
                let value = env.get(src);
                let predicate = env.get(cond);
                match reg {
                    RegRef::Named(id) => {
                        let desc = RegisterDesc::new(id, bits);
                        if !ctx.flag_write_suppressed_with_demand(desc, env.flag_demand) {
                            ctx.emitter.write_reg_cond_with_policy(
                                desc,
                                value,
                                predicate,
                                crate::RegisterWritePolicy::Default,
                            );
                        }
                    }
                    RegRef::StackPointer => ctx.emitter.write_reg_cond_with_policy(
                        RegisterDesc::new(env.stack.id, bits),
                        value,
                        predicate,
                        crate::RegisterWritePolicy::Default,
                    ),
                    RegRef::Raw(id) => ctx.emitter.write_reg_cond_with_policy(
                        RegisterDesc::new(id, bits),
                        value,
                        predicate,
                        crate::RegisterWritePolicy::Default,
                    ),
                    RegRef::RebasedOperand {
                        operand,
                        base,
                        from_cid,
                        xor,
                        ..
                    } => ctx.emitter.write_reg_cond_with_policy(
                        RegisterDesc::new(
                            rebased_register(insn, operand, base, from_cid, xor),
                            bits,
                        ),
                        value,
                        predicate,
                        crate::RegisterWritePolicy::Default,
                    ),
                    RegRef::DecodedOperand {
                        operand,
                        parent_bits,
                        extension,
                    } => {
                        ctx.write_decoded_register_cond(
                            insn,
                            usize::from(operand),
                            value,
                            predicate,
                            parent_bits,
                            extension,
                        );
                    }
                    RegRef::Indexed {
                        base,
                        index,
                        count,
                        index_bits,
                    } => {
                        let bank = crate::IndexedRegisterBank::new(base, count, index_bits, bits)
                            .expect("verified indexed register bank remains valid");
                        for slot in 0..bank.count() {
                            let constant = ctx.emitter.imm(u64::from(slot), bank.index_bits());
                            let selected =
                                ctx.emitter
                                    .compare(crate::CmpOp::Eq, env.get(index), constant);
                            let active = ctx.emitter.binop(
                                crate::BinOp::And,
                                selected,
                                predicate.clone(),
                                1,
                            );
                            ctx.emitter.write_reg_cond_with_policy(
                                bank.register(slot).expect("verified bank member"),
                                value.clone(),
                                active,
                                crate::RegisterWritePolicy::Default,
                            );
                        }
                    }
                }
            }
            MicroOpRef::ReadFlag { dst, flag } => {
                let v = ctx.read_flag(flag);
                env.set(dst, v, 1);
            }
            MicroOpRef::WriteFlag { flag, src } => {
                let v = env.get(src);
                ctx.write_flag_with_demand(flag, v, env.flag_demand);
            }
            MicroOpRef::BinOp { dst, op, a, b, w } => {
                let bits = width(w, insn, env);
                // Offset arithmetic: an untagged displacement added to (or
                // subtracted from) a segment offset stays in that segment.
                let tag = match (op, env.tag(a), env.tag(b)) {
                    (BinOp::Add | BinOp::Sub, Some(t), None) => Some(t),
                    (BinOp::Add, None, Some(t)) => Some(t),
                    _ => None,
                };
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.binop(op, a, b, bits);
                env.set(dst, v, binop_result_bits(op, bits));
                env.set_tag(dst, tag);
            }
            MicroOpRef::UnOp { dst, op, a, w } => {
                let bits = width(w, insn, env);
                let a = env.get(a);
                let v = ctx.emitter.unop(op, a, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::Cmp { dst, op, a, b } => {
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.compare(op, a, b);
                env.set(dst, v, 1);
            }
            MicroOpRef::Zext { dst, a: src, w } => {
                let bits = width(w, insn, env);
                let tag = env.tag(src);
                let a = env.get(src);
                let v = ctx.emitter.zext(a, bits);
                env.set(dst, v, bits);
                env.set_tag(dst, tag);
            }
            MicroOpRef::Sext { dst, a: src, w } => {
                let bits = width(w, insn, env);
                let tag = env.tag(src);
                let a = env.get(src);
                let v = ctx.emitter.sext(a, bits);
                env.set(dst, v, bits);
                env.set_tag(dst, tag);
            }
            MicroOpRef::Trunc { dst, a: src, w } => {
                let bits = width(w, insn, env);
                let tag = env.tag(src);
                let a = env.get(src);
                let v = ctx.emitter.trunc(a, bits);
                env.set(dst, v, bits);
                env.set_tag(dst, tag);
            }
            MicroOpRef::Snapshot { dst, a: src, w } => {
                let bits = width(w, insn, env);
                let tag = env.tag(src);
                let a = env.get(src);
                let v = ctx.emitter.snapshot(a, bits);
                env.set(dst, v, bits);
                env.set_tag(dst, tag);
            }
            MicroOpRef::Load { dst, addr, w } => {
                let bits = width(w, insn, env);
                let mut request = ctx.default_memory_request(bits);
                let addr = request_address(ctx, env, addr, &mut request, SegmentAccess::Read, None);
                let v = ctx.emitter.load(addr, request);
                env.set(dst, v, bits);
            }
            MicroOpRef::LoadCond { dst, addr, cond, w } => {
                let bits = width(w, insn, env);
                let mut request = ctx.default_memory_request(bits).conventional_guarded_load();
                let guard = Some(env.get(cond));
                let addr =
                    request_address(ctx, env, addr, &mut request, SegmentAccess::Read, guard);
                let cond = env.get(cond);
                let v = ctx.emitter.load_cond(addr, cond, request);
                env.set(dst, v, bits);
            }
            MicroOpRef::LoadTry {
                dst,
                fault,
                addr,
                cond,
                w,
            } => {
                let bits = width(w, insn, env);
                let mut request = ctx.default_memory_request(bits).conventional_guarded_load();
                // Reporting accesses require a flat, fully formed address.
                // Architectural segmentation faults cannot be flattened into
                // an exceptional TrapIf before the reporting boundary. An
                // effective address wider than the mode's (`67` in 16-bit
                // code) is accessed in full, never narrowed.
                let address = unsegmented_slot_address(ctx, env, addr, &mut request);
                let (value, failed) = ctx.emitter.load_try(address, env.get(cond), request);
                env.set(dst, value, bits);
                env.set(fault, failed, 1);
            }
            MicroOpRef::Store { addr, src } => {
                let bits = env.bits(src);
                let mut request = ctx.default_memory_request(bits);
                let addr =
                    request_address(ctx, env, addr, &mut request, SegmentAccess::Write, None);
                let src = env.get(src);
                ctx.emitter.store(addr, src, request);
            }
            MicroOpRef::LoadContractCond {
                dst,
                addr,
                cond,
                w,
                contract,
            } => {
                let bits = width(w, insn, env);
                let mut request = contract.request(ctx, bits).conventional_guarded_load();
                request.aarch64_non_temporal_pair_read = insn.aarch64_non_temporal_pair_read();
                let addr = unsegmented_slot_address(ctx, env, addr, &mut request);
                let cond = env.get(cond);
                let v = ctx.emitter.load_cond(addr, cond, request);
                env.set(dst, v, bits);
            }
            MicroOpRef::StoreContractCond {
                addr,
                src,
                cond,
                contract,
            } => {
                let bits = env.bits(src);
                let mut request = contract.request(ctx, bits).conventional_guarded_store();
                let addr = unsegmented_slot_address(ctx, env, addr, &mut request);
                let (src, cond) = (env.get(src), env.get(cond));
                ctx.emitter.store_cond(addr, src, cond, request);
            }
            MicroOpRef::LoadContract {
                dst,
                addr,
                w,
                contract,
            } => {
                let bits = width(w, insn, env);
                let mut request = contract.request(ctx, bits);
                request.aarch64_non_temporal_pair_read = insn.aarch64_non_temporal_pair_read();
                let addr = request_address(ctx, env, addr, &mut request, SegmentAccess::Read, None);
                let v = ctx.emitter.load(addr, request);
                env.set(dst, v, bits);
            }
            MicroOpRef::StoreContract {
                addr,
                src,
                contract,
            } => {
                let bits = env.bits(src);
                let mut request = contract.request(ctx, bits);
                let addr =
                    request_address(ctx, env, addr, &mut request, SegmentAccess::Write, None);
                let src = env.get(src);
                ctx.emitter.store(addr, src, request);
            }
            MicroOpRef::StoreCond { addr, src, cond } => {
                let bits = env.bits(src);
                let mut request = ctx
                    .default_memory_request(bits)
                    .conventional_guarded_store();
                let guard = Some(env.get(cond));
                let addr =
                    request_address(ctx, env, addr, &mut request, SegmentAccess::Write, guard);
                let (src, cond) = (env.get(src), env.get(cond));
                ctx.emitter.store_cond(addr, src, cond, request);
            }
            MicroOpRef::ProbeWrite { addr, cond, w } => {
                let bits = width(w, insn, env);
                let mut request = ctx.default_memory_request(bits);
                if cond.is_some() {
                    request = request.conventional_guarded_store();
                }
                let guard = cond.map(|cond| env.get(cond));
                let addr =
                    request_address(ctx, env, addr, &mut request, SegmentAccess::Write, guard);
                let cond = cond.map(|cond| env.get(cond));
                ctx.emitter.probe_write(addr, cond, request);
            }
            MicroOpRef::LoadLinear { dst, addr, cond, w } => {
                let bits = width(w, insn, env);
                let mut request = ctx.default_memory_request(bits);
                request.address_width_bits = env.bits(addr);
                let address = env.get(addr);
                let v = match cond {
                    Some(cond) => {
                        let request = request.conventional_guarded_load();
                        ctx.emitter.load_cond(address, env.get(cond), request)
                    }
                    None => ctx.emitter.load(address, request),
                };
                env.set(dst, v, bits);
            }
            MicroOpRef::StoreLinear { addr, src, cond } => {
                let mut request = ctx.default_memory_request(env.bits(src));
                request.address_width_bits = env.bits(addr);
                let (address, value) = (env.get(addr), env.get(src));
                match cond {
                    Some(cond) => {
                        let request = request.conventional_guarded_store();
                        ctx.emitter
                            .store_cond(address, value, env.get(cond), request);
                    }
                    None => ctx.emitter.store(address, value, request),
                }
            }
            MicroOpRef::SegmentAddress {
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
                let bits = width(w, insn, env);
                let offset_bits = env.bits(offset);
                let data_bits = u16::try_from(resolve(data, insn, env))
                    .expect("verified SegmentAddress data width fits u16");
                let produced = if ctx.segmentation_active() {
                    crate::SEGMENTED_LINEAR_BITS
                } else {
                    ctx.guest_address_bits().max(offset_bits)
                };
                let linear = ctx.segment_linear_address_with_error_code(
                    segment,
                    env.get(offset),
                    offset_bits,
                    data_bits,
                    access,
                    stack,
                    guard.map(|guard| env.get(guard)),
                    code.map(|code| env.get(code)),
                );
                let linear = fit_value(ctx, linear, produced, bits);
                env.set(dst, linear, bits);
                env.set_tag(dst, Some(SegTag::Linear));
            }
            MicroOpRef::OperandGuestBase {
                dst,
                op,
                bytes,
                access,
                w,
            } => {
                let bits = width(w, insn, env);
                let bytes = u64::try_from(resolve(bytes, insn, env))
                    .expect("verified OperandGuestBase extent is non-negative");
                let OperandView::Memory(memory) = insn.operand(usize::from(op)) else {
                    unreachable!("verified OperandGuestBase operand must be memory")
                };
                let produced = if ctx.segmentation_active() && ctx.segmented_space(&memory) {
                    crate::SEGMENTED_LINEAR_BITS
                } else {
                    ctx.guest_address_bits()
                        .max(ctx.effective_address_bits(insn, usize::from(op)))
                };
                let base = ctx.operand_guest_base(insn, usize::from(op), bytes, access);
                let base = fit_value(ctx, base, produced, bits);
                // Accesses at `base + k` are linear, even with an implicit segment.
                env.set(dst, base, bits);
                env.set_tag(dst, Some(SegTag::Linear));
            }
            MicroOpRef::ReadWriteMask { dst, w } => {
                let bits = width(w, insn, env);
                let v = match insn.write_mask() {
                    Some(wm) => ctx.emitter.reg(RegisterDesc::new(wm.reg, bits)),
                    None => ctx.emitter.imm(u64::MAX, bits), // no mask ⇒ every lane active
                };
                env.set(dst, v, bits);
            }
            MicroOpRef::WriteWriteMask { src, w } => {
                if let Some(wm) = insn.write_mask() {
                    let bits = width(w, insn, env);
                    let v = env.get(src);
                    ctx.emitter.write_reg(RegisterDesc::new(wm.reg, bits), v);
                }
            }
            MicroOpRef::Select { dst, cond, a, b } => {
                let bits = env.bits(a);
                let tag = env.tag(a).filter(|t| env.tag(b) == Some(*t));
                let (cond, a, b) = (env.get(cond), env.get(a), env.get(b));
                let v = ctx.emitter.select(cond, a, b);
                env.set(dst, v, bits);
                env.set_tag(dst, tag);
            }
            MicroOpRef::FpBinOp { dst, op, a, b, w } => {
                let bits = width(w, insn, env);
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.fp_binop(op, a, b, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::VecFpBinOpEx {
                dst,
                status,
                op,
                a,
                b,
                elem_bits,
                lanes,
                round,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                let (a, b) = (env.get(a), env.get(b));
                // Same rule as the scalar `FpBinOpEx`: with no status consumer
                // this is exactly what a plain `VecFpBinOp` means, so lower it as
                // one and leave the emitted IR of every program that only *names*
                // its rounding source unchanged.
                match status {
                    None => {
                        let v = ctx.emitter.vec_fp_binop_ex(op, a, b, eb, n, mode);
                        env.set(dst, v, eb.saturating_mul(n));
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.vec_fp_binop_ex_status(op, a, b, eb, n, mode);
                        env.set(dst, v, eb.saturating_mul(n));
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VecFpUnaryEx {
                dst,
                status,
                op,
                a,
                elem_bits,
                lanes,
                round,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                let a = env.get(a);
                match status {
                    None => {
                        let v = ctx.emitter.vec_fp_unary_ex(op, a, eb, n, mode);
                        env.set(dst, v, eb.saturating_mul(n));
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.vec_fp_unary_ex_status(op, a, eb, n, mode);
                        env.set(dst, v, eb.saturating_mul(n));
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VecFpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                elem_bits,
                lanes,
                round,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                let (a, b, c) = (env.get(a), env.get(b), env.get(c));
                match status {
                    None => {
                        let v = ctx.emitter.vec_fp_fma_ex(a, b, c, eb, n, mode);
                        env.set(dst, v, eb.saturating_mul(n));
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.vec_fp_fma_ex_status(a, b, c, eb, n, mode);
                        env.set(dst, v, eb.saturating_mul(n));
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VecFpConvertEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                round,
            } => {
                let (f, t, n) = (
                    width(from, insn, env),
                    width(to, insn, env),
                    width(lanes, insn, env),
                );
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                let a = env.get(a);
                match status {
                    None => {
                        let v = ctx.emitter.vec_fp_convert_ex(a, f, t, n, mode);
                        env.set(dst, v, t.saturating_mul(n));
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.vec_fp_convert_ex_status(a, f, t, n, mode);
                        env.set(dst, v, t.saturating_mul(n));
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VecFpToIntEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round,
            } => {
                let (f, t, n) = (
                    width(from, insn, env),
                    width(to, insn, env),
                    width(lanes, insn, env),
                );
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                let a = env.get(a);
                match status {
                    None => {
                        let v = ctx.emitter.vec_fp_to_int_ex(a, f, t, n, signed, mode);
                        env.set(dst, v, t.saturating_mul(n));
                    }
                    Some(st) => {
                        let (v, s) = ctx
                            .emitter
                            .vec_fp_to_int_ex_status(a, f, t, n, signed, mode);
                        env.set(dst, v, t.saturating_mul(n));
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VecIntToFpEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round,
            } => {
                let (f, t, n) = (
                    width(from, insn, env),
                    width(to, insn, env),
                    width(lanes, insn, env),
                );
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                let a = env.get(a);
                match status {
                    None => {
                        let v = ctx.emitter.vec_int_to_fp_ex(a, f, t, n, signed, mode);
                        env.set(dst, v, t.saturating_mul(n));
                    }
                    Some(st) => {
                        let (v, s) = ctx
                            .emitter
                            .vec_int_to_fp_ex_status(a, f, t, n, signed, mode);
                        env.set(dst, v, t.saturating_mul(n));
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VecResize {
                dst,
                a,
                from,
                to,
                lanes,
                signed,
            } => {
                let (from_bits, to_bits, n) = (
                    width(from, insn, env),
                    width(to, insn, env),
                    width(lanes, insn, env),
                );
                let tag = env.tag(a);
                let a = env.get(a);
                // A resize whose target width equals its source is the
                // identity, however many lanes it spans and whichever
                // extension it names. Binding the operand through keeps a
                // degenerate node out of every emitter's output, the same way
                // `convert` already declines to build one.
                let v = if from_bits == to_bits {
                    a
                } else {
                    ctx.emitter.vec_resize(a, from_bits, to_bits, n, signed)
                };
                env.set(dst, v, to_bits.saturating_mul(n));
                // A single-lane resize is a scalar width fit, which keeps an
                // address offset in its segment exactly as `zext`/`sext`/`trunc`
                // do (an offset narrowed to its address size and widened back).
                if n == 1 {
                    env.set_tag(dst, tag);
                }
            }
            MicroOpRef::FunnelShift {
                dst,
                hi,
                lo,
                count,
                left,
                w,
            } => {
                let bits = width(w, insn, env);
                let (hi, lo, count) = (env.get(hi), env.get(lo), env.get(count));
                let v = ctx.emitter.funnel_shift(hi, lo, count, left, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::VecFunnelShift {
                dst,
                hi,
                lo,
                count,
                left,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (hi, lo, count) = (env.get(hi), env.get(lo), env.get(count));
                let v = ctx.emitter.vec_funnel_shift(hi, lo, count, left, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::FpFma { dst, a, b, c, w } => {
                let bits = width(w, insn, env);
                let (a, b, c) = (env.get(a), env.get(b), env.get(c));
                let v = ctx.emitter.fp_fma(a, b, c, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::FpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                w,
                round,
            } => {
                let bits = width(w, insn, env);
                let (a, b, c) = (env.get(a), env.get(b), env.get(c));
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                match status {
                    None => {
                        let v = ctx.emitter.fp_fma_ex(a, b, c, bits, mode);
                        env.set(dst, v, bits);
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.fp_fma_ex_status(a, b, c, bits, mode);
                        env.set(dst, v, bits);
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::FpBinOpEx {
                dst,
                status,
                op,
                a,
                b,
                w,
                round,
            } => {
                let bits = width(w, insn, env);
                let (a, b) = (env.get(a), env.get(b));
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                // Dynamic rounding with no status consumer is exactly what a
                // plain `FpBinOp` means, so lower it as one: the status-bearing
                // `fp_binop_ex` intrinsic pair would otherwise change the
                // emitted IR of every legacy/VEX FP arithmetic program purely
                // because it now *names* MXCSR as its rounding source. Native
                // adapters keep their `fp_binop` lowering, and the declared
                // dependency the effect summary reads is unaffected — this is
                // the same rule `fp_convert_ex` and `vec_fp_binop_ex` follow.
                if status.is_none() && matches!(mode, crate::ops::RoundMode::Dynamic) {
                    let v = ctx.emitter.fp_binop(op, a, b, bits);
                    env.set(dst, v, bits);
                } else {
                    let (v, s) = ctx.emitter.fp_binop_ex(op, a, b, bits, mode);
                    env.set(dst, v, bits);
                    if let Some(st) = status {
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::AtomicRmw {
                dst,
                op,
                addr,
                val,
                w,
                event,
            } => {
                let bits = width(w, insn, env);
                let addr = atomic_address(ctx, env, addr, bits, SegmentAccess::Write);
                let val = env.get(val);
                let contract = atomic_event_contract(
                    ctx,
                    insn,
                    bits,
                    event,
                    MemoryEventDescriptor::new(MemoryEventKind::ReadModifyWrite)
                        .with_false_status(crate::FalseStatusValue::NotApplicable)
                        .with_compare_exchange_failure_ordering(
                            CompareExchangeFailureOrdering::NotApplicable,
                        ),
                );
                let v = ctx.emitter.atomic_rmw(op, addr, val, contract);
                env.set(dst, v, bits);
            }
            MicroOpRef::LoadExcl {
                dst,
                addr,
                w,
                event,
            } => {
                let bits = width(w, insn, env);
                let addr = atomic_address(ctx, env, addr, bits, SegmentAccess::Read);
                let contract = atomic_event_contract(
                    ctx,
                    insn,
                    bits,
                    event,
                    MemoryEventDescriptor::new(MemoryEventKind::LoadExclusive)
                        .with_false_status(crate::FalseStatusValue::NotApplicable)
                        .with_compare_exchange_failure_ordering(
                            CompareExchangeFailureOrdering::NotApplicable,
                        ),
                );
                let v = ctx.emitter.load_exclusive(addr, contract);
                env.set(dst, v, bits);
            }
            MicroOpRef::StoreExcl {
                dst,
                addr,
                src,
                w,
                event,
            } => {
                let bits = width(w, insn, env);
                let addr = atomic_address(ctx, env, addr, bits, SegmentAccess::Write);
                let src = env.get(src);
                let contract = atomic_event_contract(
                    ctx,
                    insn,
                    bits,
                    event,
                    MemoryEventDescriptor::new(MemoryEventKind::StoreExclusive)
                        .with_false_status(crate::FalseStatusValue::NotApplicable)
                        .with_compare_exchange_failure_ordering(
                            CompareExchangeFailureOrdering::NotApplicable,
                        ),
                );
                let ok = ctx.emitter.store_exclusive(addr, src, contract);
                env.set(dst, ok, 1);
            }
            MicroOpRef::StoreExclCond {
                dst,
                addr,
                src,
                cond,
                w,
                event,
            } => {
                let bits = width(w, insn, env);
                let condition = env.get(cond);
                let address = if ctx.segmentation_active() {
                    segmented_slot_address(
                        ctx,
                        env,
                        addr,
                        bits,
                        SegmentAccess::Write,
                        Some(condition.clone()),
                    )
                } else {
                    atomic_address(ctx, env, addr, bits, SegmentAccess::Write)
                };
                let descriptor = MemoryEventDescriptor::new(MemoryEventKind::StoreExclusive)
                    .with_false_status(crate::FalseStatusValue::NotApplicable)
                    .with_compare_exchange_failure_ordering(
                        CompareExchangeFailureOrdering::NotApplicable,
                    );
                let original = atomic_event_contract(ctx, insn, bits, event, descriptor);
                let (request, descriptor, _) = original.into_parts();
                let contract = MemoryEventContract::new(
                    request.conventional_guarded_store(),
                    descriptor.with_false_status(crate::FalseStatusValue::Failure),
                    MemoryEventInputs {
                        predicate: Some(condition),
                        ..MemoryEventInputs::none()
                    },
                )
                .expect("verified guarded store-exclusive contract must be valid");
                let ok = ctx.emitter.store_exclusive(address, env.get(src), contract);
                env.set(dst, ok, 1);
            }
            MicroOpRef::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                w,
                event,
                failure_ordering,
                writeback_on_failure,
            } => {
                let bits = width(w, insn, env);
                let addr = atomic_address(ctx, env, addr, bits, SegmentAccess::Write);
                let (exp, des) = (env.get(expected), env.get(desired));
                let failure = match failure_ordering {
                    CompareExchangeFailureOrderingSource::Explicit(ordering) => ordering,
                    CompareExchangeFailureOrderingSource::Instruction => {
                        insn.compare_exchange_failure_ordering()
                    }
                };
                let descriptor = MemoryEventDescriptor::new(MemoryEventKind::CompareExchange)
                    .with_false_status(crate::FalseStatusValue::NotApplicable)
                    .with_compare_exchange_failure_ordering(failure)
                    .with_writeback_on_failure(writeback_on_failure);
                let contract = atomic_event_contract(ctx, insn, bits, event, descriptor);
                let (o, k) = ctx.emitter.atomic_cmpxchg(addr, exp, des, contract);
                env.set(old, o, bits);
                env.set(ok, k, 1);
            }
            MicroOpRef::Fence { request } => {
                let request = request.resolve(Some(insn));
                ctx.emitter.fence(request);
            }
            MicroOpRef::ClearReservation { reservation } => {
                ctx.emitter.clear_reservation(reservation);
            }
            MicroOpRef::Transaction { model } => ctx.emitter.set_transaction_model(model),
            MicroOpRef::Progress { model } => ctx.emitter.set_progress_model(model),
            MicroOpRef::Commit => ctx.emitter.commit_effects(),
            MicroOpRef::FpUnary { dst, op, a, w } => {
                let bits = width(w, insn, env);
                let a = env.get(a);
                let v = ctx.emitter.fp_unop(op, a, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::FpUnaryEx {
                dst,
                status,
                op,
                a,
                w,
                round,
            } => {
                let bits = width(w, insn, env);
                let a = env.get(a);
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                match status {
                    None => {
                        let v = ctx.emitter.fp_unop_ex(op, a, bits, mode);
                        env.set(dst, v, bits);
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.fp_unop_ex_status(op, a, bits, mode);
                        env.set(dst, v, bits);
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::FpConvert {
                dst,
                status,
                a,
                from,
                to,
            } => {
                let (fb, tb) = (width(from, insn, env), width(to, insn, env));
                let a = env.get(a);
                match status {
                    None => {
                        let v = ctx.emitter.fp_convert(a, fb, tb);
                        env.set(dst, v, tb);
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.fp_convert_status(a, fb, tb);
                        env.set(dst, v, tb);
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::FpConvertEx {
                dst,
                status,
                a,
                from,
                to,
                round,
            } => {
                let (fb, tb) = (width(from, insn, env), width(to, insn, env));
                let a = env.get(a);
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                match status {
                    None => {
                        let v = ctx.emitter.fp_convert_ex(a, fb, tb, mode);
                        env.set(dst, v, tb);
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.fp_convert_ex_status(a, fb, tb, mode);
                        env.set(dst, v, tb);
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::FpToIntEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => {
                let tb = width(to, insn, env);
                let a = env.get(a);
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                match status {
                    None => {
                        let v = ctx.emitter.fp_to_int_ex(a, tb, signed, mode);
                        env.set(dst, v, tb);
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.fp_to_int_ex_status(a, tb, signed, mode);
                        env.set(dst, v, tb);
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::FpToInt { dst, a, to, signed } => {
                let tb = width(to, insn, env);
                let a = env.get(a);
                let v = ctx.emitter.fp_to_int(a, tb, signed);
                env.set(dst, v, tb);
            }
            MicroOpRef::IntToFp { dst, a, to, signed } => {
                let tb = width(to, insn, env);
                let a = env.get(a);
                let v = ctx.emitter.int_to_fp(a, tb, signed);
                env.set(dst, v, tb);
            }
            MicroOpRef::IntToFpEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => {
                let tb = width(to, insn, env);
                let a = env.get(a);
                let mode = {
                    ctx.emitter.note_rounding_source(round);
                    round_mode(round, insn)
                };
                match status {
                    None => {
                        let v = ctx.emitter.int_to_fp_ex(a, tb, signed, mode);
                        env.set(dst, v, tb);
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.int_to_fp_ex_status(a, tb, signed, mode);
                        env.set(dst, v, tb);
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::FpCompare {
                dst,
                status,
                pred,
                a,
                b,
                w,
            } => {
                let bits = width(w, insn, env);
                let (a, b) = (env.get(a), env.get(b));
                match status {
                    None => {
                        let v = ctx.emitter.fp_compare(pred, a, b, bits);
                        env.set(dst, v, 1);
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.fp_compare_status(pred, a, b, bits);
                        env.set(dst, v, 1);
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VExtract {
                dst,
                vec,
                lane,
                elem_bits,
            } => {
                let idx = resolve(lane, insn, env).max(0) as u32;
                let eb = width(elem_bits, insn, env);
                let vec = env.get(vec);
                let v = ctx.emitter.extract_element(vec, idx, eb);
                env.set(dst, v, eb);
            }
            MicroOpRef::VInsert {
                dst,
                vec,
                elem,
                lane,
            } => {
                let idx = resolve(lane, insn, env).max(0) as u32;
                let bits = env.bits(vec);
                let (vec, elem) = (env.get(vec), env.get(elem));
                let v = ctx.emitter.insert_element(vec, elem, idx, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::VBroadcast {
                dst,
                scalar,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let s = env.get(scalar);
                let v = ctx.emitter.broadcast(s, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VShuffle { dst, a, b, mask } => {
                let bits = env.bits(a);
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.shuffle(a, b, mask, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::Lut {
                dst,
                idx,
                table,
                elem_bits,
            } => {
                let bits = width(elem_bits, insn, env);
                let idx = env.get(idx);
                let v = ctx.emitter.lut(idx, table, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::VecBinOp {
                dst,
                op,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.vec_binop(op, a, b, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecUnOp {
                dst,
                op,
                a,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let a = env.get(a);
                let v = ctx.emitter.vec_unop(op, a, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecCompare {
                dst,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.vec_compare(pred, a, b, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecReduce {
                dst,
                kind,
                a,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let a = env.get(a);
                let v = ctx.emitter.vec_reduce(kind, a, eb, n);
                env.set(dst, v, eb);
            }
            MicroOpRef::VecShiftVar {
                dst,
                a,
                count,
                signed,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (a, count) = (env.get(a), env.get(count));
                let v = ctx.emitter.vec_shift_var(a, count, signed, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecFpBinOp {
                dst,
                op,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.vec_fp_binop(op, a, b, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecFpUnary {
                dst,
                op,
                a,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let a = env.get(a);
                let v = ctx.emitter.vec_fp_unary(op, a, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecIntToFp {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let a = env.get(a);
                let v = ctx.emitter.vec_int_to_fp(a, eb, n, signed);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecFpToInt {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let a = env.get(a);
                let v = ctx.emitter.vec_fp_to_int(a, eb, n, signed);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecFpCompare {
                dst,
                status,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (a, b) = (env.get(a), env.get(b));
                match status {
                    None => {
                        let v = ctx.emitter.vec_fp_compare(pred, a, b, eb, n);
                        env.set(dst, v, eb.saturating_mul(n));
                    }
                    Some(st) => {
                        let (v, s) = ctx.emitter.vec_fp_compare_status(pred, a, b, eb, n);
                        env.set(dst, v, eb.saturating_mul(n));
                        env.set(st, s, 32);
                    }
                }
            }
            MicroOpRef::VecFpFma {
                dst,
                a,
                b,
                c,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (a, b, c) = (env.get(a), env.get(b), env.get(c));
                let v = ctx.emitter.vec_fp_fma(a, b, c, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::StructuredLoad {
                list,
                mem,
                interleave,
                replicate,
            } => {
                structured_load(ctx, insn, env.addr_bits, list, mem, interleave, replicate);
            }
            MicroOpRef::StructuredStore {
                list,
                mem,
                interleave,
            } => {
                structured_store(ctx, insn, env.addr_bits, list, mem, interleave);
            }
            MicroOpRef::VectorTableLookup {
                dst,
                table,
                indices,
                preserve_out_of_range,
            } => {
                vector_table_lookup(ctx, insn, dst, table, indices, preserve_out_of_range);
            }
            MicroOpRef::EmitFlags {
                kind,
                result,
                a,
                b,
                w,
            } => {
                let bits = width(w, insn, env);
                let (r, a, b) = (env.get(result), env.get(a), env.get(b));
                ctx.emit_flags_with_demand(kind, r, a, b, bits, env.flag_demand);
            }
            MicroOpRef::EvalCond { dst, cond } => {
                let c = cond_of(cond, insn);
                let v = ctx.eval_cond(c);
                env.set(dst, v, 1);
            }
            MicroOpRef::BinOpEntry { dst, a, b, w } => {
                let bits = width(w, insn, env);
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.binop(env.e_bin, a, b, bits);
                env.set(dst, v, binop_result_bits(env.e_bin, bits));
            }
            MicroOpRef::VecBinOpEntry {
                dst,
                a,
                b,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let (a, b) = (env.get(a), env.get(b));
                let v = ctx.emitter.vec_binop(env.e_bin, a, b, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::VecUnOpEntry {
                dst,
                a,
                elem_bits,
                lanes,
            } => {
                let (eb, n) = (width(elem_bits, insn, env), width(lanes, insn, env));
                let a = env.get(a);
                let v = ctx.emitter.vec_unop(env.e_un, a, eb, n);
                env.set(dst, v, eb.saturating_mul(n));
            }
            MicroOpRef::UnOpEntry { dst, a, w } => {
                let bits = width(w, insn, env);
                let a = env.get(a);
                let v = ctx.emitter.unop(env.e_un, a, bits);
                env.set(dst, v, bits);
            }
            MicroOpRef::ExtendEntry { dst, a, w } => {
                let bits = width(w, insn, env);
                let a = env.get(a);
                let v = if env.e_ext_sext {
                    ctx.emitter.sext(a, bits)
                } else {
                    ctx.emitter.zext(a, bits)
                };
                env.set(dst, v, bits);
            }
            MicroOpRef::EmitFlagsEntry { result, a, b, w } => {
                if let Some(kind) = env.e_arith {
                    let bits = width(w, insn, env);
                    let (r, a, b) = (env.get(result), env.get(a), env.get(b));
                    // ADC/SBB fold the carry-in into the carry-*out*; upgrade the
                    // kind so the flag engine uses the two-step CF recipe.
                    let kind = if env.e_carry_in {
                        match kind {
                            ArithKind::Add => ArithKind::AddCarry,
                            ArithKind::Sub => ArithKind::SubBorrow,
                            k => k,
                        }
                    } else {
                        kind
                    };
                    // `INC`/`DEC` write the arithmetic flags but leave CF
                    // alone, so drop it from the demand rather than writing a
                    // new carry and restoring the old one.
                    let demand = if env.e_carry_preserved {
                        env.flag_demand.without(Flag::Carry)
                    } else {
                        env.flag_demand
                    };
                    ctx.emit_flags_with_demand(kind, r, a, b, bits, demand);
                }
            }
            MicroOpRef::Intrinsic {
                dsts,
                name,
                args,
                w,
                clobbers,
                volatile,
            } => {
                let bits = width(w, insn, env);
                let argv: SmallVec<[E::Value; 4]> = args.iter().map(|&s| env.get(s)).collect();
                let out_bits: SmallVec<[u16; 4]> = dsts.iter().map(|_| bits).collect();
                let results = ctx
                    .emitter
                    .intrinsic_multi(name, &argv, &out_bits, clobbers, volatile);
                assert_eq!(
                    results.len(),
                    dsts.len(),
                    "intrinsic_multi must return every declared output"
                );
                for (i, &d) in dsts.iter().enumerate() {
                    let v = results[i].clone();
                    env.set(d, v, bits);
                }
            }
            MicroOpRef::OpaqueIntrinsic {
                dsts,
                args,
                w,
                descriptor: descriptor_template,
            } => {
                let bits = width(w, insn, env);
                let mut argv: SmallVec<[E::Value; 4]> = args.iter().map(|&s| env.get(s)).collect();
                let mut input_bits: SmallVec<[u16; 4]> =
                    args.iter().map(|&s| env.bits(s)).collect();
                let output_bits: SmallVec<[u16; 4]> = dsts.iter().map(|_| bits).collect();
                let mut descriptor = descriptor_template
                    .materialize_with_limits(&input_bits, &output_bits, &env.limits)
                    .expect("verified authored opaque descriptor must materialize");
                // Under the architectural segmentation model an address input
                // names guest memory through a segment: it becomes its linear
                // address, checked here over any declared extent, and the
                // descriptor declares the segment state of the checks the
                // boundary keeps.
                if let Some(layout) = ctx.segmentation_layout() {
                    let (changed, owned) = segment_opaque_inputs(
                        ctx,
                        env,
                        args,
                        &mut argv,
                        &mut input_bits,
                        &descriptor,
                        layout,
                    );
                    if changed {
                        descriptor = descriptor_template
                            .materialize_with_limits(&input_bits, &output_bits, &env.limits)
                            .expect("verified authored opaque descriptor must materialize");
                    }
                    declare_boundary_segments(&mut descriptor, layout, &owned);
                } else {
                    let mut changed = false;
                    for (index, &slot) in args.iter().enumerate() {
                        if descriptor.inputs[index].role == crate::OpaqueInputRole::Address
                            && let Some((address, address_bits)) =
                                flat_segment_address(ctx, env, slot)
                        {
                            argv[index] = address;
                            input_bits[index] = address_bits;
                            changed = true;
                        }
                    }
                    if changed {
                        descriptor = descriptor_template
                            .materialize_with_limits(&input_bits, &output_bits, &env.limits)
                            .expect("verified authored opaque descriptor must materialize");
                    }
                }
                let results = ctx.emitter.opaque_intrinsic(descriptor, &argv);
                assert_eq!(
                    results.len(),
                    dsts.len(),
                    "opaque_intrinsic must return every declared output"
                );
                for (i, &destination) in dsts.iter().enumerate() {
                    env.set(destination, results[i].clone(), bits);
                }
            }
            MicroOpRef::TrapIf { cond, kind } => {
                let c = env.get(cond);
                hooks.trap_if(ctx.emitter, c, kind);
            }
            MicroOpRef::TrapIfCode { cond, kind, code } => {
                let (c, code) = (env.get(cond), env.get(code));
                hooks.trap_if_with_error_code(ctx.emitter, c, kind, code);
            }
            MicroOpRef::Require { cond, reason } => {
                let c = env.get(cond);
                hooks.require(ctx.emitter, c, reason);
            }
            MicroOpRef::Fault { kind } => {
                hooks.fault(ctx.emitter, kind);
                // Fault is an unconditional behavior terminator. Retain the
                // mandatory terminal record as an implicit fallthrough shape
                // for the non-exceptional projection, but do not emit any
                // subsequent micro-op on the faulted behavior.
                // The fault micro-op itself is the authored terminal site, just
                // like an explicit Return. `ImplicitTerminal` is reserved for
                // programs that fall off the end without a terminal micro-op.
                let terminal_site =
                    install_terminal_site(ctx.emitter, site.identity, &site.path, &env.limits);
                let effect = finish(EffectSpecRef::FallThrough, insn, entry, env, terminal_site);
                ctx.emitter.set_semantic_site(None);
                site.path.pop();
                return Some(effect);
            }
            MicroOpRef::StaticIf { pred, then, els } => {
                let (body, boundary) = if build_pred(pred, insn, env) {
                    (then, SemanticPathElement::Then)
                } else {
                    (els, SemanticPathElement::Else)
                };
                site.path.push(boundary);
                let nested = exec(body, ctx, insn, entry, env, hooks, site);
                site.path.pop();
                install_site(
                    ctx.emitter,
                    site.identity,
                    &site.path,
                    operand,
                    lane,
                    pc_derived_constant,
                    &env.limits,
                );
                if let Some(e) = nested {
                    ctx.emitter.set_semantic_site(None);
                    site.path.pop();
                    return Some(e);
                }
            }
            MicroOpRef::Unroll { count, body } => {
                let n = resolve(count, insn, env);
                let saved = env.enter_loop();
                for i in 0..n {
                    env.lane = i;
                    site.path.push(SemanticPathElement::UnrollIteration(
                        u32::try_from(i).expect("verified unroll iteration must fit u32"),
                    ));
                    let nested = exec(body, ctx, insn, entry, env, hooks, site);
                    site.path.pop();
                    install_site(
                        ctx.emitter,
                        site.identity,
                        &site.path,
                        operand,
                        lane,
                        pc_derived_constant,
                        &env.limits,
                    );
                    if let Some(e) = nested {
                        env.exit_loop(saved);
                        ctx.emitter.set_semantic_site(None);
                        site.path.pop();
                        return Some(e);
                    }
                }
                env.exit_loop(saved);
            }
            MicroOpRef::VLoop {
                count,
                count_bits,
                max,
                active,
                body,
            } => {
                let n = resolve(max, insn, env);
                let count_val = env.get(count);
                let saved = env.enter_loop();
                for i in 0..n {
                    env.lane = i;
                    let iteration =
                        u32::try_from(i).expect("verified vector-loop iteration must fit u32");
                    install_site(
                        ctx.emitter,
                        site.identity,
                        &site.path,
                        operand,
                        Some(iteration),
                        pc_derived_constant,
                        &env.limits,
                    );
                    // active[i] = (i < vl) — the runtime lane predicate.
                    let li = ctx.emitter.imm(i as u64, count_bits);
                    let act = ctx.emitter.compare(CmpOp::ULt, li, count_val.clone());
                    env.set(active, act, 1);
                    site.path
                        .push(SemanticPathElement::VLoopIteration(iteration));
                    let nested = exec(body, ctx, insn, entry, env, hooks, site);
                    site.path.pop();
                    install_site(
                        ctx.emitter,
                        site.identity,
                        &site.path,
                        operand,
                        lane,
                        pc_derived_constant,
                        &env.limits,
                    );
                    if let Some(e) = nested {
                        env.exit_loop(saved);
                        ctx.emitter.set_semantic_site(None);
                        site.path.pop();
                        return Some(e);
                    }
                }
                env.exit_loop(saved);
            }
            MicroOpRef::Return(spec) => {
                if ctx.segmentation_active() {
                    check_code_limit(ctx, insn, env, spec);
                }
                let terminal_site =
                    install_terminal_site(ctx.emitter, site.identity, &site.path, &env.limits);
                let effect = finish(spec, insn, entry, env, terminal_site);
                ctx.emitter.set_semantic_site(None);
                site.path.pop();
                return Some(effect);
            }
        }
        ctx.emitter.set_semantic_site(None);
        site.path.pop();
    }
    None
}

struct SemanticExecutionSite<'a> {
    identity: SemanticProgramIdentityRef<'a>,
    path: SmallVec<[SemanticPathElement; 8]>,
}

fn install_site<E: IrEmitter>(
    emitter: &mut E,
    identity: SemanticProgramIdentityRef<'_>,
    path: &[SemanticPathElement],
    operand: Option<SemanticOperandSite>,
    lane: Option<u32>,
    pc_derived_constant: Option<PcDerivedConstantOrigin>,
    limits: &ResourceLimits,
) {
    let site = SemanticSiteRef::try_new(identity, path, operand, lane, limits)
        .expect("verified semantic site must remain within admitted limits");
    if let Some(origin) = pc_derived_constant {
        let refined = site
            .try_refine(
                SemanticSiteRefinement::new().with_pc_derived_constant(origin),
                limits,
            )
            .expect("verified PC-derived semantic site must remain valid");
        emitter.set_semantic_site(Some(refined.as_ref()));
    } else {
        emitter.set_semantic_site(Some(site));
    }
}

fn install_terminal_site<E: IrEmitter>(
    emitter: &mut E,
    identity: SemanticProgramIdentityRef<'_>,
    path: &[SemanticPathElement],
    limits: &ResourceLimits,
) -> SemanticSite {
    let site = SemanticSiteRef::try_new(identity, path, None, None, limits)
        .expect("verified terminal semantic site must remain within admitted limits");
    emitter.set_terminal_semantic_site(Some(site));
    site.to_owned()
}

fn semantic_operand_site(op: MicroOpRef<'_>) -> Option<SemanticOperandSite> {
    let (index, role) = match op {
        MicroOpRef::ReadOp { op, .. } => (op, SemanticOperandRole::Read),
        MicroOpRef::WriteOp { op, .. } | MicroOpRef::WriteMasked { op, .. } => {
            (op, SemanticOperandRole::Write)
        }
        MicroOpRef::EffAddr { op, .. }
        | MicroOpRef::EffOffset { op, .. }
        | MicroOpRef::OperandGuestBase { op, .. }
        | MicroOpRef::MemBase { op, .. }
        | MicroOpRef::MemIndex { op, .. } => (op, SemanticOperandRole::Address),
        MicroOpRef::ApplyWriteback { op } | MicroOpRef::ApplyWritebackCond { op, .. } => {
            (op, SemanticOperandRole::Writeback)
        }
        MicroOpRef::StructuredLoad { mem, .. } | MicroOpRef::StructuredStore { mem, .. } => {
            (mem, SemanticOperandRole::MemoryData)
        }
        MicroOpRef::AtomicRmw { event, .. }
        | MicroOpRef::LoadExcl { event, .. }
        | MicroOpRef::StoreExcl { event, .. }
        | MicroOpRef::StoreExclCond { event, .. }
        | MicroOpRef::AtomicCmpxchg { event, .. } => {
            (event.memory_operand, SemanticOperandRole::MemoryData)
        }
        _ => return None,
    };
    Some(SemanticOperandSite::new(index, role))
}

fn semantic_lane(
    op: MicroOpRef<'_>,
    insn: &dyn InsnView,
    env: &Env<impl Clone>,
    path: &[SemanticPathElement],
) -> Option<u32> {
    match op {
        MicroOpRef::VExtract { lane, .. } | MicroOpRef::VInsert { lane, .. } => {
            u32::try_from(resolve(lane, insn, env)).ok()
        }
        _ => path.iter().rev().find_map(|element| match element {
            SemanticPathElement::UnrollIteration(iteration)
            | SemanticPathElement::VLoopIteration(iteration) => Some(*iteration),
            _ => None,
        }),
    }
}

#[derive(Clone, Copy, Default)]
struct PcDependencies {
    instruction_address: bool,
    next_instruction_address: bool,
}

impl PcDependencies {
    const fn merge(self, other: Self) -> Self {
        Self {
            instruction_address: self.instruction_address || other.instruction_address,
            next_instruction_address: self.next_instruction_address
                || other.next_instruction_address,
        }
    }

    const fn is_empty(self) -> bool {
        !self.instruction_address && !self.next_instruction_address
    }

    const fn materialize(self) -> Option<ProgramCounterDependencies> {
        match (self.instruction_address, self.next_instruction_address) {
            (true, false) => Some(ProgramCounterDependencies::InstructionAddress),
            (false, true) => Some(ProgramCounterDependencies::NextInstructionAddress),
            (true, true) => Some(ProgramCounterDependencies::Both),
            (false, false) => None,
        }
    }
}

fn pc_dependencies(expression: ImmExprRef<'_>) -> PcDependencies {
    match expression {
        ImmExprRef::InsnAddr => PcDependencies {
            instruction_address: true,
            next_instruction_address: false,
        },
        ImmExprRef::NextAddr => PcDependencies {
            instruction_address: false,
            next_instruction_address: true,
        },
        ImmExprRef::Add(a, b)
        | ImmExprRef::Sub(a, b)
        | ImmExprRef::Mul(a, b)
        | ImmExprRef::Shl(a, b)
        | ImmExprRef::Shr(a, b)
        | ImmExprRef::And(a, b)
        | ImmExprRef::Xor(a, b)
        | ImmExprRef::Div(a, b) => pc_dependencies(*a).merge(pc_dependencies(*b)),
        ImmExprRef::Mask(value) => pc_dependencies(*value),
        _ => PcDependencies::default(),
    }
}

/// Recognize the deliberately narrow relocation class `PC + invariant`.
/// Other PC arithmetic remains typed but retains its concrete definition value.
fn relocatable_pc_base(expression: ImmExprRef<'_>) -> Option<ProgramCounterBase> {
    match expression {
        ImmExprRef::InsnAddr => Some(ProgramCounterBase::InstructionAddress),
        ImmExprRef::NextAddr => Some(ProgramCounterBase::NextInstructionAddress),
        ImmExprRef::Add(a, b) => {
            let a_dependencies = pc_dependencies(*a);
            let b_dependencies = pc_dependencies(*b);
            if a_dependencies.is_empty() {
                relocatable_pc_base(*b)
            } else if b_dependencies.is_empty() {
                relocatable_pc_base(*a)
            } else {
                None
            }
        }
        ImmExprRef::Sub(a, b) if pc_dependencies(*b).is_empty() => relocatable_pc_base(*a),
        _ => None,
    }
}

fn semantic_pc_derived_constant(
    op: MicroOpRef<'_>,
    insn: &dyn InsnView,
    env: &Env<impl Clone>,
) -> Option<PcDerivedConstantOrigin> {
    let MicroOpRef::Const { val, w, .. } = op else {
        return None;
    };
    let value_dependencies = pc_dependencies(val);
    let dependencies = value_dependencies.merge(pc_dependencies(w));
    let materialized_dependencies = dependencies.materialize()?;

    if pc_dependencies(w).is_empty()
        && let Some(base) = relocatable_pc_base(val)
    {
        let base_value = match base {
            ProgramCounterBase::InstructionAddress => insn.address(),
            ProgramCounterBase::NextInstructionAddress => insn.next_address(),
        };
        let resolved = resolve(val, insn, env);
        let displacement = resolved.wrapping_sub(base_value as i64);
        return Some(PcDerivedConstantOrigin::relocatable(
            base,
            base_value,
            displacement,
        ));
    }

    Some(PcDerivedConstantOrigin::non_relocatable(
        materialized_dependencies,
    ))
}

fn atomic_event_contract<E: IrEmitter>(
    ctx: &LiftCtx<E>,
    insn: &dyn InsnView,
    bits: u16,
    event: AtomicEventSpec,
    descriptor: MemoryEventDescriptor,
) -> MemoryEventContract<E::Value> {
    let memory = match insn.operand(event.memory_operand as usize) {
        OperandView::Memory(memory) => memory,
        _ => unreachable!("verified atomic memory operand must be memory"),
    };
    let mut request = ctx.segmented_request(ctx.memory_request(&memory, bits));
    request.ordering = match event.ordering {
        MemoryOrderingSource::Explicit(ordering) => ordering,
        MemoryOrderingSource::Instruction => insn.atomic_ordering(),
    };
    request.atomicity = Atomicity::Atomic(event.access);
    request.reservation = event.reservation;
    request.privilege = event.privilege;
    request.aarch64_load_barrier_read_excluded = matches!(
        descriptor.kind,
        crate::MemoryEventKind::ReadModifyWrite | crate::MemoryEventKind::CompareExchange
    ) && insn.aarch64_load_barrier_read_excluded();
    MemoryEventContract::new(request, descriptor, MemoryEventInputs::none())
        .expect("verified atomic event contract must be valid")
}

/// Turn an [`EffectSpec`] into a [`ControlEffect`], upgrading a fall-through to
/// an indirect jump when the program wrote the program counter (ARM32 PC-as-GPR)
/// and resolving each [`TargetSpec`] against the instruction.
fn finish<'p, V: Clone>(
    spec: EffectSpecRef<'p>,
    insn: &dyn InsnView,
    entry: &crate::dispatch::SemEntry,
    env: &Env<V>,
    terminal_site: SemanticSite,
) -> VmControlEffect<'p, V> {
    match spec {
        EffectSpecRef::FallThrough => match &env.pc_write {
            Some(v) => VmControlEffect::Jump {
                target: Target::indirect(v.clone()),
            },
            None => VmControlEffect::FallThrough,
        },
        EffectSpecRef::Trap { kind, payload } => VmControlEffect::Trap {
            kind,
            payload: resolve_trap_payload(payload, insn),
        },
        EffectSpecRef::ConditionalTrap {
            cond,
            kind,
            payload,
        } => VmControlEffect::ConditionalTrap {
            cond: env.get(cond),
            kind,
            payload: resolve_trap_payload(payload, insn),
            fallthrough: ControlTarget::NextInstruction,
        },
        EffectSpecRef::Jump(t) => VmControlEffect::Jump {
            target: target_of(t, insn, env),
        },
        EffectSpecRef::Branch {
            cond,
            taken,
            delay_slots,
            annul,
        } => VmControlEffect::Branch {
            cond: env.get(cond),
            taken: target_of(taken, insn, env),
            fallthrough: insn.next_address(),
            delay_slots,
            annul,
        },
        EffectSpecRef::Call {
            target,
            link,
            timing,
        } => VmControlEffect::Call {
            target: target_of(target, insn, env),
            return_to: insn.next_address(),
            link: ControlLinkValue::Computed(env.get(link)),
            timing,
        },
        EffectSpecRef::CallNextInstruction { target, timing } => VmControlEffect::Call {
            target: target_of(target, insn, env),
            return_to: insn.next_address(),
            link: ControlLinkValue::NextInstruction,
            timing,
        },
        EffectSpecRef::Ret(opt) => VmControlEffect::Return {
            target: opt.map(|s| env.get(s)),
            mode: crate::ModeSwitch::Same,
        },
        EffectSpecRef::RetMode(slot, mode) => VmControlEffect::Return {
            target: Some(env.get(slot)),
            mode,
        },
        EffectSpecRef::Rep { cond, body, latch } => VmControlEffect::Rep {
            cond: env.get(cond),
            body,
            latch,
            entry: *entry,
            parent_site: Box::new(terminal_site),
        },
        EffectSpecRef::LoopLatch { cond } => VmControlEffect::LoopLatch {
            cond: env.get(cond),
        },
        EffectSpecRef::Switch {
            value,
            cases,
            default,
        } => VmControlEffect::Switch {
            value: env.get(value),
            cases: cases
                .iter()
                .copied()
                .map(|case| {
                    (
                        case.materialize(&env.limits)
                            .expect("verified switch case must remain valid"),
                        resolve(case.target(), insn, env) as u64,
                    )
                })
                .collect(),
            default: resolve(default, insn, env) as u64,
        },
        EffectSpecRef::Stop(reason) => VmControlEffect::Stop { reason },
    }
}

fn resolve_trap_payload(spec: TrapPayloadSpec, insn: &dyn InsnView) -> TrapPayload {
    let immediate = match spec {
        TrapPayloadSpec::None => return TrapPayload::None,
        TrapPayloadSpec::Implicit { role, value, bits } => {
            TrapImmediate::try_new(role, value, bits, TrapImmediateSource::Implicit)
        }
        TrapPayloadSpec::EncodedOperand {
            role,
            operand,
            bits,
        } => {
            let OperandView::Immediate(value) = insn.operand(usize::from(operand)) else {
                unreachable!("verified trap payload operand must be an immediate")
            };
            let value = value
                .try_u64()
                .expect("verified trap payload immediate must fit its at-most-64-bit width");
            TrapImmediate::try_new(
                role,
                value,
                bits,
                TrapImmediateSource::EncodedOperand(u16::from(operand)),
            )
        }
    }
    .expect("verified trap payload must remain valid");
    TrapPayload::Immediate(immediate)
}

fn target_of<V: Clone>(t: TargetSpecRef<'_>, insn: &dyn InsnView, env: &Env<V>) -> Target<V> {
    use crate::control::ModeSwitch;
    match t {
        TargetSpecRef::Direct(e) => Target::Direct {
            va: resolve(e, insn, env) as u64,
            mode: ModeSwitch::Same,
        },
        TargetSpecRef::DirectMode(e, mode) => Target::Direct {
            va: resolve(e, insn, env) as u64,
            mode,
        },
        TargetSpecRef::Indirect(s) => Target::indirect(env.get(s)),
        TargetSpecRef::IndirectMode(s, mode) => Target::Indirect {
            value: env.get(s),
            mode,
        },
    }
}

/// Resolve a [`RoundSrc`] to a concrete [`RoundMode`](crate::ops::RoundMode). A
/// dynamic control register yields `Dynamic`; an immediate rounding field maps
/// the IEEE 2-bit encoding.
fn round_mode(src: RoundSrc, insn: &dyn InsnView) -> crate::ops::RoundMode {
    use crate::ops::RoundMode;
    match src {
        RoundSrc::Static(m) => m,
        RoundSrc::ControlReg(_) => RoundMode::Dynamic,
        RoundSrc::Operand(i) => match insn.operand(i as usize) {
            // x86 `ROUND*`/`RNDSCALE` imm8: bit 2 set → defer to the control
            // register (`MXCSR.RC`); otherwise bits [1:0] pick the IEEE mode.
            OperandView::Immediate(immediate) => match immediate.try_u64() {
                Ok(value) if value & 0b100 != 0 => RoundMode::Dynamic,
                Ok(value) => match value & 0b11 {
                    0 => RoundMode::Nearest,
                    1 => RoundMode::Down,
                    2 => RoundMode::Up,
                    _ => RoundMode::Zero,
                },
                Err(_) => RoundMode::Dynamic,
            },
            _ => RoundMode::Dynamic,
        },
        RoundSrc::Embedded | RoundSrc::EmbeddedWithControlReg(_) => {
            insn.embedded_rounding().unwrap_or(RoundMode::Dynamic)
        }
    }
}

/// The [`ImmExprRef::EmbeddedRounding`] value of an embedded-rounding
/// decorator: `Some(0..=3)` for nearest-even, toward −∞, toward +∞ and toward
/// zero (the 2-bit encoding [`RoundSrc::Operand`] decodes), `Some(4)` when the
/// instruction carries no decorator, and `None` for a static mode that 3-bit
/// selector cannot name (`NearestAway`, `Odd`). The verifier rejects a program
/// that would read the selector of such an instruction.
pub const fn embedded_rounding_selector(mode: Option<crate::ops::RoundMode>) -> Option<i64> {
    use crate::ops::RoundMode;
    match mode {
        None | Some(RoundMode::Dynamic) => Some(4),
        Some(RoundMode::Nearest) => Some(0),
        Some(RoundMode::Down) => Some(1),
        Some(RoundMode::Up) => Some(2),
        Some(RoundMode::Zero) => Some(3),
        Some(_) => None,
    }
}

/// [`BuildPred::SuppressAllExceptions`]: the bare `{sae}` decorator, or an EVEX
/// `{er}` (which implies SAE). An MVEX register-form static rounding does not
/// imply SAE — its SAE bit is `SSS[2]`, reported by
/// [`InsnView::suppresses_all_exceptions`] — so a rounding mode alone counts
/// only outside MVEX.
pub fn suppresses_all_exceptions(insn: &dyn InsnView) -> bool {
    insn.suppresses_all_exceptions()
        || (insn.embedded_rounding().is_some() && insn.mvex().is_none())
}

/// Resolve a [`Width`](ImmExpr) to a concrete bit-width.
const fn binop_result_bits(op: BinOp, operand_bits: u16) -> u16 {
    if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
        operand_bits.saturating_mul(2)
    } else {
        operand_bits
    }
}

fn width(w: ImmExprRef<'_>, insn: &dyn InsnView, env: &Env<impl Clone>) -> u16 {
    resolve(w, insn, env).max(0) as u16
}

/// The address operand of a memory access, at the request's address width.
///
/// An x86 address-size override computes the offset at the address-size
/// attribute (`AddrWidth`) and then uses it as an offset of the mode's width:
/// `67 AA` in 32-bit mode steps DI and accesses the zero-extended 16-bit
/// offset. A data access is then made at the linear width
/// ([`LiftCtx::guest_address_bits`]): in 16-bit code the offset is
/// zero-extended to 32 bits, so a 32-bit offset formed under `67` is not
/// narrowed and a multi-byte access at offset `0xFFFF` does not wrap. This is
/// the same widening [`crate::emitter::materialize_decoded_memory_address`] and
/// [`LiftCtx::flat_data_access`] apply to decoded operands. Without an
/// override, in a mode without segmentation semantics, this is the identity.
fn request_address<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    env: &Env<E::Value>,
    addr: Slot,
    request: &mut crate::memory::MemoryAccessRequest,
    access: SegmentAccess,
    guard: Option<E::Value>,
) -> E::Value
where
    E::Value: Clone,
{
    if ctx.segmentation_active() && request.address_space == crate::AddrSpace::Data {
        request.address_width_bits = crate::SEGMENTED_LINEAR_BITS;
        return segmented_slot_address(ctx, env, addr, request.data_width_bits, access, guard);
    }
    *request = ctx.segmented_request(request.clone());
    if request.address_space == crate::AddrSpace::Data
        && let Some((address, address_bits)) = flat_segment_address(ctx, env, addr)
    {
        request.address_width_bits = address_bits;
        return address;
    }
    let value = env.get(addr);
    let to = request.address_width_bits;
    fit_value(ctx, value, env.bits(addr), to)
}

/// Add FS or GS after the offset has wrapped at its address size. A decoded
/// memory operand normally has its base added when it is formed. VSIB lane
/// offsets and 64-bit implicit register addresses can need it here.
fn flat_segment_address<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    env: &Env<E::Value>,
    slot: Slot,
) -> Option<(E::Value, u16)> {
    let segment = match env.tag(slot) {
        Some(SegTag::Segment(segment)) => segment,
        None if ctx.guest_address_bits() == 64 => env.implicit_segment?,
        _ => return None,
    };
    if !matches!(segment, crate::Segment::Fs | crate::Segment::Gs) {
        return None;
    }
    let register = ctx.arch.addressing.segment_base(segment)?;
    let bits = ctx.guest_address_bits().max(env.bits(slot));
    let offset = fit_value(ctx, env.get(slot), env.bits(slot), bits);
    let base = ctx.emitter.reg(register);
    let base = fit_value(ctx, base, register.bits, bits);
    Some((ctx.emitter.binop(BinOp::Add, offset, base, bits), bits))
}

fn fit_value<E: IrEmitter>(ctx: &mut LiftCtx<E>, value: E::Value, from: u16, to: u16) -> E::Value {
    match from.cmp(&to) {
        core::cmp::Ordering::Less => ctx.emitter.zext(value, to),
        core::cmp::Ordering::Greater => ctx.emitter.trunc(value, to),
        core::cmp::Ordering::Equal => value,
    }
}

/// The address operand of an access this interpreter does not segment-translate
/// (a reporting access, a contract access): the slot at the request's address
/// width, widened — never narrowed — to the slot's own width.
fn unsegmented_slot_address<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    env: &Env<E::Value>,
    addr: Slot,
    request: &mut crate::memory::MemoryAccessRequest,
) -> E::Value
where
    E::Value: Clone,
{
    let from = env.bits(addr);
    request.address_width_bits = request.address_width_bits.max(from);
    fit_value(ctx, env.get(addr), from, request.address_width_bits)
}

/// The linear address of an access through `addr` under the architectural
/// segmentation model: a tagged offset is checked/translated through its
/// segment at its own width (never narrowed below it, so a 32-bit offset in
/// 16-bit code faults past the limit instead of wrapping); an untagged address
/// is an offset in the instruction's implicit segment when it declares one,
/// else already linear.
fn segmented_slot_address<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    env: &Env<E::Value>,
    addr: Slot,
    data_bits: u16,
    access: SegmentAccess,
    guard: Option<E::Value>,
) -> E::Value
where
    E::Value: Clone,
{
    let value = env.get(addr);
    let from = env.bits(addr);
    let (segment, stack) = match (env.tag(addr), env.implicit_segment) {
        (Some(SegTag::Linear), _) | (None, None) => {
            return fit_value(ctx, value, from, crate::SEGMENTED_LINEAR_BITS);
        }
        (None, Some(segment)) | (Some(SegTag::Segment(segment)), _) => (segment, false),
        (Some(SegTag::Stack), _) => (crate::Segment::Ss, true),
    };
    let offset_bits = segment_offset_bits(ctx, from);
    let offset = fit_value(ctx, value, from, offset_bits);
    ctx.segment_linear_address(
        segment,
        offset,
        offset_bits,
        data_bits,
        access,
        stack,
        guard,
    )
}

/// The width a segment offset held in a `from`-bit slot is checked at: the
/// slot's own width, at least the mode's offset width and at most the linear
/// width.
fn segment_offset_bits<E: IrEmitter>(ctx: &LiftCtx<E>, from: u16) -> u16 {
    from.max(ctx.profile.addr_bits)
        .min(crate::SEGMENTED_LINEAR_BITS)
}

/// The address operand of an atomic event, checked and translated like any
/// other access under segmentation, else at the linear width of the event's
/// contract ([`LiftCtx::segmented_request`]).
fn atomic_address<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    env: &Env<E::Value>,
    addr: Slot,
    data_bits: u16,
    access: SegmentAccess,
) -> E::Value
where
    E::Value: Clone,
{
    if ctx.segmentation_active() {
        segmented_slot_address(ctx, env, addr, data_bits, access, None)
    } else {
        let from = env.bits(addr);
        let to = from.max(ctx.guest_address_bits());
        fit_value(ctx, env.get(addr), from, to)
    }
}

/// The address inputs of an opaque boundary under the architectural
/// segmentation model. An address input that is a segment offset (tagged, or
/// untagged in an instruction with an implicit segment) is replaced by its
/// linear address; where the layout declares the boundary's extent through
/// that input ([`crate::OpaqueAccessExtent`]), the extent is checked first,
/// evaluated over the boundary's pre-translation inputs. Returns whether any
/// input changed, and the segments whose checks the boundary keeps: inputs
/// with no or an incomplete declared extent, and the implicit segment when
/// the boundary makes accesses whose address is not an input.
#[allow(clippy::too_many_arguments)]
fn segment_opaque_inputs<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    env: &Env<E::Value>,
    args: &[Slot],
    argv: &mut SmallVec<[E::Value; 4]>,
    input_bits: &mut SmallVec<[u16; 4]>,
    descriptor: &crate::OpaqueIntrinsic,
    layout: &'static crate::SegmentCacheLayout,
) -> (bool, SmallVec<[crate::Segment; 4]>)
where
    E::Value: Clone,
{
    let identity = descriptor.identity.name.as_str();
    let nonfaulting_prefetch = matches!(descriptor.faults, crate::OpaqueFaultBehavior::None)
        && matches!(
            &descriptor.memory,
            crate::OpaqueMemoryBehavior::Events(events) if !events.is_empty() && events.iter().all(|event| {
                event.class == crate::MemoryAccessClass::Prefetch
                    && event.may_fault == crate::MayFaultPolicy::Never
            })
        );
    let originals: SmallVec<[(E::Value, u16); 4]> = argv
        .iter()
        .cloned()
        .zip(input_bits.iter().copied())
        .collect();
    let mut changed = false;
    let mut owned: SmallVec<[crate::Segment; 4]> = SmallVec::new();
    for (index, &slot) in args.iter().enumerate() {
        if descriptor.inputs[index].role != crate::OpaqueInputRole::Address {
            continue;
        }
        let segment = match (env.tag(slot), env.implicit_segment) {
            (Some(SegTag::Segment(segment)), _) | (None, Some(segment)) => segment,
            (Some(SegTag::Stack), _) => crate::Segment::Ss,
            (Some(SegTag::Linear), _) | (None, None) => continue,
        };
        let offset_bits = segment_offset_bits(ctx, env.bits(slot));
        let wrap_bits = env.bits(slot).min(offset_bits);
        let offset = fit_value(ctx, env.get(slot), env.bits(slot), offset_bits);
        if nonfaulting_prefetch {
            // Linearize the hint without granting a segment fault to the
            // provider. The provider may discard an unusable address.
            argv[index] = ctx.segment_unchecked_linear_address(segment, offset, offset_bits);
            input_bits[index] = crate::SEGMENTED_LINEAR_BITS;
            changed = true;
            continue;
        }
        let extent = layout
            .opaque_extents
            .iter()
            .find(|extent| extent.identity == identity && usize::from(extent.input) == index);
        argv[index] = match extent {
            Some(extent) => {
                if !extent.complete {
                    owned.push(segment);
                }
                let bytes = ctx.eval_extent(&extent.bytes, &originals);
                ctx.segment_check_extent(
                    segment,
                    offset,
                    offset_bits,
                    wrap_bits,
                    bytes,
                    extent.access,
                )
            }
            None => {
                owned.push(segment);
                ctx.segment_unchecked_linear_address(segment, offset, offset_bits)
            }
        };
        input_bits[index] = crate::SEGMENTED_LINEAR_BITS;
        changed = true;
    }
    if let Some(segment) = env.implicit_segment
        && !nonfaulting_prefetch
    {
        let addressless = match &descriptor.memory {
            crate::OpaqueMemoryBehavior::Unknown => true,
            crate::OpaqueMemoryBehavior::Events(events) => {
                events.iter().any(|event| event.address.is_none())
            }
            crate::OpaqueMemoryBehavior::None => false,
        };
        if addressless {
            owned.push(segment);
        }
    }
    (changed, owned)
}

/// Declare on `descriptor` the segment state a boundary needs to make the
/// checks of its own accesses through `segments`: reads of each segment's
/// hidden base, limit and attributes and of the protection-enable bit, and
/// the segment's limit fault (`#SS` for the stack segment, else `#GP`).
fn declare_boundary_segments(
    descriptor: &mut crate::OpaqueIntrinsic,
    layout: &crate::SegmentCacheLayout,
    segments: &[crate::Segment],
) {
    if !segments.is_empty() {
        descriptor.fidelity.facets = descriptor
            .fidelity
            .facets
            .union(crate::ObservableFacets::REGISTERS)
            .union(crate::ObservableFacets::FAULTS);
    }
    for &segment in segments {
        let index = segment as usize;
        for reg in [
            layout.bases[index],
            layout.limits[index],
            layout.attributes[index],
            layout.protection_enable,
        ] {
            let effect = crate::OpaqueRegisterEffect {
                target: crate::OpaqueRegisterTarget::Slice(reg),
                effect: crate::OpaqueRegisterEffectKind::Read,
            };
            if !descriptor.registers.contains(&effect) {
                descriptor.registers.push(effect);
            }
        }
        let kind = crate::OpaqueFaultKind::from(if segment == crate::Segment::Ss {
            layout.stack_fault
        } else {
            layout.general_protection
        });
        let fault = crate::OpaqueFault {
            kind: kind.clone(),
            condition: None,
        };
        match &mut descriptor.faults {
            crate::OpaqueFaultBehavior::May(faults) => {
                if !faults.iter().any(|existing| existing.kind == kind) {
                    faults.push(fault);
                }
            }
            crate::OpaqueFaultBehavior::None => {
                descriptor.faults = crate::OpaqueFaultBehavior::May(vec![fault]);
            }
            crate::OpaqueFaultBehavior::Unknown => {}
        }
    }
}

/// Under the architectural segmentation model a near transfer whose target
/// offset is beyond the code segment's limit raises the general-protection
/// fault (x86 `#GP(0)`), in real-address and protected mode alike. The check
/// is emitted with the terminal; a restartable fault observes no preceding
/// effect of the instruction. Mode-switching (far) targets are checked by the
/// architecture's far-transfer semantics instead.
fn check_code_limit<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    env: &Env<E::Value>,
    spec: EffectSpecRef<'_>,
) where
    E::Value: Clone,
{
    if !ctx.segmentation_active() {
        return;
    }
    let (target, guard) = match spec {
        EffectSpecRef::Jump(target)
        | EffectSpecRef::Call { target, .. }
        | EffectSpecRef::CallNextInstruction { target, .. } => (target, None),
        EffectSpecRef::Branch { cond, taken, .. } => (taken, Some(env.get(cond))),
        EffectSpecRef::Ret(Some(slot)) => (TargetSpecRef::Indirect(slot), None),
        _ => return,
    };
    let (offset, bits) = match target {
        TargetSpecRef::Direct(expr) => {
            let value = resolve(expr, insn, env) as u64;
            let lin = crate::SEGMENTED_LINEAR_BITS;
            (ctx.emitter.imm(value & u64::from(u32::MAX), lin), lin)
        }
        TargetSpecRef::Indirect(slot) => (env.get(slot), env.bits(slot)),
        _ => return,
    };
    ctx.check_near_target_limit(offset, bits, guard);
}

/// Bank member `base.cid + offset` of a `count`-register bank, or `None` when
/// `offset` lies outside `0..count`.
pub(crate) fn computed_register_id(
    base: RegisterId,
    offset: i64,
    count: u16,
) -> Option<RegisterId> {
    let offset = u16::try_from(offset)
        .ok()
        .filter(|&offset| offset < count)?;
    Some(RegisterId {
        cid: base.cid.checked_add(u32::from(offset))?,
        ..base
    })
}

/// The plain register op a computed-register op is for this instruction and
/// lane: [`MicroOpRef::ReadRegComputed`] and its writes become the
/// [`RegRef::Named`] op on bank member `base.cid + offset`. Every other op is
/// returned unchanged.
fn resolve_computed_register<'a>(
    op: MicroOpRef<'a>,
    insn: &dyn InsnView,
    env: &Env<impl Clone>,
) -> MicroOpRef<'a> {
    let member = |base, offset, count| {
        RegRef::Named(
            computed_register_id(base, resolve(offset, insn, env), count)
                .expect("verified computed register offset lies in its bank"),
        )
    };
    match op {
        MicroOpRef::ReadRegComputed {
            dst,
            base,
            offset,
            count,
            w,
        } => MicroOpRef::ReadReg {
            dst,
            reg: member(base, offset, count),
            w,
        },
        MicroOpRef::WriteRegComputed {
            base,
            offset,
            count,
            src,
            w,
        } => MicroOpRef::WriteReg {
            reg: member(base, offset, count),
            src,
            w,
        },
        MicroOpRef::WriteRegCondComputed {
            base,
            offset,
            count,
            src,
            cond,
            w,
        } => MicroOpRef::WriteRegCond {
            reg: member(base, offset, count),
            src,
            cond,
            w,
        },
        other => other,
    }
}

/// The register a [`RegRef::RebasedOperand`] names for this instruction.
/// Verification guarantees the operand is a bank member.
fn rebased_register(
    insn: &dyn InsnView,
    operand: u8,
    base: RegisterId,
    from_cid: u32,
    xor: u16,
) -> RegisterId {
    let OperandView::Register(register) = insn.operand(usize::from(operand)) else {
        unreachable!("verified RebasedOperand operand must be a register")
    };
    RegisterId {
        cid: base.cid + ((register.id.cid - from_cid) ^ u32::from(xor)),
        ..base
    }
}

/// The register a [`RegRef::RebasedOperand`] names for `insn`, or `None` when
/// the operand is not an offset-0 register of `base`'s architecture and role
/// with `cid` in `[from_cid, from_cid + count)`, or the `xor`-ed index leaves
/// the bank.
pub(crate) fn rebased_register_id(
    insn: &dyn InsnView,
    operand: u8,
    base: RegisterId,
    from_cid: u32,
    count: u16,
    xor: u16,
) -> Option<RegisterId> {
    if usize::from(operand) >= insn.operand_count() {
        return None;
    }
    let OperandView::Register(register) = insn.operand(usize::from(operand)) else {
        return None;
    };
    let id = register.id;
    if id.offset != 0 || id.arch != base.arch || id.role != base.role {
        return None;
    }
    let index = id.cid.checked_sub(from_cid)?;
    let member = index ^ u32::from(xor);
    if index >= u32::from(count) || member >= u32::from(count) {
        return None;
    }
    Some(RegisterId {
        cid: base.cid.checked_add(member)?,
        ..base
    })
}

/// [`ImmExprRef::InsnWord`]: the first four encoding bytes, little-endian.
pub(crate) fn insn_word(insn: &dyn InsnView) -> Option<u32> {
    let encoding = insn.encoding()?;
    let bytes = encoding.as_bytes().get(..4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// [`ImmExprRef::X86FpuOpcode`]: the 11-bit x87 FOP, `((escape & 7) << 8) |
/// modrm`, after legacy prefixes (and REX or map-0 REX2 in 64-bit mode);
/// `None` without an encoding or an x87 escape byte.
pub(crate) fn x86_fpu_opcode(insn: &dyn InsnView) -> Option<u16> {
    let encoding = insn.encoding()?;
    let bytes = encoding.as_bytes();
    let long = insn.mode_addr_bits() == Some(64);
    let mut index = bytes.iter().position(|&byte| {
        !matches!(
            byte,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x9b
        ) && (!long || !(0x40..=0x4f).contains(&byte))
    })?;
    if long && bytes[index] == 0xd5 {
        let payload = *bytes.get(index + 1)?;
        if payload & 0x80 != 0 {
            return None;
        }
        index += 2;
    }
    let escape = *bytes.get(index)?;
    let modrm = *bytes.get(index + 1)?;
    (0xd8..=0xdf)
        .contains(&escape)
        .then_some((u16::from(escape & 7) << 8) | u16::from(modrm))
}

/// [`ImmExprRef::MemSegment`]: memory operand `i`'s segment as `0..=5`,
/// defaulting to `DS`.
pub(crate) fn mem_segment(insn: &dyn InsnView, i: u8) -> u8 {
    match insn.operand(usize::from(i)) {
        OperandView::Memory(memory) => memory.segment.unwrap_or(crate::Segment::Ds) as u8,
        _ => crate::Segment::Ds as u8,
    }
}

/// The segment tag of a register read used as an implicit address under the
/// architectural segmentation model:
///
/// * the stack pointer, and the layout's frame registers, address the stack
///   segment (with its B-bit address size);
/// * a register that is the base of one of the instruction's decoded data
///   memory operands (x86 string operands `DS:[SI]`/`ES:[DI]`, honoring a
///   segment override) addresses that operand's segment;
/// * any other register value is an untagged (linear) address.
fn register_segment_tag<E: IrEmitter>(
    ctx: &LiftCtx<E>,
    insn: &dyn InsnView,
    reg: RegRef,
) -> Option<SegTag> {
    let id = match reg {
        RegRef::StackPointer => return Some(SegTag::Stack),
        RegRef::Named(id) | RegRef::Raw(id) => id,
        _ => return None,
    };
    let layout = ctx.segmentation_layout()?;
    let same =
        |other: RegisterId| other.arch == id.arch && other.role == id.role && other.cid == id.cid;
    if same(ctx.arch.stack_model.sp.id) || layout.frame_registers.iter().any(|&r| same(r)) {
        return Some(SegTag::Stack);
    }
    (0..insn.operand_count()).find_map(|i| match insn.operand(i) {
        OperandView::Memory(memory)
            if ctx.segmented_space(&memory) && memory.base.is_some_and(|b| same(b.id)) =>
        {
            Some(SegTag::Segment(LiftCtx::<E>::operand_segment(&memory)))
        }
        _ => None,
    })
}

/// The segment tag of decoded memory operand `op`'s effective address when
/// the architectural segmentation model is active.
fn operand_segment_tag<E: IrEmitter>(
    ctx: &LiftCtx<E>,
    insn: &dyn InsnView,
    op: u8,
) -> Option<SegTag> {
    match insn.operand(usize::from(op)) {
        OperandView::Memory(memory) if ctx.segmented_space(&memory) => {
            Some(SegTag::Segment(LiftCtx::<E>::operand_segment(&memory)))
        }
        _ => None,
    }
}

/// Resolve an [`ImmExpr`] to a concrete integer against the decoded instruction.
fn resolve(e: ImmExprRef<'_>, insn: &dyn InsnView, env: &Env<impl Clone>) -> i64 {
    match e {
        ImmExprRef::Lit(n) => n,
        ImmExprRef::DstWidth => insn.operand_width() as i64,
        ImmExprRef::DstWidthX2 => insn.operand_width() as i64 * 2,
        ImmExprRef::HalfDst => (insn.operand_width() as i64 / 2).max(1),
        ImmExprRef::OperandWidth(i) => operand_bits(insn, i as usize) as i64,
        ImmExprRef::OperandVectorWidth(i) => {
            insn.operand_vector_bits(i as usize)
                .unwrap_or_else(|| operand_bits(insn, i as usize)) as i64
        }
        ImmExprRef::ImmOfOperand(i) => match insn.operand(i as usize) {
            OperandView::Immediate(immediate) => immediate
                .try_u64()
                .expect("verified ImmOfOperand must fit its 64-bit expression domain")
                as i64,
            _ => 0,
        },
        ImmExprRef::SystemRegisterSelectorOfOperand(i) => match insn.operand(i as usize) {
            OperandView::SystemRegister(selector) => selector.encoding() as i64,
            _ => 0,
        },
        ImmExprRef::OperandRegNum(i) => match insn.operand(i as usize) {
            OperandView::Register(d) => d.id.cid as i64,
            _ => 0,
        },
        ImmExprRef::ElemBits => insn
            .vector_shape()
            .map(|(eb, _)| eb)
            .unwrap_or_else(|| insn.operand_width()) as i64,
        ImmExprRef::LaneCount => insn.vector_shape().map(|(_, n)| n).unwrap_or(1) as i64,
        ImmExprRef::OperandLane(i) => insn
            .operand_lane(i as usize)
            .map(|(_, l)| l as i64)
            .unwrap_or(0),
        ImmExprRef::OperandLaneBits(i) => insn
            .operand_lane(i as usize)
            .map(|(eb, _)| eb as i64)
            .unwrap_or(0),
        ImmExprRef::OperandShift(i) => insn.operand_shift(i as usize).unwrap_or(0) as i64,
        ImmExprRef::MemScale(i) => match insn.operand(i as usize) {
            OperandView::Memory(mv) => mv.index.map(|(_, s)| s as i64).unwrap_or(1),
            _ => 1,
        },
        ImmExprRef::MemIndexWidth(i) => match insn.operand(i as usize) {
            OperandView::Memory(mv) => mv.index.map(|(d, _)| d.bits as i64).unwrap_or(0),
            _ => 0,
        },
        ImmExprRef::MemDisp(i) => match insn.operand(i as usize) {
            OperandView::Memory(mv) => mv.displacement,
            _ => 0,
        },
        ImmExprRef::Lane => env.lane,
        ImmExprRef::OuterLane(depth) => env.outer_lane(depth),
        ImmExprRef::InsnAddr => insn.address() as i64,
        ImmExprRef::NextAddr => insn.next_address() as i64,
        ImmExprRef::EmbeddedRounding => embedded_rounding_selector(insn.embedded_rounding())
            .expect("verified EmbeddedRounding names an encodable static rounding mode"),
        ImmExprRef::EntryNarrowBits => env.e_narrow as i64,
        ImmExprRef::StackWidth => env.stack_width as i64,
        ImmExprRef::AddrWidth => env.addr_bits as i64,
        ImmExprRef::AddressSize => env.address_size as i64,
        ImmExprRef::GuestAddrWidth => env.guest_addr_bits as i64,
        ImmExprRef::OperandRegisterShiftAmount(i) => insn
            .operand_register_shift(usize::from(i))
            .map_or(0, |shift| i64::from(shift.amount)),
        ImmExprRef::OperandRegisterExtendAmount(i) => insn
            .operand_register_extension(usize::from(i))
            .map_or(0, |extend| i64::from(extend.amount)),
        ImmExprRef::InsnWord => {
            i64::from(insn_word(insn).expect("verified InsnWord view retains its encoding"))
        }
        ImmExprRef::X86FpuOpcode => i64::from(
            x86_fpu_opcode(insn).expect("verified X86FpuOpcode view retains an x87 escape"),
        ),
        ImmExprRef::MemSegment(i) => i64::from(mem_segment(insn, i)),
        ImmExprRef::Add(a, b) => resolve(*a, insn, env) + resolve(*b, insn, env),
        ImmExprRef::Sub(a, b) => resolve(*a, insn, env) - resolve(*b, insn, env),
        ImmExprRef::Mul(a, b) => resolve(*a, insn, env) * resolve(*b, insn, env),
        ImmExprRef::Shl(a, b) => resolve(*a, insn, env) << resolve(*b, insn, env),
        ImmExprRef::Shr(a, b) => resolve(*a, insn, env) >> resolve(*b, insn, env),
        ImmExprRef::And(a, b) => resolve(*a, insn, env) & resolve(*b, insn, env),
        ImmExprRef::Xor(a, b) => resolve(*a, insn, env) ^ resolve(*b, insn, env),
        ImmExprRef::Div(a, b) => {
            let d = resolve(*b, insn, env);
            if d == 0 {
                0
            } else {
                resolve(*a, insn, env) / d
            }
        }
        ImmExprRef::Mask(n) => {
            let bits = resolve(*n, insn, env);
            if bits <= 0 {
                0
            } else if bits >= 64 {
                -1 // all ones
            } else if bits == 63 {
                i64::MAX
            } else {
                (1i64 << bits) - 1
            }
        }
    }
}

/// The natural bit-width of operand `i` (register/immediate/memory).
fn operand_bits(insn: &dyn InsnView, i: usize) -> u16 {
    match insn.operand(i) {
        OperandView::Register(d) => d.bits,
        OperandView::Immediate(immediate) => immediate.bits(),
        OperandView::SystemRegister(selector) => selector.encoding_bits(),
        OperandView::Memory(m) => m.size_bits,
        OperandView::Condition(_) => 1,
        OperandView::MultiReg(regs) => regs.first().map(|d| d.bits).unwrap_or(0),
    }
}

fn cond_of(src: CondSrc, insn: &dyn InsnView) -> Cond {
    match src {
        CondSrc::Lit(c) => c,
        CondSrc::InsnPredicate => insn.predicate().unwrap_or(Cond::Always),
        CondSrc::Operand(i) => match insn.operand(i as usize) {
            OperandView::Condition(c) => c,
            _ => Cond::Always,
        },
    }
}

fn build_pred(pred: BuildPred, insn: &dyn InsnView, env: &Env<impl Clone>) -> bool {
    match pred {
        BuildPred::EntryCarryIn => env.e_carry_in,
        BuildPred::OperandRegisterShiftIs { op, kind } => insn
            .operand_register_shift(usize::from(op))
            .is_some_and(|shift| shift.kind == kind),
        BuildPred::OperandRegisterExtendIs { op, kind } => insn
            .operand_register_extension(usize::from(op))
            .is_some_and(|extend| extend.kind == kind),
        BuildPred::EntryIsExtend => env.e_is_extend,
        BuildPred::EntryHasNarrow => env.e_narrow != 0,
        BuildPred::DstWidthEq(n) => insn.operand_width() == n,
        BuildPred::ElemBitsEq(n) => {
            insn.vector_shape()
                .map(|(bits, _)| bits)
                .unwrap_or_else(|| insn.operand_width())
                == n
        }
        BuildPred::DstWidthNe(n) => insn.operand_width() != n,
        BuildPred::DstWidthGe(n) => insn.operand_width() >= n,
        BuildPred::DstWidthLe(n) => insn.operand_width() <= n,
        BuildPred::OperandIsMemory(i) => matches!(insn.operand(i as usize), OperandView::Memory(_)),
        BuildPred::OperandIsImmediate(i) => {
            matches!(insn.operand(i as usize), OperandView::Immediate(_))
        }
        BuildPred::OperandIsSystemRegister(i) => {
            matches!(insn.operand(i as usize), OperandView::SystemRegister(_))
        }
        BuildPred::OperandImmZero(i) => {
            matches!(
                insn.operand(i as usize),
                OperandView::Immediate(immediate) if immediate.is_zero()
            )
        }
        BuildPred::OperandImmBit { op, bit } => {
            matches!(
                insn.operand(op as usize),
                OperandView::Immediate(immediate) if immediate.bit(bit).unwrap_or(false)
            )
        }
        BuildPred::OperandIsRegister(i) => {
            matches!(insn.operand(i as usize), OperandView::Register(_))
        }
        BuildPred::OperandRegisterIs { op, id } => {
            matches!(insn.operand(op as usize), OperandView::Register(register) if register.id == id)
        }
        BuildPred::MemoryBaseIs { op, id } => {
            matches!(insn.operand(op as usize), OperandView::Memory(memory)
                if memory.base.is_some_and(|base| base.id == id))
        }
        BuildPred::OperandRegisterInRange { op, first, count } => {
            crate::operand::register_in_range(insn.operand(op as usize), first, count)
        }
        BuildPred::WritebackOverlapsRegister { register, memory } => {
            crate::operand::writeback_overlaps_register(
                insn.operand(register as usize),
                insn.operand(memory as usize),
            )
        }
        BuildPred::OperandHasWriteback(op) => {
            matches!(insn.operand(op as usize), OperandView::Memory(memory)
                if memory.writeback != crate::Writeback::None)
        }
        BuildPred::OperandsSameRegister { left, right } => crate::operand::operands_same_register(
            insn.operand(left as usize),
            insn.operand(right as usize),
        ),
        BuildPred::OperandWidthGe { op, n } => operand_bits(insn, op as usize) >= n,
        BuildPred::OperandCountGe(n) => insn.operand_count() >= n as usize,
        BuildPred::HasPredicate => insn.predicate().is_some(),
        BuildPred::HasRepPrefix => insn.rep_prefix().is_some(),
        BuildPred::HasRepNePrefix => {
            matches!(insn.rep_prefix(), Some(crate::decoder::RepPrefix::RepNe))
        }
        BuildPred::IsVector => insn.vector_shape().is_some(),
        BuildPred::LaneEven => env.lane % 2 == 0,
        BuildPred::OperandHasLane(i) => insn.operand_lane(i as usize).is_some(),
        BuildPred::HasBroadcast => insn.is_broadcast(),
        BuildPred::HasEmbeddedRounding => insn.embedded_rounding().is_some(),
        BuildPred::SuppressAllExceptions => suppresses_all_exceptions(insn),
        BuildPred::MaskZeroing => insn.write_mask().is_some_and(|w| w.zeroing),
        BuildPred::HasWriteMask => insn.write_mask().is_some(),
        // The view wins when it carries a mode, so the arm the verifier admitted
        // is the arm that is emitted; the lift context's profile is the fallback
        // for a view that carries none. `ValidatedInsn` reports that same
        // profile, so on the lift path the two are one answer.
        BuildPred::LongMode => insn.mode_addr_bits().unwrap_or(env.addr_bits) == 64,
        BuildPred::LegacyMode16 => insn.mode_addr_bits().unwrap_or(env.addr_bits) == 16,
        BuildPred::PredicateIs(cond) => insn.predicate() == Some(cond),
        BuildPred::Mvex(pred) => pred.holds(insn),
    }
}

/// The vector registers of a `MultiReg` operand (`{v0.4s, v1.4s}`), or the single
/// register of a one-element list.
fn multireg_of(insn: &dyn InsnView, i: usize) -> smallvec::SmallVec<[RegisterDesc; 4]> {
    match insn.operand(i) {
        OperandView::MultiReg(regs) => regs,
        OperandView::Register(d) => {
            let mut v = smallvec::SmallVec::new();
            v.push(d);
            v
        }
        _ => smallvec::SmallVec::new(),
    }
}

/// Expand a fixed-width byte table lookup entirely through ordinary emitter
/// primitives. Sources are deliberately materialized before the destination is
/// written: AArch64 permits `Vd` to overlap `Vm` or any member of `{Vn ...}`.
fn vector_table_lookup<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    dst: u8,
    table: u8,
    indices: u8,
    preserve_out_of_range: bool,
) {
    let OperandView::Register(destination) = insn.operand(usize::from(dst)) else {
        return;
    };
    let OperandView::Register(index_register) = insn.operand(usize::from(indices)) else {
        return;
    };
    let table_registers = multireg_of(insn, usize::from(table));
    let Some((8, lanes @ (8 | 16))) = insn.vector_shape() else {
        return;
    };
    if table_registers.is_empty() {
        return;
    }

    let index_value = ctx.emitter.with_semantic_site_refinement(
        structured_refinement(indices, SemanticOperandRole::Read, None),
        |emitter| emitter.reg(index_register),
    );
    let old_destination = preserve_out_of_range.then(|| {
        ctx.emitter.with_semantic_site_refinement(
            structured_refinement(dst, SemanticOperandRole::Read, None),
            |emitter| emitter.reg(destination),
        )
    });
    let table_values = table_registers
        .iter()
        .map(|register| {
            ctx.emitter.with_semantic_site_refinement(
                structured_refinement(table, SemanticOperandRole::Read, None),
                |emitter| emitter.reg(*register),
            )
        })
        .collect::<SmallVec<[E::Value; 4]>>();

    // Every architectural SIMD destination names the full 128-bit physical
    // register. Q=0 computes eight bytes below and therefore leaves the upper
    // eight bytes zero in this accumulator.
    let mut result = ctx.emitter.imm(0, destination.bits);
    for lane in 0..u32::from(lanes) {
        let index_byte = ctx.emitter.with_semantic_site_refinement(
            structured_refinement(indices, SemanticOperandRole::Read, Some(lane)),
            |emitter| emitter.extract_element(index_value.clone(), lane, 8),
        );
        let selected_byte = ctx.emitter.with_semantic_site_refinement(
            structured_refinement(table, SemanticOperandRole::Read, Some(lane)),
            |emitter| {
                let wide_index = emitter.zext(index_byte.clone(), 128);
                let byte_mask = emitter.imm(15, 128);
                let byte_in_register = emitter.binop(BinOp::And, wide_index, byte_mask, 128);
                let three = emitter.imm(3, 128);
                let shift = emitter.binop(BinOp::Shl, byte_in_register, three, 128);

                let mut selected_register = table_values[0].clone();
                for (register_index, register_value) in table_values.iter().enumerate().skip(1) {
                    let threshold = emitter.imm((register_index * 16) as u64, 8);
                    let use_later = emitter.compare(CmpOp::UGe, index_byte.clone(), threshold);
                    selected_register =
                        emitter.select(use_later, register_value.clone(), selected_register);
                }
                let shifted = emitter.binop(BinOp::LShr, selected_register, shift, 128);
                emitter.trunc(shifted, 8)
            },
        );
        let fallback = if let Some(old_destination) = &old_destination {
            ctx.emitter.with_semantic_site_refinement(
                structured_refinement(dst, SemanticOperandRole::Read, Some(lane)),
                |emitter| emitter.extract_element(old_destination.clone(), lane, 8),
            )
        } else {
            ctx.emitter.imm(0, 8)
        };
        let lane_value = ctx.emitter.with_semantic_site_refinement(
            structured_refinement(indices, SemanticOperandRole::Read, Some(lane)),
            |emitter| {
                let limit = emitter.imm((table_values.len() * 16) as u64, 8);
                let in_range = emitter.compare(CmpOp::ULt, index_byte, limit);
                emitter.select(in_range, selected_byte, fallback)
            },
        );
        result = ctx.emitter.with_semantic_site_refinement(
            structured_refinement(dst, SemanticOperandRole::Write, Some(lane)),
            |emitter| emitter.insert_element(result, lane_value, lane, destination.bits),
        );
    }
    ctx.emitter.with_semantic_site_refinement(
        structured_refinement(dst, SemanticOperandRole::Write, None),
        |emitter| emitter.write_reg(destination, result),
    );
}

fn structured_refinement(
    operand: u8,
    role: SemanticOperandRole,
    lane: Option<u32>,
) -> SemanticSiteRefinement {
    let refinement =
        SemanticSiteRefinement::new().with_operand(SemanticOperandSite::new(operand, role));
    match lane {
        Some(lane) => refinement.with_lane(lane),
        None => refinement.without_lane(),
    }
}

fn structured_effective_address<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    memory_operand: u8,
) -> E::Value {
    ctx.emitter
        .push_semantic_site_refinement(structured_refinement(
            memory_operand,
            SemanticOperandRole::Address,
            None,
        ));
    let address = ctx.effective_address(insn, usize::from(memory_operand));
    ctx.emitter.pop_semantic_site_refinement();
    address
}

/// Apply pre/post-index writeback for a structured load/store's memory operand.
fn structured_writeback<E: IrEmitter>(ctx: &mut LiftCtx<E>, insn: &dyn InsnView, i: u8) {
    if insn.structured_writeback_in_program() {
        return;
    }
    ctx.emitter
        .push_semantic_site_refinement(structured_refinement(
            i,
            SemanticOperandRole::Writeback,
            None,
        ));
    if let OperandView::Memory(mv) = insn.operand(usize::from(i)) {
        ctx.apply_writeback(&mv);
    }
    ctx.emitter.pop_semantic_site_refinement();
}

fn structured_memory_request<E: IrEmitter>(
    ctx: &LiftCtx<E>,
    insn: &dyn InsnView,
    memory_operand: usize,
    data_bits: u16,
) -> crate::MemoryAccessRequest {
    match insn.operand(memory_operand) {
        OperandView::Memory(memory) => {
            let mut request = ctx.memory_request(&memory, data_bits);
            if ctx.arch.id == crate::Architecture::ARM64 {
                let uses_sp = memory
                    .base
                    .is_some_and(|base| base.id == ctx.arch.register_file.stack_pointer.id);
                request.aarch64_asimd_access = Some(crate::Aarch64AsimdAccess {
                    tagchecked: memory.writeback != crate::Writeback::None || !uses_sp,
                    pan_applies: true,
                    structured_offset_bytes: None,
                });
            }
            request
        }
        _ => unreachable!("verified structured access operand must be memory"),
    }
}

fn structured_member_request(
    request: &crate::MemoryAccessRequest,
    offset_bytes: u64,
) -> crate::MemoryAccessRequest {
    let mut member = request.clone();
    if let Some(access) = member.aarch64_asimd_access.as_mut() {
        access.structured_offset_bytes = Some(offset_bytes as u8);
    }
    member
}

/// Decode an ascending memory element index into its register and lane.
fn structured_element(
    index: usize,
    registers: usize,
    lanes: usize,
    interleave: bool,
) -> (usize, u32) {
    if interleave {
        (index % registers, (index / registers) as u32)
    } else {
        (index / lanes, (index % lanes) as u32)
    }
}

/// Interpret NEON `LD1`–`LD4`/`LD1R`: for each register in the list, build its
/// value lane-by-lane from `mem` (de-interleaving per `interleave`) and write it.
fn structured_load<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    abits: u16,
    list: u8,
    mem: u8,
    interleave: bool,
    replicate: bool,
) {
    let regs = multireg_of(insn, list as usize);
    if regs.is_empty() {
        return;
    }
    let indexed_lane = insn.operand_lane(list as usize);
    let (eb, lanes) = indexed_lane
        .map(|(bits, _)| (bits, 1))
        .unwrap_or_else(|| insn.vector_shape().unwrap_or((8, 8)));
    let ebytes = u64::from((eb / 8).max(1));
    let base = structured_effective_address(ctx, insn, mem);
    let mut request = structured_memory_request(ctx, insn, mem as usize, eb);
    if ctx.arch.id == crate::Architecture::ARM64 {
        request.aarch64_structured_load_destinations =
            Some(crate::Aarch64StructuredLoadDestinations {
                first: regs[0].id,
                count: regs.len() as u8,
            });
    }

    // Single-structure form `{Vt.<T>}[i]`: one element per register into lane `i`,
    // preserving the register's other lanes (a read-modify-insert).
    if let Some((_, lane)) = indexed_lane {
        for (r, reg) in regs.iter().enumerate() {
            let addr = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(mem, SemanticOperandRole::Address, Some(lane)),
                |emitter| {
                    let off = emitter.imm((r as u64) * ebytes, abits);
                    emitter.binop(BinOp::Add, base.clone(), off, abits)
                },
            );
            let elem = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(mem, SemanticOperandRole::MemoryData, Some(lane)),
                |emitter| {
                    emitter.load(addr, structured_member_request(&request, r as u64 * ebytes))
                },
            );
            let cur = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(list, SemanticOperandRole::Read, Some(lane)),
                |emitter| emitter.reg(*reg),
            );
            ctx.emitter.with_semantic_site_refinement(
                structured_refinement(list, SemanticOperandRole::Write, Some(lane)),
                |emitter| {
                    let updated = emitter.insert_element(cur, elem, lane, reg.bits);
                    emitter.write_reg(*reg, updated);
                },
            );
        }
        structured_writeback(ctx, insn, mem);
        return;
    }
    let written_bits = eb.saturating_mul(lanes);
    if replicate {
        for (r, reg) in regs.iter().enumerate() {
            let total = reg.bits.max(written_bits);
            let addr = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(mem, SemanticOperandRole::Address, None),
                |emitter| {
                    let off = emitter.imm((r as u64) * ebytes, abits);
                    emitter.binop(BinOp::Add, base.clone(), off, abits)
                },
            );
            let elem = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(mem, SemanticOperandRole::MemoryData, None),
                |emitter| {
                    emitter.load(addr, structured_member_request(&request, r as u64 * ebytes))
                },
            );
            ctx.emitter.with_semantic_site_refinement(
                structured_refinement(list, SemanticOperandRole::Write, None),
                |emitter| {
                    let value = emitter.broadcast(elem, eb, lanes);
                    // As in the non-replicating form below, a 64-bit (Q=0)
                    // arrangement clears the rest of the physical register.
                    let value = if written_bits < total {
                        emitter.zext(value, total)
                    } else {
                        value
                    };
                    emitter.write_reg(*reg, value);
                },
            );
        }
    } else {
        let mut values = regs
            .iter()
            .map(|reg| {
                let total = reg.bits.max(written_bits);
                ctx.emitter.with_semantic_site_refinement(
                    structured_refinement(list, SemanticOperandRole::Write, None),
                    |emitter| emitter.imm(0, total),
                )
            })
            .collect::<SmallVec<[E::Value; 4]>>();
        for index in 0..regs.len() * usize::from(lanes) {
            let (r, lane) = structured_element(index, regs.len(), usize::from(lanes), interleave);
            let total = regs[r].bits.max(written_bits);
            let addr = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(mem, SemanticOperandRole::Address, Some(lane)),
                |emitter| {
                    let off = emitter.imm(index as u64 * ebytes, abits);
                    emitter.binop(BinOp::Add, base.clone(), off, abits)
                },
            );
            let elem = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(mem, SemanticOperandRole::MemoryData, Some(lane)),
                |emitter| {
                    emitter.load(
                        addr,
                        structured_member_request(&request, index as u64 * ebytes),
                    )
                },
            );
            values[r] = ctx.emitter.with_semantic_site_refinement(
                structured_refinement(list, SemanticOperandRole::Write, Some(lane)),
                |emitter| emitter.insert_element(values[r].clone(), elem, lane, total),
            );
        }
        for (reg, value) in regs.iter().zip(values) {
            ctx.emitter.with_semantic_site_refinement(
                structured_refinement(list, SemanticOperandRole::Write, None),
                |emitter| emitter.write_reg(*reg, value),
            );
        }
    }
    structured_writeback(ctx, insn, mem);
}

/// Interpret NEON `ST1`–`ST4` in the address order of the Arm pseudocode.
/// The transaction model describes exceptional visibility independently of
/// this order, which a sequential executor uses to issue the accesses.
fn structured_store<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    abits: u16,
    list: u8,
    mem: u8,
    interleave: bool,
) {
    let regs = multireg_of(insn, list as usize);
    if regs.is_empty() {
        return;
    }
    let indexed_lane = insn.operand_lane(list as usize);
    let (eb, lanes) = indexed_lane
        .map(|(bits, _)| (bits, 1))
        .unwrap_or_else(|| insn.vector_shape().unwrap_or((8, 8)));
    let ebytes = u64::from((eb / 8).max(1));
    let base = structured_effective_address(ctx, insn, mem);
    let request = structured_memory_request(ctx, insn, mem as usize, eb);
    let values = regs
        .iter()
        .map(|reg| {
            ctx.emitter.with_semantic_site_refinement(
                structured_refinement(
                    list,
                    SemanticOperandRole::Read,
                    indexed_lane.map(|(_, lane)| lane),
                ),
                |emitter| emitter.reg(*reg),
            )
        })
        .collect::<SmallVec<[E::Value; 4]>>();
    let lanes = usize::from(lanes);
    let count = values.len() * lanes;
    for index in 0..count {
        let (r, lane) = structured_element(index, values.len(), lanes, interleave);
        let lane = indexed_lane.map_or(lane, |(_, lane)| lane);
        let addr = ctx.emitter.with_semantic_site_refinement(
            structured_refinement(mem, SemanticOperandRole::Address, Some(lane)),
            |emitter| {
                let off = emitter.imm(index as u64 * ebytes, abits);
                emitter.binop(BinOp::Add, base.clone(), off, abits)
            },
        );
        let elem = ctx.emitter.with_semantic_site_refinement(
            structured_refinement(list, SemanticOperandRole::Read, Some(lane)),
            |emitter| emitter.extract_element(values[r].clone(), lane, eb),
        );
        let mut member_request = structured_member_request(&request, index as u64 * ebytes);
        if ctx.arch.id == crate::Architecture::ARM64 {
            member_request.structured_store_member = Some(crate::StructuredStoreMember {
                index: index as u16,
                count: count as u16,
            });
        }
        ctx.emitter.with_semantic_site_refinement(
            structured_refinement(mem, SemanticOperandRole::MemoryData, Some(lane)),
            |emitter| emitter.store(addr, elem, member_request),
        );
    }
    structured_writeback(ctx, insn, mem);
}
