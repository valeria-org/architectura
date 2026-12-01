//! Target-codegen form contracts.
//!
//! A semantic program describes the architectural relation of an instruction;
//! a form describes one legal machine realization of that relation.  Forms are
//! deliberately data only: they are useful to a lifter for exact decoder
//! admission and to a lowering consumer for candidate legality, but they do not
//! attempt to make a [`crate::SemProgram`] reversible or replace a target's
//! allocator, frame builder, or byte encoder.

use core::fmt;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Version of the source-level form-contract vocabulary.
///
/// This is independent from decoder-library versions and from an individual
/// semantic program's revision.  A new value is required when a consumer could
/// reinterpret a previously valid form differently.
pub const FORM_CONTRACT_VERSION: u32 = 4;

/// The encoded location class admitted for an explicit operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormOperandKind {
    Register,
    Memory,
    /// A register or memory realization of one encoded operand (x86 `r/m`).
    RegisterOrMemory,
    Immediate,
    Relative,
    /// An address-only register or memory operand, such as x86 `LEA`.
    Address,
}

impl FormOperandKind {
    /// Whether a realization of this kind can name a register.
    pub const fn admits_register(self) -> bool {
        matches!(
            self,
            Self::Register | Self::RegisterOrMemory | Self::Address
        )
    }

    /// Whether a realization of this kind can name a memory location.
    pub const fn admits_memory(self) -> bool {
        matches!(self, Self::Memory | Self::RegisterOrMemory | Self::Address)
    }
}

/// Architectural register bank required when an operand realizes as a register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormRegisterClass {
    Any,
    GeneralPurpose,
    Vector,
    Mask,
    /// Legacy x86 MMX register bank.
    Multimedia,
    /// x87 register-stack bank (`ST(0)` through `ST(7)`).
    X87,
    FloatingPoint,
    Tile,
    System,
    Segment,
}

/// The semantic role of one explicit form operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormOperandAccess {
    Read,
    Write,
    ReadWrite,
    Address,
    Predicate,
}

impl FormOperandAccess {
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// How a raw operand value is converted before its declared semantic use.
///
/// This describes an observable value-width contract; it never instructs a
/// consumer to silently insert a conversion.  The linked semantic program must
/// still model the corresponding operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormValueExtension {
    #[default]
    Identity,
    ZeroExtend,
    SignExtend,
    Truncate,
}

/// The effect a register-slice write has on its architectural parent register.
///
/// For example, an x86 write to a 32-bit GPR has `parent_bits = 64` and
/// [`Self::ZeroExtend`].  This remains separate from [`FormValueExtension`]:
/// `MOVSX r64, r/m8` sign-extends its *source value*, while its 64-bit
/// destination has no larger parent to update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormRegisterWriteExtension {
    /// Bits outside the written slice retain their architectural prior value.
    Preserve,
    ZeroExtend,
    SignExtend,
}

/// Parent-register behavior for a register realization of a writable operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormRegisterWrite {
    pub parent_bits: u16,
    pub extension: FormRegisterWriteExtension,
}

/// One explicit operand in a form contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormOperand {
    pub kind: FormOperandKind,
    pub register_class: FormRegisterClass,
    pub access: FormOperandAccess,
    /// Encoded register/memory/immediate width.
    pub bits: u16,
    /// Width of the value after [`Self::value_extension`] is applied.
    pub value_bits: u16,
    pub value_extension: FormValueExtension,
    /// Parent behavior when this operand realizes as a register destination.
    pub register_write: Option<FormRegisterWrite>,
}

/// Whether an optional encoding decorator is forbidden, optional, or required.
///
/// `Required` is useful when one semantic program intentionally models only a
/// prefix/decorator-qualified realization of an otherwise shared decoder code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormDecoratorAvailability {
    #[default]
    Forbidden,
    Optional,
    Required,
}

/// One embedded floating-point rounding control admitted by an encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormRoundingMode {
    Nearest,
    Down,
    Up,
    Zero,
}

/// Prefix admission independent of a decoder library's mnemonic routing.
///
/// `rep` and `repne` are kept separate because their architectural semantics
/// can differ for string instructions. An omitted prefix contract forbids all
/// three prefixes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormPrefixes {
    pub lock: FormDecoratorAvailability,
    pub rep: FormDecoratorAvailability,
    pub repne: FormDecoratorAvailability,
}

/// EVEX-style predicate-mask decorator affecting one explicit operand.
///
/// The mask register itself is an encoded decorator rather than an ordinary
/// instruction operand. `availability` controls its `{k}` spelling while
/// `zeroing` independently controls `{z}`. The linked semantic program remains
/// responsible for merge versus zero behaviour. The predicated operand is
/// normally a writable destination; it may instead be a read-only VSIB memory
/// operand whose accessed elements the mask selects (the AVX512PF gather and
/// scatter prefetches), in which case `{z}` must be forbidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormMaskDecorator {
    pub operand: u16,
    pub bits: u16,
    pub availability: FormDecoratorAvailability,
    pub zeroing: FormDecoratorAvailability,
}

impl FormMaskDecorator {
    /// Whether this destination consumes its prior register value for the
    /// specified decorator realization.  EVEX merge masking reads the old
    /// destination; unmasked and `{z}` realizations do not.
    pub const fn merge_reads_destination(self, mask_present: bool, zeroing: bool) -> bool {
        mask_present
            && !zeroing
            && !matches!(self.availability, FormDecoratorAvailability::Forbidden)
    }
}

/// A named fixed-register constraint on one explicit register operand.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormFixedOperand {
    pub operand: u16,
    /// Architecture-local symbolic register name, e.g. `ST0`, `RAX`, or `CL`.
    pub register: String,
}

/// Borrowed form of [`FormFixedOperand`] for generated static catalogs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormFixedOperandRef<'a> {
    pub operand: u16,
    pub register: &'a str,
}

/// Category of an architectural input/output not listed among an instruction's
/// explicit encoded operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormImplicitOperandKind {
    Register,
    Flag,
    ArchitectureState,
    Memory,
}

/// One named implicit architectural input/output of a machine form.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormImplicitOperand {
    /// Architecture-local symbolic role, e.g. `VMCS`, `RAX`, or `K1`.
    pub name: String,
    pub kind: FormImplicitOperandKind,
    pub access: FormOperandAccess,
    pub register_class: FormRegisterClass,
    /// Absent when the architecture-state object has no one fixed width.
    pub bits: Option<u16>,
}

/// Borrowed form of [`FormImplicitOperand`] for generated static catalogs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormImplicitOperandRef<'a> {
    pub name: &'a str,
    pub kind: FormImplicitOperandKind,
    pub access: FormOperandAccess,
    pub register_class: FormRegisterClass,
    pub bits: Option<u16>,
}

/// Vector-scaled-index addressing attached to one memory-capable operand.
///
/// `index_bits` is the width of each vector index lane and `vector_bits` is the
/// index register's full width, keeping AVX2/AVX-512 gather/scatter legality
/// distinguishable from ordinary SIB addressing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormVsibAddress {
    pub operand: u16,
    pub index_bits: u16,
    pub vector_bits: u16,
}

/// The one-bit EVEX.b field has an instruction-family-specific interpretation.
/// It must never be inferred from the presence of a broadcast or rounding
/// capability: the same bit selects different features for different opcodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormEvexBMeaning {
    /// EVEX.b broadcasts one memory element for a memory-capable operand.
    Broadcast { operand: u16, element_bits: u16 },
    /// EVEX.b selects one of the declared embedded-rounding controls.
    EmbeddedRounding,
    /// EVEX.b selects suppress-all-exceptions without embedded rounding.
    SuppressAllExceptions,
    /// EVEX.b is keyed by how `operand` is realized: as memory it broadcasts
    /// one `element_bits` element; when it (and so every operand) is a
    /// register it selects `register` instead. This is the 512-bit `{er}` and
    /// `{sae}` FP forms, whose single decoder identity covers both
    /// `zmm, zmm, m512/m32bcst` and `zmm, zmm, zmm, {rn-sae}`.
    BroadcastOrRegister {
        operand: u16,
        element_bits: u16,
        register: FormEvexBRegisterMeaning,
    },
}

/// What EVEX.b selects on the register realization of a
/// [`FormEvexBMeaning::BroadcastOrRegister`] form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormEvexBRegisterMeaning {
    /// One of the form's declared embedded-rounding controls (implying SAE).
    EmbeddedRounding,
    /// Suppress-all-exceptions without embedded rounding.
    SuppressAllExceptions,
}

/// Exact use of the EVEX.b bit for an EVEX form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormEvexB {
    pub availability: FormDecoratorAvailability,
    pub meaning: FormEvexBMeaning,
}

/// One Knights Corner `MVEX.SSS` memory conversion. On a memory source it is
/// the load up-conversion or broadcast; on a memory destination it is the
/// store down-conversion. The discriminant order is the `SSS` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormMvexConversion {
    /// `SSS = 000`: the full vector, unconverted.
    None,
    /// `SSS = 001`: one element broadcast to every lane (`{1to16}`/`{1to8}`).
    Broadcast1,
    /// `SSS = 010`: four elements broadcast to every group of four (`{4to16}`/`{4to8}`).
    Broadcast4,
    /// `SSS = 011`: IEEE binary16 elements.
    Float16,
    /// `SSS = 100`: unsigned 8-bit elements.
    Uint8,
    /// `SSS = 101`: signed 8-bit elements.
    Sint8,
    /// `SSS = 110`: unsigned 16-bit elements.
    Uint16,
    /// `SSS = 111`: signed 16-bit elements.
    Sint16,
}

impl FormMvexConversion {
    /// Every conversion, in `MVEX.SSS` order.
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::Broadcast1,
        Self::Broadcast4,
        Self::Float16,
        Self::Uint8,
        Self::Sint8,
        Self::Uint16,
        Self::Sint16,
    ];

    /// The `MVEX.SSS` value that selects this conversion on a memory operand.
    pub const fn sss(self) -> u8 {
        self as u8
    }

    /// Whether this conversion replicates memory elements across lanes, which
    /// only a memory source can do.
    pub const fn is_broadcast(self) -> bool {
        matches!(self, Self::Broadcast1 | Self::Broadcast4)
    }
}

/// One Knights Corner `MVEX.SSS` register swizzle (with `MVEX.EH = 0`), in
/// `SSS` order. The letters name, per four-element group, the source element
/// each destination position receives from high to low; `Dcba` is identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormMvexSwizzle {
    Dcba,
    Cdab,
    Badc,
    Dacb,
    Aaaa,
    Bbbb,
    Cccc,
    Dddd,
}

impl FormMvexSwizzle {
    /// Every swizzle, in `MVEX.SSS` order.
    pub const ALL: [Self; 8] = [
        Self::Dcba,
        Self::Cdab,
        Self::Badc,
        Self::Dacb,
        Self::Aaaa,
        Self::Bbbb,
        Self::Cccc,
        Self::Dddd,
    ];

    /// The `MVEX.SSS` value that selects this swizzle on a register operand.
    pub const fn sss(self) -> u8 {
        self as u8
    }
}

/// One admitted memory conversion and the exact width of the memory access it
/// performs (for example 128 bits for a `{4to16}` broadcast of 32-bit
/// elements, or 8 bits for one `uint8` element of an element-level access).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormMvexMemoryConversion {
    pub conversion: FormMvexConversion,
    pub bits: u16,
}

/// What `MVEX.EH` means for a form's memory realization. On a register
/// realization `EH` selects swizzle versus rounding/SAE, which the form's
/// `sae`/`rounding` fields describe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormMvexEvictionHint {
    /// `EH = 1` on a memory operand is the non-temporal eviction hint; both
    /// values are admitted.
    Optional,
    /// The instruction ignores `EH`: both values decode to the same
    /// instruction and neither carries a hint (the `VPREFETCH*` family).
    Ignored,
    /// `EH` is an opcode bit fixed at this value, so the form has no hint
    /// (`VMOVNRAPS` is `EH = 0`, `VMOVNRNGOAPS` is `EH = 1`).
    Opcode(bool),
}

/// The `MVEX.SSS` transforms one explicit operand admits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormMvexOperand {
    pub operand: u16,
    /// Conversions admitted when the operand is memory; empty exactly when
    /// the operand cannot realize as memory.
    pub conversions: Vec<FormMvexMemoryConversion>,
    /// Swizzles admitted when the operand is a register; empty exactly when
    /// the operand cannot realize as a register.
    pub swizzles: Vec<FormMvexSwizzle>,
}

/// Borrowed static form of [`FormMvexOperand`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormMvexOperandRef<'a> {
    pub operand: u16,
    pub conversions: &'a [FormMvexMemoryConversion],
    pub swizzles: &'a [FormMvexSwizzle],
}

/// Knights Corner MVEX decorator contract of one form: the operand(s)
/// `MVEX.SSS` transforms and the meaning of `MVEX.EH` on memory. Generated
/// catalogs carry it in a separate `FORM_MVEX_CATALOG`, emitted only by units
/// that declare MVEX forms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormMvex {
    pub operands: Vec<FormMvexOperand>,
    pub eviction_hint: FormMvexEvictionHint,
}

/// Borrowed static form of [`FormMvex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormMvexRef<'a> {
    pub operands: &'a [FormMvexOperandRef<'a>],
    pub eviction_hint: FormMvexEvictionHint,
}

impl FormMvex {
    /// Check this MVEX contract against its base form and the form's operand
    /// alternatives (which give a memory realization its exact width).
    pub fn validate_against(
        &self,
        form: &FormDescriptor,
        extensions: &FormExtensions,
    ) -> Result<(), FormExtensionValidationError> {
        let operands: Vec<FormMvexOperandRef<'_>> = self
            .operands
            .iter()
            .map(|operand| FormMvexOperandRef {
                operand: operand.operand,
                conversions: &operand.conversions,
                swizzles: &operand.swizzles,
            })
            .collect();
        validate_mvex(
            &form.operands,
            &extensions.operand_alternatives,
            &operands,
            self.eviction_hint,
        )
    }
}

impl FormMvexRef<'_> {
    /// Check a generated MVEX contract against its base form and the form's
    /// operand alternatives (`FormLegalityExtensionsRef::operand_alternatives`).
    pub fn validate_against(
        &self,
        form: &FormDescriptorRef<'_>,
        alternatives: &[FormOperandEncodingAlternative],
    ) -> Result<(), FormExtensionValidationError> {
        validate_mvex(
            form.operands,
            alternatives,
            self.operands,
            self.eviction_hint,
        )
    }
}

/// Numerical interpretation of an immediate encoding's raw bit pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormImmediateDomain {
    /// Every raw bit pattern is admitted; consumers must not apply a numerical
    /// range test (for example, a full-width `mov r64, imm64`).
    #[default]
    BitPattern,
    Signed,
    Unsigned,
}

/// Selection metadata for an explicit immediate operand.
///
/// `priority` orders otherwise legal immediate encodings; lower values are
/// preferred. The raw range is derived from the operand's encoded width and
/// [`FormImmediateDomain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormImmediateEncoding {
    pub operand: u16,
    pub domain: FormImmediateDomain,
    pub priority: u16,
}

/// A fixed value carried by an encoded immediate operand.
///
/// This is kept separate from [`FormImmediateEncoding`] so existing generated
/// immediate catalogs remain source-compatible.  A consumer must match the
/// decoded raw immediate against `value` before admitting the form; the
/// ordinary domain/priority contract still comes from `FormImmediateEncoding`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormImmediateConstant {
    pub operand: u16,
    pub value: i64,
}

/// Borrowed static form of [`FormImmediateConstant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormImmediateConstantRef {
    pub operand: u16,
    pub value: i64,
}

/// Effect on vector lanes above the explicitly written destination width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormUpperLaneBehavior {
    /// Lanes above the encoded destination width retain their former value.
    #[default]
    Preserve,
    /// Lanes above the encoded destination width are architecturally zeroed.
    Zero,
    /// The architecture leaves the upper lanes undefined.
    Undefined,
}

/// A vector destination's full architectural parent and upper-lane behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormUpperLaneWrite {
    pub operand: u16,
    pub parent_bits: u16,
    pub behavior: FormUpperLaneBehavior,
}

/// One physical realization of a logical operand whose register and memory
/// encodings do not have the same raw width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormOperandEncodingAlternative {
    pub operand: u16,
    pub kind: FormOperandKind,
    pub register_class: FormRegisterClass,
    pub bits: u16,
}

/// Fault behavior of a memory access as relevant to transformation legality.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormMemoryFault {
    #[default]
    MayFault,
    Suppressible,
    CannotFault,
}

/// Alias/observability category of a memory access.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormMemoryAlias {
    #[default]
    MayAlias,
    NoAlias,
    Volatile,
}

/// Atomicity contract of one memory access.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormMemoryAtomicity {
    #[default]
    NonAtomic,
    Atomic,
    Locked,
}

/// Target of a memory-effect contract: an explicit operand or an implicit role.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormMemoryTarget {
    Operand(u16),
    Implicit(String),
}

/// Borrowed form of [`FormMemoryTarget`] for generated catalogs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FormMemoryTargetRef<'a> {
    Operand(u16),
    Implicit(&'a str),
}

/// A memory-side-effect legality contract, including implicit string accesses.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormMemoryEffect {
    pub target: FormMemoryTarget,
    pub access: FormOperandAccess,
    pub fault: FormMemoryFault,
    pub alias: FormMemoryAlias,
    pub atomicity: FormMemoryAtomicity,
}

/// Borrowed form of [`FormMemoryEffect`] for generated catalogs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormMemoryEffectRef<'a> {
    pub target: FormMemoryTargetRef<'a>,
    pub access: FormOperandAccess,
    pub fault: FormMemoryFault,
    pub alias: FormMemoryAlias,
    pub atomicity: FormMemoryAtomicity,
}

/// Addressing mode carried by an explicit address, memory, or relative operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum FormAddressKind {
    Memory,
    Relative,
    RipRelative,
    Absolute,
    Moffs,
    FarPointer,
}

/// Address-size and displacement contract for one encoded address operand.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormAddressEncoding {
    pub operand: u16,
    pub kind: FormAddressKind,
    pub address_sizes: Vec<u16>,
    pub override_availability: FormDecoratorAvailability,
    pub displacement_bits: Option<u16>,
}

/// Borrowed form of [`FormAddressEncoding`] for generated catalogs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormAddressEncodingRef<'a> {
    pub operand: u16,
    pub kind: FormAddressKind,
    pub address_sizes: &'a [u16],
    pub override_availability: FormDecoratorAvailability,
    pub displacement_bits: Option<u16>,
}

/// Additive contract details that do not change the base explicit-operand form.
///
///
/// Keeping these details separate lets existing generated base catalogs remain
/// valid while architecture crates opt into richer descriptor data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormExtensions {
    #[cfg_attr(feature = "serde", serde(default))]
    pub fixed_operands: Vec<FormFixedOperand>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub implicit_operands: Vec<FormImplicitOperand>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub mask: Option<FormMaskDecorator>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub sae: FormDecoratorAvailability,
    #[cfg_attr(feature = "serde", serde(default))]
    pub embedded_rounding: Vec<FormRoundingMode>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub prefixes: FormPrefixes,
    #[cfg_attr(feature = "serde", serde(default))]
    pub vsib: Vec<FormVsibAddress>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub evex_b: Option<FormEvexB>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub immediates: Vec<FormImmediateEncoding>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub immediate_constants: Vec<FormImmediateConstant>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub upper_lane_writes: Vec<FormUpperLaneWrite>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub operand_alternatives: Vec<FormOperandEncodingAlternative>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub memory_effects: Vec<FormMemoryEffect>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub addresses: Vec<FormAddressEncoding>,
}

/// Borrowed static form of [`FormExtensions`] for generated catalogs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormExtensionsRef<'a> {
    pub fixed_operands: &'a [FormFixedOperandRef<'a>],
    pub implicit_operands: &'a [FormImplicitOperandRef<'a>],
    pub mask: Option<FormMaskDecorator>,
    pub sae: FormDecoratorAvailability,
    pub embedded_rounding: &'a [FormRoundingMode],
    pub prefixes: FormPrefixes,
    pub vsib: &'a [FormVsibAddress],
}

/// Borrowed static lowering-legality details introduced after the original
/// decorator catalog. Kept separate so old generated extension catalogs remain
/// source-compatible while architecture crates opt into richer data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormLegalityExtensionsRef<'a> {
    pub evex_b: Option<FormEvexB>,
    pub immediates: &'a [FormImmediateEncoding],
    pub upper_lane_writes: &'a [FormUpperLaneWrite],
    pub operand_alternatives: &'a [FormOperandEncodingAlternative],
    pub memory_effects: &'a [FormMemoryEffectRef<'a>],
    pub addresses: &'a [FormAddressEncodingRef<'a>],
}

impl FormExtensions {
    /// Check this extended contract against its base explicit-operand form.
    pub fn validate_against(
        &self,
        form: &FormDescriptor,
    ) -> Result<(), FormExtensionValidationError> {
        validate_extensions(
            &form.operands,
            &self.fixed_operands,
            &self.implicit_operands,
            self.mask,
            self.sae,
            &self.embedded_rounding,
            self.prefixes,
            &self.vsib,
            self.evex_b,
            &self.immediates,
            &self.immediate_constants,
            &self.upper_lane_writes,
            &self.operand_alternatives,
            &self.memory_effects,
            &self.addresses,
        )
    }
}

impl FormExtensionsRef<'_> {
    /// Return the explicit access of `operand` for one concrete encoding
    /// realization.
    ///
    /// A merge-masked vector destination consumes its former register value,
    /// although its base form deliberately remains `write`: unmasked, `{z}`
    /// and memory-destination realizations do not have that dependency.  This
    /// query keeps that conditional read in the decorator contract instead of
    /// overstating every realization as `read_write`.
    pub fn operand_access_for(
        &self,
        form: &FormDescriptorRef<'_>,
        operand: usize,
        realizes_as_register: bool,
        mask_present: bool,
        zeroing: bool,
    ) -> Option<FormOperandAccess> {
        let base = form.operands.get(operand)?.access;
        let merge_reads_destination = self.mask.is_some_and(|mask| {
            mask.operand as usize == operand && mask.merge_reads_destination(mask_present, zeroing)
        });
        if realizes_as_register
            && matches!(base, FormOperandAccess::Write)
            && merge_reads_destination
        {
            Some(FormOperandAccess::ReadWrite)
        } else {
            Some(base)
        }
    }

    /// Check a generated static extension contract against its base form.
    pub fn validate_against(
        &self,
        form: &FormDescriptorRef<'_>,
    ) -> Result<(), FormExtensionValidationError> {
        let fixed_operands = self
            .fixed_operands
            .iter()
            .map(|fixed| FormFixedOperand {
                operand: fixed.operand,
                register: fixed.register.to_owned(),
            })
            .collect::<Vec<_>>();
        let implicit_operands = self
            .implicit_operands
            .iter()
            .map(|implicit| FormImplicitOperand {
                name: implicit.name.to_owned(),
                kind: implicit.kind,
                access: implicit.access,
                register_class: implicit.register_class,
                bits: implicit.bits,
            })
            .collect::<Vec<_>>();
        validate_extensions(
            form.operands,
            &fixed_operands,
            &implicit_operands,
            self.mask,
            self.sae,
            self.embedded_rounding,
            self.prefixes,
            self.vsib,
            None,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
        )
    }
}

/// One static form descriptor suitable for generated architecture crates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormDescriptorRef<'a> {
    /// Source-stable form name, unique within its Asem unit.
    pub name: &'a str,
    /// Symbol of the routed semantic program this form realizes.
    pub semantic: &'a str,
    /// Decoder/encoder-library symbolic form identity, never its discriminant.
    pub decoder: &'a str,
    /// Architecture-local encoding-family spelling (`legacy`, `vex`, `evex`, …).
    pub family: &'a str,
    /// Admitted execution-mode widths.
    pub modes: &'a [u16],
    /// Architecture feature spellings required by the form.
    pub features: &'a [&'a str],
    pub operands: &'a [FormOperand],
    /// Optional target-neutral lowering intent such as `copy` or `alu_add`.
    pub lowering: Option<&'a str>,
}

/// Owned, serializable form descriptor used by portable Asem packages.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FormDescriptor {
    pub name: String,
    pub semantic: String,
    pub decoder: String,
    pub family: String,
    pub modes: Vec<u16>,
    pub features: Vec<String>,
    pub operands: Vec<FormOperand>,
    pub lowering: Option<String>,
}

impl FormDescriptor {
    pub fn validate(&self) -> Result<(), FormValidationError> {
        validate_form(FormFields {
            name: &self.name,
            semantic: &self.semantic,
            decoder: &self.decoder,
            family: &self.family,
            modes: &self.modes,
            features: &self.features,
            operands: &self.operands,
            lowering: self.lowering.as_deref(),
        })
    }
}

impl FormDescriptorRef<'_> {
    pub fn validate(&self) -> Result<(), FormValidationError> {
        let features: Vec<String> = self
            .features
            .iter()
            .map(|feature| (*feature).to_owned())
            .collect();
        validate_form(FormFields {
            name: self.name,
            semantic: self.semantic,
            decoder: self.decoder,
            family: self.family,
            modes: self.modes,
            features: &features,
            operands: self.operands,
            lowering: self.lowering,
        })
    }
}

/// The fields `validate_form` checks, borrowed so the owned `FormDescriptor`
/// and the `'static` `FormDescriptorRef` can share one implementation. Named
/// fields rather than positional arguments because four of them are `&str`,
/// so a swapped pair would otherwise compile silently.
struct FormFields<'a> {
    name: &'a str,
    semantic: &'a str,
    decoder: &'a str,
    family: &'a str,
    modes: &'a [u16],
    features: &'a [String],
    operands: &'a [FormOperand],
    lowering: Option<&'a str>,
}

fn validate_form(form: FormFields<'_>) -> Result<(), FormValidationError> {
    let FormFields {
        name,
        semantic,
        decoder,
        family,
        modes,
        features,
        operands,
        lowering,
    } = form;
    for (field, value) in [
        ("name", name),
        ("semantic", semantic),
        ("decoder", decoder),
        ("family", family),
    ] {
        if value.is_empty() {
            return Err(FormValidationError::EmptyField(field));
        }
    }
    if lowering.is_some_and(str::is_empty) {
        return Err(FormValidationError::EmptyField("lowering"));
    }
    if modes.is_empty() {
        return Err(FormValidationError::EmptyModes);
    }
    for (index, &mode) in modes.iter().enumerate() {
        if mode == 0 {
            return Err(FormValidationError::ZeroMode { index });
        }
        if modes[..index].contains(&mode) {
            return Err(FormValidationError::DuplicateMode(mode));
        }
    }
    for (index, feature) in features.iter().enumerate() {
        if feature.is_empty() {
            return Err(FormValidationError::EmptyFeature { index });
        }
        if features[..index].contains(feature) {
            return Err(FormValidationError::DuplicateFeature(feature.clone()));
        }
    }
    for (index, operand) in operands.iter().enumerate() {
        validate_operand(index, operand)?;
    }
    Ok(())
}

fn validate_operand(index: usize, operand: &FormOperand) -> Result<(), FormValidationError> {
    if operand.bits == 0 {
        return Err(FormValidationError::ZeroOperandWidth {
            index,
            field: "bits",
        });
    }
    if operand.value_bits == 0 {
        return Err(FormValidationError::ZeroOperandWidth {
            index,
            field: "value_bits",
        });
    }
    let extension_ok = match operand.value_extension {
        FormValueExtension::Identity => operand.value_bits == operand.bits,
        FormValueExtension::ZeroExtend | FormValueExtension::SignExtend => {
            operand.value_bits > operand.bits
        }
        FormValueExtension::Truncate => operand.value_bits < operand.bits,
    };
    if !extension_ok {
        return Err(FormValidationError::InvalidValueExtension {
            index,
            extension: operand.value_extension,
            bits: operand.bits,
            value_bits: operand.value_bits,
        });
    }
    if !operand.kind.admits_register() && operand.register_class != FormRegisterClass::Any {
        return Err(FormValidationError::RegisterClassWithoutRegister { index });
    }
    if let Some(write) = operand.register_write {
        if !operand.kind.admits_register() {
            return Err(FormValidationError::RegisterWriteWithoutRegister { index });
        }
        if !operand.access.writes() {
            return Err(FormValidationError::RegisterWriteWithoutWriteAccess { index });
        }
        if write.parent_bits < operand.bits {
            return Err(FormValidationError::ParentNarrowerThanOperand {
                index,
                parent_bits: write.parent_bits,
                operand_bits: operand.bits,
            });
        }
        if matches!(
            write.extension,
            FormRegisterWriteExtension::ZeroExtend | FormRegisterWriteExtension::SignExtend
        ) && write.parent_bits <= operand.bits
        {
            return Err(FormValidationError::InvalidParentExtension {
                index,
                extension: write.extension,
                parent_bits: write.parent_bits,
                operand_bits: operand.bits,
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_extensions(
    operands: &[FormOperand],
    fixed_operands: &[FormFixedOperand],
    implicit_operands: &[FormImplicitOperand],
    mask: Option<FormMaskDecorator>,
    sae: FormDecoratorAvailability,
    embedded_rounding: &[FormRoundingMode],
    prefixes: FormPrefixes,
    vsib: &[FormVsibAddress],
    evex_b: Option<FormEvexB>,
    immediates: &[FormImmediateEncoding],
    immediate_constants: &[FormImmediateConstant],
    upper_lane_writes: &[FormUpperLaneWrite],
    operand_alternatives: &[FormOperandEncodingAlternative],
    memory_effects: &[FormMemoryEffect],
    addresses: &[FormAddressEncoding],
) -> Result<(), FormExtensionValidationError> {
    for (index, fixed) in fixed_operands.iter().enumerate() {
        let Some(operand) = operands.get(usize::from(fixed.operand)) else {
            return Err(FormExtensionValidationError::FixedOperandOutOfRange {
                index,
                operand: fixed.operand,
            });
        };
        if !operand.kind.admits_register() {
            return Err(FormExtensionValidationError::FixedOperandWithoutRegister {
                index,
                operand: fixed.operand,
            });
        }
        if fixed.register.is_empty() {
            return Err(FormExtensionValidationError::EmptyFixedRegister { index });
        }
        if fixed_operands[..index]
            .iter()
            .any(|previous| previous.operand == fixed.operand)
        {
            return Err(FormExtensionValidationError::DuplicateFixedOperand {
                operand: fixed.operand,
            });
        }
    }

    for (index, implicit) in implicit_operands.iter().enumerate() {
        if implicit.name.is_empty() {
            return Err(FormExtensionValidationError::EmptyImplicitName { index });
        }
        if implicit_operands[..index]
            .iter()
            .any(|previous| previous.name == implicit.name)
        {
            return Err(FormExtensionValidationError::DuplicateImplicitName(
                implicit.name.clone(),
            ));
        }
        if implicit.bits == Some(0) {
            return Err(FormExtensionValidationError::ZeroImplicitWidth { index });
        }
        if implicit.kind != FormImplicitOperandKind::Register
            && implicit.register_class != FormRegisterClass::Any
        {
            return Err(
                FormExtensionValidationError::ImplicitRegisterClassWithoutRegister { index },
            );
        }
    }

    if let Some(mask) = mask {
        let Some(operand) = operands.get(usize::from(mask.operand)) else {
            return Err(FormExtensionValidationError::MaskOperandOutOfRange {
                operand: mask.operand,
            });
        };
        // A mask on a read-only operand selects the elements a VSIB access
        // touches (`VGATHERPF*`/`VSCATTERPF*` `{k1}`); there is nothing to
        // merge into or zero, so `{z}` cannot apply.
        let selects_vsib_lanes = vsib.iter().any(|address| address.operand == mask.operand)
            && mask.zeroing == FormDecoratorAvailability::Forbidden;
        if !operand.access.writes() && !selects_vsib_lanes {
            return Err(FormExtensionValidationError::MaskTargetNotWritable {
                operand: mask.operand,
            });
        }
        if mask.bits == 0 {
            return Err(FormExtensionValidationError::ZeroMaskWidth);
        }
    }

    for (index, rounding) in embedded_rounding.iter().enumerate() {
        if embedded_rounding[..index].contains(rounding) {
            return Err(FormExtensionValidationError::DuplicateEmbeddedRounding(
                *rounding,
            ));
        }
    }

    if prefixes.rep == FormDecoratorAvailability::Required
        && prefixes.repne == FormDecoratorAvailability::Required
    {
        return Err(FormExtensionValidationError::ConflictingRequiredRepPrefixes);
    }

    for (index, address) in vsib.iter().enumerate() {
        let Some(operand) = operands.get(usize::from(address.operand)) else {
            return Err(FormExtensionValidationError::VsibOperandOutOfRange {
                index,
                operand: address.operand,
            });
        };
        if !operand.kind.admits_memory() {
            return Err(FormExtensionValidationError::VsibOperandWithoutMemory {
                index,
                operand: address.operand,
            });
        }
        if address.index_bits == 0 || address.vector_bits == 0 {
            return Err(FormExtensionValidationError::ZeroVsibWidth { index });
        }
        if vsib[..index]
            .iter()
            .any(|previous| previous.operand == address.operand)
        {
            return Err(FormExtensionValidationError::DuplicateVsibOperand {
                operand: address.operand,
            });
        }
    }

    if let Some(evex_b) = evex_b {
        let broadcast = match evex_b.meaning {
            FormEvexBMeaning::Broadcast {
                operand,
                element_bits,
            } => Some((operand, element_bits)),
            FormEvexBMeaning::BroadcastOrRegister {
                operand,
                element_bits,
                register,
            } => {
                if !operands
                    .get(usize::from(operand))
                    .is_some_and(|contract| contract.kind.admits_register())
                {
                    return Err(FormExtensionValidationError::InvalidEvexB(
                        "a register-realized EVEX.b needs a register-capable broadcast operand",
                    ));
                }
                match register {
                    FormEvexBRegisterMeaning::EmbeddedRounding if embedded_rounding.is_empty() => {
                        return Err(FormExtensionValidationError::InvalidEvexB(
                            "register rounding requires declared embedded-rounding modes",
                        ));
                    }
                    FormEvexBRegisterMeaning::SuppressAllExceptions
                        if sae == FormDecoratorAvailability::Forbidden =>
                    {
                        return Err(FormExtensionValidationError::InvalidEvexB(
                            "register SAE requires an admitted `sae` decorator",
                        ));
                    }
                    _ => {}
                }
                Some((operand, element_bits))
            }
            _ => None,
        };
        if let Some((operand, element_bits)) = broadcast {
            let Some(operand_contract) = operands.get(usize::from(operand)) else {
                return Err(FormExtensionValidationError::InvalidEvexB(
                    "broadcast targets a nonexistent operand",
                ));
            };
            if !operand_contract.kind.admits_memory() || element_bits == 0 {
                return Err(FormExtensionValidationError::InvalidEvexB(
                    "broadcast requires a memory-capable operand and nonzero element width",
                ));
            }
        }
    }

    for (index, immediate) in immediates.iter().enumerate() {
        let Some(operand) = operands.get(usize::from(immediate.operand)) else {
            return Err(FormExtensionValidationError::InvalidImmediate {
                index,
                reason: "targets a nonexistent operand",
            });
        };
        if operand.kind != FormOperandKind::Immediate {
            return Err(FormExtensionValidationError::InvalidImmediate {
                index,
                reason: "targets a non-immediate operand",
            });
        }
        if immediates[..index]
            .iter()
            .any(|previous| previous.operand == immediate.operand)
        {
            return Err(FormExtensionValidationError::InvalidImmediate {
                index,
                reason: "duplicates an immediate operand contract",
            });
        }
    }

    for (index, constant) in immediate_constants.iter().enumerate() {
        let Some(operand) = operands.get(usize::from(constant.operand)) else {
            return Err(FormExtensionValidationError::InvalidImmediateConstant {
                index,
                reason: "targets a nonexistent operand",
            });
        };
        if operand.kind != FormOperandKind::Immediate {
            return Err(FormExtensionValidationError::InvalidImmediateConstant {
                index,
                reason: "targets a non-immediate operand",
            });
        }
        let Some(encoding) = immediates
            .iter()
            .find(|encoding| encoding.operand == constant.operand)
        else {
            return Err(FormExtensionValidationError::InvalidImmediateConstant {
                index,
                reason: "has no matching immediate encoding contract",
            });
        };
        if operand.bits == 0 {
            return Err(FormExtensionValidationError::InvalidImmediateConstant {
                index,
                reason: "targets an immediate with zero encoded width",
            });
        }
        let bits = u32::from(operand.bits);
        let valid = match encoding.domain {
            FormImmediateDomain::BitPattern | FormImmediateDomain::Unsigned => {
                constant.value >= 0 && (bits >= 63 || (constant.value as u128) < (1u128 << bits))
            }
            FormImmediateDomain::Signed => {
                bits >= 64
                    || ((-(1i128 << (bits - 1))) <= i128::from(constant.value)
                        && i128::from(constant.value) < (1i128 << (bits - 1)))
            }
        };
        if !valid {
            return Err(FormExtensionValidationError::InvalidImmediateConstant {
                index,
                reason: "value does not fit the immediate domain and encoded width",
            });
        }
        if immediate_constants[..index]
            .iter()
            .any(|previous| previous.operand == constant.operand)
        {
            return Err(FormExtensionValidationError::InvalidImmediateConstant {
                index,
                reason: "duplicates an immediate constant contract",
            });
        }
    }

    for (index, write) in upper_lane_writes.iter().enumerate() {
        let Some(operand) = operands.get(usize::from(write.operand)) else {
            return Err(FormExtensionValidationError::InvalidUpperLaneWrite {
                index,
                reason: "targets a nonexistent operand",
            });
        };
        if operand.register_class != FormRegisterClass::Vector || !operand.access.writes() {
            return Err(FormExtensionValidationError::InvalidUpperLaneWrite {
                index,
                reason: "requires a writable vector operand",
            });
        }
        if write.parent_bits < operand.bits {
            return Err(FormExtensionValidationError::InvalidUpperLaneWrite {
                index,
                reason: "has a parent narrower than the destination",
            });
        }
        if upper_lane_writes[..index]
            .iter()
            .any(|previous| previous.operand == write.operand)
        {
            return Err(FormExtensionValidationError::InvalidUpperLaneWrite {
                index,
                reason: "duplicates a vector destination contract",
            });
        }
    }

    for (index, alternative) in operand_alternatives.iter().enumerate() {
        if operands.get(usize::from(alternative.operand)).is_none() || alternative.bits == 0 {
            return Err(FormExtensionValidationError::InvalidOperandAlternative {
                index,
                reason: "targets a nonexistent operand or has zero width",
            });
        }
        if !alternative.kind.admits_register()
            && alternative.register_class != FormRegisterClass::Any
        {
            return Err(FormExtensionValidationError::InvalidOperandAlternative {
                index,
                reason: "assigns a register class to a non-register realization",
            });
        }
        if operand_alternatives[..index].iter().any(|previous| {
            previous.operand == alternative.operand
                && previous.kind == alternative.kind
                && previous.register_class == alternative.register_class
                && previous.bits == alternative.bits
        }) {
            return Err(FormExtensionValidationError::InvalidOperandAlternative {
                index,
                reason: "duplicates an operand realization",
            });
        }
    }

    for (index, effect) in memory_effects.iter().enumerate() {
        let valid_target = match &effect.target {
            FormMemoryTarget::Operand(operand) => operands
                .get(usize::from(*operand))
                .is_some_and(|contract| contract.kind.admits_memory()),
            FormMemoryTarget::Implicit(name) => implicit_operands.iter().any(|implicit| {
                implicit.name == *name && implicit.kind == FormImplicitOperandKind::Memory
            }),
        };
        if !valid_target {
            return Err(FormExtensionValidationError::InvalidMemoryEffect {
                index,
                reason: "does not target a declared memory operand",
            });
        }
    }

    for (index, address) in addresses.iter().enumerate() {
        let Some(operand) = operands.get(usize::from(address.operand)) else {
            return Err(FormExtensionValidationError::InvalidAddress {
                index,
                reason: "targets a nonexistent operand",
            });
        };
        let kind_matches = match address.kind {
            FormAddressKind::Relative => operand.kind == FormOperandKind::Relative,
            _ => operand.kind.admits_memory() || operand.kind == FormOperandKind::Address,
        };
        if !kind_matches || address.address_sizes.is_empty() || address.displacement_bits == Some(0)
        {
            return Err(FormExtensionValidationError::InvalidAddress {
                index,
                reason: "has an incompatible target, no address sizes, or zero displacement width",
            });
        }
        if address.address_sizes.contains(&0)
            || address
                .address_sizes
                .iter()
                .enumerate()
                .any(|(size, bits)| address.address_sizes[..size].contains(bits))
        {
            return Err(FormExtensionValidationError::InvalidAddress {
                index,
                reason: "has a zero or duplicate address size",
            });
        }
        if addresses[..index]
            .iter()
            .any(|previous| previous.operand == address.operand)
        {
            return Err(FormExtensionValidationError::InvalidAddress {
                index,
                reason: "duplicates an address operand contract",
            });
        }
    }
    Ok(())
}

fn validate_mvex(
    operands: &[FormOperand],
    alternatives: &[FormOperandEncodingAlternative],
    mvex_operands: &[FormMvexOperandRef<'_>],
    eviction_hint: FormMvexEvictionHint,
) -> Result<(), FormExtensionValidationError> {
    let invalid = |operand: Option<u16>, reason: &'static str| {
        Err(FormExtensionValidationError::InvalidMvex { operand, reason })
    };
    if mvex_operands.is_empty() {
        return invalid(None, "names no MVEX.SSS operand");
    }
    let mut any_memory = false;
    for (index, entry) in mvex_operands.iter().enumerate() {
        let at = Some(entry.operand);
        let Some(operand) = operands.get(usize::from(entry.operand)) else {
            return invalid(at, "targets a nonexistent operand");
        };
        if mvex_operands[..index]
            .iter()
            .any(|previous| previous.operand == entry.operand)
        {
            return invalid(at, "duplicates an MVEX operand contract");
        }
        if operand.kind.admits_memory() == entry.conversions.is_empty() {
            return invalid(
                at,
                "lists memory conversions exactly when the operand can be memory",
            );
        }
        if operand.kind.admits_register() == entry.swizzles.is_empty() {
            return invalid(
                at,
                "lists register swizzles exactly when the operand can be a register",
            );
        }
        if !entry.swizzles.is_empty() && operand.access != FormOperandAccess::Read {
            return invalid(at, "register swizzles apply only to a read-only source");
        }
        // A register-or-memory operand whose memory realization is narrower
        // than its register realization declares that width as an
        // alternative.
        let memory_bits = alternatives
            .iter()
            .find(|alternative| {
                alternative.operand == entry.operand && alternative.kind.admits_memory()
            })
            .map_or(operand.bits, |alternative| alternative.bits);
        for (position, conversion) in entry.conversions.iter().enumerate() {
            if entry.conversions[..position]
                .iter()
                .any(|previous| previous.conversion == conversion.conversion)
            {
                return invalid(at, "repeats a memory conversion");
            }
            if conversion.bits == 0 || conversion.bits % 8 != 0 {
                return invalid(at, "memory conversion width is not a whole number of bytes");
            }
            if conversion.bits > memory_bits {
                return invalid(at, "memory conversion is wider than the memory operand");
            }
            if conversion.conversion.is_broadcast() && operand.access != FormOperandAccess::Read {
                return invalid(at, "only a read-only memory source can broadcast");
            }
        }
        for (position, swizzle) in entry.swizzles.iter().enumerate() {
            if entry.swizzles[..position].contains(swizzle) {
                return invalid(at, "repeats a register swizzle");
            }
        }
        any_memory |= !entry.conversions.is_empty();
    }
    if matches!(
        eviction_hint,
        FormMvexEvictionHint::Optional | FormMvexEvictionHint::Ignored
    ) && !any_memory
    {
        return invalid(None, "an eviction hint needs a memory operand");
    }
    Ok(())
}

/// Structural failure in a form contract.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormValidationError {
    EmptyField(&'static str),
    EmptyModes,
    ZeroMode {
        index: usize,
    },
    DuplicateMode(u16),
    EmptyFeature {
        index: usize,
    },
    DuplicateFeature(String),
    ZeroOperandWidth {
        index: usize,
        field: &'static str,
    },
    InvalidValueExtension {
        index: usize,
        extension: FormValueExtension,
        bits: u16,
        value_bits: u16,
    },
    RegisterClassWithoutRegister {
        index: usize,
    },
    RegisterWriteWithoutRegister {
        index: usize,
    },
    RegisterWriteWithoutWriteAccess {
        index: usize,
    },
    ParentNarrowerThanOperand {
        index: usize,
        parent_bits: u16,
        operand_bits: u16,
    },
    InvalidParentExtension {
        index: usize,
        extension: FormRegisterWriteExtension,
        parent_bits: u16,
        operand_bits: u16,
    },
}

impl fmt::Display for FormValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField(field) => write!(formatter, "form field `{field}` must not be empty"),
            Self::EmptyModes => formatter.write_str("a form must admit at least one execution mode"),
            Self::ZeroMode { index } => write!(formatter, "form mode {index} has zero width"),
            Self::DuplicateMode(mode) => write!(formatter, "form repeats execution mode {mode}"),
            Self::EmptyFeature { index } => write!(formatter, "form feature {index} is empty"),
            Self::DuplicateFeature(feature) => write!(formatter, "form repeats feature `{feature}`"),
            Self::ZeroOperandWidth { index, field } => write!(formatter, "form operand {index} has zero `{field}`"),
            Self::InvalidValueExtension { index, extension, bits, value_bits } => write!(formatter, "form operand {index} has invalid {extension:?} value width {bits} -> {value_bits}"),
            Self::RegisterClassWithoutRegister { index } => write!(formatter, "form operand {index} names a register class but cannot realize as a register"),
            Self::RegisterWriteWithoutRegister { index } => write!(formatter, "form operand {index} has register-parent behavior but cannot realize as a register"),
            Self::RegisterWriteWithoutWriteAccess { index } => write!(formatter, "form operand {index} has register-parent behavior but is not writable"),
            Self::ParentNarrowerThanOperand { index, parent_bits, operand_bits } => write!(formatter, "form operand {index} writes {operand_bits} bits into a narrower {parent_bits}-bit parent"),
            Self::InvalidParentExtension { index, extension, parent_bits, operand_bits } => write!(formatter, "form operand {index} has invalid {extension:?} parent extension {operand_bits} -> {parent_bits}"),
        }
    }
}

impl std::error::Error for FormValidationError {}

/// Structural failure in additive decorator/prefix/addressing form metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormExtensionValidationError {
    FixedOperandOutOfRange {
        index: usize,
        operand: u16,
    },
    FixedOperandWithoutRegister {
        index: usize,
        operand: u16,
    },
    EmptyFixedRegister {
        index: usize,
    },
    DuplicateFixedOperand {
        operand: u16,
    },
    EmptyImplicitName {
        index: usize,
    },
    DuplicateImplicitName(String),
    ZeroImplicitWidth {
        index: usize,
    },
    ImplicitRegisterClassWithoutRegister {
        index: usize,
    },
    MaskOperandOutOfRange {
        operand: u16,
    },
    MaskTargetNotWritable {
        operand: u16,
    },
    ZeroMaskWidth,
    DuplicateEmbeddedRounding(FormRoundingMode),
    ConflictingRequiredRepPrefixes,
    VsibOperandOutOfRange {
        index: usize,
        operand: u16,
    },
    VsibOperandWithoutMemory {
        index: usize,
        operand: u16,
    },
    ZeroVsibWidth {
        index: usize,
    },
    DuplicateVsibOperand {
        operand: u16,
    },
    InvalidEvexB(&'static str),
    InvalidImmediate {
        index: usize,
        reason: &'static str,
    },
    InvalidImmediateConstant {
        index: usize,
        reason: &'static str,
    },
    InvalidUpperLaneWrite {
        index: usize,
        reason: &'static str,
    },
    InvalidOperandAlternative {
        index: usize,
        reason: &'static str,
    },
    InvalidMemoryEffect {
        index: usize,
        reason: &'static str,
    },
    InvalidAddress {
        index: usize,
        reason: &'static str,
    },
    /// A Knights Corner MVEX contract is malformed; `operand` names the
    /// offending operand entry when the failure is local to one.
    InvalidMvex {
        operand: Option<u16>,
        reason: &'static str,
    },
}

impl fmt::Display for FormExtensionValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FixedOperandOutOfRange { index, operand } => write!(
                formatter,
                "fixed-register constraint {index} targets nonexistent operand {operand}"
            ),
            Self::FixedOperandWithoutRegister { index, operand } => write!(
                formatter,
                "fixed-register constraint {index} targets non-register operand {operand}"
            ),
            Self::EmptyFixedRegister { index } => {
                write!(
                    formatter,
                    "fixed-register constraint {index} has an empty register name"
                )
            }
            Self::DuplicateFixedOperand { operand } => {
                write!(
                    formatter,
                    "multiple fixed-register constraints target operand {operand}"
                )
            }
            Self::EmptyImplicitName { index } => {
                write!(formatter, "implicit operand {index} has an empty name")
            }
            Self::DuplicateImplicitName(name) => {
                write!(formatter, "form repeats implicit operand `{name}`")
            }
            Self::ZeroImplicitWidth { index } => {
                write!(formatter, "implicit operand {index} has zero width")
            }
            Self::ImplicitRegisterClassWithoutRegister { index } => write!(
                formatter,
                "implicit operand {index} names a register class but is not a register"
            ),
            Self::MaskOperandOutOfRange { operand } => {
                write!(
                    formatter,
                    "mask decorator targets nonexistent operand {operand}"
                )
            }
            Self::MaskTargetNotWritable { operand } => {
                write!(
                    formatter,
                    "mask decorator targets non-writable operand {operand}"
                )
            }
            Self::ZeroMaskWidth => formatter.write_str("mask decorator has zero width"),
            Self::DuplicateEmbeddedRounding(rounding) => {
                write!(
                    formatter,
                    "form repeats embedded rounding mode {rounding:?}"
                )
            }
            Self::ConflictingRequiredRepPrefixes => {
                formatter.write_str("a form cannot require both REP and REPNE")
            }
            Self::VsibOperandOutOfRange { index, operand } => write!(
                formatter,
                "VSIB address {index} targets nonexistent operand {operand}"
            ),
            Self::VsibOperandWithoutMemory { index, operand } => write!(
                formatter,
                "VSIB address {index} targets non-memory operand {operand}"
            ),
            Self::ZeroVsibWidth { index } => {
                write!(
                    formatter,
                    "VSIB address {index} has zero index/vector width"
                )
            }
            Self::DuplicateVsibOperand { operand } => {
                write!(
                    formatter,
                    "multiple VSIB addresses target operand {operand}"
                )
            }
            Self::InvalidEvexB(reason) => write!(formatter, "invalid EVEX.b contract: {reason}"),
            Self::InvalidImmediate { index, reason } => {
                write!(formatter, "invalid immediate contract {index}: {reason}")
            }
            Self::InvalidImmediateConstant { index, reason } => {
                write!(
                    formatter,
                    "invalid immediate constant contract {index}: {reason}"
                )
            }
            Self::InvalidUpperLaneWrite { index, reason } => {
                write!(formatter, "invalid upper-lane contract {index}: {reason}")
            }
            Self::InvalidOperandAlternative { index, reason } => {
                write!(formatter, "invalid operand alternative {index}: {reason}")
            }
            Self::InvalidMemoryEffect { index, reason } => {
                write!(
                    formatter,
                    "invalid memory-effect contract {index}: {reason}"
                )
            }
            Self::InvalidAddress { index, reason } => {
                write!(formatter, "invalid address contract {index}: {reason}")
            }
            Self::InvalidMvex {
                operand: Some(operand),
                reason,
            } => write!(
                formatter,
                "invalid MVEX contract for operand {operand}: {reason}"
            ),
            Self::InvalidMvex {
                operand: None,
                reason,
            } => write!(formatter, "invalid MVEX contract: {reason}"),
        }
    }
}

impl std::error::Error for FormExtensionValidationError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpr32_write() -> FormOperand {
        FormOperand {
            kind: FormOperandKind::Register,
            register_class: FormRegisterClass::GeneralPurpose,
            access: FormOperandAccess::Write,
            bits: 32,
            value_bits: 32,
            value_extension: FormValueExtension::Identity,
            register_write: Some(FormRegisterWrite {
                parent_bits: 64,
                extension: FormRegisterWriteExtension::ZeroExtend,
            }),
        }
    }

    #[test]
    fn x86_subregister_zero_extension_is_a_valid_explicit_contract() {
        let form = FormDescriptor {
            name: "mov_r32_r32".to_owned(),
            semantic: "MOV".to_owned(),
            decoder: "Mov_rm32_r32".to_owned(),
            family: "legacy".to_owned(),
            modes: vec![64],
            features: vec![],
            operands: vec![gpr32_write()],
            lowering: Some("copy".to_owned()),
        };
        form.validate().expect("valid form");
    }

    #[test]
    fn sign_and_zero_extensions_must_widen_the_raw_value() {
        let mut operand = gpr32_write();
        operand.access = FormOperandAccess::Read;
        operand.register_write = None;
        operand.bits = 8;
        operand.value_bits = 64;
        operand.value_extension = FormValueExtension::SignExtend;
        assert!(validate_operand(1, &operand).is_ok());

        operand.value_bits = 8;
        assert!(matches!(
            validate_operand(1, &operand),
            Err(FormValidationError::InvalidValueExtension { .. })
        ));
    }

    #[test]
    fn merge_masking_only_reads_a_register_destination() {
        let operands = [FormOperand {
            kind: FormOperandKind::RegisterOrMemory,
            register_class: FormRegisterClass::Vector,
            access: FormOperandAccess::Write,
            bits: 128,
            value_bits: 128,
            value_extension: FormValueExtension::Identity,
            register_write: None,
        }];
        let form = FormDescriptorRef {
            name: "masked_destination",
            semantic: "MASKED_DESTINATION",
            decoder: "Masked_destination",
            family: "evex",
            modes: &[64],
            features: &["avx512f"],
            operands: &operands,
            lowering: None,
        };
        let extensions = FormExtensionsRef {
            fixed_operands: &[],
            implicit_operands: &[],
            mask: Some(FormMaskDecorator {
                operand: 0,
                bits: 64,
                availability: FormDecoratorAvailability::Optional,
                zeroing: FormDecoratorAvailability::Optional,
            }),
            sae: FormDecoratorAvailability::Forbidden,
            embedded_rounding: &[],
            prefixes: FormPrefixes {
                lock: FormDecoratorAvailability::Forbidden,
                rep: FormDecoratorAvailability::Forbidden,
                repne: FormDecoratorAvailability::Forbidden,
            },
            vsib: &[],
        };

        assert_eq!(
            extensions.operand_access_for(&form, 0, true, false, false),
            Some(FormOperandAccess::Write)
        );
        assert_eq!(
            extensions.operand_access_for(&form, 0, true, true, true),
            Some(FormOperandAccess::Write)
        );
        assert_eq!(
            extensions.operand_access_for(&form, 0, true, true, false),
            Some(FormOperandAccess::ReadWrite)
        );
        assert_eq!(
            extensions.operand_access_for(&form, 0, false, true, false),
            Some(FormOperandAccess::Write)
        );
    }

    #[test]
    fn mvex_contract_matches_operand_realizations() {
        let vector = |kind, access| FormOperand {
            kind,
            register_class: FormRegisterClass::Vector,
            access,
            bits: 512,
            value_bits: 512,
            value_extension: FormValueExtension::Identity,
            register_write: None,
        };
        let operands = [
            vector(FormOperandKind::Register, FormOperandAccess::Write),
            vector(FormOperandKind::RegisterOrMemory, FormOperandAccess::Read),
        ];
        let form = FormDescriptorRef {
            name: "vcvtps2pd",
            semantic: "VCVTPS2PD",
            decoder: "MVEX_Vcvtps2pd_zmm_k1_zmmmt",
            family: "mvex",
            modes: &[64],
            features: &["knc"],
            operands: &operands,
            lowering: None,
        };
        let alternatives = [FormOperandEncodingAlternative {
            operand: 1,
            kind: FormOperandKind::Memory,
            register_class: FormRegisterClass::Any,
            bits: 256,
        }];
        let conversions = [
            FormMvexMemoryConversion {
                conversion: FormMvexConversion::None,
                bits: 256,
            },
            FormMvexMemoryConversion {
                conversion: FormMvexConversion::Broadcast1,
                bits: 32,
            },
        ];
        let swizzles = [FormMvexSwizzle::Dcba];
        let entry = [FormMvexOperandRef {
            operand: 1,
            conversions: &conversions,
            swizzles: &swizzles,
        }];
        let mvex = FormMvexRef {
            operands: &entry,
            eviction_hint: FormMvexEvictionHint::Optional,
        };
        mvex.validate_against(&form, &alternatives)
            .expect("valid MVEX contract");
        // Without the 256-bit memory alternative the 512-bit operand width
        // bounds the access; with it, a 512-bit identity access is too wide.
        mvex.validate_against(&form, &[])
            .expect("valid against the operand width");
        let too_wide = [FormMvexMemoryConversion {
            conversion: FormMvexConversion::None,
            bits: 512,
        }];
        let entry = [FormMvexOperandRef {
            operand: 1,
            conversions: &too_wide,
            swizzles: &swizzles,
        }];
        assert!(matches!(
            FormMvexRef {
                operands: &entry,
                eviction_hint: FormMvexEvictionHint::Optional,
            }
            .validate_against(&form, &alternatives),
            Err(FormExtensionValidationError::InvalidMvex {
                operand: Some(1),
                ..
            })
        ));
        // A register-or-memory operand must admit at least the identity swizzle.
        let entry = [FormMvexOperandRef {
            operand: 1,
            conversions: &conversions,
            swizzles: &[],
        }];
        assert!(FormMvexRef {
            operands: &entry,
            eviction_hint: FormMvexEvictionHint::Optional,
        }
        .validate_against(&form, &alternatives)
        .is_err());
        // A store cannot broadcast.
        let store = [
            vector(FormOperandKind::Memory, FormOperandAccess::Write),
            vector(FormOperandKind::Register, FormOperandAccess::Read),
        ];
        let store_form = FormDescriptorRef {
            operands: &store,
            ..form
        };
        let entry = [FormMvexOperandRef {
            operand: 0,
            conversions: &conversions[1..],
            swizzles: &[],
        }];
        assert!(FormMvexRef {
            operands: &entry,
            eviction_hint: FormMvexEvictionHint::Opcode(false),
        }
        .validate_against(&store_form, &[])
        .is_err());
    }
}
