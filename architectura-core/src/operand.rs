//! The unified operand view. Each decoder adapter constructs these on the fly.
//! Ordinary through-128-bit immediates and small `MultiReg` lists remain inline;
//! only larger payloads spill to bounded storage. Pattern providers work
//! exclusively through this view; native L3 providers that need decoder-specific
//! detail downcast to the concrete instruction via `Any`.

use crate::cond::Cond;
use crate::manifest::Architecture;
use crate::register::RegisterDesc;
use core::fmt;
use smallvec::SmallVec;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// The operand-stack transformation declared for an instruction. It describes
/// the successful path; the instruction's semantic program still owns faults
/// and their ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperandStackEffect {
    /// Consume `pops` words, top first, then produce `pushes` new words.
    Apply { pops: u8, pushes: u8 },
    /// Push a copy of the word at the instruction's encoded depth.
    Peek,
    /// Exchange the top word with the word at the instruction's encoded depth.
    Swap,
}

impl OperandStackEffect {
    /// Number of stack words removed (not the depth required for a peek or swap).
    #[must_use]
    pub const fn pops(self) -> u8 {
        match self {
            Self::Apply { pops, .. } => pops,
            Self::Peek | Self::Swap => 0,
        }
    }

    /// Number of stack words added after removing [`Self::pops`] words.
    #[must_use]
    pub const fn pushes(self) -> u8 {
        match self {
            Self::Apply { pushes, .. } => pushes,
            Self::Peek => 1,
            Self::Swap => 0,
        }
    }
}

/// A decoded operand, normalized across decoders.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum OperandView {
    Register(RegisterDesc),
    Immediate(DecodedImmediate),
    /// An architecture-owned system/state register selector. This is identity
    /// metadata, not an ordinary readable or writable register operand: a
    /// semantic program must explicitly materialize its encoded selector for a
    /// structured architecture-state operation.
    SystemRegister(SystemRegisterSelector),
    Memory(MemoryView),
    /// A condition-code operand (ARM64 `CSEL` cond field, x86 `SETcc`).
    Condition(Cond),
    /// A register list (ARM64 `LDP`/`STP`, `LDM`/`STM`).
    MultiReg(SmallVec<[RegisterDesc; 4]>),
}

pub(crate) fn register_in_range(
    operand: OperandView,
    first: crate::RegisterId,
    count: u32,
) -> bool {
    matches!(operand, OperandView::Register(register)
        if register.id.arch == first.arch && register.id.role == first.role
            && register.id.offset == first.offset
            && register.id.cid.checked_sub(first.cid).is_some_and(|index| index < count))
}

pub(crate) fn writeback_overlaps_register(register: OperandView, memory: OperandView) -> bool {
    match (register, memory) {
        (OperandView::Register(register), OperandView::Memory(memory)) => {
            memory.writeback != Writeback::None
                && memory.base.is_some_and(|base| base.id == register.id)
        }
        _ => false,
    }
}

pub(crate) fn operands_same_register(left: OperandView, right: OperandView) -> bool {
    matches!((left, right), (OperandView::Register(left), OperandView::Register(right))
        if left.id == right.id)
}

/// Lossless identity of a system register selected by an instruction encoding.
///
/// The selector is deliberately architecture-qualified: numerically identical
/// encodings in two ISAs do not name the same state. Names are presentation
/// metadata owned by decoder/architecture packages and are not part of
/// semantic identity. The encoded value is canonical at `encoding_bits` and is
/// bounded to the VM's 64-bit selector domain.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct SystemRegisterSelector {
    architecture: Architecture,
    encoding: u64,
    encoding_bits: u16,
}

impl SystemRegisterSelector {
    pub const MIN_BITS: u16 = 1;
    pub const MAX_BITS: u16 = 64;

    pub fn try_new(
        architecture: Architecture,
        encoding: u64,
        encoding_bits: u16,
    ) -> Result<Self, SystemRegisterSelectorError> {
        if !(Self::MIN_BITS..=Self::MAX_BITS).contains(&encoding_bits) {
            return Err(SystemRegisterSelectorError::WidthOutOfRange {
                bits: encoding_bits,
            });
        }
        if encoding_bits < 64 && encoding & !low_mask(encoding_bits) != 0 {
            return Err(SystemRegisterSelectorError::EncodingOutsideWidth {
                bits: encoding_bits,
            });
        }
        Ok(Self {
            architecture,
            encoding,
            encoding_bits,
        })
    }

    pub const fn architecture(self) -> Architecture {
        self.architecture
    }

    pub const fn encoding(self) -> u64 {
        self.encoding
    }

    pub const fn encoding_bits(self) -> u16 {
        self.encoding_bits
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum SystemRegisterSelectorError {
    WidthOutOfRange { bits: u16 },
    EncodingOutsideWidth { bits: u16 },
}

impl fmt::Display for SystemRegisterSelectorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WidthOutOfRange { bits } => write!(
                formatter,
                "system-register selector width {bits} is outside {}..={}",
                SystemRegisterSelector::MIN_BITS,
                SystemRegisterSelector::MAX_BITS
            ),
            Self::EncodingOutsideWidth { bits } => write!(
                formatter,
                "system-register selector has set bits outside its {bits}-bit encoding"
            ),
        }
    }
}

impl std::error::Error for SystemRegisterSelectorError {}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for SystemRegisterSelector {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            architecture: Architecture,
            encoding: u64,
            encoding_bits: u16,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::try_new(wire.architecture, wire.encoding, wire.encoding_bits)
            .map_err(serde::de::Error::custom)
    }
}

/// A canonical decoded immediate bitvector.
///
/// The value is unsigned at the representation layer: signed immediates use
/// their exact two's-complement bit pattern at the declared width. Consumers
/// which need a signed integer must request that interpretation explicitly via
/// [`Self::try_signed_i64`]. Stored limbs are little-endian and always have the
/// unique length `ceil(bits / 64)`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct DecodedImmediate {
    bits: u16,
    limbs: SmallVec<[u64; 2]>,
}

impl DecodedImmediate {
    pub const MIN_BITS: u16 = 1;
    pub const MAX_BITS: u16 = 512;

    /// Construct a canonical immediate from little-endian limbs.
    ///
    /// Omitted high zero limbs are supplied. Extra zero limbs are accepted and
    /// removed, while any set bit outside `bits` is rejected rather than
    /// truncated.
    pub fn try_from_limbs(bits: u16, limbs: &[u64]) -> Result<Self, DecodedImmediateError> {
        if !(Self::MIN_BITS..=Self::MAX_BITS).contains(&bits) {
            return Err(DecodedImmediateError::WidthOutOfRange { bits });
        }
        let count = usize::from(bits).div_ceil(64);
        if limbs
            .get(count..)
            .is_some_and(|rest| rest.iter().any(|&limb| limb != 0))
        {
            return Err(DecodedImmediateError::ValueOutsideWidth { bits });
        }
        if !bits.is_multiple_of(64)
            && limbs.get(count - 1).copied().unwrap_or(0) & !low_mask(bits % 64) != 0
        {
            return Err(DecodedImmediateError::ValueOutsideWidth { bits });
        }

        let mut canonical = SmallVec::new();
        canonical.resize(count, 0);
        let copied = count.min(limbs.len());
        canonical[..copied].copy_from_slice(&limbs[..copied]);
        Ok(Self {
            bits,
            limbs: canonical,
        })
    }

    pub fn try_from_u64(value: u64, bits: u16) -> Result<Self, DecodedImmediateError> {
        Self::try_from_limbs(bits, &[value])
    }

    pub fn try_from_u128(value: u128, bits: u16) -> Result<Self, DecodedImmediateError> {
        Self::try_from_limbs(bits, &[value as u64, (value >> 64) as u64])
    }

    pub const fn bits(&self) -> u16 {
        self.bits
    }

    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    pub fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&limb| limb == 0)
    }

    /// Read one bit without silently treating an out-of-range index as zero.
    pub fn bit(&self, index: u16) -> Option<bool> {
        (index < self.bits).then(|| {
            let limb = usize::from(index / 64);
            let offset = u32::from(index % 64);
            (self.limbs[limb] >> offset) & 1 != 0
        })
    }

    /// Return the exact unsigned value when its declared width fits `u64`.
    pub fn try_u64(&self) -> Result<u64, ImmediateNarrowingError> {
        if self.bits > 64 {
            return Err(ImmediateNarrowingError::DeclaredWidthExceeds {
                bits: self.bits,
                target_bits: 64,
            });
        }
        Ok(self.limbs[0])
    }

    /// Return the exact unsigned value when its declared width fits `u128`.
    pub fn try_u128(&self) -> Result<u128, ImmediateNarrowingError> {
        if self.bits > 128 {
            return Err(ImmediateNarrowingError::DeclaredWidthExceeds {
                bits: self.bits,
                target_bits: 128,
            });
        }
        Ok(u128::from(self.limbs[0]) | (u128::from(self.limbs.get(1).copied().unwrap_or(0)) << 64))
    }

    /// Interpret the exact bitvector as a two's-complement `i64`.
    pub fn try_signed_i64(&self) -> Result<i64, ImmediateNarrowingError> {
        let value = self.try_u64()?;
        if self.bits == 64 {
            return Ok(value as i64);
        }
        let shift = u32::from(64 - self.bits);
        Ok(((value << shift) as i64) >> shift)
    }

    /// Interpret the exact bitvector as a non-negative `i64`.
    pub fn try_unsigned_i64(&self) -> Result<i64, ImmediateNarrowingError> {
        let value = self.try_u64()?;
        i64::try_from(value)
            .map_err(|_| ImmediateNarrowingError::UnsignedValueExceedsI64 { bits: self.bits })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum DecodedImmediateError {
    WidthOutOfRange { bits: u16 },
    ValueOutsideWidth { bits: u16 },
}

impl fmt::Display for DecodedImmediateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WidthOutOfRange { bits } => write!(
                formatter,
                "decoded immediate width {bits} is outside {}..={}",
                DecodedImmediate::MIN_BITS,
                DecodedImmediate::MAX_BITS
            ),
            Self::ValueOutsideWidth { bits } => {
                write!(
                    formatter,
                    "decoded immediate has set bits outside its {bits}-bit width"
                )
            }
        }
    }
}

impl std::error::Error for DecodedImmediateError {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ImmediateNarrowingError {
    DeclaredWidthExceeds { bits: u16, target_bits: u16 },
    UnsignedValueExceedsI64 { bits: u16 },
}

impl fmt::Display for ImmediateNarrowingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeclaredWidthExceeds { bits, target_bits } => write!(
                formatter,
                "{bits}-bit decoded immediate cannot be narrowed to {target_bits} bits"
            ),
            Self::UnsignedValueExceedsI64 { bits } => write!(
                formatter,
                "unsigned {bits}-bit decoded immediate does not fit i64"
            ),
        }
    }
}

impl std::error::Error for ImmediateNarrowingError {}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for DecodedImmediate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            bits: u16,
            limbs: BoundedLimbs,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::try_from_limbs(wire.bits, wire.limbs.as_slice()).map_err(serde::de::Error::custom)
    }
}

/// Serde-only fixed storage which rejects a ninth limb while consuming the
/// sequence. In particular, a hostile sequence length hint can never cause an
/// allocation proportional to untrusted input before the 512-bit bound is
/// checked.
#[cfg(feature = "serde")]
struct BoundedLimbs {
    values: [u64; 8],
    len: u8,
}

#[cfg(feature = "serde")]
impl BoundedLimbs {
    fn as_slice(&self) -> &[u64] {
        &self.values[..usize::from(self.len)]
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for BoundedLimbs {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BoundedLimbsVisitor;

        impl<'de> serde::de::Visitor<'de> for BoundedLimbsVisitor {
            type Value = BoundedLimbs;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a sequence of at most eight 64-bit limbs")
            }

            fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut values = [0; 8];
                let mut len = 0;
                while len < values.len() {
                    let Some(value) = sequence.next_element()? else {
                        return Ok(BoundedLimbs {
                            values,
                            len: len as u8,
                        });
                    };
                    values[len] = value;
                    len += 1;
                }
                if sequence.next_element::<u64>()?.is_some() {
                    return Err(serde::de::Error::invalid_length(
                        values.len() + 1,
                        &"at most eight 64-bit limbs",
                    ));
                }
                Ok(BoundedLimbs {
                    values,
                    len: len as u8,
                })
            }
        }

        deserializer.deserialize_seq(BoundedLimbsVisitor)
    }
}

const fn low_mask(bits: u16) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

/// A memory operand as a superset of x86 and ARM64 addressing.
/// `seg:[base + index*scale + disp]` with optional pre/post writeback.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemoryView {
    pub base: Option<RegisterDesc>,
    /// `(index register, scale)`.
    pub index: Option<(RegisterDesc, u8)>,
    /// Sign-extend a narrow index register to the architectural address width
    /// before scaling. When false, narrow indices are zero-extended.
    pub index_signed: bool,
    /// Ordinary address displacement, or the base-update amount for
    /// [`Writeback::Pre`] / [`Writeback::Post`]. Ignored by
    /// [`Writeback::PostRegister`].
    pub displacement: i64,
    pub size_bits: u16,
    pub segment: Option<Segment>,
    pub writeback: Writeback,
    /// Data for x86/ARM64; `Io` for x86 `IN`/`OUT`; `Code`, or a vendor space
    /// for Harvard / DSP targets.
    pub space: AddrSpace,
}

impl MemoryView {
    /// A simple `[base]` reference of the given width, in data space.
    pub const fn base(reg: RegisterDesc, size_bits: u16) -> Self {
        MemoryView {
            base: Some(reg),
            index: None,
            index_signed: false,
            displacement: 0,
            size_bits,
            segment: None,
            writeback: Writeback::None,
            space: AddrSpace::Data,
        }
    }
}

/// x86 segment override.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Segment {
    Es,
    Cs,
    Ss,
    Ds,
    Fs,
    Gs,
}

/// Pre/post-index writeback (ARM64). x86 operands are always `None`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Writeback {
    #[default]
    None,
    /// The updated address is used for the access (`[base, #off]!`). The
    /// architectural register write is still sequenced after the memory event
    /// so a fault does not expose writeback.
    Pre,
    /// The original base is used for the access, then updated (`[base], #off`).
    Post,
    /// Address is updated *after* the access by a register (`[base], index`).
    ///
    /// AArch64 Advanced SIMD structure accesses encode the update register as a
    /// separate decoded operand. Keeping it here prevents adapters from
    /// silently collapsing a register update into the zero displacement carried
    /// by the bracketed memory operand.
    PostRegister(RegisterDesc),
}

/// The address space a memory reference targets.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum AddrSpace {
    #[default]
    Data,
    /// Instruction memory (Harvard architectures).
    Code,
    /// Port I/O (x86 `IN`/`OUT`).
    Io,
    /// Vendor-defined space (DSP X/Y memory, 8051 bit space).
    Vendor(u16),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_register_predicate_uses_qualified_identity_and_ignores_width() {
        let id = crate::RegisterId::physical(0, 1);
        let operand = |id, bits| OperandView::Register(RegisterDesc { id, bits });
        assert!(operands_same_register(operand(id, 32), operand(id, 64)));
        for other in [
            crate::RegisterId::physical(1, 1),
            crate::RegisterId::physical(0, 2),
            crate::RegisterId::system(0, 1),
            id.at_offset(8),
        ] {
            assert!(!operands_same_register(operand(id, 64), operand(other, 64)));
        }
        let immediate = OperandView::Immediate(DecodedImmediate::try_from_limbs(8, &[0]).unwrap());
        assert!(!operands_same_register(
            immediate.clone(),
            immediate.clone()
        ));
        assert!(!operands_same_register(operand(id, 64), immediate.clone()));
        assert!(!operands_same_register(immediate, operand(id, 64)));
    }

    #[test]
    fn register_range_and_writeback_overlap_keep_full_identity() {
        use crate::RegisterId;
        let first = RegisterId::physical(256, 1);
        let operand = |id, bits| OperandView::Register(RegisterDesc::new(id, bits));
        for bits in [8, 16, 32, 64, 128] {
            assert!(register_in_range(operand(first, bits), first, 32));
            assert!(register_in_range(
                operand(RegisterId::physical(287, 1), bits),
                first,
                32
            ));
        }
        for id in [
            RegisterId::physical(255, 1),
            RegisterId::physical(288, 1),
            RegisterId::physical(256, 2),
            RegisterId::system(256, 1),
            first.at_offset(8),
        ] {
            assert!(!register_in_range(operand(id, 64), first, 32));
        }
        assert!(!register_in_range(operand(first, 64), first, 0));
        assert!(register_in_range(
            operand(RegisterId::physical(u32::MAX, 1), 64),
            RegisterId::physical(u32::MAX - 1, 1),
            3
        ));
        assert!(!register_in_range(
            operand(RegisterId::physical(0, 1), 64),
            RegisterId::physical(u32::MAX - 1, 1),
            3
        ));

        let base = RegisterId::physical(5, 1);
        let mut memory = MemoryView::base(RegisterDesc::new(base, 64), 32);
        assert!(!writeback_overlaps_register(
            operand(base, 32),
            OperandView::Memory(memory)
        ));
        for writeback in [
            Writeback::Pre,
            Writeback::Post,
            Writeback::PostRegister(RegisterDesc::physical(1, 1, 64)),
        ] {
            memory.writeback = writeback;
            assert!(writeback_overlaps_register(
                operand(base, 32),
                OperandView::Memory(memory)
            ));
            for id in [
                RegisterId::physical(5, 2),
                RegisterId::system(5, 1),
                base.at_offset(8),
                RegisterId::physical(6, 1),
            ] {
                assert!(!writeback_overlaps_register(
                    operand(id, 64),
                    OperandView::Memory(memory)
                ));
            }
        }
        memory.base = Some(RegisterDesc::physical(31, 1, 64));
        assert!(
            !writeback_overlaps_register(
                operand(RegisterId::physical(32, 1), 32),
                OperandView::Memory(memory)
            ),
            "zero register and SP have distinct identities"
        );
        memory.base = None;
        assert!(!writeback_overlaps_register(
            operand(base, 32),
            OperandView::Memory(memory)
        ));
    }

    #[test]
    fn decoded_immediates_are_canonical_and_bounded() {
        let value = DecodedImmediate::try_from_limbs(80, &[0x0123, 0xabcd]).unwrap();
        assert_eq!(value.bits(), 80);
        assert_eq!(value.limbs(), &[0x0123, 0xabcd]);
        assert_eq!(value.bit(79), Some(true));
        assert_eq!(value.bit(80), None);
        assert!(matches!(
            DecodedImmediate::try_from_limbs(0, &[]),
            Err(DecodedImmediateError::WidthOutOfRange { bits: 0 })
        ));
        assert!(matches!(
            DecodedImmediate::try_from_limbs(513, &[0; 9]),
            Err(DecodedImmediateError::WidthOutOfRange { bits: 513 })
        ));
        assert!(matches!(
            DecodedImmediate::try_from_limbs(80, &[0, 1 << 16]),
            Err(DecodedImmediateError::ValueOutsideWidth { bits: 80 })
        ));
        assert!(matches!(
            DecodedImmediate::try_from_limbs(64, &[0, 1]),
            Err(DecodedImmediateError::ValueOutsideWidth { bits: 64 })
        ));

        let omitted = DecodedImmediate::try_from_limbs(128, &[7]).unwrap();
        let extra_zero = DecodedImmediate::try_from_limbs(128, &[7, 0, 0]).unwrap();
        assert_eq!(omitted, extra_zero);
        assert_eq!(omitted.limbs(), &[7, 0]);
        assert!(!omitted.limbs.spilled(), "128-bit values remain inline");
        assert!(
            DecodedImmediate::try_from_limbs(129, &[7])
                .unwrap()
                .limbs
                .spilled(),
            "only values wider than 128 bits use bounded spill storage"
        );
    }

    #[test]
    fn narrowing_and_signed_interpretation_are_explicit() {
        let wide = DecodedImmediate::try_from_limbs(80, &[1, 1]).unwrap();
        assert!(matches!(
            wide.try_u64(),
            Err(ImmediateNarrowingError::DeclaredWidthExceeds {
                bits: 80,
                target_bits: 64
            })
        ));
        assert_eq!(wide.try_u128(), Ok((1_u128 << 64) | 1));

        let minus_four = DecodedImmediate::try_from_u64(0xffff_fffc, 32).unwrap();
        assert_eq!(minus_four.try_u64(), Ok(0xffff_fffc));
        assert_eq!(minus_four.try_signed_i64(), Ok(-4));
        assert_eq!(minus_four.try_unsigned_i64(), Ok(0xffff_fffc));

        let unsigned_max = DecodedImmediate::try_from_u64(u64::MAX, 64).unwrap();
        assert!(matches!(
            unsigned_max.try_unsigned_i64(),
            Err(ImmediateNarrowingError::UnsignedValueExceedsI64 { bits: 64 })
        ));
        assert_eq!(unsigned_max.try_signed_i64(), Ok(-1));
    }

    #[test]
    fn system_register_selectors_are_architecture_qualified_and_canonical() {
        let selector = SystemRegisterSelector::try_new(Architecture::ARM64, 0xda10, 16).unwrap();
        assert_eq!(selector.architecture(), Architecture::ARM64);
        assert_eq!(selector.encoding(), 0xda10);
        assert_eq!(selector.encoding_bits(), 16);

        assert!(matches!(
            SystemRegisterSelector::try_new(Architecture::ARM64, 0, 0),
            Err(SystemRegisterSelectorError::WidthOutOfRange { bits: 0 })
        ));
        assert!(matches!(
            SystemRegisterSelector::try_new(Architecture::ARM64, 0x100, 8),
            Err(SystemRegisterSelectorError::EncodingOutsideWidth { bits: 8 })
        ));
        assert_ne!(
            selector,
            SystemRegisterSelector::try_new(Architecture::AMD64, 0xda10, 16).unwrap()
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_revalidates_and_serializes_canonical_limbs() {
        let value = DecodedImmediate::try_from_limbs(128, &[9]).unwrap();
        let json = serde_json::to_string(&value).unwrap();
        assert_eq!(json, r#"{"bits":128,"limbs":[9,0]}"#);
        assert_eq!(
            serde_json::from_str::<DecodedImmediate>(&json).unwrap(),
            value
        );
        assert!(
            serde_json::from_str::<DecodedImmediate>(r#"{"bits":80,"limbs":[0,65536]}"#).is_err()
        );

        let mut hostile = String::from(r#"{"bits":512,"limbs":["#);
        hostile.push_str(
            &std::iter::repeat_n("0", 100_000)
                .collect::<Vec<_>>()
                .join(","),
        );
        hostile.push_str("]}");
        let error = serde_json::from_str::<DecodedImmediate>(&hostile).unwrap_err();
        assert!(error.to_string().contains("at most eight"));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn system_register_selector_serde_revalidates_invariants() {
        let selector = SystemRegisterSelector::try_new(Architecture::ARM64, 0xda10, 16).unwrap();
        let json = serde_json::to_string(&selector).unwrap();
        assert_eq!(
            serde_json::from_str::<SystemRegisterSelector>(&json).unwrap(),
            selector
        );
        assert!(serde_json::from_str::<SystemRegisterSelector>(
            r#"{"architecture":1,"encoding":256,"encoding_bits":8}"#
        )
        .is_err());
    }
}
