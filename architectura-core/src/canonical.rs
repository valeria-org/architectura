//! Core-owned canonical binary encoding primitives.
//!
//! This module is deliberately independent of `serde` and of artifact schema
//! versions.  Implementations of [`CanonicalEncode`] are the stable wire
//! contract for semantic values embedded in neutral RTL/function artifacts.
//! Integer widths, byte order, collection order, and variant tags are therefore
//! explicit rather than inherited from a Rust representation or serializer.

// Core enums marked `non_exhaustive` are currently exhaustive inside this
// crate. Keeping explicit rejection arms makes additions fail closed at the
// canonical boundary rather than silently acquiring an encoding.
#![allow(unreachable_patterns)]

use std::fmt;

/// Revision of the core-owned semantic wire contract.
///
/// Reinterpreting an existing tag or field is forbidden. A breaking wire change
/// introduces a new revision and new artifact-schema major instead.
pub const CORE_CANONICAL_WIRE_REVISION: u16 = 2;
pub const MAX_CANONICAL_NESTING: u16 = 256;

/// Failure while producing bounded canonical bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CanonicalError {
    LimitExceeded { attempted: usize, limit: usize },
    LengthOverflow(usize),
    DuplicateMapKey,
    NestingLimit { limit: u16 },
    UnsupportedVariant(&'static str),
}

impl fmt::Display for CanonicalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded { attempted, limit } => write!(
                formatter,
                "canonical encoding would use {attempted} bytes, limit is {limit}"
            ),
            Self::LengthOverflow(value) => {
                write!(formatter, "canonical length {value} does not fit u64")
            }
            Self::DuplicateMapKey => {
                formatter.write_str("canonical map contains duplicate encoded keys")
            }
            Self::NestingLimit { limit } => {
                write!(formatter, "canonical nesting exceeds limit {limit}")
            }
            Self::UnsupportedVariant(kind) => {
                write!(formatter, "canonical wire does not support {kind} variant")
            }
        }
    }
}

impl std::error::Error for CanonicalError {}

/// A bounded writer for the core canonical wire.
///
/// Normative primitives are fixed-width little-endian integers, one-byte
/// booleans (`0`/`1`), and byte/string values prefixed by a little-endian `u64`
/// length. Enum variants use [`Self::tag`], which is the same UTF-8 string form.
#[derive(Clone, Debug)]
pub struct CanonicalEncoder {
    bytes: Vec<u8>,
    limit: usize,
    nesting: u16,
}

impl CanonicalEncoder {
    pub fn new(limit: usize) -> Result<Self, CanonicalError> {
        if limit == 0 {
            return Err(CanonicalError::LimitExceeded {
                attempted: 1,
                limit,
            });
        }
        Ok(Self {
            bytes: Vec::new(),
            limit,
            nesting: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn remaining(&self) -> usize {
        self.limit.saturating_sub(self.bytes.len())
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }

    fn reserve(&self, additional: usize) -> Result<(), CanonicalError> {
        let attempted =
            self.bytes
                .len()
                .checked_add(additional)
                .ok_or(CanonicalError::LimitExceeded {
                    attempted: usize::MAX,
                    limit: self.limit,
                })?;
        if attempted > self.limit {
            Err(CanonicalError::LimitExceeded {
                attempted,
                limit: self.limit,
            })
        } else {
            Ok(())
        }
    }

    pub fn raw(&mut self, bytes: &[u8]) -> Result<(), CanonicalError> {
        self.reserve(bytes.len())?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    pub fn u8(&mut self, value: u8) -> Result<(), CanonicalError> {
        self.raw(&[value])
    }

    pub fn bool(&mut self, value: bool) -> Result<(), CanonicalError> {
        self.u8(u8::from(value))
    }

    pub fn u16(&mut self, value: u16) -> Result<(), CanonicalError> {
        self.raw(&value.to_le_bytes())
    }

    pub fn u32(&mut self, value: u32) -> Result<(), CanonicalError> {
        self.raw(&value.to_le_bytes())
    }

    pub fn u64(&mut self, value: u64) -> Result<(), CanonicalError> {
        self.raw(&value.to_le_bytes())
    }

    pub fn i64(&mut self, value: i64) -> Result<(), CanonicalError> {
        self.raw(&value.to_le_bytes())
    }

    pub fn u128(&mut self, value: u128) -> Result<(), CanonicalError> {
        self.raw(&value.to_le_bytes())
    }

    pub fn usize(&mut self, value: usize) -> Result<(), CanonicalError> {
        self.u64(u64::try_from(value).map_err(|_| CanonicalError::LengthOverflow(value))?)
    }

    pub fn bytes(&mut self, value: &[u8]) -> Result<(), CanonicalError> {
        self.usize(value.len())?;
        self.raw(value)
    }

    pub fn string(&mut self, value: &str) -> Result<(), CanonicalError> {
        self.bytes(value.as_bytes())
    }

    pub fn tag(&mut self, value: &str) -> Result<(), CanonicalError> {
        self.string(value)
    }

    pub fn nested<T>(
        &mut self,
        encode: impl FnOnce(&mut Self) -> Result<T, CanonicalError>,
    ) -> Result<T, CanonicalError> {
        if self.nesting == MAX_CANONICAL_NESTING {
            return Err(CanonicalError::NestingLimit {
                limit: MAX_CANONICAL_NESTING,
            });
        }
        self.nesting += 1;
        let result = encode(self);
        self.nesting -= 1;
        result
    }

    pub fn option<T: CanonicalEncode + ?Sized>(
        &mut self,
        value: Option<&T>,
    ) -> Result<(), CanonicalError> {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1)?;
                value.encode_canonical(self)
            }
        }
    }

    pub fn sequence<'a, T: CanonicalEncode + 'a>(
        &mut self,
        values: impl IntoIterator<Item = &'a T>,
    ) -> Result<(), CanonicalError> {
        let values = values.into_iter().collect::<Vec<_>>();
        self.usize(values.len())?;
        for value in values {
            value.encode_canonical(self)?;
        }
        Ok(())
    }

    /// Encode a map in lexicographic canonical-key-byte order.
    ///
    /// Duplicate encoded keys are rejected even when the source key type would
    /// consider them distinct. This makes the byte-level map interpretation
    /// injective and independent of a host map implementation.
    pub fn map<'a, K, V>(
        &mut self,
        entries: impl IntoIterator<Item = (&'a K, &'a V)>,
    ) -> Result<(), CanonicalError>
    where
        K: CanonicalEncode + 'a,
        V: CanonicalEncode + 'a,
    {
        let mut ordered = Vec::new();
        for (key, value) in entries {
            let mut key_encoder = Self::new(self.remaining())?;
            key_encoder.nesting = self.nesting;
            key.encode_canonical(&mut key_encoder)?;
            ordered.push((key_encoder.finish(), value));
        }
        ordered.sort_by(|left, right| left.0.cmp(&right.0));
        if ordered.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(CanonicalError::DuplicateMapKey);
        }
        self.usize(ordered.len())?;
        for (key, value) in ordered {
            self.bytes(&key)?;
            value.encode_canonical(self)?;
        }
        Ok(())
    }
}

/// Stable core-owned encoding for one semantic value.
pub trait CanonicalEncode {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError>;
}

impl<T: CanonicalEncode + ?Sized> CanonicalEncode for &T {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        (*self).encode_canonical(encoder)
    }
}

impl CanonicalEncode for bool {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.bool(*self)
    }
}

macro_rules! integer_encoding {
    ($type:ty, $method:ident) => {
        impl CanonicalEncode for $type {
            fn encode_canonical(
                &self,
                encoder: &mut CanonicalEncoder,
            ) -> Result<(), CanonicalError> {
                encoder.$method(*self)
            }
        }
    };
}

integer_encoding!(u8, u8);
integer_encoding!(u16, u16);
integer_encoding!(u32, u32);
integer_encoding!(u64, u64);
integer_encoding!(i64, i64);
integer_encoding!(u128, u128);

impl CanonicalEncode for usize {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.usize(*self)
    }
}

impl CanonicalEncode for str {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(self)
    }
}

impl CanonicalEncode for String {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(self)
    }
}

impl<T: CanonicalEncode> CanonicalEncode for Option<T> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.option(self.as_ref())
    }
}

impl<T: CanonicalEncode> CanonicalEncode for [T] {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.usize(self.len())?;
        for value in self {
            value.encode_canonical(encoder)?;
        }
        Ok(())
    }
}

impl<T: CanonicalEncode> CanonicalEncode for Vec<T> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.as_slice().encode_canonical(encoder)
    }
}

macro_rules! canonical_unit_enum {
    ($type:path, $kind:literal, {$($variant:path => $tag:literal),+ $(,)?}) => {
        impl CanonicalEncode for $type {
            fn encode_canonical(
                &self,
                encoder: &mut CanonicalEncoder,
            ) -> Result<(), CanonicalError> {
                encoder.tag(match self {
                    $($variant => $tag,)+
                    _ => return Err(CanonicalError::UnsupportedVariant($kind)),
                })
            }
        }
    };
}

impl CanonicalEncode for crate::CpuMode {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u16(self.0)
    }
}

canonical_unit_enum!(crate::types::Endian, "endianness", {
    crate::types::Endian::Little => "little",
    crate::types::Endian::Big => "big",
});

impl CanonicalEncode for crate::AddrSpace {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Data => encoder.tag("data"),
            Self::Code => encoder.tag("code"),
            Self::Io => encoder.tag("io"),
            Self::Vendor(id) => {
                encoder.tag("vendor")?;
                encoder.u16(*id)
            }
            _ => Err(CanonicalError::UnsupportedVariant("address space")),
        }
    }
}

canonical_unit_enum!(crate::BinOp, "integer binary operation", {
    crate::BinOp::Add => "add",
    crate::BinOp::Sub => "sub",
    crate::BinOp::Mul => "mul",
    crate::BinOp::UDiv => "udiv",
    crate::BinOp::SDiv => "sdiv",
    crate::BinOp::URem => "urem",
    crate::BinOp::SRem => "srem",
    crate::BinOp::And => "and",
    crate::BinOp::Or => "or",
    crate::BinOp::Xor => "xor",
    crate::BinOp::AndNot => "and-not",
    crate::BinOp::OrNot => "or-not",
    crate::BinOp::Xnor => "xnor",
    crate::BinOp::Shl => "shl",
    crate::BinOp::LShr => "lshr",
    crate::BinOp::AShr => "ashr",
    crate::BinOp::Rol => "rol",
    crate::BinOp::Ror => "ror",
    crate::BinOp::AddSatS => "add-sat-s",
    crate::BinOp::AddSatU => "add-sat-u",
    crate::BinOp::SubSatS => "sub-sat-s",
    crate::BinOp::SubSatU => "sub-sat-u",
    crate::BinOp::MulWideU => "mul-wide-u",
    crate::BinOp::MulWideS => "mul-wide-s",
    crate::BinOp::SMin => "smin",
    crate::BinOp::SMax => "smax",
    crate::BinOp::UMin => "umin",
    crate::BinOp::UMax => "umax",
});

canonical_unit_enum!(crate::UnOp, "integer unary operation", {
    crate::UnOp::Not => "not",
    crate::UnOp::Neg => "neg",
    crate::UnOp::Popcnt => "popcnt",
    crate::UnOp::Clz => "clz",
    crate::UnOp::Ctz => "ctz",
    crate::UnOp::Bswap => "bswap",
    crate::UnOp::BitReverse => "bit-reverse",
});

canonical_unit_enum!(crate::CmpOp, "integer comparison", {
    crate::CmpOp::Eq => "eq",
    crate::CmpOp::Ne => "ne",
    crate::CmpOp::ULt => "ult",
    crate::CmpOp::ULe => "ule",
    crate::CmpOp::UGt => "ugt",
    crate::CmpOp::UGe => "uge",
    crate::CmpOp::SLt => "slt",
    crate::CmpOp::SLe => "sle",
    crate::CmpOp::SGt => "sgt",
    crate::CmpOp::SGe => "sge",
});

canonical_unit_enum!(crate::FpOp, "floating-point operation", {
    crate::FpOp::Add => "add",
    crate::FpOp::Sub => "sub",
    crate::FpOp::Mul => "mul",
    crate::FpOp::Div => "div",
    crate::FpOp::Rem => "rem",
    crate::FpOp::Min => "min",
    crate::FpOp::Max => "max",
    crate::FpOp::MulX => "mulx",
    crate::FpOp::MinNm => "minimum-number",
    crate::FpOp::MaxNm => "maximum-number",
    crate::FpOp::Fma => "fma",
});

impl CanonicalEncode for crate::AtomicOp {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        use crate::AtomicOp as A;
        encoder.tag(match self {
            A::Add => "add",
            A::Sub => "sub",
            A::And => "and",
            A::Or => "or",
            A::Xor => "xor",
            A::Xchg => "xchg",
            A::Neg => "negate",
            A::Not => "complement",
            A::Min => "min",
            A::Max => "max",
            A::Clr => "clear",
            A::SMax => "signed-max",
            A::SMin => "signed-min",
            A::UMax => "unsigned-max",
            A::UMin => "unsigned-min",
            A::CompareAdd(cond) => {
                encoder.tag("compare-add")?;
                return cond.encode_canonical(encoder);
            }
        })
    }
}

impl CanonicalEncode for crate::RegisterId {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u32(self.cid)?;
        encoder.u8(self.arch)?;
        encoder.u16(self.offset)?;
        encoder.tag(match self.role {
            crate::RegisterRole::Physical => "physical",
            crate::RegisterRole::Flag => "flag",
            crate::RegisterRole::System => "system",
            crate::RegisterRole::ProgramCounter => "program-counter",
            _ => return Err(CanonicalError::UnsupportedVariant("register role")),
        })
    }
}

impl CanonicalEncode for crate::RegisterDesc {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.id.encode_canonical(encoder)?;
        encoder.u16(self.bits)
    }
}

impl CanonicalEncode for crate::register::IndexedRegisterBank {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.base().encode_canonical(encoder)?;
        encoder.u16(self.count())?;
        encoder.u16(self.index_bits())?;
        encoder.u16(self.element_bits())
    }
}

canonical_unit_enum!(crate::RegisterWritePolicy, "register write policy", {
    crate::RegisterWritePolicy::Default => "default",
    crate::RegisterWritePolicy::Merge => "merge",
    crate::RegisterWritePolicy::ZeroUpper => "zero-upper",
});

canonical_unit_enum!(crate::TransactionModel, "transaction model", {
    crate::TransactionModel::Restartable => "restartable",
    crate::TransactionModel::Progressive => "progressive",
    crate::TransactionModel::PermittedMemorySubset => "permitted-memory-subset",
    crate::TransactionModel::Aarch64StructuredStore => "aarch64-structured-store",
});

canonical_unit_enum!(crate::ProgressModel, "progress model", {
    crate::ProgressModel::Exact => "exact",
    crate::ProgressModel::CanonicalPrefix => "canonical-prefix",
});

impl CanonicalEncode for crate::SemanticPathElement {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Op(index) => {
                encoder.tag("op")?;
                encoder.u32(*index)
            }
            Self::Then => encoder.tag("then"),
            Self::Else => encoder.tag("else"),
            Self::UnrollIteration(index) => {
                encoder.tag("unroll-iteration")?;
                encoder.u32(*index)
            }
            Self::VLoopIteration(index) => {
                encoder.tag("vector-loop-iteration")?;
                encoder.u32(*index)
            }
            Self::RepBody => encoder.tag("repeat-body"),
            Self::RepLatch => encoder.tag("repeat-latch"),
            Self::ImplicitTerminal => encoder.tag("implicit-terminal"),
            _ => Err(CanonicalError::UnsupportedVariant("semantic path element")),
        }
    }
}

canonical_unit_enum!(crate::SemanticOperandRole, "semantic operand role", {
    crate::SemanticOperandRole::Read => "read",
    crate::SemanticOperandRole::Write => "write",
    crate::SemanticOperandRole::Address => "address",
    crate::SemanticOperandRole::MemoryData => "memory-data",
    crate::SemanticOperandRole::Predicate => "predicate",
    crate::SemanticOperandRole::Writeback => "writeback",
});

impl CanonicalEncode for crate::InstructionExecutionGroupId {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u64(self.get())
    }
}

canonical_unit_enum!(
    crate::InstructionExecutionRole,
    "instruction execution role",
    {
        crate::InstructionExecutionRole::Root => "root",
        crate::InstructionExecutionRole::RepeatBody => "repeat-body",
        crate::InstructionExecutionRole::RepeatLatch => "repeat-latch",
    }
);

impl CanonicalEncode for crate::InstructionExecutionGroup {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.id().encode_canonical(encoder)?;
        self.role().encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::ChoiceKind, "choice kind", {
    crate::ChoiceKind::Unspecified => "unspecified",
    crate::ChoiceKind::ConstrainedUnpredictable => "constrained-unpredictable",
    crate::ChoiceKind::ImplementationDefined => "implementation-defined",
    crate::ChoiceKind::Environment => "environment",
    crate::ChoiceKind::Entropy => "entropy",
    crate::ChoiceKind::Uninitialized => "uninitialized",
});

canonical_unit_enum!(crate::ChoiceScope, "choice scope", {
    crate::ChoiceScope::FreshPerObservation => "fresh-per-observation",
    crate::ChoiceScope::ProducedValue => "produced-value",
    crate::ChoiceScope::InstructionExecution => "instruction-execution",
    crate::ChoiceScope::ExecutionSession => "execution-session",
    crate::ChoiceScope::MachineProfile => "machine-profile",
    crate::ChoiceScope::ExternallySupplied => "externally-supplied",
});

impl CanonicalEncode for crate::ChoiceKey {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u64(self.0)
    }
}

impl CanonicalEncode for crate::ChoiceId {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u32(self.0)
    }
}

fn encode_limbs(encoder: &mut CanonicalEncoder, limbs: &[u64]) -> Result<(), CanonicalError> {
    encoder.usize(limbs.len())?;
    for limb in limbs {
        encoder.u64(*limb)?;
    }
    Ok(())
}

impl CanonicalEncode for crate::ChoiceAlternativeRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encode_limbs(encoder, self.limbs)
    }
}

impl CanonicalEncode for crate::ChoiceDomainRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Any => encoder.tag("any"),
            Self::Masked {
                known_zero,
                known_one,
            } => {
                encoder.tag("masked")?;
                encode_limbs(encoder, known_zero)?;
                encode_limbs(encoder, known_one)
            }
            Self::UnsignedRange { min, max } => {
                encoder.tag("unsigned-range")?;
                encode_limbs(encoder, min)?;
                encode_limbs(encoder, max)
            }
            Self::Finite(values) => {
                encoder.tag("finite")?;
                encoder.usize(values.len())?;
                for value in *values {
                    value.encode_canonical(encoder)?;
                }
                Ok(())
            }
            _ => Err(CanonicalError::UnsupportedVariant("choice domain")),
        }
    }
}

impl CanonicalEncode for crate::ChoiceRequestRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u16(self.bits)?;
        self.kind.encode_canonical(encoder)?;
        self.scope.encode_canonical(encoder)?;
        encoder.option(self.correlation.as_ref())?;
        self.domain.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::ChoiceTemplateRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.kind.encode_canonical(encoder)?;
        self.scope.encode_canonical(encoder)?;
        encoder.option(self.correlation.as_ref())?;
        self.domain.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::ChoiceSpecRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.id.encode_canonical(encoder)?;
        self.request.encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::SemanticCoverage, "semantic coverage", {
    crate::SemanticCoverage::Exact => "exact",
    crate::SemanticCoverage::ConservativeOverapproximation => "conservative-overapproximation",
    crate::SemanticCoverage::Underapproximation => "underapproximation",
    crate::SemanticCoverage::MixedPartial => "mixed-partial",
    crate::SemanticCoverage::OpaqueDataflow => "opaque-dataflow",
    crate::SemanticCoverage::Unsupported => "unsupported",
    crate::SemanticCoverage::Unknown => "unknown",
});

canonical_unit_enum!(crate::DeterminismClass, "determinism class", {
    crate::DeterminismClass::Deterministic => "deterministic",
    crate::DeterminismClass::ArchitecturalChoice => "architectural-choice",
    crate::DeterminismClass::EnvironmentInput => "environment-input",
    crate::DeterminismClass::ImplementationDefined => "implementation-defined",
    crate::DeterminismClass::ScheduleDependent => "schedule-dependent",
    crate::DeterminismClass::Mixed => "mixed",
    crate::DeterminismClass::Unknown => "unknown",
});

canonical_unit_enum!(crate::ApproximationDirection, "approximation direction", {
    crate::ApproximationDirection::Exact => "exact",
    crate::ApproximationDirection::Overapproximation => "overapproximation",
    crate::ApproximationDirection::Underapproximation => "underapproximation",
    crate::ApproximationDirection::Mixed => "mixed",
    crate::ApproximationDirection::Unknown => "unknown",
    crate::ApproximationDirection::NotApplicable => "not-applicable",
});

canonical_unit_enum!(crate::RecompilationDisposition, "recompilation disposition", {
    crate::RecompilationDisposition::Lower => "lower",
    crate::RecompilationDisposition::PreserveForm => "preserve-form",
    crate::RecompilationDisposition::Reject => "reject",
});

impl CanonicalEncode for crate::ChoiceKinds {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u16(self.bits())
    }
}

impl CanonicalEncode for crate::ObservableFacets {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u32(self.bits())
    }
}

impl CanonicalEncode for crate::ValidationEvidence {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u32(self.bits())
    }
}

impl CanonicalEncode for crate::FidelityReasons {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u64(self.bits())
    }
}

impl CanonicalEncode for crate::SemanticFidelity {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.coverage.encode_canonical(encoder)?;
        self.determinism.encode_canonical(encoder)?;
        self.choice_kinds.encode_canonical(encoder)?;
        self.facets.encode_canonical(encoder)?;
        self.approximation.encode_canonical(encoder)?;
        self.evidence.encode_canonical(encoder)?;
        self.reasons.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::DecodeContextFingerprint {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u16(self.architecture().0)?;
        encoder.u16(self.cpu_mode().0)?;
        encoder.u16(self.decoder_mode().0)?;
        encoder.usize(self.enabled_features().as_slice().len())?;
        for feature in self.enabled_features().as_slice() {
            encoder.u16(feature.0)?;
        }
        self.endianness().encode_canonical(encoder)?;
        encoder.string(self.architecture_state().kind())?;
        encoder.u16(self.architecture_state().revision())?;
        encoder.bytes(self.architecture_state().value())
    }
}

canonical_unit_enum!(crate::AnnulRule, "annul rule", {
    crate::AnnulRule::None => "none",
    crate::AnnulRule::AnnulIfNotTaken => "annul-if-not-taken",
});

impl CanonicalEncode for crate::DecodeTransitionIntent {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Preserve => encoder.tag("preserve"),
            Self::ToMode(mode) => {
                encoder.tag("to-mode")?;
                mode.encode_canonical(encoder)
            }
            Self::TargetAddressBit { bit, set, clear } => {
                encoder.tag("target-address-bit")?;
                encoder.u8(*bit)?;
                set.encode_canonical(encoder)?;
                clear.encode_canonical(encoder)
            }
            Self::Dynamic => encoder.tag("dynamic"),
            _ => Err(CanonicalError::UnsupportedVariant(
                "decode transition intent",
            )),
        }
    }
}

impl CanonicalEncode for crate::MaterializedDecodeEdge {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.from().encode_canonical(encoder)?;
        self.to().encode_canonical(encoder)?;
        self.intent().encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::ControlSuccessorRole {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Fallthrough => encoder.tag("fallthrough"),
            Self::Transfer => encoder.tag("transfer"),
            Self::Taken => encoder.tag("taken"),
            Self::NotTaken => encoder.tag("not-taken"),
            Self::Case(index) => {
                encoder.tag("case")?;
                encoder.u32(*index)
            }
            Self::Default => encoder.tag("default"),
            Self::CallTarget => encoder.tag("call-target"),
            Self::ReturnTarget => encoder.tag("return-target"),
            Self::RepeatExit => encoder.tag("repeat-exit"),
            _ => Err(CanonicalError::UnsupportedVariant("control successor role")),
        }
    }
}

impl CanonicalEncode for crate::ControlSchedule {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::InstructionBoundary => encoder.tag("instruction-boundary"),
            Self::AfterDelaySlots {
                count,
                disposition,
                commits,
            } => {
                encoder.tag("after-delay-slots")?;
                encoder.u8(count.get())?;
                encoder.tag(match disposition {
                    crate::DelaySlotDisposition::Execute => "execute",
                    crate::DelaySlotDisposition::Annul => "annul",
                })?;
                encoder.tag(match commits {
                    crate::DelaySlotCommitPolicy::PerInstruction => "per-instruction",
                    crate::DelaySlotCommitPolicy::WithTransfer => "with-transfer",
                })
            }
        }
    }
}

canonical_unit_enum!(crate::LinkTiming, "link timing", {
    crate::LinkTiming::BeforeTransfer => "before-transfer",
    crate::LinkTiming::BeforeDelaySlots => "before-delay-slots",
    crate::LinkTiming::AfterDelaySlots => "after-delay-slots",
});

canonical_unit_enum!(crate::TrapImmediateRole, "trap immediate role", {
    crate::TrapImmediateRole::Vector => "vector",
    crate::TrapImmediateRole::ExceptionImmediate => "exception-immediate",
});

impl CanonicalEncode for crate::TrapImmediateSource {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::EncodedOperand(index) => {
                encoder.tag("encoded-operand")?;
                encoder.u16(*index)
            }
            Self::Implicit => encoder.tag("implicit"),
        }
    }
}

impl CanonicalEncode for crate::TrapImmediate {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.role().encode_canonical(encoder)?;
        encoder.u64(self.value())?;
        encoder.u16(self.bits())?;
        self.source().encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::TrapPayload {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::Immediate(value) => {
                encoder.tag("immediate")?;
                value.encode_canonical(encoder)
            }
        }
    }
}

canonical_unit_enum!(crate::FaultTrigger, "fault trigger", {
    crate::FaultTrigger::Privileged => "privileged",
    crate::FaultTrigger::DivByZero => "division-by-zero",
    crate::FaultTrigger::Alignment => "alignment",
    crate::FaultTrigger::Undefined => "undefined",
    crate::FaultTrigger::Page => "page",
    crate::FaultTrigger::Software => "software",
    crate::FaultTrigger::Breakpoint => "breakpoint",
    crate::FaultTrigger::Overflow => "overflow",
    crate::FaultTrigger::BoundRange => "bound-range",
    crate::FaultTrigger::FloatingPoint => "floating-point",
});

canonical_unit_enum!(crate::FaultClass, "fault class", {
    crate::FaultClass::Fault => "fault",
    crate::FaultClass::Trap => "trap",
    crate::FaultClass::Abort => "abort",
});

impl CanonicalEncode for crate::FaultKindRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(self.name)?;
        self.trigger.encode_canonical(encoder)?;
        self.class.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::ControlTrap {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.kind().encode_canonical(encoder)?;
        self.payload().encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::ControlStopReason, "control stop reason", {
    crate::ControlStopReason::Halt => "halt",
    crate::ControlStopReason::Wait => "wait",
    crate::ControlStopReason::ArchitecturallyUnreachable => "architecturally-unreachable",
});

impl CanonicalEncode for crate::ControlStop {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.reason().encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::UnresolvedControlReason, "unresolved control reason", {
    crate::UnresolvedControlReason::MissingTargetValue => "missing-target-value",
    crate::UnresolvedControlReason::DynamicDecodeContext => "dynamic-decode-context",
    crate::UnresolvedControlReason::UnsupportedTarget => "unsupported-target",
    crate::UnresolvedControlReason::ResourceBoundary => "resource-boundary",
});

impl CanonicalEncode for crate::UnresolvedControlTarget {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.reason().encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::ControlEdgeKind, "control edge kind", {
    crate::ControlEdgeKind::Fallthrough => "fallthrough",
    crate::ControlEdgeKind::Jump => "jump",
    crate::ControlEdgeKind::Branch => "branch",
    crate::ControlEdgeKind::Switch => "switch",
    crate::ControlEdgeKind::Return => "return",
    crate::ControlEdgeKind::Trap => "trap",
    crate::ControlEdgeKind::ConditionalTrap => "conditional-trap",
    crate::ControlEdgeKind::Stop => "stop",
});

canonical_unit_enum!(crate::MemoryEndian, "memory endianness", {
    crate::MemoryEndian::Little => "little",
    crate::MemoryEndian::Big => "big",
    crate::MemoryEndian::Unknown => "unknown",
});

impl CanonicalEncode for crate::AddressSpaceResolution {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Resolved { name, alias_group } => {
                encoder.tag("resolved")?;
                encoder.string(name)?;
                encoder.u32(alias_group.0)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant(
                "address-space resolution",
            )),
        }
    }
}

impl CanonicalEncode for crate::AddressableUnitWidth {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Bits(bits) => {
                encoder.tag("bits")?;
                encoder.u16(*bits)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("addressable unit width")),
        }
    }
}

canonical_unit_enum!(crate::TransferMaskUnit, "transfer-mask unit", {
    crate::TransferMaskUnit::Bit => "bit",
    crate::TransferMaskUnit::Byte => "byte",
});

impl CanonicalEncode for crate::MemoryBitPattern {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u16(self.bits())?;
        encode_limbs(encoder, self.limbs())
    }
}

impl CanonicalEncode for crate::TransferMask {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::All => encoder.tag("all"),
            Self::Constant { unit, enabled } => {
                encoder.tag("constant")?;
                unit.encode_canonical(encoder)?;
                enabled.encode_canonical(encoder)
            }
            Self::Dynamic { unit } => {
                encoder.tag("dynamic")?;
                unit.encode_canonical(encoder)
            }
            Self::Unknown { unit } => {
                encoder.tag("unknown")?;
                unit.encode_canonical(encoder)
            }
            _ => Err(CanonicalError::UnsupportedVariant("transfer mask")),
        }
    }
}

canonical_unit_enum!(crate::AlignmentUnit, "alignment unit", {
    crate::AlignmentUnit::Bit => "bit",
    crate::AlignmentUnit::Byte => "byte",
    crate::AlignmentUnit::AddressableUnit => "addressable-unit",
});

impl CanonicalEncode for crate::MemoryAlignment {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Unknown => encoder.tag("unknown"),
            Self::Unaligned => encoder.tag("unaligned"),
            Self::AtLeast { boundary, unit } => {
                encoder.tag("at-least")?;
                encoder.u32(*boundary)?;
                unit.encode_canonical(encoder)
            }
            Self::Required { boundary, unit } => {
                encoder.tag("required")?;
                encoder.u32(*boundary)?;
                unit.encode_canonical(encoder)
            }
            _ => Err(CanonicalError::UnsupportedVariant("memory alignment")),
        }
    }
}

canonical_unit_enum!(crate::EvaluationStrictness, "evaluation strictness", {
    crate::EvaluationStrictness::SuppressedWhenFalse => "suppressed-when-false",
    crate::EvaluationStrictness::EvaluatedWhenFalse => "evaluated-when-false",
    crate::EvaluationStrictness::Unknown => "unknown",
});

impl CanonicalEncode for crate::GuardEvaluation {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.address.encode_canonical(encoder)?;
        self.data.encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::FalseGuardEffect, "false-guard effect", {
    crate::FalseGuardEffect::SuppressAccessAndFaults => "suppress-access-and-faults",
    crate::FalseGuardEffect::SuppressTransferOnly => "suppress-transfer-only",
    crate::FalseGuardEffect::Unknown => "unknown",
});

impl CanonicalEncode for crate::FalseLoadValue {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::NotApplicable => encoder.tag("not-applicable"),
            Self::Zero => encoder.tag("zero"),
            Self::AllOnes => encoder.tag("all-ones"),
            Self::Preserve => encoder.tag("preserve"),
            Self::Constant(value) => {
                encoder.tag("constant")?;
                value.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("false load value")),
        }
    }
}

impl CanonicalEncode for crate::GuardPolicy {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Unconditional => encoder.tag("unconditional"),
            Self::Conditional {
                evaluation,
                false_effect,
                false_load,
            } => {
                encoder.tag("conditional")?;
                evaluation.encode_canonical(encoder)?;
                false_effect.encode_canonical(encoder)?;
                false_load.encode_canonical(encoder)
            }
            _ => Err(CanonicalError::UnsupportedVariant("guard policy")),
        }
    }
}

canonical_unit_enum!(crate::MemoryEventKind, "memory event kind", {
    crate::MemoryEventKind::Read => "read",
    crate::MemoryEventKind::Write => "write",
    crate::MemoryEventKind::ReadModifyWrite => "read-modify-write",
    crate::MemoryEventKind::CompareExchange => "compare-exchange",
    crate::MemoryEventKind::LoadExclusive => "load-exclusive",
    crate::MemoryEventKind::StoreExclusive => "store-exclusive",
    crate::MemoryEventKind::CacheOrPrefetchVisible => "cache-or-prefetch-visible",
    crate::MemoryEventKind::WriteProbe => "write-probe",
    crate::MemoryEventKind::Opaque => "opaque",
});

impl CanonicalEncode for crate::MemoryAccessClass {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        let tag = match self {
            Self::NormalData => "normal-data",
            Self::InstructionFetch => "instruction-fetch",
            Self::Stack => "stack",
            Self::PageTable => "page-table",
            Self::Device => "device",
            Self::PortIo => "port-io",
            Self::Tag => "tag",
            Self::CacheMaintenance => "cache-maintenance",
            Self::Prefetch => "prefetch",
            Self::Debug => "debug",
            Self::Opaque => "opaque",
            Self::Vendor(value) => {
                encoder.tag("vendor")?;
                return encoder.u16(*value);
            }
            _ => return Err(CanonicalError::UnsupportedVariant("memory access class")),
        };
        encoder.tag(tag)
    }
}

canonical_unit_enum!(crate::MemoryPrivilegePolicy, "memory privilege policy", {
    crate::MemoryPrivilegePolicy::Current => "current",
    crate::MemoryPrivilegePolicy::Unprivileged => "unprivileged",
    crate::MemoryPrivilegePolicy::Unknown => "unknown",
});

canonical_unit_enum!(crate::MemoryVolatility, "memory volatility", {
    crate::MemoryVolatility::NonVolatile => "non-volatile",
    crate::MemoryVolatility::Volatile => "volatile",
    crate::MemoryVolatility::AddressDependent => "address-dependent",
    crate::MemoryVolatility::Unknown => "unknown",
});

canonical_unit_enum!(crate::MayFaultPolicy, "memory fault policy", {
    crate::MayFaultPolicy::Never => "never",
    crate::MayFaultPolicy::MayFault => "may-fault",
    crate::MayFaultPolicy::MustFault => "must-fault",
    crate::MayFaultPolicy::Unknown => "unknown",
});

canonical_unit_enum!(crate::MemoryOrdering, "memory ordering", {
    crate::MemoryOrdering::NotApplicable => "not-applicable",
    crate::MemoryOrdering::Unordered => "unordered",
    crate::MemoryOrdering::Unknown => "unknown",
    crate::MemoryOrdering::Relaxed => "relaxed",
    crate::MemoryOrdering::Acquire => "acquire",
    crate::MemoryOrdering::Release => "release",
    crate::MemoryOrdering::AcquireRelease => "acquire-release",
    crate::MemoryOrdering::SequentiallyConsistent => "sequentially-consistent",
    crate::MemoryOrdering::AcquirePerLocation => "acquire-per-location",
    crate::MemoryOrdering::AcquireLimitedRegion => "acquire-limited-region",
    crate::MemoryOrdering::ReleaseLimitedRegion => "release-limited-region",
    crate::MemoryOrdering::RelaxedLimitedRegion => "relaxed-limited-region",
});

impl CanonicalEncode for crate::AtomicUnit {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Access => encoder.tag("access"),
            Self::Bits(value) => {
                encoder.tag("bits")?;
                encoder.u32(*value)
            }
            Self::AddressableUnits(value) => {
                encoder.tag("addressable-units")?;
                encoder.u32(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("atomic unit")),
        }
    }
}

impl CanonicalEncode for crate::AtomicScope {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Thread => encoder.tag("thread"),
            Self::Core => encoder.tag("core"),
            Self::Cluster => encoder.tag("cluster"),
            Self::Device => encoder.tag("device"),
            Self::System => encoder.tag("system"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("atomic scope")),
        }
    }
}

impl CanonicalEncode for crate::AtomicDomain {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::AddressSpace => encoder.tag("address-space"),
            Self::NonShareable => encoder.tag("non-shareable"),
            Self::InnerShareable => encoder.tag("inner-shareable"),
            Self::OuterShareable => encoder.tag("outer-shareable"),
            Self::Device => encoder.tag("device"),
            Self::FullSystem => encoder.tag("full-system"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("atomic domain")),
        }
    }
}

canonical_unit_enum!(crate::AtomicInterleaving, "atomic interleaving", {
    crate::AtomicInterleaving::EventIndivisible => "event-indivisible",
    crate::AtomicInterleaving::GroupIndivisible => "group-indivisible",
    crate::AtomicInterleaving::MembersMayInterleave => "members-may-interleave",
    crate::AtomicInterleaving::Unknown => "unknown",
});

impl CanonicalEncode for crate::AtomicGroupMembership {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u32(self.group.0)?;
        encoder.u16(self.member_index)?;
        encoder.u16(self.member_count)
    }
}

impl CanonicalEncode for crate::AtomicAccess {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.unit.encode_canonical(encoder)?;
        self.scope.encode_canonical(encoder)?;
        self.domain.encode_canonical(encoder)?;
        encoder.option(self.group.as_ref())?;
        self.interleaving.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::Atomicity {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::NonAtomic => encoder.tag("non-atomic"),
            Self::Atomic(value) => {
                encoder.tag("atomic")?;
                value.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
            Self::GuestDefined { policy, group } => {
                encoder.tag("guest-defined")?;
                policy.encode_canonical(encoder)?;
                encoder.option(group.as_ref())
            }
            _ => Err(CanonicalError::UnsupportedVariant("atomicity")),
        }
    }
}

impl CanonicalEncode for crate::GuestAtomicityPolicy {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u16(self.architecture.0)?;
        encoder.u32(self.selector)
    }
}

impl CanonicalEncode for crate::ReservationId {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u32(self.0)
    }
}

impl CanonicalEncode for crate::ReservationAction {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::Establish(id) => {
                encoder.tag("establish")?;
                id.encode_canonical(encoder)
            }
            Self::TestAndClear(id) => {
                encoder.tag("test-and-clear")?;
                id.encode_canonical(encoder)
            }
            Self::Clear(id) => {
                encoder.tag("clear")?;
                id.encode_canonical(encoder)
            }
            Self::Test(id) => {
                encoder.tag("test")?;
                id.encode_canonical(encoder)
            }
            Self::Unknown { reservation } => {
                encoder.tag("unknown")?;
                encoder.option(reservation.as_ref())
            }
            _ => Err(CanonicalError::UnsupportedVariant("reservation action")),
        }
    }
}

canonical_unit_enum!(crate::MemoryEventBinding, "memory event binding", {
    crate::MemoryEventBinding::Bound => "bound",
    crate::MemoryEventBinding::Absent => "absent",
    crate::MemoryEventBinding::Unknown => "unknown",
});

impl CanonicalEncode for crate::MemoryEventBindings {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.predicate.encode_canonical(encoder)?;
        self.dynamic_transfer_mask.encode_canonical(encoder)?;
        self.false_data_passthrough.encode_canonical(encoder)?;
        self.false_status_passthrough.encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::FalseStatusValue, "false status value", {
    crate::FalseStatusValue::NotApplicable => "not-applicable",
    crate::FalseStatusValue::Success => "success",
    crate::FalseStatusValue::Failure => "failure",
    crate::FalseStatusValue::Preserve => "preserve",
    crate::FalseStatusValue::Unknown => "unknown",
});

impl CanonicalEncode for crate::CompareExchangeFailureOrdering {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::NotApplicable => encoder.tag("not-applicable"),
            Self::SameAsEvent => encoder.tag("same-as-event"),
            Self::Explicit(ordering) => {
                encoder.tag("explicit")?;
                ordering.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant(
                "compare-exchange failure ordering",
            )),
        }
    }
}

impl CanonicalEncode for crate::MemoryEventDescriptor {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        if self.writeback_on_failure {
            encoder.tag("compare-exchange-failure-writeback")?;
        }
        self.kind.encode_canonical(encoder)?;
        self.bindings.encode_canonical(encoder)?;
        self.false_status.encode_canonical(encoder)?;
        self.compare_exchange_failure_ordering
            .encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::FenceKind {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Memory => encoder.tag("memory"),
            Self::InstructionSynchronization => encoder.tag("instruction-synchronization"),
            Self::Speculation => encoder.tag("speculation"),
            Self::Combined => encoder.tag("combined"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("fence kind")),
        }
    }
}

impl CanonicalEncode for crate::FenceScope {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Thread => encoder.tag("thread"),
            Self::Core => encoder.tag("core"),
            Self::Cluster => encoder.tag("cluster"),
            Self::Device => encoder.tag("device"),
            Self::System => encoder.tag("system"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("fence scope")),
        }
    }
}

impl CanonicalEncode for crate::FenceDomain {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::AddressSpace => encoder.tag("address-space"),
            Self::NonShareable => encoder.tag("non-shareable"),
            Self::InnerShareable => encoder.tag("inner-shareable"),
            Self::OuterShareable => encoder.tag("outer-shareable"),
            Self::Device => encoder.tag("device"),
            Self::FullSystem => encoder.tag("full-system"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("fence domain")),
        }
    }
}

impl CanonicalEncode for crate::FenceAccess {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Reads => encoder.tag("reads"),
            Self::Writes => encoder.tag("writes"),
            Self::ReadsAndWrites => encoder.tag("reads-and-writes"),
            Self::InstructionFetch => encoder.tag("instruction-fetch"),
            Self::All => encoder.tag("all"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("fence access")),
        }
    }
}

impl CanonicalEncode for crate::FenceCompletion {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::OrderingOnly => encoder.tag("ordering-only"),
            Self::CompleteAccesses => encoder.tag("complete-accesses"),
            Self::SynchronizeInstructionStream => encoder.tag("synchronize-instruction-stream"),
            Self::Aarch64DataSynchronization { maintenance, xs } => {
                use crate::{Aarch64DsbMaintenance as Maintenance, Aarch64DsbXs as Xs};
                encoder.tag("aarch64-data-synchronization")?;
                encoder.tag(match maintenance {
                    Maintenance::None => "no-maintenance",
                    Maintenance::NonShareable => "non-shareable",
                    Maintenance::InnerShareable => "inner-shareable",
                    Maintenance::OuterShareable => "outer-shareable",
                })?;
                encoder.tag(match xs {
                    Xs::ByHcrxEl2 => "by-hcrx-el2",
                    Xs::XsZero => "xs-zero",
                })
            }
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("fence completion")),
        }
    }
}

impl CanonicalEncode for crate::FenceRequest {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.kind.encode_canonical(encoder)?;
        self.ordering.encode_canonical(encoder)?;
        self.scope.encode_canonical(encoder)?;
        self.domain.encode_canonical(encoder)?;
        self.access.encode_canonical(encoder)?;
        self.completion.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::MemoryAccessRequest {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        if let Some(member) = self.structured_store_member {
            encoder.tag("structured-store-member")?;
            encoder.u16(member.index)?;
            encoder.u16(member.count)?;
        }
        if let Some(destinations) = self.aarch64_structured_load_destinations {
            encoder.tag("aarch64-structured-load-destinations")?;
            destinations.first.encode_canonical(encoder)?;
            encoder.u8(destinations.count)?;
        }
        if let Some(access) = self.aarch64_asimd_access {
            encoder.tag("aarch64-asimd-access")?;
            encoder.bool(access.tagchecked)?;
            encoder.bool(access.pan_applies)?;
            if let Some(offset) = access.structured_offset_bytes {
                encoder.tag("aarch64-asimd-structured-offset-bytes")?;
                encoder.u8(offset)?;
            }
        }
        if self.aarch64_load_barrier_read_excluded {
            encoder.tag("aarch64-load-barrier-read-excluded")?;
        }
        if self.aarch64_non_temporal_pair_read {
            encoder.tag("aarch64-non-temporal-pair-read")?;
        }
        // Ordinary requests retain their revision-2 encoding, whose permission
        // policy was implicitly current-context. Non-current policies use a
        // new, disjoint leading tag so older readers reject them rather than
        // interpreting them as an ordinary address-space request.
        if self.privilege != crate::MemoryPrivilegePolicy::Current {
            encoder.tag("memory-access-with-privilege")?;
            self.privilege.encode_canonical(encoder)?;
        }
        self.address_space.encode_canonical(encoder)?;
        self.space_resolution.encode_canonical(encoder)?;
        encoder.u16(self.address_width_bits)?;
        encoder.u16(self.data_width_bits)?;
        self.addressable_unit.encode_canonical(encoder)?;
        self.endian.encode_canonical(encoder)?;
        self.transfer_mask.encode_canonical(encoder)?;
        self.alignment.encode_canonical(encoder)?;
        self.guard.encode_canonical(encoder)?;
        self.class.encode_canonical(encoder)?;
        self.volatility.encode_canonical(encoder)?;
        self.may_fault.encode_canonical(encoder)?;
        self.ordering.encode_canonical(encoder)?;
        self.atomicity.encode_canonical(encoder)?;
        self.reservation.encode_canonical(encoder)
    }
}

canonical_unit_enum!(crate::OpaqueReasonCode, "opaque reason", {
    crate::OpaqueReasonCode::LegacyAdapter => "legacy-adapter",
    crate::OpaqueReasonCode::MissingSemanticModel => "missing-semantic-model",
    crate::OpaqueReasonCode::BackendFallback => "backend-fallback",
    crate::OpaqueReasonCode::ArchitectureIntrinsic => "architecture-intrinsic",
    crate::OpaqueReasonCode::ExternalEnvironment => "external-environment",
    crate::OpaqueReasonCode::ImplementationDefined => "implementation-defined",
    crate::OpaqueReasonCode::PatternOpaque => "pattern-opaque",
});

impl CanonicalEncode for crate::OpaqueIntrinsicIdentity {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(&self.name)?;
        encoder.u32(self.revision)
    }
}

impl CanonicalEncode for crate::OpaqueInputRole {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Value => encoder.tag("value"),
            Self::Address => encoder.tag("address"),
            Self::Predicate => encoder.tag("predicate"),
            Self::MemoryData => encoder.tag("memory-data"),
            Self::ControlTarget => encoder.tag("control-target"),
            Self::ArchitectureState => encoder.tag("architecture-state"),
            Self::StateSelector => encoder.tag("state-selector"),
            Self::RoundingControl => encoder.tag("rounding-control"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            _ => Err(CanonicalError::UnsupportedVariant("opaque input role")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueBitWidth {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Exact(bits) => {
                encoder.tag("exact")?;
                encoder.u16(*bits)
            }
            Self::Range { min, max } => {
                encoder.tag("range")?;
                encoder.u16(*min)?;
                encoder.u16(*max)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("opaque bit width")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueInput {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.width.encode_canonical(encoder)?;
        self.role.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueOutputRole {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Value => encoder.tag("value"),
            Self::Status => encoder.tag("status"),
            Self::Predicate => encoder.tag("predicate"),
            Self::ControlTarget => encoder.tag("control-target"),
            Self::ArchitectureState => encoder.tag("architecture-state"),
            Self::Custom(value) => {
                encoder.tag("custom")?;
                encoder.u16(*value)
            }
            _ => Err(CanonicalError::UnsupportedVariant("opaque output role")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueOutputState {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Defined => encoder.tag("defined"),
            Self::Undefined => encoder.tag("undefined"),
            Self::Choice { kind, scope } => {
                encoder.tag("choice")?;
                kind.encode_canonical(encoder)?;
                scope.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("opaque output state")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueOutput {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.u16(self.bits)?;
        self.role.encode_canonical(encoder)?;
        self.state.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueValueRef {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Input(index) => {
                encoder.tag("input")?;
                encoder.u16(*index)
            }
            Self::Output(index) => {
                encoder.tag("output")?;
                encoder.u16(*index)
            }
        }
    }
}

impl CanonicalEncode for crate::OpaqueRegisterTarget {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Slice(reg) => {
                encoder.tag("slice")?;
                reg.encode_canonical(encoder)
            }
            Self::Flag(reg) => {
                encoder.tag("flag")?;
                reg.encode_canonical(encoder)
            }
            Self::Storage(reg) => {
                encoder.tag("storage")?;
                reg.encode_canonical(encoder)
            }
            Self::AllRegisters => encoder.tag("all-registers"),
            Self::AllFlags => encoder.tag("all-flags"),
            Self::AllArchitecturalState => encoder.tag("all-architectural-state"),
            _ => Err(CanonicalError::UnsupportedVariant("opaque register target")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueRegisterEffectKind {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Read => encoder.tag("read"),
            Self::Write { value, policy } => {
                encoder.tag("write")?;
                value.encode_canonical(encoder)?;
                policy.encode_canonical(encoder)
            }
            Self::Preserved => encoder.tag("preserved"),
            Self::Undefined => encoder.tag("undefined"),
            Self::ConservativeClobber => encoder.tag("conservative-clobber"),
            _ => Err(CanonicalError::UnsupportedVariant("opaque register effect")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueRegisterEffect {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.target.encode_canonical(encoder)?;
        self.effect.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueAddressSpace {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Exact(space) => {
                encoder.tag("exact")?;
                space.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("opaque address space")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueMemoryEvent {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.kind.encode_canonical(encoder)?;
        encoder.option(self.address.as_ref())?;
        self.data.encode_canonical(encoder)?;
        encoder.option(self.result.as_ref())?;
        self.address_space.encode_canonical(encoder)?;
        self.address_width.encode_canonical(encoder)?;
        self.data_width.encode_canonical(encoder)?;
        self.endian.encode_canonical(encoder)?;
        self.class.encode_canonical(encoder)?;
        self.volatility.encode_canonical(encoder)?;
        self.ordering.encode_canonical(encoder)?;
        self.atomicity.encode_canonical(encoder)?;
        self.may_fault.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueMemoryBehavior {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::Events(events) => {
                encoder.tag("events")?;
                events.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("opaque memory behavior")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueFaultKind {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(&self.name)?;
        self.trigger.encode_canonical(encoder)?;
        self.class.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueFault {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.kind.encode_canonical(encoder)?;
        encoder.option(self.condition.as_ref())
    }
}

impl CanonicalEncode for crate::OpaqueFaultBehavior {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::May(faults) => {
                encoder.tag("may")?;
                faults.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant("opaque fault behavior")),
        }
    }
}

impl CanonicalEncode for crate::ModeSwitch {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Same => encoder.tag("same"),
            Self::To(mode) => {
                encoder.tag("to")?;
                mode.encode_canonical(encoder)
            }
            Self::AddressBit { bit, set, clear } => {
                encoder.tag("address-bit")?;
                encoder.u8(*bit)?;
                set.encode_canonical(encoder)?;
                clear.encode_canonical(encoder)
            }
            Self::Dynamic => encoder.tag("dynamic"),
            _ => Err(CanonicalError::UnsupportedVariant("mode switch")),
        }
    }
}

impl CanonicalEncode for crate::OpaqueControlBehavior {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::FallThrough => encoder.tag("fallthrough"),
            Self::NoReturn => encoder.tag("no-return"),
            Self::DirectJump { target, mode } => {
                encoder.tag("direct-jump")?;
                encoder.u64(*target)?;
                mode.encode_canonical(encoder)
            }
            Self::IndirectJump { target, mode } => {
                encoder.tag("indirect-jump")?;
                target.encode_canonical(encoder)?;
                mode.encode_canonical(encoder)
            }
            Self::DirectCall {
                target,
                return_to,
                mode,
            } => {
                encoder.tag("direct-call")?;
                encoder.u64(*target)?;
                encoder.u64(*return_to)?;
                mode.encode_canonical(encoder)
            }
            Self::IndirectCall {
                target,
                return_to,
                mode,
            } => {
                encoder.tag("indirect-call")?;
                target.encode_canonical(encoder)?;
                encoder.u64(*return_to)?;
                mode.encode_canonical(encoder)
            }
            Self::Return { target } => {
                encoder.tag("return")?;
                encoder.option(target.as_ref())
            }
            Self::Unknown => encoder.tag("unknown"),
            _ => Err(CanonicalError::UnsupportedVariant(
                "opaque control behavior",
            )),
        }
    }
}

impl CanonicalEncode for crate::OpaqueChoice {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.value.encode_canonical(encoder)?;
        self.kind.encode_canonical(encoder)?;
        self.scope.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueIntrinsic {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.identity.encode_canonical(encoder)?;
        self.reason.encode_canonical(encoder)?;
        self.inputs.encode_canonical(encoder)?;
        self.outputs.encode_canonical(encoder)?;
        self.registers.encode_canonical(encoder)?;
        self.memory.encode_canonical(encoder)?;
        self.faults.encode_canonical(encoder)?;
        self.control.encode_canonical(encoder)?;
        self.choices.encode_canonical(encoder)?;
        encoder.bool(self.volatile)?;
        self.fidelity.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::ImmExprRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        use crate::ImmExprRef as I;
        let unary =
            |encoder: &mut CanonicalEncoder, tag: &'static str, value: &crate::ImmExprRef<'_>| {
                encoder.tag(tag)?;
                value.encode_canonical(encoder)
            };
        let binary = |encoder: &mut CanonicalEncoder,
                      tag: &'static str,
                      left: &crate::ImmExprRef<'_>,
                      right: &crate::ImmExprRef<'_>| {
            encoder.tag(tag)?;
            left.encode_canonical(encoder)?;
            right.encode_canonical(encoder)
        };
        match self {
            I::Lit(value) => {
                encoder.tag("literal")?;
                encoder.i64(*value)
            }
            I::DstWidth => encoder.tag("destination-width"),
            I::DstWidthX2 => encoder.tag("destination-width-x2"),
            I::HalfDst => encoder.tag("half-destination-width"),
            I::OperandWidth(index) => tagged_u8(encoder, "operand-width", *index),
            I::ImmOfOperand(index) => tagged_u8(encoder, "operand-immediate", *index),
            I::SystemRegisterSelectorOfOperand(index) => {
                tagged_u8(encoder, "operand-system-register-selector", *index)
            }
            I::OperandRegNum(index) => tagged_u8(encoder, "operand-register-number", *index),
            I::ElemBits => encoder.tag("element-bits"),
            I::LaneCount => encoder.tag("lane-count"),
            I::OperandLane(index) => tagged_u8(encoder, "operand-lane", *index),
            I::OperandLaneBits(index) => tagged_u8(encoder, "operand-lane-bits", *index),
            I::OperandShift(index) => tagged_u8(encoder, "operand-shift", *index),
            I::MemScale(index) => tagged_u8(encoder, "memory-scale", *index),
            I::MemDisp(index) => tagged_u8(encoder, "memory-displacement", *index),
            I::MemIndexWidth(index) => tagged_u8(encoder, "memory-index-width", *index),
            I::Lane => encoder.tag("lane"),
            I::InsnAddr => encoder.tag("instruction-address"),
            I::NextAddr => encoder.tag("next-instruction-address"),
            I::EntryNarrowBits => encoder.tag("entry-narrow-bits"),
            I::StackWidth => encoder.tag("stack-width"),
            I::AddrWidth => encoder.tag("address-width"),
            I::AddressSize => encoder.tag("address-size"),
            I::Add(left, right) => binary(encoder, "add", left, right),
            I::Sub(left, right) => binary(encoder, "sub", left, right),
            I::Mul(left, right) => binary(encoder, "mul", left, right),
            I::Shl(left, right) => binary(encoder, "shl", left, right),
            I::Shr(left, right) => binary(encoder, "shr", left, right),
            I::And(left, right) => binary(encoder, "and", left, right),
            I::Xor(left, right) => binary(encoder, "xor", left, right),
            I::Div(left, right) => binary(encoder, "div", left, right),
            I::Mask(value) => unary(encoder, "mask", value),
            I::EmbeddedRounding => encoder.tag("embedded-rounding"),
            I::OperandRegisterShiftAmount(index) => {
                tagged_u8(encoder, "operand-register-shift-amount", *index)
            }
            I::OperandRegisterExtendAmount(index) => {
                tagged_u8(encoder, "operand-register-extend-amount", *index)
            }
            I::InsnWord => encoder.tag("instruction-word"),
            I::GuestAddrWidth => encoder.tag("guest-address-width"),
            I::X86FpuOpcode => encoder.tag("x86-fpu-opcode"),
            I::MemSegment(index) => tagged_u8(encoder, "memory-segment", *index),
            I::OuterLane(depth) => tagged_u8(encoder, "outer-lane", *depth),
            I::OperandVectorWidth(index) => tagged_u8(encoder, "operand-vector-width", *index),
        }
    }
}

fn tagged_u8(
    encoder: &mut CanonicalEncoder,
    tag: &'static str,
    value: u8,
) -> Result<(), CanonicalError> {
    encoder.tag(tag)?;
    encoder.u8(value)
}

impl CanonicalEncode for crate::RegRef {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Named(reg) => {
                encoder.tag("named")?;
                reg.encode_canonical(encoder)
            }
            Self::Indexed {
                base,
                index,
                count,
                index_bits,
            } => {
                encoder.tag("indexed")?;
                base.encode_canonical(encoder)?;
                encoder.u16(*index)?;
                encoder.u16(*count)?;
                encoder.u16(*index_bits)
            }
            Self::DecodedOperand {
                operand,
                parent_bits,
                extension,
            } => {
                encoder.tag("decoded-operand")?;
                encoder.u8(*operand)?;
                encoder.u16(*parent_bits)?;
                encoder.tag(match extension {
                    crate::FormRegisterWriteExtension::Preserve => "preserve",
                    crate::FormRegisterWriteExtension::ZeroExtend => "zero-extend",
                    crate::FormRegisterWriteExtension::SignExtend => "sign-extend",
                })
            }
            Self::StackPointer => encoder.tag("stack-pointer"),
            Self::RebasedOperand {
                operand,
                base,
                from_cid,
                count,
                xor,
            } => {
                encoder.tag("rebased-operand")?;
                encoder.u8(*operand)?;
                base.encode_canonical(encoder)?;
                encoder.u32(*from_cid)?;
                encoder.u16(*count)?;
                encoder.u16(*xor)
            }
            Self::Raw(reg) => {
                encoder.tag("raw")?;
                reg.encode_canonical(encoder)
            }
            _ => Err(CanonicalError::UnsupportedVariant("program register")),
        }
    }
}

canonical_unit_enum!(crate::Cond, "condition", {
    crate::Cond::Eq => "eq",
    crate::Cond::Ne => "ne",
    crate::Cond::ULt => "unsigned-lt",
    crate::Cond::UGe => "unsigned-ge",
    crate::Cond::ULe => "unsigned-le",
    crate::Cond::UGt => "unsigned-gt",
    crate::Cond::SLt => "signed-lt",
    crate::Cond::SGe => "signed-ge",
    crate::Cond::SLe => "signed-le",
    crate::Cond::SGt => "signed-gt",
    crate::Cond::Neg => "negative",
    crate::Cond::Pos => "non-negative",
    crate::Cond::Ovf => "overflow",
    crate::Cond::NoOvf => "no-overflow",
    crate::Cond::ParityEven => "parity-even",
    crate::Cond::ParityOdd => "parity-odd",
    crate::Cond::Always => "always",
});

impl CanonicalEncode for crate::CondSrc {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Lit(cond) => {
                encoder.tag("literal")?;
                cond.encode_canonical(encoder)
            }
            Self::InsnPredicate => encoder.tag("instruction-predicate"),
            Self::Operand(index) => tagged_u8(encoder, "operand", *index),
        }
    }
}

impl CanonicalEncode for crate::BuildPred {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        use crate::BuildPred as P;
        match self {
            P::DstWidthEq(value) => tagged_u16(encoder, "destination-width-eq", *value),
            P::ElemBitsEq(value) => tagged_u16(encoder, "element-width-eq", *value),
            P::DstWidthNe(value) => tagged_u16(encoder, "destination-width-ne", *value),
            P::DstWidthGe(value) => tagged_u16(encoder, "destination-width-ge", *value),
            P::DstWidthLe(value) => tagged_u16(encoder, "destination-width-le", *value),
            P::OperandIsMemory(index) => tagged_u8(encoder, "operand-is-memory", *index),
            P::OperandIsImmediate(index) => tagged_u8(encoder, "operand-is-immediate", *index),
            P::OperandIsSystemRegister(index) => {
                tagged_u8(encoder, "operand-is-system-register", *index)
            }
            P::OperandImmZero(index) => tagged_u8(encoder, "operand-immediate-zero", *index),
            P::OperandImmBit { op, bit } => {
                encoder.tag("operand-immediate-bit")?;
                encoder.u8(*op)?;
                encoder.u16(*bit)
            }
            P::OperandIsRegister(index) => tagged_u8(encoder, "operand-is-register", *index),
            P::OperandHasWriteback(index) => tagged_u8(encoder, "operand-has-writeback", *index),
            P::OperandsSameRegister { left, right } => {
                encoder.tag("operands-same-register")?;
                encoder.u8(*left)?;
                encoder.u8(*right)
            }
            P::OperandRegisterIs { op, id } => {
                encoder.tag("operand-register-is")?;
                encoder.u8(*op)?;
                id.encode_canonical(encoder)
            }
            P::MemoryBaseIs { op, id } => {
                encoder.tag("memory-base-is")?;
                encoder.u8(*op)?;
                id.encode_canonical(encoder)
            }
            P::OperandRegisterInRange { op, first, count } => {
                encoder.tag("operand-register-in-range")?;
                encoder.u8(*op)?;
                first.encode_canonical(encoder)?;
                encoder.u32(*count)
            }
            P::WritebackOverlapsRegister { register, memory } => {
                encoder.tag("writeback-overlaps-register")?;
                encoder.u8(*register)?;
                encoder.u8(*memory)
            }
            P::OperandWidthGe { op, n } => {
                encoder.tag("operand-width-ge")?;
                encoder.u8(*op)?;
                encoder.u16(*n)
            }
            P::OperandCountGe(value) => tagged_u8(encoder, "operand-count-ge", *value),
            P::HasPredicate => encoder.tag("has-predicate"),
            P::HasRepPrefix => encoder.tag("has-repeat-prefix"),
            P::HasRepNePrefix => encoder.tag("has-repeat-not-equal-prefix"),
            P::IsVector => encoder.tag("is-vector"),
            P::LaneEven => encoder.tag("lane-even"),
            P::OperandHasLane(index) => tagged_u8(encoder, "operand-has-lane", *index),
            P::HasBroadcast => encoder.tag("has-broadcast"),
            P::HasEmbeddedRounding => encoder.tag("has-embedded-rounding"),
            P::SuppressAllExceptions => encoder.tag("suppress-all-exceptions"),
            P::MaskZeroing => encoder.tag("mask-zeroing"),
            P::HasWriteMask => encoder.tag("has-write-mask"),
            P::LongMode => encoder.tag("long-mode"),
            P::LegacyMode16 => encoder.tag("legacy-mode-16"),
            P::PredicateIs(cond) => {
                encoder.tag("predicate-is")?;
                cond.encode_canonical(encoder)
            }
            P::Mvex(pred) => {
                encoder.tag("mvex")?;
                match pred {
                    crate::MvexPred::Transform(transform) => {
                        encoder.tag("transform")?;
                        encoder.tag(match transform {
                            crate::MvexTransform::SwizzleCdab => "swizzle-cdab",
                            crate::MvexTransform::SwizzleBadc => "swizzle-badc",
                            crate::MvexTransform::SwizzleDacb => "swizzle-dacb",
                            crate::MvexTransform::SwizzleAaaa => "swizzle-aaaa",
                            crate::MvexTransform::SwizzleBbbb => "swizzle-bbbb",
                            crate::MvexTransform::SwizzleCccc => "swizzle-cccc",
                            crate::MvexTransform::SwizzleDddd => "swizzle-dddd",
                            crate::MvexTransform::Broadcast1 => "broadcast-1",
                            crate::MvexTransform::Broadcast4 => "broadcast-4",
                            crate::MvexTransform::Float16 => "float16",
                            crate::MvexTransform::Uint8 => "uint8",
                            crate::MvexTransform::Sint8 => "sint8",
                            crate::MvexTransform::Uint16 => "uint16",
                            crate::MvexTransform::Sint16 => "sint16",
                        })
                    }
                    crate::MvexPred::EvictionHint => encoder.tag("eviction-hint"),
                    crate::MvexPred::SuppressAllExceptions => {
                        encoder.tag("suppress-all-exceptions")
                    }
                }
            }
            P::EntryCarryIn => encoder.tag("entry-carry-in"),
            P::EntryIsExtend => encoder.tag("entry-is-extend"),
            P::EntryHasNarrow => encoder.tag("entry-has-narrow"),
            P::OperandRegisterShiftIs { op, kind } => {
                encoder.tag("operand-register-shift-is")?;
                encoder.u8(*op)?;
                kind.encode_canonical(encoder)
            }
            P::OperandRegisterExtendIs { op, kind } => {
                encoder.tag("operand-register-extend-is")?;
                encoder.u8(*op)?;
                kind.encode_canonical(encoder)
            } // Deliberately exhaustive: a predicate added without a reviewed tag
              // must be a compile error here, not a runtime `UnsupportedVariant`
              // on the encoding path. `BuildPred` is `#[non_exhaustive]` only for
              // downstream crates, so no wildcard is needed to match it here.
        }
    }
}

impl CanonicalEncode for crate::RegisterShiftKind {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.tag(match self {
            Self::Lsl => "lsl",
            Self::Lsr => "lsr",
            Self::Asr => "asr",
            Self::Ror => "ror",
        })
    }
}

impl CanonicalEncode for crate::RegisterExtendKind {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.tag(match self {
            Self::Uxtb => "uxtb",
            Self::Uxth => "uxth",
            Self::Uxtw => "uxtw",
            Self::Uxtx => "uxtx",
            Self::Sxtb => "sxtb",
            Self::Sxth => "sxth",
            Self::Sxtw => "sxtw",
            Self::Sxtx => "sxtx",
        })
    }
}

impl CanonicalEncode for crate::Segment {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.tag(match self {
            Self::Es => "es",
            Self::Cs => "cs",
            Self::Ss => "ss",
            Self::Ds => "ds",
            Self::Fs => "fs",
            Self::Gs => "gs",
        })
    }
}

impl CanonicalEncode for crate::SegmentAccess {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.tag(match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::ReadOrExecute => "read-or-execute",
        })
    }
}

impl CanonicalEncode for crate::ProgramFidelity {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Exact {
                error_codes,
                reasons,
            } => {
                encoder.tag("exact")?;
                encoder.bool(*error_codes)?;
                // Appended only when authored, so the plain declarations keep
                // their encoding.
                if reasons.is_empty() {
                    Ok(())
                } else {
                    encoder.tag("reasons")?;
                    reasons.encode_canonical(encoder)
                }
            }
            Self::Fixed(fidelity) => {
                encoder.tag("fixed")?;
                fidelity.encode_canonical(encoder)
            }
        }
    }
}

fn tagged_u16(
    encoder: &mut CanonicalEncoder,
    tag: &'static str,
    value: u16,
) -> Result<(), CanonicalError> {
    encoder.tag(tag)?;
    encoder.u16(value)
}

canonical_unit_enum!(crate::RoundMode, "rounding mode", {
    crate::RoundMode::Dynamic => "dynamic",
    crate::RoundMode::NearestAway => "nearest-away",
    crate::RoundMode::Nearest => "nearest",
    crate::RoundMode::Zero => "toward-zero",
    crate::RoundMode::Up => "toward-positive-infinity",
    crate::RoundMode::Down => "toward-negative-infinity",
    crate::RoundMode::Odd => "to-odd",
});

impl CanonicalEncode for crate::FpUnOp {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Sqrt => encoder.tag("sqrt"),
            Self::Neg => encoder.tag("neg"),
            Self::Abs => encoder.tag("abs"),
            Self::Round(mode) => {
                encoder.tag("round")?;
                mode.encode_canonical(encoder)
            }
            Self::Sin => encoder.tag("sin"),
            Self::Cos => encoder.tag("cos"),
            Self::Tan => encoder.tag("tan"),
            Self::Exp2M1 => encoder.tag("exp2m1"),
        }
    }
}

canonical_unit_enum!(crate::FpCmp, "floating-point comparison", {
    crate::FpCmp::Oeq => "ordered-eq",
    crate::FpCmp::One => "ordered-ne",
    crate::FpCmp::Olt => "ordered-lt",
    crate::FpCmp::Ole => "ordered-le",
    crate::FpCmp::Ogt => "ordered-gt",
    crate::FpCmp::Oge => "ordered-ge",
    crate::FpCmp::Ord => "ordered",
    crate::FpCmp::Uno => "unordered",
    crate::FpCmp::Ueq => "unordered-or-eq",
    crate::FpCmp::Une => "unordered-or-ne",
});

canonical_unit_enum!(crate::ReduceKind, "vector reduction", {
    crate::ReduceKind::Add => "add",
    crate::ReduceKind::SMax => "signed-max",
    crate::ReduceKind::UMax => "unsigned-max",
    crate::ReduceKind::SMin => "signed-min",
    crate::ReduceKind::UMin => "unsigned-min",
});

canonical_unit_enum!(crate::Flag, "architectural flag", {
    crate::Flag::Zero => "zero",
    crate::Flag::Sign => "sign",
    crate::Flag::Carry => "carry",
    crate::Flag::Overflow => "overflow",
    crate::Flag::Parity => "parity",
    crate::Flag::AuxCarry => "aux-carry",
});

canonical_unit_enum!(crate::ArithKind, "arithmetic flag kind", {
    crate::ArithKind::Add => "add",
    crate::ArithKind::Sub => "sub",
    crate::ArithKind::AddKeepCarry => "add-keep-carry",
    crate::ArithKind::SubKeepCarry => "sub-keep-carry",
    crate::ArithKind::AddCarry => "add-carry",
    crate::ArithKind::SubBorrow => "sub-borrow",
    crate::ArithKind::Logic => "logic",
    crate::ArithKind::Other => "other",
});

canonical_unit_enum!(crate::FlagBehavior, "flag behavior", {
    crate::FlagBehavior::None => "none",
    crate::FlagBehavior::Add => "add",
    crate::FlagBehavior::Sub => "sub",
    crate::FlagBehavior::Logic => "logic",
});

impl CanonicalEncode for crate::TargetSpecRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Direct(target) => {
                encoder.tag("direct")?;
                target.encode_canonical(encoder)
            }
            Self::Indirect(slot) => {
                encoder.tag("indirect")?;
                encoder.u16(*slot)
            }
            Self::DirectMode(target, mode) => {
                encoder.tag("direct-mode")?;
                target.encode_canonical(encoder)?;
                mode.encode_canonical(encoder)
            }
            Self::IndirectMode(slot, mode) => {
                encoder.tag("indirect-mode")?;
                encoder.u16(*slot)?;
                mode.encode_canonical(encoder)
            }
            _ => Err(CanonicalError::UnsupportedVariant("program target")),
        }
    }
}

impl CanonicalEncode for crate::ControlCaseSpecRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        let value = self
            .materialize(&crate::ResourceLimits::STANDARD)
            .map_err(|_| CanonicalError::UnsupportedVariant("invalid switch case"))?;
        encoder.u16(value.bits())?;
        encode_limbs(encoder, value.limbs())?;
        self.target().encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::TrapPayloadSpec {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::Implicit { role, value, bits } => {
                encoder.tag("implicit")?;
                role.encode_canonical(encoder)?;
                encoder.u64(*value)?;
                encoder.u16(*bits)
            }
            Self::EncodedOperand {
                role,
                operand,
                bits,
            } => {
                encoder.tag("encoded-operand")?;
                role.encode_canonical(encoder)?;
                encoder.u8(*operand)?;
                encoder.u16(*bits)
            }
            _ => Err(CanonicalError::UnsupportedVariant("trap payload spec")),
        }
    }
}

impl CanonicalEncode for crate::RoundSrc {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Static(mode) => {
                encoder.tag("static")?;
                mode.encode_canonical(encoder)
            }
            Self::ControlReg(reg) => {
                encoder.tag("control-register")?;
                reg.encode_canonical(encoder)
            }
            Self::Operand(index) => tagged_u8(encoder, "operand", *index),
            Self::Embedded => encoder.tag("embedded"),
            Self::EmbeddedWithControlReg(reg) => {
                encoder.tag("embedded-control-register")?;
                reg.encode_canonical(encoder)
            }
        }
    }
}

impl CanonicalEncode for crate::MemoryOrderingSource {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Explicit(ordering) => {
                encoder.tag("explicit")?;
                ordering.encode_canonical(encoder)
            }
            Self::Instruction => encoder.tag("instruction"),
        }
    }
}

impl CanonicalEncode for crate::vm::MemoryContractSpec {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        if self.privilege != crate::MemoryPrivilegePolicy::Current {
            encoder.tag("memory-contract-with-privilege")?;
            self.privilege.encode_canonical(encoder)?;
        }
        self.space.encode_canonical(encoder)?;
        self.volatility.encode_canonical(encoder)?;
        self.ordering.encode_canonical(encoder)?;
        self.atomicity.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::AtomicEventSpec {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        if self.privilege != crate::MemoryPrivilegePolicy::Current {
            encoder.tag("atomic-event-with-privilege")?;
            self.privilege.encode_canonical(encoder)?;
        }
        encoder.u8(self.memory_operand)?;
        self.ordering.encode_canonical(encoder)?;
        self.access.encode_canonical(encoder)?;
        self.reservation.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::CompareExchangeFailureOrderingSource {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Explicit(ordering) => {
                encoder.tag("explicit")?;
                ordering.encode_canonical(encoder)
            }
            Self::Instruction => encoder.tag("instruction"),
        }
    }
}

impl CanonicalEncode for crate::FenceSpec {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Explicit(request) => {
                encoder.tag("explicit")?;
                request.encode_canonical(encoder)
            }
            Self::Instruction { fallback } => {
                encoder.tag("instruction")?;
                fallback.encode_canonical(encoder)
            }
        }
    }
}

impl CanonicalEncode for crate::OpaqueOutputContract {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.role.encode_canonical(encoder)?;
        self.state.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueMemoryEventRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.kind.encode_canonical(encoder)?;
        encoder.option(self.address.as_ref())?;
        self.data.encode_canonical(encoder)?;
        encoder.option(self.result.as_ref())?;
        self.address_space.encode_canonical(encoder)?;
        self.address_width.encode_canonical(encoder)?;
        self.data_width.encode_canonical(encoder)?;
        self.endian.encode_canonical(encoder)?;
        self.class.encode_canonical(encoder)?;
        self.volatility.encode_canonical(encoder)?;
        self.ordering.encode_canonical(encoder)?;
        self.atomicity.encode_canonical(encoder)?;
        self.may_fault.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueMemoryBehaviorRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::Events(events) => {
                encoder.tag("events")?;
                events.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
        }
    }
}

impl CanonicalEncode for crate::OpaqueFaultKindRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(self.name)?;
        self.trigger.encode_canonical(encoder)?;
        self.class.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueFaultRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.kind.encode_canonical(encoder)?;
        encoder.option(self.condition.as_ref())
    }
}

impl CanonicalEncode for crate::OpaqueFaultBehaviorRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::May(faults) => {
                encoder.tag("may")?;
                faults.encode_canonical(encoder)
            }
            Self::Unknown => encoder.tag("unknown"),
        }
    }
}

impl CanonicalEncode for crate::OpaqueIntrinsicIdentityRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(self.name)?;
        encoder.u32(self.revision)
    }
}

impl CanonicalEncode for crate::OpaqueIntrinsicSpecRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.identity.encode_canonical(encoder)?;
        self.reason.encode_canonical(encoder)?;
        self.default_input_role.encode_canonical(encoder)?;
        self.input_roles.encode_canonical(encoder)?;
        self.default_output.encode_canonical(encoder)?;
        self.outputs.encode_canonical(encoder)?;
        self.registers.encode_canonical(encoder)?;
        self.memory.encode_canonical(encoder)?;
        self.faults.encode_canonical(encoder)?;
        self.control.encode_canonical(encoder)?;
        self.choices.encode_canonical(encoder)?;
        encoder.bool(self.volatile)?;
        self.fidelity.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueIntrinsicSpec {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.identity.encode_canonical(encoder)?;
        self.reason.encode_canonical(encoder)?;
        self.default_input_role.encode_canonical(encoder)?;
        self.input_roles.encode_canonical(encoder)?;
        self.default_output.encode_canonical(encoder)?;
        self.outputs.encode_canonical(encoder)?;
        self.registers.encode_canonical(encoder)?;
        self.memory.encode_canonical(encoder)?;
        self.faults.encode_canonical(encoder)?;
        self.control.encode_canonical(encoder)?;
        self.choices.encode_canonical(encoder)?;
        encoder.bool(self.volatile)?;
        self.fidelity.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::OpaqueIntrinsicTemplateRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Borrowed(spec) => spec.encode_canonical(encoder),
            Self::Owned(spec) => spec.encode_canonical(encoder),
        }
    }
}

impl CanonicalEncode for crate::EffectSpecRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::FallThrough => encoder.tag("fallthrough"),
            Self::Trap { kind, payload } => {
                encoder.tag("trap")?;
                kind.encode_canonical(encoder)?;
                payload.encode_canonical(encoder)
            }
            Self::ConditionalTrap {
                cond,
                kind,
                payload,
            } => {
                encoder.tag("conditional-trap")?;
                encoder.u16(*cond)?;
                kind.encode_canonical(encoder)?;
                payload.encode_canonical(encoder)
            }
            Self::Jump(target) => {
                encoder.tag("jump")?;
                target.encode_canonical(encoder)
            }
            Self::Branch {
                cond,
                taken,
                delay_slots,
                annul,
            } => {
                encoder.tag("branch")?;
                encoder.u16(*cond)?;
                taken.encode_canonical(encoder)?;
                encoder.u8(*delay_slots)?;
                annul.encode_canonical(encoder)
            }
            Self::Call {
                target,
                link,
                timing,
            } => {
                encoder.tag("call")?;
                target.encode_canonical(encoder)?;
                encoder.u16(*link)?;
                timing.encode_canonical(encoder)
            }
            Self::Ret(target) => {
                encoder.tag("return")?;
                encoder.option(target.as_ref())
            }
            Self::RetMode(target, mode) => {
                encoder.tag("return-mode")?;
                encoder.u16(*target)?;
                mode.encode_canonical(encoder)
            }
            Self::Rep { cond, body, latch } => {
                encoder.tag("repeat")?;
                encoder.u16(*cond)?;
                body.encode_canonical(encoder)?;
                latch.encode_canonical(encoder)
            }
            Self::LoopLatch { cond } => {
                encoder.tag("loop-latch")?;
                encoder.u16(*cond)
            }
            Self::Switch {
                value,
                cases,
                default,
            } => {
                encoder.tag("switch")?;
                encoder.u16(*value)?;
                cases.encode_canonical(encoder)?;
                default.encode_canonical(encoder)
            }
            Self::Stop(reason) => {
                encoder.tag("stop")?;
                reason.encode_canonical(encoder)
            }
            Self::CallNextInstruction { target, timing } => {
                encoder.tag("call-next-instruction")?;
                target.encode_canonical(encoder)?;
                timing.encode_canonical(encoder)
            }
            _ => Err(CanonicalError::UnsupportedVariant("program control effect")),
        }
    }
}

canonical_unit_enum!(crate::Pattern, "semantic entry pattern", {
    crate::Pattern::BinaryRmw => "binary-rmw",
    crate::Pattern::Binary => "binary",
    crate::Pattern::Move => "move",
    crate::Pattern::Load => "load",
    crate::Pattern::LoadExtend => "load-extend",
    crate::Pattern::Store => "store",
    crate::Pattern::Compare => "compare",
    crate::Pattern::Test => "test",
    crate::Pattern::Unary => "unary",
    crate::Pattern::IncDec => "increment-decrement",
    crate::Pattern::CondSelect => "conditional-select",
    crate::Pattern::CondSet => "conditional-set",
    crate::Pattern::Lea => "effective-address",
    crate::Pattern::Xchg => "exchange",
    crate::Pattern::Multiply => "multiply",
    crate::Pattern::ShiftRmw => "shift-rmw",
    crate::Pattern::Push => "push",
    crate::Pattern::Pop => "pop",
    crate::Pattern::Nop => "nop",
    crate::Pattern::Opaque => "opaque",
    crate::Pattern::Native => "native",
});

impl CanonicalEncode for crate::OpKind {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::None => encoder.tag("none"),
            Self::Bin(op) => {
                encoder.tag("binary")?;
                op.encode_canonical(encoder)
            }
            Self::Un(op) => {
                encoder.tag("unary")?;
                op.encode_canonical(encoder)
            }
            Self::Fp(op) => {
                encoder.tag("floating-point")?;
                op.encode_canonical(encoder)
            }
            Self::Cmp(op) => {
                encoder.tag("compare")?;
                op.encode_canonical(encoder)
            }
            Self::Sext => encoder.tag("sign-extend"),
            Self::Zext => encoder.tag("zero-extend"),
            _ => Err(CanonicalError::UnsupportedVariant("semantic entry op")),
        }
    }
}

impl CanonicalEncode for crate::SemEntry {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(self.mnemonic)?;
        self.pattern.encode_canonical(encoder)?;
        self.op.encode_canonical(encoder)?;
        self.flags.encode_canonical(encoder)?;
        encoder.bool(self.atomic)?;
        encoder.bool(self.carry_in)?;
        encoder.u16(self.narrow_bits)?;
        self.clobbers.encode_canonical(encoder)?;
        self.fidelity.encode_canonical(encoder)?;
        self.recompilation.encode_canonical(encoder)?;
        // `entry.program` selects initial dispatch only. Repeat-body execution
        // consumes the remaining entry parameters and the explicitly encoded
        // body/latch programs; retaining the dispatch pointer would be both
        // behaviorally irrelevant and recursively cyclic.
        encoder.tag("dispatch-program-excluded")
    }
}

impl CanonicalEncode for crate::CompoundMemberRole {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Operation { index } => {
                encoder.tag("operation")?;
                encoder.u16(*index)
            }
            Self::MemoryAccess { index } => {
                encoder.tag("memory-access")?;
                encoder.u16(*index)
            }
            Self::Completion => encoder.tag("completion"),
            _ => Err(CanonicalError::UnsupportedVariant("compound member role")),
        }
    }
}

impl CanonicalEncode for crate::CompoundMemberSpec {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.role.encode_canonical(encoder)?;
        encoder.u32(self.first_op)?;
        encoder.u32(self.last_op)
    }
}

impl CanonicalEncode for crate::CompoundInstructionSpecRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.members.encode_canonical(encoder)
    }
}

impl CanonicalEncode for crate::SemProgramRef<'_> {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.nested(|encoder| {
            encoder.u16(self.n_slots)?;
            encoder.option(self.explicit_identity())?;
            encoder.u32(self.revision().get())?;
            encoder.option(self.compound_instruction().as_ref())?;
            self.ops.encode_canonical(encoder)?;
            // Appended only when declared, so undeclared programs keep their
            // historical encoding.
            if let Some(fidelity) = self.fidelity() {
                encoder.tag("fidelity")?;
                fidelity.encode_canonical(encoder)?;
            }
            if self.preserved_form() {
                encoder.tag("preserved-form")?;
            }
            Ok(())
        })
    }
}

macro_rules! canonical_fields {
    ($encoder:expr, $tag:expr $(, $field:expr)* $(,)?) => {{
        $encoder.tag($tag)?;
        $($field.encode_canonical($encoder)?;)*
        Ok(())
    }};
}

impl CanonicalEncode for crate::MicroOpRef<'_> {
    #[allow(clippy::too_many_lines)]
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        use crate::MicroOpRef as M;
        match self {
            M::ReadOp { dst, op, w } => canonical_fields!(encoder, "read-operand", dst, op, w),
            M::WriteOp { op, src } => canonical_fields!(encoder, "write-operand", op, src),
            M::WriteMasked {
                op,
                src,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "write-masked", op, src, elem_bits, lanes),
            M::ReadWriteMask { dst, w } => {
                canonical_fields!(encoder, "read-write-mask", dst, w)
            }
            M::WriteWriteMask { src, w } => {
                canonical_fields!(encoder, "write-write-mask", src, w)
            }
            M::EffAddr { dst, op } => canonical_fields!(encoder, "effective-address", dst, op),
            M::EffOffset { dst, op } => canonical_fields!(encoder, "effective-offset", dst, op),
            M::ApplyWriteback { op } => canonical_fields!(encoder, "apply-writeback", op),
            M::MemBase { dst, op } => canonical_fields!(encoder, "memory-base", dst, op),
            M::MemIndex { dst, op } => canonical_fields!(encoder, "memory-index", dst, op),
            M::Const { dst, val, w } => canonical_fields!(encoder, "const", dst, val, w),
            M::Choice { dst, w, request } => {
                canonical_fields!(encoder, "choice", dst, w, request)
            }
            M::ReadReg { dst, reg, w } => canonical_fields!(encoder, "read-register", dst, reg, w),
            M::WriteRegCond { reg, src, cond, w } => {
                canonical_fields!(encoder, "conditional-write-register", reg, src, cond, w)
            }
            M::ApplyWritebackCond { op, cond } => {
                canonical_fields!(encoder, "conditional-apply-writeback", op, cond)
            }
            M::WriteReg { reg, src, w } => {
                canonical_fields!(encoder, "write-register", reg, src, w)
            }
            M::ReadFlag { dst, flag } => canonical_fields!(encoder, "read-flag", dst, flag),
            M::WriteFlag { flag, src } => canonical_fields!(encoder, "write-flag", flag, src),
            M::BinOp { dst, op, a, b, w } => {
                canonical_fields!(encoder, "binary-op", dst, op, a, b, w)
            }
            M::UnOp { dst, op, a, w } => {
                canonical_fields!(encoder, "unary-op", dst, op, a, w)
            }
            M::Cmp { dst, op, a, b } => canonical_fields!(encoder, "compare", dst, op, a, b),
            M::Zext { dst, a, w } => canonical_fields!(encoder, "zero-extend", dst, a, w),
            M::Sext { dst, a, w } => canonical_fields!(encoder, "sign-extend", dst, a, w),
            M::Trunc { dst, a, w } => canonical_fields!(encoder, "truncate", dst, a, w),
            M::Snapshot { dst, a, w } => canonical_fields!(encoder, "snapshot", dst, a, w),
            M::Load { dst, addr, w } => canonical_fields!(encoder, "load", dst, addr, w),
            M::LoadCond { dst, addr, cond, w } => {
                canonical_fields!(encoder, "conditional-load", dst, addr, cond, w)
            }
            M::LoadTry {
                dst,
                fault,
                addr,
                cond,
                w,
            } => canonical_fields!(encoder, "fault-reporting-load", dst, fault, addr, cond, w),
            M::Store { addr, src } => canonical_fields!(encoder, "store", addr, src),
            M::LoadContract {
                dst,
                addr,
                w,
                contract,
            } => canonical_fields!(encoder, "load-contract", dst, addr, w, contract),
            M::StoreContract {
                addr,
                src,
                contract,
            } => canonical_fields!(encoder, "store-contract", addr, src, contract),
            M::LoadContractCond {
                dst,
                addr,
                cond,
                w,
                contract,
            } => canonical_fields!(
                encoder,
                "conditional-load-contract",
                dst,
                addr,
                cond,
                w,
                contract
            ),
            M::StoreContractCond {
                addr,
                src,
                cond,
                contract,
            } => canonical_fields!(
                encoder,
                "conditional-store-contract",
                addr,
                src,
                cond,
                contract
            ),
            M::StoreCond { addr, src, cond } => {
                canonical_fields!(encoder, "conditional-store", addr, src, cond)
            }
            M::ProbeWrite { addr, cond, w } => {
                canonical_fields!(encoder, "write-probe", addr, cond, w)
            }
            M::Select { dst, cond, a, b } => {
                canonical_fields!(encoder, "select", dst, cond, a, b)
            }
            M::FpBinOp { dst, op, a, b, w } => {
                canonical_fields!(encoder, "fp-binary-op", dst, op, a, b, w)
            }
            M::FpFma { dst, a, b, c, w } => {
                canonical_fields!(encoder, "fp-fma", dst, a, b, c, w)
            }
            M::VecFpBinOpEx {
                dst,
                status,
                op,
                a,
                b,
                elem_bits,
                lanes,
                round,
            } => canonical_fields!(
                encoder,
                "vector-fp-binary-ex",
                dst,
                status,
                op,
                a,
                b,
                elem_bits,
                lanes,
                round
            ),
            M::VecFpUnaryEx {
                dst,
                status,
                op,
                a,
                elem_bits,
                lanes,
                round,
            } => canonical_fields!(
                encoder,
                "vector-fp-unary-ex",
                dst,
                status,
                op,
                a,
                elem_bits,
                lanes,
                round
            ),
            M::VecFpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                elem_bits,
                lanes,
                round,
            } => canonical_fields!(
                encoder,
                "vector-fp-fma-ex",
                dst,
                status,
                a,
                b,
                c,
                elem_bits,
                lanes,
                round
            ),
            M::VecFpConvertEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                round,
            } => canonical_fields!(
                encoder,
                "vector-fp-convert-ex",
                dst,
                status,
                a,
                from,
                to,
                lanes,
                round
            ),
            M::VecFpToIntEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round,
            } => canonical_fields!(
                encoder,
                "vector-fp-to-int-ex",
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round
            ),
            M::VecIntToFpEx {
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round,
            } => canonical_fields!(
                encoder,
                "vector-int-to-fp-ex",
                dst,
                status,
                a,
                from,
                to,
                lanes,
                signed,
                round
            ),
            M::VecResize {
                dst,
                a,
                from,
                to,
                lanes,
                signed,
            } => canonical_fields!(encoder, "vector-resize", dst, a, from, to, lanes, signed),
            M::FunnelShift {
                dst,
                hi,
                lo,
                count,
                left,
                w,
            } => canonical_fields!(encoder, "funnel-shift", dst, hi, lo, count, left, w),
            M::VecFunnelShift {
                dst,
                hi,
                lo,
                count,
                left,
                elem_bits,
                lanes,
            } => canonical_fields!(
                encoder,
                "vector-funnel-shift",
                dst,
                hi,
                lo,
                count,
                left,
                elem_bits,
                lanes
            ),
            M::FpFmaEx {
                dst,
                status,
                a,
                b,
                c,
                w,
                round,
            } => canonical_fields!(encoder, "fp-fma-explicit", dst, status, a, b, c, w, round),
            M::FpBinOpEx {
                dst,
                status,
                op,
                a,
                b,
                w,
                round,
            } => canonical_fields!(
                encoder,
                "fp-binary-op-explicit",
                dst,
                status,
                op,
                a,
                b,
                w,
                round,
            ),
            M::AtomicRmw {
                dst,
                op,
                addr,
                val,
                w,
                event,
            } => canonical_fields!(encoder, "atomic-rmw", dst, op, addr, val, w, event),
            M::LoadExcl {
                dst,
                addr,
                w,
                event,
            } => canonical_fields!(encoder, "load-exclusive", dst, addr, w, event),
            M::StoreExcl {
                dst,
                addr,
                src,
                w,
                event,
            } => canonical_fields!(encoder, "store-exclusive", dst, addr, src, w, event),
            M::StoreExclCond {
                dst,
                addr,
                src,
                cond,
                w,
                event,
            } => {
                canonical_fields!(
                    encoder,
                    "guarded-store-exclusive",
                    dst,
                    addr,
                    src,
                    cond,
                    w,
                    event
                )
            }
            M::AtomicCmpxchg {
                old,
                ok,
                addr,
                expected,
                desired,
                w,
                event,
                failure_ordering,
                writeback_on_failure,
            } => canonical_fields!(
                encoder,
                if *writeback_on_failure {
                    "atomic-compare-exchange-writeback"
                } else {
                    "atomic-compare-exchange"
                },
                old,
                ok,
                addr,
                expected,
                desired,
                w,
                event,
                failure_ordering,
            ),
            M::Fence { request } => canonical_fields!(encoder, "fence", request),
            M::ClearReservation { reservation } => {
                canonical_fields!(encoder, "clear_reservation", reservation)
            }
            M::Transaction { model } => canonical_fields!(encoder, "transaction", model),
            M::Progress { model } => canonical_fields!(encoder, "progress", model),
            M::Commit => encoder.tag("commit"),
            M::FpUnary { dst, op, a, w } => {
                canonical_fields!(encoder, "fp-unary", dst, op, a, w)
            }
            M::FpUnaryEx {
                dst,
                status,
                op,
                a,
                w,
                round,
            } => canonical_fields!(encoder, "fp-unary-explicit", dst, status, op, a, w, round),
            M::FpConvert {
                dst,
                status,
                a,
                from,
                to,
            } => canonical_fields!(encoder, "fp-convert", dst, status, a, from, to),
            M::FpConvertEx {
                dst,
                status,
                a,
                from,
                to,
                round,
            } => canonical_fields!(
                encoder,
                "fp-convert-explicit",
                dst,
                status,
                a,
                from,
                to,
                round
            ),
            M::FpToIntEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => canonical_fields!(
                encoder,
                "fp-to-int-explicit",
                dst,
                status,
                a,
                to,
                signed,
                round
            ),
            M::FpToInt { dst, a, to, signed } => {
                canonical_fields!(encoder, "fp-to-int", dst, a, to, signed)
            }
            M::IntToFp { dst, a, to, signed } => {
                canonical_fields!(encoder, "int-to-fp", dst, a, to, signed)
            }
            M::IntToFpEx {
                dst,
                status,
                a,
                to,
                signed,
                round,
            } => canonical_fields!(
                encoder,
                "int-to-fp-explicit",
                dst,
                status,
                a,
                to,
                signed,
                round
            ),
            M::FpCompare {
                dst,
                status,
                pred,
                a,
                b,
                w,
            } => {
                canonical_fields!(encoder, "fp-compare", dst, status, pred, a, b, w)
            }
            M::VExtract {
                dst,
                vec,
                lane,
                elem_bits,
            } => canonical_fields!(encoder, "vector-extract", dst, vec, lane, elem_bits),
            M::VInsert {
                dst,
                vec,
                elem,
                lane,
            } => canonical_fields!(encoder, "vector-insert", dst, vec, elem, lane),
            M::VBroadcast {
                dst,
                scalar,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-broadcast", dst, scalar, elem_bits, lanes),
            M::VShuffle { dst, a, b, mask } => {
                canonical_fields!(encoder, "vector-shuffle", dst, a, b, mask)
            }
            M::Lut {
                dst,
                idx,
                table,
                elem_bits,
            } => canonical_fields!(encoder, "lookup-table", dst, idx, table, elem_bits),
            M::VecBinOp {
                dst,
                op,
                a,
                b,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-binary-op", dst, op, a, b, elem_bits, lanes),
            M::VecUnOp {
                dst,
                op,
                a,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-unary-op", dst, op, a, elem_bits, lanes),
            M::VecCompare {
                dst,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-compare", dst, pred, a, b, elem_bits, lanes),
            M::VecReduce {
                dst,
                kind,
                a,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-reduce", dst, kind, a, elem_bits, lanes),
            M::VecShiftVar {
                dst,
                a,
                count,
                signed,
                elem_bits,
                lanes,
            } => canonical_fields!(
                encoder,
                "vector-variable-shift",
                dst,
                a,
                count,
                signed,
                elem_bits,
                lanes,
            ),
            M::VecFpBinOp {
                dst,
                op,
                a,
                b,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-fp-binary", dst, op, a, b, elem_bits, lanes),
            M::VecFpUnary {
                dst,
                op,
                a,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-fp-unary", dst, op, a, elem_bits, lanes),
            M::VecIntToFp {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => canonical_fields!(
                encoder,
                "vector-int-to-fp",
                dst,
                a,
                elem_bits,
                lanes,
                signed
            ),
            M::VecFpToInt {
                dst,
                a,
                elem_bits,
                lanes,
                signed,
            } => canonical_fields!(
                encoder,
                "vector-fp-to-int",
                dst,
                a,
                elem_bits,
                lanes,
                signed
            ),
            M::VecFpCompare {
                dst,
                status,
                pred,
                a,
                b,
                elem_bits,
                lanes,
            } => canonical_fields!(
                encoder,
                "vector-fp-compare",
                dst,
                status,
                pred,
                a,
                b,
                elem_bits,
                lanes
            ),
            M::VecFpFma {
                dst,
                a,
                b,
                c,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "vector-fp-fma", dst, a, b, c, elem_bits, lanes),
            M::StructuredLoad {
                list,
                mem,
                interleave,
                replicate,
            } => canonical_fields!(encoder, "structured-load", list, mem, interleave, replicate),
            M::StructuredStore {
                list,
                mem,
                interleave,
            } => canonical_fields!(encoder, "structured-store", list, mem, interleave),
            M::VectorTableLookup {
                dst,
                table,
                indices,
                preserve_out_of_range,
            } => canonical_fields!(
                encoder,
                "vector-table-lookup",
                dst,
                table,
                indices,
                preserve_out_of_range
            ),
            M::EmitFlags {
                kind,
                result,
                a,
                b,
                w,
            } => canonical_fields!(encoder, "emit-flags", kind, result, a, b, w),
            M::EvalCond { dst, cond } => {
                canonical_fields!(encoder, "evaluate-condition", dst, cond)
            }
            M::BinOpEntry { dst, a, b, w } => {
                canonical_fields!(encoder, "entry-binary-op", dst, a, b, w)
            }
            M::VecBinOpEntry {
                dst,
                a,
                b,
                elem_bits,
                lanes,
            } => canonical_fields!(
                encoder,
                "entry-vector-binary-op",
                dst,
                a,
                b,
                elem_bits,
                lanes
            ),
            M::UnOpEntry { dst, a, w } => {
                canonical_fields!(encoder, "entry-unary-op", dst, a, w)
            }
            M::VecUnOpEntry {
                dst,
                a,
                elem_bits,
                lanes,
            } => canonical_fields!(encoder, "entry-vector-unary-op", dst, a, elem_bits, lanes),
            M::ExtendEntry { dst, a, w } => {
                canonical_fields!(encoder, "entry-extend", dst, a, w)
            }
            M::EmitFlagsEntry { result, a, b, w } => {
                canonical_fields!(encoder, "entry-emit-flags", result, a, b, w)
            }
            M::Intrinsic {
                dsts,
                name,
                args,
                w,
                clobbers,
                volatile,
            } => canonical_fields!(
                encoder,
                "legacy-intrinsic",
                dsts,
                name,
                args,
                w,
                clobbers,
                volatile,
            ),
            M::OpaqueIntrinsic {
                dsts,
                args,
                w,
                descriptor,
            } => canonical_fields!(encoder, "opaque-intrinsic", dsts, args, w, descriptor),
            M::TrapIf { cond, kind } => canonical_fields!(encoder, "trap-if", cond, kind),
            M::TrapIfCode { cond, kind, code } => {
                canonical_fields!(encoder, "trap-if-error-code", cond, kind, code)
            }
            M::Require { cond, reason } => canonical_fields!(encoder, "require", cond, reason),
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
            } => canonical_fields!(
                encoder,
                "segment-address",
                dst,
                segment,
                offset,
                data,
                access,
                stack,
                guard,
                code,
                w
            ),
            M::LoadLinear { dst, addr, cond, w } => {
                canonical_fields!(encoder, "load-linear", dst, addr, cond, w)
            }
            M::StoreLinear { addr, src, cond } => {
                canonical_fields!(encoder, "store-linear", addr, src, cond)
            }
            M::OperandGuestBase {
                dst,
                op,
                bytes,
                access,
                w,
            } => canonical_fields!(encoder, "operand-guest-base", dst, op, bytes, access, w),
            M::ReadRegComputed {
                dst,
                base,
                offset,
                count,
                w,
            } => canonical_fields!(
                encoder,
                "read-register-computed",
                dst,
                base,
                offset,
                count,
                w
            ),
            M::WriteRegComputed {
                base,
                offset,
                count,
                src,
                w,
            } => canonical_fields!(
                encoder,
                "write-register-computed",
                base,
                offset,
                count,
                src,
                w
            ),
            M::WriteRegCondComputed {
                base,
                offset,
                count,
                src,
                cond,
                w,
            } => canonical_fields!(
                encoder,
                "conditional-write-register-computed",
                base,
                offset,
                count,
                src,
                cond,
                w
            ),
            M::Fault { kind } => canonical_fields!(encoder, "fault", kind),
            M::StaticIf { pred, then, els } => {
                canonical_fields!(encoder, "static-if", pred, then, els)
            }
            M::Unroll { count, body } => canonical_fields!(encoder, "unroll", count, body),
            M::VLoop {
                count,
                count_bits,
                max,
                active,
                body,
            } => canonical_fields!(encoder, "vector-loop", count, count_bits, max, active, body),
            M::Return(effect) => canonical_fields!(encoder, "return", effect),
            // No `_` arm on purpose. Every variant is encodable today, so a
            // catch-all would only ever fire for a *new* one -- and it would
            // fire at runtime, on the serde-gated path, rather than at the
            // point the variant was added. Exhaustiveness turns that into a
            // compile error in the same commit.
        }
    }
}

impl CanonicalEncode for crate::SemanticProgramIdentity {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        encoder.string(self.name())?;
        encoder.u32(self.revision().get())
    }
}

impl CanonicalEncode for crate::PcDerivedConstantOrigin {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        match self {
            Self::Relocatable {
                base,
                base_value,
                displacement,
            } => {
                encoder.tag("relocatable")?;
                encoder.tag(match base {
                    crate::ProgramCounterBase::InstructionAddress => "instruction-address",
                    crate::ProgramCounterBase::NextInstructionAddress => "next-instruction-address",
                    _ => {
                        return Err(CanonicalError::UnsupportedVariant("program-counter base"));
                    }
                })?;
                encoder.u64(*base_value)?;
                encoder.i64(*displacement)
            }
            Self::NonRelocatable { dependencies } => {
                encoder.tag("non-relocatable")?;
                encoder.tag(match dependencies {
                    crate::ProgramCounterDependencies::InstructionAddress => "instruction-address",
                    crate::ProgramCounterDependencies::NextInstructionAddress => {
                        "next-instruction-address"
                    }
                    crate::ProgramCounterDependencies::Both => {
                        "instruction-and-next-instruction-address"
                    }
                    _ => {
                        return Err(CanonicalError::UnsupportedVariant(
                            "program-counter dependencies",
                        ));
                    }
                })
            }
            _ => Err(CanonicalError::UnsupportedVariant(
                "PC-derived constant origin",
            )),
        }
    }
}

impl CanonicalEncode for crate::SemanticSite {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.program().encode_canonical(encoder)?;
        self.path().encode_canonical(encoder)?;
        match self.operand() {
            None => encoder.u8(0)?,
            Some(operand) => {
                encoder.u8(1)?;
                encoder.u8(operand.index())?;
                operand.role().encode_canonical(encoder)?;
            }
        }
        encoder.option(self.lane().as_ref())?;
        encoder.option(self.pc_derived_constant().as_ref())
    }
}

impl CanonicalEncode for crate::StaticRepeat {
    fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
        self.body.encode_canonical(encoder)?;
        self.latch.encode_canonical(encoder)?;
        self.entry.encode_canonical(encoder)?;
        encoder.option(self.parent_site.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct AliasedKey(u8);

    impl CanonicalEncode for AliasedKey {
        fn encode_canonical(&self, encoder: &mut CanonicalEncoder) -> Result<(), CanonicalError> {
            encoder.u8(self.0 & 1)
        }
    }

    fn wire<T: CanonicalEncode + ?Sized>(value: &T) -> Vec<u8> {
        let mut encoder = CanonicalEncoder::new(16 * 1024).unwrap();
        value.encode_canonical(&mut encoder).unwrap();
        encoder.finish()
    }

    #[test]
    fn guest_atomicity_wire_retains_policy_and_group_without_changing_old_tags() {
        use crate::{
            Architecture, AtomicGroupId, AtomicGroupMembership, Atomicity, GuestAtomicityPolicy,
        };
        assert_eq!(wire(&Atomicity::NonAtomic), wire("non-atomic"));
        assert_eq!(wire(&Atomicity::Unknown), wire("unknown"));
        let policy = GuestAtomicityPolicy::new(Architecture::ARM64, 19);
        let group = AtomicGroupMembership {
            group: AtomicGroupId(7),
            member_index: 1,
            member_count: 2,
        };
        let base = Atomicity::GuestDefined {
            policy,
            group: Some(group),
        };
        let variants = [
            Atomicity::GuestDefined {
                policy: GuestAtomicityPolicy::new(Architecture::AMD64, 19),
                group: Some(group),
            },
            Atomicity::GuestDefined {
                policy: GuestAtomicityPolicy::new(Architecture::ARM64, 20),
                group: Some(group),
            },
            Atomicity::GuestDefined {
                policy,
                group: None,
            },
            Atomicity::GuestDefined {
                policy,
                group: Some(AtomicGroupMembership {
                    group: AtomicGroupId(8),
                    ..group
                }),
            },
            Atomicity::GuestDefined {
                policy,
                group: Some(AtomicGroupMembership {
                    member_index: 0,
                    ..group
                }),
            },
            Atomicity::GuestDefined {
                policy,
                group: Some(AtomicGroupMembership {
                    member_count: 3,
                    ..group
                }),
            },
            Atomicity::NonAtomic,
            Atomicity::Unknown,
        ];
        for variant in variants {
            assert_ne!(wire(&base), wire(&variant));
        }
        assert!(wire(&base).starts_with(&wire("guest-defined")));
    }

    #[test]
    fn limited_region_orderings_have_distinct_canonical_wires() {
        use crate::MemoryOrdering::*;
        let variants = [
            Relaxed,
            Acquire,
            Release,
            AcquirePerLocation,
            AcquireLimitedRegion,
            ReleaseLimitedRegion,
            RelaxedLimitedRegion,
        ];
        for (index, left) in variants.iter().enumerate() {
            for right in &variants[index + 1..] {
                assert_ne!(wire(left), wire(right));
            }
        }
    }

    #[test]
    fn privilege_policies_have_distinct_disjoint_memory_wires() {
        use crate::{AddrSpace, MemoryAccessRequest, MemoryEndian, MemoryPrivilegePolicy};
        let current = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little);
        let mut unprivileged = current.clone();
        unprivileged.privilege = MemoryPrivilegePolicy::Unprivileged;
        let mut unknown = current.clone();
        unknown.privilege = MemoryPrivilegePolicy::Unknown;
        assert!(wire(&current).starts_with(&wire(&AddrSpace::Data)));
        assert!(wire(&unprivileged).starts_with(&wire("memory-access-with-privilege")));
        assert_ne!(wire(&current), wire(&unprivileged));
        assert_ne!(wire(&unknown), wire(&unprivileged));
        let ordinary = crate::vm::MemoryContractSpec {
            space: AddrSpace::Data,
            volatility: crate::MemoryVolatility::NonVolatile,
            ordering: crate::MemoryOrdering::Unordered,
            atomicity: crate::Atomicity::NonAtomic,
            privilege: MemoryPrivilegePolicy::Current,
        };
        let reduced = crate::vm::MemoryContractSpec {
            privilege: MemoryPrivilegePolicy::Unprivileged,
            ..ordinary
        };
        assert_ne!(wire(&ordinary), wire(&reduced));
        assert!(wire(&ordinary).starts_with(&wire(&AddrSpace::Data)));
        assert!(wire(&reduced).starts_with(&wire("memory-contract-with-privilege")));
    }

    #[test]
    fn primitives_have_fixed_little_endian_wire() {
        let mut encoder = CanonicalEncoder::new(128).unwrap();
        encoder.u16(0x1234).unwrap();
        encoder.u32(0x89ab_cdef).unwrap();
        encoder
            .u128(0x0011_2233_4455_6677_8899_aabb_ccdd_eeff)
            .unwrap();
        encoder.bool(false).unwrap();
        encoder.bool(true).unwrap();
        encoder.string("A").unwrap();
        assert_eq!(
            encoder.as_bytes(),
            &[
                0x34, 0x12, 0xef, 0xcd, 0xab, 0x89, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99, 0x88,
                0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x00, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, b'A',
            ]
        );
    }

    #[test]
    fn maps_sort_encoded_key_bytes_and_reject_aliases() {
        let left = [(2_u16, 20_u8), (1, 10)];
        let right = [(1_u16, 10_u8), (2, 20)];
        let mut a = CanonicalEncoder::new(128).unwrap();
        let mut b = CanonicalEncoder::new(128).unwrap();
        a.map(left.iter().map(|(key, value)| (key, value))).unwrap();
        b.map(right.iter().map(|(key, value)| (key, value)))
            .unwrap();
        assert_eq!(a.as_bytes(), b.as_bytes());

        let aliases = [(AliasedKey(1), 1_u8), (AliasedKey(3), 2_u8)];
        let mut encoder = CanonicalEncoder::new(128).unwrap();
        assert_eq!(
            encoder.map(aliases.iter().map(|(key, value)| (key, value))),
            Err(CanonicalError::DuplicateMapKey)
        );
    }

    #[test]
    fn semantic_field_perturbations_have_distinct_wires() {
        assert_ne!(wire(&crate::Endian::Little), wire(&crate::Endian::Big));

        let known_zero = [0x10_u64];
        let known_one = [0x01_u64];
        let any = crate::ChoiceTemplateRef::new(
            crate::ChoiceKind::Unspecified,
            crate::ChoiceScope::ProducedValue,
            None,
            crate::ChoiceDomainRef::Any,
        );
        let masked = crate::ChoiceTemplateRef::new(
            crate::ChoiceKind::Unspecified,
            crate::ChoiceScope::ProducedValue,
            None,
            crate::ChoiceDomainRef::Masked {
                known_zero: &known_zero,
                known_one: &known_one,
            },
        );
        assert_ne!(wire(&any), wire(&masked));

        let little = crate::MemoryAccessRequest::new(
            crate::AddrSpace::Data,
            64,
            32,
            8,
            crate::MemoryEndian::Little,
        );
        let big = crate::MemoryAccessRequest::new(
            crate::AddrSpace::Data,
            64,
            32,
            8,
            crate::MemoryEndian::Big,
        );
        assert_ne!(wire(&little), wire(&big));

        let read = crate::MemoryEventDescriptor::new(crate::MemoryEventKind::Read);
        let write = crate::MemoryEventDescriptor::new(crate::MemoryEventKind::Write);
        let failed = read.with_false_status(crate::FalseStatusValue::Failure);
        assert_ne!(wire(&read), wire(&write));
        assert_ne!(wire(&read), wire(&failed));

        let tbl = crate::MicroOpRef::VectorTableLookup {
            dst: 0,
            table: 1,
            indices: 2,
            preserve_out_of_range: false,
        };
        let tbx = crate::MicroOpRef::VectorTableLookup {
            dst: 0,
            table: 1,
            indices: 2,
            preserve_out_of_range: true,
        };
        let other_table = crate::MicroOpRef::VectorTableLookup {
            dst: 0,
            table: 3,
            indices: 2,
            preserve_out_of_range: false,
        };
        assert_ne!(wire(&tbl), wire(&tbx));
        assert_ne!(wire(&tbl), wire(&other_table));
    }

    #[test]
    fn round_to_odd_has_a_stable_canonical_tag() {
        assert_eq!(
            wire(&crate::RoundMode::Odd),
            [6, 0, 0, 0, 0, 0, 0, 0, b't', b'o', b'-', b'o', b'd', b'd']
        );
        assert_ne!(
            wire(&crate::RoundMode::Odd),
            wire(&crate::RoundMode::Nearest)
        );
    }

    #[test]
    fn write_probe_has_a_distinct_canonical_tag() {
        let probe = crate::MicroOpRef::ProbeWrite {
            addr: 0,
            cond: None,
            w: crate::ImmExprRef::Lit(32),
        };
        let guarded = crate::MicroOpRef::ProbeWrite {
            addr: 0,
            cond: Some(1),
            w: crate::ImmExprRef::Lit(32),
        };
        let wider = crate::MicroOpRef::ProbeWrite {
            addr: 0,
            cond: None,
            w: crate::ImmExprRef::Lit(64),
        };
        let store_cond = crate::MicroOpRef::StoreCond {
            addr: 0,
            src: 2,
            cond: 1,
        };
        let bytes = wire(&probe);
        assert!(bytes.windows(11).any(|window| window == b"write-probe"));
        assert_ne!(bytes, wire(&guarded));
        assert_ne!(bytes, wire(&wider));
        assert_ne!(wire(&guarded), wire(&store_cond));
    }
}
