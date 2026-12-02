//! Typed extension boundary for architectural values with out-of-band state.
//!
//! [`ValueType`] continues to describe an ordinary bit/FP/vector payload. An
//! [`ArchitecturalValueKindDesc`] gives that payload a distinct, manifest-owned
//! identity when architectural state exists outside those bits (for example a
//! validity tag). [`ArchitecturalValue`] intentionally has no public attach or
//! constructor API: values enter the typed domain only through an admitted
//! register read, memory load, or architecture-owned operation. The only
//! generic conversion is the explicit, lossy [`ArchitecturalValue::strip_payload`].
//!
//! This first hook is deliberately a native-extension boundary. Capture and
//! replay emitters do not claim support merely because they can retain the
//! ordinary payload; they inherit [`IrEmitter`]'s conservative
//! capability defaults, so [`ArchitecturalValueSession::admit`] rejects them
//! before mutation. A future recorder/neutral-IR integration must add typed
//! nodes for every transfer and operation before advertising support.
//! This module defines only that transport and typing contract; it does not
//! define semantics for CHERI or any other particular capability ISA.

use std::collections::BTreeSet;

use crate::emitter::IrEmitter;
use crate::lift::BackendCapabilityError;
use crate::limits::{checked_cost, LimitExceeded, ResourceKind, ResourceLimits};
use crate::manifest::{ArchManifest, Architecture};
use crate::memory::{MemoryAccessRequest, MemoryValidationError};
use crate::register::RegisterDesc;
use crate::types::ValueType;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Manifest-owned identity of one architectural value kind.
///
/// `local` is dense within the owning architecture's manifest. Including the
/// architecture prevents two manifests' local kind zero from comparing equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ArchitecturalValueKindId {
    architecture: Architecture,
    local: u16,
}

impl ArchitecturalValueKindId {
    pub const fn new(architecture: Architecture, local: u16) -> Self {
        Self {
            architecture,
            local,
        }
    }

    pub const fn architecture(self) -> Architecture {
        self.architecture
    }

    pub const fn local(self) -> u16 {
        self.local
    }
}

/// Manifest-owned identity of one architecture-specific typed operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ArchitecturalValueOperationId {
    architecture: Architecture,
    local: u16,
}

impl ArchitecturalValueOperationId {
    pub const fn new(architecture: Architecture, local: u16) -> Self {
        Self {
            architecture,
            local,
        }
    }

    pub const fn architecture(self) -> Architecture {
        self.architecture
    }

    pub const fn local(self) -> u16 {
        self.local
    }
}

/// Revision of a value-kind or typed-operation contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ArchitecturalValueRevision(u32);

impl ArchitecturalValueRevision {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// A semantic value type which keeps an out-of-band architectural kind
/// distinct from its ordinary payload representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum SemanticValueType {
    Plain(ValueType),
    Architectural(ArchitecturalValueKindId),
}

impl SemanticValueType {
    pub const fn plain(value_type: ValueType) -> Self {
        Self::Plain(value_type)
    }

    pub const fn architectural(kind: ArchitecturalValueKindId) -> Self {
        Self::Architectural(kind)
    }
}

/// Stable manifest descriptor for one kind of out-of-band architectural value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArchitecturalValueKindDesc {
    pub id: ArchitecturalValueKindId,
    pub name: &'static str,
    /// Ordinary in-band representation. This is not the complete semantic type.
    pub payload_type: ValueType,
    pub revision: ArchitecturalValueRevision,
}

impl ArchitecturalValueKindDesc {
    pub const fn new(
        id: ArchitecturalValueKindId,
        name: &'static str,
        payload_type: ValueType,
        revision: ArchitecturalValueRevision,
    ) -> Self {
        Self {
            id,
            name,
            payload_type,
            revision,
        }
    }
}

/// Architecture-owned typed operation signature.
///
/// Inputs and the result may mix ordinary and architectural values. Only this
/// manifest-authored descriptor can produce a new [`ArchitecturalValue`]; there
/// is no generic operation which attaches or fabricates an out-of-band kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArchitecturalValueOperationDesc {
    pub id: ArchitecturalValueOperationId,
    pub name: &'static str,
    pub revision: ArchitecturalValueRevision,
    pub inputs: &'static [SemanticValueType],
    pub output: SemanticValueType,
}

impl ArchitecturalValueOperationDesc {
    pub const fn new(
        id: ArchitecturalValueOperationId,
        name: &'static str,
        revision: ArchitecturalValueRevision,
        inputs: &'static [SemanticValueType],
        output: SemanticValueType,
    ) -> Self {
        Self {
            id,
            name,
            revision,
            inputs,
            output,
        }
    }
}

/// Location of an invalid ordinary payload type in a manifest declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ArchitecturalValueTypeSite {
    Kind(ArchitecturalValueKindId),
    OperationInput {
        operation: ArchitecturalValueOperationId,
        index: usize,
    },
    OperationOutput(ArchitecturalValueOperationId),
}

/// Invalid architectural-value manifest metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArchitecturalValueManifestError {
    LimitExceeded(LimitExceeded),
    KindArchitectureMismatch {
        expected: Architecture,
        actual: ArchitecturalValueKindId,
    },
    NonDenseKindIdentity {
        position: usize,
        actual: ArchitecturalValueKindId,
    },
    EmptyKindName(ArchitecturalValueKindId),
    NonCanonicalKindName {
        id: ArchitecturalValueKindId,
        name: &'static str,
    },
    DuplicateKindName(&'static str),
    OperationArchitectureMismatch {
        expected: Architecture,
        actual: ArchitecturalValueOperationId,
    },
    NonDenseOperationIdentity {
        position: usize,
        actual: ArchitecturalValueOperationId,
    },
    EmptyOperationName(ArchitecturalValueOperationId),
    NonCanonicalOperationName {
        id: ArchitecturalValueOperationId,
        name: &'static str,
    },
    DuplicateOperationName(&'static str),
    InvalidPlainValueType {
        site: ArchitecturalValueTypeSite,
        value_type: ValueType,
    },
    UnknownOperationKind {
        operation: ArchitecturalValueOperationId,
        kind: ArchitecturalValueKindId,
    },
}

impl core::fmt::Display for ArchitecturalValueManifestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(formatter, "{error}"),
            _ => write!(formatter, "invalid architectural-value manifest: {self:?}"),
        }
    }
}

impl std::error::Error for ArchitecturalValueManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LimitExceeded> for ArchitecturalValueManifestError {
    fn from(error: LimitExceeded) -> Self {
        Self::LimitExceeded(error)
    }
}

fn canonical_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        })
}

fn checked_plain_width(value_type: ValueType) -> Option<u16> {
    match value_type {
        ValueType::Int(bits) | ValueType::Float(bits) => (bits != 0).then_some(bits),
        ValueType::Vector {
            elem_bits, lanes, ..
        } => (elem_bits != 0 && lanes != 0)
            .then(|| elem_bits.checked_mul(lanes))
            .flatten()
            .filter(|&bits| bits != 0),
    }
}

impl ArchManifest {
    /// Resolve a manifest-owned architectural value kind.
    pub fn architectural_value_kind(
        &self,
        id: ArchitecturalValueKindId,
    ) -> Option<&ArchitecturalValueKindDesc> {
        (id.architecture == self.id)
            .then(|| self.architectural_value_kinds.get(usize::from(id.local)))
            .flatten()
            .filter(|descriptor| descriptor.id == id)
    }

    /// Resolve a manifest-owned architectural typed operation.
    pub fn architectural_value_operation(
        &self,
        id: ArchitecturalValueOperationId,
    ) -> Option<&ArchitecturalValueOperationDesc> {
        (id.architecture == self.id)
            .then(|| {
                self.architectural_value_operations
                    .get(usize::from(id.local))
            })
            .flatten()
            .filter(|descriptor| descriptor.id == id)
    }

    /// Validate every architectural-value descriptor under caller-owned bounds.
    pub fn validate_architectural_values(
        &self,
        limits: &ResourceLimits,
    ) -> Result<(), ArchitecturalValueManifestError> {
        let descriptor_count = checked_cost(
            ResourceKind::Identifiers,
            limits.identifiers,
            [
                u64::try_from(self.architectural_value_kinds.len()).unwrap_or(u64::MAX),
                u64::try_from(self.architectural_value_operations.len()).unwrap_or(u64::MAX),
            ],
        )?;

        let mut kind_names = BTreeSet::new();
        let mut operation_names = BTreeSet::new();
        let mut string_bytes = 0_u64;
        for (position, descriptor) in self.architectural_value_kinds.iter().enumerate() {
            if descriptor.id.architecture != self.id {
                return Err(ArchitecturalValueManifestError::KindArchitectureMismatch {
                    expected: self.id,
                    actual: descriptor.id,
                });
            }
            if usize::from(descriptor.id.local) != position {
                return Err(ArchitecturalValueManifestError::NonDenseKindIdentity {
                    position,
                    actual: descriptor.id,
                });
            }
            if descriptor.name.is_empty() {
                return Err(ArchitecturalValueManifestError::EmptyKindName(
                    descriptor.id,
                ));
            }
            if !canonical_name(descriptor.name) {
                return Err(ArchitecturalValueManifestError::NonCanonicalKindName {
                    id: descriptor.id,
                    name: descriptor.name,
                });
            }
            if !kind_names.insert(descriptor.name) {
                return Err(ArchitecturalValueManifestError::DuplicateKindName(
                    descriptor.name,
                ));
            }
            if checked_plain_width(descriptor.payload_type).is_none() {
                return Err(ArchitecturalValueManifestError::InvalidPlainValueType {
                    site: ArchitecturalValueTypeSite::Kind(descriptor.id),
                    value_type: descriptor.payload_type,
                });
            }
            string_bytes = string_bytes
                .saturating_add(u64::try_from(descriptor.name.len()).unwrap_or(u64::MAX));
            limits.check(ResourceKind::StringBytes, string_bytes)?;
        }

        let mut input_count = 0_u64;
        for (position, descriptor) in self.architectural_value_operations.iter().enumerate() {
            if descriptor.id.architecture != self.id {
                return Err(
                    ArchitecturalValueManifestError::OperationArchitectureMismatch {
                        expected: self.id,
                        actual: descriptor.id,
                    },
                );
            }
            if usize::from(descriptor.id.local) != position {
                return Err(ArchitecturalValueManifestError::NonDenseOperationIdentity {
                    position,
                    actual: descriptor.id,
                });
            }
            if descriptor.name.is_empty() {
                return Err(ArchitecturalValueManifestError::EmptyOperationName(
                    descriptor.id,
                ));
            }
            if !canonical_name(descriptor.name) {
                return Err(ArchitecturalValueManifestError::NonCanonicalOperationName {
                    id: descriptor.id,
                    name: descriptor.name,
                });
            }
            if !operation_names.insert(descriptor.name) {
                return Err(ArchitecturalValueManifestError::DuplicateOperationName(
                    descriptor.name,
                ));
            }
            limits.check(
                ResourceKind::IntrinsicArguments,
                u64::try_from(descriptor.inputs.len()).unwrap_or(u64::MAX),
            )?;
            input_count = input_count
                .saturating_add(u64::try_from(descriptor.inputs.len()).unwrap_or(u64::MAX));
            limits.check(
                ResourceKind::Identifiers,
                descriptor_count.saturating_add(input_count),
            )?;
            for (index, &input) in descriptor.inputs.iter().enumerate() {
                self.validate_semantic_value_type(
                    input,
                    ArchitecturalValueTypeSite::OperationInput {
                        operation: descriptor.id,
                        index,
                    },
                    descriptor.id,
                )?;
            }
            self.validate_semantic_value_type(
                descriptor.output,
                ArchitecturalValueTypeSite::OperationOutput(descriptor.id),
                descriptor.id,
            )?;
            string_bytes = string_bytes
                .saturating_add(u64::try_from(descriptor.name.len()).unwrap_or(u64::MAX));
            limits.check(ResourceKind::StringBytes, string_bytes)?;
        }
        Ok(())
    }

    fn validate_semantic_value_type(
        &self,
        value_type: SemanticValueType,
        site: ArchitecturalValueTypeSite,
        operation: ArchitecturalValueOperationId,
    ) -> Result<(), ArchitecturalValueManifestError> {
        match value_type {
            SemanticValueType::Plain(value_type) => {
                if checked_plain_width(value_type).is_none() {
                    return Err(ArchitecturalValueManifestError::InvalidPlainValueType {
                        site,
                        value_type,
                    });
                }
            }
            SemanticValueType::Architectural(kind) => {
                if self.architectural_value_kind(kind).is_none() {
                    return Err(ArchitecturalValueManifestError::UnknownOperationKind {
                        operation,
                        kind,
                    });
                }
            }
        }
        Ok(())
    }
}

/// A value whose out-of-band architectural kind cannot be confused with an
/// emitter's ordinary payload handle.
///
/// ```compile_fail
/// use architectura_core::{ArchitecturalValue, IrEmitter, UnOp};
///
/// fn cannot_use_as_integer<E: IrEmitter>(
///     emitter: &mut E,
///     value: ArchitecturalValue<E::Value>,
/// ) {
///     emitter.unop(UnOp::Not, value, 64);
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub struct ArchitecturalValue<V> {
    kind: ArchitecturalValueKindId,
    payload: V,
}

impl<V> ArchitecturalValue<V> {
    fn from_backend(kind: ArchitecturalValueKindId, payload: V) -> Self {
        Self { kind, payload }
    }

    pub const fn kind(&self) -> ArchitecturalValueKindId {
        self.kind
    }

    /// Explicitly discard the out-of-band kind and retain only ordinary bits.
    /// There is intentionally no inverse generic operation.
    pub fn strip_payload(self) -> V {
        self.payload
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::choice::ChoiceRequest;
    use crate::fault::FaultKind;
    use crate::manifest::{
        AddressingModel, FlagModel, PrivilegeModel, StackDirection, StackModel, WritebackKind,
    };
    use crate::memory::{
        AddressSpaceAliasGroup, AddressSpaceDesc, MemoryAccessClass, MemoryEndian,
    };
    use crate::opaque::OpaqueIntrinsic;
    use crate::operand::AddrSpace;
    use crate::ops::{BinOp, CmpOp, UnOp};
    use crate::register::{RegisterFile, WriteRules};
    use crate::types::Endian;

    const TEST_ARCH: Architecture = Architecture(0x7777);
    const FOREIGN_ARCH: Architecture = Architecture(0x7778);
    const CAPABILITY_KIND: ArchitecturalValueKindId = ArchitecturalValueKindId::new(TEST_ARCH, 0);
    const SHADOW_KIND: ArchitecturalValueKindId = ArchitecturalValueKindId::new(TEST_ARCH, 1);
    const SET_OFFSET: ArchitecturalValueOperationId =
        ArchitecturalValueOperationId::new(TEST_ARCH, 0);
    const READ_TAG: ArchitecturalValueOperationId =
        ArchitecturalValueOperationId::new(TEST_ARCH, 1);
    const REVISION: ArchitecturalValueRevision = ArchitecturalValueRevision::new(1);
    const CAP_REGISTER: RegisterDesc = RegisterDesc::physical(4, 7, 128);
    const TEST_SP: RegisterDesc = RegisterDesc::physical(31, 7, 64);

    static VALUE_KINDS: &[ArchitecturalValueKindDesc] = &[
        ArchitecturalValueKindDesc::new(
            CAPABILITY_KIND,
            "test.capability",
            ValueType::Int(128),
            REVISION,
        ),
        ArchitecturalValueKindDesc::new(SHADOW_KIND, "test.shadow", ValueType::Int(128), REVISION),
    ];
    static SET_OFFSET_INPUTS: &[SemanticValueType] = &[
        SemanticValueType::Architectural(CAPABILITY_KIND),
        SemanticValueType::Plain(ValueType::Int(64)),
    ];
    static READ_TAG_INPUTS: &[SemanticValueType] =
        &[SemanticValueType::Architectural(CAPABILITY_KIND)];
    static VALUE_OPERATIONS: &[ArchitecturalValueOperationDesc] = &[
        ArchitecturalValueOperationDesc::new(
            SET_OFFSET,
            "test.set-offset",
            REVISION,
            SET_OFFSET_INPUTS,
            SemanticValueType::Architectural(CAPABILITY_KIND),
        ),
        ArchitecturalValueOperationDesc::new(
            READ_TAG,
            "test.read-tag",
            REVISION,
            READ_TAG_INPUTS,
            SemanticValueType::Plain(ValueType::Int(1)),
        ),
    ];
    static TEST_SPACES: &[AddressSpaceDesc] = &[AddressSpaceDesc::fixed(
        AddrSpace::Data,
        "data",
        AddressSpaceAliasGroup(0),
        8,
        Endian::Little,
        MemoryAccessClass::NormalData,
    )];

    fn manifest(
        kinds: &'static [ArchitecturalValueKindDesc],
        operations: &'static [ArchitecturalValueOperationDesc],
    ) -> ArchManifest {
        ArchManifest {
            name: "architectural-value-test",
            id: TEST_ARCH,
            modes: &[],
            branch_delay_slots: 0,
            register_file: RegisterFile {
                banks: &[],
                zero_register: None,
                link_register: None,
                stack_pointer: TEST_SP,
                write_rules: WriteRules::NONE,
            },
            flag_model: FlagModel::NONE,
            addressing: AddressingModel {
                has_segments: false,
                segment_bases: [None; 6],
                has_index_scale: false,
                has_writeback: WritebackKind::None,
                rip_relative: false,
                max_displacement_bits: 0,
                segment_caches: None,
            },
            privilege: PrivilegeModel::NONE,
            stack_model: StackModel {
                direction: StackDirection::Down,
                alignment_bytes: 16,
                sp: TEST_SP,
            },
            address_spaces: TEST_SPACES,
            endianness: Endian::Little,
            extensions: &[],
            profiles: &[],
            architectural_value_kinds: kinds,
            architectural_value_operations: operations,
            addressing_granularity_bits: 8,
        }
    }

    fn memory_access(kind: ArchitecturalValueKindId) -> ArchitecturalMemoryAccess {
        ArchitecturalMemoryAccess::new(
            kind,
            MemoryAccessRequest::new(AddrSpace::Data, 64, 128, 8, MemoryEndian::Little),
        )
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum TypedEvent {
        RegisterRead {
            kind: ArchitecturalValueKindId,
            register: RegisterDesc,
        },
        RegisterWrite {
            kind: ArchitecturalValueKindId,
            register: RegisterDesc,
            payload: u64,
        },
        MemoryLoad {
            kind: ArchitecturalValueKindId,
            address: u64,
            bits: u16,
        },
        MemoryStore {
            kind: ArchitecturalValueKindId,
            address: u64,
            payload: u64,
            bits: u16,
        },
        Operation {
            operation: ArchitecturalValueOperationId,
            arguments: Vec<u64>,
            output_payload_type: ValueType,
        },
    }

    #[derive(Default)]
    struct FakeEmitter {
        supported_kinds: Vec<ArchitecturalValueKindId>,
        supported_operations: Vec<ArchitecturalValueOperationId>,
        next_value: u64,
        ordinary_mutations: usize,
        typed_events: Vec<TypedEvent>,
    }

    impl FakeEmitter {
        fn supporting_all() -> Self {
            Self {
                supported_kinds: vec![CAPABILITY_KIND, SHADOW_KIND],
                supported_operations: vec![SET_OFFSET, READ_TAG],
                ..Self::default()
            }
        }

        fn fresh_value(&mut self) -> u64 {
            self.next_value += 1;
            self.next_value
        }

        fn ordinary_value(&mut self) -> u64 {
            self.ordinary_mutations += 1;
            self.fresh_value()
        }
    }

    impl IrEmitter for FakeEmitter {
        type Value = u64;

        fn temp(&mut self, _bits: u16) -> Self::Value {
            self.ordinary_value()
        }

        fn choice(&mut self, _request: ChoiceRequest) -> Self::Value {
            self.ordinary_value()
        }

        fn imm(&mut self, _value: u64, _bits: u16) -> Self::Value {
            self.ordinary_value()
        }

        fn reg(&mut self, _reg: RegisterDesc) -> Self::Value {
            self.ordinary_value()
        }

        fn binop(
            &mut self,
            _op: BinOp,
            _a: Self::Value,
            _b: Self::Value,
            _bits: u16,
        ) -> Self::Value {
            self.ordinary_value()
        }

        fn unop(&mut self, _op: UnOp, _a: Self::Value, _bits: u16) -> Self::Value {
            self.ordinary_value()
        }

        fn compare(&mut self, _op: CmpOp, _a: Self::Value, _b: Self::Value) -> Self::Value {
            self.ordinary_value()
        }

        fn zext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.ordinary_value()
        }

        fn sext(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.ordinary_value()
        }

        fn trunc(&mut self, _value: Self::Value, _to_bits: u16) -> Self::Value {
            self.ordinary_value()
        }

        fn load(&mut self, _addr: Self::Value, _request: MemoryAccessRequest) -> Self::Value {
            self.ordinary_value()
        }

        fn store(
            &mut self,
            _addr: Self::Value,
            _value: Self::Value,
            _request: MemoryAccessRequest,
        ) {
            self.ordinary_mutations += 1;
        }

        fn write_reg(&mut self, _reg: RegisterDesc, _value: Self::Value) {
            self.ordinary_mutations += 1;
        }

        fn supports_architectural_value_kind(&self, kind: &ArchitecturalValueKindDesc) -> bool {
            self.supported_kinds.contains(&kind.id)
        }

        fn supports_architectural_value_operation(
            &self,
            operation: &ArchitecturalValueOperationDesc,
        ) -> bool {
            self.supported_operations.contains(&operation.id)
        }

        fn emit_architectural_register_read(
            &mut self,
            kind: &ArchitecturalValueKindDesc,
            register: RegisterDesc,
        ) -> Self::Value {
            self.typed_events.push(TypedEvent::RegisterRead {
                kind: kind.id,
                register,
            });
            self.fresh_value()
        }

        fn emit_architectural_register_write(
            &mut self,
            kind: &ArchitecturalValueKindDesc,
            register: RegisterDesc,
            payload: Self::Value,
        ) {
            self.typed_events.push(TypedEvent::RegisterWrite {
                kind: kind.id,
                register,
                payload,
            });
        }

        fn emit_architectural_memory_load(
            &mut self,
            kind: &ArchitecturalValueKindDesc,
            address: Self::Value,
            request: MemoryAccessRequest,
        ) -> Self::Value {
            self.typed_events.push(TypedEvent::MemoryLoad {
                kind: kind.id,
                address,
                bits: request.data_width_bits,
            });
            self.fresh_value()
        }

        fn emit_architectural_memory_store(
            &mut self,
            kind: &ArchitecturalValueKindDesc,
            address: Self::Value,
            payload: Self::Value,
            request: MemoryAccessRequest,
        ) {
            self.typed_events.push(TypedEvent::MemoryStore {
                kind: kind.id,
                address,
                payload,
                bits: request.data_width_bits,
            });
        }

        fn emit_architectural_value_operation(
            &mut self,
            operation: &ArchitecturalValueOperationDesc,
            arguments: &[Self::Value],
            output_payload_type: ValueType,
        ) -> Self::Value {
            self.typed_events.push(TypedEvent::Operation {
                operation: operation.id,
                arguments: arguments.to_vec(),
                output_payload_type,
            });
            self.fresh_value()
        }

        fn select(
            &mut self,
            _cond: Self::Value,
            _if_true: Self::Value,
            _if_false: Self::Value,
        ) -> Self::Value {
            self.ordinary_value()
        }

        fn opaque_intrinsic(
            &mut self,
            _descriptor: OpaqueIntrinsic,
            _args: &[Self::Value],
        ) -> smallvec::SmallVec<[Self::Value; 4]> {
            self.ordinary_mutations += 1;
            smallvec::SmallVec::new()
        }

        fn fault(&mut self, _kind: FaultKind) {
            self.ordinary_mutations += 1;
        }
    }

    #[test]
    fn manifest_validation_is_bounded_and_rejects_invalid_descriptors() {
        let valid = manifest(VALUE_KINDS, VALUE_OPERATIONS);
        valid
            .validate_architectural_values(&ResourceLimits::STANDARD)
            .unwrap();
        assert_eq!(
            valid
                .architectural_value_kind(CAPABILITY_KIND)
                .map(|kind| kind.name),
            Some("test.capability")
        );
        assert!(valid
            .architectural_value_kind(ArchitecturalValueKindId::new(FOREIGN_ARCH, 0))
            .is_none());

        for limits in [
            ResourceLimits {
                identifiers: 3,
                ..ResourceLimits::STANDARD
            },
            ResourceLimits {
                string_bytes: 4,
                ..ResourceLimits::STANDARD
            },
            ResourceLimits {
                intrinsic_arguments: 1,
                ..ResourceLimits::STANDARD
            },
        ] {
            assert!(matches!(
                valid.validate_architectural_values(&limits),
                Err(ArchitecturalValueManifestError::LimitExceeded(_))
            ));
        }

        static WRONG_ARCH_KINDS: &[ArchitecturalValueKindDesc] =
            &[ArchitecturalValueKindDesc::new(
                ArchitecturalValueKindId::new(FOREIGN_ARCH, 0),
                "test.foreign",
                ValueType::Int(128),
                REVISION,
            )];
        assert!(matches!(
            manifest(WRONG_ARCH_KINDS, &[])
                .validate_architectural_values(&ResourceLimits::STANDARD),
            Err(ArchitecturalValueManifestError::KindArchitectureMismatch { .. })
        ));

        static ZERO_WIDTH_KINDS: &[ArchitecturalValueKindDesc] =
            &[ArchitecturalValueKindDesc::new(
                ArchitecturalValueKindId::new(TEST_ARCH, 0),
                "test.zero",
                ValueType::Int(0),
                REVISION,
            )];
        assert!(matches!(
            manifest(ZERO_WIDTH_KINDS, &[])
                .validate_architectural_values(&ResourceLimits::STANDARD),
            Err(ArchitecturalValueManifestError::InvalidPlainValueType { .. })
        ));

        const UNKNOWN_KIND: ArchitecturalValueKindId = ArchitecturalValueKindId::new(TEST_ARCH, 1);
        static UNKNOWN_INPUTS: &[SemanticValueType] =
            &[SemanticValueType::Architectural(UNKNOWN_KIND)];
        static UNKNOWN_KIND_OPERATION: &[ArchitecturalValueOperationDesc] =
            &[ArchitecturalValueOperationDesc::new(
                ArchitecturalValueOperationId::new(TEST_ARCH, 0),
                "test.unknown-kind",
                REVISION,
                UNKNOWN_INPUTS,
                SemanticValueType::Plain(ValueType::Int(1)),
            )];
        assert!(matches!(
            manifest(&VALUE_KINDS[..1], UNKNOWN_KIND_OPERATION)
                .validate_architectural_values(&ResourceLimits::STANDARD),
            Err(ArchitecturalValueManifestError::UnknownOperationKind {
                kind: UNKNOWN_KIND,
                ..
            })
        ));
    }

    #[test]
    fn unsupported_preflight_is_mutation_free_and_includes_implied_kinds() {
        let manifest = manifest(VALUE_KINDS, VALUE_OPERATIONS);
        let requirements = ArchitecturalValueRequirements::new(&[], &[SET_OFFSET]);
        let mut emitter = FakeEmitter {
            supported_operations: vec![SET_OFFSET],
            ..FakeEmitter::default()
        };

        assert!(matches!(
            ArchitecturalValueSession::admit(
                &mut emitter,
                &manifest,
                requirements,
                &ResourceLimits::STANDARD,
            ),
            Err(ArchitecturalValueError::BackendCapability(_))
        ));
        assert_eq!(emitter.ordinary_mutations, 0);
        assert!(emitter.typed_events.is_empty());

        emitter.supported_kinds.push(CAPABILITY_KIND);
        emitter.supported_operations.clear();
        assert!(matches!(
            ArchitecturalValueSession::admit(
                &mut emitter,
                &manifest,
                requirements,
                &ResourceLimits::STANDARD,
            ),
            Err(ArchitecturalValueError::BackendCapability(_))
        ));
        assert_eq!(emitter.ordinary_mutations, 0);
        assert!(emitter.typed_events.is_empty());
    }

    #[test]
    fn typed_register_and_memory_transfers_preserve_kind_without_flattening() {
        let manifest = manifest(VALUE_KINDS, VALUE_OPERATIONS);
        let mut emitter = FakeEmitter::supporting_all();
        let requirements = ArchitecturalValueRequirements::new(&[CAPABILITY_KIND], &[]);
        let stripped_payload;
        {
            let mut session = ArchitecturalValueSession::admit(
                &mut emitter,
                &manifest,
                requirements,
                &ResourceLimits::STANDARD,
            )
            .unwrap();
            let register = ArchitecturalRegisterDesc::new(CAP_REGISTER, CAPABILITY_KIND);
            let register_value = session.read_register(register).unwrap();
            assert_eq!(register_value.kind(), CAPABILITY_KIND);
            session.write_register(register, &register_value).unwrap();

            let loaded = session
                .load(0x1000, memory_access(CAPABILITY_KIND))
                .unwrap();
            assert_eq!(loaded.kind(), CAPABILITY_KIND);
            session
                .store(0x1000, memory_access(CAPABILITY_KIND), &loaded)
                .unwrap();
            stripped_payload = loaded.strip_payload();
        }

        assert_ne!(stripped_payload, 0);
        assert_eq!(emitter.ordinary_mutations, 0);
        assert_eq!(emitter.typed_events.len(), 4);
        assert!(emitter.typed_events.iter().all(|event| match event {
            TypedEvent::RegisterRead { kind, .. }
            | TypedEvent::RegisterWrite { kind, .. }
            | TypedEvent::MemoryLoad { kind, .. }
            | TypedEvent::MemoryStore { kind, .. } => *kind == CAPABILITY_KIND,
            TypedEvent::Operation { .. } => false,
        }));
    }

    #[test]
    fn kind_width_and_memory_validation_fail_before_mutation() {
        let manifest = manifest(VALUE_KINDS, VALUE_OPERATIONS);
        let mut emitter = FakeEmitter::supporting_all();
        {
            let mut session = ArchitecturalValueSession::admit(
                &mut emitter,
                &manifest,
                ArchitecturalValueRequirements::new(&[CAPABILITY_KIND, SHADOW_KIND], &[]),
                &ResourceLimits::STANDARD,
            )
            .unwrap();
            let shadow = session
                .read_register(ArchitecturalRegisterDesc::new(CAP_REGISTER, SHADOW_KIND))
                .unwrap();
            assert!(matches!(
                session.write_register(
                    ArchitecturalRegisterDesc::new(CAP_REGISTER, CAPABILITY_KIND),
                    &shadow,
                ),
                Err(ArchitecturalValueError::KindMismatch { .. })
            ));
            assert!(matches!(
                session.read_register(ArchitecturalRegisterDesc::new(
                    CAP_REGISTER.resize(64),
                    CAPABILITY_KIND,
                )),
                Err(ArchitecturalValueError::RegisterWidthMismatch { .. })
            ));
            let mut wrong_width = memory_access(CAPABILITY_KIND);
            wrong_width.request.data_width_bits = 64;
            assert!(matches!(
                session.load(0x2000, wrong_width),
                Err(ArchitecturalValueError::MemoryWidthMismatch { .. })
            ));
            let mut invalid = memory_access(CAPABILITY_KIND);
            invalid.request.address_width_bits = 0;
            assert!(matches!(
                session.load(0x2000, invalid),
                Err(ArchitecturalValueError::InvalidMemoryRequest(_))
            ));
        }
        assert_eq!(emitter.ordinary_mutations, 0);
        assert_eq!(emitter.typed_events.len(), 1);
    }

    #[test]
    fn typed_operations_check_signatures_and_preserve_declared_results() {
        let manifest = manifest(VALUE_KINDS, VALUE_OPERATIONS);
        let mut emitter = FakeEmitter::supporting_all();
        {
            let mut session = ArchitecturalValueSession::admit(
                &mut emitter,
                &manifest,
                ArchitecturalValueRequirements::new(&[], &[SET_OFFSET, READ_TAG]),
                &ResourceLimits::STANDARD,
            )
            .unwrap();
            let capability = session
                .read_register(ArchitecturalRegisterDesc::new(
                    CAP_REGISTER,
                    CAPABILITY_KIND,
                ))
                .unwrap();

            assert!(matches!(
                session.operation(SET_OFFSET, &[]),
                Err(ArchitecturalValueError::OperationArgumentCount { .. })
            ));
            assert!(matches!(
                session.operation(
                    SET_OFFSET,
                    &[
                        ArchitecturalValueArgument::plain(9, ValueType::Int(128)),
                        ArchitecturalValueArgument::plain(3, ValueType::Int(64)),
                    ],
                ),
                Err(ArchitecturalValueError::OperationArgumentType { index: 0, .. })
            ));
            assert!(matches!(
                session.operation(
                    SET_OFFSET,
                    &[
                        ArchitecturalValueArgument::architectural(capability.clone()),
                        ArchitecturalValueArgument::plain(3, ValueType::Int(32)),
                    ],
                ),
                Err(ArchitecturalValueError::OperationArgumentType { index: 1, .. })
            ));

            let updated = session
                .operation(
                    SET_OFFSET,
                    &[
                        ArchitecturalValueArgument::architectural(capability),
                        ArchitecturalValueArgument::plain(3, ValueType::Int(64)),
                    ],
                )
                .unwrap();
            let ArchitecturalValueOperationResult::Architectural(updated) = updated else {
                panic!("typed operation returned the wrong semantic result variant");
            };
            assert_eq!(updated.kind(), CAPABILITY_KIND);

            let tag = session
                .operation(
                    READ_TAG,
                    &[ArchitecturalValueArgument::architectural(updated)],
                )
                .unwrap();
            assert!(matches!(
                tag,
                ArchitecturalValueOperationResult::Plain {
                    value_type: ValueType::Int(1),
                    ..
                }
            ));
        }
        assert_eq!(emitter.ordinary_mutations, 0);
        assert_eq!(
            emitter
                .typed_events
                .iter()
                .filter(|event| matches!(event, TypedEvent::Operation { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn unadmitted_kind_and_operation_fail_before_emission() {
        let manifest = manifest(VALUE_KINDS, VALUE_OPERATIONS);
        let mut emitter = FakeEmitter::supporting_all();
        {
            let mut session = ArchitecturalValueSession::admit(
                &mut emitter,
                &manifest,
                ArchitecturalValueRequirements::none(),
                &ResourceLimits::STANDARD,
            )
            .unwrap();
            assert_eq!(
                session.read_register(ArchitecturalRegisterDesc::new(
                    CAP_REGISTER,
                    CAPABILITY_KIND,
                )),
                Err(ArchitecturalValueError::KindNotAdmitted(CAPABILITY_KIND))
            );
            assert!(matches!(
                session.operation(READ_TAG, &[]),
                Err(ArchitecturalValueError::OperationNotAdmitted(READ_TAG))
            ));
        }
        assert_eq!(emitter.ordinary_mutations, 0);
        assert!(emitter.typed_events.is_empty());
    }
}

impl<V: Clone> ArchitecturalValue<V> {
    fn payload_clone(&self) -> V {
        self.payload.clone()
    }
}

/// Typed architectural register transfer target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArchitecturalRegisterDesc {
    pub register: RegisterDesc,
    pub kind: ArchitecturalValueKindId,
}

impl ArchitecturalRegisterDesc {
    pub const fn new(register: RegisterDesc, kind: ArchitecturalValueKindId) -> Self {
        Self { register, kind }
    }
}

/// Typed architectural memory transfer contract.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArchitecturalMemoryAccess {
    pub kind: ArchitecturalValueKindId,
    pub request: MemoryAccessRequest,
}

impl ArchitecturalMemoryAccess {
    pub const fn new(kind: ArchitecturalValueKindId, request: MemoryAccessRequest) -> Self {
        Self { kind, request }
    }
}

#[derive(Clone, Debug)]
enum ArchitecturalValueArgumentInner<V> {
    Plain { value: V, value_type: ValueType },
    Architectural(ArchitecturalValue<V>),
}

/// One runtime input to an architecture-owned typed operation.
#[derive(Clone, Debug)]
pub struct ArchitecturalValueArgument<V>(ArchitecturalValueArgumentInner<V>);

impl<V> ArchitecturalValueArgument<V> {
    pub fn plain(value: V, value_type: ValueType) -> Self {
        Self(ArchitecturalValueArgumentInner::Plain { value, value_type })
    }

    pub fn architectural(value: ArchitecturalValue<V>) -> Self {
        Self(ArchitecturalValueArgumentInner::Architectural(value))
    }

    pub const fn semantic_type(&self) -> SemanticValueType {
        match &self.0 {
            ArchitecturalValueArgumentInner::Plain { value_type, .. } => {
                SemanticValueType::Plain(*value_type)
            }
            ArchitecturalValueArgumentInner::Architectural(value) => {
                SemanticValueType::Architectural(value.kind)
            }
        }
    }
}

/// Result of an architecture-owned typed operation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use]
pub enum ArchitecturalValueOperationResult<V> {
    Plain { value: V, value_type: ValueType },
    Architectural(ArchitecturalValue<V>),
}

/// Bounded set of kinds and operations needed by one native semantic path.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArchitecturalValueRequirements<'a> {
    kinds: &'a [ArchitecturalValueKindId],
    operations: &'a [ArchitecturalValueOperationId],
}

impl<'a> ArchitecturalValueRequirements<'a> {
    pub const fn new(
        kinds: &'a [ArchitecturalValueKindId],
        operations: &'a [ArchitecturalValueOperationId],
    ) -> Self {
        Self { kinds, operations }
    }

    pub const fn none() -> Self {
        Self::new(&[], &[])
    }

    pub const fn kinds(self) -> &'a [ArchitecturalValueKindId] {
        self.kinds
    }

    pub const fn operations(self) -> &'a [ArchitecturalValueOperationId] {
        self.operations
    }
}

/// Admission or typed-use failure. Every use error is detected before invoking
/// an emitter mutation hook.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArchitecturalValueError {
    Manifest(ArchitecturalValueManifestError),
    LimitExceeded(LimitExceeded),
    BackendCapability(BackendCapabilityError),
    InvalidMemoryRequest(MemoryValidationError),
    UnknownKind(ArchitecturalValueKindId),
    UnknownOperation(ArchitecturalValueOperationId),
    KindNotAdmitted(ArchitecturalValueKindId),
    OperationNotAdmitted(ArchitecturalValueOperationId),
    RegisterWidthMismatch {
        kind: ArchitecturalValueKindId,
        expected: u16,
        actual: u16,
    },
    MemoryWidthMismatch {
        kind: ArchitecturalValueKindId,
        expected: u16,
        actual: u16,
    },
    KindMismatch {
        expected: ArchitecturalValueKindId,
        actual: ArchitecturalValueKindId,
    },
    OperationArgumentCount {
        operation: ArchitecturalValueOperationId,
        expected: usize,
        actual: usize,
    },
    OperationArgumentType {
        operation: ArchitecturalValueOperationId,
        index: usize,
        expected: SemanticValueType,
        actual: SemanticValueType,
    },
}

impl core::fmt::Display for ArchitecturalValueError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Manifest(error) => write!(formatter, "{error}"),
            Self::LimitExceeded(error) => write!(formatter, "{error}"),
            Self::BackendCapability(error) => write!(formatter, "{error}"),
            Self::InvalidMemoryRequest(error) => write!(formatter, "{error}"),
            _ => write!(formatter, "invalid architectural-value use: {self:?}"),
        }
    }
}

impl std::error::Error for ArchitecturalValueError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Manifest(error) => Some(error),
            Self::LimitExceeded(error) => Some(error),
            Self::BackendCapability(error) => Some(error),
            Self::InvalidMemoryRequest(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ArchitecturalValueManifestError> for ArchitecturalValueError {
    fn from(error: ArchitecturalValueManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<LimitExceeded> for ArchitecturalValueError {
    fn from(error: LimitExceeded) -> Self {
        Self::LimitExceeded(error)
    }
}

impl From<MemoryValidationError> for ArchitecturalValueError {
    fn from(error: MemoryValidationError) -> Self {
        Self::InvalidMemoryRequest(error)
    }
}

struct AdmittedArchitecturalValues {
    kinds: Vec<ArchitecturalValueKindId>,
    operations: Vec<ArchitecturalValueOperationId>,
}

fn preflight_architectural_values<E: IrEmitter>(
    emitter: &E,
    manifest: &ArchManifest,
    requirements: ArchitecturalValueRequirements<'_>,
    limits: &ResourceLimits,
) -> Result<AdmittedArchitecturalValues, ArchitecturalValueError> {
    manifest.validate_architectural_values(limits)?;
    let requirement_count = checked_cost(
        ResourceKind::Identifiers,
        limits.identifiers,
        [
            u64::try_from(requirements.kinds.len()).unwrap_or(u64::MAX),
            u64::try_from(requirements.operations.len()).unwrap_or(u64::MAX),
        ],
    )?;
    limits.check(ResourceKind::Identifiers, requirement_count)?;

    let mut kinds = requirements.kinds.to_vec();
    let mut operations = requirements.operations.to_vec();
    operations.sort_unstable();
    operations.dedup();

    for &kind in &kinds {
        if manifest.architectural_value_kind(kind).is_none() {
            return Err(ArchitecturalValueError::UnknownKind(kind));
        }
    }
    for &operation in &operations {
        let descriptor = manifest
            .architectural_value_operation(operation)
            .ok_or(ArchitecturalValueError::UnknownOperation(operation))?;
        for &value_type in descriptor.inputs.iter().chain([&descriptor.output]) {
            if let SemanticValueType::Architectural(kind) = value_type {
                kinds.push(kind);
            }
        }
    }
    limits.check(
        ResourceKind::Identifiers,
        u64::try_from(kinds.len().saturating_add(operations.len())).unwrap_or(u64::MAX),
    )?;
    kinds.sort_unstable();
    kinds.dedup();

    for &kind in &kinds {
        let descriptor = manifest
            .architectural_value_kind(kind)
            .ok_or(ArchitecturalValueError::UnknownKind(kind))?;
        if !emitter.supports_architectural_value_kind(descriptor) {
            return Err(ArchitecturalValueError::BackendCapability(
                BackendCapabilityError::new("architectural value kind").with_detail(format!(
                    "{} revision {} ({:?})",
                    descriptor.name,
                    descriptor.revision.get(),
                    descriptor.id
                )),
            ));
        }
    }
    for &operation in &operations {
        let descriptor = manifest
            .architectural_value_operation(operation)
            .ok_or(ArchitecturalValueError::UnknownOperation(operation))?;
        if !emitter.supports_architectural_value_operation(descriptor) {
            return Err(ArchitecturalValueError::BackendCapability(
                BackendCapabilityError::new("architectural value operation").with_detail(format!(
                    "{} revision {} ({:?})",
                    descriptor.name,
                    descriptor.revision.get(),
                    descriptor.id
                )),
            ));
        }
    }

    Ok(AdmittedArchitecturalValues { kinds, operations })
}

/// Checked typed-extension session. Construction completes manifest, resource,
/// and backend capability preflight before this type can expose mutation hooks.
pub struct ArchitecturalValueSession<'emitter, 'manifest, E: IrEmitter> {
    emitter: &'emitter mut E,
    manifest: &'manifest ArchManifest,
    admitted: AdmittedArchitecturalValues,
}

impl<'emitter, 'manifest, E: IrEmitter> ArchitecturalValueSession<'emitter, 'manifest, E> {
    /// Preflight all requirements and borrow the emitter only for an admitted
    /// typed session. Failure invokes no emitter mutation method.
    pub fn admit(
        emitter: &'emitter mut E,
        manifest: &'manifest ArchManifest,
        requirements: ArchitecturalValueRequirements<'_>,
        limits: &ResourceLimits,
    ) -> Result<Self, ArchitecturalValueError> {
        let admitted = preflight_architectural_values(&*emitter, manifest, requirements, limits)?;
        Ok(Self {
            emitter,
            manifest,
            admitted,
        })
    }

    fn kind(
        &self,
        id: ArchitecturalValueKindId,
    ) -> Result<ArchitecturalValueKindDesc, ArchitecturalValueError> {
        if self.admitted.kinds.binary_search(&id).is_err() {
            return Err(ArchitecturalValueError::KindNotAdmitted(id));
        }
        self.manifest
            .architectural_value_kind(id)
            .copied()
            .ok_or(ArchitecturalValueError::UnknownKind(id))
    }

    fn operation_desc(
        &self,
        id: ArchitecturalValueOperationId,
    ) -> Result<ArchitecturalValueOperationDesc, ArchitecturalValueError> {
        if self.admitted.operations.binary_search(&id).is_err() {
            return Err(ArchitecturalValueError::OperationNotAdmitted(id));
        }
        self.manifest
            .architectural_value_operation(id)
            .copied()
            .ok_or(ArchitecturalValueError::UnknownOperation(id))
    }

    fn payload_type(
        &self,
        semantic_type: SemanticValueType,
    ) -> Result<ValueType, ArchitecturalValueError> {
        match semantic_type {
            SemanticValueType::Plain(value_type) => Ok(value_type),
            SemanticValueType::Architectural(kind) => Ok(self.kind(kind)?.payload_type),
        }
    }

    pub fn read_register(
        &mut self,
        target: ArchitecturalRegisterDesc,
    ) -> Result<ArchitecturalValue<E::Value>, ArchitecturalValueError> {
        let descriptor = self.kind(target.kind)?;
        let expected = checked_plain_width(descriptor.payload_type)
            .expect("admitted kind has a validated payload type");
        if target.register.bits != expected {
            return Err(ArchitecturalValueError::RegisterWidthMismatch {
                kind: target.kind,
                expected,
                actual: target.register.bits,
            });
        }
        let payload = self
            .emitter
            .emit_architectural_register_read(&descriptor, target.register);
        Ok(ArchitecturalValue::from_backend(target.kind, payload))
    }

    pub fn write_register(
        &mut self,
        target: ArchitecturalRegisterDesc,
        value: &ArchitecturalValue<E::Value>,
    ) -> Result<(), ArchitecturalValueError> {
        let descriptor = self.kind(target.kind)?;
        if value.kind != target.kind {
            return Err(ArchitecturalValueError::KindMismatch {
                expected: target.kind,
                actual: value.kind,
            });
        }
        let expected = checked_plain_width(descriptor.payload_type)
            .expect("admitted kind has a validated payload type");
        if target.register.bits != expected {
            return Err(ArchitecturalValueError::RegisterWidthMismatch {
                kind: target.kind,
                expected,
                actual: target.register.bits,
            });
        }
        self.emitter.emit_architectural_register_write(
            &descriptor,
            target.register,
            value.payload_clone(),
        );
        Ok(())
    }

    pub fn load(
        &mut self,
        address: E::Value,
        access: ArchitecturalMemoryAccess,
    ) -> Result<ArchitecturalValue<E::Value>, ArchitecturalValueError> {
        let descriptor = self.kind(access.kind)?;
        access.request.validate()?;
        let expected = checked_plain_width(descriptor.payload_type)
            .expect("admitted kind has a validated payload type");
        if access.request.data_width_bits != expected {
            return Err(ArchitecturalValueError::MemoryWidthMismatch {
                kind: access.kind,
                expected,
                actual: access.request.data_width_bits,
            });
        }
        let payload =
            self.emitter
                .emit_architectural_memory_load(&descriptor, address, access.request);
        Ok(ArchitecturalValue::from_backend(access.kind, payload))
    }

    pub fn store(
        &mut self,
        address: E::Value,
        access: ArchitecturalMemoryAccess,
        value: &ArchitecturalValue<E::Value>,
    ) -> Result<(), ArchitecturalValueError> {
        let descriptor = self.kind(access.kind)?;
        if value.kind != access.kind {
            return Err(ArchitecturalValueError::KindMismatch {
                expected: access.kind,
                actual: value.kind,
            });
        }
        access.request.validate()?;
        let expected = checked_plain_width(descriptor.payload_type)
            .expect("admitted kind has a validated payload type");
        if access.request.data_width_bits != expected {
            return Err(ArchitecturalValueError::MemoryWidthMismatch {
                kind: access.kind,
                expected,
                actual: access.request.data_width_bits,
            });
        }
        self.emitter.emit_architectural_memory_store(
            &descriptor,
            address,
            value.payload_clone(),
            access.request,
        );
        Ok(())
    }

    pub fn operation(
        &mut self,
        operation: ArchitecturalValueOperationId,
        arguments: &[ArchitecturalValueArgument<E::Value>],
    ) -> Result<ArchitecturalValueOperationResult<E::Value>, ArchitecturalValueError> {
        let descriptor = self.operation_desc(operation)?;
        if arguments.len() != descriptor.inputs.len() {
            return Err(ArchitecturalValueError::OperationArgumentCount {
                operation,
                expected: descriptor.inputs.len(),
                actual: arguments.len(),
            });
        }
        for (index, (&expected, argument)) in descriptor.inputs.iter().zip(arguments).enumerate() {
            let actual = argument.semantic_type();
            if actual != expected {
                return Err(ArchitecturalValueError::OperationArgumentType {
                    operation,
                    index,
                    expected,
                    actual,
                });
            }
        }
        let mut payloads = Vec::with_capacity(arguments.len());
        for argument in arguments {
            payloads.push(match &argument.0 {
                ArchitecturalValueArgumentInner::Plain { value, .. } => value.clone(),
                ArchitecturalValueArgumentInner::Architectural(value) => value.payload_clone(),
            });
        }
        let output_payload_type = self.payload_type(descriptor.output)?;
        let output = self.emitter.emit_architectural_value_operation(
            &descriptor,
            &payloads,
            output_payload_type,
        );
        Ok(match descriptor.output {
            SemanticValueType::Plain(value_type) => ArchitecturalValueOperationResult::Plain {
                value: output,
                value_type,
            },
            SemanticValueType::Architectural(kind) => {
                ArchitecturalValueOperationResult::Architectural(ArchitecturalValue::from_backend(
                    kind, output,
                ))
            }
        })
    }
}
