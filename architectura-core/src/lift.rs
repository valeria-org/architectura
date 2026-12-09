//! Fallible trust-boundary types for decoding and instruction lifting.
//!
//! Decoder adapters and semantic definitions are allowed to be supplied at
//! runtime.  This module keeps failures at that boundary machine-readable: a
//! malformed instruction is not the same thing as a malformed semantic
//! program, and neither is the same thing as an unsupported instruction or a
//! backend which cannot preserve a required effect.

use core::fmt;

use crate::cond::Cond;
use crate::decoder::{
    DecodeContext, DecodeContextError, DecodeOutcome, Decoder, FlowClass, InsnView, RepPrefix,
    WriteMask,
};
use crate::limits::{LimitExceeded, ResourceKind, ResourceLimits};
use crate::manifest::ArchManifest;
use crate::memory::{
    AddressSpaceManifestError, CompareExchangeFailureOrdering, FenceRequest, GuardPolicy,
    MayFaultPolicy, MemoryAccessClass, MemoryAccessRequest, MemoryAlignment, MemoryOrdering,
    MemoryValidationError, MemoryVolatility,
};
use crate::mode::{CpuMode, ModeProfile};
use crate::operand::{
    AddrSpace, DecodedImmediate, ImmediateNarrowingError, MemoryView, OperandView,
    SystemRegisterSelector, Writeback,
};
use crate::ops::RoundMode;
use crate::register::{RegisterDesc, RegisterWritePolicy};
use crate::vm_verify::{VerifyErrorKind, VerifyErrors};

/// Coarse normalized operand kind used by decoded-input diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OperandKind {
    Register,
    Immediate,
    SystemRegister,
    Memory,
    Condition,
    RegisterList,
}

/// Shape a semantic implementation requires from one decoded operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OperandConstraint {
    /// Any non-empty normalized operand accepted by `LiftCtx::read_operand`.
    Readable,
    /// A register or memory destination.
    Writable,
    Register,
    Immediate,
    SystemRegister,
    Memory,
    /// A register or memory operand from which an effective address can be
    /// materialized.
    Address,
}

/// Why a normalized decoded instruction was rejected before emission.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MalformedDecodedInput {
    ZeroInstructionLength,
    ZeroDominantOperandWidth,
    InstructionAddressMismatch {
        decoded: u64,
        context: u64,
    },
    NextAddressMismatch {
        decoded: u64,
        context: u64,
    },
    InconsistentInstructionRange {
        address: u64,
        next_address: u64,
        byte_len: usize,
    },
    InvalidModeWidth {
        field: &'static str,
        value: u16,
    },
    UnknownMode {
        mode: CpuMode,
    },
    ModeProfileMismatch {
        mode: CpuMode,
    },
    InvalidAddressSpaceManifest(AddressSpaceManifestError),
    InvalidDecodeContext(DecodeContextError),
    MissingOperand {
        operand: usize,
        operand_count: usize,
    },
    OperandCountMismatch {
        expected: usize,
        actual: usize,
    },
    UnexpectedOperand {
        operand: usize,
        expected: OperandConstraint,
        actual: OperandKind,
    },
    OperandWidthNotAllowed {
        operand: usize,
        actual: u16,
        allowed: Vec<u16>,
    },
    OperandWidthMismatch {
        operand: usize,
        actual: u16,
        expected_operand: usize,
        expected: u16,
    },
    ZeroOperandWidth {
        operand: usize,
        kind: OperandKind,
    },
    EmptyRegisterList {
        operand: usize,
    },
    ZeroMemoryIndexScale {
        operand: usize,
    },
    WritebackRequiresBase {
        operand: usize,
    },
    RegisterSliceOverflow {
        operand: usize,
        offset: u16,
        bits: u16,
    },
    InvalidMemoryRequest {
        operand: usize,
        error: MemoryValidationError,
    },
    MissingPredicate,
    InvalidVectorShape {
        element_bits: u16,
        lanes: u16,
    },
    InvalidOperandLane {
        operand: usize,
        element_bits: u16,
        lane: u32,
        lane_count: Option<u16>,
    },
    InvalidRegisterShift {
        operand: usize,
        amount: u32,
        width: u16,
    },
    /// A decoder alignment requirement names no address-bearing operand, is not
    /// a power of two in 2..=128 bytes, or names a waiver outside the manifest.
    InvalidMemoryAlignment {
        operand: u8,
        bytes: u16,
    },
    /// A decoder memory-fault-suppression map names an operand that is not a
    /// memory operand, appears without a write mask, or does not tile the
    /// operand ([`crate::MemoryFaultSuppression::fits`]).
    InvalidMemoryFaultSuppression {
        operand: usize,
    },
    InvalidImmediate {
        operand: usize,
        requirement: &'static str,
        value: u64,
    },
    ImmediateNarrowing {
        operand: usize,
        error: ImmediateNarrowingError,
    },
    SystemRegisterArchitectureMismatch {
        operand: usize,
        expected: crate::Architecture,
        actual: crate::Architecture,
    },
}

impl fmt::Display for MalformedDecodedInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroInstructionLength => f.write_str("decoded instruction has zero length"),
            Self::ZeroDominantOperandWidth => {
                f.write_str("decoded instruction has zero dominant operand width")
            }
            Self::InstructionAddressMismatch { decoded, context } => write!(
                f,
                "decoded instruction address {decoded:#x} does not match lift context address {context:#x}"
            ),
            Self::NextAddressMismatch { decoded, context } => write!(
                f,
                "decoded next address {decoded:#x} does not match lift context next address {context:#x}"
            ),
            Self::InconsistentInstructionRange {
                address,
                next_address,
                byte_len,
            } => write!(
                f,
                "decoded instruction at {address:#x} has byte length {byte_len} but next address {next_address:#x}"
            ),
            Self::InvalidModeWidth { field, value } => {
                write!(f, "mode profile field {field} has invalid width {value}")
            }
            Self::UnknownMode { mode } => {
                write!(f, "architecture manifest does not declare CPU mode {mode:?}")
            }
            Self::ModeProfileMismatch { mode } => write!(
                f,
                "lift context profile does not match the manifest profile for CPU mode {mode:?}"
            ),
            Self::InvalidAddressSpaceManifest(error) => write!(f, "{error}"),
            Self::InvalidDecodeContext(error) => write!(f, "invalid decode context: {error}"),
            Self::MissingOperand {
                operand,
                operand_count,
            } => write!(
                f,
                "semantic implementation requires operand {operand}, but the instruction has {operand_count} operands"
            ),
            Self::OperandCountMismatch { expected, actual } => write!(
                f,
                "semantic implementation requires exactly {expected} operands, but the instruction has {actual} operands"
            ),
            Self::UnexpectedOperand {
                operand,
                expected,
                actual,
            } => write!(
                f,
                "operand {operand} is {actual:?}; semantic implementation requires {expected:?}"
            ),
            Self::OperandWidthNotAllowed {
                operand,
                actual,
                allowed,
            } => write!(
                f,
                "operand {operand} has width {actual}; semantic implementation admits only {allowed:?}"
            ),
            Self::OperandWidthMismatch {
                operand,
                actual,
                expected_operand,
                expected,
            } => write!(
                f,
                "operand {operand} has width {actual}, but operand {expected_operand} has required matching width {expected}"
            ),
            Self::ZeroOperandWidth { operand, kind } => {
                write!(f, "operand {operand} ({kind:?}) has zero width")
            }
            Self::EmptyRegisterList { operand } => {
                write!(f, "operand {operand} is an empty register list")
            }
            Self::ZeroMemoryIndexScale { operand } => {
                write!(f, "memory operand {operand} has a zero index scale")
            }
            Self::WritebackRequiresBase { operand } => {
                write!(f, "memory operand {operand} requests writeback without a base register")
            }
            Self::RegisterSliceOverflow {
                operand,
                offset,
                bits,
            } => write!(
                f,
                "register slice in operand {operand} exceeds the 16-bit register coordinate space: offset {offset} + width {bits}"
            ),
            Self::InvalidMemoryRequest { operand, error } => {
                write!(f, "memory operand {operand} has an invalid access contract: {error}")
            }
            Self::MissingPredicate => {
                f.write_str("semantic implementation requires an instruction predicate")
            }
            Self::InvalidVectorShape {
                element_bits,
                lanes,
            } => write!(
                f,
                "decoded vector shape has {element_bits}-bit elements and {lanes} lanes"
            ),
            Self::InvalidOperandLane {
                operand,
                element_bits,
                lane,
                lane_count,
            } => write!(
                f,
                "operand {operand} has invalid {element_bits}-bit lane {lane} (instruction lane count {lane_count:?})"
            ),
            Self::InvalidRegisterShift {
                operand,
                amount,
                width,
            } => write!(
                f,
                "operand {operand} has register shift {amount}, which is outside its {width}-bit width"
            ),
            Self::InvalidMemoryAlignment { operand, bytes } => write!(
                f,
                "operand {operand} has an invalid {bytes}-byte alignment requirement"
            ),
            Self::InvalidMemoryFaultSuppression { operand } => write!(
                f,
                "operand {operand} has an invalid memory fault suppression map"
            ),
            Self::InvalidImmediate {
                operand,
                requirement,
                value,
            } => write!(
                f,
                "immediate operand {operand} has value {value}, which violates {requirement}"
            ),
            Self::ImmediateNarrowing { operand, error } => {
                write!(f, "immediate operand {operand} cannot be narrowed: {error}")
            }
            Self::SystemRegisterArchitectureMismatch {
                operand,
                expected,
                actual,
            } => write!(
                f,
                "operand {operand} system-register selector belongs to architecture {actual:?}, expected {expected:?}"
            ),
        }
    }
}

impl std::error::Error for MalformedDecodedInput {}

/// Stable reason that an instruction has no executable semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnsupportedSemanticsReason {
    MissingTableEntry,
    MissingProgram,
    NativeProviderUnavailable,
    RequiredFeatureUnavailable,
    ExplicitlyUnsupported,
    /// The selected semantic contract deliberately prohibits recompilation.
    RecompilationDisallowed,
}

/// An instruction was decoded successfully but archsem has no admitted
/// semantic implementation for it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnsupportedSemantics {
    pub mnemonic: String,
    pub reason: UnsupportedSemanticsReason,
}

impl UnsupportedSemantics {
    pub fn new(mnemonic: impl Into<String>, reason: UnsupportedSemanticsReason) -> Self {
        Self {
            mnemonic: mnemonic.into(),
            reason,
        }
    }
}

impl fmt::Display for UnsupportedSemantics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "semantics for {:?} are unsupported ({:?})",
            self.mnemonic, self.reason
        )
    }
}

impl std::error::Error for UnsupportedSemantics {}

/// Decoder-side failure class. Adapters with richer diagnostics can preserve
/// their message while still exposing a stable category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DecoderFailureKind {
    NoInstruction,
    InvalidEncoding,
    TruncatedInput,
    UnsupportedMode,
    AdapterFailure,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecoderFailure {
    pub kind: DecoderFailureKind,
    pub address: u64,
    pub available_bytes: usize,
    pub detail: Option<String>,
}

impl DecoderFailure {
    pub fn new(kind: DecoderFailureKind, address: u64, available_bytes: usize) -> Self {
        Self {
            kind,
            address,
            available_bytes,
            detail: None,
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }
}

impl fmt::Display for DecoderFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "decoder failed at {:#x} with {:?} ({} bytes available)",
            self.address, self.kind, self.available_bytes
        )?;
        if let Some(detail) = &self.detail {
            write!(f, ": {detail}")?;
        }
        Ok(())
    }
}

impl std::error::Error for DecoderFailure {}

/// A target emitter cannot preserve a semantic requirement exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BackendCapabilityError {
    pub capability: String,
    pub detail: Option<String>,
}

impl BackendCapabilityError {
    pub fn new(capability: impl Into<String>) -> Self {
        Self {
            capability: capability.into(),
            detail: None,
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }
}

impl fmt::Display for BackendCapabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "backend does not support {:?}", self.capability)?;
        if let Some(detail) = &self.detail {
            write!(f, ": {detail}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BackendCapabilityError {}

/// Admit an ordinary lowering contract before an emitter opens an instruction
/// boundary. Form preservation is intentionally rejected here: only an
/// operand-free `@preserve_form` program can prove the retained source-form
/// boundary needed by [`preflight_preserved_opaque_form`].
pub fn preflight_recompilation_disposition<E: crate::IrEmitter>(
    emitter: &E,
    mnemonic: &str,
    disposition: crate::RecompilationDisposition,
) -> Result<(), LiftError> {
    if !disposition.allows_lowering() {
        return Err(LiftError::unsupported(
            mnemonic,
            UnsupportedSemanticsReason::RecompilationDisallowed,
        ));
    }
    emitter.preflight_recompilation_disposition(disposition)?;
    Ok(())
}

/// Admit one exact source-form-preserving opaque boundary before it can open an
/// instruction boundary. The descriptor is validated with zero arguments here,
/// not delegated to a later emitter callback, so an adapter cannot accept a
/// form-preservation request and then reinterpret it as an operand-bearing or
/// pure fall-through operation.
pub fn preflight_preserved_opaque_form<E: crate::IrEmitter>(
    emitter: &E,
    mnemonic: &str,
    disposition: crate::RecompilationDisposition,
    descriptor: &crate::OpaqueIntrinsic,
    limits: &ResourceLimits,
) -> Result<(), LiftError> {
    if !disposition.requires_form_preservation() {
        return Err(LiftError::unsupported(
            mnemonic,
            UnsupportedSemanticsReason::RecompilationDisallowed,
        ));
    }
    descriptor
        .validate_with_limits(0, limits)
        .map_err(|error| {
            BackendCapabilityError::new("preserved opaque instruction form")
                .with_detail(format!("invalid zero-operand opaque descriptor: {error}"))
        })?;
    emitter.preflight_preserved_opaque_form(descriptor)?;
    emitter.preflight_opaque_contract(descriptor)?;
    Ok(())
}

/// Public instruction-lifting failure taxonomy.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LiftError {
    UnsupportedSemantics(UnsupportedSemantics),
    MalformedDecodedInput(MalformedDecodedInput),
    MalformedSemantics(VerifyErrors),
    DecoderFailure(DecoderFailure),
    ResourceExhaustion(LimitExceeded),
    BackendCapability(BackendCapabilityError),
    ChoiceBinding(crate::ChoiceBindingError),
    MalformedControl(crate::ControlValidationError),
}

impl LiftError {
    /// Convert verifier diagnostics while retaining resource exhaustion as its
    /// own public class rather than misreporting it as malformed semantics.
    pub fn semantic_verification(errors: VerifyErrors) -> Self {
        if let Some(limit) = errors.diagnostics().iter().find_map(|diagnostic| {
            if let VerifyErrorKind::LimitExceeded(limit) = &diagnostic.kind {
                Some(*limit)
            } else {
                None
            }
        }) {
            Self::ResourceExhaustion(limit)
        } else {
            Self::MalformedSemantics(errors)
        }
    }

    pub fn unsupported(mnemonic: impl Into<String>, reason: UnsupportedSemanticsReason) -> Self {
        Self::UnsupportedSemantics(UnsupportedSemantics::new(mnemonic, reason))
    }
}

impl fmt::Display for LiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSemantics(error) => write!(f, "{error}"),
            Self::MalformedDecodedInput(error) => {
                write!(f, "malformed decoded instruction: {error}")
            }
            Self::MalformedSemantics(error) => write!(f, "{error}"),
            Self::DecoderFailure(error) => write!(f, "{error}"),
            Self::ResourceExhaustion(error) => write!(f, "resource limit exceeded: {error}"),
            Self::BackendCapability(error) => write!(f, "{error}"),
            Self::ChoiceBinding(error) => write!(f, "persistent choice preflight failed: {error}"),
            Self::MalformedControl(error) => write!(f, "invalid control transfer: {error}"),
        }
    }
}

impl std::error::Error for LiftError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnsupportedSemantics(error) => Some(error),
            Self::MalformedDecodedInput(error) => Some(error),
            Self::MalformedSemantics(error) => Some(error),
            Self::DecoderFailure(error) => Some(error),
            Self::ResourceExhaustion(error) => Some(error),
            Self::BackendCapability(error) => Some(error),
            Self::ChoiceBinding(error) => Some(error),
            Self::MalformedControl(error) => Some(error),
        }
    }
}

impl From<MalformedDecodedInput> for LiftError {
    fn from(value: MalformedDecodedInput) -> Self {
        Self::MalformedDecodedInput(value)
    }
}

impl From<VerifyErrors> for LiftError {
    fn from(value: VerifyErrors) -> Self {
        Self::semantic_verification(value)
    }
}

impl From<DecoderFailure> for LiftError {
    fn from(value: DecoderFailure) -> Self {
        Self::DecoderFailure(value)
    }
}

impl From<LimitExceeded> for LiftError {
    fn from(value: LimitExceeded) -> Self {
        Self::ResourceExhaustion(value)
    }
}

impl From<crate::ControlValidationError> for LiftError {
    fn from(value: crate::ControlValidationError) -> Self {
        Self::MalformedControl(value)
    }
}

impl From<BackendCapabilityError> for LiftError {
    fn from(value: BackendCapabilityError) -> Self {
        Self::BackendCapability(value)
    }
}

impl From<crate::ChoiceBindingError> for LiftError {
    fn from(value: crate::ChoiceBindingError) -> Self {
        Self::ChoiceBinding(value)
    }
}

/// Immutable, owned snapshot of the normalized decoder surface admitted by a
/// lifting preflight.
///
/// Validation and execution both use this snapshot. A decoder adapter is never
/// queried again after preflight, which prevents partial emission if a mutable
/// or otherwise inconsistent external view changes between the two phases.
#[derive(Clone, Debug)]
pub struct ValidatedInsn {
    operands: Vec<OperandView>,
    operand_width: u16,
    flow_control: FlowClass,
    byte_len: usize,
    address: u64,
    next_address: u64,
    predicate: Option<Cond>,
    rep_prefix: Option<RepPrefix>,
    has_lock_prefix: bool,
    vector_shape: Option<(u16, u16)>,
    operand_lanes: Vec<Option<(u16, u32)>>,
    operand_shifts: Vec<Option<u32>>,
    operand_register_shifts: Vec<Option<crate::RegisterShift>>,
    operand_register_extensions: Vec<Option<crate::RegisterExtend>>,
    operand_vector_bits: Vec<Option<u16>>,
    write_mask: Option<WriteMask>,
    memory_fault_suppression: Vec<Option<crate::MemoryFaultSuppression>>,
    register_write_policies: Vec<RegisterWritePolicy>,
    atomic_ordering: MemoryOrdering,
    compare_exchange_failure_ordering: CompareExchangeFailureOrdering,
    aarch64_load_barrier_read_excluded: bool,
    aarch64_non_temporal_pair_read: bool,
    structured_writeback_in_program: bool,
    aarch64_prefetch_ir_enabled: bool,
    aarch64_gcs_implemented: bool,
    aarch64_apple_apflg_implemented: bool,
    aarch64_apple_prsv_implemented: bool,
    aarch64_apple_afp_implemented: bool,
    aarch64_apple_afp_fmul_enabled: bool,
    aarch64_apple_afp_minmax_enabled: bool,
    aarch64_rprfm_implemented: bool,
    fence_request: Option<FenceRequest>,
    broadcast: bool,
    embedded_rounding: Option<RoundMode>,
    suppresses_all_exceptions: bool,
    mvex: Option<crate::decoder::MvexDecorators>,
    /// The validated lift context's mode, reduced to the one fact a program may
    /// branch on. Taken from the [`ModeProfile`] rather than from the decoded
    /// view: the profile is the mode the caller declared and `validate_context`
    /// checked against the manifest.
    mode_addr_bits: u16,
    required_address_bits: Option<u16>,
    memory_alignment: Option<crate::MemoryAlignmentRequirement>,
    memory_alignment_on_operand_use: bool,
    memory_alignment_mask_lanes: Option<u8>,
    operand_size_attribute: Option<u16>,
    implicit_address_segment: Option<crate::Segment>,
    /// Raw bytes, retained only when they cover exactly `byte_len`.
    encoding: Option<crate::InsnEncoding>,
}

impl ValidatedInsn {
    pub fn use_structured_writeback_in_program(&mut self) {
        self.structured_writeback_in_program = true;
    }

    /// Append architecture-generated inputs to a semantic program without
    /// exposing them as decoded operands to callers of the decoder.
    pub fn append_program_operands(
        &mut self,
        arch: &ArchManifest,
        profile: &ModeProfile,
        extra: &[OperandView],
        limits: &ResourceLimits,
    ) -> Result<(), LiftError> {
        let cost = self
            .operands
            .iter()
            .chain(extra)
            .fold(0u64, |cost, operand| {
                let members = match operand {
                    OperandView::MultiReg(registers) => registers.len() as u64,
                    _ => 0,
                };
                cost.saturating_add(1).saturating_add(members)
            });
        limits.check(ResourceKind::InstructionOperands, cost)?;
        for (index, operand) in extra.iter().enumerate() {
            validate_operand(arch, profile, self.operands.len() + index, operand)?;
        }
        for operand in extra {
            self.operands.push(operand.clone());
            self.operand_lanes.push(None);
            self.operand_shifts.push(None);
            self.operand_register_shifts.push(None);
            self.operand_register_extensions.push(None);
            self.operand_vector_bits.push(None);
            self.memory_fault_suppression.push(None);
            self.register_write_policies
                .push(RegisterWritePolicy::Default);
        }
        Ok(())
    }

    /// Snapshot and validate a decoded instruction and its lift context under
    /// finite caller-selected limits. No emitter is available at this phase.
    pub fn new(
        arch: &ArchManifest,
        mode: CpuMode,
        profile: &ModeProfile,
        insn: &dyn InsnView,
        limits: &ResourceLimits,
    ) -> Result<Self, LiftError> {
        validate_context(arch, mode, profile)?;

        let operand_count = insn.operand_count();
        limits.check(
            ResourceKind::InstructionOperands,
            u64::try_from(operand_count).unwrap_or(u64::MAX),
        )?;

        let byte_len = insn.byte_len();
        limits.check(
            ResourceKind::InstructionBytes,
            u64::try_from(byte_len).unwrap_or(u64::MAX),
        )?;
        if byte_len == 0 {
            return Err(MalformedDecodedInput::ZeroInstructionLength.into());
        }

        let address = insn.address();
        let next_address = insn.next_address();
        let expected_next = u64::try_from(byte_len)
            .ok()
            .map(|length| address.wrapping_add(length));
        if expected_next != Some(next_address) {
            return Err(MalformedDecodedInput::InconsistentInstructionRange {
                address,
                next_address,
                byte_len,
            }
            .into());
        }

        let operand_width = insn.operand_width();
        if operand_width == 0 {
            return Err(MalformedDecodedInput::ZeroDominantOperandWidth.into());
        }

        let vector_shape = insn.vector_shape();
        if let Some((element_bits, lanes)) = vector_shape
            && (element_bits == 0 || lanes == 0)
        {
            return Err(MalformedDecodedInput::InvalidVectorShape {
                element_bits,
                lanes,
            }
            .into());
        }

        let mut operands = Vec::with_capacity(operand_count);
        let mut operand_lanes = Vec::with_capacity(operand_count);
        let mut operand_shifts = Vec::with_capacity(operand_count);
        let mut operand_register_shifts = Vec::with_capacity(operand_count);
        let mut operand_register_extensions = Vec::with_capacity(operand_count);
        let mut operand_vector_bits = Vec::with_capacity(operand_count);
        let mut register_write_policies = Vec::with_capacity(operand_count);
        let mut memory_fault_suppression = Vec::with_capacity(operand_count);
        let mut normalized_operand_cost = u64::try_from(operand_count).unwrap_or(u64::MAX);
        let write_mask = insn.write_mask();

        for index in 0..operand_count {
            let operand = insn.operand(index);
            validate_operand(arch, profile, index, &operand)?;
            if let OperandView::MultiReg(registers) = &operand {
                normalized_operand_cost = normalized_operand_cost
                    .checked_add(u64::try_from(registers.len()).unwrap_or(u64::MAX))
                    .ok_or_else(|| {
                        LimitExceeded::new(
                            ResourceKind::InstructionOperands,
                            limits.instruction_operands,
                            u64::MAX,
                        )
                    })?;
                limits.check(ResourceKind::InstructionOperands, normalized_operand_cost)?;
            }

            let lane = insn.operand_lane(index);
            if let Some((element_bits, lane_index)) = lane {
                // An indexed operand can have a different arrangement from the
                // instruction's dominant/result shape.  For example, AArch64
                // `SQDMULL Vd.4S, Vn.4H, Vm.H[7]` produces four 32-bit lanes but
                // selects from all eight 16-bit lanes of the independent
                // 128-bit `Vm` register.  Prefer the indexed operand's actual
                // storage width; the instruction shape remains a fallback for
                // decoder views that cannot expose such storage.
                let lane_count = match &operand {
                    OperandView::Register(register) => register.bits.checked_div(element_bits),
                    OperandView::MultiReg(registers) => {
                        registers.iter().try_fold(u16::MAX, |minimum, register| {
                            register
                                .bits
                                .checked_div(element_bits)
                                .map(|lanes| minimum.min(lanes))
                        })
                    }
                    _ => vector_shape.map(|(_, lanes)| lanes),
                };
                if element_bits == 0
                    || lane_count.is_some_and(|lanes| lane_index >= u32::from(lanes))
                {
                    return Err(MalformedDecodedInput::InvalidOperandLane {
                        operand: index,
                        element_bits,
                        lane: lane_index,
                        lane_count,
                    }
                    .into());
                }
            }

            operand_lanes.push(lane);
            operand_shifts.push(insn.operand_shift(index));
            let register_shift = insn.operand_register_shift(index);
            if let (
                Some(shift),
                OperandView::Register(RegisterDesc {
                    bits: register_bits,
                    ..
                }),
            ) = (register_shift, &operand)
                && shift.amount >= u32::from(*register_bits)
            {
                return Err(MalformedDecodedInput::InvalidRegisterShift {
                    operand: index,
                    amount: shift.amount,
                    width: *register_bits,
                }
                .into());
            }
            operand_register_shifts.push(register_shift);
            operand_register_extensions.push(insn.operand_register_extension(index));
            operand_vector_bits.push(insn.operand_vector_bits(index));
            register_write_policies.push(insn.register_write_policy(index));
            let suppression = insn.memory_fault_suppression(index);
            if let Some(map) = suppression {
                let fits = match &operand {
                    OperandView::Memory(memory) => map.fits(memory.size_bits),
                    _ => false,
                };
                if !fits || write_mask.is_none() {
                    return Err(MalformedDecodedInput::InvalidMemoryFaultSuppression {
                        operand: index,
                    }
                    .into());
                }
            }
            memory_fault_suppression.push(suppression);
            operands.push(operand);
        }

        let memory_alignment = insn.memory_alignment();
        let memory_alignment_mask_lanes = insn.memory_alignment_mask_lanes();
        if let Some(requirement) = memory_alignment {
            let addressable = matches!(
                operands.get(usize::from(requirement.operand)),
                Some(OperandView::Memory(_) | OperandView::Register(_))
            );
            let waiver_valid = requirement
                .waiver
                .is_none_or(|waiver| waiver.bit < waiver.register.bits.min(64));
            let mask_valid = memory_alignment_mask_lanes
                .is_none_or(|lanes| (1..=64).contains(&lanes) && write_mask.is_some());
            if !addressable
                || !requirement.bytes.is_power_of_two()
                || !(2..=128).contains(&requirement.bytes)
                || !waiver_valid
                || !mask_valid
            {
                return Err(MalformedDecodedInput::InvalidMemoryAlignment {
                    operand: requirement.operand,
                    bytes: requirement.bytes,
                }
                .into());
            }
        }

        Ok(Self {
            operands,
            operand_width,
            flow_control: insn.flow_control(),
            byte_len,
            address,
            next_address,
            predicate: insn.predicate(),
            rep_prefix: insn.rep_prefix(),
            has_lock_prefix: insn.has_lock_prefix(),
            vector_shape,
            operand_lanes,
            operand_shifts,
            operand_register_shifts,
            operand_register_extensions,
            operand_vector_bits,
            write_mask,
            memory_fault_suppression,
            register_write_policies,
            atomic_ordering: insn.atomic_ordering(),
            compare_exchange_failure_ordering: insn.compare_exchange_failure_ordering(),
            aarch64_load_barrier_read_excluded: insn.aarch64_load_barrier_read_excluded(),
            aarch64_non_temporal_pair_read: insn.aarch64_non_temporal_pair_read(),
            structured_writeback_in_program: insn.structured_writeback_in_program(),
            aarch64_prefetch_ir_enabled: insn.aarch64_prefetch_ir_enabled(),
            aarch64_gcs_implemented: insn.aarch64_gcs_implemented(),
            aarch64_apple_apflg_implemented: insn.aarch64_apple_apflg_implemented(),
            aarch64_apple_prsv_implemented: insn.aarch64_apple_prsv_implemented(),
            aarch64_apple_afp_implemented: insn.aarch64_apple_afp_implemented(),
            aarch64_apple_afp_fmul_enabled: insn.aarch64_apple_afp_fmul_enabled(),
            aarch64_apple_afp_minmax_enabled: insn.aarch64_apple_afp_minmax_enabled(),
            aarch64_rprfm_implemented: insn.aarch64_rprfm_implemented(),
            fence_request: insn.fence_request(),
            broadcast: insn.is_broadcast(),
            embedded_rounding: insn.embedded_rounding(),
            suppresses_all_exceptions: insn.suppresses_all_exceptions(),
            mvex: insn.mvex(),
            mode_addr_bits: profile.addr_bits,
            required_address_bits: insn.required_address_bits(),
            memory_alignment,
            memory_alignment_on_operand_use: insn.memory_alignment_on_operand_use(),
            memory_alignment_mask_lanes,
            operand_size_attribute: insn
                .operand_size_attribute()
                .filter(|bits| matches!(*bits, 16 | 32 | 64)),
            implicit_address_segment: insn.implicit_address_segment(),
            encoding: insn
                .encoding()
                .filter(|encoding| encoding.as_bytes().len() == byte_len),
        })
    }

    /// Retain the code image's bytes at this instruction as its encoding when
    /// the decoded view carried none, so encoding-derived leaves
    /// ([`crate::vm::ImmExprRef::X86FpuOpcode`], `InsnWord`) evaluate from the
    /// image as the hand-written x87 routes did. An unreadable image leaves the
    /// encoding absent.
    pub(crate) fn retain_image_encoding(&mut self, image: &dyn crate::ctx::ImageReader) {
        if self.encoding.is_some() || self.byte_len > crate::InsnEncoding::MAX_BYTES {
            return;
        }
        let mut buffer = [0u8; crate::InsnEncoding::MAX_BYTES];
        let bytes = &mut buffer[..self.byte_len];
        if image.read_bytes(self.address, bytes) {
            self.encoding = crate::InsnEncoding::new(bytes);
        }
    }

    pub fn operands(&self) -> &[OperandView] {
        &self.operands
    }

    /// Ensure the immutable decoder snapshot belongs to the instruction
    /// boundary represented by a [`LiftCtx`](crate::LiftCtx). Keeping this
    /// check separate from construction lets validators inspect snapshots while
    /// every executable lifting entry point rejects a mismatched context before
    /// exposing an emitter.
    pub fn validate_lift_addresses(&self, insn_va: u64, next_va: u64) -> Result<(), LiftError> {
        if self.address != insn_va {
            return Err(MalformedDecodedInput::InstructionAddressMismatch {
                decoded: self.address,
                context: insn_va,
            }
            .into());
        }
        if self.next_address != next_va {
            return Err(MalformedDecodedInput::NextAddressMismatch {
                decoded: self.next_address,
                context: next_va,
            }
            .into());
        }
        Ok(())
    }

    pub fn require_operand(
        &self,
        operand: usize,
        expected: OperandConstraint,
    ) -> Result<&OperandView, LiftError> {
        let Some(actual) = self.operands.get(operand) else {
            return Err(MalformedDecodedInput::MissingOperand {
                operand,
                operand_count: self.operands.len(),
            }
            .into());
        };
        let accepted = match expected {
            OperandConstraint::Readable => !matches!(actual, OperandView::SystemRegister(_)),
            OperandConstraint::Writable => {
                matches!(actual, OperandView::Register(_) | OperandView::Memory(_))
            }
            OperandConstraint::Register => matches!(actual, OperandView::Register(_)),
            OperandConstraint::Immediate => matches!(actual, OperandView::Immediate(_)),
            OperandConstraint::SystemRegister => {
                matches!(actual, OperandView::SystemRegister(_))
            }
            OperandConstraint::Memory => matches!(actual, OperandView::Memory(_)),
            OperandConstraint::Address => {
                matches!(actual, OperandView::Register(_) | OperandView::Memory(_))
            }
        };
        if accepted {
            Ok(actual)
        } else {
            Err(MalformedDecodedInput::UnexpectedOperand {
                operand,
                expected,
                actual: operand_kind(actual),
            }
            .into())
        }
    }

    pub fn require_predicate(&self) -> Result<Cond, LiftError> {
        self.predicate
            .ok_or_else(|| MalformedDecodedInput::MissingPredicate.into())
    }

    /// Borrow the exact canonical immediate without narrowing its declared
    /// 1..=512-bit domain.
    pub fn immediate(&self, operand: usize) -> Result<&DecodedImmediate, LiftError> {
        match self.require_operand(operand, OperandConstraint::Immediate)? {
            OperandView::Immediate(immediate) => Ok(immediate),
            _ => unreachable!("require_operand admitted only an immediate"),
        }
    }

    /// Explicit checked narrowing for semantic consumers whose architectural
    /// field is defined to fit 64 bits.
    pub fn immediate_u64(&self, operand: usize) -> Result<u64, LiftError> {
        self.immediate(operand)?
            .try_u64()
            .map_err(|error| MalformedDecodedInput::ImmediateNarrowing { operand, error }.into())
    }

    /// Return an architecture-qualified system-register selector without
    /// treating the selected state as an ordinary register value.
    pub fn system_register(&self, operand: usize) -> Result<SystemRegisterSelector, LiftError> {
        match self.require_operand(operand, OperandConstraint::SystemRegister)? {
            OperandView::SystemRegister(selector) => Ok(*selector),
            _ => unreachable!("require_operand admitted only a system register"),
        }
    }
}

impl InsnView for ValidatedInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, i: usize) -> OperandView {
        self.operands[i].clone()
    }

    fn operand_width(&self) -> u16 {
        self.operand_width
    }

    fn flow_control(&self) -> FlowClass {
        self.flow_control
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn next_address(&self) -> u64 {
        self.next_address
    }

    fn predicate(&self) -> Option<Cond> {
        self.predicate
    }

    fn rep_prefix(&self) -> Option<RepPrefix> {
        self.rep_prefix
    }

    fn has_lock_prefix(&self) -> bool {
        self.has_lock_prefix
    }

    fn vector_shape(&self) -> Option<(u16, u16)> {
        self.vector_shape
    }

    fn operand_lane(&self, i: usize) -> Option<(u16, u32)> {
        self.operand_lanes.get(i).copied().flatten()
    }

    fn operand_shift(&self, i: usize) -> Option<u32> {
        self.operand_shifts.get(i).copied().flatten()
    }

    fn operand_register_shift(&self, i: usize) -> Option<crate::RegisterShift> {
        self.operand_register_shifts.get(i).copied().flatten()
    }

    fn operand_register_extension(&self, i: usize) -> Option<crate::RegisterExtend> {
        self.operand_register_extensions.get(i).copied().flatten()
    }

    fn write_mask(&self) -> Option<WriteMask> {
        self.write_mask
    }

    fn memory_fault_suppression(&self, operand: usize) -> Option<crate::MemoryFaultSuppression> {
        self.memory_fault_suppression
            .get(operand)
            .copied()
            .flatten()
    }

    fn register_write_policy(&self, operand: usize) -> RegisterWritePolicy {
        self.register_write_policies
            .get(operand)
            .copied()
            .unwrap_or_default()
    }

    fn atomic_ordering(&self) -> MemoryOrdering {
        self.atomic_ordering
    }

    fn compare_exchange_failure_ordering(&self) -> CompareExchangeFailureOrdering {
        self.compare_exchange_failure_ordering
    }

    fn aarch64_load_barrier_read_excluded(&self) -> bool {
        self.aarch64_load_barrier_read_excluded
    }

    fn aarch64_non_temporal_pair_read(&self) -> bool {
        self.aarch64_non_temporal_pair_read
    }

    fn structured_writeback_in_program(&self) -> bool {
        self.structured_writeback_in_program
    }

    fn aarch64_prefetch_ir_enabled(&self) -> bool {
        self.aarch64_prefetch_ir_enabled
    }

    fn aarch64_gcs_implemented(&self) -> bool {
        self.aarch64_gcs_implemented
    }

    fn aarch64_apple_apflg_implemented(&self) -> bool {
        self.aarch64_apple_apflg_implemented
    }

    fn aarch64_apple_prsv_implemented(&self) -> bool {
        self.aarch64_apple_prsv_implemented
    }

    fn aarch64_apple_afp_implemented(&self) -> bool {
        self.aarch64_apple_afp_implemented
    }

    fn aarch64_apple_afp_fmul_enabled(&self) -> bool {
        self.aarch64_apple_afp_fmul_enabled
    }

    fn aarch64_apple_afp_minmax_enabled(&self) -> bool {
        self.aarch64_apple_afp_minmax_enabled
    }

    fn aarch64_rprfm_implemented(&self) -> bool {
        self.aarch64_rprfm_implemented
    }

    fn fence_request(&self) -> Option<FenceRequest> {
        self.fence_request
    }

    fn is_broadcast(&self) -> bool {
        self.broadcast
    }

    fn operand_vector_bits(&self, index: usize) -> Option<u16> {
        self.operand_vector_bits.get(index).copied().flatten()
    }

    fn embedded_rounding(&self) -> Option<RoundMode> {
        self.embedded_rounding
    }

    fn suppresses_all_exceptions(&self) -> bool {
        self.suppresses_all_exceptions
    }

    fn mvex(&self) -> Option<crate::decoder::MvexDecorators> {
        self.mvex
    }

    fn mode_addr_bits(&self) -> Option<u16> {
        Some(self.mode_addr_bits)
    }

    fn required_address_bits(&self) -> Option<u16> {
        self.required_address_bits
    }

    fn memory_alignment(&self) -> Option<crate::MemoryAlignmentRequirement> {
        self.memory_alignment
    }

    fn memory_alignment_on_operand_use(&self) -> bool {
        self.memory_alignment_on_operand_use
    }

    fn memory_alignment_mask_lanes(&self) -> Option<u8> {
        self.memory_alignment_mask_lanes
    }

    fn operand_size_attribute(&self) -> Option<u16> {
        self.operand_size_attribute
    }

    fn implicit_address_segment(&self) -> Option<crate::Segment> {
        self.implicit_address_segment
    }

    fn encoding(&self) -> Option<crate::InsnEncoding> {
        self.encoding
    }
}

/// Decode one instruction while preserving resource exhaustion and decoder
/// failure as distinct public error classes.
pub fn decode_checked<D: Decoder>(
    decoder: &D,
    arch: &ArchManifest,
    bytes: &[u8],
    address: u64,
    context: &DecodeContext<D::State>,
) -> Result<DecodeOutcome<D::Insn, D::State>, LiftError> {
    decode_checked_with_limits(
        decoder,
        arch,
        bytes,
        address,
        context,
        &ResourceLimits::STANDARD,
    )
}

pub fn decode_checked_with_limits<D: Decoder>(
    decoder: &D,
    arch: &ArchManifest,
    bytes: &[u8],
    address: u64,
    context: &DecodeContext<D::State>,
    limits: &ResourceLimits,
) -> Result<DecodeOutcome<D::Insn, D::State>, LiftError> {
    limits.check(
        ResourceKind::InstructionBytes,
        u64::try_from(bytes.len()).unwrap_or(u64::MAX),
    )?;
    context
        .validate(arch, limits)
        .map_err(MalformedDecodedInput::InvalidDecodeContext)?;
    if bytes.is_empty() {
        return Err(DecoderFailure::new(DecoderFailureKind::TruncatedInput, address, 0).into());
    }
    let outcome = decoder.decode(bytes, address, context)?;
    outcome
        .transition
        .validate(context, arch, limits)
        .map_err(MalformedDecodedInput::InvalidDecodeContext)?;
    Ok(outcome)
}

fn validate_context(
    arch: &ArchManifest,
    mode: CpuMode,
    profile: &ModeProfile,
) -> Result<(), LiftError> {
    for (field, value) in [
        ("addr_bits", profile.addr_bits),
        ("default_operand_bits", profile.default_operand_bits),
        ("stack_width", profile.stack_width),
    ] {
        if value == 0 {
            return Err(MalformedDecodedInput::InvalidModeWidth { field, value }.into());
        }
    }
    arch.validate_address_spaces()
        .map_err(MalformedDecodedInput::InvalidAddressSpaceManifest)?;

    let Some(declared) = arch.modes.iter().find(|candidate| candidate.id == mode) else {
        return Err(MalformedDecodedInput::UnknownMode { mode }.into());
    };
    let declared = &declared.profile;
    if declared.addr_bits != profile.addr_bits
        || declared.default_operand_bits != profile.default_operand_bits
        || declared.stack_width != profile.stack_width
        || declared.pc_read_bias != profile.pc_read_bias
        || declared.segmentation != profile.segmentation
        || declared.endianness != profile.endianness
    {
        return Err(MalformedDecodedInput::ModeProfileMismatch { mode }.into());
    }
    Ok(())
}

fn validate_operand(
    arch: &ArchManifest,
    profile: &ModeProfile,
    index: usize,
    operand: &OperandView,
) -> Result<(), LiftError> {
    match operand {
        OperandView::Register(register) => validate_register(index, *register),
        OperandView::Immediate(_) => Ok(()),
        OperandView::SystemRegister(selector) => {
            if selector.architecture() != arch.id {
                return Err(MalformedDecodedInput::SystemRegisterArchitectureMismatch {
                    operand: index,
                    expected: arch.id,
                    actual: selector.architecture(),
                }
                .into());
            }
            Ok(())
        }
        OperandView::Memory(memory) => validate_memory(arch, profile, index, *memory),
        OperandView::Condition(_) => Ok(()),
        OperandView::MultiReg(registers) => {
            if registers.is_empty() {
                return Err(MalformedDecodedInput::EmptyRegisterList { operand: index }.into());
            }
            for register in registers {
                validate_register(index, *register)?;
            }
            Ok(())
        }
    }
}

fn validate_register(operand: usize, register: RegisterDesc) -> Result<(), LiftError> {
    if register.bits == 0 {
        return Err(MalformedDecodedInput::ZeroOperandWidth {
            operand,
            kind: OperandKind::Register,
        }
        .into());
    }
    if u32::from(register.id.offset) + u32::from(register.bits) > u32::from(u16::MAX) {
        return Err(MalformedDecodedInput::RegisterSliceOverflow {
            operand,
            offset: register.id.offset,
            bits: register.bits,
        }
        .into());
    }
    Ok(())
}

fn validate_memory(
    arch: &ArchManifest,
    profile: &ModeProfile,
    operand: usize,
    memory: MemoryView,
) -> Result<(), LiftError> {
    if memory.size_bits == 0 {
        return Err(MalformedDecodedInput::ZeroOperandWidth {
            operand,
            kind: OperandKind::Memory,
        }
        .into());
    }
    if let Some(base) = memory.base {
        validate_register(operand, base)?;
    }
    if let Some((index, scale)) = memory.index {
        validate_register(operand, index)?;
        if scale == 0 {
            return Err(MalformedDecodedInput::ZeroMemoryIndexScale { operand }.into());
        }
    }
    if !matches!(memory.writeback, Writeback::None) && memory.base.is_none() {
        return Err(MalformedDecodedInput::WritebackRequiresBase { operand }.into());
    }
    if let Writeback::PostRegister(index) = memory.writeback {
        validate_register(operand, index)?;
    }

    normalized_memory_request(arch, profile, memory.space, memory.size_bits)
        .map(|_| ())
        .map_err(|error| MalformedDecodedInput::InvalidMemoryRequest { operand, error }.into())
}

fn normalized_memory_request(
    arch: &ArchManifest,
    profile: &ModeProfile,
    space: AddrSpace,
    data_bits: u16,
) -> Result<MemoryAccessRequest, MemoryValidationError> {
    let Some(descriptor) = arch.resolve_address_space(space).copied() else {
        return MemoryAccessRequest::unknown_address_space(space, profile.addr_bits, data_bits)
            .validated();
    };
    let volatility = match descriptor.class {
        MemoryAccessClass::PortIo => MemoryVolatility::Volatile,
        MemoryAccessClass::Opaque | MemoryAccessClass::Vendor(_) => MemoryVolatility::Unknown,
        _ => MemoryVolatility::AddressDependent,
    };
    let mut request = descriptor.access(profile.addr_bits, data_bits, profile.endianness);
    request.guard = GuardPolicy::Unconditional;
    request.alignment = MemoryAlignment::Unknown;
    request.volatility = volatility;
    request.may_fault = MayFaultPolicy::Unknown;
    request.ordering = MemoryOrdering::Unordered;
    request.validated()
}

fn operand_kind(operand: &OperandView) -> OperandKind {
    match operand {
        OperandView::Register(_) => OperandKind::Register,
        OperandView::Immediate(_) => OperandKind::Immediate,
        OperandView::SystemRegister(_) => OperandKind::SystemRegister,
        OperandView::Memory(_) => OperandKind::Memory,
        OperandView::Condition(_) => OperandKind::Condition,
        OperandView::MultiReg(_) => OperandKind::RegisterList,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DecodeContext, DecodeOutcome, DecodedInsn, EnabledFeatures, NoDecodeState, OperandView,
    };

    static TEST_SP: RegisterDesc = RegisterDesc::physical(0, u8::MAX, 64);
    static TEST_MODES: &[crate::ModeDesc] = &[crate::ModeDesc {
        id: CpuMode::new(0),
        decoder_mode: crate::DecoderModeId(0),
        profile: ModeProfile::flat(64),
    }];
    static TEST_ADDRESS_SPACES: &[crate::AddressSpaceDesc] = &[crate::AddressSpaceDesc::fixed(
        AddrSpace::Data,
        "data",
        crate::AddressSpaceAliasGroup(0),
        8,
        crate::Endian::Little,
        MemoryAccessClass::NormalData,
    )];
    static TEST_MANIFEST: ArchManifest = ArchManifest {
        name: "decode-boundary-test",
        id: crate::Architecture(u16::MAX),
        modes: TEST_MODES,
        branch_delay_slots: 0,
        register_file: crate::RegisterFile {
            banks: &[],
            zero_register: None,
            link_register: None,
            stack_pointer: TEST_SP,
            write_rules: crate::WriteRules::NONE,
        },
        flag_model: crate::FlagModel::NONE,
        addressing: crate::AddressingModel {
            has_segments: false,
            segment_bases: [None; 6],
            has_index_scale: false,
            has_writeback: crate::WritebackKind::None,
            rip_relative: false,
            max_displacement_bits: 64,
            segment_caches: None,
        },
        privilege: crate::PrivilegeModel::NONE,
        stack_model: crate::StackModel {
            direction: crate::StackDirection::Down,
            alignment_bytes: 8,
            sp: TEST_SP,
        },
        address_spaces: TEST_ADDRESS_SPACES,
        endianness: crate::Endian::Little,
        extensions: &[],
        profiles: &[],
        architectural_value_kinds: &[],
        architectural_value_operations: &[],
        addressing_granularity_bits: 8,
    };

    fn context() -> DecodeContext<NoDecodeState> {
        DecodeContext::for_manifest(
            &TEST_MANIFEST,
            CpuMode(0),
            EnabledFeatures::empty(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    #[derive(Clone, Copy, Debug)]
    struct NeverInsn;

    impl InsnView for NeverInsn {
        fn operand_count(&self) -> usize {
            0
        }
        fn operand(&self, _i: usize) -> OperandView {
            unreachable!("NeverDecoder produces no instructions")
        }
        fn operand_width(&self) -> u16 {
            1
        }
        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }
        fn byte_len(&self) -> usize {
            1
        }
        fn address(&self) -> u64 {
            0
        }
        fn next_address(&self) -> u64 {
            1
        }
    }

    impl DecodedInsn for NeverInsn {
        type Mnemonic = u8;

        fn mnemonic(&self) -> Self::Mnemonic {
            0
        }
    }

    #[derive(Clone, Debug)]
    struct SelectorInsn(OperandView);

    impl InsnView for SelectorInsn {
        fn operand_count(&self) -> usize {
            1
        }

        fn operand(&self, _i: usize) -> OperandView {
            self.0.clone()
        }

        fn operand_width(&self) -> u16 {
            64
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            1
        }

        fn address(&self) -> u64 {
            0
        }

        fn next_address(&self) -> u64 {
            1
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct IndexedInsn {
        register: RegisterDesc,
        lane: u32,
    }

    impl InsnView for IndexedInsn {
        fn operand_count(&self) -> usize {
            1
        }

        fn operand(&self, _i: usize) -> OperandView {
            OperandView::Register(self.register)
        }

        fn operand_width(&self) -> u16 {
            128
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            4
        }

        fn address(&self) -> u64 {
            0
        }

        fn next_address(&self) -> u64 {
            4
        }

        fn vector_shape(&self) -> Option<(u16, u16)> {
            Some((32, 4))
        }

        fn operand_lane(&self, _i: usize) -> Option<(u16, u32)> {
            Some((16, self.lane))
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct ShiftedInsn {
        register: RegisterDesc,
        amount: u32,
    }

    impl InsnView for ShiftedInsn {
        fn operand_count(&self) -> usize {
            1
        }

        fn operand(&self, _i: usize) -> OperandView {
            OperandView::Register(self.register)
        }

        fn operand_width(&self) -> u16 {
            self.register.bits
        }

        fn flow_control(&self) -> FlowClass {
            FlowClass::Sequential
        }

        fn byte_len(&self) -> usize {
            4
        }

        fn address(&self) -> u64 {
            0
        }

        fn next_address(&self) -> u64 {
            4
        }

        fn operand_register_shift(&self, _i: usize) -> Option<crate::RegisterShift> {
            Some(crate::RegisterShift::new(
                crate::RegisterShiftKind::Lsl,
                self.amount,
            ))
        }
    }

    struct NeverDecoder;

    impl Decoder for NeverDecoder {
        type Insn = NeverInsn;
        type State = NoDecodeState;

        fn decode(
            &self,
            _bytes: &[u8],
            address: u64,
            _context: &DecodeContext<Self::State>,
        ) -> Result<DecodeOutcome<Self::Insn, Self::State>, DecoderFailure> {
            Err(DecoderFailure::new(
                DecoderFailureKind::NoInstruction,
                address,
                1,
            ))
        }
    }

    #[test]
    fn decode_and_backend_failures_keep_distinct_public_categories() {
        let empty = decode_checked(&NeverDecoder, &TEST_MANIFEST, &[], 0x1000, &context());
        assert!(matches!(
            empty,
            Err(LiftError::DecoderFailure(DecoderFailure {
                kind: DecoderFailureKind::TruncatedInput,
                ..
            }))
        ));

        let rejected = decode_checked(&NeverDecoder, &TEST_MANIFEST, &[0xcc], 0x1000, &context());
        assert!(matches!(
            rejected,
            Err(LiftError::DecoderFailure(DecoderFailure {
                kind: DecoderFailureKind::NoInstruction,
                ..
            }))
        ));

        let backend: LiftError = BackendCapabilityError::new("guarded-fault ordering").into();
        assert!(matches!(backend, LiftError::BackendCapability(_)));

        let mut limits = ResourceLimits::STANDARD;
        limits.instruction_bytes = 0;
        let exhausted = decode_checked_with_limits(
            &NeverDecoder,
            &TEST_MANIFEST,
            &[0xcc],
            0x1000,
            &context(),
            &limits,
        );
        assert!(matches!(
            exhausted,
            Err(LiftError::ResourceExhaustion(LimitExceeded {
                resource: ResourceKind::InstructionBytes,
                ..
            }))
        ));
    }

    #[test]
    fn system_register_selectors_are_validated_against_the_manifest_and_not_readable() {
        let foreign = SelectorInsn(OperandView::SystemRegister(
            crate::SystemRegisterSelector::try_new(crate::Architecture::ARM64, 0xda10, 16).unwrap(),
        ));
        let error = ValidatedInsn::new(
            &TEST_MANIFEST,
            CpuMode(0),
            &ModeProfile::flat(64),
            &foreign,
            &ResourceLimits::STANDARD,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            LiftError::MalformedDecodedInput(
                MalformedDecodedInput::SystemRegisterArchitectureMismatch { .. }
            )
        ));

        let selector = crate::SystemRegisterSelector::try_new(TEST_MANIFEST.id, 0x55, 8).unwrap();
        let valid = ValidatedInsn::new(
            &TEST_MANIFEST,
            CpuMode(0),
            &ModeProfile::flat(64),
            &SelectorInsn(OperandView::SystemRegister(selector)),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        assert_eq!(valid.system_register(0).unwrap(), selector);
        assert!(matches!(
            valid.require_operand(0, OperandConstraint::Readable),
            Err(LiftError::MalformedDecodedInput(
                MalformedDecodedInput::UnexpectedOperand {
                    actual: OperandKind::SystemRegister,
                    ..
                }
            ))
        ));
    }

    #[test]
    fn indexed_lane_validation_uses_the_operand_storage_not_the_result_shape() {
        let register = RegisterDesc::physical(2, u8::MAX, 128);
        let valid = IndexedInsn { register, lane: 7 };
        ValidatedInsn::new(
            &TEST_MANIFEST,
            CpuMode(0),
            &ModeProfile::flat(64),
            &valid,
            &ResourceLimits::STANDARD,
        )
        .expect("a 128-bit source has eight selectable 16-bit lanes");

        let invalid = IndexedInsn { register, lane: 8 };
        assert!(matches!(
            ValidatedInsn::new(
                &TEST_MANIFEST,
                CpuMode(0),
                &ModeProfile::flat(64),
                &invalid,
                &ResourceLimits::STANDARD,
            ),
            Err(LiftError::MalformedDecodedInput(
                MalformedDecodedInput::InvalidOperandLane {
                    lane: 8,
                    lane_count: Some(8),
                    ..
                }
            ))
        ));
    }

    #[test]
    fn register_shift_validation_rejects_width_and_larger_counts() {
        let register = RegisterDesc::physical(2, u8::MAX, 32);
        ValidatedInsn::new(
            &TEST_MANIFEST,
            CpuMode(0),
            &ModeProfile::flat(64),
            &ShiftedInsn {
                register,
                amount: 31,
            },
            &ResourceLimits::STANDARD,
        )
        .expect("width-minus-one is a valid register shift");

        for amount in [32, 33] {
            assert!(matches!(
                ValidatedInsn::new(
                    &TEST_MANIFEST,
                    CpuMode(0),
                    &ModeProfile::flat(64),
                    &ShiftedInsn { register, amount },
                    &ResourceLimits::STANDARD,
                ),
                Err(LiftError::MalformedDecodedInput(
                    MalformedDecodedInput::InvalidRegisterShift {
                        operand: 0,
                        amount: actual,
                        width: 32,
                    }
                )) if actual == amount
            ));
        }
    }

    #[test]
    fn image_encoding_fills_only_an_absent_encoding() {
        struct Image(Option<u8>);
        impl crate::ctx::ImageReader for Image {
            fn read_bytes(&self, va: u64, out: &mut [u8]) -> bool {
                match self.0 {
                    Some(byte) if va == 0 && out.len() == 1 => {
                        out[0] = byte;
                        true
                    }
                    _ => false,
                }
            }
        }
        let validated = || {
            ValidatedInsn::new(
                &TEST_MANIFEST,
                CpuMode(0),
                &ModeProfile::flat(64),
                &NeverInsn,
                &ResourceLimits::STANDARD,
            )
            .unwrap()
        };
        let mut unreadable = validated();
        unreadable.retain_image_encoding(&Image(None));
        assert!(unreadable.encoding().is_none());
        let mut insn = validated();
        insn.retain_image_encoding(&Image(Some(0xd9)));
        assert_eq!(
            insn.encoding().map(|e| e.as_bytes().to_vec()),
            Some(vec![0xd9])
        );
        insn.retain_image_encoding(&Image(Some(0xdd)));
        assert_eq!(
            insn.encoding().map(|e| e.as_bytes().to_vec()),
            Some(vec![0xd9])
        );
    }
}
