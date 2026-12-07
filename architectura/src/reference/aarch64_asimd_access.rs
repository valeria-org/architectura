//! Guest-resolved admission of flat AArch64 Advanced SIMD memory accesses.

use super::{
    aarch64_memory::MemoryControls, Aarch64AsimdByteAccess, Aarch64AsimdObservation,
    Aarch64TagLookup, BitVector, EnvironmentError, MemoryAccessKind, MemoryObservations,
};
use crate::arm64::unprivileged::{DataPermissions, ExceptionLevel};
use crate::arm64::{
    pair_memory::{PairMemoryPolicy, ScaGranule},
    CpaPolicy,
};
use architectura_core::{
    Aarch64AsimdAccess, FaultClass, FaultKind, FaultTrigger, FenceAccess, FenceCompletion,
    FenceKind, FenceRequest, MemoryAccessRequest,
};

/// Implementation-defined handling of ASIMD allocation tag checks in
/// Streaming SVE mode. The normal MTE controls still apply in either case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StreamingTagChecks {
    #[default]
    Check,
    Suppress,
}

/// Effective MTE response for this translated access.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AsimdTagCheckMode {
    #[default]
    Ignore,
    Synchronous,
    Asynchronous,
}

/// Selected system-register values for AArch64 EffectiveTCF.
#[derive(Clone, Copy, Debug, Default)]
pub struct AsimdTagCheckControls {
    pub sctlr_el1: u64,
    pub sctlr_el2: u64,
    pub sctlr_el3: u64,
    /// EL0 uses the EL2&0 stage-1 translation regime, including TCF0 at EL2.
    pub el0_in_el2_host: bool,
    pub asynchronous: bool,
    pub asymmetric: bool,
}

impl AsimdTagCheckControls {
    /// Decode the relevant TCF field after resolving feature and host controls.
    pub fn mode_for(
        self,
        access_el: ExceptionLevel,
        kind: MemoryAccessKind,
    ) -> Result<AsimdTagCheckMode, EnvironmentError> {
        let tcf = match access_el {
            ExceptionLevel::El0 if self.el0_in_el2_host => (self.sctlr_el2 >> 38) & 3,
            ExceptionLevel::El0 => (self.sctlr_el1 >> 38) & 3,
            ExceptionLevel::El1 => (self.sctlr_el1 >> 40) & 3,
            ExceptionLevel::El2 => (self.sctlr_el2 >> 40) & 3,
            ExceptionLevel::El3 => (self.sctlr_el3 >> 40) & 3,
        };
        Ok(match tcf {
            1 => AsimdTagCheckMode::Synchronous,
            2 if self.asynchronous || self.asymmetric => AsimdTagCheckMode::Asynchronous,
            3 if self.asymmetric => match kind {
                MemoryAccessKind::Load => AsimdTagCheckMode::Synchronous,
                MemoryAccessKind::Store => AsimdTagCheckMode::Asynchronous,
            },
            3 => {
                return Err(EnvironmentError::unsupported(
                    "AArch64 ASIMD allocation tag check",
                    "reserved TCF requires a guest-selected constrained-unpredictable value",
                ));
            }
            _ => AsimdTagCheckMode::Ignore,
        })
    }
}

/// The tag-fault status bank selected by the effective access EL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsimdTagFaultRegister {
    Tfsre0El1,
    TfsrEl1,
    TfsrEl2,
    TfsrEl3,
}

impl AsimdTagFaultRegister {
    fn for_access_el(access_el: ExceptionLevel) -> Self {
        match access_el {
            ExceptionLevel::El0 => Self::Tfsre0El1,
            ExceptionLevel::El1 => Self::TfsrEl1,
            ExceptionLevel::El2 => Self::TfsrEl2,
            ExceptionLevel::El3 => Self::TfsrEl3,
        }
    }

    fn mask(self) -> u8 {
        match self {
            Self::TfsrEl3 => 1,
            _ => 3,
        }
    }
}

/// An embedding's completed event that can synchronize indirect tag-fault writes.
#[derive(Clone, Copy, Debug)]
pub enum AsimdTagFaultSynchronization {
    Fence(FenceRequest),
    ExceptionEntry { itfsb: bool },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AsimdTagFault {
    bank: AsimdTagFaultRegister,
    bit: u8,
}

#[derive(Clone, Debug, Default)]
pub(super) struct AsimdTagFaultStatus {
    pending: [u8; 4],
    visible: [u8; 4],
}

impl AsimdTagFaultStatus {
    pub(super) fn accumulate(&mut self, fault: AsimdTagFault) {
        self.pending[fault.bank as usize] |= fault.bit;
    }

    pub(super) fn synchronize(
        &mut self,
        bank: AsimdTagFaultRegister,
        event: AsimdTagFaultSynchronization,
    ) {
        let completes = match event {
            AsimdTagFaultSynchronization::Fence(fence) => {
                fence.kind == FenceKind::Memory
                    && matches!(
                        fence.completion,
                        FenceCompletion::Aarch64DataSynchronization { .. }
                    )
                    && matches!(
                        fence.access,
                        FenceAccess::Reads | FenceAccess::ReadsAndWrites
                    )
            }
            AsimdTagFaultSynchronization::ExceptionEntry { itfsb } => itfsb,
        };
        if completes {
            self.visible[bank as usize] |= std::mem::take(&mut self.pending[bank as usize]);
        }
    }

    pub(super) fn read(&self, bank: AsimdTagFaultRegister) -> u8 {
        self.visible[bank as usize]
    }

    pub(super) fn write(&mut self, bank: AsimdTagFaultRegister, value: u8) {
        self.visible[bank as usize] = value & bank.mask();
    }
}

pub(super) struct AsimdMemoryAdmission {
    pub backing: BitVector,
    pub asynchronous_fault: Option<AsimdTagFault>,
    pub unit: Aarch64AsimdByteAccess,
}

/// Arm's two DEVPAGE2 outcomes for a later byte translated as Device memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AsimdDevicePagePolicy {
    #[default]
    Fault,
    Allow,
}

/// Effective alignment and single-copy atomicity controls for structured Mem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsimdStructuredMemoryControls {
    pub alignment_enforced: bool,
    pub sca_granule: ScaGranule,
    pub device_page: AsimdDevicePagePolicy,
}

/// One selected architectural unit before translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsimdStructuredAccessUnit {
    pub offset_bytes: u16,
    pub width_bits: u16,
    pub logical_address: u64,
    pub aligned: bool,
    pub lowest_address: bool,
}

/// Read-only plan for one structured load or store element.
#[derive(Clone, Copy, Debug)]
pub struct AsimdStructuredAccessPlan {
    address: u64,
    bytes: u16,
    aligned: bool,
    split: bool,
    device_page: AsimdDevicePagePolicy,
    cpa: CpaPolicy,
}

impl AsimdStructuredMemoryControls {
    /// Select the unpaired structured branches of Arm's Mem accessor.
    pub fn plan(
        self,
        memory: MemoryControls,
        raw_address: u64,
        request: &MemoryAccessRequest,
        kind: MemoryAccessKind,
    ) -> Result<Option<AsimdStructuredAccessPlan>, EnvironmentError> {
        if request.aarch64_asimd_access.is_none()
            || !matches!(request.data_width_bits, 8 | 16 | 32 | 64)
        {
            return Ok(None);
        }
        request.validate().map_err(|error| {
            EnvironmentError::failure("AArch64 ASIMD memory access", error.to_string())
        })?;
        let address = memory.structured_member_address(raw_address, request)?;
        let bytes = request.data_width_bits / 8;
        let aligned = address.is_multiple_of(u64::from(bytes));
        if !aligned && self.alignment_enforced {
            return Err(EnvironmentError::architectural_memory_fault(
                FaultKind::new(
                    "aarch64.asimd.alignment",
                    FaultTrigger::Alignment,
                    FaultClass::Fault,
                ),
                kind,
                1,
            ));
        }
        let sca = PairMemoryPolicy {
            granule: self.sca_granule,
            ..PairMemoryPolicy::FLAT_BASELINE
        };
        let split = !aligned
            && !sca.in_granule(address, bytes).map_err(|error| {
                EnvironmentError::failure(
                    "AArch64 ASIMD single-copy atomicity",
                    format!("{error:?}"),
                )
            })?;
        Ok(Some(AsimdStructuredAccessPlan {
            address,
            bytes,
            aligned,
            split,
            device_page: self.device_page,
            cpa: memory.cpa,
        }))
    }
}

impl AsimdStructuredAccessPlan {
    pub fn is_split(self) -> bool {
        self.split
    }

    pub fn unit_count(self) -> u16 {
        if self.split {
            self.bytes
        } else {
            1
        }
    }

    pub fn units(self) -> impl ExactSizeIterator<Item = AsimdStructuredAccessUnit> {
        (0..self.unit_count()).map(move |offset_bytes| AsimdStructuredAccessUnit {
            offset_bytes,
            width_bits: if self.split { 8 } else { self.bytes * 8 },
            logical_address: if offset_bytes == 0 {
                self.address
            } else {
                self.cpa
                    .address_increment(self.address, u64::from(offset_bytes))
            },
            aligned: self.aligned
                || offset_bytes != 0 && self.device_page == AsimdDevicePagePolicy::Allow,
            lowest_address: offset_bytes == 0,
        })
    }
}

/// The request entering the guest translation and permission adapter.
#[derive(Clone, Copy, Debug)]
pub struct AsimdMemoryAccess {
    pub logical_address: u64,
    pub width: u16,
    pub kind: MemoryAccessKind,
    pub access_el: ExceptionLevel,
    pub descriptor: Aarch64AsimdAccess,
    /// Set for a byte within an unaligned architectural element.
    pub byte_offset: Option<u16>,
    /// The effective alignment input to translation, including DEVPAGE2.
    pub aligned: bool,
    pub lowest_address: bool,
}

/// Memory attributes returned by the guest's data translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsimdMemoryAttributes {
    Normal {
        /// Effective MTE control for this address, including any suppression.
        tag_check: AsimdTagCheckMode,
    },
    Device {
        /// Effective choice for unaligned Device accesses at this location.
        /// This requires device support and the implementation allowing it.
        supports_unaligned: bool,
    },
}

/// Resolved mapping of one contiguous Advanced SIMD data access.
#[derive(Clone, Copy, Debug)]
pub struct AsimdMemoryMapping {
    pub backing_address: u64,
    /// Effective data permissions, including PAN when the translated access
    /// descriptor requests it. Stage 2 faults can be returned by the adapter.
    pub permissions: DataPermissions,
    /// Resolved Normal or Device classification at the stage whose data
    /// permissions this mapping supplies.
    pub attributes: AsimdMemoryAttributes,
}

/// Select translation and allocation tag admission for the flat byte image.
#[derive(Clone, Copy, Debug)]
pub struct AsimdMemoryPolicy {
    pub access_el: ExceptionLevel,
    pub streaming_tag_checks: StreamingTagChecks,
    /// Resolve this contiguous access without mutating guest state.
    /// Return already-selected walk faults and faults from any earlier
    /// translation stage. Admission then orders the mapping's Device
    /// alignment and permission checks before tag or data effects.
    pub translate: fn(AsimdMemoryAccess) -> Result<AsimdMemoryMapping, EnvironmentError>,
}

pub(super) struct AsimdAdmitRequest<'a> {
    pub(super) address: &'a BitVector,
    pub(super) request: &'a MemoryAccessRequest,
    pub(super) kind: MemoryAccessKind,
    pub(super) split_byte: Option<AsimdStructuredAccessUnit>,
}

impl AsimdMemoryPolicy {
    pub(super) fn admit(
        &self,
        admit: AsimdAdmitRequest<'_>,
        streaming: impl FnOnce() -> Result<bool, EnvironmentError>,
        allocation_tag: impl Fn(u64) -> Result<u8, EnvironmentError>,
        observations: &mut MemoryObservations,
    ) -> Result<Option<AsimdMemoryAdmission>, EnvironmentError> {
        let AsimdAdmitRequest {
            address,
            request,
            kind,
            split_byte,
        } = admit;
        let Some(descriptor) = request.aarch64_asimd_access else {
            return Ok(None);
        };
        request.validate().map_err(|error| {
            EnvironmentError::failure("AArch64 ASIMD memory access", error.to_string())
        })?;
        if address.bits() != 64 {
            return Err(EnvironmentError::failure(
                "AArch64 ASIMD memory access",
                "translation requires a 64-bit logical address",
            ));
        }
        let logical_address = address.low_u64();
        let width = split_byte.map_or(request.data_width_bits, |unit| unit.width_bits);
        let aligned = split_byte.map_or_else(
            || logical_address.is_multiple_of(u64::from(width / 8)),
            |unit| unit.aligned,
        );
        let mapping = (self.translate)(AsimdMemoryAccess {
            logical_address,
            width,
            kind,
            access_el: self.access_el,
            descriptor,
            byte_offset: split_byte.map(|unit| unit.offset_bytes),
            aligned,
            lowest_address: split_byte.is_none_or(|unit| unit.lowest_address),
        })?;
        let fault = |name, trigger| {
            EnvironmentError::architectural_memory_fault(
                FaultKind::new(name, trigger, FaultClass::Fault),
                kind,
                1,
            )
        };
        let tag_check = match mapping.attributes {
            AsimdMemoryAttributes::Device {
                supports_unaligned: false,
            } if !aligned => {
                return Err(fault(
                    "aarch64.asimd.device_alignment",
                    FaultTrigger::Alignment,
                ));
            }
            AsimdMemoryAttributes::Device { .. } => AsimdTagCheckMode::Ignore,
            AsimdMemoryAttributes::Normal { tag_check } => tag_check,
        };
        if !mapping
            .permissions
            .allows(self.access_el, kind == MemoryAccessKind::Store)
        {
            return Err(fault("aarch64.asimd.permission", FaultTrigger::Page));
        }
        let end = mapping
            .backing_address
            .checked_add(u64::from(width / 8 - 1))
            .ok_or_else(|| {
                EnvironmentError::failure("AArch64 ASIMD memory access", "backing range wraps")
            })?;
        let mut asynchronous_fault = None;
        let unit = Aarch64AsimdByteAccess {
            offset_bytes: split_byte.map_or(0, |unit| unit.offset_bytes),
            effective_address: logical_address,
            backing_address: mapping.backing_address,
        };
        if descriptor.tagchecked
            && tag_check != AsimdTagCheckMode::Ignore
            && !(self.streaming_tag_checks == StreamingTagChecks::Suppress && streaming()?)
        {
            if (logical_address ^ mapping.backing_address) & 15 != 0 {
                return Err(EnvironmentError::failure(
                    "AArch64 ASIMD allocation tag check",
                    "translation changed the allocation-granule offset",
                ));
            }
            let logical_tag = (logical_address >> 56 & 15) as u8;
            let first_granule = mapping.backing_address & !15;
            let last_granule = end & !15;
            for granule in (first_granule..=last_granule).step_by(16) {
                let result = allocation_tag(granule);
                let outcome = match result.as_ref() {
                    Err(_) => Aarch64TagLookup::Unavailable,
                    Ok(&tag) if tag > 15 => Aarch64TagLookup::Invalid(tag),
                    Ok(&tag) if tag == logical_tag => Aarch64TagLookup::Match(tag),
                    Ok(&tag) if tag_check == AsimdTagCheckMode::Synchronous => {
                        Aarch64TagLookup::SynchronousMismatch(tag)
                    }
                    Ok(&tag) => Aarch64TagLookup::AsynchronousMismatch(tag),
                };
                observations.record(Aarch64AsimdObservation::Tag {
                    unit,
                    backing_granule: granule,
                    logical_tag,
                    outcome,
                });
                let tag = result?;
                if tag > 15 {
                    return Err(EnvironmentError::failure(
                        "AArch64 ASIMD allocation tag check",
                        "allocation tag is not a four-bit value",
                    ));
                }
                if tag != logical_tag {
                    if tag_check == AsimdTagCheckMode::Synchronous {
                        return Err(fault("aarch64.asimd.tag_check", FaultTrigger::Page));
                    }
                    let bank = AsimdTagFaultRegister::for_access_el(self.access_el);
                    let bit = 1 << (logical_address >> 55 & 1);
                    if bank.mask() & bit == 0 {
                        return Err(EnvironmentError::failure(
                            "AArch64 ASIMD allocation tag check",
                            "asynchronous tag fault outside the EL3 virtual address range",
                        ));
                    }
                    asynchronous_fault = Some(AsimdTagFault { bank, bit });
                    break;
                }
            }
        }
        Ok(Some(AsimdMemoryAdmission {
            backing: BitVector::from_u64(mapping.backing_address, 64).unwrap(),
            asynchronous_fault,
            unit,
        }))
    }
}
