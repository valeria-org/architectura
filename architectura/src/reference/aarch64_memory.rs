//! Built-in AArch64 address preparation for the reference and C ABI engines.
use super::{
    aarch64_ordered_simd, BitVector, EnvironmentError, ExecutionEvent, MemoryAccessKind,
    MemoryEnvironment, OpaqueInvocation, OpaqueResult, RegisterEnvironment, StateDelta,
};
use crate::arm64::{
    guest::{BindingError, Bindings},
    ordinary_memory::{DIRECT, POST_INDEX, SIMD, SP},
    pair_memory::{GPR_ORDERED, GPR_PAIR, SIMD_PAIR},
    regmap,
    unprivileged::{AccessControls, DataPermissions, ExceptionLevel},
    CpaPolicy,
};
use architectura_core::{
    AddrSpace, Atomicity, FaultClass, FaultKind, FaultTrigger, MemoryAccessRequest, MemoryEndian,
    MemoryOrdering, MemoryPrivilegePolicy, OpaqueMemoryBehavior,
};

/// Resolved controls of the flat AArch64 guest. Translation remains a guest
/// service. The address mask applies to accesses, not register writeback.
#[derive(Clone, Copy, Debug)]
pub struct MemoryControls {
    pub endian: MemoryEndian,
    pub enforce_sp_alignment: bool,
    pub address_mask: u64,
    pub cpa: CpaPolicy,
    pub unprivileged: Option<UnprivilegedMemoryPolicy>,
}

impl Default for MemoryControls {
    fn default() -> Self {
        Self {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: false,
            address_mask: u64::MAX,
            cpa: CpaPolicy::default(),
            unprivileged: None,
        }
    }
}

impl MemoryControls {
    /// Resolve AddressIncrement before permission, tag, or translation
    /// checks. The unadjusted event operand still identifies the footprint
    /// and offset of a structured transfer if it aborts.
    pub fn structured_address(
        self,
        address: u64,
        request: &MemoryAccessRequest,
    ) -> Result<u64, EnvironmentError> {
        let logical = self.structured_member_address(address, request)?;
        let bytes = u64::from(request.data_width_bits / 8);
        if request.aarch64_asimd_access.is_some()
            && (1..bytes)
                .any(|byte| self.cpa.address_increment(logical, byte) != logical.wrapping_add(byte))
        {
            return Err(EnvironmentError::unsupported(
                "AArch64 structured transfer",
                "checked AddressIncrement within one element requires guest byte access planning",
            ));
        }
        Ok(logical)
    }

    /// Resolve only the instruction's group-base-to-member increment.
    pub fn structured_member_address(
        self,
        address: u64,
        request: &MemoryAccessRequest,
    ) -> Result<u64, EnvironmentError> {
        let Some(access) = request.aarch64_asimd_access else {
            return Ok(address);
        };
        if !self.cpa.checks_address_increment() {
            return Ok(address);
        }
        let offset = u64::from(access.structured_offset_bytes.ok_or_else(|| {
            EnvironmentError::unsupported(
                "AArch64 structured transfer",
                "checked AddressIncrement requires the lifted member offset",
            )
        })?);
        Ok(self
            .cpa
            .address_increment(address.wrapping_sub(offset), offset))
    }
}

/// Input to the guest's data translation and memory attribute resolver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnprivilegedAccess {
    pub logical_address: u64,
    /// Width of the scalar access or resolved pair transfer unit, in bits.
    pub width: u16,
    pub access_el: ExceptionLevel,
    pub kind: MemoryAccessKind,
}

/// A contiguous Normal memory transfer in the concrete byte image. The page
/// adapter supplies effective permissions for the whole interval and handles
/// additional translation faults, stage 2, attributes and watchpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NormalAccessMapping {
    pub backing_address: u64,
    pub stage1: DataPermissions,
}

#[derive(Clone, Copy, Debug)]
pub struct UnprivilegedMemoryPolicy {
    pub access: AccessControls,
    pub el0_cpa: CpaPolicy,
    /// Effective SCTLR.A for the executing PE's translation regime.
    pub enforce_data_alignment: bool,
    /// Read-only resolution. Memory and tag effects belong to the subsequent
    /// access or to a guest backend that implements those effects explicitly.
    pub translate: fn(UnprivilegedAccess) -> Result<NormalAccessMapping, EnvironmentError>,
}

/// Address checks a Normal-memory exclusive monitor applies to a store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExclusiveAddressMatch {
    VirtualAndPhysical,
    #[default]
    ExactPhysical,
    PhysicalGranule,
}

/// Implementation choices for the flat AArch64 unprivileged monitor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExclusiveMemoryPolicy {
    pub address_match: ExclusiveAddressMatch,
    /// Granule in bytes as encoded by CTR_EL0.ERG. The 4-byte setting
    /// is deprecated and the 8-byte encoding is reserved.
    pub reservation_granule_bytes: u16,
    /// Check alignment and permissions before rejecting an empty or
    /// virtually incompatible reservation.
    pub faults_before_reservation: bool,
    /// Select whether the PE's own ordinary writes cancel its monitor.
    pub invalidate_on_local_store: bool,
}

impl Default for ExclusiveMemoryPolicy {
    fn default() -> Self {
        Self {
            address_match: ExclusiveAddressMatch::ExactPhysical,
            reservation_granule_bytes: 16,
            faults_before_reservation: true,
            invalidate_on_local_store: false,
        }
    }
}

#[cfg(feature = "arm64-guest")]
#[derive(Clone, Copy, Debug)]
pub(super) struct ExclusiveMark {
    pub logical: u64,
    pub backing: u64,
    pub bytes: u16,
}

#[cfg(feature = "arm64-guest")]
impl ExclusiveMark {
    fn granules(self, bytes: u16) -> (u64, u64) {
        let mask = u64::from(bytes - 1);
        (
            self.backing & !mask,
            (self.backing + u64::from(self.bytes - 1)) | mask,
        )
    }

    pub fn matches(self, other: Self, policy: ExclusiveMemoryPolicy) -> bool {
        match policy.address_match {
            ExclusiveAddressMatch::VirtualAndPhysical => {
                self.logical == other.logical
                    && self.backing == other.backing
                    && self.bytes == other.bytes
            }
            ExclusiveAddressMatch::ExactPhysical => {
                self.backing == other.backing && self.bytes == other.bytes
            }
            ExclusiveAddressMatch::PhysicalGranule => {
                let (start, end) = self.granules(policy.reservation_granule_bytes);
                start <= other.backing && other.backing + u64::from(other.bytes - 1) <= end
            }
        }
    }

    pub fn overlaps(self, address: u64, bytes: u16, granule: u16) -> bool {
        let (start, end) = self.granules(granule);
        if bytes == 0 {
            return false;
        }
        let last = address.wrapping_add(u64::from(bytes - 1));
        if last < address {
            address <= end || start <= last
        } else {
            address <= end && start <= last
        }
    }
}

pub fn guest_data_endian(request: &MemoryAccessRequest, controls: MemoryControls) -> MemoryEndian {
    if request.aarch64_asimd_access.is_some()
        || request.privilege == MemoryPrivilegePolicy::Unprivileged
            && controls.unprivileged.is_some()
    {
        controls.endian
    } else {
        ordered_gpr_endian(request, controls)
    }
}

pub fn ordered_gpr_endian(request: &MemoryAccessRequest, controls: MemoryControls) -> MemoryEndian {
    if matches!(
        request.atomicity,
        Atomicity::GuestDefined {
            policy: GPR_ORDERED,
            group: None
        }
    ) {
        controls.endian
    } else {
        request.endian
    }
}

pub fn unprivileged_backing(
    address: &BitVector,
    request: &MemoryAccessRequest,
    kind: MemoryAccessKind,
    controls: MemoryControls,
) -> Result<Option<(BitVector, MemoryAccessRequest)>, EnvironmentError> {
    let Some(policy) = controls
        .unprivileged
        .filter(|_| request.privilege == MemoryPrivilegePolicy::Unprivileged)
    else {
        return Ok(None);
    };
    if is_unprivileged_pair(request) {
        return Ok(None);
    }
    if !matches!(request.data_width_bits, 8 | 16 | 32 | 64)
        || address.bits() != 64
        || request.address_width_bits != 64
        || request.address_space != AddrSpace::Data
        || request.atomicity != Atomicity::NonAtomic
        || request.ordering != MemoryOrdering::Unordered
    {
        return Err(EnvironmentError::unsupported(
            "AArch64 unprivileged transfer",
            "unsupported memory contract",
        ));
    }
    let logical_address = address.low_u64();
    let fault = |name, trigger| {
        EnvironmentError::architectural_memory_fault(
            FaultKind::new(name, trigger, FaultClass::Fault),
            kind,
            1,
        )
    };
    if policy.enforce_data_alignment
        && !logical_address.is_multiple_of(u64::from(request.data_width_bits / 8))
    {
        return Err(fault(
            "aarch64.unprivileged.alignment",
            FaultTrigger::Alignment,
        ));
    }
    let backing = translate_unprivileged(policy, logical_address, request.data_width_bits, kind)?;
    let mut resolved = request.clone();
    resolved.privilege = MemoryPrivilegePolicy::Current;
    Ok(Some((backing, resolved)))
}

pub(super) fn is_unprivileged_pair(request: &MemoryAccessRequest) -> bool {
    request.privilege == MemoryPrivilegePolicy::Unprivileged
        && matches!(
            (request.atomicity, request.data_width_bits),
            (
                Atomicity::GuestDefined {
                    policy: GPR_PAIR,
                    group: None
                },
                128
            ) | (
                Atomicity::GuestDefined {
                    policy: SIMD_PAIR,
                    group: None
                },
                256
            )
        )
}

pub(super) fn translate_unprivileged(
    policy: UnprivilegedMemoryPolicy,
    logical_address: u64,
    width: u16,
    kind: MemoryAccessKind,
) -> Result<BitVector, EnvironmentError> {
    translate_unprivileged_access(policy, logical_address, width, kind, false)
}

#[cfg(feature = "arm64-guest")]
pub(super) fn check_unprivileged_atomic_alignment(
    pair_memory: crate::arm64::pair_memory::PairMemoryPolicy,
    policy: UnprivilegedMemoryPolicy,
    address: u64,
    bits: u16,
    kind: MemoryAccessKind,
) -> Result<(), EnvironmentError> {
    let bytes = bits / 8;
    if !address.is_multiple_of(u64::from(bytes))
        && (policy.enforce_data_alignment
            || !pair_memory.in_granule(address, bytes).map_err(|error| {
                EnvironmentError::failure(
                    "AArch64 unprivileged atomic memory",
                    format!("{error:?}"),
                )
            })?)
    {
        return Err(EnvironmentError::architectural_memory_fault(
            FaultKind::new(
                "aarch64.unprivileged.atomic.alignment",
                FaultTrigger::Alignment,
                FaultClass::Fault,
            ),
            kind,
            1,
        ));
    }
    Ok(())
}

pub(super) fn translate_unprivileged_access(
    policy: UnprivilegedMemoryPolicy,
    logical_address: u64,
    width: u16,
    kind: MemoryAccessKind,
    atomic_read: bool,
) -> Result<BitVector, EnvironmentError> {
    let access_el = policy.access.access_el();
    let mapping = (policy.translate)(UnprivilegedAccess {
        logical_address,
        access_el,
        width,
        kind,
    })?;
    if !mapping
        .stage1
        .allows(access_el, kind == MemoryAccessKind::Store)
        || atomic_read && !mapping.stage1.allows(access_el, false)
    {
        return Err(EnvironmentError::architectural_memory_fault(
            FaultKind::new(
                "aarch64.unprivileged.permission",
                FaultTrigger::Page,
                FaultClass::Fault,
            ),
            kind,
            1,
        ));
    }
    if mapping
        .backing_address
        .checked_add(u64::from(width / 8 - 1))
        .is_none()
    {
        return Err(EnvironmentError::failure(
            "AArch64 unprivileged transfer",
            "backing range wraps",
        ));
    }
    Ok(BitVector::from_u64(mapping.backing_address, 64).unwrap())
}

pub fn effect_bound(i: OpaqueInvocation<'_>) -> Option<usize> {
    if is_address(i)
        || matches!(
            i.descriptor.identity.name.as_str(),
            STRUCTURED_SIMD_ACCESS
                | "arm.prefetch"
                | SVE_PREFETCH_HINT
                | RANGE_PREFETCH_HINT
                | "aarch64.unprivileged_pair.setup"
                | "aarch64.unprivileged_atomic.access"
                | "aarch64.unprivileged_exclusive.store_setup"
        )
    {
        Some(0)
    } else {
        aarch64_ordered_simd::effect_bound(i)
    }
}

pub fn is_address(i: OpaqueInvocation<'_>) -> bool {
    matches!(
        i.descriptor.identity.name.as_str(),
        "aarch64.memory.address"
            | "aarch64.memory.unprivileged.address"
            | STRUCTURED_SIMD_POSTINDEX
    )
}

pub const STRUCTURED_SIMD_ACCESS: &str = "aarch64.simd.structure.access";
const STRUCTURED_SIMD_POSTINDEX: &str = "aarch64.simd.structure.postindex_address";
const SVE_PREFETCH_HINT: &str = "aarch64.sve.prefetch.hint";
const RANGE_PREFETCH_HINT: &str = "aarch64.system.rprfm.binding";

/// One RPRFM memory-system hint with the range recorded as parameters.
/// Cache selection and the decision to act on the range are implementation defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangePrefetch {
    pub address: u64,
    pub length: i32,
    pub stride: i32,
    pub count: u32,
    /// Reuse distance in bytes. An unknown distance is encoded by None.
    pub reuse: Option<u32>,
    /// The original six-bit PrefetchOp, including implementation-defined values.
    pub operation: u8,
}

impl RangePrefetch {
    pub fn from_execution(event: &ExecutionEvent) -> Option<Self> {
        let ExecutionEvent::Opaque {
            descriptor,
            arguments,
            fault: None,
            ..
        } = event
        else {
            return None;
        };
        (descriptor.identity.name == RANGE_PREFETCH_HINT && descriptor.identity.revision == 0)
            .then(|| Self::from_arguments(arguments))
            .flatten()
    }

    fn from_arguments(args: &[BitVector]) -> Option<Self> {
        let [word, address, length, stride, count, reuse] = args else {
            return None;
        };
        if !args
            .iter()
            .map(BitVector::bits)
            .eq([32, 64, 64, 64, 64, 64])
        {
            return None;
        }
        let word = word.low_u64() as u32;
        if word & 0xffe0_4c18 != 0xf8a0_4818 {
            return None;
        }
        let length = length.low_u64() as i64;
        let stride = stride.low_u64() as i64;
        let signed_22 = -(1 << 21)..=(1 << 21) - 1;
        let count = count.low_u64();
        if !signed_22.contains(&length)
            || !signed_22.contains(&stride)
            || !(1..=65536).contains(&count)
        {
            return None;
        }
        let reuse = match reuse.low_u64() {
            u64::MAX => None,
            bytes if (1 << 15..=1 << 29).contains(&bytes) && bytes.is_power_of_two() => {
                Some(bytes as u32)
            }
            _ => return None,
        };
        let operation = (((word >> 15) & 1) << 5)
            | (((word >> 13) & 1) << 4)
            | (((word >> 12) & 1) << 3)
            | (word & 7);
        Some(Self {
            address: address.low_u64(),
            length: length as i32,
            stride: stride as i32,
            count: count as u32,
            reuse,
            operation: operation as u8,
        })
    }
}

pub fn invoke<E: MemoryEnvironment + RegisterEnvironment>(
    env: &mut E,
    i: OpaqueInvocation<'_>,
    memory: MemoryControls,
    bindings: Option<&Bindings>,
) -> Result<Option<OpaqueResult>, EnvironmentError> {
    match i.descriptor.identity.name.as_str() {
        "arm.prefetch" | SVE_PREFETCH_HINT | RANGE_PREFETCH_HINT => {
            // The flat byte image has no cache or translation timing state.
            // Arm's Hint_Prefetch permits an implementation to ignore every
            // hint. The SVE trace retains its lane predicate and 4-bit hint.
            let valid_arguments = match i.descriptor.identity.name.as_str() {
                "arm.prefetch" => i.arguments.iter().map(BitVector::bits).eq([5, 64]),
                SVE_PREFETCH_HINT => i.arguments.iter().map(BitVector::bits).eq([1, 64, 4]),
                _ => RangePrefetch::from_arguments(i.arguments).is_some(),
            };
            let valid_memory = matches!(&i.descriptor.memory,
                OpaqueMemoryBehavior::Events(events) if events.len() == 1
                    && events[0].kind == architectura_core::MemoryEventKind::CacheOrPrefetchVisible
                    && events[0].class == architectura_core::MemoryAccessClass::Prefetch
                    && events[0].may_fault == architectura_core::MayFaultPolicy::Never);
            if i.descriptor.identity.revision != 0
                || !valid_memory
                || !valid_arguments
                || !i.descriptor.outputs.is_empty()
            {
                return Err(EnvironmentError::failure(
                    "AArch64 prefetch",
                    "invalid hint contract",
                ));
            }
            return Ok(Some(OpaqueResult {
                outputs: Vec::new(),
                effects: Some(StateDelta::default()),
                fault: None,
            }));
        }
        STRUCTURED_SIMD_ACCESS => {
            return structured_simd_access(env, i, memory, bindings).map(Some);
        }
        STRUCTURED_SIMD_POSTINDEX => {
            if i.descriptor.identity.revision != 0
                || !matches!(i.descriptor.memory, OpaqueMemoryBehavior::None)
                || !i.arguments.iter().map(BitVector::bits).eq([64, 64])
                || !i
                    .descriptor
                    .outputs
                    .iter()
                    .map(|output| output.bits)
                    .eq([64])
            {
                return Err(EnvironmentError::failure(
                    "AArch64 structured transfer writeback",
                    "invalid address contract",
                ));
            }
            let base = i.arguments[0].low_u64();
            let delta = i.arguments[1].low_u64();
            return Ok(Some(OpaqueResult {
                outputs: vec![BitVector::from_u64(memory.cpa.address_add(base, delta), 64).unwrap()],
                effects: Some(StateDelta::default()),
                fault: None,
            }));
        }
        "aarch64.unprivileged_pair.setup" => {
            return unprivileged_pair_setup(i, memory, bindings).map(Some)
        }
        "aarch64.unprivileged_atomic.access" => {
            return unprivileged_atomic_access(i, memory, bindings).map(Some)
        }
        "aarch64.unprivileged_exclusive.store_setup" => {
            return exclusive_store_setup(i, memory, bindings).map(Some)
        }
        _ => {}
    }
    if !is_address(i) {
        return aarch64_ordered_simd::invoke(env, i, memory, bindings);
    }
    if i.descriptor.identity.name == "aarch64.memory.unprivileged.address" {
        return unprivileged_address(i, memory).map(Some);
    }
    let invalid = || EnvironmentError::failure("AArch64 address", "incorrect service contract");
    if i.descriptor.identity.revision != 0
        || !matches!(i.descriptor.memory, OpaqueMemoryBehavior::None)
        || !i
            .arguments
            .iter()
            .map(BitVector::bits)
            .eq([64, 64, 4, 64, 1])
        || !i
            .descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .eq([64, 64])
    {
        return Err(invalid());
    }
    let values = i.arguments;
    let base = values[0].low_u64();
    let raw = values[1].low_u64();
    let flags = values[2].low_u64() as u8;
    let delta = values[3].low_u64();
    let enabled = values[4].low_u64() != 0;
    let direct = flags & DIRECT != 0;
    let postindex = flags & POST_INDEX != 0;
    if postindex && (direct || raw != base) {
        return Err(invalid());
    }

    let prepare = || -> Result<(u64, u64), EnvironmentError> {
        if !enabled {
            return Ok((raw & memory.address_mask, base));
        }
        if flags & SIMD != 0
            && let Some(bindings) = bindings
        {
            bindings
                .check_simd_access()
                .map_err(|error| simd_fault(bindings, error))?;
        }
        check_sp(base, flags & SP != 0 && memory.enforce_sp_alignment)?;
        if direct {
            return Ok((raw & memory.address_mask, base));
        }
        if postindex {
            Ok((
                base & memory.address_mask,
                memory.cpa.address_add(base, delta),
            ))
        } else {
            let updated = memory.cpa.address_add(base, raw.wrapping_sub(base));
            Ok((updated & memory.address_mask, updated))
        }
    };
    let (outputs, fault) = match prepare() {
        Ok((address, updated)) => (
            vec![
                BitVector::from_u64(address, 64).unwrap(),
                BitVector::from_u64(updated, 64).unwrap(),
            ],
            None,
        ),
        Err(fault @ EnvironmentError::ArchitecturalFault { .. }) => (Vec::new(), Some(fault)),
        Err(error) => return Err(error),
    };
    Ok(Some(OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault,
    }))
}

fn unprivileged_address(
    i: OpaqueInvocation<'_>,
    memory: MemoryControls,
) -> Result<OpaqueResult, EnvironmentError> {
    if i.descriptor.identity.revision != 0
        || !matches!(i.descriptor.memory, OpaqueMemoryBehavior::None)
        || !i.arguments.iter().map(BitVector::bits).eq([64, 64, 1])
        || !i
            .descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .eq([64])
    {
        return Err(EnvironmentError::failure(
            "AArch64 unprivileged address",
            "incorrect service contract",
        ));
    }
    let base = i.arguments[0].low_u64();
    let raw = i.arguments[1].low_u64();
    let sp = i.arguments[2].low_u64() != 0;
    let fault = check_sp(base, sp && memory.enforce_sp_alignment).err();
    let cpa = unprivileged_cpa(memory);
    let outputs = if fault.is_some() {
        Vec::new()
    } else {
        vec![BitVector::from_u64(cpa.address_add(base, raw.wrapping_sub(base)), 64).unwrap()]
    };
    Ok(OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault,
    })
}

fn unprivileged_cpa(memory: MemoryControls) -> CpaPolicy {
    match memory.unprivileged {
        Some(policy) if policy.access.access_el() == ExceptionLevel::El0 => policy.el0_cpa,
        Some(_) => memory.cpa,
        None => CpaPolicy::default(),
    }
}

fn unprivileged_atomic_access(
    i: OpaqueInvocation<'_>,
    memory: MemoryControls,
    bindings: Option<&Bindings>,
) -> Result<OpaqueResult, EnvironmentError> {
    let invalid = || {
        EnvironmentError::failure(
            "AArch64 unprivileged atomic memory",
            "incorrect service contract",
        )
    };
    if i.descriptor.identity.revision != 1
        || !matches!(i.descriptor.memory, OpaqueMemoryBehavior::None)
        || !i.arguments.iter().map(BitVector::bits).eq([32, 64])
        || !i
            .descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .eq([1])
        || !matches!(memory.endian, MemoryEndian::Little | MemoryEndian::Big)
    {
        return Err(invalid());
    }
    let bindings = bindings.ok_or_else(|| {
        EnvironmentError::unsupported(
            "AArch64 unprivileged atomic memory",
            "missing PE feature controls",
        )
    })?;
    let word = i.arguments[0].low_u64() as u32;
    let compare = word & 0x7fa0_7c00 == 0x4980_7c00;
    let rmw = word & 0xbf20_0c00 == 0x1920_0400 && matches!(word >> 12 & 15, 0 | 1 | 3 | 8);
    let exclusive = word & 0xbfa0_7c00 == 0x8900_7c00;
    if !(compare || rmw || exclusive) {
        return Err(invalid());
    }
    let odd_pair = compare && word >> 31 == 0 && word & 0x0001_0001 != 0;
    let fault = if !bindings.has_feature("LSUI") || odd_pair {
        Some(EnvironmentError::architectural_fault(
            crate::arm64::programs::AARCH64_UNDEFINED_INSTRUCTION,
        ))
    } else {
        check_sp(
            i.arguments[1].low_u64(),
            (word >> 5 & 31 == 31) && memory.enforce_sp_alignment,
        )
        .err()
    };
    let outputs = if fault.is_some() {
        Vec::new()
    } else {
        vec![BitVector::from_u64(u64::from(memory.endian == MemoryEndian::Big), 1).unwrap()]
    };
    Ok(OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault,
    })
}

fn unprivileged_pair_setup(
    i: OpaqueInvocation<'_>,
    memory: MemoryControls,
    bindings: Option<&Bindings>,
) -> Result<OpaqueResult, EnvironmentError> {
    let invalid =
        || EnvironmentError::failure("AArch64 unprivileged pair", "incorrect service contract");
    if i.descriptor.identity.revision != 1
        || !matches!(i.descriptor.memory, OpaqueMemoryBehavior::None)
        || !i
            .arguments
            .iter()
            .map(BitVector::bits)
            .eq([32, 64, 64, 2, 2])
        || !i
            .descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .eq([64; 3])
        || !matches!(memory.endian, MemoryEndian::Little | MemoryEndian::Big)
    {
        return Err(invalid());
    }
    let bindings = bindings.ok_or_else(|| {
        EnvironmentError::unsupported("AArch64 unprivileged pair", "missing PE feature controls")
    })?;
    let word = i.arguments[0].low_u64() as u32;
    if word & 0xfa00_0000 != 0xe800_0000 {
        return Err(invalid());
    }
    let simd = word & 0x0400_0000 != 0;
    let load = word & 0x0040_0000 != 0;
    let mode = (word >> 23) & 3;
    let non_temporal = mode == 0;
    let postindex = mode == 1;
    let encoded_writeback = postindex || mode == 3;
    let offset = (((word << 10) as i32 >> 25) * if simd { 16 } else { 8 }) as u64;
    if i.arguments[2].low_u64() != offset {
        return Err(invalid());
    }
    let rn = word >> 5 & 31;
    let first = word & 31;
    let second = word >> 10 & 31;
    let sp = rn == 31;
    let tagchecked = encoded_writeback || !sp;
    let base = i.arguments[1].low_u64();
    let undef = || {
        EnvironmentError::architectural_fault(crate::arm64::programs::AARCH64_UNDEFINED_INSTRUCTION)
    };
    let prepare = || -> Result<[u64; 3], EnvironmentError> {
        // Arm requires FEAT_FP and FEAT_AdvSIMD to be implemented together.
        if !bindings.has_feature("LSUI") || simd && !bindings.has_feature("AdvSIMD") {
            return Err(undef());
        }
        let mut writeback = encoded_writeback;
        let mut unknown_wb = false;
        let mut unknown_first = false;
        let mut unknown_second = false;
        if writeback && !simd && !sp && (first == rn || second == rn) {
            match i.arguments[3].low_u64() {
                0 if load => writeback = false,
                0 => {}
                1 if load => unknown_wb = true,
                1 => {
                    unknown_first = first == rn;
                    unknown_second = second == rn;
                }
                2 => return Err(undef()),
                _ => return Ok([0; 3]),
            }
        }
        let mut second_commit = load;
        if load && first == second {
            match i.arguments[4].low_u64() {
                0 => {
                    unknown_first = true;
                    second_commit = !simd && !non_temporal;
                    unknown_second = second_commit;
                }
                1 => return Err(undef()),
                2 => return Ok([0; 3]),
                _ => return Err(invalid()),
            }
        }
        if simd {
            bindings
                .check_simd_access()
                .map_err(|error| simd_fault(bindings, error))?;
        }
        check_sp(base, sp && memory.enforce_sp_alignment)?;
        let updated = unprivileged_cpa(memory).address_add(base, offset);
        let address = if postindex { base } else { updated };
        let descriptor = u64::from(memory.endian == MemoryEndian::Big)
            | 2
            | u64::from(unknown_first) << 2
            | u64::from(unknown_second) << 3
            | u64::from(writeback) << 4
            | u64::from(unknown_wb) << 5
            | u64::from(second_commit) << 6
            | u64::from(tagchecked) << 7
            | u64::from(non_temporal) << 8;
        Ok([address, descriptor, updated])
    };
    let (outputs, fault) = match prepare() {
        Ok(values) => (
            values
                .into_iter()
                .map(|value| BitVector::from_u64(value, 64).unwrap())
                .collect(),
            None,
        ),
        Err(fault @ EnvironmentError::ArchitecturalFault { .. }) => (Vec::new(), Some(fault)),
        Err(error) => return Err(error),
    };
    Ok(OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault,
    })
}

fn exclusive_store_setup(
    i: OpaqueInvocation<'_>,
    memory: MemoryControls,
    bindings: Option<&Bindings>,
) -> Result<OpaqueResult, EnvironmentError> {
    let invalid = || {
        EnvironmentError::failure(
            "AArch64 unprivileged store-exclusive",
            "incorrect service contract",
        )
    };
    if i.descriptor.identity.revision != 0
        || !matches!(i.descriptor.memory, OpaqueMemoryBehavior::None)
        || !i.arguments.iter().map(BitVector::bits).eq([32, 64, 2, 2])
        || !i
            .descriptor
            .outputs
            .iter()
            .map(|output| output.bits)
            .eq([8])
    {
        return Err(invalid());
    }
    let bindings = bindings.ok_or_else(|| {
        EnvironmentError::unsupported(
            "AArch64 unprivileged store-exclusive",
            "missing PE feature controls",
        )
    })?;
    let word = i.arguments[0].low_u64() as u32;
    if word & 0xbfe0_7c00 != 0x8900_7c00 {
        return Err(invalid());
    }
    let rn = word >> 5 & 31;
    let rs = word >> 16 & 31;
    let rt = word & 31;
    let undef = || {
        EnvironmentError::architectural_fault(crate::arm64::programs::AARCH64_UNDEFINED_INSTRUCTION)
    };
    let prepare = || -> Result<u64, EnvironmentError> {
        if !bindings.has_feature("LSUI") {
            return Err(undef());
        }
        let mut desc = 1;
        // The data-overlap constraint precedes the base-overlap constraint.
        for (overlaps, argument, unknown) in [(rs == rt, 2, 2), (rs == rn && rn != 31, 3, 4)] {
            if overlaps {
                match i.arguments[argument].low_u64() {
                    0 => desc |= unknown,
                    1 => return Err(undef()),
                    2 => return Ok(0),
                    _ => return Err(invalid()),
                }
            }
        }
        check_sp(
            i.arguments[1].low_u64(),
            rn == 31 && memory.enforce_sp_alignment,
        )?;
        Ok(desc)
    };
    let (outputs, fault) = match prepare() {
        Ok(value) => (vec![BitVector::from_u64(value, 8).unwrap()], None),
        Err(fault @ EnvironmentError::ArchitecturalFault { .. }) => (Vec::new(), Some(fault)),
        Err(error) => return Err(error),
    };
    Ok(OpaqueResult {
        outputs,
        effects: Some(StateDelta::default()),
        fault,
    })
}

fn structured_simd_access<E: RegisterEnvironment>(
    env: &mut E,
    invocation: OpaqueInvocation<'_>,
    memory: MemoryControls,
    bindings: Option<&Bindings>,
) -> Result<OpaqueResult, EnvironmentError> {
    let [uses_sp] = invocation.arguments else {
        return Err(EnvironmentError::failure(
            "AArch64 structured transfer",
            "invalid inputs",
        ));
    };
    if invocation.descriptor.identity.revision != 0
        || !matches!(invocation.descriptor.memory, OpaqueMemoryBehavior::None)
        || !invocation.descriptor.outputs.is_empty()
        || uses_sp.bits() != 1
    {
        return Err(EnvironmentError::failure(
            "AArch64 structured transfer",
            "invalid contract",
        ));
    }
    let mut check = || -> Result<(), EnvironmentError> {
        if let Some(bindings) = bindings {
            check_simd_with(env, bindings, |error| {
                let syndrome = match error {
                    BindingError::AccessTrap => bindings.simd_access_syndrome,
                    // EC=0x1d, IL=1, ISS[2:0]=0b001 for illegal streaming use.
                    BindingError::Scalable(
                        crate::arm64::sve::ScalableStateError::StreamingTrap,
                    ) => Some(0x7600_0001),
                    _ => None,
                };
                if let (Some(syndrome), Some(kind)) = (syndrome, bindings.fault(&error)) {
                    return EnvironmentError::architectural_fault_with_value(
                        kind,
                        BitVector::from_u64(u64::from(syndrome), 32).unwrap(),
                    );
                }
                simd_fault(bindings, error)
            })?;
        }
        if uses_sp.low_u64() != 0 && memory.enforce_sp_alignment {
            let sp = env.read_register(regmap::REG_SP)?.low_u64();
            check_sp(sp, true).map_err(|error| match error {
                EnvironmentError::ArchitecturalFault { kind } => {
                    // EC=0x26, IL=1 for SP alignment.
                    EnvironmentError::architectural_fault_with_value(
                        kind,
                        BitVector::from_u64(0x9a00_0000, 32).unwrap(),
                    )
                }
                other => other,
            })?;
        }
        Ok(())
    };
    let fault = match check() {
        Ok(()) => None,
        Err(
            fault @ (EnvironmentError::ArchitecturalFault { .. }
            | EnvironmentError::ArchitecturalValueFault { .. }),
        ) => Some(fault),
        Err(error) => return Err(error),
    };
    Ok(OpaqueResult {
        outputs: Vec::new(),
        effects: Some(StateDelta::default()),
        fault,
    })
}

pub(crate) fn check_simd<E: RegisterEnvironment>(
    env: &mut E,
    bindings: &Bindings,
) -> Result<(), EnvironmentError> {
    check_simd_with(env, bindings, |error| simd_fault(bindings, error))
}

fn check_simd_with<E: RegisterEnvironment>(
    env: &mut E,
    bindings: &Bindings,
    binding_error: impl Fn(BindingError) -> EnvironmentError,
) -> Result<(), EnvironmentError> {
    bindings.check_simd_access().map_err(&binding_error)?;
    if bindings.scalable.sme_implemented {
        let streaming = env.read_register(regmap::REG_STREAMING)?.low_u64() != 0;
        bindings
            .check_streaming_simd(streaming)
            .map_err(binding_error)?;
    }
    Ok(())
}

fn simd_fault(bindings: &Bindings, error: BindingError) -> EnvironmentError {
    bindings.fault(&error).map_or_else(
        || EnvironmentError::unsupported("AArch64 SIMD access", error.to_string()),
        EnvironmentError::architectural_fault,
    )
}

pub(crate) fn check_sp(base: u64, enforce: bool) -> Result<(), EnvironmentError> {
    if enforce && base & 15 != 0 {
        return Err(EnvironmentError::architectural_fault(FaultKind::new(
            "aarch64.sp.alignment",
            FaultTrigger::Alignment,
            FaultClass::Fault,
        )));
    }
    Ok(())
}
