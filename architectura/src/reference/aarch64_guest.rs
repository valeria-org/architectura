//! Executable guest memory services shared by the reference and C ABI machines.
//! The caller supplies resolved access policy; the underlying memory environment
//! remains responsible for translation, permission checks and architectural faults.
use crate::arm64::tindex::{PrepareError, TIndexState, Transition, TransitionKind};
use crate::reference::{
    BitVector, EnvironmentError, MemoryAccessKind, MemoryDelta, MemoryEnvironment,
    ObservedOpaqueResult, OpaqueInvocation, OpaqueMemoryAccess, OpaqueMemoryOrder,
    OpaqueMemoryTrace, OpaqueResult, StateDelta,
};
use crate::reference::{RegisterDelta, RegisterEnvironment};
use architectura_core::{
    AddrSpace, MayFaultPolicy, MemoryAccessRequest, MemoryEndian, MemoryOrdering,
};
use std::collections::BTreeMap;
/// Services whose behavior belongs to an OS or vendor guest receive the same
/// register/memory/choice surfaces as built-in services. They return an exact
/// mutation report, including mutations preceding an architectural exception.
pub trait GuestEnvironment:
    MemoryEnvironment + RegisterEnvironment + crate::reference::ChoiceEnvironment
{
}
impl<E: MemoryEnvironment + RegisterEnvironment + crate::reference::ChoiceEnvironment>
    GuestEnvironment for E
{
}
pub type ExtensionService = fn(
    &mut Vec<u8>,
    &mut dyn GuestEnvironment,
    OpaqueInvocation<'_>,
) -> Result<OpaqueResult, EnvironmentError>;
#[derive(Clone, Debug)]
pub struct ExtensionBinding {
    pub inputs: Vec<u16>,
    pub outputs: Vec<u16>,
    pub max_mutations: usize,
    pub state: Vec<u8>,
    pub execute: ExtensionService,
}

/// Typed translation maintenance input for a guest extension binding.
#[derive(Clone, Copy)]
pub struct TlbiInvocation {
    pub instruction: crate::arm64::tlbi::Tlbi,
    pub operand: u128,
    pub pc: u64,
}

/// Effective controls for one checked translation-maintenance invocation.
#[derive(Clone, Copy)]
pub struct TlbiPolicy<'a> {
    pub features: &'a architectura_core::EnabledFeatures,
    pub access: crate::arm64::tlbi::AccessState,
    pub translation: crate::arm64::tlbi::TranslationState,
    pub broadcast: crate::arm64::tlbi::BroadcastState,
    pub domains: crate::arm64::tlbi::DomainRegisters<'a>,
    pub effective_fnxs: bool,
    pub reserved_rt: Option<crate::arm64::tlbi::ReservedRtChoice>,
    pub range: crate::arm64::tlbi::RangeResolution,
}

/// A checked maintenance operation ready to apply to the guest's caches.
pub struct PreparedTlbi {
    pub delivery: crate::arm64::tlbi::Delivery,
    pub selection: crate::arm64::tlbi::EntrySelection,
}

impl TlbiInvocation {
    pub fn decode(invocation: OpaqueInvocation<'_>) -> Result<Option<Self>, EnvironmentError> {
        let pair = match invocation.descriptor.identity.name.as_str() {
            "aarch64.system.tlbi.state" => false,
            "aarch64.system.tlbip.binding" => true,
            _ => return Ok(None),
        };
        let bad_contract = || {
            EnvironmentError::unsupported(
                "AArch64 TLBI",
                "invalid translation maintenance contract",
            )
        };
        if invocation.descriptor.identity.revision != 0 {
            return Err(bad_contract());
        }
        let widths: &[u16] = if pair {
            &[32, 128, 64, 64, 64]
        } else {
            &[32, 64, 64]
        };
        contract(invocation, widths, &[])?;
        let args = invocation.arguments;
        let instruction = crate::arm64::tlbi::Tlbi::from_word(args[0].low_u64() as u32)
            .filter(|instruction| instruction.paired() == pair)
            .ok_or_else(bad_contract)?;
        let low = u128::from(args[1].low_u64());
        let (operand, pc) = if pair {
            let high = args[1].limbs()[1];
            if high != args[2].low_u64() {
                return Err(bad_contract());
            }
            (low | u128::from(high) << 64, args[3].low_u64())
        } else {
            (low, args[2].low_u64())
        };
        Ok(Some(Self {
            instruction,
            operand,
            pc,
        }))
    }

    /// Check access before resolving cache selection or broadcasting an effect.
    /// A successful empty result is a retired instruction with no TLB effect.
    pub fn prepare(self, policy: TlbiPolicy<'_>) -> Result<Option<PreparedTlbi>, EnvironmentError> {
        use crate::arm64::tlbi::{AccessDecision, BroadcastState, DeliveryError};
        use architectura_core::{FaultClass, FaultKind, FaultTrigger};
        let undefined = || fault("aarch64.tlbi.undefined", FaultTrigger::Undefined);
        let access = self
            .instruction
            .resolve_access(policy.features, policy.access);
        match access {
            AccessDecision::Undefined => return Err(undefined()),
            AccessDecision::Trap(trap) => {
                let name = if trap.target_el == 2 {
                    "aarch64.tlbi.trap_el2"
                } else {
                    "aarch64.tlbi.trap_el3"
                };
                return Err(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
                    bv(u64::from(trap.esr), 32),
                ));
            }
            _ => {}
        }
        let Some(context) = access.translation_context(
            self.instruction,
            policy.features,
            policy.access,
            policy.translation,
        ) else {
            return Ok(None);
        };
        let delivery = self
            .instruction
            .resolve_delivery(
                self.operand,
                BroadcastState {
                    current_el: policy.access.current_el,
                    el2_enabled: policy.access.el2_enabled,
                    tlbid_implemented: context.tlbid_implemented,
                    ..policy.broadcast
                },
                policy.domains,
                policy.effective_fnxs,
                policy.reserved_rt,
            )
            .map_err(|error| {
                if error == DeliveryError::Undefined {
                    undefined()
                } else {
                    EnvironmentError::unsupported("AArch64 TLBI delivery", format!("{error:?}"))
                }
            })?;
        let selection = self
            .instruction
            .entry_selection(self.operand, context, policy.range)
            .map_err(|error| {
                EnvironmentError::unsupported("AArch64 TLBI selection", format!("{error:?}"))
            })?;
        Ok(Some(PreparedTlbi {
            delivery,
            selection,
        }))
    }
}

/// Allocation tags have a separate byte plane, indexed by the aligned logical
/// granule address. Each byte contains one four-bit allocation tag.
pub const ALLOCATION_TAG_SPACE: AddrSpace = AddrSpace::Vendor(0xa64);

#[derive(Clone, Debug)]
pub struct MemoryPolicy {
    pub endian: MemoryEndian,
    pub enforce_sp_alignment: bool,
    pub enforce_zt_alignment: bool,
    /// Address mask selected after resolving TBI and the guest address regime.
    pub address_mask: u64,
    pub mops: Option<crate::arm64::mops::StagePolicy>,
}
impl MemoryPolicy {
    pub fn validate(&self) -> Result<(), EnvironmentError> {
        if !matches!(self.endian, MemoryEndian::Little | MemoryEndian::Big) {
            return Err(EnvironmentError::unsupported(
                "AArch64 memory policy",
                "unresolved endianness",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Debug, Default)]
pub struct State {
    pub memory: Option<MemoryPolicy>,
    pub hints: Option<super::aarch64_hints::HintState>,
    pub unprivileged: Option<super::aarch64_memory::UnprivilegedMemoryPolicy>,
    pub limited_order: Option<LimitedOrderPolicy>,
    pub cpa: Option<crate::arm64::CpaPolicy>,
    pub tindex: Option<TIndexPolicy>,
    pub atomic: Option<AtomicPolicy>,
    pub mte: Option<MtePolicy>,
    pub ls64: Option<Ls64Policy>,
    pub dc_zva: Option<DcZvaPolicy>,
    /// Resolved CheckCFLTEnabled permission from the executing EL, host mode,
    /// and SCTLR2.EnCF0. A missing decision requires an explicit guest binding.
    pub conditional_fault_enabled: Option<bool>,
    /// Caller-supplied architectural trees for lengths whose topology is not
    /// established by the published power-of-two FPReduce helper.
    pub reduction_plans: BTreeMap<(u16, u16), crate::arm64::sve_fp_reduce::ReductionPlan>,
    pub quad_reduction_plans: BTreeMap<u16, [u32; 16]>,
    pub aes_key_indices: BTreeMap<(u16, u16, u8), u16>,
    /// Exact identity/revision bindings for system, PAUTH, GXF, permission and
    /// device policies owned by the embedding guest. No wildcard admission.
    pub extensions: BTreeMap<(String, u32), ExtensionBinding>,
    lease: Option<Lease>,
    deferred_mops_fault: Option<(u64, EnvironmentError)>,
    next_token: u64,
}

/// Per-PE LORegion system register state and effective access controls.
#[derive(Clone, Debug)]
pub struct LimitedOrderPolicy {
    pub regions: crate::arm64::limited_order::RegionBank,
    pub access: crate::arm64::limited_order::AccessControls,
}
/// Resolved device response: whether data transfers and the returned status.
pub type Ls64Response = fn(u32, u64) -> Result<(bool, u64), EnvironmentError>;
#[derive(Clone, Debug)]
pub struct Ls64Policy {
    pub implemented: bool,
    pub status_implemented: bool,
    pub accdata_implemented: bool,
    pub accdata: u64,
    /// Resolve region support and device response before a status store. The
    /// bool selects whether this concrete outcome transfers the supplied data.
    pub response: Option<Ls64Response>,
}
/// Effective instruction access after resolving DZE, TDZ, TGE and fine-grained traps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DcZvaAccess {
    Allowed,
    TrapToEl1,
    TrapToEl2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DcZvaBlock {
    pub original_address: u64,
    pub virtual_base: u64,
    pub bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DcZvaRegion {
    Normal { address: u64 },
    Device,
}

/// Block translation, write permission, and watchpoint checks before any stores.
pub type DcZvaTranslate = fn(DcZvaBlock) -> Result<DcZvaRegion, EnvironmentError>;
/// The synchronous tag check for a byte, given its offset in the original block.
pub type DcZvaCheckTag =
    fn(&mut dyn MemoryEnvironment, DcZvaBlock, u16) -> Result<(), EnvironmentError>;

#[derive(Clone, Copy, Debug)]
pub struct DcZvaPolicy {
    bytes: u16,
    pub access: DcZvaAccess,
    /// Omit for a flat Normal memory image with the configured TBI mask.
    pub translate: Option<DcZvaTranslate>,
    /// Omit when the effective access does not check allocation tags.
    pub check_tag: Option<DcZvaCheckTag>,
}

impl DcZvaPolicy {
    pub fn from_dczid_bs(bs: u8, access: DcZvaAccess) -> Result<Self, EnvironmentError> {
        if bs > 9 {
            return Err(EnvironmentError::failure(
                "DC ZVA",
                "DCZID_EL0.BS exceeds 9",
            ));
        }
        Ok(Self {
            bytes: 4 << bs,
            access,
            translate: None,
            check_tag: None,
        })
    }

    pub fn block(self, original_address: u64) -> DcZvaBlock {
        DcZvaBlock {
            original_address,
            virtual_base: original_address & !(u64::from(self.bytes) - 1),
            bytes: self.bytes,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MtePolicy {
    pub enabled: bool,
    pub current_el: u8,
    pub exclude: u16,
    pub rrnd: bool,
    pub seed: u16,
    pub tag: u8,
    /// GMID/DCZID sizes expressed as bytes, resolved from their BS fields.
    pub gmid_bytes: u16,
    pub dczid_bytes: u16,
}
fn nonexcluded(mut tag: u8, mut offset: u8, exclude: u16) -> u8 {
    if exclude == u16::MAX {
        return 0;
    }
    if offset == 0 {
        while exclude & (1 << tag) != 0 {
            tag = (tag + 1) & 15;
        }
    }
    while offset != 0 {
        offset -= 1;
        tag = (tag + 1) & 15;
        while exclude & (1 << tag) != 0 {
            tag = (tag + 1) & 15;
        }
    }
    tag
}
/// A single-agent atomic oracle. Selecting this asserts that no other agent
/// observes or mutates its byte image during prepare/finish. Multi-agent guests
/// must supply an adapter that holds their actual shareability-domain lock.
#[derive(Clone, Debug)]
pub struct AtomicPolicy {
    pub single_agent: bool,
    pub the: bool,
    pub d128: bool,
    pub lsfe: bool,
    pub protection_enabled: bool,
    pub write_failed_cas: bool,
    pub rcwmask: [u64; 2],
    pub rcwsmask: [u64; 2],
}
#[derive(Clone, Debug)]
struct Lease {
    word: u32,
    address: u64,
    bits: u16,
    token: u64,
}
/// Resolved transitions keyed by kind, old index and target index. Successful
/// entries contain the permission and speculation-barrier decisions.
pub type TIndexTable = BTreeMap<(TransitionKind, u8, u8), Result<(bool, bool), EnvironmentError>>;
/// Resolved TTT entries can include the exact memory fault from a guest table
/// lookup. Missing entries refuse execution; they never imply permission.
#[derive(Clone, Debug)]
pub struct TIndexPolicy {
    pub state: TIndexState,
    pub table: TIndexTable,
    pub enter_vector: u64,
    prepared: Option<Transition>,
}
impl TIndexPolicy {
    pub fn new(state: TIndexState, enter_vector: u64) -> Self {
        Self {
            state,
            table: BTreeMap::new(),
            enter_vector,
            prepared: None,
        }
    }
}
fn write<E: RegisterEnvironment>(
    env: &mut E,
    delta: &mut StateDelta,
    cid: u32,
    bits: u16,
    value: u64,
) -> Result<(), EnvironmentError> {
    let register = crate::arm64::regmap::system(cid, bits);
    let previous = env.read_register(register).ok();
    let value = bv(value, bits);
    let policy = architectura_core::RegisterWritePolicy::Default;
    env.write_register(register, &value, policy)?;
    delta.registers.push(RegisterDelta {
        register,
        previous,
        value,
        policy,
    });
    Ok(())
}
fn bv(n: u64, bits: u16) -> BitVector {
    BitVector::from_u64(n, bits).expect("validated guest width")
}
fn fault(name: &'static str, trigger: architectura_core::FaultTrigger) -> EnvironmentError {
    EnvironmentError::architectural_fault(architectura_core::FaultKind::new(
        name,
        trigger,
        architectura_core::FaultClass::Fault,
    ))
}
fn undef() -> EnvironmentError {
    EnvironmentError::architectural_fault(crate::arm64::programs::AARCH64_UNDEFINED_INSTRUCTION)
}
fn binding(
    error: crate::arm64::guest::BindingError,
    b: &crate::arm64::guest::Bindings,
) -> EnvironmentError {
    b.fault(&error)
        .map(EnvironmentError::architectural_fault)
        .unwrap_or_else(|| {
            EnvironmentError::unsupported("AArch64 access policy", error.to_string())
        })
}
fn request(
    space: AddrSpace,
    bits: u16,
    endian: MemoryEndian,
    ordering: MemoryOrdering,
) -> MemoryAccessRequest {
    let mut r = MemoryAccessRequest::new(space, 64, bits, 8, endian);
    r.ordering = ordering;
    r.may_fault = MayFaultPolicy::MayFault;
    if space == ALLOCATION_TAG_SPACE {
        r.class = architectura_core::MemoryAccessClass::Tag;
    }
    r
}

fn store<E: MemoryEnvironment>(
    env: &mut E,
    delta: &mut StateDelta,
    address: u64,
    value: BitVector,
    r: MemoryAccessRequest,
) -> Result<(), EnvironmentError> {
    let address = bv(address, 64);
    let previous = env.store_memory(&address, &value, &r)?;
    delta.memory.push(MemoryDelta {
        address,
        request: r,
        previous,
        value,
        aarch64_asimd_access: None,
    });
    Ok(())
}

#[derive(Clone, Copy)]
struct MopsAddress {
    logical: u64,
    virtual_address: u64,
    offset: u64,
}

fn mops_access<E: MemoryEnvironment>(
    env: &mut E,
    delta: &mut StateDelta,
    trace: Option<&mut OpaqueMemoryTrace>,
    address: MopsAddress,
    request: MemoryAccessRequest,
    store_value: Option<BitVector>,
) -> Result<BitVector, EnvironmentError> {
    let (kind, outcome) = if let Some(value) = store_value {
        (
            MemoryAccessKind::Store,
            store(
                env,
                delta,
                address.virtual_address,
                value.clone(),
                request.clone(),
            )
            .map(|()| value),
        )
    } else {
        (
            MemoryAccessKind::Load,
            env.load_memory(&bv(address.virtual_address, 64), &request),
        )
    };
    if let Some(trace) = trace {
        trace.accesses.push(OpaqueMemoryAccess {
            kind,
            logical_address: bv(address.logical, 64),
            virtual_address: bv(address.virtual_address, 64),
            request,
            transfer_offset: address.offset,
            outcome: outcome.clone(),
        });
    }
    outcome
}

fn contract(
    i: OpaqueInvocation<'_>,
    inputs: &[u16],
    outputs: &[u16],
) -> Result<(), EnvironmentError> {
    if i.arguments.len() != inputs.len()
        || i.arguments
            .iter()
            .zip(inputs)
            .any(|(v, &bits)| v.bits() != bits)
        || i.descriptor
            .outputs
            .iter()
            .map(|v| v.bits)
            .ne(outputs.iter().copied())
    {
        return Err(EnvironmentError::unsupported(
            "AArch64 guest service",
            "contract mismatch",
        ));
    }
    Ok(())
}

fn is_dc_zva(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.name == "aarch64.system.dc.state"
        && i.descriptor.identity.revision == 0
        && i.arguments.first().is_some_and(|word| {
            word.bits() == 32 && crate::arm64::base_system::is_dc_zva(word.low_u64() as u32)
        })
}

fn dc_zva_trap(access: DcZvaAccess, word: u32) -> Option<EnvironmentError> {
    use architectura_core::{FaultClass, FaultKind, FaultTrigger};
    let name = match access {
        DcZvaAccess::Allowed => return None,
        DcZvaAccess::TrapToEl1 => "aarch64.dczva.trap_el1",
        DcZvaAccess::TrapToEl2 => "aarch64.dczva.trap_el2",
    };
    // AArch64_SystemAccessTrapSyndrome, EC=0x18 and IL=1.
    let iss = ((word >> 19 & 3) << 20)
        | ((word >> 5 & 7) << 17)
        | ((word >> 16 & 7) << 14)
        | ((word >> 12 & 15) << 10)
        | ((word & 31) << 5)
        | ((word >> 8 & 15) << 1)
        | (word >> 21 & 1);
    let esr = (0x18 << 26) | (1 << 25) | iss;
    Some(EnvironmentError::architectural_fault_with_value(
        FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
        bv(u64::from(esr), 32),
    ))
}

fn is_cpa_control(i: OpaqueInvocation<'_>) -> bool {
    i.descriptor.identity.revision == 0
        && matches!(
            i.descriptor.identity.name.as_str(),
            "aarch64.cpa.controls" | "aarch64.cpa.sve.controls"
        )
}

impl State {
    /// Bounds the ordered attempt trace, separately from committed writes.
    pub fn memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        if invocation.descriptor.identity.name != "aarch64.mops.memory_stage"
            || invocation.descriptor.identity.revision != 0
            || self.memory.as_ref()?.mops.is_none()
            || self.extensions.contains_key(&(
                invocation.descriptor.identity.name.clone(),
                invocation.descriptor.identity.revision,
            ))
        {
            return None;
        }
        let word = invocation.arguments.first()?.low_u64() as u32;
        let (kind, _) = crate::arm64::mops::decoded_kind_stage(word)?;
        let quota = usize::try_from(invocation.arguments.get(6)?.low_u64()).unwrap_or(usize::MAX);
        Some(match kind {
            0 | 1 => quota.saturating_mul(2),
            2 => quota,
            3 => quota.saturating_add(quota / 16),
            _ => quota / 16,
        })
    }

    /// External mutation bound for a configured LOR system register access.
    pub fn limited_order_effect_bound(&self, i: OpaqueInvocation<'_>) -> Option<usize> {
        (self.limited_order.is_some()
            && i.descriptor.identity.revision == 0
            && matches!(
                i.descriptor.identity.name.as_str(),
                "aarch64.lor.read" | "aarch64.lor.write"
            ))
        .then_some(0)
    }

    /// Execute a LOR system register access independently of vector bindings.
    pub fn invoke_limited_order(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Option<OpaqueResult>, EnvironmentError> {
        use crate::arm64::limited_order::{RegisterAccess, RegisterFault};
        use architectura_core::{FaultClass, FaultKind, FaultTrigger};
        if self.limited_order_effect_bound(i).is_none() {
            return Ok(None);
        }
        let read = i.descriptor.identity.name == "aarch64.lor.read";
        if read {
            contract(i, &[32], &[64])?;
        } else {
            contract(i, &[32, 64], &[])?;
        }
        let access = RegisterAccess::from_word(i.arguments[0].low_u64() as u32)
            .filter(|access| access.read == read)
            .ok_or_else(|| EnvironmentError::failure("AArch64 LOR", "invalid register access"))?;
        let policy = self.limited_order.as_mut().unwrap();
        let fault = access.check(policy.access).err().map(|error| match error {
            RegisterFault::Undefined => fault("aarch64.lor.undefined", FaultTrigger::Undefined),
            RegisterFault::Trap { target_el, esr } => {
                let name = if target_el == 2 {
                    "aarch64.lor.trap_el2"
                } else {
                    "aarch64.lor.trap_el3"
                };
                EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(name, FaultTrigger::Privileged, FaultClass::Fault),
                    bv(u64::from(esr), 32),
                )
            }
        });
        let mut outputs = Vec::new();
        if fault.is_none() {
            if read {
                outputs.push(bv(policy.regions.read(access.register), 64));
            } else {
                policy
                    .regions
                    .write(access.register, i.arguments[1].low_u64());
            }
        }
        Ok(Some(OpaqueResult {
            outputs,
            effects: Some(StateDelta::default()),
            fault,
        }))
    }

    pub fn ordered_simd_memory(&self) -> super::aarch64_ordered_simd::MemoryControls {
        let mut controls = super::aarch64_ordered_simd::MemoryControls {
            cpa: self.cpa.unwrap_or_default(),
            unprivileged: self.unprivileged,
            ..Default::default()
        };
        if let Some(policy) = &self.memory {
            controls.endian = policy.endian;
            controls.enforce_sp_alignment = policy.enforce_sp_alignment;
            controls.address_mask = policy.address_mask;
        }
        controls
    }

    /// Maximum mutations, checked before entering a service. Limits are exact
    /// for single accesses and conservative for the configured MOPS quota.
    pub fn effect_bound(&self, i: OpaqueInvocation<'_>) -> Option<usize> {
        if let Some(binding) = self.extensions.get(&(
            i.descriptor.identity.name.clone(),
            i.descriptor.identity.revision,
        )) {
            return Some(binding.max_mutations);
        }
        if let Some(hint) = super::aarch64_hints::Hint::decode(i)
            && self.hints.as_ref().is_some_and(|hints| hints.accepts(hint))
        {
            return Some(0);
        }
        if let Some(bound) = self.limited_order_effect_bound(i) {
            return Some(bound);
        }
        if let Some(bound) = super::aarch64_memory::effect_bound(i) {
            return Some(bound);
        }
        if self.cpa.is_some() && is_cpa_control(i) {
            return Some(0);
        }
        if let Some(policy) = self.dc_zva
            && is_dc_zva(i)
        {
            return Some(if policy.access == DcZvaAccess::Allowed {
                usize::from(policy.bytes)
            } else {
                0
            });
        }
        if matches!(
            i.descriptor.identity.name.as_str(),
            "aarch64.sve.fp.reduction.plan"
                | "aarch64.sve.fp.quad.reduction.plan"
                | "aarch64.sve.aes2.key_index"
        ) {
            return Some(0);
        }
        if self.conditional_fault_enabled.is_some()
            && i.descriptor.identity.name == "aarch64.cflt.access"
        {
            return Some(0);
        }
        if self.mte.is_some() {
            match i.descriptor.identity.name.as_str() {
                "aarch64.mte.access" | "aarch64.mte.tag.controls" => return Some(0),
                "aarch64.mte.choose_tag_or_zero" => return Some(2),
                _ => {}
            }
        }
        if self.tindex.is_some() {
            match i.descriptor.identity.name.as_str() {
                "aarch64.tindex.prepare" | "aarch64.tindex.synchronize" => return Some(0),
                "aarch64.tindex.commit" => return Some(1),
                "aarch64.tindex.enter" => return Some(3),
                _ => {}
            }
        }
        self.memory.as_ref()?;
        if self.ls64.is_some() {
            match i.descriptor.identity.name.as_str() {
                "aarch64.ls64.controls" | "aarch64.ls64.load" => return Some(0),
                "aarch64.ls64.store" | "aarch64.ls64.store_status" => return Some(1),
                _ => {}
            }
        }
        if self.mte.is_some() {
            match i.descriptor.identity.name.as_str() {
                "aarch64.mte.memory.setup"
                | "aarch64.mte.address_increment"
                | "aarch64.mte.tag.read" => return Some(0),
                "aarch64.mte.tag.write"
                | "aarch64.mte.data.write128"
                | "aarch64.mte.data.write256" => return Some(1),
                _ => {}
            }
        }
        if self.atomic.is_some() {
            match i.descriptor.identity.name.as_str() {
                "aarch64.lsfe.controls" | "aarch64.lsfe.prepare" | "aarch64.rcw.prepare" => {
                    return Some(0)
                }
                "aarch64.lsfe.finish" | "aarch64.rcw.finish" => return Some(1),
                _ => {}
            }
        }
        Some(match i.descriptor.identity.name.as_str() {
            "aarch64.decoder_extension.memory.prepare"
            | "aarch64.decoder_extension.memory.load"
            | "aarch64.mops.controls"
            | "aarch64.mops.stage_quota"
            | "aarch64.mops.deferred_abort" => 0,
            "aarch64.decoder_extension.memory.store" => {
                if i.descriptor.identity.revision == 1 {
                    8
                } else {
                    1
                }
            }
            "aarch64.lscp.setup" | "aarch64.lscp.load" => 0,
            "aarch64.lscp.store" => 16,
            "aarch64.mops.memory_stage" if i.descriptor.identity.revision == 0 => {
                let quota = i.arguments.get(6)?.low_u64();
                usize::try_from(quota.checked_add(quota / 16)?).ok()?
            }
            _ => return None,
        })
    }
    pub fn invoke<
        E: MemoryEnvironment + RegisterEnvironment + crate::reference::ChoiceEnvironment,
    >(
        &mut self,
        env: &mut E,
        b: &crate::arm64::guest::Bindings,
        i: OpaqueInvocation<'_>,
    ) -> Result<Option<OpaqueResult>, EnvironmentError> {
        self.invoke_inner(env, b, i, None)
    }

    pub fn invoke_observed<E: GuestEnvironment>(
        &mut self,
        env: &mut E,
        bindings: &crate::arm64::guest::Bindings,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<ObservedOpaqueResult>, EnvironmentError> {
        let mut memory_trace = None;
        let result = self.invoke_inner(env, bindings, invocation, Some(&mut memory_trace))?;
        Ok(result.map(|result| ObservedOpaqueResult {
            result,
            memory_trace,
        }))
    }

    fn invoke_inner<E: GuestEnvironment>(
        &mut self,
        env: &mut E,
        b: &crate::arm64::guest::Bindings,
        i: OpaqueInvocation<'_>,
        observed: Option<&mut Option<OpaqueMemoryTrace>>,
    ) -> Result<Option<OpaqueResult>, EnvironmentError> {
        if self.effect_bound(i).is_none() {
            return Ok(None);
        }
        if let Some(binding) = self.extensions.get_mut(&(
            i.descriptor.identity.name.clone(),
            i.descriptor.identity.revision,
        )) {
            contract(i, &binding.inputs, &binding.outputs)?;
            return (binding.execute)(&mut binding.state, env, i).map(Some);
        }
        if let Some(hint) = super::aarch64_hints::Hint::decode(i)
            && let Some(hints) = self.hints.as_mut()
            && hints.accepts(hint)
        {
            contract(i, hint.inputs(), &[])?;
            return hints.invoke(hint, i).map(Some);
        }
        if let Some(result) = self.invoke_limited_order(i)? {
            return Ok(Some(result));
        }
        if super::aarch64_memory::effect_bound(i).is_some() {
            return super::aarch64_memory::invoke(env, i, self.ordered_simd_memory(), Some(b));
        }
        if let Some(cpa) = self.cpa
            && is_cpa_control(i)
        {
            contract(i, &[], &[2])?;
            let available = cpa.instructions()
                && (i.descriptor.identity.name == "aarch64.cpa.controls"
                    || b.scalable.sve_implemented);
            return Ok(Some(OpaqueResult {
                outputs: if available {
                    vec![bv(u64::from(cpa.controls()), 2)]
                } else {
                    Vec::new()
                },
                effects: Some(StateDelta::default()),
                fault: (!available).then(undef),
            }));
        }
        if let Some(policy) = self.dc_zva
            && is_dc_zva(i)
        {
            return self.dc_zva_service(env, i, policy).map(Some);
        }
        let revision = u32::from(matches!(
            i.descriptor.identity.name.as_str(),
            "aarch64.lscp.setup"
                | "aarch64.lscp.load"
                | "aarch64.lscp.store"
                | "aarch64.decoder_extension.memory.load"
                | "aarch64.decoder_extension.memory.store"
        ));
        let legacy = i.descriptor.identity.revision == 0;
        if !legacy && i.descriptor.identity.revision != revision {
            return Err(EnvironmentError::unsupported(
                "AArch64 guest service",
                "unsupported revision",
            ));
        }
        if i.descriptor.identity.name == "aarch64.cflt.access" {
            contract(i, &[], &[])?;
            if !b.has_feature("CFLT") || self.conditional_fault_enabled != Some(true) {
                return Err(undef());
            }
            return Ok(Some(OpaqueResult {
                outputs: Vec::new(),
                effects: Some(StateDelta::default()),
                fault: None,
            }));
        }
        if matches!(
            i.descriptor.identity.name.as_str(),
            "aarch64.sve.fp.reduction.plan"
                | "aarch64.sve.fp.quad.reduction.plan"
                | "aarch64.sve.aes2.key_index"
        ) {
            let output = self.topology(i)?;
            return Ok(Some(OpaqueResult {
                outputs: vec![output],
                effects: Some(StateDelta::default()),
                fault: None,
            }));
        }
        if i.descriptor.identity.name.starts_with("aarch64.tindex.") {
            return self.transition(env, i).map(Some);
        }
        if i.descriptor.identity.name.starts_with("aarch64.mte.") {
            return self.mte_service(env, b, i).map(Some);
        }
        if i.descriptor.identity.name.starts_with("aarch64.ls64.") {
            return self.ls64_service(env, b, i).map(Some);
        }
        if i.descriptor.identity.name.starts_with("aarch64.rcw.")
            || i.descriptor.identity.name.starts_with("aarch64.lsfe.")
        {
            return self.atomic_service(env, b, i).map(Some);
        }
        let p = self.memory.as_ref().unwrap().clone();
        p.validate()?;
        let mut delta = StateDelta::default();
        let args = i
            .arguments
            .iter()
            .map(BitVector::low_u64)
            .collect::<Vec<_>>();
        let name = i.descriptor.identity.name.as_str();
        let run = (|| -> Result<Vec<BitVector>, EnvironmentError> {
            match name {
                "aarch64.lscp.setup" => {
                    contract(
                        i,
                        if legacy {
                            &[32, 64, 64]
                        } else {
                            &[32, 64, 64, 2]
                        },
                        &[64, 64, 64],
                    )?;
                    if !(b.has_feature("LSCP") || b.has_feature("LSC64B")) {
                        return Err(undef());
                    }
                    let word = args[0] as u32;
                    let load = crate::arm64::guest::lscp_word(word).ok_or_else(undef)?;
                    if args[2] != 0 {
                        return Err(undef());
                    }
                    let unknown = if load && word & 31 == word >> 16 & 31 {
                        match args.get(3).copied().unwrap_or(1) {
                            0 => 12,
                            1 => return Err(undef()),
                            2 => return Ok(vec![bv(0, 64), bv(0, 64), bv(0, 64)]),
                            _ => return Err(undef()),
                        }
                    } else {
                        0
                    };
                    if word >> 5 & 31 == 31 && p.enforce_sp_alignment && args[1] & 15 != 0 {
                        return Err(fault(
                            "aarch64.sp.alignment",
                            architectura_core::FaultTrigger::Alignment,
                        ));
                    }
                    let descriptor = 2 | unknown | u64::from(p.endian == MemoryEndian::Big);
                    Ok(vec![
                        bv(args[1] & p.address_mask, 64),
                        bv(descriptor, 64),
                        bv(args[1], 64),
                    ])
                }
                "aarch64.lscp.load" | "aarch64.lscp.store" => {
                    let load = name.ends_with(".load");
                    contract(i, &[1, 64, 64, 128], if load { &[128] } else { &[] })?;
                    if args[0] == 0 {
                        return Ok(if load {
                            vec![BitVector::zero(128).unwrap()]
                        } else {
                            vec![]
                        });
                    }
                    use crate::arm64::pair_memory::LSCP_PAIR;
                    use architectura_core::{Atomicity, OpaqueMemoryBehavior};
                    let policy = Atomicity::GuestDefined {
                        policy: LSCP_PAIR,
                        group: None,
                    };
                    let OpaqueMemoryBehavior::Events(events) = &i.descriptor.memory else {
                        return Err(EnvironmentError::failure(
                            "LSCP pair",
                            "missing memory contract",
                        ));
                    };
                    let [event] = events.as_slice() else {
                        return Err(EnvironmentError::failure(
                            "LSCP pair",
                            "expected one memory event",
                        ));
                    };
                    let declared_policy = if legacy {
                        Atomicity::GuestDefined {
                            policy: crate::arm64::programs::A64_RCPC3_PAIR_LOW_FIRST,
                            group: None,
                        }
                    } else {
                        policy
                    };
                    if event.atomicity != declared_policy {
                        return Err(EnvironmentError::failure(
                            "LSCP pair",
                            "incorrect atomicity contract",
                        ));
                    }
                    env.preflight_guest_atomicity(LSCP_PAIR)?;
                    let mut r = request(AddrSpace::Data, 128, p.endian, event.ordering);
                    r.atomicity = policy;
                    r.volatility = event.volatility;
                    if load {
                        Ok(vec![env.load_memory(&bv(args[1], 64), &r)?])
                    } else {
                        super::aarch64_ordered_simd::store_ordered_transfer(
                            env,
                            &mut delta,
                            &bv(args[1], 64),
                            &i.arguments[3],
                            r,
                        )?;
                        Ok(vec![])
                    }
                }
                "aarch64.decoder_extension.memory.prepare" => {
                    contract(i, &[32, 64, 1, 1], &[64])?;
                    let word = args[0] as u32;
                    match crate::arm64::decoder_extensions::Form::decode(word).ok_or_else(undef)? {
                        crate::arm64::decoder_extensions::Form::Table { .. } => {
                            use crate::arm64::sme_storage::{
                                REQUIRE_SME2, REQUIRE_ZA, REQUIRE_ZT0,
                            };
                            b.storage
                                .resolve(
                                    REQUIRE_SME2 | REQUIRE_ZT0 | REQUIRE_ZA,
                                    args[2] != 0,
                                    args[3] != 0,
                                )
                                .map_err(|e| {
                                    binding(crate::arm64::guest::BindingError::Storage(e), b)
                                })?;
                            if p.enforce_zt_alignment && args[1] & 15 != 0 {
                                return Err(fault(
                                    "aarch64.zt.alignment",
                                    architectura_core::FaultTrigger::Alignment,
                                ));
                            }
                        }
                        crate::arm64::decoder_extensions::Form::Lane { .. } => {
                            if !b.has_feature("AdvSIMD")
                                || !(b.has_feature("LRCPC3") || b.has_feature("SVE_LRCPC"))
                            {
                                return Err(undef());
                            }
                            b.check_simd_access().map_err(|e| binding(e, b))?;
                            b.check_streaming_simd(args[2] != 0)
                                .map_err(|e| binding(e, b))?;
                        }
                        _ => return Err(undef()),
                    }
                    if word >> 5 & 31 == 31 && p.enforce_sp_alignment && args[1] & 15 != 0 {
                        return Err(fault(
                            "aarch64.sp.alignment",
                            architectura_core::FaultTrigger::Alignment,
                        ));
                    }
                    Ok(vec![bv(args[1] & p.address_mask, 64)])
                }
                "aarch64.decoder_extension.memory.load"
                | "aarch64.decoder_extension.memory.store" => {
                    let f = crate::arm64::decoder_extensions::Form::decode(
                        args.first().copied().unwrap_or(0) as u32,
                    )
                    .ok_or_else(undef)?;
                    let (load, bits, ordering) = match f {
                        crate::arm64::decoder_extensions::Form::Table { load } => {
                            (load, 8, MemoryOrdering::Unordered)
                        }
                        crate::arm64::decoder_extensions::Form::Lane { load, .. } => (
                            load,
                            64,
                            if load {
                                MemoryOrdering::AcquirePerLocation
                            } else {
                                MemoryOrdering::Release
                            },
                        ),
                        _ => return Err(undef()),
                    };
                    contract(
                        i,
                        &[32, 64, 64, bits],
                        if load {
                            std::slice::from_ref(&bits)
                        } else {
                            &[]
                        },
                    )?;
                    if load != name.ends_with(".load") {
                        return Err(undef());
                    }
                    let address = args[1].wrapping_add(args[2]) & p.address_mask;
                    let mut r = request(
                        AddrSpace::Data,
                        bits,
                        if bits == 8 {
                            MemoryEndian::Little
                        } else {
                            p.endian
                        },
                        ordering,
                    );
                    if !legacy {
                        use architectura_core::{Atomicity, OpaqueMemoryBehavior, OpaqueValueRef};
                        let policy = crate::arm64::pair_memory::SIMD_ORDERED;
                        let atomicity = Atomicity::GuestDefined {
                            policy,
                            group: None,
                        };
                        if !matches!(f, crate::arm64::decoder_extensions::Form::Lane { .. })
                            || args[2] != 0
                            || address != args[1]
                            || !matches!(&i.descriptor.memory, OpaqueMemoryBehavior::Events(events)
                                if matches!(events.as_slice(), [event] if event.atomicity == atomicity
                                    && event.ordering == ordering
                                    && event.address == Some(OpaqueValueRef::Input(1))))
                        {
                            return Err(EnvironmentError::failure(
                                "AArch64 ordered SIMD transfer",
                                "incorrect memory contract",
                            ));
                        }
                        env.preflight_guest_atomicity(policy)?;
                        r.atomicity = atomicity;
                    }
                    if load {
                        Ok(vec![env.load_memory(&bv(address, 64), &r)?])
                    } else {
                        if legacy {
                            store(env, &mut delta, address, i.arguments[3].clone(), r)?;
                        } else {
                            super::aarch64_ordered_simd::store_ordered_transfer(
                                env,
                                &mut delta,
                                &bv(address, 64),
                                &i.arguments[3],
                                r,
                            )?;
                        }
                        Ok(vec![])
                    }
                }
                "aarch64.mops.controls" => {
                    contract(i, &[32], &[64, 64, 64])?;
                    if !b.has_feature("MOPS") {
                        return Err(undef());
                    }
                    let policy = p.mops.ok_or_else(|| {
                        EnvironmentError::unsupported("MOPS", "missing stage policy")
                    })?;
                    let (kind, _) =
                        crate::arm64::mops::decoded_kind_stage(args[0] as u32).ok_or_else(undef)?;
                    if kind >= 3 && !b.has_feature("MTE") || kind == 4 && !b.has_feature("MOPS_GO")
                    {
                        return Err(undef());
                    }
                    let (a, f) = policy.controls(args[0] as u32).map_err(|_| undef())?;
                    Ok(vec![bv(a.into(), 64), bv(f.into(), 64), bv(0, 64)])
                }
                "aarch64.mops.stage_quota" => {
                    contract(i, &[32, 64, 64, 64, 4, 1, 1, 64], &[64])?;
                    let policy = p.mops.ok_or_else(|| {
                        EnvironmentError::unsupported("MOPS", "missing stage policy")
                    })?;
                    let q = policy
                        .quota(
                            args[0] as u32,
                            args[1],
                            args[3],
                            args[4] as u8,
                            args[5] != 0,
                            args[6] != 0,
                        )
                        .map_err(|e| match e {
                            crate::arm64::mops::StageError::Alignment => fault(
                                "aarch64.mops.alignment",
                                architectura_core::FaultTrigger::Alignment,
                            ),
                            _ => undef(),
                        })?;
                    Ok(vec![bv(q, 64)])
                }
                "aarch64.mops.memory_stage" => {
                    contract(i, &[32, 64, 64, 64, 1, 1, 64, 64], &[64, 64])?;
                    if self.deferred_mops_fault.is_some() {
                        return Err(EnvironmentError::failure(
                            "MOPS",
                            "unconsumed deferred abort",
                        ));
                    }
                    let (kind, _) =
                        crate::arm64::mops::decoded_kind_stage(args[0] as u32).ok_or_else(undef)?;
                    let policy = p.mops.ok_or_else(|| {
                        EnvironmentError::unsupported("MOPS", "missing stage policy")
                    })?;
                    let option_a = args[4] != 0;
                    let forward = args[5] != 0;
                    let quota = args[6];
                    policy.controls(args[0] as u32).map_err(|error| {
                        EnvironmentError::failure("MOPS memory stage", format!("{error:?}"))
                    })?;
                    let remaining = if option_a && forward {
                        args[3].wrapping_neg()
                    } else {
                        args[3]
                    };
                    if quota > remaining || (kind >= 3 && !quota.is_multiple_of(16)) {
                        return Err(EnvironmentError::failure(
                            "MOPS memory stage",
                            "quota is outside the formatted transfer",
                        ));
                    }
                    let logical = |pointer: u64, offset: u64| {
                        if option_a {
                            if forward {
                                pointer.wrapping_add(args[3]).wrapping_add(offset)
                            } else {
                                pointer.wrapping_add(args[3]).wrapping_sub(offset + 1)
                            }
                        } else if forward {
                            pointer.wrapping_add(offset)
                        } else {
                            pointer.wrapping_sub(offset + 1)
                        }
                    };
                    let address = |pointer, offset, granule| {
                        let alignment_mask = if granule { !15 } else { u64::MAX };
                        let logical = logical(pointer, offset) & alignment_mask;
                        MopsAddress {
                            logical,
                            virtual_address: logical & p.address_mask,
                            offset,
                        }
                    };
                    let mut trace = observed.map(|output| {
                        output.insert(OpaqueMemoryTrace {
                            order: if kind < 2 {
                                OpaqueMemoryOrder::Aarch64MopsCopy
                            } else {
                                OpaqueMemoryOrder::None
                            },
                            accesses: Vec::new(),
                        })
                    });
                    let mut credit = 0;
                    while credit < quota {
                        let block = policy.block_bytes.min(quota - credit);
                        let block_start = credit;
                        let transfer = (|| -> Result<(), EnvironmentError> {
                            let mut data_fault = None;
                            if kind < 2 {
                                // MemCpyBytes reads the whole successful prefix
                                // of a block before writing it. A later write
                                // fault takes priority over the captured read fault.
                                let mut buffered = Vec::new();
                                for n in 0..block {
                                    let offset = block_start + n;
                                    match mops_access(
                                        env,
                                        &mut delta,
                                        trace.as_deref_mut(),
                                        address(args[2], offset, false),
                                        request(
                                            AddrSpace::Data,
                                            8,
                                            MemoryEndian::Little,
                                            MemoryOrdering::Unordered,
                                        ),
                                        None,
                                    ) {
                                        Ok(value) => buffered.push(value),
                                        Err(
                                            e @ (EnvironmentError::ArchitecturalFault { .. }
                                            | EnvironmentError::ArchitecturalValueFault {
                                                ..
                                            }
                                            | EnvironmentError::ArchitecturalMemoryFault {
                                                ..
                                            }),
                                        ) => {
                                            data_fault = Some(e);
                                            break;
                                        }
                                        Err(e) => return Err(e),
                                    }
                                }
                                for (n, value) in buffered.into_iter().enumerate() {
                                    mops_access(
                                        env,
                                        &mut delta,
                                        trace.as_deref_mut(),
                                        address(args[1], block_start + n as u64, false),
                                        request(
                                            AddrSpace::Data,
                                            8,
                                            MemoryEndian::Little,
                                            MemoryOrdering::Unordered,
                                        ),
                                        Some(value),
                                    )?;
                                    credit += 1;
                                }
                            } else if kind != 4 {
                                for n in 0..block {
                                    let offset = block_start + n;
                                    let value = bv(args[2] & 255, 8);
                                    if let Err(e) = mops_access(
                                        env,
                                        &mut delta,
                                        trace.as_deref_mut(),
                                        address(args[1], offset, false),
                                        request(
                                            AddrSpace::Data,
                                            8,
                                            MemoryEndian::Little,
                                            MemoryOrdering::Unordered,
                                        ),
                                        Some(value),
                                    ) {
                                        if !matches!(
                                            e,
                                            EnvironmentError::ArchitecturalFault { .. }
                                                | EnvironmentError::ArchitecturalValueFault { .. }
                                                | EnvironmentError::ArchitecturalMemoryFault { .. }
                                        ) {
                                            return Err(e);
                                        }
                                        data_fault = Some(e);
                                        break;
                                    }
                                    if kind < 3 {
                                        credit += 1;
                                    }
                                }
                            }
                            let mut tag_fault = None;
                            if kind >= 3 {
                                // MemSetTags visits granules from the high end,
                                // including after an earlier data write abort.
                                for n in (0..block / 16).rev().map(|n| n * 16) {
                                    if let Err(e) = mops_access(
                                        env,
                                        &mut delta,
                                        trace.as_deref_mut(),
                                        address(args[1], block_start + n, true),
                                        request(
                                            ALLOCATION_TAG_SPACE,
                                            8,
                                            MemoryEndian::Little,
                                            MemoryOrdering::Unordered,
                                        ),
                                        Some(bv(logical(args[1], block_start) >> 56 & 15, 8)),
                                    ) {
                                        if !matches!(
                                            e,
                                            EnvironmentError::ArchitecturalFault { .. }
                                                | EnvironmentError::ArchitecturalValueFault { .. }
                                                | EnvironmentError::ArchitecturalMemoryFault { .. }
                                        ) {
                                            return Err(e);
                                        }
                                        tag_fault = Some(e);
                                        break;
                                    }
                                    credit += 16;
                                }
                            }
                            if let Some(e) = data_fault.or(tag_fault) {
                                Err(e)
                            } else {
                                Ok(())
                            }
                        })();
                        if let Err(error) = transfer {
                            if !matches!(
                                error,
                                EnvironmentError::ArchitecturalFault { .. }
                                    | EnvironmentError::ArchitecturalValueFault { .. }
                                    | EnvironmentError::ArchitecturalMemoryFault { .. }
                            ) {
                                return Err(error);
                            }
                            self.next_token = self.next_token.wrapping_add(1).max(1);
                            self.deferred_mops_fault = Some((self.next_token, error));
                            return Ok(vec![bv(credit, 64), bv(self.next_token, 64)]);
                        }
                    }
                    Ok(vec![bv(credit, 64), bv(0, 64)])
                }
                "aarch64.mops.deferred_abort" => {
                    contract(i, &[64, 32], &[])?;
                    if args[0] == 0 {
                        return Ok(vec![]);
                    }
                    let (token, error) = self
                        .deferred_mops_fault
                        .take()
                        .ok_or_else(|| EnvironmentError::failure("MOPS", "unknown abort token"))?;
                    if token != args[0] {
                        self.deferred_mops_fault = Some((token, error));
                        return Err(EnvironmentError::failure("MOPS", "abort token mismatch"));
                    }
                    Err(error)
                }
                _ => unreachable!(),
            }
        })();
        match run {
            Ok(outputs) => Ok(Some(OpaqueResult {
                outputs,
                effects: Some(delta),
                fault: None,
            })),
            Err(
                error @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => Ok(Some(OpaqueResult {
                outputs: vec![],
                effects: Some(delta),
                fault: Some(error),
            })),
            Err(error) => Err(error),
        }
    }

    fn dc_zva_service<E: MemoryEnvironment>(
        &self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
        policy: DcZvaPolicy,
    ) -> Result<OpaqueResult, EnvironmentError> {
        use architectura_core::{FaultClass, FaultKind, FaultTrigger, MemoryVolatility};

        contract(i, &[32, 64, 64], &[])?;
        let word = i.arguments[0].low_u64() as u32;
        let block = policy.block(if word & 31 == 31 {
            0
        } else {
            i.arguments[1].low_u64()
        });
        let mut delta = StateDelta::default();
        let run = (|| {
            if let Some(trap) = dc_zva_trap(policy.access, word) {
                return Err(trap);
            }
            let region = if let Some(translate) = policy.translate {
                translate(block)?
            } else {
                let flat = self.memory.as_ref().ok_or_else(|| {
                    EnvironmentError::unsupported("DC ZVA", "missing flat memory policy")
                })?;
                let offset_mask = u64::from(block.bytes) - 1;
                if flat.address_mask & offset_mask != offset_mask {
                    return Err(EnvironmentError::failure(
                        "DC ZVA",
                        "address mask truncates the block",
                    ));
                }
                DcZvaRegion::Normal {
                    address: block.virtual_base & flat.address_mask,
                }
            };
            let DcZvaRegion::Normal { address } = region else {
                return Err(EnvironmentError::architectural_fault_with_value(
                    FaultKind::new(
                        "aarch64.dczva.device_alignment",
                        FaultTrigger::Alignment,
                        FaultClass::Fault,
                    ),
                    bv(block.original_address, 64),
                ));
            };
            if address.checked_add(u64::from(block.bytes) - 1).is_none() {
                return Err(EnvironmentError::failure(
                    "DC ZVA",
                    "translated block wraps",
                ));
            }

            let mut r = request(
                AddrSpace::Data,
                8,
                MemoryEndian::Little,
                MemoryOrdering::Unordered,
            );
            r.volatility = MemoryVolatility::Volatile;
            let zero = bv(0, 8);
            for offset in 0..block.bytes {
                if let Some(check_tag) = policy.check_tag {
                    check_tag(env, block, offset)?;
                }
                store(
                    env,
                    &mut delta,
                    address + u64::from(offset),
                    zero.clone(),
                    r.clone(),
                )?;
            }
            Ok(())
        })();
        let fault = match run {
            Ok(()) => None,
            Err(
                error @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => Some(error),
            Err(error) => return Err(error),
        };
        Ok(OpaqueResult {
            outputs: vec![],
            effects: Some(delta),
            fault,
        })
    }
    fn topology(&self, i: OpaqueInvocation<'_>) -> Result<BitVector, EnvironmentError> {
        let name = i.descriptor.identity.name.as_str();
        if name == "aarch64.sve.aes2.key_index" {
            contract(i, &[16, 16, 8], &[16])?;
            let vl = i.arguments[0].low_u64() as u16;
            let segment = i.arguments[1].low_u64() as u16;
            let index = i.arguments[2].low_u64() as u8;
            crate::arm64::sve::VectorLength::new(vl)
                .map_err(|e| EnvironmentError::unsupported("AES2 key geometry", e.to_string()))?;
            if segment >= vl / 128 || index > 3 {
                return Err(EnvironmentError::failure(
                    "AES2 key geometry",
                    "invalid segment or index",
                ));
            }
            let selected = match vl {
                128 => 0,
                256 => u16::from(index & 1),
                _ => segment / 4 * 4 + u16::from(index),
            };
            let selected = if selected < vl / 128 {
                selected
            } else {
                *self
                    .aes_key_indices
                    .get(&(vl, segment, index))
                    .ok_or_else(|| {
                        EnvironmentError::unsupported(
                            "AES2 key geometry",
                            "unresolved non-power-of-two key selection",
                        )
                    })?
            };
            if selected >= vl / 128 {
                return Err(EnvironmentError::failure(
                    "AES2 key geometry",
                    "binding selected unavailable key",
                ));
            }
            return Ok(bv(selected.into(), 16));
        }
        let quad = name == "aarch64.sve.fp.quad.reduction.plan";
        contract(i, &[8, 16, 16], if quad { &[512] } else { &[4096] })?;
        let vl = crate::arm64::sve::VectorLength::new(i.arguments[1].low_u64() as u16)
            .map_err(|e| EnvironmentError::unsupported("FP reduction topology", e.to_string()))?;
        let bits = i.arguments[2].low_u64() as u16;
        if !matches!(bits, 16 | 32 | 64) || i.arguments[0].low_u64() > 4 {
            return Err(EnvironmentError::failure(
                "FP reduction topology",
                "invalid selector or element width",
            ));
        }
        let words = if quad {
            let words = if let Some(words) = self.quad_reduction_plans.get(&vl.bits()) {
                crate::arm64::sve_fp_reduce::ReductionPlan::validate_quad(vl, *words)
            } else {
                crate::arm64::sve_fp_reduce::ReductionPlan::quad_recursive(vl)
            }
            .map_err(|e| {
                EnvironmentError::unsupported("FP quad reduction topology", e.to_string())
            })?;
            words.to_vec()
        } else {
            let plan = if let Some(plan) = self.reduction_plans.get(&(vl.bits(), bits)) {
                plan.clone()
            } else {
                crate::arm64::sve_fp_reduce::ReductionPlan::recursive(vl, bits).map_err(|e| {
                    EnvironmentError::unsupported("FP reduction topology", e.to_string())
                })?
            };
            // Revalidate against the requested geometry, even for a previously
            // validated plan inserted under the wrong map key.
            crate::arm64::sve_fp_reduce::ReductionPlan::try_from_words(vl, bits, *plan.words())
                .map_err(|e| {
                    EnvironmentError::unsupported("FP reduction topology", e.to_string())
                })?;
            plan.words().to_vec()
        };
        let limbs = words
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u64::from(pair[0]) | u64::from(pair[1]) << 32)
            .collect::<Vec<_>>();
        BitVector::from_limbs(if quad { 512 } else { 4096 }, &limbs)
            .map_err(|e| EnvironmentError::failure("FP reduction topology", e.to_string()))
    }
    fn ls64_service<E: MemoryEnvironment>(
        &mut self,
        env: &mut E,
        bindings: &crate::arm64::guest::Bindings,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let policy = self.ls64.as_ref().unwrap();
        let p = self.memory.as_ref().unwrap();
        p.validate()?;
        let mut delta = StateDelta::default();
        let run = (|| -> Result<Vec<BitVector>, EnvironmentError> {
            let word = i
                .arguments
                .first()
                .ok_or_else(|| EnvironmentError::failure("LS64", "missing encoding"))?
                .low_u64() as u32;
            let encoding = crate::arm64::guest::ls64_word(word).ok_or_else(undef)?;
            let ordered = encoding >= 4;
            let kind = encoding % 4;
            if !policy.implemented
                || ordered && !bindings.has_feature("LSC64B")
                || kind == 2 && !policy.status_implemented
                || kind == 3 && !policy.accdata_implemented
            {
                return Err(undef());
            }
            if i.descriptor.identity.name.ends_with(".controls") {
                contract(i, &[32], &[64, 64, 64])?;
                return Ok(vec![
                    bv(0, 64),
                    bv(u64::from(p.endian == MemoryEndian::Big), 64),
                    bv(policy.accdata, 64),
                ]);
            }
            contract(
                i,
                &[32, 64, 512, 64],
                if kind == 0 {
                    &[512]
                } else if kind >= 2 {
                    &[64]
                } else {
                    &[]
                },
            )?;
            let address = i.arguments[1].low_u64();
            if word >> 5 & 31 == 31 && p.enforce_sp_alignment && address & 15 != 0
                || address & 63 != 0
            {
                return Err(fault(
                    "aarch64.ls64.alignment",
                    architectura_core::FaultTrigger::Alignment,
                ));
            }
            let address = address & p.address_mask;
            let ordering = match (ordered, kind == 0) {
                (true, true) => MemoryOrdering::Acquire,
                (true, false) => MemoryOrdering::Release,
                (false, _) => MemoryOrdering::Unordered,
            };
            let mut r = request(AddrSpace::Data, 512, MemoryEndian::Little, ordering);
            r.volatility = architectura_core::MemoryVolatility::Volatile;
            r.atomicity =
                architectura_core::Atomicity::Atomic(architectura_core::AtomicAccess::single(
                    architectura_core::AtomicUnit::Access,
                    architectura_core::AtomicScope::System,
                    architectura_core::AtomicDomain::FullSystem,
                ));
            if kind == 0 {
                return Ok(vec![env.load_memory(&bv(address, 64), &r)?]);
            }
            let (commit, status) = if kind >= 2 {
                policy.response.ok_or_else(|| {
                    EnvironmentError::unsupported("LS64", "missing peripheral response")
                })?(word, address)?
            } else {
                (true, 0)
            };
            if commit {
                store(env, &mut delta, address, i.arguments[2].clone(), r)?;
            }
            Ok(if kind >= 2 {
                vec![bv(status, 64)]
            } else {
                vec![]
            })
        })();
        match run {
            Ok(outputs) => Ok(OpaqueResult {
                outputs,
                effects: Some(delta),
                fault: None,
            }),
            Err(
                e @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => Ok(OpaqueResult {
                outputs: vec![],
                effects: Some(delta),
                fault: Some(e),
            }),
            Err(e) => Err(e),
        }
    }
    fn mte_service<
        E: MemoryEnvironment + RegisterEnvironment + crate::reference::ChoiceEnvironment,
    >(
        &mut self,
        env: &mut E,
        b: &crate::arm64::guest::Bindings,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let policy = self.mte.as_ref().unwrap().clone();
        let name = i.descriptor.identity.name.as_str();
        let a = i
            .arguments
            .iter()
            .map(BitVector::low_u64)
            .collect::<Vec<_>>();
        let mut delta = StateDelta::default();
        let run = (|| -> Result<Vec<BitVector>, EnvironmentError> {
            if matches!(
                name,
                "aarch64.mte.tag.read"
                    | "aarch64.mte.tag.write"
                    | "aarch64.mte.data.write128"
                    | "aarch64.mte.data.write256"
            ) && a.first() == Some(&0)
            {
                let (load, bits) = match name {
                    "aarch64.mte.tag.read" => (true, 4),
                    "aarch64.mte.tag.write" => (false, 4),
                    "aarch64.mte.data.write128" => (false, 128),
                    _ => (false, 256),
                };
                let input_shape = [1, 64, 64, bits];
                contract(
                    i,
                    &input_shape[..if load { 3 } else { 4 }],
                    if load { &[4] } else { &[] },
                )?;
                return Ok(if load { vec![bv(0, 4)] } else { vec![] });
            }
            if !b.has_feature("MTE") {
                return Err(undef());
            }
            if policy.current_el > 3 || policy.tag > 15 {
                return Err(EnvironmentError::unsupported(
                    "MTE",
                    "invalid resolved policy",
                ));
            }
            match name {
                "aarch64.mte.access" => {
                    contract(i, &[], &[])?;
                    Ok(vec![])
                }
                "aarch64.mte.tag.controls" => {
                    contract(i, &[], &[17])?;
                    Ok(vec![bv(
                        u64::from(policy.exclude) | u64::from(policy.enabled) << 16,
                        17,
                    )])
                }
                "aarch64.mte.choose_tag_or_zero" => {
                    contract(i, &[16], &[4])?;
                    if !policy.enabled {
                        return Ok(vec![bv(0, 4)]);
                    }
                    let exclude = a[0] as u16 | policy.exclude;
                    if policy.rrnd {
                        if exclude == u16::MAX {
                            return Ok(vec![bv(0, 4)]);
                        }
                        let entropy = env.choose(
                            architectura_core::ChoiceSpec {
                                id: architectura_core::ChoiceId(0xa6400001),
                                request: architectura_core::ChoiceTemplate::new(
                                    architectura_core::ChoiceKind::Entropy,
                                    architectura_core::ChoiceScope::ProducedValue,
                                    None,
                                    architectura_core::ChoiceDomain::Any,
                                )
                                .resolve(4),
                            },
                            architectura_core::ChoiceContext::default(),
                        )?;
                        if entropy.bits() != 4 {
                            return Err(EnvironmentError::failure("MTE entropy", "invalid width"));
                        }
                        return Ok(vec![bv(
                            nonexcluded(entropy.low_u64() as u8, 0, exclude).into(),
                            4,
                        )]);
                    }
                    let mut seed = env
                        .read_register(crate::arm64::regmap::system(
                            crate::arm64::regmap::RGSR_SEED,
                            16,
                        ))
                        .ok()
                        .map_or(policy.seed, |v| v.low_u64() as u16);
                    let old = env
                        .read_register(crate::arm64::regmap::system(
                            crate::arm64::regmap::RGSR_TAG,
                            4,
                        ))
                        .ok()
                        .map_or(policy.tag, |v| v.low_u64() as u8);
                    let mut offset = 0;
                    for n in 0..4 {
                        let top = ((seed >> 5) ^ (seed >> 3) ^ (seed >> 2) ^ seed) & 1;
                        seed = (seed >> 1) | (top << 15);
                        offset |= (top as u8) << n;
                    }
                    let tag = nonexcluded(old, offset, exclude);
                    write(
                        env,
                        &mut delta,
                        crate::arm64::regmap::RGSR_SEED,
                        16,
                        seed.into(),
                    )?;
                    write(
                        env,
                        &mut delta,
                        crate::arm64::regmap::RGSR_TAG,
                        4,
                        tag.into(),
                    )?;
                    Ok(vec![bv(tag.into(), 4)])
                }
                "aarch64.mte.memory.setup" => {
                    contract(i, &[32, 64, 64], &[64, 64, 64, 64])?;
                    let p = self.memory.as_ref().unwrap();
                    p.validate()?;
                    let word = a[0] as u32;
                    let (kind, _, post) =
                        crate::arm64::guest::mte_memory_word(word).ok_or_else(undef)?;
                    if kind >= 6 && policy.current_el == 0 {
                        return Err(undef());
                    }
                    if word >> 5 & 31 == 31 && p.enforce_sp_alignment && a[1] & 15 != 0 {
                        return Err(fault(
                            "aarch64.sp.alignment",
                            architectura_core::FaultTrigger::Alignment,
                        ));
                    }
                    let updated = a[1].wrapping_add(a[2]);
                    let mut address = if post { a[1] } else { updated };
                    let bytes = if kind == 8 {
                        policy.dczid_bytes
                    } else {
                        policy.gmid_bytes
                    };
                    let count = if kind >= 6 {
                        let max = if kind == 8 { 8192 } else { 256 };
                        if bytes < 16 || u32::from(bytes) > max || !bytes.is_power_of_two() {
                            return Err(EnvironmentError::unsupported(
                                "MTE",
                                "invalid block geometry",
                            ));
                        }
                        address &= !(u64::from(bytes) - 1);
                        u64::from(bytes / 16)
                    } else {
                        if kind == 0 {
                            address &= !15;
                        }
                        if matches!(kind, 3 | 4) {
                            2
                        } else {
                            1
                        }
                    };
                    Ok(vec![
                        bv(address & p.address_mask, 64),
                        bv(u64::from(p.endian == MemoryEndian::Big), 64),
                        bv(count, 64),
                        bv(updated, 64),
                    ])
                }
                "aarch64.mte.address_increment" => {
                    contract(i, &[64, 64, 64], &[64])?;
                    Ok(vec![bv(
                        a[0].wrapping_add(a[1]) & self.memory.as_ref().unwrap().address_mask,
                        64,
                    )])
                }
                "aarch64.mte.tag.read" | "aarch64.mte.tag.write" => {
                    let load = name.ends_with(".read");
                    contract(
                        i,
                        if load { &[1, 64, 64] } else { &[1, 64, 64, 4] },
                        if load { &[4] } else { &[] },
                    )?;
                    if a[0] == 0 {
                        return Ok(if load { vec![bv(0, 4)] } else { vec![] });
                    }
                    let address = a[1] & self.memory.as_ref().unwrap().address_mask;
                    if !load && address & 15 != 0 {
                        return Err(fault(
                            "aarch64.mte.alignment",
                            architectura_core::FaultTrigger::Alignment,
                        ));
                    }
                    if !policy.enabled {
                        return Ok(if load { vec![bv(0, 4)] } else { vec![] });
                    }
                    let mut r = request(
                        ALLOCATION_TAG_SPACE,
                        8,
                        MemoryEndian::Little,
                        MemoryOrdering::Unordered,
                    );
                    r.class = architectura_core::MemoryAccessClass::Tag;
                    if load {
                        let tag = env.load_memory(&bv(address & !15, 64), &r)?.low_u64();
                        if tag > 15 {
                            return Err(EnvironmentError::failure(
                                "MTE tag memory",
                                "allocation tag exceeds four bits",
                            ));
                        }
                        Ok(vec![bv(tag, 4)])
                    } else {
                        store(env, &mut delta, address, bv(a[3], 8), r)?;
                        Ok(vec![])
                    }
                }
                "aarch64.mte.data.write128" | "aarch64.mte.data.write256" => {
                    let bits = if name.ends_with("128") { 128 } else { 256 };
                    contract(i, &[1, 64, 64, bits], &[])?;
                    if a[0] == 0 {
                        return Ok(vec![]);
                    }
                    let p = self.memory.as_ref().unwrap();
                    store(
                        env,
                        &mut delta,
                        a[1] & p.address_mask,
                        i.arguments[3].clone(),
                        request(AddrSpace::Data, bits, p.endian, MemoryOrdering::Unordered),
                    )?;
                    Ok(vec![])
                }
                _ => unreachable!(),
            }
        })();
        match run {
            Ok(outputs) => Ok(OpaqueResult {
                outputs,
                effects: Some(delta),
                fault: None,
            }),
            Err(
                e @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => Ok(OpaqueResult {
                outputs: vec![],
                effects: Some(delta),
                fault: Some(e),
            }),
            Err(e) => Err(e),
        }
    }
    /// Cancel scratch leases when an instruction exits before finish. In this
    /// single-agent model there is no external lock to retain.
    pub fn begin_instruction(&mut self) {
        self.lease = None;
    }
    fn atomic_service<E: MemoryEnvironment>(
        &mut self,
        env: &mut E,
        b: &crate::arm64::guest::Bindings,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let policy = self.atomic.as_ref().unwrap().clone();
        let p = self.memory.as_ref().unwrap();
        p.validate()?;
        if !policy.single_agent {
            return Err(EnvironmentError::unsupported(
                "atomic lease",
                "multi-agent lock adapter required",
            ));
        }
        let name = i.descriptor.identity.name.as_str();
        let mut delta = StateDelta::default();
        let run = (|| -> Result<Vec<BitVector>, EnvironmentError> {
            let word = i
                .arguments
                .first()
                .ok_or_else(|| EnvironmentError::failure("atomic lease", "missing encoding"))?
                .low_u64() as u32;
            let form = crate::arm64::guest::atomic_word(word).ok_or_else(undef)?;
            let bits = match form {
                crate::arm64::guest::AtomicForm::Rcw { bits, .. } => {
                    if !policy.the || bits == 128 && !policy.d128 {
                        return Err(undef());
                    }
                    bits
                }
                crate::arm64::guest::AtomicForm::Floating { bits, bfloat } => {
                    if !policy.lsfe
                        || bfloat && !b.has_feature("BF16")
                        || bits == 16 && !bfloat && !b.has_feature("FP16")
                    {
                        return Err(undef());
                    }
                    bits
                }
            };
            let rcw = matches!(form, crate::arm64::guest::AtomicForm::Rcw { .. });
            if rcw != name.starts_with("aarch64.rcw.") {
                return Err(undef());
            }
            if name.ends_with(".controls") {
                contract(i, &[32, 32], &[32])?;
                b.check_simd_access().map_err(|e| binding(e, b))?;
                return Ok(vec![bv(
                    b.effective_fpcr(i.arguments[1].low_u64() as u32).into(),
                    32,
                )]);
            }
            if name.ends_with(".prepare") {
                let output_shape = [bits; 7];
                contract(i, &[32, 64], &output_shape[..if rcw { 7 } else { 3 }])?;
                if self.lease.is_some() {
                    return Err(EnvironmentError::failure("atomic lease", "nested prepare"));
                }
                let base = i.arguments[1].low_u64();
                if word >> 5 & 31 == 31 && p.enforce_sp_alignment && base & 15 != 0 {
                    return Err(fault(
                        "aarch64.sp.alignment",
                        architectura_core::FaultTrigger::Alignment,
                    ));
                }
                let address = base & p.address_mask;
                if matches!(form,crate::arm64::guest::AtomicForm::Rcw{kind,..}if kind!=0)
                    && bits == 128
                    && word & 31 == word >> 16 & 31
                {
                    return Err(undef());
                }
                let excluded = form.load_barrier_read_excluded(word);
                let ordering = if word & (1 << 23) != 0 && !excluded {
                    MemoryOrdering::Acquire
                } else {
                    MemoryOrdering::Unordered
                };
                let mut r = request(AddrSpace::Data, bits, p.endian, ordering);
                r.aarch64_load_barrier_read_excluded = excluded;
                r.atomicity =
                    architectura_core::Atomicity::Atomic(architectura_core::AtomicAccess::single(
                        architectura_core::AtomicUnit::Access,
                        architectura_core::AtomicScope::System,
                        architectura_core::AtomicDomain::FullSystem,
                    ));
                let old = env.load_memory(&bv(address, 64), &r)?;
                self.next_token = (self.next_token.wrapping_add(1) & 0xffff).max(1);
                self.lease = Some(Lease {
                    word,
                    address,
                    bits,
                    token: self.next_token,
                });
                let token = bv(self.next_token, bits);
                if rcw {
                    let mask = |raw: &[u64; 2]| {
                        BitVector::from_limbs(bits, &raw[..usize::from(bits / 64)]).unwrap()
                    };
                    let controls = 3
                        | u64::from(policy.protection_enabled) << 2
                        | u64::from(policy.write_failed_cas) << 3
                        | u64::from(p.endian == MemoryEndian::Big) << 6;
                    Ok(vec![
                        old,
                        mask(&policy.rcwmask),
                        mask(&policy.rcwsmask),
                        bv(controls, bits),
                        token,
                        bv(0, bits),
                        bv(0, bits),
                    ])
                } else {
                    Ok(vec![old, token, bv(1, bits)])
                }
            } else {
                let input_shape = [32, bits, bits, 1, 1, 4];
                contract(i, &input_shape[..if rcw { 6 } else { 4 }], &[])?;
                let active = i.arguments[if rcw { 4 } else { 3 }].low_u64() != 0;
                if !active {
                    return Ok(vec![]);
                }
                let lease = self.lease.take().ok_or_else(|| {
                    EnvironmentError::failure("atomic lease", "finish without prepare")
                })?;
                if lease.word != word
                    || lease.bits != bits
                    || lease.token != i.arguments[1].low_u64()
                {
                    return Err(EnvironmentError::failure(
                        "atomic lease",
                        "finish token mismatch",
                    ));
                }
                let must_write = !rcw || i.arguments[3].low_u64() != 0;
                if must_write {
                    let mut r = request(
                        AddrSpace::Data,
                        bits,
                        p.endian,
                        if word & (1 << 22) != 0 {
                            MemoryOrdering::Release
                        } else {
                            MemoryOrdering::Unordered
                        },
                    );
                    r.atomicity = architectura_core::Atomicity::Atomic(
                        architectura_core::AtomicAccess::single(
                            architectura_core::AtomicUnit::Access,
                            architectura_core::AtomicScope::System,
                            architectura_core::AtomicDomain::FullSystem,
                        ),
                    );
                    store(env, &mut delta, lease.address, i.arguments[2].clone(), r)?;
                }
                Ok(vec![])
            }
        })();
        match run {
            Ok(outputs) => Ok(OpaqueResult {
                outputs,
                effects: Some(delta),
                fault: None,
            }),
            Err(
                e @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => {
                self.lease = None;
                Ok(OpaqueResult {
                    outputs: vec![],
                    effects: Some(delta),
                    fault: Some(e),
                })
            }
            Err(e) => {
                self.lease = None;
                Err(e)
            }
        }
    }
    fn transition<E: RegisterEnvironment>(
        &mut self,
        env: &mut E,
        i: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        let policy = self.tindex.as_mut().unwrap();
        let mut delta = StateDelta::default();
        let a = i
            .arguments
            .iter()
            .map(BitVector::low_u64)
            .collect::<Vec<_>>();
        let run = (|| -> Result<Vec<BitVector>, EnvironmentError> {
            match i.descriptor.identity.name.as_str() {
                "aarch64.tindex.prepare" | "aarch64.tindex.enter" => {
                    let enter = i.descriptor.identity.name.ends_with(".enter");
                    contract(
                        i,
                        &[32, 64, 64, 64],
                        if enter { &[64] } else { &[64, 64, 64] },
                    )?;
                    if let Ok(index) = env.read_register(crate::arm64::regmap::system(
                        crate::arm64::regmap::TINDEX,
                        7,
                    )) {
                        policy.state.index = index.low_u64() as u8;
                    }
                    let t = policy
                        .state
                        .prepare(a[0] as u32, a[1], |kind, old, new| {
                            policy
                                .table
                                .get(&(kind, old, new))
                                .cloned()
                                .unwrap_or_else(|| {
                                    Err(EnvironmentError::unsupported(
                                        "TIndex",
                                        "unresolved transition table entry",
                                    ))
                                })
                        })
                        .map_err(|e| match e {
                            PrepareError::Table(e) => e,
                            PrepareError::Architecture(
                                crate::arm64::tindex::TransitionFault::Undefined,
                            ) => undef(),
                            PrepareError::Architecture(_) => fault(
                                "aarch64.tindex.illegal",
                                architectura_core::FaultTrigger::Privileged,
                            ),
                        })?;
                    if enter != (t.kind == TransitionKind::Enter) {
                        return Err(undef());
                    }
                    if enter {
                        policy.state.commit(t).map_err(|_| undef())?;
                        write(
                            env,
                            &mut delta,
                            crate::arm64::regmap::SAVED_TINDEX,
                            7,
                            t.previous.into(),
                        )?;
                        write(
                            env,
                            &mut delta,
                            crate::arm64::regmap::TINDEX,
                            7,
                            t.target.into(),
                        )?;
                        write(
                            env,
                            &mut delta,
                            crate::arm64::regmap::TENTER_RETURN,
                            64,
                            a[3],
                        )?;
                        Ok(vec![bv(policy.enter_vector, 64)])
                    } else {
                        policy.prepared = Some(t);
                        Ok(vec![
                            bv(t.previous.into(), 64),
                            bv(t.target.into(), 64),
                            bv(t.speculation_barrier.into(), 64),
                        ])
                    }
                }
                "aarch64.tindex.commit" => {
                    contract(i, &[32, 64, 64], &[])?;
                    let t = policy.prepared.ok_or_else(|| {
                        EnvironmentError::failure("TIndex", "commit without prepare")
                    })?;
                    if a[1] != u64::from(t.previous) || a[2] != u64::from(t.target) {
                        return Err(EnvironmentError::failure(
                            "TIndex",
                            "prepared transition mismatch",
                        ));
                    }
                    policy.state.commit(t).map_err(|_| undef())?;
                    write(
                        env,
                        &mut delta,
                        crate::arm64::regmap::TINDEX,
                        7,
                        t.target.into(),
                    )?;
                    Ok(vec![])
                }
                "aarch64.tindex.synchronize" => {
                    contract(i, &[32, 64], &[])?;
                    let t = policy.prepared.take().ok_or_else(|| {
                        EnvironmentError::failure("TIndex", "synchronize without prepare")
                    })?;
                    if a[1] != u64::from(t.speculation_barrier) {
                        return Err(EnvironmentError::failure("TIndex", "barrier mismatch"));
                    }
                    // This ordered opaque event represents BalancedTIndexChange
                    // and the requested speculation barrier in the guest trace.
                    Ok(vec![])
                }
                _ => unreachable!(),
            }
        })();
        match run {
            Ok(outputs) => Ok(OpaqueResult {
                outputs,
                effects: Some(delta),
                fault: None,
            }),
            Err(
                e @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => Ok(OpaqueResult {
                outputs: vec![],
                effects: Some(delta),
                fault: Some(e),
            }),
            Err(e) => Err(e),
        }
    }
}

#[cfg(all(test, feature = "arm64"))]
mod tests {
    use super::*;
    fn bindings() -> crate::arm64::guest::Bindings {
        crate::arm64::guest::Bindings::configured(
            384,
            128,
            (1u64 << 58) - 1,
            127,
            Some(architectura_core::FaultKind::new(
                "test.access",
                architectura_core::FaultTrigger::Privileged,
                architectura_core::FaultClass::Fault,
            )),
        )
        .unwrap()
    }
    fn descriptor(name: &str, input: &[u16], output: &[u16]) -> architectura_core::OpaqueIntrinsic {
        let mut d =
            architectura_core::OpaqueIntrinsic::legacy_multi(name, input.len(), output, &[], true);
        for (v, &bits) in d.inputs.iter_mut().zip(input) {
            v.width = architectura_core::OpaqueBitWidth::Exact(bits);
        }
        d
    }
    fn invoke<E: GuestEnvironment>(
        s: &mut State,
        e: &mut E,
        name: &str,
        args: &[(u64, u16)],
        output: &[u16],
    ) -> OpaqueResult {
        let d = descriptor(name, &args.iter().map(|a| a.1).collect::<Vec<_>>(), output);
        let a = args
            .iter()
            .map(|&(v, bits)| bv(v, bits))
            .collect::<Vec<_>>();
        s.invoke(
            e,
            &bindings(),
            OpaqueInvocation {
                execution: architectura_core::OpaqueExecutionId(0),
                descriptor: &d,
                arguments: &a,
            },
        )
        .unwrap()
        .unwrap()
    }
    fn memory() -> MemoryPolicy {
        MemoryPolicy {
            endian: MemoryEndian::Little,
            enforce_sp_alignment: true,
            enforce_zt_alignment: true,
            address_mask: 0x00ff_ffff_ffff_ffff,
            mops: Some(crate::arm64::mops::StagePolicy {
                option_a: false,
                forward_nonoverlap: true,
                pre_bytes: 32,
                post_bytes: 0,
                block_bytes: 32,
                zero_size_check: false,
                stage_zero_size_check: false,
            }),
        }
    }
    #[test]
    fn setgo_writes_only_tags_in_published_descending_block_order() {
        let mut state = State {
            memory: Some(memory()),
            ..Default::default()
        };
        let mut env = crate::reference::ConcreteEnvironment::new();
        env.initialize_memory_bytes(AddrSpace::Data, &bv(0x1000, 64), &[0x7f; 32])
            .unwrap();
        let word = 0x1ddf0020;
        let result = invoke(
            &mut state,
            &mut env,
            "aarch64.mops.memory_stage",
            &[
                (word, 32),
                (0x0a00_0000_0000_1000, 64),
                (0, 64),
                (32, 64),
                (0, 1),
                (1, 1),
                (32, 64),
                (0, 64),
            ],
            &[64, 64],
        );
        assert_eq!(
            result
                .outputs
                .iter()
                .map(BitVector::low_u64)
                .collect::<Vec<_>>(),
            [32, 0]
        );
        let writes = result.effects.unwrap().memory;
        assert_eq!(
            writes
                .iter()
                .map(|w| w.address.low_u64())
                .collect::<Vec<_>>(),
            [0x1010, 0x1000]
        );
        assert!(writes
            .iter()
            .all(|w| w.request.address_space == ALLOCATION_TAG_SPACE && w.value.low_u64() == 10));
        for n in 0..32 {
            assert_eq!(
                env.memory_byte(AddrSpace::Data, &bv(0x1000 + n, 64)),
                Some(0x7f)
            );
        }
    }
    #[test]
    fn copy_captures_each_block_before_overlapping_destination_writes() {
        let mut state = State {
            memory: Some(memory()),
            ..Default::default()
        };
        let mut env = crate::reference::ConcreteEnvironment::new();
        env.initialize_memory_bytes(AddrSpace::Data, &bv(0x1000, 64), &[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();
        let result = invoke(
            &mut state,
            &mut env,
            "aarch64.mops.memory_stage",
            &[
                (0x19010440, 32),
                (0x1001, 64),
                (0x1000, 64),
                (4, 64),
                (0, 1),
                (1, 1),
                (4, 64),
                (0, 64),
            ],
            &[64, 64],
        );
        assert_eq!(result.outputs[0].low_u64(), 4);
        for (n, expected) in [1, 1, 2, 3, 4, 6, 7, 8].into_iter().enumerate() {
            assert_eq!(
                env.memory_byte(AddrSpace::Data, &bv(0x1000 + n as u64, 64)),
                Some(expected)
            );
        }
    }
    #[test]
    fn tindex_uses_explicit_tables_and_commits_before_result_register() {
        let policy = TIndexState {
            current_el: 1,
            poe2_implemented: true,
            poe2_enabled: true,
            tev_implemented: true,
            unique_vectors_enabled: true,
            fine_grained_change_trap: false,
            implemented_indices: [true; 128],
            index: 1,
            saved_index: 0,
        };
        let mut state = State::default();
        let mut policy = TIndexPolicy::new(policy, 0x8000);
        policy
            .table
            .insert((TransitionKind::Forward, 1, 2), Ok((true, true)));
        policy
            .table
            .insert((TransitionKind::Forward, 2, 3), Ok((false, false)));
        state.tindex = Some(policy);
        let mut env = crate::reference::ConcreteEnvironment::new();
        let prepared = invoke(
            &mut state,
            &mut env,
            "aarch64.tindex.prepare",
            &[
                (0xd5800000, 32),
                (0xffff_ffff_0000_0002, 64),
                (0x1000, 64),
                (0x1004, 64),
            ],
            &[64, 64, 64],
        );
        assert_eq!(
            prepared
                .outputs
                .iter()
                .map(BitVector::low_u64)
                .collect::<Vec<_>>(),
            [1, 2, 1]
        );
        assert!(prepared.effects.unwrap().registers.is_empty());
        let committed = invoke(
            &mut state,
            &mut env,
            "aarch64.tindex.commit",
            &[(0xd5800000, 32), (1, 64), (2, 64)],
            &[],
        );
        assert_eq!(committed.effects.unwrap().registers.len(), 1);
        assert_eq!(
            env.read_register(crate::arm64::regmap::system(
                crate::arm64::regmap::TINDEX,
                7
            ))
            .unwrap()
            .low_u64(),
            2
        );
        assert!(invoke(
            &mut state,
            &mut env,
            "aarch64.tindex.synchronize",
            &[(0xd5800000, 32), (1, 64)],
            &[]
        )
        .fault
        .is_none());
        let denied = invoke(
            &mut state,
            &mut env,
            "aarch64.tindex.prepare",
            &[(0xd5800000, 32), (3, 64), (0x1000, 64), (0x1004, 64)],
            &[64, 64, 64],
        );
        assert!(denied.fault.is_some());
    }
    #[test]
    fn seeded_mte_random_tag_updates_the_named_state_and_honors_exclusions() {
        let mut state = State {
            mte: Some(MtePolicy {
                enabled: true,
                current_el: 1,
                exclude: 0xfffe,
                rrnd: false,
                seed: 1,
                tag: 0,
                gmid_bytes: 64,
                dczid_bytes: 64,
            }),
            ..Default::default()
        };
        let mut env = crate::reference::ConcreteEnvironment::new();
        let result = invoke(
            &mut state,
            &mut env,
            "aarch64.mte.choose_tag_or_zero",
            &[(0, 16)],
            &[4],
        );
        assert_eq!(result.outputs[0].low_u64(), 0);
        assert_eq!(result.effects.unwrap().registers.len(), 2);
        assert_eq!(
            env.read_register(crate::arm64::regmap::system(
                crate::arm64::regmap::RGSR_SEED,
                16
            ))
            .unwrap()
            .low_u64(),
            0x1000
        );
    }
}
