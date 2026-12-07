//! Typed records of what `archsem_node` renders only as `detail` text:
//! intrinsic descriptors, memory access contracts, choice specifications,
//! fence requests, and fault kinds.
//!
//! Records are computed for a whole fragment on first use and owned by it.
//! Every pointer they hold points into storage this struct owns and never
//! moves: boxed slices and interned C strings.

use architectura::ir::{Fragment, Node, ValueId};
use architectura_core::{
    AddrSpace, AlignmentUnit, AtomicDomain, AtomicScope, Atomicity, ChoiceDomainRef, ChoiceKind,
    ChoiceScope, FalseGuardEffect, FalseLoadValue, FaultClass, FaultTrigger, FenceAccess,
    FenceCompletion, FenceDomain, FenceKind, FenceRequest, FenceScope, GuardPolicy, MayFaultPolicy,
    MemoryAccessClass, MemoryAccessRequest, MemoryAlignment, MemoryEndian, MemoryEventKind,
    MemoryOrdering, MemoryVolatility, OpaqueAddressSpace, OpaqueBitWidth, OpaqueControlBehavior,
    OpaqueFaultBehavior, OpaqueIntrinsic, OpaqueMemoryBehavior, OpaqueReasonCode,
    OpaqueRegisterEffectKind, OpaqueRegisterTarget, OpaqueValueRef, RegisterDesc,
    RegisterWritePolicy, ReservationAction, TransferMask,
};

use crate::abi::{self, ValueIndex, NO_VALUE};
use crate::names::Namer;
use crate::view::{register, Strings};

/// The typed records of one fragment, indexed by node.
pub(crate) struct NodeRecords {
    intrinsics: Vec<Option<Box<abi::IntrinsicInfo>>>,
    memory: Vec<Option<abi::MemoryAccess>>,
    choices: Vec<Option<Box<abi::ChoiceInfo>>>,
    fences: Vec<Option<abi::FenceInfo>>,
    faults: Vec<Option<abi::FaultInfo>>,
    // Backing storage for the pointers above.
    _effects: Vec<Box<[abi::IntrinsicRegisterEffect]>>,
    _events: Vec<Box<[abi::IntrinsicMemoryEvent]>>,
    _fault_lists: Vec<Box<[abi::FaultInfo]>>,
    _limbs: Vec<Box<[u64]>>,
    _limb_lists: Vec<Box<[*const u64]>>,
    _strings: Strings,
}

// SAFETY: the records are immutable once built and point only into storage
// this struct owns.
unsafe impl Send for NodeRecords {}
// SAFETY: as above.
unsafe impl Sync for NodeRecords {}

fn get<T>(records: &[Option<T>], node: usize) -> Option<&T> {
    records.get(node).and_then(Option::as_ref)
}

impl NodeRecords {
    pub(crate) fn intrinsic(&self, node: usize) -> Option<&abi::IntrinsicInfo> {
        get(&self.intrinsics, node).map(|record| &**record)
    }

    pub(crate) fn memory(&self, node: usize) -> Option<&abi::MemoryAccess> {
        get(&self.memory, node)
    }

    pub(crate) fn choice(&self, node: usize) -> Option<&abi::ChoiceInfo> {
        get(&self.choices, node).map(|record| &**record)
    }

    pub(crate) fn fence(&self, node: usize) -> Option<&abi::FenceInfo> {
        get(&self.fences, node)
    }

    pub(crate) fn fault(&self, node: usize) -> Option<&abi::FaultInfo> {
        get(&self.faults, node)
    }

    pub(crate) fn build(namer: Namer, fragment: &Fragment) -> Self {
        let mut records = Self {
            intrinsics: Vec::with_capacity(fragment.nodes.len()),
            memory: Vec::with_capacity(fragment.nodes.len()),
            choices: Vec::with_capacity(fragment.nodes.len()),
            fences: Vec::with_capacity(fragment.nodes.len()),
            faults: Vec::with_capacity(fragment.nodes.len()),
            _effects: Vec::new(),
            _events: Vec::new(),
            _fault_lists: Vec::new(),
            _limbs: Vec::new(),
            _limb_lists: Vec::new(),
            _strings: Strings::default(),
        };
        for node in &fragment.nodes {
            let intrinsic = match node {
                Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
                    Some(Box::new(records.intrinsic_info(namer, descriptor, node)))
                }
                _ => None,
            };
            let memory = match node {
                Node::Load { request, .. } | Node::Store { request, .. } => {
                    Some(memory_access(request, NO_VALUE))
                }
                Node::LoadCond { request, cond, .. } | Node::StoreCond { request, cond, .. } => {
                    Some(memory_access(request, cond.0))
                }
                Node::AtomicRmw { event, .. }
                | Node::AtomicCmpxchg { event, .. }
                | Node::LoadExcl { event, .. }
                | Node::StoreExcl { event, .. } => Some(memory_access(
                    event.request(),
                    event.inputs().predicate.map_or(NO_VALUE, |value| value.0),
                )),
                _ => None,
            };
            let choice = match node {
                Node::Choice { spec, .. } => Some(Box::new(records.choice_info(spec))),
                _ => None,
            };
            let fence = match node {
                Node::Fence { request } => Some(fence_info(request)),
                _ => None,
            };
            let fault = match node {
                Node::Fault { kind } => {
                    Some(records.fault_info(kind.name, kind.trigger, kind.class, NO_VALUE))
                }
                // The error code is on the flat node record (`archsem_node.error_code`).
                Node::TrapIf { kind, cond, .. } => {
                    Some(records.fault_info(kind.name, kind.trigger, kind.class, cond.0))
                }
                _ => None,
            };
            records.intrinsics.push(intrinsic);
            records.memory.push(memory);
            records.choices.push(choice);
            records.fences.push(fence);
            records.faults.push(fault);
        }
        records
    }

    fn fault_info(
        &mut self,
        name: &str,
        trigger: FaultTrigger,
        class: FaultClass,
        condition: ValueIndex,
    ) -> abi::FaultInfo {
        abi::FaultInfo {
            struct_size: std::mem::size_of::<abi::FaultInfo>() as u32,
            trigger: match trigger {
                FaultTrigger::Privileged => abi::FAULT_TRIGGER_PRIVILEGED,
                FaultTrigger::DivByZero => abi::FAULT_TRIGGER_DIVIDE_BY_ZERO,
                FaultTrigger::Alignment => abi::FAULT_TRIGGER_ALIGNMENT,
                FaultTrigger::Undefined => abi::FAULT_TRIGGER_UNDEFINED,
                FaultTrigger::Page => abi::FAULT_TRIGGER_PAGE,
                FaultTrigger::Software => abi::FAULT_TRIGGER_SOFTWARE,
                FaultTrigger::Breakpoint => abi::FAULT_TRIGGER_BREAKPOINT,
                FaultTrigger::Overflow => abi::FAULT_TRIGGER_OVERFLOW,
                #[allow(unreachable_patterns)]
                _ => abi::FAULT_TRIGGER_OTHER,
            },
            fault_class: match class {
                FaultClass::Fault => abi::FAULT_CLASS_FAULT,
                FaultClass::Trap => abi::FAULT_CLASS_TRAP,
                FaultClass::Abort => abi::FAULT_CLASS_ABORT,
                #[allow(unreachable_patterns)]
                _ => abi::FAULT_CLASS_OTHER,
            },
            condition,
            name: self._strings.intern(name),
        }
    }

    fn choice_info(&mut self, spec: &architectura_core::ChoiceSpec) -> abi::ChoiceInfo {
        let request = &spec.request;
        let bits = request.bits;
        let limbs = usize::from(bits).div_ceil(64).max(1);
        let mut store = |values: &[u64]| -> *const u64 {
            let mut padded = values.to_vec();
            padded.resize(limbs, 0);
            let boxed = padded.into_boxed_slice();
            let pointer = boxed.as_ptr();
            self._limbs.push(boxed);
            pointer
        };
        let mut record = abi::ChoiceRequest {
            kind: choice_kind(request.kind),
            domain: abi::CHOICE_DOMAIN_OTHER,
            bits,
            reserved: [0; 3],
            known_zero: std::ptr::null(),
            known_one: std::ptr::null(),
            min: std::ptr::null(),
            max: std::ptr::null(),
            values: std::ptr::null(),
            value_count: 0,
            limb_count: limbs as u32,
            detail: std::ptr::null(),
        };
        match request.domain {
            ChoiceDomainRef::Any => record.domain = abi::CHOICE_DOMAIN_ANY,
            ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            } => {
                record.domain = abi::CHOICE_DOMAIN_MASKED;
                record.known_zero = store(known_zero);
                record.known_one = store(known_one);
            }
            ChoiceDomainRef::UnsignedRange { min, max } => {
                record.domain = abi::CHOICE_DOMAIN_RANGE;
                record.min = store(min);
                record.max = store(max);
            }
            ChoiceDomainRef::Finite(values) => {
                record.domain = abi::CHOICE_DOMAIN_FINITE;
                let pointers: Box<[*const u64]> =
                    values.iter().map(|value| store(value.limbs)).collect();
                record.values = pointers.as_ptr();
                record.value_count = pointers.len() as u32;
                self._limb_lists.push(pointers);
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
        record.detail = self._strings.intern(&format!("{spec:?}"));
        abi::ChoiceInfo {
            struct_size: std::mem::size_of::<abi::ChoiceInfo>() as u32,
            id: spec.id.0,
            scope: match request.scope {
                ChoiceScope::FreshPerObservation => abi::CHOICE_SCOPE_FRESH_PER_OBSERVATION,
                ChoiceScope::ProducedValue => abi::CHOICE_SCOPE_PRODUCED_VALUE,
                ChoiceScope::InstructionExecution => abi::CHOICE_SCOPE_INSTRUCTION_EXECUTION,
                ChoiceScope::ExecutionSession => abi::CHOICE_SCOPE_EXECUTION_SESSION,
                ChoiceScope::MachineProfile => abi::CHOICE_SCOPE_MACHINE_PROFILE,
                ChoiceScope::ExternallySupplied => abi::CHOICE_SCOPE_EXTERNALLY_SUPPLIED,
                #[allow(unreachable_patterns)]
                _ => abi::CHOICE_SCOPE_OTHER,
            },
            has_correlation: u8::from(request.correlation.is_some()),
            persistent: u8::from(request.scope.is_persistent()),
            reserved: [0; 2],
            correlation: request.correlation.map_or(0, |key| key.0),
            request: record,
        }
    }

    fn intrinsic_info(
        &mut self,
        namer: Namer,
        descriptor: &OpaqueIntrinsic,
        node: &Node,
    ) -> abi::IntrinsicInfo {
        let inputs = node.inputs();
        let outputs = node.outputs();
        let resolve = |value: OpaqueValueRef| -> ValueIndex {
            let found = match value {
                OpaqueValueRef::Input(index) => inputs.get(usize::from(index)),
                OpaqueValueRef::Output(index) => outputs.get(usize::from(index)),
            };
            found.map_or(NO_VALUE, |value: &ValueId| value.0)
        };

        let effects: Box<[abi::IntrinsicRegisterEffect]> = descriptor
            .registers
            .iter()
            .map(|effect| {
                let (target, reg) = match effect.target {
                    OpaqueRegisterTarget::Slice(reg) => (
                        abi::OPAQUE_TARGET_SLICE,
                        register(namer, reg, &mut self._strings),
                    ),
                    OpaqueRegisterTarget::Flag(reg) => (
                        abi::OPAQUE_TARGET_FLAG,
                        register(namer, reg, &mut self._strings),
                    ),
                    OpaqueRegisterTarget::Storage(id) => {
                        let mut reg = register(namer, RegisterDesc::new(id, 0), &mut self._strings);
                        reg.bits = 0;
                        (abi::OPAQUE_TARGET_STORAGE, reg)
                    }
                    OpaqueRegisterTarget::AllRegisters => {
                        (abi::OPAQUE_TARGET_ALL_REGISTERS, abi::Register::NONE)
                    }
                    OpaqueRegisterTarget::AllFlags => {
                        (abi::OPAQUE_TARGET_ALL_FLAGS, abi::Register::NONE)
                    }
                    OpaqueRegisterTarget::AllArchitecturalState => {
                        (abi::OPAQUE_TARGET_ALL_STATE, abi::Register::NONE)
                    }
                    #[allow(unreachable_patterns)]
                    _ => (abi::OPAQUE_TARGET_OTHER, abi::Register::NONE),
                };
                let (effect, value, write_policy) = match effect.effect {
                    OpaqueRegisterEffectKind::Read => (abi::OPAQUE_EFFECT_READ, NO_VALUE, 0),
                    OpaqueRegisterEffectKind::Write { value, policy } => (
                        abi::OPAQUE_EFFECT_WRITE,
                        resolve(value),
                        match policy {
                            RegisterWritePolicy::Default => abi::WRITE_POLICY_DEFAULT,
                            RegisterWritePolicy::Merge => abi::WRITE_POLICY_MERGE,
                            RegisterWritePolicy::ZeroUpper => abi::WRITE_POLICY_ZERO_UPPER,
                        },
                    ),
                    OpaqueRegisterEffectKind::Preserved => {
                        (abi::OPAQUE_EFFECT_PRESERVED, NO_VALUE, 0)
                    }
                    OpaqueRegisterEffectKind::Undefined => {
                        (abi::OPAQUE_EFFECT_UNDEFINED, NO_VALUE, 0)
                    }
                    OpaqueRegisterEffectKind::ConservativeClobber => {
                        (abi::OPAQUE_EFFECT_CLOBBER, NO_VALUE, 0)
                    }
                    #[allow(unreachable_patterns)]
                    _ => (abi::OPAQUE_EFFECT_OTHER, NO_VALUE, 0),
                };
                abi::IntrinsicRegisterEffect {
                    target,
                    effect,
                    reg,
                    value,
                    write_policy,
                }
            })
            .collect();

        let (memory, events): (u32, Box<[abi::IntrinsicMemoryEvent]>) = match &descriptor.memory {
            OpaqueMemoryBehavior::None => (abi::OPAQUE_MEMORY_NONE, Box::new([])),
            OpaqueMemoryBehavior::Events(events) => (
                abi::OPAQUE_MEMORY_EVENTS,
                events
                    .iter()
                    .map(|event| {
                        let exact = |width: OpaqueBitWidth| match width {
                            OpaqueBitWidth::Exact(bits) => bits,
                            _ => 0,
                        };
                        let (space, vendor_space) = match event.address_space {
                            OpaqueAddressSpace::Exact(space) => address_space(space),
                            _ => (abi::ADDRESS_SPACE_OTHER, 0),
                        };
                        abi::IntrinsicMemoryEvent {
                            kind: match event.kind {
                                MemoryEventKind::Read => abi::MEMORY_EVENT_READ,
                                MemoryEventKind::Write => abi::MEMORY_EVENT_WRITE,
                                MemoryEventKind::ReadModifyWrite => {
                                    abi::MEMORY_EVENT_READ_MODIFY_WRITE
                                }
                                MemoryEventKind::CompareExchange => {
                                    abi::MEMORY_EVENT_COMPARE_EXCHANGE
                                }
                                MemoryEventKind::LoadExclusive => abi::MEMORY_EVENT_LOAD_EXCLUSIVE,
                                MemoryEventKind::StoreExclusive => {
                                    abi::MEMORY_EVENT_STORE_EXCLUSIVE
                                }
                                MemoryEventKind::CacheOrPrefetchVisible => {
                                    abi::MEMORY_EVENT_CACHE_OR_PREFETCH
                                }
                                MemoryEventKind::Opaque => abi::MEMORY_EVENT_OPAQUE,
                                #[allow(unreachable_patterns)]
                                _ => abi::MEMORY_EVENT_OTHER,
                            },
                            address: event.address.map_or(NO_VALUE, resolve),
                            address_bits: exact(event.address_width),
                            data_bits: exact(event.data_width),
                            vendor_space,
                            space,
                            may_fault: may_fault(event.may_fault),
                            endian: endian(event.endian),
                            reserved: [0; 3],
                            access_class: access_class(event.class).0,
                            ordering: ordering(event.ordering),
                            atomicity: atomicity(event.atomicity).0,
                            volatility: volatility(event.volatility),
                        }
                    })
                    .collect(),
            ),
            OpaqueMemoryBehavior::Unknown => (abi::OPAQUE_MEMORY_UNKNOWN, Box::new([])),
            #[allow(unreachable_patterns)]
            _ => (abi::OPAQUE_MEMORY_OTHER, Box::new([])),
        };

        let (faults, fault_list): (u32, Box<[abi::FaultInfo]>) = match &descriptor.faults {
            OpaqueFaultBehavior::None => (abi::OPAQUE_FAULTS_NONE, Box::new([])),
            OpaqueFaultBehavior::May(faults) => (
                abi::OPAQUE_FAULTS_MAY,
                faults
                    .iter()
                    .map(|fault| {
                        self.fault_info(
                            &fault.kind.name,
                            fault.kind.trigger,
                            fault.kind.class,
                            fault.condition.map_or(NO_VALUE, resolve),
                        )
                    })
                    .collect(),
            ),
            OpaqueFaultBehavior::Unknown => (abi::OPAQUE_FAULTS_UNKNOWN, Box::new([])),
            #[allow(unreachable_patterns)]
            _ => (abi::OPAQUE_FAULTS_OTHER, Box::new([])),
        };

        // Whether the operation may fault: through a declared fault, or a
        // memory event that may.
        let event_may_fault = events.iter().map(|event| event.may_fault).max();
        let may_fault = match (faults, memory) {
            (abi::OPAQUE_FAULTS_UNKNOWN, _) | (_, abi::OPAQUE_MEMORY_UNKNOWN) => {
                abi::MAY_FAULT_UNKNOWN
            }
            (abi::OPAQUE_FAULTS_MAY, _) if !fault_list.is_empty() => abi::MAY_FAULT_MAY,
            _ => match event_may_fault {
                Some(abi::MAY_FAULT_UNKNOWN) => abi::MAY_FAULT_UNKNOWN,
                Some(abi::MAY_FAULT_MAY | abi::MAY_FAULT_MUST) => abi::MAY_FAULT_MAY,
                _ => abi::MAY_FAULT_NEVER,
            },
        };

        let (control, control_target, control_value) = match descriptor.control {
            OpaqueControlBehavior::FallThrough => (abi::OPAQUE_CONTROL_FALLTHROUGH, 0, NO_VALUE),
            OpaqueControlBehavior::NoReturn => (abi::OPAQUE_CONTROL_NO_RETURN, 0, NO_VALUE),
            OpaqueControlBehavior::DirectJump { target, .. } => {
                (abi::OPAQUE_CONTROL_DIRECT_JUMP, target, NO_VALUE)
            }
            OpaqueControlBehavior::IndirectJump { target, .. } => {
                (abi::OPAQUE_CONTROL_INDIRECT_JUMP, 0, resolve(target))
            }
            OpaqueControlBehavior::DirectCall { target, .. } => {
                (abi::OPAQUE_CONTROL_DIRECT_CALL, target, NO_VALUE)
            }
            OpaqueControlBehavior::IndirectCall { target, .. } => {
                (abi::OPAQUE_CONTROL_INDIRECT_CALL, 0, resolve(target))
            }
            OpaqueControlBehavior::Return { target } => (
                abi::OPAQUE_CONTROL_RETURN,
                0,
                target.map_or(NO_VALUE, resolve),
            ),
            OpaqueControlBehavior::Unknown => (abi::OPAQUE_CONTROL_UNKNOWN, 0, NO_VALUE),
            #[allow(unreachable_patterns)]
            _ => (abi::OPAQUE_CONTROL_OTHER, 0, NO_VALUE),
        };

        let record = abi::IntrinsicInfo {
            struct_size: std::mem::size_of::<abi::IntrinsicInfo>() as u32,
            revision: descriptor.identity.revision,
            name: self._strings.intern(&descriptor.identity.name),
            reason: match descriptor.reason {
                OpaqueReasonCode::LegacyAdapter => abi::OPAQUE_REASON_LEGACY_ADAPTER,
                OpaqueReasonCode::MissingSemanticModel => abi::OPAQUE_REASON_MISSING_SEMANTIC_MODEL,
                OpaqueReasonCode::BackendFallback => abi::OPAQUE_REASON_BACKEND_FALLBACK,
                OpaqueReasonCode::ArchitectureIntrinsic => {
                    abi::OPAQUE_REASON_ARCHITECTURE_INTRINSIC
                }
                OpaqueReasonCode::ExternalEnvironment => abi::OPAQUE_REASON_EXTERNAL_ENVIRONMENT,
                OpaqueReasonCode::ImplementationDefined => {
                    abi::OPAQUE_REASON_IMPLEMENTATION_DEFINED
                }
                OpaqueReasonCode::PatternOpaque => abi::OPAQUE_REASON_PATTERN_OPAQUE,
                #[allow(unreachable_patterns)]
                _ => abi::OPAQUE_REASON_OTHER,
            },
            memory,
            faults,
            control,
            is_volatile: u8::from(descriptor.volatile),
            may_fault,
            reserved: [0; 2],
            register_count: effects.len() as u32,
            registers: slice_ptr(&effects),
            memory_event_count: events.len() as u32,
            fault_count: fault_list.len() as u32,
            memory_events: slice_ptr(&events),
            fault_list: slice_ptr(&fault_list),
            control_target,
            control_value,
            reserved2: 0,
        };
        self._effects.push(effects);
        self._events.push(events);
        self._fault_lists.push(fault_list);
        record
    }
}

fn slice_ptr<T>(slice: &[T]) -> *const T {
    if slice.is_empty() {
        std::ptr::null()
    } else {
        slice.as_ptr()
    }
}

fn choice_kind(kind: ChoiceKind) -> u32 {
    match kind {
        ChoiceKind::Unspecified => abi::CHOICE_KIND_UNSPECIFIED,
        ChoiceKind::ConstrainedUnpredictable => abi::CHOICE_KIND_CONSTRAINED_UNPREDICTABLE,
        ChoiceKind::ImplementationDefined => abi::CHOICE_KIND_IMPLEMENTATION_DEFINED,
        ChoiceKind::Environment => abi::CHOICE_KIND_ENVIRONMENT,
        ChoiceKind::Entropy => abi::CHOICE_KIND_ENTROPY,
        ChoiceKind::Uninitialized => abi::CHOICE_KIND_UNINITIALIZED,
        #[allow(unreachable_patterns)]
        _ => abi::CHOICE_KIND_OTHER,
    }
}

fn address_space(space: AddrSpace) -> (u8, u16) {
    match space {
        AddrSpace::Data => (abi::ADDRESS_SPACE_DATA, 0),
        AddrSpace::Code => (abi::ADDRESS_SPACE_CODE, 0),
        AddrSpace::Io => (abi::ADDRESS_SPACE_IO, 0),
        AddrSpace::Vendor(id) => (abi::ADDRESS_SPACE_VENDOR, id),
        #[allow(unreachable_patterns)]
        _ => (abi::ADDRESS_SPACE_OTHER, 0),
    }
}

fn may_fault(policy: MayFaultPolicy) -> u8 {
    match policy {
        MayFaultPolicy::Never => abi::MAY_FAULT_NEVER,
        MayFaultPolicy::MayFault => abi::MAY_FAULT_MAY,
        MayFaultPolicy::MustFault => abi::MAY_FAULT_MUST,
        #[allow(unreachable_patterns)]
        _ => abi::MAY_FAULT_UNKNOWN,
    }
}

fn endian(endian: MemoryEndian) -> u8 {
    match endian {
        MemoryEndian::Little => abi::ENDIAN_LITTLE,
        MemoryEndian::Big => abi::ENDIAN_BIG,
        MemoryEndian::Unknown => abi::ENDIAN_UNKNOWN,
        #[allow(unreachable_patterns)]
        _ => abi::ENDIAN_OTHER,
    }
}

/// `(ACCESS_CLASS_*, vendor class)`.
fn access_class(class: MemoryAccessClass) -> (u32, u16) {
    match class {
        MemoryAccessClass::NormalData => (abi::ACCESS_CLASS_NORMAL_DATA, 0),
        MemoryAccessClass::InstructionFetch => (abi::ACCESS_CLASS_INSTRUCTION_FETCH, 0),
        MemoryAccessClass::Stack => (abi::ACCESS_CLASS_STACK, 0),
        MemoryAccessClass::PageTable => (abi::ACCESS_CLASS_PAGE_TABLE, 0),
        MemoryAccessClass::Device => (abi::ACCESS_CLASS_DEVICE, 0),
        MemoryAccessClass::PortIo => (abi::ACCESS_CLASS_PORT_IO, 0),
        MemoryAccessClass::Tag => (abi::ACCESS_CLASS_TAG, 0),
        MemoryAccessClass::CacheMaintenance => (abi::ACCESS_CLASS_CACHE_MAINTENANCE, 0),
        MemoryAccessClass::Prefetch => (abi::ACCESS_CLASS_PREFETCH, 0),
        MemoryAccessClass::Debug => (abi::ACCESS_CLASS_DEBUG, 0),
        MemoryAccessClass::Opaque => (abi::ACCESS_CLASS_OPAQUE, 0),
        MemoryAccessClass::Vendor(id) => (abi::ACCESS_CLASS_VENDOR, id),
        #[allow(unreachable_patterns)]
        _ => (abi::ACCESS_CLASS_OTHER, 0),
    }
}

fn ordering(ordering: MemoryOrdering) -> u32 {
    match ordering {
        MemoryOrdering::NotApplicable => abi::MEMORY_ORDER_NOT_APPLICABLE,
        MemoryOrdering::Unordered => abi::MEMORY_ORDER_UNORDERED,
        MemoryOrdering::Unknown => abi::MEMORY_ORDER_UNKNOWN,
        MemoryOrdering::Relaxed => abi::MEMORY_ORDER_RELAXED,
        MemoryOrdering::Acquire => abi::MEMORY_ORDER_ACQUIRE,
        MemoryOrdering::Release => abi::MEMORY_ORDER_RELEASE,
        MemoryOrdering::AcquireRelease => abi::MEMORY_ORDER_ACQ_REL,
        MemoryOrdering::SequentiallyConsistent => abi::MEMORY_ORDER_SEQ_CST,
        #[allow(unreachable_patterns)]
        _ => abi::MEMORY_ORDER_OTHER,
    }
}

fn scope(scope: AtomicScope) -> u32 {
    match scope {
        AtomicScope::Thread => abi::MEMORY_SCOPE_THREAD,
        AtomicScope::Core => abi::MEMORY_SCOPE_CORE,
        AtomicScope::Cluster => abi::MEMORY_SCOPE_CLUSTER,
        AtomicScope::Device => abi::MEMORY_SCOPE_DEVICE,
        AtomicScope::System => abi::MEMORY_SCOPE_SYSTEM,
        AtomicScope::Custom(_) => abi::MEMORY_SCOPE_CUSTOM,
        AtomicScope::Unknown => abi::MEMORY_SCOPE_UNKNOWN,
        #[allow(unreachable_patterns)]
        _ => abi::MEMORY_SCOPE_OTHER,
    }
}

fn shareability(domain: AtomicDomain) -> u32 {
    match domain {
        AtomicDomain::AddressSpace => abi::SHAREABILITY_ADDRESS_SPACE,
        AtomicDomain::NonShareable => abi::SHAREABILITY_NON_SHAREABLE,
        AtomicDomain::InnerShareable => abi::SHAREABILITY_INNER,
        AtomicDomain::OuterShareable => abi::SHAREABILITY_OUTER,
        AtomicDomain::Device => abi::SHAREABILITY_DEVICE,
        AtomicDomain::FullSystem => abi::SHAREABILITY_FULL_SYSTEM,
        AtomicDomain::Custom(_) => abi::SHAREABILITY_CUSTOM,
        AtomicDomain::Unknown => abi::SHAREABILITY_UNKNOWN,
        #[allow(unreachable_patterns)]
        _ => abi::SHAREABILITY_OTHER,
    }
}

/// `(ATOMICITY_*, MEMORY_SCOPE_*, SHAREABILITY_*)`.
fn atomicity(atomicity: Atomicity) -> (u32, u32, u32) {
    match atomicity {
        Atomicity::NonAtomic => (
            abi::ATOMICITY_NON_ATOMIC,
            abi::MEMORY_SCOPE_UNKNOWN,
            abi::SHAREABILITY_UNKNOWN,
        ),
        Atomicity::Atomic(access) => (
            abi::ATOMICITY_ATOMIC,
            scope(access.scope),
            shareability(access.domain),
        ),
        Atomicity::Unknown => (
            abi::ATOMICITY_UNKNOWN,
            abi::MEMORY_SCOPE_UNKNOWN,
            abi::SHAREABILITY_UNKNOWN,
        ),
        #[allow(unreachable_patterns)]
        _ => (
            abi::ATOMICITY_OTHER,
            abi::MEMORY_SCOPE_UNKNOWN,
            abi::SHAREABILITY_UNKNOWN,
        ),
    }
}

fn volatility(volatility: MemoryVolatility) -> u32 {
    match volatility {
        MemoryVolatility::NonVolatile => abi::VOLATILITY_NON_VOLATILE,
        MemoryVolatility::Volatile => abi::VOLATILITY_VOLATILE,
        MemoryVolatility::AddressDependent => abi::VOLATILITY_ADDRESS_DEPENDENT,
        MemoryVolatility::Unknown => abi::VOLATILITY_UNKNOWN,
        #[allow(unreachable_patterns)]
        _ => abi::VOLATILITY_OTHER,
    }
}

fn memory_access(request: &MemoryAccessRequest, condition: ValueIndex) -> abi::MemoryAccess {
    let (access_class, vendor_class) = access_class(request.class);
    let unit = |unit: AlignmentUnit| match unit {
        AlignmentUnit::Bit => abi::ALIGNMENT_UNIT_BIT,
        AlignmentUnit::Byte => abi::ALIGNMENT_UNIT_BYTE,
        AlignmentUnit::AddressableUnit => abi::ALIGNMENT_UNIT_ADDRESSABLE_UNIT,
        #[allow(unreachable_patterns)]
        _ => abi::ALIGNMENT_UNIT_OTHER,
    };
    let (alignment, alignment_boundary, alignment_unit) = match request.alignment {
        MemoryAlignment::Unknown => (abi::ALIGNMENT_UNKNOWN, 0, abi::ALIGNMENT_UNIT_BYTE),
        MemoryAlignment::Unaligned => (abi::ALIGNMENT_UNALIGNED, 0, abi::ALIGNMENT_UNIT_BYTE),
        MemoryAlignment::AtLeast {
            boundary,
            unit: alignment_unit,
        } => (abi::ALIGNMENT_AT_LEAST, boundary, unit(alignment_unit)),
        MemoryAlignment::Required {
            boundary,
            unit: alignment_unit,
        } => (abi::ALIGNMENT_REQUIRED, boundary, unit(alignment_unit)),
        #[allow(unreachable_patterns)]
        _ => (abi::ALIGNMENT_OTHER, 0, abi::ALIGNMENT_UNIT_OTHER),
    };
    let (atomicity, atomic_scope, atomic_shareability) = atomicity(request.atomicity);
    let (guard, false_effect, false_load) = match &request.guard {
        GuardPolicy::Unconditional => (
            abi::MEMORY_GUARD_UNCONDITIONAL,
            abi::FALSE_EFFECT_NONE,
            abi::FALSE_LOAD_NOT_APPLICABLE,
        ),
        GuardPolicy::Conditional {
            false_effect,
            false_load,
            ..
        } => (
            abi::MEMORY_GUARD_CONDITIONAL,
            match false_effect {
                FalseGuardEffect::SuppressAccessAndFaults => {
                    abi::FALSE_EFFECT_SUPPRESS_ACCESS_AND_FAULTS
                }
                FalseGuardEffect::SuppressTransferOnly => abi::FALSE_EFFECT_SUPPRESS_TRANSFER_ONLY,
                FalseGuardEffect::Unknown => abi::FALSE_EFFECT_UNKNOWN,
                #[allow(unreachable_patterns)]
                _ => abi::FALSE_EFFECT_OTHER,
            },
            match false_load {
                FalseLoadValue::NotApplicable => abi::FALSE_LOAD_NOT_APPLICABLE,
                FalseLoadValue::Zero => abi::FALSE_LOAD_ZERO,
                FalseLoadValue::AllOnes => abi::FALSE_LOAD_ALL_ONES,
                FalseLoadValue::Preserve => abi::FALSE_LOAD_PRESERVE,
                FalseLoadValue::Constant(_) => abi::FALSE_LOAD_CONSTANT,
                FalseLoadValue::Unknown => abi::FALSE_LOAD_UNKNOWN,
                #[allow(unreachable_patterns)]
                _ => abi::FALSE_LOAD_OTHER,
            },
        ),
        #[allow(unreachable_patterns)]
        _ => (
            abi::MEMORY_GUARD_OTHER,
            abi::FALSE_EFFECT_OTHER,
            abi::FALSE_LOAD_OTHER,
        ),
    };
    abi::MemoryAccess {
        struct_size: std::mem::size_of::<abi::MemoryAccess>() as u32,
        access_class,
        vendor_class,
        structured_store_member_index: request
            .structured_store_member
            .map_or(0, |member| member.index as u8),
        structured_store_member_count: request
            .structured_store_member
            .map_or(0, |member| member.count as u8),
        alignment,
        alignment_boundary,
        alignment_unit,
        ordering: ordering(request.ordering),
        atomicity,
        atomic_scope,
        atomic_shareability,
        volatility: volatility(request.volatility),
        guard,
        false_effect,
        false_load,
        condition,
        transfer_mask: match request.transfer_mask {
            TransferMask::All => abi::TRANSFER_MASK_ALL,
            TransferMask::Constant { .. } => abi::TRANSFER_MASK_CONSTANT,
            TransferMask::Dynamic { .. } => abi::TRANSFER_MASK_DYNAMIC,
            TransferMask::Unknown { .. } => abi::TRANSFER_MASK_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::TRANSFER_MASK_OTHER,
        },
        reservation: match request.reservation {
            ReservationAction::None => abi::RESERVATION_NONE,
            ReservationAction::Establish(_) => abi::RESERVATION_ESTABLISH,
            ReservationAction::TestAndClear(_) => abi::RESERVATION_TEST_AND_CLEAR,
            ReservationAction::Clear(_) => abi::RESERVATION_CLEAR,
            ReservationAction::Test(_) => abi::RESERVATION_TEST,
            ReservationAction::Unknown { .. } => abi::RESERVATION_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::RESERVATION_OTHER,
        },
        aarch64_load_barrier_read_excluded: u32::from(request.aarch64_load_barrier_read_excluded),
        aarch64_non_temporal_pair_read: u32::from(request.aarch64_non_temporal_pair_read),
        aarch64_asimd_access: request.aarch64_asimd_access.map_or(0, |access| {
            abi::AARCH64_ASIMD_ACCESS_PRESENT
                | (u32::from(access.tagchecked) * abi::AARCH64_ASIMD_ACCESS_TAGCHECKED)
                | (u32::from(access.pan_applies) * abi::AARCH64_ASIMD_ACCESS_PAN_APPLIES)
                | access.structured_offset_bytes.map_or(0, |offset| {
                    abi::AARCH64_ASIMD_ACCESS_STRUCTURED_OFFSET_PRESENT | (u32::from(offset) << 8)
                })
        }),
    }
}

fn fence_info(request: &FenceRequest) -> abi::FenceInfo {
    use architectura_core::{Aarch64DsbMaintenance as Maintenance, Aarch64DsbXs as Xs};
    let (aarch64_dsb_maintenance, aarch64_dsb_xs) = match request.completion {
        FenceCompletion::Aarch64DataSynchronization { maintenance, xs } => (
            match maintenance {
                Maintenance::None => abi::AARCH64_DSB_MAINTENANCE_NONE,
                Maintenance::NonShareable => abi::AARCH64_DSB_MAINTENANCE_NON_SHAREABLE,
                Maintenance::InnerShareable => abi::AARCH64_DSB_MAINTENANCE_INNER_SHAREABLE,
                Maintenance::OuterShareable => abi::AARCH64_DSB_MAINTENANCE_OUTER_SHAREABLE,
                _ => abi::AARCH64_DSB_MAINTENANCE_OTHER,
            },
            match xs {
                Xs::ByHcrxEl2 => abi::AARCH64_DSB_XS_BY_HCRX_EL2,
                Xs::XsZero => abi::AARCH64_DSB_XS_ZERO,
                _ => abi::AARCH64_DSB_XS_OTHER,
            },
        ),
        _ => (
            abi::AARCH64_DSB_MAINTENANCE_NOT_APPLICABLE,
            abi::AARCH64_DSB_XS_NOT_APPLICABLE,
        ),
    };
    abi::FenceInfo {
        struct_size: std::mem::size_of::<abi::FenceInfo>() as u32,
        kind: match request.kind {
            FenceKind::Memory => abi::FENCE_KIND_MEMORY,
            FenceKind::InstructionSynchronization => abi::FENCE_KIND_INSTRUCTION_SYNCHRONIZATION,
            FenceKind::Speculation => abi::FENCE_KIND_SPECULATION,
            FenceKind::Combined => abi::FENCE_KIND_COMBINED,
            FenceKind::Custom(_) => abi::FENCE_KIND_CUSTOM,
            FenceKind::Unknown => abi::FENCE_KIND_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::FENCE_KIND_OTHER,
        },
        ordering: ordering(request.ordering),
        scope: match request.scope {
            FenceScope::Thread => abi::MEMORY_SCOPE_THREAD,
            FenceScope::Core => abi::MEMORY_SCOPE_CORE,
            FenceScope::Cluster => abi::MEMORY_SCOPE_CLUSTER,
            FenceScope::Device => abi::MEMORY_SCOPE_DEVICE,
            FenceScope::System => abi::MEMORY_SCOPE_SYSTEM,
            FenceScope::Custom(_) => abi::MEMORY_SCOPE_CUSTOM,
            FenceScope::Unknown => abi::MEMORY_SCOPE_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::MEMORY_SCOPE_OTHER,
        },
        shareability: match request.domain {
            FenceDomain::AddressSpace => abi::SHAREABILITY_ADDRESS_SPACE,
            FenceDomain::NonShareable => abi::SHAREABILITY_NON_SHAREABLE,
            FenceDomain::InnerShareable => abi::SHAREABILITY_INNER,
            FenceDomain::OuterShareable => abi::SHAREABILITY_OUTER,
            FenceDomain::Device => abi::SHAREABILITY_DEVICE,
            FenceDomain::FullSystem => abi::SHAREABILITY_FULL_SYSTEM,
            FenceDomain::Custom(_) => abi::SHAREABILITY_CUSTOM,
            FenceDomain::Unknown => abi::SHAREABILITY_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::SHAREABILITY_OTHER,
        },
        access: match request.access {
            FenceAccess::Reads => abi::FENCE_ACCESS_READS,
            FenceAccess::Writes => abi::FENCE_ACCESS_WRITES,
            FenceAccess::ReadsAndWrites => abi::FENCE_ACCESS_READS_AND_WRITES,
            FenceAccess::InstructionFetch => abi::FENCE_ACCESS_INSTRUCTION_FETCH,
            FenceAccess::All => abi::FENCE_ACCESS_ALL,
            FenceAccess::Custom(_) => abi::FENCE_ACCESS_CUSTOM,
            FenceAccess::Unknown => abi::FENCE_ACCESS_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::FENCE_ACCESS_OTHER,
        },
        completion: match request.completion {
            FenceCompletion::OrderingOnly => abi::FENCE_COMPLETION_ORDERING_ONLY,
            FenceCompletion::CompleteAccesses => abi::FENCE_COMPLETION_COMPLETE_ACCESSES,
            FenceCompletion::SynchronizeInstructionStream => {
                abi::FENCE_COMPLETION_SYNCHRONIZE_INSTRUCTION_STREAM
            }
            FenceCompletion::Aarch64DataSynchronization { .. } => {
                abi::FENCE_COMPLETION_AARCH64_DATA_SYNCHRONIZATION
            }
            FenceCompletion::Custom(_) => abi::FENCE_COMPLETION_CUSTOM,
            FenceCompletion::Unknown => abi::FENCE_COMPLETION_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::FENCE_COMPLETION_OTHER,
        },
        reserved: 0,
        aarch64_dsb_maintenance,
        aarch64_dsb_xs,
    }
}
