//! Analyses over lifted fragments and functions: the instruction-local
//! dependency graph, backward slicing, semantic fingerprints, and register and
//! memory SSA.
//!
//! Event identities are converted to node indices so C callers never see
//! archsem's internal ids: node `i` is `archsem_fragment_nodes()[i]`, and index
//! `node_count` stands for the fragment's terminal control event.

use std::collections::HashMap;
use std::ffi::{c_char, CStr, CString};
use std::ptr;

use architectura::ir::{
    BlockId, ConservativeMemoryError, ConservativeMemorySsa, DependencyKind, DependencySource,
    EdgeOrigin, EventId, EventSite, ExceptionalMemorySsaState, ExplicitInstanceField,
    ExternalOriginIdentity, FingerprintLimits, Fragment, FunctionFragmentSite, FunctionInstanceKey,
    LiftInstanceKey, MemoryClassId, MemoryClassSelection, MemoryClassState, MemoryPartitionPolicy,
    MemoryPartitioning, MemoryRequestEvent, MemoryRequestKind, MemoryTokenSite, OriginOptional,
    RegisterSsa, SliceEdgeKinds, SliceRoot, SsaDefSite, SsaEdgeKind, SsaIncoming, ValueId,
};

use crate::abi::{self, NO_VALUE};
use crate::lift::Failure;
use crate::view::{register, Strings};
use crate::{
    array, bytes, guarded, invalid, sized, write_count, Error, FragmentView, FunctionView,
};

/// Maps event ids to node indices (the terminal event to `nodes.len()`).
fn event_index(fragment: &Fragment) -> HashMap<EventId, u32> {
    let mut index: HashMap<EventId, u32> = fragment
        .nodes_with_ids()
        .enumerate()
        .map(|(position, (id, _))| (id, position as u32))
        .collect();
    index.insert(EventId::TERMINAL, fragment.nodes.len() as u32);
    index
}

/// A fragment's dependency records and the storage their names live in.
pub struct Dependencies {
    records: Box<[abi::Dependency]>,
    _strings: Strings,
}

fn dependency_kind(kind: DependencyKind) -> (u32, ValueIndexOrReg) {
    match kind {
        DependencyKind::Value(value) => (abi::DEP_VALUE, ValueIndexOrReg::Value(value)),
        DependencyKind::Address(value) => (abi::DEP_ADDRESS, ValueIndexOrReg::Value(value)),
        DependencyKind::ControlPredicate(value) => {
            (abi::DEP_CONTROL_PREDICATE, ValueIndexOrReg::Value(value))
        }
        DependencyKind::IndirectTarget(value) => {
            (abi::DEP_INDIRECT_TARGET, ValueIndexOrReg::Value(value))
        }
        DependencyKind::RegisterSlice(reg) => (abi::DEP_REGISTER_SLICE, ValueIndexOrReg::Reg(reg)),
        DependencyKind::Flag(reg) => (abi::DEP_FLAG, ValueIndexOrReg::Reg(reg)),
        DependencyKind::MemoryVersion => (abi::DEP_MEMORY_VERSION, ValueIndexOrReg::None),
        DependencyKind::EffectOrder => (abi::DEP_EFFECT_ORDER, ValueIndexOrReg::None),
        DependencyKind::FaultOrder => (abi::DEP_FAULT_ORDER, ValueIndexOrReg::None),
        DependencyKind::RegisterIndex(value) => {
            (abi::DEP_REGISTER_INDEX, ValueIndexOrReg::Value(value))
        }
        #[allow(unreachable_patterns)]
        _ => (abi::DEP_OTHER, ValueIndexOrReg::None),
    }
}

enum ValueIndexOrReg {
    Value(ValueId),
    Reg(architectura_core::RegisterDesc),
    None,
}

pub(crate) fn dependencies(view: &FragmentView) -> Result<&Dependencies, String> {
    view.dependencies
        .get_or_init(|| {
            let fragment = view.fragment();
            let edges = fragment
                .dependency_edges()
                .map_err(|error| format!("dependency graph: {error:?}"))?;
            let index = event_index(fragment);
            let mut strings = Strings::default();
            let records = edges
                .iter()
                .map(|edge| {
                    let (kind, payload) = dependency_kind(edge.kind);
                    let mut record = abi::Dependency {
                        source: match edge.source {
                            DependencySource::InstructionEntry => abi::DEP_ENTRY,
                            DependencySource::Event(event) => {
                                index.get(&event).copied().unwrap_or(abi::DEP_ENTRY)
                            }
                            #[allow(unreachable_patterns)]
                            _ => abi::DEP_ENTRY,
                        },
                        target: index.get(&edge.target).copied().unwrap_or(u32::MAX),
                        kind,
                        value: NO_VALUE,
                        declared: u8::from(matches!(edge.origin, EdgeOrigin::Declared)),
                        reserved: [0; 7],
                        reg: abi::Register::NONE,
                    };
                    match payload {
                        ValueIndexOrReg::Value(value) => record.value = value.0,
                        ValueIndexOrReg::Reg(reg) => {
                            record.reg = register(view.namer, reg, &mut strings);
                        }
                        ValueIndexOrReg::None => {}
                    }
                    record
                })
                .collect();
            Ok(Dependencies {
                records,
                _strings: strings,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// The fragment's instruction-local dependency graph: why each event is
/// ordered after another (a value it consumes, the address it uses, a
/// register it reads that an earlier event wrote, memory, fault ordering...).
/// Computed on first use and cached.
///
/// # Safety
///
/// `fragment` must be live, `out` and `count` writable, and `error` null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_dependencies(
    fragment: *const FragmentView,
    out: *mut *const abi::Dependency,
    count: *mut usize,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: guaranteed by the caller.
        let view = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        let dependencies =
            dependencies(view).map_err(|message| Failure::new(abi::STATUS_LIFT_FAILED, message))?;
        let records = &dependencies.records;
        // SAFETY: checked non-null; writable per the contract.
        unsafe {
            *out = if records.is_empty() {
                ptr::null()
            } else {
                records.as_ptr()
            }
        };
        write_count(count, records.len());
        Ok(())
    })
}

/// Everything the given roots depend on through the selected edge kinds.
/// `node_mask` (node_count + 1 bytes, the last for the terminal) and
/// `value_mask` (value_count bytes) receive 1 for each member, else 0; either
/// may be null.
///
/// # Safety
///
/// `fragment` must be live; the root arrays readable for their counts; the
/// masks null or writable for their lengths; `error` null or writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn archsem_fragment_backward_slice(
    fragment: *const FragmentView,
    root_nodes: *const u32,
    root_node_count: usize,
    root_values: *const u32,
    root_value_count: usize,
    edge_kinds: u32,
    node_mask: *mut u8,
    value_mask: *mut u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let view = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        let fragment = view.fragment();
        // SAFETY: guaranteed by the caller.
        let nodes = unsafe { crate::array(root_nodes, root_node_count, "root node array") }?;
        // SAFETY: guaranteed by the caller.
        let values = unsafe { crate::array(root_values, root_value_count, "root value array") }?;
        if edge_kinds & !abi::SLICE_ALL != 0 {
            return Err(invalid("unknown slice edge kinds"));
        }
        let node_count = fragment.nodes.len();
        let mut roots = Vec::with_capacity(nodes.len() + values.len());
        for &node in nodes {
            let id = if node as usize == node_count {
                EventId::TERMINAL
            } else {
                fragment
                    .node_id(node as usize)
                    .ok_or_else(|| invalid(&format!("no node {node}")))?
            };
            roots.push(SliceRoot::Event(id));
        }
        roots.extend(values.iter().map(|&value| SliceRoot::Value(ValueId(value))));
        let slice = fragment
            .backward_slice(roots, SliceEdgeKinds::from_bits(edge_kinds as u16))
            .map_err(|error| invalid(&format!("backward slice: {error:?}")))?;
        let index = event_index(fragment);
        if !node_mask.is_null() {
            // SAFETY: the caller provides node_count + 1 writable bytes.
            let mask = unsafe { std::slice::from_raw_parts_mut(node_mask, node_count + 1) };
            mask.fill(0);
            for event in slice.events() {
                if let Some(&position) = index.get(event) {
                    mask[position as usize] = 1;
                }
            }
        }
        if !value_mask.is_null() {
            let value_count = fragment.value_bits.len();
            // SAFETY: the caller provides value_count writable bytes.
            let mask = unsafe { std::slice::from_raw_parts_mut(value_mask, value_count) };
            mask.fill(0);
            for value in slice.values() {
                if let Some(slot) = mask.get_mut(value.0 as usize) {
                    *slot = 1;
                }
            }
        }
        Ok(())
    })
}

fn fingerprint_failure(error: impl std::fmt::Debug) -> Failure {
    Failure::new(abi::STATUS_LIFT_FAILED, format!("fingerprint: {error:?}"))
}

/// The SHA-256 semantic-definition fingerprint of a fragment: equal for two
/// lifts with the same semantics, independent of address and bytes.
///
/// # Safety
///
/// `fragment` must be live, `out` writable for 32 bytes, `error` null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_fingerprint(
    fragment: *const FragmentView,
    out: *mut u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let view = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        if out.is_null() {
            return Err(invalid("null output buffer"));
        }
        let fingerprint = view
            .fragment()
            .semantic_definition_fingerprint(architectura::ir::FingerprintLimits::STANDARD)
            .map_err(fingerprint_failure)?;
        // SAFETY: the caller provides 32 writable bytes.
        unsafe { ptr::copy_nonoverlapping(fingerprint.as_bytes().as_ptr(), out, 32) };
        Ok(())
    })
}

/// The SHA-256 semantic-definition fingerprint of a whole function.
///
/// # Safety
///
/// As `archsem_fragment_fingerprint`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_fingerprint(
    function: *const FunctionView,
    out: *mut u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let view = unsafe { function.as_ref() }.ok_or_else(|| invalid("null function"))?;
        if out.is_null() {
            return Err(invalid("null output buffer"));
        }
        let fingerprint = view
            .source
            .0
            .semantic_definition_fingerprint(architectura::ir::FingerprintLimits::STANDARD)
            .map_err(fingerprint_failure)?;
        // SAFETY: the caller provides 32 writable bytes.
        unsafe { ptr::copy_nonoverlapping(fingerprint.as_bytes().as_ptr(), out, 32) };
        Ok(())
    })
}

/// The caller's half of a lift-instance key.
struct InstanceKeyParts {
    specification: architectura::ir::SpecificationRevision,
    code_epoch: ExplicitInstanceField<ExternalOriginIdentity>,
}

/// # Safety
///
/// `key` must be null or a valid record.
unsafe fn instance_key_parts(key: *const abi::InstanceKey) -> Result<InstanceKeyParts, Failure> {
    // SAFETY: guaranteed by the caller.
    let key = unsafe { sized(key, "instance key") }?.ok_or_else(|| invalid("null instance key"))?;
    if key.specification.is_null() {
        return Err(invalid("instance key needs a specification"));
    }
    // SAFETY: guaranteed by the caller.
    let name = unsafe { CStr::from_ptr(key.specification) }
        .to_str()
        .map_err(|_| invalid("specification is not UTF-8"))?;
    let specification = architectura::ir::SpecificationRevision::try_new(
        name,
        key.specification_revision,
        FingerprintLimits::STANDARD,
    )
    .map_err(key_failure)?;
    let code_epoch = if key.code_epoch.is_null() {
        ExplicitInstanceField::Absent
    } else {
        // SAFETY: guaranteed by the caller.
        let epoch = unsafe { bytes(key.code_epoch, key.code_epoch_len) }?;
        ExplicitInstanceField::Present(ExternalOriginIdentity::Opaque(epoch.to_vec()))
    };
    Ok(InstanceKeyParts {
        specification,
        code_epoch,
    })
}

fn key_failure(error: impl std::fmt::Debug) -> Failure {
    Failure::new(
        abi::STATUS_INVALID_ARGUMENT,
        format!("instance key: {error:?}"),
    )
}

/// The full key of one lifted instruction: the caller's parts plus the
/// instruction origin the lift recorded.
fn instance_key(fragment: &Fragment, parts: &InstanceKeyParts) -> Result<LiftInstanceKey, Failure> {
    let unrecorded = |what: &str| {
        Failure::new(
            abi::STATUS_UNSUPPORTED,
            format!("the lift recorded no instruction {what}"),
        )
    };
    let origin = fragment
        .event_origin(EventId::TERMINAL)
        .and_then(|terminal| fragment.origin_graph().instruction_origin(terminal).ok())
        .flatten()
        .ok_or_else(|| unrecorded("origin"))?;
    let OriginOptional::Known(architecture) = &origin.architecture else {
        return Err(unrecorded("architecture"));
    };
    let OriginOptional::Known(decode_context) = &origin.decode_context else {
        return Err(unrecorded("decode context"));
    };
    let OriginOptional::Known(address) = origin.address else {
        return Err(unrecorded("address"));
    };
    let OriginOptional::Known(exact_bytes) = &origin.exact_bytes else {
        return Err(unrecorded("bytes"));
    };
    let semantics = match &origin.semantic_program {
        OriginOptional::Known(program) => ExplicitInstanceField::Present(program.clone()),
        _ => ExplicitInstanceField::Absent,
    };
    LiftInstanceKey::try_new(
        parts.specification.clone(),
        architecture.clone(),
        decode_context.clone(),
        exact_bytes.clone(),
        address,
        ExplicitInstanceField::Absent,
        parts.code_epoch.clone(),
        semantics,
        FingerprintLimits::STANDARD,
    )
    .map_err(key_failure)
}

/// The SHA-256 lift-instance fingerprint of a fragment: it identifies this
/// exact lift (address, bytes, decode context, the key's specification and
/// code epoch) together with its semantics, so it changes with placement.
///
/// # Safety
///
/// `fragment` must be live, `key` a valid record, `out` writable for 32 bytes,
/// `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_instance_fingerprint(
    fragment: *const FragmentView,
    key: *const abi::InstanceKey,
    out: *mut u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let view = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        if out.is_null() {
            return Err(invalid("null output buffer"));
        }
        // SAFETY: guaranteed by the caller.
        let parts = unsafe { instance_key_parts(key) }?;
        let fragment = view.fragment();
        let fingerprint = fragment
            .lift_instance_fingerprint(
                &instance_key(fragment, &parts)?,
                FingerprintLimits::STANDARD,
            )
            .map_err(fingerprint_failure)?;
        // SAFETY: the caller provides 32 writable bytes.
        unsafe { ptr::copy_nonoverlapping(fingerprint.as_bytes().as_ptr(), out, 32) };
        Ok(())
    })
}

/// The SHA-256 lift-instance fingerprint of a whole function, keying every
/// fragment as `archsem_fragment_instance_fingerprint` does.
///
/// # Safety
///
/// As `archsem_fragment_instance_fingerprint`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_instance_fingerprint(
    function: *const FunctionView,
    key: *const abi::InstanceKey,
    out: *mut u8,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        // SAFETY: guaranteed by the caller.
        let view = unsafe { function.as_ref() }.ok_or_else(|| invalid("null function"))?;
        if out.is_null() {
            return Err(invalid("null output buffer"));
        }
        // SAFETY: guaranteed by the caller.
        let parts = unsafe { instance_key_parts(key) }?;
        let function = &view.source.0;
        let mut entries = Vec::new();
        for (&block, body) in function.blocks() {
            for (index, fragment) in body.fragments.iter().enumerate() {
                let site = FunctionFragmentSite {
                    block,
                    fragment: index,
                };
                entries.push((site, instance_key(fragment, &parts)?));
            }
        }
        let key = FunctionInstanceKey::try_from_entries(entries, FingerprintLimits::STANDARD)
            .map_err(key_failure)?;
        let fingerprint = function
            .lift_instance_fingerprint(&key, FingerprintLimits::STANDARD)
            .map_err(fingerprint_failure)?;
        // SAFETY: the caller provides 32 writable bytes.
        unsafe { ptr::copy_nonoverlapping(fingerprint.as_bytes().as_ptr(), out, 32) };
        Ok(())
    })
}

// ─── register SSA ────────────────────────────────────────────────────────

/// Opaque handle: register SSA over a function.
pub struct RegisterSsaView {
    values: Box<[abi::SsaValue]>,
    phis: Box<[abi::SsaPhi]>,
    uses: Box<[abi::SsaUse]>,
    _inputs: Vec<Box<[abi::SsaPhiInput]>>,
    _strings: Strings,
}

/// Build register SSA for `function`: every register value definition (entry
/// value, write, opaque clobber, phi), the phis at joins, and for each register
/// read and write the SSA value it reads or defines.
///
/// # Safety
///
/// `function` must be live, `out` writable, `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_register_ssa(
    function: *const FunctionView,
    out: *mut *mut RegisterSsaView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let view = unsafe { function.as_ref() }.ok_or_else(|| invalid("null function"))?;
        let (lifted, manifest) = &view.source;
        let ssa = RegisterSsa::build(lifted, manifest).map_err(|error| {
            Failure::new(abi::STATUS_UNSUPPORTED, format!("register SSA: {error:?}"))
        })?;
        let built = build_ssa(view, lifted, &ssa);
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(built)) };
        Ok(())
    })
}

/// The node index of an event site (`nodes.len()` for the terminal event).
fn node_index(function: &architectura::ir::Function, site: EventSite) -> u32 {
    function
        .block(site.block)
        .and_then(|block| block.fragments.get(site.fragment))
        .and_then(|fragment| {
            if site.event == EventId::TERMINAL {
                Some(fragment.nodes.len())
            } else {
                fragment.node_index(site.event)
            }
        })
        .map_or(u32::MAX, |index| index as u32)
}

/// A phi input record for an incoming edge.
fn phi_input(incoming: &SsaIncoming, value: u32) -> abi::SsaPhiInput {
    let (from, kind) = match incoming {
        SsaIncoming::Root(_) => (u32::MAX, abi::SSA_EDGE_ENTRY),
        SsaIncoming::Edge(edge) => (
            edge.from.0,
            match edge.kind {
                SsaEdgeKind::Normal => abi::SSA_EDGE_NORMAL,
                SsaEdgeKind::CallReturn => abi::SSA_EDGE_CALL_RETURN,
                SsaEdgeKind::Unwind => abi::SSA_EDGE_UNWIND,
                #[allow(unreachable_patterns)]
                _ => abi::SSA_EDGE_OTHER,
            },
        ),
        #[allow(unreachable_patterns)]
        _ => (u32::MAX, abi::SSA_EDGE_OTHER),
    };
    abi::SsaPhiInput {
        from_block: from,
        kind,
        value,
        reserved: 0,
    }
}

fn build_ssa(
    view: &FunctionView,
    function: &architectura::ir::Function,
    ssa: &RegisterSsa,
) -> RegisterSsaView {
    let mut strings = Strings::default();
    let node_of = |block: BlockId, fragment: usize, event: EventId| {
        node_index(
            function,
            EventSite {
                block,
                fragment,
                event,
            },
        )
    };
    let values = ssa
        .values
        .iter()
        .map(|info| {
            let reg = architectura_core::RegisterDesc::new(info.reg.id, info.reg.bits);
            let (kind, block, fragment, node) = match info.site {
                SsaDefSite::Root(block) => (abi::SSA_DEF_ENTRY, block.0, u32::MAX, u32::MAX),
                SsaDefSite::ResetEdge(edge) => (abi::SSA_DEF_RESET, edge.to.0, u32::MAX, u32::MAX),
                SsaDefSite::Write(site) => (
                    abi::SSA_DEF_WRITE,
                    site.block.0,
                    site.fragment as u32,
                    node_of(site.block, site.fragment, site.event),
                ),
                SsaDefSite::Clobber { site, .. } => (
                    abi::SSA_DEF_CLOBBER,
                    site.block.0,
                    site.fragment as u32,
                    node_of(site.block, site.fragment, site.event),
                ),
                SsaDefSite::PreciseLoadFault(site) => (
                    abi::SSA_DEF_PRECISE_LOAD_FAULT,
                    site.block.0,
                    site.fragment as u32,
                    node_of(site.block, site.fragment, site.event),
                ),
                SsaDefSite::Phi(block) => (abi::SSA_DEF_PHI, block.0, u32::MAX, u32::MAX),
                #[allow(unreachable_patterns)]
                _ => (abi::SSA_DEF_OTHER, u32::MAX, u32::MAX, u32::MAX),
            };
            abi::SsaValue {
                reg: register(view.namer, reg, &mut strings),
                def: kind,
                block,
                fragment,
                node,
            }
        })
        .collect::<Box<[_]>>();

    let mut inputs_storage = Vec::new();
    let phis = ssa
        .phis
        .iter()
        .flat_map(|(block, phis)| phis.iter().map(move |phi| (*block, phi)))
        .map(|(block, phi)| {
            let inputs = phi
                .inputs
                .iter()
                .map(|(incoming, value)| phi_input(incoming, value.0))
                .collect::<Box<[_]>>();
            let record = abi::SsaPhi {
                block: block.0,
                output: phi.output.0,
                input_count: inputs.len() as u32,
                reserved: 0,
                inputs: if inputs.is_empty() {
                    ptr::null()
                } else {
                    inputs.as_ptr()
                },
            };
            inputs_storage.push(inputs);
            record
        })
        .collect::<Box<[_]>>();

    let mut uses: Vec<abi::SsaUse> = ssa
        .reads
        .iter()
        .map(|(site, value)| abi::SsaUse {
            kind: abi::SSA_USE_READ,
            block: site.block.0,
            fragment: site.fragment as u32,
            node: site.node as u32,
            value: value.0,
            prior: NO_VALUE,
        })
        .collect();
    uses.extend(ssa.writes.iter().map(|(site, write)| abi::SsaUse {
        kind: abi::SSA_USE_WRITE,
        block: site.block.0,
        fragment: site.fragment as u32,
        node: node_of(site.block, site.fragment, site.event),
        value: write.output.0,
        prior: write.prior.map_or(NO_VALUE, |prior| prior.0),
    }));
    uses.sort_by_key(|use_| (use_.block, use_.fragment, use_.node, use_.kind));

    RegisterSsaView {
        values,
        phis,
        uses: uses.into_boxed_slice(),
        _inputs: inputs_storage,
        _strings: strings,
    }
}

/// # Safety
///
/// `ssa` must be null or a handle that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_register_ssa_free(ssa: *mut RegisterSsaView) {
    if !ssa.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(ssa) });
    }
}

macro_rules! ssa_array {
    ($name:ident, $field:ident, $record:ty, $doc:literal) => {
        #[doc = $doc]
        ///
        /// # Safety
        ///
        /// `ssa` must be null or live; `count` null or writable.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            ssa: *const RegisterSsaView,
            count: *mut usize,
        ) -> *const $record {
            // SAFETY: guaranteed by the caller.
            let records = unsafe { ssa.as_ref() }.map_or(&[][..], |ssa| &ssa.$field[..]);
            write_count(count, records.len());
            if records.is_empty() {
                ptr::null()
            } else {
                records.as_ptr()
            }
        }
    };
}

ssa_array!(
    archsem_register_ssa_values,
    values,
    abi::SsaValue,
    "Every SSA value, indexed by SSA value id."
);
ssa_array!(
    archsem_register_ssa_phis,
    phis,
    abi::SsaPhi,
    "Every phi, grouped by block."
);
ssa_array!(
    archsem_register_ssa_uses,
    uses,
    abi::SsaUse,
    "Every register read and write, in (block, fragment, node) order."
);

// ─── memory SSA ──────────────────────────────────────────────────────────

/// Opaque handle: conservative memory SSA over a function.
pub struct MemorySsaView {
    label: Option<CString>,
    classes: Box<[u32]>,
    values: Box<[abi::MemoryValue]>,
    states: Box<[abi::MemoryState]>,
    phis: Box<[abi::MemoryPhi]>,
    mutations: Box<[abi::MemoryMutation]>,
    _inputs: Vec<Box<[abi::SsaPhiInput]>>,
}

/// A caller partition, answered by the C classifier.
struct CallerPartition<'a> {
    function: &'a architectura::ir::Function,
    label: String,
    classes: Vec<MemoryClassId>,
    classify: Option<abi::MemoryClassifyFn>,
    context: *mut core::ffi::c_void,
}

impl MemoryPartitionPolicy for CallerPartition<'_> {
    fn assumption_label(&self) -> &str {
        &self.label
    }

    fn classes(&self) -> &[MemoryClassId] {
        &self.classes
    }

    fn classify_request(&self, event: MemoryRequestEvent<'_>) -> MemoryClassSelection {
        let Some(classify) = self.classify else {
            return MemoryClassSelection::Unclassified;
        };
        let kind = match event.kind {
            MemoryRequestKind::FaultReportingLoad => abi::MEMORY_REQUEST_FAULT_REPORTING_LOAD,
            MemoryRequestKind::Load => abi::MEMORY_REQUEST_LOAD,
            MemoryRequestKind::ConditionalLoad => abi::MEMORY_REQUEST_CONDITIONAL_LOAD,
            MemoryRequestKind::Store => abi::MEMORY_REQUEST_STORE,
            MemoryRequestKind::ConditionalStore => abi::MEMORY_REQUEST_CONDITIONAL_STORE,
            MemoryRequestKind::AtomicRmw => abi::MEMORY_REQUEST_ATOMIC_RMW,
            MemoryRequestKind::AtomicCompareExchange => abi::MEMORY_REQUEST_ATOMIC_COMPARE_EXCHANGE,
            MemoryRequestKind::LoadExclusive => abi::MEMORY_REQUEST_LOAD_EXCLUSIVE,
            MemoryRequestKind::StoreExclusive => abi::MEMORY_REQUEST_STORE_EXCLUSIVE,
            #[allow(unreachable_patterns)]
            _ => abi::MEMORY_REQUEST_OTHER,
        };
        let record = abi::MemoryRequestEvent {
            kind,
            block: event.site.block.0,
            fragment: event.site.fragment as u32,
            node: node_index(self.function, event.site),
        };
        let mut classes = vec![0u32; self.classes.len()];
        // SAFETY: the caller's classifier; `classes` has `len` writable slots.
        let written =
            unsafe { classify(self.context, &record, classes.as_mut_ptr(), classes.len()) };
        classes.truncate(written.min(classes.len()));
        // An empty list is unclassified; an undeclared class is reported by
        // the analysis.
        MemoryClassSelection::classes(classes.into_iter().map(MemoryClassId))
    }
}

/// Build conservative memory SSA for `function`. With `partition` null every
/// access shares one whole-space version chain (class 0); otherwise accesses
/// are split over the caller's classes as its classifier says, which the
/// analysis trusts without checking.
///
/// # Safety
///
/// `function` must be live, `partition` null or a valid record whose
/// classifier (if any) does not unwind, `out` writable, `error` null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_function_memory_ssa(
    function: *const FunctionView,
    partition: *const abi::MemoryPartition,
    out: *mut *mut MemorySsaView,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: checked non-null; writable per the contract.
        unsafe { *out = ptr::null_mut() };
        // SAFETY: guaranteed by the caller.
        let view = unsafe { function.as_ref() }.ok_or_else(|| invalid("null function"))?;
        // SAFETY: guaranteed by the caller.
        let partition = unsafe { sized(partition, "memory partition") }?;
        let lifted = &view.source.0;
        let ssa = match partition {
            None => ConservativeMemorySsa::build(lifted),
            Some(partition) => {
                if partition.label.is_null() {
                    return Err(invalid("memory partition needs a label"));
                }
                // SAFETY: guaranteed by the caller.
                let label = unsafe { CStr::from_ptr(partition.label) }
                    .to_str()
                    .map_err(|_| invalid("memory partition label is not UTF-8"))?
                    .to_string();
                // SAFETY: guaranteed by the caller.
                let classes =
                    unsafe { array(partition.classes, partition.class_count, "memory classes") }?;
                let policy = CallerPartition {
                    function: lifted,
                    label,
                    classes: classes.iter().copied().map(MemoryClassId).collect(),
                    classify: partition.classify,
                    context: partition.context,
                };
                ConservativeMemorySsa::build_with_partition(lifted, &policy)
            }
        }
        .map_err(|error| {
            // Everything but an invalid function is the partition's fault.
            let status = match error {
                ConservativeMemoryError::Function(_) => abi::STATUS_LIFT_FAILED,
                _ => abi::STATUS_INVALID_ARGUMENT,
            };
            Failure::new(status, format!("memory SSA: {error:?}"))
        })?;
        let built = build_memory_ssa(lifted, &ssa);
        // SAFETY: as above.
        unsafe { *out = Box::into_raw(Box::new(built)) };
        Ok(())
    })
}

fn build_memory_ssa(
    function: &architectura::ir::Function,
    ssa: &ConservativeMemorySsa,
) -> MemorySsaView {
    let at = |site: EventSite| {
        (
            site.block.0,
            site.fragment as u32,
            node_index(function, site),
        )
    };
    let values = ssa
        .values
        .iter()
        .map(|site| {
            let (def, class, (block, fragment, node)) = match *site {
                MemoryTokenSite::Entry { class } => {
                    (abi::MEMORY_DEF_ENTRY, class, (u32::MAX, u32::MAX, u32::MAX))
                }
                MemoryTokenSite::Event { site, class } => (abi::MEMORY_DEF_EVENT, class, at(site)),
                MemoryTokenSite::Call { block, class } => {
                    (abi::MEMORY_DEF_CALL, class, (block.0, u32::MAX, u32::MAX))
                }
                MemoryTokenSite::Phi { block, class } => {
                    (abi::MEMORY_DEF_PHI, class, (block.0, u32::MAX, u32::MAX))
                }
                MemoryTokenSite::PermittedSubset { site, class } => {
                    (abi::MEMORY_DEF_PERMITTED_SUBSET, class, at(site))
                }
                MemoryTokenSite::UnknownIfNonFaulting { site, class } => {
                    (abi::MEMORY_DEF_UNKNOWN_IF_NONFAULTING, class, at(site))
                }
                #[allow(unreachable_patterns)]
                _ => (
                    abi::MEMORY_DEF_OTHER,
                    MemoryClassId(u32::MAX),
                    (u32::MAX, u32::MAX, u32::MAX),
                ),
            };
            abi::MemoryValue {
                def,
                class_id: class.0,
                block,
                fragment,
                node,
            }
        })
        .collect::<Box<[_]>>();

    let mut states = Vec::new();
    let mut push =
        |point: u32, (block, fragment, node): (u32, u32, u32), state: &MemoryClassState| {
            states.extend(state.iter().map(|(class, token)| abi::MemoryState {
                point,
                block,
                fragment,
                node,
                class_id: class.0,
                value: token.0,
            }));
        };
    let block_point = |block: BlockId| (block.0, u32::MAX, u32::MAX);
    for (site, state) in &ssa.reads {
        push(abi::MEMORY_AT_READ, at(*site), state);
    }
    for (site, state) in &ssa.writes {
        push(abi::MEMORY_AT_WRITE, at(*site), state);
    }
    for (block, call) in &ssa.calls {
        push(abi::MEMORY_AT_CALL_INPUT, block_point(*block), &call.inputs);
        push(
            abi::MEMORY_AT_CALL_OUTPUT,
            block_point(*block),
            &call.outputs,
        );
    }
    for (block, state) in &ssa.entry_state {
        push(abi::MEMORY_AT_BLOCK_ENTRY, block_point(*block), state);
    }
    for (block, state) in &ssa.exit_state {
        push(abi::MEMORY_AT_BLOCK_EXIT, block_point(*block), state);
    }
    let mut mutations = Vec::new();
    for (site, state) in &ssa.exceptional_state {
        match state {
            ExceptionalMemorySsaState::Exact(state) => {
                push(abi::MEMORY_AT_EXCEPTIONAL_EXACT, at(*site), state)
            }
            ExceptionalMemorySsaState::PermittedSubset {
                known_visible,
                optionally_visible,
                successor,
            }
            | ExceptionalMemorySsaState::UnknownIfNonFaulting {
                checkpoint: known_visible,
                candidates: optionally_visible,
                successor,
            } => {
                push(abi::MEMORY_AT_EXCEPTIONAL_KNOWN, at(*site), known_visible);
                push(abi::MEMORY_AT_EXCEPTIONAL_SUCCESSOR, at(*site), successor);
                let (block, fragment, node) = at(*site);
                for (order, mutation) in optionally_visible.iter().enumerate() {
                    let (mutation_block, mutation_fragment, mutation_node) = at(mutation.site);
                    mutations.extend(mutation.classes.iter().map(|class| abi::MemoryMutation {
                        block,
                        fragment,
                        node,
                        order: order as u32,
                        mutation_block,
                        mutation_fragment,
                        mutation_node,
                        class_id: class.0,
                    }));
                }
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }
    // Program order within each block: entry, the accesses, then the call
    // and exit.
    states.sort_by_key(|state| {
        let stage = match state.point {
            abi::MEMORY_AT_BLOCK_ENTRY => 0,
            abi::MEMORY_AT_CALL_INPUT | abi::MEMORY_AT_CALL_OUTPUT | abi::MEMORY_AT_BLOCK_EXIT => 2,
            _ => 1,
        };
        (
            state.block,
            stage,
            state.fragment,
            state.node,
            state.point,
            state.class_id,
        )
    });

    let mut inputs_storage = Vec::new();
    let phis = ssa
        .phis
        .iter()
        .flat_map(|(block, phis)| phis.iter().map(move |phi| (*block, phi)))
        .map(|(block, phi)| {
            let inputs = phi
                .inputs
                .iter()
                .map(|(incoming, token)| phi_input(incoming, token.0))
                .collect::<Box<[_]>>();
            let record = abi::MemoryPhi {
                block: block.0,
                class_id: phi.class.0,
                output: phi.output.0,
                input_count: inputs.len() as u32,
                inputs: if inputs.is_empty() {
                    ptr::null()
                } else {
                    inputs.as_ptr()
                },
            };
            inputs_storage.push(inputs);
            record
        })
        .collect::<Box<[_]>>();

    let label = match &ssa.partitioning {
        MemoryPartitioning::CallerAssumption { label } => {
            Some(CString::new(label.replace('\0', "\u{fffd}")).expect("NULs were replaced"))
        }
        _ => None,
    };
    MemorySsaView {
        label,
        classes: ssa.classes.iter().map(|class| class.0).collect(),
        values,
        states: states.into_boxed_slice(),
        phis,
        mutations: mutations.into_boxed_slice(),
        _inputs: inputs_storage,
    }
}

/// # Safety
///
/// `ssa` must be null or a handle that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_memory_ssa_free(ssa: *mut MemorySsaView) {
    if !ssa.is_null() {
        // SAFETY: guaranteed by the caller.
        drop(unsafe { Box::from_raw(ssa) });
    }
}

/// The partition's assumption label, or null for the whole-space default.
///
/// # Safety
///
/// `ssa` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_memory_ssa_label(ssa: *const MemorySsaView) -> *const c_char {
    // SAFETY: guaranteed by the caller.
    unsafe { ssa.as_ref() }
        .and_then(|ssa| ssa.label.as_ref())
        .map_or(ptr::null(), |label| label.as_ptr())
}

macro_rules! memory_ssa_array {
    ($name:ident, $field:ident, $record:ty, $doc:literal) => {
        #[doc = $doc]
        ///
        /// # Safety
        ///
        /// `ssa` must be null or live; `count` null or writable.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            ssa: *const MemorySsaView,
            count: *mut usize,
        ) -> *const $record {
            // SAFETY: guaranteed by the caller.
            let records = unsafe { ssa.as_ref() }.map_or(&[][..], |ssa| &ssa.$field[..]);
            write_count(count, records.len());
            if records.is_empty() {
                ptr::null()
            } else {
                records.as_ptr()
            }
        }
    };
}

memory_ssa_array!(
    archsem_memory_ssa_classes,
    classes,
    u32,
    "The memory classes, ascending (`{0}` for the whole-space default)."
);
memory_ssa_array!(
    archsem_memory_ssa_values,
    values,
    abi::MemoryValue,
    "Every memory version, indexed by version id."
);
memory_ssa_array!(
    archsem_memory_ssa_states,
    states,
    abi::MemoryState,
    "The versions current at every access, call, block boundary, and exceptional edge, by \
     block and in program order within it: entry, the accesses, then the call and exit."
);
memory_ssa_array!(
    archsem_memory_ssa_phis,
    phis,
    abi::MemoryPhi,
    "Every phi, grouped by block and ordered by class within it."
);
memory_ssa_array!(
    archsem_memory_ssa_mutations,
    mutations,
    abi::MemoryMutation,
    "The stores exceptional edges may optionally expose."
);
