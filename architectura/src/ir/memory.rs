use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{ArchManifest, BinOp, RegisterFile};

use crate::ir::function::Admission;
use crate::ir::{
    register_view, BlockId, Completion, EventSite, Function, FunctionError, Node, OptimizeConfig,
    ParentReg, ValueId,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StackSlot {
    /// Signed presentation of the canonical modular displacement from SP.
    /// The address width is retained by the access contract while slots are
    /// built, so equivalent wrapped displacements receive the same key.
    pub offset: i64,
    pub bits: u16,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct MemorySsaValue(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemoryDefSite {
    Entry,
    Store(EventSite),
    Phi(BlockId),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemoryValueInfo {
    pub slot: StackSlot,
    pub site: MemoryDefSite,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StackMemoryPhi {
    pub slot: StackSlot,
    pub output: MemorySsaValue,
    pub inputs: BTreeMap<BlockId, MemorySsaValue>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StackMemorySsa {
    pub values: Vec<MemoryValueInfo>,
    pub phis: BTreeMap<BlockId, Vec<StackMemoryPhi>>,
    pub loads: BTreeMap<EventSite, MemorySsaValue>,
    pub stores: BTreeMap<EventSite, MemorySsaValue>,
    pub entry_state: BTreeMap<BlockId, BTreeMap<StackSlot, MemorySsaValue>>,
    pub exit_state: BTreeMap<BlockId, BTreeMap<StackSlot, MemorySsaValue>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Access {
    Load(StackSlot),
    Store(StackSlot),
}

impl Access {
    fn slot(self) -> StackSlot {
        match self {
            Access::Load(slot) | Access::Store(slot) => slot,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StackMemoryError {
    Function(FunctionError),
    UnstableStackPointer(EventSite),
    UnsupportedMemory(EventSite),
    CallOrIndirect(BlockId),
    UnwindEdge(BlockId),
    InvalidWidth(EventSite),
    OverlappingSlots(StackSlot, StackSlot),
}

impl fmt::Display for StackMemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for StackMemoryError {}

impl From<FunctionError> for StackMemoryError {
    fn from(value: FunctionError) -> Self {
        Self::Function(value)
    }
}

impl StackMemorySsa {
    pub fn build(function: &Function, arch: &ArchManifest) -> Result<Self, StackMemoryError> {
        if function.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction.into());
        }
        function.validate()?;
        Self::build_prevalidated(function, arch)
    }

    /// [`Self::build`] for a function the caller validated, or that a
    /// transaction validates before publishing anything derived from it.
    fn build_prevalidated(
        function: &Function,
        arch: &ArchManifest,
    ) -> Result<Self, StackMemoryError> {
        if function.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction.into());
        }
        let accesses = analyze_accesses(function, arch)?;
        let slots: BTreeSet<_> = accesses.values().map(|access| access.slot()).collect();
        let mut values = Vec::new();
        let mut fresh = |slot: StackSlot, site: MemoryDefSite| {
            let value = MemorySsaValue(values.len() as u32);
            values.push(MemoryValueInfo { slot, site });
            value
        };
        let seeds: BTreeMap<_, _> = slots
            .iter()
            .copied()
            .map(|slot| (slot, fresh(slot, MemoryDefSite::Entry)))
            .collect();
        let store_defs: BTreeMap<_, _> = accesses
            .iter()
            .filter_map(|(&site, access)| match access {
                Access::Store(slot) => Some((site, fresh(*slot, MemoryDefSite::Store(site)))),
                Access::Load(_) => None,
            })
            .collect();

        let predecessors = function.predecessors(false);
        let mut phi_values = BTreeMap::new();
        let mut entry_state: BTreeMap<_, _> = function
            .blocks
            .keys()
            .map(|&block| (block, seeds.clone()))
            .collect();
        let mut exit_state = entry_state.clone();
        loop {
            let mut changed = false;
            for (&block_id, block) in &function.blocks {
                let preds = predecessors.get(&block_id).cloned().unwrap_or_default();
                let mut incoming = BTreeMap::new();
                for &slot in &slots {
                    let value = if block_id == function.entry || preds.is_empty() {
                        seeds[&slot]
                    } else {
                        let inputs: BTreeSet<_> = preds
                            .iter()
                            .filter_map(|pred| {
                                exit_state
                                    .get(pred)
                                    .and_then(|state| state.get(&slot))
                                    .copied()
                            })
                            .collect();
                        if inputs.len() == 1 {
                            *inputs.iter().next().unwrap()
                        } else {
                            *phi_values
                                .entry((block_id, slot))
                                .or_insert_with(|| fresh(slot, MemoryDefSite::Phi(block_id)))
                        }
                    };
                    incoming.insert(slot, value);
                }
                let mut outgoing = incoming.clone();
                scan_block_accesses(block_id, block, &accesses, |site, access| {
                    if let Access::Store(slot) = access {
                        outgoing.insert(slot, store_defs[&site]);
                    }
                });
                if entry_state.get(&block_id) != Some(&incoming) {
                    entry_state.insert(block_id, incoming);
                    changed = true;
                }
                if exit_state.get(&block_id) != Some(&outgoing) {
                    exit_state.insert(block_id, outgoing);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut phis: BTreeMap<BlockId, Vec<StackMemoryPhi>> = BTreeMap::new();
        for ((block, slot), output) in phi_values {
            let inputs = predecessors
                .get(&block)
                .into_iter()
                .flatten()
                .filter_map(|pred| {
                    exit_state
                        .get(pred)
                        .and_then(|state| state.get(&slot))
                        .map(|&value| (*pred, value))
                })
                .collect();
            phis.entry(block).or_default().push(StackMemoryPhi {
                slot,
                output,
                inputs,
            });
        }
        for block_phis in phis.values_mut() {
            block_phis.sort_by_key(|phi| phi.slot);
        }

        let mut loads = BTreeMap::new();
        let mut stores = BTreeMap::new();
        for (&block_id, block) in &function.blocks {
            let mut state = entry_state[&block_id].clone();
            scan_block_accesses(block_id, block, &accesses, |site, access| match access {
                Access::Load(slot) => {
                    loads.insert(site, state[&slot]);
                }
                Access::Store(slot) => {
                    let output = store_defs[&site];
                    stores.insert(site, output);
                    state.insert(slot, output);
                }
            });
        }
        Ok(Self {
            values,
            phis,
            loads,
            stores,
            entry_state,
            exit_state,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum MemoryConstant {
    #[default]
    Unknown,
    Constant(u64),
    Overdefined,
}

#[derive(Clone, Debug)]
pub struct StackMemoryConfig {
    /// Treat a load from an exact stack slot stored on every reaching path as
    /// non-faulting, allowing it to become its SSA value.
    pub forward_stored_loads: bool,
    /// Remove private stores whose value is never subsequently read. This also
    /// removes their possible page-fault behavior and is therefore explicit.
    pub remove_dead_stores: bool,
}

impl StackMemoryConfig {
    pub fn strict() -> Self {
        Self {
            forward_stored_loads: false,
            remove_dead_stores: false,
        }
    }

    pub fn analysis() -> Self {
        Self {
            forward_stored_loads: true,
            remove_dead_stores: false,
        }
    }

    /// Permit load forwarding and dead-store removal only under the explicit
    /// assumption that the modeled private stack accesses cannot fault.
    pub fn assume_private_stack_accesses_non_faulting() -> Self {
        Self {
            forward_stored_loads: true,
            remove_dead_stores: true,
        }
    }
}

impl Default for StackMemoryConfig {
    fn default() -> Self {
        Self::strict()
    }
}

#[derive(Clone, Default, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct StackMemoryStats {
    pub loads_forwarded: usize,
    pub stores_eliminated: usize,
    pub pure_nodes_eliminated: usize,
    pub iterations: usize,
    pub mappings: crate::ir::FunctionTransformMappings,
}

impl Function {
    pub fn optimize_stack_memory(
        &mut self,
        arch: &ArchManifest,
        config: &StackMemoryConfig,
    ) -> Result<StackMemoryStats, StackMemoryError> {
        self.transactional_transform(|candidate| {
            candidate.optimize_stack_memory_in_place(arch, config)
        })
    }

    fn optimize_stack_memory_in_place(
        &mut self,
        arch: &ArchManifest,
        config: &StackMemoryConfig,
    ) -> Result<StackMemoryStats, StackMemoryError> {
        self.ensure_destructive_transform_allowed()
            .map_err(StackMemoryError::Function)?;
        self.validate()?;
        let mapping_snapshot = crate::ir::origin::FunctionMappingSnapshot::capture(self);
        let mut stats = StackMemoryStats::default();
        let mut event_remaps = BTreeMap::new();
        if config.forward_stored_loads {
            loop {
                stats.iterations += 1;
                let local = self
                    .optimize_fragments_preserving_outer_values_in_place(
                        OptimizeConfig::default(),
                        Admission::Prevalidated,
                    )
                    .map_err(StackMemoryError::Function)?;
                stats.pure_nodes_eliminated += local
                    .iter()
                    .map(|(_, _, stats)| stats.dead_nodes_eliminated)
                    .sum::<usize>();
                let ssa = StackMemorySsa::build_prevalidated(self, arch)?;
                let lattice = evaluate_memory_constants(self, &ssa);
                let mut replacements = Vec::new();
                for (&site, &version) in &ssa.loads {
                    if let MemoryConstant::Constant(value) = lattice[version.0 as usize] {
                        let fragment = &self.blocks[&site.block].fragments[site.fragment];
                        let node_index = fragment
                            .node_index(site.event)
                            .expect("memory SSA site was validated");
                        let Node::Load {
                            dst, ref request, ..
                        } = fragment.nodes[node_index]
                        else {
                            continue;
                        };
                        replacements.push((site, dst, value & mask(request.data_width_bits)));
                    }
                }
                if replacements.is_empty() {
                    break;
                }
                stats.loads_forwarded += replacements.len();
                for (site, dst, value) in replacements {
                    let fragment =
                        &mut self.blocks.get_mut(&site.block).unwrap().fragments[site.fragment];
                    let node_index = fragment
                        .node_index(site.event)
                        .expect("memory SSA site was validated");
                    fragment.nodes[node_index] = Node::Const { dst, value };
                    fragment.transform_event_origin(site.event, "forward-stack-load");
                    // The value survives, but the old memory event does not:
                    // consumers must not mistake the reclassified Const for a
                    // surviving load merely because its stable ID was reused.
                    event_remaps.insert(site, None);
                }
            }
        }

        if config.remove_dead_stores {
            stats.stores_eliminated += eliminate_stack_stores(self, arch)?;
            let local = self
                .optimize_fragments_preserving_outer_values_in_place(
                    OptimizeConfig::default(),
                    Admission::Prevalidated,
                )
                .map_err(StackMemoryError::Function)?;
            stats.pure_nodes_eliminated += local
                .iter()
                .map(|(_, _, stats)| stats.dead_nodes_eliminated)
                .sum::<usize>();
        }
        self.refresh_ordered_bundles()
            .map_err(StackMemoryError::Function)?;
        // The enclosing transaction validates the result before publishing it.
        stats.mappings = mapping_snapshot.finish(self, &event_remaps, &BTreeMap::new());
        Ok(stats)
    }
}

fn evaluate_memory_constants(function: &Function, ssa: &StackMemorySsa) -> Vec<MemoryConstant> {
    let mut values = vec![MemoryConstant::Unknown; ssa.values.len()];
    for (index, info) in ssa.values.iter().enumerate() {
        if matches!(info.site, MemoryDefSite::Entry) {
            values[index] = MemoryConstant::Overdefined;
        }
    }
    loop {
        let mut changed = false;
        for (&site, &output) in &ssa.stores {
            let fragment = &function.blocks[&site.block].fragments[site.fragment];
            let node_index = fragment
                .node_index(site.event)
                .expect("memory SSA site was validated");
            let Node::Store { value, .. } = fragment.nodes[node_index] else {
                continue;
            };
            let candidate = find_const(fragment, value)
                .filter(|_| !value_has_pc_derived_constant(fragment, value))
                .map(MemoryConstant::Constant)
                .unwrap_or(MemoryConstant::Overdefined);
            changed |= update(&mut values[output.0 as usize], candidate);
        }
        for phis in ssa.phis.values() {
            for phi in phis {
                let candidate = phi
                    .inputs
                    .values()
                    .map(|value| values[value.0 as usize])
                    .fold(MemoryConstant::Unknown, meet);
                changed |= update(&mut values[phi.output.0 as usize], candidate);
            }
        }
        if !changed {
            break;
        }
    }
    values
}

fn eliminate_stack_stores(
    function: &mut Function,
    arch: &ArchManifest,
) -> Result<usize, StackMemoryError> {
    let accesses = analyze_accesses(function, arch)?;
    let mut live_in: BTreeMap<BlockId, BTreeSet<StackSlot>> = function
        .blocks
        .keys()
        .map(|&block| (block, BTreeSet::new()))
        .collect();
    loop {
        let mut changed = false;
        for (&block_id, block) in function.blocks.iter().rev() {
            let mut live = BTreeSet::new();
            for successor in block.successors() {
                live.extend(live_in.get(&successor).into_iter().flatten().copied());
            }
            transfer_memory(block_id, block, &accesses, &mut live);
            if live_in.get(&block_id) != Some(&live) {
                live_in.insert(block_id, live);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut eliminated = 0;
    for block in function.blocks.values_mut() {
        let mut live = BTreeSet::new();
        for successor in block.successors() {
            live.extend(live_in.get(&successor).into_iter().flatten().copied());
        }
        for (fragment_index, fragment) in block.fragments.iter_mut().enumerate().rev() {
            let mut kept = Vec::with_capacity(fragment.nodes.len());
            for (node_id, node) in fragment
                .node_ids
                .drain(..)
                .zip(fragment.nodes.drain(..))
                .rev()
            {
                let site = EventSite {
                    block: block.id,
                    fragment: fragment_index,
                    event: node_id,
                };
                match accesses.get(&site).copied() {
                    Some(Access::Load(slot)) => {
                        live.insert(slot);
                    }
                    Some(Access::Store(slot)) if !live.remove(&slot) => {
                        eliminated += 1;
                        continue;
                    }
                    Some(Access::Store(_)) => {}
                    None => {}
                }
                kept.push((node_id, node));
            }
            kept.reverse();
            (fragment.node_ids, fragment.nodes) = kept.into_iter().unzip();
        }
    }
    Ok(eliminated)
}

fn transfer_memory(
    block_id: BlockId,
    block: &crate::ir::BasicBlock,
    accesses: &BTreeMap<EventSite, Access>,
    live: &mut BTreeSet<StackSlot>,
) {
    for (fragment_index, fragment) in block.fragments.iter().enumerate().rev() {
        for node_index in (0..fragment.nodes.len()).rev() {
            let site = EventSite {
                block: block_id,
                fragment: fragment_index,
                event: fragment.node_id(node_index).expect("validated fragment"),
            };
            match accesses.get(&site).copied() {
                Some(Access::Load(slot)) => {
                    live.insert(slot);
                }
                Some(Access::Store(slot)) => {
                    live.remove(&slot);
                }
                None => {}
            }
        }
    }
}

fn analyze_accesses(
    function: &Function,
    arch: &ArchManifest,
) -> Result<BTreeMap<EventSite, Access>, StackMemoryError> {
    let sp = register_view(arch.register_file.stack_pointer, &arch.register_file).parent;
    let mut accesses = BTreeMap::new();
    let mut slots = BTreeSet::new();
    let mut contracts = BTreeMap::new();
    for (&block_id, block) in &function.blocks {
        if !block.exceptional_edges.is_empty() {
            return Err(StackMemoryError::UnwindEdge(block_id));
        }
        if block.terminator.has_external_cfg_target() {
            return Err(StackMemoryError::CallOrIndirect(block_id));
        }
        for (fragment_index, fragment) in block.fragments.iter().enumerate() {
            for (event, node) in fragment.nodes_with_ids() {
                let site = EventSite {
                    block: block_id,
                    fragment: fragment_index,
                    event,
                };
                match node {
                    Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. }
                        if register_view(*reg, &arch.register_file).parent == sp =>
                    {
                        return Err(StackMemoryError::UnstableStackPointer(site));
                    }
                    Node::IndexedRegisterWrite { bank, .. }
                        if indexed_bank_aliases_parent(*bank, sp, &arch.register_file) =>
                    {
                        return Err(StackMemoryError::UnstableStackPointer(site));
                    }
                    Node::Load { addr, request, .. } => {
                        let slot = make_slot(
                            fragment,
                            *addr,
                            request.data_width_bits,
                            request.address_width_bits,
                            sp,
                            &arch.register_file,
                            site,
                        )?;
                        admit_stack_contract(&mut contracts, slot, request, site)?;
                        slots.insert(slot);
                        accesses.insert(site, Access::Load(slot));
                    }
                    Node::Store {
                        addr,
                        value,
                        request,
                    } => {
                        let bits = fragment
                            .bits(*value)
                            .ok_or(StackMemoryError::InvalidWidth(site))?;
                        let slot = make_slot(
                            fragment,
                            *addr,
                            bits,
                            request.address_width_bits,
                            sp,
                            &arch.register_file,
                            site,
                        )?;
                        admit_stack_contract(&mut contracts, slot, request, site)?;
                        slots.insert(slot);
                        accesses.insert(site, Access::Store(slot));
                    }
                    Node::Intrinsic { descriptor, .. }
                    | Node::IntrinsicMulti { descriptor, .. }
                        if !descriptor.has_memory_effect()
                            && !opaque_clobbers_parent(descriptor, sp, &arch.register_file) => {}
                    Node::Intrinsic { descriptor, .. }
                    | Node::IntrinsicMulti { descriptor, .. }
                        if !descriptor.has_memory_effect() =>
                    {
                        return Err(StackMemoryError::UnstableStackPointer(site));
                    }
                    Node::LoadTry { .. }
                    | Node::LoadCond { .. }
                    | Node::StoreCond { .. }
                    | Node::ProbeWrite { .. }
                    | Node::Intrinsic { .. }
                    | Node::IntrinsicMulti { .. }
                    | Node::AtomicRmw { .. }
                    | Node::AtomicCmpxchg { .. }
                    | Node::LoadExcl { .. }
                    | Node::StoreExcl { .. } => {
                        return Err(StackMemoryError::UnsupportedMemory(site));
                    }
                    _ => {}
                }
            }
        }
    }
    let slots: Vec<_> = slots.into_iter().collect();
    for (index, a) in slots.iter().enumerate() {
        for b in &slots[index + 1..] {
            let a_address_bits = contracts[a].address_width_bits;
            let b_address_bits = contracts[b].address_width_bits;
            // Distinct address widths do not share one well-defined modular
            // displacement domain. Refuse the optimization conservatively.
            if a_address_bits != b_address_bits || ranges_overlap(*a, *b, a_address_bits) {
                return Err(StackMemoryError::OverlappingSlots(*a, *b));
            }
        }
    }
    Ok(accesses)
}

fn admit_stack_contract(
    contracts: &mut BTreeMap<StackSlot, architectura_core::MemoryAccessRequest>,
    slot: StackSlot,
    request: &architectura_core::MemoryAccessRequest,
    site: EventSite,
) -> Result<(), StackMemoryError> {
    let ordinary_private_access =
        matches!(
            request.class,
            architectura_core::MemoryAccessClass::NormalData
                | architectura_core::MemoryAccessClass::Stack
        ) && matches!(
            request.volatility,
            architectura_core::MemoryVolatility::NonVolatile
        ) && matches!(
            request.ordering,
            architectura_core::MemoryOrdering::Unordered
        ) && matches!(request.atomicity, architectura_core::Atomicity::NonAtomic)
            && matches!(
                request.reservation,
                architectura_core::ReservationAction::None
            )
            && matches!(request.transfer_mask, architectura_core::TransferMask::All)
            && matches!(request.guard, architectura_core::GuardPolicy::Unconditional)
            && matches!(
                request.addressable_unit,
                architectura_core::AddressableUnitWidth::Bits(8)
            )
            && !matches!(
                request.may_fault,
                architectura_core::MayFaultPolicy::MustFault
            );
    if !ordinary_private_access {
        return Err(StackMemoryError::UnsupportedMemory(site));
    }

    if let Some(existing) = contracts.get(&slot) {
        // StackSlot is intentionally a compact public key. Refuse to merge two
        // accesses unless their complete guest-memory contracts agree; address
        // space, endian, class, and every other retained field remain semantic.
        if existing != request {
            return Err(StackMemoryError::UnsupportedMemory(site));
        }
    } else {
        contracts.insert(slot, request.clone());
    }
    Ok(())
}

fn make_slot(
    fragment: &crate::ir::Fragment,
    addr: ValueId,
    bits: u16,
    address_bits: u16,
    sp: ParentReg,
    file: &RegisterFile,
    site: EventSite,
) -> Result<StackSlot, StackMemoryError> {
    if bits == 0 || !bits.is_multiple_of(8) || address_bits == 0 || address_bits > 64 {
        return Err(StackMemoryError::InvalidWidth(site));
    }
    if fragment.bits(addr) != Some(address_bits) {
        return Err(StackMemoryError::InvalidWidth(site));
    }
    let residue = stack_offset(fragment, addr, sp, file, address_bits, 0)
        .ok_or(StackMemoryError::UnsupportedMemory(site))?;
    let offset = signed_residue(residue, address_bits);
    Ok(StackSlot { offset, bits })
}

fn stack_offset(
    fragment: &crate::ir::Fragment,
    value: ValueId,
    sp: ParentReg,
    file: &RegisterFile,
    address_bits: u16,
    depth: usize,
) -> Option<u64> {
    if depth > 16 {
        return None;
    }
    let node = fragment
        .nodes
        .iter()
        .find(|node| node.outputs().contains(&value))?;
    match node {
        Node::ReadReg { reg, .. }
            if register_view(*reg, file).parent == sp
                && fragment.bits(value) == Some(address_bits) =>
        {
            Some(0)
        }
        Node::BinOp {
            op: BinOp::Add,
            a,
            b,
            bits,
            ..
        } if *bits == address_bits => {
            stack_plus_const(fragment, *a, *b, sp, file, address_bits, depth)
                .or_else(|| stack_plus_const(fragment, *b, *a, sp, file, address_bits, depth))
        }
        Node::BinOp {
            op: BinOp::Sub,
            a,
            b,
            bits,
            ..
        } if *bits == address_bits => {
            let base = stack_offset(fragment, *a, sp, file, address_bits, depth + 1)?;
            let delta = offset_constant(fragment, *b, address_bits)?;
            Some(base.wrapping_sub(delta) & width_mask(address_bits))
        }
        _ => None,
    }
}

fn stack_plus_const(
    fragment: &crate::ir::Fragment,
    base: ValueId,
    constant: ValueId,
    sp: ParentReg,
    file: &RegisterFile,
    address_bits: u16,
    depth: usize,
) -> Option<u64> {
    let base = stack_offset(fragment, base, sp, file, address_bits, depth + 1)?;
    let delta = offset_constant(fragment, constant, address_bits)?;
    Some(base.wrapping_add(delta) & width_mask(address_bits))
}

fn offset_constant(
    fragment: &crate::ir::Fragment,
    value: ValueId,
    address_bits: u16,
) -> Option<u64> {
    let source_bits = fragment.bits(value)?;
    if source_bits == 0 || source_bits > 64 || address_bits == 0 || address_bits > 64 {
        return None;
    }
    let value = find_const(fragment, value)? & width_mask(source_bits);
    let extended = if source_bits < address_bits && value & (1_u64 << (source_bits - 1)) != 0 {
        value | !width_mask(source_bits)
    } else {
        value
    };
    Some(extended & width_mask(address_bits))
}

fn signed_residue(residue: u64, address_bits: u16) -> i64 {
    if address_bits == 64 {
        residue as i64
    } else {
        ((residue << (64 - address_bits)) as i64) >> (64 - address_bits)
    }
}

fn ranges_overlap(a: StackSlot, b: StackSlot, address_bits: u16) -> bool {
    if a == b {
        return false;
    }
    let modulus = 1_u128 << address_bits;
    let segments = |slot: StackSlot| {
        let start = u128::from((slot.offset as u64) & width_mask(address_bits));
        let length = u128::from(slot.bits / 8);
        if length >= modulus {
            [(0, modulus), (0, 0)]
        } else if start + length <= modulus {
            [(start, start + length), (0, 0)]
        } else {
            [(start, modulus), (0, start + length - modulus)]
        }
    };
    let a_segments = segments(a);
    let b_segments = segments(b);
    a_segments.iter().any(|&(a_start, a_end)| {
        a_start != a_end
            && b_segments
                .iter()
                .any(|&(b_start, b_end)| b_start != b_end && a_start < b_end && b_start < a_end)
    })
}

fn width_mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn indexed_bank_aliases_parent(
    bank: architectura_core::IndexedRegisterBank,
    parent: ParentReg,
    file: &RegisterFile,
) -> bool {
    (0..bank.count()).any(|index| {
        bank.register(index)
            .is_some_and(|reg| register_view(reg, file).parent == parent)
    })
}

fn opaque_clobbers_parent(
    descriptor: &architectura_core::OpaqueIntrinsic,
    parent: ParentReg,
    file: &RegisterFile,
) -> bool {
    descriptor.registers.iter().any(|effect| {
        let destroys = match effect.effect {
            architectura_core::OpaqueRegisterEffectKind::Write { .. }
            | architectura_core::OpaqueRegisterEffectKind::Undefined
            | architectura_core::OpaqueRegisterEffectKind::ConservativeClobber => true,
            architectura_core::OpaqueRegisterEffectKind::Read
            | architectura_core::OpaqueRegisterEffectKind::Preserved => false,
            _ => true,
        };
        destroys
            && match effect.target {
                architectura_core::OpaqueRegisterTarget::Slice(reg)
                | architectura_core::OpaqueRegisterTarget::Flag(reg) => {
                    register_view(reg, file).parent == parent
                }
                architectura_core::OpaqueRegisterTarget::Storage(id) => {
                    id.cid == parent.id.cid
                        && id.arch == parent.id.arch
                        && id.role == parent.id.role
                }
                architectura_core::OpaqueRegisterTarget::AllRegisters
                | architectura_core::OpaqueRegisterTarget::AllArchitecturalState => true,
                architectura_core::OpaqueRegisterTarget::AllFlags => {
                    parent.id.role == architectura_core::RegisterRole::Flag
                }
                _ => true,
            }
    })
}

fn scan_block_accesses(
    block_id: BlockId,
    block: &crate::ir::BasicBlock,
    accesses: &BTreeMap<EventSite, Access>,
    mut f: impl FnMut(EventSite, Access),
) {
    for (fragment_index, fragment) in block.fragments.iter().enumerate() {
        for (event, _) in fragment.nodes_with_ids() {
            let site = EventSite {
                block: block_id,
                fragment: fragment_index,
                event,
            };
            if let Some(&access) = accesses.get(&site) {
                f(site, access);
            }
        }
    }
}

fn find_const(fragment: &crate::ir::Fragment, value: ValueId) -> Option<u64> {
    fragment.nodes.iter().find_map(|node| match node {
        Node::Const {
            dst,
            value: constant,
        } if *dst == value => Some(*constant),
        _ => None,
    })
}

fn value_has_pc_derived_constant(fragment: &crate::ir::Fragment, value: ValueId) -> bool {
    let Some(event) = fragment
        .nodes_with_ids()
        .find_map(|(event, node)| node.outputs().contains(&value).then_some(event))
    else {
        return false;
    };
    fragment.event_semantic_sites(event).is_none_or(|sites| {
        sites
            .into_iter()
            .any(|site| site.pc_derived_constant().is_some())
    })
}

fn meet(a: MemoryConstant, b: MemoryConstant) -> MemoryConstant {
    match (a, b) {
        (MemoryConstant::Unknown, value) | (value, MemoryConstant::Unknown) => value,
        (MemoryConstant::Constant(a), MemoryConstant::Constant(b)) if a == b => {
            MemoryConstant::Constant(a)
        }
        _ => MemoryConstant::Overdefined,
    }
}

fn update(slot: &mut MemoryConstant, candidate: MemoryConstant) -> bool {
    let next = meet(*slot, candidate);
    if next == *slot {
        false
    } else {
        *slot = next;
        true
    }
}

fn mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::{ranges_overlap, StackSlot};

    #[test]
    fn modular_ranges_overlap_across_signed_boundary() {
        assert!(ranges_overlap(
            StackSlot {
                offset: i64::MAX,
                bits: 16,
            },
            StackSlot {
                offset: i64::MIN,
                bits: 8,
            },
            64,
        ));
    }

    #[test]
    fn narrow_modular_ranges_wrap_at_the_guest_address_width() {
        assert!(ranges_overlap(
            StackSlot {
                offset: 127,
                bits: 16,
            },
            StackSlot {
                offset: -128,
                bits: 8,
            },
            8,
        ));
        assert!(ranges_overlap(
            StackSlot {
                offset: -1,
                bits: 16,
            },
            StackSlot { offset: 0, bits: 8 },
            8,
        ));
        assert!(!ranges_overlap(
            StackSlot {
                offset: 126,
                bits: 8,
            },
            StackSlot {
                offset: -128,
                bits: 8,
            },
            8,
        ));
    }
}
