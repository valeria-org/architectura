use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{ArchManifest, BinOp, ExactBitVec, RegisterFile};
use smallvec::SmallVec;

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

mod layout;
mod origins;
use layout::{analyze_accesses, AccessMode, AccessPlan};
pub use origins::StackByteOrigin;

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
    ObservableExit(BlockId),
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
        let plan = analyze_accesses(function, arch, AccessMode::Exact)?;
        let flow = ReachingDefs::build(function, &plan);
        let exact = |(site, versions): (EventSite, Versions)| {
            debug_assert_eq!(versions.len(), 1);
            (site, versions[0])
        };
        Ok(Self {
            values: flow.values,
            phis: flow.phis,
            loads: flow.loads.into_iter().map(exact).collect(),
            stores: flow.stores.into_iter().map(exact).collect(),
            entry_state: flow.entry_state,
            exit_state: flow.exit_state,
        })
    }
}

// One version for an exact access. For overlapping slots each byte has an
// independent reaching definition, in least-to-most significant value order.
type Versions = SmallVec<[MemorySsaValue; 1]>;

struct ReachingDefs {
    values: Vec<MemoryValueInfo>,
    phis: BTreeMap<BlockId, Vec<StackMemoryPhi>>,
    loads: BTreeMap<EventSite, Versions>,
    stores: BTreeMap<EventSite, Versions>,
    entry_state: BTreeMap<BlockId, BTreeMap<StackSlot, MemorySsaValue>>,
    exit_state: BTreeMap<BlockId, BTreeMap<StackSlot, MemorySsaValue>>,
}

impl ReachingDefs {
    fn build(function: &Function, plan: &AccessPlan) -> Self {
        let accesses = &plan.accesses;
        let slots: BTreeSet<_> = accesses
            .values()
            .flat_map(|access| plan.cells(access.slot()))
            .collect();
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
        let stores: BTreeMap<_, Versions> = accesses
            .iter()
            .filter_map(|(&site, access)| match access {
                Access::Store(slot) => Some((
                    site,
                    plan.cells(*slot)
                        .map(|cell| fresh(cell, MemoryDefSite::Store(site)))
                        .collect(),
                )),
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
                scan_block_accesses(block_id, block, accesses, |site, access| {
                    if let Access::Store(slot) = access {
                        outgoing.extend(plan.cells(slot).zip(stores[&site].iter().copied()));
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
        for (&block_id, block) in &function.blocks {
            let mut state = entry_state[&block_id].clone();
            scan_block_accesses(block_id, block, accesses, |site, access| match access {
                Access::Load(slot) => {
                    loads.insert(site, plan.cells(slot).map(|cell| state[&cell]).collect());
                }
                Access::Store(slot) => {
                    state.extend(plan.cells(slot).zip(stores[&site].iter().copied()));
                }
            });
        }
        Self {
            values,
            phis,
            loads,
            stores,
            entry_state,
            exit_state,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum MemoryConstant {
    #[default]
    Unknown,
    Constant(ExactBitVec),
    Overdefined,
}

#[derive(Clone, Debug)]
pub struct StackMemoryConfig {
    /// Assume a stack load whose bytes were all stored on every reaching
    /// path cannot fault. Replace it only if all paths agree on every byte.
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
    /// Original load sites, modular stack slots and reconstructed values.
    /// Recorded before subsequent local folding can erase a replacement.
    pub forwarded_loads: BTreeMap<EventSite, (StackSlot, ExactBitVec)>,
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
            candidate.optimize_stack_memory_in_place(arch, config, AccessMode::Forward)
        })
    }

    /// Forward fully known stack loads under the caller's explicit assumption
    /// that every modeled stack address denotes non-faulting, private ordinary
    /// RAM. This also resolves address-dependent volatility for manifest-
    /// resolved Data accesses. Explicitly volatile or unknown accesses remain
    /// unsupported. No stores are removed.
    pub fn forward_private_stack_loads(
        &mut self,
        arch: &ArchManifest,
    ) -> Result<StackMemoryStats, StackMemoryError> {
        self.transactional_transform(|candidate| {
            candidate.optimize_stack_memory_in_place(
                arch,
                &StackMemoryConfig::analysis(),
                AccessMode::PrivateForward,
            )
        })
    }

    fn optimize_stack_memory_in_place(
        &mut self,
        arch: &ArchManifest,
        config: &StackMemoryConfig,
        mode: AccessMode,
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
                let plan = analyze_accesses(self, arch, mode)?;
                let flow = ReachingDefs::build(self, &plan);
                let lattice = evaluate_memory_constants(self, &flow);
                let mut changed = false;
                for (site, versions) in flow.loads {
                    let slot = plan.accesses[&site].slot();
                    let Some(value) = reconstruct(slot, &versions, &lattice) else {
                        continue;
                    };
                    let fragment =
                        &mut self.blocks.get_mut(&site.block).unwrap().fragments[site.fragment];
                    let node_index = fragment
                        .node_index(site.event)
                        .expect("memory SSA site was validated");
                    let Node::Load { dst, .. } = fragment.nodes[node_index] else {
                        unreachable!("load site of validated plan");
                    };
                    changed = true;
                    stats.forwarded_loads.insert(site, (slot, value));
                    stats.loads_forwarded += 1;
                    fragment.nodes[node_index] = match value.as_u64() {
                        Some(value) => Node::Const { dst, value },
                        None => Node::WideConst {
                            dst,
                            bits: value.bits(),
                            limbs: value.into_limbs(),
                        },
                    };
                    fragment.transform_event_origin(site.event, "forward-stack-load");
                    // The value survives, but the old memory event does not:
                    // consumers must not mistake the reclassified Const for a
                    // surviving load merely because its stable ID was reused.
                    event_remaps.insert(site, None);
                }
                if !changed {
                    break;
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

fn stored_constant(function: &Function, site: EventSite) -> Option<ExactBitVec> {
    let fragment = &function.blocks[&site.block].fragments[site.fragment];
    let Node::Store { value, .. } = fragment.nodes[fragment.node_index(site.event)?] else {
        return None;
    };
    find_const(fragment, value)
}

fn reconstruct(
    slot: StackSlot,
    versions: &[MemorySsaValue],
    lattice: &[MemoryConstant],
) -> Option<ExactBitVec> {
    let constant = |v: MemorySsaValue| match lattice[v.0 as usize] {
        MemoryConstant::Constant(value) => Some(value),
        _ => None,
    };
    if let [version] = versions {
        return constant(*version);
    }
    let mut result = ExactBitVec::zero(slot.bits).ok()?;
    for (index, &version) in versions.iter().enumerate() {
        result = result
            .insert(index as u16 * 8, constant(version)?)
            .ok()?
            .value()?;
    }
    Some(result)
}

fn evaluate_memory_constants(function: &Function, ssa: &ReachingDefs) -> Vec<MemoryConstant> {
    let mut values = vec![MemoryConstant::Unknown; ssa.values.len()];
    for (index, info) in ssa.values.iter().enumerate() {
        if matches!(info.site, MemoryDefSite::Entry) {
            values[index] = MemoryConstant::Overdefined;
        }
    }
    for (&site, outputs) in &ssa.stores {
        let stored = stored_constant(function, site);
        for (index, output) in outputs.iter().enumerate() {
            let value = stored.and_then(|value| {
                if outputs.len() == 1 {
                    Some(value)
                } else {
                    value.extract(index as u16 * 8, 8).ok()?.value()
                }
            });
            values[output.0 as usize] = value
                .map(MemoryConstant::Constant)
                .unwrap_or(MemoryConstant::Overdefined);
        }
    }
    loop {
        let mut changed = false;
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
    let plan = analyze_accesses(function, arch, AccessMode::RemoveStores)?;
    // Do not discard an opaque, partial or PC-relative producer merely
    // because none of the store's bytes are read on ordinary successors.
    let removable: BTreeSet<_> = plan
        .accesses
        .iter()
        .filter_map(|(&site, access)| {
            (matches!(access, Access::Store(_)) && stored_constant(function, site).is_some())
                .then_some(site)
        })
        .collect();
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
            transfer_memory(block_id, block, &plan, &mut live);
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
                if !transfer_access(site, &plan, &mut live) && removable.contains(&site) {
                    eliminated += 1;
                    continue;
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
    plan: &AccessPlan,
    live: &mut BTreeSet<StackSlot>,
) {
    for (fragment_index, fragment) in block.fragments.iter().enumerate().rev() {
        for node_index in (0..fragment.nodes.len()).rev() {
            let site = EventSite {
                block: block_id,
                fragment: fragment_index,
                event: fragment.node_id(node_index).expect("validated fragment"),
            };
            transfer_access(site, plan, live);
        }
    }
}

// A partially live store survives intact, but defines *all* its bytes.
fn transfer_access(site: EventSite, plan: &AccessPlan, live: &mut BTreeSet<StackSlot>) -> bool {
    match plan.accesses.get(&site) {
        Some(Access::Load(slot)) => live.extend(plan.cells(*slot)),
        Some(Access::Store(slot)) => {
            let mut used = false;
            for cell in plan.cells(*slot) {
                used |= live.remove(&cell);
            }
            return used;
        }
        None => {}
    }
    true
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
                && register_view(*reg, file).offset == 0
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
    let value = find_const(fragment, value)?.as_u64()?;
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

fn find_const(fragment: &crate::ir::Fragment, value: ValueId) -> Option<ExactBitVec> {
    let (event, node) = fragment.nodes_with_ids().find(|(_, node)| {
        matches!(node, Node::Const { dst, .. } | Node::WideConst { dst, .. } if *dst == value)
    })?;
    if fragment
        .event_semantic_sites(event)?
        .into_iter()
        .any(|site| site.pc_derived_constant().is_some())
    {
        return None;
    }
    match node {
        Node::Const {
            value: constant, ..
        } => ExactBitVec::from_u64(fragment.bits(value)?, *constant).ok(),
        Node::WideConst { limbs, bits, .. } => ExactBitVec::new(*bits, limbs).ok(),
        _ => None,
    }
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
#[cfg(all(test, feature = "x86"))]
mod tests;
