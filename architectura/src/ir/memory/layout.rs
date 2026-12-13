//! Plan exact slots and overlapping byte cells in the guest address domain.

use std::collections::BTreeMap;

use architectura_core::{
    AddrSpace, AddressSpaceResolution, ArchManifest, MemoryAccessRequest, MemoryEndian,
    MemoryVolatility,
};

use super::{
    indexed_bank_aliases_parent, make_slot, opaque_clobbers_parent, signed_residue, width_mask,
    Access, StackMemoryError, StackSlot,
};
use crate::ir::{register_view, CfgTarget, EventSite, Function, Node, Terminator};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AccessMode {
    Exact,
    Forward,
    PrivateForward,
    RemoveStores,
}

pub(super) struct AccessPlan {
    pub(super) accesses: BTreeMap<EventSite, Access>,
    split: BTreeMap<StackSlot, ByteLayout>,
}

#[derive(Clone, Copy)]
struct ByteLayout {
    address_bits: u16,
    endian: MemoryEndian,
}

impl AccessPlan {
    // All consumers enumerate in numeric significance order, so a store
    // and a different-width load agree even on a big-endian machine.
    pub(super) fn cells(&self, slot: StackSlot) -> impl Iterator<Item = StackSlot> {
        let split = self.split.get(&slot).copied();
        let count = if split.is_some() { slot.bits / 8 } else { 1 };
        (0..count).map(move |index| {
            let Some(layout) = split else {
                return slot;
            };
            let delta = if layout.endian == MemoryEndian::Big {
                count - 1 - index
            } else {
                index
            };
            let residue = (slot.offset as u64).wrapping_add(u64::from(delta))
                & width_mask(layout.address_bits);
            StackSlot {
                offset: signed_residue(residue, layout.address_bits),
                bits: 8,
            }
        })
    }
}

pub(super) fn analyze_accesses(
    function: &Function,
    arch: &ArchManifest,
    mode: AccessMode,
) -> Result<AccessPlan, StackMemoryError> {
    let sp = register_view(arch.register_file.stack_pointer, &arch.register_file).parent;
    let mut accesses = BTreeMap::new();
    let mut contracts = BTreeMap::new();
    for bundle in function.bundles.values() {
        for member in &bundle.members {
            if member.guard != crate::ir::BundleGuardRelation::Always
                && let Some(&site) = member.effect_events.first()
            {
                return Err(StackMemoryError::UnsupportedMemory(site));
            }
        }
    }
    for (&block_id, block) in &function.blocks {
        if !block.exceptional_edges.is_empty() {
            return Err(StackMemoryError::UnwindEdge(block_id));
        }
        // A trap or suspended execution can expose all earlier mutations
        // even in the absence of an explicit exceptional successor.
        if mode == AccessMode::RemoveStores
            && matches!(
                block.terminator,
                Terminator::Trap { .. }
                    | Terminator::ConditionalTrap { .. }
                    | Terminator::Stop {
                        reason: architectura_core::ControlStopReason::Halt
                            | architectura_core::ControlStopReason::Wait
                    }
            )
        {
            return Err(StackMemoryError::ObservableExit(block_id));
        }
        // A terminal direct jump has no later in-function reads. It cannot
        // invalidate a preceding load, but an external reader can see stores.
        let direct_exit = matches!(mode, AccessMode::Forward | AccessMode::PrivateForward)
            && matches!(block.terminator, Terminator::Jump(CfgTarget::Direct { .. }));
        if (block.terminator.has_external_cfg_target() && !direct_exit)
            || matches!(block.terminator, Terminator::Repeat { .. })
        {
            return Err(StackMemoryError::CallOrIndirect(block_id));
        }
        for (fragment_index, fragment) in block.fragments.iter().enumerate() {
            for (event, node) in fragment.nodes_with_ids() {
                let site = EventSite {
                    block: block_id,
                    fragment: fragment_index,
                    event,
                };
                if mode == AccessMode::RemoveStores
                    && !matches!(node, Node::Load { .. } | Node::Store { .. })
                    && (node.may_fault() || matches!(node, Node::Require { .. }))
                {
                    return Err(StackMemoryError::UnsupportedMemory(site));
                }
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
                        admit_stack_contract(&mut contracts, slot, request, site, mode, arch)?;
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
                        admit_stack_contract(&mut contracts, slot, request, site, mode, arch)?;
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
                    Node::Fence { .. }
                    | Node::ClearReservation { .. }
                    | Node::LoadTry { .. }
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
    let split = overlapping_slots(&contracts, mode)?;
    Ok(AccessPlan { accesses, split })
}

type Contracts<'a> = BTreeMap<StackSlot, (&'a MemoryAccessRequest, EventSite)>;

fn admit_stack_contract<'a>(
    contracts: &mut Contracts<'a>,
    slot: StackSlot,
    request: &'a MemoryAccessRequest,
    site: EventSite,
    mode: AccessMode,
    arch: &ArchManifest,
) -> Result<(), StackMemoryError> {
    let private_data = mode == AccessMode::PrivateForward
        && request.volatility == MemoryVolatility::AddressDependent
        && request.address_space == AddrSpace::Data
        && arch.resolve_address_space(AddrSpace::Data).is_some_and(|desc| {
            matches!(&request.space_resolution, AddressSpaceResolution::Resolved { name, alias_group }
                if name.as_ref() == desc.name && *alias_group == desc.alias_group && desc.addressable_unit_bits == 8)
        });
    let ordinary_private_access = matches!(
        request.class,
        architectura_core::MemoryAccessClass::NormalData
            | architectura_core::MemoryAccessClass::Stack
    ) && (request.volatility == MemoryVolatility::NonVolatile
        || private_data)
        && matches!(
            request.ordering,
            architectura_core::MemoryOrdering::Unordered
        )
        && matches!(request.atomicity, architectura_core::Atomicity::NonAtomic)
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
    // Exact-slot SSA can name an otherwise compatible vendor space. Only
    // transformations and private byte queries assume ordinary Data RAM.
    let supported_ram = request.address_space == AddrSpace::Data
        && request.privilege == architectura_core::MemoryPrivilegePolicy::Current
        && matches!(request.endian, MemoryEndian::Little | MemoryEndian::Big)
        && request.structured_store_member.is_none()
        && request.aarch64_structured_load_destinations.is_none()
        && request.aarch64_asimd_access.is_none()
        && !request.aarch64_load_barrier_read_excluded
        && !request.aarch64_non_temporal_pair_read;
    if !ordinary_private_access || (mode != AccessMode::Exact && !supported_ram) {
        return Err(StackMemoryError::UnsupportedMemory(site));
    }

    if request.data_width_bits != slot.bits
        || u128::from(slot.bits / 8) > (1_u128 << request.address_width_bits)
    {
        return Err(StackMemoryError::InvalidWidth(site));
    }
    if let Some(&(existing, _)) = contracts.get(&slot) {
        // StackSlot is intentionally a compact public key. Refuse to merge two
        // accesses unless their complete guest-memory contracts agree; address
        // space, endian, class, and every other retained field remain semantic.
        if existing != request {
            return Err(StackMemoryError::UnsupportedMemory(site));
        }
    } else {
        contracts.insert(slot, (request, site));
    }
    Ok(())
}

// Each access covers at most two nonempty half-open linear segments.
// Use u128 so that the exclusive end 2^64 is representable.
fn segments(slot: StackSlot, address_bits: u16) -> [(u128, u128); 2] {
    let modulus = 1_u128 << address_bits;
    let start = u128::from((slot.offset as u64) & width_mask(address_bits));
    let end = start + u128::from(slot.bits / 8);
    [(start, end.min(modulus)), (0, end.saturating_sub(modulus))]
}

fn overlapping_slots(
    contracts: &Contracts<'_>,
    mode: AccessMode,
) -> Result<BTreeMap<StackSlot, ByteLayout>, StackMemoryError> {
    let mut split = BTreeMap::new();
    let Some((&first, &(request, _))) = contracts.first_key_value() else {
        return Ok(split);
    };
    let address_bits = request.address_width_bits;
    let mut spans = Vec::new();
    for (&slot, &(request, _)) in contracts {
        if request.address_width_bits != address_bits {
            return Err(StackMemoryError::OverlappingSlots(first, slot));
        }
        for (start, end) in segments(slot, address_bits) {
            if start != end {
                spans.push((start, end, slot));
            }
        }
    }
    spans.sort_unstable();
    // The active span with the furthest end intersects every new span
    // that overlaps any predecessor. Equality of contracts is transitive.
    let mut active = first;
    let mut furthest = 0;
    for (start, end, slot) in spans {
        if start < furthest {
            if mode == AccessMode::Exact {
                return Err(StackMemoryError::OverlappingSlots(active, slot));
            }
            let (request, site) = contracts[&slot];
            let mut expected = contracts[&active].0.clone();
            expected.data_width_bits = slot.bits;
            if &expected != request {
                return Err(StackMemoryError::UnsupportedMemory(site));
            }
            let layout = ByteLayout {
                address_bits,
                endian: request.endian,
            };
            split.insert(active, layout);
            split.insert(slot, layout);
        }
        if end > furthest {
            active = slot;
            furthest = end;
        }
    }
    Ok(split)
}

#[cfg(test)]
fn ranges_overlap(a: StackSlot, b: StackSlot, address_bits: u16) -> bool {
    segments(a, address_bits).iter().any(|&(a_start, a_end)| {
        segments(b, address_bits)
            .iter()
            .any(|&(b_start, b_end)| a_start < b_end && b_start < a_end)
    })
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
