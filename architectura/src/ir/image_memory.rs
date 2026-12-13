//! Specialization for a fixed, readable data image. The encoding of an
//! instruction can remain an input after its register effects disappear.

use std::collections::{BTreeMap, BTreeSet};

use architectura_core::{
    AddrSpace, ImageReader, MayFaultPolicy, MemoryAccessRequest, MemoryEndian, MemoryVolatility,
};

use super::{
    origin::FunctionMappingSnapshot, transaction::mutation_kind, EventSite, Function,
    FunctionError, FunctionTransformMappings, Node, Terminator,
};

/// An input to a folded load, identified independently of the instructions
/// that happen to occupy those addresses. `bytes` are in increasing address
/// order. `site` identifies the original load before optimization.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageLoad {
    pub site: EventSite,
    pub address: u64,
    pub bytes: Box<[u8]>,
    pub value: u64,
}

impl ImageLoad {
    /// Check just this data dependency, including continued readability. The
    /// caller still needs to check the instruction stream and memory policy.
    pub fn matches_image(&self, image: &dyn ImageReader) -> bool {
        let mut current = [0; 8];
        let Some(range) = current.get_mut(..self.bytes.len()) else {
            return false;
        };
        image.read_bytes(self.address, range) && range == self.bytes.as_ref()
    }
}

/// Keep these dependencies when further transforming the specialized function,
/// even if subsequent passes eliminate the instructions supplying the data.
#[derive(Clone, Debug)]
#[non_exhaustive]
#[must_use = "retain the image dependencies with the specialized function"]
pub struct ImageLoadReport {
    pub loads: Vec<ImageLoad>,
    pub mappings: FunctionTransformMappings,
}

impl Function {
    /// Fold ordinary constant-address loads of up to eight bytes at a fixed
    /// layout. Only use this when a successful `image` read guarantees that the
    /// corresponding data access is non-faulting, non-volatile, unobservable
    /// and sees those same bytes throughout execution. This includes resolving
    /// address-dependent volatility. Exclude device memory and mutable bytes.
    ///
    /// The data image is independent of the instruction decoder. Return false
    /// from `read_bytes` for holes, overrides and any untrusted byte. The pass
    /// leaves uncertain loads alone. Calls, unknown writes and potential
    /// aliases block forwarding even if they occur later or on another path.
    /// No default optimization pass makes these assumptions.
    pub fn specialize_image_loads(
        &mut self,
        image: &dyn ImageReader,
    ) -> Result<ImageLoadReport, FunctionError> {
        self.ensure_destructive_transform_allowed()?;
        self.validate()?;
        let mapping = FunctionMappingSnapshot::capture(self);
        let mut removed = BTreeMap::new();
        let mut loads = Vec::new();
        if let Some((candidates, written)) = image_accesses(self) {
            for (site, address, bits, endian) in candidates {
                let mut bytes = [0u8; 8];
                let lane = &mut bytes[..usize::from(bits / 8)];
                // The range was checked against the guest address width.
                let last = address + (lane.len() - 1) as u64;
                if written.range(address..=last).next().is_some()
                    || !image.read_bytes(address, lane)
                {
                    continue;
                }
                let value = match endian {
                    MemoryEndian::Little => lane.iter().rev().fold(0, assemble),
                    MemoryEndian::Big => lane.iter().fold(0, assemble),
                    _ => continue,
                };
                loads.push(ImageLoad {
                    site,
                    address,
                    bytes: lane.into(),
                    value,
                });
            }
        }
        if !loads.is_empty() {
            self.transactional_transform(|candidate| -> Result<_, FunctionError> {
                for load in &loads {
                    let site = load.site;
                    let fragment = &mut candidate.blocks.get_mut(&site.block).unwrap().fragments
                        [site.fragment];
                    let index = fragment
                        .node_index(site.event)
                        .expect("validated load site");
                    let Node::Load { dst, .. } = fragment.nodes[index] else {
                        unreachable!()
                    };
                    fragment.nodes[index] = Node::Const {
                        dst,
                        value: load.value,
                    };
                    fragment.transform_event_origin(site.event, "specialize-image-load");
                    // The value survives. The observable memory event does not.
                    removed.insert(site, None);
                }
                candidate.refresh_ordered_bundles()
            })?;
        }
        Ok(ImageLoadReport {
            loads,
            mappings: mapping.finish(self, &removed, &BTreeMap::new()),
        })
    }
}

fn assemble(acc: u64, byte: &u8) -> u64 {
    (acc << 8) | u64::from(*byte)
}

type Candidate = (EventSite, u64, u16, MemoryEndian);

/// Check the whole CFG before consulting the image. A byte that can be
/// overwritten through any path (including a loop backedge) is not constant.
fn image_accesses(function: &Function) -> Option<(Vec<Candidate>, BTreeSet<u64>)> {
    if function.bundles.values().any(|bundle| {
        bundle.members.iter().any(|member| {
            member.guard != super::BundleGuardRelation::Always && !member.effect_events.is_empty()
        })
    }) {
        return None;
    }
    let mut reads = Vec::new();
    let mut written = BTreeSet::new();
    for (&block, body) in function.blocks() {
        if !body.exceptional_edges.is_empty()
            || matches!(
                body.terminator,
                Terminator::Call { .. } | Terminator::Repeat { .. }
            )
            || body.terminator.has_indirect_target()
        {
            return None;
        }
        for (index, fragment) in body.fragments.iter().enumerate() {
            let mut constants = BTreeMap::new();
            for (event, node) in fragment.nodes_with_ids() {
                match node {
                    Node::Const { dst, value } => {
                        constants.insert(*dst, *value);
                    }
                    Node::WideConst {
                        dst,
                        limbs,
                        bits: 1..=64,
                    } => {
                        constants.insert(*dst, limbs[0]);
                    }
                    Node::Load { addr, request, .. } => {
                        let Some(&address) = constants.get(addr) else {
                            continue;
                        };
                        if ordinary_range(request, address) {
                            let site = EventSite {
                                block,
                                fragment: index,
                                event,
                            };
                            reads.push((site, address, request.data_width_bits, request.endian));
                        }
                    }
                    Node::Store { addr, request, .. } => {
                        let &address = constants.get(addr)?;
                        if !ordinary_range(request, address) {
                            return None;
                        }
                        for delta in 0..request.data_width_bits / 8 {
                            written.insert(address + u64::from(delta));
                        }
                    }
                    _ if mutation_kind(node).is_some() => return None,
                    _ => {}
                }
            }
        }
    }
    Some((reads, written))
}

fn ordinary_range(r: &MemoryAccessRequest, address: u64) -> bool {
    if !(1..=64).contains(&r.address_width_bits)
        || !(8..=64).contains(&r.data_width_bits)
        || !r.data_width_bits.is_multiple_of(8)
        || !matches!(r.endian, MemoryEndian::Little | MemoryEndian::Big)
        || !matches!(
            r.may_fault,
            MayFaultPolicy::Never | MayFaultPolicy::Unknown | MayFaultPolicy::MayFault
        )
        || !matches!(
            r.volatility,
            MemoryVolatility::NonVolatile | MemoryVolatility::AddressDependent
        )
    {
        return false;
    }
    let mut ordinary = MemoryAccessRequest::new(
        AddrSpace::Data,
        r.address_width_bits,
        r.data_width_bits,
        8,
        r.endian,
    );
    ordinary.space_resolution = r.space_resolution.clone();
    ordinary.may_fault = r.may_fault;
    ordinary.volatility = r.volatility;
    *r == ordinary
        && u128::from(address) + u128::from(r.data_width_bits / 8) <= 1u128 << r.address_width_bits
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use super::*;
    use crate::ir::{test_memory_request, BasicBlock, BlockId, RtlEmitter};
    use crate::lifter::SliceImage;
    use architectura_core::{ControlEffect, IrEmitter, MemoryOrdering};

    fn function(request: MemoryAccessRequest, store: Option<Option<u64>>) -> Function {
        let mut e = RtlEmitter::new();
        if let Some(address) = store {
            let at = match address {
                Some(a) => e.imm(a, 64),
                None => e.reg(crate::x86::X86_MANIFEST.register_file.stack_pointer),
            };
            let v = e.imm(0xab, 8);
            e.store(at, v, test_memory_request(8));
        }
        let address = e.imm(0x1001, 64);
        e.load(address, request);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block
            .fragments
            .push(e.finish_legacy(ControlEffect::FallThrough));
        block.terminator = Terminator::Return { target: None };
        let mut f = Function::new(block.id);
        f.insert_block(block);
        f.mark_complete().unwrap();
        f
    }

    #[test]
    fn exact_byte_dependencies_survive_event_removal() {
        let image = SliceImage::new(0x1000, &[0, 0x55, 0x33, 0]).unwrap();
        for (endian, expected) in [(MemoryEndian::Little, 0x3355), (MemoryEndian::Big, 0x5533)] {
            let mut r = test_memory_request(16);
            r.endian = endian;
            let mut f = function(r, Some(Some(0x1003)));
            let report = f.specialize_image_loads(&image).unwrap();
            assert_eq!(report.loads.len(), 1);
            let load = &report.loads[0];
            assert_eq!((load.address, load.value), (0x1001, expected));
            assert_eq!(&*load.bytes, &[0x55, 0x33]);
            assert!(report
                .mappings
                .events
                .iter()
                .any(|m| m.old == load.site && m.new.is_none()));
            assert!(f.resolve_memory_event(load.site).is_none());
            assert!(
                matches!(f.block(BlockId(0)).unwrap().fragments[0].nodes.last(),
                Some(Node::Const { value, .. }) if *value == expected)
            );
            assert!(load.matches_image(&SliceImage::new(0x1000, &[1, 0x55, 0x33]).unwrap()));
            assert!(!load.matches_image(&SliceImage::new(0x1000, &[0, 0x55, 0xaa]).unwrap()));
            assert!(!load.matches_image(&SliceImage::new(0x1000, &[0, 0x55]).unwrap()));
        }
    }

    #[test]
    fn unknown_and_overlapping_writes_block_image_folding() {
        let image = SliceImage::new(0x1000, &[1, 2, 3, 4]).unwrap();
        for store in [None, Some(0x1001), Some(0x1002)] {
            let mut f = function(test_memory_request(16), Some(store));
            assert!(f.specialize_image_loads(&image).unwrap().loads.is_empty());
            assert!(matches!(
                f.block(BlockId(0)).unwrap().fragments[0].nodes.last(),
                Some(Node::Load { .. })
            ));
        }
        let mut f = function(test_memory_request(32), None);
        assert!(f.specialize_image_loads(&image).unwrap().loads.is_empty());
        f.insert_block(BasicBlock::new(BlockId(1), 0x2000));
        assert!(matches!(
            f.specialize_image_loads(&image),
            Err(FunctionError::IncompleteFunction)
        ));
    }

    #[test]
    #[ignore = "native timing experiment, run in release mode"]
    fn image_memory_native_benchmark() {
        use std::{hint::black_box, time::Instant};

        for count in [16, 128, 512] {
            let bytes = [0x44, 0x33, 0x22, 0x11].repeat(count);
            let image = SliceImage::new(0x1000, &bytes).unwrap();
            let missing = SliceImage::new(0x4000, &bytes).unwrap();
            let mut block = BasicBlock::new(BlockId(0), 0x1000);
            for offset in 0..count {
                let mut e = RtlEmitter::new();
                let addr = e.imm(0x1000 + offset as u64 * 4, 64);
                e.load(addr, test_memory_request(32));
                block
                    .fragments
                    .push(e.finish_legacy(ControlEffect::FallThrough));
            }
            block.terminator = Terminator::Return { target: None };
            let mut original = Function::new(block.id);
            original.insert_block(block);
            original.mark_complete().unwrap();
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..12 {
                for index in [round % 2, 1 - round % 2] {
                    let mut candidate = original.clone();
                    let reader = [&missing, &image][index];
                    let start = Instant::now();
                    let report = black_box(&mut candidate)
                        .specialize_image_loads(reader)
                        .unwrap();
                    let elapsed = start.elapsed().as_nanos();
                    assert_eq!(report.loads.len(), count * index);
                    assert!(report
                        .loads
                        .iter()
                        .all(|l| l.value == 0x11223344 && l.matches_image(reader)));
                    black_box(candidate);
                    if round > 0 {
                        samples[index].push(elapsed);
                    }
                }
            }
            for (case, mut times) in ["miss", "hit"].into_iter().zip(samples) {
                times.sort_unstable();
                println!(
                    "{case},loads={count},median_ns={},p90_ns={}",
                    times[5], times[9]
                );
            }
        }
    }

    #[test]
    fn conservative_access_contract() {
        let mut r = test_memory_request(16);
        assert!(ordinary_range(&r, u64::MAX - 1));
        assert!(!ordinary_range(&r, u64::MAX));
        r.address_width_bits = 16;
        assert!(!ordinary_range(&r, 65535));
        r.volatility = MemoryVolatility::Volatile;
        assert!(!ordinary_range(&r, 0));
        r.volatility = MemoryVolatility::AddressDependent;
        assert!(ordinary_range(&r, 0));
        r.may_fault = MayFaultPolicy::MustFault;
        assert!(!ordinary_range(&r, 0));
        r.may_fault = MayFaultPolicy::Never;
        r.ordering = MemoryOrdering::Acquire;
        assert!(!ordinary_range(&r, 0));
        r.ordering = MemoryOrdering::Unordered;
        r.address_space = AddrSpace::Code;
        assert!(!ordinary_range(&r, 0));
    }
}
