//! Per-byte reaching stores for queries that need provenance, including
//! loads whose values the optimizer cannot determine.

use super::*;
use architectura_core::MemoryEndian;

/// Possible producers of one stack byte, including stores with an unknown
/// value. A store is listed once even if multiple paths carry its result.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StackByteOrigin {
    /// Canonical signed displacement of the byte from SP.
    pub offset: i64,
    /// The original store events that can supply this byte.
    pub stores: BTreeSet<EventSite>,
    /// Some path can read the initial memory contents instead.
    pub may_be_entry: bool,
}

impl Function {
    /// For each load, return byte origins in increasing guest address order
    /// (wrapping at the guest address width), independently of endianness.
    ///
    /// Inspect the given, complete IR without folding or removing events.
    /// The same private ordinary RAM assumption as
    /// [`Self::forward_private_stack_loads`] applies. Origins are conservative
    /// over CFG paths, without checking path predicate feasibility.
    pub fn private_stack_byte_origins(
        &self,
        arch: &ArchManifest,
    ) -> Result<BTreeMap<EventSite, Vec<StackByteOrigin>>, StackMemoryError> {
        if self.completion != Completion::Complete {
            return Err(FunctionError::IncompleteFunction.into());
        }
        self.validate()?;
        let plan = analyze_accesses(self, arch, AccessMode::PrivateForward)?;
        let flow = ReachingDefs::build(self, &plan);
        let mut sources = BTreeMap::<_, Vec<_>>::new();
        for phi in flow.phis.values().flatten() {
            sources.insert(phi.output, phi.inputs.values().copied().collect());
        }
        // The exact SSA entry seed covers both initial memory and any
        // back-edge to the entry block. Recover the latter for provenance.
        for pred in &self.predecessors(false)[&self.entry] {
            for (slot, &seed) in &flow.entry_state[&self.entry] {
                sources
                    .entry(seed)
                    .or_default()
                    .push(flow.exit_state[pred][slot]);
            }
        }

        let mut origins = BTreeMap::new();
        let mut result = BTreeMap::new();
        for (&site, versions) in &flow.loads {
            let slot = plan.accesses[&site].slot();
            let fragment = &self.blocks[&site.block].fragments[site.fragment];
            let Node::Load { request, .. } =
                &fragment.nodes[fragment.node_index(site.event).unwrap()]
            else {
                unreachable!("load in validated plan")
            };
            let mut bytes = Vec::new();
            for index in 0..slot.bits / 8 {
                let position = if versions.len() == 1 {
                    0
                } else if request.endian == MemoryEndian::Big {
                    slot.bits / 8 - 1 - index
                } else {
                    index
                };
                let version = versions[usize::from(position)];
                let origin = origins.entry(version).or_insert_with(|| {
                    // Follow cyclic phis iteratively. Never drop a possible
                    // producer just because the other inputs agree in value.
                    let mut pending = vec![version];
                    let mut seen = BTreeSet::new();
                    let mut stores = BTreeSet::new();
                    let mut may_be_entry = false;
                    while let Some(value) = pending.pop() {
                        if !seen.insert(value) {
                            continue;
                        }
                        match flow.values[value.0 as usize].site {
                            MemoryDefSite::Entry => may_be_entry = true,
                            MemoryDefSite::Store(site) => {
                                stores.insert(site);
                            }
                            MemoryDefSite::Phi(_) => {}
                        }
                        if let Some(inputs) = sources.get(&value) {
                            pending.extend(inputs);
                        }
                    }
                    (stores, may_be_entry)
                });
                bytes.push(StackByteOrigin {
                    offset: signed_residue(
                        (slot.offset as u64).wrapping_add(u64::from(index)),
                        request.address_width_bits,
                    ),
                    stores: origin.0.clone(),
                    may_be_entry: origin.1,
                });
            }
            result.insert(site, bytes);
        }
        Ok(result)
    }
}
