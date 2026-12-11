//! Backward demanded-bits analysis over neutral-IR fragments.
//!
//! A bit of a value is *demanded* when some observable result of the fragment
//! may depend on it: a demanded bit of an architectural register write, an
//! effect's operand (memory, faults, intrinsics, control), or a value the
//! terminal control effect or an outer IR layer consumes. Every other bit can
//! be changed without changing anything the caller observes.
//!
//! The analysis is the bit-granular refinement of pure-node liveness. Its
//! result is a *may-depend* over-approximation: a bit reported as not demanded
//! is guaranteed irrelevant, while a demanded bit may still turn out not to
//! matter. Facts from the forward known-bits analysis sharpen it (`x & m`
//! does not demand `x` where `m` is known zero, a select on a known condition
//! demands only the taken arm), and are used only where they hold for every
//! execution.
//!
//! [`OutputDemand`] states which architectural register bits the consumer will
//! observe after the fragment. Like `architectura_core::FlagDemand`, it is a
//! consumer assertion about the surrounding program. The default demands
//! every bit, which yields the instruction's own input demand under the full
//! observation profile.
//! Exceptional checkpoints and effects inside the fragment do not use this
//! caller-supplied exit mask.
//!
//! A repeat instruction (`rep movs` and the like) lifts into a root, a body
//! and a latch. [`repeat_register_bit_effects`] and [`RepeatBitAnalysis`]
//! analyse them as one group; each fragment alone is refused.

use std::collections::BTreeMap;

use crate::ir::{ConvertKind, Fragment, Node, ValueId};
use architectura_core::known_bits::{KnownBits, MAX_BITS};
use architectura_core::{
    BinOp, ControlDestination, ControlTransferKind, InstructionExecutionGroup,
    InstructionExecutionRole, OpaqueRegisterEffect, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
    ProgressModel, RegisterDesc, RegisterId, RegisterRole, RegisterWritePolicy, TransactionModel,
    UnOp,
};

use crate::simplify::analysis::{
    analyze_known_bits_validated, AnalysisError, KnownBitsAnalysis, ValueFacts,
};

const LIMBS: usize = MAX_BITS as usize / 64;

type Limbs = [u64; LIMBS];

/// The demanded bits of one value: a mask over its `width` bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DemandMask {
    width: u16,
    limbs: Limbs,
}

impl DemandMask {
    /// No bit of a `width`-bit value is demanded. `None` outside `1..=MAX_BITS`.
    pub fn none(width: u16) -> Option<Self> {
        valid_width(width).then_some(Self {
            width,
            limbs: [0; LIMBS],
        })
    }

    /// Every bit of a `width`-bit value is demanded. `None` outside `1..=MAX_BITS`.
    pub fn all(width: u16) -> Option<Self> {
        valid_width(width).then(|| Self {
            width,
            limbs: full(width),
        })
    }

    /// A mask from little-endian limbs. Bits at or above `width` are ignored.
    pub fn from_limbs(width: u16, limbs: &[u64]) -> Option<Self> {
        valid_width(width).then(|| Self {
            width,
            limbs: masked(width, from_slice(limbs)),
        })
    }

    pub const fn width(&self) -> u16 {
        self.width
    }

    /// Little-endian limbs covering exactly `width` bits.
    pub fn limbs(&self) -> &[u64] {
        &self.limbs[..limb_count(self.width)]
    }

    pub fn is_empty(&self) -> bool {
        self.limbs.iter().all(|limb| *limb == 0)
    }

    pub fn is_full(&self) -> bool {
        self.limbs == full(self.width)
    }

    /// Whether bit `bit` is demanded. Bits at or above `width` never are.
    pub fn contains(&self, bit: u16) -> bool {
        bit < self.width && get_bit(&self.limbs, bit)
    }

    /// The number of demanded bits.
    pub fn count(&self) -> u16 {
        self.limbs.iter().map(|limb| limb.count_ones() as u16).sum()
    }
}

/// The architectural register bits a consumer will observe after a fragment.
///
/// Demand is recorded per parent register, identified by its architecture,
/// role and combined id, as a mask in the parent's bit coordinates (bit 0 is the
/// parent's least-significant bit, so x86 `AH` is bits 8..16 of `RAX`'s
/// parent). A register with no entry is fully demanded.
///
/// Narrowing is a consumer assertion with the same contract as flag demand (see
/// the Architectura Book): a consumer may drop a bit only when it is overwritten
/// before any read on every path leaving the instruction, including fault,
/// trap, exception and unwind edges and every exit whose continuation is
/// unknown. Results computed under a narrowed demand describe a narrower
/// observation profile and must not be reported as the instruction's full
/// architectural input demand.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutputDemand {
    registers: BTreeMap<ParentKey, Limbs>,
}

impl OutputDemand {
    /// Every bit of every register is demanded (the full observation profile).
    pub fn all() -> Self {
        Self::default()
    }

    /// Demand exactly `mask` (parent-register bit coordinates, little-endian
    /// limbs) of `register`'s parent, replacing any earlier entry. Bits at or
    /// above [`MAX_BITS`] are ignored.
    pub fn set_register(&mut self, register: RegisterId, mask: &[u64]) -> &mut Self {
        self.registers
            .insert(parent_key(register), from_slice(mask));
        self
    }

    /// Demand no bit of `register`'s parent.
    pub fn drop_register(&mut self, register: RegisterId) -> &mut Self {
        self.set_register(register, &[])
    }

    /// The demanded parent bits of `register`, or `None` when it is fully
    /// demanded.
    pub fn register_mask(&self, register: RegisterId) -> Option<&[u64]> {
        self.registers
            .get(&parent_key(register))
            .map(|limbs| &limbs[..])
    }

    /// Whether the consumer demands every bit of every register.
    pub fn is_all(&self) -> bool {
        self.registers.is_empty()
    }

    /// The demanded bits of the value written to `desc`, in the value's own
    /// coordinates.
    fn slice(&self, desc: RegisterDesc) -> Limbs {
        let Some(parent) = self.registers.get(&parent_key(desc.id)) else {
            return full(desc.bits);
        };
        masked(desc.bits, shr(parent, u32::from(desc.id.offset)))
    }

    /// Whether any bit of `register`'s parent is demanded.
    fn parent_any(&self, register: RegisterId) -> bool {
        self.registers
            .get(&parent_key(register))
            .is_none_or(|limbs| limbs.iter().any(|limb| *limb != 0))
    }
}

/// A parent register: architecture, role and combined id. The role is part of
/// the identity because combined ids are only unique within a role: x86 `CF`
/// is flag 1 and `RCX` is physical register 1.
type ParentKey = (u8, RegisterRole, u32);

fn parent_key(register: RegisterId) -> ParentKey {
    (register.arch, register.role, register.cid)
}

/// Demanded bits of every value one fragment defines.
#[derive(Clone, Debug, Default)]
pub struct DemandedBitsAnalysis {
    demanded: Vec<Option<DemandMask>>,
}

impl DemandedBitsAnalysis {
    /// The demanded bits of `value`, or `None` when the fragment does not
    /// define it. An empty mask means the value is dead.
    pub fn get(&self, value: ValueId) -> Option<DemandMask> {
        self.demanded.get(value.0 as usize).copied().flatten()
    }

    pub fn iter(&self) -> impl Iterator<Item = (ValueId, DemandMask)> + '_ {
        self.demanded
            .iter()
            .enumerate()
            .filter_map(|(index, mask)| mask.map(|mask| (ValueId(index as u32), mask)))
    }
}

/// Compute the demanded bits of every value in `fragment` under `demand`.
/// Returns [`AnalysisError::UnsupportedDemand`] if this standalone fragment
/// does not describe the complete register observations.
pub fn analyze_demanded_bits(
    fragment: &Fragment,
    demand: &OutputDemand,
) -> Result<DemandedBitsAnalysis, AnalysisError> {
    fragment.validate()?;
    check_demand_coverage(fragment)?;
    let facts = analyze_known_bits_validated(fragment)?;
    Ok(demanded_bits_with_facts(fragment, &facts, demand))
}

/// The demand one fragment places on the architectural registers it reads,
/// and the forward facts of the values it writes to them.
#[derive(Clone, Debug, Default)]
pub struct RegisterBitEffects {
    /// One entry per distinct register slice the fragment reads, with the
    /// union of the demanded bits of every read of it.
    /// Includes reads satisfied by earlier writes: this is a conservative
    /// summary of register dependencies, not an entry-state liveness set.
    pub reads: Vec<RegisterReadDemand>,
    /// One entry per register write, in program order.
    pub writes: Vec<RegisterWriteFacts>,
    /// The fragment reads or writes a register selected at run time
    /// (an indexed bank access). Its identity is not in `reads`/`writes`; a
    /// consumer must treat every member of the bank as read and none as
    /// written.
    pub indexed_access: bool,
    /// The register effects opaque events declare, in program order. They
    /// are not in `reads`/`writes`: a consumer must treat every `Read` target
    /// as fully read, and every `Write`, `Undefined` or `ConservativeClobber`
    /// target as holding an unknown value afterwards. The analysis already
    /// demands every bit an earlier write leaves for a target the event may
    /// read (`Read`, `Undefined` or `ConservativeClobber`), and every bit of
    /// every earlier write for an aggregate target.
    pub opaque_register_effects: Vec<OpaqueRegisterEffect>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterReadDemand {
    pub register: RegisterDesc,
    pub demanded: DemandMask,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisterWriteFacts {
    pub register: RegisterDesc,
    /// Policy for the parent register, separate from the facts of the value.
    pub policy: RegisterWritePolicy,
    /// The write is guarded by a runtime predicate. Its facts describe the
    /// value if the write takes place, not the parent register afterwards.
    pub conditional: bool,
    pub facts: ValueFacts,
}

/// Summarize the register-level bit effects of one fragment: the bits of each
/// read register slice that may reach an observable result under `demand`,
/// and the known bits and unsigned range of each written value.
///
/// To ask about one fragment under several demands, build a
/// [`RegisterBitAnalysis`] once instead: it validates the fragment and runs
/// the forward analysis a single time.
/// Returns [`AnalysisError::UnsupportedDemand`] for fragments that require
/// external execution or observation context.
pub fn register_bit_effects(
    fragment: &Fragment,
    demand: &OutputDemand,
) -> Result<RegisterBitEffects, AnalysisError> {
    fragment.validate()?;
    check_demand_coverage(fragment)?;
    let facts = analyze_known_bits_validated(fragment)?;
    Ok(register_effects_with_facts(fragment, &facts, demand))
}

/// One fragment, validated, with its forward facts computed, ready to report
/// [`RegisterBitEffects`] under any number of output demands.
#[derive(Clone, Debug)]
pub struct RegisterBitAnalysis {
    fragment: Fragment,
    facts: KnownBitsAnalysis,
}

impl RegisterBitAnalysis {
    /// Validate `fragment` and run the forward known-bits analysis over it.
    ///
    /// Use a conservative effect summary if this returns
    /// [`AnalysisError::UnsupportedDemand`]; the fragment is not a complete
    /// description of register observations for this analysis.
    pub fn new(fragment: Fragment) -> Result<Self, AnalysisError> {
        fragment.validate()?;
        check_demand_coverage(&fragment)?;
        let facts = analyze_known_bits_validated(&fragment)?;
        Ok(Self { fragment, facts })
    }

    pub fn fragment(&self) -> &Fragment {
        &self.fragment
    }

    /// [`register_bit_effects`] under `demand`.
    pub fn effects(&self, demand: &OutputDemand) -> RegisterBitEffects {
        register_effects_with_facts(&self.fragment, &self.facts, demand)
    }
}

/// Summarize the register-level bit effects of one repeat instruction: its
/// root fragment, whose control is a repeat, and the body and latch lifted
/// from it (see [`crate::ir::lift_repeat_part`]).
///
/// The summary holds for any number of iterations, including none, and for
/// a fault in any of them:
/// - `reads` is the union of the three fragments' reads. Each fragment's
///   demand is computed with every register bit any fragment of the group
///   reads (register reads and opaque reads) fully demanded at its exit,
///   because a later iteration may read it, and with `demand` on every other
///   bit. When the body or the latch may fault, or a fragment reads a
///   register it does not name (an indexed bank access or an aggregate
///   opaque read), every bit is demanded at every exit instead: the writes
///   of every completed fragment are visible there.
/// - `writes` lists the root's writes, then the body's, then the latch's,
///   each with the forward facts of its own fragment, which hold in every
///   iteration. Body and latch writes are `conditional`: they do not take
///   place when the repetition ends before its first iteration.
/// - `indexed_access` and `opaque_register_effects` combine the three
///   fragments in the same order.
///
/// Returns [`AnalysisError::UnsupportedDemand`] unless `root` is a grouped
/// repeat root and `body` and `latch` are the body and latch of the same
/// instruction execution. Build a [`RepeatBitAnalysis`] to ask under several
/// demands.
pub fn repeat_register_bit_effects(
    root: &Fragment,
    body: &Fragment,
    latch: &Fragment,
    demand: &OutputDemand,
) -> Result<RegisterBitEffects, AnalysisError> {
    let fragments = [root, body, latch];
    check_repeat_group(fragments)?;
    let facts = group_facts(fragments)?;
    let carried = CarriedReads::of(fragments);
    Ok(repeat_effects(
        fragments,
        facts.each_ref(),
        &carried,
        demand,
    ))
}

/// A repeat instruction's root, body and latch, validated as one group with
/// their forward facts computed, ready to report the
/// [`repeat_register_bit_effects`] under any number of output demands.
#[derive(Clone, Debug)]
pub struct RepeatBitAnalysis {
    fragments: [Fragment; 3],
    facts: [KnownBitsAnalysis; 3],
    carried: CarriedReads,
}

impl RepeatBitAnalysis {
    /// Validate the group and run the forward known-bits analysis over each
    /// fragment. Returns [`AnalysisError::UnsupportedDemand`] when the three
    /// fragments are not one repeat execution's root, body and latch.
    pub fn new(root: Fragment, body: Fragment, latch: Fragment) -> Result<Self, AnalysisError> {
        let fragments = [root, body, latch];
        check_repeat_group(fragments.each_ref())?;
        let facts = group_facts(fragments.each_ref())?;
        let carried = CarriedReads::of(fragments.each_ref());
        Ok(Self {
            fragments,
            facts,
            carried,
        })
    }

    pub fn root(&self) -> &Fragment {
        &self.fragments[0]
    }

    pub fn body(&self) -> &Fragment {
        &self.fragments[1]
    }

    pub fn latch(&self) -> &Fragment {
        &self.fragments[2]
    }

    /// [`repeat_register_bit_effects`] under `demand`.
    pub fn effects(&self, demand: &OutputDemand) -> RegisterBitEffects {
        repeat_effects(
            self.fragments.each_ref(),
            self.facts.each_ref(),
            &self.carried,
            demand,
        )
    }
}

fn check_repeat_group([root, body, latch]: [&Fragment; 3]) -> Result<(), AnalysisError> {
    for fragment in [root, body, latch] {
        fragment.validate()?;
        check_fragment_context(fragment)?;
    }
    let member = |fragment: &Fragment, id, role, kind| {
        fragment.instruction_execution_group() == Some(InstructionExecutionGroup::new(id, role))
            && fragment.control.kind() == kind
    };
    let grouped = root.transaction_region.is_none()
        && body.transaction_region == latch.transaction_region
        && root.instruction_execution_group().is_some_and(|group| {
            member(
                root,
                group.id(),
                InstructionExecutionRole::Root,
                ControlTransferKind::Repeat,
            ) && member(
                body,
                group.id(),
                InstructionExecutionRole::RepeatBody,
                ControlTransferKind::Fallthrough,
            ) && member(
                latch,
                group.id(),
                InstructionExecutionRole::RepeatLatch,
                ControlTransferKind::LoopLatch,
            )
        });
    if grouped {
        Ok(())
    } else {
        Err(AnalysisError::UnsupportedDemand {
            reason: "the fragments are not the root, body and latch of one repeat execution",
        })
    }
}

fn group_facts(fragments: [&Fragment; 3]) -> Result<[KnownBitsAnalysis; 3], AnalysisError> {
    let [root, body, latch] = fragments.map(analyze_known_bits_validated);
    Ok([root?, body?, latch?])
}

/// The register bits a repeat group may read again after any fragment exit.
#[derive(Clone, Debug)]
enum CarriedReads {
    /// Every bit: a later fault observes every completed write, or a read
    /// does not name its register.
    All,
    /// The bits named reads observe, in parent coordinates.
    Bits(BTreeMap<ParentKey, Limbs>),
}

impl CarriedReads {
    fn of(fragments: [&Fragment; 3]) -> Self {
        let [_, body, latch] = fragments;
        if [body, latch].into_iter().any(may_observe_fault) {
            return Self::All;
        }
        let mut carried = BTreeMap::new();
        let mut add = |(parent, bits): (ParentKey, Limbs)| {
            let entry = carried.entry(parent).or_insert([0; LIMBS]);
            *entry = or(entry, &bits);
        };
        for node in fragments.iter().flat_map(|fragment| &fragment.nodes) {
            match node {
                Node::ReadReg { reg, .. } => add((
                    parent_key(reg.id),
                    shl(&full(reg.bits), u32::from(reg.id.offset)),
                )),
                Node::IndexedRegisterRead { .. } => return Self::All,
                _ => {
                    for effect in node
                        .intrinsic_descriptor()
                        .into_iter()
                        .flat_map(|descriptor| &descriptor.registers)
                        .filter(|effect| opaque_effect_reads(effect.effect))
                    {
                        match opaque_read_bits(effect.target) {
                            Some(read) => add(read),
                            None => return Self::All,
                        }
                    }
                }
            }
        }
        Self::Bits(carried)
    }

    /// The demand at every exit of a group fragment, given the consumer's.
    fn exit_demand(&self, demand: &OutputDemand) -> OutputDemand {
        let Self::Bits(carried) = self else {
            return OutputDemand::all();
        };
        let mut exit = demand.clone();
        for (parent, bits) in carried {
            if let Some(mask) = exit.registers.get_mut(parent) {
                *mask = or(mask, bits);
            }
        }
        exit
    }
}

fn repeat_effects(
    fragments: [&Fragment; 3],
    facts: [&KnownBitsAnalysis; 3],
    carried: &CarriedReads,
    demand: &OutputDemand,
) -> RegisterBitEffects {
    let exit = carried.exit_demand(demand);
    let mut effects = RegisterBitEffects::default();
    for (index, (fragment, facts)) in fragments.into_iter().zip(facts).enumerate() {
        let part = register_effects_with_facts(fragment, facts, &exit);
        for read in part.reads {
            merge_read(&mut effects.reads, read.register, read.demanded);
        }
        effects
            .writes
            .extend(part.writes.into_iter().map(|mut write| {
                write.conditional |= index > 0;
                write
            }));
        effects.indexed_access |= part.indexed_access;
        effects
            .opaque_register_effects
            .extend(part.opaque_register_effects);
    }
    effects
}

/// Whether a fault can leave the fragment with some of its effects visible
/// or rolled back: a faulting node, a requirement, or a trap edge.
fn may_observe_fault(fragment: &Fragment) -> bool {
    terminal_fault(fragment) || fragment.nodes.iter().any(node_may_observe_fault)
}

fn node_may_observe_fault(node: &Node) -> bool {
    node.may_fault() || matches!(node, Node::Require { .. })
}

fn terminal_fault(fragment: &Fragment) -> bool {
    fragment.control.edges().is_some_and(|edges| {
        edges
            .successors()
            .iter()
            .any(|edge| matches!(edge.destination(), ControlDestination::Trap(_)))
    })
}

fn check_demand_coverage(fragment: &Fragment) -> Result<(), AnalysisError> {
    let reason = if matches!(
        fragment.control.kind(),
        ControlTransferKind::Repeat | ControlTransferKind::LoopLatch
    ) || fragment
        .instruction_execution_group()
        .is_some_and(|group| group.role() != InstructionExecutionRole::Root)
    {
        "repeat execution requires its root, body and latch"
    } else if fragment.transaction_region.is_some() {
        "transaction checkpoints span multiple fragments"
    } else {
        return check_fragment_context(fragment);
    };
    Err(AnalysisError::UnsupportedDemand { reason })
}

/// What every analysed fragment, alone or in a repeat group, must satisfy.
fn check_fragment_context(fragment: &Fragment) -> Result<(), AnalysisError> {
    let reason = if fragment
        .incompleteness()
        .state()
        .blocks_destructive_transforms()
        || fragment.control.edges().is_some_and(|edges| {
            edges
                .successors()
                .iter()
                .any(|edge| matches!(edge.destination(), ControlDestination::Incomplete(_)))
        }) {
        "the fragment has incomplete semantics"
    } else if fragment.observation_set().has_bindings() {
        "the fragment has external observation bindings"
    } else if fragment.nodes.iter().any(|node| match node {
        Node::ReadReg { reg, .. } | Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } => {
            reg.id.offset.saturating_add(reg.bits) > MAX_BITS
        }
        _ => false,
    }) {
        "a register slice lies outside the parent demand mask"
    } else {
        return Ok(());
    };
    Err(AnalysisError::UnsupportedDemand { reason })
}

/// Whether an opaque register effect may observe the target's prior value.
/// Only a preserved target and an explicit write of an opaque output cannot:
/// an undefined or conservatively clobbered value may be derived from it.
fn opaque_effect_reads(effect: OpaqueRegisterEffectKind) -> bool {
    !matches!(
        effect,
        OpaqueRegisterEffectKind::Preserved | OpaqueRegisterEffectKind::Write { .. }
    )
}

/// The register bits an opaque read observes, in parent coordinates, or
/// `None` for an aggregate target (every register or flag).
fn opaque_read_bits(target: OpaqueRegisterTarget) -> Option<(ParentKey, Limbs)> {
    match target {
        OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => Some((
            parent_key(register.id),
            shl(&full(register.bits), u32::from(register.id.offset)),
        )),
        OpaqueRegisterTarget::Storage(register) => Some((parent_key(register), full(MAX_BITS))),
        _ => None,
    }
}

fn merge_read(reads: &mut Vec<RegisterReadDemand>, register: RegisterDesc, mask: DemandMask) {
    match reads.iter_mut().find(|read| read.register == register) {
        Some(read) => read.demanded.limbs = or(&read.demanded.limbs, &mask.limbs),
        None => reads.push(RegisterReadDemand {
            register,
            demanded: mask,
        }),
    }
}

fn register_effects_with_facts(
    fragment: &Fragment,
    facts: &KnownBitsAnalysis,
    demand: &OutputDemand,
) -> RegisterBitEffects {
    let demanded = demanded_bits_with_facts(fragment, facts, demand);
    let mut effects = RegisterBitEffects::default();
    for node in &fragment.nodes {
        match node {
            Node::ReadReg { dst, reg } => {
                let mask = demanded
                    .get(*dst)
                    .expect("validated fragments define every read");
                merge_read(&mut effects.reads, *reg, mask);
            }
            Node::WriteReg { reg, value, policy }
            | Node::WriteRegCond {
                reg, value, policy, ..
            } => {
                effects.writes.push(RegisterWriteFacts {
                    register: *reg,
                    policy: *policy,
                    conditional: matches!(node, Node::WriteRegCond { .. }),
                    facts: facts
                        .get(*value)
                        .expect("validated fragments define every written value")
                        .clone(),
                });
            }
            Node::IndexedRegisterRead { .. } | Node::IndexedRegisterWrite { .. } => {
                effects.indexed_access = true;
            }
            _ => {
                if let Some(descriptor) = node.intrinsic_descriptor() {
                    effects
                        .opaque_register_effects
                        .extend_from_slice(&descriptor.registers);
                }
            }
        }
    }
    effects
}

fn demanded_bits_with_facts(
    fragment: &Fragment,
    facts: &KnownBitsAnalysis,
    demand: &OutputDemand,
) -> DemandedBitsAnalysis {
    let mut state = State {
        fragment,
        facts,
        masks: vec![None; fragment.value_bits.len()],
        later_reads: BTreeMap::new(),
    };
    for node in &fragment.nodes {
        for output in node.outputs() {
            let width = fragment.bits(output).expect("validated output width");
            state.masks[output.0 as usize] = Some([0; LIMBS]);
            debug_assert!(valid_width(width));
        }
    }

    for value in fragment
        .control_inputs()
        .expect("validated fragments have supported control")
    {
        state.demand_all(value);
    }

    let terminal_fault = terminal_fault(fragment);
    let progressive = fragment.transaction == TransactionModel::Progressive;
    // A canonical prefix can understate progress. Effects past even the
    // first fault site may be observed.
    let mut fault_visible = progressive
        && (terminal_fault
            || (fragment.progress == ProgressModel::CanonicalPrefix
                && fragment.nodes.iter().any(node_may_observe_fault)));
    let mut checkpoint = !progressive && terminal_fault;
    let mut unknown_read = false;
    let first_write = fragment
        .nodes
        .iter()
        .position(|node| matches!(node, Node::WriteReg { .. } | Node::WriteRegCond { .. }));
    for (index, node) in fragment.nodes.iter().enumerate().rev() {
        if node_may_observe_fault(node) {
            if progressive {
                fault_visible = true;
            } else {
                checkpoint = true;
            }
        }
        if matches!(node, Node::Commit) && checkpoint {
            fault_visible = true;
            checkpoint = false;
        }
        // Without a manifest the selector can alias any prior explicit
        // write. The register summary also reports indexed access separately.
        unknown_read |= matches!(node, Node::IndexedRegisterRead { .. });
        if let Some(descriptor) = node.intrinsic_descriptor() {
            for effect in &descriptor.registers {
                if !opaque_effect_reads(effect.effect) {
                    continue;
                }
                match opaque_read_bits(effect.target) {
                    Some((parent, bits)) => {
                        let later = state.later_reads.entry(parent).or_default();
                        *later = or(later, &bits);
                    }
                    None => unknown_read = true,
                }
            }
        }
        state.transfer(
            node,
            demand,
            fault_visible || unknown_read,
            first_write.is_some_and(|first| index > first),
        );
    }

    DemandedBitsAnalysis {
        demanded: state
            .masks
            .iter()
            .enumerate()
            .map(|(index, limbs)| {
                limbs.map(|limbs| DemandMask {
                    width: fragment.value_bits[index],
                    limbs,
                })
            })
            .collect(),
    }
}

struct State<'a> {
    fragment: &'a Fragment,
    facts: &'a KnownBitsAnalysis,
    masks: Vec<Option<Limbs>>,
    /// Read demand in parent coordinates, for earlier writes in this fragment.
    /// This deliberately does not kill at writes: raw fragments do not carry
    /// a register manifest, and writes can be conditional or alias only part of
    /// a register. Per-read masks remain a conservative input summary.
    later_reads: BTreeMap<ParentKey, Limbs>,
}

impl State<'_> {
    fn width(&self, value: ValueId) -> u16 {
        self.fragment.bits(value).expect("validated value width")
    }

    fn demanded(&self, value: ValueId) -> Limbs {
        self.masks
            .get(value.0 as usize)
            .copied()
            .flatten()
            .unwrap_or([0; LIMBS])
    }

    fn demand(&mut self, value: ValueId, mask: Limbs) {
        let width = self.width(value);
        if let Some(Some(slot)) = self.masks.get_mut(value.0 as usize) {
            *slot = or(slot, &masked(width, mask));
        }
    }

    fn demand_all(&mut self, value: ValueId) {
        let width = self.width(value);
        self.demand(value, full(width));
    }

    /// Known bits of `value` that hold for every execution.
    fn known(&self, value: ValueId) -> Option<KnownBits> {
        let facts = self.facts.get(value)?;
        (!facts.may_be_invalid).then_some(facts.known)
    }

    fn known_zero(&self, value: ValueId) -> Limbs {
        self.known(value).map_or([0; LIMBS], |known| {
            limbs_of(|index| known.known_zero_limb(index))
        })
    }

    fn known_one(&self, value: ValueId) -> Limbs {
        self.known(value).map_or([0; LIMBS], |known| {
            limbs_of(|index| known.known_one_limb(index))
        })
    }

    /// A shift/rotate count known to be one constant below `width`.
    fn constant_count(&self, value: ValueId, width: u16) -> Option<u32> {
        let count = self.known(value)?.constant_u16()?;
        (count < width).then_some(u32::from(count))
    }

    fn transfer(&mut self, node: &Node, demand: &OutputDemand, visible: bool, track_reads: bool) {
        match node {
            Node::ReadReg { dst, reg } if track_reads => {
                let mask = self.demanded(*dst);
                if mask != [0; LIMBS] {
                    let parent = self.later_reads.entry(parent_key(reg.id)).or_default();
                    *parent = or(parent, &shl(&mask, u32::from(reg.id.offset)));
                }
                return;
            }
            Node::WriteReg { reg, value, .. } | Node::WriteRegCond { reg, value, .. } => {
                let later = self.later_reads.get(&parent_key(reg.id));
                let mask = if visible {
                    full(reg.bits)
                } else if let Some(later) = later {
                    or(&demand.slice(*reg), &shr(later, u32::from(reg.id.offset)))
                } else {
                    demand.slice(*reg)
                };
                let guard_live = visible || later.is_some() || demand.parent_any(reg.id);
                self.demand(*value, mask);
                if guard_live && let Node::WriteRegCond { cond, .. } = node {
                    // It may affect parent zero-extension even when the
                    // written slice has no demanded value bits.
                    self.demand_all(*cond);
                }
                return;
            }
            _ => {}
        }

        let outputs = node.outputs();
        if !node.is_removable_pure() {
            for input in node.inputs() {
                self.demand_all(input);
            }
            return;
        }
        let dead = outputs
            .iter()
            .all(|output| self.demanded(*output).iter().all(|limb| *limb == 0));
        if dead {
            return;
        }
        if let [dst] = outputs.as_slice()
            && (self.known(*dst).is_some_and(|known| known.is_constant())
                || self.transfer_pure(node, self.demanded(*dst)))
        {
            return;
        }
        for input in node.inputs() {
            self.demand_all(input);
        }
    }

    /// Exact per-operation transfer for a live pure node with one output
    /// demanded at `d`. Returns `false` to fall back to demanding every input
    /// bit.
    fn transfer_pure(&mut self, node: &Node, d: Limbs) -> bool {
        match *node {
            Node::BinOp { op, a, b, bits, .. } => self.transfer_binop(op, a, b, bits, d),
            Node::UnOp { op, a, bits, .. } => self.transfer_unop(op, a, bits, d),
            Node::Convert { kind, a, .. } => {
                let from = self.width(a);
                let mut mask = masked(from, d);
                if kind == ConvertKind::Sext && any_at_or_above(&d, from) {
                    set_bit(&mut mask, from - 1);
                }
                self.demand(a, mask);
                true
            }
            Node::Select {
                cond,
                if_true,
                if_false,
                ..
            } => {
                match self.known(cond).and_then(|known| known.constant_u16()) {
                    Some(1) => self.demand(if_true, d),
                    Some(_) => self.demand(if_false, d),
                    None => {
                        if !(self.facts.same_value(if_true, if_false)
                            && self.known(cond).is_some()
                            && self.known(if_true).is_some()
                            && self.known(if_false).is_some())
                        {
                            self.demand_all(cond);
                        }
                        self.demand(if_true, d);
                        self.demand(if_false, d);
                    }
                }
                true
            }
            Node::ExtractElement {
                vector,
                lane,
                element_bits,
                ..
            } => {
                let offset = lane.saturating_mul(u32::from(element_bits));
                self.demand(vector, shl(&d, offset));
                true
            }
            Node::InsertElement {
                vector,
                element,
                lane,
                total_bits,
                ..
            } => {
                let element_bits = self.width(element);
                let offset = lane.saturating_mul(u32::from(element_bits));
                let lane_mask = shl(&full(element_bits), offset);
                self.demand(vector, masked(total_bits, and(&d, &not(&lane_mask))));
                self.demand(element, shr(&and(&d, &lane_mask), offset));
                true
            }
            _ => false,
        }
    }

    fn transfer_binop(&mut self, op: BinOp, a: ValueId, b: ValueId, bits: u16, d: Limbs) -> bool {
        match op {
            BinOp::And => {
                self.demand(a, and(&d, &not(&self.known_zero(b))));
                self.demand(b, and(&d, &not(&self.known_zero(a))));
            }
            BinOp::Or => {
                self.demand(a, and(&d, &not(&self.known_one(b))));
                self.demand(b, and(&d, &not(&self.known_one(a))));
            }
            // a & !b: a bit of `a` is irrelevant where `b` is known one.
            BinOp::AndNot => {
                self.demand(a, and(&d, &not(&self.known_one(b))));
                self.demand(b, and(&d, &not(&self.known_zero(a))));
            }
            // a | !b: a bit of `a` is irrelevant where `b` is known zero.
            BinOp::OrNot => {
                self.demand(a, and(&d, &not(&self.known_zero(b))));
                self.demand(b, and(&d, &not(&self.known_one(a))));
            }
            BinOp::Xor | BinOp::Xnor => {
                self.demand(a, d);
                self.demand(b, d);
            }
            // Bit i of a sum, difference, or truncated product depends only
            // on bits 0..=i of either operand.
            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                let low = low_through_highest(&d);
                self.demand(a, low);
                self.demand(b, low);
            }
            BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror => {
                // The count decides validity as well as the result.
                self.demand_all(b);
                let source = match (op, self.constant_count(b, bits)) {
                    (BinOp::Shl, Some(count)) => shr(&d, count),
                    (BinOp::LShr, Some(count)) => masked(bits, shl(&d, count)),
                    (BinOp::AShr, Some(count)) => {
                        let mut mask = masked(bits, shl(&d, count));
                        // Result bits at or above `bits - count` copy the sign.
                        if count > 0 && any_at_or_above(&d, bits - count as u16) {
                            set_bit(&mut mask, bits - 1);
                        }
                        mask
                    }
                    (BinOp::Rol, Some(count)) => rotate_right(&d, bits, count),
                    (BinOp::Ror, Some(count)) => rotate_left(&d, bits, count),
                    (BinOp::Shl | BinOp::LShr | BinOp::AShr, None) => {
                        match self
                            .facts
                            .get(b)
                            .filter(|facts| !facts.may_be_invalid)
                            .and_then(|facts| facts.in_range_shift_counts(bits))
                        {
                            Some((min, max)) if min != 0 || max != bits - 1 => {
                                shift_window(op, &d, bits, min, max)
                            }
                            _ if op == BinOp::Shl => low_through_highest(&d),
                            _ => high_from_lowest(&d, bits),
                        }
                    }
                    _ => full(bits),
                };
                self.demand(a, source);
            }
            _ => return false,
        }
        true
    }

    fn transfer_unop(&mut self, op: UnOp, a: ValueId, bits: u16, d: Limbs) -> bool {
        let mask = match op {
            UnOp::Not => d,
            UnOp::Neg => low_through_highest(&d),
            UnOp::BitReverse => reverse(&d, bits),
            UnOp::Bswap if bits.is_multiple_of(8) => byte_swap(&d, bits),
            _ => return false,
        };
        self.demand(a, mask);
        true
    }
}

// ───────────────────────── fixed-width mask helpers ─────────────────────────

fn valid_width(width: u16) -> bool {
    (1..=MAX_BITS).contains(&width)
}

fn limb_count(width: u16) -> usize {
    usize::from(width).div_ceil(64)
}

fn from_slice(limbs: &[u64]) -> Limbs {
    let mut out = [0; LIMBS];
    for (slot, limb) in out.iter_mut().zip(limbs) {
        *slot = *limb;
    }
    out
}

fn limbs_of(mut limb: impl FnMut(usize) -> Option<u64>) -> Limbs {
    let mut out = [0; LIMBS];
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = limb(index).unwrap_or(0);
    }
    out
}

fn full(width: u16) -> Limbs {
    limbs_of(|index| {
        let bits = usize::from(width).saturating_sub(index * 64).min(64);
        Some(u64::MAX.checked_shr((64 - bits) as u32).unwrap_or(0))
    })
}

fn masked(width: u16, limbs: Limbs) -> Limbs {
    and(&limbs, &full(width))
}

fn get_bit(limbs: &Limbs, bit: u16) -> bool {
    let bit = usize::from(bit);
    bit < MAX_BITS as usize && limbs[bit / 64] & (1 << (bit % 64)) != 0
}

fn set_bit(limbs: &mut Limbs, bit: u16) {
    let bit = usize::from(bit);
    if bit < MAX_BITS as usize {
        limbs[bit / 64] |= 1 << (bit % 64);
    }
}

fn and(a: &Limbs, b: &Limbs) -> Limbs {
    std::array::from_fn(|index| a[index] & b[index])
}

fn or(a: &Limbs, b: &Limbs) -> Limbs {
    std::array::from_fn(|index| a[index] | b[index])
}

fn not(a: &Limbs) -> Limbs {
    std::array::from_fn(|index| !a[index])
}

/// Shift toward higher bit positions, dropping bits outside the mask.
fn shl(a: &Limbs, count: u32) -> Limbs {
    let words = (count / 64) as usize;
    let bits = count % 64;
    std::array::from_fn(|index| {
        index.checked_sub(words).map_or(0, |src| {
            (a[src] << bits)
                | src
                    .checked_sub(1)
                    .map_or(0, |prev| a[prev].checked_shr(64 - bits).unwrap_or(0))
        })
    })
}

/// Shift toward lower bit positions.
fn shr(a: &Limbs, count: u32) -> Limbs {
    let words = (count / 64) as usize;
    let bits = count % 64;
    std::array::from_fn(|index| {
        let src = index + words;
        (a.get(src).copied().unwrap_or(0) >> bits)
            | a.get(src + 1)
                .copied()
                .unwrap_or(0)
                .checked_shl(64 - bits)
                .unwrap_or(0)
    })
}

/// Union the dependencies of all shifts in an inclusive count interval,
/// doubling the covered interval at each step rather than enumerating shifts.
fn shift_window(op: BinOp, demand: &Limbs, width: u16, min: u16, max: u16) -> Limbs {
    let shift = if op == BinOp::Shl { shr } else { shl };
    let mut source = shift(demand, u32::from(min));
    let mut remaining = u32::from(max - min);
    let mut step = 1;
    while remaining > 0 {
        let extra = step.min(remaining);
        source = or(&source, &shift(&source, extra));
        remaining -= extra;
        step *= 2;
    }
    if op == BinOp::AShr && any_at_or_above(demand, width - max) {
        set_bit(&mut source, width - 1);
    }
    masked(width, source)
}

fn rotate_left(a: &Limbs, width: u16, count: u32) -> Limbs {
    let width = u32::from(width);
    let mut out = [0; LIMBS];
    for bit in 0..width {
        if get_bit(a, bit as u16) {
            set_bit(&mut out, ((bit + count) % width) as u16);
        }
    }
    out
}

fn rotate_right(a: &Limbs, width: u16, count: u32) -> Limbs {
    rotate_left(a, width, u32::from(width) - count % u32::from(width))
}

fn reverse(a: &Limbs, width: u16) -> Limbs {
    let mut out = [0; LIMBS];
    for bit in 0..width {
        if get_bit(a, bit) {
            set_bit(&mut out, width - 1 - bit);
        }
    }
    out
}

fn byte_swap(a: &Limbs, width: u16) -> Limbs {
    let bytes = width / 8;
    let mut out = [0; LIMBS];
    for bit in 0..width {
        if get_bit(a, bit) {
            let (byte, within) = (bit / 8, bit % 8);
            set_bit(&mut out, (bytes - 1 - byte) * 8 + within);
        }
    }
    out
}

fn highest(a: &Limbs) -> Option<u16> {
    a.iter()
        .rposition(|&limb| limb != 0)
        .map(|index| (index * 64) as u16 + 63 - a[index].leading_zeros() as u16)
}

fn lowest(a: &Limbs) -> Option<u16> {
    a.iter()
        .position(|&limb| limb != 0)
        .map(|index| (index * 64) as u16 + a[index].trailing_zeros() as u16)
}

/// Bits `0..=highest(a)`.
fn low_through_highest(a: &Limbs) -> Limbs {
    highest(a).map_or([0; LIMBS], |top| full(top + 1))
}

/// Bits `lowest(a)..width`.
fn high_from_lowest(a: &Limbs, width: u16) -> Limbs {
    lowest(a).map_or([0; LIMBS], |bottom| and(&full(width), &not(&full(bottom))))
}

fn any_at_or_above(a: &Limbs, bit: u16) -> bool {
    highest(a).is_some_and(|highest| highest >= bit)
}

#[cfg(test)]
mod tests {
    use crate::ir::{Fragment, Node, RtlEmitter};
    use architectura_core::{
        BinOp, CmpOp, ControlEffect, IrEmitter, ProgressModel, RegisterDesc, RegisterId,
        RegisterRole, RegisterWritePolicy, TransactionModel, UnOp,
    };

    use super::{analyze_demanded_bits, register_bit_effects, OutputDemand};

    fn gpr(cid: u32, bits: u16) -> RegisterDesc {
        RegisterDesc {
            id: RegisterId {
                cid,
                arch: 0,
                offset: 0,
                role: RegisterRole::Physical,
            },
            bits,
        }
    }

    fn flag(cid: u32) -> RegisterDesc {
        RegisterDesc {
            id: RegisterId {
                cid,
                arch: 0,
                offset: 0,
                role: RegisterRole::Flag,
            },
            bits: 1,
        }
    }

    fn fragment(emit: impl FnOnce(&mut RtlEmitter)) -> Fragment {
        let mut emitter = RtlEmitter::new();
        emit(&mut emitter);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    fn read_demand(fragment: &Fragment, demand: &OutputDemand) -> Vec<(u32, Vec<u64>)> {
        register_bit_effects(fragment, demand)
            .unwrap()
            .reads
            .iter()
            .map(|read| (read.register.id.cid, read.demanded.limbs().to_vec()))
            .collect()
    }

    #[test]
    fn a_flag_and_a_register_with_the_same_id_are_demanded_separately() {
        // x86 `CF` is flag 1 and `RCX` is physical register 1: dropping the
        // flag must leave the register demanded.
        let fragment = fragment(|e| {
            let rcx = e.reg(gpr(1, 64));
            let rdx = e.reg(gpr(2, 64));
            let sum = e.binop(BinOp::Add, rcx, rdx, 64);
            e.write_reg(gpr(1, 64), sum);
            let carry = e.compare(CmpOp::ULt, sum, rcx);
            e.write_reg(flag(1), carry);
        });
        let mut no_carry = OutputDemand::all();
        no_carry.drop_register(flag(1).id);
        assert_eq!(no_carry.register_mask(gpr(1, 64).id), None);
        assert_eq!(
            read_demand(&fragment, &no_carry),
            vec![(1, vec![u64::MAX]), (2, vec![u64::MAX])]
        );
        let mut no_rcx = OutputDemand::all();
        no_rcx.drop_register(gpr(1, 64).id);
        assert_eq!(
            read_demand(&fragment, &no_rcx),
            vec![(1, vec![u64::MAX]), (2, vec![u64::MAX])],
            "CF still needs the whole sum"
        );
    }

    #[test]
    fn masked_shift_count_demands_only_the_masked_bits() {
        let fragment = fragment(|e| {
            let value = e.reg(gpr(0, 64));
            let count = e.reg(gpr(1, 64));
            let mask = e.imm(63, 64);
            let masked = e.binop(BinOp::And, count, mask, 64);
            let shifted = e.binop(BinOp::Shl, value, masked, 64);
            e.write_reg(gpr(0, 64), shifted);
        });
        assert_eq!(
            read_demand(&fragment, &OutputDemand::all()),
            [(0, vec![u64::MAX]), (1, vec![63])]
        );
    }

    #[test]
    fn output_demand_narrows_through_add_and_constant_shift() {
        // rax = (rbx + rcx) >> 8; only rax[7:0] is observed afterwards.
        let fragment = fragment(|e| {
            let b = e.reg(gpr(3, 64));
            let c = e.reg(gpr(1, 64));
            let sum = e.binop(BinOp::Add, b, c, 64);
            let eight = e.imm(8, 64);
            let shifted = e.binop(BinOp::LShr, sum, eight, 64);
            e.write_reg(gpr(0, 64), shifted);
        });
        let mut demand = OutputDemand::all();
        demand.set_register(gpr(0, 64).id, &[0xff]);
        assert_eq!(
            read_demand(&fragment, &demand),
            [(3, vec![0xffff]), (1, vec![0xffff])]
        );
    }

    #[test]
    fn dropped_flags_make_their_computation_dead() {
        // A bt-like form: CF = (rax >> (rbx & 63)) & 1.
        let fragment = fragment(|e| {
            let value = e.reg(gpr(0, 64));
            let index = e.reg(gpr(3, 64));
            let mask = e.imm(63, 64);
            let index = e.binop(BinOp::And, index, mask, 64);
            let shifted = e.binop(BinOp::LShr, value, index, 64);
            let bit = e.trunc(shifted, 1);
            e.write_reg(flag(1), bit);
        });
        assert_eq!(
            read_demand(&fragment, &OutputDemand::all()),
            [(0, vec![u64::MAX]), (3, vec![63])]
        );
        let mut demand = OutputDemand::all();
        demand.drop_register(flag(1).id);
        assert_eq!(
            read_demand(&fragment, &demand),
            [(0, vec![0]), (3, vec![0])]
        );
    }

    #[test]
    fn known_select_condition_demands_only_the_taken_arm() {
        let fragment = fragment(|e| {
            let a = e.reg(gpr(0, 64));
            let b = e.reg(gpr(3, 64));
            let five = e.imm(5, 64);
            let sixty_four = e.imm(64, 64);
            let in_range = e.compare(architectura_core::CmpOp::ULt, five, sixty_four);
            let chosen = e.select(in_range, a, b);
            e.write_reg(gpr(2, 64), chosen);
        });
        assert_eq!(
            read_demand(&fragment, &OutputDemand::all()),
            [(0, vec![u64::MAX]), (3, vec![0])]
        );
    }

    #[test]
    fn sign_extension_and_not_carry_demand_to_the_sign_bit() {
        let fragment = fragment(|e| {
            let byte = e.reg(gpr(0, 8));
            let inverted = e.unop(UnOp::Not, byte, 8);
            let wide = e.sext(inverted, 64);
            e.write_reg(gpr(2, 64), wide);
        });
        let mut demand = OutputDemand::all();
        demand.set_register(gpr(2, 64).id, &[1 << 40]);
        assert_eq!(read_demand(&fragment, &demand), [(0, vec![0x80])]);
    }

    #[test]
    fn effects_and_conditional_write_predicates_stay_fully_demanded() {
        let fragment = fragment(|e| {
            let value = e.reg(gpr(0, 64));
            let predicate = e.reg(gpr(1, 64));
            let predicate = e.trunc(predicate, 1);
            let low = e.trunc(value, 32);
            e.write_reg_cond_with_policy(
                gpr(2, 32),
                low,
                predicate,
                architectura_core::RegisterWritePolicy::ZeroUpper,
            );
        });
        // The value's demand follows the slice; the predicate is demanded
        // because it decides the parent's zero-extension too.
        let mut demand = OutputDemand::all();
        demand.set_register(gpr(2, 64).id, &[0xffff_0000_0000_0000]);
        assert_eq!(
            read_demand(&fragment, &demand),
            [(0, vec![0]), (1, vec![1])]
        );
        demand.drop_register(gpr(2, 64).id);
        assert_eq!(
            read_demand(&fragment, &demand),
            [(0, vec![0]), (1, vec![0])]
        );
    }

    #[test]
    fn later_wide_read_demands_earlier_partial_write_even_when_parent_is_dead_at_exit() {
        let mut high_byte = gpr(2, 8);
        high_byte.id.offset = 8;
        let f = fragment(|e| {
            let value = e.reg(gpr(0, 8));
            let cond = e.reg(flag(1));
            e.write_reg_cond_with_policy(high_byte, value, cond, RegisterWritePolicy::Merge);
            let parent = e.reg(gpr(2, 64));
            e.write_reg(gpr(3, 64), parent);
        });
        let mut demand = OutputDemand::all();
        demand.drop_register(high_byte.id);
        demand.set_register(gpr(3, 64).id, &[1 << 11]);
        let effects = register_bit_effects(&f, &demand).unwrap();
        assert_eq!(effects.writes[0].policy, RegisterWritePolicy::Merge);
        assert_eq!(
            read_demand(&f, &demand),
            [(0, vec![1 << 3]), (1, vec![1]), (2, vec![1 << 11])]
        );
    }

    #[test]
    fn opaque_register_reads_demand_earlier_writes_and_are_reported() {
        use architectura_core::{
            OpaqueIntrinsic, OpaqueRegisterEffect, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
        };

        let rcx = gpr(1, 64);
        let with_effect = |target, effect| {
            let mut descriptor =
                OpaqueIntrinsic::legacy_effect("probe", 0, &[rcx.id, flag(1).id], false);
            descriptor.registers = vec![OpaqueRegisterEffect { target, effect }];
            fragment(|e| {
                let rdx = e.reg(gpr(2, 64));
                e.write_reg(rcx, rdx);
                e.opaque_intrinsic(descriptor, &[]);
            })
        };
        let mut no_rcx = OutputDemand::all();
        no_rcx.drop_register(rcx.id);
        let demanded = vec![(2, vec![u64::MAX])];
        let dead = vec![(2, vec![0])];
        for (target, effect, expected) in [
            (
                OpaqueRegisterTarget::Storage(rcx.id),
                OpaqueRegisterEffectKind::ConservativeClobber,
                &demanded,
            ),
            (
                OpaqueRegisterTarget::Slice(rcx),
                OpaqueRegisterEffectKind::Read,
                &demanded,
            ),
            (
                OpaqueRegisterTarget::Slice(gpr(1, 8)),
                OpaqueRegisterEffectKind::Undefined,
                &vec![(2, vec![0xff])],
            ),
            (
                OpaqueRegisterTarget::AllFlags,
                OpaqueRegisterEffectKind::Read,
                &demanded,
            ),
            (
                OpaqueRegisterTarget::Slice(rcx),
                OpaqueRegisterEffectKind::Preserved,
                &dead,
            ),
            (
                OpaqueRegisterTarget::Slice(gpr(2, 64)),
                OpaqueRegisterEffectKind::Read,
                &dead,
            ),
        ] {
            let f = with_effect(target, effect);
            assert_eq!(&read_demand(&f, &no_rcx), expected, "{target:?} {effect:?}");
            assert_eq!(
                register_bit_effects(&f, &no_rcx)
                    .unwrap()
                    .opaque_register_effects,
                [OpaqueRegisterEffect { target, effect }]
            );
        }
    }

    #[test]
    fn a_grouped_root_without_repeat_control_is_a_standalone_instruction() {
        let mut emitter = RtlEmitter::new();
        emitter
            .set_instruction_execution_root(architectura_core::InstructionExecutionGroupId::new(3));
        let rdx = emitter.reg(gpr(2, 64));
        emitter.write_reg(gpr(1, 64), rdx);
        let f = emitter.finish_legacy(ControlEffect::FallThrough);
        assert!(f.instruction_execution_group().is_some());
        assert_eq!(read_demand(&f, &OutputDemand::all()), [(2, vec![u64::MAX])]);
    }

    #[test]
    fn fault_observes_progressive_writes_or_the_latest_restartable_checkpoint() {
        use architectura_core::{FaultClass, FaultKind, FaultTrigger};

        let fault = FaultKind::new("test", FaultTrigger::Undefined, FaultClass::Fault);
        let mut demand = OutputDemand::all();
        for cid in 3..6 {
            demand.drop_register(gpr(cid, 8).id);
        }
        for (transaction, checkpoint, progress, [a, b, c]) in [
            (
                TransactionModel::Restartable,
                false,
                ProgressModel::Exact,
                [0, 0, 0],
            ),
            (
                TransactionModel::Restartable,
                true,
                ProgressModel::Exact,
                [255, 0, 0],
            ),
            (
                TransactionModel::PermittedMemorySubset,
                true,
                ProgressModel::Exact,
                [255, 0, 0],
            ),
            (
                TransactionModel::Progressive,
                false,
                ProgressModel::Exact,
                [255, 255, 0],
            ),
            (
                TransactionModel::Progressive,
                false,
                ProgressModel::CanonicalPrefix,
                [255, 255, 255],
            ),
        ] {
            let f = fragment(|e| {
                e.set_transaction_model(transaction);
                e.set_progress_model(progress);
                let a = e.reg(gpr(0, 8));
                let b = e.reg(gpr(1, 8));
                let c = e.reg(gpr(2, 8));
                e.write_reg(gpr(3, 8), a);
                if checkpoint {
                    e.commit_effects();
                }
                e.write_reg(gpr(4, 8), b);
                let cond = e.reg(flag(6));
                e.trap_if(cond, fault);
                e.write_reg(gpr(5, 8), c);
            });
            assert_eq!(
                read_demand(&f, &demand),
                [(0, vec![a]), (1, vec![b]), (2, vec![c]), (6, vec![1])],
                "{transaction:?} {checkpoint} {progress:?}"
            );
        }
    }

    #[test]
    fn a_bounded_variable_shift_propagates_range_and_demands_only_its_source_window() {
        use architectura_core::{ChoiceDomain, ChoiceKind, ChoiceScope, ChoiceTemplate};

        let f = fragment(|e| {
            let source = e.reg(gpr(0, 128));
            let min = e.imm(64, 128);
            let source = e.binop(BinOp::Or, source, min, 128);
            let count = e.choice(
                ChoiceTemplate::new(
                    ChoiceKind::Unspecified,
                    ChoiceScope::ProducedValue,
                    None,
                    ChoiceDomain::UnsignedRange {
                        min: &[2],
                        max: &[5],
                    },
                )
                .resolve(128),
            );
            let value = e.binop(BinOp::LShr, source, count, 128);
            e.write_reg(gpr(1, 128), value);
        });
        let mut demand = OutputDemand::all();
        // Result bit 62 comes from source bits 64..=67. Result bit 2
        // comes from bits 4..=7, but the OR forces source bit 6.
        demand.set_register(gpr(1, 128).id, &[(1 << 62) | (1 << 2)]);
        let effects = register_bit_effects(&f, &demand).unwrap();
        let facts = &effects.writes[0].facts;
        assert!(facts.choice_dependent);
        assert!(!facts.may_be_invalid);
        assert_eq!(facts.known.known_zero_limb(1), Some(0xc000_0000_0000_0000));
        assert_eq!(facts.unsigned_range.unwrap().minimum_limbs(), &[2, 0]);
        assert_eq!(effects.reads[0].demanded.limbs(), &[0xb0, 0xf]);
    }

    #[test]
    fn shift_window_matches_concrete_bit_dependencies_including_arithmetic_sign_fill() {
        use super::{from_slice, shift_window};

        let width = 5_u16;
        for op in [BinOp::Shl, BinOp::LShr, BinOp::AShr] {
            for min in 0..width {
                for max in min..width {
                    for demand in 1..(1_u64 << width) {
                        let mut expected = 0;
                        for count in min..=max {
                            for dst in (0..width).filter(|&bit| demand & (1 << bit) != 0) {
                                let src = match op {
                                    BinOp::Shl => dst.checked_sub(count),
                                    BinOp::LShr => (dst + count < width).then_some(dst + count),
                                    BinOp::AShr => Some((dst + count).min(width - 1)),
                                    _ => unreachable!(),
                                };
                                if let Some(src) = src {
                                    expected |= 1 << src;
                                }
                            }
                        }
                        assert_eq!(
                            shift_window(op, &from_slice(&[demand]), width, min, max),
                            from_slice(&[expected]),
                            "{op:?} {min}..={max} demand={demand:#b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn write_facts_report_known_result_bits() {
        let fragment = fragment(|e| {
            let value = e.reg(gpr(3, 64));
            let count = e.unop(UnOp::Popcnt, value, 64);
            e.write_reg(gpr(0, 64), count);
        });
        let effects = register_bit_effects(&fragment, &OutputDemand::all()).unwrap();
        let facts = &effects.writes[0].facts;
        assert_eq!(facts.known.known_zero_limb(0), Some(!0x7f));
        let range = facts.unsigned_range.unwrap();
        assert_eq!(
            (range.minimum_limbs(), range.maximum_limbs()),
            (&[0][..], &[64][..])
        );
    }

    #[test]
    fn every_defined_value_has_a_mask() {
        let fragment = fragment(|e| {
            let value = e.reg(gpr(0, 16));
            let _dead = e.unop(UnOp::Bswap, value, 16);
            e.write_reg(gpr(1, 16), value);
        });
        let analysis = analyze_demanded_bits(&fragment, &OutputDemand::all()).unwrap();
        let defined = fragment
            .nodes
            .iter()
            .flat_map(Node::outputs)
            .collect::<Vec<_>>();
        for value in defined {
            assert!(analysis.get(value).is_some());
        }
        let dead = analysis.iter().filter(|(_, mask)| mask.is_empty()).count();
        assert_eq!(dead, 1);
    }

    #[test]
    fn select_with_same_value_arms_drops_condition_demand_when_valid() {
        let valid = fragment(|e| {
            let cond = e.reg(flag(0));
            let first = e.reg(gpr(1, 64));
            let second = e.reg(gpr(1, 64));
            let left = e.extract_element(first, 0, 16);
            let right = e.extract_element(second, 0, 16);
            let selected = e.select(cond, left, right);
            e.write_reg(gpr(2, 16), selected);
        });
        let effects = register_bit_effects(&valid, &OutputDemand::all()).unwrap();
        let cond_read = effects
            .reads
            .iter()
            .find(|read| read.register == flag(0))
            .unwrap();
        assert!(cond_read.demanded.is_empty());
        let gpr_read = effects
            .reads
            .iter()
            .find(|read| read.register == gpr(1, 64))
            .unwrap();
        assert_eq!(gpr_read.demanded.limbs(), &[0xffff]);

        let invalid = fragment(|e| {
            let dividend = e.reg(gpr(3, 8));
            let divisor = e.reg(gpr(4, 8));
            let quotient = e.binop(BinOp::UDiv, dividend, divisor, 8);
            let zero = e.imm(0, 8);
            let cond = e.compare(CmpOp::Eq, quotient, zero);
            let first = e.reg(gpr(1, 64));
            let second = e.reg(gpr(1, 64));
            let left = e.extract_element(first, 0, 16);
            let right = e.extract_element(second, 0, 16);
            let selected = e.select(cond, left, right);
            e.write_reg(gpr(2, 16), selected);
        });
        let invalid_effects = register_bit_effects(&invalid, &OutputDemand::all()).unwrap();
        for reg in [gpr(3, 8), gpr(4, 8)] {
            let read = invalid_effects
                .reads
                .iter()
                .find(|read| read.register == reg)
                .unwrap();
            assert_eq!(read.demanded.limbs(), &[0xff], "{reg:?} must stay demanded");
        }
    }
}
