use std::collections::BTreeMap;

use architectura_core::{
    AtomicOp, BinOp, ChoiceKind, ChoiceRequest, ChoiceScope, ChoiceSpec, CmpOp, ControlDestination,
    ControlGuard, ControlLinkValue, ControlTarget, ControlTransferInner, FaultKind, FenceRequest,
    FpOp, IndexedRegisterBank, MayFaultPolicy, MemoryAccessRequest, MemoryEventContract,
    ProgressModel, RegisterDesc, RegisterId, RegisterWritePolicy, SemanticControl,
    TransactionModel, UnOp,
};
use smallvec::{smallvec, SmallVec};

/// A typed SSA value allocated by [`crate::ir::RtlEmitter`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ValueId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
/// Stable identity of an ordered instruction event.  The historical `NodeId`
/// name remains the storage-level spelling; [`crate::ir::EventId`] is its public
/// event-model alias.
pub struct NodeId(pub u32);

/// Identifies adjacent fragments that share one architectural transaction.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TransactionRegionId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ConvertKind {
    Zext,
    Sext,
    Trunc,
}

/// The operation and signedness of a typed unary floating-point request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpUnaryKind {
    Unary(architectura_core::FpUnOp),
    Convert,
    ToInteger { signed: bool },
    FromInteger { signed: bool },
}

/// One ordered semantic node. Pure definitions and observable effects share one
/// sequence so loads, faults, atomics, and register writes cannot be reordered by
/// accident.
///
/// Variable-sized semantic payloads are indirect so the hot `Node` value stays
/// compact in `Vec<Node>`. A future fragment-local arena can replace these
/// ownership indirections without changing the semantic node model.
#[derive(Clone, Debug)]
pub enum Node {
    Const {
        dst: ValueId,
        value: u64,
    },
    WideConst {
        dst: ValueId,
        limbs: Vec<u64>,
        bits: u16,
    },
    /// Stable conservative/opaque value used by backend construction and
    /// incomplete summaries. This is not an architectural choice.
    OpaqueValue {
        dst: ValueId,
    },
    /// One stable architectural choice value. Distinct `dst` identities are
    /// distinct observations unless the request carries a correlation key.
    Choice {
        dst: ValueId,
        spec: Box<ChoiceSpec>,
    },
    ReadReg {
        dst: ValueId,
        reg: RegisterDesc,
    },
    BinOp {
        dst: ValueId,
        op: BinOp,
        a: ValueId,
        b: ValueId,
        bits: u16,
    },
    UnOp {
        dst: ValueId,
        op: UnOp,
        a: ValueId,
        bits: u16,
    },
    Compare {
        dst: ValueId,
        op: CmpOp,
        a: ValueId,
        b: ValueId,
    },
    Convert {
        dst: ValueId,
        kind: ConvertKind,
        a: ValueId,
        to_bits: u16,
    },
    Select {
        dst: ValueId,
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },
    /// Extract one fixed-width lane from a packed bitvector. Lane zero is the
    /// least-significant `element_bits` bits.
    ExtractElement {
        dst: ValueId,
        vector: ValueId,
        lane: u32,
        element_bits: u16,
    },
    /// Replace one fixed-width lane in a packed bitvector. The element width is
    /// carried by `element`; `total_bits` pins the packed result contract.
    InsertElement {
        dst: ValueId,
        vector: ValueId,
        element: ValueId,
        lane: u32,
        total_bits: u16,
    },

    Load {
        dst: ValueId,
        addr: ValueId,
        request: Box<MemoryAccessRequest>,
    },
    LoadCond {
        dst: ValueId,
        addr: ValueId,
        cond: ValueId,
        request: Box<MemoryAccessRequest>,
    },
    /// Access faults are returned as data; the instruction continues.
    LoadTry {
        dst: ValueId,
        fault: ValueId,
        addr: ValueId,
        cond: ValueId,
        request: Box<MemoryAccessRequest>,
    },
    Store {
        addr: ValueId,
        value: ValueId,
        request: Box<MemoryAccessRequest>,
    },
    StoreCond {
        addr: ValueId,
        value: ValueId,
        cond: ValueId,
        request: Box<MemoryAccessRequest>,
    },
    /// Write-permission probe: faults exactly like a store of
    /// `request.data_width_bits` at `addr` but transfers no data and changes
    /// no memory. With `cond` the probe is guarded by `request.guard`.
    ProbeWrite {
        addr: ValueId,
        cond: Option<ValueId>,
        request: Box<MemoryAccessRequest>,
    },
    WriteReg {
        reg: RegisterDesc,
        value: ValueId,
        policy: RegisterWritePolicy,
    },
    /// Commit the complete register update only on the true predicate side.
    WriteRegCond {
        reg: RegisterDesc,
        value: ValueId,
        cond: ValueId,
        policy: RegisterWritePolicy,
    },
    /// Typed identity and selector dependency for the following exact
    /// select-tree indexed-register gather expansion.
    IndexedRegisterRead {
        bank: IndexedRegisterBank,
        index: ValueId,
    },
    /// Typed identity, selector, and data dependency for the following exact
    /// per-member indexed-register scatter expansion.
    IndexedRegisterWrite {
        bank: IndexedRegisterBank,
        index: ValueId,
        value: ValueId,
    },

    /// One ordered evaluator request, retaining both widths and rounding.
    /// These requests remain present when their result is unused: evaluator
    /// refusal and dynamic rounding are observable during concrete replay.
    FpUnary {
        dst: ValueId,
        status: Option<ValueId>,
        kind: FpUnaryKind,
        value: ValueId,
        from_bits: u16,
        to_bits: u16,
        round: Option<architectura_core::RoundMode>,
        round_source: Option<architectura_core::vm::RoundSrc>,
        control: Option<(ValueId, u16)>,
    },
    FpCompare {
        dst: ValueId,
        status: Option<ValueId>,
        pred: architectura_core::FpCmp,
        a: ValueId,
        b: ValueId,
        bits: u16,
    },
    FpBinOp {
        dst: ValueId,
        op: FpOp,
        a: ValueId,
        b: ValueId,
        bits: u16,
    },
    /// One binary FP evaluation with a separate 32-bit neutral IEEE status.
    FpBinOpStatus {
        dst: ValueId,
        status: ValueId,
        op: FpOp,
        a: ValueId,
        b: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
        round_source: Option<architectura_core::vm::RoundSrc>,
        control: Option<(ValueId, u16)>,
    },
    /// One fused multiply-add, rounded once. A named control snapshot is an
    /// explicit SSA dependency when its declared register width is known.
    FpFma {
        dst: ValueId,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
        round_source: Option<architectura_core::vm::RoundSrc>,
        control: Option<(ValueId, u16)>,
    },
    /// One fused rounding, with a second 32-bit neutral IEEE exception result.
    /// Architectural sticky flags and traps are applied separately by programs.
    FpFmaStatus {
        dst: ValueId,
        status: ValueId,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        bits: u16,
        round: architectura_core::RoundMode,
        round_source: Option<architectura_core::vm::RoundSrc>,
        control: Option<(ValueId, u16)>,
    },
    Intrinsic {
        execution: architectura_core::OpaqueExecutionId,
        descriptor: Box<architectura_core::OpaqueIntrinsic>,
        dst: Option<ValueId>,
        args: Box<[ValueId]>,
    },
    IntrinsicMulti {
        execution: architectura_core::OpaqueExecutionId,
        descriptor: Box<architectura_core::OpaqueIntrinsic>,
        dsts: Box<[ValueId]>,
        args: Box<[ValueId]>,
    },
    AtomicRmw {
        dst: ValueId,
        op: AtomicOp,
        addr: ValueId,
        value: ValueId,
        event: Box<MemoryEventContract<ValueId>>,
    },
    AtomicCmpxchg {
        old: ValueId,
        ok: ValueId,
        addr: ValueId,
        expected: ValueId,
        desired: ValueId,
        event: Box<MemoryEventContract<ValueId>>,
    },
    LoadExcl {
        dst: ValueId,
        addr: ValueId,
        event: Box<MemoryEventContract<ValueId>>,
    },
    StoreExcl {
        dst: ValueId,
        addr: ValueId,
        value: ValueId,
        event: Box<MemoryEventContract<ValueId>>,
    },
    Fence {
        request: FenceRequest,
    },
    /// Local monitor state change; neither a byte access nor a fence.
    ClearReservation {
        reservation: architectura_core::ReservationId,
    },
    /// Architectural visibility checkpoint. Unlike `Fence`, this controls what
    /// a later exceptional edge observes and says nothing about memory ordering.
    Commit,
    Fault {
        kind: FaultKind,
    },
    TrapIf {
        cond: ValueId,
        kind: FaultKind,
        /// The architectural error code the fault delivers (x86
        /// `#GP(selector)`), when it was raised with one.
        error_code: Option<ValueId>,
    },
    /// Explicit modeled-domain assumption (`IrEmitter::require`). Execution
    /// continues iff the 1-bit `pred` is set; a false predicate ends the
    /// behavior as *outside the modeled domain*, naming `reason`. It is not an
    /// architectural fault: no CPU exception is delivered and no effect after
    /// it is observable on the stopped path. Optimizers keep it like a guarded
    /// fault (removable only when `pred` is proven true).
    Require {
        pred: ValueId,
        reason: &'static str,
    },
}

impl Node {
    pub(crate) fn aarch64_load_fault_destinations(
        &self,
    ) -> Option<architectura_core::Aarch64StructuredLoadDestinations> {
        match self {
            Self::Load { request, .. } => request.aarch64_structured_load_destinations,
            _ => None,
        }
    }

    pub(crate) fn guest_atomicity_policy(&self) -> Option<architectura_core::GuestAtomicityPolicy> {
        let request = match self {
            Self::Load { request, .. }
            | Self::LoadTry { request, .. }
            | Self::LoadCond { request, .. }
            | Self::Store { request, .. }
            | Self::StoreCond { request, .. } => request.as_ref(),
            Self::AtomicRmw { event, .. }
            | Self::AtomicCmpxchg { event, .. }
            | Self::LoadExcl { event, .. }
            | Self::StoreExcl { event, .. } => event.request(),
            _ => return None,
        };
        match request.atomicity {
            architectura_core::Atomicity::GuestDefined { policy, .. } => Some(policy),
            _ => None,
        }
    }
    pub fn intrinsic_descriptor(&self) -> Option<&architectura_core::OpaqueIntrinsic> {
        match self {
            Self::Intrinsic { descriptor, .. } | Self::IntrinsicMulti { descriptor, .. } => {
                Some(descriptor.as_ref())
            }
            _ => None,
        }
    }

    pub fn intrinsic_execution(&self) -> Option<architectura_core::OpaqueExecutionId> {
        match self {
            Self::Intrinsic { execution, .. } | Self::IntrinsicMulti { execution, .. } => {
                Some(*execution)
            }
            _ => None,
        }
    }

    pub fn intrinsic_name(&self) -> Option<&str> {
        self.intrinsic_descriptor()
            .map(|descriptor| descriptor.identity.name.as_str())
    }

    pub fn intrinsic_output_bits(&self) -> Option<Vec<u16>> {
        self.intrinsic_descriptor().map(|descriptor| {
            descriptor
                .outputs
                .iter()
                .map(|output| output.bits)
                .collect()
        })
    }

    pub fn intrinsic_clobbers(&self) -> Option<Vec<RegisterId>> {
        self.intrinsic_descriptor()
            .map(|descriptor| descriptor.explicit_register_clobbers().collect())
    }

    /// Whether evaluating this node can produce an architectural fault.
    ///
    /// Analysis crates use this to keep exceptional-site identities stable.
    pub fn may_fault(&self) -> bool {
        match self {
            Node::Load { request, .. }
            | Node::LoadTry { request, .. }
            | Node::LoadCond { request, .. }
            | Node::Store { request, .. }
            | Node::StoreCond { request, .. }
            | Node::ProbeWrite { request, .. } => {
                !matches!(request.may_fault, MayFaultPolicy::Never)
            }
            Node::AtomicRmw { event, .. }
            | Node::AtomicCmpxchg { event, .. }
            | Node::LoadExcl { event, .. }
            | Node::StoreExcl { event, .. } => {
                !matches!(event.request().may_fault, MayFaultPolicy::Never)
            }
            Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
                descriptor.as_ref().may_fault()
            }
            Node::Fault { .. } | Node::TrapIf { .. } => true,
            _ => false,
        }
    }

    /// SSA values defined by this node.
    pub fn outputs(&self) -> SmallVec<[ValueId; 4]> {
        match self {
            Node::Const { dst, .. }
            | Node::WideConst { dst, .. }
            | Node::OpaqueValue { dst }
            | Node::Choice { dst, .. }
            | Node::ReadReg { dst, .. }
            | Node::BinOp { dst, .. }
            | Node::UnOp { dst, .. }
            | Node::Compare { dst, .. }
            | Node::Convert { dst, .. }
            | Node::Select { dst, .. }
            | Node::ExtractElement { dst, .. }
            | Node::InsertElement { dst, .. }
            | Node::Load { dst, .. }
            | Node::LoadCond { dst, .. }
            | Node::FpBinOp { dst, .. }
            | Node::FpFma { dst, .. }
            | Node::AtomicRmw { dst, .. }
            | Node::LoadExcl { dst, .. }
            | Node::StoreExcl { dst, .. } => smallvec![*dst],
            Node::LoadTry { dst, fault, .. } => smallvec![*dst, *fault],
            Node::FpUnary { dst, status, .. } | Node::FpCompare { dst, status, .. } => {
                let mut outputs = smallvec![*dst];
                outputs.extend(*status);
                outputs
            }
            Node::FpBinOpStatus { dst, status, .. } | Node::FpFmaStatus { dst, status, .. } => {
                smallvec![*dst, *status]
            }
            Node::Intrinsic { dst, .. } => dst.iter().copied().collect(),
            Node::IntrinsicMulti { dsts, .. } => dsts.iter().copied().collect(),
            Node::AtomicCmpxchg { old, ok, .. } => smallvec![*old, *ok],
            Node::Store { .. }
            | Node::StoreCond { .. }
            | Node::ProbeWrite { .. }
            | Node::WriteReg { .. }
            | Node::WriteRegCond { .. }
            | Node::IndexedRegisterRead { .. }
            | Node::IndexedRegisterWrite { .. }
            | Node::Fence { .. }
            | Node::ClearReservation { .. }
            | Node::Commit
            | Node::Fault { .. }
            | Node::TrapIf { .. }
            | Node::Require { .. } => SmallVec::new(),
        }
    }

    /// SSA values consumed by this node.
    pub fn inputs(&self) -> SmallVec<[ValueId; 4]> {
        match self {
            Node::BinOp { a, b, .. }
            | Node::Compare { a, b, .. }
            | Node::FpBinOp { a, b, .. }
            | Node::FpCompare { a, b, .. } => {
                smallvec![*a, *b]
            }
            Node::FpFma {
                a, b, c, control, ..
            }
            | Node::FpFmaStatus {
                a, b, c, control, ..
            } => {
                let mut inputs = smallvec![*a, *b, *c];
                if let Some((value, _)) = control {
                    inputs.push(*value);
                }
                inputs
            }
            Node::FpBinOpStatus { a, b, control, .. } => {
                let mut inputs = smallvec![*a, *b];
                if let Some((value, _)) = control {
                    inputs.push(*value);
                }
                inputs
            }
            Node::FpUnary { value, control, .. } => {
                let mut inputs = smallvec![*value];
                if let Some((value, _)) = control {
                    inputs.push(*value);
                }
                inputs
            }
            Node::UnOp { a, .. } | Node::Convert { a, .. } => smallvec![*a],
            Node::ExtractElement { vector, .. } => smallvec![*vector],
            Node::InsertElement {
                vector, element, ..
            } => smallvec![*vector, *element],
            Node::Select {
                cond,
                if_true,
                if_false,
                ..
            } => smallvec![*cond, *if_true, *if_false],
            Node::Load { addr, .. } => smallvec![*addr],
            Node::LoadTry { addr, cond, .. } | Node::LoadCond { addr, cond, .. } => {
                smallvec![*addr, *cond]
            }
            Node::Store { addr, value, .. } => smallvec![*addr, *value],
            Node::StoreCond {
                addr, value, cond, ..
            } => smallvec![*addr, *value, *cond],
            Node::ProbeWrite { addr, cond, .. } => {
                let mut inputs = smallvec![*addr];
                inputs.extend(*cond);
                inputs
            }
            Node::WriteReg { value, .. } => smallvec![*value],
            Node::Require { pred, .. } => smallvec![*pred],
            Node::TrapIf {
                cond, error_code, ..
            } => match error_code {
                Some(code) => smallvec![*cond, *code],
                None => smallvec![*cond],
            },
            Node::WriteRegCond { value, cond, .. } => smallvec![*value, *cond],
            Node::IndexedRegisterRead { index, .. } => smallvec![*index],
            Node::IndexedRegisterWrite { index, value, .. } => smallvec![*index, *value],
            Node::Intrinsic { args, .. } | Node::IntrinsicMulti { args, .. } => {
                args.iter().copied().collect()
            }
            Node::AtomicCmpxchg {
                addr,
                expected,
                desired,
                event,
                ..
            } => {
                let mut inputs = smallvec![*addr, *expected, *desired];
                extend_event_inputs(&mut inputs, event.as_ref());
                inputs
            }
            Node::LoadExcl { addr, event, .. } => {
                let mut inputs = smallvec![*addr];
                extend_event_inputs(&mut inputs, event.as_ref());
                inputs
            }
            Node::AtomicRmw {
                addr, value, event, ..
            }
            | Node::StoreExcl {
                addr, value, event, ..
            } => {
                let mut inputs = smallvec![*addr, *value];
                extend_event_inputs(&mut inputs, event.as_ref());
                inputs
            }
            Node::Const { .. }
            | Node::WideConst { .. }
            | Node::OpaqueValue { .. }
            | Node::Choice { .. }
            | Node::ReadReg { .. }
            | Node::Fence { .. }
            | Node::ClearReservation { .. }
            | Node::Commit
            | Node::Fault { .. } => SmallVec::new(),
        }
    }

    /// Rewrite every SSA input while leaving outputs and node identity intact.
    pub fn rewrite_inputs(&mut self, mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Node::BinOp { a, b, .. }
            | Node::Compare { a, b, .. }
            | Node::FpBinOp { a, b, .. }
            | Node::FpCompare { a, b, .. } => {
                *a = f(*a);
                *b = f(*b);
            }
            Node::FpFma {
                a, b, c, control, ..
            }
            | Node::FpFmaStatus {
                a, b, c, control, ..
            } => {
                *a = f(*a);
                *b = f(*b);
                *c = f(*c);
                if let Some((value, _)) = control {
                    *value = f(*value);
                }
            }
            Node::FpBinOpStatus { a, b, control, .. } => {
                *a = f(*a);
                *b = f(*b);
                if let Some((value, _)) = control {
                    *value = f(*value);
                }
            }
            Node::FpUnary { value, control, .. } => {
                *value = f(*value);
                if let Some((value, _)) = control {
                    *value = f(*value);
                }
            }
            Node::UnOp { a, .. } | Node::Convert { a, .. } => *a = f(*a),
            Node::ExtractElement { vector, .. } => *vector = f(*vector),
            Node::InsertElement {
                vector, element, ..
            } => {
                *vector = f(*vector);
                *element = f(*element);
            }
            Node::Select {
                cond,
                if_true,
                if_false,
                ..
            } => {
                *cond = f(*cond);
                *if_true = f(*if_true);
                *if_false = f(*if_false);
            }
            Node::Load { addr, .. } => *addr = f(*addr),
            Node::LoadTry { addr, cond, .. } | Node::LoadCond { addr, cond, .. } => {
                *addr = f(*addr);
                *cond = f(*cond);
            }
            Node::Store { addr, value, .. } => {
                *addr = f(*addr);
                *value = f(*value);
            }
            Node::StoreCond {
                addr, value, cond, ..
            } => {
                *addr = f(*addr);
                *value = f(*value);
                *cond = f(*cond);
            }
            Node::ProbeWrite { addr, cond, .. } => {
                *addr = f(*addr);
                if let Some(cond) = cond {
                    *cond = f(*cond);
                }
            }
            Node::WriteReg { value, .. } => *value = f(*value),
            Node::Require { pred, .. } => *pred = f(*pred),
            Node::TrapIf {
                cond, error_code, ..
            } => {
                *cond = f(*cond);
                if let Some(code) = error_code {
                    *code = f(*code);
                }
            }
            Node::WriteRegCond { value, cond, .. } => {
                *value = f(*value);
                *cond = f(*cond);
            }
            Node::IndexedRegisterRead { index, .. } => *index = f(*index),
            Node::IndexedRegisterWrite { index, value, .. } => {
                *index = f(*index);
                *value = f(*value);
            }
            Node::Intrinsic { args, .. } | Node::IntrinsicMulti { args, .. } => {
                for arg in args.iter_mut() {
                    *arg = f(*arg);
                }
            }
            Node::AtomicCmpxchg {
                addr,
                expected,
                desired,
                event,
                ..
            } => {
                *addr = f(*addr);
                *expected = f(*expected);
                *desired = f(*desired);
                **event = event.as_ref().clone().map_inputs(&mut f);
            }
            Node::LoadExcl { addr, event, .. } => {
                *addr = f(*addr);
                **event = event.as_ref().clone().map_inputs(&mut f);
            }
            Node::AtomicRmw {
                addr, value, event, ..
            }
            | Node::StoreExcl {
                addr, value, event, ..
            } => {
                *addr = f(*addr);
                *value = f(*value);
                **event = event.as_ref().clone().map_inputs(&mut f);
            }
            Node::Const { .. }
            | Node::WideConst { .. }
            | Node::OpaqueValue { .. }
            | Node::Choice { .. }
            | Node::ReadReg { .. }
            | Node::Fence { .. }
            | Node::ClearReservation { .. }
            | Node::Commit
            | Node::Fault { .. } => {}
        }
    }

    /// Pure nodes are safe to remove when their results are unused. Structured
    /// opaque nodes participate only when their complete descriptor proves no
    /// register, memory, fault, control, choice, volatility, or external
    /// nondeterminism remains observable.
    ///
    /// A choice participates only when it is an uncorrelated
    /// `Unspecified`/`ProducedValue` choice: its only observations are the uses
    /// of its own SSA value, so with no uses it cannot be observed. Every other
    /// choice stays: `FreshPerObservation` sites are explicit observations,
    /// keyed `InstructionExecution` and persistent sites belong to predeclared
    /// choice plans that include dead sites, and the other kinds model
    /// implementation, environment, entropy, or uninitialized-state inputs.
    pub fn is_removable_pure(&self) -> bool {
        match self {
            Node::Const { .. }
            | Node::WideConst { .. }
            | Node::OpaqueValue { .. }
            | Node::ReadReg { .. }
            | Node::BinOp { .. }
            | Node::UnOp { .. }
            | Node::Compare { .. }
            | Node::Convert { .. }
            | Node::Select { .. }
            | Node::ExtractElement { .. }
            | Node::InsertElement { .. } => true,
            Node::Choice { spec, .. } => is_unobservable_when_unused(&spec.request),
            Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
                descriptor.as_ref().is_removable_if_outputs_unused()
            }
            _ => false,
        }
    }
}

fn is_unobservable_when_unused(request: &ChoiceRequest) -> bool {
    request.kind == ChoiceKind::Unspecified
        && request.scope == ChoiceScope::ProducedValue
        && request.correlation.is_none()
}

fn extend_event_inputs(values: &mut SmallVec<[ValueId; 4]>, event: &MemoryEventContract<ValueId>) {
    let inputs = event.inputs();
    values.extend(
        [
            inputs.predicate,
            inputs.dynamic_transfer_mask,
            inputs.false_data_passthrough,
            inputs.false_status_passthrough,
        ]
        .into_iter()
        .flatten(),
    );
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod node_layout_tests {
    use super::Node;

    #[test]
    fn node_stays_within_one_cache_line() {
        assert!(
            std::mem::size_of::<Node>() <= 64,
            "Node grew to {} bytes",
            std::mem::size_of::<Node>()
        );
    }
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod indexed_bank_tests {
    use crate::record::{ActionRecorder, SemanticAction};
    use architectura_core::{
        ControlEffect, IndexedRegisterBank, IrEmitter, RegisterId, RegisterRole,
    };

    use crate::ir::{DependencyKind, Node, RtlEmitter};

    #[test]
    fn indexed_bank_identity_dependency_and_alias_expansion_survive_replay() {
        let base = RegisterId::physical(0x200, 7);
        let bank = IndexedRegisterBank::new(base, 8, 3, 80).unwrap();
        let mut emitter = RtlEmitter::new();
        let index = emitter.imm(3, 3);
        let value = emitter.read_indexed_register(bank, index);
        emitter.write_indexed_register(bank, index, value);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.validate().unwrap();

        let read_event = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| {
                matches!(node, Node::IndexedRegisterRead { bank: found, .. } if *found == bank)
                    .then_some(event)
            })
            .expect("typed read marker");
        let write_event = fragment
            .nodes_with_ids()
            .find_map(|(event, node)| {
                matches!(node, Node::IndexedRegisterWrite { bank: found, .. } if *found == bank)
                    .then_some(event)
            })
            .expect("typed write marker");
        let graph = fragment.event_graph().unwrap();
        assert!(graph.dependencies().iter().any(|edge| {
            edge.target == read_event && edge.kind == DependencyKind::RegisterIndex(index)
        }));
        assert!(graph.dependencies().iter().any(|edge| {
            edge.target == write_event && edge.kind == DependencyKind::RegisterIndex(index)
        }));
        assert_eq!(
            fragment
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::ReadReg { reg, .. } if reg.id.role == RegisterRole::Physical && reg.id.arch == 7 && (0x200..0x208).contains(&reg.id.cid)))
                .count(),
            16,
            "gather and scatter each alias every bank member"
        );

        fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .unwrap();
        assert!(fragment.nodes.iter().any(
            |node| matches!(node, Node::IndexedRegisterRead { bank: found, .. } if *found == bank)
        ));
        assert!(fragment.nodes.iter().any(
            |node| matches!(node, Node::IndexedRegisterWrite { bank: found, .. } if *found == bank)
        ));

        let mut recorder = ActionRecorder::new();
        let control = fragment.replay(&mut recorder).unwrap();
        let record = recorder.finish(control).unwrap();
        assert!(record.semantic_actions().any(|action| matches!(
            action,
            SemanticAction::IndexedRegisterRead { bank: found, .. } if *found == bank
        )));
        assert!(record.semantic_actions().any(|action| matches!(
            action,
            SemanticAction::IndexedRegisterWrite { bank: found, .. } if *found == bank
        )));
        record.validate().unwrap();
    }
}

/// One instruction's typed value graph, ordered effects, and terminal control
/// effect. Consumers may concatenate these into a later CFG representation.
#[derive(Clone, Debug)]
pub struct Fragment {
    pub nodes: Vec<Node>,
    pub(crate) node_ids: Vec<NodeId>,
    pub(crate) origin_graph: crate::ir::OriginGraph,
    pub(crate) event_origins: BTreeMap<crate::ir::EventId, crate::ir::OriginId>,
    /// Source semantic declaration. Effective per-value/per-event fidelity is
    /// derived through typed dependencies by [`crate::ir::FidelityAnalysis`].
    pub semantic_fidelity: architectura_core::SemanticFidelity,
    /// Form-level lowering permission retained independently from coverage.
    /// Replayers must preflight this before emitting any target operations.
    pub recompilation: architectura_core::RecompilationDisposition,
    pub(crate) incompleteness: crate::ir::LiftingIncompleteness,
    pub(crate) observations: crate::ir::ObservationSet,
    pub value_bits: Vec<u16>,
    pub control: SemanticControl<ValueId>,
    pub source_address: Option<u64>,
    pub mnemonic: Option<String>,
    pub annotations: Vec<(String, String)>,
    pub transaction: TransactionModel,
    pub progress: ProgressModel,
    /// `None` starts and ends a transaction at this fragment. Equal IDs on
    /// adjacent fragments share entry/commit checkpoints across instructions.
    pub transaction_region: Option<TransactionRegionId>,
    /// Values consumed by a containing function terminator or other outer IR
    /// layer. They participate in validation and pure-node liveness.
    pub external_roots: Vec<ValueId>,
    /// Explicit root/repeat membership when one architectural execution spans
    /// multiple function fragments. `None` is an ordinary standalone root.
    pub(crate) instruction_execution_group: Option<architectura_core::InstructionExecutionGroup>,
}

impl Fragment {
    pub const fn instruction_execution_group(
        &self,
    ) -> Option<architectura_core::InstructionExecutionGroup> {
        self.instruction_execution_group
    }

    /// Deterministic complete set of persistent choice requests carried by
    /// this fragment, ordered by `(scope, correlation key)`.
    ///
    /// Validation includes dead definitions: persistent binding compatibility
    /// is a property of the retained semantic artifact, not of current SSA
    /// liveness.
    pub fn persistent_choice_plan(&self) -> Result<Vec<ChoiceRequest>, crate::ir::ValidationError> {
        self.validate()?;
        Ok(self.persistent_choice_plan_validated())
    }

    pub(crate) fn persistent_choice_plan_validated(&self) -> Vec<ChoiceRequest> {
        let mut requests = BTreeMap::new();
        for node in &self.nodes {
            let Node::Choice { spec, .. } = node else {
                continue;
            };
            if spec.request.scope.is_persistent() {
                let key = spec
                    .request
                    .correlation
                    .expect("validated persistent choice carries a key");
                requests
                    .entry((spec.request.scope, key))
                    .or_insert(spec.request);
            }
        }
        requests.into_values().collect()
    }

    /// Iterate over the ordered RTL nodes followed by the fragment's stable
    /// terminal-control event.
    pub fn events(&self) -> impl Iterator<Item = crate::ir::Event<'_>> {
        let nodes = self
            .nodes_with_ids()
            .enumerate()
            .map(|(ordinal, (id, node))| crate::ir::Event {
                identity: crate::ir::EventIdentity {
                    id,
                    ordinal: crate::ir::EventOrdinal(ordinal),
                    class: crate::ir::EventClass::Node,
                },
                origin: self.origin_for_existing_event(id),
                operation: crate::ir::EventOperation::Node(node),
            });
        nodes.chain(std::iter::once(crate::ir::Event {
            identity: crate::ir::EventIdentity {
                id: crate::ir::EventId::TERMINAL,
                ordinal: crate::ir::EventOrdinal(self.nodes.len()),
                class: crate::ir::EventClass::Terminal,
            },
            origin: self.origin_for_existing_event(crate::ir::EventId::TERMINAL),
            operation: crate::ir::EventOperation::Terminal(&self.control),
        }))
    }

    /// Build the dependency graph from the fragment's current nodes and
    /// control effect.  Derivation on demand prevents stale edges after any
    /// transactional rewrite, DCE, or CSE pass.
    pub fn event_graph(&self) -> Result<crate::ir::EventGraph, crate::ir::EventGraphError> {
        crate::ir::event::derive_event_graph(self)
    }

    /// Resolve a stable identity to its current node position or to the final
    /// terminal-control event.
    pub fn event(&self, id: crate::ir::EventId) -> Option<crate::ir::Event<'_>> {
        if id == crate::ir::EventId::TERMINAL {
            return Some(crate::ir::Event {
                identity: crate::ir::EventIdentity {
                    id,
                    ordinal: crate::ir::EventOrdinal(self.nodes.len()),
                    class: crate::ir::EventClass::Terminal,
                },
                origin: self.origin_for_existing_event(id),
                operation: crate::ir::EventOperation::Terminal(&self.control),
            });
        }
        let ordinal = self.node_index(id)?;
        Some(crate::ir::Event {
            identity: crate::ir::EventIdentity {
                id,
                ordinal: crate::ir::EventOrdinal(ordinal),
                class: crate::ir::EventClass::Node,
            },
            origin: self.origin_for_existing_event(id),
            operation: crate::ir::EventOperation::Node(&self.nodes[ordinal]),
        })
    }

    /// Convenience view of freshly derived instruction-local dependencies.
    pub fn dependency_edges(
        &self,
    ) -> Result<Vec<crate::ir::DependencyEdge>, crate::ir::EventGraphError> {
        self.event_graph()
            .map(crate::ir::EventGraph::into_dependencies)
    }

    pub const fn terminal_event_id(&self) -> crate::ir::EventId {
        crate::ir::EventId::TERMINAL
    }

    /// Iterate over nodes together with their stable identities.
    ///
    /// The identities are not vector indices and remain attached to surviving
    /// nodes when conservative optimization removes pure definitions.
    pub fn nodes_with_ids(&self) -> impl ExactSizeIterator<Item = (NodeId, &Node)> {
        self.node_ids.iter().copied().zip(self.nodes.iter())
    }

    pub fn node_id(&self, index: usize) -> Option<NodeId> {
        self.node_ids.get(index).copied()
    }

    pub fn node_index(&self, id: NodeId) -> Option<usize> {
        self.node_ids.iter().position(|candidate| *candidate == id)
    }

    pub fn origin_graph(&self) -> &crate::ir::OriginGraph {
        &self.origin_graph
    }

    /// Includes retired event IDs so transformation reports can still resolve
    /// their old origins. [`event_origin`](Self::event_origin) only resolves
    /// events that remain in the fragment.
    pub fn recorded_event_origins(&self) -> &BTreeMap<crate::ir::EventId, crate::ir::OriginId> {
        &self.event_origins
    }

    pub fn current_event_origins(&self) -> BTreeMap<crate::ir::EventId, crate::ir::OriginId> {
        self.node_ids
            .iter()
            .copied()
            .chain(std::iter::once(crate::ir::EventId::TERMINAL))
            .map(|event| (event, self.origin_for_existing_event(event)))
            .collect()
    }

    pub fn event_origin(&self, event: crate::ir::EventId) -> Option<crate::ir::OriginId> {
        let exists = event == crate::ir::EventId::TERMINAL || self.node_index(event).is_some();
        exists
            .then(|| self.event_origins.get(&event).copied())
            .flatten()
    }

    /// Return every authored semantic site retained in one event's provenance
    /// ancestry. Distinct sites are deliberately not collapsed: grouped-repeat
    /// admission uses this view to prove that transforms and merges never pull
    /// an event across the root/body/latch ancestry boundary.
    pub(crate) fn event_semantic_sites(
        &self,
        event: crate::ir::EventId,
    ) -> Option<Vec<&architectura_core::SemanticSite>> {
        let origin = self.event_origin(event)?;
        let mut pending = vec![origin];
        let mut visited = std::collections::BTreeSet::new();
        let mut sites = Vec::new();
        while let Some(origin) = pending.pop() {
            if !visited.insert(origin) {
                continue;
            }
            let node = self.origin_graph.node(origin)?;
            match &node.kind {
                crate::ir::OriginNodeKind::SemanticSite { site } => sites.push(site),
                _ => pending.extend(node.parents.iter().copied()),
            }
        }
        Some(sites)
    }

    pub fn value_origin(&self, value: ValueId) -> Option<crate::ir::OriginId> {
        self.nodes_with_ids().find_map(|(event, node)| {
            node.outputs()
                .contains(&value)
                .then(|| self.event_origins.get(&event).copied())
                .flatten()
        })
    }

    /// Replace one current event's origin with a transform derived from the
    /// event's current origin and the supplied additional graph-local parents.
    ///
    /// This is the provenance half of an external transactional rewrite. It is
    /// intentionally narrower than a structural editing API: the event must
    /// still exist and every additional parent must belong to this fragment's
    /// origin graph. Interning is performed in place because it is already
    /// all-or-nothing: every parent and shape check precedes the single node
    /// append, so a rejected derivation leaves the graph exactly as it was. The
    /// current origin is always retained, including when `parents` is empty. A
    /// value-aliasing pass can therefore name the retired definition as an
    /// additional parent without silently leaving stale or disconnected
    /// ancestry.
    pub fn derive_event_origin(
        &mut self,
        event: crate::ir::EventId,
        transform: impl Into<String>,
        parents: &[crate::ir::OriginId],
    ) -> Result<crate::ir::OriginId, crate::ir::ValidationError> {
        let current = self
            .event_origin(event)
            .ok_or(crate::ir::ValidationError::MissingEventOrigin(event))?;
        let origin = self
            .origin_graph
            .intern_transform(
                transform,
                std::iter::once(current).chain(parents.iter().copied()),
            )
            .map_err(|error| crate::ir::ValidationError::InvalidOriginGraph(Box::new(error)))?;
        self.event_origins.insert(event, origin);
        Ok(origin)
    }

    pub(crate) fn set_event_origin(
        &mut self,
        event: crate::ir::EventId,
        origin: crate::ir::OriginId,
    ) {
        self.event_origins.insert(event, origin);
    }

    pub(crate) fn transform_event_origin(
        &mut self,
        event: crate::ir::EventId,
        transform: &'static str,
    ) {
        let parent = self.origin_for_existing_event(event);
        let origin = self
            .origin_graph
            .intern_transform(transform, [parent])
            .expect("an existing event origin is valid");
        self.event_origins.insert(event, origin);
    }

    pub(crate) fn mark_bundle_member_origin(&mut self, member: crate::ir::BundleMemberId) {
        let events: Vec<_> = self
            .node_ids
            .iter()
            .copied()
            .chain(std::iter::once(crate::ir::EventId::TERMINAL))
            .collect();
        for event in events {
            let parent = self.origin_for_existing_event(event);
            let origin = self
                .origin_graph
                .intern_bundle_member(member, parent)
                .expect("an existing event origin is valid");
            self.event_origins.insert(event, origin);
        }
    }

    pub(crate) fn mark_bundle_member_events(
        &mut self,
        member: crate::ir::BundleMemberId,
        events: &[crate::ir::EventSite],
    ) {
        for site in events {
            debug_assert!(
                site.event == crate::ir::EventId::TERMINAL || self.node_index(site.event).is_some()
            );
            let parent = self.origin_for_existing_event(site.event);
            let origin = self
                .origin_graph
                .intern_bundle_member(member, parent)
                .expect("an existing event origin is valid");
            self.event_origins.insert(site.event, origin);
        }
    }

    fn origin_for_existing_event(&self, event: crate::ir::EventId) -> crate::ir::OriginId {
        self.event_origins
            .get(&event)
            .copied()
            .expect("fragment event has no origin; validate after structural mutation")
    }

    pub fn bits(&self, value: ValueId) -> Option<u16> {
        self.value_bits.get(value.0 as usize).copied()
    }

    /// Values consumed by the terminal control effect (guards, selectors,
    /// computed targets and return addresses, repeat and latch conditions),
    /// followed by [`Self::external_roots`]. These are liveness roots in
    /// addition to the operands of effect nodes. `None` for a control shape
    /// this layer does not support, which validation rejects.
    pub fn control_inputs(&self) -> Option<SmallVec<[ValueId; 2]>> {
        fn push_target(
            roots: &mut SmallVec<[ValueId; 2]>,
            target: &ControlTarget<ValueId>,
        ) -> Option<()> {
            match target {
                ControlTarget::NextInstruction | ControlTarget::Direct(_) => {}
                ControlTarget::Indirect(value) => roots.push(*value),
                _ => return None,
            }
            Some(())
        }

        fn push_successor(
            roots: &mut SmallVec<[ValueId; 2]>,
            successor: &architectura_core::ControlSuccessor<
                ValueId,
                ControlTarget<ValueId>,
                architectura_core::DecodeTransitionIntent,
            >,
        ) -> Option<()> {
            match successor.guard() {
                ControlGuard::Always => {}
                ControlGuard::When(value)
                | ControlGuard::Unless(value)
                | ControlGuard::SelectorEquals {
                    selector: value, ..
                }
                | ControlGuard::SelectorDefault { selector: value } => roots.push(*value),
                _ => return None,
            }
            match successor.destination() {
                ControlDestination::Target(target) => push_target(roots, target)?,
                ControlDestination::Trap(_)
                | ControlDestination::Stop(_)
                | ControlDestination::Incomplete(_) => {}
            }
            Some(())
        }

        let mut roots = SmallVec::new();
        match self.control.inner() {
            ControlTransferInner::Edges(edges) => {
                for successor in edges.successors() {
                    push_successor(&mut roots, successor)?;
                }
            }
            ControlTransferInner::Call(call) => {
                push_successor(&mut roots, call.target())?;
                if let Some(continuation) = call.continuation() {
                    push_target(&mut roots, continuation.target())?;
                }
                if let ControlLinkValue::Computed(value) = call.link().return_address() {
                    roots.push(*value);
                }
            }
            ControlTransferInner::Repeat(repeat) => {
                roots.push(*repeat.condition());
                push_successor(&mut roots, repeat.exit())?;
            }
            ControlTransferInner::LoopLatch(latch) => roots.push(*latch.condition()),
        }
        let mut unique = SmallVec::<[ValueId; 2]>::new();
        for value in roots {
            if !unique.contains(&value) {
                unique.push(value);
            }
        }
        unique.extend(self.external_roots.iter().copied());
        Some(unique)
    }
}

#[cfg(all(test, feature = "x86", feature = "record"))]
mod tests {
    use architectura_core::{BinOp, ControlEffect, IrEmitter, RegisterDesc};

    use super::*;
    use crate::ir::RtlEmitter;

    fn fragment() -> Fragment {
        let mut emitter = RtlEmitter::new();
        let input = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let seven = emitter.imm(7, 64);
        let expression = emitter.binop(BinOp::Xor, input, seven, 64);
        emitter.write_reg(RegisterDesc::physical(0, 1, 64), expression);
        emitter.finish_legacy(ControlEffect::FallThrough)
    }

    #[test]
    fn deriving_an_event_origin_retains_the_current_origin_as_a_parent() {
        let mut fragment = fragment();
        let event = fragment.node_id(0).expect("the fragment has nodes");
        let current = fragment
            .event_origin(event)
            .expect("the event has an origin");

        let derived = fragment
            .derive_event_origin(event, "test-derive", &[])
            .expect("deriving from an existing origin succeeds");

        assert_ne!(derived, current);
        assert_eq!(fragment.event_origin(event), Some(derived));
        let node = fragment
            .origin_graph()
            .node(derived)
            .expect("the derived origin is interned");
        assert!(matches!(
            &node.kind,
            crate::ir::OriginNodeKind::Transform { name } if name == "test-derive"
        ));
        assert_eq!(node.parents.as_slice(), &[current]);
        fragment.validate().expect("the fragment remains valid");
    }

    #[test]
    fn a_rejected_derive_leaves_the_origin_graph_and_event_origins_unmodified() {
        let mut fragment = fragment();
        let event = fragment.node_id(0).expect("the fragment has nodes");
        let before_graph = fragment.origin_graph().clone();
        let before_origins = fragment.recorded_event_origins().clone();

        // The additional parent does not belong to this fragment's graph, so
        // interning must reject the derivation before appending anything.
        let absent = crate::ir::OriginId(before_graph.len() as u32);
        let error = fragment
            .derive_event_origin(event, "test-derive", &[absent])
            .expect_err("an unknown additional parent is rejected");
        assert!(matches!(
            error,
            crate::ir::ValidationError::InvalidOriginGraph(ref error)
                if matches!(**error, crate::ir::OriginGraphError::InvalidOrigin(id) if id == absent)
        ));

        assert_eq!(fragment.origin_graph(), &before_graph);
        assert_eq!(fragment.recorded_event_origins(), &before_origins);
        fragment.validate().expect("the fragment remains valid");
    }

    #[test]
    fn deriving_for_a_missing_event_leaves_the_origin_graph_unmodified() {
        let mut fragment = fragment();
        let before_graph = fragment.origin_graph().clone();
        let before_origins = fragment.recorded_event_origins().clone();
        // Not `EventId::TERMINAL`, which is a real event of every fragment.
        let absent = crate::ir::EventId(fragment.nodes.len() as u32 + 1);

        let error = fragment
            .derive_event_origin(absent, "test-derive", &[])
            .expect_err("an event outside the fragment has no origin to derive from");
        assert!(matches!(
            error,
            crate::ir::ValidationError::MissingEventOrigin(event) if event == absent
        ));

        assert_eq!(fragment.origin_graph(), &before_graph);
        assert_eq!(fragment.recorded_event_origins(), &before_origins);
    }

    #[test]
    fn repeating_one_derivation_reuses_the_interned_origin_node() {
        let mut fragment = fragment();
        let first = fragment.node_id(0).expect("the fragment has nodes");
        let second = fragment.node_id(1).expect("the fragment has two nodes");
        assert_eq!(fragment.event_origin(first), fragment.event_origin(second));

        let a = fragment
            .derive_event_origin(first, "test-derive", &[])
            .expect("deriving from an existing origin succeeds");
        let interned = fragment.origin_graph().len();
        let b = fragment
            .derive_event_origin(second, "test-derive", &[])
            .expect("deriving from an existing origin succeeds");

        assert_eq!(a, b);
        assert_eq!(fragment.origin_graph().len(), interned);
    }

    fn request(
        kind: ChoiceKind,
        scope: ChoiceScope,
        key: Option<u64>,
    ) -> architectura_core::ChoiceRequest {
        architectura_core::ChoiceTemplate::new(
            kind,
            scope,
            key.map(architectura_core::ChoiceKey::new),
            architectura_core::ChoiceDomain::Any,
        )
        .resolve(8)
    }

    fn choice_requests(fragment: &Fragment) -> Vec<architectura_core::ChoiceRequest> {
        fragment
            .nodes
            .iter()
            .filter_map(|node| match node {
                Node::Choice { spec, .. } => Some(spec.request),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn dead_pure_elimination_removes_only_unobservable_choices() {
        let unspecified = request(ChoiceKind::Unspecified, ChoiceScope::ProducedValue, None);
        let retained = [
            request(
                ChoiceKind::Unspecified,
                ChoiceScope::FreshPerObservation,
                None,
            ),
            request(
                ChoiceKind::Unspecified,
                ChoiceScope::InstructionExecution,
                Some(1),
            ),
            request(
                ChoiceKind::ImplementationDefined,
                ChoiceScope::MachineProfile,
                Some(2),
            ),
            request(ChoiceKind::Environment, ChoiceScope::ProducedValue, None),
            request(
                ChoiceKind::ConstrainedUnpredictable,
                ChoiceScope::ProducedValue,
                None,
            ),
        ];

        let mut emitter = RtlEmitter::new();
        let dead = emitter.choice(unspecified);
        let used = emitter.choice(unspecified);
        emitter.write_reg(RegisterDesc::physical(0, 1, 8), used);
        for request in retained {
            emitter.choice(request);
        }
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let dead_event = fragment
            .node_id(0)
            .expect("the dead choice is the first node");

        let stats = fragment
            .optimize(crate::ir::OptimizeConfig::default())
            .expect("optimization succeeds");

        assert_eq!(stats.dead_nodes_eliminated, 1);
        let mut expected = vec![unspecified];
        expected.extend(retained);
        assert_eq!(choice_requests(&fragment), expected);
        assert!(fragment
            .nodes
            .iter()
            .all(|node| !node.outputs().contains(&dead)));
        assert!(stats
            .mappings
            .events
            .contains(&crate::ir::FragmentEventMapping {
                old: dead_event,
                new: None,
            }));
        assert!(stats
            .mappings
            .values
            .contains(&crate::ir::FragmentValueMapping {
                old: dead,
                new: None,
            }));
        fragment
            .validate()
            .expect("the optimized fragment is valid");
    }

    #[test]
    fn function_pipeline_reports_a_removed_dead_choice_as_deleted_pure() {
        let mut emitter = RtlEmitter::new();
        let dead = emitter.choice(request(
            ChoiceKind::Unspecified,
            ChoiceScope::ProducedValue,
            None,
        ));
        let mut block = crate::ir::BasicBlock::new(crate::ir::BlockId(0), 0x1000);
        block
            .fragments
            .push(emitter.finish_legacy(ControlEffect::FallThrough));
        block.terminator = crate::ir::Terminator::Return { target: None };
        let event = block.fragments[0].node_id(0).expect("the choice is a node");
        let mut function = crate::ir::Function::new(crate::ir::BlockId(0));
        function.insert_block(block);
        function.mark_complete().expect("the function is complete");

        let stats = function
            .optimize_function(
                &crate::x86::X86_MANIFEST,
                &crate::ir::FunctionOptimizeConfig::strict(),
            )
            .expect("optimization succeeds");

        assert!(function.blocks()[&crate::ir::BlockId(0)].fragments[0]
            .nodes
            .is_empty());
        let deleted: Vec<_> = stats
            .mappings
            .stages
            .iter()
            .flat_map(|stage| &stage.deleted_pure)
            .collect();
        assert_eq!(
            deleted,
            [&crate::ir::FunctionDeletedPureMapping {
                source_event: crate::ir::EventSite {
                    block: crate::ir::BlockId(0),
                    fragment: 0,
                    event,
                },
                source_values: vec![crate::ir::FunctionValueSite {
                    block: crate::ir::BlockId(0),
                    fragment: 0,
                    value: dead,
                }],
            }]
        );
    }
}
