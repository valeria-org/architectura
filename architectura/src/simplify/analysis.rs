use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;

use crate::ir::{ConvertKind, Fragment, Node, ValidationError, ValueId};
use architectura_core::{
    binop_may_be_invalid, evaluate_binop, evaluate_compare, evaluate_unop, reflexive_compare,
    unop_may_be_invalid, BinOp, ChoiceDomain, CmpOp, ControlGuard, ControlTransferInner,
    ExactBitVec, ExactEval, OpaqueBitWidth, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
    RegisterDesc, RegisterRole, RegisterWritePolicy, UnOp, MAX_EXACT_BITS,
};

use architectura_core::known_bits::{KnownBits, UnsignedRange, MAX_BITS};

const LIMBS: usize = MAX_BITS as usize / u64::BITS as usize;

/// Facts known about one SSA value.
///
/// Choice dependence is provenance, not instability: one produced choice is a
/// stable bitvector and may participate in reflexive simplifications.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueFacts {
    pub known: KnownBits,
    /// A full-width unsigned interval retaining cross-bit numeric bounds.
    pub unsigned_range: Option<UnsignedRange>,
    pub choice_dependent: bool,
    /// A partial operation may violate its precondition for some input.
    pub may_be_invalid: bool,
}

impl ValueFacts {
    fn unknown(width: u16) -> Self {
        Self::with_known(unknown(width), Flags::default())
    }

    fn with_known(known: KnownBits, flags: Flags) -> Self {
        Self::with_known_and_range(known, None, flags)
    }

    fn with_known_and_range(known: KnownBits, range: Option<UnsignedRange>, flags: Flags) -> Self {
        let inferred = UnsignedRange::from_known_bits(known);
        let unsigned_range = match (range, inferred) {
            (Some(range), Some(inferred)) => range.intersect(inferred),
            (Some(range), None) => Some(range),
            (None, inferred) => inferred,
        };
        Self {
            known,
            unsigned_range,
            choice_dependent: flags.choice_dependent,
            may_be_invalid: flags.may_be_invalid,
        }
    }

    fn flags(&self) -> Flags {
        Flags {
            choice_dependent: self.choice_dependent,
            may_be_invalid: self.may_be_invalid,
        }
    }

    pub(crate) fn in_range_shift_counts(&self, operand_bits: u16) -> Option<(u16, u16)> {
        let range = self.unsigned_range?;
        let max = range.maximum_u16()?;
        (max < operand_bits).then(|| (range.minimum_u16().unwrap(), max))
    }
}

#[derive(Clone, Copy, Default)]
struct Flags {
    choice_dependent: bool,
    may_be_invalid: bool,
}

impl Flags {
    fn union(self, rhs: Self) -> Self {
        Self {
            choice_dependent: self.choice_dependent || rhs.choice_dependent,
            may_be_invalid: self.may_be_invalid || rhs.may_be_invalid,
        }
    }
}

/// Result of one forward known-bit analysis.
#[derive(Clone, Debug, Default)]
pub struct KnownBitsAnalysis {
    facts: Vec<Option<ValueFacts>>,
    defined: usize,
    // Original SSA equivalences remain valid as the simplifier makes
    // value-preserving replacements and redirects uses.
    representatives: Vec<ValueId>,
}

impl KnownBitsAnalysis {
    pub fn get(&self, value: ValueId) -> Option<&ValueFacts> {
        self.facts.get(value.0 as usize)?.as_ref()
    }

    pub(super) fn representative(&self, value: ValueId) -> ValueId {
        self.representatives[value.0 as usize]
    }

    pub(super) fn same_value(&self, a: ValueId, b: ValueId) -> bool {
        self.representative(a) == self.representative(b)
    }

    fn is_valid(&self, value: ValueId) -> bool {
        self.get(value).is_some_and(|facts| !facts.may_be_invalid)
    }

    fn is_valid_zero(&self, value: ValueId) -> bool {
        self.get(value)
            .is_some_and(|facts| !facts.may_be_invalid && facts.known.is_zero())
    }

    pub fn len(&self) -> usize {
        self.defined
    }

    pub fn is_empty(&self) -> bool {
        self.defined == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = (ValueId, &ValueFacts)> + '_ {
        self.facts
            .iter()
            .enumerate()
            .filter_map(|(index, facts)| facts.as_ref().map(|facts| (ValueId(index as u32), facts)))
    }

    fn insert(&mut self, value: ValueId, facts: ValueFacts) {
        let slot = &mut self.facts[value.0 as usize];
        debug_assert!(
            slot.is_none(),
            "fragment validation rejects duplicate values"
        );
        if slot.is_none() {
            self.defined += 1;
        }
        *slot = Some(facts);
    }

    /// Recompute exactly one node against the current predecessor facts.
    ///
    /// The fragment is SSA ordered, so a local rewrite can update its output
    /// facts and then schedule only the transitive users of outputs whose facts
    /// changed. Nodes without outputs are a cheap no-op. This remains private
    /// to the simplifier crate: callers receive only complete, validated
    /// analyses from [`analyze_known_bits`].
    pub(crate) fn recompute_node(&mut self, fragment: &Fragment, node: &Node) -> Vec<ValueId> {
        let outputs = node.outputs();
        let mut previous = Vec::with_capacity(outputs.len());
        for output in &outputs {
            let slot = &mut self.facts[output.0 as usize];
            let facts = slot
                .take()
                .expect("a validated node output already has forward facts");
            self.defined -= 1;
            previous.push(facts);
        }

        transfer_node(fragment, node, self);

        outputs
            .into_iter()
            .zip(previous)
            .filter_map(|(output, old)| (self.get(output) != Some(&old)).then_some(output))
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnalysisError {
    InvalidFragment(ValidationError),
    /// The fragment alone cannot describe all observations needed by demand analysis.
    UnsupportedDemand {
        reason: &'static str,
    },
    InvalidWidth {
        value: ValueId,
        bits: u16,
    },
    WidthMismatch {
        node: usize,
        role: &'static str,
        expected: u16,
        actual: u16,
    },
    InvalidConversion {
        node: usize,
        kind: ConvertKind,
        from_bits: u16,
        to_bits: u16,
    },
    InvalidWideConstant {
        node: usize,
        expected_limbs: usize,
        actual_limbs: usize,
    },
    NonCanonicalConstant {
        node: usize,
    },
    InvalidIntrinsicOutputs {
        node: usize,
    },
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFragment(error) => write!(f, "invalid fragment: {error}"),
            Self::UnsupportedDemand { reason } => write!(f, "cannot analyze bit demand: {reason}"),
            Self::InvalidWidth { value, bits } => {
                write!(f, "value {value:?} has invalid {bits}-bit width")
            }
            Self::WidthMismatch {
                node,
                role,
                expected,
                actual,
            } => write!(
                f,
                "node {node} {role} has width {actual}, expected {expected}"
            ),
            Self::InvalidConversion {
                node,
                kind,
                from_bits,
                to_bits,
            } => write!(
                f,
                "node {node} has invalid {kind:?} conversion from {from_bits} to {to_bits} bits"
            ),
            Self::InvalidWideConstant {
                node,
                expected_limbs,
                actual_limbs,
            } => write!(
                f,
                "node {node} wide constant has {actual_limbs} limbs, expected {expected_limbs}"
            ),
            Self::NonCanonicalConstant { node } => {
                write!(f, "node {node} has set bits outside its declared width")
            }
            Self::InvalidIntrinsicOutputs { node } => {
                write!(f, "node {node} has inconsistent intrinsic outputs")
            }
        }
    }
}

impl std::error::Error for AnalysisError {}

impl From<ValidationError> for AnalysisError {
    fn from(value: ValidationError) -> Self {
        Self::InvalidFragment(value)
    }
}

/// Validate and compute sound known-bit and definedness facts for a fragment.
pub fn analyze_known_bits(fragment: &Fragment) -> Result<KnownBitsAnalysis, AnalysisError> {
    fragment.validate()?;
    analyze_known_bits_validated(fragment)
}

/// [`analyze_known_bits`] for a fragment the caller has already validated,
/// for example as part of its containing function.
pub(crate) fn analyze_known_bits_validated(
    fragment: &Fragment,
) -> Result<KnownBitsAnalysis, AnalysisError> {
    validate_width_contracts(fragment)?;

    let mut analysis = KnownBitsAnalysis {
        facts: vec![None; fragment.value_bits.len()],
        defined: 0,
        representatives: (0..fragment.value_bits.len())
            .map(|i| ValueId(i as u32))
            .collect(),
    };

    let mut reads = HashMap::new();
    let mut expressions = HashMap::new();
    for node in &fragment.nodes {
        transfer_node(fragment, node, &mut analysis);
        let (dst, representative) = match *node {
            Node::ReadReg { dst, reg } => (dst, *reads.entry(reg).or_insert(dst)),
            // Operand snapshots are emitted as Or(x, 0), including on paths
            // that compare a snapshot to a direct read.
            Node::BinOp {
                dst,
                op: BinOp::Or,
                a,
                b,
                ..
            } if analysis.is_valid_zero(b) => (dst, analysis.representative(a)),
            Node::BinOp {
                dst,
                op: BinOp::Or,
                a,
                b,
                ..
            } if analysis.is_valid_zero(a) => (dst, analysis.representative(b)),
            Node::Select {
                dst,
                cond,
                if_true,
                if_false,
            } if analysis.same_value(if_true, if_false)
                && analysis.is_valid(cond)
                && analysis.is_valid(if_true)
                && analysis.is_valid(if_false) =>
            {
                (dst, analysis.representative(if_true))
            }
            _ => {
                if let Some((dst, key)) =
                    crate::ir::expression_key(node, &fragment.value_bits, |v| {
                        analysis.representative(v)
                    })
                {
                    (dst, *expressions.entry(key).or_insert(dst))
                } else {
                    invalidate_reads(node, &mut reads);
                    continue;
                }
            }
        };
        analysis.representatives[dst.0 as usize] = representative;
    }
    Ok(analysis)
}

/// Invalidate observations of architectural storage, leaving expressions over
/// the old SSA values available for the rest of the fragment.
fn invalidate_reads(node: &Node, reads: &mut HashMap<RegisterDesc, ValueId>) {
    match *node {
        Node::WriteReg { reg, policy, .. } | Node::WriteRegCond { reg, policy, .. } => {
            reads.retain(|read, _| !write_overlaps(*read, reg, policy));
        }
        Node::IndexedRegisterWrite { bank, .. } => {
            let base = bank.base();
            reads.retain(|read, _| {
                read.id.arch != base.arch
                    || read.id.role != base.role
                    || read
                        .id
                        .cid
                        .checked_sub(base.cid)
                        .is_none_or(|i| i >= u32::from(bank.count()))
            });
        }
        _ => {
            if let Some(descriptor) = node.intrinsic_descriptor() {
                for effect in &descriptor.registers {
                    let policy = match effect.effect {
                        OpaqueRegisterEffectKind::Read | OpaqueRegisterEffectKind::Preserved => {
                            continue
                        }
                        OpaqueRegisterEffectKind::Write { policy, .. } => policy,
                        _ => RegisterWritePolicy::Merge,
                    };
                    reads.retain(|read, _| match effect.target {
                        OpaqueRegisterTarget::Slice(reg) | OpaqueRegisterTarget::Flag(reg) => {
                            !write_overlaps(*read, reg, policy)
                        }
                        OpaqueRegisterTarget::Storage(id) => {
                            read.id.at_offset(0) != id.at_offset(0)
                        }
                        OpaqueRegisterTarget::AllFlags => read.id.role != RegisterRole::Flag,
                        OpaqueRegisterTarget::AllRegisters => read.id.role == RegisterRole::Flag,
                        _ => false,
                    });
                }
            }
        }
    }
}

fn write_overlaps(read: RegisterDesc, written: RegisterDesc, policy: RegisterWritePolicy) -> bool {
    if read.id.at_offset(0) != written.id.at_offset(0) {
        return false;
    }
    let start = u32::from(written.id.offset);
    let end = match policy {
        RegisterWritePolicy::ZeroUpper => return true,
        // Without a register file a default low-32 write may zero the high
        // half of a 64-bit parent (X86Nested and ArmLowHalf).
        RegisterWritePolicy::Default if start == 0 && written.bits == 32 => 64,
        _ => start + u32::from(written.bits),
    };
    let read_start = u32::from(read.id.offset);
    read_start < end && start < read_start + u32::from(read.bits)
}

fn unknown(width: u16) -> KnownBits {
    KnownBits::unknown(width).expect("width was validated")
}

fn constant(width: u16, limbs: &[u64]) -> KnownBits {
    KnownBits::constant(width, limbs).expect("constant was masked to a valid width")
}

fn exact_value(bits: KnownBits) -> Option<ExactBitVec> {
    ExactBitVec::new(bits.width(), bits.constant_limbs()?).ok()
}

fn known_from_exact(value: ExactBitVec) -> KnownBits {
    constant(value.bits(), value.limbs())
}

fn from_masks(width: u16, zero: [u64; LIMBS], one: [u64; LIMBS]) -> KnownBits {
    KnownBits::from_full_masks(width, zero, one).expect("transfer masks are disjoint and in range")
}

fn join(a: KnownBits, b: KnownBits) -> KnownBits {
    a.join(b).expect("width contracts were validated")
}

fn width(fragment: &Fragment, value: ValueId) -> u16 {
    fragment.value_bits[value.0 as usize]
}

fn require_width(
    fragment: &Fragment,
    node: usize,
    value: ValueId,
    expected: u16,
    role: &'static str,
) -> Result<(), AnalysisError> {
    let actual = width(fragment, value);
    if actual == expected {
        Ok(())
    } else {
        Err(AnalysisError::WidthMismatch {
            node,
            role,
            expected,
            actual,
        })
    }
}

fn validate_intrinsic_inputs(
    fragment: &Fragment,
    node: usize,
    args: &[ValueId],
    descriptor: &architectura_core::OpaqueIntrinsic,
) -> Result<(), AnalysisError> {
    if args.len() != descriptor.inputs.len() {
        return Err(AnalysisError::InvalidIntrinsicOutputs { node });
    }
    for (&argument, input) in args.iter().zip(&descriptor.inputs) {
        let actual = width(fragment, argument);
        let valid = match input.width {
            OpaqueBitWidth::Exact(expected) => actual == expected,
            OpaqueBitWidth::Range { min, max } => (min..=max).contains(&actual),
            OpaqueBitWidth::Unknown => true,
            _ => false,
        };
        if !valid {
            let expected = match input.width {
                OpaqueBitWidth::Exact(expected) | OpaqueBitWidth::Range { min: expected, .. } => {
                    expected
                }
                OpaqueBitWidth::Unknown => actual,
                _ => actual,
            };
            return Err(AnalysisError::WidthMismatch {
                node,
                role: "intrinsic argument",
                expected,
                actual,
            });
        }
    }
    Ok(())
}

fn validate_width_contracts(fragment: &Fragment) -> Result<(), AnalysisError> {
    for (index, &bits) in fragment.value_bits.iter().enumerate() {
        if bits == 0 || bits > MAX_BITS {
            return Err(AnalysisError::InvalidWidth {
                value: ValueId(index as u32),
                bits,
            });
        }
    }

    for (index, node) in fragment.nodes.iter().enumerate() {
        validate_node_widths(fragment, index, node)?;
    }
    validate_control_widths(fragment)?;
    Ok(())
}

fn validate_node_widths(
    fragment: &Fragment,
    index: usize,
    node: &Node,
) -> Result<(), AnalysisError> {
    match node {
        Node::Const { dst, value } => {
            let bits = width(fragment, *dst);
            if bits < 64 && value >> bits != 0 {
                return Err(AnalysisError::NonCanonicalConstant { node: index });
            }
        }
        Node::WideConst { dst, limbs, bits } => {
            require_width(fragment, index, *dst, *bits, "result")?;
            let expected = usize::from(*bits).div_ceil(64);
            if limbs.len() != expected {
                return Err(AnalysisError::InvalidWideConstant {
                    node: index,
                    expected_limbs: expected,
                    actual_limbs: limbs.len(),
                });
            }
            if bits % 64 != 0 && limbs.last().is_some_and(|last| last >> (bits % 64) != 0) {
                return Err(AnalysisError::NonCanonicalConstant { node: index });
            }
        }
        Node::OpaqueValue { .. } | Node::Choice { .. } => {}
        Node::ReadReg { dst, reg } => {
            require_width(fragment, index, *dst, reg.bits, "register read result")?;
        }
        Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => {
            require_width(fragment, index, *a, *bits, "left operand")?;
            require_width(fragment, index, *b, *bits, "right operand")?;
            let result_bits = if matches!(op, BinOp::MulWideU | BinOp::MulWideS) {
                bits.checked_mul(2).filter(|bits| *bits <= MAX_BITS).ok_or(
                    AnalysisError::WidthMismatch {
                        node: index,
                        role: "widening result",
                        expected: MAX_BITS,
                        actual: bits.saturating_mul(2),
                    },
                )?
            } else {
                *bits
            };
            require_width(fragment, index, *dst, result_bits, "result")?;
        }
        Node::UnOp { dst, op, a, bits } => {
            require_width(fragment, index, *a, *bits, "operand")?;
            require_width(fragment, index, *dst, *bits, "result")?;
            if matches!(op, UnOp::Bswap) && bits % 8 != 0 {
                return Err(AnalysisError::WidthMismatch {
                    node: index,
                    role: "byte-swap operand",
                    expected: bits.next_multiple_of(8),
                    actual: *bits,
                });
            }
        }
        Node::Compare { dst, a, b, .. } => {
            let operand_bits = width(fragment, *a);
            require_width(fragment, index, *b, operand_bits, "right compare operand")?;
            require_width(fragment, index, *dst, 1, "compare result")?;
        }
        Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } => {
            require_width(fragment, index, *dst, *to_bits, "conversion result")?;
            let from_bits = width(fragment, *a);
            let direction_valid = match kind {
                ConvertKind::Zext | ConvertKind::Sext => *to_bits >= from_bits,
                ConvertKind::Trunc => *to_bits <= from_bits,
            };
            if !direction_valid {
                return Err(AnalysisError::InvalidConversion {
                    node: index,
                    kind: *kind,
                    from_bits,
                    to_bits: *to_bits,
                });
            }
        }
        Node::Select {
            dst,
            cond,
            if_true,
            if_false,
        } => {
            require_width(fragment, index, *cond, 1, "select condition")?;
            let result_bits = width(fragment, *dst);
            require_width(fragment, index, *if_true, result_bits, "true value")?;
            require_width(fragment, index, *if_false, result_bits, "false value")?;
        }
        Node::ExtractElement {
            dst, element_bits, ..
        } => {
            require_width(fragment, index, *dst, *element_bits, "extracted element")?;
        }
        Node::InsertElement {
            dst,
            vector,
            total_bits,
            ..
        } => {
            require_width(fragment, index, *vector, *total_bits, "packed input")?;
            require_width(fragment, index, *dst, *total_bits, "packed result")?;
        }
        Node::LoadTry {
            dst,
            fault,
            cond,
            request,
            ..
        } => {
            require_width(
                fragment,
                index,
                *dst,
                request.data_width_bits,
                "reporting-load result",
            )?;
            require_width(fragment, index, *fault, 1, "reporting-load fault")?;
            require_width(fragment, index, *cond, 1, "reporting-load condition")?;
        }
        Node::Load { dst, request, .. } | Node::LoadCond { dst, request, .. } => {
            require_width(
                fragment,
                index,
                *dst,
                request.data_width_bits,
                "load result",
            )?;
            if let Node::LoadCond { cond, .. } = node {
                require_width(fragment, index, *cond, 1, "load condition")?;
            }
        }
        Node::LoadExcl { dst, event, .. } => {
            require_width(
                fragment,
                index,
                *dst,
                event.request().data_width_bits,
                "load result",
            )?;
        }
        Node::Store { .. } => {}
        Node::StoreCond { cond, .. } => {
            require_width(fragment, index, *cond, 1, "store condition")?;
        }
        Node::ProbeWrite { cond, .. } => {
            if let Some(cond) = cond {
                require_width(fragment, index, *cond, 1, "write-probe condition")?;
            }
        }
        Node::WriteReg { reg, value, .. } | Node::WriteRegCond { reg, value, .. } => {
            require_width(fragment, index, *value, reg.bits, "register value")?;
            if let Node::WriteRegCond { cond, .. } = node {
                require_width(fragment, index, *cond, 1, "register-write condition")?;
            }
        }
        Node::IndexedRegisterRead {
            bank,
            index: selector,
        } => {
            require_width(
                fragment,
                index,
                *selector,
                bank.index_bits(),
                "indexed-register selector",
            )?;
        }
        Node::IndexedRegisterWrite {
            bank,
            index: selector,
            value,
        } => {
            require_width(
                fragment,
                index,
                *selector,
                bank.index_bits(),
                "indexed-register selector",
            )?;
            require_width(
                fragment,
                index,
                *value,
                bank.element_bits(),
                "indexed-register value",
            )?;
        }
        Node::FpBinOpStatus {
            dst,
            status,
            a,
            b,
            bits,
            control,
            ..
        } => {
            for value in [*a, *b, *dst] {
                require_width(fragment, index, value, *bits, "binary FP operand/result")?;
            }
            require_width(fragment, index, *status, 32, "binary FP status")?;
            if let Some((value, width)) = control {
                require_width(fragment, index, *value, *width, "binary FP control")?;
            }
        }
        Node::FpBinOp {
            dst, a, b, bits, ..
        } => {
            require_width(fragment, index, *a, *bits, "left FP operand")?;
            require_width(fragment, index, *b, *bits, "right FP operand")?;
            require_width(fragment, index, *dst, *bits, "FP result")?;
        }
        Node::FpUnary {
            dst,
            status,
            kind,
            value,
            from_bits,
            to_bits,
            control,
            ..
        } => {
            require_width(fragment, index, *value, *from_bits, "FP unary input")?;
            if matches!(kind, crate::ir::FpUnaryKind::Unary(_)) {
                require_width(fragment, index, *value, *to_bits, "FP unary input")?;
            }
            require_width(fragment, index, *dst, *to_bits, "FP unary result")?;
            if let Some(status) = status {
                require_width(fragment, index, *status, 32, "FP exception status")?;
            }
            if let Some((value, width)) = control {
                require_width(fragment, index, *value, *width, "FP control")?;
            }
        }
        Node::FpCompare {
            dst,
            status,
            a,
            b,
            bits,
            ..
        } => {
            for value in [*a, *b] {
                require_width(fragment, index, value, *bits, "FP compare input")?;
            }
            require_width(fragment, index, *dst, 1, "FP compare result")?;
            if let Some(status) = status {
                require_width(fragment, index, *status, 32, "FP exception status")?;
            }
        }
        Node::FpFma {
            dst,
            a,
            b,
            c,
            bits,
            control,
            ..
        } => {
            for value in [*a, *b, *c, *dst] {
                require_width(fragment, index, value, *bits, "FMA operand/result")?;
            }
            if let Some((value, width)) = control {
                require_width(fragment, index, *value, *width, "FMA control")?;
            }
        }
        Node::FpFmaStatus {
            dst,
            status,
            a,
            b,
            c,
            bits,
            control,
            ..
        } => {
            for value in [*a, *b, *c, *dst] {
                require_width(fragment, index, value, *bits, "FMA operand/result")?;
            }
            require_width(fragment, index, *status, 32, "FMA exception status")?;
            if let Some((value, width)) = control {
                require_width(fragment, index, *value, *width, "FMA control")?;
            }
        }
        Node::Intrinsic {
            dst,
            descriptor,
            args,
            ..
        } => {
            match (dst, descriptor.outputs.as_slice()) {
                (Some(dst), [output]) => {
                    require_width(fragment, index, *dst, output.bits, "intrinsic result")?;
                }
                (None, []) => {}
                _ => return Err(AnalysisError::InvalidIntrinsicOutputs { node: index }),
            }
            validate_intrinsic_inputs(fragment, index, args.as_ref(), descriptor.as_ref())?;
        }
        Node::IntrinsicMulti {
            dsts,
            descriptor,
            args,
            ..
        } => {
            if dsts.len() != descriptor.outputs.len() {
                return Err(AnalysisError::InvalidIntrinsicOutputs { node: index });
            }
            for (&dst, output) in dsts.iter().zip(&descriptor.outputs) {
                require_width(fragment, index, dst, output.bits, "intrinsic result")?;
            }
            validate_intrinsic_inputs(fragment, index, args.as_ref(), descriptor.as_ref())?;
        }
        Node::AtomicRmw {
            dst, value, event, ..
        } => {
            let bits = event.request().data_width_bits;
            require_width(fragment, index, *value, bits, "atomic value")?;
            require_width(fragment, index, *dst, bits, "atomic result")?;
        }
        Node::AtomicCmpxchg {
            old,
            ok,
            expected,
            desired,
            event,
            ..
        } => {
            let bits = event.request().data_width_bits;
            require_width(fragment, index, *expected, bits, "expected value")?;
            require_width(fragment, index, *desired, bits, "desired value")?;
            require_width(fragment, index, *old, bits, "old value")?;
            require_width(fragment, index, *ok, 1, "success result")?;
        }
        Node::StoreExcl {
            dst, value, event, ..
        } => {
            require_width(
                fragment,
                index,
                *value,
                event.request().data_width_bits,
                "exclusive-store value",
            )?;
            require_width(fragment, index, *dst, 1, "exclusive-store result")?;
        }
        Node::Fence { .. } | Node::ClearReservation { .. } | Node::Commit | Node::Fault { .. } => {}
        Node::TrapIf { cond, .. } => {
            require_width(fragment, index, *cond, 1, "trap condition")?;
        }
        Node::Require { pred, .. } => {
            require_width(fragment, index, *pred, 1, "requirement predicate")?;
        }
    }
    Ok(())
}

fn validate_control_widths(fragment: &Fragment) -> Result<(), AnalysisError> {
    let check_one = |value: ValueId, role: &'static str| {
        let actual = width(fragment, value);
        if actual == 1 {
            Ok(())
        } else {
            Err(AnalysisError::WidthMismatch {
                node: fragment.nodes.len(),
                role,
                expected: 1,
                actual,
            })
        }
    };
    let check_guard = |guard: &ControlGuard<ValueId>| match guard {
        ControlGuard::When(value) | ControlGuard::Unless(value) => {
            check_one(*value, "control condition")
        }
        ControlGuard::Always
        | ControlGuard::SelectorEquals { .. }
        | ControlGuard::SelectorDefault { .. } => Ok(()),
        _ => Ok(()),
    };
    match fragment.control.inner() {
        ControlTransferInner::Edges(edges) => {
            for successor in edges.successors() {
                check_guard(successor.guard())?;
            }
        }
        ControlTransferInner::Call(call) => check_guard(call.target().guard())?,
        ControlTransferInner::Repeat(repeat) => {
            check_one(*repeat.condition(), "loop condition")?;
            check_guard(repeat.exit().guard())?;
        }
        ControlTransferInner::LoopLatch(latch) => {
            check_one(*latch.condition(), "loop condition")?;
        }
    }
    Ok(())
}

/// A domain constrains values without pinning a choice or changing its scope.
fn choice_facts(bits: u16, domain: ChoiceDomain) -> ValueFacts {
    let (known, range) = match domain {
        ChoiceDomain::Masked {
            known_zero,
            known_one,
        } => (
            KnownBits::from_limb_slices(bits, known_zero, known_one)
                .expect("validated choice domain"),
            None,
        ),
        ChoiceDomain::UnsignedRange { min, max } => {
            let range = UnsignedRange::from_limbs(bits, min, max).expect("validated choice range");
            let min = range.minimum_limbs();
            let max = range.maximum_limbs();
            // Below the most significant differing bit, the interval can
            // span both bit values, even if the endpoints agree there.
            let mut zero = [0; LIMBS];
            let mut one = [0; LIMBS];
            for (i, (&min, &max)) in min.iter().zip(max).enumerate().rev() {
                let same_prefix = !u64::MAX
                    .checked_shr((min ^ max).leading_zeros())
                    .unwrap_or(0);
                zero[i] = !min & same_prefix;
                one[i] = min & same_prefix;
                if min != max {
                    break;
                }
            }
            (
                KnownBits::from_full_masks(bits, zero, one).unwrap(),
                Some(range),
            )
        }
        ChoiceDomain::Finite(values) => {
            let (first, rest) = values
                .split_first()
                .expect("validated finite choice domain");
            let mut known = constant(bits, first.limbs);
            let mut range = UnsignedRange::singleton_limbs(bits, first.limbs).unwrap();
            for value in rest {
                known = join(known, constant(bits, value.limbs));
                range = range
                    .hull(UnsignedRange::singleton_limbs(bits, value.limbs).unwrap())
                    .unwrap();
            }
            (known, Some(range))
        }
        _ => (unknown(bits), None),
    };
    ValueFacts::with_known_and_range(
        known,
        range,
        Flags {
            choice_dependent: true,
            ..Flags::default()
        },
    )
}

fn transfer_node(fragment: &Fragment, node: &Node, analysis: &mut KnownBitsAnalysis) {
    match node {
        Node::Const { dst, value } => {
            analysis.insert(
                *dst,
                ValueFacts::with_known(
                    constant(width(fragment, *dst), &[*value]),
                    Flags::default(),
                ),
            );
        }
        Node::WideConst { dst, limbs, .. } => {
            analysis.insert(
                *dst,
                ValueFacts::with_known(constant(width(fragment, *dst), limbs), Flags::default()),
            );
        }
        Node::OpaqueValue { dst } => {
            analysis.insert(*dst, ValueFacts::unknown(width(fragment, *dst)));
        }
        Node::Choice { dst, spec } => {
            analysis.insert(
                *dst,
                choice_facts(width(fragment, *dst), spec.request.domain),
            );
        }
        Node::ReadReg { dst, .. } => {
            analysis.insert(*dst, ValueFacts::unknown(width(fragment, *dst)));
        }
        Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } => {
            let left = analysis.get(*a).expect("validated definition").clone();
            let right = analysis.get(*b).expect("validated definition").clone();
            let facts = transfer_binop(
                *op,
                analysis.same_value(*a, *b),
                &left,
                &right,
                *bits,
                width(fragment, *dst),
            );
            analysis.insert(*dst, facts);
        }
        Node::UnOp { dst, op, a, bits } => {
            let input = analysis.get(*a).expect("validated definition").clone();
            analysis.insert(*dst, transfer_unop(*op, &input, *bits));
        }
        Node::Compare { dst, op, a, b } => {
            let left = analysis.get(*a).expect("validated definition").clone();
            let right = analysis.get(*b).expect("validated definition").clone();
            analysis.insert(
                *dst,
                transfer_compare(*op, analysis.same_value(*a, *b), &left, &right),
            );
        }
        Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } => {
            let input = analysis.get(*a).expect("validated definition").clone();
            let known = match kind {
                ConvertKind::Zext => input.known.zext(*to_bits),
                ConvertKind::Sext => input.known.sext(*to_bits),
                ConvertKind::Trunc => input.known.trunc(*to_bits),
            }
            .expect("conversion widths were validated");
            let range = input.unsigned_range.and_then(|range| match kind {
                ConvertKind::Zext => range.zext(*to_bits),
                ConvertKind::Sext => range.sext(*to_bits),
                ConvertKind::Trunc => range.trunc(*to_bits),
            });
            analysis.insert(
                *dst,
                ValueFacts::with_known_and_range(known, range, input.flags()),
            );
        }
        Node::Select {
            dst,
            cond,
            if_true,
            if_false,
        } => {
            let condition = analysis.get(*cond).expect("validated definition").clone();
            let when_true = analysis
                .get(*if_true)
                .expect("validated definition")
                .clone();
            let when_false = analysis
                .get(*if_false)
                .expect("validated definition")
                .clone();
            let selected = exact_low_u64(&condition.known).and_then(|value| match value {
                0 => Some(&when_false),
                1 => Some(&when_true),
                _ => None,
            });
            let (known, range, flags) = if let Some(selected) = selected {
                (
                    selected.known,
                    selected.unsigned_range,
                    condition.flags().union(selected.flags()),
                )
            } else {
                (
                    join(when_true.known, when_false.known),
                    when_true
                        .unsigned_range
                        .zip(when_false.unsigned_range)
                        .and_then(|(left, right)| left.hull(right)),
                    condition
                        .flags()
                        .union(when_true.flags())
                        .union(when_false.flags()),
                )
            };
            analysis.insert(*dst, ValueFacts::with_known_and_range(known, range, flags));
        }
        Node::ExtractElement {
            dst,
            vector,
            lane,
            element_bits,
        } => {
            let input = analysis.get(*vector).expect("validated definition").clone();
            let known = input
                .known
                .extract_lane(*lane, *element_bits)
                .expect("lane contract was validated");
            analysis.insert(*dst, ValueFacts::with_known(known, input.flags()));
        }
        Node::InsertElement {
            dst,
            vector,
            element,
            lane,
            ..
        } => {
            let packed = analysis.get(*vector).expect("validated definition").clone();
            let inserted = analysis
                .get(*element)
                .expect("validated definition")
                .clone();
            let known = packed
                .known
                .insert_lane(*lane, inserted.known)
                .expect("lane contract was validated");
            analysis.insert(
                *dst,
                ValueFacts::with_known(known, packed.flags().union(inserted.flags())),
            );
        }

        // Effectful and opaque definitions retain no value bits.  Taint and
        // partial-operation definedness still flow through their operands.
        Node::Load { dst, addr, .. } | Node::LoadExcl { dst, addr, .. } => {
            insert_opaque(fragment, analysis, *dst, &[*addr]);
        }
        Node::LoadTry {
            dst,
            fault,
            addr,
            cond,
            ..
        } => {
            insert_opaque(fragment, analysis, *dst, &[*addr, *cond]);
            insert_opaque(fragment, analysis, *fault, &[*addr, *cond]);
        }
        Node::LoadCond {
            dst, addr, cond, ..
        } => insert_opaque(fragment, analysis, *dst, &[*addr, *cond]),
        Node::FpUnary { .. } | Node::FpCompare { .. } => {
            for output in node.outputs() {
                insert_opaque(fragment, analysis, output, &node.inputs());
            }
        }
        Node::FpBinOpStatus { dst, status, .. } => {
            insert_opaque(fragment, analysis, *dst, &node.inputs());
            insert_opaque(fragment, analysis, *status, &node.inputs());
        }
        Node::FpBinOp { dst, a, b, .. } => {
            insert_opaque(fragment, analysis, *dst, &[*a, *b]);
        }
        Node::FpFma { dst, .. } => {
            insert_opaque(fragment, analysis, *dst, &node.inputs());
        }
        Node::FpFmaStatus { dst, status, .. } => {
            insert_opaque(fragment, analysis, *dst, &node.inputs());
            insert_opaque(fragment, analysis, *status, &node.inputs());
        }
        Node::Intrinsic {
            dst: Some(dst),
            descriptor,
            args,
            ..
        } => {
            insert_structured_opaque(fragment, analysis, *dst, args.as_ref(), descriptor.as_ref());
        }
        Node::Intrinsic { dst: None, .. } => {}
        Node::IntrinsicMulti {
            dsts,
            args,
            descriptor,
            ..
        } => {
            let mut flags = flags_for(analysis, args.as_ref());
            flags.choice_dependent |= !descriptor.fidelity.choice_kinds.is_empty();
            for &dst in dsts.iter() {
                analysis.insert(
                    dst,
                    ValueFacts::with_known(unknown(width(fragment, dst)), flags),
                );
            }
        }
        Node::AtomicRmw {
            dst, addr, value, ..
        } => insert_opaque(fragment, analysis, *dst, &[*addr, *value]),
        Node::AtomicCmpxchg {
            old,
            ok,
            addr,
            expected,
            desired,
            ..
        } => {
            let inputs = [*addr, *expected, *desired];
            let flags = flags_for(analysis, &inputs);
            for dst in [*old, *ok] {
                analysis.insert(
                    dst,
                    ValueFacts::with_known(unknown(width(fragment, dst)), flags),
                );
            }
        }
        Node::StoreExcl {
            dst, addr, value, ..
        } => insert_opaque(fragment, analysis, *dst, &[*addr, *value]),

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
        | Node::Require { .. } => {}
    }
}

fn insert_opaque(
    fragment: &Fragment,
    analysis: &mut KnownBitsAnalysis,
    dst: ValueId,
    inputs: &[ValueId],
) {
    let flags = flags_for(analysis, inputs);
    analysis.insert(
        dst,
        ValueFacts::with_known(unknown(width(fragment, dst)), flags),
    );
}

fn insert_structured_opaque(
    fragment: &Fragment,
    analysis: &mut KnownBitsAnalysis,
    dst: ValueId,
    inputs: &[ValueId],
    descriptor: &architectura_core::OpaqueIntrinsic,
) {
    let mut flags = flags_for(analysis, inputs);
    flags.choice_dependent |= !descriptor.fidelity.choice_kinds.is_empty();
    analysis.insert(
        dst,
        ValueFacts::with_known(unknown(width(fragment, dst)), flags),
    );
}

fn flags_for(analysis: &KnownBitsAnalysis, inputs: &[ValueId]) -> Flags {
    inputs.iter().fold(Flags::default(), |flags, value| {
        flags.union(
            analysis
                .get(*value)
                .expect("validated use-before-definition")
                .flags(),
        )
    })
}

pub(super) enum ReflexiveBinOp {
    Operand,
    Zero,
    Ones,
}

pub(super) fn reflexive_binop(op: BinOp) -> Option<ReflexiveBinOp> {
    match op {
        BinOp::And | BinOp::Or | BinOp::UMin | BinOp::UMax | BinOp::SMin | BinOp::SMax => {
            Some(ReflexiveBinOp::Operand)
        }
        BinOp::Sub | BinOp::Xor | BinOp::AndNot | BinOp::SubSatU | BinOp::SubSatS => {
            Some(ReflexiveBinOp::Zero)
        }
        BinOp::Xnor | BinOp::OrNot => Some(ReflexiveBinOp::Ones),
        _ => None,
    }
}

fn transfer_binop(
    op: BinOp,
    same_value: bool,
    left: &ValueFacts,
    right: &ValueFacts,
    operand_bits: u16,
    result_bits: u16,
) -> ValueFacts {
    let mut flags = left.flags().union(right.flags());
    if same_value
        && !flags.may_be_invalid
        && let Some(result) = reflexive_binop(op)
    {
        return match result {
            ReflexiveBinOp::Operand => {
                ValueFacts::with_known_and_range(left.known, left.unsigned_range, flags)
            }
            ReflexiveBinOp::Zero => ValueFacts::with_known(constant(result_bits, &[]), flags),
            ReflexiveBinOp::Ones => {
                ValueFacts::with_known(constant(result_bits, &[u64::MAX; LIMBS]), flags)
            }
        };
    }
    if result_bits <= MAX_EXACT_BITS
        && let (Some(left), Some(right)) = (exact_value(left.known), exact_value(right.known))
    {
        return match evaluate_binop(op, left, right).expect("validated widths fit the evaluator") {
            ExactEval::Value(value) => ValueFacts::with_known(known_from_exact(value), flags),
            ExactEval::Invalid(_) => {
                flags.may_be_invalid = true;
                ValueFacts::with_known(unknown(result_bits), flags)
            }
            _ => ValueFacts::with_known(unknown(result_bits), flags),
        };
    }
    let shift_counts = if matches!(
        op,
        BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror
    ) {
        right.in_range_shift_counts(operand_bits)
    } else {
        None
    };
    let known = match op {
        BinOp::And => left.known.and(right.known).expect("validated widths"),
        BinOp::Or => left.known.or(right.known).expect("validated widths"),
        BinOp::Xor => left.known.xor(right.known).expect("validated widths"),
        BinOp::AndNot => left.known.and_not(right.known).expect("validated widths"),
        BinOp::OrNot => left.known.or_not(right.known).expect("validated widths"),
        BinOp::Xnor => left.known.xnor(right.known).expect("validated widths"),
        // The result is always one of the two operands, so the bits both agree
        // on are known — the same fact a `Select` between them would give.
        BinOp::SMin | BinOp::SMax | BinOp::UMin | BinOp::UMax => {
            left.known.join(right.known).expect("validated widths")
        }
        BinOp::Add => left.known.add(right.known).expect("validated widths"),
        BinOp::Sub => left.known.sub(right.known).expect("validated widths"),
        BinOp::Mul => transfer_multiply(left.known, right.known, result_bits, false),
        BinOp::MulWideU => transfer_multiply(left.known, right.known, result_bits, false),
        BinOp::MulWideS => transfer_multiply(left.known, right.known, result_bits, true),
        BinOp::UDiv | BinOp::URem | BinOp::SDiv | BinOp::SRem => {
            let evaluator_may_be_invalid = binop_may_be_invalid(
                op,
                exact_value(left.known),
                exact_value(right.known),
                operand_bits,
            )
            .expect("validated widths fit the evaluator");
            let divisor_nonzero = definitely_nonzero(&right.known)
                || right
                    .unsigned_range
                    .is_some_and(UnsignedRange::minimum_is_nonzero);
            let signed_overflow = matches!(op, BinOp::SDiv | BinOp::SRem)
                && can_be_signed_min(&left.known)
                && can_be_all_ones(&right.known);
            if evaluator_may_be_invalid && (!divisor_nonzero || signed_overflow) {
                flags.may_be_invalid = true;
            }
            if divisor_nonzero && !signed_overflow {
                transfer_div_rem(op, left.known, right.known)
            } else {
                unknown(result_bits)
            }
        }
        BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror => {
            let evaluator_may_be_invalid = binop_may_be_invalid(
                op,
                exact_value(left.known),
                exact_value(right.known),
                operand_bits,
            )
            .expect("validated widths fit the evaluator");
            let count = exact_shift_count(&right.known);
            if evaluator_may_be_invalid && shift_counts.is_none() {
                flags.may_be_invalid = true;
            }
            match count.filter(|count| *count < operand_bits) {
                Some(count) => match op {
                    BinOp::Shl => left.known.shl(count).expect("safe shift count"),
                    BinOp::LShr => left.known.lshr(count).expect("safe shift count"),
                    BinOp::AShr => left.known.ashr(count).expect("safe shift count"),
                    BinOp::Rol => left.known.rol(count).expect("safe rotate count"),
                    BinOp::Ror => left.known.ror(count).expect("safe rotate count"),
                    _ => unreachable!(),
                },
                None if op == BinOp::LShr => {
                    let min = shift_counts.map_or(0, |(min, _)| min);
                    unknown(result_bits).lshr(min).expect("safe shift count")
                }
                None => unknown(result_bits),
            }
        }
        BinOp::AddSatS | BinOp::AddSatU | BinOp::SubSatS | BinOp::SubSatU => {
            transfer_saturating(op, left.known, right.known)
        }
        _ => unknown(result_bits),
    };
    let range = match op {
        BinOp::And => match (left.unsigned_range, right.unsigned_range) {
            (Some(left), Some(right)) => left.bitand_upper_bound(right),
            (Some(range), None) | (None, Some(range)) => Some(range.with_zero_minimum()),
            (None, None) => None,
        },
        BinOp::Add => zip_value_ranges(left, right, UnsignedRange::add),
        BinOp::Sub => zip_value_ranges(left, right, UnsignedRange::sub),
        BinOp::Mul | BinOp::MulWideU => zip_value_ranges(left, right, |left, right| {
            left.multiply_to(right, result_bits)
        }),
        BinOp::UDiv => zip_value_ranges(left, right, UnsignedRange::udiv),
        BinOp::URem => zip_value_ranges(left, right, UnsignedRange::urem),
        BinOp::Shl => left
            .unsigned_range
            .and_then(|range| exact_shift_count(&right.known).and_then(|count| range.shl(count))),
        BinOp::LShr => left.unsigned_range.and_then(|range| {
            let (min, max) = shift_counts?;
            if min == max {
                range.lshr(min)
            } else {
                // Unsigned right shift increases with the source and
                // decreases with the count, even when the two correlate.
                UnsignedRange::from_limbs(
                    result_bits,
                    range.lshr(max)?.minimum_limbs(),
                    range.lshr(min)?.maximum_limbs(),
                )
            }
        }),
        BinOp::AShr => left
            .unsigned_range
            .and_then(|range| exact_shift_count(&right.known).and_then(|count| range.ashr(count))),
        BinOp::UMin => zip_value_ranges(left, right, UnsignedRange::unsigned_min),
        BinOp::UMax => zip_value_ranges(left, right, UnsignedRange::unsigned_max),
        _ => None,
    };
    ValueFacts::with_known_and_range(known, range, flags)
}

fn zip_value_ranges(
    left: &ValueFacts,
    right: &ValueFacts,
    transfer: impl FnOnce(UnsignedRange, UnsignedRange) -> Option<UnsignedRange>,
) -> Option<UnsignedRange> {
    transfer(left.unsigned_range?, right.unsigned_range?)
}

fn transfer_unop(op: UnOp, input: &ValueFacts, bits: u16) -> ValueFacts {
    if let Some(value) = exact_value(input.known) {
        return match evaluate_unop(op, value).expect("validated widths fit the evaluator") {
            ExactEval::Value(value) => {
                ValueFacts::with_known(known_from_exact(value), input.flags())
            }
            ExactEval::Invalid(_) => {
                let mut flags = input.flags();
                flags.may_be_invalid = true;
                ValueFacts::with_known(unknown(bits), flags)
            }
            _ => ValueFacts::with_known(unknown(bits), input.flags()),
        };
    }
    let mut flags = input.flags();
    if unop_may_be_invalid(op, bits).expect("validated width fits the evaluator") {
        flags.may_be_invalid = true;
    }
    let known = match op {
        UnOp::Not => input.known.not(),
        UnOp::Neg => input.known.neg(),
        UnOp::Bswap if bits.is_multiple_of(8) => {
            input.known.byte_swap().expect("byte width was validated")
        }
        UnOp::BitReverse => input.known.bit_reverse(),
        UnOp::Popcnt => input.known.population_count(),
        UnOp::Clz => input.known.count_leading_zeros(),
        UnOp::Ctz => input.known.count_trailing_zeros(),
        _ => unknown(bits),
    };
    let range = match op {
        UnOp::Popcnt => Some(input.known.population_count_bounds()),
        UnOp::Clz => Some(input.known.count_leading_zeros_bounds()),
        UnOp::Ctz => Some(input.known.count_trailing_zeros_bounds()),
        _ => None,
    }
    .and_then(|(minimum, maximum)| UnsignedRange::new(bits, minimum, maximum));
    ValueFacts::with_known_and_range(known, range, flags)
}

fn transfer_compare(
    op: CmpOp,
    same_value: bool,
    left: &ValueFacts,
    right: &ValueFacts,
) -> ValueFacts {
    let flags = left.flags().union(right.flags());
    if let (Some(left), Some(right)) = (exact_value(left.known), exact_value(right.known)) {
        return match evaluate_compare(op, left, right).expect("validated widths fit the evaluator")
        {
            ExactEval::Value(value) => ValueFacts::with_known(known_from_exact(value), flags),
            _ => ValueFacts::with_known(unknown(1), flags),
        };
    }
    let reflexive = same_value
        .then(|| reflexive_compare(op, !flags.may_be_invalid))
        .flatten();
    let result = match op {
        _ if reflexive.is_some() => reflexive,
        _ => prove_known_bits_compare(op, left.known, right.known).or_else(|| {
            prove_unsigned_range_compare(op, left.unsigned_range?, right.unsigned_range?)
        }),
    };
    ValueFacts::with_known(
        result.map_or_else(|| unknown(1), |value| constant(1, &[u64::from(value)])),
        flags,
    )
}

/// Decide a comparison from operand KnownBits alone.
///
/// This is deliberately shared by fragment analysis and the expression arena:
/// both domains use the same unsigned/signed extrema instead of maintaining
/// subtly different comparison transfers.
pub fn prove_known_bits_compare(op: CmpOp, left: KnownBits, right: KnownBits) -> Option<bool> {
    if left.width() != right.width() {
        return None;
    }
    match op {
        CmpOp::Eq => {
            if left.conflicts(&right) {
                Some(false)
            } else if left.is_constant() && right.is_constant() {
                Some(left == right)
            } else {
                None
            }
        }
        CmpOp::Ne => {
            if left.conflicts(&right) {
                Some(true)
            } else if left.is_constant() && right.is_constant() {
                Some(left != right)
            } else {
                None
            }
        }
        CmpOp::ULt => prove_order(left, right, false, OrderingTest::Lt),
        CmpOp::ULe => prove_order(left, right, false, OrderingTest::Le),
        CmpOp::UGt => prove_order(left, right, false, OrderingTest::Gt),
        CmpOp::UGe => prove_order(left, right, false, OrderingTest::Ge),
        CmpOp::SLt => prove_order(left, right, true, OrderingTest::Lt),
        CmpOp::SLe => prove_order(left, right, true, OrderingTest::Le),
        CmpOp::SGt => prove_order(left, right, true, OrderingTest::Gt),
        CmpOp::SGe => prove_order(left, right, true, OrderingTest::Ge),
        _ => None,
    }
}

/// Decide signed greater-than from known-bit extrema without exposing the IR
/// comparison enum to consumers that only need this one semantic predicate.
///
/// Packed-compare analyses use this narrow entry point to share the same
/// signed-bound proof as scalar fragment and expression analysis.
pub fn prove_known_bits_signed_greater(left: KnownBits, right: KnownBits) -> Option<bool> {
    prove_known_bits_compare(CmpOp::SGt, left, right)
}

/// Decide an unsigned comparison from full-width interval facts alone.
pub fn prove_unsigned_range_compare(
    op: CmpOp,
    left: UnsignedRange,
    right: UnsignedRange,
) -> Option<bool> {
    if left.width() != right.width() {
        return None;
    }
    let maximum_left_vs_minimum_right = left.maximum_cmp_minimum(right)?;
    let minimum_left_vs_maximum_right = left.minimum_cmp_maximum(right)?;
    match op {
        CmpOp::Eq => {
            if maximum_left_vs_minimum_right == Ordering::Less
                || minimum_left_vs_maximum_right == Ordering::Greater
            {
                Some(false)
            } else {
                left.singleton_values_equal(right)
            }
        }
        CmpOp::Ne => {
            if maximum_left_vs_minimum_right == Ordering::Less
                || minimum_left_vs_maximum_right == Ordering::Greater
            {
                Some(true)
            } else {
                left.singleton_values_equal(right).map(|equal| !equal)
            }
        }
        CmpOp::ULt => {
            if maximum_left_vs_minimum_right == Ordering::Less {
                Some(true)
            } else if minimum_left_vs_maximum_right != Ordering::Less {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::ULe => {
            if maximum_left_vs_minimum_right != Ordering::Greater {
                Some(true)
            } else if minimum_left_vs_maximum_right == Ordering::Greater {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::UGt => {
            if minimum_left_vs_maximum_right == Ordering::Greater {
                Some(true)
            } else if maximum_left_vs_minimum_right != Ordering::Greater {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::UGe => {
            if minimum_left_vs_maximum_right != Ordering::Less {
                Some(true)
            } else if maximum_left_vs_minimum_right == Ordering::Less {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Compatibility name for the original compact-range API.
pub use prove_unsigned_range_compare as prove_small_unsigned_range_compare;

#[derive(Clone, Copy)]
enum OrderingTest {
    Lt,
    Le,
    Gt,
    Ge,
}

fn prove_order(
    left: KnownBits,
    right: KnownBits,
    signed: bool,
    test: OrderingTest,
) -> Option<bool> {
    let (left_min, left_max) = if signed {
        signed_bounds(left)
    } else {
        (minimum(left), maximum(left))
    };
    let (right_min, right_max) = if signed {
        signed_bounds(right)
    } else {
        (minimum(right), maximum(right))
    };
    let cmp = |a: &Raw, b: &Raw| {
        if signed {
            a.cmp_signed(b)
        } else {
            a.cmp_unsigned(b)
        }
    };

    match test {
        OrderingTest::Lt => {
            if cmp(&left_max, &right_min) == Ordering::Less {
                Some(true)
            } else if cmp(&left_min, &right_max) != Ordering::Less {
                Some(false)
            } else {
                None
            }
        }
        OrderingTest::Le => {
            if cmp(&left_max, &right_min) != Ordering::Greater {
                Some(true)
            } else if cmp(&left_min, &right_max) == Ordering::Greater {
                Some(false)
            } else {
                None
            }
        }
        OrderingTest::Gt => prove_order(right, left, signed, OrderingTest::Lt),
        OrderingTest::Ge => prove_order(right, left, signed, OrderingTest::Le),
    }
}

fn transfer_multiply(
    left: KnownBits,
    right: KnownBits,
    result_bits: u16,
    signed_wide: bool,
) -> KnownBits {
    if let (Some(left), Some(right)) = (Raw::from_known(left), Raw::from_known(right)) {
        return left.multiply(right, result_bits, signed_wide).into_known();
    }

    // 2-adic valuation is additive: known low zero runs survive even when no
    // other product bits are knowable.
    let zeros = trailing_known_zeros(left)
        .saturating_add(trailing_known_zeros(right))
        .min(result_bits);
    let mut known_zero = [0; LIMBS];
    for bit in 0..zeros {
        set_mask_bit(&mut known_zero, bit);
    }
    from_masks(result_bits, known_zero, [0; LIMBS])
}

fn transfer_div_rem(op: BinOp, left: KnownBits, right: KnownBits) -> KnownBits {
    if let (Some(dividend), Some(divisor)) = (Raw::from_known(left), Raw::from_known(right)) {
        let result = match op {
            BinOp::UDiv => dividend.unsigned_div_rem(divisor).0,
            BinOp::URem => dividend.unsigned_div_rem(divisor).1,
            BinOp::SDiv => dividend.signed_div_rem(divisor).0,
            BinOp::SRem => dividend.signed_div_rem(divisor).1,
            _ => unreachable!(),
        };
        return result.into_known();
    }

    if exact_is_one(right) {
        return match op {
            BinOp::UDiv | BinOp::SDiv => left,
            BinOp::URem | BinOp::SRem => constant(left.width(), &[]),
            _ => unreachable!(),
        };
    }
    if matches!(op, BinOp::SRem) && right.is_all_ones() {
        return constant(left.width(), &[]);
    }
    unknown(left.width())
}

fn transfer_saturating(op: BinOp, left: KnownBits, right: KnownBits) -> KnownBits {
    let (Some(left), Some(right)) = (Raw::from_known(left), Raw::from_known(right)) else {
        return unknown(left.width());
    };
    let result = match op {
        BinOp::AddSatU => {
            let sum = left.wrapping_add(right);
            if sum.cmp_unsigned(&left) == Ordering::Less {
                Raw::all_ones(left.width)
            } else {
                sum
            }
        }
        BinOp::SubSatU => {
            if left.cmp_unsigned(&right) == Ordering::Less {
                Raw::zero(left.width)
            } else {
                left.wrapping_sub(right)
            }
        }
        BinOp::AddSatS => {
            let sum = left.wrapping_add(right);
            let overflow = left.sign() == right.sign() && sum.sign() != left.sign();
            if overflow {
                if left.sign() {
                    Raw::signed_min(left.width)
                } else {
                    Raw::signed_max(left.width)
                }
            } else {
                sum
            }
        }
        BinOp::SubSatS => {
            let difference = left.wrapping_sub(right);
            let overflow = left.sign() != right.sign() && difference.sign() != left.sign();
            if overflow {
                if left.sign() {
                    Raw::signed_min(left.width)
                } else {
                    Raw::signed_max(left.width)
                }
            } else {
                difference
            }
        }
        _ => unreachable!(),
    };
    result.into_known()
}

fn definitely_nonzero(bits: &KnownBits) -> bool {
    bits.is_known_nonzero()
}

fn exact_is_one(bits: KnownBits) -> bool {
    bits.constant_limbs()
        .is_some_and(|limbs| limbs.first() == Some(&1) && limbs[1..].iter().all(|limb| *limb == 0))
}

fn can_be_signed_min(bits: &KnownBits) -> bool {
    let mut limbs = [0; LIMBS];
    let sign = bits.width() - 1;
    set_mask_bit(&mut limbs, sign);
    !bits.conflicts(&constant(bits.width(), &limbs))
}

fn can_be_all_ones(bits: &KnownBits) -> bool {
    !bits.conflicts(&constant(bits.width(), &[u64::MAX; LIMBS]))
}

fn exact_shift_count(bits: &KnownBits) -> Option<u16> {
    bits.constant_u16()
}

fn exact_low_u64(bits: &KnownBits) -> Option<u64> {
    let limbs = bits.constant_limbs()?;
    limbs[1..].iter().all(|limb| *limb == 0).then_some(limbs[0])
}

fn trailing_known_zeros(bits: KnownBits) -> u16 {
    for bit in 0..bits.width() {
        let limb = usize::from(bit / 64);
        let offset = bit % 64;
        if bits.known_zero_limb(limb).expect("active limb") & (1_u64 << offset) == 0 {
            return bit;
        }
    }
    bits.width()
}

fn minimum(bits: KnownBits) -> Raw {
    Raw::new(bits.width(), bits.unsigned_min_full_limbs())
}

fn maximum(bits: KnownBits) -> Raw {
    Raw::new(bits.width(), bits.unsigned_max_full_limbs())
}

fn signed_bounds(bits: KnownBits) -> (Raw, Raw) {
    let sign_bit = bits.width() - 1;
    let sign_limb = usize::from(sign_bit / 64);
    let sign_mask = 1_u64 << (sign_bit % 64);
    let sign_zero = bits.known_zero_limb(sign_limb).unwrap() & sign_mask != 0;
    let sign_one = bits.known_one_limb(sign_limb).unwrap() & sign_mask != 0;

    if sign_zero || sign_one {
        return (minimum(bits), maximum(bits));
    }

    let mut min = bits.unsigned_min_full_limbs();
    min[sign_limb] |= sign_mask;
    let mut max = bits.unsigned_max_full_limbs();
    max[sign_limb] &= !sign_mask;
    (Raw::new(bits.width(), min), Raw::new(bits.width(), max))
}

fn compare_unsigned_limbs(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> Ordering {
    for index in (0..LIMBS).rev() {
        match a[index].cmp(&b[index]) {
            Ordering::Equal => {}
            ordering => return ordering,
        }
    }
    Ordering::Equal
}

fn set_mask_bit(limbs: &mut [u64; LIMBS], bit: u16) {
    limbs[usize::from(bit / 64)] |= 1_u64 << (bit % 64);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Raw {
    width: u16,
    limbs: [u64; LIMBS],
}

impl Raw {
    fn new(width: u16, mut limbs: [u64; LIMBS]) -> Self {
        mask_raw(&mut limbs, width);
        Self { width, limbs }
    }

    fn zero(width: u16) -> Self {
        Self::new(width, [0; LIMBS])
    }

    fn all_ones(width: u16) -> Self {
        let mut limbs = [u64::MAX; LIMBS];
        mask_raw(&mut limbs, width);
        Self { width, limbs }
    }

    fn signed_min(width: u16) -> Self {
        let mut limbs = [0; LIMBS];
        set_mask_bit(&mut limbs, width - 1);
        Self::new(width, limbs)
    }

    fn signed_max(width: u16) -> Self {
        let mut value = Self::all_ones(width);
        let sign = width - 1;
        value.limbs[usize::from(sign / 64)] &= !(1_u64 << (sign % 64));
        value
    }

    fn from_known(bits: KnownBits) -> Option<Self> {
        let values = bits.constant_limbs()?;
        let mut limbs = [0; LIMBS];
        limbs[..values.len()].copy_from_slice(values);
        Some(Self::new(bits.width(), limbs))
    }

    fn into_known(self) -> KnownBits {
        constant(self.width, &self.limbs)
    }

    fn sign(&self) -> bool {
        self.bit(self.width - 1)
    }

    fn bit(&self, bit: u16) -> bool {
        self.limbs[usize::from(bit / 64)] & (1_u64 << (bit % 64)) != 0
    }

    fn set_bit(&mut self, bit: u16) {
        set_mask_bit(&mut self.limbs, bit);
    }

    fn is_zero(&self) -> bool {
        self.limbs.iter().all(|limb| *limb == 0)
    }

    fn cmp_unsigned(&self, other: &Self) -> Ordering {
        debug_assert_eq!(self.width, other.width);
        compare_unsigned_limbs(&self.limbs, &other.limbs)
    }

    fn cmp_signed(&self, other: &Self) -> Ordering {
        debug_assert_eq!(self.width, other.width);
        match (self.sign(), other.sign()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => self.cmp_unsigned(other),
        }
    }

    fn wrapping_add(self, other: Self) -> Self {
        debug_assert_eq!(self.width, other.width);
        let mut limbs = [0; LIMBS];
        let mut carry = 0_u128;
        for (index, output) in limbs
            .iter_mut()
            .enumerate()
            .take(raw_limb_count(self.width))
        {
            let sum = self.limbs[index] as u128 + other.limbs[index] as u128 + carry;
            *output = sum as u64;
            carry = sum >> 64;
        }
        Self::new(self.width, limbs)
    }

    fn wrapping_sub(self, other: Self) -> Self {
        debug_assert_eq!(self.width, other.width);
        let mut limbs = [0; LIMBS];
        let mut borrow = false;
        for (index, output) in limbs
            .iter_mut()
            .enumerate()
            .take(raw_limb_count(self.width))
        {
            let (first, first_borrow) = self.limbs[index].overflowing_sub(other.limbs[index]);
            let (second, second_borrow) = first.overflowing_sub(u64::from(borrow));
            *output = second;
            borrow = first_borrow || second_borrow;
        }
        Self::new(self.width, limbs)
    }

    fn wrapping_neg(self) -> Self {
        Self::zero(self.width).wrapping_sub(self)
    }

    fn resize(self, width: u16, signed: bool) -> Self {
        let mut limbs = self.limbs;
        if signed && self.sign() && width > self.width {
            for bit in self.width..width {
                set_mask_bit(&mut limbs, bit);
            }
        }
        Self::new(width, limbs)
    }

    fn multiply(self, other: Self, width: u16, signed: bool) -> Self {
        let left = self.resize(width, signed);
        let right = other.resize(width, signed);
        let count = raw_limb_count(width);
        let mut output = [0; LIMBS];
        for (i, &left_limb) in left.limbs[..count].iter().enumerate() {
            let mut carry = 0_u128;
            for (j, &right_limb) in right.limbs[..count - i].iter().enumerate() {
                let slot = i + j;
                let product = left_limb as u128 * right_limb as u128 + output[slot] as u128 + carry;
                output[slot] = product as u64;
                carry = product >> 64;
            }
        }
        Self::new(width, output)
    }

    fn unsigned_div_rem(self, divisor: Self) -> (Self, Self) {
        debug_assert_eq!(self.width, divisor.width);
        debug_assert!(!divisor.is_zero());
        let mut quotient = Self::zero(self.width);
        let mut remainder = Self::zero(self.width);
        for bit in (0..self.width).rev() {
            remainder = remainder.shift_left_one();
            if self.bit(bit) {
                remainder.set_bit(0);
            }
            if remainder.cmp_unsigned(&divisor) != Ordering::Less {
                remainder = remainder.wrapping_sub(divisor);
                quotient.set_bit(bit);
            }
        }
        (quotient, remainder)
    }

    fn signed_div_rem(self, divisor: Self) -> (Self, Self) {
        let dividend_negative = self.sign();
        let divisor_negative = divisor.sign();
        let dividend_abs = if dividend_negative {
            self.wrapping_neg()
        } else {
            self
        };
        let divisor_abs = if divisor_negative {
            divisor.wrapping_neg()
        } else {
            divisor
        };
        let (mut quotient, mut remainder) = dividend_abs.unsigned_div_rem(divisor_abs);
        if dividend_negative != divisor_negative {
            quotient = quotient.wrapping_neg();
        }
        if dividend_negative {
            remainder = remainder.wrapping_neg();
        }
        (quotient, remainder)
    }

    fn shift_left_one(self) -> Self {
        let mut limbs = [0; LIMBS];
        let count = raw_limb_count(self.width);
        let mut carry = 0;
        for (index, output) in limbs.iter_mut().enumerate().take(count) {
            let next = self.limbs[index] >> 63;
            *output = (self.limbs[index] << 1) | carry;
            carry = next;
        }
        Self::new(self.width, limbs)
    }
}

fn raw_limb_count(width: u16) -> usize {
    usize::from(width).div_ceil(64)
}

fn mask_raw(limbs: &mut [u64; LIMBS], width: u16) {
    let count = raw_limb_count(width);
    let remainder = width % 64;
    if remainder != 0 {
        limbs[count - 1] &= (1_u64 << remainder) - 1;
    }
    limbs[count..].fill(0);
}

#[cfg(test)]
mod tests {
    use crate::ir::RtlEmitter;
    use architectura_core::{
        BinOp, ChoiceKinds, ChoiceTemplate, ControlEffect, DeterminismClass, FidelityReasons,
        IrEmitter, OpaqueIntrinsicSpecRef, RegisterDesc, ResourceLimits, SemanticFidelity, UnOp,
    };

    use super::*;

    /// Compare a saved value to a fresh read on both analysis entry paths.
    fn check_read_identity(reg: RegisterDesc, equal: bool, between: impl FnOnce(&mut RtlEmitter)) {
        let mut e = RtlEmitter::new();
        let before = e.reg(reg);
        between(&mut e);
        let after = e.reg(reg);
        let cmp = e.compare(CmpOp::Eq, before, after);
        let result = RegisterDesc::flag(100, 0);
        e.write_reg(result, cmp);
        let mut fragment = e.finish_legacy(ControlEffect::FallThrough);
        for simplified in [false, true] {
            if simplified {
                crate::simplify::simplify_fragment(&mut fragment).unwrap();
            }
            let Some(Node::WriteReg { value, .. }) = fragment.nodes.last() else {
                panic!("missing result")
            };
            let facts = analyze_known_bits(&fragment).unwrap();
            assert_eq!(
                facts.get(*value).unwrap().known.constant_u16(),
                equal.then_some(1),
                "{reg:?}, simplified={simplified}"
            );
        }
    }

    #[test]
    fn register_read_identity_respects_write_slices_and_bank_membership() {
        use architectura_core::IndexedRegisterBank;
        let low = RegisterDesc::physical(10, 0, 8);
        let high = RegisterDesc::new(low.id.at_offset(8), 8);
        let upper = RegisterDesc::new(low.id.at_offset(32), 32);
        for (reg, written, policy, equal) in [
            (low, high, RegisterWritePolicy::Merge, true),
            (low, low.resize(16), RegisterWritePolicy::Merge, false),
            (upper, low.resize(32), RegisterWritePolicy::Default, false),
            (upper, low.resize(32), RegisterWritePolicy::Merge, true),
            (upper, low, RegisterWritePolicy::ZeroUpper, false),
        ] {
            for conditional in [false, true] {
                check_read_identity(reg, equal, |e| {
                    let value = e.imm(0, written.bits);
                    if conditional {
                        let cond = e.reg(RegisterDesc::flag(3, 0));
                        e.write_reg_cond_with_policy(written, value, cond, policy);
                    } else {
                        e.write_reg_with_policy(written, value, policy);
                    }
                });
            }
        }
        let bank = IndexedRegisterBank::new(low.id, 4, 2, 8).unwrap();
        for (cid, equal) in [(9, true), (10, false), (13, false), (14, true)] {
            check_read_identity(RegisterDesc::physical(cid, 0, 8), equal, |e| {
                let index = e.reg(RegisterDesc::physical(5, 0, 2));
                let value = e.imm(0, 8);
                e.declare_indexed_register_write(bank, index, value);
            });
        }
    }

    #[test]
    fn register_read_identity_respects_declared_opaque_effects() {
        use architectura_core::{OpaqueIntrinsic, OpaqueRegisterEffect, OpaqueValueRef};
        use OpaqueRegisterEffectKind as E;
        use OpaqueRegisterTarget as T;
        let reg = RegisterDesc::physical(2, 0, 8);
        let high = RegisterDesc::new(reg.id.at_offset(8), 8);
        let flag = RegisterDesc::flag(2, 0);
        for (read, target, effect, equal) in [
            (reg, T::Slice(reg), E::Read, true),
            (reg, T::Slice(reg), E::Preserved, true),
            (
                reg,
                T::Slice(reg),
                E::Write {
                    value: OpaqueValueRef::Input(0),
                    policy: RegisterWritePolicy::Merge,
                },
                false,
            ),
            (reg, T::Slice(high), E::Undefined, true),
            (reg, T::Storage(high.id), E::ConservativeClobber, false),
            (reg, T::AllFlags, E::Undefined, true),
            (flag, T::AllRegisters, E::Undefined, true),
            (flag, T::AllFlags, E::Undefined, false),
            (reg, T::AllRegisters, E::Undefined, false),
            (
                flag,
                T::AllArchitecturalState,
                E::ConservativeClobber,
                false,
            ),
        ] {
            check_read_identity(read, equal, |e| {
                let mut descriptor =
                    OpaqueIntrinsic::legacy_effect("clobber", 1, &[reg.id, flag.id], false);
                descriptor.registers = vec![OpaqueRegisterEffect { target, effect }];
                let input = e.imm(0, 8);
                e.opaque_intrinsic(descriptor, &[input]);
            });
        }
    }

    #[test]
    fn reflexive_transfers_preserve_ranges_and_partial_operation_dependencies() {
        use architectura_core::{ChoiceKind, ChoiceScope};

        let mut e = RtlEmitter::new();
        let choice = e.choice(
            ChoiceTemplate::new(
                ChoiceKind::Unspecified,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::UnsignedRange {
                    min: &[3],
                    max: &[9],
                },
            )
            .resolve(8),
        );
        let divisor = e.reg(RegisterDesc::physical(1, 0, 8));
        let partial = e.binop(BinOp::UDiv, choice, divisor, 8);
        let mut outputs = Vec::new();
        for (op, exact) in [
            (BinOp::And, None),
            (BinOp::Or, None),
            (BinOp::UMin, None),
            (BinOp::UMax, None),
            (BinOp::SMin, None),
            (BinOp::SMax, None),
            (BinOp::Sub, Some(0)),
            (BinOp::Xor, Some(0)),
            (BinOp::AndNot, Some(0)),
            (BinOp::SubSatU, Some(0)),
            (BinOp::SubSatS, Some(0)),
            (BinOp::Xnor, Some(255)),
            (BinOp::OrNot, Some(255)),
        ] {
            let defined = e.binop(op, choice, choice, 8);
            let invalid = e.binop(op, partial, partial, 8);
            outputs.push((op, exact, defined, invalid));
        }
        let analysis = analyze_known_bits(&e.finish_legacy(ControlEffect::FallThrough)).unwrap();
        for (op, exact, defined, invalid) in outputs {
            let facts = analysis.get(defined).unwrap();
            assert!(facts.choice_dependent && !facts.may_be_invalid);
            if let Some(value) = exact {
                assert_eq!(facts.known.constant_u16(), Some(value), "{op:?}");
            } else {
                assert_eq!(facts, analysis.get(choice).unwrap(), "{op:?}");
            }
            let partial = analysis.get(invalid).unwrap();
            assert!(
                partial.may_be_invalid && !partial.known.is_constant(),
                "{op:?}"
            );
        }
    }

    #[test]
    fn select_with_same_value_arms_propagates_identity_when_valid() {
        let mut e = RtlEmitter::new();
        let reg = RegisterDesc::physical(1, 0, 64);
        let cond = e.reg(RegisterDesc::flag(2, 0));
        let first = e.reg(reg);
        let second = e.reg(reg);
        let left = e.extract_element(first, 0, 16);
        let right = e.extract_element(second, 0, 16);
        let valid_select = e.select(cond, left, right);
        let valid_diff = e.binop(BinOp::Xor, valid_select, left, 16);

        let dividend = e.reg(RegisterDesc::physical(3, 0, 8));
        let divisor = e.reg(RegisterDesc::physical(4, 0, 8));
        let quotient = e.binop(BinOp::UDiv, dividend, divisor, 8);
        let zero = e.imm(0, 8);
        let partial_cond = e.compare(CmpOp::Eq, quotient, zero);
        let invalid_select = e.select(partial_cond, left, right);
        let invalid_diff = e.binop(BinOp::Xor, invalid_select, left, 16);

        let analysis = analyze_known_bits(&e.finish_legacy(ControlEffect::FallThrough)).unwrap();
        assert!(analysis.same_value(valid_select, left));
        assert_eq!(
            analysis.get(valid_diff).unwrap().known.constant_u16(),
            Some(0)
        );
        assert!(!analysis.same_value(invalid_select, left));
        let invalid_facts = analysis.get(invalid_diff).unwrap();
        assert!(invalid_facts.may_be_invalid && !invalid_facts.known.is_constant());
    }

    #[test]
    fn finite_choice_values_keep_nonprefix_bits_and_zero_pad_alternatives() {
        use architectura_core::{ChoiceAlternative, ChoiceKind, ChoiceScope};

        static VALUES: [ChoiceAlternative; 3] = [
            ChoiceAlternative::new(&[0x51, 0x4]),
            ChoiceAlternative::new(&[0x5a]),
            ChoiceAlternative::new(&[0x53, 0x4]),
        ];

        let mut e = RtlEmitter::new();
        let choice = e.choice(
            ChoiceTemplate::new(
                ChoiceKind::Unspecified,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::Finite(&VALUES),
            )
            .resolve(72),
        );
        let fragment = e.finish_legacy(ControlEffect::FallThrough);
        let analysis = analyze_known_bits(&fragment).unwrap();
        let facts = analysis.get(choice).unwrap();
        assert!(facts.choice_dependent);
        assert_eq!(facts.known.known_one_limb(0), Some(0x50));
        assert_eq!(facts.known.known_zero_limb(0), Some(!0x5b));
        assert_eq!(facts.known.known_zero_limb(1), Some(0xfb));
        let range = facts.unsigned_range.unwrap();
        assert_eq!(range.minimum_limbs(), &[0x5a, 0]);
        assert_eq!(range.maximum_limbs(), &[0x53, 4]);
    }

    #[test]
    fn ranged_choices_retain_only_the_common_prefix_across_limbs() {
        use architectura_core::{ChoiceKind, ChoiceScope};

        let mut e = RtlEmitter::new();
        let choice = e.choice(
            ChoiceTemplate::new(
                ChoiceKind::Unspecified,
                ChoiceScope::ProducedValue,
                None,
                ChoiceDomain::UnsignedRange {
                    min: &[u64::MAX - 1, 0x40],
                    max: &[2, 0x41],
                },
            )
            .resolve(72),
        );
        let fragment = e.finish_legacy(ControlEffect::FallThrough);
        let analysis = analyze_known_bits(&fragment).unwrap();
        let facts = analysis.get(choice).unwrap();
        assert!(facts.choice_dependent);
        assert_eq!(facts.known.known_one_limb(0), Some(0));
        assert_eq!(facts.known.known_zero_limb(0), Some(0));
        assert_eq!(facts.known.known_one_limb(1), Some(0x40));
        assert_eq!(facts.known.known_zero_limb(1), Some(0xbe));
        let range = facts.unsigned_range.unwrap();
        assert_eq!(range.minimum_limbs(), &[u64::MAX - 1, 0x40]);
        assert_eq!(range.maximum_limbs(), &[2, 0x41]);
    }

    #[test]
    fn fma_status_facts_cover_both_outputs_and_check_every_width() {
        let mut e = RtlEmitter::new();
        let ctrl = RegisterDesc::physical(70, 0, 16);
        e.reg(ctrl);
        let a = e.imm(0x3f800001, 32);
        let zero = e.imm(0, 32);
        let b = e.binop(BinOp::UDiv, a, zero, 32);
        let c = e.imm(0xbf800000, 32);
        e.note_rounding_source(architectura_core::vm::RoundSrc::ControlReg(ctrl.id));
        let (dst, status) = e.fp_fma_ex_status(a, b, c, 32, architectura_core::RoundMode::Dynamic);
        let f = e.finish_legacy(ControlEffect::FallThrough);
        let analysis = analyze_known_bits(&f).unwrap();
        for output in [dst, status] {
            let facts = analysis.get(output).unwrap();
            assert!(facts.known.constant_limbs().is_none());
            assert!(facts.may_be_invalid);
        }
        let control = f
            .nodes
            .iter()
            .find_map(|n| match n {
                Node::FpFmaStatus { control, .. } => *control,
                _ => None,
            })
            .unwrap()
            .0;
        for id in [a, b, c, dst, status, control] {
            let mut invalid = f.clone();
            invalid.value_bits[id.0 as usize] = 8;
            assert!(analyze_known_bits(&invalid).is_err());
        }
    }

    fn exact(analysis: &KnownBitsAnalysis, value: ValueId) -> Vec<u64> {
        analysis
            .get(value)
            .unwrap()
            .known
            .constant_limbs()
            .unwrap()
            .to_vec()
    }

    fn ternary_known(width: u16, mut state: u64) -> KnownBits {
        let mut zero = [0_u64; LIMBS];
        let mut one = [0_u64; LIMBS];
        for bit in 0..width {
            match state % 3 {
                0 => {}
                1 => zero[0] |= 1_u64 << bit,
                2 => one[0] |= 1_u64 << bit,
                _ => unreachable!(),
            }
            state /= 3;
        }
        KnownBits::from_limb_slices(width, &zero, &one).unwrap()
    }

    fn concrete_compare(op: CmpOp, left: u64, right: u64, width: u16) -> bool {
        let signed = |value: u64| ((value << (64 - width)) as i64) >> (64 - width);
        match op {
            CmpOp::Eq => left == right,
            CmpOp::Ne => left != right,
            CmpOp::ULt => left < right,
            CmpOp::ULe => left <= right,
            CmpOp::UGt => left > right,
            CmpOp::UGe => left >= right,
            CmpOp::SLt => signed(left) < signed(right),
            CmpOp::SLe => signed(left) <= signed(right),
            CmpOp::SGt => signed(left) > signed(right),
            CmpOp::SGe => signed(left) >= signed(right),
            _ => unreachable!(),
        }
    }

    #[test]
    fn known_bits_comparison_proofs_are_exhaustively_sound_through_four_bits() {
        let operations = [
            CmpOp::Eq,
            CmpOp::Ne,
            CmpOp::ULt,
            CmpOp::ULe,
            CmpOp::UGt,
            CmpOp::UGe,
            CmpOp::SLt,
            CmpOp::SLe,
            CmpOp::SGt,
            CmpOp::SGe,
        ];
        for width in 1..=4 {
            let states = 3_u64.pow(u32::from(width));
            let value_mask = (1_u64 << width) - 1;
            for left_state in 0..states {
                let left = ternary_known(width, left_state);
                for right_state in 0..states {
                    let right = ternary_known(width, right_state);
                    for op in operations {
                        let Some(proved) = prove_known_bits_compare(op, left, right) else {
                            continue;
                        };
                        for concrete_left in 0..=value_mask {
                            if left
                                .conflicts(&KnownBits::constant(width, &[concrete_left]).unwrap())
                            {
                                continue;
                            }
                            for concrete_right in 0..=value_mask {
                                if right.conflicts(
                                    &KnownBits::constant(width, &[concrete_right]).unwrap(),
                                ) {
                                    continue;
                                }
                                assert_eq!(
                                    concrete_compare(op, concrete_left, concrete_right, width),
                                    proved,
                                    "width={width} op={op:?} left_state={left_state} right_state={right_state} left={concrete_left:#x} right={concrete_right:#x}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unsigned_range_decides_semantic_count_ceiling_in_fragment_analysis() {
        let mut emitter = RtlEmitter::new();
        let input = emitter.temp(64);
        let population = emitter.unop(UnOp::Popcnt, input, 64);
        let bound = emitter.imm(64, 64);
        let too_large = emitter.compare(CmpOp::UGt, population, bound);
        let bounded = emitter.compare(CmpOp::ULe, population, bound);
        let impossible = emitter.imm(65, 64);
        let equal = emitter.compare(CmpOp::Eq, population, impossible);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        assert_eq!(
            analysis.get(population).unwrap().unsigned_range,
            UnsignedRange::new(64, 0, 64)
        );
        assert_eq!(exact(&analysis, too_large), vec![0]);
        assert_eq!(exact(&analysis, bounded), vec![1]);
        assert_eq!(exact(&analysis, equal), vec![0]);
    }

    #[test]
    fn unsigned_ranges_preserve_full_width_bounds_in_fragment_analysis() {
        let mut emitter = RtlEmitter::new();
        let input = emitter.temp(512);
        let population = emitter.unop(UnOp::Popcnt, input, 512);
        let scale = emitter.imm_wide(&[0, 0, 0, 1 << 8], 512);
        let product = emitter.binop(BinOp::Mul, population, scale, 512);
        let bound = emitter.imm_wide(&[0, 0, 0, 512 << 8], 512);
        let too_large = emitter.compare(CmpOp::UGt, product, bound);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        let range = analysis
            .get(product)
            .unwrap()
            .unsigned_range
            .expect("the scaled population count keeps its numeric bound");
        assert!(range.minimum_is_zero());
        assert_eq!(range.maximum_limbs(), &[0, 0, 0, 512 << 8, 0, 0, 0, 0]);
        assert_eq!(exact(&analysis, too_large), vec![0]);
    }

    #[test]
    fn unsigned_range_proves_nonzero_divisors_and_safe_shift_counts() {
        let mut emitter = RtlEmitter::new();
        let count_input = emitter.temp(64);
        let population = emitter.unop(UnOp::Popcnt, count_input, 64);
        let one = emitter.imm(1, 64);
        let nonzero_divisor = emitter.binop(BinOp::Add, population, one, 64);
        let dividend = emitter.temp(64);
        let quotient = emitter.binop(BinOp::UDiv, dividend, nonzero_divisor, 64);

        let wide_value = emitter.temp(65);
        let wide_count = emitter.zext(population, 65);
        let shifted = emitter.binop(BinOp::Shl, wide_value, wide_count, 65);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        assert_eq!(
            analysis.get(nonzero_divisor).unwrap().unsigned_range,
            UnsignedRange::new(64, 1, 65)
        );
        assert!(!analysis.get(quotient).unwrap().may_be_invalid);
        assert_eq!(
            analysis.get(wide_count).unwrap().unsigned_range,
            UnsignedRange::new(65, 0, 64)
        );
        assert!(!analysis.get(shifted).unwrap().may_be_invalid);
    }

    #[test]
    fn constants_bitwise_arithmetic_and_wide_wrap_are_exact() {
        let mut emitter = RtlEmitter::new();
        let a = emitter.imm(0b1010_0101, 8);
        let b = emitter.imm(0b0011_1100, 8);
        let and = emitter.binop(BinOp::And, a, b, 8);
        let add = emitter.binop(BinOp::Add, a, b, 8);
        let neg = emitter.unop(UnOp::Neg, a, 8);
        let wide_all = emitter.imm_wide(&[u64::MAX; 8], 512);
        let wide_one = emitter.imm_wide(&[1], 512);
        let wide_wrap = emitter.binop(BinOp::Add, wide_all, wide_one, 512);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        assert_eq!(exact(&analysis, and), vec![0b0010_0100]);
        assert_eq!(exact(&analysis, add), vec![0b1110_0001]);
        assert_eq!(exact(&analysis, neg), vec![0b0101_1011]);
        assert_eq!(exact(&analysis, wide_wrap), vec![0; 8]);
    }

    #[test]
    fn full_z_width_preserves_high_bits_and_partial_operation_facts() {
        let mut emitter = RtlEmitter::new();
        let sign_bit = emitter.imm_wide(&[0, 0, 0, 0, 0, 0, 0, 1 << 63], 512);
        let squared = emitter.binop(BinOp::MulWideU, sign_bit, sign_bit, 512);
        let sign_extended = emitter.sext(sign_bit, 2048);
        let count = emitter.imm(2047, 2048);
        let high_bit = emitter.binop(BinOp::LShr, sign_extended, count, 2048);
        let zero = emitter.imm(0, 2048);
        let invalid = emitter.binop(BinOp::UDiv, sign_extended, zero, 2048);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let facts = analyze_known_bits(&fragment).unwrap();
        let mut product = vec![0; 16];
        product[15] = 1 << 62;
        assert_eq!(exact(&facts, squared), product);
        let mut one = vec![0; 32];
        one[0] = 1;
        assert_eq!(exact(&facts, high_bit), one);
        assert!(!facts.get(high_bit).unwrap().may_be_invalid);
        assert!(facts.get(invalid).unwrap().may_be_invalid);
    }

    #[test]
    fn randomized_wide_exact_transfers_match_the_shared_evaluator() {
        let mut seed = 0xd1b5_4a32_d192_ed03_u64;
        let mut emitter = RtlEmitter::new();
        let mut expected = Vec::new();

        for bits in [65_u16, 127, 128, 255, 256, 511, 512] {
            for _ in 0..32 {
                let mut left_limbs = [0_u64; LIMBS];
                let mut right_limbs = [0_u64; LIMBS];
                for limb in left_limbs.iter_mut().chain(&mut right_limbs) {
                    seed ^= seed << 7;
                    seed ^= seed >> 9;
                    seed ^= seed << 8;
                    *limb = seed;
                }
                let left = ExactBitVec::new(bits, &left_limbs).unwrap();
                let right = ExactBitVec::new(bits, &right_limbs).unwrap();
                let left_value = emitter.imm_wide(left.limbs(), bits);
                let right_value = emitter.imm_wide(right.limbs(), bits);

                for op in [
                    BinOp::Add,
                    BinOp::Sub,
                    BinOp::Mul,
                    BinOp::And,
                    BinOp::OrNot,
                    BinOp::Xnor,
                    BinOp::AddSatS,
                    BinOp::AddSatU,
                    BinOp::SubSatS,
                    BinOp::SubSatU,
                ] {
                    let output = emitter.binop(op, left_value, right_value, bits);
                    let value = evaluate_binop(op, left, right).unwrap().value().unwrap();
                    expected.push((output, value));
                }
                for op in [
                    UnOp::Not,
                    UnOp::Neg,
                    UnOp::Popcnt,
                    UnOp::Clz,
                    UnOp::Ctz,
                    UnOp::BitReverse,
                ] {
                    let output = emitter.unop(op, left_value, bits);
                    let value = evaluate_unop(op, left).unwrap().value().unwrap();
                    expected.push((output, value));
                }
                for op in [CmpOp::Eq, CmpOp::ULt, CmpOp::SLt] {
                    let output = emitter.compare(op, left_value, right_value);
                    let value = evaluate_compare(op, left, right).unwrap().value().unwrap();
                    expected.push((output, value));
                }
            }
        }

        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let analysis = analyze_known_bits(&fragment).unwrap();
        for (output, value) in expected {
            let facts = analysis.get(output).unwrap();
            assert_eq!(facts.known.constant_limbs(), Some(value.limbs()));
            assert!(!facts.may_be_invalid);
        }
    }

    #[test]
    fn partial_masks_and_add_carries_propagate() {
        let mut emitter = RtlEmitter::new();
        let input = emitter.reg(RegisterDesc::physical(0, 0, 8));
        let low_mask = emitter.imm(0x0f, 8);
        let low = emitter.binop(BinOp::And, input, low_mask, 8);
        let one = emitter.imm(1, 8);
        let odd = emitter.binop(BinOp::Or, low, one, 8);
        let doubled = emitter.binop(BinOp::Add, odd, odd, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        let low = &analysis.get(low).unwrap().known;
        assert_eq!(low.known_zero_limb(0).unwrap() & 0xf0, 0xf0);
        let odd = &analysis.get(odd).unwrap().known;
        assert_eq!(odd.known_one_limb(0).unwrap() & 1, 1);
        let doubled = &analysis.get(doubled).unwrap().known;
        assert_eq!(doubled.known_zero_limb(0).unwrap() & 1, 1);
        assert_eq!(doubled.known_zero_limb(0).unwrap() & 0xe0, 0xe0);
    }

    #[test]
    fn choice_dependency_survives_known_zero_results() {
        let mut emitter = RtlEmitter::new();
        let choice = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        let zero = emitter.imm(0, 32);
        let result = emitter.binop(BinOp::And, choice, zero, 32);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        let choice = analysis.get(choice).unwrap();
        assert!(choice.choice_dependent);
        assert!(!choice.may_be_invalid);
        let result = analysis.get(result).unwrap();
        assert!(result.known.is_zero());
        assert!(result.choice_dependent);
        assert!(!result.may_be_invalid);
    }

    #[test]
    fn structured_multi_output_opaque_propagates_descriptor_choice_fidelity() {
        let base = OpaqueIntrinsicSpecRef::environment("analysis.impl", false);
        let template = OpaqueIntrinsicSpecRef {
            fidelity: SemanticFidelity {
                determinism: DeterminismClass::ImplementationDefined,
                choice_kinds: ChoiceKinds::IMPLEMENTATION_DEFINED,
                reasons: FidelityReasons::OPAQUE_PRIMITIVE
                    .union(FidelityReasons::IMPLEMENTATION_DEFINED_RESULT),
                ..base.fidelity
            },
            ..base
        };
        let descriptor = template
            .materialize_with_limits(&[32], &[16, 64], &ResourceLimits::STANDARD)
            .unwrap();

        let mut emitter = RtlEmitter::new();
        let input = emitter.imm(7, 32);
        let outputs = emitter.opaque_intrinsic(descriptor, &[input]);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let analysis = analyze_known_bits(&fragment).unwrap();

        assert_eq!(outputs.len(), 2);
        for output in outputs {
            let facts = analysis.get(output).unwrap();
            assert!(facts.choice_dependent);
            assert!(!facts.may_be_invalid);
            assert!(facts.known.constant_limbs().is_none());
        }
    }

    #[test]
    fn division_and_shift_definedness_require_proofs() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(0, 0, 8));
        let variable = emitter.reg(RegisterDesc::physical(1, 0, 8));
        let one = emitter.imm(1, 8);
        let seven = emitter.imm(7, 8);
        let eight = emitter.imm(8, 8);
        let nonzero = emitter.binop(BinOp::Or, variable, one, 8);
        let bounded = emitter.binop(BinOp::And, variable, seven, 8);
        let unsafe_div = emitter.binop(BinOp::UDiv, value, variable, 8);
        let safe_div = emitter.binop(BinOp::UDiv, value, nonzero, 8);
        let safe_shift = emitter.binop(BinOp::Shl, value, bounded, 8);
        let variable_shift = emitter.binop(BinOp::Shl, value, variable, 8);
        let overshift = emitter.binop(BinOp::Shl, value, eight, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        assert!(analysis.get(unsafe_div).unwrap().may_be_invalid);
        assert!(!analysis.get(safe_div).unwrap().may_be_invalid);
        assert!(!analysis.get(safe_shift).unwrap().may_be_invalid);
        assert!(analysis.get(variable_shift).unwrap().may_be_invalid);
        assert!(analysis.get(overshift).unwrap().may_be_invalid);
    }

    #[test]
    fn comparisons_conversions_selects_and_permutations_transfer() {
        let mut emitter = RtlEmitter::new();
        let a = emitter.imm(0x12, 8);
        let b = emitter.imm(0x34, 8);
        let lt = emitter.compare(CmpOp::ULt, a, b);
        let zext = emitter.zext(a, 16);
        let reversed = emitter.unop(UnOp::BitReverse, zext, 16);
        let swapped = emitter.unop(UnOp::Bswap, zext, 16);
        let condition = emitter.reg(RegisterDesc::physical(2, 0, 1));
        let true_value = emitter.imm(0b1010_1111, 8);
        let false_value = emitter.imm(0b1010_0000, 8);
        let selected = emitter.select(condition, true_value, false_value);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        assert_eq!(exact(&analysis, lt), vec![1]);
        assert_eq!(exact(&analysis, zext), vec![0x12]);
        assert_eq!(exact(&analysis, reversed), vec![0x4800]);
        assert_eq!(exact(&analysis, swapped), vec![0x1200]);
        let selected = &analysis.get(selected).unwrap().known;
        assert_eq!(selected.known_one_limb(0), Some(0b1010_0000));
        assert_eq!(selected.known_zero_limb(0), Some(0b0101_0000));
    }

    #[test]
    fn malformed_integer_width_contract_is_rejected_before_analysis() {
        let mut emitter = RtlEmitter::new();
        let a = emitter.imm(1, 8);
        let b = emitter.imm(2, 8);
        let _sum = emitter.binop(BinOp::Add, a, b, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let Node::BinOp { bits, .. } = &mut fragment.nodes[2] else {
            unreachable!()
        };
        *bits = 16;

        assert!(matches!(
            analyze_known_bits(&fragment),
            Err(AnalysisError::InvalidFragment(
                ValidationError::NodeWidthMismatch { .. }
            ))
        ));
    }

    #[test]
    fn analysis_collection_reports_only_defined_values() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.imm(7, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let analysis = analyze_known_bits(&fragment).unwrap();
        assert_eq!(analysis.len(), 1);
        assert!(!analysis.is_empty());
        assert_eq!(
            analysis.iter().map(|(id, _)| id).collect::<Vec<_>>(),
            [value]
        );
    }

    /// A write probe defines no value, its condition is width-checked, and simplification keeps
    /// it with live address and condition inputs.
    #[test]
    fn write_probe_is_analyzed_and_kept_with_live_inputs() {
        let unguarded = architectura_core::MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            32,
            8,
            architectura_core::MemoryEndian::Little,
        );
        let request = unguarded.clone().conventional_guarded_store();
        let mut emitter = RtlEmitter::new();
        let base = emitter.reg(RegisterDesc::physical(0, 0xfe, 64));
        let offset = emitter.imm(0x10, 64);
        let addr = emitter.binop(BinOp::Add, base, offset, 64);
        let selector = emitter.reg(RegisterDesc::physical(1, 0xfe, 64));
        let zero = emitter.imm(0, 64);
        let cond = emitter.compare(CmpOp::Ne, selector, zero);
        emitter.probe_write(addr, None, unguarded);
        emitter.probe_write(addr, Some(cond), request.clone());
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let analysis = analyze_known_bits(&fragment).unwrap();
        assert!(analysis.get(addr).is_some());
        assert!(analysis.get(cond).is_some());
        assert_eq!(analysis.len(), 6);

        let mut malformed = fragment.clone();
        let Some(Node::ProbeWrite { cond: slot, .. }) = malformed
            .nodes
            .iter_mut()
            .find(|node| matches!(node, Node::ProbeWrite { cond: Some(_), .. }))
        else {
            unreachable!()
        };
        *slot = Some(selector);
        assert!(analyze_known_bits(&malformed).is_err());

        crate::simplify::simplify_fragment(&mut fragment).unwrap();
        fragment.validate().unwrap();
        let probes: Vec<_> = fragment
            .nodes
            .iter()
            .filter_map(|node| match node {
                Node::ProbeWrite {
                    addr,
                    cond,
                    request,
                } => Some((*addr, *cond, request.as_ref().clone())),
                _ => None,
            })
            .collect();
        assert_eq!(probes.len(), 2, "{:?}", fragment.nodes);
        assert_eq!(probes[0].0, probes[1].0);
        assert!(probes[0].1.is_none());
        let kept_cond = probes[1].1.expect("the guard stays live");
        assert_eq!(probes[1].2, request);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| node.outputs().contains(&probes[0].0)));
        assert!(fragment
            .nodes
            .iter()
            .any(|node| node.outputs().contains(&kept_cond)));
    }

    #[test]
    fn exact_small_width_mul_div_rem_and_saturation_match_scalar_semantics() {
        for width in 1..=8_u16 {
            let mask = (1_u64 << width) - 1;
            let signed_min = -(1_i16 << (width - 1));
            let signed_max = (1_i16 << (width - 1)) - 1;
            let signed = |value: u64| ((value << (64 - width)) as i64 >> (64 - width)) as i16;
            let encode = |value: i16| value as u64 & mask;
            let raw = |value: u64| {
                let mut limbs = [0; LIMBS];
                limbs[0] = value;
                Raw::new(width, limbs)
            };

            for a in 0..=mask {
                for b in 0..=mask {
                    let left = raw(a);
                    let right = raw(b);
                    assert_eq!(
                        left.multiply(right, width, false).limbs[0],
                        a.wrapping_mul(b) & mask
                    );

                    let add_u = a.saturating_add(b).min(mask);
                    let sub_u = a.saturating_sub(b);
                    assert_eq!(
                        transfer_saturating(BinOp::AddSatU, left.into_known(), right.into_known())
                            .constant_limbs()
                            .unwrap()[0],
                        add_u
                    );
                    assert_eq!(
                        transfer_saturating(BinOp::SubSatU, left.into_known(), right.into_known())
                            .constant_limbs()
                            .unwrap()[0],
                        sub_u
                    );

                    let sa = signed(a);
                    let sb = signed(b);
                    let add_s = (sa + sb).clamp(signed_min, signed_max);
                    let sub_s = (sa - sb).clamp(signed_min, signed_max);
                    assert_eq!(
                        transfer_saturating(BinOp::AddSatS, left.into_known(), right.into_known())
                            .constant_limbs()
                            .unwrap()[0],
                        encode(add_s)
                    );
                    assert_eq!(
                        transfer_saturating(BinOp::SubSatS, left.into_known(), right.into_known())
                            .constant_limbs()
                            .unwrap()[0],
                        encode(sub_s)
                    );

                    if let (Some(expected_quotient), Some(expected_remainder)) =
                        (a.checked_div(b), a.checked_rem(b))
                    {
                        let (quotient, remainder) = left.unsigned_div_rem(right);
                        assert_eq!(quotient.limbs[0], expected_quotient);
                        assert_eq!(remainder.limbs[0], expected_remainder);
                        if let (Some(expected_signed_quotient), Some(expected_signed_remainder)) =
                            (sa.checked_div(sb), sa.checked_rem(sb))
                        {
                            let (quotient, remainder) = left.signed_div_rem(right);
                            assert_eq!(quotient.limbs[0], encode(expected_signed_quotient));
                            assert_eq!(remainder.limbs[0], encode(expected_signed_remainder));
                        }
                    }
                }
            }
        }
    }
}
