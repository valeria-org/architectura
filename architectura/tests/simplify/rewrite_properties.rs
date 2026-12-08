//! Bounded property checks for every pure directed simplifier rule.
//!
//! The oracle deliberately lives in `archsem-ref`: its concrete bit-vector
//! evaluator is independent of the optimizer's exact/known-bit folders.  The
//! generators below are deterministic and bounded so this remains an ordinary
//! CI test rather than a fuzz-only check.

use std::collections::{BTreeMap, BTreeSet};

use architectura::ir::{ConvertKind, Fragment, Node, RtlEmitter, ValueId};
use architectura::reference::{
    evaluate_binop, evaluate_compare, evaluate_select, evaluate_unop,
    extract_element as reference_extract_element, insert_element as reference_insert_element,
    BitVector, EvaluationError,
};
use architectura::simplify::{RuleId, SimplifyConfig, SimplifyContext};
use architectura_core::{
    BinOp, ChoiceAlternative, ChoiceBits, ChoiceDomain, ChoiceKey, ChoiceKind, ChoiceScope,
    ChoiceSpec, ChoiceTemplate, CmpOp, ControlEffect, IrEmitter, RegisterDesc, UnOp,
};

const GENERAL_WIDTHS: &[u16] = &[1, 2, 3, 4, 8, 65, 256, 512];
const WIDEN_WIDTHS: &[u16] = &[1, 2, 3, 4, 8, 65, 256];
const TRUNC_WIDTHS: &[u16] = &[2, 3, 4, 8, 65, 256, 512];
const MUL_WIDE_WIDTHS: &[u16] = &[1, 2, 3, 4, 8, 65, 256];
const BYTE_WIDTHS: &[u16] = &[8, 16, 64, 512];
const KNOWN_MASK_WIDTHS: &[u16] = &[2, 3, 4, 8, 65, 256, 512];
const SIGNED_ONE_WIDTHS: &[u16] = &[2, 3, 4, 8, 65, 256, 512];
const CONVERSION_CHAIN_WIDTHS: &[u16] = &[1, 2, 3, 4, 8, 65, 128];
const TRUNCATION_CHAIN_WIDTHS: &[u16] = &[3, 4, 8, 65, 256, 512];
const RANDOM_SAMPLES: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ChoiceBinding {
    Site(architectura_core::ChoiceId),
    Correlated(ChoiceScope, ChoiceKey),
}

#[derive(Clone, Debug, Default)]
struct Inputs {
    registers: Vec<(RegisterDesc, BitVector)>,
    choices: BTreeMap<ChoiceBinding, BitVector>,
}

#[derive(Clone, Debug)]
struct Witness {
    name: String,
    rule: RuleId,
    before: Fragment,
    after: Fragment,
    before_root: ValueId,
    after_root: ValueId,
}

impl Witness {
    fn build(
        name: impl Into<String>,
        rule: RuleId,
        bits: u16,
        config: SimplifyConfig,
        build: impl FnOnce(&mut RtlEmitter, u16) -> ValueId,
    ) -> Self {
        let name = name.into();
        let mut emitter = RtlEmitter::new();
        let before_root = build(&mut emitter, bits);
        let mut before = emitter.finish_legacy(ControlEffect::FallThrough);
        before.external_roots.push(before_root);
        before
            .validate()
            .unwrap_or_else(|error| panic!("{name}/{bits}: invalid generated input: {error}"));

        let mut after = before.clone();
        let mut context = SimplifyContext::new(config);
        let report = context
            .simplify_fragment(&mut after)
            .unwrap_or_else(|error| panic!("{name}/{bits}: simplification failed: {error}"));
        assert!(
            report.stats.rules.get(rule) > 0,
            "{name}/{bits}: generated witness did not apply {rule:?}; decisions={:?}",
            report.stats.rules.decision(rule)
        );
        after
            .validate()
            .unwrap_or_else(|error| panic!("{name}/{bits}: invalid simplified output: {error}"));
        let after_root = *after
            .external_roots
            .first()
            .unwrap_or_else(|| panic!("{name}/{bits}: simplifier dropped the property root"));
        Self {
            name,
            rule,
            before,
            after,
            before_root,
            after_root,
        }
    }

    fn check(&self, seed: u64) {
        let registers = input_registers(&self.before);
        let assignments = generated_register_assignments(&registers, seed);
        assert!(
            !assignments.is_empty(),
            "{}: property generator produced no assignments",
            self.name
        );
        for (sample, registers) in assignments.into_iter().enumerate() {
            let inputs = Inputs {
                registers,
                choices: BTreeMap::new(),
            };
            let left = Oracle::new(&self.before, &inputs).evaluate(self.before_root);
            let right = Oracle::new(&self.after, &inputs).evaluate(self.after_root);
            assert_eq!(
                left, right,
                "{} ({:?}) diverged on sample {sample}; inputs={inputs:?}",
                self.name, self.rule
            );
        }
    }

    fn check_choice_inputs(&self, choices: BTreeMap<ChoiceBinding, BitVector>) {
        let inputs = Inputs {
            registers: Vec::new(),
            choices,
        };
        let left = Oracle::new(&self.before, &inputs).evaluate(self.before_root);
        let right = Oracle::new(&self.after, &inputs).evaluate(self.after_root);
        assert_eq!(
            left, right,
            "{} ({:?}) diverged for architectural choices {inputs:?}",
            self.name, self.rule
        );
    }
}

struct Oracle<'a> {
    fragment: &'a Fragment,
    inputs: &'a Inputs,
    definitions: BTreeMap<ValueId, usize>,
    memo: BTreeMap<ValueId, Result<BitVector, EvaluationError>>,
}

impl<'a> Oracle<'a> {
    fn new(fragment: &'a Fragment, inputs: &'a Inputs) -> Self {
        let mut definitions = BTreeMap::new();
        for (index, node) in fragment.nodes.iter().enumerate() {
            for output in node.outputs() {
                assert!(
                    definitions.insert(output, index).is_none(),
                    "generated fragment contains duplicate SSA definition {output:?}"
                );
            }
        }
        Self {
            fragment,
            inputs,
            definitions,
            memo: BTreeMap::new(),
        }
    }

    fn evaluate(mut self, root: ValueId) -> Result<BitVector, EvaluationError> {
        self.value(root)
    }

    fn value(&mut self, value: ValueId) -> Result<BitVector, EvaluationError> {
        if let Some(result) = self.memo.get(&value) {
            return result.clone();
        }
        let index = *self
            .definitions
            .get(&value)
            .unwrap_or_else(|| panic!("oracle cannot find producer for {value:?}"));
        let node = self.fragment.nodes[index].clone();
        let result = match node {
            Node::Const { dst, value } => BitVector::from_u64(value, self.bits(dst)),
            Node::WideConst { limbs, bits, .. } => BitVector::from_limbs(bits, &limbs),
            Node::Choice { spec, .. } => self.choice(*spec),
            Node::ReadReg { reg, .. } => Ok(self
                .inputs
                .registers
                .iter()
                .find_map(|(candidate, value)| (*candidate == reg).then_some(value))
                .unwrap_or_else(|| panic!("oracle has no assignment for {reg:?}"))
                .clone()),
            Node::BinOp { op, a, b, .. } => {
                let left = self.value(a)?;
                let right = self.value(b)?;
                evaluate_binop(op, &left, &right)
            }
            Node::UnOp { op, a, .. } => {
                let input = self.value(a)?;
                evaluate_unop(op, &input)
            }
            Node::Compare { op, a, b, .. } => {
                let left = self.value(a)?;
                let right = self.value(b)?;
                evaluate_compare(op, &left, &right)
            }
            Node::Convert {
                kind, a, to_bits, ..
            } => {
                let input = self.value(a)?;
                match kind {
                    ConvertKind::Zext => input.zero_extend(to_bits),
                    ConvertKind::Sext => input.sign_extend(to_bits),
                    ConvertKind::Trunc => input.truncate(to_bits),
                }
            }
            Node::Select {
                cond,
                if_true,
                if_false,
                ..
            } => {
                let condition = self.value(cond)?;
                // Evaluate only the selected SSA dependency. This mirrors the
                // neutral select contract: an unselected partial arm is not a
                // validity obligation of the result.
                if condition.low_u64() & 1 == 0 {
                    let selected = self.value(if_false)?;
                    evaluate_select(&condition, &selected, &selected)
                } else {
                    let selected = self.value(if_true)?;
                    evaluate_select(&condition, &selected, &selected)
                }
            }
            Node::ExtractElement {
                vector,
                lane,
                element_bits,
                ..
            } => {
                let vector = self.value(vector)?;
                reference_extract_element(&vector, lane, element_bits)
            }
            Node::InsertElement {
                vector,
                element,
                lane,
                ..
            } => {
                let vector = self.value(vector)?;
                let element = self.value(element)?;
                reference_insert_element(&vector, &element, lane)
            }
            unsupported => panic!(
                "independent pure-rewrite oracle fails closed on unsupported node {unsupported:?}"
            ),
        };
        self.memo.insert(value, result.clone());
        result
    }

    fn choice(&self, spec: ChoiceSpec) -> Result<BitVector, EvaluationError> {
        let binding = choice_binding(spec);
        let selected = self
            .inputs
            .choices
            .get(&binding)
            .unwrap_or_else(|| panic!("oracle has no assignment for choice {binding:?}"));
        let bits = ChoiceBits::new(selected.bits(), selected.limbs())
            .expect("oracle assignments are canonical");
        assert!(
            spec.accepts(&bits)
                .expect("generated choice spec validates"),
            "oracle assignment {selected:?} violates {spec:?}"
        );
        Ok(selected.clone())
    }

    fn bits(&self, value: ValueId) -> u16 {
        self.fragment
            .bits(value)
            .unwrap_or_else(|| panic!("oracle has no width for {value:?}"))
    }
}

fn choice_binding(spec: ChoiceSpec) -> ChoiceBinding {
    match spec.request.scope {
        ChoiceScope::FreshPerObservation | ChoiceScope::ProducedValue => {
            ChoiceBinding::Site(spec.id)
        }
        scope @ (ChoiceScope::InstructionExecution
        | ChoiceScope::ExecutionSession
        | ChoiceScope::MachineProfile
        | ChoiceScope::ExternallySupplied) => ChoiceBinding::Correlated(
            scope,
            spec.request
                .correlation
                .expect("correlated choice scope requires a key"),
        ),
        unsupported => panic!("choice property oracle does not know scope {unsupported:?}"),
    }
}

fn input_registers(fragment: &Fragment) -> Vec<RegisterDesc> {
    let mut registers = Vec::new();
    for register in fragment.nodes.iter().filter_map(|node| match node {
        Node::ReadReg { reg, .. } => Some(*reg),
        _ => None,
    }) {
        if !registers.contains(&register) {
            registers.push(register);
        }
    }
    registers
}

fn generated_register_assignments(
    registers: &[RegisterDesc],
    seed: u64,
) -> Vec<Vec<(RegisterDesc, BitVector)>> {
    let total_bits = registers
        .iter()
        .map(|register| usize::from(register.bits))
        .sum::<usize>();
    if total_bits <= 12 && registers.iter().all(|register| register.bits <= 8) {
        let mut output = Vec::new();
        enumerate_registers(registers, 0, &mut Vec::new(), &mut output);
        return output;
    }

    let mut rng = DeterministicRng::new(seed);
    (0..RANDOM_SAMPLES)
        .map(|_| {
            registers
                .iter()
                .map(|register| (*register, random_value(register.bits, &mut rng)))
                .collect()
        })
        .collect()
}

fn enumerate_registers(
    registers: &[RegisterDesc],
    index: usize,
    current: &mut Vec<(RegisterDesc, BitVector)>,
    output: &mut Vec<Vec<(RegisterDesc, BitVector)>>,
) {
    let Some(register) = registers.get(index).copied() else {
        output.push(current.clone());
        return;
    };
    for value in 0..(1u64 << register.bits) {
        current.push((
            register,
            BitVector::from_u64(value, register.bits).expect("small value validates"),
        ));
        enumerate_registers(registers, index + 1, current, output);
        current.pop();
    }
}

#[derive(Clone, Debug)]
struct DeterministicRng(u64);

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value;
        value
    }
}

fn random_value(bits: u16, rng: &mut DeterministicRng) -> BitVector {
    let mut limbs = (0..usize::from(bits).div_ceil(64))
        .map(|_| rng.next())
        .collect::<Vec<_>>();
    if !bits.is_multiple_of(64) {
        *limbs.last_mut().expect("non-zero width has one limb") &= (1u64 << (bits % 64)) - 1;
    }
    BitVector::from_limbs(bits, &limbs).expect("random limbs were canonicalized")
}

fn stable_seed(name: &str, bits: u16) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    }) ^ u64::from(bits)
}

fn reg(emitter: &mut RtlEmitter, cid: u32, bits: u16) -> ValueId {
    emitter.reg(RegisterDesc::physical(cid, 0xfe, bits))
}

fn zero(emitter: &mut RtlEmitter, bits: u16) -> ValueId {
    emitter.imm(0, bits)
}

fn one(emitter: &mut RtlEmitter, bits: u16) -> ValueId {
    emitter.imm(1, bits)
}

fn all_ones_limbs(bits: u16) -> Vec<u64> {
    let mut limbs = vec![u64::MAX; usize::from(bits).div_ceil(64)];
    if !bits.is_multiple_of(64) {
        *limbs.last_mut().expect("non-zero width has one limb") = (1u64 << (bits % 64)) - 1;
    }
    limbs
}

fn all_ones(emitter: &mut RtlEmitter, bits: u16) -> ValueId {
    emitter.imm_wide(&all_ones_limbs(bits), bits)
}

fn signed_min(emitter: &mut RtlEmitter, bits: u16) -> ValueId {
    let mut limbs = vec![0; usize::from(bits).div_ceil(64)];
    let sign = usize::from(bits - 1);
    limbs[sign / 64] |= 1_u64 << (sign % 64);
    emitter.imm_wide(&limbs, bits)
}

fn signed_max(emitter: &mut RtlEmitter, bits: u16) -> ValueId {
    let mut limbs = all_ones_limbs(bits);
    let sign = usize::from(bits - 1);
    limbs[sign / 64] &= !(1_u64 << (sign % 64));
    emitter.imm_wide(&limbs, bits)
}

fn all_but_low_bit(emitter: &mut RtlEmitter, bits: u16) -> ValueId {
    let mut limbs = all_ones_limbs(bits);
    limbs[0] &= !1;
    emitter.imm_wide(&limbs, bits)
}

fn folding_only() -> SimplifyConfig {
    SimplifyConfig {
        simplify_identities: false,
        use_known_bits: false,
        simplify_structural: false,
        eliminate_dead_pure: true,
        ..SimplifyConfig::default()
    }
}

fn prove(
    coverage: &mut BTreeSet<RuleId>,
    name: impl Into<String>,
    rule: RuleId,
    widths: &[u16],
    config: SimplifyConfig,
    build: impl Fn(&mut RtlEmitter, u16) -> ValueId + Copy,
) {
    let name = name.into();
    assert!(!widths.is_empty(), "{name}: no safe widths were generated");
    for &bits in widths {
        let witness = Witness::build(name.clone(), rule, bits, config.clone(), build);
        witness.check(stable_seed(&name, bits));
    }
    coverage.insert(rule);
}

fn expected_pure_rules() -> BTreeSet<RuleId> {
    [
        RuleId::ConstantFold,
        RuleId::AddZero,
        RuleId::SubZero,
        RuleId::MulOne,
        RuleId::MulZero,
        RuleId::BitwiseIdentity,
        RuleId::BitwiseAnnihilator,
        RuleId::SameOperand,
        RuleId::ShiftZero,
        RuleId::DivideOne,
        RuleId::RemainderOne,
        RuleId::ConvertNoop,
        RuleId::SelectConstant,
        RuleId::SelectSameArms,
        RuleId::CompareSameOperand,
        RuleId::BooleanCompare,
        RuleId::CompareInversion,
        RuleId::CompareCanonicalOrder,
        RuleId::SelectToMask,
        RuleId::KnownMaskRedundant,
        RuleId::KnownConstantResult,
        RuleId::DoubleUnary,
        RuleId::AffineCancellation,
        RuleId::NegatedArithmetic,
        RuleId::ComplementaryBitwise,
        RuleId::ConversionChain,
        RuleId::RotateInverse,
        RuleId::ExtractInsertedLane,
        RuleId::ExtractDisjointLane,
        RuleId::InsertExtractedLane,
        RuleId::OverwriteInsertedLane,
        RuleId::FlagConditionFusion,
    ]
    .into_iter()
    .collect()
}

fn check_constant_fold_case(
    name: impl Into<String>,
    emitter: RtlEmitter,
    root: ValueId,
    expected: Result<BitVector, EvaluationError>,
) {
    let name = name.into();
    let mut before = emitter.finish_legacy(ControlEffect::FallThrough);
    before.external_roots.push(root);
    before
        .validate()
        .unwrap_or_else(|error| panic!("{name}: invalid constant-fold input: {error}"));
    let inputs = Inputs::default();
    let before_result = Oracle::new(&before, &inputs).evaluate(root);
    assert_eq!(
        before_result, expected,
        "{name}: independent graph evaluator disagrees with direct reference evaluation"
    );

    let mut after = before.clone();
    let mut context = SimplifyContext::new(folding_only());
    let report = context
        .simplify_fragment(&mut after)
        .unwrap_or_else(|error| panic!("{name}: simplification failed: {error}"));
    assert_eq!(
        report.stats.rules.get(RuleId::ConstantFold) > 0,
        expected.is_ok(),
        "{name}: constant folding must apply exactly for defined reference evaluations"
    );
    let after_result = Oracle::new(&after, &inputs).evaluate(after.external_roots[0]);
    assert_eq!(
        before_result, after_result,
        "{name}: folding changed behavior"
    );
}

#[test]
fn constant_folding_exhausts_every_admissible_small_bit_pattern() {
    let binary_ops = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::MulWideU,
        BinOp::MulWideS,
        BinOp::UDiv,
        BinOp::SDiv,
        BinOp::URem,
        BinOp::SRem,
        BinOp::And,
        BinOp::Or,
        BinOp::Xor,
        BinOp::AndNot,
        BinOp::OrNot,
        BinOp::Xnor,
        BinOp::Shl,
        BinOp::LShr,
        BinOp::AShr,
        BinOp::Rol,
        BinOp::Ror,
        BinOp::AddSatU,
        BinOp::SubSatU,
        BinOp::AddSatS,
        BinOp::SubSatS,
    ];
    for bits in 1..=4 {
        let limit = 1u64 << bits;
        for op in binary_ops {
            for left in 0..limit {
                for right in 0..limit {
                    let left_ref = BitVector::from_u64(left, bits).unwrap();
                    let right_ref = BitVector::from_u64(right, bits).unwrap();
                    let expected = evaluate_binop(op, &left_ref, &right_ref);
                    let mut emitter = RtlEmitter::new();
                    let left_value = emitter.imm(left, bits);
                    let right_value = emitter.imm(right, bits);
                    let root = emitter.binop(op, left_value, right_value, bits);
                    check_constant_fold_case(
                        format!("binop-{op:?}-i{bits}-{left:#x}-{right:#x}"),
                        emitter,
                        root,
                        expected,
                    );
                }
            }
        }
    }

    for bits in 1..=4 {
        let limit = 1u64 << bits;
        for op in [
            UnOp::Not,
            UnOp::Neg,
            UnOp::Popcnt,
            UnOp::Clz,
            UnOp::Ctz,
            UnOp::BitReverse,
        ] {
            for value in 0..limit {
                let input = BitVector::from_u64(value, bits).unwrap();
                let expected = evaluate_unop(op, &input);
                let mut emitter = RtlEmitter::new();
                let input = emitter.imm(value, bits);
                let root = emitter.unop(op, input, bits);
                check_constant_fold_case(
                    format!("unop-{op:?}-i{bits}-{value:#x}"),
                    emitter,
                    root,
                    expected,
                );
            }
        }
    }
    for value in 0..=u8::MAX {
        let input = BitVector::from_u64(u64::from(value), 8).unwrap();
        let expected = evaluate_unop(UnOp::Bswap, &input);
        let mut emitter = RtlEmitter::new();
        let input = emitter.imm(u64::from(value), 8);
        let root = emitter.unop(UnOp::Bswap, input, 8);
        check_constant_fold_case(format!("unop-Bswap-i8-{value:#x}"), emitter, root, expected);
    }

    for bits in 1..=4 {
        let limit = 1u64 << bits;
        for op in [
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
        ] {
            for left in 0..limit {
                for right in 0..limit {
                    let left_ref = BitVector::from_u64(left, bits).unwrap();
                    let right_ref = BitVector::from_u64(right, bits).unwrap();
                    let expected = evaluate_compare(op, &left_ref, &right_ref);
                    let mut emitter = RtlEmitter::new();
                    let left_value = emitter.imm(left, bits);
                    let right_value = emitter.imm(right, bits);
                    let root = emitter.compare(op, left_value, right_value);
                    check_constant_fold_case(
                        format!("compare-{op:?}-i{bits}-{left:#x}-{right:#x}"),
                        emitter,
                        root,
                        expected,
                    );
                }
            }
        }
    }

    for bits in 1..=4 {
        let limit = 1u64 << bits;
        for value in 0..limit {
            let input_ref = BitVector::from_u64(value, bits).unwrap();
            for kind in [ConvertKind::Zext, ConvertKind::Sext] {
                let to_bits = bits + 1;
                let expected = match kind {
                    ConvertKind::Zext => input_ref.zero_extend(to_bits),
                    ConvertKind::Sext => input_ref.sign_extend(to_bits),
                    ConvertKind::Trunc => unreachable!(),
                };
                let mut emitter = RtlEmitter::new();
                let input = emitter.imm(value, bits);
                let root = match kind {
                    ConvertKind::Zext => emitter.zext(input, to_bits),
                    ConvertKind::Sext => emitter.sext(input, to_bits),
                    ConvertKind::Trunc => unreachable!(),
                };
                check_constant_fold_case(
                    format!("convert-{kind:?}-i{bits}-{value:#x}"),
                    emitter,
                    root,
                    expected,
                );
            }
            if bits > 1 {
                let expected = input_ref.truncate(bits - 1);
                let mut emitter = RtlEmitter::new();
                let input = emitter.imm(value, bits);
                let root = emitter.trunc(input, bits - 1);
                check_constant_fold_case(
                    format!("convert-Trunc-i{bits}-{value:#x}"),
                    emitter,
                    root,
                    expected,
                );
            }
        }
    }

    for bits in 1..=4 {
        let limit = 1u64 << bits;
        for condition in 0..=1 {
            for when_true in 0..limit {
                for when_false in 0..limit {
                    let condition_ref = BitVector::from_u64(condition, 1).unwrap();
                    let true_ref = BitVector::from_u64(when_true, bits).unwrap();
                    let false_ref = BitVector::from_u64(when_false, bits).unwrap();
                    let expected = evaluate_select(&condition_ref, &true_ref, &false_ref);
                    let mut emitter = RtlEmitter::new();
                    let condition_value = emitter.imm(condition, 1);
                    let true_value = emitter.imm(when_true, bits);
                    let false_value = emitter.imm(when_false, bits);
                    let root = emitter.select(condition_value, true_value, false_value);
                    check_constant_fold_case(
                        format!("select-i{bits}-{condition}-{when_true:#x}-{when_false:#x}"),
                        emitter,
                        root,
                        expected,
                    );
                }
            }
        }
    }
}

#[test]
fn every_pure_rule_preserves_independent_concrete_evaluation() {
    let mut coverage = BTreeSet::new();

    for op in [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::UDiv,
        BinOp::SDiv,
        BinOp::URem,
        BinOp::SRem,
        BinOp::And,
        BinOp::Or,
        BinOp::Xor,
        BinOp::AndNot,
        BinOp::OrNot,
        BinOp::Xnor,
        BinOp::Shl,
        BinOp::LShr,
        BinOp::AShr,
        BinOp::Rol,
        BinOp::Ror,
        BinOp::AddSatU,
        BinOp::SubSatU,
        BinOp::AddSatS,
        BinOp::SubSatS,
    ] {
        prove(
            &mut coverage,
            format!("constant-fold-binop-{op:?}"),
            RuleId::ConstantFold,
            GENERAL_WIDTHS,
            folding_only(),
            move |emitter, bits| {
                let left_value = if bits == 1 && matches!(op, BinOp::SDiv | BinOp::SRem) {
                    0
                } else {
                    3
                };
                let right_value =
                    if matches!(op, BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem) {
                        1
                    } else if matches!(
                        op,
                        BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror
                    ) {
                        1u64.min(u64::from(bits - 1))
                    } else {
                        5
                    };
                let left = emitter.imm(left_value, bits);
                let right = emitter.imm(right_value, bits);
                emitter.binop(op, left, right, bits)
            },
        );
    }
    for op in [BinOp::MulWideU, BinOp::MulWideS] {
        prove(
            &mut coverage,
            format!("constant-fold-binop-{op:?}"),
            RuleId::ConstantFold,
            MUL_WIDE_WIDTHS,
            folding_only(),
            move |emitter, bits| {
                let left = emitter.imm(3, bits);
                let right = emitter.imm(5, bits);
                emitter.binop(op, left, right, bits)
            },
        );
    }
    for op in [
        UnOp::Not,
        UnOp::Neg,
        UnOp::Popcnt,
        UnOp::Clz,
        UnOp::Ctz,
        UnOp::BitReverse,
    ] {
        prove(
            &mut coverage,
            format!("constant-fold-unop-{op:?}"),
            RuleId::ConstantFold,
            GENERAL_WIDTHS,
            folding_only(),
            move |emitter, bits| {
                let value = emitter.imm(5, bits);
                emitter.unop(op, value, bits)
            },
        );
    }
    prove(
        &mut coverage,
        "constant-fold-unop-bswap",
        RuleId::ConstantFold,
        BYTE_WIDTHS,
        folding_only(),
        |emitter, bits| {
            let value = emitter.imm(0xa5, bits);
            emitter.unop(UnOp::Bswap, value, bits)
        },
    );
    for op in [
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
    ] {
        prove(
            &mut coverage,
            format!("constant-fold-compare-{op:?}"),
            RuleId::ConstantFold,
            GENERAL_WIDTHS,
            folding_only(),
            move |emitter, bits| {
                let left = emitter.imm(3, bits);
                let right = emitter.imm(5, bits);
                emitter.compare(op, left, right)
            },
        );
    }
    for kind in [ConvertKind::Zext, ConvertKind::Sext] {
        prove(
            &mut coverage,
            format!("constant-fold-convert-{kind:?}"),
            RuleId::ConstantFold,
            WIDEN_WIDTHS,
            folding_only(),
            move |emitter, bits| {
                let input = emitter.imm(5, bits);
                match kind {
                    ConvertKind::Zext => emitter.zext(input, bits * 2),
                    ConvertKind::Sext => emitter.sext(input, bits * 2),
                    ConvertKind::Trunc => unreachable!(),
                }
            },
        );

        prove(
            &mut coverage,
            format!("conversion-chain-{kind:?}-then-intermediate-trunc"),
            RuleId::ConversionChain,
            CONVERSION_CHAIN_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let extended = match kind {
                    ConvertKind::Zext => emitter.zext(value, bits * 4),
                    ConvertKind::Sext => emitter.sext(value, bits * 4),
                    ConvertKind::Trunc => unreachable!(),
                };
                emitter.trunc(extended, bits * 2)
            },
        );
    }
    prove(
        &mut coverage,
        "conversion-chain-double-trunc",
        RuleId::ConversionChain,
        TRUNCATION_CHAIN_WIDTHS,
        SimplifyConfig::default(),
        |emitter, bits| {
            let value = reg(emitter, 1, bits);
            let inner = emitter.trunc(value, bits - 1);
            emitter.trunc(inner, bits - 2)
        },
    );
    prove(
        &mut coverage,
        "conversion-chain-extension-then-narrow-below-source",
        RuleId::ConversionChain,
        &[3, 4, 8, 65, 256],
        SimplifyConfig::default(),
        |emitter, bits| {
            let value = reg(emitter, 1, bits);
            let extended = emitter.zext(value, bits * 2);
            emitter.trunc(extended, bits - 1)
        },
    );
    prove(
        &mut coverage,
        "constant-fold-convert-trunc",
        RuleId::ConstantFold,
        TRUNC_WIDTHS,
        folding_only(),
        |emitter, bits| {
            let input = emitter.imm(5, bits);
            emitter.trunc(input, bits.saturating_sub(1).max(1))
        },
    );
    for condition in [0, 1] {
        prove(
            &mut coverage,
            format!("constant-fold-select-{condition}"),
            RuleId::ConstantFold,
            GENERAL_WIDTHS,
            folding_only(),
            move |emitter, bits| {
                let condition = emitter.imm(condition, 1);
                let when_true = emitter.imm(3, bits);
                let when_false = emitter.imm(5, bits);
                emitter.select(condition, when_true, when_false)
            },
        );
    }

    for op in [BinOp::Add, BinOp::AddSatS, BinOp::AddSatU] {
        for swapped in [false, true] {
            prove(
                &mut coverage,
                format!("add-zero-{op:?}-{swapped}"),
                RuleId::AddZero,
                GENERAL_WIDTHS,
                SimplifyConfig::default(),
                move |emitter, bits| {
                    let value = reg(emitter, 1, bits);
                    let zero = zero(emitter, bits);
                    let (left, right) = if swapped {
                        (zero, value)
                    } else {
                        (value, zero)
                    };
                    emitter.binop(op, left, right, bits)
                },
            );
        }
    }
    for op in [BinOp::Sub, BinOp::SubSatS, BinOp::SubSatU] {
        prove(
            &mut coverage,
            format!("sub-zero-{op:?}"),
            RuleId::SubZero,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let zero = zero(emitter, bits);
                emitter.binop(op, value, zero, bits)
            },
        );
    }
    for swapped in [false, true] {
        prove(
            &mut coverage,
            format!("mul-one-{swapped}"),
            RuleId::MulOne,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let one = one(emitter, bits);
                let (left, right) = if swapped { (one, value) } else { (value, one) };
                emitter.binop(BinOp::Mul, left, right, bits)
            },
        );
    }
    for op in [BinOp::Mul, BinOp::MulWideU, BinOp::MulWideS] {
        for swapped in [false, true] {
            let widths = if matches!(op, BinOp::Mul) {
                GENERAL_WIDTHS
            } else {
                MUL_WIDE_WIDTHS
            };
            prove(
                &mut coverage,
                format!("mul-zero-{op:?}-{swapped}"),
                RuleId::MulZero,
                widths,
                SimplifyConfig::default(),
                move |emitter, bits| {
                    let value = reg(emitter, 1, bits);
                    let zero = zero(emitter, bits);
                    let (left, right) = if swapped {
                        (zero, value)
                    } else {
                        (value, zero)
                    };
                    emitter.binop(op, left, right, bits)
                },
            );
        }
    }

    let identity_cases = [
        (BinOp::And, true, false),
        (BinOp::And, true, true),
        (BinOp::Or, false, false),
        (BinOp::Or, false, true),
        (BinOp::Xor, false, false),
        (BinOp::Xor, false, true),
        (BinOp::AndNot, false, false),
        (BinOp::OrNot, true, false),
        (BinOp::Xnor, true, false),
        (BinOp::Xnor, true, true),
    ];
    for (op, constant_is_all, swapped) in identity_cases {
        prove(
            &mut coverage,
            format!("bitwise-identity-{op:?}-{constant_is_all}-{swapped}"),
            RuleId::BitwiseIdentity,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let constant = if constant_is_all {
                    all_ones(emitter, bits)
                } else {
                    zero(emitter, bits)
                };
                let (left, right) = if swapped {
                    (constant, value)
                } else {
                    (value, constant)
                };
                emitter.binop(op, left, right, bits)
            },
        );
    }

    let annihilator_cases = [
        (BinOp::And, false, false),
        (BinOp::And, false, true),
        (BinOp::Or, true, false),
        (BinOp::Or, true, true),
        (BinOp::AndNot, false, true),
        (BinOp::OrNot, false, false),
    ];
    for (op, constant_is_all, swapped) in annihilator_cases {
        prove(
            &mut coverage,
            format!("bitwise-annihilator-{op:?}-{constant_is_all}-{swapped}"),
            RuleId::BitwiseAnnihilator,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let constant = if constant_is_all {
                    all_ones(emitter, bits)
                } else {
                    zero(emitter, bits)
                };
                let (left, right) = if swapped {
                    (constant, value)
                } else {
                    (value, constant)
                };
                emitter.binop(op, left, right, bits)
            },
        );
    }

    for op in [
        BinOp::And,
        BinOp::Or,
        BinOp::Sub,
        BinOp::Xor,
        BinOp::AndNot,
        BinOp::Xnor,
        BinOp::OrNot,
    ] {
        prove(
            &mut coverage,
            format!("same-operand-{op:?}"),
            RuleId::SameOperand,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                emitter.binop(op, value, value, bits)
            },
        );
    }
    for op in [BinOp::Shl, BinOp::LShr, BinOp::AShr, BinOp::Rol, BinOp::Ror] {
        prove(
            &mut coverage,
            format!("shift-zero-{op:?}"),
            RuleId::ShiftZero,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let count = zero(emitter, bits);
                emitter.binop(op, value, count, bits)
            },
        );
    }
    for op in [BinOp::UDiv, BinOp::SDiv] {
        let widths = if matches!(op, BinOp::SDiv) {
            SIGNED_ONE_WIDTHS
        } else {
            GENERAL_WIDTHS
        };
        prove(
            &mut coverage,
            format!("divide-one-{op:?}"),
            RuleId::DivideOne,
            widths,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let divisor = one(emitter, bits);
                emitter.binop(op, value, divisor, bits)
            },
        );
    }
    for op in [BinOp::URem, BinOp::SRem] {
        let widths = if matches!(op, BinOp::SRem) {
            SIGNED_ONE_WIDTHS
        } else {
            GENERAL_WIDTHS
        };
        prove(
            &mut coverage,
            format!("remainder-one-{op:?}"),
            RuleId::RemainderOne,
            widths,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let divisor = one(emitter, bits);
                emitter.binop(op, value, divisor, bits)
            },
        );
    }

    // Same-width conversions are rejected by RTL admission; the applicable
    // ConvertNoop rule is the truncation of a prior exact extension below.
    for extension in [ConvertKind::Zext, ConvertKind::Sext] {
        prove(
            &mut coverage,
            format!("convert-noop-roundtrip-{extension:?}"),
            RuleId::ConvertNoop,
            WIDEN_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let extended = match extension {
                    ConvertKind::Zext => emitter.zext(value, bits * 2),
                    ConvertKind::Sext => emitter.sext(value, bits * 2),
                    ConvertKind::Trunc => unreachable!(),
                };
                emitter.trunc(extended, bits)
            },
        );
    }

    for condition in [0, 1] {
        prove(
            &mut coverage,
            format!("select-constant-{condition}"),
            RuleId::SelectConstant,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let condition = emitter.imm(condition, 1);
                let when_true = reg(emitter, 1, bits);
                let when_false = reg(emitter, 2, bits);
                emitter.select(condition, when_true, when_false)
            },
        );
    }
    prove(
        &mut coverage,
        "select-same-arms",
        RuleId::SelectSameArms,
        GENERAL_WIDTHS,
        SimplifyConfig::default(),
        |emitter, bits| {
            let condition = reg(emitter, 1, 1);
            let value = reg(emitter, 2, bits);
            emitter.select(condition, value, value)
        },
    );
    for op in [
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
    ] {
        prove(
            &mut coverage,
            format!("compare-same-operand-{op:?}"),
            RuleId::CompareSameOperand,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                emitter.compare(op, value, value)
            },
        );
    }
    for swapped in [false, true] {
        for (op, constant) in [
            (CmpOp::Ne, 0),
            (CmpOp::Eq, 1),
            (CmpOp::Eq, 0),
            (CmpOp::Ne, 1),
        ] {
            prove(
                &mut coverage,
                format!("boolean-compare-{op:?}-{constant}-{swapped}"),
                RuleId::BooleanCompare,
                &[1],
                SimplifyConfig::default(),
                move |emitter, _bits| {
                    let predicate = reg(emitter, 1, 1);
                    let constant = emitter.imm(constant, 1);
                    if swapped {
                        emitter.compare(op, constant, predicate)
                    } else {
                        emitter.compare(op, predicate, constant)
                    }
                },
            );
        }
    }
    for op in [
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
    ] {
        prove(
            &mut coverage,
            format!("compare-inversion-{op:?}"),
            RuleId::CompareInversion,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let left = reg(emitter, 1, bits);
                let right = reg(emitter, 2, bits);
                let compared = emitter.compare(op, left, right);
                emitter.unop(UnOp::Not, compared, 1)
            },
        );
        prove(
            &mut coverage,
            format!("compare-inversion-xor-{op:?}"),
            RuleId::CompareInversion,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let left = reg(emitter, 1, bits);
                let right = reg(emitter, 2, bits);
                let compared = emitter.compare(op, left, right);
                let one = emitter.imm(1, 1);
                emitter.binop(BinOp::Xor, compared, one, 1)
            },
        );
    }
    for op in [CmpOp::UGt, CmpOp::UGe, CmpOp::SGt, CmpOp::SGe] {
        prove(
            &mut coverage,
            format!("compare-canonical-order-{op:?}"),
            RuleId::CompareCanonicalOrder,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let left = reg(emitter, 1, bits);
                let right = reg(emitter, 2, bits);
                emitter.compare(op, left, right)
            },
        );
    }
    for mask in [false, true] {
        prove(
            &mut coverage,
            format!("select-to-mask-{mask}"),
            RuleId::SelectToMask,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let condition = reg(emitter, 1, 1);
                let when_true = if mask {
                    all_ones(emitter, bits)
                } else {
                    one(emitter, bits)
                };
                let when_false = zero(emitter, bits);
                emitter.select(condition, when_true, when_false)
            },
        );
    }
    prove(
        &mut coverage,
        "select-to-inverted-boolean",
        RuleId::SelectToMask,
        &[1],
        SimplifyConfig::default(),
        |emitter, _bits| {
            let condition = reg(emitter, 1, 1);
            let when_true = zero(emitter, 1);
            let when_false = one(emitter, 1);
            emitter.select(condition, when_true, when_false)
        },
    );

    for op in [BinOp::And, BinOp::Or] {
        for swapped in [false, true] {
            prove(
                &mut coverage,
                format!("known-mask-redundant-{op:?}-{swapped}"),
                RuleId::KnownMaskRedundant,
                KNOWN_MASK_WIDTHS,
                SimplifyConfig::default(),
                move |emitter, bits| {
                    let value = reg(emitter, 1, bits);
                    let bit = one(emitter, bits);
                    let known = if matches!(op, BinOp::And) {
                        let mask = all_but_low_bit(emitter, bits);
                        emitter.binop(BinOp::And, value, mask, bits)
                    } else {
                        emitter.binop(BinOp::Or, value, bit, bits)
                    };
                    let mask = if matches!(op, BinOp::And) {
                        all_but_low_bit(emitter, bits)
                    } else {
                        one(emitter, bits)
                    };
                    let (left, right) = if swapped {
                        (mask, known)
                    } else {
                        (known, mask)
                    };
                    emitter.binop(op, left, right, bits)
                },
            );
        }
    }
    for case in 0..10 {
        prove(
            &mut coverage,
            format!("known-constant-comparison-bound-{case}"),
            RuleId::KnownConstantResult,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                match case {
                    0 => {
                        let bound = zero(emitter, bits);
                        emitter.compare(CmpOp::ULt, value, bound)
                    }
                    1 => {
                        let bound = zero(emitter, bits);
                        emitter.compare(CmpOp::UGe, value, bound)
                    }
                    2 => {
                        let bound = all_ones(emitter, bits);
                        emitter.compare(CmpOp::ULe, value, bound)
                    }
                    3 => {
                        let bound = all_ones(emitter, bits);
                        emitter.compare(CmpOp::UGt, value, bound)
                    }
                    4 => {
                        let bound = signed_min(emitter, bits);
                        emitter.compare(CmpOp::SLt, value, bound)
                    }
                    5 => {
                        let bound = signed_min(emitter, bits);
                        emitter.compare(CmpOp::SGe, value, bound)
                    }
                    6 => {
                        let bound = signed_max(emitter, bits);
                        emitter.compare(CmpOp::SLe, value, bound)
                    }
                    7 => {
                        let bound = signed_max(emitter, bits);
                        emitter.compare(CmpOp::SGt, value, bound)
                    }
                    8 => {
                        let bound = signed_min(emitter, bits);
                        emitter.compare(CmpOp::SLe, bound, value)
                    }
                    9 => {
                        let bound = signed_max(emitter, bits);
                        emitter.compare(CmpOp::SGe, bound, value)
                    }
                    _ => unreachable!(),
                }
            },
        );
    }

    for op in [UnOp::Not, UnOp::Neg, UnOp::BitReverse] {
        prove(
            &mut coverage,
            format!("double-unary-{op:?}"),
            RuleId::DoubleUnary,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let inner = emitter.unop(op, value, bits);
                emitter.unop(op, inner, bits)
            },
        );
    }
    prove(
        &mut coverage,
        "double-unary-bswap",
        RuleId::DoubleUnary,
        BYTE_WIDTHS,
        SimplifyConfig::default(),
        |emitter, bits| {
            let value = reg(emitter, 1, bits);
            let inner = emitter.unop(UnOp::Bswap, value, bits);
            emitter.unop(UnOp::Bswap, inner, bits)
        },
    );

    for op in [BinOp::And, BinOp::Or, BinOp::Xor, BinOp::Xnor] {
        for swapped in [false, true] {
            prove(
                &mut coverage,
                format!("complementary-bitwise-{op:?}-{swapped}"),
                RuleId::ComplementaryBitwise,
                GENERAL_WIDTHS,
                SimplifyConfig::default(),
                move |emitter, bits| {
                    let value = reg(emitter, 1, bits);
                    let complement = emitter.unop(UnOp::Not, value, bits);
                    let (left, right) = if swapped {
                        (complement, value)
                    } else {
                        (value, complement)
                    };
                    emitter.binop(op, left, right, bits)
                },
            );
        }
    }

    for kind in [ConvertKind::Zext, ConvertKind::Sext] {
        prove(
            &mut coverage,
            format!("conversion-chain-{kind:?}"),
            RuleId::ConversionChain,
            CONVERSION_CHAIN_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let inner = match kind {
                    ConvertKind::Zext => emitter.zext(value, bits * 2),
                    ConvertKind::Sext => emitter.sext(value, bits * 2),
                    ConvertKind::Trunc => unreachable!(),
                };
                match kind {
                    ConvertKind::Zext => emitter.zext(inner, bits * 4),
                    ConvertKind::Sext => emitter.sext(inner, bits * 4),
                    ConvertKind::Trunc => unreachable!(),
                }
            },
        );
    }

    for shape in 0..4 {
        prove(
            &mut coverage,
            format!("affine-cancellation-{shape}"),
            RuleId::AffineCancellation,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let x = reg(emitter, 1, bits);
                let y = reg(emitter, 2, bits);
                match shape {
                    0 => {
                        let sum = emitter.binop(BinOp::Add, x, y, bits);
                        emitter.binop(BinOp::Sub, sum, y, bits)
                    }
                    1 => {
                        let sum = emitter.binop(BinOp::Add, x, y, bits);
                        emitter.binop(BinOp::Sub, sum, x, bits)
                    }
                    2 => {
                        let difference = emitter.binop(BinOp::Sub, x, y, bits);
                        emitter.binop(BinOp::Add, difference, y, bits)
                    }
                    3 => {
                        let difference = emitter.binop(BinOp::Sub, x, y, bits);
                        emitter.binop(BinOp::Add, y, difference, bits)
                    }
                    _ => unreachable!(),
                }
            },
        );
    }
    prove(
        &mut coverage,
        "affine-cancellation-multi-term",
        RuleId::AffineCancellation,
        GENERAL_WIDTHS,
        SimplifyConfig::default(),
        |emitter, bits| {
            let x = reg(emitter, 1, bits);
            let y = reg(emitter, 2, bits);
            let z = reg(emitter, 3, bits);
            let xy = emitter.binop(BinOp::Add, x, y, bits);
            let xyz = emitter.binop(BinOp::Add, xy, z, bits);
            emitter.binop(BinOp::Sub, xyz, x, bits)
        },
    );

    for shape in 0..3 {
        prove(
            &mut coverage,
            format!("negated-arithmetic-{shape}"),
            RuleId::NegatedArithmetic,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let x = reg(emitter, 1, bits);
                let y = reg(emitter, 2, bits);
                let negated = emitter.unop(UnOp::Neg, y, bits);
                match shape {
                    0 => emitter.binop(BinOp::Add, x, negated, bits),
                    1 => emitter.binop(BinOp::Add, negated, x, bits),
                    2 => emitter.binop(BinOp::Sub, x, negated, bits),
                    _ => unreachable!(),
                }
            },
        );
    }
    prove(
        &mut coverage,
        "negated-arithmetic-zero-minus",
        RuleId::NegatedArithmetic,
        GENERAL_WIDTHS,
        SimplifyConfig::default(),
        |emitter, bits| {
            let zero = zero(emitter, bits);
            let value = reg(emitter, 1, bits);
            emitter.binop(BinOp::Sub, zero, value, bits)
        },
    );
    for swapped in [false, true] {
        prove(
            &mut coverage,
            format!("negated-arithmetic-mul-all-ones-{swapped}"),
            RuleId::NegatedArithmetic,
            SIGNED_ONE_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let minus_one = all_ones(emitter, bits);
                let (left, right) = if swapped {
                    (minus_one, value)
                } else {
                    (value, minus_one)
                };
                emitter.binop(BinOp::Mul, left, right, bits)
            },
        );
    }
    for (inner, outer) in [(BinOp::Rol, BinOp::Ror), (BinOp::Ror, BinOp::Rol)] {
        prove(
            &mut coverage,
            format!("rotate-inverse-{inner:?}-{outer:?}"),
            RuleId::RotateInverse,
            SIGNED_ONE_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let value = reg(emitter, 1, bits);
                let count = emitter.imm(u64::from(bits - 1), bits);
                let rotated = emitter.binop(inner, value, count, bits);
                emitter.binop(outer, rotated, count, bits)
            },
        );
    }

    let lane_widths = [1, 8, 65, 128, 512];
    let lane_bits = |total_bits| match total_bits {
        65 => 13,
        128 => 16,
        512 => 64,
        _ => 1,
    };
    prove(
        &mut coverage,
        "extract-inserted-lane",
        RuleId::ExtractInsertedLane,
        &lane_widths,
        SimplifyConfig::default(),
        |emitter, total_bits| {
            let element_bits = lane_bits(total_bits);
            let lane = u32::from(total_bits / element_bits - 1);
            let vector = reg(emitter, 1, total_bits);
            let element = reg(emitter, 2, element_bits);
            let inserted = emitter.insert_element(vector, element, lane, total_bits);
            emitter.extract_element(inserted, lane, element_bits)
        },
    );
    prove(
        &mut coverage,
        "extract-disjoint-lane",
        RuleId::ExtractDisjointLane,
        &[8, 65, 128, 512],
        SimplifyConfig::default(),
        |emitter, total_bits| {
            let element_bits = lane_bits(total_bits);
            let vector = reg(emitter, 1, total_bits);
            let element = reg(emitter, 2, element_bits);
            let inserted = emitter.insert_element(vector, element, 1, total_bits);
            emitter.extract_element(inserted, 0, element_bits)
        },
    );
    prove(
        &mut coverage,
        "insert-extracted-lane",
        RuleId::InsertExtractedLane,
        &lane_widths,
        SimplifyConfig::default(),
        |emitter, total_bits| {
            let element_bits = lane_bits(total_bits);
            let lane = u32::from(total_bits / element_bits - 1);
            let vector = reg(emitter, 1, total_bits);
            let element = emitter.extract_element(vector, lane, element_bits);
            emitter.insert_element(vector, element, lane, total_bits)
        },
    );
    prove(
        &mut coverage,
        "overwrite-inserted-lane",
        RuleId::OverwriteInsertedLane,
        &lane_widths,
        SimplifyConfig::default(),
        |emitter, total_bits| {
            let element_bits = lane_bits(total_bits);
            let lane = u32::from(total_bits / element_bits - 1);
            let vector = reg(emitter, 1, total_bits);
            let overwritten = reg(emitter, 2, element_bits);
            let replacement = reg(emitter, 3, element_bits);
            let inserted = emitter.insert_element(vector, overwritten, lane, total_bits);
            emitter.insert_element(inserted, replacement, lane, total_bits)
        },
    );
    for op in [CmpOp::Eq, CmpOp::Ne] {
        prove(
            &mut coverage,
            format!("flag-fusion-sub-zero-{op:?}"),
            RuleId::FlagConditionFusion,
            &[2, 3, 4],
            SimplifyConfig::default(),
            move |emitter, bits| {
                let left = reg(emitter, 1, bits);
                let right = reg(emitter, 2, bits);
                let diff = emitter.binop(BinOp::Sub, left, right, bits);
                let zero = emitter.imm(0, bits);
                emitter.compare(op, diff, zero)
            },
        );
    }
    prove(
        &mut coverage,
        "flag-fusion-sub-sf-xor-of",
        RuleId::FlagConditionFusion,
        GENERAL_WIDTHS,
        SimplifyConfig::default(),
        |emitter, bits| {
            let left = reg(emitter, 1, bits);
            let right = reg(emitter, 2, bits);
            let diff = emitter.binop(BinOp::Sub, left, right, bits);
            let zero = emitter.imm(0, bits);
            let sf = emitter.compare(CmpOp::SLt, diff, zero);
            let ab = emitter.binop(BinOp::Xor, left, right, bits);
            let ar = emitter.binop(BinOp::Xor, left, diff, bits);
            let ovf_bits = emitter.binop(BinOp::And, ab, ar, bits);
            let of = emitter.compare(CmpOp::SLt, ovf_bits, zero);
            emitter.binop(BinOp::Xor, sf, of, 1)
        },
    );
    for op in [CmpOp::Eq, CmpOp::Ne] {
        prove(
            &mut coverage,
            format!("flag-fusion-sub-sf-{op:?}-of"),
            RuleId::FlagConditionFusion,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let left = reg(emitter, 1, bits);
                let right = reg(emitter, 2, bits);
                let diff = emitter.binop(BinOp::Sub, left, right, bits);
                let zero = emitter.imm(0, bits);
                let sf = emitter.compare(CmpOp::SLt, diff, zero);
                let ab = emitter.binop(BinOp::Xor, left, right, bits);
                let ar = emitter.binop(BinOp::Xor, left, diff, bits);
                let ovf_bits = emitter.binop(BinOp::And, ab, ar, bits);
                let of = emitter.compare(CmpOp::SLt, ovf_bits, zero);
                emitter.compare(op, sf, of)
            },
        );
    }
    for ord in [CmpOp::ULt, CmpOp::SLt, CmpOp::UGt, CmpOp::SGt] {
        prove(
            &mut coverage,
            format!("flag-fusion-combined-or-{ord:?}"),
            RuleId::FlagConditionFusion,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let left = reg(emitter, 1, bits);
                let right = reg(emitter, 2, bits);
                let c1 = emitter.compare(ord, left, right);
                let c2 = emitter.compare(CmpOp::Eq, left, right);
                emitter.binop(BinOp::Or, c1, c2, 1)
            },
        );
    }
    for ord in [CmpOp::ULe, CmpOp::SLe, CmpOp::UGe, CmpOp::SGe] {
        prove(
            &mut coverage,
            format!("flag-fusion-combined-and-{ord:?}"),
            RuleId::FlagConditionFusion,
            GENERAL_WIDTHS,
            SimplifyConfig::default(),
            move |emitter, bits| {
                let left = reg(emitter, 1, bits);
                let right = reg(emitter, 2, bits);
                let c1 = emitter.compare(ord, left, right);
                let c2 = emitter.compare(CmpOp::Ne, left, right);
                emitter.binop(BinOp::And, c1, c2, 1)
            },
        );
    }

    assert_eq!(
        coverage,
        expected_pure_rules(),
        "the property matrix must explicitly witness every pure RuleId"
    );
}

static MASK_ZERO: [u64; 1] = [0b1000];
static MASK_ONE: [u64; 1] = [0b0001];
static RANGE_MIN: [u64; 1] = [2];
static RANGE_MAX: [u64; 1] = [5];
static FINITE_0: [u64; 1] = [0];
static FINITE_3: [u64; 1] = [3];
static FINITE_10: [u64; 1] = [10];
static FINITE_15: [u64; 1] = [15];
static FINITE_VALUES: [ChoiceAlternative; 4] = [
    ChoiceAlternative::new(&FINITE_0),
    ChoiceAlternative::new(&FINITE_3),
    ChoiceAlternative::new(&FINITE_10),
    ChoiceAlternative::new(&FINITE_15),
];

#[derive(Clone, Copy)]
struct DomainCase {
    name: &'static str,
    domain: ChoiceDomain,
    values: &'static [u64],
}

static ANY_VALUES: [u64; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
static MASK_VALUES: [u64; 4] = [1, 3, 5, 7];
static RANGE_VALUES: [u64; 4] = [2, 3, 4, 5];
static FINITE_SAMPLES: [u64; 4] = [0, 3, 10, 15];

fn choice_domains() -> [DomainCase; 4] {
    [
        DomainCase {
            name: "any",
            domain: ChoiceDomain::Any,
            values: &ANY_VALUES,
        },
        DomainCase {
            name: "masked",
            domain: ChoiceDomain::Masked {
                known_zero: &MASK_ZERO,
                known_one: &MASK_ONE,
            },
            values: &MASK_VALUES,
        },
        DomainCase {
            name: "range",
            domain: ChoiceDomain::UnsignedRange {
                min: &RANGE_MIN,
                max: &RANGE_MAX,
            },
            values: &RANGE_VALUES,
        },
        DomainCase {
            name: "finite",
            domain: ChoiceDomain::Finite(&FINITE_VALUES),
            values: &FINITE_SAMPLES,
        },
    ]
}

#[test]
fn choice_scopes_kinds_and_constrained_domains_preserve_identity() {
    let scopes = [
        ChoiceScope::FreshPerObservation,
        ChoiceScope::ProducedValue,
        ChoiceScope::InstructionExecution,
        ChoiceScope::ExecutionSession,
        ChoiceScope::MachineProfile,
        ChoiceScope::ExternallySupplied,
    ];
    let kinds = [
        ChoiceKind::Unspecified,
        ChoiceKind::ConstrainedUnpredictable,
        ChoiceKind::ImplementationDefined,
        ChoiceKind::Environment,
        ChoiceKind::Entropy,
        ChoiceKind::Uninitialized,
    ];
    for scope in scopes {
        for kind in kinds {
            for domain in choice_domains() {
                let correlation = scope
                    .requires_correlation_key()
                    .then_some(ChoiceKey::new(0xabc));
                let request =
                    ChoiceTemplate::new(kind, scope, correlation, domain.domain).resolve(4);
                let name = format!("choice-{scope:?}-{kind:?}-{}", domain.name);
                let witness = Witness::build(
                    name,
                    RuleId::SameOperand,
                    4,
                    SimplifyConfig::default(),
                    move |emitter, _| {
                        let choice = emitter.choice(request);
                        emitter.binop(BinOp::Xor, choice, choice, 4)
                    },
                );
                let Node::Choice { spec, .. } = witness
                    .before
                    .nodes
                    .iter()
                    .find(|node| matches!(node, Node::Choice { .. }))
                    .expect("generated choice node")
                else {
                    unreachable!()
                };
                let binding = choice_binding(*spec.as_ref());
                for value in domain.values {
                    witness.check_choice_inputs(BTreeMap::from([(
                        binding.clone(),
                        BitVector::from_u64(*value, 4).expect("domain sample validates"),
                    )]));
                }
            }
        }
    }
}

#[test]
fn correlated_sites_are_sampled_once_per_key_and_independent_sites_are_not() {
    for scope in [
        ChoiceScope::FreshPerObservation,
        ChoiceScope::ProducedValue,
        ChoiceScope::InstructionExecution,
        ChoiceScope::ExecutionSession,
        ChoiceScope::MachineProfile,
        ChoiceScope::ExternallySupplied,
    ] {
        let correlation = scope
            .requires_correlation_key()
            .then_some(ChoiceKey::new(0x1234));
        let request = ChoiceTemplate::new(
            ChoiceKind::Environment,
            scope,
            correlation,
            ChoiceDomain::Any,
        )
        .resolve(4);
        let witness = Witness::build(
            format!("choice-correlation-{scope:?}"),
            RuleId::AddZero,
            4,
            SimplifyConfig::default(),
            move |emitter, _| {
                let left = emitter.choice(request);
                let right = emitter.choice(request);
                let difference = emitter.binop(BinOp::Sub, left, right, 4);
                let zero = emitter.imm(0, 4);
                emitter.binop(BinOp::Add, difference, zero, 4)
            },
        );
        let specs = witness
            .before
            .nodes
            .iter()
            .filter_map(|node| match node {
                Node::Choice { spec, .. } => Some(*spec.as_ref()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(specs.len(), 2);
        let first = choice_binding(specs[0]);
        let second = choice_binding(specs[1]);
        let choices = if scope.requires_correlation_key() {
            assert_eq!(first, second, "correlated sites must share one binding");
            BTreeMap::from([(first, BitVector::from_u64(9, 4).expect("sample validates"))])
        } else {
            assert_ne!(
                first, second,
                "per-site scopes must retain distinct identity"
            );
            BTreeMap::from([
                (first, BitVector::from_u64(9, 4).expect("sample validates")),
                (second, BitVector::from_u64(3, 4).expect("sample validates")),
            ])
        };
        witness.check_choice_inputs(choices);
    }
}

#[test]
fn potentially_invalid_dependencies_are_never_erased_by_algebraic_rules() {
    let cases = [
        RuleId::MulZero,
        RuleId::BitwiseAnnihilator,
        RuleId::SameOperand,
        RuleId::AffineCancellation,
        RuleId::DoubleUnary,
        RuleId::ComplementaryBitwise,
        RuleId::KnownConstantResult,
    ];
    for rule in cases {
        let mut emitter = RtlEmitter::new();
        let dividend = reg(&mut emitter, 1, 4);
        let divisor = reg(&mut emitter, 2, 4);
        let partial = emitter.binop(BinOp::UDiv, dividend, divisor, 4);
        let zero = emitter.imm(0, 4);
        let root = match rule {
            RuleId::MulZero => emitter.binop(BinOp::Mul, partial, zero, 4),
            RuleId::BitwiseAnnihilator => emitter.binop(BinOp::And, partial, zero, 4),
            RuleId::SameOperand => emitter.binop(BinOp::Xor, partial, partial, 4),
            RuleId::AffineCancellation => {
                let sum = emitter.binop(BinOp::Add, dividend, partial, 4);
                emitter.binop(BinOp::Sub, sum, partial, 4)
            }
            RuleId::DoubleUnary => {
                let inverted = emitter.unop(UnOp::Not, partial, 4);
                emitter.unop(UnOp::Not, inverted, 4)
            }
            RuleId::ComplementaryBitwise => {
                let inverted = emitter.unop(UnOp::Not, partial, 4);
                emitter.binop(BinOp::And, partial, inverted, 4)
            }
            RuleId::KnownConstantResult => emitter.compare(CmpOp::ULt, partial, zero),
            unsupported => panic!("no partial dependency generator for {unsupported:?}"),
        };
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(root);
        let before = fragment.clone();
        let report = architectura::simplify::simplify_fragment(&mut fragment)
            .expect("partial dependency fragment simplifies conservatively");
        assert_eq!(
            report.stats.rules.get(rule),
            0,
            "{rule:?} erased a potentially-invalid dependency"
        );

        let registers = vec![
            (
                RegisterDesc::physical(1, 0xfe, 4),
                BitVector::from_u64(7, 4).unwrap(),
            ),
            (
                RegisterDesc::physical(2, 0xfe, 4),
                BitVector::from_u64(0, 4).unwrap(),
            ),
        ];
        let inputs = Inputs {
            registers,
            choices: BTreeMap::new(),
        };
        let before_result = Oracle::new(&before, &inputs).evaluate(root);
        let after_root = fragment.external_roots[0];
        let after_result = Oracle::new(&fragment, &inputs).evaluate(after_root);
        assert!(matches!(before_result, Err(EvaluationError::Partial(_))));
        assert_eq!(before_result, after_result, "{rule:?} changed invalidity");
    }

    for rule in [
        RuleId::ExtractInsertedLane,
        RuleId::ExtractDisjointLane,
        RuleId::OverwriteInsertedLane,
    ] {
        let mut emitter = RtlEmitter::new();
        let base = reg(&mut emitter, 10, 16);
        let dividend = reg(&mut emitter, 11, 8);
        let divisor = reg(&mut emitter, 12, 8);
        let partial = emitter.binop(BinOp::UDiv, dividend, divisor, 8);
        let replacement = reg(&mut emitter, 13, 8);
        let root = match rule {
            RuleId::ExtractInsertedLane => {
                let partial_base_divisor = emitter.trunc(divisor, 1);
                let partial_base_divisor = emitter.zext(partial_base_divisor, 16);
                let partial_base = emitter.binop(BinOp::UDiv, base, partial_base_divisor, 16);
                let inserted = emitter.insert_element(partial_base, replacement, 0, 16);
                emitter.extract_element(inserted, 0, 8)
            }
            RuleId::ExtractDisjointLane => {
                let inserted = emitter.insert_element(base, partial, 1, 16);
                emitter.extract_element(inserted, 0, 8)
            }
            RuleId::OverwriteInsertedLane => {
                let inserted = emitter.insert_element(base, partial, 1, 16);
                emitter.insert_element(inserted, replacement, 1, 16)
            }
            _ => unreachable!(),
        };
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(root);
        let before = fragment.clone();
        let report = architectura::simplify::simplify_fragment(&mut fragment)
            .expect("partial lane dependency fragment simplifies conservatively");
        assert_eq!(
            report.stats.rules.get(rule),
            0,
            "{rule:?} erased a potentially-invalid lane dependency"
        );

        let inputs = Inputs {
            registers: vec![
                (
                    RegisterDesc::physical(10, 0xfe, 16),
                    BitVector::from_u64(0x1234, 16).unwrap(),
                ),
                (
                    RegisterDesc::physical(11, 0xfe, 8),
                    BitVector::from_u64(7, 8).unwrap(),
                ),
                (
                    RegisterDesc::physical(12, 0xfe, 8),
                    BitVector::from_u64(0, 8).unwrap(),
                ),
                (
                    RegisterDesc::physical(13, 0xfe, 8),
                    BitVector::from_u64(0xa5, 8).unwrap(),
                ),
            ],
            choices: BTreeMap::new(),
        };
        let before_result = Oracle::new(&before, &inputs).evaluate(root);
        let after_result = Oracle::new(&fragment, &inputs).evaluate(fragment.external_roots[0]);
        assert!(matches!(before_result, Err(EvaluationError::Partial(_))));
        assert_eq!(before_result, after_result, "{rule:?} changed invalidity");
    }

    // At i1 the unsigned bit pattern `1` is signed -1. Therefore both
    // signed-min / -1 and signed-min % -1 are partial, not divide/remainder by
    // signed +1 identities.
    for (op, rule) in [
        (BinOp::SDiv, RuleId::DivideOne),
        (BinOp::SRem, RuleId::RemainderOne),
    ] {
        let mut emitter = RtlEmitter::new();
        let dividend = reg(&mut emitter, 1, 1);
        let apparent_one = emitter.imm(1, 1);
        let root = emitter.binop(op, dividend, apparent_one, 1);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        fragment.external_roots.push(root);
        let before = fragment.clone();
        let report = architectura::simplify::simplify_fragment(&mut fragment)
            .expect("signed i1 partial fragment simplifies conservatively");
        assert_eq!(report.stats.rules.get(rule), 0);

        let inputs = Inputs {
            registers: vec![(
                RegisterDesc::physical(1, 0xfe, 1),
                BitVector::from_u64(1, 1).unwrap(),
            )],
            choices: BTreeMap::new(),
        };
        let before_result = Oracle::new(&before, &inputs).evaluate(root);
        let after_result = Oracle::new(&fragment, &inputs).evaluate(fragment.external_roots[0]);
        assert!(matches!(before_result, Err(EvaluationError::Partial(_))));
        assert_eq!(before_result, after_result, "{op:?} changed i1 invalidity");
    }
}
