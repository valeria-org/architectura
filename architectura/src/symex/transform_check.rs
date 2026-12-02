//! Translation validation of fragment rewrites by bitwright (feature `transform-check`).
//!
//! A pass that rewrites a [`Fragment`] reports which old value each surviving value replaces
//! ([`FragmentTransformMappings`]). [`check_fragment_transform`] checks each such pair: the new
//! value must be invalid exactly where the old one is, and equal to it wherever the old one is
//! defined. It is meant as an oracle for fuzzing and tests, not for production pipelines: it
//! translates both fragments and runs a prover per value.
//!
//! Both fragments are translated into one bitwright context, as a total value and a guard that
//! is 1 exactly where Architectura's partial semantics make the value invalid (the operators
//! as in `shadow.rs`; `select` is lazy, as the IR's is: only the chosen arm's definedness
//! counts). The inputs both sides share are symbols: a register read by its register and the
//! number of effects before it in its fragment, any other value a pure translation does not
//! cover (loads, choices, intrinsic and FP results) by its node and output. A conditional load
//! whose false guard suppresses the access reads as its declared false value when the guard
//! is 0, which is what lets a pass fold it.
//!
//! Each obligation is decided by the cheapest means that settles it: the two sides are the same
//! bitwright expression (construction canonicalizes), bitwright's facts prove or refute their
//! equality, its rewrite engine reduces their difference to zero, every assignment of their
//! inputs is tried when those total at most a few bits, and otherwise random assignments are
//! tried, which can only refute. What is left is reported as unknown: a pass is refuted only
//! with a proof or a counterexample.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::ir::{
    register_view, BlockId, BlockValue, CfgTarget, ConvertKind, EventSite, Fragment,
    FragmentTransformMappings, Function, FunctionTransformMappings, FunctionValueSite, Node,
    NodeId, ParentReg, RegisterView, Terminator, ValueId, WriteKind,
};
use architectura_core::{
    ArchManifest, ExactBitVec, FalseGuardEffect, FalseLoadValue, GuardPolicy, MemoryAccessRequest,
    RegisterDesc, RegisterId, RegisterRole, RegisterWritePolicy, SubRegMap,
};
use bitwright::engine::{Allowance, Budget, Engine, Run};
use bitwright::{BitVec, Context, Expr, Query, SymbolKey, Truth, Width};

use crate::symex::shadow::{binary, compare, unary};

/// Limits of one check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransformCheckConfig {
    /// Try every assignment of an obligation's inputs when their widths total at most this.
    pub max_exhaustive_bits: u32,
    /// Random assignments tried when exhaustion is out of reach.
    pub samples: u32,
    /// The rewrite engine's allowance per obligation, in each kind of its work.
    pub max_engine_work: u64,
    /// Seeds the random assignments, so a check is reproducible.
    pub seed: u64,
}

impl Default for TransformCheckConfig {
    fn default() -> Self {
        Self {
            max_exhaustive_bits: 16,
            samples: 64,
            max_engine_work: 200_000,
            seed: 0x7a11_d8e5_c4ec_0001,
        }
    }
}

/// A value both sides of a check share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransformInput {
    /// A register read, after `effects_before` effect nodes of its fragment.
    Register {
        reg: RegisterDesc,
        effects_before: usize,
    },
    /// Output `output` of a node whose value is not translated (a load, a choice, an
    /// intrinsic or FP result).
    Output { node: NodeId, output: usize },
    /// [`check_function_transform`]: a parent register's value on entry to a block.
    Entry { block: BlockId, parent: ParentReg },
    /// [`check_function_transform`]: an untranslated output in one fragment of a block.
    BlockOutput {
        block: BlockId,
        fragment: usize,
        node: NodeId,
        output: usize,
    },
    /// [`check_function_transform`]: a parent register an intrinsic clobbers.
    Clobber {
        block: BlockId,
        fragment: usize,
        node: NodeId,
        parent: ParentReg,
    },
}

/// What a rewritten value must keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransformObligation {
    /// Invalid exactly where the old value is.
    Definedness,
    /// Equal to the old value wherever that is defined.
    Value,
}

/// A rewrite shown wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformRefutation {
    pub old: ValueId,
    pub new: ValueId,
    pub obligation: TransformObligation,
    /// Inputs under which the obligation fails, when one was found (bitwright's facts can
    /// refute without one).
    pub counterexample: Option<Vec<(TransformInput, ExactBitVec)>>,
}

/// The outcome of [`check_fragment_transform`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransformCheckReport {
    /// Mapped pairs checked (a value the pass removed is not a pair).
    pub checked: usize,
    pub proven: usize,
    /// Pairs neither proven nor refuted (old, new).
    pub unknown: Vec<(ValueId, ValueId)>,
    pub refuted: Vec<TransformRefutation>,
}

/// Checks every value `mappings` pairs between `before` and `after` (see the module docs).
pub fn check_fragment_transform(
    before: &Fragment,
    after: &Fragment,
    mappings: &FragmentTransformMappings,
    config: &TransformCheckConfig,
) -> TransformCheckReport {
    let mut cx = Context::new();
    let mut inputs = Inputs::default();
    let mut old_side = Side::new(before);
    let mut new_side = Side::new(after);
    let mut prover = Prover {
        engine: Engine::standard(),
        config: *config,
        rng: config.seed,
    };
    let mut report = TransformCheckReport::default();
    for mapping in &mappings.values {
        let Some(new) = mapping.new else { continue };
        let old = mapping.old;
        report.checked += 1;
        let pair = (
            old_side.meaning(&mut cx, &mut inputs, old),
            new_side.meaning(&mut cx, &mut inputs, new),
        );
        let (Some(was), Some(is)) = pair else {
            report.unknown.push((old, new));
            continue;
        };
        match prover.obligations(&mut cx, was, is) {
            Ok(Decision::Proven) => report.proven += 1,
            Ok(Decision::Refuted(obligation, found)) => report.refuted.push(TransformRefutation {
                old,
                new,
                obligation,
                counterexample: found.map(|found| inputs.describe(&found)),
            }),
            Ok(Decision::Unknown) | Err(_) => report.unknown.push((old, new)),
        }
    }
    report
}

/// A value and its invalidity guard (1 exactly where it is invalid; `None` when never).
#[derive(Clone, Copy, Debug)]
struct Meaning {
    value: Expr,
    invalid: Option<Expr>,
}

fn either(cx: &mut Context, a: Option<Expr>, b: Option<Expr>) -> Result<Option<Expr>, Stop> {
    Ok(match (a, b) {
        (None, g) | (g, None) => g,
        (Some(x), Some(y)) => Some(cx.or(x, y)?),
    })
}

/// Why a translation or proof stopped: bitwright failed (a full context), or an operation has
/// no translation.
#[derive(Debug)]
struct Stop;

impl From<bitwright::Error> for Stop {
    fn from(_: bitwright::Error) -> Self {
        Stop
    }
}

impl From<bitwright::ValueError> for Stop {
    fn from(_: bitwright::ValueError) -> Self {
        Stop
    }
}

impl From<crate::symex::ExprError> for Stop {
    fn from(_: crate::symex::ExprError) -> Self {
        Stop
    }
}

/// The shared inputs, numbered as bitwright symbol keys.
#[derive(Default)]
struct Inputs {
    keys: HashMap<TransformInput, u64>,
    list: Vec<TransformInput>,
}

impl Inputs {
    fn symbol(&mut self, cx: &mut Context, input: TransformInput, w: Width) -> Result<Expr, Stop> {
        let next = self.list.len() as u64;
        let key = *self.keys.entry(input).or_insert_with(|| {
            self.list.push(input);
            next
        });
        Ok(cx.symbol(SymbolKey::U64(key), w)?)
    }

    fn describe(&self, found: &[(SymbolKey, BitVec)]) -> Vec<(TransformInput, ExactBitVec)> {
        found
            .iter()
            .filter_map(|(key, v)| {
                let SymbolKey::U64(i) = key else { return None };
                let exact = ExactBitVec::new(v.width().bits(), v.limbs()).ok()?;
                Some((*self.list.get(*i as usize)?, exact))
            })
            .collect()
    }
}

/// One fragment's translation.
struct Side<'f> {
    fragment: &'f Fragment,
    /// The fragment's place in a function, when checking one: inputs are keyed by it.
    scope: Option<(BlockId, usize)>,
    /// Register reads the block's register flow resolved (see `run_block`).
    reads: HashMap<ValueId, Meaning>,
    /// The node defining each value, and which of its outputs it is.
    defs: HashMap<ValueId, (usize, usize)>,
    /// Effect nodes before each node.
    effects: Vec<usize>,
    memo: HashMap<ValueId, Option<Meaning>>,
}

impl<'f> Side<'f> {
    fn new(fragment: &'f Fragment) -> Self {
        let mut defs = HashMap::new();
        let mut effects = Vec::with_capacity(fragment.nodes.len());
        let mut seen = 0;
        for (index, node) in fragment.nodes.iter().enumerate() {
            effects.push(seen);
            for (output, value) in node.outputs().into_iter().enumerate() {
                defs.insert(value, (index, output));
            }
            if !node.is_removable_pure() {
                seen += 1;
            }
        }
        Self {
            fragment,
            scope: None,
            reads: HashMap::new(),
            defs,
            effects,
            memo: HashMap::new(),
        }
    }

    /// Inputs translated before the node itself; `None` for a node read as a shared input.
    fn operands(node: &Node) -> Option<smallvec::SmallVec<[ValueId; 4]>> {
        match node {
            Node::Const { .. } | Node::WideConst { .. } => Some(Default::default()),
            Node::BinOp { .. }
            | Node::UnOp { .. }
            | Node::Compare { .. }
            | Node::Convert { .. }
            | Node::Select { .. }
            | Node::ExtractElement { .. }
            | Node::InsertElement { .. } => Some(node.inputs()),
            Node::LoadCond { cond, request, .. } if false_load(request).is_some() => {
                Some(smallvec::smallvec![*cond])
            }
            _ => None,
        }
    }

    fn meaning(&mut self, cx: &mut Context, inputs: &mut Inputs, root: ValueId) -> Option<Meaning> {
        let mut stack = vec![(root, false)];
        while let Some((value, expanded)) = stack.pop() {
            if self.memo.contains_key(&value) {
                continue;
            }
            let Some(&(index, _)) = self.defs.get(&value) else {
                self.memo.insert(value, None);
                continue;
            };
            let node = &self.fragment.nodes[index];
            if !expanded && let Some(operands) = Self::operands(node) {
                stack.push((value, true));
                stack.extend(operands.into_iter().map(|operand| (operand, false)));
                continue;
            }
            let meaning = self.translate(cx, inputs, value).ok();
            self.memo.insert(value, meaning);
        }
        self.memo.get(&root).copied().flatten()
    }

    /// `value`, whose operands are translated.
    fn translate(
        &self,
        cx: &mut Context,
        inputs: &mut Inputs,
        value: ValueId,
    ) -> Result<Meaning, Stop> {
        if let Some(&read) = self.reads.get(&value) {
            return Ok(read);
        }
        let (index, output) = self.defs[&value];
        let node = &self.fragment.nodes[index];
        let bits = *self.fragment.value_bits.get(value.0 as usize).ok_or(Stop)?;
        let w = Width::new(bits).map_err(|_| Stop)?;
        let get = |v: &ValueId| self.memo.get(v).copied().flatten().ok_or(Stop);
        let valid = |value| Meaning {
            value,
            invalid: None,
        };
        Ok(match node {
            Node::Const { value, .. } => valid(cx.constant(&BitVec::from_limbs(w, &[*value])?)?),
            Node::WideConst { limbs, .. } => valid(cx.constant(&BitVec::from_limbs(w, limbs)?)?),
            Node::BinOp { op, a, b, .. } => {
                let (a, b) = (get(a)?, get(b)?);
                let inner = either(cx, a.invalid, b.invalid)?;
                let (value, trap) = binary(cx, *op, a.value, b.value)?.ok_or(Stop)?;
                Meaning {
                    value,
                    invalid: either(cx, inner, trap)?,
                }
            }
            Node::UnOp { op, a, .. } => {
                let a = get(a)?;
                let (value, trap) = unary(cx, *op, a.value, w)?.ok_or(Stop)?;
                Meaning {
                    value,
                    invalid: either(cx, a.invalid, trap)?,
                }
            }
            Node::Compare { op, a, b, .. } => {
                let (a, b) = (get(a)?, get(b)?);
                Meaning {
                    value: cx.cmp(compare(*op).ok_or(Stop)?, a.value, b.value)?,
                    invalid: either(cx, a.invalid, b.invalid)?,
                }
            }
            Node::Convert { kind, a, .. } => {
                let a = get(a)?;
                let value = if cx.width(a.value)? == w {
                    a.value
                } else {
                    match kind {
                        ConvertKind::Zext => cx.zext(a.value, w)?,
                        ConvertKind::Sext => cx.sext(a.value, w)?,
                        ConvertKind::Trunc => cx.trunc(a.value, w)?,
                    }
                };
                Meaning {
                    value,
                    invalid: a.invalid,
                }
            }
            Node::Select {
                cond,
                if_true,
                if_false,
                ..
            } => {
                let (c, t, f) = (get(cond)?, get(if_true)?, get(if_false)?);
                // Lazy: the arm not chosen is not observed.
                let arm = match (t.invalid, f.invalid) {
                    (None, None) => None,
                    (gt, gf) => {
                        let no = cx.zero(Width::W1)?;
                        Some(cx.select(c.value, gt.unwrap_or(no), gf.unwrap_or(no))?)
                    }
                };
                Meaning {
                    value: cx.select(c.value, t.value, f.value)?,
                    invalid: either(cx, c.invalid, arm)?,
                }
            }
            Node::ExtractElement {
                vector,
                lane,
                element_bits,
                ..
            } => {
                let v = get(vector)?;
                let lo =
                    u16::try_from(*lane as usize * usize::from(*element_bits)).map_err(|_| Stop)?;
                Meaning {
                    value: cx.extract(v.value, lo, w)?,
                    invalid: v.invalid,
                }
            }
            Node::InsertElement {
                vector,
                element,
                lane,
                total_bits,
                ..
            } => {
                let (v, e) = (get(vector)?, get(element)?);
                let element_bits = cx.width(e.value)?.bits();
                let lo =
                    u16::try_from(*lane as usize * usize::from(element_bits)).map_err(|_| Stop)?;
                let hi = lo + element_bits;
                let mut packed = e.value;
                if lo > 0 {
                    let below = cx.extract(v.value, 0, Width::new(lo).map_err(|_| Stop)?)?;
                    packed = cx.concat(packed, below)?;
                }
                if hi < *total_bits {
                    let above =
                        cx.extract(v.value, hi, Width::new(*total_bits - hi).map_err(|_| Stop)?)?;
                    packed = cx.concat(above, packed)?;
                }
                Meaning {
                    value: packed,
                    invalid: either(cx, v.invalid, e.invalid)?,
                }
            }
            Node::LoadCond { cond, request, .. } if false_load(request).is_some() => {
                // A suppressed access reads as its declared false value.
                let c = get(cond)?;
                let otherwise = false_load(request).ok_or(Stop)?;
                let otherwise = cx.constant(&BitVec::from_limbs(w, &otherwise)?)?;
                let loaded = self.input(cx, inputs, index, output, w)?;
                Meaning {
                    value: cx.select(c.value, loaded, otherwise)?,
                    invalid: c.invalid,
                }
            }
            _ => valid(self.input(cx, inputs, index, output, w)?),
        })
    }

    fn input(
        &self,
        cx: &mut Context,
        inputs: &mut Inputs,
        index: usize,
        output: usize,
        w: Width,
    ) -> Result<Expr, Stop> {
        let node = self.fragment.node_id(index).ok_or(Stop)?;
        let input = match (&self.fragment.nodes[index], self.scope) {
            // In a function every register read is resolved by the block's register flow.
            (Node::ReadReg { .. }, Some(_)) => return Err(Stop),
            (Node::ReadReg { reg, .. }, None) => TransformInput::Register {
                reg: *reg,
                effects_before: self.effects[index],
            },
            (_, None) => TransformInput::Output { node, output },
            (_, Some((block, fragment))) => TransformInput::BlockOutput {
                block,
                fragment,
                node,
                output,
            },
        };
        inputs.symbol(cx, input, w)
    }
}

/// The value a conditional load whose false guard suppresses the access reads when the guard
/// is 0, when it declares one.
fn false_load(request: &MemoryAccessRequest) -> Option<Vec<u64>> {
    let GuardPolicy::Conditional {
        false_effect: FalseGuardEffect::SuppressAccessAndFaults,
        false_load,
        ..
    } = &request.guard
    else {
        return None;
    };
    let bits = request.data_width_bits;
    let n = usize::from(bits).div_ceil(64);
    Some(match false_load {
        FalseLoadValue::Zero => vec![0; n],
        FalseLoadValue::AllOnes => {
            let mut limbs = vec![u64::MAX; n];
            if !bits.is_multiple_of(64) {
                *limbs.last_mut()? &= (1u64 << (bits % 64)) - 1;
            }
            limbs
        }
        FalseLoadValue::Constant(pattern) => pattern.limbs().to_vec(),
        _ => return None,
    })
}

enum Decision {
    Proven,
    Refuted(TransformObligation, Option<Vec<(SymbolKey, BitVec)>>),
    Unknown,
}

enum Equality {
    Equal,
    Different(Option<Vec<(SymbolKey, BitVec)>>),
    Unknown,
}

struct Prover {
    engine: Engine,
    config: TransformCheckConfig,
    rng: u64,
}

impl Prover {
    /// Both obligations of one pair.
    fn obligations(
        &mut self,
        cx: &mut Context,
        was: Meaning,
        is: Meaning,
    ) -> Result<Decision, Stop> {
        if cx.width(was.value)? != cx.width(is.value)? {
            return Ok(Decision::Refuted(TransformObligation::Value, None));
        }
        let no = cx.zero(Width::W1)?;
        let (g, h) = (was.invalid.unwrap_or(no), is.invalid.unwrap_or(no));
        let definedness = self.equal(cx, g, h)?;
        if let Equality::Different(found) = definedness {
            return Ok(Decision::Refuted(TransformObligation::Definedness, found));
        }
        // Where the old value is invalid, any new value will do.
        let (a, b) = match was.invalid {
            None => (was.value, is.value),
            Some(g) => {
                let zero = cx.zero(cx.width(was.value)?)?;
                (
                    cx.select(g, zero, was.value)?,
                    cx.select(g, zero, is.value)?,
                )
            }
        };
        Ok(match (definedness, self.equal(cx, a, b)?) {
            (_, Equality::Different(found)) => Decision::Refuted(TransformObligation::Value, found),
            (Equality::Equal, Equality::Equal) => Decision::Proven,
            _ => Decision::Unknown,
        })
    }

    fn next(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// `e` simplified by the rewrite engine within the configured allowance (itself when the
    /// engine fails).
    fn simplify(&mut self, cx: &mut Context, e: Expr) -> Result<Expr, Stop> {
        let mut budget = Budget::UNLIMITED;
        let work = self.config.max_engine_work;
        budget.node_visits = work;
        budget.candidates = work;
        budget.match_steps = work;
        budget.rewrites = work;
        budget.new_nodes = work;
        budget.fact_work = work;
        budget.pass_work = work;
        budget.mba_calls = 0;
        budget.eqsat_nodes = 0;
        budget.eqsat_work = 0;
        let mut allowance = Allowance::new(budget);
        Ok(self
            .engine
            .run(cx, &[e], Run::default().with_allowance(&mut allowance))
            .map_or(e, |outcome| outcome.roots[0].expr))
    }

    /// Whether `a` and `b` (of one width) are equal everywhere.
    fn equal(&mut self, cx: &mut Context, a: Expr, b: Expr) -> Result<Equality, Stop> {
        if a == b {
            return Ok(Equality::Equal);
        }
        match cx.prove(Query::Eq(a, b))? {
            Truth::True => return Ok(Equality::Equal),
            Truth::False => return Ok(Equality::Different(None)),
            Truth::Unknown => {}
        }
        // Each side simplified on its own, then their difference: a run given several roots,
        // or a difference whole, can leave a side the engine rewrites when it is alone (in
        // bitwright 0.8, `-x + c` next to `c - x`).
        let simplified_a = self.simplify(cx, a)?;
        let simplified_b = self.simplify(cx, b)?;
        if simplified_a == simplified_b {
            return Ok(Equality::Equal);
        }
        let difference = cx.xor(simplified_a, simplified_b)?;
        let difference = self.simplify(cx, difference)?;
        if cx.as_const(difference)?.is_some_and(|v| v.is_zero()) {
            return Ok(Equality::Equal);
        }
        let symbols = cx.symbols_in(&[a, b])?;
        let widths: Vec<(SymbolKey, Width)> = symbols
            .iter()
            .filter_map(|&s| Some((cx.symbol_key(s)?.clone(), cx.symbol_width(s)?)))
            .collect();
        let total: u32 = widths.iter().map(|(_, w)| u32::from(w.bits())).sum();
        let differs = |cx: &mut Context, values: &[(SymbolKey, BitVec)]| -> Result<bool, Stop> {
            let out = cx.eval(&[a, b], values)?;
            Ok(out[0] != out[1])
        };
        if total <= self.config.max_exhaustive_bits {
            for k in 0..(1u64 << total) {
                let mut at = 0;
                let values: Vec<(SymbolKey, BitVec)> = widths
                    .iter()
                    .map(|(key, w)| {
                        let v = (k >> at) & ((1u64 << w.bits()) - 1);
                        at += u32::from(w.bits());
                        Ok((key.clone(), BitVec::from_limbs(*w, &[v])?))
                    })
                    .collect::<Result<_, bitwright::Error>>()?;
                if differs(cx, &values)? {
                    return Ok(Equality::Different(Some(values)));
                }
            }
            return Ok(Equality::Equal);
        }
        for sample in 0..self.config.samples {
            let values: Vec<(SymbolKey, BitVec)> = widths
                .iter()
                .map(|(key, w)| {
                    let v = match sample {
                        0 => BitVec::zero(*w),
                        1 => BitVec::ones(*w),
                        _ => {
                            let limbs: Vec<u64> = (0..8).map(|_| self.next()).collect();
                            BitVec::wrapping_from_limbs(*w, &limbs)
                        }
                    };
                    (key.clone(), v)
                })
                .collect();
            if differs(cx, &values)? {
                return Ok(Equality::Different(Some(values)));
            }
        }
        Ok(Equality::Unknown)
    }
}

/// What a function check found wrong or could not decide.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FunctionObligation {
    /// A value the mappings pair, as [`check_fragment_transform`] checks one.
    Value {
        old: FunctionValueSite,
        new: FunctionValueSite,
        obligation: TransformObligation,
    },
    /// A parent register when the block ends: what its successors and its exit see.
    ExitState {
        block: BlockId,
        parent: ParentReg,
        obligation: TransformObligation,
    },
    /// Where the block's terminator sends control.
    Terminator { block: BlockId },
    /// A block the pass removed although the check's analysis reaches it.
    RemovedBlock { block: BlockId },
    /// An effect the pass removed although its guard is not known to be 0 there.
    RemovedEffect { site: EventSite },
    /// Local-monitor identities and their order among observable effects.
    ReservationState { block: BlockId },
    /// A block the check could not translate (an operation it does not model).
    Untranslated { block: BlockId },
}

/// A function rewrite shown wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionRefutation {
    pub obligation: FunctionObligation,
    /// Inputs under which it fails, when one was found. An [`TransformInput::Entry`] of a block
    /// other than the entry is constrained by the paths that reach it beyond the constants the
    /// check's analysis establishes, so such inputs show a fact the pass relied on that the
    /// analysis does not.
    pub counterexample: Option<Vec<(TransformInput, ExactBitVec)>>,
}

/// The outcome of [`check_function_transform`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionCheckReport {
    /// Obligations checked: value pairs, exit states, terminators, removed blocks and effects.
    pub checked: usize,
    pub proven: usize,
    pub unknown: Vec<FunctionObligation>,
    pub refuted: Vec<FunctionRefutation>,
}

/// Checks a function-level rewrite: expression forwarding, register constant propagation,
/// constant control-flow folding, and the fragment rewrites they include.
///
/// Every block is checked as a simulation: run from the same entry state, `after` must compute
/// the values the mappings pair with `before`'s, end with the same parent registers, and leave
/// for the same successor. Register flow is modeled per block, from each parent register's
/// value on entry: a read is its view of the parent, a write merges or replaces it as its view
/// and policy say, and an intrinsic's clobber is a fresh input. What the entry state is known to
/// hold comes from the check's own conditional constant analysis of `before`, which folds each
/// block's register flow with bitwright and follows only the edges a constant condition leaves
/// possible. Blocks the analysis never reaches are not checked, and may be removed.
pub fn check_function_transform(
    before: &Function,
    after: &Function,
    mappings: &FunctionTransformMappings,
    arch: &ArchManifest,
    config: &TransformCheckConfig,
) -> FunctionCheckReport {
    let mut cx = Context::new();
    let mut inputs = Inputs::default();
    let mut prover = Prover {
        engine: Engine::standard(),
        config: *config,
        rng: config.seed,
    };
    let mut report = FunctionCheckReport::default();
    let Ok(reached) = reach(&mut cx, &mut inputs, arch, before) else {
        report.checked += 1;
        report.unknown.push(FunctionObligation::Untranslated {
            block: before.entry(),
        });
        return report;
    };
    for &id in before.blocks().keys() {
        let Some(claims) = reached.get(&id) else {
            continue;
        };
        if after.block(id).is_none() {
            report.checked += 1;
            report.refuted.push(FunctionRefutation {
                obligation: FunctionObligation::RemovedBlock { block: id },
                counterexample: None,
            });
            continue;
        }
        // Monitor mutations have no result value to pair. Check their ordered
        // effect skeleton independently, including when event mappings omit
        // an effect. A changed surrounding effect may be a valid guarded fold,
        // but it requires a stronger proof than this structural check provides.
        let skeleton = |function: &Function| {
            function
                .block(id)
                .unwrap()
                .fragments
                .iter()
                .flat_map(|fragment| {
                    fragment
                        .nodes
                        .iter()
                        .filter(|node| !node.is_removable_pure())
                        .map(|node| {
                            let monitor = match node {
                                Node::ClearReservation { reservation } => Some(*reservation),
                                _ => None,
                            };
                            (std::mem::discriminant(node), monitor)
                        })
                })
                .collect::<Vec<_>>()
        };
        let old = skeleton(before);
        let new = skeleton(after);
        if old.iter().chain(&new).any(|(_, monitor)| monitor.is_some()) {
            report.checked += 1;
            if old == new {
                report.proven += 1;
            } else {
                report
                    .unknown
                    .push(FunctionObligation::ReservationState { block: id });
            }
        }
        let runs = (
            run_block(&mut cx, &mut inputs, arch, before, id, claims),
            run_block(&mut cx, &mut inputs, arch, after, id, claims),
        );
        let (Ok(mut was), Ok(mut is)) = runs else {
            report.checked += 1;
            report
                .unknown
                .push(FunctionObligation::Untranslated { block: id });
            continue;
        };
        let mut check = BlockCheck {
            cx: &mut cx,
            inputs: &mut inputs,
            prover: &mut prover,
            report: &mut report,
            claims,
            id,
        };
        check.exit_states(&was, &is);
        check.terminator(&mut was, &mut is, before, after);
        for mapping in mappings.values.iter().filter(|m| m.old.block == id) {
            let Some(new) = mapping.new else { continue };
            check.value(&mut was, &mut is, mapping.old, new);
        }
        for mapping in mappings
            .events
            .iter()
            .filter(|m| m.old.block == id && m.new.is_none())
        {
            check.removed_event(&mut was, before, mapping.old);
        }
    }
    report
}

/// What the entry state of a block is known to hold: parent registers with a constant value.
type Claims = BTreeMap<ParentReg, BitVec>;

/// One block run from an entry state.
struct BlockRun<'f> {
    sides: Vec<Side<'f>>,
    /// Parent registers the block wrote or clobbered, and their values when it ends.
    exit: BTreeMap<ParentReg, Meaning>,
    /// The last intrinsic that clobbered every register (or every flag) the block did not
    /// write after it.
    clobber: Option<ClobberAll>,
}

/// An intrinsic that clobbers every register, or every flag.
#[derive(Clone, Copy)]
struct ClobberAll {
    fragment: usize,
    node: NodeId,
    flags_only: bool,
}

impl ClobberAll {
    fn covers(self, parent: ParentReg) -> bool {
        !self.flags_only || parent.id.role == RegisterRole::Flag
    }
}

/// A parent register the block has not written (since a clobber): its entry value, or what
/// the clobber left in it.
fn unwritten(
    cx: &mut Context,
    inputs: &mut Inputs,
    block: BlockId,
    parent: ParentReg,
    claims: &Claims,
    clobber: Option<ClobberAll>,
) -> Result<Meaning, Stop> {
    match clobber.filter(|c| c.covers(parent)) {
        Some(c) => {
            let input = TransformInput::Clobber {
                block,
                fragment: c.fragment,
                node: c.node,
                parent,
            };
            Ok(Meaning {
                value: inputs.symbol(cx, input, width(parent.bits)?)?,
                invalid: None,
            })
        }
        None => entry_value(cx, inputs, block, parent, claims),
    }
}

fn width(bits: u16) -> Result<Width, Stop> {
    Width::new(bits).map_err(|_| Stop)
}

fn entry_value(
    cx: &mut Context,
    inputs: &mut Inputs,
    block: BlockId,
    parent: ParentReg,
    claims: &Claims,
) -> Result<Meaning, Stop> {
    let value = match claims.get(&parent) {
        Some(v) => cx.constant(v)?,
        None => inputs.symbol(
            cx,
            TransformInput::Entry { block, parent },
            width(parent.bits)?,
        )?,
    };
    Ok(Meaning {
        value,
        invalid: None,
    })
}

/// `e` extended with zeros or truncated to `bits`.
fn fit(cx: &mut Context, e: Expr, bits: u16) -> Result<Expr, Stop> {
    let from = cx.width(e)?.bits();
    Ok(match from.cmp(&bits) {
        std::cmp::Ordering::Equal => e,
        std::cmp::Ordering::Less => cx.zext(e, width(bits)?)?,
        std::cmp::Ordering::Greater => cx.trunc(e, width(bits)?)?,
    })
}

/// The view a write through `reg` updates: the view's own write kind, unless the node's policy
/// asks to merge into or zero the rest of a wider parent (as `archsem-ir` resolves it).
fn write_view(reg: RegisterDesc, arch: &ArchManifest, policy: RegisterWritePolicy) -> RegisterView {
    let mut view = register_view(reg, &arch.register_file);
    if view.bits < view.parent.bits {
        match policy {
            RegisterWritePolicy::Merge => view.write = WriteKind::Merge,
            RegisterWritePolicy::ZeroUpper => view.write = WriteKind::ZeroExtend,
            _ => {}
        }
    }
    view
}

/// The parent register a clobber of `id` invalidates (as `archsem-ir` resolves it).
fn clobbered_parent(id: RegisterId, arch: &ArchManifest) -> ParentReg {
    let bank = arch.register_file.banks.iter().find(|bank| {
        id.cid >= bank.base_cid
            && id.cid < bank.base_cid + u32::from(bank.count)
            && id.role == bank.role
    });
    match bank {
        Some(bank) => ParentReg {
            id: if matches!(bank.sub_register_map, SubRegMap::None) {
                id
            } else {
                RegisterId { offset: 0, ..id }
            },
            bits: bank.widths.iter().copied().max().unwrap_or(64),
        },
        None => ParentReg { id, bits: 64 },
    }
}

/// Runs block `id` of `function` from an entry state holding `claims`.
fn run_block<'f>(
    cx: &mut Context,
    inputs: &mut Inputs,
    arch: &ArchManifest,
    function: &'f Function,
    id: BlockId,
    claims: &Claims,
) -> Result<BlockRun<'f>, Stop> {
    let block = function.block(id).ok_or(Stop)?;
    let mut state: BTreeMap<ParentReg, Meaning> = BTreeMap::new();
    let mut exit: BTreeMap<ParentReg, Meaning> = BTreeMap::new();
    let mut clobber: Option<ClobberAll> = None;
    let mut sides = Vec::with_capacity(block.fragments.len());
    for (f, fragment) in block.fragments.iter().enumerate() {
        let mut side = Side::new(fragment);
        side.scope = Some((id, f));
        for (index, node) in fragment.nodes.iter().enumerate() {
            match node {
                Node::ReadReg { dst, reg } => {
                    let view = register_view(*reg, &arch.register_file);
                    let parent = match state.get(&view.parent) {
                        Some(&m) => m,
                        None => unwritten(cx, inputs, id, view.parent, claims, clobber)?,
                    };
                    state.insert(view.parent, parent);
                    let value = if view.offset == 0 && view.bits == view.parent.bits {
                        parent.value
                    } else {
                        cx.extract(parent.value, view.offset, width(view.bits)?)?
                    };
                    side.reads.insert(
                        *dst,
                        Meaning {
                            value,
                            invalid: parent.invalid,
                        },
                    );
                }
                Node::WriteReg { reg, value, policy }
                | Node::WriteRegCond {
                    reg, value, policy, ..
                } => {
                    let written = side.meaning(cx, inputs, *value).ok_or(Stop)?;
                    let view = write_view(*reg, arch, *policy);
                    let bits = view.parent.bits;
                    let next = match view.write {
                        WriteKind::Replace | WriteKind::Exact => Meaning {
                            value: fit(cx, written.value, bits)?,
                            invalid: written.invalid,
                        },
                        WriteKind::ZeroExtend => {
                            let field = fit(cx, written.value, view.bits)?;
                            Meaning {
                                value: fit(cx, field, bits)?,
                                invalid: written.invalid,
                            }
                        }
                        WriteKind::Merge => {
                            let top = view.offset.checked_add(view.bits).ok_or(Stop)?;
                            if top > bits {
                                return Err(Stop);
                            }
                            let prior = match state.get(&view.parent) {
                                Some(&m) => m,
                                None => unwritten(cx, inputs, id, view.parent, claims, clobber)?,
                            };
                            let mut merged = fit(cx, written.value, view.bits)?;
                            if view.offset > 0 {
                                let below = cx.extract(prior.value, 0, width(view.offset)?)?;
                                merged = cx.concat(merged, below)?;
                            }
                            if top < bits {
                                let above = cx.extract(prior.value, top, width(bits - top)?)?;
                                merged = cx.concat(above, merged)?;
                            }
                            Meaning {
                                value: merged,
                                invalid: either(cx, prior.invalid, written.invalid)?,
                            }
                        }
                    };
                    let next = if let Node::WriteRegCond { cond, .. } = node {
                        let guard = side.meaning(cx, inputs, *cond).ok_or(Stop)?;
                        let prior = match state.get(&view.parent) {
                            Some(&meaning) => meaning,
                            None => unwritten(cx, inputs, id, view.parent, claims, clobber)?,
                        };
                        let invalid = match (next.invalid, prior.invalid) {
                            (None, None) => None,
                            (taken, suppressed) => {
                                let zero = cx.zero(Width::W1)?;
                                Some(cx.select(
                                    guard.value,
                                    taken.unwrap_or(zero),
                                    suppressed.unwrap_or(zero),
                                )?)
                            }
                        };
                        Meaning {
                            value: cx.select(guard.value, next.value, prior.value)?,
                            invalid: either(cx, guard.invalid, invalid)?,
                        }
                    } else {
                        next
                    };
                    state.insert(view.parent, next);
                    exit.insert(view.parent, next);
                }
                _ => {
                    if let Some(descriptor) = node.intrinsic_descriptor() {
                        let all = descriptor.clobbers_all_architectural_state()
                            || descriptor.clobbers_all_registers();
                        if all || descriptor.clobbers_all_flags() {
                            let all = ClobberAll {
                                fragment: f,
                                node: fragment.node_id(index).ok_or(Stop)?,
                                flags_only: !all,
                            };
                            clobber = Some(all);
                            let covered: Vec<ParentReg> =
                                state.keys().copied().filter(|p| all.covers(*p)).collect();
                            for parent in covered {
                                let fresh = unwritten(cx, inputs, id, parent, claims, clobber)?;
                                state.insert(parent, fresh);
                                exit.insert(parent, fresh);
                            }
                        }
                    }
                    for clobber in node.intrinsic_clobbers().unwrap_or_default() {
                        let parent = clobbered_parent(clobber, arch);
                        let node = fragment.node_id(index).ok_or(Stop)?;
                        let input = TransformInput::Clobber {
                            block: id,
                            fragment: f,
                            node,
                            parent,
                        };
                        let fresh = Meaning {
                            value: inputs.symbol(cx, input, width(parent.bits)?)?,
                            invalid: None,
                        };
                        state.insert(parent, fresh);
                        exit.insert(parent, fresh);
                    }
                }
            }
        }
        sides.push(side);
    }
    Ok(BlockRun {
        sides,
        exit,
        clobber,
    })
}

impl BlockRun<'_> {
    fn value(
        &mut self,
        cx: &mut Context,
        inputs: &mut Inputs,
        at: BlockValue,
    ) -> Result<Meaning, Stop> {
        self.sides
            .get_mut(at.fragment)
            .ok_or(Stop)?
            .meaning(cx, inputs, at.value)
            .ok_or(Stop)
    }

    /// `parent` when the block ends.
    fn exit(
        &self,
        cx: &mut Context,
        inputs: &mut Inputs,
        id: BlockId,
        parent: ParentReg,
        claims: &Claims,
    ) -> Result<Meaning, Stop> {
        match self.exit.get(&parent) {
            Some(&m) => Ok(m),
            None => unwritten(cx, inputs, id, parent, claims, self.clobber),
        }
    }
}

/// A constant that is valid, or `None`.
fn known(cx: &Context, m: Meaning) -> Result<Option<BitVec>, Stop> {
    if let Some(g) = m.invalid
        && !cx.as_const(g)?.is_some_and(|v| v.is_zero())
    {
        return Ok(None);
    }
    Ok(cx.as_const(m.value)?)
}

/// The blocks of `function` its execution can reach, with what their entry state is known to
/// hold: a conditional constant propagation over parent registers. A block's run folds its
/// register flow with bitwright; a branch or switch whose selector is a known constant follows
/// only the edge it selects; states meet at a block by keeping the constants every incoming
/// state agrees on. A call's continuation, an exception handler and a repeated instruction
/// start from no known constant.
fn reach(
    cx: &mut Context,
    inputs: &mut Inputs,
    arch: &ArchManifest,
    function: &Function,
) -> Result<BTreeMap<BlockId, Claims>, Stop> {
    let mut reached: BTreeMap<BlockId, Claims> = BTreeMap::new();
    let mut work: BTreeSet<BlockId> = BTreeSet::new();
    let enter = |reached: &mut BTreeMap<BlockId, Claims>,
                 work: &mut BTreeSet<BlockId>,
                 target: BlockId,
                 incoming: &Claims| {
        if function.block(target).is_none() {
            return;
        }
        match reached.get_mut(&target) {
            None => {
                reached.insert(target, incoming.clone());
                work.insert(target);
            }
            Some(known) => {
                let before = known.len();
                known.retain(|parent, v| incoming.get(parent) == Some(v));
                if known.len() != before {
                    work.insert(target);
                }
            }
        }
    };
    let nothing = Claims::new();
    enter(&mut reached, &mut work, function.entry(), &nothing);
    while let Some(id) = work.pop_first() {
        let claims = reached[&id].clone();
        let mut run = run_block(cx, inputs, arch, function, id, &claims)?;
        let mut out = Claims::new();
        let parents: BTreeSet<ParentReg> = claims.keys().chain(run.exit.keys()).copied().collect();
        for parent in parents {
            let m = run.exit(cx, inputs, id, parent, &claims)?;
            if let Some(v) = known(cx, m)? {
                out.insert(parent, v);
            }
        }
        let block = function.block(id).ok_or(Stop)?;
        for edge in &block.exceptional_edges {
            enter(&mut reached, &mut work, edge.target, &nothing);
        }
        let to = |target: &CfgTarget| match target {
            CfgTarget::Block { block, .. } => Some(*block),
            _ => None,
        };
        let mut next: Vec<(BlockId, bool)> = Vec::new();
        match &block.terminator {
            Terminator::Jump(t) => next.extend(to(t).map(|b| (b, true))),
            Terminator::Branch {
                condition,
                taken,
                fallthrough,
            } => {
                let chosen = match condition {
                    Some(c) => {
                        let m = run.value(cx, inputs, *c)?;
                        known(cx, m)?.map(|v| !v.is_zero())
                    }
                    None => None,
                };
                if chosen != Some(false) {
                    next.extend(to(taken).map(|b| (b, true)));
                }
                if chosen != Some(true) {
                    next.extend(to(fallthrough).map(|b| (b, true)));
                }
            }
            Terminator::Switch {
                selector,
                cases,
                default,
            } => {
                let value = match selector {
                    Some(s) => {
                        let m = run.value(cx, inputs, *s)?;
                        known(cx, m)?
                    }
                    None => None,
                };
                match value {
                    Some(v) => {
                        let target = cases
                            .iter()
                            .find(|(case, _)| case.limbs() == v.limbs())
                            .map_or(default, |(_, t)| t);
                        next.extend(to(target).map(|b| (b, true)));
                    }
                    None => {
                        for (_, t) in cases {
                            next.extend(to(t).map(|b| (b, true)));
                        }
                        next.extend(to(default).map(|b| (b, true)));
                    }
                }
            }
            Terminator::ConditionalTrap { fallthrough, .. } => {
                next.extend(to(fallthrough).map(|b| (b, true)))
            }
            Terminator::Call { continuation, .. } => {
                next.extend(continuation.as_ref().and_then(to).map(|b| (b, false)))
            }
            Terminator::Repeat { continuation } => {
                next.extend(to(continuation).map(|b| (b, false)));
                next.push((id, false));
            }
            _ => {}
        }
        for (target, carries) in next {
            enter(
                &mut reached,
                &mut work,
                target,
                if carries { &out } else { &nothing },
            );
        }
    }
    Ok(reached)
}

/// The obligations of one block present on both sides.
struct BlockCheck<'a> {
    cx: &'a mut Context,
    inputs: &'a mut Inputs,
    prover: &'a mut Prover,
    report: &'a mut FunctionCheckReport,
    claims: &'a Claims,
    id: BlockId,
}

impl BlockCheck<'_> {
    fn record(
        &mut self,
        decision: Result<Decision, Stop>,
        what: impl Fn(TransformObligation) -> FunctionObligation,
    ) {
        self.report.checked += 1;
        match decision {
            Ok(Decision::Proven) => self.report.proven += 1,
            Ok(Decision::Refuted(obligation, found)) => {
                self.report.refuted.push(FunctionRefutation {
                    obligation: what(obligation),
                    counterexample: found.map(|found| self.inputs.describe(&found)),
                })
            }
            Ok(Decision::Unknown) | Err(_) => {
                self.report.unknown.push(what(TransformObligation::Value))
            }
        }
    }

    fn exit_states(&mut self, was: &BlockRun<'_>, is: &BlockRun<'_>) {
        let parents: BTreeSet<ParentReg> = was.exit.keys().chain(is.exit.keys()).copied().collect();
        for parent in parents {
            let pair = was
                .exit(self.cx, self.inputs, self.id, parent, self.claims)
                .and_then(|a| {
                    Ok((
                        a,
                        is.exit(self.cx, self.inputs, self.id, parent, self.claims)?,
                    ))
                });
            let decision = pair.and_then(|(a, b)| self.prover.obligations(self.cx, a, b));
            let block = self.id;
            self.record(decision, |obligation| FunctionObligation::ExitState {
                block,
                parent,
                obligation,
            });
        }
    }

    fn value(
        &mut self,
        was: &mut BlockRun<'_>,
        is: &mut BlockRun<'_>,
        old: FunctionValueSite,
        new: FunctionValueSite,
    ) {
        let decision = if new.block != old.block {
            Err(Stop)
        } else {
            let at = |site: FunctionValueSite| BlockValue {
                fragment: site.fragment,
                value: site.value,
            };
            was.value(self.cx, self.inputs, at(old))
                .and_then(|a| Ok((a, is.value(self.cx, self.inputs, at(new))?)))
                .and_then(|(a, b)| self.prover.obligations(self.cx, a, b))
        };
        self.record(decision, |obligation| FunctionObligation::Value {
            old,
            new,
            obligation,
        });
    }

    /// `after`'s terminator sends control where `before`'s does.
    fn terminator(
        &mut self,
        was: &mut BlockRun<'_>,
        is: &mut BlockRun<'_>,
        before: &Function,
        after: &Function,
    ) {
        let (Some(b), Some(a)) = (before.block(self.id), after.block(self.id)) else {
            return;
        };
        let decision = self.compare_terminators(was, is, &b.terminator, &a.terminator);
        let block = self.id;
        self.record(decision, |_| FunctionObligation::Terminator { block });
    }

    fn compare_terminators(
        &mut self,
        was: &mut BlockRun<'_>,
        is: &mut BlockRun<'_>,
        before: &Terminator,
        after: &Terminator,
    ) -> Result<Decision, Stop> {
        let refuted = || Ok(Decision::Refuted(TransformObligation::Value, None));
        // Same shape: the same targets, and each value the terminator reads the same.
        let blank = |t: &Terminator| {
            let mut t = t.clone();
            t.rewrite_values(|_| BlockValue {
                fragment: 0,
                value: ValueId(0),
            });
            t
        };
        if blank(before) == blank(after) {
            let (mut olds, mut news) = (Vec::new(), Vec::new());
            before.clone().rewrite_values(|v| {
                olds.push(v);
                v
            });
            after.clone().rewrite_values(|v| {
                news.push(v);
                v
            });
            for (old, new) in olds.into_iter().zip(news) {
                let a = was.value(self.cx, self.inputs, old)?;
                let b = is.value(self.cx, self.inputs, new)?;
                match self.prover.obligations(self.cx, a, b)? {
                    Decision::Proven => {}
                    other => return Ok(other),
                }
            }
            return Ok(Decision::Proven);
        }
        // A folded branch or switch: its selector is the constant that picks the jump's target.
        let Terminator::Jump(target) = after else {
            return refuted();
        };
        match before {
            Terminator::Branch {
                condition,
                taken,
                fallthrough,
            } => {
                if taken == target && fallthrough == target {
                    return Ok(Decision::Proven);
                }
                let want = if taken == target {
                    true
                } else if fallthrough == target {
                    false
                } else {
                    return refuted();
                };
                let Some(condition) = condition else {
                    return refuted();
                };
                let m = was.value(self.cx, self.inputs, *condition)?;
                let constant = Meaning {
                    value: self
                        .cx
                        .constant(&BitVec::from_limbs(Width::W1, &[u64::from(want)])?)?,
                    invalid: None,
                };
                self.prover.obligations(self.cx, m, constant)
            }
            Terminator::Switch {
                selector: Some(selector),
                cases,
                default,
            } => {
                let m = was.value(self.cx, self.inputs, *selector)?;
                let simplified = Meaning {
                    value: self.prover.simplify(self.cx, m.value)?,
                    invalid: m.invalid,
                };
                let Some(v) = known(self.cx, simplified)? else {
                    return Ok(Decision::Unknown);
                };
                let chosen = cases
                    .iter()
                    .find(|(case, _)| case.limbs() == v.limbs())
                    .map_or(default, |(_, t)| t);
                if chosen == target {
                    Ok(Decision::Proven)
                } else {
                    refuted()
                }
            }
            _ => refuted(),
        }
    }

    /// A removed effect must have a false guard that suppresses the access or commit.
    fn removed_event(&mut self, was: &mut BlockRun<'_>, before: &Function, site: EventSite) {
        let Some(fragment) = before
            .block(self.id)
            .and_then(|b| b.fragments.get(site.fragment))
        else {
            return;
        };
        let Some(index) = fragment.node_index(site.event) else {
            return;
        };
        let node = &fragment.nodes[index];
        if node.is_removable_pure() {
            return;
        }
        let guard = match node {
            Node::WriteRegCond { cond, .. } => Some(*cond),
            Node::StoreCond { cond, request, .. }
            | Node::LoadCond { cond, request, .. }
            | Node::ProbeWrite {
                cond: Some(cond),
                request,
                ..
            } if matches!(
                &request.guard,
                GuardPolicy::Conditional {
                    false_effect: FalseGuardEffect::SuppressAccessAndFaults,
                    ..
                }
            ) =>
            {
                Some(*cond)
            }
            _ => None,
        };
        let decision = match guard {
            None => Ok(Decision::Refuted(TransformObligation::Value, None)),
            Some(cond) => (|| {
                let m = was.value(
                    self.cx,
                    self.inputs,
                    BlockValue {
                        fragment: site.fragment,
                        value: cond,
                    },
                )?;
                let zero = Meaning {
                    value: self.cx.zero(Width::W1)?,
                    invalid: None,
                };
                self.prover.obligations(self.cx, m, zero)
            })(),
        };
        self.record(decision, |_| FunctionObligation::RemovedEffect { site });
    }
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use crate::ir::{FragmentValueMapping, OptimizeConfig, RtlEmitter};
    use crate::simplify::SimplifyContext;
    use architectura_core::{
        evaluate_binop, evaluate_compare, evaluate_unop, AddrSpace, BinOp, BitVecConversion, CmpOp,
        ControlEffect, IrEmitter, MemoryAccessRequest, MemoryEndian, UnOp,
    };

    use super::*;
    use crate::symex::shadow::tests::Rng;

    const BINOPS: [BinOp; 27] = [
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
        BinOp::SMin,
        BinOp::SMax,
        BinOp::UMin,
        BinOp::UMax,
        BinOp::AddSatS,
        BinOp::AddSatU,
        BinOp::SubSatS,
        BinOp::SubSatU,
        BinOp::MulWideU,
    ];
    const UNOPS: [UnOp; 7] = [
        UnOp::Not,
        UnOp::Neg,
        UnOp::Popcnt,
        UnOp::Clz,
        UnOp::Ctz,
        UnOp::Bswap,
        UnOp::BitReverse,
    ];
    const CMPS: [CmpOp; 10] = [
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

    fn register(cid: u32, bits: u16) -> RegisterDesc {
        RegisterDesc::physical(cid, 0xfe, bits)
    }

    /// A random fragment over two `bits`-wide register reads, of every pure operation the
    /// translation covers (partial ones included), ending in a register write.
    fn fragment(rng: &mut Rng, bits: u16) -> Fragment {
        let mut e = RtlEmitter::new();
        let mut pool = vec![e.reg(register(0, bits)), e.reg(register(1, bits))];
        let pick = |rng: &mut Rng, pool: &[ValueId]| pool[rng.below(pool.len() as u64) as usize];
        for _ in 0..12 {
            let a = pick(rng, &pool);
            let b = pick(rng, &pool);
            let v = match rng.below(10) {
                0..=2 => {
                    let op = BINOPS[rng.below(BINOPS.len() as u64) as usize];
                    if op == BinOp::MulWideU {
                        if bits * 2 > 512 {
                            continue;
                        }
                        let wide = e.binop(op, a, b, bits);
                        e.trunc(wide, bits)
                    } else {
                        e.binop(op, a, b, bits)
                    }
                }
                3 => {
                    let k = rng.next()
                        & if bits >= 64 {
                            u64::MAX
                        } else {
                            (1 << bits) - 1
                        };
                    let k = e.imm(k, bits);
                    e.binop(BINOPS[rng.below(4) as usize * 3 % 26], a, k, bits)
                }
                4 => e.unop(UNOPS[rng.below(7) as usize], a, bits),
                5 | 6 => {
                    let c = e.compare(CMPS[rng.below(10) as usize], a, b);
                    let t = pick(rng, &pool);
                    e.select(c, t, a)
                }
                7 => {
                    let c = e.compare(CMPS[rng.below(10) as usize], a, b);
                    if rng.below(2) == 0 {
                        e.zext(c, bits)
                    } else {
                        e.sext(c, bits)
                    }
                }
                8 if bits >= 2 => {
                    let t = e.trunc(a, bits / 2);
                    e.zext(t, bits)
                }
                _ if bits.is_multiple_of(8) && bits >= 16 => {
                    let lanes = u32::from(bits / 8);
                    let x = e.extract_element(a, rng.below(u64::from(lanes)) as u32, 8);
                    e.insert_element(b, x, rng.below(u64::from(lanes)) as u32, bits)
                }
                _ => e.binop(BinOp::Xor, a, b, bits),
            };
            pool.push(v);
        }
        let last = *pool.last().unwrap();
        e.write_reg(register(2, bits), last);
        e.finish_legacy(ControlEffect::FallThrough)
    }

    /// Architectura's meaning of every value: exact, or `None` where invalid (select lazy).
    fn exact(
        f: &Fragment,
        env: &HashMap<RegisterDesc, ExactBitVec>,
    ) -> HashMap<ValueId, Option<ExactBitVec>> {
        let mut values: HashMap<ValueId, Option<ExactBitVec>> = HashMap::new();
        for node in &f.nodes {
            let get = |v: &ValueId| values[v];
            let (dst, r) = match node {
                Node::ReadReg { dst, reg } => (*dst, Some(env[reg])),
                Node::Const { dst, value } => {
                    let bits = f.value_bits[dst.0 as usize];
                    (*dst, ExactBitVec::new(bits, &[*value]).ok())
                }
                Node::BinOp { dst, op, a, b, .. } => (
                    *dst,
                    get(a)
                        .zip(get(b))
                        .and_then(|(a, b)| evaluate_binop(*op, a, b).unwrap().value()),
                ),
                Node::UnOp { dst, op, a, .. } => (
                    *dst,
                    get(a).and_then(|a| evaluate_unop(*op, a).unwrap().value()),
                ),
                Node::Compare { dst, op, a, b } => (
                    *dst,
                    get(a)
                        .zip(get(b))
                        .and_then(|(a, b)| evaluate_compare(*op, a, b).unwrap().value()),
                ),
                Node::Convert {
                    dst,
                    kind,
                    a,
                    to_bits,
                } => {
                    let kind = match kind {
                        ConvertKind::Zext => BitVecConversion::ZeroExtend,
                        ConvertKind::Sext => BitVecConversion::SignExtend,
                        ConvertKind::Trunc => BitVecConversion::Truncate,
                    };
                    (*dst, get(a).map(|a| a.convert(kind, *to_bits).unwrap()))
                }
                Node::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } => (
                    *dst,
                    get(cond).and_then(|c| {
                        if c.is_zero() {
                            get(if_false)
                        } else {
                            get(if_true)
                        }
                    }),
                ),
                Node::ExtractElement {
                    dst,
                    vector,
                    lane,
                    element_bits,
                } => (
                    *dst,
                    get(vector).and_then(|v| v.extract_lane(*lane, *element_bits).unwrap().value()),
                ),
                Node::InsertElement {
                    dst,
                    vector,
                    element,
                    lane,
                    ..
                } => (
                    *dst,
                    get(vector).zip(get(element)).and_then(|(v, x)| {
                        let offset = u16::try_from(*lane * u32::from(x.bits())).unwrap();
                        v.insert(offset, x).unwrap().value()
                    }),
                ),
                _ => continue,
            };
            values.insert(dst, r);
        }
        values
    }

    /// The translation means what Architectura does: at every assignment of the two inputs
    /// (all of them up to 4 bits, sampled wider), each value's guard is 1 exactly where the
    /// value is invalid, and its value is the exact one elsewhere.
    #[test]
    fn the_translation_agrees_with_the_exact_evaluator() {
        let mut checked = 0u64;
        for seed in 0..200u64 {
            let mut rng = Rng(0x7c0f_0000 + seed);
            let bits = [1u16, 2, 3, 4, 8, 16, 24, 64, 100][(seed % 9) as usize];
            let f = fragment(&mut rng, bits);
            let mut cx = Context::new();
            let mut inputs = Inputs::default();
            let mut side = Side::new(&f);
            let meanings: Vec<(ValueId, Meaning)> = f
                .nodes
                .iter()
                .flat_map(|n| n.outputs())
                .filter_map(|v| Some((v, side.meaning(&mut cx, &mut inputs, v)?)))
                .collect();
            let assignments: Vec<(u64, u64)> = if bits <= 4 {
                let n = 1u64 << bits;
                (0..n * n).map(|k| (k % n, k / n)).collect()
            } else {
                (0..32).map(|_| (rng.next(), rng.next())).collect()
            };
            for (x, y) in assignments {
                let exact_of = |v: u64| {
                    let mask = if bits >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << bits) - 1
                    };
                    let limbs = [
                        v & mask,
                        if bits > 64 {
                            v.rotate_left(7) & ((1u64 << (bits - 64)) - 1)
                        } else {
                            0
                        },
                    ];
                    ExactBitVec::new(bits, &limbs[..usize::from(bits).div_ceil(64)]).unwrap()
                };
                let env: HashMap<RegisterDesc, ExactBitVec> = [
                    (register(0, bits), exact_of(x)),
                    (register(1, bits), exact_of(y)),
                ]
                .into_iter()
                .collect();
                let want = exact(&f, &env);
                let values: Vec<(SymbolKey, BitVec)> = inputs
                    .list
                    .iter()
                    .enumerate()
                    .map(|(i, input)| {
                        let TransformInput::Register { reg, .. } = input else {
                            panic!("{input:?}")
                        };
                        let v = env[reg];
                        (
                            SymbolKey::U64(i as u64),
                            BitVec::from_limbs(Width::new(v.bits()).unwrap(), v.limbs()).unwrap(),
                        )
                    })
                    .collect();
                for (v, m) in &meanings {
                    let Some(&want) = want.get(v) else { continue };
                    let invalid = match m.invalid {
                        Some(g) => !cx.eval(&[g], values.as_slice()).unwrap()[0].is_zero(),
                        None => false,
                    };
                    assert_eq!(
                        invalid,
                        want.is_none(),
                        "seed {seed} value {v:?} at ({x:#x}, {y:#x})"
                    );
                    if let Some(want) = want {
                        let got = cx.eval(&[m.value], values.as_slice()).unwrap()[0];
                        assert_eq!(
                            got.limbs(),
                            want.limbs(),
                            "seed {seed} value {v:?} at ({x:#x}, {y:#x})"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    fn mapping(old: ValueId, new: ValueId) -> FragmentTransformMappings {
        FragmentTransformMappings {
            values: vec![FragmentValueMapping {
                old,
                new: Some(new),
            }],
            ..FragmentTransformMappings::default()
        }
    }

    /// What the directed simplifier and the neutral optimizer do to random fragments is proven.
    #[test]
    fn the_passes_rewrites_are_proven() {
        let (mut proven, mut unknown) = (0, 0);
        for seed in 0..200u64 {
            let mut rng = Rng(0x9a55_0000 + seed);
            let bits = [1u16, 2, 3, 8, 16, 32, 64, 100][(seed % 8) as usize];
            let before = fragment(&mut rng, bits);
            // The simplifier refuses a byte swap at a width that is not whole bytes.
            let mut simplified = before.clone();
            let Ok(report) = SimplifyContext::default().simplify_fragment(&mut simplified) else {
                continue;
            };
            let mut optimized = before.clone();
            let stats = optimized.optimize(OptimizeConfig::default()).unwrap();
            for (after, mappings) in [
                (&simplified, &report.mappings),
                (&optimized, &stats.mappings),
            ] {
                let check = check_fragment_transform(
                    &before,
                    after,
                    mappings,
                    &TransformCheckConfig::default(),
                );
                assert!(check.refuted.is_empty(), "seed {seed}: {:?}", check.refuted);
                proven += check.proven;
                unknown += check.unknown.len();
            }
        }
        // What stays unknown is mostly lane shuffles over inputs too wide to enumerate.
        assert!(proven > 2_500, "{proven} proven, {unknown} unknown");
        assert!(unknown * 20 < proven, "{unknown} unknown of {proven}");
    }

    /// A rewrite that changes a value is refuted with inputs that show it, and so is one that
    /// keeps the value but drops the only use of a division: `(a / b) & 0` is not `0` where
    /// `b` is 0.
    #[test]
    fn wrong_rewrites_are_refuted() {
        let mut e = RtlEmitter::new();
        let a = e.reg(register(0, 32));
        let b = e.reg(register(1, 32));
        let q = e.binop(BinOp::UDiv, a, b, 32);
        let zero = e.imm(0, 32);
        let masked = e.binop(BinOp::And, q, zero, 32);
        let sum = e.binop(BinOp::Add, a, b, 32);
        e.write_reg(register(2, 32), masked);
        e.write_reg(register(3, 32), sum);
        let before = e.finish_legacy(ControlEffect::FallThrough);
        let at = |f: &Fragment, v: ValueId| {
            f.nodes
                .iter()
                .position(|n| n.outputs().first() == Some(&v))
                .unwrap()
        };

        let mut wrong = before.clone();
        wrong.nodes[at(&before, sum)] = Node::BinOp {
            dst: sum,
            op: BinOp::Sub,
            a,
            b,
            bits: 32,
        };
        let check = check_fragment_transform(
            &before,
            &wrong,
            &mapping(sum, sum),
            &TransformCheckConfig::default(),
        );
        let [refutation] = check.refuted.as_slice() else {
            panic!("{check:?}")
        };
        assert_eq!(refutation.obligation, TransformObligation::Value);
        let found = refutation.counterexample.as_ref().unwrap();
        let b_value = found
            .iter()
            .find(|(input, _)| matches!(input, TransformInput::Register { reg, .. } if *reg == register(1, 32)))
            .unwrap();
        assert!(
            !b_value.1.is_zero(),
            "a + b and a - b differ only where b is not 0"
        );

        let mut dropped = before.clone();
        dropped.nodes[at(&before, masked)] = Node::Const {
            dst: masked,
            value: 0,
        };
        let check = check_fragment_transform(
            &before,
            &dropped,
            &mapping(masked, masked),
            &TransformCheckConfig::default(),
        );
        let [refutation] = check.refuted.as_slice() else {
            panic!("{check:?}")
        };
        assert_eq!(refutation.obligation, TransformObligation::Definedness);

        // Unchanged, both are proven.
        let mut mappings = mapping(masked, masked);
        mappings.values.push(FragmentValueMapping {
            old: sum,
            new: Some(sum),
        });
        let check = check_fragment_transform(
            &before,
            &before,
            &mappings,
            &TransformCheckConfig::default(),
        );
        assert_eq!(
            (check.proven, check.refuted.len(), check.unknown.len()),
            (2, 0, 0)
        );
    }

    /// A conditional load whose guard is 0 reads as its declared false value, so folding it is
    /// proven.
    #[test]
    fn a_folded_false_load_is_proven() {
        let mut e = RtlEmitter::new();
        let addr = e.reg(register(0, 64));
        let never = e.imm(0, 1);
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little)
            .conventional_guarded_load();
        let loaded = e.load_cond(addr, never, request);
        let one = e.imm(1, 32);
        let next = e.binop(BinOp::Add, loaded, one, 32);
        e.write_reg(register(1, 32), next);
        let before = e.finish_legacy(ControlEffect::FallThrough);
        let mut after = before.clone();
        let stats = after.optimize(OptimizeConfig::default()).unwrap();
        assert!(
            stats.false_effects_eliminated > 0 || stats.constants_folded > 0,
            "{stats:?}"
        );
        let check = check_fragment_transform(
            &before,
            &after,
            &stats.mappings,
            &TransformCheckConfig::default(),
        );
        assert!(
            check.refuted.is_empty() && check.unknown.is_empty(),
            "{check:?}"
        );
        assert!(check.proven >= 2, "{check:?}");
    }

    fn gpr(cid: u32, bits: u16) -> RegisterDesc {
        RegisterDesc::physical(cid, crate::x86::regmap::ARCH, bits)
    }

    fn block(id: u32, fragments: Vec<Fragment>, terminator: Terminator) -> crate::ir::BasicBlock {
        let mut b = crate::ir::BasicBlock::new(BlockId(id), 0x1000 + u64::from(id) * 0x10);
        b.fragments = fragments;
        b.terminator = terminator;
        b
    }

    fn function(blocks: Vec<crate::ir::BasicBlock>) -> Function {
        let mut f = Function::new(BlockId(0));
        for b in blocks {
            assert!(f.insert_block(b).is_none());
        }
        f.mark_complete().unwrap();
        f
    }

    fn jump(to: u32) -> Terminator {
        Terminator::Jump(crate::symex::test_cfg_block(BlockId(to)))
    }

    fn ret() -> Terminator {
        Terminator::Return { target: None }
    }

    fn fragment_of(build: impl FnOnce(&mut RtlEmitter)) -> Fragment {
        let mut e = RtlEmitter::new();
        build(&mut e);
        e.finish_legacy(ControlEffect::FallThrough)
    }

    fn check_fn(
        before: &Function,
        after: &Function,
        mappings: &FunctionTransformMappings,
    ) -> FunctionCheckReport {
        check_function_transform(
            before,
            after,
            mappings,
            &crate::x86::X86_MANIFEST,
            &TransformCheckConfig::default(),
        )
    }

    const RAX: u32 = crate::x86::regmap::RAX;
    const RBX: u32 = crate::x86::regmap::RBX;
    const RCX: u32 = crate::x86::regmap::RCX;

    #[test]
    fn monitor_clear_cannot_be_dropped_retargeted_or_reordered_without_a_proof() {
        let before = function(vec![block(
            0,
            vec![fragment_of(|e| {
                e.clear_reservation(architectura_core::ReservationId(0));
                e.commit_effects();
            })],
            ret(),
        )]);
        let identical = check_fn(&before, &before, &FunctionTransformMappings::default());
        assert!(identical.unknown.is_empty());
        assert!(identical.refuted.is_empty());
        for mutation in 0..3 {
            let mut after = before.clone();
            let nodes = &mut after.block_mut(BlockId(0)).unwrap().fragments[0].nodes;
            match mutation {
                0 => {
                    nodes.remove(0);
                }
                1 => {
                    nodes[0] = Node::ClearReservation {
                        reservation: architectura_core::ReservationId(1),
                    }
                }
                _ => nodes.swap(0, 1),
            }
            let report = check_fn(&before, &after, &FunctionTransformMappings::default());
            assert!(report.unknown.iter().any(|o| matches!(
                o,
                FunctionObligation::ReservationState { block: BlockId(0) }
            )));
        }
    }

    #[test]
    fn guarded_register_state_proves_correct_folds_and_refutes_lost_false_parents() {
        for predicate in [Some(0), Some(1), None] {
            let mut block = crate::ir::BasicBlock::new(BlockId(0), 0x1000);
            block.fragments = vec![
                fragment_of(|e| {
                    let value = e.imm(0x1234_0000_0000, 64);
                    e.write_reg(register(RAX, 64), value);
                }),
                fragment_of(|e| {
                    let value = e.imm(7, 32);
                    let guard = match predicate {
                        Some(value) => e.imm(value, 1),
                        None => e.reg(register(RCX, 1)),
                    };
                    e.write_reg_cond_with_policy(
                        register(RAX, 32),
                        value,
                        guard,
                        RegisterWritePolicy::ZeroUpper,
                    );
                }),
                fragment_of(|e| {
                    let value = e.reg(register(RAX, 64));
                    e.write_reg(register(RBX, 64), value);
                }),
            ];
            block.terminator = ret();
            let before = function(vec![block]);
            let mut after = before.clone();
            let stats = after
                .propagate_register_constants(&crate::x86::X86_MANIFEST)
                .unwrap();
            let report = check_fn(&before, &after, &stats.mappings);
            assert!(
                report.refuted.is_empty() && report.unknown.is_empty(),
                "{report:?}"
            );
            let consumer = &mut after.block_mut(BlockId(0)).unwrap().fragments[2];
            let dst = consumer.nodes[0].outputs()[0];
            consumer.nodes[0] = Node::Const { dst, value: 99 };
            let wrong = check_fn(&before, &after, &stats.mappings);
            assert!(!wrong.refuted.is_empty(), "{wrong:?}");
        }
    }

    /// A value written in one fragment and read in a later one of the block is forwarded.
    #[test]
    fn forwarding_is_proven() {
        let write = fragment_of(|e| {
            let b = e.reg(gpr(RBX, 64));
            let one = e.imm(1, 64);
            let sum = e.binop(BinOp::Add, b, one, 64);
            e.write_reg(gpr(RAX, 64), sum);
        });
        let read = fragment_of(|e| {
            let a = e.reg(gpr(RAX, 64));
            let twice = e.binop(BinOp::Add, a, a, 64);
            e.write_reg(gpr(RCX, 64), twice);
        });
        let before = function(vec![block(0, vec![write, read], ret())]);
        let mut after = before.clone();
        let stats = after
            .forward_pure_register_expressions(
                &crate::x86::X86_MANIFEST,
                &crate::ir::ExpressionForwardConfig::strict(),
            )
            .unwrap();
        assert!(stats.register_reads_replaced > 0, "{stats:?}");
        let report = check_fn(&before, &after, &stats.mappings);
        assert!(
            report.refuted.is_empty() && report.unknown.is_empty(),
            "{report:?}"
        );
        assert!(report.proven > 0);
    }

    /// Two paths that agree on a register's constant let a read after they meet be it, and a
    /// branch on it fold; a read where they disagree must not be a constant.
    fn merging() -> Function {
        let entry = fragment_of(|e| {
            let five = e.imm(5, 64);
            e.write_reg(gpr(RAX, 64), five);
            let c = e.choice(architectura_core::ChoiceTemplate::unspecified().resolve(1));
            let _ = c;
        });
        let condition = BlockValue {
            fragment: 0,
            value: entry
                .nodes
                .iter()
                .rev()
                .find_map(|n| n.outputs().first().copied())
                .unwrap(),
        };
        let left = fragment_of(|e| {
            let seven = e.imm(7, 64);
            e.write_reg(gpr(RBX, 64), seven);
        });
        let right = fragment_of(|e| {
            let eight = e.imm(8, 64);
            e.write_reg(gpr(RBX, 64), eight);
        });
        let join = fragment_of(|e| {
            let a = e.reg(gpr(RAX, 64));
            let b = e.reg(gpr(RBX, 64));
            let sum = e.binop(BinOp::Add, a, b, 64);
            e.write_reg(gpr(RCX, 64), sum);
            let five = e.imm(5, 64);
            let _ = e.compare(CmpOp::Eq, a, five);
        });
        let decide = BlockValue {
            fragment: 0,
            value: join
                .nodes
                .iter()
                .rev()
                .find_map(|n| n.outputs().first().copied())
                .unwrap(),
        };
        function(vec![
            block(
                0,
                vec![entry],
                Terminator::Branch {
                    condition: Some(condition),
                    taken: crate::symex::test_cfg_block(BlockId(1)),
                    fallthrough: crate::symex::test_cfg_block(BlockId(2)),
                },
            ),
            block(1, vec![left], jump(3)),
            block(2, vec![right], jump(3)),
            block(
                3,
                vec![join],
                Terminator::Branch {
                    condition: Some(decide),
                    taken: crate::symex::test_cfg_block(BlockId(4)),
                    fallthrough: crate::symex::test_cfg_block(BlockId(5)),
                },
            ),
            block(4, vec![], ret()),
            block(5, vec![], ret()),
        ])
    }

    #[test]
    fn constant_propagation_and_folding_are_proven() {
        let before = merging();
        let mut propagated = before.clone();
        let sccp = propagated
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        assert!(sccp.register_reads_replaced > 0, "{sccp:?}");
        let report = check_fn(&before, &propagated, &sccp.mappings);
        assert!(
            report.refuted.is_empty() && report.unknown.is_empty(),
            "{report:?}"
        );
        let mut folded = propagated.clone();
        let cfg = folded.simplify_constant_control_flow().unwrap();
        assert!(cfg.branches_folded > 0 && cfg.blocks_removed > 0, "{cfg:?}");
        let report = check_fn(&propagated, &folded, &cfg.mappings);
        assert!(
            report.refuted.is_empty() && report.unknown.is_empty(),
            "{report:?}"
        );
    }

    /// Rewrites the paths do not justify are refuted: a read of a register the two paths set
    /// differently replaced by one of the constants, a branch folded the wrong way, a block
    /// removed that is reached.
    #[test]
    fn unjustified_function_rewrites_are_refuted() {
        let before = merging();
        let mut propagated = before.clone();
        let sccp = propagated
            .propagate_register_constants(&crate::x86::X86_MANIFEST)
            .unwrap();
        let join = propagated.blocks().get(&BlockId(3)).unwrap().fragments[0].clone();
        let rbx_read = join
            .nodes
            .iter()
            .position(|n| matches!(n, Node::ReadReg { reg, .. } if reg.id.cid == RBX))
            .unwrap();
        let Node::ReadReg { dst, .. } = join.nodes[rbx_read] else {
            unreachable!()
        };
        let mut wrong = propagated.clone();
        wrong.block_mut(BlockId(3)).unwrap().fragments[0].nodes[rbx_read] =
            Node::Const { dst, value: 7 };
        let report = check_fn(&before, &wrong, &sccp.mappings);
        assert!(
            report
                .refuted
                .iter()
                .any(|r| matches!(r.obligation, FunctionObligation::Value { .. })),
            "{report:?}"
        );

        let mut folded = propagated.clone();
        let cfg = folded.simplify_constant_control_flow().unwrap();
        let mut backwards = folded.clone();
        backwards.block_mut(BlockId(3)).unwrap().terminator = jump(5);
        let report = check_fn(&propagated, &backwards, &cfg.mappings);
        assert!(
            report
                .refuted
                .iter()
                .any(|r| r.obligation == FunctionObligation::Terminator { block: BlockId(3) }),
            "{report:?}"
        );

        let mut removed = propagated.clone();
        let mut blocks: Vec<_> = removed.blocks().values().cloned().collect();
        blocks.retain(|b| b.id != BlockId(2));
        blocks
            .iter_mut()
            .find(|b| b.id == BlockId(0))
            .unwrap()
            .terminator = jump(1);
        removed = Function::new(BlockId(0));
        for b in blocks {
            removed.insert_block(b);
        }
        let report = check_fn(&propagated, &removed, &FunctionTransformMappings::default());
        assert!(
            report
                .refuted
                .iter()
                .any(|r| r.obligation == FunctionObligation::RemovedBlock { block: BlockId(2) }),
            "{report:?}"
        );
    }

    /// Removing a write probe is justified only where its suppressing guard is 0: a probe under a
    /// constant-false guard may go, one under a live guard may not.
    #[test]
    fn only_a_false_guarded_write_probe_may_be_removed() {
        let request = MemoryAccessRequest::new(AddrSpace::Data, 64, 32, 8, MemoryEndian::Little)
            .conventional_guarded_store();
        for live in [false, true] {
            let probed = fragment_of(|e| {
                let addr = e.reg(gpr(RBX, 64));
                let cond = if live {
                    let c = e.reg(gpr(RCX, 64));
                    let zero = e.imm(0, 64);
                    e.compare(CmpOp::Ne, c, zero)
                } else {
                    e.imm(0, 1)
                };
                e.probe_write(addr, Some(cond), request.clone());
            });
            let event = probed
                .nodes_with_ids()
                .find_map(|(event, node)| matches!(node, Node::ProbeWrite { .. }).then_some(event))
                .unwrap();
            let before = function(vec![block(0, vec![probed], ret())]);
            let after = function(vec![block(0, vec![fragment_of(|_| {})], ret())]);
            let mappings = FunctionTransformMappings {
                events: vec![crate::ir::FunctionEventMapping {
                    old: EventSite {
                        block: BlockId(0),
                        fragment: 0,
                        event,
                    },
                    new: None,
                }],
                ..FunctionTransformMappings::default()
            };
            let report = check_fn(&before, &after, &mappings);
            let removal_refuted = report
                .refuted
                .iter()
                .any(|r| matches!(r.obligation, FunctionObligation::RemovedEffect { .. }));
            assert_eq!(removal_refuted, live, "{report:?}");
            if !live {
                assert!(
                    report.refuted.is_empty() && report.unknown.is_empty(),
                    "{report:?}"
                );
            }
        }
    }

    /// A random function over three GPRs: blocks of fragments that read, compute, and write
    /// them (whole, as 32-bit views that zero the rest, and as merged 8-bit views), some
    /// constants, branches on computed conditions, and loops.
    fn random_function(rng: &mut Rng) -> Function {
        let n = 2 + rng.below(5) as u32;
        let regs = [RAX, RBX, RCX];
        let mut blocks = Vec::new();
        for id in 0..n {
            let mut fragments = Vec::new();
            let mut condition = None;
            for f in 0..1 + rng.below(3) as usize {
                let mut e = RtlEmitter::new();
                let mut pool: Vec<ValueId> = Vec::new();
                for _ in 0..1 + rng.below(3) {
                    let r = regs[rng.below(3) as usize];
                    pool.push(e.reg(gpr(r, 64)));
                }
                for _ in 0..rng.below(4) {
                    let v = match rng.below(5) {
                        0 => e.imm(rng.below(4), 64),
                        1 => {
                            let a = pool[rng.below(pool.len() as u64) as usize];
                            let b = pool[rng.below(pool.len() as u64) as usize];
                            e.binop(
                                [BinOp::Add, BinOp::Xor, BinOp::And, BinOp::Mul]
                                    [rng.below(4) as usize],
                                a,
                                b,
                                64,
                            )
                        }
                        2 => {
                            let a = pool[rng.below(pool.len() as u64) as usize];
                            let k = e.imm(rng.below(3), 64);
                            e.binop(BinOp::Add, a, k, 64)
                        }
                        _ => {
                            let a = pool[rng.below(pool.len() as u64) as usize];
                            let k = e.imm(1, 64);
                            e.binop(BinOp::Sub, a, k, 64)
                        }
                    };
                    pool.push(v);
                }
                for _ in 0..rng.below(3) {
                    let v = pool[rng.below(pool.len() as u64) as usize];
                    let r = regs[rng.below(3) as usize];
                    match rng.below(4) {
                        0 => {
                            let low = e.trunc(v, 32);
                            e.write_reg(gpr(r, 32), low);
                        }
                        1 => {
                            let low = e.trunc(v, 8);
                            e.write_reg(gpr(r, 8), low);
                        }
                        _ => e.write_reg(gpr(r, 64), v),
                    }
                }
                let a = pool[rng.below(pool.len() as u64) as usize];
                let k = e.imm(rng.below(3), 64);
                let c = e.compare(CmpOp::Eq, a, k);
                condition = Some(BlockValue {
                    fragment: f,
                    value: c,
                });
                fragments.push(e.finish_legacy(ControlEffect::FallThrough));
            }
            let later = |rng: &mut Rng| id + 1 + rng.below(u64::from(n - id - 1)) as u32;
            let terminator = if id + 1 == n {
                ret()
            } else {
                match rng.below(4) {
                    0 => jump(later(rng)),
                    1 if id > 0 => Terminator::Branch {
                        condition,
                        taken: crate::symex::test_cfg_block(BlockId(
                            rng.below(u64::from(id)) as u32
                        )),
                        fallthrough: crate::symex::test_cfg_block(BlockId(later(rng).min(n - 1))),
                    },
                    _ => Terminator::Branch {
                        condition,
                        taken: crate::symex::test_cfg_block(BlockId(later(rng).min(n - 1))),
                        fallthrough: crate::symex::test_cfg_block(BlockId(later(rng).min(n - 1))),
                    },
                }
            };
            blocks.push(block(id, fragments, terminator));
        }
        function(blocks)
    }

    /// Forwarding, constant propagation, and folding, one after the other over random functions,
    /// are proven.
    #[test]
    fn function_passes_on_random_functions_are_proven() {
        let (mut proven, mut unknown, mut rewrites) = (0, 0, 0);
        for seed in 0..300u64 {
            let mut rng = Rng(0xf0c0_0000 + seed);
            let original = random_function(&mut rng);
            let mut forwarded = original.clone();
            let arch = &crate::x86::X86_MANIFEST;
            let forward = forwarded
                .forward_pure_register_expressions(
                    arch,
                    &crate::ir::ExpressionForwardConfig::strict(),
                )
                .unwrap();
            let mut propagated = forwarded.clone();
            let sccp = propagated.propagate_register_constants(arch).unwrap();
            let mut folded = propagated.clone();
            let cfg = folded.simplify_constant_control_flow().unwrap();
            rewrites += forward.register_reads_replaced
                + sccp.register_reads_replaced
                + cfg.branches_folded;
            for (was, is, mappings) in [
                (&original, &forwarded, &forward.mappings),
                (&forwarded, &propagated, &sccp.mappings),
                (&propagated, &folded, &cfg.mappings),
            ] {
                let report = check_fn(was, is, mappings);
                assert!(
                    report.refuted.is_empty(),
                    "seed {seed}: {:?}",
                    report.refuted
                );
                proven += report.proven;
                unknown += report.unknown.len();
            }
        }
        assert!(rewrites > 200, "{rewrites}");
        assert!(proven > 5_000, "{proven} proven, {unknown} unknown");
        assert!(unknown * 50 < proven, "{unknown} unknown of {proven}");
    }
}
