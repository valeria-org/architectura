use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use crate::ir::{
    CfgEffectSummary, CfgEffectSummaryError, Completion, ConvertKind, EffectSummary,
    EffectSummaryConfig, EffectSummaryError, EventId, EventOperation, EventSite, Fragment,
    FragmentEventMapping, FragmentOriginMapping, FragmentTransformMappings, FragmentValueMapping,
    Function, FunctionDeletedPureMapping, FunctionError, FunctionEventMapping,
    FunctionOriginMapping, FunctionTransformMappings, FunctionTransformPass, FunctionValueMapping,
    FunctionValueSite, Node, OptimizeConfig, OriginId, OriginNodeKind, ValidationError, ValueId,
};
use architectura_core::{reflexive_compare, BinOp, CmpOp, UnOp};

use crate::simplify::analysis::{analyze_known_bits_validated, reflexive_binop, ReflexiveBinOp};
use crate::simplify::{AnalysisError, KnownBitsAnalysis};

/// Deterministic rules exposed as stable telemetry identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RuleId {
    ConstantFold,
    AddZero,
    SubZero,
    MulOne,
    MulZero,
    BitwiseIdentity,
    BitwiseAnnihilator,
    SameOperand,
    ShiftZero,
    DivideOne,
    RemainderOne,
    ConvertNoop,
    SelectConstant,
    SelectSameArms,
    CompareSameOperand,
    BooleanCompare,
    CompareInversion,
    CompareCanonicalOrder,
    SelectToMask,
    KnownMaskRedundant,
    KnownConstantResult,
    DoubleUnary,
    AffineCancellation,
    NegatedArithmetic,
    ComplementaryBitwise,
    ConversionChain,
    RotateInverse,
    ExtractInsertedLane,
    ExtractDisjointLane,
    InsertExtractedLane,
    OverwriteInsertedLane,
    RepeatedRegisterRead,
    FlagConditionFusion,
}

/// Per-rule decision telemetry for one simplification request.
///
/// [`RuleStats::get`] and [`RuleStats::iter`] retain the original applied-count
/// view. Callers that need proof diagnostics can use [`RuleStats::decision`] or
/// [`RuleStats::decisions`] to distinguish safe refusal, priority deferral,
/// dependency sensitivity, and an exhausted work budget.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RuleStats {
    decisions: BTreeMap<RuleId, RuleDecisionStats>,
}

/// Why a rule did or did not change a syntactically relevant node.
///
/// `choice_sensitive` and `potentially_invalid` are orthogonal observations:
/// they can accompany an application when the proof preserves that dependency,
/// or a decline when removing it would be unsound. `deferred` means another
/// rule changed the node first and this rule can be reconsidered next iteration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RuleDecisionStats {
    pub considered: usize,
    pub applied: usize,
    pub declined: usize,
    pub deferred: usize,
    pub choice_sensitive: usize,
    pub potentially_invalid: usize,
    pub budget_limited: usize,
}

impl RuleStats {
    /// Compatibility accessor for the number of applications.
    pub fn get(&self, rule: RuleId) -> usize {
        self.decision(rule).applied
    }

    pub fn iter(&self) -> impl Iterator<Item = (RuleId, usize)> + '_ {
        self.decisions
            .iter()
            .map(|(&rule, decision)| (rule, decision.applied))
    }

    pub fn decision(&self, rule: RuleId) -> RuleDecisionStats {
        self.decisions.get(&rule).copied().unwrap_or_default()
    }

    pub fn decisions(&self) -> impl Iterator<Item = (RuleId, RuleDecisionStats)> + '_ {
        self.decisions
            .iter()
            .map(|(&rule, &decision)| (rule, decision))
    }

    fn record_consideration(
        &mut self,
        rules: &[RuleId],
        applied: Option<RuleId>,
        choice_sensitive: bool,
        potentially_invalid: bool,
    ) {
        for &rule in rules {
            let decision = self.decisions.entry(rule).or_default();
            decision.considered += 1;
            if choice_sensitive {
                decision.choice_sensitive += 1;
            }
            if potentially_invalid {
                decision.potentially_invalid += 1;
            }
            match applied {
                Some(applied) if applied == rule => decision.applied += 1,
                Some(_) => decision.deferred += 1,
                None => decision.declined += 1,
            }
        }
    }

    fn record_budget_frontier(&mut self, config: &SimplifyConfig) {
        for rule in enabled_rules(config) {
            self.decisions.entry(rule).or_default().budget_limited += 1;
        }
    }

    fn merge(&mut self, other: &Self) {
        for (&rule, decision) in &other.decisions {
            let current = self.decisions.entry(rule).or_default();
            current.considered += decision.considered;
            current.applied += decision.applied;
            current.declined += decision.declined;
            current.deferred += decision.deferred;
            current.choice_sensitive += decision.choice_sensitive;
            current.potentially_invalid += decision.potentially_invalid;
            current.budget_limited += decision.budget_limited;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SimplifyOutcome {
    Complete,
    IterationLimit,
    NodeVisitLimit,
}

impl SimplifyOutcome {
    fn combine(self, other: Self) -> Self {
        use SimplifyOutcome::{Complete, IterationLimit, NodeVisitLimit};
        match (self, other) {
            (NodeVisitLimit, _) | (_, NodeVisitLimit) => NodeVisitLimit,
            (IterationLimit, _) | (_, IterationLimit) => IterationLimit,
            (Complete, Complete) => Complete,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SimplifyConfig {
    pub max_iterations: usize,
    pub max_node_visits: usize,
    pub fold_constants: bool,
    pub simplify_identities: bool,
    pub use_known_bits: bool,
    pub simplify_structural: bool,
    pub eliminate_dead_pure: bool,
}

impl Default for SimplifyConfig {
    fn default() -> Self {
        Self {
            max_iterations: 8,
            max_node_visits: 65_536,
            fold_constants: true,
            simplify_identities: true,
            use_known_bits: true,
            simplify_structural: true,
            eliminate_dead_pure: true,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValueAliases {
    aliases: BTreeMap<ValueId, ValueId>,
}

impl ValueAliases {
    pub fn resolve(&self, value: ValueId) -> ValueId {
        resolve_alias(value, &self.aliases)
    }

    pub fn get(&self, value: ValueId) -> Option<ValueId> {
        self.aliases
            .get(&value)
            .copied()
            .map(|_| self.resolve(value))
    }

    pub fn iter(&self) -> impl Iterator<Item = (ValueId, ValueId)> + '_ {
        self.aliases
            .keys()
            .copied()
            .map(|value| (value, self.resolve(value)))
    }

    pub fn is_empty(&self) -> bool {
        self.aliases.is_empty()
    }

    fn insert(&mut self, dst: ValueId, source: ValueId) {
        if dst != source {
            self.aliases.insert(dst, source);
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SimplifyStats {
    pub iterations: usize,
    pub nodes_visited: usize,
    pub nodes_aliased: usize,
    pub nodes_replaced: usize,
    pub dead_nodes_eliminated: usize,
    pub rules: RuleStats,
}

impl SimplifyStats {
    fn merge(&mut self, other: &Self) {
        self.iterations += other.iterations;
        self.nodes_visited += other.nodes_visited;
        self.nodes_aliased += other.nodes_aliased;
        self.nodes_replaced += other.nodes_replaced;
        self.dead_nodes_eliminated += other.dead_nodes_eliminated;
        self.rules.merge(&other.rules);
    }
}

#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SimplifyReport {
    pub outcome: SimplifyOutcome,
    pub stats: SimplifyStats,
    pub aliases: ValueAliases,
    pub facts: KnownBitsAnalysis,
    /// Complete old-to-result identities for the committed generation.
    pub mappings: FragmentTransformMappings,
    /// Caller-scoped architectural effect/state summaries on both sides of the
    /// committed rewrite.
    pub effects: SemanticsDelta<EffectSummary>,
}

#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FunctionSimplifyReport {
    pub outcome: SimplifyOutcome,
    pub stats: SimplifyStats,
    pub fragments_simplified: usize,
    /// Function-qualified old-to-result identities, including a chronological
    /// simplifier stage and explicit deleted-pure records.
    pub mappings: FunctionTransformMappings,
    /// CFG-shaped architectural effect/state summaries before and after the
    /// committed rewrite.
    pub effects: SemanticsDelta<CfgEffectSummary>,
}

/// The rewrite a function simplification committed, without effect
/// summaries: what [`SimplifyContext::simplify_function_unsummarized`]
/// reports for a function a [`CfgEffectSummary`] cannot describe.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct FunctionRewriteReport {
    pub outcome: SimplifyOutcome,
    pub stats: SimplifyStats,
    pub fragments_simplified: usize,
    /// Function-qualified old-to-result identities, including a chronological
    /// simplifier stage and explicit deleted-pure records.
    pub mappings: FunctionTransformMappings,
}

/// Before/after semantics-level state and effect summaries for one transform.
///
/// This is deliberately a pair rather than an asserted equivalence result. The
/// simplifier preserves the full architectural observation contract, while the
/// caller-selected observable register universe determines which preservation
/// slices are materialized in these summaries.
#[derive(Clone, Debug)]
pub struct SemanticsDelta<T> {
    pub before: T,
    pub after: T,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum SimplifyError {
    Analysis(AnalysisError),
    InvalidFragment(ValidationError),
    InvalidFunction(FunctionError),
    FragmentSummary(EffectSummaryError),
    FunctionSummary(CfgEffectSummaryError),
}

impl fmt::Display for SimplifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Analysis(error) => write!(f, "symbolic analysis failed: {error}"),
            Self::InvalidFragment(error) => write!(f, "invalid fragment after rewrite: {error}"),
            Self::InvalidFunction(error) => write!(f, "invalid function after rewrite: {error}"),
            Self::FragmentSummary(error) => {
                write!(f, "cannot summarize fragment rewrite: {error}")
            }
            Self::FunctionSummary(error) => {
                write!(f, "cannot summarize function rewrite: {error}")
            }
        }
    }
}

impl std::error::Error for SimplifyError {}

impl From<AnalysisError> for SimplifyError {
    fn from(value: AnalysisError) -> Self {
        Self::Analysis(value)
    }
}

impl From<ValidationError> for SimplifyError {
    fn from(value: ValidationError) -> Self {
        Self::InvalidFragment(value)
    }
}

impl From<FunctionError> for SimplifyError {
    fn from(value: FunctionError) -> Self {
        Self::InvalidFunction(value)
    }
}

impl From<EffectSummaryError> for SimplifyError {
    fn from(value: EffectSummaryError) -> Self {
        Self::FragmentSummary(value)
    }
}

impl From<CfgEffectSummaryError> for SimplifyError {
    fn from(value: CfgEffectSummaryError) -> Self {
        Self::FunctionSummary(value)
    }
}

/// Per-request simplification policy. The context owns all mutable state; there
/// are no process-wide caches, backends, or thread-local switches.
#[derive(Clone, Debug)]
pub struct SimplifyContext {
    config: SimplifyConfig,
}

impl Default for SimplifyContext {
    fn default() -> Self {
        Self::new(SimplifyConfig::default())
    }
}

impl SimplifyContext {
    pub fn new(config: SimplifyConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &SimplifyConfig {
        &self.config
    }

    pub fn simplify_fragment(
        &mut self,
        fragment: &mut Fragment,
    ) -> Result<SimplifyReport, SimplifyError> {
        self.simplify_fragment_with_summary(fragment, EffectSummaryConfig::raw(&[]))
    }

    /// Simplify one fragment and summarize the same caller-selected
    /// architectural observation universe before and after the rewrite.
    pub fn simplify_fragment_with_summary(
        &mut self,
        fragment: &mut Fragment,
        summary: EffectSummaryConfig<'_>,
    ) -> Result<SimplifyReport, SimplifyError> {
        let mut remaining = self.config.max_node_visits;
        let request = FragmentRequest {
            summary,
            products: FragmentProducts::Reported,
            seed: None,
        };
        Ok(self
            .simplify_fragment_with_budget(fragment, &mut remaining, request)?
            .into_report())
    }

    pub fn simplify_function(
        &mut self,
        function: &mut Function,
    ) -> Result<FunctionSimplifyReport, SimplifyError> {
        self.simplify_function_with_summary(function, EffectSummaryConfig::raw(&[]))
    }

    /// Simplify a complete function and retain CFG-shaped before/after effect
    /// summaries for the caller's exact observable register universe.
    ///
    /// A function with an open-world indirect target (an indirect jump, call,
    /// or branch arm) has no CFG effect summary, so this fails with
    /// [`SimplifyError::FunctionSummary`]; use
    /// [`Self::simplify_function_unsummarized`] for it.
    pub fn simplify_function_with_summary(
        &mut self,
        function: &mut Function,
        summary: EffectSummaryConfig<'_>,
    ) -> Result<FunctionSimplifyReport, SimplifyError> {
        let seeds = prepare_function(function)?;
        let before_effects = function.cfg_effect_summary(summary)?;
        let (candidate, rewrite) = self.rewrite_function(function, summary, seeds)?;
        let after_effects = candidate.cfg_effect_summary(summary)?;
        *function = candidate;
        Ok(FunctionSimplifyReport {
            outcome: rewrite.outcome,
            stats: rewrite.stats,
            fragments_simplified: rewrite.fragments_simplified,
            mappings: rewrite.mappings,
            effects: SemanticsDelta {
                before: before_effects,
                after: after_effects,
            },
        })
    }

    /// Coalesce straight-line blocks, forward producer flag expressions into
    /// flag-consuming instructions (`jcc`/`cmov`/`setcc`/`b.cond`/`csel`),
    /// simplify fused flag formulas into direct integer comparisons, and drop
    /// dead flag writes permitted by `config`.
    ///
    /// The transform is transactional: if any stage fails, `function` is left
    /// untouched.
    pub fn fuse_flag_conditions(
        &mut self,
        function: &mut Function,
        arch: &architectura_core::ArchManifest,
        config: &crate::ir::FunctionOptimizeConfig,
    ) -> Result<FunctionRewriteReport, SimplifyError> {
        let mut candidate = function.clone();
        candidate.canonicalize_cfg()?;
        candidate.optimize_function(arch, config)?;
        let report = self.simplify_function_unsummarized(&mut candidate)?;
        candidate.optimize_function(arch, config)?;
        *function = candidate;
        Ok(report)
    }

    /// Simplify a complete function exactly as [`Self::simplify_function`]
    /// does, without the before/after CFG effect summaries. Unlike it, this
    /// accepts functions a summary cannot describe, such as those with an
    /// open-world indirect target: the rewrite itself never consults them.
    pub fn simplify_function_unsummarized(
        &mut self,
        function: &mut Function,
    ) -> Result<FunctionRewriteReport, SimplifyError> {
        let seeds = prepare_function(function)?;
        let (candidate, rewrite) =
            self.rewrite_function(function, EffectSummaryConfig::raw(&[]), seeds)?;
        *function = candidate;
        Ok(rewrite)
    }

    /// Rewrite a validated function's fragments into a committed candidate.
    /// `function` is the pre-transform snapshot and is left untouched.
    fn rewrite_function(
        &mut self,
        function: &Function,
        summary: EffectSummaryConfig<'_>,
        mut seeds: BTreeMap<(crate::ir::BlockId, usize), KnownBitsAnalysis>,
    ) -> Result<(Function, FunctionRewriteReport), SimplifyError> {
        let mut candidate = function.clone();
        let block_ids: Vec<_> = candidate.blocks().keys().copied().collect();
        let mut remaining = self.config.max_node_visits;
        let mut total = SimplifyStats::default();
        let mut outcome = SimplifyOutcome::Complete;
        let mut fragments_simplified = 0;
        let mut fragment_aliases = BTreeMap::new();

        for block_id in block_ids {
            if remaining == 0 {
                outcome = SimplifyOutcome::NodeVisitLimit;
                break;
            }
            let block = candidate
                .block_mut(block_id)
                .expect("block ID was collected from this function");

            // A Function terminator is outside its fragments. Seed those values
            // as liveness roots before any pure-node cleanup.
            let mut terminator_roots = Vec::new();
            block.terminator.rewrite_values(|value| {
                terminator_roots.push(value);
                value
            });
            for root in terminator_roots {
                if let Some(fragment) = block.fragments.get_mut(root.fragment)
                    && !fragment.external_roots.contains(&root.value)
                {
                    fragment.external_roots.push(root.value);
                }
            }

            let mut aliases = Vec::with_capacity(block.fragments.len());
            for (index, fragment) in block.fragments.iter_mut().enumerate() {
                if remaining == 0 {
                    outcome = SimplifyOutcome::NodeVisitLimit;
                    aliases.push(ValueAliases::default());
                    continue;
                }
                // Fragment-scoped facts, mappings, and effect summaries are all
                // rebuilt at CFG scope below; only the aliases are consumed here.
                let request = FragmentRequest {
                    summary,
                    products: FragmentProducts::Suppressed,
                    seed: seeds.remove(&(block_id, index)),
                };
                let output =
                    self.simplify_fragment_with_budget(fragment, &mut remaining, request)?;
                outcome = outcome.combine(output.outcome);
                total.merge(&output.stats);
                aliases.push(output.aliases);
                fragments_simplified += 1;
            }
            for (fragment, aliases) in aliases.iter().cloned().enumerate() {
                fragment_aliases.insert((block_id, fragment), aliases);
            }
        }

        candidate.rewrite_outer_value_references(|site| {
            fragment_aliases
                .get(&(site.block, site.fragment))
                .map_or(site.value, |aliases| aliases.resolve(site.value))
        })?;
        candidate.mark_complete()?;
        let mappings = finish_function_mappings(function, &candidate, &fragment_aliases);
        Ok((
            candidate,
            FunctionRewriteReport {
                outcome,
                stats: total,
                fragments_simplified,
                mappings,
            },
        ))
    }

    fn simplify_fragment_with_budget(
        &mut self,
        fragment: &mut Fragment,
        remaining: &mut usize,
        request: FragmentRequest<'_>,
    ) -> Result<FragmentSimplifyOutput, SimplifyError> {
        let FragmentRequest {
            summary,
            products,
            seed,
        } = request;
        ensure_fragment_transform_allowed(fragment)?;
        // A function request comes from `prepare_function`, which validated the
        // whole function and with it this fragment.
        if seed.is_none() {
            fragment.validate()?;
        }
        let (before_effects, mapping_snapshot) = match products {
            FragmentProducts::Reported => (
                Some(fragment.effect_summary(summary)?),
                Some(FragmentMappingSnapshot::capture(fragment)),
            ),
            FragmentProducts::Suppressed => (None, None),
        };
        let mut candidate = fragment.clone();
        let mut total_aliases = ValueAliases::default();
        let mut stats = SimplifyStats::default();
        let mut outcome = SimplifyOutcome::IterationLimit;
        let max_iterations = self.config.max_iterations;

        if max_iterations == 0 {
            return Ok(FragmentSimplifyOutput {
                outcome,
                stats,
                products: fragment_report_products(
                    &candidate,
                    &total_aliases,
                    summary,
                    before_effects,
                    mapping_snapshot.as_ref(),
                )?,
                aliases: total_aliases,
            });
        }

        // A zero node-visit budget is a true no-op. In particular, do not run
        // the otherwise unbudgeted pure-DCE cleanup: a caller constructing an
        // outer CFG may not have installed all future function roots yet.
        if *remaining == 0 {
            stats.rules.record_budget_frontier(&self.config);
            return Ok(FragmentSimplifyOutput {
                outcome: SimplifyOutcome::NodeVisitLimit,
                stats,
                products: fragment_report_products(
                    &candidate,
                    &total_aliases,
                    summary,
                    before_effects,
                    mapping_snapshot.as_ref(),
                )?,
                aliases: total_aliases,
            });
        }

        let mut analysis = match seed {
            Some(analysis) => analysis,
            None => analyze_known_bits_validated(&candidate)?,
        };
        let definitions = definition_indices(&candidate);
        let mut users = value_user_indices(&candidate);
        // The value is a dependency wave, while the key keeps processing
        // deterministic in stable node order. A changed producer promotes an
        // already-pending user to the next wave instead of visiting both its
        // stale and current forms.
        let mut pending: BTreeMap<usize, usize> =
            (0..candidate.nodes.len()).map(|index| (index, 1)).collect();
        let mut retired = BTreeSet::new();
        let mut budget_hit = false;
        let mut iteration_hit = false;
        let mut last_action_wave = 0;

        while let Some((index, wave)) = pending.pop_first() {
            if retired.contains(&index) {
                continue;
            }
            if wave > max_iterations {
                iteration_hit = true;
                continue;
            }
            if *remaining == 0 {
                budget_hit = true;
                stats.rules.record_budget_frontier(&self.config);
                break;
            }

            *remaining -= 1;
            stats.nodes_visited += 1;
            stats.iterations = stats.iterations.max(wave);

            // Inputs may have been redirected since this node was first
            // queued. Refresh only its outputs and wake transitive users only
            // when their known-bit/definedness inputs actually changed.
            let changed = analysis.recompute_node(&candidate, &candidate.nodes[index]);
            for output in changed {
                schedule_users(
                    &users,
                    output,
                    wave.saturating_add(1),
                    &retired,
                    &mut pending,
                );
            }

            let node = &candidate.nodes[index];
            let action = choose_rewrite(node, &candidate, &analysis, &definitions, &self.config)
                .filter(|action| rewrite_preserves_pc_provenance(action, index, &candidate));
            let candidates = candidate_rules(node, &self.config);
            let (choice_sensitive, potentially_invalid) = rule_dependency_flags(node, &analysis);
            stats.rules.record_consideration(
                &candidates,
                action.as_ref().map(|action| action.rule),
                choice_sensitive,
                potentially_invalid,
            );

            let Some(action) = action else {
                continue;
            };
            last_action_wave = last_action_wave.max(wave);

            match action.kind {
                ActionKind::Alias { dst, source } => {
                    let source = total_aliases.resolve(source);
                    debug_assert_ne!(dst, source);
                    debug_assert!(candidate.nodes[index].is_removable_pure());

                    let representative_index = definitions
                        .get(&source)
                        .copied()
                        .expect("an alias source has a validated producer");
                    let representative_event = candidate
                        .node_id(representative_index)
                        .expect("a validated producer has a stable event identity");
                    let retired_event = candidate
                        .node_id(index)
                        .expect("a validated node has a stable event identity");
                    let retired_origin = candidate
                        .event_origin(retired_event)
                        .expect("a validated retired event has an origin");
                    candidate.derive_event_origin(
                        representative_event,
                        "simplify-alias",
                        &[retired_origin],
                    )?;

                    total_aliases.insert(dst, source);
                    stats.nodes_aliased += 1;
                    retired.insert(index);

                    // A retired pure definition no longer participates in the
                    // incremental dependency graph, even when DCE is disabled.
                    for input in candidate.nodes[index].inputs() {
                        users[input.0 as usize].remove(&index);
                    }

                    let affected = users[dst.0 as usize].iter().copied().collect::<Vec<_>>();
                    for user in affected {
                        if retired.contains(&user) {
                            continue;
                        }
                        if rewrite_node_aliases(&mut candidate, user, &total_aliases, &mut users)? {
                            schedule_node(&mut pending, user, wave.saturating_add(1));
                        }
                    }
                    users[dst.0 as usize].clear();
                }
                ActionKind::Replace(node) => {
                    let mut replacement = *node;
                    replacement.rewrite_inputs(|value| total_aliases.resolve(value));
                    let old_inputs = candidate.nodes[index].inputs();
                    let new_inputs = replacement.inputs();
                    update_user_edges(index, &old_inputs, &new_inputs, &mut users);

                    let event = candidate
                        .node_id(index)
                        .expect("a validated node has a stable event identity");
                    candidate.nodes[index] = replacement;
                    candidate.derive_event_origin(event, "simplify-replacement", &[])?;
                    stats.nodes_replaced += 1;

                    analysis.recompute_node(&candidate, &candidate.nodes[index]);
                    for output in candidate.nodes[index].outputs() {
                        schedule_users(
                            &users,
                            output,
                            wave.saturating_add(1),
                            &retired,
                            &mut pending,
                        );
                    }
                    // Reconsider the replacement itself: several local rules
                    // can intentionally expose a second canonical form.
                    schedule_node(&mut pending, index, wave.saturating_add(1));
                }
            }
        }

        if !total_aliases.is_empty() {
            rewrite_fragment_boundaries(&mut candidate, &total_aliases)?;
        }

        if self.config.eliminate_dead_pure {
            let cleanup = candidate.optimize(OptimizeConfig {
                fold_constants: false,
                simplify_identities: false,
                eliminate_dead_pure: true,
                simplify_false_predicates: false,
                canonicalize_expressions: false,
                eliminate_common_subexpressions: false,
            })?;
            stats.dead_nodes_eliminated += cleanup.dead_nodes_eliminated;
        } else {
            candidate.validate()?;
        }

        outcome = if budget_hit {
            SimplifyOutcome::NodeVisitLimit
        } else if iteration_hit {
            SimplifyOutcome::IterationLimit
        } else {
            // Alias retirement can prove quiescence without rescanning the
            // retired node. Retain the historical interpretation of this
            // counter by accounting for that empty logical wave.
            if last_action_wave == stats.iterations && last_action_wave != 0 {
                stats.iterations = stats.iterations.saturating_add(1);
            }
            SimplifyOutcome::Complete
        };

        let products = fragment_report_products(
            &candidate,
            &total_aliases,
            summary,
            before_effects,
            mapping_snapshot.as_ref(),
        )?;
        *fragment = candidate;
        Ok(FragmentSimplifyOutput {
            outcome,
            stats,
            aliases: total_aliases,
            products,
        })
    }
}

pub fn simplify_fragment(fragment: &mut Fragment) -> Result<SimplifyReport, SimplifyError> {
    SimplifyContext::default().simplify_fragment(fragment)
}

pub fn simplify_function(function: &mut Function) -> Result<FunctionSimplifyReport, SimplifyError> {
    SimplifyContext::default().simplify_function(function)
}

pub fn simplify_fragment_with_summary(
    fragment: &mut Fragment,
    summary: EffectSummaryConfig<'_>,
) -> Result<SimplifyReport, SimplifyError> {
    SimplifyContext::default().simplify_fragment_with_summary(fragment, summary)
}

pub fn simplify_function_with_summary(
    function: &mut Function,
    summary: EffectSummaryConfig<'_>,
) -> Result<FunctionSimplifyReport, SimplifyError> {
    SimplifyContext::default().simplify_function_with_summary(function, summary)
}

/// [`SimplifyContext::simplify_function_unsummarized`] with the default
/// configuration.
pub fn simplify_function_unsummarized(
    function: &mut Function,
) -> Result<FunctionRewriteReport, SimplifyError> {
    SimplifyContext::default().simplify_function_unsummarized(function)
}

/// [`SimplifyContext::fuse_flag_conditions`] with the default simplifier
/// configuration.
pub fn fuse_flag_conditions(
    function: &mut Function,
    arch: &architectura_core::ArchManifest,
    config: &crate::ir::FunctionOptimizeConfig,
) -> Result<FunctionRewriteReport, SimplifyError> {
    SimplifyContext::default().fuse_flag_conditions(function, arch, config)
}

/// Validate a function for simplification and compute the known-bits seed of
/// each fragment.
fn prepare_function(
    function: &Function,
) -> Result<BTreeMap<(crate::ir::BlockId, usize), KnownBitsAnalysis>, SimplifyError> {
    // Validate the entire input before applying a global budget. Otherwise an
    // invalid-width fragment after the budget frontier could escape the
    // stronger validation performed by `analyze_known_bits`.
    function.validate()?;
    ensure_function_transform_allowed(function)?;
    // The per-fragment driver consumes these analyses verbatim: the only
    // mutation between here and the rewrite is the terminator-derived
    // `external_roots` seeding, which known bits do not observe.
    let mut seeds = BTreeMap::new();
    for (&block_id, block) in function.blocks() {
        for (index, fragment) in block.fragments.iter().enumerate() {
            seeds.insert((block_id, index), analyze_known_bits_validated(fragment)?);
        }
    }
    Ok(seeds)
}

/// Which report products one budgeted fragment request actually consumes.
///
/// The function path derives known-bit facts, identity mappings, and effect
/// summaries at CFG scope from the committed candidate, and discards the
/// fragment-scoped copies. Producing them per fragment is duplicated work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FragmentProducts {
    /// Everything a [`SimplifyReport`] publishes.
    Reported,
    /// Only the outcome, statistics, and value aliases.
    Suppressed,
}

/// Caller-supplied policy for one budgeted fragment rewrite.
struct FragmentRequest<'a> {
    summary: EffectSummaryConfig<'a>,
    products: FragmentProducts,
    /// Known-bit facts already computed for byte-identical fragment content,
    /// consumed as the incremental driver's seed instead of a second analysis.
    /// A seed is only computed for content its containing function validated
    /// (seeding terminator-referenced values as roots keeps it valid), so its
    /// presence also stands in for the driver's entry validation.
    seed: Option<KnownBitsAnalysis>,
}

/// The [`SimplifyReport`] halves that [`FragmentProducts::Suppressed`] elides.
struct FragmentReportProducts {
    facts: KnownBitsAnalysis,
    mappings: FragmentTransformMappings,
    effects: SemanticsDelta<EffectSummary>,
}

/// Committed result of one budgeted fragment rewrite.
struct FragmentSimplifyOutput {
    outcome: SimplifyOutcome,
    stats: SimplifyStats,
    aliases: ValueAliases,
    /// Present exactly when the request asked for [`FragmentProducts::Reported`].
    products: Option<FragmentReportProducts>,
}

impl FragmentSimplifyOutput {
    fn into_report(self) -> SimplifyReport {
        let products = self
            .products
            .expect("a reported request retains its fragment products");
        SimplifyReport {
            outcome: self.outcome,
            stats: self.stats,
            aliases: self.aliases,
            facts: products.facts,
            mappings: products.mappings,
            effects: products.effects,
        }
    }
}

/// Materialize the reported halves for a committed candidate.
///
/// The pre-transform effect summary and mapping snapshot are captured together
/// and therefore both absent for a suppressed request; that pairing is what
/// selects between the two modes here.
fn fragment_report_products(
    candidate: &Fragment,
    aliases: &ValueAliases,
    summary: EffectSummaryConfig<'_>,
    before_effects: Option<EffectSummary>,
    snapshot: Option<&FragmentMappingSnapshot>,
) -> Result<Option<FragmentReportProducts>, SimplifyError> {
    let (Some(before), Some(snapshot)) = (before_effects, snapshot) else {
        return Ok(None);
    };
    Ok(Some(FragmentReportProducts {
        // The candidate is the validated input or a validated rewrite of it.
        facts: analyze_known_bits_validated(candidate)?,
        mappings: snapshot.finish(candidate, aliases),
        effects: SemanticsDelta {
            before,
            after: candidate.effect_summary(summary)?,
        },
    }))
}

#[derive(Clone, Debug)]
struct FragmentMappingEvent {
    event: EventId,
    origin: OriginId,
    outputs: Vec<ValueId>,
    removable_pure: bool,
}

#[derive(Clone, Debug)]
struct FragmentMappingSnapshot {
    events: Vec<FragmentMappingEvent>,
}

impl FragmentMappingSnapshot {
    fn capture(fragment: &Fragment) -> Self {
        let events = fragment
            .events()
            .map(|event| {
                let (outputs, removable_pure) = match event.operation {
                    EventOperation::Node(node) => {
                        (node.outputs().into_vec(), node.is_removable_pure())
                    }
                    EventOperation::Terminal(_) => (Vec::new(), false),
                };
                FragmentMappingEvent {
                    event: event.identity.id,
                    origin: event.origin,
                    outputs,
                    removable_pure,
                }
            })
            .collect();
        Self { events }
    }

    /// Resolve every captured identity against the committed fragment.
    ///
    /// The three survivorship questions asked here — does the event still
    /// exist, what is its current origin, and which event now defines a value —
    /// are answered from two indices built once. Asking the fragment directly
    /// rescans its node list per captured event and per output value.
    fn finish(&self, result: &Fragment, aliases: &ValueAliases) -> FragmentTransformMappings {
        let mut live_events: HashSet<EventId> = HashSet::with_capacity(result.nodes.len() + 1);
        let mut producers: HashMap<ValueId, EventId> = HashMap::new();
        for (event, node) in result.nodes_with_ids() {
            live_events.insert(event);
            for output in node.outputs() {
                // Retain the first definition, matching a forward scan.
                producers.entry(output).or_insert(event);
            }
        }
        // The terminal control event is never a node but always resolves.
        live_events.insert(EventId::TERMINAL);
        let origins = result.recorded_event_origins();

        let mut mappings = FragmentTransformMappings::default();
        for item in &self.events {
            let new_event = if live_events.contains(&item.event) {
                Some(item.event)
            } else {
                item.outputs
                    .iter()
                    .find_map(|value| producers.get(&aliases.resolve(*value)).copied())
            };
            // Every resolved identity is live by construction, so the recorded
            // origin is exactly what `Fragment::event_origin` would return.
            let new_origin = new_event.and_then(|event| origins.get(&event).copied());
            mappings.events.push(FragmentEventMapping {
                old: item.event,
                new: new_event,
            });
            mappings.origins.push(FragmentOriginMapping {
                old_event: item.event,
                old_origin: item.origin,
                new_event,
                new_origin,
            });
            for old in &item.outputs {
                let resolved = aliases.resolve(*old);
                let new = producers.contains_key(&resolved).then_some(resolved);
                mappings
                    .values
                    .push(FragmentValueMapping { old: *old, new });
            }
        }
        mappings
    }
}

fn finish_function_mappings(
    source: &Function,
    result: &Function,
    aliases: &BTreeMap<(crate::ir::BlockId, usize), ValueAliases>,
) -> FunctionTransformMappings {
    let mut flat = FunctionTransformMappings::default();
    let mut deleted_pure = Vec::new();
    for (&block, source_block) in source.blocks() {
        let result_block = result
            .block(block)
            .expect("simplification does not add or remove CFG blocks");
        for (fragment_index, source_fragment) in source_block.fragments.iter().enumerate() {
            let result_fragment = &result_block.fragments[fragment_index];
            let local_aliases = aliases
                .get(&(block, fragment_index))
                .cloned()
                .unwrap_or_default();
            let snapshot = FragmentMappingSnapshot::capture(source_fragment);
            let local = snapshot.finish(result_fragment, &local_aliases);

            flat.values.extend(
                local
                    .values
                    .into_iter()
                    .map(|mapping| FunctionValueMapping {
                        old: FunctionValueSite {
                            block,
                            fragment: fragment_index,
                            value: mapping.old,
                        },
                        new: mapping.new.map(|value| FunctionValueSite {
                            block,
                            fragment: fragment_index,
                            value,
                        }),
                    }),
            );
            flat.events
                .extend(local.events.iter().map(|mapping| FunctionEventMapping {
                    old: EventSite {
                        block,
                        fragment: fragment_index,
                        event: mapping.old,
                    },
                    new: mapping.new.map(|event| EventSite {
                        block,
                        fragment: fragment_index,
                        event,
                    }),
                }));
            flat.origins.extend(
                local
                    .origins
                    .into_iter()
                    .map(|mapping| FunctionOriginMapping {
                        old_event: EventSite {
                            block,
                            fragment: fragment_index,
                            event: mapping.old_event,
                        },
                        old_origin: mapping.old_origin,
                        new_event: mapping.new_event.map(|event| EventSite {
                            block,
                            fragment: fragment_index,
                            event,
                        }),
                        new_origin: mapping.new_origin,
                    }),
            );

            for (item, mapping) in snapshot.events.iter().zip(local.events.iter()) {
                if item.removable_pure && mapping.new.is_none() {
                    deleted_pure.push(FunctionDeletedPureMapping {
                        source_event: EventSite {
                            block,
                            fragment: fragment_index,
                            event: item.event,
                        },
                        source_values: item
                            .outputs
                            .iter()
                            .map(|value| FunctionValueSite {
                                block,
                                fragment: fragment_index,
                                value: *value,
                            })
                            .collect(),
                    });
                }
            }
        }
    }

    let mut mappings = FunctionTransformMappings::default();
    mappings.append_stage(
        0,
        0,
        FunctionTransformPass::DirectedSimplify,
        deleted_pure,
        flat,
    );
    mappings
}

fn ensure_fragment_transform_allowed(fragment: &Fragment) -> Result<(), SimplifyError> {
    if fragment
        .incompleteness()
        .state()
        .blocks_destructive_transforms()
    {
        return Err(ValidationError::IncompleteFragment(fragment.incompleteness().state()).into());
    }
    if fragment.observation_set().has_bindings() {
        return Err(ValidationError::ObservationBoundFragment.into());
    }
    Ok(())
}

fn ensure_function_transform_allowed(function: &Function) -> Result<(), SimplifyError> {
    if function.completion() != Completion::Complete {
        return Err(FunctionError::IncompleteFunction.into());
    }
    for (&block, body) in function.blocks() {
        if let Some(fragment) = body
            .fragments
            .iter()
            .position(|fragment| fragment.observation_set().has_bindings())
        {
            return Err(FunctionError::ObservationBoundFragment { block, fragment }.into());
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "x86"))]
fn producer_event(fragment: &Fragment, value: ValueId) -> Option<EventId> {
    fragment
        .nodes_with_ids()
        .find_map(|(event, node)| node.outputs().contains(&value).then_some(event))
}

#[derive(Clone, Debug)]
struct Action {
    rule: RuleId,
    kind: ActionKind,
}

#[derive(Clone, Debug)]
enum ActionKind {
    Alias { dst: ValueId, source: ValueId },
    Replace(Box<Node>),
}

fn rewrite_preserves_pc_provenance(
    action: &Action,
    node_index: usize,
    fragment: &Fragment,
) -> bool {
    match &action.kind {
        ActionKind::Alias { source, .. } => {
            let event_has_pc_provenance = fragment
                .node_id(node_index)
                .and_then(|event| fragment.event_origin(event))
                .is_some_and(|origin| origin_contains_pc_derived_constant(fragment, origin));
            !event_has_pc_provenance
                && !value_contains_pc_derived_constant(fragment, *source)
                && !(matches!(
                    action.rule,
                    RuleId::SameOperand | RuleId::SelectSameArms | RuleId::InsertExtractedLane
                ) && fragment.nodes[node_index].inputs().iter().any(|input| {
                    *input != *source && value_contains_pc_derived_constant(fragment, *input)
                }))
        }
        ActionKind::Replace(replacement)
            if matches!(
                replacement.as_ref(),
                Node::Const { .. } | Node::WideConst { .. }
            ) =>
        {
            !fragment.nodes[node_index]
                .inputs()
                .into_iter()
                .any(|value| value_contains_pc_derived_constant(fragment, value))
        }
        ActionKind::Replace(replacement)
            if matches!(
                action.rule,
                RuleId::FlagConditionFusion | RuleId::CompareInversion
            ) =>
        {
            let kept = replacement.inputs();
            !fragment.nodes[node_index]
                .inputs()
                .into_iter()
                .any(|value| {
                    !kept.contains(&value) && value_contains_pc_derived_constant(fragment, value)
                })
        }
        ActionKind::Replace(_) => true,
    }
}

fn value_contains_pc_derived_constant(fragment: &Fragment, value: ValueId) -> bool {
    fn visit(fragment: &Fragment, value: ValueId, seen: &mut BTreeSet<ValueId>) -> bool {
        if !seen.insert(value) {
            return false;
        }
        if fragment
            .value_origin(value)
            .is_some_and(|origin| origin_contains_pc_derived_constant(fragment, origin))
        {
            return true;
        }
        fragment
            .nodes
            .iter()
            .find(|node| node.outputs().contains(&value))
            .is_some_and(|node| {
                node.inputs()
                    .into_iter()
                    .any(|input| visit(fragment, input, seen))
            })
    }

    visit(fragment, value, &mut BTreeSet::new())
}

fn origin_contains_pc_derived_constant(fragment: &Fragment, root: OriginId) -> bool {
    let mut pending = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(origin) = pending.pop() {
        if !visited.insert(origin) {
            continue;
        }
        let Some(node) = fragment.origin_graph().node(origin) else {
            return true;
        };
        match &node.kind {
            OriginNodeKind::SemanticSite { site } if site.pc_derived_constant().is_some() => {
                return true;
            }
            OriginNodeKind::Truncated { .. } => return true,
            _ => pending.extend(node.parents.iter().copied()),
        }
    }
    false
}

fn alias(rule: RuleId, dst: ValueId, source: ValueId) -> Option<Action> {
    Some(Action {
        rule,
        kind: ActionKind::Alias { dst, source },
    })
}

fn replace(rule: RuleId, node: Node) -> Option<Action> {
    Some(Action {
        rule,
        kind: ActionKind::Replace(Box::new(node)),
    })
}

fn push_rule(rules: &mut Vec<RuleId>, rule: RuleId) {
    if !rules.contains(&rule) {
        rules.push(rule);
    }
}

fn enabled_rules(config: &SimplifyConfig) -> Vec<RuleId> {
    let mut rules = Vec::new();
    if config.fold_constants {
        push_rule(&mut rules, RuleId::ConstantFold);
    }
    if config.simplify_identities {
        for rule in [
            RuleId::AddZero,
            RuleId::SubZero,
            RuleId::MulOne,
            RuleId::MulZero,
            RuleId::BitwiseIdentity,
            RuleId::BitwiseAnnihilator,
            RuleId::SameOperand,
            RuleId::RepeatedRegisterRead,
            RuleId::ShiftZero,
            RuleId::DivideOne,
            RuleId::RemainderOne,
            RuleId::ConvertNoop,
            RuleId::SelectConstant,
            RuleId::SelectSameArms,
            RuleId::CompareSameOperand,
            RuleId::BooleanCompare,
        ] {
            push_rule(&mut rules, rule);
        }
    }
    if config.use_known_bits {
        push_rule(&mut rules, RuleId::KnownMaskRedundant);
        push_rule(&mut rules, RuleId::KnownConstantResult);
    }
    if config.simplify_structural {
        for rule in [
            RuleId::DoubleUnary,
            RuleId::CompareInversion,
            RuleId::CompareCanonicalOrder,
            RuleId::SelectToMask,
            RuleId::ConvertNoop,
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
        ] {
            push_rule(&mut rules, rule);
        }
    }
    rules
}

/// Rules whose top-level node shape is relevant. This is deliberately broader
/// than a proof match: failure after this point is a meaningful safe decline.
fn candidate_rules(node: &Node, config: &SimplifyConfig) -> Vec<RuleId> {
    let mut rules = Vec::new();
    if config.simplify_identities {
        match node {
            Node::ReadReg { .. } => push_rule(&mut rules, RuleId::RepeatedRegisterRead),
            Node::BinOp { op, .. } => match op {
                BinOp::Add | BinOp::AddSatS | BinOp::AddSatU => {
                    push_rule(&mut rules, RuleId::AddZero);
                }
                BinOp::Sub | BinOp::SubSatS | BinOp::SubSatU => {
                    push_rule(&mut rules, RuleId::SubZero);
                    push_rule(&mut rules, RuleId::SameOperand);
                }
                BinOp::Mul | BinOp::MulWideU | BinOp::MulWideS => {
                    push_rule(&mut rules, RuleId::MulOne);
                    push_rule(&mut rules, RuleId::MulZero);
                }
                BinOp::And | BinOp::Or | BinOp::AndNot | BinOp::OrNot | BinOp::Xnor => {
                    push_rule(&mut rules, RuleId::BitwiseIdentity);
                    push_rule(&mut rules, RuleId::BitwiseAnnihilator);
                    push_rule(&mut rules, RuleId::SameOperand);
                }
                BinOp::UMin | BinOp::UMax | BinOp::SMin | BinOp::SMax => {
                    push_rule(&mut rules, RuleId::SameOperand)
                }
                BinOp::Xor => {
                    push_rule(&mut rules, RuleId::BitwiseIdentity);
                    push_rule(&mut rules, RuleId::SameOperand);
                }
                BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror => {
                    push_rule(&mut rules, RuleId::ShiftZero);
                }
                BinOp::UDiv | BinOp::SDiv => push_rule(&mut rules, RuleId::DivideOne),
                BinOp::URem | BinOp::SRem => push_rule(&mut rules, RuleId::RemainderOne),
                _ => {}
            },
            Node::Convert { .. } => push_rule(&mut rules, RuleId::ConvertNoop),
            Node::Select { .. } => {
                push_rule(&mut rules, RuleId::SelectConstant);
                push_rule(&mut rules, RuleId::SelectSameArms);
            }
            Node::Compare { op, .. } => {
                push_rule(&mut rules, RuleId::CompareSameOperand);
                if matches!(op, CmpOp::Eq | CmpOp::Ne) {
                    push_rule(&mut rules, RuleId::BooleanCompare);
                }
            }
            _ => {}
        }
    }
    if config.use_known_bits
        && matches!(
            node,
            Node::BinOp {
                op: BinOp::And | BinOp::Or,
                ..
            }
        )
    {
        push_rule(&mut rules, RuleId::KnownMaskRedundant);
    }
    if config.use_known_bits
        && matches!(
            node,
            Node::BinOp { .. }
                | Node::UnOp { .. }
                | Node::Compare { .. }
                | Node::Convert { .. }
                | Node::Select { .. }
                | Node::ExtractElement { .. }
                | Node::InsertElement { .. }
        )
    {
        push_rule(&mut rules, RuleId::KnownConstantResult);
    }
    if config.simplify_structural {
        match node {
            Node::BinOp { op, .. } => match op {
                BinOp::Add | BinOp::Sub => {
                    push_rule(&mut rules, RuleId::AffineCancellation);
                    push_rule(&mut rules, RuleId::NegatedArithmetic);
                }
                BinOp::Mul => push_rule(&mut rules, RuleId::NegatedArithmetic),
                BinOp::And | BinOp::Or | BinOp::Xor | BinOp::Xnor => {
                    push_rule(&mut rules, RuleId::ComplementaryBitwise);
                    if matches!(op, BinOp::Xor) {
                        push_rule(&mut rules, RuleId::CompareInversion);
                        push_rule(&mut rules, RuleId::FlagConditionFusion);
                    } else if matches!(op, BinOp::Or | BinOp::And) {
                        push_rule(&mut rules, RuleId::FlagConditionFusion);
                    }
                }
                BinOp::Rol | BinOp::Ror => push_rule(&mut rules, RuleId::RotateInverse),
                _ => {}
            },
            Node::UnOp { op, .. } => {
                push_rule(&mut rules, RuleId::DoubleUnary);
                if matches!(op, UnOp::Not) {
                    push_rule(&mut rules, RuleId::CompareInversion);
                }
            }
            Node::Convert { .. } => {
                push_rule(&mut rules, RuleId::ConvertNoop);
                push_rule(&mut rules, RuleId::ConversionChain);
            }
            Node::Compare { .. } => {
                push_rule(&mut rules, RuleId::CompareCanonicalOrder);
                push_rule(&mut rules, RuleId::FlagConditionFusion);
            }
            Node::Select { .. } => push_rule(&mut rules, RuleId::SelectToMask),
            Node::ExtractElement { .. } => {
                push_rule(&mut rules, RuleId::ExtractInsertedLane);
                push_rule(&mut rules, RuleId::ExtractDisjointLane);
            }
            Node::InsertElement { .. } => {
                push_rule(&mut rules, RuleId::InsertExtractedLane);
                push_rule(&mut rules, RuleId::OverwriteInsertedLane);
            }
            _ => {}
        }
    }
    if config.fold_constants
        && matches!(
            node,
            Node::BinOp { .. }
                | Node::UnOp { .. }
                | Node::Compare { .. }
                | Node::Convert { .. }
                | Node::Select { .. }
                | Node::ExtractElement { .. }
                | Node::InsertElement { .. }
        )
    {
        push_rule(&mut rules, RuleId::ConstantFold);
    }
    rules
}

fn rule_dependency_flags(node: &Node, analysis: &KnownBitsAnalysis) -> (bool, bool) {
    node.inputs()
        .into_iter()
        .chain(node.outputs())
        .filter_map(|value| analysis.get(value))
        .fold((false, false), |(choice, invalid), facts| {
            (
                choice || facts.choice_dependent,
                invalid || facts.may_be_invalid,
            )
        })
}

/// Check the earlier inserts of a packed result built from lane zero up.
fn copies_lane_prefix<'a>(
    mut vector: ValueId,
    source: ValueId,
    lanes: u32,
    bits: u16,
    definition: impl Fn(ValueId) -> Option<&'a Node>,
) -> bool {
    for expected in (0..lanes).rev() {
        let Some(Node::InsertElement {
            vector: base,
            element,
            lane,
            ..
        }) = definition(vector)
        else {
            return false;
        };
        if *lane != expected
            || !matches!(definition(*element),
            Some(Node::ExtractElement { vector, lane, element_bits, .. })
                if *vector == source && *lane == expected && *element_bits == bits)
        {
            return false;
        }
        vector = *base;
    }
    true
}

fn lane_bit_range(lane: u32, element_bits: u16) -> Option<(u32, u32)> {
    let start = lane.checked_mul(u32::from(element_bits))?;
    let end = start.checked_add(u32::from(element_bits))?;
    (element_bits != 0).then_some((start, end))
}

fn ranges_disjoint(left: (u32, u32), right: (u32, u32)) -> bool {
    left.1 <= right.0 || right.1 <= left.0
}

fn choose_rewrite(
    node: &Node,
    fragment: &Fragment,
    analysis: &KnownBitsAnalysis,
    definitions: &HashMap<ValueId, usize>,
    config: &SimplifyConfig,
) -> Option<Action> {
    let facts = |value| analysis.get(value);
    let constant = |value| facts(value)?.known.constant_limbs().map(<[u64]>::to_vec);
    let is_zero = |value| facts(value).is_some_and(|facts| facts.known.is_zero());
    let is_one = |value| {
        constant(value).is_some_and(|limbs| {
            limbs.first().copied() == Some(1) && limbs.iter().skip(1).all(|limb| *limb == 0)
        })
    };
    let is_all = |value| facts(value).is_some_and(|facts| facts.known.is_all_ones());
    let stable = |value| facts(value).is_some_and(|facts| !facts.may_be_invalid);

    if config.simplify_identities {
        match node {
            Node::ReadReg { dst, .. } if analysis.representative(*dst) != *dst => {
                return alias(
                    RuleId::RepeatedRegisterRead,
                    *dst,
                    analysis.representative(*dst),
                );
            }
            Node::BinOp {
                dst,
                op,
                a,
                b,
                bits,
            } => {
                match op {
                    BinOp::Add | BinOp::AddSatS | BinOp::AddSatU if is_zero(*b) && stable(*b) => {
                        return alias(RuleId::AddZero, *dst, *a);
                    }
                    BinOp::Add | BinOp::AddSatS | BinOp::AddSatU if is_zero(*a) && stable(*a) => {
                        return alias(RuleId::AddZero, *dst, *b);
                    }
                    BinOp::Sub | BinOp::SubSatS | BinOp::SubSatU if is_zero(*b) && stable(*b) => {
                        return alias(RuleId::SubZero, *dst, *a);
                    }
                    BinOp::Mul if is_one(*b) && stable(*b) => {
                        return alias(RuleId::MulOne, *dst, *a);
                    }
                    BinOp::Mul if is_one(*a) && stable(*a) => {
                        return alias(RuleId::MulOne, *dst, *b);
                    }
                    BinOp::Mul | BinOp::MulWideU | BinOp::MulWideS
                        if is_zero(*b) && stable(*a) && stable(*b) =>
                    {
                        return constant_replacement(
                            RuleId::MulZero,
                            *dst,
                            fragment.bits(*dst)?,
                            &[0],
                        );
                    }
                    BinOp::Mul | BinOp::MulWideU | BinOp::MulWideS
                        if is_zero(*a) && stable(*a) && stable(*b) =>
                    {
                        return constant_replacement(
                            RuleId::MulZero,
                            *dst,
                            fragment.bits(*dst)?,
                            &[0],
                        );
                    }
                    BinOp::And if is_all(*b) && stable(*b) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *a);
                    }
                    BinOp::And if is_all(*a) && stable(*a) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *b);
                    }
                    BinOp::Or | BinOp::Xor if is_zero(*b) && stable(*b) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *a);
                    }
                    BinOp::Or | BinOp::Xor if is_zero(*a) && stable(*a) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *b);
                    }
                    BinOp::AndNot if is_zero(*b) && stable(*b) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *a);
                    }
                    BinOp::OrNot if is_all(*b) && stable(*b) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *a);
                    }
                    BinOp::Xnor if is_all(*b) && stable(*b) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *a);
                    }
                    BinOp::Xnor if is_all(*a) && stable(*a) => {
                        return alias(RuleId::BitwiseIdentity, *dst, *b);
                    }
                    BinOp::And if is_zero(*a) && stable(*a) && stable(*b) => {
                        return constant_replacement(
                            RuleId::BitwiseAnnihilator,
                            *dst,
                            fragment.bits(*dst)?,
                            &[0],
                        );
                    }
                    BinOp::And if is_zero(*b) && stable(*a) && stable(*b) => {
                        return constant_replacement(
                            RuleId::BitwiseAnnihilator,
                            *dst,
                            fragment.bits(*dst)?,
                            &[0],
                        );
                    }
                    BinOp::Or if is_all(*a) && stable(*a) && stable(*b) => {
                        return all_ones_replacement(
                            RuleId::BitwiseAnnihilator,
                            *dst,
                            fragment.bits(*dst)?,
                        );
                    }
                    BinOp::Or if is_all(*b) && stable(*a) && stable(*b) => {
                        return all_ones_replacement(
                            RuleId::BitwiseAnnihilator,
                            *dst,
                            fragment.bits(*dst)?,
                        );
                    }
                    BinOp::AndNot if is_zero(*a) && stable(*a) && stable(*b) => {
                        return constant_replacement(
                            RuleId::BitwiseAnnihilator,
                            *dst,
                            fragment.bits(*dst)?,
                            &[0],
                        );
                    }
                    BinOp::OrNot if is_zero(*b) && stable(*a) && stable(*b) => {
                        return all_ones_replacement(
                            RuleId::BitwiseAnnihilator,
                            *dst,
                            fragment.bits(*dst)?,
                        );
                    }
                    BinOp::Shl | BinOp::LShr | BinOp::AShr | BinOp::Rol | BinOp::Ror
                        if is_zero(*b) && stable(*b) =>
                    {
                        return alias(RuleId::ShiftZero, *dst, *a);
                    }
                    BinOp::UDiv if is_one(*b) && stable(*b) => {
                        return alias(RuleId::DivideOne, *dst, *a);
                    }
                    BinOp::SDiv if *bits > 1 && is_one(*b) && stable(*b) => {
                        return alias(RuleId::DivideOne, *dst, *a);
                    }
                    BinOp::URem if is_one(*b) && stable(*a) && stable(*b) => {
                        return constant_replacement(
                            RuleId::RemainderOne,
                            *dst,
                            fragment.bits(*dst)?,
                            &[0],
                        );
                    }
                    BinOp::SRem if *bits > 1 && is_one(*b) && stable(*a) && stable(*b) => {
                        return constant_replacement(
                            RuleId::RemainderOne,
                            *dst,
                            fragment.bits(*dst)?,
                            &[0],
                        );
                    }
                    _ => {}
                }

                if analysis.same_value(*a, *b)
                    && stable(*a)
                    && stable(*b)
                    && let Some(result) = reflexive_binop(*op)
                {
                    return match result {
                        ReflexiveBinOp::Operand => alias(RuleId::SameOperand, *dst, *a),
                        ReflexiveBinOp::Zero => {
                            constant_replacement(RuleId::SameOperand, *dst, *bits, &[0])
                        }
                        ReflexiveBinOp::Ones => {
                            all_ones_replacement(RuleId::SameOperand, *dst, *bits)
                        }
                    };
                }
            }
            Node::Convert {
                dst, a, to_bits, ..
            } if fragment.bits(*a) == Some(*to_bits) => {
                return alias(RuleId::ConvertNoop, *dst, *a);
            }
            Node::Select {
                dst,
                cond,
                if_true,
                if_false,
            } => {
                if is_zero(*cond) && stable(*cond) {
                    return alias(RuleId::SelectConstant, *dst, *if_false);
                }
                if facts(*cond).is_some_and(|facts| facts.known.is_all_ones()) && stable(*cond) {
                    return alias(RuleId::SelectConstant, *dst, *if_true);
                }
                if analysis.same_value(*if_true, *if_false)
                    && stable(*if_true)
                    && stable(*if_false)
                    && stable(*cond)
                {
                    return alias(RuleId::SelectSameArms, *dst, *if_true);
                }
            }
            Node::Compare { dst, op, a, b }
                if analysis.same_value(*a, *b)
                    && let Some(value) = reflexive_compare(*op, stable(*a) && stable(*b)) =>
            {
                return constant_replacement(
                    RuleId::CompareSameOperand,
                    *dst,
                    1,
                    &[u64::from(value)],
                );
            }
            Node::Compare { dst, op, a, b } if matches!(op, CmpOp::Eq | CmpOp::Ne) => {
                let boolean_replacement =
                    |value: ValueId, constant_value: ValueId| -> Option<Action> {
                        if fragment.bits(value) != Some(1) || !stable(constant_value) {
                            return None;
                        }
                        let limbs = constant(constant_value)?;
                        let bit = limbs.first().copied()? & 1;
                        let unchanged = matches!((op, bit), (CmpOp::Eq, 1) | (CmpOp::Ne, 0));
                        if unchanged {
                            alias(RuleId::BooleanCompare, *dst, value)
                        } else {
                            replace(
                                RuleId::BooleanCompare,
                                Node::UnOp {
                                    dst: *dst,
                                    op: UnOp::Not,
                                    a: value,
                                    bits: 1,
                                },
                            )
                        }
                    };
                if let Some(action) = boolean_replacement(*a, *b) {
                    return Some(action);
                }
                if let Some(action) = boolean_replacement(*b, *a) {
                    return Some(action);
                }
            }
            _ => {}
        }
    }

    if config.use_known_bits {
        if let Node::BinOp { dst, op, a, b, .. } = node {
            match op {
                BinOp::And => {
                    if known_and_redundant(*a, *b, analysis) {
                        return alias(RuleId::KnownMaskRedundant, *dst, *a);
                    }
                    if known_and_redundant(*b, *a, analysis) {
                        return alias(RuleId::KnownMaskRedundant, *dst, *b);
                    }
                }
                BinOp::Or => {
                    if known_or_redundant(*a, *b, analysis) {
                        return alias(RuleId::KnownMaskRedundant, *dst, *a);
                    }
                    if known_or_redundant(*b, *a, analysis) {
                        return alias(RuleId::KnownMaskRedundant, *dst, *b);
                    }
                }
                _ => {}
            }
        }

        // Materialize a result proven constant by the shared definedness-aware
        // analysis even when one of its inputs remains symbolic. This captures
        // comparison bounds and masked/extracted values without treating an
        // expression-level guess as proof. Fully constant inputs are left to
        // `ConstantFold` so its telemetry remains meaningful.
        if let Some(dst) = node.outputs().first().copied() {
            let has_symbolic_input = node
                .inputs()
                .iter()
                .any(|input| !facts(*input).is_some_and(|input| input.known.is_constant()));
            if has_symbolic_input
                && stable(dst)
                && let Some(limbs) = facts(dst).and_then(|result| result.known.constant_limbs())
            {
                return constant_replacement(
                    RuleId::KnownConstantResult,
                    dst,
                    fragment.bits(dst)?,
                    limbs,
                );
            }
        }
    }

    if config.simplify_structural {
        let definition = |value: ValueId| {
            definitions
                .get(&value)
                .and_then(|index| fragment.nodes.get(*index))
        };

        if let Node::ExtractElement {
            dst,
            vector,
            lane,
            element_bits,
        } = node
            && let Some(Node::InsertElement {
                vector: base,
                element,
                lane: inserted_lane,
                ..
            }) = definition(*vector)
        {
            let inserted_bits = fragment.bits(*element)?;
            let extracted_range = lane_bit_range(*lane, *element_bits)?;
            let inserted_range = lane_bit_range(*inserted_lane, inserted_bits)?;
            if extracted_range == inserted_range && stable(*base) {
                return alias(RuleId::ExtractInsertedLane, *dst, *element);
            }
            if ranges_disjoint(extracted_range, inserted_range) && stable(*element) {
                return replace(
                    RuleId::ExtractDisjointLane,
                    Node::ExtractElement {
                        dst: *dst,
                        vector: *base,
                        lane: *lane,
                        element_bits: *element_bits,
                    },
                );
            }
        }

        if let Node::InsertElement {
            dst,
            vector,
            element,
            lane,
            total_bits,
        } = node
        {
            let inserted_bits = fragment.bits(*element)?;
            let inserted_range = lane_bit_range(*lane, inserted_bits)?;

            if let Some(Node::ExtractElement {
                vector: extracted_from,
                lane: extracted_lane,
                element_bits,
                ..
            }) = definition(*element)
            {
                let extracted_range = lane_bit_range(*extracted_lane, *element_bits)?;
                if extracted_range == inserted_range {
                    if *extracted_from == *vector {
                        return alias(RuleId::InsertExtractedLane, *dst, *vector);
                    }
                    // If every lane came back from its original position,
                    // the final insert restores the source even with a zero seed.
                    if inserted_range.1 == u32::from(*total_bits)
                        && fragment.bits(*extracted_from) == Some(*total_bits)
                        && stable(*vector)
                        && copies_lane_prefix(
                            *vector,
                            *extracted_from,
                            *lane,
                            inserted_bits,
                            definition,
                        )
                    {
                        return alias(RuleId::InsertExtractedLane, *dst, *extracted_from);
                    }
                }
            }

            if let Some(Node::InsertElement {
                vector: base,
                element: overwritten,
                lane: overwritten_lane,
                total_bits: inner_total_bits,
                ..
            }) = definition(*vector)
            {
                let overwritten_bits = fragment.bits(*overwritten)?;
                let overwritten_range = lane_bit_range(*overwritten_lane, overwritten_bits)?;
                if *inner_total_bits == *total_bits
                    && overwritten_range == inserted_range
                    && stable(*overwritten)
                {
                    return replace(
                        RuleId::OverwriteInsertedLane,
                        Node::InsertElement {
                            dst: *dst,
                            vector: *base,
                            element: *element,
                            lane: *lane,
                            total_bits: *total_bits,
                        },
                    );
                }
            }
        }

        if let Node::BinOp {
            dst,
            op,
            a,
            b,
            bits,
        } = node
        {
            let definition = |value: ValueId| {
                definitions
                    .get(&value)
                    .and_then(|index| fragment.nodes.get(*index))
            };

            // Canonical modular negation forms. These keep the non-constant
            // operand as a dependency, so a partial producer remains partial.
            if matches!(op, BinOp::Sub) && is_zero(*a) && stable(*a) {
                return replace(
                    RuleId::NegatedArithmetic,
                    Node::UnOp {
                        dst: *dst,
                        op: UnOp::Neg,
                        a: *b,
                        bits: *bits,
                    },
                );
            }
            if matches!(op, BinOp::Mul) {
                if is_all(*b) && stable(*b) {
                    return replace(
                        RuleId::NegatedArithmetic,
                        Node::UnOp {
                            dst: *dst,
                            op: UnOp::Neg,
                            a: *a,
                            bits: *bits,
                        },
                    );
                }
                if is_all(*a) && stable(*a) {
                    return replace(
                        RuleId::NegatedArithmetic,
                        Node::UnOp {
                            dst: *dst,
                            op: UnOp::Neg,
                            a: *b,
                            bits: *bits,
                        },
                    );
                }
            }

            // Collapse a value combined with its exact bitwise complement.
            // Both dependencies must be defined because the replacement is a
            // constant and therefore otherwise could erase invalidity.
            let complements = |candidate: ValueId, other: ValueId| {
                matches!(
                    definition(candidate),
                    Some(Node::UnOp {
                        op: UnOp::Not,
                        a: inner,
                        bits: inner_bits,
                        ..
                    }) if *inner == other && *inner_bits == *bits
                )
            };
            if matches!(op, BinOp::And | BinOp::Or | BinOp::Xor | BinOp::Xnor)
                && stable(*a)
                && stable(*b)
                && (complements(*a, *b) || complements(*b, *a))
            {
                return if matches!(op, BinOp::Or | BinOp::Xor) {
                    all_ones_replacement(RuleId::ComplementaryBitwise, *dst, *bits)
                } else {
                    constant_replacement(RuleId::ComplementaryBitwise, *dst, *bits, &[0])
                };
            }

            // Modular add/sub cancellation is valid at every integer width.
            // The eliminated operand must itself be defined: otherwise the
            // rewrite would erase a partial-operation dependency.
            match op {
                BinOp::Sub => {
                    if let Some(Node::BinOp {
                        op: BinOp::Add,
                        a: inner_a,
                        b: inner_b,
                        bits: inner_bits,
                        ..
                    }) = definition(*a)
                    {
                        if inner_bits == bits && *b == *inner_b && stable(*b) {
                            return alias(RuleId::AffineCancellation, *dst, *inner_a);
                        }
                        if inner_bits == bits && *b == *inner_a && stable(*b) {
                            return alias(RuleId::AffineCancellation, *dst, *inner_b);
                        }
                    }
                }
                BinOp::Add => {
                    let cancel_subtraction =
                        |difference: ValueId, added: ValueId| -> Option<Action> {
                            let Node::BinOp {
                                op: BinOp::Sub,
                                a: minuend,
                                b: subtrahend,
                                bits: inner_bits,
                                ..
                            } = definition(difference)?
                            else {
                                return None;
                            };
                            if *inner_bits == *bits && *subtrahend == added && stable(added) {
                                alias(RuleId::AffineCancellation, *dst, *minuend)
                            } else {
                                None
                            }
                        };
                    if let Some(action) =
                        cancel_subtraction(*a, *b).or_else(|| cancel_subtraction(*b, *a))
                    {
                        return Some(action);
                    }
                }
                _ => {}
            }

            // Collect a deliberately bounded affine neighborhood. This is not
            // a general algebra system: it only flattens at most eight modular
            // add/sub leaves, cancels correlated opposite occurrences, and
            // rewrites when the remainder fits one existing IR node. A leaf
            // that may be invalid is never cancelled away.
            if let Some(action) = collect_affine_cancellation(
                AffineRoot {
                    dst: *dst,
                    op: *op,
                    a: *a,
                    b: *b,
                    bits: *bits,
                },
                fragment,
                definitions,
                analysis,
            ) {
                return Some(action);
            }

            // Keep ordinary negated arithmetic in one canonical binary form.
            match op {
                BinOp::Add => {
                    if let Some(Node::UnOp {
                        op: UnOp::Neg,
                        a: negated,
                        bits: inner_bits,
                        ..
                    }) = definition(*b)
                        && inner_bits == bits
                    {
                        return replace(
                            RuleId::NegatedArithmetic,
                            Node::BinOp {
                                dst: *dst,
                                op: BinOp::Sub,
                                a: *a,
                                b: *negated,
                                bits: *bits,
                            },
                        );
                    }
                    if let Some(Node::UnOp {
                        op: UnOp::Neg,
                        a: negated,
                        bits: inner_bits,
                        ..
                    }) = definition(*a)
                        && inner_bits == bits
                    {
                        return replace(
                            RuleId::NegatedArithmetic,
                            Node::BinOp {
                                dst: *dst,
                                op: BinOp::Sub,
                                a: *b,
                                b: *negated,
                                bits: *bits,
                            },
                        );
                    }
                }
                BinOp::Sub => {
                    if let Some(Node::UnOp {
                        op: UnOp::Neg,
                        a: negated,
                        bits: inner_bits,
                        ..
                    }) = definition(*b)
                        && inner_bits == bits
                    {
                        return replace(
                            RuleId::NegatedArithmetic,
                            Node::BinOp {
                                dst: *dst,
                                op: BinOp::Add,
                                a: *a,
                                b: *negated,
                                bits: *bits,
                            },
                        );
                    }
                }
                _ => {}
            }

            if matches!(op, BinOp::Xor) && *bits == 1 {
                let invert_xor_compare =
                    |cmp_side: ValueId, mask_side: ValueId| -> Option<Action> {
                        if !(is_all(mask_side) && stable(mask_side)) {
                            return None;
                        }
                        let Node::Compare {
                            op: inner_op,
                            a: inner_a,
                            b: inner_b,
                            ..
                        } = definition(cmp_side)?
                        else {
                            return None;
                        };
                        let inverted = invert_comparison(*inner_op)?;
                        replace(
                            RuleId::CompareInversion,
                            Node::Compare {
                                dst: *dst,
                                op: inverted,
                                a: *inner_a,
                                b: *inner_b,
                            },
                        )
                    };
                if let Some(action) =
                    invert_xor_compare(*a, *b).or_else(|| invert_xor_compare(*b, *a))
                {
                    return Some(action);
                }

                if stable(*a)
                    && stable(*b)
                    && let Some((lhs, rhs)) =
                        match_sub_sign_xor_overflow(*a, *b, definition, analysis, is_zero, stable)
                {
                    return replace(
                        RuleId::FlagConditionFusion,
                        Node::Compare {
                            dst: *dst,
                            op: CmpOp::SLt,
                            a: lhs,
                            b: rhs,
                        },
                    );
                }
            }

            if matches!(op, BinOp::Or | BinOp::And)
                && *bits == 1
                && stable(*a)
                && stable(*b)
                && let Some((fused_op, lhs, rhs)) =
                    match_combined_comparison(*op, *a, *b, definition, analysis)
            {
                return replace(
                    RuleId::FlagConditionFusion,
                    Node::Compare {
                        dst: *dst,
                        op: fused_op,
                        a: lhs,
                        b: rhs,
                    },
                );
            }

            if matches!(op, BinOp::Rol | BinOp::Ror)
                && stable(*a)
                && stable(*b)
                && let Some(Node::BinOp {
                    op: inner_op,
                    a: inner_value,
                    b: inner_count,
                    bits: inner_bits,
                    ..
                }) = definition(*a)
                && inner_bits == bits
                && inner_count == b
                && matches!(
                    (op, inner_op),
                    (BinOp::Rol, BinOp::Ror) | (BinOp::Ror, BinOp::Rol)
                )
            {
                return alias(RuleId::RotateInverse, *dst, *inner_value);
            }
        }

        if let Node::UnOp { dst, op, a, bits } = node {
            let inner = definitions
                .get(a)
                .and_then(|index| fragment.nodes.get(*index));
            if let Some(Node::UnOp {
                op: inner_op,
                a: inner_value,
                bits: inner_bits,
                ..
            }) = inner
                && inner_bits == bits
                && matches!(
                    (op, inner_op),
                    (UnOp::Not, UnOp::Not)
                        | (UnOp::Neg, UnOp::Neg)
                        | (UnOp::Bswap, UnOp::Bswap)
                        | (UnOp::BitReverse, UnOp::BitReverse)
                )
                && stable(*a)
            {
                return alias(RuleId::DoubleUnary, *dst, *inner_value);
            }

            if matches!(op, UnOp::Not)
                && *bits == 1
                && let Some(Node::Compare {
                    op: inner_op,
                    a: inner_a,
                    b: inner_b,
                    ..
                }) = inner
                && let Some(inverted) = invert_comparison(*inner_op)
            {
                return replace(
                    RuleId::CompareInversion,
                    Node::Compare {
                        dst: *dst,
                        op: inverted,
                        a: *inner_a,
                        b: *inner_b,
                    },
                );
            }
        }

        if let Node::Convert {
            dst,
            kind,
            a,
            to_bits,
        } = node
            && let Some(Node::Convert {
                kind: inner_kind,
                a: inner,
                ..
            }) = definitions
                .get(a)
                .and_then(|index| fragment.nodes.get(*index))
        {
            let inner_bits = fragment.bits(*inner)?;

            // Exact extend→truncate round trips retain their long-standing
            // `ConvertNoop` identity.
            if matches!(kind, ConvertKind::Trunc)
                && matches!(inner_kind, ConvertKind::Zext | ConvertKind::Sext)
                && inner_bits == *to_bits
            {
                return alias(RuleId::ConvertNoop, *dst, *inner);
            }

            // Same-kind chains compose directly. For truncation of an
            // extension, either discard further source bits or retain the
            // original extension kind at the reduced destination width.
            let composed = if kind == inner_kind {
                Some((*kind, *inner))
            } else if matches!(kind, ConvertKind::Trunc)
                && matches!(inner_kind, ConvertKind::Zext | ConvertKind::Sext)
            {
                match (*to_bits).cmp(&inner_bits) {
                    core::cmp::Ordering::Less => Some((ConvertKind::Trunc, *inner)),
                    core::cmp::Ordering::Greater => Some((*inner_kind, *inner)),
                    core::cmp::Ordering::Equal => None,
                }
            } else {
                None
            };
            if let Some((kind, source)) = composed {
                return replace(
                    RuleId::ConversionChain,
                    Node::Convert {
                        dst: *dst,
                        kind,
                        a: source,
                        to_bits: *to_bits,
                    },
                );
            }
        }

        if let Node::Compare { dst, op, a, b } = node {
            if matches!(op, CmpOp::Eq | CmpOp::Ne) {
                let sub_zero = |sub_side: ValueId, zero_side: ValueId| -> Option<Action> {
                    if !(is_zero(zero_side) && stable(zero_side)) {
                        return None;
                    }
                    let Node::BinOp {
                        op: BinOp::Sub,
                        a: lhs,
                        b: rhs,
                        ..
                    } = definition(sub_side)?
                    else {
                        return None;
                    };
                    replace(
                        RuleId::FlagConditionFusion,
                        Node::Compare {
                            dst: *dst,
                            op: *op,
                            a: *lhs,
                            b: *rhs,
                        },
                    )
                };
                if let Some(action) = sub_zero(*a, *b).or_else(|| sub_zero(*b, *a)) {
                    return Some(action);
                }

                if fragment.bits(*a) == Some(1)
                    && stable(*a)
                    && stable(*b)
                    && let Some((lhs, rhs)) =
                        match_sub_sign_xor_overflow(*a, *b, definition, analysis, is_zero, stable)
                {
                    let fused = if *op == CmpOp::Ne {
                        CmpOp::SLt
                    } else {
                        CmpOp::SGe
                    };
                    return replace(
                        RuleId::FlagConditionFusion,
                        Node::Compare {
                            dst: *dst,
                            op: fused,
                            a: lhs,
                            b: rhs,
                        },
                    );
                }
            }

            if let Some(canonical) = canonical_comparison(*op) {
                return replace(
                    RuleId::CompareCanonicalOrder,
                    Node::Compare {
                        dst: *dst,
                        op: canonical,
                        a: *b,
                        b: *a,
                    },
                );
            }
        }

        if let Node::Select {
            dst,
            cond,
            if_true,
            if_false,
        } = node
        {
            let to_bits = fragment.bits(*dst)?;
            if fragment.bits(*cond) == Some(1)
                && is_zero(*if_false)
                && stable(*if_true)
                && stable(*if_false)
            {
                let kind = if is_one(*if_true) {
                    Some(ConvertKind::Zext)
                } else if is_all(*if_true) {
                    Some(ConvertKind::Sext)
                } else {
                    None
                };
                if let Some(kind) = kind {
                    if to_bits == 1 {
                        return alias(RuleId::SelectToMask, *dst, *cond);
                    }
                    return replace(
                        RuleId::SelectToMask,
                        Node::Convert {
                            dst: *dst,
                            kind,
                            a: *cond,
                            to_bits,
                        },
                    );
                }
            }
            if to_bits == 1
                && fragment.bits(*cond) == Some(1)
                && is_zero(*if_true)
                && is_one(*if_false)
                && stable(*if_true)
                && stable(*if_false)
            {
                return replace(
                    RuleId::SelectToMask,
                    Node::UnOp {
                        dst: *dst,
                        op: UnOp::Not,
                        a: *cond,
                        bits: 1,
                    },
                );
            }
        }
    }

    if config.fold_constants {
        let foldable = matches!(
            node,
            Node::BinOp { .. }
                | Node::UnOp { .. }
                | Node::Compare { .. }
                | Node::Convert { .. }
                | Node::Select { .. }
                | Node::ExtractElement { .. }
                | Node::InsertElement { .. }
        );
        if foldable {
            let dst = node.outputs().first().copied()?;
            let output = facts(dst)?;
            if !output.may_be_invalid
                && let Some(limbs) = output.known.constant_limbs()
            {
                return constant_replacement(RuleId::ConstantFold, dst, fragment.bits(dst)?, limbs);
            }
        }
    }

    None
}

#[derive(Clone, Copy)]
struct AffineRoot {
    dst: ValueId,
    op: BinOp,
    a: ValueId,
    b: ValueId,
    bits: u16,
}

fn collect_affine_cancellation(
    root: AffineRoot,
    fragment: &Fragment,
    definitions: &HashMap<ValueId, usize>,
    analysis: &KnownBitsAnalysis,
) -> Option<Action> {
    const MAX_DEPTH: usize = 4;
    const MAX_TERMS: usize = 8;

    fn flatten(
        value: ValueId,
        sign: i8,
        bits: u16,
        depth: usize,
        fragment: &Fragment,
        definitions: &HashMap<ValueId, usize>,
        terms: &mut Vec<(ValueId, i8)>,
    ) -> bool {
        if depth < MAX_DEPTH
            && let Some(Node::BinOp {
                op,
                a,
                b,
                bits: inner_bits,
                ..
            }) = definitions
                .get(&value)
                .and_then(|index| fragment.nodes.get(*index))
            && *inner_bits == bits
            && matches!(op, BinOp::Add | BinOp::Sub)
        {
            let right_sign = if matches!(op, BinOp::Add) {
                sign
            } else {
                -sign
            };
            return flatten(*a, sign, bits, depth + 1, fragment, definitions, terms)
                && flatten(
                    *b,
                    right_sign,
                    bits,
                    depth + 1,
                    fragment,
                    definitions,
                    terms,
                );
        }
        if terms.len() == MAX_TERMS {
            return false;
        }
        terms.push((value, sign));
        true
    }

    let AffineRoot {
        dst,
        op,
        a,
        b,
        bits,
    } = root;
    if !matches!(op, BinOp::Add | BinOp::Sub) {
        return None;
    }
    let mut terms = Vec::new();
    if !flatten(a, 1, bits, 0, fragment, definitions, &mut terms)
        || !flatten(
            b,
            if matches!(op, BinOp::Add) { 1 } else { -1 },
            bits,
            0,
            fragment,
            definitions,
            &mut terms,
        )
    {
        return None;
    }

    let stable = |value| {
        analysis
            .get(value)
            .is_some_and(|facts| !facts.may_be_invalid)
    };
    let mut removed = vec![false; terms.len()];
    let mut pairs = 0usize;
    for left in 0..terms.len() {
        if removed[left] || !stable(terms[left].0) {
            continue;
        }
        for right in left + 1..terms.len() {
            if !removed[right]
                && terms[left].0 == terms[right].0
                && terms[left].1 == -terms[right].1
            {
                removed[left] = true;
                removed[right] = true;
                pairs += 1;
                break;
            }
        }
    }
    if pairs == 0 {
        return None;
    }

    let remaining = terms
        .into_iter()
        .zip(removed)
        .filter_map(|(term, removed)| (!removed).then_some(term))
        .collect::<Vec<_>>();
    match remaining.as_slice() {
        [] => constant_replacement(RuleId::AffineCancellation, dst, bits, &[0]),
        [(value, 1)] => alias(RuleId::AffineCancellation, dst, *value),
        [(value, -1)] => replace(
            RuleId::AffineCancellation,
            Node::UnOp {
                dst,
                op: UnOp::Neg,
                a: *value,
                bits,
            },
        ),
        [(left, 1), (right, 1)] => replace(
            RuleId::AffineCancellation,
            Node::BinOp {
                dst,
                op: BinOp::Add,
                a: *left,
                b: *right,
                bits,
            },
        ),
        [(left, 1), (right, -1)] => replace(
            RuleId::AffineCancellation,
            Node::BinOp {
                dst,
                op: BinOp::Sub,
                a: *left,
                b: *right,
                bits,
            },
        ),
        [(left, -1), (right, 1)] => replace(
            RuleId::AffineCancellation,
            Node::BinOp {
                dst,
                op: BinOp::Sub,
                a: *right,
                b: *left,
                bits,
            },
        ),
        _ => None,
    }
}

fn invert_comparison(op: CmpOp) -> Option<CmpOp> {
    Some(match op {
        CmpOp::Eq => CmpOp::Ne,
        CmpOp::Ne => CmpOp::Eq,
        CmpOp::ULt => CmpOp::UGe,
        CmpOp::ULe => CmpOp::UGt,
        CmpOp::UGt => CmpOp::ULe,
        CmpOp::UGe => CmpOp::ULt,
        CmpOp::SLt => CmpOp::SGe,
        CmpOp::SLe => CmpOp::SGt,
        CmpOp::SGt => CmpOp::SLe,
        CmpOp::SGe => CmpOp::SLt,
        _ => return None,
    })
}

fn match_sub_sign_xor_overflow<'a>(
    a: ValueId,
    b: ValueId,
    definition: impl Fn(ValueId) -> Option<&'a Node>,
    analysis: &KnownBitsAnalysis,
    is_zero: impl Fn(ValueId) -> bool,
    stable: impl Fn(ValueId) -> bool,
) -> Option<(ValueId, ValueId)> {
    let sign_operand = |value: ValueId| -> Option<ValueId> {
        let Node::Compare {
            op,
            a: left,
            b: right,
            ..
        } = definition(value)?
        else {
            return None;
        };
        match op {
            CmpOp::SLt if is_zero(*right) && stable(*right) => Some(*left),
            CmpOp::SGt if is_zero(*left) && stable(*left) => Some(*right),
            _ => None,
        }
    };

    let xor_pair = |value: ValueId| -> Option<(ValueId, ValueId)> {
        let Node::BinOp {
            op: BinOp::Xor,
            a: left,
            b: right,
            ..
        } = definition(value)?
        else {
            return None;
        };
        Some((*left, *right))
    };

    let same_unordered_pair = |x: (ValueId, ValueId), y: (ValueId, ValueId)| -> bool {
        (analysis.same_value(x.0, y.0) && analysis.same_value(x.1, y.1))
            || (analysis.same_value(x.0, y.1) && analysis.same_value(x.1, y.0))
    };

    let match_directed = |sf: ValueId, of: ValueId| -> Option<(ValueId, ValueId)> {
        let diff = sign_operand(sf)?;
        let Node::BinOp {
            op: BinOp::Sub,
            a: lhs,
            b: rhs,
            ..
        } = definition(diff)?
        else {
            return None;
        };
        let overflow_expr = sign_operand(of)?;
        let Node::BinOp {
            op: BinOp::And,
            a: left_term,
            b: right_term,
            ..
        } = definition(overflow_expr)?
        else {
            return None;
        };
        let p = xor_pair(*left_term)?;
        let q = xor_pair(*right_term)?;
        let ab = (*lhs, *rhs);
        let ar = (*lhs, diff);
        if (same_unordered_pair(p, ab) && same_unordered_pair(q, ar))
            || (same_unordered_pair(q, ab) && same_unordered_pair(p, ar))
        {
            Some((*lhs, *rhs))
        } else {
            None
        }
    };

    match_directed(a, b).or_else(|| match_directed(b, a))
}

fn match_combined_comparison<'a>(
    op: BinOp,
    a: ValueId,
    b: ValueId,
    definition: impl Fn(ValueId) -> Option<&'a Node>,
    analysis: &KnownBitsAnalysis,
) -> Option<(CmpOp, ValueId, ValueId)> {
    let Node::Compare {
        op: op_a,
        a: xa,
        b: ya,
        ..
    } = definition(a)?
    else {
        return None;
    };
    let Node::Compare {
        op: op_b,
        a: xb,
        b: yb,
        ..
    } = definition(b)?
    else {
        return None;
    };

    let same_pair_symmetric = |x1: ValueId, y1: ValueId, x2: ValueId, y2: ValueId| -> bool {
        (analysis.same_value(x1, x2) && analysis.same_value(y1, y2))
            || (analysis.same_value(x1, y2) && analysis.same_value(y1, x2))
    };

    let combine = |ord_op: CmpOp,
                   ord_a: ValueId,
                   ord_b: ValueId,
                   eq_op: CmpOp,
                   eq_a: ValueId,
                   eq_b: ValueId|
     -> Option<(CmpOp, ValueId, ValueId)> {
        if !same_pair_symmetric(ord_a, ord_b, eq_a, eq_b) {
            return None;
        }
        let fused = match (op, ord_op, eq_op) {
            (BinOp::Or, CmpOp::ULt, CmpOp::Eq) => CmpOp::ULe,
            (BinOp::Or, CmpOp::SLt, CmpOp::Eq) => CmpOp::SLe,
            (BinOp::Or, CmpOp::UGt, CmpOp::Eq) => CmpOp::UGe,
            (BinOp::Or, CmpOp::SGt, CmpOp::Eq) => CmpOp::SGe,
            (BinOp::And, CmpOp::ULe, CmpOp::Ne) => CmpOp::ULt,
            (BinOp::And, CmpOp::SLe, CmpOp::Ne) => CmpOp::SLt,
            (BinOp::And, CmpOp::UGe, CmpOp::Ne) => CmpOp::UGt,
            (BinOp::And, CmpOp::SGe, CmpOp::Ne) => CmpOp::SGt,
            _ => return None,
        };
        Some((fused, ord_a, ord_b))
    };

    combine(*op_a, *xa, *ya, *op_b, *xb, *yb).or_else(|| combine(*op_b, *xb, *yb, *op_a, *xa, *ya))
}

fn canonical_comparison(op: CmpOp) -> Option<CmpOp> {
    Some(match op {
        CmpOp::UGt => CmpOp::ULt,
        CmpOp::UGe => CmpOp::ULe,
        CmpOp::SGt => CmpOp::SLt,
        CmpOp::SGe => CmpOp::SLe,
        _ => return None,
    })
}

fn constant_replacement(rule: RuleId, dst: ValueId, bits: u16, limbs: &[u64]) -> Option<Action> {
    let node = if bits <= 64 {
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        Node::Const {
            dst,
            value: limbs.first().copied().unwrap_or(0) & mask,
        }
    } else {
        let count = usize::from(bits).div_ceil(64);
        let mut canonical = limbs.iter().copied().take(count).collect::<Vec<_>>();
        canonical.resize(count, 0);
        if !bits.is_multiple_of(64) {
            let mask = (1u64 << (bits % 64)) - 1;
            if let Some(last) = canonical.last_mut() {
                *last &= mask;
            }
        }
        Node::WideConst {
            dst,
            limbs: canonical,
            bits,
        }
    };
    replace(rule, node)
}

fn all_ones_replacement(rule: RuleId, dst: ValueId, bits: u16) -> Option<Action> {
    let count = usize::from(bits).div_ceil(64);
    let mut limbs = vec![u64::MAX; count];
    if !bits.is_multiple_of(64) {
        limbs[count - 1] = (1u64 << (bits % 64)) - 1;
    }
    constant_replacement(rule, dst, bits, &limbs)
}

fn known_and_redundant(value: ValueId, mask: ValueId, analysis: &KnownBitsAnalysis) -> bool {
    let Some(value_facts) = analysis.get(value) else {
        return false;
    };
    let Some(mask_facts) = analysis.get(mask) else {
        return false;
    };
    if mask_facts.may_be_invalid {
        return false;
    }
    let Some(constant) = mask_facts.known.constant_limbs() else {
        return false;
    };
    (0..constant.len()).all(|index| {
        let active = if index + 1 == constant.len() && value_facts.known.width() % 64 != 0 {
            (1u64 << (value_facts.known.width() % 64)) - 1
        } else {
            u64::MAX
        };
        ((!constant[index]) & active & !value_facts.known.known_zero_limb(index).unwrap_or(0)) == 0
    })
}

fn known_or_redundant(value: ValueId, mask: ValueId, analysis: &KnownBitsAnalysis) -> bool {
    let Some(value_facts) = analysis.get(value) else {
        return false;
    };
    let Some(mask_facts) = analysis.get(mask) else {
        return false;
    };
    if mask_facts.may_be_invalid {
        return false;
    }
    let Some(constant) = mask_facts.known.constant_limbs() else {
        return false;
    };
    constant
        .iter()
        .enumerate()
        .all(|(index, mask)| mask & !value_facts.known.known_one_limb(index).unwrap_or(0) == 0)
}

fn definition_indices(fragment: &Fragment) -> HashMap<ValueId, usize> {
    let mut definitions = HashMap::new();
    for (index, node) in fragment.nodes.iter().enumerate() {
        for output in node.outputs() {
            definitions.insert(output, index);
        }
    }
    definitions
}

fn value_user_indices(fragment: &Fragment) -> Vec<BTreeSet<usize>> {
    let mut users = vec![BTreeSet::new(); fragment.value_bits.len()];
    for (index, node) in fragment.nodes.iter().enumerate() {
        for input in node.inputs() {
            users[input.0 as usize].insert(index);
        }
    }
    users
}

fn update_user_edges(
    index: usize,
    old_inputs: &[ValueId],
    new_inputs: &[ValueId],
    users: &mut [BTreeSet<usize>],
) {
    for input in old_inputs {
        users[input.0 as usize].remove(&index);
    }
    for input in new_inputs {
        users[input.0 as usize].insert(index);
    }
}

fn schedule_node(pending: &mut BTreeMap<usize, usize>, index: usize, wave: usize) {
    pending
        .entry(index)
        .and_modify(|current| *current = (*current).max(wave))
        .or_insert(wave);
}

fn schedule_users(
    users: &[BTreeSet<usize>],
    output: ValueId,
    wave: usize,
    retired: &BTreeSet<usize>,
    pending: &mut BTreeMap<usize, usize>,
) {
    for &user in &users[output.0 as usize] {
        if !retired.contains(&user) {
            schedule_node(pending, user, wave);
        }
    }
}

fn rewrite_node_aliases(
    fragment: &mut Fragment,
    index: usize,
    aliases: &ValueAliases,
    users: &mut [BTreeSet<usize>],
) -> Result<bool, ValidationError> {
    let old_inputs = fragment.nodes[index].inputs();
    fragment.nodes[index].rewrite_inputs(|value| aliases.resolve(value));
    let new_inputs = fragment.nodes[index].inputs();
    if old_inputs == new_inputs {
        return Ok(false);
    }

    update_user_edges(index, &old_inputs, &new_inputs, users);
    let event = fragment
        .node_id(index)
        .expect("a validated node has a stable event identity");
    fragment.derive_event_origin(event, "simplify-alias-use", &[])?;
    Ok(true)
}

fn rewrite_fragment_boundaries(
    fragment: &mut Fragment,
    aliases: &ValueAliases,
) -> Result<(), ValidationError> {
    use std::convert::Infallible;

    let mut changed = false;
    let mapped = fragment
        .control
        .try_map_values(
            &architectura_core::ResourceLimits::STANDARD,
            |value| {
                let mapped = aliases.resolve(*value);
                changed |= mapped != *value;
                Ok::<_, Infallible>(mapped)
            },
            |value| fragment.value_bits.get(value.0 as usize).copied(),
        )
        .expect("validated same-width aliases preserve terminal control");
    if changed {
        fragment.control = mapped;
        fragment.derive_event_origin(EventId::TERMINAL, "simplify-alias-use", &[])?;
    }
    for root in &mut fragment.external_roots {
        *root = aliases.resolve(*root);
    }
    // The caller validates the rewritten candidate next, either through the
    // dead-pure cleanup's entry validation or directly.
    Ok(())
}

fn resolve_alias(mut value: ValueId, aliases: &BTreeMap<ValueId, ValueId>) -> ValueId {
    for _ in 0..=aliases.len() {
        match aliases.get(&value).copied() {
            Some(next) if next != value => value = next,
            _ => break,
        }
    }
    value
}

#[cfg(all(test, feature = "x86"))]
mod tests {
    use crate::ir::{
        AssumptionId, AssumptionValue, BasicBlock, BlockId, BlockValue, ObservationAssumption,
        ObservationBinding, ObservationBindingRole, ObservationBindingSite,
        ObservationBindingSource, OriginGraph, OriginNodeKind, OriginOptional, RtlEmitter,
        Terminator,
    };
    use architectura_core::{
        AnnulRule, ChoiceTemplate, ControlEffect, DelaySlotCommitPolicy, IrEmitter,
        PcDerivedConstantOrigin, ProgramCounterBase, RegisterDesc, ResourceLimits,
        SemanticPathElement, SemanticProgramIdentity, SemanticProgramRevision, SemanticSite,
        SemanticSiteRefinement, Target,
    };

    use super::*;
    use crate::simplify::analyze_known_bits;

    fn keep(fragment: &mut Fragment, value: ValueId) {
        fragment.external_roots.push(value);
    }

    fn provenance_test_site(op: u32) -> SemanticSite {
        SemanticSite::try_new(
            SemanticProgramIdentity::try_new(
                "simplify.pc-provenance-test",
                SemanticProgramRevision::new(1),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            [SemanticPathElement::Op(op)],
            None,
            None,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    }

    fn pc_derived_test_site(op: u32, address: u64) -> SemanticSite {
        provenance_test_site(op)
            .try_refine(
                SemanticSiteRefinement::new().with_pc_derived_constant(
                    PcDerivedConstantOrigin::relocatable(
                        ProgramCounterBase::InstructionAddress,
                        address,
                        0,
                    ),
                ),
                &ResourceLimits::STANDARD,
            )
            .unwrap()
    }

    fn origin_has_ancestor(graph: &OriginGraph, root: OriginId, expected: OriginId) -> bool {
        let mut pending = vec![root];
        let mut visited = std::collections::BTreeSet::new();
        while let Some(origin) = pending.pop() {
            if origin == expected {
                return true;
            }
            if visited.insert(origin) {
                pending.extend(&graph.node(origin).unwrap().parents);
            }
        }
        false
    }

    fn origin_has_transform(graph: &OriginGraph, root: OriginId, expected: &str) -> bool {
        let mut pending = vec![root];
        let mut visited = std::collections::BTreeSet::new();
        while let Some(origin) = pending.pop() {
            if !visited.insert(origin) {
                continue;
            }
            let node = graph.node(origin).unwrap();
            if matches!(&node.kind, OriginNodeKind::Transform { name } if name == expected) {
                return true;
            }
            pending.extend(&node.parents);
        }
        false
    }

    fn bind_assumption(fragment: &mut Fragment, value: ValueId) {
        fragment
            .insert_observation_assumption(ObservationAssumption {
                id: AssumptionId(0),
                label: "test observation scope".to_owned(),
                kind: "test.bool".to_owned(),
                value: OriginOptional::Known(AssumptionValue::Boolean(true)),
            })
            .unwrap();
        fragment
            .bind_observation(ObservationBinding {
                source: ObservationBindingSource::Assumption(AssumptionId(0)),
                site: ObservationBindingSite::Value(value),
                role: ObservationBindingRole::AssumptionHint,
            })
            .unwrap();
    }

    #[test]
    fn folds_wide_bitwise_constant_without_narrowing() {
        let mut emitter = RtlEmitter::new();
        let a = emitter.imm_wide(&[u64::MAX, 0x1], 65);
        let b = emitter.imm_wide(&[0, 0x1], 65);
        let value = emitter.binop(BinOp::Xor, a, b, 65);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, value);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.outcome, SimplifyOutcome::Complete);
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::WideConst { dst, limbs, bits: 65 }
                if *dst == value && limbs == &[u64::MAX, 0]
        )));
    }

    #[test]
    fn keeps_requirements_and_their_predicates() {
        let mut emitter = RtlEmitter::new();
        let reg = architectura_core::RegisterDesc::physical(3, 1, 8);
        let value = emitter.reg(reg);
        let zero = emitter.imm(0, 8);
        let masked = emitter.binop(BinOp::And, value, zero, 8);
        let pred = emitter.compare(architectura_core::CmpOp::Eq, value, masked);
        emitter.require(pred, "simplify keeps requirements");
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.outcome, SimplifyOutcome::Complete);
        let kept = fragment
            .nodes
            .iter()
            .find_map(|node| match node {
                Node::Require { pred, reason } => Some((*pred, *reason)),
                _ => None,
            })
            .expect("the requirement is an effect and is never removed");
        assert_eq!(kept.1, "simplify keeps requirements");
        assert!(fragment
            .nodes
            .iter()
            .any(|node| node.outputs().contains(&kept.0)));
        fragment.validate().unwrap();
    }

    #[test]
    fn refuses_alias_that_would_launder_pc_derived_identity() {
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(pc_derived_test_site(0, 0x1000).as_ref()));
        let address = emitter.imm(0x1000, 64);
        emitter.set_semantic_site(Some(provenance_test_site(1).as_ref()));
        let zero = emitter.imm(0, 64);
        let sum = emitter.binop(BinOp::Add, address, zero, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, sum);

        let report = simplify_fragment(&mut fragment).unwrap();

        assert_eq!(report.stats.rules.get(RuleId::AddZero), 0);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::BinOp { dst, .. } if *dst == sum)));
    }

    #[test]
    fn refuses_constant_replacement_derived_from_pc_provenance() {
        let mut emitter = RtlEmitter::new();
        emitter.set_semantic_site(Some(pc_derived_test_site(0, 0x1000).as_ref()));
        let address = emitter.imm(0x1000, 64);
        emitter.set_semantic_site(Some(provenance_test_site(1).as_ref()));
        let value = emitter.binop(BinOp::Xor, address, address, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, value);

        let report = simplify_fragment(&mut fragment).unwrap();

        assert_eq!(report.stats.rules.get(RuleId::SameOperand), 0);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::BinOp { dst, .. } if *dst == value)));
    }

    #[test]
    fn choice_same_operand_rule_is_applied_to_stable_value() {
        let mut emitter = RtlEmitter::new();
        let choice = emitter.choice(ChoiceTemplate::unspecified().resolve(64));
        let value = emitter.binop(BinOp::Xor, choice, choice, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, value);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert!(report.stats.rules.get(RuleId::SameOperand) >= 1);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { dst, value: 0 } if *dst == value)));
    }

    #[test]
    fn preserves_effect_identity_while_rewriting_its_input() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.imm(0x1000, 64);
        let zero = emitter.imm(0, 64);
        let redundant = emitter.binop(BinOp::Add, address, zero, 64);
        emitter.store(
            redundant,
            zero,
            architectura_core::MemoryAccessRequest::new(
                architectura_core::AddrSpace::Data,
                64,
                64,
                8,
                architectura_core::MemoryEndian::Little,
            ),
        );
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let store_id = fragment
            .nodes_with_ids()
            .find_map(|(id, node)| matches!(node, Node::Store { .. }).then_some(id))
            .unwrap();

        simplify_fragment(&mut fragment).unwrap();
        let store_index = fragment.node_index(store_id).expect("effect ID survives");
        assert!(matches!(
            fragment.nodes[store_index],
            Node::Store { addr, .. } if addr == address
        ));
    }

    #[test]
    fn simplifies_pure_islands_without_crossing_memory_barriers() {
        let mut emitter = RtlEmitter::new();
        let address = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let zero = emitter.imm(0, 64);
        let redundant_address = emitter.binop(BinOp::Add, address, zero, 64);
        let request = architectura_core::MemoryAccessRequest::new(
            architectura_core::AddrSpace::Data,
            64,
            64,
            8,
            architectura_core::MemoryEndian::Little,
        );
        emitter.store(redundant_address, zero, request.clone());
        let loaded = emitter.load(address, request);
        let redundant_result = emitter.binop(BinOp::Or, loaded, zero, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, redundant_result);
        let effect_ids = fragment
            .nodes_with_ids()
            .filter_map(|(id, node)| {
                matches!(node, Node::Store { .. } | Node::Load { .. }).then_some(id)
            })
            .collect::<Vec<_>>();

        let report = simplify_fragment(&mut fragment).unwrap();

        assert_eq!(report.outcome, SimplifyOutcome::Complete);
        assert_eq!(report.aliases.resolve(redundant_address), address);
        assert_eq!(report.aliases.resolve(redundant_result), loaded);
        assert_eq!(
            fragment
                .nodes_with_ids()
                .filter_map(|(id, node)| {
                    matches!(node, Node::Store { .. } | Node::Load { .. }).then_some(id)
                })
                .collect::<Vec<_>>(),
            effect_ids,
            "memory barriers retain their stable identities and order"
        );
        let store = fragment
            .nodes
            .iter()
            .find(|node| matches!(node, Node::Store { .. }))
            .unwrap();
        assert!(matches!(store, Node::Store { addr, .. } if *addr == address));
        assert_eq!(fragment.external_roots, [loaded]);
    }

    #[test]
    fn replacement_reports_identity_and_derives_fresh_origin_ancestry() {
        let mut emitter = RtlEmitter::new();
        let left = emitter.reg(RegisterDesc::physical(1, 1, 32));
        let right = emitter.reg(RegisterDesc::physical(2, 2, 32));
        let negated = emitter.unop(UnOp::Neg, right, 32);
        let sum = emitter.binop(BinOp::Add, left, negated, 32);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, sum);
        let sum_event = producer_event(&fragment, sum).unwrap();
        let old_origin = fragment.event_origin(sum_event).unwrap();
        let mut context = SimplifyContext::new(SimplifyConfig {
            eliminate_dead_pure: false,
            ..SimplifyConfig::default()
        });

        let report = context.simplify_fragment(&mut fragment).unwrap();
        let new_origin = fragment.event_origin(sum_event).unwrap();

        assert_ne!(new_origin, old_origin);
        assert!(origin_has_ancestor(
            fragment.origin_graph(),
            new_origin,
            old_origin
        ));
        assert!(origin_has_transform(
            fragment.origin_graph(),
            new_origin,
            "simplify-replacement"
        ));
        assert!(report
            .mappings
            .values
            .iter()
            .any(|mapping| { mapping.old == sum && mapping.new == Some(sum) }));
        assert!(report.mappings.origins.iter().any(|mapping| {
            mapping.old_event == sum_event
                && mapping.old_origin == old_origin
                && mapping.new_event == Some(sum_event)
                && mapping.new_origin == Some(new_origin)
        }));
        assert_eq!(
            format!("{:?}", report.effects.before.boundaries()),
            format!("{:?}", report.effects.after.boundaries()),
            "a pure replacement must not alter the architectural effect summary"
        );
    }

    #[test]
    fn alias_mapping_merges_retired_origin_into_surviving_producer() {
        let mut emitter = RtlEmitter::new();
        let source = emitter.reg(RegisterDesc::physical(1, 1, 32));
        let zero = emitter.imm(0, 32);
        let redundant = emitter.binop(BinOp::Add, source, zero, 32);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, redundant);
        let source_event = producer_event(&fragment, source).unwrap();
        let redundant_event = producer_event(&fragment, redundant).unwrap();
        fragment
            .derive_event_origin(redundant_event, "test-distinct-alias-source", &[])
            .unwrap();
        let source_origin = fragment.event_origin(source_event).unwrap();
        let retired_origin = fragment.event_origin(redundant_event).unwrap();

        let report = simplify_fragment(&mut fragment).unwrap();
        let merged_origin = fragment.event_origin(source_event).unwrap();

        assert!(origin_has_ancestor(
            fragment.origin_graph(),
            merged_origin,
            source_origin
        ));
        assert!(origin_has_ancestor(
            fragment.origin_graph(),
            merged_origin,
            retired_origin
        ));
        assert!(origin_has_transform(
            fragment.origin_graph(),
            merged_origin,
            "simplify-alias"
        ));
        assert!(report
            .mappings
            .values
            .iter()
            .any(|mapping| { mapping.old == redundant && mapping.new == Some(source) }));
        assert!(report.mappings.events.iter().any(|mapping| {
            mapping.old == redundant_event && mapping.new == Some(source_event)
        }));
    }

    #[test]
    fn dce_reports_deleted_pure_events_and_values_explicitly() {
        let mut emitter = RtlEmitter::new();
        let source = emitter.reg(RegisterDesc::physical(1, 1, 32));
        let zero = emitter.imm(0, 32);
        let redundant = emitter.binop(BinOp::Add, source, zero, 32);
        let dead = emitter.binop(BinOp::Mul, source, source, 32);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, redundant);
        let dead_event = producer_event(&fragment, dead).unwrap();
        let dead_origin = fragment.event_origin(dead_event).unwrap();

        let report = simplify_fragment(&mut fragment).unwrap();

        assert!(report
            .mappings
            .values
            .iter()
            .any(|mapping| { mapping.old == dead && mapping.new.is_none() }));
        assert!(report
            .mappings
            .events
            .iter()
            .any(|mapping| { mapping.old == dead_event && mapping.new.is_none() }));
        assert!(report.mappings.origins.iter().any(|mapping| {
            mapping.old_event == dead_event
                && mapping.old_origin == dead_origin
                && mapping.new_event.is_none()
                && mapping.new_origin.is_none()
        }));
    }

    /// Alias, replacement, and pure-DCE all report through the same snapshot,
    /// so pin the complete identity relation rather than one row of it.
    fn mixed_rewrite_fragment() -> (Fragment, [ValueId; 7]) {
        let mut emitter = RtlEmitter::new();
        let source = emitter.reg(RegisterDesc::physical(1, 1, 32));
        let other = emitter.reg(RegisterDesc::physical(2, 2, 32));
        let zero = emitter.imm(0, 32);
        let aliased = emitter.binop(BinOp::Add, source, zero, 32);
        let negated = emitter.unop(UnOp::Neg, other, 32);
        let replaced = emitter.binop(BinOp::Add, aliased, negated, 32);
        let dead = emitter.binop(BinOp::Mul, source, source, 32);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        (
            fragment,
            [source, other, zero, aliased, negated, replaced, dead],
        )
    }

    #[test]
    fn fragment_mappings_resolve_aliased_replaced_and_deleted_identities() {
        let (mut fragment, values) = mixed_rewrite_fragment();
        let [source, other, zero, aliased, negated, replaced, dead] = values;
        keep(&mut fragment, replaced);
        let events: Vec<EventId> = fragment.nodes_with_ids().map(|(id, _)| id).collect();
        let old_origins: Vec<OriginId> = events
            .iter()
            .chain(std::iter::once(&EventId::TERMINAL))
            .map(|event| fragment.event_origin(*event).unwrap())
            .collect();

        let report = simplify_fragment(&mut fragment).unwrap();

        assert!(report.stats.nodes_aliased >= 1);
        assert!(report.stats.nodes_replaced >= 1);
        assert!(report.stats.dead_nodes_eliminated >= 1);

        // The retired alias definition reports the surviving producer of its
        // resolved value; every deleted pure definition reports `None`.
        let expected_events = vec![
            (events[0], Some(events[0])),
            (events[1], Some(events[1])),
            (events[2], None),
            (events[3], Some(events[0])),
            (events[4], None),
            (events[5], Some(events[5])),
            (events[6], None),
            (EventId::TERMINAL, Some(EventId::TERMINAL)),
        ];
        assert_eq!(
            report
                .mappings
                .events
                .iter()
                .map(|mapping| (mapping.old, mapping.new))
                .collect::<Vec<_>>(),
            expected_events
        );
        assert_eq!(
            report
                .mappings
                .values
                .iter()
                .map(|mapping| (mapping.old, mapping.new))
                .collect::<Vec<_>>(),
            vec![
                (source, Some(source)),
                (other, Some(other)),
                (zero, None),
                (aliased, Some(source)),
                (negated, None),
                (replaced, Some(replaced)),
                (dead, None),
            ]
        );
        assert_eq!(
            report
                .mappings
                .origins
                .iter()
                .map(|mapping| (
                    mapping.old_event,
                    mapping.old_origin,
                    mapping.new_event,
                    mapping.new_origin
                ))
                .collect::<Vec<_>>(),
            expected_events
                .iter()
                .zip(old_origins.iter())
                .map(|((old, new), old_origin)| (
                    *old,
                    *old_origin,
                    *new,
                    new.and_then(|event| fragment.event_origin(event))
                ))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn function_mappings_resolve_aliased_replaced_and_deleted_identities() {
        let (fragment, values) = mixed_rewrite_fragment();
        let [source, other, zero, aliased, negated, replaced, dead] = values;
        let events: Vec<EventId> = fragment.nodes_with_ids().map(|(id, _)| id).collect();
        let old_origins: Vec<OriginId> = events
            .iter()
            .chain(std::iter::once(&EventId::TERMINAL))
            .map(|event| fragment.event_origin(*event).unwrap())
            .collect();

        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return {
            target: Some(BlockValue {
                fragment: 0,
                value: replaced,
            }),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let report = simplify_function(&mut function).unwrap();
        let result = &function.block(BlockId(0)).unwrap().fragments[0];

        let site = |value| FunctionValueSite {
            block: BlockId(0),
            fragment: 0,
            value,
        };
        let event_site = |event| EventSite {
            block: BlockId(0),
            fragment: 0,
            event,
        };
        let expected_events = [
            (events[0], Some(events[0])),
            (events[1], Some(events[1])),
            (events[2], None),
            (events[3], Some(events[0])),
            (events[4], None),
            (events[5], Some(events[5])),
            (events[6], None),
            (EventId::TERMINAL, Some(EventId::TERMINAL)),
        ];

        assert_eq!(report.mappings.stages.len(), 1);
        let stage = &report.mappings.stages[0];
        assert_eq!(stage.pass, FunctionTransformPass::DirectedSimplify);
        assert_eq!(
            stage
                .events
                .iter()
                .map(|mapping| (mapping.old, mapping.new))
                .collect::<Vec<_>>(),
            expected_events
                .iter()
                .map(|(old, new)| (event_site(*old), new.map(event_site)))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            stage
                .values
                .iter()
                .map(|mapping| (mapping.old, mapping.new))
                .collect::<Vec<_>>(),
            vec![
                (site(source), Some(site(source))),
                (site(other), Some(site(other))),
                (site(zero), None),
                (site(aliased), Some(site(source))),
                (site(negated), None),
                (site(replaced), Some(site(replaced))),
                (site(dead), None),
            ]
        );
        assert_eq!(
            stage
                .origins
                .iter()
                .map(|mapping| (
                    mapping.old_event,
                    mapping.old_origin,
                    mapping.new_event,
                    mapping.new_origin
                ))
                .collect::<Vec<_>>(),
            expected_events
                .iter()
                .zip(old_origins.iter())
                .map(|((old, new), old_origin)| (
                    event_site(*old),
                    *old_origin,
                    new.map(event_site),
                    new.and_then(|event| result.event_origin(event))
                ))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            stage
                .deleted_pure
                .iter()
                .map(|mapping| (
                    mapping.source_event,
                    mapping
                        .source_values
                        .clone()
                        .into_iter()
                        .collect::<Vec<_>>()
                ))
                .collect::<Vec<_>>(),
            vec![
                (event_site(events[2]), vec![site(zero)]),
                (event_site(events[4]), vec![site(negated)]),
                (event_site(events[6]), vec![site(dead)]),
            ]
        );
        function.validate().unwrap();
    }

    #[test]
    fn function_terminator_receives_fragment_alias() {
        let mut emitter = RtlEmitter::new();
        let condition = emitter.imm(1, 1);
        let zero = emitter.imm(0, 1);
        let redundant = emitter.binop(BinOp::Or, condition, zero, 1);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return {
            target: Some(BlockValue {
                fragment: 0,
                value: redundant,
            }),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();

        let report = simplify_function(&mut function).unwrap();
        let Terminator::Return {
            target: Some(mapped),
        } = function.block(BlockId(0)).unwrap().terminator
        else {
            panic!("return terminator changed unexpectedly");
        };
        assert_eq!(mapped.value, condition);
        assert!(report.mappings.values.iter().any(|mapping| {
            mapping.old
                == (FunctionValueSite {
                    block: BlockId(0),
                    fragment: 0,
                    value: redundant,
                })
                && mapping.new
                    == Some(FunctionValueSite {
                        block: BlockId(0),
                        fragment: 0,
                        value: condition,
                    })
        }));
        assert_eq!(report.mappings.stages.len(), 1);
        assert_eq!(
            report.mappings.stages[0].pass,
            FunctionTransformPass::DirectedSimplify
        );
        assert!(report.mappings.stages[0]
            .deleted_pure
            .iter()
            .any(|mapping| mapping.source_values.iter().any(|site| site.value == zero)));
        assert_eq!(report.effects.before.edges(), report.effects.after.edges());
        assert_eq!(function.completion(), Completion::Complete);
        function.validate().unwrap();
    }

    #[test]
    fn function_delayed_bundle_predicate_receives_fragment_alias() {
        let decode = architectura_core::DecodeContext::for_manifest(
            &crate::x86::X86_MANIFEST,
            crate::x86::LONG64,
            architectura_core::EnabledFeatures::empty(),
            architectura_core::NoDecodeState,
            &architectura_core::ResourceLimits::STANDARD,
        )
        .unwrap();
        let edge = architectura_core::materialize_decode_edge(
            &decode,
            &architectura_core::DecodeContextTransition::default(),
            architectura_core::DecodeTransitionIntent::Preserve,
            None,
            None,
            &crate::x86::X86_MANIFEST,
            &architectura_core::ResourceLimits::STANDARD,
        )
        .unwrap()
        .0;
        let mut head_emitter = RtlEmitter::new();
        head_emitter.set_source_address(0x1000);
        let source = head_emitter.reg(RegisterDesc::flag(0, 1));
        let zero = head_emitter.imm(0, 1);
        let redundant = head_emitter.binop(BinOp::Add, source, zero, 1);
        let head = head_emitter.finish_legacy(ControlEffect::Branch {
            cond: redundant,
            taken: Target::direct(0x2000),
            fallthrough: 0x3000,
            delay_slots: 1,
            annul: AnnulRule::AnnulIfNotTaken,
        });

        let mut slot_emitter = RtlEmitter::new();
        slot_emitter.set_source_address(0x1004);
        slot_emitter.commit_effects();
        let slot = slot_emitter.finish_legacy(ControlEffect::FallThrough);

        let mut head_block = BasicBlock::new(BlockId(0), 0x1000);
        head_block.fragments.push(head);
        head_block.terminator = Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: redundant,
            }),
            taken: crate::ir::CfgTarget::Block {
                block: BlockId(1),
                context: edge.clone(),
            },
            fallthrough: crate::ir::CfgTarget::Direct {
                va: 0x3000,
                context: edge.clone(),
            },
        };
        let mut slot_block = BasicBlock::new(BlockId(1), 0x1004);
        slot_block.fragments.push(slot);
        slot_block.terminator = Terminator::Jump(crate::ir::CfgTarget::Direct {
            va: 0x2000,
            context: edge,
        });
        let mut function = Function::new(BlockId(0));
        function.insert_block(head_block);
        function.insert_block(slot_block);
        function
            .attach_delay_slot_bundle(
                crate::ir::OrderedBundleId(1),
                vec![
                    crate::ir::BundleMemberSite {
                        block: BlockId(0),
                        fragment: 0,
                    },
                    crate::ir::BundleMemberSite {
                        block: BlockId(1),
                        fragment: 0,
                    },
                ],
                Some(redundant),
                AnnulRule::AnnulIfNotTaken,
                crate::ir::BundleLinkStateTiming::NotApplicable,
                DelaySlotCommitPolicy::PerInstruction,
            )
            .unwrap();
        function.mark_complete().unwrap();

        simplify_function(&mut function).unwrap();

        let predicate = function
            .ordered_bundle(crate::ir::OrderedBundleId(1))
            .unwrap()
            .predicate()
            .unwrap();
        assert_eq!(predicate.value, source);
        assert_ne!(predicate.value, redundant);
        function.validate().unwrap();
    }

    #[test]
    fn affine_cancellation_erases_only_defined_cancelled_operands() {
        let mut emitter = RtlEmitter::new();
        let x = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        let offset = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        let sum = emitter.binop(BinOp::Add, x, offset, 32);
        let cancelled = emitter.binop(BinOp::Sub, sum, offset, 32);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, cancelled);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert!(report.stats.rules.get(RuleId::AffineCancellation) >= 1);
        assert_eq!(report.aliases.resolve(cancelled), x);

        let mut unsafe_emitter = RtlEmitter::new();
        let x = unsafe_emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        let numerator = unsafe_emitter.imm(7, 32);
        let divisor = unsafe_emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        let possibly_invalid = unsafe_emitter.binop(BinOp::UDiv, numerator, divisor, 32);
        let sum = unsafe_emitter.binop(BinOp::Add, x, possibly_invalid, 32);
        let result = unsafe_emitter.binop(BinOp::Sub, sum, possibly_invalid, 32);
        let mut unsafe_fragment = unsafe_emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut unsafe_fragment, result);

        let report = simplify_fragment(&mut unsafe_fragment).unwrap();
        assert_eq!(report.stats.rules.get(RuleId::AffineCancellation), 0);
        let decision = report.stats.rules.decision(RuleId::AffineCancellation);
        assert!(decision.considered >= 1);
        assert!(decision.declined >= 1);
        assert!(decision.potentially_invalid >= 1);
        assert_eq!(report.aliases.resolve(result), result);

        let mut multi = RtlEmitter::new();
        let x = multi.choice(ChoiceTemplate::unspecified().resolve(32));
        let y = multi.choice(ChoiceTemplate::unspecified().resolve(32));
        let z = multi.choice(ChoiceTemplate::unspecified().resolve(32));
        let xy = multi.binop(BinOp::Add, x, y, 32);
        let xyz = multi.binop(BinOp::Add, xy, z, 32);
        let collected = multi.binop(BinOp::Sub, xyz, x, 32);
        let mut multi = multi.finish_legacy(ControlEffect::FallThrough);
        keep(&mut multi, collected);

        let report = simplify_fragment(&mut multi).unwrap();
        assert!(report.stats.rules.get(RuleId::AffineCancellation) >= 1);
        assert!(multi.nodes.iter().any(|node| matches!(
            node,
            Node::BinOp {
                dst,
                op: BinOp::Add,
                a,
                b,
                bits: 32,
            } if *dst == collected && *a == y && *b == z
        )));

        let mut unsafe_multi = RtlEmitter::new();
        let numerator = unsafe_multi.imm(7, 32);
        let divisor = unsafe_multi.choice(ChoiceTemplate::unspecified().resolve(32));
        let partial = unsafe_multi.binop(BinOp::UDiv, numerator, divisor, 32);
        let y = unsafe_multi.choice(ChoiceTemplate::unspecified().resolve(32));
        let z = unsafe_multi.choice(ChoiceTemplate::unspecified().resolve(32));
        let partial_y = unsafe_multi.binop(BinOp::Add, partial, y, 32);
        let partial_y_z = unsafe_multi.binop(BinOp::Add, partial_y, z, 32);
        let result = unsafe_multi.binop(BinOp::Sub, partial_y_z, partial, 32);
        let mut unsafe_multi = unsafe_multi.finish_legacy(ControlEffect::FallThrough);
        keep(&mut unsafe_multi, result);

        let report = simplify_fragment(&mut unsafe_multi).unwrap();
        assert_eq!(report.aliases.resolve(result), result);
        assert!(unsafe_multi.nodes.iter().any(|node| matches!(
            node,
            Node::BinOp { dst, op: BinOp::Sub, .. } if *dst == result
        )));
    }

    #[test]
    fn telemetry_records_choice_sensitive_application() {
        let mut emitter = RtlEmitter::new();
        let choice = emitter.choice(ChoiceTemplate::unspecified().resolve(32));
        let zero = emitter.imm(0, 32);
        let result = emitter.binop(BinOp::Add, choice, zero, 32);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, result);

        let report = simplify_fragment(&mut fragment).unwrap();
        let decision = report.stats.rules.decision(RuleId::AddZero);
        assert!(decision.considered >= 1);
        assert!(decision.applied >= 1);
        assert!(decision.choice_sensitive >= 1);
        assert_eq!(report.aliases.resolve(result), choice);
    }

    #[test]
    fn negated_arithmetic_and_masked_inverse_rotates_reach_canonical_forms() {
        let mut arithmetic = RtlEmitter::new();
        let x = arithmetic.choice(ChoiceTemplate::unspecified().resolve(32));
        let y = arithmetic.choice(ChoiceTemplate::unspecified().resolve(32));
        let negated = arithmetic.unop(UnOp::Neg, y, 32);
        let sum = arithmetic.binop(BinOp::Add, x, negated, 32);
        let mut arithmetic = arithmetic.finish_legacy(ControlEffect::FallThrough);
        keep(&mut arithmetic, sum);

        let report = simplify_fragment(&mut arithmetic).unwrap();
        assert!(report.stats.rules.get(RuleId::NegatedArithmetic) >= 1);
        assert!(arithmetic.nodes.iter().any(|node| matches!(
            node,
            Node::BinOp {
                dst,
                op: BinOp::Sub,
                a,
                b,
                bits: 32,
            } if *dst == sum && *a == x && *b == y
        )));

        for bits in [8_u16, 16, 32, 64] {
            let mut rotates = RtlEmitter::new();
            let value = rotates.choice(ChoiceTemplate::unspecified().resolve(bits));
            let raw_count = rotates.choice(ChoiceTemplate::unspecified().resolve(bits));
            let mask = rotates.imm(u64::from(bits - 1), bits);
            let count = rotates.binop(BinOp::And, raw_count, mask, bits);
            let left = rotates.binop(BinOp::Rol, value, count, bits);
            let restored = rotates.binop(BinOp::Ror, left, count, bits);
            let mut fragment = rotates.finish_legacy(ControlEffect::FallThrough);
            keep(&mut fragment, restored);

            let report = simplify_fragment(&mut fragment).unwrap();
            assert!(report.stats.rules.get(RuleId::RotateInverse) >= 1);
            assert_eq!(report.aliases.resolve(restored), value);
        }
    }

    #[test]
    fn budget_returns_typed_partial_outcome() {
        let reg = RegisterDesc::physical(1, 1, 64);
        let mut emitter = RtlEmitter::new();
        let mut value = emitter.reg(reg);
        let zero = emitter.imm(0, 64);
        for _ in 0..32 {
            value = emitter.binop(BinOp::Add, value, zero, 64);
        }
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, value);
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_node_visits: 4,
            ..SimplifyConfig::default()
        });
        let report = context.simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.outcome, SimplifyOutcome::NodeVisitLimit);
        fragment.validate().unwrap();
    }

    #[test]
    fn telemetry_marks_rules_hidden_beyond_budget_frontier() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let zero = emitter.imm(0, 64);
        let redundant = emitter.binop(BinOp::Add, value, zero, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, redundant);
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_node_visits: 0,
            ..SimplifyConfig::default()
        });

        let report = context.simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.outcome, SimplifyOutcome::NodeVisitLimit);
        assert_eq!(
            report.stats.rules.decision(RuleId::AddZero).budget_limited,
            1
        );
        assert_eq!(
            report
                .stats
                .rules
                .decision(RuleId::ConstantFold)
                .budget_limited,
            1
        );
        assert_eq!(
            report
                .stats
                .rules
                .decision(RuleId::RotateInverse)
                .budget_limited,
            1
        );
        assert_eq!(report.stats.rules.decision(RuleId::AddZero).considered, 0);
    }

    #[test]
    fn zero_node_budget_does_not_run_unbudgeted_dce() {
        let mut emitter = RtlEmitter::new();
        let _dead = emitter.imm(7, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let before = format!("{:?}", fragment.nodes);
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_node_visits: 0,
            ..SimplifyConfig::default()
        });

        let report = context.simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.outcome, SimplifyOutcome::NodeVisitLimit);
        assert_eq!(report.stats.dead_nodes_eliminated, 0);
        assert_eq!(format!("{:?}", fragment.nodes), before);
    }

    #[test]
    fn annihilators_apply_to_stable_choice_operands() {
        let mut emitter = RtlEmitter::new();
        let stable = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let choice = emitter.choice(ChoiceTemplate::unspecified().resolve(64));
        let zero = emitter.imm(0, 64);
        let stable_product = emitter.binop(BinOp::Mul, stable, zero, 64);
        let choice_product = emitter.binop(BinOp::Mul, choice, zero, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, stable_product);
        keep(&mut fragment, choice_product);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert!(report.stats.rules.get(RuleId::MulZero) >= 2);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { dst, value: 0 } if *dst == stable_product)));
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { dst, value: 0 } if *dst == choice_product)));
    }

    #[test]
    fn choice_dependent_known_zero_mask_is_safely_erased() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(1, 1, 8));
        let choice = emitter.choice(ChoiceTemplate::unspecified().resolve(8));
        let zero = emitter.imm(0, 8);
        let choice_zero = emitter.binop(BinOp::And, choice, zero, 8);
        let masked = emitter.binop(BinOp::And, value, choice_zero, 8);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, masked);

        simplify_fragment(&mut fragment).unwrap();
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Const { dst, value: 0 } if *dst == masked)));
    }

    #[test]
    fn aliases_compose_across_fixpoint_iterations() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let zero = emitter.imm(0, 64);
        let inverted = emitter.unop(UnOp::Not, value, 64);
        let passthrough = emitter.binop(BinOp::Add, inverted, zero, 64);
        let restored = emitter.unop(UnOp::Not, passthrough, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, restored);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.outcome, SimplifyOutcome::Complete);
        assert_eq!(report.aliases.resolve(restored), value);
        assert_eq!(fragment.external_roots, [value]);
        assert!(report.stats.iterations >= 3);
        assert_eq!(report.stats.rules.get(RuleId::DoubleUnary), 1);
    }

    #[test]
    fn local_rewrite_does_not_rescan_a_large_unchanged_fragment() {
        let mut emitter = RtlEmitter::new();
        for value in 0..256 {
            emitter.imm(value, 64);
        }
        let source = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let zero = emitter.imm(0, 64);
        let redundant = emitter.binop(BinOp::Add, source, zero, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, redundant);
        let original_nodes = fragment.nodes.len();

        let report = simplify_fragment(&mut fragment).unwrap();

        assert_eq!(report.outcome, SimplifyOutcome::Complete);
        assert_eq!(report.aliases.resolve(redundant), source);
        assert_eq!(report.stats.nodes_visited, original_nodes);
        assert!(report.stats.nodes_visited < original_nodes * 2);
    }

    #[test]
    fn incremental_worklist_and_telemetry_are_deterministic() {
        let mut emitter = RtlEmitter::new();
        let source = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let zero = emitter.imm(0, 64);
        let passthrough = emitter.binop(BinOp::Add, source, zero, 64);
        let inverted = emitter.unop(UnOp::Not, passthrough, 64);
        let restored = emitter.unop(UnOp::Not, inverted, 64);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let mut left = fragment.clone();
        keep(&mut left, restored);
        let mut right = left.clone();
        let left_report = simplify_fragment(&mut left).unwrap();
        let right_report = simplify_fragment(&mut right).unwrap();

        assert_eq!(format!("{:?}", left.nodes), format!("{:?}", right.nodes));
        assert_eq!(left.external_roots, right.external_roots);
        assert_eq!(left_report.outcome, right_report.outcome);
        assert_eq!(left_report.stats, right_report.stats);
        assert_eq!(
            left_report.aliases.iter().collect::<Vec<_>>(),
            right_report.aliases.iter().collect::<Vec<_>>()
        );
        assert_eq!(left_report.aliases.resolve(restored), source);
    }

    #[test]
    fn zero_iteration_limit_is_honored_without_mutation() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(1, 1, 64));
        let zero = emitter.imm(0, 64);
        let redundant = emitter.binop(BinOp::Add, value, zero, 64);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, redundant);
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_iterations: 0,
            ..SimplifyConfig::default()
        });

        let report = context.simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.outcome, SimplifyOutcome::IterationLimit);
        assert_eq!(report.stats.iterations, 0);
        assert!(report.aliases.is_empty());
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::BinOp { dst, op: BinOp::Add, .. } if *dst == redundant
        )));
    }

    #[test]
    fn observation_bound_fragments_are_rejected_on_every_budget_path() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(1, 1, 1));
        let zero = emitter.imm(0, 1);
        let redundant = emitter.binop(BinOp::Or, value, zero, 1);
        let mut bound = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut bound, redundant);
        bind_assumption(&mut bound, redundant);
        let before_nodes = format!("{:?}", bound.nodes);
        let before_origins = bound.current_event_origins();

        for config in [
            SimplifyConfig::default(),
            SimplifyConfig {
                max_iterations: 0,
                ..SimplifyConfig::default()
            },
            SimplifyConfig {
                max_node_visits: 0,
                ..SimplifyConfig::default()
            },
        ] {
            let mut fragment = bound.clone();
            let mut context = SimplifyContext::new(config);
            assert!(matches!(
                context.simplify_fragment(&mut fragment),
                Err(SimplifyError::InvalidFragment(
                    ValidationError::ObservationBoundFragment
                ))
            ));
            assert_eq!(format!("{:?}", fragment.nodes), before_nodes);
            assert_eq!(fragment.current_event_origins(), before_origins);
        }

        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(bound);
        block.terminator = Terminator::Return {
            target: Some(BlockValue {
                fragment: 0,
                value: redundant,
            }),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_iterations: 0,
            ..SimplifyConfig::default()
        });
        assert!(matches!(
            context.simplify_function(&mut function),
            Err(SimplifyError::InvalidFunction(
                FunctionError::ObservationBoundFragment {
                    block: BlockId(0),
                    fragment: 0,
                }
            ))
        ));
        assert_eq!(function.completion(), Completion::Complete);
    }

    #[test]
    fn incomplete_functions_are_rejected_even_when_rewrite_budget_is_zero() {
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(RegisterDesc::physical(1, 1, 8));
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return {
            target: Some(BlockValue { fragment: 0, value }),
        };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        let before = format!("{:?}", function.block(BlockId(0)).unwrap().terminator);
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_node_visits: 0,
            ..SimplifyConfig::default()
        });

        assert!(matches!(
            context.simplify_function(&mut function),
            Err(SimplifyError::InvalidFunction(
                FunctionError::IncompleteFunction
            ))
        ));
        assert_eq!(
            format!("{:?}", function.block(BlockId(0)).unwrap().terminator),
            before
        );
        assert_eq!(function.completion(), Completion::Incomplete);
    }

    #[test]
    fn summary_failure_rolls_back_ir_origin_and_mapping_commit() {
        let observable = RegisterDesc::physical(1, 1, 32);
        let mut emitter = RtlEmitter::new();
        let value = emitter.reg(observable);
        let zero = emitter.imm(0, 32);
        let redundant = emitter.binop(BinOp::Add, value, zero, 32);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, redundant);
        let before_nodes = format!("{:?}", fragment.nodes);
        let before_origins = fragment.current_event_origins();
        let duplicate_observables = [observable, observable];
        let mut context = SimplifyContext::default();

        assert!(matches!(
            context.simplify_fragment_with_summary(
                &mut fragment,
                EffectSummaryConfig::raw(&duplicate_observables),
            ),
            Err(SimplifyError::FragmentSummary(
                EffectSummaryError::DuplicateObservable(found)
            )) if found == observable
        ));
        assert_eq!(format!("{:?}", fragment.nodes), before_nodes);
        assert_eq!(fragment.current_event_origins(), before_origins);
    }

    #[test]
    fn function_width_error_is_transactional_even_beyond_zero_budget() {
        let mut emitter = RtlEmitter::new();
        let left = emitter.imm(1, 8);
        let right = emitter.imm(2, 8);
        let sum = emitter.binop(BinOp::Add, left, right, 8);
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let mut block = BasicBlock::new(BlockId(0), 0x1000);
        block.fragments.push(fragment);
        block.terminator = Terminator::Return { target: None };
        let mut function = Function::new(BlockId(0));
        function.insert_block(block);
        function.mark_complete().unwrap();
        let Node::BinOp { bits, .. } =
            &mut function.block_mut(BlockId(0)).unwrap().fragments[0].nodes[2]
        else {
            unreachable!()
        };
        *bits = 16;
        let mut context = SimplifyContext::new(SimplifyConfig {
            max_node_visits: 0,
            ..SimplifyConfig::default()
        });

        assert!(matches!(
            context.simplify_function(&mut function),
            Err(SimplifyError::InvalidFunction(
                FunctionError::InvalidFragment { .. }
            ))
        ));
        assert_eq!(function.completion(), Completion::Incomplete);
        assert!(matches!(
            function.block(BlockId(0)).unwrap().fragments[0].nodes[2],
            Node::BinOp {
                dst,
                bits: 16,
                ..
            } if dst == sum
        ));
    }

    fn evaluate_comparison(op: CmpOp, left: u64, right: u64, bits: u16) -> bool {
        let signed = |value: u64| {
            let shift = 64 - u32::from(bits);
            ((value << shift) as i64) >> shift
        };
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
            _ => unreachable!("test covers every integer comparison"),
        }
    }

    #[test]
    fn comparison_inversion_is_exhaustive_through_small_widths() {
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
        for bits in 1..=6 {
            let limit = 1u64 << bits;
            for op in operations {
                let inverted = invert_comparison(op).expect("integer comparison has an inverse");
                for left in 0..limit {
                    for right in 0..limit {
                        assert_eq!(
                            !evaluate_comparison(op, left, right, bits),
                            evaluate_comparison(inverted, left, right, bits),
                            "{op:?} inverse failed for {left:#x}, {right:#x} at {bits} bits"
                        );
                        if let Some(canonical) = canonical_comparison(op) {
                            assert_eq!(
                                evaluate_comparison(op, left, right, bits),
                                evaluate_comparison(canonical, right, left, bits),
                                "{op:?} canonical order failed for {left:#x}, {right:#x} at {bits} bits"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn predicate_materialization_identities_hold_for_every_supported_narrow_width() {
        for bits in 1..=64 {
            let mask = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            for predicate in [false, true] {
                let bit = u64::from(predicate);
                let selected_one = [0_u64, 1][usize::from(predicate)];
                let selected_mask = [0_u64, mask][usize::from(predicate)];
                assert_eq!(selected_one, bit);
                assert_eq!(selected_mask, 0u64.wrapping_sub(bit) & mask);
                assert_eq!(bit == 0, !predicate);
                assert_eq!(bit != 0, predicate);
                assert_eq!(bit == 1, predicate);
                assert_eq!(bit != 1, !predicate);
            }
        }
    }

    #[test]
    fn inverted_comparisons_reach_one_canonical_form() {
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
        for op in operations {
            let mut emitter = RtlEmitter::new();
            let left = emitter.reg(RegisterDesc::physical(1, 1, 8));
            let right = emitter.reg(RegisterDesc::physical(2, 2, 8));
            let compared = emitter.compare(op, left, right);
            let inverted_value = emitter.unop(UnOp::Not, compared, 1);
            let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
            keep(&mut fragment, inverted_value);

            let report = simplify_fragment(&mut fragment).unwrap();
            let inverted = invert_comparison(op).unwrap();
            let (expected_op, expected_left, expected_right) =
                if let Some(canonical) = canonical_comparison(inverted) {
                    (canonical, right, left)
                } else {
                    (inverted, left, right)
                };
            assert!(fragment.nodes.iter().any(|node| matches!(
                node,
                Node::Compare { dst, op, a, b }
                    if *dst == inverted_value
                        && *op == expected_op
                        && *a == expected_left
                        && *b == expected_right
            )));
            assert_eq!(report.stats.rules.get(RuleId::CompareInversion), 1);
        }
    }

    #[test]
    fn boolean_compare_wrappers_collapse_without_losing_inversion() {
        for swapped in [false, true] {
            for (op, constant, unchanged) in [
                (CmpOp::Ne, 0, true),
                (CmpOp::Eq, 1, true),
                (CmpOp::Eq, 0, false),
                (CmpOp::Ne, 1, false),
            ] {
                let mut emitter = RtlEmitter::new();
                let predicate = emitter.reg(RegisterDesc::physical(1, 1, 1));
                let constant = emitter.imm(constant, 1);
                let wrapped = if swapped {
                    emitter.compare(op, constant, predicate)
                } else {
                    emitter.compare(op, predicate, constant)
                };
                let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
                keep(&mut fragment, wrapped);

                let report = simplify_fragment(&mut fragment).unwrap();
                if unchanged {
                    assert_eq!(report.aliases.resolve(wrapped), predicate);
                    assert_eq!(fragment.external_roots, [predicate]);
                } else {
                    assert!(fragment.nodes.iter().any(|node| matches!(
                        node,
                        Node::UnOp { dst, op: UnOp::Not, a, bits: 1 }
                            if *dst == wrapped && *a == predicate
                    )));
                }
                assert_eq!(report.stats.rules.get(RuleId::BooleanCompare), 1);
            }
        }
    }

    #[test]
    fn invalid_known_boolean_constant_is_not_erased() {
        let mut emitter = RtlEmitter::new();
        let predicate = emitter.reg(RegisterDesc::physical(1, 1, 1));
        let dividend = emitter.reg(RegisterDesc::physical(2, 2, 1));
        let divisor = emitter.reg(RegisterDesc::physical(3, 3, 1));
        let partial = emitter.binop(BinOp::UDiv, dividend, divisor, 1);
        let zero = emitter.imm(0, 1);
        let invalid_zero = emitter.binop(BinOp::And, partial, zero, 1);
        let wrapped = emitter.compare(CmpOp::Ne, predicate, invalid_zero);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, wrapped);

        let before = analyze_known_bits(&fragment).unwrap();
        assert!(before.get(invalid_zero).unwrap().known.is_zero());
        assert!(before.get(invalid_zero).unwrap().may_be_invalid);
        let report = simplify_fragment(&mut fragment).unwrap();

        assert_eq!(report.stats.rules.get(RuleId::BooleanCompare), 0);
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::Compare { dst, op: CmpOp::Ne, a, b }
                if *dst == wrapped && *a == predicate && *b == invalid_zero
        )));
    }

    #[test]
    fn canonical_select_masks_become_explicit_extensions() {
        let mut emitter = RtlEmitter::new();
        let predicate = emitter.choice(ChoiceTemplate::unspecified().resolve(1));
        let zero = emitter.imm_wide(&[0, 0], 65);
        let one = emitter.imm_wide(&[1, 0], 65);
        let all_ones = emitter.imm_wide(&[u64::MAX, 1], 65);
        let booleanized = emitter.select(predicate, one, zero);
        let mask = emitter.select(predicate, all_ones, zero);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, booleanized);
        keep(&mut fragment, mask);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::Convert {
                dst,
                kind: ConvertKind::Zext,
                a,
                to_bits: 65,
            } if *dst == booleanized && *a == predicate
        )));
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::Convert {
                dst,
                kind: ConvertKind::Sext,
                a,
                to_bits: 65,
            } if *dst == mask && *a == predicate
        )));
        assert_eq!(report.stats.rules.get(RuleId::SelectToMask), 2);
    }

    #[test]
    fn select_mask_keeps_potentially_invalid_arm_dependency() {
        let mut emitter = RtlEmitter::new();
        let predicate = emitter.reg(RegisterDesc::physical(1, 1, 1));
        let dividend = emitter.reg(RegisterDesc::physical(2, 2, 8));
        let divisor = emitter.reg(RegisterDesc::physical(3, 3, 8));
        let partial = emitter.binop(BinOp::UDiv, dividend, divisor, 8);
        let all_ones = emitter.imm(u64::MAX, 8);
        let invalid_all_ones = emitter.binop(BinOp::Or, partial, all_ones, 8);
        let zero = emitter.imm(0, 8);
        let mask = emitter.select(predicate, invalid_all_ones, zero);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, mask);

        let before = analyze_known_bits(&fragment).unwrap();
        assert!(before.get(invalid_all_ones).unwrap().known.is_all_ones());
        assert!(before.get(invalid_all_ones).unwrap().may_be_invalid);
        let report = simplify_fragment(&mut fragment).unwrap();

        assert_eq!(report.stats.rules.get(RuleId::SelectToMask), 0);
        assert!(fragment.nodes.iter().any(|node| matches!(
            node,
            Node::Select { dst, if_true, .. }
                if *dst == mask && *if_true == invalid_all_ones
        )));
    }

    #[test]
    fn select_same_arms_fires_on_equivalent_subexpressions() {
        let mut emitter = RtlEmitter::new();
        let cond = emitter.reg(RegisterDesc::flag(0, 0));
        let src = RegisterDesc::physical(1, 0, 64);
        let first = emitter.reg(src);
        let second = emitter.reg(src);
        let left = emitter.extract_element(first, 0, 16);
        let right = emitter.extract_element(second, 0, 16);
        let selected = emitter.select(cond, left, right);
        emitter.write_reg(RegisterDesc::physical(2, 0, 16), selected);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.stats.rules.get(RuleId::SelectSameArms), 1);
        assert!(!fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Select { .. })));
        assert!(!fragment.nodes.iter().any(
            |node| matches!(node, Node::ReadReg { reg, .. } if *reg == RegisterDesc::flag(0, 0))
        ));
    }

    #[test]
    fn select_same_arms_refuses_to_drop_pc_derived_condition_or_arm() {
        // PC-derived condition on a Select whose arms share a value.
        let mut emitter = RtlEmitter::new();
        let src = RegisterDesc::physical(1, 0, 64);
        let first = emitter.reg(src);
        let second = emitter.reg(src);
        let left = emitter.extract_element(first, 0, 16);
        let right = emitter.extract_element(second, 0, 16);
        emitter.set_semantic_site(Some(pc_derived_test_site(0, 0x1000).as_ref()));
        let address = emitter.imm(0x1000, 64);
        emitter.set_semantic_site(Some(provenance_test_site(1).as_ref()));
        let dynamic = emitter.reg(RegisterDesc::physical(2, 0, 64));
        let cond = emitter.compare(CmpOp::Eq, address, dynamic);
        let selected = emitter.select(cond, left, right);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, selected);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.stats.rules.get(RuleId::SelectSameArms), 0);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Select { dst, .. } if *dst == selected)));

        // PC-derived false arm with a non-PC-derived equal true arm.
        let mut emitter = RtlEmitter::new();
        let cond = emitter.reg(RegisterDesc::flag(0, 0));
        emitter.set_semantic_site(Some(provenance_test_site(1).as_ref()));
        let plain = emitter.imm(0x1000, 64);
        emitter.set_semantic_site(Some(pc_derived_test_site(2, 0x1000).as_ref()));
        let address = emitter.imm(0x1000, 64);
        emitter.set_semantic_site(Some(provenance_test_site(3).as_ref()));
        let selected = emitter.select(cond, plain, address);
        let mut fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        keep(&mut fragment, selected);

        let report = simplify_fragment(&mut fragment).unwrap();
        assert_eq!(report.stats.rules.get(RuleId::SelectSameArms), 0);
        assert!(fragment
            .nodes
            .iter()
            .any(|node| matches!(node, Node::Select { dst, .. } if *dst == selected)));
    }
}
