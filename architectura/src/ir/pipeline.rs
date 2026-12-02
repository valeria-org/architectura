use std::collections::BTreeMap;

use architectura_core::ArchManifest;

use crate::ir::function::Admission;
use crate::ir::{
    CfgSimplifyStats, EventOperation, EventSite, ExceptionalStateRoots, ExpressionForwardConfig,
    Function, FunctionDeletedPureMapping, FunctionError, FunctionEventMapping,
    FunctionTransformPass, FunctionValueSite, RegisterDceConfig, RegisterDceStats,
    RegisterSccpStats,
};

#[derive(Clone, Debug)]
pub struct FunctionOptimizeConfig {
    pub register_dce: RegisterDceConfig,
    pub expression_forward: ExpressionForwardConfig,
    pub max_iterations: usize,
    /// Which stages of the fixed-point loop run. Every stage is enabled by
    /// default; a disabled stage is skipped and reports nothing.
    pub passes: FunctionOptimizePasses,
}

/// The stages of [`Function::optimize_function`]'s fixed-point loop, in the
/// order each iteration runs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionOptimizePasses {
    /// Forward pure register expressions across fragments.
    pub expression_forward: bool,
    /// Register sparse conditional constant propagation. Skipped for a
    /// function with an open-world indirect target, whose CFG register SSA
    /// cannot close: an indirect transfer may re-enter any block.
    pub register_sccp: bool,
    /// Fold branches and switches on constant conditions and drop the blocks
    /// that become unreachable.
    pub constant_control_flow: bool,
    /// Eliminate register writes no read or exit observes.
    pub register_dce: bool,
}

impl FunctionOptimizePasses {
    /// Every stage.
    pub const ALL: Self = Self {
        expression_forward: true,
        register_sccp: true,
        constant_control_flow: true,
        register_dce: true,
    };
    /// No stage: the optimizer only validates.
    pub const NONE: Self = Self {
        expression_forward: false,
        register_sccp: false,
        constant_control_flow: false,
        register_dce: false,
    };
}

impl Default for FunctionOptimizePasses {
    fn default() -> Self {
        Self::ALL
    }
}

impl FunctionOptimizeConfig {
    pub fn strict() -> Self {
        Self::default()
    }

    /// Analysis policy under the explicit assumption that register state at a
    /// fault boundary is not observed. Memory/fault nodes themselves remain.
    pub fn assume_fault_boundary_register_state_unobserved() -> Self {
        Self {
            register_dce: RegisterDceConfig {
                exceptional_state: ExceptionalStateRoots::assume_unobserved(),
                ..RegisterDceConfig::default()
            },
            expression_forward:
                ExpressionForwardConfig::assume_fault_boundary_register_state_unobserved(),
            max_iterations: 8,
            passes: FunctionOptimizePasses::ALL,
        }
    }
}

impl Default for FunctionOptimizeConfig {
    fn default() -> Self {
        Self {
            register_dce: RegisterDceConfig::default(),
            expression_forward: ExpressionForwardConfig::strict(),
            max_iterations: 8,
            passes: FunctionOptimizePasses::ALL,
        }
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FunctionOptimizeStats {
    pub fixed_point_iterations: usize,
    pub register_reads_replaced: usize,
    pub expressions_forwarded: usize,
    pub register_writes_eliminated: usize,
    pub pure_nodes_eliminated: usize,
    pub branches_folded: usize,
    pub switches_folded: usize,
    pub blocks_removed: usize,
    pub mappings: crate::ir::FunctionTransformMappings,
}

impl Function {
    pub fn optimize_function(
        &mut self,
        arch: &ArchManifest,
        config: &FunctionOptimizeConfig,
    ) -> Result<FunctionOptimizeStats, FunctionError> {
        self.transactional_transform(|candidate| candidate.optimize_function_in_place(arch, config))
    }

    fn optimize_function_in_place(
        &mut self,
        arch: &ArchManifest,
        config: &FunctionOptimizeConfig,
    ) -> Result<FunctionOptimizeStats, FunctionError> {
        // A zero iteration budget is a validation-only request, not permission
        // to run one unreported destructive iteration. Keep the same admission
        // checks as nonzero runs so incompleteness cannot hide behind a budget.
        self.ensure_destructive_transform_allowed()?;
        self.validate()?;
        let mut total = FunctionOptimizeStats::default();
        if config.max_iterations == 0 {
            return Ok(total);
        }
        let mut stage_ordinal = 0;
        for iteration in 0..config.max_iterations {
            total.fixed_point_iterations += 1;
            let mut passes = config.passes;
            // Register SSA refuses an open-world CFG (an indirect transfer may
            // re-enter any block, so no phi is complete); propagating
            // constants there would be unsound. The other stages are local or
            // treat an indirect exit as exposing state, so they still run.
            if self
                .blocks()
                .values()
                .any(|block| block.terminator.has_indirect_target())
            {
                passes.register_sccp = false;
            }
            let (expressions, expression_deletions) = if passes.expression_forward {
                let input = PureNodeSnapshot::capture(self);
                let stats = self.forward_pure_register_expressions_in_place(
                    arch,
                    &config.expression_forward,
                    Admission::Prevalidated,
                )?;
                let deletions = input.deleted_by(&stats.mappings.events);
                (stats, deletions)
            } else {
                Default::default()
            };
            let (sccp, sccp_deletions) = if passes.register_sccp {
                let input = PureNodeSnapshot::capture(self);
                let stats =
                    self.propagate_register_constants_in_place(arch, Admission::Prevalidated)?;
                let deletions = input.deleted_by(&stats.mappings.events);
                (stats, deletions)
            } else {
                Default::default()
            };
            let (cfg, cfg_deletions) = if passes.constant_control_flow {
                let input = PureNodeSnapshot::capture(self);
                let stats =
                    self.simplify_constant_control_flow_in_place(Admission::Prevalidated)?;
                let deletions = input.deleted_by(&stats.mappings.events);
                (stats, deletions)
            } else {
                Default::default()
            };
            let (dce, dce_deletions) = if passes.register_dce {
                let input = PureNodeSnapshot::capture(self);
                let stats = self.eliminate_dead_register_writes_in_place(
                    arch,
                    &config.register_dce,
                    Admission::Prevalidated,
                )?;
                let deletions = input.deleted_by(&stats.mappings.events);
                (stats, deletions)
            } else {
                Default::default()
            };
            let fixed = expressions.register_reads_replaced == 0
                && sccp.register_reads_replaced == 0
                && cfg.branches_folded == 0
                && cfg.switches_folded == 0
                && cfg.blocks_removed == 0
                && dce.register_writes_eliminated == 0
                && dce.pure_nodes_eliminated == 0;
            accumulate(&mut total, &sccp, &cfg, &dce);
            total.register_reads_replaced += expressions.register_reads_replaced;
            total.expressions_forwarded += expressions.expressions_cloned;
            if passes.expression_forward {
                total.mappings.append_stage(
                    iteration,
                    stage_ordinal,
                    FunctionTransformPass::ExpressionForward,
                    expression_deletions,
                    expressions.mappings,
                );
                stage_ordinal += 1;
            }
            if passes.register_sccp {
                total.mappings.append_stage(
                    iteration,
                    stage_ordinal,
                    FunctionTransformPass::RegisterSccp,
                    sccp_deletions,
                    sccp.mappings,
                );
                stage_ordinal += 1;
            }
            if passes.constant_control_flow {
                total.mappings.append_stage(
                    iteration,
                    stage_ordinal,
                    FunctionTransformPass::ConstantControlFlow,
                    cfg_deletions,
                    cfg.mappings,
                );
                stage_ordinal += 1;
            }
            if passes.register_dce {
                total.mappings.append_stage(
                    iteration,
                    stage_ordinal,
                    FunctionTransformPass::RegisterDce,
                    dce_deletions,
                    dce.mappings,
                );
                stage_ordinal += 1;
            }
            if fixed {
                break;
            }
        }
        Ok(total)
    }
}

struct PureNodeSnapshot {
    nodes: BTreeMap<EventSite, Vec<FunctionValueSite>>,
}

impl PureNodeSnapshot {
    fn capture(function: &Function) -> Self {
        let mut nodes = BTreeMap::new();
        for (&block, body) in function.blocks() {
            for (fragment_index, fragment) in body.fragments.iter().enumerate() {
                for event in fragment.events() {
                    let EventOperation::Node(node) = event.operation else {
                        continue;
                    };
                    if !node.is_removable_pure() {
                        continue;
                    }
                    let source_event = EventSite {
                        block,
                        fragment: fragment_index,
                        event: event.identity.id,
                    };
                    let source_values = node
                        .outputs()
                        .into_iter()
                        .map(|value| FunctionValueSite {
                            block,
                            fragment: fragment_index,
                            value,
                        })
                        .collect();
                    nodes.insert(source_event, source_values);
                }
            }
        }
        Self { nodes }
    }

    fn deleted_by(&self, mappings: &[FunctionEventMapping]) -> Vec<FunctionDeletedPureMapping> {
        mappings
            .iter()
            .filter(|mapping| mapping.new.is_none())
            .filter_map(|mapping| {
                self.nodes.get(&mapping.old).cloned().map(|source_values| {
                    FunctionDeletedPureMapping {
                        source_event: mapping.old,
                        source_values,
                    }
                })
            })
            .collect()
    }
}

fn accumulate(
    total: &mut FunctionOptimizeStats,
    sccp: &RegisterSccpStats,
    cfg: &CfgSimplifyStats,
    dce: &RegisterDceStats,
) {
    total.register_reads_replaced += sccp.register_reads_replaced;
    total.register_writes_eliminated += dce.register_writes_eliminated;
    total.pure_nodes_eliminated += sccp.local_nodes_eliminated + dce.pure_nodes_eliminated;
    total.branches_folded += cfg.branches_folded;
    total.switches_folded += cfg.switches_folded;
    total.blocks_removed += cfg.blocks_removed;
}
