//! Bounded, solver-neutral dependency, provenance, and expression statistics.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use architectura_core::{BinOp, CmpOp, RegisterId, SemanticSite, UnOp};

use crate::symex::expr::ExprKind;
use crate::symex::{ExprArena, ExprError, ExprId, SymbolId};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Default admission policy for one dependency/provenance query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpressionAnalysisLimits {
    pub max_nodes: usize,
    pub max_depth: usize,
    pub max_symbol_dependencies: usize,
    pub max_origins_per_expression: usize,
}

impl Default for ExpressionAnalysisLimits {
    fn default() -> Self {
        Self {
            max_nodes: 100_000,
            max_depth: 4_096,
            max_symbol_dependencies: 100_000,
            max_origins_per_expression: 256,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExpressionAnalysisResource {
    Nodes,
    Depth,
    SymbolDependencies,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExpressionAnalysisError {
    Expression(ExprError),
    LimitExceeded {
        resource: ExpressionAnalysisResource,
        attempted: usize,
        limit: usize,
    },
}

impl fmt::Display for ExpressionAnalysisError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Expression(error) => error.fmt(formatter),
            Self::LimitExceeded {
                resource,
                attempted,
                limit,
            } => write!(
                formatter,
                "expression-analysis {resource:?} usage {attempted} exceeds limit {limit}"
            ),
        }
    }
}

impl std::error::Error for ExpressionAnalysisError {}

impl From<ExprError> for ExpressionAnalysisError {
    fn from(error: ExprError) -> Self {
        Self::Expression(error)
    }
}

/// Architecture-neutral source attached to a symbolic expression.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum SymbolicOrigin {
    SemanticSite(SemanticSite),
    ArchitecturalInput { register: RegisterId, bits: u16 },
    BlockInput { register: RegisterId, bits: u16 },
    ArchitecturalUnknown { register: RegisterId, bits: u16 },
}

/// Effective provenance of a complete expression DAG.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ExpressionProvenance {
    pub origins: Vec<SymbolicOrigin>,
    pub truncated: bool,
}

#[derive(Clone, Debug, Default)]
struct LocalOrigins {
    origins: BTreeSet<SymbolicOrigin>,
    truncated: bool,
}

/// Context-owned provenance declarations and non-expression dependencies.
#[derive(Clone, Debug)]
pub struct SymbolicProvenance {
    max_local_origins_per_expression: usize,
    local: BTreeMap<ExprId, LocalOrigins>,
    extra_dependencies: BTreeMap<ExprId, BTreeSet<ExprId>>,
}

impl Default for SymbolicProvenance {
    fn default() -> Self {
        Self::new(64)
    }
}

impl SymbolicProvenance {
    pub fn new(max_local_origins_per_expression: usize) -> Self {
        Self {
            max_local_origins_per_expression,
            local: BTreeMap::new(),
            extra_dependencies: BTreeMap::new(),
        }
    }

    pub const fn max_local_origins_per_expression(&self) -> usize {
        self.max_local_origins_per_expression
    }

    pub fn local(&self, expression: ExprId) -> Option<ExpressionProvenance> {
        self.local
            .get(&expression)
            .map(|local| ExpressionProvenance {
                origins: local.origins.iter().cloned().collect(),
                truncated: local.truncated,
            })
    }

    pub fn extra_dependencies(&self, expression: ExprId) -> Option<&BTreeSet<ExprId>> {
        self.extra_dependencies.get(&expression)
    }

    pub fn expression(
        &self,
        arena: &ExprArena,
        root: ExprId,
        limits: &ExpressionAnalysisLimits,
    ) -> Result<ExpressionProvenance, ExpressionAnalysisError> {
        let slice = dependency_slice_with(arena, &[root], limits, |expression| {
            self.extra_dependencies(expression)
                .into_iter()
                .flatten()
                .copied()
        })?;
        let mut effective = HashMap::<ExprId, ExpressionProvenance>::new();
        for expression in &slice.expressions {
            let node = arena.node(*expression)?;
            let mut origins = BTreeSet::new();
            let mut truncated = false;
            if let Some(local) = self.local.get(expression) {
                origins.extend(local.origins.iter().cloned());
                truncated |= local.truncated;
            }
            for dependency in expression_dependencies(*expression, &node.kind, |candidate| {
                self.extra_dependencies(candidate)
            }) {
                let dependency = &effective[&dependency];
                truncated |= dependency.truncated;
                for origin in &dependency.origins {
                    if origins.len() >= limits.max_origins_per_expression
                        && !origins.contains(origin)
                    {
                        truncated = true;
                        break;
                    }
                    origins.insert(origin.clone());
                }
            }
            while origins.len() > limits.max_origins_per_expression {
                let last = origins
                    .last()
                    .cloned()
                    .expect("an oversized set is non-empty");
                origins.remove(&last);
                truncated = true;
            }
            effective.insert(
                *expression,
                ExpressionProvenance {
                    origins: origins.into_iter().collect(),
                    truncated,
                },
            );
        }
        Ok(effective
            .remove(&root)
            .expect("the slice includes its root"))
    }

    pub(crate) fn effective_for_order(
        &self,
        arena: &ExprArena,
        order: &[ExprId],
        max_origins_per_expression: usize,
    ) -> Result<HashMap<ExprId, ExpressionProvenance>, ExprError> {
        let mut effective = HashMap::<ExprId, ExpressionProvenance>::with_capacity(order.len());
        for &expression in order {
            let node = arena.node(expression)?;
            let mut origins = BTreeSet::new();
            let mut truncated = false;
            if let Some(local) = self.local.get(&expression) {
                origins.extend(local.origins.iter().cloned());
                truncated |= local.truncated;
            }
            for dependency in expression_dependencies(expression, &node.kind, |candidate| {
                self.extra_dependencies(candidate)
            }) {
                let Some(dependency) = effective.get(&dependency) else {
                    return Err(ExprError::InvalidExpr { id: dependency });
                };
                truncated |= dependency.truncated;
                for origin in &dependency.origins {
                    if origins.len() >= max_origins_per_expression && !origins.contains(origin) {
                        truncated = true;
                        break;
                    }
                    origins.insert(origin.clone());
                }
            }
            while origins.len() > max_origins_per_expression {
                let last = origins
                    .last()
                    .cloned()
                    .expect("an oversized set is non-empty");
                origins.remove(&last);
                truncated = true;
            }
            effective.insert(
                expression,
                ExpressionProvenance {
                    origins: origins.into_iter().collect(),
                    truncated,
                },
            );
        }
        Ok(effective)
    }

    /// Attach one stable origin without changing expression identity.
    pub fn annotate(&mut self, expression: ExprId, origin: SymbolicOrigin) {
        let local = self.local.entry(expression).or_default();
        if local.origins.contains(&origin) {
            return;
        }
        if local.origins.len() >= self.max_local_origins_per_expression {
            local.truncated = true;
            if let Some(largest) = local.origins.last().cloned()
                && origin < largest
            {
                local.origins.remove(&largest);
                local.origins.insert(origin);
            }
            return;
        }
        local.origins.insert(origin);
    }

    /// Copy already-computed effective provenance onto another expression.
    pub fn annotate_effective(&mut self, expression: ExprId, provenance: &ExpressionProvenance) {
        for origin in &provenance.origins {
            self.annotate(expression, origin.clone());
        }
        if provenance.truncated {
            self.local.entry(expression).or_default().truncated = true;
        }
    }

    /// Retain non-structural dependencies such as effect occurrences.
    pub fn add_dependencies(
        &mut self,
        expression: ExprId,
        dependencies: impl IntoIterator<Item = ExprId>,
    ) {
        // Fresh/event results and ordinary DAG nodes only depend on earlier
        // arena IDs. A same-or-later result means folding or identity reuse;
        // retaining that synthetic edge could create a metadata-only cycle.
        self.extra_dependencies
            .entry(expression)
            .or_default()
            .extend(
                dependencies
                    .into_iter()
                    .filter(|dependency| *dependency < expression),
            );
    }
}

/// Stable operator identity used by deterministic count vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ExpressionOperator {
    Constant,
    Symbol,
    Choice,
    Binary(BinOp),
    Unary(UnOp),
    Compare(CmpOp),
    ZeroExtend,
    SignExtend,
    Truncate,
    Select,
    SemanticProjection,
    Defined,
}

impl ExpressionOperator {
    pub fn stable_name(self) -> &'static str {
        expression_operator_key(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ExpressionOperatorCount {
    pub operator: ExpressionOperator,
    pub count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymbolDependency {
    pub symbol: SymbolId,
    pub name: Option<String>,
    pub bits: u16,
}

/// Deterministic aggregate facts for one reachable expression slice.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpressionStatistics {
    pub unique_nodes: usize,
    pub dependency_edges: usize,
    pub max_depth: usize,
    pub operators: Vec<ExpressionOperatorCount>,
    pub symbol_dependencies: Vec<SymbolDependency>,
    pub choice_nodes: usize,
    pub potentially_invalid_nodes: usize,
}

/// Reachable-only deterministic expression slice. IDs remain arena-local.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpressionDependencySlice {
    pub roots: Vec<ExprId>,
    pub expressions: Vec<ExprId>,
    pub statistics: ExpressionStatistics,
}

impl ExprArena {
    pub fn dependency_slice(
        &self,
        roots: &[ExprId],
        limits: &ExpressionAnalysisLimits,
    ) -> Result<ExpressionDependencySlice, ExpressionAnalysisError> {
        dependency_slice_with(self, roots, limits, |_| std::iter::empty())
    }
}

pub(crate) fn dependency_slice_with<I>(
    arena: &ExprArena,
    roots: &[ExprId],
    limits: &ExpressionAnalysisLimits,
    mut extra: impl FnMut(ExprId) -> I,
) -> Result<ExpressionDependencySlice, ExpressionAnalysisError>
where
    I: IntoIterator<Item = ExprId>,
{
    #[derive(Clone, Copy)]
    enum Frame {
        Enter(ExprId),
        Exit(ExprId),
    }

    let mut order = Vec::new();
    let mut done = HashSet::new();
    let mut scheduled = HashSet::new();
    for &root in roots {
        arena.node(root)?;
        if !scheduled.insert(root) {
            continue;
        }
        if scheduled.len() > limits.max_nodes {
            return Err(limit_error(
                ExpressionAnalysisResource::Nodes,
                scheduled.len(),
                limits.max_nodes,
            ));
        }
        let mut stack = vec![Frame::Enter(root)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(expression) => {
                    if done.contains(&expression) {
                        continue;
                    }
                    let node = arena.node(expression)?;
                    stack.push(Frame::Exit(expression));
                    let mut dependencies = node.kind.inputs();
                    dependencies.extend(extra(expression));
                    dependencies.sort_unstable();
                    dependencies.dedup();
                    for dependency in dependencies.into_iter().rev() {
                        if scheduled.insert(dependency) {
                            if scheduled.len() > limits.max_nodes {
                                return Err(limit_error(
                                    ExpressionAnalysisResource::Nodes,
                                    scheduled.len(),
                                    limits.max_nodes,
                                ));
                            }
                            stack.push(Frame::Enter(dependency));
                        }
                    }
                }
                Frame::Exit(expression) => {
                    if done.insert(expression) {
                        order.push(expression);
                    }
                }
            }
        }
    }
    if order.len() > limits.max_nodes {
        return Err(limit_error(
            ExpressionAnalysisResource::Nodes,
            order.len(),
            limits.max_nodes,
        ));
    }

    let mut depths = HashMap::<ExprId, usize>::new();
    let mut operator_counts = BTreeMap::<&'static str, (ExpressionOperator, usize)>::new();
    let mut symbols = BTreeMap::<SymbolId, SymbolDependency>::new();
    let mut edges = 0usize;
    let mut choice_nodes = 0usize;
    let mut potentially_invalid_nodes = 0usize;
    let mut max_depth = 0usize;
    for &expression in &order {
        let node = arena.node(expression)?;
        let mut dependencies = node.kind.inputs();
        dependencies.extend(extra(expression));
        dependencies.sort_unstable();
        dependencies.dedup();
        edges = edges.saturating_add(dependencies.len());
        let depth = dependencies
            .iter()
            .filter_map(|dependency| depths.get(dependency))
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        if depth > limits.max_depth {
            return Err(limit_error(
                ExpressionAnalysisResource::Depth,
                depth,
                limits.max_depth,
            ));
        }
        max_depth = max_depth.max(depth);
        depths.insert(expression, depth);

        let operator = expression_operator(&node.kind);
        let entry = operator_counts
            .entry(expression_operator_key(operator))
            .or_insert((operator, 0));
        entry.1 += 1;
        if matches!(node.kind, ExprKind::Choice(_)) {
            choice_nodes += 1;
        }
        if node.may_be_invalid {
            potentially_invalid_nodes += 1;
        }
        if let ExprKind::Symbol(symbol) = node.kind {
            symbols.entry(symbol).or_insert(SymbolDependency {
                symbol,
                name: arena.symbol_name(symbol).map(str::to_owned),
                bits: node.bits,
            });
            if symbols.len() > limits.max_symbol_dependencies {
                return Err(limit_error(
                    ExpressionAnalysisResource::SymbolDependencies,
                    symbols.len(),
                    limits.max_symbol_dependencies,
                ));
            }
        }
    }

    Ok(ExpressionDependencySlice {
        roots: roots.to_vec(),
        expressions: order,
        statistics: ExpressionStatistics {
            unique_nodes: depths.len(),
            dependency_edges: edges,
            max_depth,
            operators: operator_counts
                .into_values()
                .map(|(operator, count)| ExpressionOperatorCount { operator, count })
                .collect(),
            symbol_dependencies: symbols.into_values().collect(),
            choice_nodes,
            potentially_invalid_nodes,
        },
    })
}

fn expression_dependencies<'a>(
    expression: ExprId,
    kind: &ExprKind,
    extra: impl FnOnce(ExprId) -> Option<&'a BTreeSet<ExprId>>,
) -> Vec<ExprId> {
    let mut dependencies = kind.inputs();
    dependencies.extend(extra(expression).into_iter().flatten().copied());
    dependencies.sort_unstable();
    dependencies.dedup();
    dependencies
}

fn expression_operator(kind: &ExprKind) -> ExpressionOperator {
    match kind {
        ExprKind::Constant(_) => ExpressionOperator::Constant,
        ExprKind::Symbol(_) => ExpressionOperator::Symbol,
        ExprKind::Choice(_) => ExpressionOperator::Choice,
        ExprKind::Binary { op, .. } => ExpressionOperator::Binary(*op),
        ExprKind::Unary { op, .. } => ExpressionOperator::Unary(*op),
        ExprKind::Compare { op, .. } => ExpressionOperator::Compare(*op),
        ExprKind::Zext { .. } => ExpressionOperator::ZeroExtend,
        ExprKind::Sext { .. } => ExpressionOperator::SignExtend,
        ExprKind::Trunc { .. } => ExpressionOperator::Truncate,
        ExprKind::Select { .. } => ExpressionOperator::Select,
        ExprKind::SemanticProjection { .. } => ExpressionOperator::SemanticProjection,
    }
}

fn expression_operator_key(operator: ExpressionOperator) -> &'static str {
    match operator {
        ExpressionOperator::Constant => "00.constant",
        ExpressionOperator::Symbol => "01.symbol",
        ExpressionOperator::Choice => "02.choice",
        ExpressionOperator::Binary(op) => match op {
            BinOp::Add => "10.binary.add",
            BinOp::Sub => "10.binary.sub",
            BinOp::Mul => "10.binary.mul",
            BinOp::UDiv => "10.binary.udiv",
            BinOp::SDiv => "10.binary.sdiv",
            BinOp::URem => "10.binary.urem",
            BinOp::SRem => "10.binary.srem",
            BinOp::And => "10.binary.and",
            BinOp::Or => "10.binary.or",
            BinOp::Xor => "10.binary.xor",
            BinOp::AndNot => "10.binary.and_not",
            BinOp::OrNot => "10.binary.or_not",
            BinOp::Xnor => "10.binary.xnor",
            BinOp::Shl => "10.binary.shl",
            BinOp::LShr => "10.binary.lshr",
            BinOp::AShr => "10.binary.ashr",
            BinOp::Rol => "10.binary.rol",
            BinOp::Ror => "10.binary.ror",
            BinOp::AddSatS => "10.binary.add_sat_s",
            BinOp::AddSatU => "10.binary.add_sat_u",
            BinOp::SubSatS => "10.binary.sub_sat_s",
            BinOp::SubSatU => "10.binary.sub_sat_u",
            BinOp::MulWideU => "10.binary.mul_wide_u",
            BinOp::MulWideS => "10.binary.mul_wide_s",
            _ => "10.binary.future",
        },
        ExpressionOperator::Unary(op) => match op {
            UnOp::Not => "20.unary.not",
            UnOp::Neg => "20.unary.neg",
            UnOp::Popcnt => "20.unary.popcnt",
            UnOp::Clz => "20.unary.clz",
            UnOp::Ctz => "20.unary.ctz",
            UnOp::Bswap => "20.unary.bswap",
            _ => "20.unary.future",
        },
        ExpressionOperator::Compare(op) => match op {
            CmpOp::Eq => "30.compare.eq",
            CmpOp::Ne => "30.compare.ne",
            CmpOp::ULt => "30.compare.ult",
            CmpOp::ULe => "30.compare.ule",
            CmpOp::UGt => "30.compare.ugt",
            CmpOp::UGe => "30.compare.uge",
            CmpOp::SLt => "30.compare.slt",
            CmpOp::SLe => "30.compare.sle",
            CmpOp::SGt => "30.compare.sgt",
            CmpOp::SGe => "30.compare.sge",
            _ => "30.compare.future",
        },
        ExpressionOperator::ZeroExtend => "40.zero_extend",
        ExpressionOperator::SignExtend => "41.sign_extend",
        ExpressionOperator::Truncate => "42.truncate",
        ExpressionOperator::Select => "43.select",
        ExpressionOperator::Defined => "44.defined",
        ExpressionOperator::SemanticProjection => "45.semantic_projection",
    }
}

fn limit_error(
    resource: ExpressionAnalysisResource,
    attempted: usize,
    limit: usize,
) -> ExpressionAnalysisError {
    ExpressionAnalysisError::LimitExceeded {
        resource,
        attempted,
        limit,
    }
}

#[cfg(test)]
mod tests {
    use architectura_core::{BinOp, RegisterId};

    use super::*;

    #[test]
    fn dependency_slice_statistics_are_deterministic_and_reachable_only() {
        let mut arena = ExprArena::new(32);
        let left = arena.named_symbol("left", 32).unwrap();
        let right = arena.named_symbol("right", 32).unwrap();
        let sum = arena.binary(BinOp::Add, left, right).unwrap();
        let shifted = arena.binary(BinOp::Shl, sum, right).unwrap();
        let _unrelated = arena.named_symbol("unrelated", 511).unwrap();
        let limits = ExpressionAnalysisLimits::default();

        let first = arena.dependency_slice(&[shifted], &limits).unwrap();
        let second = arena.dependency_slice(&[shifted], &limits).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.statistics.unique_nodes, 4);
        assert_eq!(first.statistics.dependency_edges, 4);
        assert_eq!(first.statistics.max_depth, 3);
        assert_eq!(first.statistics.symbol_dependencies.len(), 2);
        assert_eq!(
            first
                .statistics
                .operators
                .iter()
                .find(|count| count.operator == ExpressionOperator::Binary(BinOp::Add))
                .map(|count| count.count),
            Some(1)
        );
    }

    #[test]
    fn node_depth_and_dependency_budgets_are_independent() {
        let mut arena = ExprArena::new(16);
        let left = arena.named_symbol("left", 8).unwrap();
        let right = arena.named_symbol("right", 8).unwrap();
        let sum = arena.binary(BinOp::Add, left, right).unwrap();
        let shifted = arena.binary(BinOp::Shl, sum, right).unwrap();
        for (limits, resource) in [
            (
                ExpressionAnalysisLimits {
                    max_nodes: 3,
                    ..ExpressionAnalysisLimits::default()
                },
                ExpressionAnalysisResource::Nodes,
            ),
            (
                ExpressionAnalysisLimits {
                    max_depth: 2,
                    ..ExpressionAnalysisLimits::default()
                },
                ExpressionAnalysisResource::Depth,
            ),
            (
                ExpressionAnalysisLimits {
                    max_symbol_dependencies: 1,
                    ..ExpressionAnalysisLimits::default()
                },
                ExpressionAnalysisResource::SymbolDependencies,
            ),
        ] {
            assert!(matches!(
                arena.dependency_slice(&[shifted], &limits),
                Err(ExpressionAnalysisError::LimitExceeded { resource: actual, .. })
                    if actual == resource
            ));
        }
    }

    #[test]
    fn provenance_union_is_sorted_bounded_and_marks_truncation() {
        let mut arena = ExprArena::new(8);
        let input = arena.named_symbol("input", 8).unwrap();
        let one = arena.imm(1, 8).unwrap();
        let sum = arena.binary(BinOp::Add, input, one).unwrap();
        let mut provenance = SymbolicProvenance::new(1);
        provenance.annotate(
            input,
            SymbolicOrigin::ArchitecturalInput {
                register: RegisterId::physical(2, 0),
                bits: 8,
            },
        );
        provenance.annotate(
            input,
            SymbolicOrigin::ArchitecturalInput {
                register: RegisterId::physical(1, 0),
                bits: 8,
            },
        );
        let effective = provenance
            .expression(&arena, sum, &ExpressionAnalysisLimits::default())
            .unwrap();
        assert_eq!(effective.origins.len(), 1);
        assert!(effective.truncated);
    }
}
