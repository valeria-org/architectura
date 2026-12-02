//! Fidelity retained on solver-neutral symbolic expressions.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use architectura_core::{
    ChoiceKind, ChoiceKinds, DeterminismClass, FidelityReasons, ObservableFacets, SemanticCoverage,
    SemanticFidelity, ValidationEvidence,
};

use crate::symex::expr::ExprKind;
use crate::symex::{ExprArena, ExprError, ExprId};

/// Local fidelity declarations and non-expression dependencies for one symbolic
/// program. Effective fidelity is derived on demand, so later conservative
/// annotations on a hash-consed node cannot leave its dependants stale.
#[derive(Clone, Default, Debug)]
pub struct SymbolicFidelity {
    local: BTreeMap<ExprId, SemanticFidelity>,
    extra_dependencies: BTreeMap<ExprId, BTreeSet<ExprId>>,
}

impl SymbolicFidelity {
    pub fn local(&self, expression: ExprId) -> Option<SemanticFidelity> {
        self.local.get(&expression).copied()
    }

    pub fn extra_dependencies(&self, expression: ExprId) -> Option<&BTreeSet<ExprId>> {
        self.extra_dependencies.get(&expression)
    }

    /// Conservatively derive fidelity through both pure expression children and
    /// declared event dependencies (for example, a load result's address).
    pub fn expression(
        &self,
        arena: &ExprArena,
        root: ExprId,
    ) -> Result<SemanticFidelity, ExprError> {
        #[derive(Clone, Copy)]
        enum Frame {
            Enter(ExprId),
            Exit(ExprId),
        }

        let mut result = HashMap::<ExprId, SemanticFidelity>::new();
        let mut stack = vec![Frame::Enter(root)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(expression) => {
                    if result.contains_key(&expression) {
                        continue;
                    }
                    let node = arena.node(expression)?;
                    stack.push(Frame::Exit(expression));
                    for dependency in self.dependencies(expression, &node.kind).rev() {
                        if !result.contains_key(&dependency) {
                            stack.push(Frame::Enter(dependency));
                        }
                    }
                }
                Frame::Exit(expression) => {
                    let node = arena.node(expression)?;
                    let mut fidelity = self
                        .local(expression)
                        .unwrap_or_else(|| neutral_exact(ObservableFacets::NONE));
                    if let ExprKind::Choice(spec) = &node.kind {
                        fidelity = fidelity.dependency_join(choice_fidelity(spec.request.kind));
                    }
                    for dependency in self.dependencies(expression, &node.kind) {
                        fidelity = fidelity.dependency_join(result[&dependency]);
                    }
                    result.insert(expression, fidelity);
                }
            }
        }
        Ok(result[&root])
    }

    pub(crate) fn effective_for_order(
        &self,
        arena: &ExprArena,
        order: &[ExprId],
    ) -> Result<HashMap<ExprId, SemanticFidelity>, ExprError> {
        let mut result = HashMap::with_capacity(order.len());
        for &expression in order {
            let node = arena.node(expression)?;
            let mut fidelity = self
                .local(expression)
                .unwrap_or_else(|| neutral_exact(ObservableFacets::NONE));
            if let ExprKind::Choice(spec) = &node.kind {
                fidelity = fidelity.dependency_join(choice_fidelity(spec.request.kind));
            }
            for dependency in self.dependencies(expression, &node.kind) {
                let Some(dependency) = result.get(&dependency).copied() else {
                    return Err(ExprError::InvalidExpr { id: dependency });
                };
                fidelity = fidelity.dependency_join(dependency);
            }
            result.insert(expression, fidelity);
        }
        Ok(result)
    }

    pub(crate) fn annotate(&mut self, expression: ExprId, fidelity: SemanticFidelity) {
        self.local
            .entry(expression)
            .and_modify(|current| *current = current.dependency_join(fidelity))
            .or_insert(fidelity);
    }

    pub(crate) fn add_dependencies(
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

    fn dependencies(
        &self,
        expression: ExprId,
        kind: &ExprKind,
    ) -> impl DoubleEndedIterator<Item = ExprId> {
        let mut dependencies = kind.inputs();
        dependencies.extend(
            self.extra_dependencies
                .get(&expression)
                .into_iter()
                .flatten()
                .copied(),
        );
        dependencies.sort_unstable();
        dependencies.dedup();
        dependencies.into_iter()
    }
}

pub(crate) fn neutral_exact(facets: ObservableFacets) -> SemanticFidelity {
    SemanticFidelity::exact(facets, DeterminismClass::Deterministic)
        .with_evidence(ValidationEvidence::ALL)
}

pub(crate) fn opaque(facets: ObservableFacets, reasons: FidelityReasons) -> SemanticFidelity {
    SemanticFidelity {
        coverage: SemanticCoverage::OpaqueDataflow,
        determinism: DeterminismClass::Unknown,
        choice_kinds: ChoiceKinds::NONE,
        facets,
        approximation: architectura_core::ApproximationDirection::Unknown,
        evidence: ValidationEvidence::ALL,
        reasons,
    }
}

fn choice_fidelity(kind: ChoiceKind) -> SemanticFidelity {
    let determinism = match kind {
        ChoiceKind::ImplementationDefined => DeterminismClass::ImplementationDefined,
        ChoiceKind::Environment | ChoiceKind::Entropy => DeterminismClass::EnvironmentInput,
        ChoiceKind::Unspecified
        | ChoiceKind::ConstrainedUnpredictable
        | ChoiceKind::Uninitialized => DeterminismClass::ArchitecturalChoice,
        _ => DeterminismClass::Unknown,
    };
    SemanticFidelity::exact(ObservableFacets::NONE, determinism)
        .with_choice_kinds(ChoiceKinds::from_kind(kind))
        .with_evidence(ValidationEvidence::ALL)
}

#[cfg(test)]
mod tests {
    use architectura_core::{ChoiceDomain, ChoiceRequest, ChoiceScope};

    use super::*;

    #[test]
    fn choice_and_opaque_dependencies_reach_a_derived_term() {
        let mut arena = ExprArena::new(16);
        let choice = arena
            .choice(ChoiceRequest {
                bits: 64,
                kind: ChoiceKind::Environment,
                scope: ChoiceScope::ExternallySupplied,
                correlation: Some(architectura_core::ChoiceKey::new(1)),
                domain: ChoiceDomain::Any,
            })
            .unwrap();
        let opaque_value = arena.fresh_symbol(64).unwrap();
        let sum = arena
            .binop(architectura_core::BinOp::Add, choice, opaque_value, 64)
            .unwrap();

        let mut fidelity = SymbolicFidelity::default();
        fidelity.annotate(
            opaque_value,
            opaque(
                ObservableFacets::EXTERNAL,
                FidelityReasons::OPAQUE_PRIMITIVE,
            ),
        );
        let effective = fidelity.expression(&arena, sum).unwrap();
        assert!(effective
            .choice_kinds
            .contains_kind(ChoiceKind::Environment));
        assert!(effective
            .reasons
            .contains(FidelityReasons::OPAQUE_PRIMITIVE));
    }

    #[test]
    fn event_only_dependencies_are_not_lost_from_symbolic_results() {
        let mut arena = ExprArena::new(8);
        let address = arena.fresh_symbol(64).unwrap();
        let result = arena.fresh_symbol(32).unwrap();
        let mut fidelity = SymbolicFidelity::default();
        fidelity.annotate(
            address,
            opaque(
                ObservableFacets::MEMORY,
                FidelityReasons::MISSING_ARCHITECTURAL_STATE,
            ),
        );
        fidelity.add_dependencies(result, [address]);

        assert!(fidelity
            .expression(&arena, result)
            .unwrap()
            .reasons
            .contains(FidelityReasons::MISSING_ARCHITECTURAL_STATE));
    }
}
