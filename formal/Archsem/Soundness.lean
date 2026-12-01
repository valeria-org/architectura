import Archsem.Behavior
import Archsem.Transaction

/-!
# Top-level directed-simplification theorem

This module packages semantic equivalence, protected structure, persistent
choice identity, liveness-certified pure deletion, complete root/event/origin
mappings, and rollback at one commit boundary.
-/

namespace Archsem

structure EventMapping where
  oldId : Nat
  oldOrigin : Nat
  newId : Option Nat
  newOrigin : Option Nat

structure RootMapping where
  oldId : Nat
  oldValue : PackedExpr
  newId : Option Nat
  newValue : Option PackedExpr

structure PureDeletion where
  oldId : Nat
  oldOrigin : Nat
  newId : Option Nat
  newOrigin : Option Nat

/-- Auditable report whose chronology is bundled with the certified rewriter. -/
structure TransformReport where
  chronologicalRules : List RuleId
  events : List EventMapping
  roots : List RootMapping
  deletedPure : List PureDeletion

def TransformReport.forFragment (rewriter : Rewriter) (source : Fragment) :
    TransformReport where
  chronologicalRules := source.rewriteRules rewriter
  events := source.events.map fun event =>
    ⟨event.id, event.origin, some event.id, some event.origin⟩
  roots := source.roots.map fun root =>
    ⟨root.id, root.value, some root.id, some (root.value.rewrite rewriter)⟩
  deletedPure := source.deadPure.map fun site =>
    ⟨site.id, site.origin, none, none⟩

structure SimplificationResult where
  fragment : Fragment
  report : TransformReport

/-- Successful strict simplification requires the validator's DCE certificate. -/
def strictSimplify (rewriter : Rewriter) (source : Fragment)
    (certificate : DceCertificate source) : SimplificationResult :=
  ⟨source.strictNormalize rewriter certificate,
    TransformReport.forFragment rewriter source⟩

@[simp] theorem strictSimplify_report_chronology
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source) :
    (strictSimplify rewriter source certificate).report.chronologicalRules =
      source.rewriteRules rewriter := rfl

@[simp] theorem strictSimplify_event_mapping_complete
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source) :
    (strictSimplify rewriter source certificate).report.events.length =
      source.events.length := by
  simp [strictSimplify, TransformReport.forFragment]

@[simp] theorem strictSimplify_root_mapping_complete
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source) :
    (strictSimplify rewriter source certificate).report.roots.length =
      source.roots.length := by
  simp [strictSimplify, TransformReport.forFragment]

@[simp] theorem strictSimplify_deletion_mapping_complete
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source) :
    (strictSimplify rewriter source certificate).report.deletedPure.length =
      source.deadPure.length := by
  simp [strictSimplify, TransformReport.forFragment]

theorem strictSimplify_event_mapping_identity
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source)
    (mapping : EventMapping)
    (member : mapping ∈ (strictSimplify rewriter source certificate).report.events) :
    mapping.newId = some mapping.oldId ∧
      mapping.newOrigin = some mapping.oldOrigin := by
  simp [strictSimplify, TransformReport.forFragment] at member
  rcases member with ⟨event, _, rfl⟩
  exact ⟨rfl, rfl⟩

theorem strictSimplify_root_mapping_identity
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source)
    (mapping : RootMapping)
    (member : mapping ∈ (strictSimplify rewriter source certificate).report.roots) :
    mapping.newId = some mapping.oldId := by
  simp [strictSimplify, TransformReport.forFragment] at member
  rcases member with ⟨root, _, rfl⟩
  rfl

theorem strictSimplify_pure_mapping_is_explicit_deletion
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source)
    (mapping : PureDeletion)
    (member : mapping ∈ (strictSimplify rewriter source certificate).report.deletedPure) :
    mapping.newId = none ∧ mapping.newOrigin = none := by
  simp [strictSimplify, TransformReport.forFragment] at member
  rcases member with ⟨site, _, rfl⟩
  exact ⟨rfl, rfl⟩

@[simp] theorem strictSimplify_removes_certified_pure_garbage
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source) :
    (strictSimplify rewriter source certificate).fragment.deadPure = [] := rfl

/--
Main model theorem.  It is pointwise stronger than set equality: the same
initial state, provider resolutions, and correlated choice assignment produce
the same projected execution before and after normalization.
-/
theorem simplifyFragment_behavior_equiv
    (rewriter : Rewriter) (source : Fragment) (certificate : DceCertificate source) :
    (∀ profile,
      (strictSimplify rewriter source certificate).fragment.behaviors profile =
        source.behaviors profile) ∧
    (strictSimplify rewriter source certificate).fragment.protectedShape =
      source.protectedShape ∧
    (strictSimplify rewriter source certificate).fragment.choicePlan =
      source.choicePlan := by
  refine ⟨?_, ?_, ?_⟩
  · intro profile
    exact Fragment.behaviors_strictNormalize rewriter profile source certificate
  · exact Fragment.protectedShape_strictNormalize rewriter source certificate
  · exact Fragment.choicePlan_strictNormalize rewriter source certificate

theorem simplifyFragment_failure_rolls_back
    (source : Fragment) (transform : Fragment → Except ε (Fragment × TransformReport))
    (error : ε) (failed : transform source = .error error) :
    transactionalCommit source (transform source) = source :=
  failed_transform_rolls_back source transform error failed

end Archsem
