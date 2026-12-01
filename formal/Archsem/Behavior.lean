import Archsem.Rewrite

/-!
# Fragment observations and behavior sets

This is the architectural projection used by the simplifier theorem.  It keeps
effectful events, roots, terminal control, and the persistent-choice plan.  It
does not claim equality of internal evaluator events such as removable register
reads or floating-point helper nodes; those are represented only through live
expressions or through `deadPure` garbage.
-/

namespace Archsem

/-- Protected architectural event classes. -/
inductive EventKind where
  | memoryRead
  | memoryWrite
  | registerWrite
  | atomic
  | fence
  | checkpoint
  | opaque
  | explicitFault
  | conditionalTrap
  deriving DecidableEq, Repr

/-- Persistent choice metadata retained even when a value is not otherwise live. -/
structure ChoiceDecl where
  binding : ChoiceBinding
  scope : ChoiceScope
  width : Nat
  kind : Nat
  /-- `none` is unrestricted; `some values` is the exact finite domain. -/
  domain : Option (List Nat)
  deriving DecidableEq, Repr

/-- Complete event metadata is protected even when a profile hides the event. -/
structure EventContract where
  addressSpace : Option Nat
  addressWidth : Option Nat
  dataWidth : Option Nat
  addressableUnitBits : Option Nat
  endian : Option Nat
  guardOperand : Option Nat
  strictAddress : Bool
  strictData : Bool
  suppressesWhenFalse : Bool
  volatile : Bool
  mayFault : Bool
  atomicClass : Option Nat
  ordering : Nat
  scope : Nat
  transaction : Nat
  progress : Nat
  opaqueBarrier : Bool
  deriving DecidableEq, Repr

/-- One effect whose stable identity and authored order are protected. -/
structure ProtectedEvent where
  id : Nat
  kind : EventKind
  origin : Nat
  contract : EventContract
  operands : List PackedExpr

/-- A caller-visible value root. -/
structure Root where
  id : Nat
  value : PackedExpr

/-- The terminal shape and all values needed to materialize it. -/
structure Control where
  tag : Nat
  operands : List PackedExpr

/-- An unreachable removable-pure definition retained only for mapping/reporting. -/
structure PureSite where
  id : Nat
  origin : Nat
  removable : Bool
  value : PackedExpr

/--
Denotational fragment. `admissible` carries initial-state, choice-domain, and
provider preconditions. `deadPure` contains only definitions already proved
unreachable from events, roots, and control.
-/
structure Fragment where
  admissible : Env → Prop
  choicePlan : List ChoiceDecl
  events : List ProtectedEvent
  roots : List Root
  control : Control
  /-- Validated SSA producer IDs reachable from events, roots, or control. -/
  liveValueIds : List Nat
  deadPure : List PureSite

/-- Evidence produced by liveness validation before pure definitions may be dropped. -/
structure DceCertificate (fragment : Fragment) : Prop where
  removable : ∀ site, site ∈ fragment.deadPure → site.removable = true
  unreachable : ∀ site, site ∈ fragment.deadPure → site.id ∉ fragment.liveValueIds

/-- Caller-selected architectural observation profile. -/
structure ObservationProfile where
  observeEvent : EventKind → Bool
  observeRoot : Nat → Bool
  observeControl : Bool

namespace ObservationProfile

def full : ObservationProfile where
  observeEvent := fun _ => true
  observeRoot := fun _ => true
  observeControl := true

end ObservationProfile

/-- Evaluated heterogeneous event. -/
structure ObservedEvent where
  id : Nat
  kind : EventKind
  origin : Nat
  contract : EventContract
  operands : List PackedValue
  resolution : EventResolution

/-- Evaluated caller root. -/
structure ObservedRoot where
  id : Nat
  value : PackedValue

/-- Evaluated terminal control. -/
structure ObservedControl where
  tag : Nat
  operands : List PackedValue

/-- The execution visible under one profile. -/
structure Observation where
  events : List ObservedEvent
  roots : List ObservedRoot
  control : Option ObservedControl

private def evalPackedList : List PackedExpr → Env → Eval (List PackedValue)
  | [], _ => .value []
  | expression :: rest, env =>
      (PackedExpr.eval expression env).bind fun value =>
        (evalPackedList rest env).map (value :: ·)

private def evalEvent (event : ProtectedEvent) (env : Env) : Eval ObservedEvent :=
  (evalPackedList event.operands env).map fun operands =>
    ⟨event.id, event.kind, event.origin, event.contract, operands, env.event event.id⟩

private def evalEvents : List ProtectedEvent → Env → Eval (List ObservedEvent)
  | [], _ => .value []
  | event :: rest, env =>
      (evalEvent event env).bind fun observed =>
        (evalEvents rest env).map (observed :: ·)

private def evalRoot (root : Root) (env : Env) : Eval ObservedRoot :=
  (PackedExpr.eval root.value env).map fun value => ⟨root.id, value⟩

private def evalRoots : List Root → Env → Eval (List ObservedRoot)
  | [], _ => .value []
  | root :: rest, env =>
      (evalRoot root env).bind fun observed =>
        (evalRoots rest env).map (observed :: ·)

private def evalControl (control : Control) (env : Env) : Eval ObservedControl :=
  (evalPackedList control.operands env).map fun operands =>
    ⟨control.tag, operands⟩

/--
Execute every protected event and terminal dependency, then project the trace.
An unobserved protected event still executes; an unselected pure root does not.
-/
def Fragment.run (profile : ObservationProfile) (fragment : Fragment)
    (env : Env) : Eval Observation :=
  (evalEvents fragment.events env).bind fun events =>
    let visibleEvents := events.filter fun event => profile.observeEvent event.kind
    let visibleRoots := fragment.roots.filter fun root => profile.observeRoot root.id
    (evalRoots visibleRoots env).bind fun roots =>
      (evalControl fragment.control env).map fun control =>
        { events := visibleEvents
          roots := roots
          control := if profile.observeControl then some control else none }

/-- Site/correlation shape required by the choice scope. -/
def ChoiceDecl.bindingValid (declaration : ChoiceDecl) : Prop :=
  match declaration.scope, declaration.binding with
  | .freshPerObservation, .site _ => True
  | .producedValue, .site _ => True
  | .instructionExecution, .correlated .instructionExecution _ => True
  | .executionSession, .correlated .executionSession _ => True
  | .machineProfile, .correlated .machineProfile _ => True
  | .externallySupplied, .correlated .externallySupplied _ => True
  | _, _ => False

/-- The selected value satisfies the declaration's finite domain, when present. -/
def ChoiceDecl.accepts (declaration : ChoiceDecl) (env : Env) : Prop :=
  declaration.bindingValid ∧
    match declaration.domain with
    | none => True
    | some values => (env.choice declaration.binding declaration.width).toNat ∈ values

def Fragment.choicePlanAdmits (fragment : Fragment) (env : Env) : Prop :=
  ∀ declaration, declaration ∈ fragment.choicePlan → declaration.accepts env

def Fragment.environmentAdmissible (fragment : Fragment) (env : Env) : Prop :=
  fragment.admissible env ∧ fragment.choicePlanAdmits env

/-- The behavior set from `SEMANTICS.md` section 7 for this observation projection. -/
def Fragment.behaviors (profile : ObservationProfile) (fragment : Fragment) :
    Eval Observation → Prop :=
  fun outcome => ∃ env, fragment.environmentAdmissible env ∧
    fragment.run profile env = outcome

/-! ## Applying a proof-carrying expression rewrite -/

def PackedExpr.rewrite (rewriter : Rewriter) (packed : PackedExpr) : PackedExpr :=
  ⟨packed.width, rewriter.rewrite packed.expression⟩

/-- The exact proof trace used to rewrite this packed expression. -/
def PackedExpr.rewriteRules (rewriter : Rewriter) (packed : PackedExpr) : List RuleId :=
  rewriter.rules packed.expression

@[simp] theorem PackedExpr.eval_rewrite (rewriter : Rewriter)
    (packed : PackedExpr) (env : Env) :
    (packed.rewrite rewriter).eval env = packed.eval env := by
  unfold PackedExpr.rewrite PackedExpr.eval
  rw [rewriter.sound]
  cases Expr.eval packed.expression env <;> rfl

def ProtectedEvent.rewrite (rewriter : Rewriter)
    (event : ProtectedEvent) : ProtectedEvent :=
  { event with operands := event.operands.map (PackedExpr.rewrite rewriter) }

def PureSite.rewrite (rewriter : Rewriter) (site : PureSite) : PureSite :=
  { site with value := site.value.rewrite rewriter }

def Root.rewrite (rewriter : Rewriter) (root : Root) : Root :=
  { root with value := root.value.rewrite rewriter }

def Control.rewrite (rewriter : Rewriter) (control : Control) : Control :=
  { control with operands := control.operands.map (PackedExpr.rewrite rewriter) }

/-- Rewrite every live use while retaining protected structure and metadata. -/
def Fragment.rewrite (rewriter : Rewriter) (fragment : Fragment) : Fragment :=
  { fragment with
      events := fragment.events.map (ProtectedEvent.rewrite rewriter)
      roots := fragment.roots.map (Root.rewrite rewriter)
      control := fragment.control.rewrite rewriter
      deadPure := fragment.deadPure.map (PureSite.rewrite rewriter) }

/--
Rule chronology in the same stable event/root/control/dead-ledger traversal used
by `Fragment.rewrite`; every entry comes from the certificate for that operand.
-/
def Fragment.rewriteRules (rewriter : Rewriter) (fragment : Fragment) : List RuleId :=
  (fragment.events.flatMap fun event =>
      event.operands.flatMap (PackedExpr.rewriteRules rewriter)) ++
    (fragment.roots.flatMap fun root => root.value.rewriteRules rewriter) ++
    fragment.control.operands.flatMap (PackedExpr.rewriteRules rewriter) ++
    (fragment.deadPure.flatMap fun site => site.value.rewriteRules rewriter)

/-- Delete only definitions already classified as unreachable removable-pure garbage. -/
def Fragment.dce (fragment : Fragment) : Fragment :=
  { fragment with deadPure := [] }

/-- The strict directed transform: certified live rewrites followed by pure DCE. -/
def Fragment.strictNormalize (rewriter : Rewriter) (fragment : Fragment)
    (_certificate : DceCertificate fragment) : Fragment :=
  (fragment.rewrite rewriter).dce

private theorem evalPackedList_rewrite (rewriter : Rewriter)
    (expressions : List PackedExpr) (env : Env) :
    evalPackedList (expressions.map (PackedExpr.rewrite rewriter)) env =
      evalPackedList expressions env := by
  induction expressions with
  | nil => rfl
  | cons expression rest ih =>
      simp only [List.map_cons, evalPackedList]
      rw [PackedExpr.eval_rewrite, ih]

private theorem evalEvent_rewrite (rewriter : Rewriter)
    (event : ProtectedEvent) (env : Env) :
    evalEvent (event.rewrite rewriter) env = evalEvent event env := by
  unfold ProtectedEvent.rewrite evalEvent
  rw [evalPackedList_rewrite]

private theorem evalEvents_rewrite (rewriter : Rewriter)
    (events : List ProtectedEvent) (env : Env) :
    evalEvents (events.map (ProtectedEvent.rewrite rewriter)) env =
      evalEvents events env := by
  induction events with
  | nil => rfl
  | cons event rest ih =>
      simp only [List.map_cons, evalEvents]
      rw [evalEvent_rewrite, ih]

private theorem evalRoot_rewrite (rewriter : Rewriter) (root : Root) (env : Env) :
    evalRoot (root.rewrite rewriter) env = evalRoot root env := by
  unfold Root.rewrite evalRoot
  rw [PackedExpr.eval_rewrite]

private theorem evalRoots_rewrite (rewriter : Rewriter)
    (roots : List Root) (env : Env) :
    evalRoots (roots.map (Root.rewrite rewriter)) env = evalRoots roots env := by
  induction roots with
  | nil => rfl
  | cons root rest ih =>
      simp only [List.map_cons, evalRoots]
      rw [evalRoot_rewrite, ih]

private theorem evalControl_rewrite (rewriter : Rewriter)
    (control : Control) (env : Env) :
    evalControl (control.rewrite rewriter) env = evalControl control env := by
  unfold Control.rewrite evalControl
  rw [evalPackedList_rewrite]

theorem Fragment.run_rewrite (rewriter : Rewriter) (profile : ObservationProfile)
    (fragment : Fragment) (env : Env) :
    (fragment.rewrite rewriter).run profile env = fragment.run profile env := by
  unfold Fragment.rewrite Fragment.run
  rw [evalEvents_rewrite]
  have rootsFilter :
      (fragment.roots.map (Root.rewrite rewriter)).filter
          (fun root => profile.observeRoot root.id) =
        (fragment.roots.filter (fun root => profile.observeRoot root.id)).map
          (Root.rewrite rewriter) := by
    induction fragment.roots with
    | nil => rfl
    | cons root rest ih =>
        simp only [List.map_cons, List.filter_cons]
        by_cases visible : profile.observeRoot root.id <;>
          simp [visible, Root.rewrite, ih]
  cases eventResult : evalEvents fragment.events env with
  | invalid reason =>
      simp [Eval.bind]
  | value events =>
      simp only [Eval.bind_value]
      rw [rootsFilter, evalRoots_rewrite]
      cases rootResult :
          evalRoots (fragment.roots.filter fun root => profile.observeRoot root.id) env with
      | invalid reason =>
          simp [Eval.bind]
      | value roots =>
          simp only [Eval.bind_value]
          rw [evalControl_rewrite]

@[simp] theorem Fragment.run_dce (profile : ObservationProfile)
    (fragment : Fragment) (env : Env) :
    fragment.dce.run profile env = fragment.run profile env := rfl

/-- Strong pointwise preservation under the same initial state and choices. -/
theorem Fragment.run_strictNormalize (rewriter : Rewriter)
    (profile : ObservationProfile) (fragment : Fragment)
    (certificate : DceCertificate fragment) (env : Env) :
    (fragment.strictNormalize rewriter certificate).run profile env = fragment.run profile env := by
  unfold Fragment.strictNormalize
  rw [Fragment.run_dce, Fragment.run_rewrite]

/-- Pointwise equality lifts to equality of behavior sets for every profile. -/
theorem Fragment.behaviors_strictNormalize (rewriter : Rewriter)
    (profile : ObservationProfile) (fragment : Fragment)
    (certificate : DceCertificate fragment) :
    (fragment.strictNormalize rewriter certificate).behaviors profile =
      fragment.behaviors profile := by
  funext outcome
  apply propext
  constructor
  · rintro ⟨env, admissible, observed⟩
    exact ⟨env, admissible,
      (Fragment.run_strictNormalize rewriter profile fragment certificate env).symm.trans observed⟩
  · rintro ⟨env, admissible, observed⟩
    exact ⟨env, admissible,
      (Fragment.run_strictNormalize rewriter profile fragment certificate env).trans observed⟩

/-! ## Structural obligations independent of denotational equality -/

structure ProtectedShape where
  eventContracts : List (Nat × EventKind × EventContract)
  controlTag : Nat
  deriving DecidableEq, Repr

def Fragment.protectedShape (fragment : Fragment) : ProtectedShape :=
  ⟨fragment.events.map fun event => (event.id, event.kind, event.contract),
    fragment.control.tag⟩

@[simp] theorem Fragment.protectedShape_rewrite (rewriter : Rewriter)
    (fragment : Fragment) :
    (fragment.rewrite rewriter).protectedShape = fragment.protectedShape := by
  simp [Fragment.rewrite, Fragment.protectedShape, ProtectedEvent.rewrite]
  rfl

@[simp] theorem Fragment.protectedShape_dce (fragment : Fragment) :
    fragment.dce.protectedShape = fragment.protectedShape := rfl

theorem Fragment.protectedShape_strictNormalize (rewriter : Rewriter)
    (fragment : Fragment) (certificate : DceCertificate fragment) :
    (fragment.strictNormalize rewriter certificate).protectedShape =
      fragment.protectedShape := by
  simp [Fragment.strictNormalize]

@[simp] theorem Fragment.choicePlan_rewrite (rewriter : Rewriter)
    (fragment : Fragment) :
    (fragment.rewrite rewriter).choicePlan = fragment.choicePlan := rfl

@[simp] theorem Fragment.choicePlan_dce (fragment : Fragment) :
    fragment.dce.choicePlan = fragment.choicePlan := rfl

theorem Fragment.choicePlan_strictNormalize (rewriter : Rewriter)
    (fragment : Fragment) (certificate : DceCertificate fragment) :
    (fragment.strictNormalize rewriter certificate).choicePlan = fragment.choicePlan := by
  rfl

end Archsem
