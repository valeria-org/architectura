import Std

/-!
# Scoped CFG completion and outer-value reference obligations

This module models the safety boundary required by destructive whole-function
transforms.  It deliberately does not model the Rust optimizer: instead it
states the certificates a faithful implementation must supply before a CFG may
be transformed and after fragment-local value aliases are applied.
-/

namespace Archsem

/-- Identity of the discovery snapshot for which a CFG was sealed. -/
structure CfgSeal where
  scopeLower : Nat
  scopeUpper : Nat
  codeEpoch : Nat
  generation : Nat
  deriving DecidableEq, Repr

def CfgSeal.contains (stamp : CfgSeal) (address : Nat) : Prop :=
  stamp.scopeLower ≤ address ∧ address < stamp.scopeUpper

/-- A local SSA value referenced by a containing block/function boundary. -/
structure CfgValueRef where
  fragment : Nat
  value : Nat
  deriving DecidableEq, Repr

/-- Control targets relevant to discovery closure. -/
inductive CfgTarget where
  | block (id : Nat)
  /-- `externalByPolicy` covers calls and other deliberately intraprocedural exits. -/
  | direct (address : Nat) (externalByPolicy : Bool)
  | unresolved
  deriving DecidableEq, Repr

/-- The part of a basic block needed by the completion/reference invariant. -/
structure CfgBlock where
  id : Nat
  pending : Bool
  targets : List CfgTarget
  produced : List CfgValueRef
  outerRefs : List CfgValueRef
  deriving DecidableEq, Repr

/-- A CFG carries an explicit entry identity and a seal rather than a scope-free completion bit. -/
structure CfgFunction where
  entry : Nat
  blocks : List CfgBlock
  completionSeal : Option CfgSeal
  deriving DecidableEq, Repr

def CfgFunction.hasBlock (function : CfgFunction) (id : Nat) : Prop :=
  ∃ block, block ∈ function.blocks ∧ block.id = id

/-- Structural conditions that make block identities and the entry unambiguous. -/
def CfgFunction.structurallyWellFormed (function : CfgFunction) : Prop :=
  (function.blocks.map CfgBlock.id).Nodup ∧ function.hasBlock function.entry

theorem CfgFunction.structurallyWellFormed_blocks_ne_nil
    {function : CfgFunction} (wellFormed : function.structurallyWellFormed) :
    function.blocks ≠ [] := by
  intro blocksEmpty
  have entryExists := wellFormed.2
  simp [CfgFunction.hasBlock, blocksEmpty] at entryExists

def CfgFunction.targetClosed (stamp : CfgSeal) (function : CfgFunction) : CfgTarget → Prop
  | .block id => function.hasBlock id
  | .direct address externalByPolicy =>
      externalByPolicy = true ∨ ¬ stamp.contains address
  | .unresolved => False

/-- Every containing-function reference occurs in this block's nonduplicated producer list. -/
def CfgBlock.referencesProduced (block : CfgBlock) : Prop :=
  block.produced.Nodup ∧
    ∀ reference, reference ∈ block.outerRefs → reference ∈ block.produced

/--
Completion is relative to one discovery scope/epoch/generation, has no pending
blocks or unresolved targets, and guarantees replayable outer references.
-/
def CfgFunction.completeAt (stamp : CfgSeal) (function : CfgFunction) : Prop :=
  function.completionSeal = some stamp ∧
    function.structurallyWellFormed ∧
      ∀ block, block ∈ function.blocks →
        block.pending = false ∧
        (∀ target, target ∈ block.targets → function.targetClosed stamp target) ∧
        block.referencesProduced

theorem CfgFunction.completeAt_blocks_ne_nil
    {function : CfgFunction} {stamp : CfgSeal}
    (complete : function.completeAt stamp) : function.blocks ≠ [] :=
  CfgFunction.structurallyWellFormed_blocks_ne_nil complete.2.1

/-- This modeled block-replacement operation invalidates the old completion witness. -/
def CfgFunction.replaceBlocks (function : CfgFunction)
    (blocks : List CfgBlock) : CfgFunction :=
  { function with blocks := blocks, completionSeal := none }

@[simp] theorem CfgFunction.replaceBlocks_not_complete
    (function : CfgFunction) (blocks : List CfgBlock) (stamp : CfgSeal) :
    ¬ (function.replaceBlocks blocks).completeAt stamp := by
  simp [CfgFunction.replaceBlocks, CfgFunction.completeAt]

/-- One function snapshot cannot be complete under two different seals. -/
theorem CfgFunction.completeAt_seal_unique
    {function : CfgFunction} {left right : CfgSeal}
    (leftComplete : function.completeAt left)
    (rightComplete : function.completeAt right) : left = right := by
  have equality : some left = some right := leftComplete.1.symm.trans rightComplete.1
  exact Option.some.inj equality

/-- Fragment optimization reports the final representative of an old value. -/
abbrev CfgValueMap := CfgValueRef → Option CfgValueRef

def CfgValueMap.resolve (mapping : CfgValueMap)
    (reference : CfgValueRef) : CfgValueRef :=
  match mapping reference with
  | some mapped => mapped
  | none => reference

/-- Every old outer reference must map to a surviving result producer. -/
def CfgValueMap.coversOuterRefs (mapping : CfgValueMap)
    (source result : CfgBlock) : Prop :=
  ∀ reference, reference ∈ source.outerRefs →
    ∃ mapped, mapping reference = some mapped ∧ mapped ∈ result.produced

/-- Install the result body while remapping all containing-function references. -/
def CfgBlock.installRemapped (source result : CfgBlock)
    (mapping : CfgValueMap) : CfgBlock :=
  { result with outerRefs := source.outerRefs.map mapping.resolve }

theorem CfgBlock.installRemapped_referencesProduced
    (source result : CfgBlock) (mapping : CfgValueMap)
    (resultUnique : result.produced.Nodup)
    (covered : mapping.coversOuterRefs source result) :
    (source.installRemapped result mapping).referencesProduced := by
  constructor
  · exact resultUnique
  · intro reference member
    rcases List.mem_map.mp member with ⟨old, oldMember, rfl⟩
    rcases covered old oldMember with ⟨mapped, mappedEq, mappedProduced⟩
    change mapping.resolve old ∈ result.produced
    simpa [CfgValueMap.resolve, mappedEq] using mappedProduced

/--
A checked destructive transform starts from a complete source, preserves entry
identity, and supplies each obligation needed to seal its result.  This is a
proof-obligation interface; it does not assert correspondence with executable
optimizer code or give the transform an operational semantics.
-/
structure CertifiedCfgTransform (source result : CfgFunction) (stamp : CfgSeal) : Prop where
  sourceComplete : source.completeAt stamp
  entryPreserved : result.entry = source.entry
  resultSeal : result.completionSeal = some stamp
  resultStructural : result.structurallyWellFormed
  resultPendingCleared :
    ∀ block, block ∈ result.blocks → block.pending = false
  resultTargetsClosed :
    ∀ block, block ∈ result.blocks →
      ∀ target, target ∈ block.targets → result.targetClosed stamp target
  resultReferencesProduced :
    ∀ block, block ∈ result.blocks → block.referencesProduced

theorem CertifiedCfgTransform.result_complete
    {source result : CfgFunction} {stamp : CfgSeal}
    (transform : CertifiedCfgTransform source result stamp) :
    result.completeAt stamp := by
  refine ⟨transform.resultSeal, transform.resultStructural, ?_⟩
  intro block member
  exact ⟨transform.resultPendingCleared block member,
    transform.resultTargetsClosed block member,
    transform.resultReferencesProduced block member⟩

theorem CertifiedCfgTransform.cannot_change_scope
    {source result : CfgFunction} {sourceSeal resultSeal : CfgSeal}
    (transform : CertifiedCfgTransform source result sourceSeal)
    (alsoComplete : result.completeAt resultSeal) : sourceSeal = resultSeal :=
  CfgFunction.completeAt_seal_unique transform.result_complete alsoComplete

end Archsem
