import Archsem.Expr

/-!
# Proof-carrying local rewrites

This module is the trust boundary for the local rules selected by
`archsem-simplify`.  A Rust `RuleId` is telemetry, not evidence: every Lean
`Step` additionally carries a denotational equality which covers both exact
values and the precise invalid result.

Rules whose Rust implementation depends on known-bits, range, conversion, or
lane analysis are represented below, but can enter a certified rewrite only
through an explicit Lean proof.  In particular, no Boolean analysis answer is
coerced into a theorem.
-/

namespace Archsem

/-- The 31 stable rule identities from `archsem_simplify::RuleId`. -/
inductive RuleId where
  | ConstantFold
  | AddZero
  | SubZero
  | MulOne
  | MulZero
  | BitwiseIdentity
  | BitwiseAnnihilator
  | SameOperand
  | ShiftZero
  | DivideOne
  | RemainderOne
  | ConvertNoop
  | SelectConstant
  | SelectSameArms
  | CompareSameOperand
  | BooleanCompare
  | CompareInversion
  | CompareCanonicalOrder
  | SelectToMask
  | KnownMaskRedundant
  | KnownConstantResult
  | DoubleUnary
  | AffineCancellation
  | NegatedArithmetic
  | ComplementaryBitwise
  | ConversionChain
  | RotateInverse
  | ExtractInsertedLane
  | ExtractDisjointLane
  | InsertExtractedLane
  | OverwriteInsertedLane
  deriving DecidableEq, Repr

namespace RuleId

/-- An auditable enumeration used to keep the Lean and Rust vocabularies aligned. -/
def all : List RuleId :=
  [ ConstantFold, AddZero, SubZero, MulOne, MulZero, BitwiseIdentity
  , BitwiseAnnihilator, SameOperand, ShiftZero, DivideOne, RemainderOne
  , ConvertNoop, SelectConstant, SelectSameArms, CompareSameOperand
  , BooleanCompare, CompareInversion, CompareCanonicalOrder, SelectToMask
  , KnownMaskRedundant, KnownConstantResult, DoubleUnary, AffineCancellation
  , NegatedArithmetic, ComplementaryBitwise, ConversionChain, RotateInverse
  , ExtractInsertedLane, ExtractDisjointLane, InsertExtractedLane
  , OverwriteInsertedLane ]

@[simp] theorem length_all : all.length = 31 := by decide

theorem mem_all (rule : RuleId) : rule ∈ all := by
  cases rule <;> decide

end RuleId

/-! ## Semantic certificates -/

/--
An expression is total when it has a value in every input/choice environment.
This is the proof-level counterpart of Rust's `!may_be_invalid` guard.
-/
def Total {w : Nat} (e : Expr w) : Prop :=
  ∀ env, Expr.Defined e env

/-- A global known-value fact includes definedness; it is not a Boolean hint. -/
def KnownValue {w : Nat} (e : Expr w) (value : Word w) : Prop :=
  ∀ env, Expr.eval e env = .value value

theorem Total.exists_value {w : Nat} {e : Expr w} (total : Total e) (env : Env) :
    ∃ value, Expr.eval e env = .value value := by
  exact (Eval.isDefined_iff_exists_value _).mp (total env)

theorem KnownValue.total {w : Nat} {e : Expr w} {value : Word w}
    (known : KnownValue e value) : Total e := by
  intro env
  exact (Eval.isDefined_iff_exists_value _).mpr ⟨value, known env⟩

@[simp] private theorem add_sub_cancel_comm {w : Nat} (x y : Word w) :
    Word.add y (Word.sub x y) = x := by
  rw [show Word.add y (Word.sub x y) = Word.add (Word.sub x y) y by
    exact BitVec.add_comm _ _]
  exact Word.sub_add_cancel x y

@[simp] private theorem andNot_zero_right {w : Nat} (x : Word w) :
    Word.andNot x Word.zero = x := by
  have hz : Word.bitnot (Word.zero : Word w) = Word.allOnes := by
    simp [Word.bitnot, Word.zero, Word.allOnes]
  change Word.band x (Word.bitnot Word.zero) = x
  rw [hz]
  exact Word.band_allOnes_right x

@[simp] private theorem andNot_zero_left {w : Nat} (x : Word w) :
    Word.andNot Word.zero x = Word.zero := by
  change Word.band Word.zero (Word.bitnot x) = Word.zero
  exact Word.band_zero_left _

@[simp] private theorem orNot_allOnes_right {w : Nat} (x : Word w) :
    Word.orNot x Word.allOnes = x := by
  simp only [Word.orNot, Word.allOnes, BitVec.not_allOnes, BitVec.or_zero]

@[simp] private theorem orNot_zero_right {w : Nat} (x : Word w) :
    Word.orNot x Word.zero = Word.allOnes := by
  have hz : Word.bitnot (Word.zero : Word w) = Word.allOnes := by
    simp [Word.bitnot, Word.zero, Word.allOnes]
  change Word.bor x (Word.bitnot Word.zero) = Word.allOnes
  rw [hz]
  exact Word.bor_allOnes_right x

@[simp] private theorem xnor_allOnes_right {w : Nat} (x : Word w) :
    Word.xnor x Word.allOnes = x := by
  simp only [Word.xnor, Word.allOnes, BitVec.xor_allOnes, BitVec.not_not]

@[simp] private theorem xnor_allOnes_left {w : Nat} (x : Word w) :
    Word.xnor Word.allOnes x = x := by
  simp only [Word.xnor, Word.allOnes, BitVec.allOnes_xor, BitVec.not_not]

@[simp] private theorem xnor_self {w : Nat} (x : Word w) :
    Word.xnor x x = Word.allOnes := by
  simp only [Word.xnor, BitVec.xor_self, BitVec.not_zero, Word.allOnes]

/--
Evidence supplied by a complex analysis.  Constructing this proposition
requires the actual denotational equality, so an implementation cannot turn a
successful known-bits/range Boolean directly into a certified rewrite.
-/
structure AnalysisCertificate {w : Nat} (before after : Expr w) : Prop where
  sound : Expr.SemEq after before

/-- One local rewrite, tagged with its Rust telemetry identity and its proof. -/
structure Step {w : Nat} (before after : Expr w) : Type where
  rule : RuleId
  /-- Rewriting `before` to `after` preserves values and exact invalid reasons. -/
  sound : Expr.SemEq after before

namespace Step

/-- The general introduction rule: telemetry alone is insufficient. -/
def proved {w : Nat} {before after : Expr w}
    (rule : RuleId) (sound : Expr.SemEq after before) : Step before after :=
  ⟨rule, sound⟩

/-- The only generic bridge for results obtained from a semantic analysis. -/
def fromAnalysis {w : Nat} {before after : Expr w}
    (rule : RuleId) (certificate : AnalysisCertificate before after) :
    Step before after :=
  ⟨rule, certificate.sound⟩

/-- Known-bits mask elimination must arrive with a Lean semantic certificate. -/
def knownMaskRedundant {w : Nat} {before after : Expr w}
    (certificate : AnalysisCertificate before after) : Step before after :=
  fromAnalysis .KnownMaskRedundant certificate

/-- Analysis-based constant materialization must prove the exact result. -/
def knownConstantResult {w : Nat} (before : Expr w) (value : Word w)
    (known : KnownValue before value) : Step before (.lit value) :=
  proved .KnownConstantResult (fun env => (known env).symm)

/-! ### Identity rules

These rules remove only a literal, hence they preserve an invalid result from
the surviving expression without any totality hypothesis.
-/

def addZeroRight {w : Nat} (x : Expr w) :
    Step (Expr.add x (.lit Word.zero)) x :=
  proved .AddZero (by
    intro env
    simp)

def addZeroLeft {w : Nat} (x : Expr w) :
    Step (Expr.add (.lit Word.zero) x) x :=
  proved .AddZero (by
    intro env
    simp)

def subZero {w : Nat} (x : Expr w) :
    Step (Expr.sub x (.lit Word.zero)) x :=
  proved .SubZero (by
    intro env
    simp)

def mulOneRight {w : Nat} (x : Expr w) :
    Step (Expr.mul x (.lit Word.one)) x :=
  proved .MulOne (by
    intro env
    simp)

def mulOneLeft {w : Nat} (x : Expr w) :
    Step (Expr.mul (.lit Word.one) x) x :=
  proved .MulOne (by
    intro env
    simp)

/-- The analysis form of `x + 0`; the proof also establishes the erased input is defined. -/
def addKnownZeroRight {w : Nat} (x zero : Expr w)
    (knownZero : KnownValue zero Word.zero) :
    Step (Expr.add x zero) x :=
  proved .AddZero (by
    intro env
    simp [knownZero env])

def addKnownZeroLeft {w : Nat} (zero x : Expr w)
    (knownZero : KnownValue zero Word.zero) :
    Step (Expr.add zero x) x :=
  proved .AddZero (by
    intro env
    simp [knownZero env])

def subKnownZero {w : Nat} (x zero : Expr w)
    (knownZero : KnownValue zero Word.zero) :
    Step (Expr.sub x zero) x :=
  proved .SubZero (by
    intro env
    simp [knownZero env])

def mulKnownOneRight {w : Nat} (x one : Expr w)
    (knownOne : KnownValue one Word.one) :
    Step (Expr.mul x one) x :=
  proved .MulOne (by
    intro env
    simp [knownOne env])

def mulKnownOneLeft {w : Nat} (one x : Expr w)
    (knownOne : KnownValue one Word.one) :
    Step (Expr.mul one x) x :=
  proved .MulOne (by
    intro env
    simp [knownOne env])

def bandAllOnesRight {w : Nat} (x : Expr w) :
    Step (Expr.band x (.lit Word.allOnes)) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;> simp [Word.evalBand, Eval.map₂, h])

def bandAllOnesLeft {w : Nat} (x : Expr w) :
    Step (Expr.band (.lit Word.allOnes) x) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;> simp [Word.evalBand, Eval.map₂, h])

def borZeroRight {w : Nat} (x : Expr w) :
    Step (Expr.bor x (.lit Word.zero)) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;> simp [Word.evalBor, Eval.map₂, h])

def borZeroLeft {w : Nat} (x : Expr w) :
    Step (Expr.bor (.lit Word.zero) x) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;> simp [Word.evalBor, Eval.map₂, h])

def bxorZeroRight {w : Nat} (x : Expr w) :
    Step (Expr.bxor x (.lit Word.zero)) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;> simp [Word.evalBxor, Eval.map₂, h])

def bxorZeroLeft {w : Nat} (x : Expr w) :
    Step (Expr.bxor (.lit Word.zero) x) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;> simp [Word.evalBxor, Eval.map₂, h])

def andNotZeroRight {w : Nat} (x : Expr w) :
    Step (Expr.andNot x (.lit Word.zero)) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;>
      simp [Expr.andNot, Expr.eval, Eval.map₂, h])

def orNotAllOnesRight {w : Nat} (x : Expr w) :
    Step (Expr.orNot x (.lit Word.allOnes)) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;>
      simp [Expr.orNot, Expr.eval, Eval.map₂, h])

def xnorAllOnesRight {w : Nat} (x : Expr w) :
    Step (Expr.xnor x (.lit Word.allOnes)) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;>
      simp [Expr.xnor, Expr.eval, Eval.map₂, h])

def xnorAllOnesLeft {w : Nat} (x : Expr w) :
    Step (Expr.xnor (.lit Word.allOnes) x) x :=
  proved .BitwiseIdentity (by
    intro env
    cases h : x.eval env <;>
      simp [Expr.xnor, Expr.eval, Eval.map₂, h])

/-- Generic proof behind strict partial-operation right identities. -/
private def partialRightIdentity {w : Nat}
    (rule : RuleId) (operation : Word w → Word w → Eval (Word w))
    (identity : Word w) (law : ∀ value, operation value identity = .value value)
    (x : Expr w) : Step (.partialBinary operation x (.lit identity)) x :=
  proved rule (by
    intro env
    cases h : x.eval env <;> simp [Expr.eval, Eval.bind₂, h, law])

def shlZero {w : Nat} (width : ValidWidth w) (x : Expr w) :
    Step (Expr.shl x (.lit Word.zero)) x :=
  partialRightIdentity .ShiftZero Word.shl Word.zero
    (fun value => Word.shl_zero value width.positive) x

def lshrZero {w : Nat} (width : ValidWidth w) (x : Expr w) :
    Step (Expr.lshr x (.lit Word.zero)) x :=
  partialRightIdentity .ShiftZero Word.lshr Word.zero
    (fun value => Word.lshr_zero value width.positive) x

def ashrZero {w : Nat} (width : ValidWidth w) (x : Expr w) :
    Step (Expr.ashr x (.lit Word.zero)) x :=
  partialRightIdentity .ShiftZero Word.ashr Word.zero
    (fun value => Word.ashr_zero value width.positive) x

def rolZero {w : Nat} (width : ValidWidth w) (x : Expr w) :
    Step (Expr.rol x (.lit Word.zero)) x :=
  partialRightIdentity .ShiftZero Word.rol Word.zero
    (fun value => Word.rol_zero value width.positive) x

def rorZero {w : Nat} (width : ValidWidth w) (x : Expr w) :
    Step (Expr.ror x (.lit Word.zero)) x :=
  partialRightIdentity .ShiftZero Word.ror Word.zero
    (fun value => Word.ror_zero value width.positive) x

def udivOne {w : Nat} (width : ValidWidth w) (x : Expr w) :
    Step (Expr.udiv x (.lit Word.one)) x :=
  partialRightIdentity .DivideOne Word.udiv Word.one
    (fun value => Word.udiv_one value width.positive) x

/-! ### Annihilator rules

These rewrites replace the whole expression by a constant and therefore erase
the other dependency.  `Total x` is essential: without it an invalid `x`
would be changed into a defined constant.
-/

def mulZeroRight {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.mul x (.lit Word.zero)) (.lit Word.zero) :=
  proved .MulZero (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalMul, Eval.map₂])

def mulZeroLeft {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.mul (.lit Word.zero) x) (.lit Word.zero) :=
  proved .MulZero (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalMul, Eval.map₂])

def bandZeroRight {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.band x (.lit Word.zero)) (.lit Word.zero) :=
  proved .BitwiseAnnihilator (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalBand, Eval.map₂])

def bandZeroLeft {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.band (.lit Word.zero) x) (.lit Word.zero) :=
  proved .BitwiseAnnihilator (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalBand, Eval.map₂])

def borAllOnesRight {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.bor x (.lit Word.allOnes)) (.lit Word.allOnes) :=
  proved .BitwiseAnnihilator (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalBor, Eval.map₂])

def borAllOnesLeft {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.bor (.lit Word.allOnes) x) (.lit Word.allOnes) :=
  proved .BitwiseAnnihilator (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalBor, Eval.map₂])

def andNotZeroLeft {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.andNot (.lit Word.zero) x) (.lit Word.zero) :=
  proved .BitwiseAnnihilator (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [Expr.andNot, Expr.eval, Eval.map₂, h])

def orNotZeroRight {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.orNot x (.lit Word.zero)) (.lit Word.allOnes) :=
  proved .BitwiseAnnihilator (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [Expr.orNot, Expr.eval, Eval.map₂, h])

/-- A partial operation may fold to a constant only when its other input is total. -/
private def partialRightConstant {w : Nat}
    (rule : RuleId) (operation : Word w → Word w → Eval (Word w))
    (right result : Word w) (law : ∀ value, operation value right = .value result)
    (x : Expr w) (defined : Total x) :
    Step (.partialBinary operation x (.lit right)) (.lit result) :=
  proved rule (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [Expr.eval, Eval.bind₂, h, law])

def uremOne {w : Nat} (width : ValidWidth w) (x : Expr w) (defined : Total x) :
    Step (Expr.urem x (.lit Word.one)) (.lit Word.zero) :=
  partialRightConstant .RemainderOne Word.urem Word.one Word.zero
    (fun value => Word.urem_one value width.positive) x defined

/-! ### Same-operand rules -/

/-- `x & x` keeps `x`, so it also keeps `x`'s invalid result without a guard. -/
def bandSame {w : Nat} (x : Expr w) : Step (Expr.band x x) x :=
  proved .SameOperand (by
    intro env
    cases h : x.eval env <;> simp [h, Word.evalBand, Eval.map₂])

/-- `x | x` likewise preserves the dependency rather than erasing it. -/
def borSame {w : Nat} (x : Expr w) : Step (Expr.bor x x) x :=
  proved .SameOperand (by
    intro env
    cases h : x.eval env <;> simp [h, Word.evalBor, Eval.map₂])

/-- `x - x` may become a constant only after proving `x` cannot be invalid. -/
def subSame {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.sub x x) (.lit Word.zero) :=
  proved .SameOperand (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalSub, Eval.map₂])

/-- `x xor x` has the same necessary definedness guard as subtraction. -/
def bxorSame {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.bxor x x) (.lit Word.zero) :=
  proved .SameOperand (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [h, Word.evalBxor, Eval.map₂])

def andNotSame {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.andNot x x) (.lit Word.zero) :=
  proved .SameOperand (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [Expr.andNot, Expr.eval, Eval.map₂, h])

def orNotSame {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.orNot x x) (.lit Word.allOnes) :=
  proved .SameOperand (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [Expr.orNot, Expr.eval, Eval.map₂, h])

def xnorSame {w : Nat} (x : Expr w) (defined : Total x) :
    Step (Expr.xnor x x) (.lit Word.allOnes) :=
  proved .SameOperand (by
    intro env
    obtain ⟨value, h⟩ := defined.exists_value env
    simp [Expr.xnor, Expr.eval, Eval.map₂, h, Word.xnor, Word.allOnes])

/-! ### Double-unary rules

Negation and complement are total involutions.  They preserve an invalid input
verbatim, so no analysis guard is needed.  Byte-swap and other operations with
nontrivial validity/shape conditions use `doubleUnaryCertified` instead.
-/

def doubleNeg {w : Nat} (x : Expr w) : Step (Expr.neg (Expr.neg x)) x :=
  proved .DoubleUnary (by
    intro env
    simp)

def doubleBitnot {w : Nat} (x : Expr w) :
    Step (Expr.bitnot (Expr.bitnot x)) x :=
  proved .DoubleUnary (by
    intro env
    simp)

def doubleUnaryCertified {w : Nat} {before after : Expr w}
    (certificate : AnalysisCertificate before after) : Step before after :=
  fromAnalysis .DoubleUnary certificate

/-! ### Modular affine cancellation

Each theorem names the erased dependency in a `Total` hypothesis.  Dropping
that hypothesis is unsound: if the cancelled expression is invalid, the source
is invalid while the proposed alias may still have a value.
-/

def cancelAddRight {w : Nat} (x y : Expr w) (yDefined : Total y) :
    Step (Expr.sub (Expr.add x y) y) x :=
  proved .AffineCancellation (by
    intro env
    obtain ⟨yValue, hy⟩ := yDefined.exists_value env
    cases hx : x.eval env <;>
      simp [hx, hy, Word.evalAdd, Word.evalSub, Eval.map₂])

def cancelAddLeft {w : Nat} (x y : Expr w) (xDefined : Total x) :
    Step (Expr.sub (Expr.add x y) x) y :=
  proved .AffineCancellation (by
    intro env
    obtain ⟨xValue, hx⟩ := xDefined.exists_value env
    cases hy : y.eval env <;>
      simp [hx, hy, Word.evalAdd, Word.evalSub, Eval.map₂])

def cancelSubAdd {w : Nat} (x y : Expr w) (yDefined : Total y) :
    Step (Expr.add (Expr.sub x y) y) x :=
  proved .AffineCancellation (by
    intro env
    obtain ⟨yValue, hy⟩ := yDefined.exists_value env
    cases hx : x.eval env <;>
      simp [hx, hy, Word.evalAdd, Word.evalSub, Eval.map₂])

/-- The commuted outer addition used by the Rust structural matcher. -/
def cancelSubAddComm {w : Nat} (x y : Expr w) (yDefined : Total y) :
    Step (Expr.add y (Expr.sub x y)) x :=
  proved .AffineCancellation (by
    intro env
    obtain ⟨yValue, hy⟩ := yDefined.exists_value env
    cases hx : x.eval env <;>
      simp [hx, hy, Word.evalAdd, Word.evalSub, Eval.map₂])

/-- Bounded affine collection is accepted only with its reconstructed Lean proof. -/
def affineCertified {w : Nat} {before after : Expr w}
    (certificate : AnalysisCertificate before after) : Step before after :=
  fromAnalysis .AffineCancellation certificate

end Step

/-! ## Reflexive/transitive and contextual closure -/

/-- A finite, proof-carrying sequence of local rewrites. -/
structure Chain {w : Nat} (before after : Expr w) : Type where
  rules : List RuleId
  sound : Expr.SemEq after before

namespace Chain

def refl {w : Nat} (e : Expr w) : Chain e e :=
  ⟨[], fun _ => rfl⟩

def single {w : Nat} {before after : Expr w}
    (step : Step before after) : Chain before after :=
  ⟨[step.rule], step.sound⟩

def trans {w : Nat} {before middle after : Expr w}
    (first : Chain before middle) (second : Chain middle after) :
    Chain before after :=
  ⟨first.rules ++ second.rules,
    fun env => Eq.trans (second.sound env) (first.sound env)⟩

/--
Contextual closure.  The caller supplies a proof that its expression context
is congruent; concrete operator contexts below discharge that obligation from
the evaluator rather than assuming it.
-/
def congr {wa wb : Nat} {before after : Expr wa}
    (context : Expr wa → Expr wb)
    (contextCongruent : ∀ {left right : Expr wa},
      Expr.SemEq left right → Expr.SemEq (context left) (context right))
    (chain : Chain before after) : Chain (context before) (context after) :=
  ⟨chain.rules, contextCongruent chain.sound⟩

/-- Congruence under a total unary IR node. -/
def totalUnary {wa wb : Nat} {before after : Expr wa}
    (operation : Word wa → Word wb) (chain : Chain before after) :
    Chain (.totalUnary operation before) (.totalUnary operation after) :=
  congr (fun expression => .totalUnary operation expression) (by
    intro left right equivalent env
    change Eval.map operation (left.eval env) = Eval.map operation (right.eval env)
    rw [equivalent env]) chain

/-- Congruence in the left dependency of a strict total binary node. -/
def totalBinaryLeft {wa wb wc : Nat} {before after : Expr wa}
    (operation : Word wa → Word wb → Word wc) (right : Expr wb)
    (chain : Chain before after) :
    Chain (.totalBinary operation before right) (.totalBinary operation after right) :=
  congr (fun expression => .totalBinary operation expression right) (by
    intro left rewritten equivalent env
    change Eval.map₂ operation (left.eval env) (right.eval env) =
      Eval.map₂ operation (rewritten.eval env) (right.eval env)
    rw [equivalent env]) chain

/-- Congruence in the right dependency of a strict total binary node. -/
def totalBinaryRight {wa wb wc : Nat} (left : Expr wa) {before after : Expr wb}
    (operation : Word wa → Word wb → Word wc) (chain : Chain before after) :
    Chain (.totalBinary operation left before) (.totalBinary operation left after) :=
  congr (fun expression => .totalBinary operation left expression) (by
    intro right rewritten equivalent env
    change Eval.map₂ operation (left.eval env) (right.eval env) =
      Eval.map₂ operation (left.eval env) (rewritten.eval env)
    rw [equivalent env]) chain

/-- Congruence under a partial unary node preserves its precise failure. -/
def partialUnary {wa wb : Nat} {before after : Expr wa}
    (operation : Word wa → Eval (Word wb)) (chain : Chain before after) :
    Chain (.partialUnary operation before) (.partialUnary operation after) :=
  congr (fun expression => .partialUnary operation expression) (by
    intro left right equivalent env
    change Eval.bind (left.eval env) operation = Eval.bind (right.eval env) operation
    rw [equivalent env]) chain

/-- Congruence in the left dependency of a strict partial binary node. -/
def partialBinaryLeft {wa wb wc : Nat} {before after : Expr wa}
    (operation : Word wa → Word wb → Eval (Word wc)) (right : Expr wb)
    (chain : Chain before after) :
    Chain (.partialBinary operation before right) (.partialBinary operation after right) :=
  congr (fun expression => .partialBinary operation expression right) (by
    intro left rewritten equivalent env
    change Eval.bind₂ operation (left.eval env) (right.eval env) =
      Eval.bind₂ operation (rewritten.eval env) (right.eval env)
    rw [equivalent env]) chain

/-- Congruence in the right dependency of a strict partial binary node. -/
def partialBinaryRight {wa wb wc : Nat} (left : Expr wa) {before after : Expr wb}
    (operation : Word wa → Word wb → Eval (Word wc)) (chain : Chain before after) :
    Chain (.partialBinary operation left before) (.partialBinary operation left after) :=
  congr (fun expression => .partialBinary operation left expression) (by
    intro right rewritten equivalent env
    change Eval.bind₂ operation (left.eval env) (right.eval env) =
      Eval.bind₂ operation (left.eval env) (rewritten.eval env)
    rw [equivalent env]) chain

end Chain

/-! ## Whole-expression packaging -/

/-- A result paired with a finite rewrite trace and its end-to-end theorem. -/
structure Certified {w : Nat} (original : Expr w) : Type where
  result : Expr w
  rules : List RuleId
  sound : Expr.SemEq result original

namespace Certified

def unchanged {w : Nat} (e : Expr w) : Certified e :=
  ⟨e, [], fun _ => rfl⟩

def ofStep {w : Nat} {before after : Expr w}
    (step : Step before after) : Certified before :=
  ⟨after, [step.rule], step.sound⟩

def ofChain {w : Nat} {before after : Expr w}
    (chain : Chain before after) : Certified before :=
  ⟨after, chain.rules, chain.sound⟩

end Certified

/-- A total expression rewriter whose result and trace are correct by construction. -/
structure Rewriter : Type where
  certify : ∀ {w : Nat} (e : Expr w), Certified e

namespace Rewriter

/-- The rewritten expression is the result carried by its certificate. -/
def rewrite (rewriter : Rewriter) {w : Nat} (expression : Expr w) : Expr w :=
  (rewriter.certify expression).result

/-- The rule trace is the trace carried by the same certificate. -/
def rules (rewriter : Rewriter) {w : Nat} (expression : Expr w) : List RuleId :=
  (rewriter.certify expression).rules

theorem sound (rewriter : Rewriter) {w : Nat} (expression : Expr w) (env : Env) :
    Expr.eval (rewriter.rewrite expression) env = Expr.eval expression env :=
  (rewriter.certify expression).sound env

/-- Package a dependent proof-producing plan as the global interface used by fragments. -/
def ofCertified (plan : ∀ {w : Nat} (e : Expr w), Certified e) : Rewriter where
  certify := plan

def identity : Rewriter := ofCertified Certified.unchanged

/-- Concrete non-identity rewriter used to exercise the fragment lifting theorem. -/
def doubleNeg : Rewriter where
  certify expression :=
    Certified.ofStep (Step.proved
      (before := expression) (after := Expr.neg (Expr.neg expression))
      .DoubleUnary (by
      intro env
      simp))

end Rewriter

end Archsem
