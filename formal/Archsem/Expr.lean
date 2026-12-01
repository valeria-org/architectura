import Archsem.Word

/-!
# Denotational pure IR

Validated `archsem-ir` fragments are acyclic SSA graphs.  This module models
their pure dependency slice as a width-indexed expression DAG unfolded into a
tree.  Effectful producers enter through `input`; they are never rewritten by
the directed simplifier.  Generic total/partial constructors let every pure
Rust node be embedded without making the fragment theorem depend on a closed
operator enumeration.
-/

namespace Archsem

/-- Choice lifetime classes relevant to correlation. -/
inductive ChoiceScope where
  | freshPerObservation
  | producedValue
  | instructionExecution
  | executionSession
  | machineProfile
  | externallySupplied
  deriving DecidableEq, Repr

/--
The validated identity used to obtain an architectural choice.  Site-bound
choices remain distinct; correlated choices share one scope/key lookup.
-/
inductive ChoiceBinding where
  | site (id : Nat)
  | correlated (scope : ChoiceScope) (key : Nat)
  deriving DecidableEq, Repr

/-- Provider/environment resolution of one protected architectural event. -/
structure EventResolution where
  occurred : Bool
  fault : Option Nat
  committed : Bool
  stateToken : Nat
  deriving DecidableEq, Repr

/-- Inputs and choices for one denotational execution. -/
structure Env where
  input : (id width : Nat) → Word width
  choice : (binding : ChoiceBinding) → (width : Nat) → Word width
  event : Nat → EventResolution

/-- A typed pure expression.  Invalidity is an evaluation result, not a type error. -/
inductive Expr : Nat → Type
  | lit {w : Nat} (value : Word w) : Expr w
  | input {w : Nat} (id : Nat) : Expr w
  | choice {w : Nat} (binding : ChoiceBinding) : Expr w
  | totalUnary {a b : Nat} (operation : Word a → Word b) (arg : Expr a) : Expr b
  | totalBinary {a b c : Nat}
      (operation : Word a → Word b → Word c) (left : Expr a) (right : Expr b) : Expr c
  | partialUnary {a b : Nat}
      (operation : Word a → Eval (Word b)) (arg : Expr a) : Expr b
  | partialBinary {a b c : Nat}
      (operation : Word a → Word b → Eval (Word c))
      (left : Expr a) (right : Expr b) : Expr c
  /-- Select is deliberately lazy: the unselected dependency is not evaluated. -/
  | select {w : Nat} (condition : Expr 1) (whenTrue whenFalse : Expr w) : Expr w

namespace Expr

/-- Exact evaluation, including the precise first invalid dependency. -/
def eval : {w : Nat} → Expr w → Env → Eval (Word w)
  | _, .lit value, _ => .value value
  | w, .input id, env => .value (env.input id w)
  | w, .choice binding, env => .value (env.choice binding w)
  | _, .totalUnary operation arg, env => (eval arg env).map operation
  | _, .totalBinary operation left right, env =>
      Eval.map₂ operation (eval left env) (eval right env)
  | _, .partialUnary operation arg, env => (eval arg env).bind operation
  | _, .partialBinary operation left right, env =>
      Eval.bind₂ operation (eval left env) (eval right env)
  | _, .select condition whenTrue whenFalse, env =>
      match eval condition env with
      | .invalid reason => .invalid reason
      | .value value =>
          if value = Word.zero then eval whenFalse env else eval whenTrue env

/-- Pointwise equality preserves values and exact invalid reasons. -/
def SemEq {w : Nat} (left right : Expr w) : Prop :=
  ∀ env, eval left env = eval right env

/-- This expression is defined in this particular execution environment. -/
def Defined {w : Nat} (expression : Expr w) (env : Env) : Prop :=
  (eval expression env).IsDefined

/-- This expression is defined in every execution environment. -/
def AlwaysDefined {w : Nat} (expression : Expr w) : Prop :=
  ∀ env, Defined expression env

@[refl] theorem SemEq.refl {w : Nat} (expression : Expr w) :
    SemEq expression expression := fun _ => rfl

@[symm] theorem SemEq.symm {w : Nat} {left right : Expr w}
    (equivalent : SemEq left right) : SemEq right left :=
  fun env => (equivalent env).symm

theorem SemEq.trans {w : Nat} {first second third : Expr w}
    (firstSecond : SemEq first second) (secondThird : SemEq second third) :
    SemEq first third :=
  fun env => Eq.trans (firstSecond env) (secondThird env)

@[simp] theorem eval_lit (value : Word w) (env : Env) :
    eval (.lit value) env = .value value := rfl

@[simp] theorem eval_input (id : Nat) (env : Env) :
    eval (.input (w := w) id) env = .value (env.input id w) := rfl

@[simp] theorem eval_choice (binding : ChoiceBinding) (env : Env) :
    eval (.choice (w := w) binding) env = .value (env.choice binding w) := rfl

/-! Named constructors corresponding to the central Rust pure-node vocabulary. -/

def add (left right : Expr w) : Expr w := .totalBinary Word.add left right
def sub (left right : Expr w) : Expr w := .totalBinary Word.sub left right
def mul (left right : Expr w) : Expr w := .totalBinary Word.mul left right
def band (left right : Expr w) : Expr w := .totalBinary Word.band left right
def bor (left right : Expr w) : Expr w := .totalBinary Word.bor left right
def bxor (left right : Expr w) : Expr w := .totalBinary Word.bxor left right
def andNot (left right : Expr w) : Expr w := .totalBinary Word.andNot left right
def orNot (left right : Expr w) : Expr w := .totalBinary Word.orNot left right
def xnor (left right : Expr w) : Expr w := .totalBinary Word.xnor left right
def neg (arg : Expr w) : Expr w := .totalUnary Word.neg arg
def bitnot (arg : Expr w) : Expr w := .totalUnary Word.bitnot arg

def udiv (left right : Expr w) : Expr w := .partialBinary Word.udiv left right
def urem (left right : Expr w) : Expr w := .partialBinary Word.urem left right
def sdiv (left right : Expr w) : Expr w := .partialBinary Word.sdiv left right
def srem (left right : Expr w) : Expr w := .partialBinary Word.srem left right
def shl (left right : Expr w) : Expr w := .partialBinary Word.shl left right
def lshr (left right : Expr w) : Expr w := .partialBinary Word.lshr left right
def ashr (left right : Expr w) : Expr w := .partialBinary Word.ashr left right
def rol (left right : Expr w) : Expr w := .partialBinary Word.rol left right
def ror (left right : Expr w) : Expr w := .partialBinary Word.ror left right
def bswap (arg : Expr w) : Expr w := .partialUnary Word.bswap arg

def zeroExtend (arg : Expr sourceWidth) (to : Nat) : Expr to :=
  .totalUnary (BitVec.zeroExtend to) arg

def signExtend (arg : Expr sourceWidth) (to : Nat) : Expr to :=
  .totalUnary (BitVec.signExtend to) arg

def truncate (arg : Expr sourceWidth) (to : Nat) : Expr to :=
  .totalUnary (BitVec.truncate to) arg

def extractLane (arg : Expr w) (lane elementBits : Nat) : Expr elementBits :=
  .partialUnary (fun value => Word.extractLane value lane elementBits) arg

def insertElement (vector : Expr w) (element : Expr elementBits) (lane : Nat) : Expr w :=
  .partialBinary (fun packed value => Word.insert packed (lane * elementBits) value)
    vector element

/-- Integer comparisons all produce a one-bit Boolean word. -/
inductive Compare where
  | eq | ne | ult | ule | ugt | uge | slt | sle | sgt | sge
  deriving DecidableEq, Repr

def boolWord (condition : Bool) : Word 1 :=
  if condition then 1 else 0

def compareWord (operation : Compare) (left right : Word w) : Word 1 :=
  boolWord <| match operation with
  | .eq => left == right
  | .ne => left != right
  | .ult => left.ult right
  | .ule => left.ule right
  | .ugt => right.ult left
  | .uge => right.ule left
  | .slt => left.slt right
  | .sle => left.sle right
  | .sgt => right.slt left
  | .sge => right.sle left

def compare (operation : Compare) (left right : Expr w) : Expr 1 :=
  .totalBinary (compareWord operation) left right

@[simp] theorem eval_add (left right : Expr w) (env : Env) :
    eval (add left right) env = Word.evalAdd (eval left env) (eval right env) := rfl

@[simp] theorem eval_sub (left right : Expr w) (env : Env) :
    eval (sub left right) env = Word.evalSub (eval left env) (eval right env) := rfl

@[simp] theorem eval_mul (left right : Expr w) (env : Env) :
    eval (mul left right) env = Word.evalMul (eval left env) (eval right env) := rfl

@[simp] theorem eval_band (left right : Expr w) (env : Env) :
    eval (band left right) env = Word.evalBand (eval left env) (eval right env) := rfl

@[simp] theorem eval_bor (left right : Expr w) (env : Env) :
    eval (bor left right) env = Word.evalBor (eval left env) (eval right env) := rfl

@[simp] theorem eval_bxor (left right : Expr w) (env : Env) :
    eval (bxor left right) env = Word.evalBxor (eval left env) (eval right env) := rfl

@[simp] theorem eval_neg (arg : Expr w) (env : Env) :
    eval (neg arg) env = Word.evalNeg (eval arg env) := rfl

@[simp] theorem eval_bitnot (arg : Expr w) (env : Env) :
    eval (bitnot arg) env = Word.evalBitnot (eval arg env) := rfl

@[simp] theorem eval_udiv (left right : Expr w) (env : Env) :
    eval (udiv left right) env = Word.evalUDiv (eval left env) (eval right env) := rfl

@[simp] theorem eval_urem (left right : Expr w) (env : Env) :
    eval (urem left right) env = Word.evalURem (eval left env) (eval right env) := rfl

@[simp] theorem eval_shl (left right : Expr w) (env : Env) :
    eval (shl left right) env = Word.evalShl (eval left env) (eval right env) := rfl

@[simp] theorem eval_rol (left right : Expr w) (env : Env) :
    eval (rol left right) env = Word.evalRol (eval left env) (eval right env) := rfl

end Expr

/-- An expression with its width retained as data for heterogeneous event inputs. -/
structure PackedExpr where
  width : Nat
  expression : Expr width

/-- A heterogeneously typed exact value. -/
structure PackedValue where
  width : Nat
  value : Word width

namespace PackedExpr

def eval (packed : PackedExpr) (env : Env) : Eval PackedValue :=
  match Expr.eval packed.expression env with
  | .value value => .value ⟨packed.width, value⟩
  | .invalid reason => .invalid reason

def SemEq (left right : PackedExpr) : Prop :=
  left.width = right.width ∧ ∀ env, left.eval env = right.eval env

end PackedExpr

end Archsem
