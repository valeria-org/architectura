import Archsem.Soundness

/-!
# Regression witnesses for the proof boundary

These examples pin the two easy-to-confuse cases: repeated uses of one choice
are correlated, while an algebraically cancelled division cannot be erased
without a totality proof.
-/

namespace Archsem.Examples

def zeroEnv : Env where
  input := fun _ width => Word.zero (w := width)
  choice := fun _ width => Word.zero (w := width)
  event := fun _ => ⟨false, none, false, 0⟩

theorem choice_total {w : Nat} (binding : ChoiceBinding) :
    Total (Expr.choice (w := w) binding) := by
  intro env
  simp [Expr.Defined, Expr.eval, Eval.IsDefined]

/-- The same correlated choice may cancel because every use reads one binding. -/
def cancel_correlated_choice {w : Nat} (x : Expr w) (binding : ChoiceBinding) :
    Step (Expr.sub (Expr.add x (.choice binding)) (.choice binding)) x :=
  Step.cancelAddRight x (.choice binding) (choice_total binding)

/-- A concrete non-identity global rewriter reaches the fragment theorem. -/
example {w : Nat} (expression : Expr w) :
    Rewriter.doubleNeg.rewrite expression = Expr.neg (Expr.neg expression) := rfl

example {w : Nat} (expression : Expr w) (env : Env) :
    Expr.eval (Rewriter.doubleNeg.rewrite expression) env = Expr.eval expression env :=
  Rewriter.doubleNeg.sound expression env

/-- Division by an unconstrained zero-capable divisor is not globally total. -/
theorem unconstrained_division_not_total :
    ¬Total (Expr.udiv (Expr.input (w := 8) 0) (Expr.input (w := 8) 1)) := by
  intro total
  have defined := total zeroEnv
  simp [Expr.Defined, Expr.udiv, Expr.eval, zeroEnv, Word.udiv, Word.zero,
    Eval.IsDefined] at defined

end Archsem.Examples
