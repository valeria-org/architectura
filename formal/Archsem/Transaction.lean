import Std

/-!
# Transactional commit boundary

`archsem-simplify` transforms a detached candidate and mutates the caller's
fragment only after validation, mapping construction, and effect-summary
construction all succeed.  This small model makes the rollback part of the
top-level contract explicit.
-/

namespace Archsem

/-- Commit the candidate on success and retain the source on every error. -/
def transactionalCommit (source : α) : Except ε (α × report) → α
  | .ok (candidate, _) => candidate
  | .error _ => source

@[simp] theorem transactionalCommit_ok
    {ε : Type v} (source candidate : α) (report : ρ) :
    transactionalCommit (ε := ε) source (.ok (candidate, report)) = candidate := rfl

@[simp] theorem transactionalCommit_error
    (source : α) (error : ε) :
    transactionalCommit (report := ρ) source (.error error) = source := rfl

/-- A failed validation/summary/mapping stage cannot expose the candidate. -/
theorem failed_transform_rolls_back
    (source : α) (transform : α → Except ε (α × ρ)) (error : ε)
    (failed : transform source = .error error) :
    transactionalCommit source (transform source) = source := by
  rw [failed]
  rfl

/-- A successful transaction exposes exactly the validated candidate. -/
theorem successful_transform_commits
    (source candidate : α) (transform : α → Except ε (α × ρ)) (report : ρ)
    (succeeded : transform source = .ok (candidate, report)) :
    transactionalCommit source (transform source) = candidate := by
  rw [succeeded]
  rfl

end Archsem
