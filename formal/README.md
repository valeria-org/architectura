# Lean verification of directed IR simplification

This Lake project contains a machine-checked model of the strict,
semantics-preserving part of `archsem-simplify`.  It is pinned to Lean 4.32.0
and intentionally depends only on Lean's standard library.

It also contains a narrow whole-function safety-boundary model. That model does
not claim Rust optimizer correspondence or operational semantics: it makes CFG
completion relative to an address scope, code epoch, and generation; requires a
unique block identity and an existing, preserved entry; rejects pending,
unresolved, or missing internal targets; and requires every outer value
reference to be remapped into its block's nonduplicated surviving-producer list
before a destructive result can retain the seal. A transform certificate
exposes the result seal, structural, pending, target-closure, and
reference-production obligations separately, and a theorem derives result
completion from those obligations.

The proof boundary follows the normative semantics contract in [The Architectura Book](../book/src/reference/semantics-contract.md):

- pure evaluation returns either an exact fixed-width value or an explicit
  invalid-partial-operation result;
- architectural choices are looked up by stable correlation identity, so one
  produced/correlated choice has one value at every use;
- a local rewrite is admissible only with a Lean proof that it preserves both
  values and invalid results for every input and choice environment;
- rewriting every live root, control operand, and protected-event operand
  preserves the pointwise architectural observation, hence the modeled behavior
  set under every observation profile;
- protected event identities/order, barriers, the terminal shape, and the
  persistent-choice plan are unchanged structurally; and
- deletion from the modeled dead-definition ledger requires a certificate that
  every entry is removable and absent from the validated set of live value
  identities.

The formal model is a denotational unfolding of validated acyclic SSA, not an
extraction of the Rust implementation or a stateful machine interpreter.  The
Lean result is therefore a kernel-checked proof of the transformation contract
for its architectural-observation projection and of every rewrite instantiated
through its proof-carrying rule API.  Event records retain stable identity and
order, their complete architectural contract and operands, and the provider's
fault/commit/state resolution.  The Rust/Lean correspondence assumptions are
explicit: validation has established unique definitions,
use-before-definition freedom, matching widths in `1..=512`, valid
conversion/lane bounds, and an acyclic pure dependency graph.  The existing
Rust property suite is the executable cross-check that `choose_rewrite` selects
the corresponding proved rules; a mechanical certificate checker for that
selection remains future work.

This boundary matters: the project does **not** prove the compiled Rust
`choose_rewrite` function or independently rederive Rust SSA liveness.  Concrete
Lean lemmas cover the core identity, annihilator, same-operand, shift/division,
double-unary, known-constant, and affine-cancellation families.  Any other
analysis-dependent or structural rule can be used by the fragment theorem only
after supplying an `AnalysisCertificate` containing its full pointwise semantic
proof.  Merely naming one of the 31 Rust `RuleId`s cannot construct a rewrite.
Likewise, `deadPure` is the post-validation deletion ledger; its certificate is
the explicit assumption connecting that ledger to the Rust validator's
dependency analysis.

Run the proof gate from this directory:

```text
lake build
```

Key modules are:

- `Archsem/Word.lean`: concrete `BitVec` semantics and exact invalid reasons;
- `Archsem/Expr.lean`: typed pure expressions, lazy select, inputs, and
  site/correlation-keyed architectural choices;
- `Archsem/Rewrite.lean`: all 31 `RuleId` names plus proof-carrying local steps,
  fixed-point chains, congruence, and guarded cancellation/annihilator rules;
- `Archsem/Behavior.lean`: observation profiles, protected event contracts and
  provider resolutions, roots, control, domain-checked choice plans, modeled
  behavior sets, and certified deletion-ledger cleanup;
- `Archsem/CFG.lean`: scope/epoch/generation-indexed CFG completion, unique
  block and entry obligations, mutation invalidation, closed-target obligations,
  total outer-value remapping, and explicit result-sealing certificates;
- `Archsem/Soundness.lean`: `simplifyFragment_behavior_equiv`, complete mapping
  records, and transactional rollback; and
- `Archsem/Examples.lean`: regression witnesses for correlated-choice
  cancellation and refusal to classify unconstrained division as total.

`AxiomAudit.lean` prints the trusted dependencies of the main results. The build
contains no `sorry`, custom axioms, `unsafe` declarations, or external solver
calls; its printed dependencies are Lean's standard `propext`/`Quot.sound` only.
