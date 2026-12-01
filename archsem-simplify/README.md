# archsem-simplify

Architectura-native integer analysis and simplification for `archsem-ir`.

```toml
[dependencies]
archsem-simplify = "0.1"
```

The crate is deliberately self-contained: it depends only on `archsem-core` and
`archsem-ir`, supports widths from 1 through 512 bits, and owns all policy and
scratch state through `SimplifyContext`. It has no global interner, solver,
backend, or thread-local switches.

## Guarantees

- Integer width contracts are validated before analysis or rewriting.
- Known-zero and known-one facts are tracked alongside architectural-choice
  dependence and possibly-invalid division/shift behavior. Choice values are
  stable; their masked, finite, and unsigned-range domains seed facts without
  selecting a value. Bounded variable logical right shifts propagate guaranteed
  zero fill and unsigned bounds.
- `analyze_demanded_bits` is the backward dual of the known-bit analysis: a
  bit-granular liveness over pure nodes, rooted at effect operands, control
  inputs, and the bits of each register write that an `OutputDemand` names
  (every bit by default). It also tracks register reads after writes and which
  writes can be observed on faults, independently of the exit mask. Bounded
  variable shifts demand only the source bits their count interval can reach.
- `register_bit_effects` summarizes demanded reads, including reads satisfied
  by earlier writes, and reports each written value's facts and write policy.
  These are not unconditional facts about the parent register. When a fragment
  needs external context (e.g. a REP group, a linked transaction, or an opaque
  register effect), demand analysis returns `AnalysisError::UnsupportedDemand`;
  consumers must fall back to a conservative summary. For indexed bank access
  the summary sets `indexed_access` and consumers must account for the bank.
- A reference test randomizes every undemanded input bit of real x86 forms
  and checks that no demanded result changes under `archsem-ref`.
- Exact facts delegate arithmetic, comparisons, conversions, and definedness to
  `archsem-core`'s shared 1–512-bit evaluator. Partial known-bit transfer remains
  local so it can retain proofs that do not determine every bit.
- Only pure integer definitions are replaced or aliased by simplification
  rules. Optional dead-code cleanup can also remove unused definitions that
  `archsem-ir` already classifies as pure.
- Common predicate mutations are canonicalized locally: comparison negation and
  reversed greater-than forms, one-bit comparisons against zero/one, and
  direct or inverted Boolean/mask materialization. Definedness-aware known facts
  also materialize constant symbolic results such as unsigned lower-bound
  comparisons. Rules preserve potentially-invalid dependencies rather than
  erasing them.
- Modular `0-x` and `x*(-1)` forms, value/complement bitwise pairs, and nested
  zero/sign/truncation conversions collapse to one canonical local operation.
- First-class packed-lane extraction/insertion composes locally: reads of a
  freshly written lane forward the element, disjoint reads bypass the write,
  reinserting an unchanged extracted lane returns the base, and a later write
  supersedes an earlier same-lane write. Each rule retains any dependency that
  may carry partial-operation invalidity.
- Affine add/sub cancellation examines a bounded neighborhood of at most eight
  terms and four levels, reducing only forms representable by one existing IR
  node. Correlated choices may cancel; potentially-invalid leaves may not.
- Observable effects and their stable `NodeId`s are never removed or reordered.
- Pure islands on either side of memory or opaque barriers are simplified from
  SSA dependencies only. Barrier events survive with stable identity/order, and
  a value derived from an effect cannot be hoisted, commoned, or erased with it.
- Function terminator values are remapped together with fragment aliases.
- Every result includes complete old-to-result value, event, and origin mappings.
  Alias elimination merges the retired definition's ancestry into its surviving
  producer; replacements receive a fresh transform origin; DCE reports explicit
  `None` results instead of making retired identities disappear.
- Every result carries caller-scoped before/after `EffectSummary` or
  CFG-shaped `CfgEffectSummary` values. Use the `_with_summary` entry points to
  select a manifest and observable register/flag slices; the short entry points
  use conservative raw normalization with an empty preservation universe.
- Work and fixed-point limits return typed partial outcomes.
- Fixed-point recomputation uses a deterministic SSA-user worklist. A local
  alias or replacement refreshes only its own known-bit facts and affected
  transitive users; terminal/root remapping is separate, and validation plus
  optional DCE remains the final transactional boundary.
- Stable per-rule telemetry reports considered, applied, safely declined, and
  priority-deferred decisions. Separate counters identify choice-dependent,
  potentially-invalid, and budget-limited decision sites; the compatibility
  accessor still returns application counts.
- A dev-only property matrix checks every applicable pure `RuleId` against the
  independent `archsem-ref` bit-vector evaluator. Admissible widths through four
  bits are exhaustive, representative wider widths through 512 bits use a fixed
  deterministic generator, and choice scope, kind, domain, correlation, and
  partial-operation refusal are explicit dimensions. An exact rule-coverage
  assertion makes a newly added rule fail CI until it gains a safe witness.
- Rewrites are transactional: invalid results do not replace the input IR.
- Incomplete and observation-bound inputs are rejected before every destructive
  configuration path, including zero iteration and zero visit budgets. Summary
  construction is part of the same commit boundary.

The `formal` Lean 4 Lake project in the
[Architectura repository](https://github.com/valeria-org/architectura) machine-checks the
strict directed-simplification contract in Lean 4. Its proof-carrying rewrite
steps preserve exact values and specific invalid results for every input and
admissible choice environment; the fragment theorem lifts this to equality of
the modeled architectural observation set for every profile and separately
proves protected event contracts/resolutions and control shape,
persistent-choice-plan, complete mapping, liveness-certified DCE, and rollback
obligations. The Rust property matrix remains the correspondence check between
the private `choose_rewrite` implementation and that denotational model; a
mechanical certificate connection remains open, so this is not yet a source-level
proof of the compiled Rust function.

Use `simplify_fragment` for an instruction-local graph or
`simplify_function`/`SimplifyContext::simplify_function` for a CFG. Function-level
use is preferred whenever a `Terminator` can reference fragment values.

## License

Licensed under the MIT License.
