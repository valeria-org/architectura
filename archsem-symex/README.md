# archsem-symex

Self-contained bounded symbolic execution for [Architectura](https://github.com/valeria-org/architectura)'s neutral IR (`archsem-ir`), with no dependency on LLVM or an external SMT solver.

## Usage

Add `archsem-symex` to your `Cargo.toml`:

```toml
[dependencies]
archsem-symex = "0.1"
```

Optional Cargo features:

- `serde`: enables schema-versioned, bounded JSON/RON artifacts (`ExecutionReportArtifact`, `ConcolicExecutionArtifact`, `ProofObligationArtifact`, `InstructionValidationArtifact`, and `InstructionCounterexampleArtifact`).
- `transform-check`: enables `check_fragment_transform` for translation validation of fragment rewrites in fuzzing and tests.

## Capabilities

- **Symbolic arena (`ExprArena`)**: strict 1–512-bit constants and operations, stable named/fresh inputs, typed architectural choices with explicit identity/scope/correlation/domain, ternary selects, hard node budgets, and iterative memoized substitution. Partial-operation metadata (division by zero, signed overflow, out-of-range shifts/rotates, non-byte swaps) is tracked explicitly.
- **Bounded path exploration (`ExecutionConfig`)**: lowers complete `archsem-ir::Function`s through executable register-SSA replay to preserve parent-register aliasing, partial writes, clobbers, and edge assignments. Independent budget families cover paths, expressions, substitution, recursion, memory, and diagnostics—every exhaustion reports a distinct `BudgetKind`.
- **Solver-neutral feasibility & provenance**: prunes only proved contradictions via constant truth, equality/disequality classes, masked known-bits, choice-domain masks/ranges, and 1–512-bit intervals. `SymbolicFidelity` and `SymbolicProvenance` track semantic coverage and bounded origins, with deterministic topological slicing via `dependency_slice`.
- **Pluggable execution policies (`ExecutionContext`)**: caller-supplied memory, opaque-intrinsic, call-summary, and advanced `EffectPolicy` hooks (fences, atomics, LL/SC, transactions, checkpoints, faults, traps). `ExactByteMemory` provides a small concrete-address byte-memory model for validation.
- **Concolic execution (`execute_concolic`)**: deterministic single-path replay driven by a typed `ConcolicTrace` of branch decisions, switch selectors, indirect targets, and observed ordinary memory loads/stores.
- **Proof obligations & counterexamples**: solver-neutral `ProofObligation` and `InstructionValidationObligationBuilder` export reachable term DAGs, path preconditions, observable roots, register deltas, and memory/fence event traces for external verification, with checked `InstructionCounterexampleArtifact` re-import.

For full documentation, see the [Architectura Book](https://github.com/valeria-org/architectura).

## License

Licensed under the MIT License.

> **Note:** `archsem-symex` depends on [`bitwright`](https://crates.io/crates/bitwright), which uses the `PolyForm-Noncommercial-1.0.0` license (free for noncommercial use; commercial use requires a license from `bitwright`'s licensor).
