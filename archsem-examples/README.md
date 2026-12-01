# archsem API examples

These runnable examples use only Architectura's target-neutral crates and a
two-opcode toy manifest. They select no production ISA, backend, operating
system, ABI, loader policy, or deobfuscation strategy.

- `direct_emission` emits directly through `IrEmitter` into neutral RTL.
- `record_rtl_simplify_replay` records generic semantics, captures the same
  emitter-generic producer as RTL, simplifies it, and replays it to a recorder.
- `runtime_loaded_semantics` admits and concrete-specialization verifies a
  versioned JSON semantic program under explicit resource limits, then
  demonstrates incompatible-major rejection.
- `reachable_cfg` decodes and lifts a bounded reachable control-flow graph.
- `bounded_symex` builds and executes a solver-neutral symbolic program with
  explicit node, step, path, and block-visit budgets.
- `proof_obligation` projects one terminal path through its symbolic program into
  the stable typed term/event sink, preserving per-term fidelity/provenance and
  deterministic statistics before round-tripping the solver-neutral JSON
  artifact.

The `external_symbolic_consumer` integration test goes one step beyond the
example: a consumer that receives only the JSON artifact evaluates a symbolic
branch and indirect target, then the caller maps the returned semantic-site
provenance back to the exact originating instructions.

Run all six through the shared smoke test:

```text
cargo test -p archsem-examples --test smoke -- --nocapture
```

Or run one example directly:

```text
cargo run -p archsem-examples --example bounded_symex
```
