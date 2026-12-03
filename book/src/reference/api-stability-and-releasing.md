# API Stability & Releasing

This chapter summarizes Architectura's public API evolution rules (`docs/api-stability.md`), external formal oracle protocol (`docs/external-formal-oracles.md`), deterministic performance baselines (`docs/performance-baselines.md`), and staged release process (`docs/releasing.md`).

## Public API Stability Policy

Architectura is currently **pre-0.2**: semantic and artifact contracts are versioned and validated, while deliberate public API refinements remain permitted until 0.2 is cut (monitored via `cargo-semver-checks` on the three published libraries in CI).

### Closed Vocabulary vs. Extensible Boundaries

- **Closed Semantic Vocabulary (Exhaustive Matching):** Representation-bearing types that *are* the portable semantic language—`architectura::core::IrEmitter`, `SemProgram`, `MicroOp`, control/memory/fault/choice/decode contracts, `architectura::record::SemanticAction`, and `architectura::ir` RTL `Node`s, events, origins, and SSA records—may be matched exhaustively. Adding a primitive is a semantic language change so consumers are never silently incomplete.
- **Open-Ended Results (`#[non_exhaustive]`):** Failures, resource/boundary reasons, evidence classifications, and backend capability outcomes use `#[non_exhaustive]` so callers fail closed or preserve unknown future cases. Analysis-internal arena indices (e.g., `architectura::symex` expression nodes) are opaque behind typed accessors.

### Extension-Point Taxonomy

Public extension points follow six explicit roles:

| Suffix | Responsibility |
| --- | --- |
| `Emitter` | Receives the portable semantic vocabulary and constructs another IR (`RtlEmitter`, `LlvmEmitter`, `ReferenceEmitter`) |
| `Environment` | Supplies concrete external state and records effects (`ConcreteEnvironment`, `ReferenceEnvironment`) |
| `Policy` | Chooses a bounded analysis action without supplying machine state (`MemoryPartitionPolicy`, `MemoryPolicy`, `CallPolicy`) |
| `Provider` | Supplies caller-owned facts, summaries, choices, or supplements (`ChoiceProvider`, `CallSummaryProvider`, `OriginSupplementProvider`) |
| `Sink` | Consumes an exported stream or obligation (`FunctionReplaySink`, `RegisterSsaReplaySink`, `ProofObligationSink`) |
| `Adapter` | Translates to an external framework or toolchain |

## External Formal Oracle Sidecar Protocol (`archsem-conformance::external_oracle`)

To validate semantics against independently installed formal ISA models (Arm ASL, K x86-64, ACL2 `x86isa`) without embedding external toolchains, licenses, or command execution into `architectura`, `archsem-conformance::external_oracle` defines a bounded JSON/RON exchange protocol:

```text
architectura process                independently managed sidecar
--------------------                -----------------------------
ExternalOracleRequest  ──────────▶  translate & execute ASL / K / ACL2
ExternalOracleResponse ◀──────────  observed / unsupported / unavailable
compare_external_result()
  ├─ Agreement
  └─ OracleDisagreementArtifact
```

- **Schemas:** `archsem.external-oracle-request` (v1.0) and `archsem.external-oracle-response`.
- **Cryptographic Request Binding:** Every response carries `request_binding` (`sha256` canonical revision 1 over the complete validated request: architecture, profile, sorted context, address, bytes, initial registers/flags/memory, choices, environment inputs, and model name/version/revision), preventing response substitution.
- **Typed Non-Agreement:** `unsupported` (model lacks coverage or observation vocabulary) and `unavailable` (`model_not_installed`, `license_not_accepted`, `toolchain_incompatible`, timeout) remain distinct from `observed` mismatches (`OracleDisagreementArtifact`).
- **Maintained Differential:** `archsem-conformance/oracles/x86isa` maintains a pinned ACL2 8.5 / `x86isa` differential fixture (`48 89 d8` `MOV RAX, RBX`) with source-hash verification (`ARCHSEM_X86ISA_LIVE=1`).

## Deterministic Performance Baselines (`archsem-benchmarks`)

Rather than brittle wall-clock assertions in CI, `archsem-benchmarks` guards provider-pipeline regressions using deterministic work units, output units, SHA-256/checksum verification, and generous allocation ceilings stored in `archsem-benchmarks/baselines/semantics_pipeline.json`:

| Stage | Fixed Workload | Work Unit | Output Unit |
| --- | --- | --- | --- |
| `decode_lift` | 384 instances from a 6-instruction x86 corpus | Decoded instructions + actions | Recorded actions |
| `vm_interpret` | 32 interpretations of a 64-lane VM program | Verified expanded micro-ops | Recorded actions |
| `rtl_build` | 1 fragment with 256 redundant outputs | RTL nodes built | Fragment events |
| `optimize` | 1 copy of that redundant fragment | Simplifier node visits | Retained RTL nodes |
| `replay` | 32 replays of the optimized fragment | Input RTL nodes replayed | Replayed record events |
| `bounded_symex` | 8 executions of a depth-3, 15-block CFG | Symbolic execution steps | Completed return paths |

Run the CI deterministic check or local release calibration via:

```bash
# CI deterministic contract (work, output, checksum, allocation ceilings):
cargo test --locked -p archsem-benchmarks --bench semantics_pipeline -- --check

# Local calibration / median-of-7 release timing:
cargo bench --locked -p archsem-benchmarks --bench semantics_pipeline -- --calibrate
cargo bench --locked -p archsem-benchmarks --bench semantics_pipeline
```

## Staged `crates.io` Release Procedure

### Pre-Release Verification Gates (Rust 1.100)

```bash
cargo fmt --all -- --check
cargo test --locked --workspace --features architectura/full,architectura-core/serde,architectura-lang/serde,archsem-capi/symex

cargo check --locked --target wasm32-unknown-unknown -p architectura-core -p architectura \
  --features architectura-core/serde,architectura/ir,architectura/simplify,architectura/record,architectura/reference,architectura/symex,architectura/x86-semantics,architectura/arm64-semantics,architectura/serde

cargo check --locked --target wasm32-wasip1 -p architectura-core -p architectura \
  --features architectura-core/serde,architectura/ir,architectura/simplify,architectura/record,architectura/reference,architectura/symex,architectura/x86-semantics,architectura/arm64-semantics,architectura/serde
```

### Staged Dependency Order

Publish the **three `crates.io` libraries** in topological order, verifying each archive (`cargo package --locked -p <crate>` and `cargo publish --locked -p <crate> --dry-run`) and waiting for index visibility before packaging the next crate:

1. `architectura-core` (zero-IR foundation)
2. `architectura-lang` (build-time `.asem` compiler and `SemanticsBuild` driver)
3. `architectura` (unified user-facing library containing IR, simplification, recording, reference/symbolic/LLVM backends, and all ISA/VM frontends)

Host-only tools (`archsemc`, `archsem-lsp`, `archsem-export`, `archsem-uops-info`), internal test/benchmark harnesses (`archsem-conformance`, `archsem-examples`, `archsem-benchmarks`), and the native `archsem-capi` library remain `publish = false`.
