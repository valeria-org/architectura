# archsem-ref

`archsem-ref` is an independent bounded concrete executor for
[Architectura](https://github.com/valeria-org/architectura) (`archsem`)
semantics. It provides a reference execution path for conformance testing
without depending on a target compiler IR.

## Usage

Add `archsem-ref` to your `Cargo.toml`:

```toml
[dependencies]
archsem-ref = "0.1"
```

Optional Cargo features:

- `arm64-guest`: enables explicit AArch64 scalar/scalable access policies, integer FP values/status, and configurable byte-memory services (`ConcreteEnvironment::with_arm64_bindings` / `with_arm64_services`).

The library supports Rust 1.88 and later and compiles for
`wasm32-unknown-unknown`. Native differential tests remain host-specific.

## Capabilities

- **Transactional concrete machine (`ConcreteEnvironment`)**: models current-context byte memory and architectural register aliasing, tracks definedness, and executes instructions transactionally with explicit limits and trace events.
- **Resumable instruction execution (`suspend` / `resume`)**: `ReferenceEmitter::suspend()` and `ExecutionSession::suspend()` release the environment borrow into owned continuation state so an embedding can run external services across `archsem_core::vm::ProgramCursor`, using `prepare_opaque` and `complete_opaque`.
- **Memory, atomicity, and monitor policies**: supports opt-in sequential indivisible atomics (`with_sequential_atomic_accesses`), explicit guest-atomicity preflight (`MemoryEnvironment::preflight_guest_atomicity`), progressive/partial-fault store reporting (`memory_store_progress_bound` / `store_memory_progress`), unprivileged memory adapters, local-monitor reservation clears (`preflight_reservation_clear` / `clear_reservation`), and `FEAT_LOR` region-ordering adapters.
- **Guest value faults**: guest services can raise exact bounded `BitVector` payloads via `EnvironmentError::architectural_fault_with_value`, preserved as `FaultWithValue` trace events.

For full documentation and AArch64 binding contracts, see the
[Architectura repository](https://github.com/valeria-org/architectura).

## License

Licensed under the MIT License.
