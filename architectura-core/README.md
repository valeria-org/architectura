# architectura-core

`architectura-core` is the IR-independent foundation of the
[Architectura](https://github.com/valeria-org/architectura)
instruction-semantics framework (and is also re-exported as `architectura::core`
from the unified [`architectura`](https://crates.io/crates/architectura) crate).
It defines the `IrEmitter` trait, architecture manifests, typed decode boundary,
semantic operation vocabulary (`SemProgram` / `MicroOpRef`), and checked
micro-operation VM.

It also exposes a separately versioned target-performance schema whose form,
microarchitecture, latency, throughput, resource, and fusion records never
participate in semantic identity or canonicalization.

## Usage

Add `architectura-core` to your `Cargo.toml` (when implementing a minimal
target-neutral `IrEmitter` or manifest consumer without the rest of
`architectura`):

```toml
[dependencies]
architectura-core = "0.4"
```

Optional Cargo features:

- `serde`: enables JSON/RON serialization and bounded loading for versioned semantic manifests, operations, and artifacts.

The crate supports Rust 1.100 and later and compiles for `wasm32-unknown-unknown`.

## Key abstractions

- **Emitter & VM (`IrEmitter`, `vm`)**: every semantic program is a verified list of typed micro-ops interpreted generically over `IrEmitter`. `vm::ProgramCursor` also supports externally driven, resumable execution across structured opaque service boundaries (`advance` / `supply_opaque` / `live_values`).
- **Guarded commits & contracts**: `LoadContractCond` / `StoreContractCond` predicate memory accesses, while `WriteRegCond` / `ApplyWritebackCond` predicate architectural register writes (requiring `IrEmitter::preserves_guarded_register_writes`).
- **Local monitors & guest atomicity**: `ClearReservation` clears a named local exclusive monitor after preflight (`preflight_reservation_clear`), and `Atomicity::GuestDefined` preserves architecture-scoped compound atomicity policies (`preflight_guest_atomicity`).
- **Typed decode boundary**: `DecodeContext<S>`, `DecodeOutcome`, and `CfgLiftConfig::decode_limits` separate architecture decoding from consumer policy.

For full documentation, see the [Architectura Book](https://github.com/valeria-org/architectura).

## License

Licensed under the MIT License.
