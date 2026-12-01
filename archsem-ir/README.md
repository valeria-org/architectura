# archsem-ir

`archsem-ir` captures [Architectura](https://github.com/valeria-org/architectura)
(`archsem`) actions as typed, ordered, backend-neutral RTL and SSA. It provides
validation, reachable CFG construction, normalization, deterministic
fingerprinting, and replay into another `IrEmitter`.

## Usage

Add `archsem-ir` to your `Cargo.toml`:

```toml
[dependencies]
archsem-ir = "0.1"
```

The crate supports Rust 1.88 and later and compiles for `wasm32-unknown-unknown`.

## Capabilities

- **Neutral RTL & CFG construction**: records register reads/writes, guarded register writes (`Node::WriteRegCond`), memory contracts, local-monitor clears (`Node::ClearReservation`), faults, choices, fences, and control flow into immutable fragments and functions.
- **Typed floating-point nodes**: preserves `Node::FpFma`, `Node::FpFmaStatus`, `Node::FpUnary`, `Node::FpCompare`, and `Node::FpBinOpStatus` with rounding modes, optional control snapshots, and 32-bit neutral `FpExceptionFlags` through optimization, slicing, fingerprinting, and replay.
- **Register SSA, slicing, and replay**: computes register SSA, event/dependency graphs, backward slices, and deterministic fragment/function fingerprints, and replays fragments or functions into downstream backends with preflight capability checks.

See the [Architectura repository](https://github.com/valeria-org/architectura) for
examples and the normative semantic contract.

## License

Licensed under the MIT License.
