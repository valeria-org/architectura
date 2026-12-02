# archsem-arm64

`archsem-arm64` provides the AArch64 architecture manifest, NZCV flag model,
Asem-authored semantic tables, and instruction lifting implementation for
[Architectura](https://github.com/valeria-org/architectura) (`archsem`).

## Usage

Add `archsem-arm64` to your `Cargo.toml`:

```toml
[dependencies]
archsem-arm64 = "0.1"
```

Optional Cargo features:

- `farm64`: enables the `fARM64` 0.1.0 decoder adapter (`default = []`).

The crate supports Rust 1.88 and later and compiles for `wasm32-unknown-unknown`.

## Semantics and decoding

AArch64 instruction semantics are authored in Asem under `archsem-arm64/semantics/`
and compiled at build time into `OUT_DIR` by `build.rs` (via `archsem-lang`). Pure AArch64
branches (`B`, `B.cond`, `CBZ`, `TBZ`) are lowered directly from the decoder's
exact predicate and target.

Covered families span base integer, logical, bitfield, multiply/divide,
conditional, atomics, SIMD/FP (including FP16/BF16/FP8 profiles), crypto,
scalable vectors/predicates (SVE/SVE2 with `Z`/`P`/`FFR`), matrix/SME (`ZA`/`ZT`),
pointer authentication, MTE, MOPS, LS64, RCW, `FEAT_LOR` (`LDLAR`/`STLLR`), and
explicit Apple AMX/GXF vendor routes.

Instructions or encodings without admitted semantics fail explicitly rather than
approximating behavior. Optional architecture features, cumulative FPSR/traps,
system-register policy, and guest memory/exception contracts remain explicit
partial boundaries resolved through typed guest bindings (`archsem-ref` /
`archsem-capi`). See the
[Architectura repository](https://github.com/valeria-org/architectura) for the
scalable storage and extension binding contracts.

## Verification

Run the executable coverage report and decoder corpus sweep from the workspace:

```bash
cargo run --locked -p archsem-export -- coverage arm64
cargo run --release -p archsem-arm64 --features farm64 --example code_sweep -- --check
```

## License

Licensed under the MIT License.
