# archsem-x86

`archsem-x86` provides the x86-64 architecture manifest, register and flag
model, semantic tables, and instruction lifting implementation for
[Architectura](https://github.com/valeria-org/architectura). Lifting covers 64-bit
long mode (`LONG64`), 32-bit protected/compatibility mode (`PROT32`), and
16-bit real-address mode (`REAL16`).

```toml
[dependencies]
archsem-x86 = "0.1"
```

The optional `iced` feature enables the iced-x86 decoder adapter. The crate
then also exposes Architectura-owned stable x86 form resolution and typed
target-performance/fusion queries from checked decoded instructions. Real
measurement tables are supplied separately; missing data stays explicit.
The crate supports Rust 1.88 and later and is intended to compile for
`wasm32-unknown-unknown`.

Licensed under the MIT License.
