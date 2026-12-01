# archsem-record

`archsem-record` provides an
[`IrEmitter`](https://docs.rs/archsem-core/latest/archsem_core/trait.IrEmitter.html)
implementation that records checked semantic actions as backend-neutral data.
It is part of the [Architectura](https://github.com/valeria-org/architectura) workspace.

```toml
[dependencies]
archsem-record = "0.1"
```

Enable `serde` for serializable action streams. The crate supports Rust 1.88
and later and is intended to compile for `wasm32-unknown-unknown`.

Licensed under the MIT License.
