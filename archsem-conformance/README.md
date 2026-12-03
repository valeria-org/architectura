# archsem-conformance

`archsem-conformance` contains the bounded executable corpus and reusable
harnesses used to compare archsem components. It covers the semantic VM,
recording, neutral IR, simplification, reference execution, and symbolic
execution.

```toml
[dev-dependencies]
archsem-conformance = "0.1"
```

The library portion supports Rust 1.100 and later and compiles for
`wasm32-unknown-unknown`. External formal-oracle and subprocess tests are
host-only.

Licensed under the MIT License.
