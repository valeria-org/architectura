# archsem-gen

`archsem-gen` is a host-only workspace tool for repetitive semantic-family
definitions. Architecture crates compile checked-in Rust and never run this tool
from `build.rs` or consume source from `OUT_DIR`.

Each family member is first built with `archsem-core`'s checked program builder.
Generation stops unless canonical verification succeeds. The renderer then emits
that verified operation stream, together with mnemonic routing derived from the
same family specification.

The initial migration covers the narrow-width x86 AVX-512 opmask `KNOT`, `KXNOR`,
and `KADD` forms. Their table rows remain untouched, so table indices are stable;
their operation order, implicit mnemonic identity, and semantic revision also
remain unchanged.

```text
cargo run -p archsem-gen -- --check
cargo run -p archsem-gen -- --write
cargo run -p archsem-gen -- --stdout
```

`--check` is the safe default. It regenerates in memory and byte-compares the
result with `archsem-x86/src/generated/opmask_programs.rs`. `--write` is always an
explicit source-tree update, while `--stdout` is useful for reviewing a proposed
diff. Generated source is deliberately ordinary, rustfmt-stable Rust so reviews
show semantic operations rather than opaque encoded data.
