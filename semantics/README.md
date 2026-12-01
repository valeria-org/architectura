# semantics/ — Asem source

Hand-authored instruction semantics in the **Asem** source language (`.asem`),
compiled by `archsemc` (see `archsem-lang`).

For editing these files, `archsem-lsp` is a language server
that runs the same compiler on every keystroke; the Zed extension that starts it
is in `editors/zed/asem`.

These files are **not** part of a normal `cargo build`. They are compiled by the
host tool into checked-in Rust under the architecture crates.

## Layout

```text
semantics/
    x86/
        opmask.asem     # AVX-512 opmask (K-register) family — templates -> generated Rust
    arm64/              # AArch64 families
    wasm/               # WebAssembly core and scalar routes (archsem-wasm)
    lua/                # Lua/LuaJIT boxed values, numeric arithmetic/comparisons/loops
                        # and runtime contracts (archsem-lua)
    evm/                # Edit scalar.asem directly; core/external are emitted by
                        # archsem-evm/tools/gen_asem.py
    python/             # CPython 3.11.9 baseline wordcode and ordered runtime contracts
    cil/                # ECMA-335 CIL scalar and control routes (archsem-cil);
                        # the route matrix is emitted by archsem-cil/tools/gen_asem.py
```

## Workflow

```bash
# Verify a source file parses, type-checks, and passes the semantic verifier:
archsemc check semantics/x86/opmask.asem

# Confirm the checked-in generated module is up to date with the source:
archsemc build --emit rust \
    --out archsem-x86/src/generated/opmask_programs.rs \
    --check semantics/x86/opmask.asem

# Regenerate the checked-in module after editing the source (without
# `--write`, the build only prints to stdout and writes nothing):
archsemc build --emit rust \
    --out archsem-x86/src/generated/opmask_programs.rs \
    --write semantics/x86/opmask.asem
```

`--check` byte-compares the **complete** emitted file — provenance header,
module body, and form catalog — against the target, so it is exactly the
question "would `--write` change this file?". Nothing else is a safe reading of
"up to date": a `features()`/`modes()`-only form edit changes no micro-op, so
every program in the body is byte-identical and only the catalog moves. On a
mismatch the error names the section that differs.

The parity between `x86/opmask.asem` and the checked-in
`archsem-x86/src/generated/opmask_programs.rs` is also enforced as a Rust test in
`archsem-lang/tests/opmask_parity.rs`. `cargo run -p archsem-gen -- --check` is a
second route to the same comparison for that one module; it renders the same
bytes as `archsemc`, naming the source the same way, so the two tools never
disagree about whether the checked-in file is current.
