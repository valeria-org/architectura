# archsem-wasm

`archsem-wasm` is the WebAssembly integration for Architectura. It validates
complete core modules, retains their type/index/state sections, enumerates all
operators enabled by the selected WebAssembly feature gates, and lifts the
normalized instruction routes through the generic `archsem-core`
decoder/lifter interfaces.

Add `archsem-wasm` to your `Cargo.toml` (the `wasm` feature is enabled by default):

```toml
[dependencies]
archsem-wasm = "0.1"
```

```text
cargo test -p archsem-wasm
```

The semantic source of truth is `archsem-wasm/semantics/` (`core.asem` and
`scalar.asem`), compiled into `OUT_DIR` at build time by `build.rs` via
`archsem-lang`. `core.asem` contains memory,
control, local/global, and runtime-state contracts. `scalar.asem` contains the
scalar integer and floating-point transformations.

`WasmModule::parse` is the module-level entry point and delegates validation
and module inventory to [fWASM](https://github.com/valeria-org/fWASM).
Function expressions are decoded through fWASM's typed instruction API;
Architectura adapts the decoded operators to its ASEM stack normalizer.
The crate re-exports `fwasm` and its matching `wasmparser` types for consumers.

`WasmModule::function_body` enumerates
the complete validated operator stream, including proposal-prefixed operators,
with exact byte ranges and validator-derived stack arities. The normalized
adapter covers scalar core instructions, typed and multi-value block results,
signature-aware calls, indirect branches, basic reference/table operations,
bulk-memory operations, and the modeled SIMD `v128` routes.

The remaining proposal families—full SIMD lane instruction coverage,
threads/atomics, exception and tail-call control, and GC object operations—also
lower through explicit ASEM opaque contracts. Opaque routes retain validated
stack inputs and outputs, with dedicated exception/return control routes, while
recording that lane state, synchronization, runtime objects, or exception state
are outside the current neutral architectural model. Memory64 addresses,
64-bit memargs, mixed-width bulk-memory indices, and typed exception-block
results, block parameters, and table/memory/vector immediates are normalized
structurally. Scalar/core routes remain exact where the ASEM source provides
those primitives; proposal routes are conservative opaque dataflow until those
state models are added. Opaque signatures above the checked-in ASEM route
matrix are rejected explicitly rather than silently dropping operands. Branch
label values and call arguments/results likewise use signature-specific ASEM
routes; the checked-in route limit is 16 values per direction, with explicit
diagnostics when a validated function exceeds it.

## Section inventory

`WasmModule::sections` lists every section, standard and custom, in
declaration order with the byte range it occupies — the "what is where" view a
native container gets from its section table. Imports and exports additionally
carry the offset of their own entry (`WasmImport::offset`,
`WasmExport::offset`), which for an imported function is the only address in
the module that belongs to it.

## Custom sections and names

Validation covers only the semantic sections, so the parser keeps every custom
section as a name plus its byte ranges into the module
(`WasmModule::custom_sections`, `custom_section("dylink.0")`). That is what
lets a consumer read a section this crate does not model — DWARF `.debug_*`,
`linking`, `producers` — without reparsing the binary.

The `name` section is resolved eagerly into `WasmModule::names`
(`WasmNames`): the module name and index -> name maps for functions, locals,
labels, types, tables, memories, globals, element and data segments, tags, and
GC fields. Function indices are the whole index space, so imports come first;
local indices number parameters before declared locals, matching the numbering
the function's own instructions use. `function_name`, `local_name` and
`global_name` are the direct lookups.

The `name` section is outside validation, so a producer bug there must not make
an otherwise valid module unopenable: a malformed subsection is skipped and
every name that did decode is kept.

`WASM_MANIFEST` declares both `WASM32` and `WASM64` mode profiles. The module
decoder selects address-stack types from each validated memory declaration;
callers should use `WASM64` when lifting a Memory64 function through the
generic Architectura context.

## License

Licensed under the MIT License.
