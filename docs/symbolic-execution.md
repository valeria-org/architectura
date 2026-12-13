# Symbolic execution in Architectura 0.6

**Keep the executor as an optional module.** Most consumers can use the decoder,
lifter, integer simplifier and concrete interpreter without a symbolic engine.
The verification tools still need their instruction semantics, register replay
and proof artifacts. The [0.4.0 manifest](https://github.com/valeria-org/architectura/blob/v0.4.0/architectura/Cargo.toml)
enabled symbolic execution by default. Since 0.5 it has been opt-in.

## Choosing an interface

| Starting point | Recommended approach |
| --- | --- |
| Machine instructions and a custom destination IR | Implement `IrEmitter` and emit directly into that IR. Use the consumer's existing SSA and CFG. |
| An Architectura function | Enable `symex` and use the register SSA builder, native executor, execution policies and budgets. |
| Expressions with Architectura's partial semantics | Start with `ExprArena` or `SemanticExprArena`. These preserve provenance and track invalid operations. |
| A foreign graph already lowered into Bitwright | Retain that context. Test the experimental [guarded scalar operations](../architectura/src/symex/guarded.rs) only when their semantics match the host. |
| LLVM transformations | Keep the LLVM refinement checker. Poison, immediate undefined behavior and nondeterministic choices require separate treatment. |

The [responsibility audit](symbolic-responsibilities.md) covers all native modules
and overlaps with Bitwright. The [foreign IR experiment](../experiments/foreign-ir/README.md)
compares a direct Bitwright implementation with the scalar interface. See also the
[LLVM and Taroo integration guide](llvm-symbolic-integration.md).

## Experimental adapters

The [borrowed execution study](../experiments/foreign-ir/traversal.md)
measures traversal separately from the original guarded scalar comparison.
The generic driver, direct symbolic emitter, live LLVM visitor and typed
P-Code reader remain in an unpublished workspace. Existing native
verification APIs and default features are unchanged.

For a consumer of raw operations, the separate optional `pcode` feature
exports a single checked instruction using the supported AArch64 profile.
See the [Ghidra pilot](../experiments/ghidra/README.md) for the language
layout, restrictions and independent execution tests. The Rust exporter
requires neither a symbolic engine nor a JVM.

## Rust migration

For an application using the symbolic APIs, add the feature **before**
upgrading. Keep existing architecture and serialization features. The following example
shows the resulting dependency after upgrading.

```toml
[dependencies]
architectura = { version = "0.6", features = ["arm64", "symex"] }
```

Change the version to `"0.6"` for all direct
Architectura dependencies. Applications using only lifting can omit `symex`.
The 0.6 defaults are `ir`, `simplify`, `record` and `reference`.
For a smaller build, keep `default-features = false` and select only the
modules in use. The LLVM 21 producer is an explicit `llvm` feature and
does not pull in Bitwright.

- `symex` enables the native engine, IR, simplifier and Bitwright.
- `full` includes `symex` and the portable frontends. Enable LLVM, P-Code export and the two specialized features below separately.
- `transform-check` enables `symex` and the native fragment and function rewrite checks.
- `symex-interop` enables `symex` and the experimental `symex::guarded` module.
  Keep any pilot in a separate validation target. Both sides must use the
  same Bitwright package version, source and context for any shared handles.

### Bitwright 0.34

In 0.6, consumers sharing expression handles through `symex-interop`
must upgrade their own direct dependency to `bitwright = "0.34.0"` in the
same dependency graph. Regenerate the consumer lockfile and check
`cargo tree -d` for duplicate Bitwright versions. Create expressions in the
context that evaluates them. Rebuild any external caches keyed by old
expression hashes. Native-only callers need no source changes.

The [integration audit](../experiments/bitwright/README.md) covers path-scoped
facts, replay, solver limits and batching. Native symbolic execution uses only
`mba` and `eqsat`. The standalone proof experiments opt into `prove`.

### Equivalence domain

`SmtLibEquivConfig::default()` and `archsem-export equiv --smtlib` now
compare output definedness across the full input domain allowed by the
path assumptions and choice constraints. The old default could hide a
counterexample by assuming both outputs were defined. Recheck earlier
paired proofs involving partial operations. Set the nested
`config.smtlib.assert_definedness_roots = true` explicitly only to require
every definedness root on both sides. A standalone `SmtLibConfig::default()`
still imposes that restriction. The native checker continues to return
`Unknown` for obligations carrying such roots or path assumptions.

### Checking features

The workspace dependency now opts out of defaults. When adding a workspace
member, specify its features at the dependency site. An application checking
its shipped build should inspect normal and build edges of that application
alone. An all-workspace build can unify features from unrelated test and
verification tools, and a lockfile can contain unused optional packages.

```sh
cargo tree --locked -p architectura -e normal,build
cargo tree --locked -p architectura --features symex -e normal,build -i bitwright
cargo tree --locked -p archsem-capi --no-default-features -e normal,build
python scripts/check-symex-features.py
```

## C and C++ migration

The native wrapper retains its default of **ON**. Use
`cmake -S archsem-capi -B build/capi -DARCHSEM_SYMEX=OFF` for the
standalone build without Bitwright. If invoking Cargo directly, use
`cargo build --locked -p archsem-capi --no-default-features`.
The corresponding explicit enabled form adds `--features symex`.
Build in a separate invocation from tools that request the symbolic engine.
No C ABI changes are needed. Check `archsem_symex_available()` before
requesting a report. A disabled library returns `ARCHSEM_STATUS_UNSUPPORTED`
for symbolic execution.

## Public API recommendation

Keep `symex-interop` experimental until a consumer can remove real code
without weakening its evidence or exceeding its resource limits. A caller
borrows its own Bitwright context and builds a mismatch predicate with
`Value::differs`. It must account for each exit, fault kind, memory effect
and live output and retain the meaning of its own operations. A caller
must never use the two sides' combined definedness as a shortcut to
unconditional equivalence. A solver timeout, unsupported operation or
unmatched continuation cannot certify a transformation.

The scalar API owns no global cache, worker threads or solver. The host can
poll between bounded operations. Native execution retains its existing
policy interfaces. This experiment provides no general preemption mechanism
for an existing native execution or for a single Bitwright construction call.
Node limits bound symbolic work. A production service also needs a host
memory quota, a per-request solver budget and measured cancellation behavior.
