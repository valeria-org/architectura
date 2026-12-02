# Architectura fuzz targets

These bounded, public-API harnesses cover the trust boundaries named in the
release roadmap:

- Asem source compilation (`architectura-lang`), from text to verified `SemProgram`s;
- semantic-program construction, canonical verification, and interpretation (`architectura-core`);
- owned JSON/RON program and decode-table admission;
- x86 byte and AArch64 word decode-to-lift paths (`architectura`);
- neutral RTL validation, optimization, and directed simplification (`architectura::ir` / `architectura::simplify`);
- register expression forwarding, register constant propagation, and constant
  control-flow folding over multi-block functions; and
- symbolic-execution resource budgets (`architectura::symex`).

Install `cargo-fuzz`, then run a target from the repository root, for example:

```text
cargo install cargo-fuzz
cargo fuzz run --fuzz-dir fuzz sem_program
```

## Leak detection

A target that decodes x86 must be run with the suppressions file, or a *clean*
run exits non-zero and a successful run becomes indistinguishable from a
crashing one:

```text
LSAN_OPTIONS=suppressions=$PWD/fuzz/lsan-suppressions.txt \
ASAN_SYMBOLIZER_PATH=$(ls /usr/lib/llvm-*/bin/llvm-symbolizer | head -1) \
cargo fuzz run --fuzz-dir fuzz x86_decode_lift
```

`ASAN_SYMBOLIZER_PATH` is not optional: LeakSanitizer matches suppressions by
frame name, `cargo fuzz` puts no symbolizer on `PATH`, and an unsymbolized
report silently matches nothing.

What is suppressed is iced-x86 deserializing its opcode handler tables once into
a `lazy_static` it never drops — 12 allocations, 552 bytes, reached from
`Decoder::try_with_ip`, so any target that decodes at all allocates them. It is
constant, not growth: the same 12 allocations appear after 20 executions and
after 722,502. Detection stays *on*, so a real leak in `architectura*` still ends
the run.

Note that this is the opposite call from `asem_compile` below, and deliberately
so. That leak is this repository's own and it grows with every input, so hiding
it by name would hide the growth; the honest option there is to turn detection
off for that target and say why.

`asem_compile` must be run with leak detection disabled:

```text
ASAN_OPTIONS=detect_leaks=0 cargo fuzz run --fuzz-dir fuzz asem_compile
```

The environment variable, not `-detect_leaks=0`: the libFuzzer flag suppresses
the per-run check but LeakSanitizer still runs at process exit, where a long
session has accumulated every compile's allocations.

The Asem lowerer allocates its micro-op slices with `Box::leak`, because a
`SemProgram` is a `&'static` borrow and `archsemc` compiles once and exits.
LeakSanitizer therefore reports every *successful* compile, which ends the run
on the first valid unit.

## Checking rewrites

The `transform-check` feature checks every rewrite the `rtl_optimize` target and
the decode-and-lift targets make: the neutral optimizer's and the directed
simplifier's (see `architectura::symex::check_fragment_transform`). A rewrite bitwright
refutes, one that changes a value or where it is invalid, ends the run; one it
cannot decide passes. It costs a translation and a proof per rewritten value, so
it is off unless asked for:

```text
cargo fuzz run --fuzz-dir fuzz rtl_optimize --features transform-check
```

With the feature, the `function_passes` target also checks the function passes
it runs (see `architectura::symex::check_function_transform`): each block must compute
the paired values, end with the same registers, and leave for the same
successor.

```text
cargo fuzz run --fuzz-dir fuzz function_passes --features transform-check
```

## Seeding

Two targets need a seeded corpus to be useful, because a mutation-only fuzzer
will not construct their inputs by chance.

`x86_decode_lift` takes a mode byte, a CPU-feature mask, and instruction bytes.
Random bytes essentially never form a four-byte EVEX prefix carrying `{er}`, so
the encodings with the most architectural conditioning are the ones a byte
fuzzer is least likely to find:

```text
cargo run --manifest-path fuzz/Cargo.toml --bin seed_x86_fp_corpus
```

That sweeps a structured encoding space and writes a couple of samples per
`(mnemonic, encoding)` for the floating-point families and their decode-group
neighbours — currently 155 encodings across 111 mnemonics. The seeds are
regenerated rather than committed; only findings are kept in the corpus.

`asem_compile` seeds from the real semantics:

```text
cp architectura/semantics/x86/*.asem architectura/semantics/arm64/*.asem fuzz/corpus/asem_compile/
```

Every harness caps input-derived work before invoking Architectura. Rejection is a
valid result; a panic, accepted malformed artifact, invalid successful RTL, or
budget escape is a finding. Minimized findings belong in
`fuzz/corpus/<target>/` and in the matching normal regression suite.
