# Symbolic execution experiments

Start with the [borrowed traversal comparison](traversal.md) for the
handwritten, eager and lazy visitors, supported contracts and adoption
guidance. See the [direct instruction emitter](emitter.md), [live LLVM
refinement](live-llvm.md) and [raw P-Code interoperability](../ghidra/README.md)
for independent comparisons. The [scaling study](scaling.md) compares longer
loops, larger graphs, multi-instruction jobs and memory traces, and records
the adoption decision. The original guarded scalar control follows.

## Guarded scalar comparison

**Finding.** A host that already lowers to Bitwright can reuse a guarded
scalar value with one context and no second lift. The original Bitwright
0.32.50 comparison found identical verdicts, witnesses, allocations, peak
live heap, expression counts and solver work with direct and shared builds.
The [historical measurements](#historical-direct-vs-shared-comparison)
showed no speedup. Keep the helper experimental and keep the native
executor optional. Migrating a consumer makes sense only when it removes
local code and passes that consumer's own tests.

## Reproduce

Run from the root of Architectura with the checked-in lockfile. The independent
package has its own workspace and is never published.

```sh
cargo test --locked --manifest-path experiments/foreign-ir/Cargo.toml
cargo test --locked --manifest-path experiments/foreign-ir/Cargo.toml --no-default-features
python experiments/foreign-ir/measure.py > comparison.csv
```

The [host](src/lib.rs) uses a small SSA diamond. It lowers each side into the
same Bitwright context. The caller owns traversal, the initial memory,
successor discovery, operation semantics and the final decision. The
[direct control](src/direct.rs) builds scalar expressions with Bitwright
alone. With `interop` the host uses Architectura's
[guarded values](../../architectura/src/symex/guarded.rs). Neither path
constructs an Architectura `Function`, `SymbolicProgram` or `ExprArena`.
Both resolve the same Bitwright 0.34.0 with `prove`, `mba` and `eqsat`.
The control is a matched implementation of the fixture. The timings are
specific to this experiment.

## What is compared

The three inputs are two bytes `x` and `d` and a 16-bit count. On the
`x < 128` edge the host computes an edge argument and makes two byte
stores at `x & 1` and 0, in that order. On the other edge it computes a
different argument and preserves memory. One merge selects the argument.
Bitwright's `Memory` joins the two versions and loads both bytes. Addresses
0 and 1 initially hold `x` and `d`, respectively. All other addresses
are explicitly zero, and this fixture cannot access them. A second branch
at `d == 1` transfers the argument to a successor that can be missing.

The comparison observes the appropriate payload, whether the successor
is unresolved, and both bytes. A missing successor on both sides still
requires comparing the live argument and memory. Agreement at an open
cut yields `Unknown(Unresolved)`. A difference with an open edge returns
`InconclusiveWithOpenEdge` with its replayed input. Discovery extends the
saved frontier by one step. A test proves agreement with a fresh lowering.
This is one acyclic region with one known cut identity. General CFG
invalidation, cyclic joins and calls remain host responsibilities.

The solver checks validity of the negated observation mismatch. A
counterexample identifies one input where the observations differ. The
same pair can agree on other inputs. Each assignment must have its
declared width, including the full 16-bit count. Missing symbols default
to zero. For every model, an independent Rust interpreter must reproduce
the difference before the caller can report a witness. A failed replay is
`Unknown(BadWitness)`. The first experiment let a speculative memory merge
create a free base-cell symbol that the input model did not own. Replay
rejected that model. Declaring the initial state above eliminated the extra
symbol without filtering inputs or ignoring unmatched model keys.

[Tests](src/tests.rs) check 64 reachability, definedness and payload
combinations, narrow and wide shift counts, the signed division boundary,
strict and lazy conditionals, a seeded family of 20 wrong successor values,
and explicit alias, zero-divisor, shift and domain mutations. They compare
the computed payload and both bytes against concrete execution on 1,080
input and program combinations. Unsupported calls, cancellation and
exhausted step, expression, circuit or search budgets remain inconclusive.
`compare_observing` exposes the full Bitwright unknown for every
undecided slice in the live context, including any guard and exactness
flag. Inspect the guard there before its context is dropped. Only a
search-budget result resumes the same question. The compact `compare`
report keeps the stop category. Other frontends can use `solve_observing`
to inspect the same evidence across multiple questions on one budget.
This fixture disables speculative simplification and case splitting to
keep the solver budget explicit.
A serial and a three-worker run compare the complete reports including work
counts. The [LLVM tests](tests/llvm.rs) check three directional
refinements and replay reverse witnesses using Rust checked shifts,
unsigned division and signed division. See the [LLVM review](../../docs/llvm-symbolic-integration.md)
for why an equality test alone is insufficient.

## Bitwright 0.34.0 migration

The migration comparison used revision `8bb5cd9d` as its candidate. It
predates the additional memory, visit and replay charges below. Use the
same revision for both builds in a new direct vs shared comparison.

The [migration results](migration.csv) compare two shared release builds.
The baseline is Architectura v0.5.0 at `a89a10c2` with its standalone
Bitwright 0.32.50 lockfile. The candidate uses 0.34.0 with the witness
checks and unknown reporting described above. This comparison measures
the integrated change. It cannot attribute a timing difference to
Bitwright alone.

To reproduce, build each revision with
`cargo build --release --locked --manifest-path experiments/foreign-ir/Cargo.toml`
and save each `foreign-ir` binary separately. Pass the two saved paths
in baseline, candidate order from the repository root.

```sh
python experiments/foreign-ir/measure.py --shared-binaries ./before ./after > migration.csv
```

Measured on 2026-12-12 with Rust 1.100.1, x86-64 Windows MSVC, Intel Core
i5-9600KF, one calling thread. The ABBA BAAB process order and timing
method match the historical comparison below. Each call creates a fresh
context and proof question after a process warmup. These measurements do
not exercise a persistent expression cache. Each row gives the median of
four process medians, in microseconds. Percentages use unrounded times.

| Fixture | 0.32.50 µs | 0.34.0 µs | Change | Allocations old → new | New peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Identity | 23.91 | 23.65 | −1.1% | 183 → 167 | 5,011 |
| Equivalent arithmetic | 991.61 | 969.65 | −2.2% | 1,228 → 1,212 | 124,042 |
| Wrong zero-divisor result | 299.51 | 307.02 | +2.5% | 1,705 → 1,689 | 267,345 |
| Changed definedness | 46.33 | 44.36 | −4.3% | 402 → 386 | 21,663 |
| Truncated count | 482.00 | 488.38 | +1.3% | 1,747 → 1,731 | 266,882 |
| Reversed aliasing stores | 227.77 | 223.09 | −2.1% | 933 → 911 | 98,796 |
| Open cut | 22.99 | 22.77 | −1.0% | 183 → 167 | 5,011 |
| Unsupported call | 15.48 | 15.06 | −2.7% | 123 → 113 | 4,431 |
| Cancel after step four | 1.67 | 1.67 | −0.3% | 16 → 16 | 1,977 |
| Cancel after a solver slice | 359.70 | 364.05 | +1.2% | 1,084 → 1,068 | 124,042 |

Across 168,000 timed calls the builds agreed on all ten verdicts per
suite, including two proofs, four independently replayed counterexamples
and four inconclusive results. Each fixture retained identical expression
and solver counts, including the arithmetic proof's 41 expressions, 382
circuit nodes, 291 conflicts and 7,112 propagations in four slices.
Allocation calls for one comparison of each fixture fell from 7,604 to
7,460. Peak requested heap dropped by 36 bytes for identity, open cut and
unsupported call. It was unchanged elsewhere. No measured call retained
heap. The sum of the ten medians moved from 2,470.96 to 2,459.70 µs
(−0.46%). This small difference gives little evidence of a speedup.

**Cancellation latency needs follow-up.** The median of the four process
p95 maximum intervals between polls rose from 240.95 to 329.70 µs on
the zero-divisor mutation and from 240.35 to 301.65 µs on the truncated
count. The corresponding p95 batch times per call rose from 313.22 to
352.80 µs and from 489.66 to 523.94 µs. Individual process measurements
varied. Recheck these tails under the intended load before tightening
cancellation deadlines. The probe includes teardown and cannot identify
which part of a backend call caused a delay.

## Historical direct vs shared comparison

Measured on 2026-12-12 with Bitwright 0.32.50, Rust 1.100.1, release profile, x86-64 Windows
MSVC, Intel Core i5-9600KF, one calling thread. [Raw results](results.csv)
include every sample summary, decision, input witness and counter.
The [driver](measure.py) ran the two builds in the order ABBA BAAB, where A
is direct and B uses the helper. Each process warmed each case and timed
21 batches of 100 complete comparisons including context creation and
teardown. Each timing below is the median across four processes of that
process's median batch time per comparison, in microseconds. The CSV p95
is also over batch averages. Timing is informational and has no CI threshold.

| Fixture | Direct µs | Shared µs | Change | Allocations | Peak bytes | Expressions | Circuit nodes | Conflicts | Propagations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 26.82 | 27.50 | +2.5% | 183 | 5,047 | 30 | 0 | 0 | 0 |
| Equivalent arithmetic | 1,033.89 | 1,036.70 | +0.3% | 1,228 | 124,042 | 41 | 382 | 291 | 7,112 |
| Wrong zero-divisor result | 323.01 | 326.06 | +0.9% | 1,705 | 267,345 | 39 | 1,117 | 8 | 610 |
| Changed definedness | 49.75 | 50.40 | +1.3% | 402 | 21,663 | 35 | 35 | 0 | 12 |
| Truncated count | 503.59 | 516.39 | +2.5% | 1,747 | 266,882 | 37 | 1,102 | 44 | 2,627 |
| Reversed aliasing stores | 230.95 | 236.88 | +2.6% | 933 | 98,796 | 38 | 264 | 29 | 1,630 |
| Open cut | 26.70 | 26.66 | −0.2% | 183 | 5,047 | 29 | 0 | 0 | 0 |
| Unsupported call | 17.83 | 17.48 | −2.0% | 123 | 4,467 | 28 | 0 | 0 | 0 |
| Cancel after step four | 1.67 | 1.66 | −1.0% | 16 | 1,977 | 13 | 0 | 0 | 0 |
| Cancel after a solver slice | 371.69 | 377.14 | +1.5% | 1,084 | 124,042 | 41 | 382 | 97 | 2,049 |

The arithmetic comparison checks addition against XOR plus twice the common
set bits. It required four solver slices. The shift witness used a count of
256, precisely where narrowing the count to a byte would incorrectly turn
the shift into a no-op. Both implementations detected a changed domain
with `x = 0, d = 0`, even though the totalized result bits match.

[Allocation instrumentation](src/meter/mod.rs) wraps the system allocator in
the measurement binary only. A separate warm call measures successful
allocations and peak live requested bytes on the calling thread, including
temporary storage during resizing. It asserts zero retained bytes at
return. Stack, allocator overhead and resident process size are outside
this measurement. The timing runs have accounting switched off.

## Resource contract

The host sets limits of 64 steps, 256 visits, 512 memory operations,
1,024 context expressions, 8,192 circuit nodes and 64 resumable solver
slices. Count each diamond region and known successor as a visit.
The comparison charges two initial stores and five operations per side
(two stores, a merge and two loads). Concrete replay charges each visited
region, a step per side and the stores on the path actually taken. A slice requests at most
128 conflicts and 2,048 propagations. Use the actual counters, which can
include setup work. The observed first slice reported 2,049 cumulative
propagations. The probe checks the cancellation callback between lowering
steps, before solving and after every slice, including completed proofs.
It creates no worker pool. The host can reduce work limits or discard a
context at a request boundary.

The historical 0.32.50 run included a separate 100-run probe per process
that recorded the largest interval between polls in each comparison,
including initialization and teardown. In the
shared arithmetic case the median of the four p95 intervals was 388 µs.
Cancellation after the first slice took 377 µs from the start of the
comparison, including the work done before cancellation. These times are
observations on this fixture. Circuit construction and each individual
backend call cannot be interrupted mid-call. Node budgets do not enforce a
process memory quota. A multi-tenant deployment still needs host memory
limits, scheduling and service-level measurements.

For adoption criteria see the [responsibility audit](../../docs/symbolic-responsibilities.md).
