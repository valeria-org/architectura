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
scalar value with one context and no second lift. On these fixtures the
shared implementation produced identical verdicts, witnesses, allocations,
peak live heap, expression counts and solver work to direct Bitwright.
The median latency differences ranged from −2.0% to +2.6%. There is no
demonstrated speedup. Keep the helper experimental and keep the native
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
Both resolve the same Bitwright 0.32.50 with `prove`, `mba` and `eqsat`.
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

For every mismatching model, an independent Rust interpreter must reproduce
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
A serial and a three-worker run compare the complete reports including work
counts. The [LLVM tests](tests/llvm.rs) separately exercise directional
refinement on four LLVM functions. See the [LLVM review](../../docs/llvm-symbolic-integration.md)
for why an equality test alone is insufficient.

## Measurements

These historical results predate the additional memory, visit and replay
charges below. Use the same revision for both builds in a new comparison.

Measured on 2026-12-12 with Rust 1.100.1, release profile, x86-64 Windows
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

A separate 100-run probe per process recorded the largest interval between
polls in each comparison, including initialization and teardown. In the
shared arithmetic case the median of the four p95 intervals was 388 µs.
Cancellation after the first slice took 377 µs from the start of the
comparison, including the work done before cancellation. These times are
observations on this fixture. Circuit construction and each individual
backend call cannot be interrupted mid-call. Node budgets do not enforce a
process memory quota. A multi-tenant deployment still needs host memory
limits, scheduling and service-level measurements.

For adoption criteria see the [responsibility audit](../../docs/symbolic-responsibilities.md).
