# Scaling symbolic execution on borrowed IR

**Keep the executor and direct symbolic emitter experimental.** The shared
driver works across byte SSA, live LLVM and typed P-Code. Its useful common
contract is small. A frontend owns the cursor, state, edge semantics and
exits. The host can run or suspend a bounded span and account for work.
Leave these pieces in this unpublished workspace until a second host
demonstrates that adopting them removes code while preserving replay and
meeting its resource limits. Keep the existing native verification APIs.

The following independent synthetic workloads extend the [small traversal
comparison](traversal.md). They model particular access patterns. They
cannot establish an application-wide speedup.

| Question | Evidence | Decision |
| --- | --- | --- |
| Should SSA consumers use lazy evaluation everywhere? | On a 4,096-sample stream it saved about a third of execution time when the diagnostic output was dead. With that output live, the handwritten control was slightly faster. | Make demand-driven evaluation a frontend choice. Keep ordered effects eager. |
| Should we promote the [direct emitter](scale-machine.md)? | The 768-instruction in-place scan took 355 ms. The same operations using byte memory directly took 352 ms. All 24 configurations passed symbolic checks and concrete replay. | Keep direct lifts for bounded jobs. Measure memory history before expanding the API. |
| Can the [live LLVM visitor](scale-llvm.md) replace the existing validator? | It settled 18 of 28 checks, agreeing on all 18. Ten exhausted the solver budget. All 12 straight-line checks completed. | Prototype LLVM-specific joins and keep the independent text comparison. |
| Should we expand the [raw P-Code bridge](scale-memory.md)? | The reader distinguished reordered effects even when disjoint stores left identical bytes. Growing a record buffer from 1 to 4 KiB cost about 15 times as much. | Keep the bridge optional and separate from direct emission. A broader profile needs a consumer and separate fault and ordering contracts. |

## Bitwright 0.34 recheck

The traversal, scaling and adapter tables use Bitwright 0.32.50.
Revision [`c6b1b0b2`](https://github.com/valeria-org/architectura/tree/c6b1b0b2e0d3e1df56327686b2ac09ead6f7ebbb/experiments/foreign-ir)
contains those drivers and their lockfile. The packet comparison also uses
the earlier revision listed below.

After integrating Bitwright 0.34.0, we reran the release drivers on Linux
x86-64 with Rust 1.100.0 and LLVM 21.1.8. All 1,068 rows matched the
recorded decisions, witnesses and work counters where present. Allocation
counts changed on some rows, as did some emitter peak byte counts.
The live LLVM visitor again left ten of 28 checks inconclusive.
These checks cover the integrated change, including the stricter witness
validation. They do not measure a speedup from upgrading the dependency.

To repeat this check, run the two SSA drivers with the default features.
Build the other five drivers together with
`cargo build --release --locked --all-features --bins --examples`. Run
`measure-llvm`, `measure-emitter` and the three adapter examples from the
release directory. Compare each CSV to the corresponding table's raw data
in row order, excluding times, throughput, allocations and peak bytes.
The [original scalar comparison](README.md#bitwright-0340-migration)
has its own migration measurements.

## What to investigate next

1. Measure the number of byte versions inspected per load and maximum polling
   gaps. Test a version-aware index for concrete addresses or a common base
   with known offsets. A candidate must preserve snapshots and check every
   intervening store that might alias. Compare against both byte and word
   models, including reversed writes. Do this at the memory primitive so
   the machine and typed readers can benefit together.
2. In the live LLVM pilot, join compatible acyclic states with disjoint
   predecessor guards. Read incoming PHIs simultaneously and preserve
   conditional assumptions, freeze correlation, poison and immediate UB.
   Recheck both refinement directions, replay the mutants and report
   inconclusive counts at the same limits. The straight-line variant is a
   control. Speculating effects would require separate justification.
3. Revisit extraction after these experiments. Compare complete jobs under
   matched proof policies. Neither small callback overhead nor removing
   serialization establishes semantic or performance parity.

## Borrowed SSA workloads

The [release example](examples/scale_ssa.rs) borrows two graphs that differ
in the order of commutative operands. The same pair is used for all three
visitors. Each pair is also checked with the Rust interpreter at four input
assignments. Regression tests flip a result bit, require replayed differences
and exhaust a small step budget. The immutable input graphs are built
outside the timer.

- **Stream.** Each 16-sample block updates two rolling byte accumulators and
  an optional checksum. The payload query discards the checksum at every
  block boundary. The diagnostic query carries it through to the return.
  Both graphs contain the same arithmetic. Reordering commutative operands
  lets canonicalization settle these cases with no circuit nodes, so this
  mostly measures traversal, lookup and expression construction.
- **Packets.** Each round consumes 32 fresh symbolic bytes at the same
  choice site, then swaps the accumulator roles on the back edge. The loop
  count is fixed. A per-site counter replaces repeated scans of choice
  history. A constant predicate now transfers directly without putting an
  infeasible copy of all earlier choices on the pending stack.
- **Routing.** A fresh independent choice controls a swap or a pass-through
  before a join on each iteration. Eight iterations yield 256 feasible
  paths per graph. The comparator tests coverage and compares potentially
  overlapping exit pairs. Even with a small graph this can dominate the job.

Median milliseconds per comparison on the current implementation follow.
The last row measures time to an inconclusive stop. All other rows proved
equality in all three modes.

| Query | Size | Handwritten | Eager | Lazy |
| --- | ---: | ---: | ---: | ---: |
| Payload | 64 | 0.129 | 0.136 | 0.098 |
| Payload | 512 | 1.027 | 1.082 | 0.736 |
| Payload | 4,096 | 8.374 | 8.750 | 5.612 |
| Diagnostic | 4,096 | 8.381 | 8.747 | 8.553 |
| Packets | 128 | 3.639 | 3.771 | 3.710 |
| Routing | 2 | 0.146 | 0.148 | 0.147 |
| Routing | 4 | 1.205 | 1.214 | 1.205 |
| Routing | 6 | 14.499 | 14.639 | 14.509 |
| Routing | 8 | 95.233 | 98.038 | 93.850 |

For the large payload query, eager evaluation lowered 49,152 definitions
across the pair and peaked at 2,265,417 requested bytes. Lazy evaluation
lowered 32,768 and peaked at 1,134,921 bytes. With diagnostics enabled all
three lowered 49,152. On 128 packets the two loop changes reduced eager
latency from 8.655 to 3.771 ms and peak live bytes from 12,752,477 to
3,339,205. This comparison measures both changes together.

Routing still exhausted 128 solver slices at eight rounds. The run visited
3,062 blocks across the pair, built 66,983 circuit nodes, and peaked at
about 28.7 MB. Avoiding constant forks helps the fixed latch. All independent
symbolic arms still need coverage.

## Reproduce

From `experiments/foreign-ir` with Rust 1.100.0 run the following. The
other studies above include their own commands and dependencies.

```sh
cargo test --locked --example scale_ssa
cargo run --release --locked --example scale_ssa > shared.csv
cargo run --release --locked --example scale_ssa --no-default-features > direct.csv
```

[Current rows](scale-ssa.csv) and [the baseline](scale-ssa-before.csv)
use the same example on a shared Linux x86-64 host with a Ryzen 9 7950X3D.
The baseline is revision `e91f8b03`, before the loop changes. All 117 rows
matched in outcome, expression count and solver work across revisions.
The current direct and shared builds matched on every non-timing column.

The order of modes rotates over three trials. Each row gives the median of
seven warmed comparisons including context creation and teardown. The table
uses the median of those three medians. A separate run counts Rust allocation
calls and peak live requested bytes on the calling thread. Another brackets
execution and proof work with clocks. The uninstrumented latency also includes
setup, comparing observations and teardown. No CI timing threshold applies.

Each comparison permits 500,000 steps, 10,000 visits, 4,096 memory operations,
250,000 expressions, 250,000 circuit nodes and 128 solver slices. These are
work limits. A host must still enforce its own byte ceiling.
