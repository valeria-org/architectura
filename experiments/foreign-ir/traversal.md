# Borrowing native IR for bounded symbolic execution

**Keep the executor experimental.** The [same driver](src/driver.rs) can
schedule byte SSA, [live LLVM](live-llvm.md) and [raw P-Code](src/typed_pcode.rs)
without a second instruction lift, a common instruction enum, text conversion
or a duplicate control-flow graph. The three frontends still need different
policies for state, invalidity, memory, choices and validation. The first
measured benefit of demand-driven evaluation was on a sparse SSA query.
The [larger workloads](scaling.md) examine when that benefit persists.

## What to reuse

| Starting point | Entry point | What the host must supply |
| --- | --- | --- |
| Native SSA with def-use links | [Byte SSA pilot](src/borrowed/execute.rs) | Native cursor, binding epoch, edge transfers and observation relation |
| A checked machine instruction | [Direct symbolic emitter](emitter.md) | Parent registers, choices, access classification and observable exits |
| A verified LLVM 21 function | [Integer refinement pilot](live-llvm.md) | Live immutable handles and a supported signature |
| Already available raw operations | [Typed P-Code reader](src/typed_pcode.rs) | Register bytes, RAM version and a compatible language profile |
| A consumer of Ghidra operations | [Optional raw exporter and headless tests](../ghidra/README.md) | One checked lift at a time and the pinned language layout |

Keep the native executor for register SSA, verification artifacts, replay and
existing execution policies. The shared pieces worth testing in a second
host are a statically dispatched span, its worklist and the caller-owned
proof budget. Keep these in this unpublished experiment. The evidence does
not justify a public graph trait, another expression arena or a new crate.
The small existing guarded scalar API remains optional. A consumer should
first demonstrate that migration deletes local code, preserves independent
replay and meets that consumer's latency and memory limits.

## Execution contract

A frontend owns its cursor, state and exit types. It advances a bounded
span in place. A fork leaves one successor in place and queues the other
one. More arms or exceptions can be produced over successive spans.
`Search::span` lets the host suspend between spans. `drive` is the
deterministic depth-first convenience loop. A frontend can prune only on
proof of contradiction. The host can inspect each unresolved cursor and
state separately from completed exits. Any error permanently stops that
search. Discard its partial results.

[The SSA host](src/borrowed/mod.rs) uses dense byte definitions and three
simultaneously bound arguments per block. Its only external inputs are two
bytes, a 16-bit count and declared choice streams. Matching choice sites in
these synthetic programs explicitly correspond by visit number. A single
job shares those inputs, one Bitwright context and one initial memory
version across both sides. A frame belongs to one dynamic block visit.
Edges evaluate every incoming binding against the old frame before
discarding it. Only immutable handles survive. Each loop visit gets a fresh
cache. Loads, stores and fresh choices bind at their original program
points. Repeated uses of the same choice see one symbol. A per-site counter
tracks visits. Constant branches select one destination without copying the
trace to an infeasible sibling.

The handwritten visitor has its own whole-block loop and worklist. The
generic eager and lazy visitors scan at most eight instruction slots per
span. All three use the same scalar operations, transfers and observations.
Only the lazy visitor follows def-use links on demand, with at most 253
definitions per block. It still scans every effect and validates local
references. Bitwright `Semantics` handles matching pure operations.
`Lowering::get` requires existing bindings. A missing definition stops
the job. Register and memory operations cannot introduce undeclared inputs.

[The comparator](src/borrowed/compare.rs) first checks that each set of
exit guards covers the input domain. On each intersection of guards it
compares destination, fault kind, live arguments, ordered reads and writes
and both final bytes. Addresses wrap modulo two in this host. Initial cells
hold the two byte inputs. An invalid branch is its own exit. Payload bits
only matter where both values are defined. A strict select observes both
inputs, while a lazy join propagates invalidity from its chosen input.
Invalid memory operands outside the supported total subset stop the job.
The count is checked before narrowing, including 256. Unsupported calls
remain explicit. The [concrete Rust interpreter](src/borrowed/concrete.rs)
must reproduce every reported difference.

The pilot keeps paths separate, including after joins. Bitwright
`Assumptions` only removes proved contradictions. An open edge carries
its predecessor, destination, guard, live bindings, choice history, ordered
trace and actual memory version. An open search is always inconclusive. If the
observations differ, `InconclusiveWithOpenEdge` retains the replayed input
so the host can investigate the frontier. For example, an undiscovered
block and a return in its discovered version differ at the cut for
`d = 1`. The two graphs agree once that block becomes available.
Discovery can append one block to the same immutable prefix. It discards
stale cut observations, runs the waiting paths and repeats the comparison.
A changed prefix requires a fresh job. The [tests](src/borrowed/tests.rs) compare
resumed and fresh results and prove agreement with the handwritten visitor
on matched graphs. The fixture set includes a three-visit back-edge swap,
overlapping stores, loads across a write, partial division, changed
destinations, distinct faults and seeded wrong values.

## Typed P-Code

The `typed-pcode` experiment borrows raw `InstructionBatch` operations
directly. The flat AArch64 profile has 64-bit addresses and little-endian,
non-faulting, byte-addressed RAM. Register and unique bytes support
overlapping slices up to eight bytes. Each batch starts with empty unique
storage. Undeclared reads stop the job. A conditional branch splits
symbolically, and signed operation-relative jumps can stay within a batch.
Calls, returns and external branches terminate the batch with an explicit
transfer kind and next PC. The caller handles the callee and chooses the next
batch under the exit guard. Register bytes 0 through 7 reflect the batch
address on entry and the next PC on exit. Explicit writes to these bytes
are unsupported.

[Reader tests](tests/typed_pcode.rs) include guarded memory, a backward
internal branch, overlapping stores followed by a load, a count of 256
and all 256 bytes for the pinned executor's Boolean negation. A symbolic
addition and extension are checked against Bitwright's restricted text
reader. With both adapter features enabled, the [emitter tests](tests/emitter.rs)
also prove agreement on four AArch64 arithmetic instructions. The text
reader's fallthrough assumptions and lack of internal branches make it a
limited oracle. The typed reader and Bitwright could share arithmetic on
already resolved operands. A shared parser or memory model would lose the
distinction between the two contracts.

## Reproduce

The recorded timings use Bitwright 0.32.50. See the [version comparison](scaling.md#bitwright-034-recheck)
for the corresponding revision and the 0.34.0 checks.

From this directory use Rust 1.100.0. Only the last command needs LLVM 21.
The JVM and Ghidra are only needed for the separate interoperability check.

```sh
cargo test --locked
cargo test --locked --no-default-features
cargo test --locked --features emitter,typed-pcode
cargo run --locked --release --bin measure-traversal > comparison.csv
cargo run --locked --release --bin measure-traversal --no-default-features > direct.csv
cargo test --locked --all-features
```

The [release driver](src/bin/measure-traversal.rs) rotates the mode order
over three trials on Linux x86-64, AMD Ryzen 9 7950X3D. The host was shared.
[All 135 rows](traversal.csv) include the decision, witness when present,
work, allocation and timing probes. Each table entry is the median across
trials of the median of 21 batch means of 16 jobs, in µs per comparison.
Timings include context creation and teardown. The direct and shared builds
matched on every non-timing column. No CI timing threshold applies.

| Query | Handwritten | Eager | Lazy | Result |
| --- | ---: | ---: | ---: | --- |
| Diamond | 157.18 | 158.84 | 157.26 | Equal |
| Sparse | 35.11 | 36.12 | 6.45 | Equal |
| Dense | 34.94 | 36.68 | 36.52 | Equal |
| Loop swaps | 11.14 | 11.33 | 11.15 | Equal |
| Discovered successor | 163.23 | 161.80 | 161.93 | Equal |
| Aliasing stores reversed | 162.09 | 162.06 | 163.55 | Different |
| Changed domain | 162.76 | 164.94 | 163.72 | Different |
| Truncated count | 205.36 | 203.99 | 203.37 | Different |
| Both successors open | 157.25 | 156.76 | 156.03 | Unresolved |
| One successor open | 161.70 | 162.25 | 161.16 | Inconclusive with witness |

Each mode had six equal, five replayed differences and four inconclusive
outcomes per trial. The latter were two open graphs, an unsupported call
and a cancelled request. Steps and other semantic counters repeated across
trials and worker counts. Four-worker throughput includes spawning and
joining the host threads. For the eager diamond the median was 6,262 jobs/s
serially and 21,468 jobs/s with four workers. Each worker used a separate
job. No library thread pool or global result cache participates.

The sparse and dense queries differ only in which end of a 97-definition
chain is observed. Across both sides of the sparse comparison lazy evaluation
lowered two definitions instead of 194, built 8 expressions instead of 104
and reduced peak live requested bytes from 14,929 to 4,637. Allocations
fell from 65 to 38. On the dense query all paths lowered 194 definitions.
The generic eager visitor had the same allocation count as the handwritten
control on the diamond, but its peak was 44,497 bytes versus 43,489 bytes.
Zero overhead has not been established.

### Resource accounting

The comparison grants 8,192 steps, 256 visits, 512 memory operations, 8,192
expressions, 32,768 circuit nodes and 64 solver slices. Replay also consumes
the job budget. Each slice requests 128 conflicts and 2,048 propagations.
Counters report actual solver work across questions, including the coverage
check. Explicit pre-solve simplification is disabled. Local Bitwright
canonicalization is included in expression construction. Steps, visits,
memory, expressions, circuit limits, exhausted search, cancellation, missing
coverage, missing definitions and failed replay return distinct stops.

Separate 64-job probes bracket scalar construction, cache lookups, memory,
observation construction, proofs and replay. The remaining traversal time
includes state management, edge predicates, path assumptions, scheduling and
probe overhead. These timings include clock calls and do not add up to the
uninstrumented latency. No FFI is involved in this host. See the [LLVM
measurements](live-llvm.md) for per-call probes. Heap counts use a separate
warm job and cover successful Rust allocations on the calling thread,
including transient reallocations. Stack, allocator overhead and resident
process size are excluded.

The cancellation fixture stops on step 14. Its median total time was
20.93 µs in eager mode. A separate probe includes setup, every poll and
teardown. The largest observed gap across all runs was 264.89 µs. Individual
backend calls, assumption propagation, state clones, circuit construction
and solver slices cannot be interrupted mid-call. These observations imply
no hard deadline. Hosts must impose their own byte ceiling, cancellation
policy and concurrency limits.
