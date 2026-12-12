# Scaling the live LLVM 21 visitor

**Keep the visitor experimental.** Even on a pure scalar routine, the cost
of carrying every path to the return can dominate the cost of reading LLVM.
The next experiment should join compatible incoming states at native LLVM
blocks. Keep PHI binding, poison, immediate UB and freeze identity in that
frontend. A shared path scheduler alone cannot decide which merges are sound.

## Workload

[The example](examples/scale_llvm.rs) uses LLVM's C builder to construct
immutable functions over 2, 4, 6 or 8 independent signed sensor samples and
an unsigned output shift. All parameters are `i16 noundef`. It biases each
sample, retains its ten high bits, rounds a three-quarter gain and clips at
a channel-specific ceiling. The low twelve output bits contain the shifted
sum. The high four contain the clipping count.

The branching layout has a diamond per channel with two PHIs in opposite
predecessor order. The straight-line layout uses selects for the same
updates. Both compute all channels. Each channel can independently clip or
stay below its ceiling, so all 256 paths are feasible in the largest
branching function. This is a synthetic workload without guest state,
memory, floating point or loops.

Each size has seven checks.

- `mask` replaces shift poison at counts of 16 or more with a zero
  contribution to the sum. This is a valid directional refinement.
  `reverse` should fail with target poison.
- `mutant` raises the result on the final clipped arm by one while leaving
  the comparison unchanged. A concrete output difference must exist.
- `linear_mask`, `linear_reverse` and `linear_mutant` repeat these checks
  using the straight-line layout on both sides.
- `if_convert` checks the masked branching function against the masked
  straight-line function.

The text control separately prints the same live handles, parses them
with Bitwright `transform::pairs` and runs `transform::verify` with
minimization disabled. Every refutation must replay via the live visitor's
concrete interpreter with zero solver slices and agree with independent
Rust arithmetic on the reported inputs. The two validators share Bitwright
and have different proof policies. Neither is an independent proof oracle.

## Results

The live visitor proved 6 of 28 checks, found 6 target-poison and 6
changed-value witnesses, and exhausted its search budget 10 times. There
were no unsupported cases or disagreements on the 18 decided checks.
All 12 straight-line checks completed. The text control proved 12 and
refuted 16, including four differences missed under the live search limit.

The forward mask check shows how the cost grows. Times are medians in
microseconds across seven warmed runs. The proof column includes SAT
question construction and any unsuccessful search.

| Channels | Layout | Block visits | LLVM calls | AIG nodes | Lowering µs | Proof µs | Live outcome |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | PHIs | 26 | 1,936 | 1,249 | 30 | 584 | Proved |
| 2 | Selects | 2 | 835 | 680 | 15 | 200 | Proved |
| 4 | PHIs | 122 | 9,124 | 6,031 | 117 | 6,966 | Inconclusive |
| 4 | Selects | 2 | 1,543 | 1,290 | 25 | 328 | Proved |
| 6 | PHIs | 506 | 37,876 | 27,510 | 458 | 9,209 | Inconclusive |
| 6 | Selects | 2 | 2,251 | 1,898 | 34 | 361 | Proved |
| 8 | PHIs | 2,042 | 152,884 | 113,428 | 1,688 | 21,761 | Inconclusive |
| 8 | Selects | 2 | 2,959 | 2,518 | 44 | 456 | Proved |

At eight channels, the branching pair had just 115 and 117 static
instructions. It peaked at 33,221,089 requested Rust bytes and consumed all
64 solver slices. The select pair peaked at 795,315 bytes and proved in
two slices. Printing and parsing the branching pair cost 330 µs, with
565 µs for the text validator. Removing conversion alone cannot address
the 2,042 block visits. The select layout illustrates a more compact
encoding. Automatically converting arbitrary branches could speculate
effects or immediate UB and needs separate validation.

## Reproduce

The recorded timings use Bitwright 0.32.50. See the [version comparison](scaling.md#bitwright-034-recheck)
for the corresponding revision and the 0.34.0 checks.

From `experiments/foreign-ir` with Rust 1.100.0 and LLVM 21 development files
installed, set `LLVM_SYS_211_PREFIX` to the LLVM installation prefix if needed.

```sh
cargo +1.100.0 test --locked --features live-llvm --test live_llvm
cargo +1.100.0 run --release --locked --features live-llvm --example scale_llvm > scale-llvm.csv
```

[Raw results](scale-llvm.csv) were collected on Linux with LLVM 21.1.8 on
an AMD Ryzen 9 7950X3D, with the example pinned to one logical CPU. Each
row records one comparison. Live jobs allow 100,000 steps, 10,000 visits,
100,000 expressions, 200,000 circuit nodes and 64 solver slices. `Search`
is inconclusive. The last number in `live_inputs` is the output shift.
Inputs are unsigned decimal bit patterns in argument order.

Fixture construction and LLVM verification occur before timing.
`live_ns` includes the caller context, driver, solver and internal replay.
The extra witness checks run outside those timings. The FFI probe repeats
each comparison, bracketing each C call with clock reads. Its duration
includes clock overhead and can exceed ordinary lowering time. A separate
warmed run counts Rust allocations and peak requested live bytes on the
calling thread, excluding LLVM's heap. The example checks identical
charges and evidence across repeated live runs. Timing has no CI threshold.
