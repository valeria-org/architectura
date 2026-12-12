# Borrowing a live LLVM 21 function

The [visitor](src/live_llvm/symbolic.rs) shares the experiment's bounded driver,
Bitwright context and resumable prover. It follows LLVM instruction and
successor handles, uses the predecessor to choose PHI inputs and keeps separate
binding maps per path. It visits both arms, including arms with constant-false
guards, and combines disjoint, exhaustive returns with selects. A span yields
after 16 instructions. There is no serialized function or second graph in this
path.

## Host contract

1. Finish building two LLVM 21 functions. Call
   [`unsafe Function::borrow(&owner, handle)`](src/live_llvm/native.rs) for
   each. The owner must keep the module and context live, immutable and free
   of concurrent access throughout both borrows. Borrowing verifies each
   function and checks its signature.
2. Call [`refine(source, target, cx, budget, profile)`](src/live_llvm/mod.rs).
   Use a caller-owned Bitwright context per job. Set its node cap and supply a
   host memory ceiling. Inputs are fresh, shared by parameter position.
   Equal widths and matching argument counts are mandatory.
3. Accept `Ok(None)` for that direction only. `Ok(Some(witness))` includes
   concrete inputs, target choices in order of first symbolic encounter, and
   the first mismatch after replay against every source choice. Use
   `Witness::replay` on the same pair to check stored evidence without SAT.
   Every `Err(Stop)` is inconclusive.

The signature is a non-variadic C function returning an integer, with
`noundef` integer parameters, widths 1 through 64, and no other attributes.
Supported instructions are unflagged `add`, `xor`, `icmp`, `select`, shifts,
`udiv`, `sdiv`, `freeze`, PHIs, branches and returns. Integer literals and
poison are supported. Only `freeze` accepts `undef`. The visitor rejects
cycles, instruction metadata, unsupported flags, calls, memory, other effects
and missing bindings. It checks all structurally reachable instructions.
[Tests](tests/live_llvm.rs) build live functions in an emitter's module and
verify rejection of the emitter's guest `void` ABI. Frozen imports, register
slots, external state, guest memory and exit conventions require a dedicated
model before validating that ABI.

## Refinement and replay

For every input and target choice, **some** source choice must allow the
target behavior. Source immediate UB permits any behavior. Otherwise the
target must avoid UB, and a concrete source return requires an equal concrete
target return. Source poison can refine to a concrete value. This follows
Bitwright's [directional check](https://github.com/valeria-org/bitwright/blob/d32b89676e8a44ebe1e75ac033a7e7b728170d27/bitwright/src/transform/verify.rs).

- An out-of-range shift produces poison. An unchosen select arm can mask
  poison. Branching on poison or dividing by zero or poison causes immediate
  UB, even if the arithmetic result is discarded. See the [LLVM 21 language
  reference](https://releases.llvm.org/21.1.0/docs/LangRef.html#poison-values).
- Signed minimum divided by minus one causes UB. For a poison dividend and
  minus one the pilot follows the possible-overflow rule in
  [Bitwright 0.34.0](https://github.com/valeria-org/bitwright/blob/d32b89676e8a44ebe1e75ac033a7e7b728170d27/bitwright/src/transform/encode.rs).
- Repeated uses of one [freeze](https://llvm.org/docs/UndefinedBehavior.html#the-freeze-instruction)
  share a choice. Separate instructions have independent choices. The pilot
  enumerates all finite source assignments in the mismatch formula. At 64 or
  more total source choice bits the count cannot fit and returns `Stop::Search`.
  Even much smaller cases can exhaust the step or expression budget.
- Every refutation runs through a [concrete integer interpreter](src/live_llvm/replay.rs)
  with its own arithmetic and path selection. Replay uses the same checked
  LLVM readers. A bad witness cannot become a verdict. The differential tests
  also replay all five counterexamples returned by `transform::validate`.

Host polling covers instructions, PHI scans, source assignments, solver slices,
replay and completion. LLVM verification, a C API call, cloning a path, one
substitution and constructing the SAT question are non-preemptible units.
Consider the cost of path multiplication and source choice expansion before
using this experiment on a larger function.

## Reproduce

The recorded timings use Bitwright 0.32.50. See the [version comparison](scaling.md#bitwright-034-recheck)
for the corresponding revision and the 0.34.0 checks.

From `experiments/foreign-ir`, with LLVM 21 development files and its shared
library installed, run the following. Set `LLVM_SYS_211_PREFIX` to the
installation prefix if discovery needs it.

```sh
cargo +1.100.0 test --locked --features live-llvm --test live_llvm
cargo +1.100.0 run --release --locked --features live-llvm --bin measure-llvm > llvm-results.csv
```

[Six synthetic pairs](src/live_llvm/fixtures.rs) agreed in both directions
with Bitwright's text validator. Seven checks proved refinement, five found
counterexamples, and none of these twelve were unsupported or inconclusive.
Tests for unsupported inputs and exhausted budgets run separately.

[Raw batches](llvm-results.csv) use Rust 1.100.0, LLVM 21.1.8 and an AMD
Ryzen 9 7950X3D. Each entry below is the median of 11 batch means of 25
comparisons, in nanoseconds per forward comparison.

| Pair | Verify and borrow both | Live total after borrow | Live lowering | Live proof | FFI calls | Text print | Text parse | Text total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shift | 1111 | 22003 | 1794 | 20055 | 81 | 2755 | 8110 | 44296 |
| Guarded division | 1409 | 5394 | 2534 | 2701 | 158 | 4446 | 11141 | 28133 |
| Diamond | 1439 | 2947 | 2692 | 117 | 180 | 4698 | 12892 | 33204 |
| Poison branch | 1036 | 1642 | 1391 | 115 | 55 | 2605 | 6427 | 12433 |
| Signed division | 970 | 4803 | 1582 | 3068 | 59 | 2119 | 5961 | 18695 |
| Separate freezes | 974 | 2497 | 2242 | 111 | 64 | 2212 | 6632 | 15606 |

Both routes start with live LLVM modules. Fixture creation is excluded.
`live_ns` includes context creation, lowering, solving, any replay and
teardown. `text_ns` includes LLVM printing, Bitwright `transform::pairs`
and `transform::verify` with its default solver and witness minimization.
Those proof policies differ, so the total difference cannot isolate traversal
cost. The live path avoided printing and parsing on all pairs. Proof dominated
the shift comparison. Retain the text route for differential testing.

The [benchmark](src/bin/measure-llvm.rs) counts visitor and replay C calls
separately from initial verification. The independent `instrumented_ffi_ns`
pass brackets every call with a clock read and can exceed ordinary traversal
time. Allocation calls and peak live requested bytes cover the current Rust
thread only, excluding LLVM's C++ heap. Work counters refer to the live route.
The data support continued experimentation on integer functions. Broader
adoption needs larger graphs and a way to reuse Bitwright's private scalar
encoding without duplicating more LLVM rules.
