# Scaling direct symbolic instruction emission

**Keep the emitter experimental and investigate byte-memory lookup first.**
On a scan of 256 words, the checked x86-64 path took 355 ms in place.
A handwritten loop using the same Bitwright memory took 352 ms. Giving each
load the previous iteration's store as its source reduced both times by
orders of magnitude. That layout changes the computation, so it only serves
as a diagnostic.

## Workload and checks

[The example](examples/scale_machine.rs) builds a synthetic unrolled prefix
sum. For word `i` it decodes these three instructions at consecutive addresses.

```asm
mov rax, [rsi + 8*i]
lea rcx, [rcx + rax]
mov [rdi + 8*i], rcx
```

The initial accumulator and each input word are independent symbolic
64-bit values. Addition wraps and LEA leaves flags unchanged. RSI points
at a little-endian array. RDI points to the same array (`in_place`), one
word ahead (`overlap`) or the first word after it (`separate`). Addresses
are fixed. The host supplies flat, ordinary, non-faulting RAM.

The machine job calls `x86::lift_checked` for each decoded instruction with
a fresh [direct emitter](src/emitter/mod.rs). It carries the parent register
map and memory version forward in one context. Each instruction must
fall through unconditionally and preserve its decode context. The RAM
control performs the scan with explicit Bitwright loads, addition and
stores. Both collect the same ordered observations.

An independent word-array specification checks both jobs for all input
values. It compares each load and store address and payload, both register
updates per word, the final four registers and the entire source and
destination arrays. Earlier writes feed later reads when buffers overlap.
For each configuration the mismatch reduced to false with no circuit nodes
or SAT conflicts. These checks exercise expression construction and memory
semantics. They say little about solver scaling.

Four concrete assignments per configuration replay the same instructions
through Architectura's `ReferenceEmitter` and compare every observation.
In the overlapping case every assignment distinguishes the second load
from a stale read of the original input array. All 24 configurations passed,
with 96 successful replays and zero unsupported or inconclusive results.
The concrete path shares the checked lifter. The word-array specification
shares Bitwright arithmetic. This experiment covers a straight-line block
without symbolic addresses, branches or injected faults.

## Results

Median latency in milliseconds across eleven warmed trials. Each paired
column gives the checked machine job followed by the RAM control.

| Words | Instructions | In place | Overlap | Separate |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 12 | 0.124 / 0.092 | 0.076 / 0.043 | 0.125 / 0.093 |
| 16 | 48 | 1.54 / 1.40 | 0.315 / 0.184 | 1.54 / 1.41 |
| 64 | 192 | 23.42 / 23.00 | 1.33 / 0.795 | 23.48 / 22.99 |
| 256 | 768 | 354.77 / 351.88 | 5.12 / 3.00 | 354.56 / 352.36 |

At 256 words all three machine jobs took 4,348 callback and edge steps
and 512 memory accesses. In-place and overlapping jobs both made 36,686
allocations and peaked at 988,472 live requested bytes. They added 2,561
and 2,570 expression nodes respectively. Similar counters can hide very
different work inside a single access.

Bitwright 0.32.50 eager `Memory::cell_at` checks stores newest first on a
cache miss. A word store appends eight byte versions. Each in-place load
passes the earlier outputs and the still unread higher input words before
reaching its initializer. The distance stays roughly proportional to the
array length. In the overlapping case only the first load goes that far.
Subsequent loads find their bytes in the last eight stores. This explains
why quadrupling the length from 64 to 256 increased in-place latency about
15 times. Test a version-aware index for concrete addresses in Bitwright,
retaining ordered alias checks for intervening symbolic stores. Track
history searches and maximum polling gaps alongside access counts.

## Reproduce

The recorded timings use Bitwright 0.32.50. See the [version comparison](scaling.md#bitwright-034-recheck)
for the corresponding revision and the 0.34.0 checks.

From `experiments/foreign-ir` with Rust 1.100.0 on Linux, select an available
logical CPU for the release run. The [raw CSV](scale-machine.csv) used CPU 2
on an AMD Ryzen 9 7950X3D.

```sh
cargo +1.100.0 test --locked --release --features emitter --test emitter --example scale_machine
cargo +1.100.0 build --locked --release --features emitter --example scale_machine
taskset --cpu-list 2 "${CARGO_TARGET_DIR:-target}/release/examples/scale_machine" > scale-machine.csv
```

Trials rotate layouts and alternate route order. Latency includes input
setup, execution and trace collection. Decoding, verification, replay and
destruction of the returned job lie outside the timer. A separate warmed
job measures allocation calls and peak live requested bytes on the calling
thread. Counters from that job and the verification pass repeat on each
timing row. The instruction count describes the decoded kernel. Machine
visits count checked lifts. The RAM control charges one step per word and
zero instruction visits. Both charge an access per load or store. The CSV
separates setup and execution nodes. Limits are 1,024 visits, 1,024 accesses,
100,000 steps, 100,000 expressions, 500,000 circuit nodes and 64 solver
slices. A failed check stops the experiment. No timing threshold applies.
