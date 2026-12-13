# When machine code supplies data

At `0x401000`, the x86-64 instruction `movzx eax, byte ptr [rip+2]` reads
`0x401009`. The next instruction starts at `0x401007` and encodes
`mov ecx, 0x11223344` as `b9 44 33 22 11`. Its third byte, `33`, determines
EAX. A following `xor ecx, ecx` kills the first write to ECX. Changing that
byte to `55` still changes EAX, even if the register optimizer has eliminated
the original ECX write.

Try **Code as data** in the [playground](../playground/README.md#try-the-byte-inspector).
The Bytes tab relates a concrete memory event to the original input. The
Forward and DCE stages show which loads the static passes actually replaced.
A dynamic source only describes the selected execution.

## Native contracts

All of these operations use the existing `ir` feature. The default pipeline
makes no additional assumptions about memory.

- Call `Function::specialize_image_loads` on a complete function at a fixed
  layout. Supply an `ImageReader` whose successful reads guarantee stable,
  ordinary, non-faulting, unobservable data, including any address-dependent
  volatility. Make holes, manual overrides, device memory and mutable bytes
  unreadable through this reader. The pass accepts unconditional, byte-addressed
  constant loads of 1–8 bytes with known endianness and no address wrap.
  A possibly aliasing write anywhere in the function prevents the fold.
  Unknown writes, calls and unsupported control can prevent all image folds.
- Keep the returned `ImageLoadReport` with the specialized function. Each
  `ImageLoad` records the original `EventSite`, address, exact bytes in address
  order and decoded value. Use `matches_image` to recheck those bytes. It
  checks only that data dependency. Revalidate the layout, code, permissions
  and memory policy separately. A dead register write gives no permission
  to erase, move or patch its encoding.
- Call `Function::private_stack_byte_origins` before rewriting to query
  possible stores for each load byte, in increasing address order. An entry
  byte can reach the load when `may_be_entry` is set. The query follows merges
  and loop backedges without solving path predicates. Stores can have unknown
  values. Different stores can also supply the same constant.
- `Function::forward_private_stack_loads` assumes a stable stack pointer and
  private, non-faulting ordinary RAM. It accepts address-dependent volatility
  only for manifest-resolved Data accesses. It returns the original load sites,
  offsets and reconstructed constants in `StackMemoryStats::forwarded_loads`
  and keeps stores. Only overlapping slots need separate SSA versions for
  their bytes. The exact-slot `StackMemorySsa::build` API still rejects overlap.
- `optimize_stack_memory` with `StackMemoryConfig::analysis()` can also handle
  overlap for ordinary nonvolatile accesses. Every reaching path must define
  every read byte with the same value. Uncovered bytes, conflicting values
  and unknown producers keep a load dynamic. Incompatible contracts, unstable
  SP, unsupported aliases, atomic accesses and opaque memory can reject the
  transaction. Use strict mode to keep all accesses.
- Removing private stack stores requires separate permission and an assumption
  that the private bytes are unobserved on return. A store survives intact if
  any successor reads any of its bytes before another write. The optimizer
  also retains unknown producers and refuses removal across observable traps
  or suspension. The playground never enables store elimination.

For example, after a 32-bit store of `0x11223344` and an 8-bit store of
`0xaa` one byte later, the original store supplies offsets 0, 2 and 3.
A little-endian reload yields `0x1122aa44`. A big-endian reload of the same
two store values yields `0x11aa3344`. Both require the original store.

## Reproducing the measurements

Build from the repository root with Rust 1.100.0. The optional comparison
argument is a release Wasm file or gzip archive built at `ff2258d1` with the
same toolchain. Omit the argument to measure only the current implementation.
The benchmark uses Node 22 and standard modules.

```sh
cargo test --locked --release -p architectura --no-default-features --features ir,x86 \
  --lib memory_native_benchmark -- --ignored --nocapture --test-threads=1
cargo build --locked --manifest-path playground/Cargo.toml --target wasm32-unknown-unknown --release
SWEEP=1 ROUNDS=31 node playground/bench.mjs "$BASELINE_WASM" > target/bytes.csv
```

With a baseline, the harness compares all original scenarios' stage graphs,
execution outcomes, next PCs, registers, flags and memory values. The nine
paired fixtures check identical raw executions with static forwarding on and
off. The optional sweep checks all four immediate offsets, all 256 byte
values and both live and dead ECX writes, including the source instruction,
offset, architectural result and final optimized constant. It also checks
400 pairs of write and read windows within two adjacent stack words against
an independent byte buffer, including the writer and offset of every byte.

The optional browser check uses a local Playwright installation. It serves
the current release module in memory, blocks external requests and needs no
change to the shipped web assets.

```sh
npm install --prefix target/inspector --no-save playwright@1.64.1
target/inspector/node_modules/.bin/playwright install chromium
NODE_PATH="$PWD/target/inspector/node_modules" node playground/inspect.cjs > target/inspector.csv
```

## Measurements

One Linux x86-64 run on a Ryzen 9 7950X3D, Rust 1.100.0, Node 22.22.1 and
headless Chromium 153.0.8010.12. Other jobs shared the host. Treat small
timing changes as noise. Timings are descriptive and have no CI thresholds.

### Native IR

Each cell gives median milliseconds for a single call in a release build.
The harness alternates the order, warms each variant once and measures 11
iterations. Fixture construction, outer cloning and result assertions are
outside the timer. Transactional cloning and validation inside the passes
are included.

| Operation | Fixture | 16 loads | 128 loads | 512 loads |
| --- | --- | ---: | ---: | ---: |
| Image specialization | Unmapped | 0.018 | 0.082 | 0.323 |
| Image specialization | All readable | 0.052 | 0.246 | 1.033 |
| Stack origins | Exact | 0.062 | 0.598 | 2.571 |
| Stack origins | Overlap | 0.078 | 0.797 | 3.413 |
| Stack forwarding | Exact | 0.326 | 2.689 | 12.837 |
| Stack forwarding | Overlap | 0.359 | 3.082 | 14.758 |
| Dead-store removal | Exact | 0.209 | 1.646 | 7.732 |
| Dead-store removal | Overlap | 0.236 | 1.862 | 8.655 |

Each stack slot has two writes and one 32-bit read. The second write is
either the full final word or a single byte at offset 1. Both yield
`0x1122aa44`. At 512 slots the overlap case cost about 15% more for forwarding.
The independent removal pass eliminated all 512 superseded stores in the
exact case and correctly retained every partially live store. Image tests
read consecutive 32-bit words. These straight-line fixtures do not measure
branch-heavy CFGs.

### Playground

The Wasm timer covers `playground_analyze`, including lifting, all static
stages, raw execution, tracing and JSON serialization. It excludes module
startup, JS decoding and rendering. After three warmup rounds, 31 measured
rounds alternated the baseline and current version for each original scenario.

| Original 49 scenarios | Baseline | With provenance |
| --- | ---: | ---: |
| Median sum per round | 328.71 ms | 328.31 ms |
| Per-call median | 5.97 ms | 5.92 ms |
| Per-call p95 | 13.42 ms | 13.50 ms |
| Total response bytes per round | 7,642,284 | 7,951,917 |
| Wasm bundle, gzip -9 | 6,031,470 B | 6,075,732 B |

All 49 comparisons agreed. The trace added information for 1,902 bytes of
accesses per round. Total JSON grew by 4.1%, mostly in the EVM examples.
The timings do not establish a speedup.

The following pairs use the current build in both columns with identical
sandbox inputs. Both record byte origins. Only static load forwarding changes.

| Fixture | Off, median ms | On, median ms | Forwarded value |
| --- | ---: | ---: | --- |
| Image, register write live | 1.715 | 1.687 | `0x33` |
| Image, register write dead | 3.648 | 3.619 | `0x33` |
| Manual override | 1.670 | 1.677 | Dynamic |
| Exact stack reload | 1.699 | 1.691 | `0x11223344` |
| Narrow reload | 1.923 | 1.835 | `0x2233` |
| Byte patch | 2.446 | 2.489 | `0x1122aa44` |
| Repeated patch | 3.145 | 3.229 | `0x1122bb44` |
| Adjacent store | 2.468 | 2.485 | `0x11223344` |
| Missing initial store | 1.836 | 1.893 | Dynamic |

In Chromium, selecting the patched byte took **0.2 ms** at the median,
following the link to its writer took **1.4 ms**, and returning to the
reader took **1.5 ms**. The corresponding p95s were 0.3, 1.7 and 1.8 ms.
These 50 trials after five warmups time the click handler and synchronous
layout at 1440 × 920, excluding paint. They reuse the existing report.
