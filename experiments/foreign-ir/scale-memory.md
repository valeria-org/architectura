# Scaling the typed P-Code memory reader

**Four times as many bytes took about 15 times as long** from 1 to 4 KiB
in both layouts. The count of memory operations grew linearly. A limit on
that count alone gives little control over latency.

Run the [example](examples/scale_memory.rs) from this directory with Rust
1.100.0. It uses synthetic raw operations and requires no Ghidra installation.

```sh
cargo run --locked --release --example scale_memory --features typed-pcode > scale-memory.csv
```

The [reader](src/typed_pcode.rs) starts with zeroed, little-endian RAM.
A six-bit symbolic offset slides a window of 16-byte records within a
buffer. Each record gets an eight-byte value derived from a symbolic seed
and its index, then a four-byte tag at offset 2 (overlap) or 10 (disjoint).
A second pass loads both halves of each record and sums them modulo 2⁶⁴.
Each batch passes registers and its real memory version to the next.

For every size and layout an independent Rust byte array checks all 64
offsets at four seed values. The checks cover access order, widths, addresses,
data and the checksum. Reversing the first two stores changes the trace in
all eight cases. Only the overlapping layout also changes the readback and
sum. Every batch must produce a single unconditional fallthrough to the next
PC. The job stops on failure or exhaustion of its 8,192 steps, 1,024 visits,
1,024 accesses or 65,536 expression nodes.

## Release measurements

The recorded timings use Bitwright 0.32.50. See the [version comparison](scaling.md#bitwright-034-recheck)
for the corresponding revision and the 0.34.0 checks.

[Raw trials](scale-memory.csv) ran on a shared Linux x86-64 host with a
Ryzen 9 7950X3D. Medians use seven fresh jobs per row. Times include
context setup, execution, trace collection, exit checks and teardown.
Fixture construction, byte-model checks and mutation checks run separately.
One additional warm job measures requested Rust heap allocations and peak
live bytes per case. The CSV repeats those counts and the validation results
for each timing trial. All non-time fields matched across two process runs.

| Bytes | Accesses | Overlap ms | Disjoint ms | Overlap peak bytes | Disjoint peak bytes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16 | 0.324 | 0.280 | 43,527 | 80,183 |
| 256 | 64 | 4.416 | 3.703 | 318,647 | 310,199 |
| 1,024 | 256 | 66.730 | 55.522 | 642,295 | 1,230,263 |
| 4,096 | 1,024 | 1,027.788 | 852.724 | 2,559,223 | 4,910,519 |

[Bitwright 0.32.50 eager loads](https://docs.rs/crate/bitwright/0.32.50/source/src/memory.rs#1079)
scan stores newest first for each uncached byte. At 4 KiB the overlap
layout leaves 2,048 bytes unwritten. Reading just those bytes searches
3,072 prior byte stores apiece. This explains why a larger history can
dominate even with a common symbolic base. An indexed lookup for known
offsets merits a separate comparison. These measurements cover straight-line
execution with fixed relative offsets and sampled payloads. They include no
SAT proof, arbitrary pointer aliasing, faults or concurrency.
