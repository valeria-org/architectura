# Two-thread store buffering on Darwin/arm64

This is the Darwin counterpart to the [QEMU two-PE fixture](../../../architectura/tests/reference/fixtures/arm64_release_acquire_probe.S). Each participant stores 1 to its own initially zero 64-bit location and reads the other location. The histogram records the main thread’s read first and the peer’s read second. A `00` outcome means both read the initial zero.

The main thread and one pthread use 128-byte-spaced locations in private process memory. Acquire/release counters publish the resets and synchronize the next round after both results are available. The tested instruction words are contiguous in a standalone assembly function. The default build varies launch skew with a fixed 0–63 loop iterations on the peer after it announces readiness and before it calls that function. Each repetition rotates the seven sequences and runs 65,536 rounds per sequence. Core placement and the process’s hardware memory-ordering mode are unmeasured.

## Reproduce

On an Apple Silicon Mac with LDAPR support, run these commands from this directory.

```sh
cc -std=c11 -O2 -pthread native.c litmus.S -o observe
python3 check.py capture ./observe observations.json
```

For the fixed-launch control, add `-DARCHSEM_PEER_SKEW_MASK=0` to the compile command. Each executable/observation pair can be checked on a machine with a locally built Architectura C library. The verifier locates the literal bodies from `forms.def` in the captured executable, checks its SHA-256, validates all 28 histograms, and checks each word’s memory action in both plain and optimized public C API output.

```sh
cargo build --release -p archsem-capi --manifest-path ../../../Cargo.toml
python3 check.py verify ./observe observations.json ../../../target/release/libarchsem.dylib checked.json
```

On Windows, pass the path to `archsem.dll`.

## M5 Pro observation

The M5 Pro running macOS build `26A425` produced these counts with varying launch skew. Each row aggregates four repetitions, or 262,144 rounds. Both participants ran the sequence specified in the first column.

| Sequence | 00 | 01 | 10 | 11 |
|---|---:|---:|---:|---:|
| STR, LDR | 4,321 | 4 | 257,819 | 0 |
| STLR, LDR | 0 | 2 | 262,140 | 2 |
| STR, LDAR | 2,340 | 4 | 259,800 | 0 |
| STLR, LDAR | 0 | 157 | 261,804 | 183 |
| STLR, LDAPR | 0 | 4 | 262,136 | 4 |
| STR, DMB ISH, LDR | 0 | 3 | 261,959 | 182 |
| STLR, DMB ISH, LDAR | 0 | 20 | 261,781 | 343 |

The fixed-launch control also completed 1,835,008 rounds. It produced 1,835,003 `10` outcomes and five `01` outcomes. These frequencies depend on the synchronization, scheduling and launch skew. A zero count leaves the outcome unobserved under those conditions. The receipts preserve the executable digest, individual repetitions, run duration and emitted C API descriptors for each configuration.

For single-instruction lifts the C API emitted 64-bit unordered events for STR/LDR, release for STLR, acquire for LDAR, and acquire-per-location for LDAPR. The DMB ISH word `d5033bbf` emitted a system-scope, full-system-domain ordering-only barrier covering reads and writes. The raw option is `1011`. Its effective DMB access contract follows the low two bits in Arm’s 2026-09 ISA description. These descriptor checks and the native histograms are independent measurements. [Arm architecture errata, page 70](https://documentation-service.arm.com/static/69aac74fe79f9a1d642aa91f#page=70) · [Arm A64 ISA XML, 2026-09](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz)
