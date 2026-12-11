# Apple AMX integer and GENLUT verification

The fixed M5 Pro capture covers 45 arithmetic and lookup cases, each with
12 initial states. Each observation contains the complete 5,120 bytes of the
eight X, eight Y and 64 Z rows. The independent Python oracle and Rust M5
model agreed with all 540 outputs. The historical M4 model agreed with 372.
The distinguishing cases use GENLUT selectors 0 through 6, including a
generation immediately followed by a lookup. The comparison also exercises
all nine active lookup selectors and selected VECINT and MATINT controls.

Run from the repository root with Python, Cargo and Rust. On an M5 Pro with
the Apple command line tools, capture the fixed cases and compare all five
modeled generations with the native output.

```sh
python3 tools/arm64-hw/amx-integer/check.py capture --scratch target/amx-integer --archive target/amx-integer/m5.zip
```

For offline replay, pass the saved archive on any host with the project's
Rust toolchain. The archive stores the native bytes losslessly as the XOR
of each observed register file with the deterministic input. Replay verifies
both SHA-256 digests before running the comparisons.

```sh
python tools/arm64-hw/amx-integer/check.py replay --scratch target/amx-integer-replay --archive path/to/amx-integer.zip
```

## Extract and register transfers

The companion suite checks 258 fixed control words across both extraction axes.
It covers cross-bank copies, the four legacy widths, lane masks, narrowing
with integer rounding and saturation, FP32 conversion to FP16 or BF16, and
two- and four-vector transfers across the end of the X or Y register bank.
Its matrix oracle compares the complete X/Y/Z state. All 1,032 M5 Pro
observations matched both the M4 and M5 models. The 160 multi-vector cases
also distinguish the destination alignment. Rounding the offset down to a
64-byte row matched every case. The 16-byte and 32-byte alternatives matched
32 and 64 cases respectively. [Horizontal controls](https://github.com/corsix/amx/blob/483714bb051da088d08a66724b22dd08a5db3c99/extr_h.md) · [Vertical controls](https://github.com/corsix/amx/blob/483714bb051da088d08a66724b22dd08a5db3c99/extr_v.md)

```sh
python3 tools/arm64-hw/amx-integer/extract_check.py capture --scratch target/amx-extract --archive target/amx-extract/observed.zip
python tools/arm64-hw/amx-integer/extract_check.py replay --scratch target/amx-extract-replay --archive path/to/amx-extract.zip
```

## Private memory transfers

The load/store suite uses 158 fixed controls and three initial states. Each
capture retains the full register file and a 768-byte private buffer,
including the bytes adjacent to each transfer. It exercises LDX/LDY and
STX/STY, LDZ/STZ, both halves of LDZI/STZI, bank wraparound, unaligned
single transfers, and aligned consecutive and strided multiple loads. All
474 observed states matched the M3, M4 and M5 models. The older M1 and M2
profiles matched 402 and 426 states respectively. [AMX transfer controls](https://github.com/corsix/amx/blob/483714bb051da088d08a66724b22dd08a5db3c99/ldst.md)

```sh
python3 tools/arm64-hw/amx-integer/transfer_check.py capture --scratch target/amx-transfer --archive target/amx-transfer/observed.zip
python tools/arm64-hw/amx-integer/transfer_check.py replay --scratch target/amx-transfer-replay --archive path/to/amx-transfer.zip
```

## Integer arithmetic boundaries

The saturation suite verifies 664 VECINT and MATINT controls on eight
fixtures each. All 5,312 complete register files matched the M5 model and
the independent integer oracle. The cases vary the input and destination
signedness, the rounding and saturation controls, and shifts including
zero and 31. They cover narrowing 32-bit Z values to 8, 16 or 32 bits,
16-bit Z values to 8 or 16 bits, and vector 8-bit Z values to 8 bits.

The lane counts include 133,796 exact narrowing ties, 9,001 values rounded
past the upper saturation endpoint, 5,720 positive and 1,320 negative Q15
product ties, and 6,854 Q15 accumulator clamps. Ordinary multiply-add and
multiply-subtract controls witnessed 39,711 signed-domain overflows or
underflows that wrapped to the destination width. These lane counts overlap.

```sh
python3 tools/arm64-hw/amx-integer/saturation_check.py capture --scratch target/amx-sat --archive target/amx-sat/observed.zip
python tools/arm64-hw/amx-integer/saturation_check.py replay --scratch target/amx-sat-replay --archive path/to/amx-saturation.zip
```

## Indexed arithmetic

VECINT, MATINT, VECFP and MATFP read 2- or 4-bit indices from X or Y
and consume the selected table elements during fused arithmetic. The
indexed suite exercises wraparound, shuffles, multi-vector loads, and
broadcast controls. Its floating-point fixtures use exactly representable
finite products and sums to isolate table selection and lane routing. All
768 complete M5 states across 256 controls matched the independent lane
calculation and the model.

```sh
python3 tools/arm64-hw/amx-integer/indexed_check.py capture --scratch target/amx-indexed --archive target/amx-indexed/observed.zip
python tools/arm64-hw/amx-integer/indexed_check.py replay --scratch target/amx-indexed-replay --archive path/to/amx-indexed.zip
```

## Evidence map

The archive names below identify the retained hardware data. Each file
contains deterministic inputs or their generator, losslessly encoded native
outputs, SHA-256 checks and its replay sources.

| Archive | Fixed controls or cases | Complete hardware observations |
|---|---:|---:|
| `amx-integer.zip` | 45 | 540 |
| `amx-extract.zip` | 258 | 1,032 |
| `amx-transfers.zip` | 158 | 474 register files plus private memory |
| `amx-indexed.zip` | 256 | 768 |
| `amx-saturation.zip` | 664 | 5,312 |

These are user-process observations on an Apple M5 Pro, macOS build 26A425.
Historical generation counts compare software profiles against those same
M5 outputs. The measured GENLUT difference selects the M5 implementation.
Other controls retain inherited semantics unless a measured difference is
available. Floating-point exceptional arithmetic and conversions have
separate M5 evidence in `amx-arithmetic.zip` and `amx-bf16-boundaries.zip`.
