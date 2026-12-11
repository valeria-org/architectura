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
