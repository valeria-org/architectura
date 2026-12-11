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
