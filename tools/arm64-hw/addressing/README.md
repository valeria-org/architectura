# ARM64 addressing and vector transfers

Run this suite on a little-endian ARM64 Mac with Rust, a C compiler and Python 3. It tests the fixed instruction words in `forms.def`. From the repository root, run

```sh
cargo build --locked -p arm64-hw --release --example addressing
cc -O2 tools/arm64-hw/addressing/native.c -o target/addressing-native
python3 tools/arm64-hw/addressing/verify.py \
  --native target/addressing-native --model target/release/examples/addressing \
  --start 0 --cases 128 > target/addressing-report.json
```

Each seed initializes four GPRs, four complete vector registers, NZCV, FPSR and a 192-byte scratch buffer. X1 starts 64 bytes into the buffer. The native executable accepts only the listed encodings and checks X3 against the bounds for that instruction before executing it.

The report compares the physical result with both the decoded reference semantics and a Python byte-array calculation. It records the post-instruction X1 displacement, both transfer destinations, all four Q registers, NZCV, FPSR, and the complete buffer. Each divergent form includes its first failing seed. In each differences entry the three values give the Python expectation, hardware observation and decoded model result, in that order. Output cells 0–5 hold X0, X1 displacement, X2, X3, NZCV and FPSR. Cells 6–13 hold the low and high halves of Q0–Q3. Cells 14–37 hold the scratch buffer.

Use the same start seed, count, sources and catalog to reproduce a batch. For this single-threaded suite, all loads and stores use private user memory. Memory-ordering and fault behavior require separate tests.
