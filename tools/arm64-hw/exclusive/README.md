# ARM64 exclusive transfers and CASP

From the repository root on an ARM64 Mac, run

```sh
cargo build --locked -p arm64-hw --release --example exclusive --features architectura/record,architectura/serde
cc -O2 tools/arm64-hw/exclusive/native.c -o target/exclusive-native
python3 tools/arm64-hw/exclusive/verify.py \
  --native target/exclusive-native --model target/release/examples/exclusive \
  --start 0 --cases 1024 > target/exclusive-report.json
```

The catalog exercises scalar byte, halfword, word and doubleword exclusives and W/X pair exclusives. Each sequence uses an exclusive load followed by two exclusive stores to an aligned address in a private 64-byte buffer. The second store must fail. A separate path inserts CLREX before the first store, which must then also fail. An uninterrupted sequence admits a spurious failure of the first store. The checker verifies the exact register and memory outcome for either permitted result and counts observed spurious failures separately.

CASP, CASPA, CASPL and CASPAL use W and X pairs. Four directed cases compare both halves equal, only the low half unequal, only the high half unequal, and both unequal. Each row checks the returned old pair, untouched registers, both store status registers where applicable, NZCV and all 64 bytes, including both neighboring regions. The checker records the first disagreement, the seed range and SHA-256 digests of the input and output streams.

The native executable contains fixed instruction words for each case. The reference executable decodes and lifts the same words and emits the checked action stream. Python executes its register operations and aligned memory events using a single-threaded local exclusive monitor. An independent calculation derives the expected complete state from the form and input. For CASP the checker also executes the production ReferenceEmitter with sequential atomics. These comparisons cover the byte and register effects of the tested sequences. Inter-core ordering, faults and reservation granule size require separate tests.
