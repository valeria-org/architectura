# Predicated streaming SVE memory transfers

The M5 Pro capture covers 150 literal load/store encodings and 16 deterministic states per encoding. The 78 single-register forms cover zero- and sign-extending LD1 loads, equal-width stores and narrowing ST1 stores. The 72 structured forms cover LD2–4/ST2–4 interleaving across Z31–Z2. The address forms use a scalar base, a signed VL-scaled immediate, or a scalar index scaled by the memory element width.

Each case enters streaming mode with ZA disabled. It starts with four complete Z registers, three predicates and a private initialized array. The predicates include empty, all lanes, first, last, alternating, middle, seeded sparse and nongoverning bits. The index ranges from −3 to +3 and the base includes offsets of 0–3 bytes. The entire potential access range falls inside the array, including lanes suppressed by the predicate.

RDSVL before entry and CNTB inside streaming mode both measured 64 bytes on this M5 Pro. Every case recorded SVCR values 0, 1, 0 across entry/active/exit and an unchanged base address. The capture preserves all 64 accessible bytes of Z31, Z0, Z1 and Z2, all accessible bits in P0/P3/P7, and all 960 array bytes per case. The cases exercise ordinary successful transfers. Independent byte calculations check inactive lanes, sign and zero extension, register interleaving, address calculation and neighboring bytes.

The public C API replay binds SME as implemented and permitted with SM=1, ZA_EN=0 and the measured streaming vector length. It runs the plain and optimized instruction fragments on the same initial states. The retained capture has SHA-256 `750ff0293ef6de2d10401a193fd36d18449b300fc995eb3f0405325df5ab5d94`.

## Replay on HORS

Run from the repository root with Python 3.11 or later.

```powershell
cargo build --locked -p archsem-capi
python tools/arm64-hw/streaming-memory/verify.py replay --observations D:/binsnake/hardware-results/macduty-28382d/streaming-memory/observed.json.gz --library target/debug/archsem.dll
```

## Capture on a streaming-capable ARM64 Mac

Use an assembler supporting SME instructions. The executable contains the fixed list in forms.def.

```sh
cc -O2 -march=armv9-a+sme tools/arm64-hw/streaming-memory/native.c tools/arm64-hw/streaming-memory/capture.S -o target/stream-memory-native
python3 tools/arm64-hw/streaming-memory/verify.py capture --native target/stream-memory-native --count 16 --output target/streaming-memory.json.gz
cargo build --locked -p archsem-capi
python3 tools/arm64-hw/streaming-memory/verify.py replay --observations target/streaming-memory.json.gz --library target/debug/libarchsem.dylib
```
