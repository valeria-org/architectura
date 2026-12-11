# Dependent ARM64 register programs

The generator selects 64 distinct programs with a fixed seed from 14 eight-instruction chains. Each program executes 48 A64 instructions. The 108-word catalog covers 32/64-bit arithmetic and flags, ADC/SBC and conditional selects, vector lane transfers, saturating integer operations, scalar FP selects, scalar writes and transfers between GPR and SIMD registers. The guest instructions use only registers. The runner compiles the chosen words into a static executable.

The M5 Pro ran each program on eight initial states. These include signed overflow inputs, all four FP rounding modes, both initial FPSR.QC values and finite scalar FP operands. Every eight instructions, the native runner captures X4–X7, Q0–Q7, NZCV, FPCR and FPSR. The saved hardware file contains 3,072 complete checkpoints from 512 executions. Its SHA-256 is `23568328701fa351351f114fff59684d7a25931c5d087786a153c0f6566283f5`.

The replay lifts each prefix (8, 16, 24, 32, 40 and 48 instructions) as a complete function through the public C API. It compares each native checkpoint with the plain lift, a copy optimized with default settings, and a copy optimized with CFG canonicalization enabled. Every execution starts from the original case inputs. A discrepancy identifies the program, case, and first failing eight-instruction interval. The recorded program words, input digest and full-state digest bind a replay to the original capture.

## Replay on HORS

Run these commands from the repository root with Python 3.11 or later.

```powershell
cargo build --locked -p archsem-capi
python tools/arm64-hw/register-programs/verify.py replay --observations D:/binsnake/hardware-results/macduty-28382d/register-programs/observed.json.gz --library target/debug/archsem.dll
```

## Capture on a native ARM64 Mac

```sh
mkdir -p target/register-programs
python3 tools/arm64-hw/register-programs/programs.py > target/register-programs/prog.inc
cc -O2 -Itarget/register-programs tools/arm64-hw/register-programs/native.c tools/arm64-hw/register-programs/capture.S -o target/register-programs/native
python3 tools/arm64-hw/register-programs/verify.py capture --native target/register-programs/native --cases 8 --output target/register-programs/observed.json.gz
cargo build --locked -p archsem-capi
python3 tools/arm64-hw/register-programs/verify.py replay --observations target/register-programs/observed.json.gz --library target/debug/libarchsem.dylib
```
