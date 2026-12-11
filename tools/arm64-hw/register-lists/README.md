# ARM64 vector register-list boundaries

The M5 Pro capture covers 138 literal encodings and 24 input states per encoding. TBL/TBX include a one-register V31 control, 2–4-register lists crossing V31 to V0, 8-byte and 16-byte destinations, overlapping table/destination/index registers, and out-of-range indices. Structure transfers cover LD1/ST1 lists, LD2–4/ST2–4 interleaving, high/low element lanes, LD1R–LD4R replication, and register or immediate post-index writeback.

Each case initializes all 32 Q registers and a 128-byte private array. The instruction's base starts 32 bytes into that array. The capture retains all 512 resulting register bytes, the full array including neighbors, and the base writeback. It stores their XOR against the reproducible initial state and checks SHA-256 over both input records and complete reconstructed hardware results. A byte-oriented reference checks the table lookup, lane order, upper-register behavior, memory and writeback. The production plain and optimized C API lifters independently check the same hardware results.

Run on an ARM64 Mac with a C compiler and Python 3.11 or later from the repository root.

```sh
cc -O2 tools/arm64-hw/register-lists/native.c tools/arm64-hw/register-lists/capture.S -o target/register-list-native
python3 tools/arm64-hw/register-lists/verify.py capture --native target/register-list-native --count 24 --output target/register-lists.json.gz
cargo build --locked -p archsem-capi
python3 tools/arm64-hw/register-lists/verify.py replay --observations target/register-lists.json.gz --library target/debug/libarchsem.dylib
```

Replay the original M5 Pro capture on HORS with the following commands. The gzip file has SHA-256 `1a5c97d9931aee77da20c4c8f17816a6cb9256e02f6689285357145e80393f58`.

```powershell
cargo build --locked -p archsem-capi
python tools/arm64-hw/register-lists/verify.py replay --observations D:/binsnake/hardware-results/macduty-28382d/register-lists/observed.json.gz --library target/debug/archsem.dll
```
