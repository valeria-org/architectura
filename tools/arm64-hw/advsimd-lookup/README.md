# Fixed-vector LUTI2 and LUTI4

The M5 Pro on macOS 27.0 reported `hw.optional.arm.FEAT_LUT=0`. All 126 tested fixed-vector LUTI2 and LUTI4 encodings raised SIGILL. The runner read SVCR as zero before every probe. Both ordinary TBL/TBX controls with a table wrapping from V31 to V0 executed on all 16 inputs. Their 32 observations include all four participating Q registers.

The words cover byte and halfword elements, every legal packed-index segment for each tested format, and overlaps between the destination, tables and index operand. LUTI4 halfword tables include V31/V0. Each word runs in a fresh process. A successful control and an instruction trap produce distinct records.

The same states can be replayed through Architectura with `AdvSIMD` and optional `LUT` features independently configured. With LUT disabled, the replay checks that each fixed-vector LUTI word raises the modeled undefined-instruction exception while preserving the participating registers. With LUT enabled, the 126 words have 2,016 software comparisons against an independent byte-table oracle per lifter mode. The 32 TBL/TBX states provide native result comparisons in each profile. SME2 ZT0 instructions use a separate execution context and a separate test suite.

From the repository root on Apple Silicon:

```sh
cc -O2 tools/arm64-hw/advsimd-lookup/native.c -o target/advsimd-lookup-native
python3 tools/arm64-hw/advsimd-lookup/verify.py capture --native target/advsimd-lookup-native --observations target/lookup-observed.json.gz
```

To confirm all 128 instruction mnemonics independently assemble to the recorded words, and replay the HORS capture:

```powershell
python tools/arm64-hw/advsimd-lookup/verify.py check-encodings --assembler C:/LLVM21/bin/llvm-mc.exe
python tools/arm64-hw/advsimd-lookup/verify.py replay --library target/debug/archsem.dll --observations D:/binsnake/hardware-results/macduty-28382d/advsimd-lookup/observed.json.gz --report target/lookup-replay.json
```
