# SME streaming and ZA transitions on the M5 Pro

The M5 Pro ran each of the six SMSTART/SMSTOP forms from every initial combination of PSTATE.SM and PSTATE.ZA. Eight inputs per combination gave 192 transitions at a 512-bit streaming vector length. The setup seeded every accessible vector, predicate, ZA row and ZT0 byte, plus FPCR, FPSR and NZCV. The leaf measured SVCR before and immediately after the instruction and again after cleanup.

The capture contains 657,408 visible register bytes. Streaming results include 32 full Z registers and 16 predicates. Nonstreaming results include all 32 Q registers. Results with ZA enabled also include the entire 4 KiB tile array and 64-byte ZT0 table. Identical native blocks share a single copy by SHA-256. With ZA disabled its bytes are inaccessible and excluded from the comparison. Dedicated probes of RDFFR and MRS FPMR raised SIGILL in both modes.

Changing SM zeroed the accessible vector and predicate state and set FPSR to `0x0800009f`. Newly enabled ZA and ZT0 were zero. Holding ZA enabled across an SM change preserved both in full. Idempotent operations preserved the accessible state and flags. The independent Arm-rule calculation and both public Architectura lifter modes matched all 192 results. Relevant architectural rules appear in [Arm’s SME supplement](https://documentation-service.arm.com/static/6526e1bd9e189a266cef8412#page=32) and [Arm’s description of PSTATE.ZA](https://support.arm.com/documentation/ddi0487/maa/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B1-The-AArch64-Application-Level-Programmers--Model/-B1-4-The-Scalable-Vector-and-Scalable-Matrix-Extensions--SVE---SME-/-B1-4-7-About-PSTATE-ZA).

On an SME2-capable Apple Silicon Mac with a 64-byte streaming vector length, run from the repository root. Compile the C driver for the baseline target so its ordinary-mode code can run on a host with streaming-only SVE.

```sh
cc -O2 -c tools/arm64-hw/sme-transitions/native.c -o target/sme-transition-driver.o
cc -march=armv9-a+sme2 -c tools/arm64-hw/sme-transitions/capture.S -o target/sme-transition-capture.o
cc target/sme-transition-driver.o target/sme-transition-capture.o -o target/sme-transition-native
cc -O2 tools/arm64-hw/sme-transitions/optional.c -o target/sme-optional
python3 tools/arm64-hw/sme-transitions/verify.py capture --native target/sme-transition-native --observations target/sme-transitions.json.gz
python3 tools/arm64-hw/sme-transitions/verify.py probe --native target/sme-optional --report target/sme-optional.json
```

Replay the original stored hardware state on HORS:

```powershell
python tools/arm64-hw/sme-transitions/verify.py replay --library target/debug/archsem.dll --observations D:/binsnake/hardware-results/macduty-28382d/sme-transitions/observed.json.gz --report target/sme-transition-replay.json
```
