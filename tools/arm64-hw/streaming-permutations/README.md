# Scalable vector permutations in streaming mode

The M5 Pro ran 82 encodings at a 512-bit streaming vector length with ZA disabled. The catalog covers ZIP1/2, UZP1/2, TRN1/2, REV, destructive and constructive EXT/SPLICE, TBL, TBX and the 128-bit-segment TBLQ/TBXQ forms. Each encoding has eight inputs. Together they exercise overlapping operands, wrapped Z31/Z0 register lists, empty and sparse predicates, indices outside the table and extract immediates on both sides of the actual vector length.

The test reuses the full-register SME capture leaf. Every state includes all 32 active Z registers, all 16 predicates, FPCR, FPSR and NZCV. The register file occupies 2,176 bytes. The capture saves a reversible XOR against the input and checks SHA-256 over each entire native response. The replay compares these bytes against an independent lane-permutation calculation and both public lifter modes. For the architectural rules on out-of-range immediate offsets and on the contiguous interval selected by SPLICE, see [EXT](https://documentation-service.arm.com/static/67e40f3398aa3c3b6eea6a85#page=2463) and [SPLICE](https://documentation-service.arm.com/static/67e40f3398aa3c3b6eea6a85#page=3447).

On an SME2-capable Apple Silicon Mac with a 64-byte streaming vector length, run from the repository root:

```sh
catalog='-DSME_PROBE_CATALOG="../streaming-permutations/forms.def"'
cc "$catalog" -O2 -c tools/arm64-hw/sme-transitions/native.c -o target/permute-driver.o
cc "$catalog" -march=armv9-a+sme2 -c tools/arm64-hw/sme-transitions/capture.S -o target/permute-capture.o
cc target/permute-driver.o target/permute-capture.o -o target/permute-native
python3 tools/arm64-hw/streaming-permutations/permutations.py capture --native target/permute-native --observations target/permute-observed.zip
```

The HORS receipt contains the original `capture.zip` and the model replay. To repeat the replay:

```powershell
python -m zipfile -e D:/binsnake/hardware-results/macduty-28382d/streaming-permutations/verification.zip target/permute-replay
python tools/arm64-hw/streaming-permutations/permutations.py replay --library target/debug/archsem.dll --observations target/permute-replay/capture.zip --report target/permute-replay/recheck.json
```
