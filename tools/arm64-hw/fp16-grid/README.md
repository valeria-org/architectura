# Exhaustive half-precision inputs

This suite runs every 16-bit input through 15 scalar instructions on Apple Silicon. Its 110 instruction and FPCR combinations yield 7,208,960 observations. Each observation contains X0, both halves of Q0, NZCV and FPSR. The initial Q0 and Q1 contain distinguishable upper bits and FPSR starts clear.

The operations include raw sign changes, square root, integral rounding, widening to single and double precision, signed and unsigned conversion to W0, and reciprocal and reciprocal-square-root estimates. Every operation runs under baseline, AH, NEP, DN, FZ16 and combined AH/NEP settings. Additional treatments cover directed rounding, alternative half precision and combinations of denormal controls. The exact words and controls are defined in `grid.py`. The native adapter checks FPCR readback when requesting AHP, FZ16 or the alternate handling controls.

## Capture on Apple Silicon

From `tools/arm64-hw`, build the shared library containing the fixed native instruction table. The first pass hashes blocks of 1,024 results and records 17 explicit boundary inputs per treatment. A second pass checks all the first-pass hashes and stores all five result limbs. Shared columns of successive integer differences compress repeated results across FPCR settings.

```sh
clang -O2 -dynamiclib native.c -o libfp16.dylib
python3 fp16-grid/grid.py capture --native ./libfp16.dylib --observations native.json.gz
python3 fp16-grid/observations.py capture --native ./libfp16.dylib --observations native.json.gz --archive states.zip
```

## Replay from the saved files

Use Python 3.11 or later. From the repository root, build the public library with `cargo build --release --locked --no-default-features -p archsem-capi`. From `tools/arm64-hw`, substitute its path for `LIB` below. Supply distinct output paths for each mode and library version. Re-running a command resumes completed treatments from its report.

```sh
python3 fp16-grid/observations.py verify --observations native.json.gz --archive states.zip
python3 fp16-grid/arithmetic.py --observations native.json.gz --report arithmetic.json.gz
python3 fp16-grid/grid.py replay --observations native.json.gz --library LIB --jobs 2 --report plain.json.gz
python3 fp16-grid/grid.py replay --observations native.json.gz --library LIB --jobs 2 --optimized --report optimized.json.gz
```

The arithmetic check computes exact integer results for the 786,432 baseline cases across 12 forms. It compares squared integer distances when rounding square roots and retains NaN payloads, signed zero, and status flags. The three reciprocal-estimate forms are included in the public-library check. Each library mode uses fetched single-step execution on the 17 explicit witnesses and executes the lifted instruction for the other inputs. Add `--witnesses-only` for a 1,870-case smoke replay. A differing digest identifies a block of inputs, and `states.zip` retains each individual hardware result.

To print the five limbs for one input on the model host, run the following command. Substituting `--native ./libfp16.dylib` performs the same check on Apple Silicon.

```sh
python3 fp16-grid/grid.py case --library LIB fsqrt ah_nep 0x7d35
python3 fp16-grid/observations.py case --observations native.json.gz --archive states.zip fsqrt/ah_nep 0x7d35
```

## Conversions to half precision

`narrow.py` executes FCVT H0,S1 and FCVT H0,D1 on both signs of a source-format midpoint and its immediate neighbors, for each of 32,768 adjacent output intervals. The range includes the standard-half overflow boundary and the finite values of the alternative half format. Seven FPCR settings per source format cover all four rounding directions, FZ16, AH and AHP.

```sh
python3 fp16-grid/narrow.py capture --native ./libfp16.dylib --observations narrow.zip
python3 fp16-grid/narrow.py arithmetic --observations narrow.zip --report narrow-arithmetic.json.gz
python3 fp16-grid/narrow.py model --library LIB --observations narrow.zip --report narrow-plain.json.gz
python3 fp16-grid/narrow.py model --library LIB --optimized --observations narrow.zip --report narrow-opt.json.gz
```

The archive retains all 2,752,512 five-limb states. The arithmetic replay checks 1,572,864 round-to-nearest and directed-rounding cases. The default C API replay checks 255 selected output intervals across all 14 treatments, including both sides of every exponent transition. Add `--full` to replay every saved input.
