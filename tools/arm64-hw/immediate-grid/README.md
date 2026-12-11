# A64 immediate encoding grid

The grid checks all allocated W/X immediate fields for SBFM, BFM, UBFM, EXTR, AND, ORR, EOR and ANDS. It includes redundant logical-immediate encodings, aliases such as ROR and TST, and additional source/destination overlaps. The base layout uses independent destination and source registers. Eighteen patterns distinguish individual bit positions and vary the initial NZCV flags. Each observation records X0 and the public NZCV readback.

On an arm64 Mac with Clang, run these commands from the workspace root.

```sh
python3 tools/arm64-hw/immediate-grid/check.py prepare --scratch target/immediate-grid
cd target/immediate-grid
clang -O2 native.c dispatch.S -o observe
./observe > native.bin
```

The executable has a compile-time table of literal arithmetic words and takes no input. To compare the raw observations on a machine with Rust and Cargo, put the hardware identity in a JSON file (for example `{"cpu":"Apple M5 Pro","macOS_build":"26A425"}`) and run the following from the workspace root.

```sh
python3 tools/arm64-hw/immediate-grid/check.py compare --raw-native target/immediate-grid/native.bin --identity target/immediate-grid/identity.json --archive target/immediate-grid/result.zip --scratch target/immediate-grid
python3 tools/arm64-hw/immediate-grid/check.py replay --archive target/immediate-grid/result.zip --scratch target/immediate-offline
```

The archive contains the full native observations, group counts, mismatches and replay source. Replay regenerates the words, decodes and executes them with Architectura, and independently calculates the expected integer results for the same inputs.
