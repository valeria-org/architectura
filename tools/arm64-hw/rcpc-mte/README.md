# RCpc transfers and MTE address arithmetic

From the repository root on an ARM64 Mac, run

```sh
cargo build --locked -p arm64-hw --release --example rcpc_mte
cc -O2 tools/arm64-hw/rcpc-mte/native.c -o target/rcpc-mte-native
python3 tools/arm64-hw/rcpc-mte/verify.py \
  --native target/rcpc-mte-native --model target/release/examples/rcpc_mte \
  --start 0 --cases 1024 > target/rcpc-mte-report.json
```

The transfer catalog covers LDAPR/LDAPRB/LDAPRH, signed and unsigned LDAPUR forms, and STLUR/STLURB/STLURH. All addresses are naturally aligned offsets inside a private 64-byte buffer. The checker compares all 64 bytes, X0–X2 and NZCV with the decoded ReferenceEmitter output and a separate little-endian byte-array calculation. The results describe single-threaded data transfer effects.

The MTE words operate on integer values in X1 and X2. Their results are observed as integers. Inputs cover every logical tag, bit-55 sign changes, zero differences and address arithmetic that crosses the 56-bit boundary. The checker also observes GMI mask insertion and SUBPS flags. No tagged value is used as a memory address.

Two ADDG encodings calibrate the effective tag-generation policy using every input tag with tag increments of zero and one. The report retains both 16-entry output tables. All-zero output can result from disabled generation, a mask that permits only tag zero, or a mask that excludes all tags. The runner selects the equivalent disabled-generation model in that case. Its calibration reflects the current executable and its macOS process policy. The runner reads no privileged tag-control register. Each form runs separately, and a trapped instruction is listed as unavailable.

Arm defines the arithmetic and logical-tag selection for these instructions in the A64 reference. [Arm A64 instruction set](https://documentation-service.arm.com/static/68ffa09902789941c1920a53#page=27)
