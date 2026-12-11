# ARM64 crypto sequence checks

On an ARM64 Mac with Rust, a C compiler and Python 3.11 or later, build the public C API and native sequence runner, then compare their results.

```sh
cargo build --locked -p archsem-capi
cc -O2 tools/arm64-hw/crypto-sequences/native.c tools/arm64-hw/crypto-sequences/capture.S -o target/crypto-native
python3 tools/arm64-hw/crypto-sequences/verify.py \
  --native target/crypto-native --library target/debug/libarchsem.dylib \
  > target/crypto-sequence-report.json
```

AES-128 encryption and decryption each execute 20 dependent ARM64 instructions. The host supplies the expanded round keys. The fixed answers include FIPS 197 Appendix C.1 and the four AES-128 ECB blocks from SP 800-38A Appendix F.1. Eight deterministic random keys are checked against a separate byte-oriented AES implementation by default. [FIPS 197](https://nvlpubs.nist.gov/nistpubs/fips/nist.fips.197.pdf) and [SP 800-38A](https://nvlpubs.nist.gov/nistpubs/legacy/sp/nistspecialpublication800-38a.pdf)

Each SHA-256 block runs 92 instructions, including all 64 compression rounds, schedule expansion with SHA256SU0/SU1, and feed-forward. A scalar Python compression calculation checks each block's chaining state and the last 16 schedule words. Each message's final digest is also checked with hashlib. Cases include empty input, abc, the standard long example, and messages on both sides of padding boundaries. The native and model runs start each block with the independently checked chaining state of its predecessor. [NIST SHA-256 test data](https://www.nist.gov/itl/ai/ai-standards-and-guidelines-group/nsrl-test-data)

The native runner and both public C API lifter modes execute the same literal words from kernels.def. All 32 initial vector registers are seeded. All 32 final Q registers are compared against hardware, including registers supplied as round keys and constants.

## Replay the rented M5 Pro on HORS

The saved file contains all 1,760 final Q registers from the 55 native executions, together with the original input and instruction hashes. The retained gzip file has SHA-256 `ea8b3d2f7d546c938d7a1669829ef62229765a5e936da75f6089b77d592fbfe6`. Run from the repository root with Python 3.11 or later.

```powershell
cargo build --locked -p archsem-capi
python tools/arm64-hw/crypto-sequences/verify.py --library target/debug/archsem.dll --observations D:/binsnake/hardware-results/macduty-28382d/crypto-sequences/observed.json.gz
```

For a new native capture, append `--save-observations path/to/observed.json.gz` to the native-run command. The output path must be new.
