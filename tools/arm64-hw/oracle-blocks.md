# Replay the M5 Pro hardware observations

The two gzip files in the HORS backup contain 13,213,696 native observations represented by 12,904 pairs of SHA-256 digests and 3,226 complete witness records. Each pair covers 1,024 consecutive seeds of one instruction form. These files support model comparisons after the Mac rental ends.

| Oracle | Forms | Seed interval per form (inclusive, hexadecimal) | File SHA-256 |
|---|---:|---|---|
| `public-smoke.json.gz` | 2,463 | `310000000000–310000000fff` | `16d20efa820d3892bae8734b9e9acd3063862e55ee9569155d3c8c62c41deacd` |
| `full-fp.json.gz` | 763 | `320000000000–320000000fff` | `55040a3aa8a06d3f57ecb2a791a0bd3c3449a37b3777dd1743625cb3e5911ff0` |

The public catalog uses the baseline FP profile. All 763 words in the M5 Pro FP-control profile sweep also appear in the baseline. This second profile covers 755 floating-point forms and eight integer bitfield controls at a different seed range. Both runs used Apple M5 Pro hardware, macOS 27.0 build 26A425, and the same native worker, SHA-256 `b8b6121c07ce4dc8a3045b45fbf87627a4d6307515c2b9eee87fc44ae5443337`.

The initial replay on HORS matched every input block, output block and witness. The Windows model worker had SHA-256 `1fc9dc0622966e69d606976e04ce9f7ad9a255564eb754369b94c22c3a4f0a04`. The two reports sit beside the hardware files as `public-smoke-replay.json.gz` (9,852 matching blocks) and `full-fp-replay.json.gz` (3,052 matching blocks).

## Run on HORS

Use Python 3.9 or later and run these PowerShell commands from the repository root. The model worker runs on Windows x64, macOS, or Linux. The capture files are read-only inputs. The commands write the comparison reports under `target`.

```powershell
cargo build --locked --release -p arm64-hw
$worker = 'target/release/arm64-hw.exe'
$oracles = 'D:/binsnake/hardware-results/macduty-28382d/oracle-blocks'
python tools/arm64-hw/oracle_blocks.py replay --worker $worker --oracle "$oracles/public-smoke.json.gz" --jobs 4 --output target/public-smoke-replay.json.gz
python tools/arm64-hw/oracle_blocks.py replay --worker $worker --oracle "$oracles/full-fp.json.gz" --jobs 4 --output target/full-fp-replay.json.gz
```

Exit code zero means every input digest, output digest, word and first-seed witness matched. The compressed JSON report identifies the hardware oracle, exact model worker hash, seed ranges, totals and any differences. For a differing block, look up the hardware digests in the oracle's matching form at index `(first - oracle.first) / block_size`. An input digest change means that comparison received different inputs or a different instruction word. A differing output digest with matching inputs means at least one of the block's predicted outputs differs from hardware. A worker error records the affected interval as unavailable. Block digests localize differences to 1,024 seeds. The oracle also retains the first full record of each form.

To print the compact report summary on any platform, substitute the desired report path.

```sh
python -c "import gzip,json,sys; d=json.load(gzip.open(sys.argv[1])); print({k:v for k,v in d.items() if k != 'differences'})" target/public-smoke-replay.json.gz
```

## Capture on a native ARM64 machine

The input catalog is ASCII with one unique worker form name per line. The original catalogs were `public-smoke.txt` (SHA-256 `48361453926f05f79bcaf73c0423c2201305226f84902974db5ae41e1ac60cc7`) and `full-fp.txt` (SHA-256 `96bf8e8d8205315ecd0b6e38e2d7928a6e645c589178b13cd9a162a4826ac78c`). For these two runs, the original catalog bytes can be recovered from the ordered form names by joining each name with a trailing LF.

```sh
python3 tools/arm64-hw/oracle_blocks.py capture --worker ./arm64-hw --forms public-smoke.txt --profile default --first 0x310000000000 --blocks 4 --block-size 1024 --jobs 2 --output public-smoke.json.gz
python3 tools/arm64-hw/oracle_blocks.py capture --worker ./arm64-hw --forms full-fp.txt --profile m5-pro --first 0x320000000000 --blocks 4 --block-size 1024 --jobs 2 --output full-fp.json.gz
```

Both capture and replay clear inherited PRSV and APFLG settings and set the reproducible FP profile from the oracle. Each worker child streams 148-byte little-endian records in seed order (`<I18Q`). The first digest hashes the concatenation of each record's first 108 bytes (word, seed, 12 input limbs). The second hashes the concatenation of its final 40 bytes (five observed output limbs). The base64 witness in each form is its first 148-byte record. Raw batches exist only in process memory. Timestamp and host fields can differ on a recapture.
