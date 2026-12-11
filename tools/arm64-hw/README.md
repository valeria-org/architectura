# One-day ARM64 hardware differential campaign

The worker runs on little-endian AArch64 Linux and macOS, including Apple Silicon. Each case seeds registers and flags, executes a fixed instruction on the CPU, and compares the resulting bits with Architectura's concrete semantics. The catalog includes private scratch-memory cases and directed Apple AMX sequences.

## Run on the rental

The macOS bundle includes the Apple Silicon worker and Python runtime. Its launcher saves the two seed-zero FCSEL comparisons, then runs a 20-hour campaign with one native worker per logical CPU by default. [M5 Pro instructions](macos/README.md)

With the prepared Linux bundle, extract it, change into its directory, and start the campaign in a persistent terminal session:

```sh
tar xzf arm64-hw-linux-aarch64.tar.gz
cd arm64-hw-linux-aarch64
python3 day.py --output "$HOME/m2-pro-results"
```

The static Linux worker needs only Python 3 for scheduling. From a source checkout with Rust 1.100 or later, Cargo, Python 3 and a native C compiler, use:

```sh
cargo build --locked --release -p arm64-hw
python3 tools/arm64-hw/day.py --worker target/release/arm64-hw --output "$HOME/m2-pro-results"
```

The default budget is **22 hours from first campaign launch**. Allow the remaining rental time for setup and copying results. Start promptly or shorten the run with `--hours 18`. Rerunning the same command after interruption resumes completed batches with the original deadline. Each Linux CPU capacity class visible in sysfs gets an independent, concurrent campaign pinned to a representative core. Where the OS does not expose capacity, the launcher runs one OS-scheduled campaign. Consult each report's identity and affinity before drawing conclusions about core coverage.

For a finite smoke run, use a separate output directory and append `--cases-per-form 8`. A timed run keeps sampling until its deadline or until every form has stopped with a finding or error. On Linux, each form first gets a one-case probe, then receives round-robin batches of 256 cases by default. The default completion floor at deadline is 256 comparisons per form, per campaign. Both budget and floor can be adjusted with `--hours` and `--min-cases`. The rented machine's throughput determines the final count.

## Compare and replay

Keep the worker and the entire results directory. Each subdirectory has a checkpoint named `report.json`. It includes the worker SHA-256, machine details, profile settings, counts per form, and the first failing batch. A mismatch records the encoding, exact seed, input, and both sets of output bits. A form with a finding stops while the remaining forms continue. Exit 0 means every catalog form met the target. Exit 1 indicates at least one mismatch or execution error. Exit 2 indicates unavailable or under-tested forms. A first-probe SIGILL means the instruction could not be exercised in that execution context. A later SIGILL is an error.

Replay using the directory containing the relevant report. On Linux, use the CPU recorded in its `allowed_cpus` field (the example uses CPU 0):

```sh
taskset -c 0 python3 campaign.py --worker ./arm64-hw --output "$HOME/m2-pro-results/capacity-EXAMPLE-cpu0" --replay apple_mul53hi
```

For an individual seed, `./arm64-hw run apple_mul53hi 123 1` performs the comparison. `case NAME SEED` prints only the model and inputs. `list` enumerates the catalog, and `corpus SEED COUNT` exports model-only JSON Lines for offline adapter checks. For single-batch commands read the JSON status. The process exit code is reserved for invocation errors and signals.

## What the report measures

The original campaign used the 407 entries in `catalog.def` and `memory.def`.
The additional integer, vector, scalar FP, overlapping-register and memory encodings live in the
`*-extra.def` catalogs. Pass `--forms-file names.txt` to `campaign.py` to
run an ordered subset, one form name per line. A new subset, profile or
worker requires a fresh output directory so prior failures remain replayable.

On an M5 Pro, setting `ARM64_HW_FP_PROFILE=m5-pro` also seeds FPCR.AHP,
FZ16, EBF, NEP, AH and FIZ. The model enables the corresponding AFP, RPRES and EBF16
features. The native adapter checks the extra control bits read back as
requested before comparing results. Leave the variable unset to replay
the original seed-to-FPCR mapping.

For an independent replay through the public C API, select register-only
form names from `arm64-hw list` and save them in `forms.txt`. From this
directory, capture their native states on the arm64 host, then compare the
two files on any host with a matching `libarchsem` build:

```sh
python3 capi_compare.py capture --worker ./arm64-hw --forms-file forms.txt \
    --cases 8 --observations native.gz --manifest native.json
python3 capi_compare.py compare --library /path/to/libarchsem.dylib \
    --observations native.gz --manifest native.json --report capi-results.json
```

The manifest records the hardware worker hash, host, FP profile and seed
range. The replay verifies the observation hash and runs each case through
both the plain and optimized lifters.

For widening shifts, saturating long multiplies and signed or unsigned byte
dot products, capture a selection of those forms with the same command.
`python3 vector_products.py --manifest native.json --observations native.gz --report lanes.json`
also checks the destination, NZCV and sticky FPSR.QC with independent integer lane arithmetic.

To check every pair of 8-bit values for 38 AdvSIMD operations, run the following
in this directory on an Apple Silicon Mac. Eight saturating operations also
get a separate broadcast case for each pair so each pair's QC flag is observed.

```sh
clang -O2 -dynamiclib native.c -o libbyte.dylib
python3 byte_grid.py capture --native ./libbyte.dylib --observations byte-grid.zip
```

On the model host, run `python3 byte_grid.py replay --library /path/to/libarchsem.dylib --observations byte-grid.zip --report plain.json`.
Add `--optimized` and choose a second report path to exercise the optimized lifter.

For larger runs, retain hardware block hashes and a raw witness per encoding.
The [offline replay instructions](oracle-blocks.md) include the two M5 captures
and commands for checking them after the rental ends.

The `control-flow` and `sequences` directories also exercise Architectura's
public C API. The sequence check compares registers and flags after three
consecutive instructions with the ordinary and optimized lifters. To run it
from this directory on an arm64 Mac with a local C ABI build:

```sh
clang -O2 sequences/native.c sequences/capture.S -o /tmp/arm64-sequences
python3 sequences/check.py inputs | /tmp/arm64-sequences > /tmp/arm64-native.bin
python3 sequences/check.py verify --observations /tmp/arm64-native.bin \
    --library ../../target/debug/libarchsem.dylib --report /tmp/arm64-sequences.json
```

- **Core A64** covers selected W/X arithmetic, shifts, bitfields, conditional operations, CRC, NEON, scalar and vector floating point, and crypto. The native adapter captures X0, both halves of Q0, NZCV and FPSR. Inputs include full-width pseudorandom words, equal operands, single-bit values, integer and MUL53 boundaries, signed zeros, subnormals, infinities and NaNs. Cases vary rounding mode, FZ, DN, carry-in and cumulative exception flags. The output comparison is bitwise.
- **Memory** covers fixed integer loads/stores, sign extension, unaligned ordinary accesses, acquire/release and selected LSE atomics. Each executes inside a private aligned 16-byte arena. The worker compares X0, all 16 bytes, flags and FPSR. CAS inputs exercise successful and failed comparisons. These runs measure single-thread values and side effects.
- **Apple MUL53** covers both halves with unrestricted 64-bit lane inputs, including nonzero bits above bit 52.
- **Apple AFPCR_EL0** compares all four combinations of its two writable bits using a write/read pair when the OS permits access. The native probe restores the original controls. Only the register readback is observed.
- **Apple AMX** covers vector MAC16 with accumulation and two GENLUT forms. The GENLUT probes seed AMX source X0, table Y3 and destination X2. Mode 3 generates indices on the older modeled generations and preserves X2 on the M5 Pro. Mode 11 looks up table values on both. Each sequence uses SET, aligned private loads, a store, and CLR. The worker compares the low 128 bits of the destination. The macOS launcher selects the AMX generation from the chip name. For a direct M5 worker replay, set `ARM64_HW_AMX_GENERATION=5`. Without an override the standalone worker retains its historical M2 profile.
- **Apple PRSV and APFLG** can be tested where the effective control state is independently known. Set `ARM64_HW_PRSV=0|1` and/or `ARM64_HW_APFLG=0|1` before launch to select the corresponding model profile. These settings describe the host. They do not change privileged hardware controls. The baseline uses standard scalar FP and NZCV behavior. A discrepancy on a host with unknown controls warrants a profile check.

The catalog fixes instruction encodings and operand registers. It samples data operands and flags, and has no whole-ISA proof or exhaustive encoding claim. Privileged exceptions and translation, GXF, Apple AFP arithmetic behavior, WKdm, Apple TSO and inter-core ordering, SVE/SME, arbitrary instruction sequences, and other forms absent from the catalogs require separate campaigns. A model execution error is retained as a coverage gap. Record the OS image and any custom kernel configuration alongside results.
