# A raw P-Code export pilot

The [optional Rust emitter](../../architectura/src/pcode) exports one checked
lift at a time. The [fixture generator](src/main.rs) pairs the exported batch
with the concrete reference result on the same initial state. The [headless
driver](Compare.java) executes the batch in Ghidra and also decodes the original
four bytes with Ghidra's AArch64 SLEIGH language. Neither the fixture transport
nor the JVM is used by direct symbolic execution.

## Run

The emitter has no dependency on LLVM, Bitwright, Java or the SLEIGH compiler.
From the repository root, with the Rust toolchain from [CONTRIBUTING.md](../../CONTRIBUTING.md),
run its independent unit tests and inspect its normal dependencies.

```sh
cargo test --locked -p architectura --no-default-features --features pcode --lib pcode::
cargo tree --locked -p architectura --no-default-features --features pcode -e normal
```

For interoperability, use JDK 21, Bash and the unpacked
[Ghidra 12.0.4 PUBLIC release](https://github.com/NationalSecurityAgency/ghidra/releases/tag/Ghidra_12.0.4_build).
The tested archive is `ghidra_12.0.4_PUBLIC_20260303.zip`, SHA-256
`c3b458661d69e26e203d739c0c82d143cc8a4a29d9e571f099c2cf4bda62a120`.
Set `GHIDRA_HOME` to the unpacked directory containing `Ghidra/application.properties`.
Use a trusted installation, since its JARs are on the class path.
Set `JAVA_HOME` if the JDK is outside PATH. The script checks the release
version, compiles Java into a temporary directory, and runs without a project
or display. Rust's release build uses an independent locked workspace.

```sh
experiments/ghidra/run.sh
python3 experiments/ghidra/measure.py > comparison.csv
```

## Contract

1. Construct `PcodeEmitter::new(Language::AARCH64_LE)` for one instruction.
   Optionally call `with_op_limit` to lower the default cap of 65,536 operations.
   Supply it directly to the checked provider. Pure AArch64 branch predicates
   come from the decoder metadata, as illustrated in `emit` in the fixture generator.
2. On lift failure discard the emitter. Otherwise call
   `finish(pc, length, control)` with the returned `SemanticControl`, or
   `finish_effect` for a legacy `ControlEffect`. Values are local to this
   instruction. Control validation and local label resolution happen before
   publication. The first unsupported callback invalidates the batch.
3. Preserve the provider's fidelity and the assumed memory profile separately.
   Export success says the selected callbacks were representable. It does
   not establish full architectural coverage. Reset the unique space per
   instruction. On fallthrough advance by four bytes. Explicit transfers
   supply their own PC, and an injected restartable data abort retains the
   original PC.

The only accepted language is `AARCH64:LE:64:v8A`. The driver checks the
register layout, RAM ID 433, byte addressing, endianness and pointer size
against the installed language. Inputs use exact logical widths from 1 to 64.
A register read snapshots the current value in unique storage. Register writes
apply the parent policy, so a W write normally clears the upper half of X.
A false conditional write also suppresses this clearing. Indexed writes
require a verified in-range selector and guard the entire update for each
bank member. Narrow values are masked and signed operations extend from
the logical sign bit. The emitter requires a statically in-range shift
count because an out-of-range shift is partial in the source vocabulary.

The guest has flat ordinary little-endian data RAM, 64-bit addresses,
no concurrent observer, no pointer checks or address masking, and no MMIO.
The only resolved opaque operation is revision 0 of
[`aarch64.memory.address`](../../architectura/semantics/arm64/memory_address.asem),
restricted to enabled ordinary and literal addresses. The host checks a whole
access for faults before changing RAM. A later faulting access after a register
or memory mutation is rejected to preserve restartability. Predicated loads
and stores use real local control flow with zero as the suppressed load value.
A constant branch operand counts operations from the branch itself. An
external direct destination names a RAM address. These conventions follow the
[raw operation reference](https://ghidra.re/ghidra_docs/languages/html/pcodedescription.html).

Unsupported cases include SP-based address checks, post-indexing, atomics,
ordered or privileged accesses, partial progress, arbitrary traps, choices,
floating-point operations, scalable vectors, unknown user operations, mode
changes and delay slots. The pilot has no high P-Code PHIs or INDIRECT
operations. SLEIGH generation and decompiler injection are outside its scope.

## Differential coverage and transport

The 40 machine cases use 16 independently selected instruction words, two
initial states each, plus injected data aborts on four memory forms. They cover
W/X aliases, arithmetic with NZCV, conditional selection, direct and indirect
branches, calls, return, and byte and doubleword loads and stores. Initial
NZCV values `0110` and `0011` exercise both EQ outcomes and distinguish Z
from each other flag across the pair.

The 16 additional callback cases cover guarded accesses with attempted
faults, guarded and indexed parent writes, a swap, five-bit sign extension
and a load followed by a store. For an indexed write to W3 or W4, the
reference writes only the selected register directly. Both X registers
start with nonzero upper halves so a spurious clear of the unselected
parent is observable. Only machine cases have an independent SLEIGH encoding.

`APC1` is a versioned test format. One file contains a count, base address,
initial 16-byte RAM image and the instruction batches. Each carries the PC,
length, machine bytes (all zero for callbacks), fault injection switch,
initial and expected X0–X30, SP and NZCV, expected PC, data abort indicator,
final memory, ordered access list, and operations. Varnodes carry a space
tag, size in bytes and offset. Control and access integers use big endian
on the wire. The original guest bytes retain their order.

The harness constructs real `PcodeOp` objects. For machine inputs it obtains
a second list from `PseudoInstruction.getPcode(false)`. It runs each list
with fresh state using [PcodeExecutor](https://ghidra.re/ghidra_docs/api/ghidra/pcode/exec/PcodeExecutor.html)
and a 1,024-step limit. It compares all 36 register cells, next PC, fault kind
(no fault or injected data abort), RAM and every attempted access in order,
including its kind, address and size. On disagreement it prints the case,
instruction bytes, injection choice, route and operations and retries with
fresh state. A mismatch or exhausted budget fails the run.

## Measurements and adoption

[results.csv](results.csv) contains five process runs on Linux x86-64 with
Rust 1.100.0 and Temurin 21.0.13.1. Values are mean nanoseconds per batch over
64 repetitions. Rust export includes the checked lift of an already decoded
instruction or a callback sequence. Encoding includes reference data.
Java reads the warmed file and constructs the operations separately from
SLEIGH decoding. Execution includes the bounded loop and access callbacks,
excluding state setup and result comparison. Each JVM warms up with eight
passes and alternates the order of the two machine routes. Synthetic execution
is reported separately. Startup, compilation and the initial file write are
outside these measurements. These small fixtures are sensitive to JVM
compilation, garbage collection and host load.

Across the five runs the median machine execution times were 8.11 µs for
exported operations and 5.98 µs for independent SLEIGH operations. Median
export was 6.53 µs over all 56 batches. These numbers characterize this pilot
only. They provide no evidence of an execution speedup.

Keep the bridge optional. It demonstrates that a consumer can execute the
supported raw batches in Ghidra. A consumer requiring richer memory semantics
would first need a matching guest contract and new differential cases.
