# archsem-evm

`archsem-evm` lifts Ethereum Virtual Machine bytecode — what Solidity, Vyper,
Yul, and Huff compile to — for Architectura. It is the fourth virtual-ISA
frontend after `archsem-wasm` and `archsem-cil`, built the same way: the
decoder analyzes a whole code object before the generic CFG driver sees an
instruction, and every instruction semantic is authored in ASEM under
`semantics/evm/` in the [Architectura repository](https://github.com/valeria-org/architectura)
and compiled into checked-in Rust by `archsemc`.

Disassembly comes from
[`evm-disassembler`](https://github.com/ckoopmann/evm-disassembler),
re-exported as `archsem_evm::evm_disassembler`. Add `archsem-evm` to your
`Cargo.toml` (the `evm` feature is enabled by default):

```toml
[dependencies]
archsem-evm = "0.1"
```

```text
cargo test -p archsem-evm
```

## Usage

```rust,ignore
use archsem_core::ResourceLimits;
use archsem_evm::{lift_code_cfg, EvmCode, EvmFork};

let code = EvmCode::parse_hex("0x6080604052...", EvmFork::default())?;
let lifted = lift_code_cfg(&code, &ResourceLimits::STANDARD)?;
// `lifted.outcome.function` is the complete archsem-ir function;
// `lifted.function` is the normalized code: every jump's targets, the
// unreachable offsets (Solidity's metadata trailer lands there), and
// whether the analysis ran in its precise mode.
```

`EvmFunction::normalize` alone gives the instructions without building IR;
`EvmDecoder` serves them to any `archsem_core::Decoder` consumer and `lift`
runs one instruction's program against any `IrEmitter`.

For a disassembler or front end that only needs the opcode contract, walk
`code.ops()` and use `op.stack_effect()` and `op.required_stack_height()`.
These respect the selected fork and encoded shuffle depth; no normalization
or reachability analysis is required.

For caller-sensitive analysis, `EvmFunction::normalize_with_contexts(&code, &limits)`
returns the same normalized function plus `Option<BlockContexts>`. Look up the
**block leader** by byte offset. Each context gives its entry height in words,
known `(slot from bottom, JUMPDEST offset)` pairs, and the destination set at its
terminal jump, if reached. A finite set can include an invalid destination
(`may_be_invalid`); `Unknown` permits every `JUMPDEST` and `BAD_JUMP`. For
`JUMPI` this describes only the taken edge.

Signatures are facts about abstract stacks, not verified call frames or disjoint
runtime guards. Combine all contexts compatible with the incoming state; if you
cannot establish the context, use `jump_targets()` and retain stack checks.
Entries are computed from the empty stack at code offset 0. Unreachable,
synthetic and static-closure-only leaders have no entries. If the precise pass
exhausts its budget the entire map is `None`, not a partial proof. Ordinary
normalization and CFG lifting do not build the map or change the stack model.

Use `EvmFunction::normalize_with_stack_ssa` instead when a consumer needs
def-use chains. The optional view provides the same `contexts()` plus
`visit_block(leader, entry_height, visitor)`. For example, in `PUSH1 a; DUP1;
ADD`, both `ADD` operands refer to the first push; `DUP1` does not define a
new value. On a normal edge, bind the successor's `StackValue::Entry(i)` to
word `i` of the predecessor's bottom-first exit stack. Two callers can share
a block body without sharing its incoming values or its return targets.

To follow a definition through a join or a loop, use the whole-function view:

```rust
use archsem_evm::{AnalysisLimits, EvmCode, EvmFork, EvmFunction, FunctionStackValue};

// PUSH1 7; JUMPDEST; DUP1; ADD; STOP
let code = EvmCode::parse_hex("60075b800100", EvmFork::default()).unwrap();
let (raw, graph) = EvmFunction::normalize_with_stack_graph(
    &code, &AnalysisLimits::default(), 10_000,
);
if let Some(graph) = graph {
    let entry = graph.blocks()[0].id();
    let add = graph.blocks()[1].instructions().find(|i| i.offset == 4).unwrap();
    let seven = FunctionStackValue::Result { block: entry, offset: 0 };
    assert_eq!(add.inputs, [seven, seven]);
} else {
    // Fall back to the normalized instructions and their conservative CFG.
    assert!(raw.instruction_at(0).is_some());
}
```

Block IDs are `(leader, entry_height)`. `block.entry()` gives bottom-first
definitions; instruction inputs are top-first. Where definitions disagree,
`graph.phi_inputs(value)` identifies the predecessor and value on each incoming
edge, including backedges. Different heights stay separate; signatures at the
same height share conservative successors. The graph models **normal stack
flow**, not exceptional control flow. Retain `raw` for effects and faults.
The third argument bounds projection work independently of `AnalysisLimits`;
either budget can cause the whole graph to be withheld.

## What is modeled

- **The stack** is memory, as on the machine: an internal Solidity function
  runs at whatever stack height its caller had, so depth-indexed registers
  (the WebAssembly and CIL approach) cannot name its operands. Each stack
  operand is `[EVM_SP * 32 + 32k]` in the stack space, and every program
  checks the 1024-word bounds before reading.
- **Jumps** dispatch exactly over the `JUMPDEST`s a sound value-set analysis
  proves the destination can be, and send every other value to a synthetic
  `BAD_JUMP` trap past the end of the code. `JUMPI` falls through on zero.
  The analysis keeps callers of an internal function apart by the return
  addresses on the stack; on every fixture every jump resolves, and a
  destination it cannot narrow still dispatches over every `JUMPDEST`, so
  the CFG is always complete.
- **Arithmetic** is exact at 256 bits: `ADDMOD`/`MULMOD` through 512 bits,
  `EXP` by square-and-multiply, the signed and zero-divisor cases of
  `SDIV`/`SMOD`/`DIV`/`MOD`, shifts past 255, `SIGNEXTEND`, `BYTE`, `CLZ`.
- **Memory** is big-endian and byte-addressed; every access grows `MSIZE`,
  and one that no gas budget could pay for raises `evm.out_of_gas`.
- **Message and block context** (`CALLER`, `CALLVALUE`, `TIMESTAMP`, …) are
  read-only registers.
- **Storage, calls, hashing, logs, and world-state reads** are opaque
  intrinsics whose memory events name the spaces they touch (storage,
  transient storage, call data, return data, the world state), so dataflow
  across them stays honest. Calls update `RETURNDATASIZE`, which makes the
  `RETURNDATACOPY` bounds fault exact.
- **Halting**: `STOP`, `RETURN`, `SELFDESTRUCT` end with `stop halt`;
  `REVERT`, `INVALID`, stack faults, and bad jumps are traps.
- **Forks**: `EvmFork` gates the opcode set from Frontier to Osaka
  (`PUSH0`, `TLOAD`/`TSTORE`/`MCOPY`, `CLZ`, …).

Not modeled, and reported rather than guessed: gas (except unaffordable
memory), the static-call context (the opaques that fault in it say they may
fault), and EOF containers (not deployed; `0xEF00…` lifts as the legacy code
it is).

## Semantics

- `scalar.asem` — arithmetic, comparison, bitwise, and stack shuffling.
- `core.asem` — memory, context registers, halting, and the jump dispatch.
- `external.asem` — the opaque intrinsics and the routes that call them.

Every route, including jump dispatch continuations and external calls, has a
checked `stack evm` declaration. `Route::stack_effect()` exposes that same
declaration to Rust consumers. Use it for **normal stack transport**, not
to infer purity, memory accesses, fault behavior, or the successors of a
terminal. `POP` discards a word without loading it; `DUP` aliases a word;
`SWAP` exchanges two words. A jump continuation can read a popped cell
without consuming it again. Memory and service effects remain ordered in the
executable program, before the stack commit and terminal transfer.

Edit `scalar.asem` directly. The stack template syntax in `semantics/ASEM_SPEC.md`
defines the contract; there is no separate Rust pops/pushes table to update.

For `core.asem` and `external.asem`, edit `tools/gen_asem.py`,
which emits the jump-dispatch arities and opaque declarations:

```text
python3 archsem-evm/tools/gen_asem.py semantics/evm/core.asem semantics/evm/external.asem
archsemc build --emit rust --out archsem-evm/src/generated/scalar_programs.rs --write semantics/evm/scalar.asem
archsemc build --emit rust --out archsem-evm/src/generated/core_programs.rs --write semantics/evm/core.asem
archsemc build --emit rust --out archsem-evm/src/generated/external_programs.rs --write semantics/evm/external.asem
```

`tests/asem_parity.rs` byte-checks the generated modules.

## Tests

- `lift_support` executes lifted instructions concretely through
  `archsem-ref`, including 3162 arithmetic vectors from an independent
  Python oracle (`tools/gen_vectors.py` writes `tests/data/arithmetic.txt`).
- `cfg_support` lifts five mainnet contracts (see `tests/fixtures/README.md`) to complete CFGs,
  and checks the jump analysis differentially: the contracts run from offset
  0 on call data built from their own selectors, and random programs built to
  stress the analysis run under each of its modes; at every jump the lift
  must go exactly where the EVM would.
- `fuzz/fuzz_targets/evm_decode_lift.rs` lifts arbitrary bytes.

## License

Licensed under the MIT License.
