# archsem-capi — archsem for C and C++

A native library (`libarchsem`) with a C ABI, [`include/archsem.h`](include/archsem.h),
and a header-only C++17 wrapper, [`include/archsem.hpp`](include/archsem.hpp). It brings
archsem's lifting, concrete execution, and symbolic execution to C and C++:

- **Lift one instruction** of x86 (64/32/16-bit) or AArch64: its semantics as an ordered
  list of typed RTL nodes (register reads/writes, arithmetic, loads and stores, faults,
  ...), how control leaves it, and what the semantic catalog says about it (row,
  provider, audited fidelity, architecture profiles, the semantic program itself).
- **Discover a CFG** from an entry point in a byte buffer or a callback-backed sparse
  address space, with extra entries, a scope, and resource limits.
- **Lift other code**: EVM bytecode, .NET CIL methods (with their exception handlers)
  from a PE image, and WebAssembly functions from a module.
- **Analyze** lifted code: per-instruction dependency graphs, backward slices,
  semantic-definition and lift-instance fingerprints, and register and memory SSA over
  functions.
- **Execute** x86 and AArch64 code, or any lifted function (EVM, CIL, and Wasm
  included), on a register file + sparse memory with real sub-register aliasing,
  transactional instructions, breakpoints, snapshots, and caller-supplied floating
  point, opaque operations, and unspecified values.
- **Explore symbolically** (`symex` feature, enabled by default; pass `-DARCHSEM_SYMEX=OFF`
  or `--no-default-features` to omit): every path of a lifted function
  with its constraints and final register values as expressions.

Everything comes back as flat, pointer-stable records you can walk without copying.
What the records summarize (full memory contracts, opaque intrinsic descriptors,
choice specifications) stays available exactly, as text (`detail` fields) or as
archsem's checked JSON action record (`archsem_fragment_json`).

`archsem_memory.privilege` exposes the guest permission policy using one
formerly reserved byte; record size and existing non-reserved field offsets are
unchanged. The concrete machine rejects unprivileged or unknown policies because
its sparse byte storage has no guest permission model. Lifted instructions still
retain the policy for consumers that provide one.

## Build

With CMake, from your project:

```cmake
add_subdirectory(path/to/architectura/archsem-capi archsem)
target_link_libraries(my_tool PRIVATE archsem::archsem)
```

This runs Cargo (Rust 1.100 or later must be on `PATH`) and links the static library by
default, including the system libraries the Rust runtime needs. Options:

| Option | Default | Effect |
|-|-|-|
| `ARCHSEM_SHARED` | `OFF` | link `libarchsem.so`/`.dylib`/`archsem.dll` instead |
| `ARCHSEM_SYMEX` | `ON` | build symbolic execution (`-DARCHSEM_SYMEX=OFF` omits `symex`) |
| `ARCHSEM_CARGO_PROFILE` | `release` | Cargo profile |
| `ARCHSEM_CARGO_TARGET_DIR` | build tree | Cargo target directory |
| `ARCHSEM_BUILD_EXAMPLES` | top-level only | examples + `ctest` smoke test |

Without CMake:

```bash
cargo build --release -p archsem-capi
```

```bash
c++ -std=c++17 -I archsem-capi/include my_tool.cpp target/release/libarchsem.a -lpthread -ldl -lm -lrt -lutil
```

## C++ in one screen

```cpp
#include "archsem.hpp"

// Lift.
archsem::Lifter lifter(archsem::Arch::X86_64);           // or AArch64, X86_32, X86_16
archsem::Fragment add = lifter.lift({0x48, 0x01, 0xd8}, 0x401000);  // add rax, rbx
for (archsem::Node node : add.nodes())
    if (node.kind() == archsem::NodeKind::WriteReg) std::cout << node.reg().name() << '\n';
std::cout << add.text() << add.semantics();                // RTL listing, semantic program

// Discover.
archsem::Function fn = lifter.discover(archsem::Image::reader(read_mapped), entry);
for (archsem::Block block : fn.blocks())
    for (archsem::CfgTarget target : block.terminator().targets()) { /* ... */ }

// Execute.
archsem::Machine m(archsem::Arch::X86_64);
m.load(0x1000, code);
m.set("rsp", 0x8000);
m.set_floating_point(archsem::host_floating_point());      // optional
archsem::ExecutionResult r = m.run(lifter, 10000, {return_address});
std::cout << archsem::to_string(r.exit) << " rax=" << m.get("rax") << '\n';

// Explore (ARCHSEM_SYMEX=ON by default).
archsem::SymexOptions options;
options.memory = archsem::SymMemory::Symbolic;
options.registers = {{"rsp", {0x8000}}};
archsem::SymbolicReport report = archsem::symex(fn, options);
for (const archsem_sym_path &path : report.paths())
    std::cout << report.value(path, "rax")->text() << '\n';
```

`lift`, `discover`, `lift_function`, and the machine calls throw `archsem::Error` (with a
`Status`); `try_lift`/`try_discover`/`try_lift_function` return an `archsem::Result`
instead, which is cheaper when sweeping code where unsupported instructions are routine.

Complete programs: [`examples/lift.cpp`](examples/lift.cpp),
[`examples/cfg.cpp`](examples/cfg.cpp), and [`examples/emulate.cpp`](examples/emulate.cpp).
With `ARCHSEM_BUILD_EXAMPLES`, CMake builds them and registers them with `ctest` beside
[`tests/cpp/smoke.cpp`](tests/cpp/smoke.cpp).

## The model

- **Values** are fragment-local SSA ids; `archsem_fragment_value_bits` gives their
  widths. [`archsem.h`](include/archsem.h) documents each node kind's input order.
- **Native AArch64 FP lowering** can use `archsem_fragment_aarch64_native_fp`
  (C++ `fragment.aarch64_native_fp()`) for fixed-width FRINT, FJCVTZS, min/max
  and compare forms. It returns the mnemonic, encoding, input shape and FPCR
  dependency mask. A backend with equivalent guest FP controls can emit the
  complete instruction once, including its cumulative FPSR update and ordered
  traps. The fragment provides the executable reference for other backends.
- **Guarded register writes** use `ARCHSEM_NODE_WRITE_REG_COND` (31), with inputs
  `[value, one-bit predicate]` and the usual register/write-policy fields. A false
  predicate performs no write, including parent clearing. Existing node numbers
  and record layouts are unchanged.
- **Local-monitor clears** use `ARCHSEM_NODE_CLEAR_RESERVATION` (32), with no
  inputs or outputs and `constant` carrying the exact `ReservationId`. ARM64
  `CLREX` targets monitor 0, as its exclusive accesses do. This changes monitor
  state without a byte access or fence. The stock machine returns an execution
  boundary before mutation because it has no monitor adapter.
- **Registers** carry an exact structural identity (`bank`, `role`, `cid`, sub-register
  `offset`) plus an access width, so x86 `AL`/`AH`/`AX`/`EAX`/`RAX` share a `cid` and
  differ in `offset`/`bits`. `name` is for display, and every API that takes a register
  name accepts it back; a frontend's untyped slots (Wasm `local0`, CIL `arg1`) need a
  width, as in `"local0:32"`. On x86-64 a 32-bit GPR write appears
  as a write of the zero-extended 64-bit parent, as the architecture specifies.
  `archsem_arch_registers` (`archsem::RegisterFile`) lists every register view of x86 and
  AArch64 with its storage parent (RAX for `AH`, Q0/V0 for `S0`, ZMM0 for `XMM0`), so a
  consumer can lay out one state field per parent and map any node register into it;
  it also marks the stack pointer, link and zero registers, and the status flags.
- **Details** a node renders as `detail` text are also typed records, by node index:
  intrinsic descriptors (register effects, memory events, faults, control), memory access
  contracts (ordering, atomicity, alignment, guard), choice domains and scopes, fence
  requests, and fault kinds (`archsem_fragment_node_intrinsic`/`_memory`/`_choice`/
  `_fence`/`_fault`).
- **Floating point** that the RTL keeps as named intrinsics (`fp.sqrt.rne`, `fp.cmp.olt`,
  `fp.to_sint.rtz`) is also typed: `archsem_fragment_node_fp` (`FragmentRef::fp`) gives
  the operation, predicate, rounding mode, operand/result formats, signedness, and the
  value holding the raised IEEE exceptions.
- **Control** is data: each fragment ends with its successors' roles, guards, and
  destinations. Pure AArch64 branches (`B`/`B.cond`/`CBZ`/`TBZ`) have no semantic program in
  archsem; this library lowers them from the decoder's exact predicate and target and refuses
  forms it cannot state exactly. x86 near `JMP`/`Jcc` lift through their semantic rows.
- **Fidelity is not negotiable.** An instruction archsem has no admitted semantics for
  fails with `ARCHSEM_STATUS_UNSUPPORTED`; nothing is approximated.
- **CFGs** follow edges inside the scope only; others become direct targets. Blocks are
  not coalesced (usually one instruction each) unless you ask for
  `ARCHSEM_FUNCTION_CANONICALIZE_CFG` (or `ARCHSEM_OPTIMIZE_CANONICALIZE_CFG`), which
  threads empty jumps and merges each block into a sole predecessor that jumps to it.
  Merged blocks disappear and their fragments join the predecessor's; surviving blocks keep
  their ids and start addresses. A CFG with an indirect target is left as is, since any
  block could be re-entered. A `REP` instruction becomes a root block plus a self-looping
  body/latch block.
- **Segmentation** is flat by default. `archsem_lifter_options.segmentation =
  ARCHSEM_SEGMENTATION_ARCHITECTURAL` (C++ `LifterOptions::segmentation`) makes x86
  real-mode, virtual-8086, and 32-bit protected accesses go through the hidden descriptor caches
  with guarded `#GP`/`#SS` limit and attribute checks (IA-32e descriptor loads, gates, and
  `IRETQ` are modeled too). A `TRAP_IF` node that delivers an
  architectural error code names the value carrying it in `error_code`
  (`ARCHSEM_NO_VALUE` otherwise). Descriptor-loading instructions (segment loads,
  descriptor tables, far transfers, interrupt delivery) also carry the modeled-domain
  assumptions their semantics depend on (for example `CR4.CET = CR4.FRED = 0` on far
  transfers) as `ARCHSEM_NODE_REQUIRE` nodes: execution continues only when the
  one-bit input is set. A consumer must never skip one as an unknown kind.
- **Write probes** (`ARCHSEM_NODE_PROBE_WRITE`) state that a store of `memory.data_bits`
  at the address would fault without storing anything: an instruction faults on operand
  bytes it does not write (x86 `FXSAVE`'s reserved area, masked-off `VEXTRACT*` lanes,
  `ENTER`'s final stack top). The node moves no data; a consumer must never skip one as
  an unknown kind (ABI revision 4). A machine admits every probe whose bytes a store
  could map.

### Optimization

`ARCHSEM_LIFTER_OPTIMIZE` runs the typed simplifier and the instruction-local optimizer
over each fragment and, for a complete function, the function passes: expression
forwarding within blocks, register constant propagation (skipped when an indirect jump
leaves the CFG open), constant branch folding, and register dead-code elimination. An
`archsem_optimize_options` record (`archsem::OptimizeOptions`) tunes that per lifter,
per discovery call, or after the fact (`archsem_function_optimize` and
`archsem_fragment_optimize` return optimized copies):

- **Passes**: skip any instruction-local or function pass, and bound the fixed point.
- **Exit liveness** decides which register writes are dead: by default every register the
  function touches is live wherever control leaves it, so no flag write that reaches a
  return is removed. `ARCHSEM_EXIT_LIVENESS_ABI` treats the status flags as dead at
  returns and calls and clobbered by callees; `EXPLICIT`/`EXPLICIT_SLICES` name the live
  registers (by name or structurally), and `PER_EXIT` roots each kind of exit separately
  and describes callees.
- **Fault boundaries**: a load, store, or opaque operation that may fault observes every
  register by default (a handler could read them), so a write before it stays. The
  `ARCHSEM_OPTIMIZE_ASSUME_*_UNOBSERVED` flags drop that assumption. x86 `RET` loads its
  target, so the ABI preset removes dead flags before an x86 return only together with
  `ARCHSEM_OPTIMIZE_ASSUME_MEMORY_FAULT_STATE_UNOBSERVED`.

The default is the conservative choice, and it keeps most x86 status-flag work. On
the 88 exported functions of a distribution `libz.so.1` (8,942 instructions, 122,989
RTL nodes as lifted), the function passes left this many nodes:

| Options | Nodes after the function passes |
| --- | --- |
| default (`ARCHSEM_LIFTER_OPTIMIZE`) | 71,474 |
| `ARCHSEM_EXIT_LIVENESS_ABI` | 71,474 |
| `ARCHSEM_OPTIMIZE_ASSUME_MEMORY_FAULT_STATE_UNOBSERVED` | 49,767 |
| both | 40,513 |

The ABI preset alone changes nothing here because almost every flag write precedes a
load or store that may fault. A consumer that does not observe register state in its
fault handlers (most recompilers and decompilers) should pass both.

```cpp
auto options = archsem::OptimizeOptions::abi().assume_fault_state_unobserved();
archsem::Function lean = function.optimize(options);  // or LifterOptions::optimization
```

### x86 decoder personality

x86 lifters decode like Intel by default. `ARCHSEM_LIFTER_X86_AMD_DECODE`
(C++ `LifterOptions::x86_amd_decode`) selects AMD's decoding where the vendors
disagree: in 64-bit mode AMD honours a `66` prefix on near branches, so
`66 E9 10 00 00 00` at 0x1000 is a 4-byte jump to 0x1014 instead of a 6-byte jump to
0x1016, and `66 C3` pops a 2-byte IP. An AArch64 lifter rejects the flag.

### Concrete execution

A machine aliases registers the way the architecture does (writing `AH` merges into
`RAX`, `EAX` zero-extends into it, a VEX write of `XMM0` zeroes the rest of `ZMM0` while a
legacy SSE write merges, an AArch64 write of `S0` zeroes the rest of `V0`) and tracks
which bits are known: reading a never-written bit stops at `ARCHSEM_EXIT_BOUNDARY`, and
reading unmapped memory stops at `ARCHSEM_EXIT_UNMAPPED` (both can be relaxed to "zero").
Each instruction is a transaction: stopping early leaves no effect, and a fault leaves
exactly the architecturally visible state (for example a `REP` loop's completed
iterations). Architecturally unspecified values resolve to the least permitted value
unless a choice handler picks one. A fault raised with an error code reports it in
`archsem_execution_result.error_code` with `has_error_code` set. An instruction whose
modeled-domain requirement (`ARCHSEM_NODE_REQUIRE`) is false stops at
`ARCHSEM_EXIT_REQUIREMENT` with no effect; `detail` names the requirement.

A machine runs single instructions it decodes itself (x86 and AArch64), or a lifted
function of any platform block by block (`archsem_machine_new_for_function` and
`archsem_machine_run_function`). A function run stops at a return (with the return
address, when the platform has one) and at a call, reporting the callee and the block
to resume at once the caller has played the callee's part. Memory is keyed by address
space, so a frontend's vendor spaces (the EVM stack, Wasm linear memory) are readable
and writable too.

Floating point and opaque operations (`CPUID`, `RDTSC`, system instructions) are the
environment's to answer, as in archsem's reference executor: install handlers, or those
instructions stop at a boundary. A choice handler can likewise pick architecturally
unspecified values (the machine validates them against their permitted domain). The machine resolves MXCSR/FPCR rounding and flush modes
before calling the FP handler. `archsem::host_floating_point()` is a ready-made handler for
IEEE binary32/64 backed by the host FPU; it declines what it cannot answer exactly and
reports IEEE status, so MXCSR's sticky flags come out right.

### Symbolic execution

`archsem_symex_run` explores a lifted function within path, step, and loop budgets.
Initial registers are symbols named after the register; known register values can be
bound (for example a concrete stack pointer). Memory is either absent, a set of known
bytes, or known bytes over symbolic contents (`mem[0x…]`), always at concrete addresses.
The report gives each path's exit, constraints, and final registers over a shared
expression DAG with dense indices (operands first) and text rendering. By default a
path stops at an opaque intrinsic or a call it cannot see into; `HAVOC_INTRINSICS` and
`HAVOC_CALLS` continue past them with fresh symbols for their results (a call also
clobbers memory unless its summary says it cannot write it).

### Memory SSA

`archsem_function_memory_ssa` gives every memory version its definition (entry, a store
or barrier, a call, a phi) and says which version of each class is current at every
access, call, block boundary, and exceptional edge. By default one class covers all of
memory. A partition splits it: a classifier callback names the classes each access
touches, and the analysis trusts it (it records the partition's label rather than
checking alias facts). Calls, fences, and intrinsics touch every class. Where a fault
may leave an unknown subset of an instruction's stores visible, the edge lists them as
optional mutations rather than pretending to one exact version.

## Parity with the Rust API

| Rust capability | C/C++ | Notes |
|-|-|-|
| Decode + checked lift (x86, AArch64) | ✅ | AArch64 pure branches lowered exactly; x86 near branches through semantic rows |
| RTL fragments: nodes, values, control | ✅ | flat records; exact detail as text/JSON |
| Typed floating point (`FpOp`, `FpUnOp`, `FpCmp`, `RoundMode`) | ✅ | per node: kind, op/predicate, rounding, formats, signedness, IEEE status value |
| Opaque descriptors, memory contracts, choices, fences, faults | ✅ | typed per-node records (register effects, events, ordering, guards, domains); `detail` text too |
| Instruction simplification/optimization | ✅ | `ARCHSEM_LIFTER_OPTIMIZE` |
| Register & repeat bit facts (`RegisterBitAnalysis`, `RepeatBitAnalysis`) | ✅ | known bits, unsigned ranges, demanded input bits, opaque register effects (`archsem_bit_analysis`, `archsem_bit_effects`) |
| Decoder extension selection | ✅ | by manifest name |
| Register files (`RegisterFile`, banks, flag model) | ✅ | every view with its storage parent; SP/LR/XZR and status flags marked |
| Semantic catalog introspection | ✅ | row, provider, fidelity, profiles, program listing |
| Reachable CFG discovery (`CfgLiftConfig`) | ✅ | scope, extra entries, limits, callback images |
| CFG canonicalization (`Function::canonicalize_cfg`) | ✅ | jump threading + block coalescing; flag on lifts or optimize options |
| Function-level optimization | ✅ | per-pass toggles, exit liveness (ABI preset, explicit, per exit kind), fault-state assumptions; re-optimize lifted code |
| Action-record JSON (`archsem-record`) | ✅ | per fragment |
| Event/dependency graph, backward slicing | ✅ | node-index based |
| Semantic-definition fingerprints | ✅ | fragments and functions |
| Lift-instance fingerprints | ✅ | key = recorded origin + caller specification and code epoch |
| Register SSA | ✅ | values, phis, per-read/write uses |
| Conservative memory SSA | ✅ | whole-space or caller partition (classifier callback) |
| Concrete reference execution (`archsem-ref`) | ✅ | aliasing machine; FP, opaque, and choice handlers |
| Concrete execution of EVM/CIL/Wasm | ✅ | lifted functions, with call/return exits and address spaces |
| EVM frontend | ✅ | whole code object |
| CIL frontend | ✅ | per method, with exception handlers |
| WebAssembly frontend | ✅ | per function (`archsem_wasm::lift_function_cfg`) |
| Lua/LuaJIT frontend | ✅ | per prototype (`archsem_lua::lift_function_cfg`), including boxed scalar arithmetic, numeric comparisons, loops and explicit object-service rows; native execution still needs runtime bindings |
| Symbolic execution (`architectura::symex`) | ✅ | three memory models; bound initial registers (`ARCHSEM_SYMEX=ON` by default) |
| Symex intrinsic and call policies | ✅ | stop, or havoc with fresh symbols |
| Effect summaries | ➖ | derivable from nodes + dependencies; not wrapped |
| Custom `IrEmitter` backends | ➖ | consume the RTL records instead (same vocabulary) |
| Retained artifacts (normalization lineage) | ➖ | `ARCHSEM_LIFTER_OPTIMIZE` gives the result, not the mappings |
| Concolic execution, proof obligations | ❌ | planned |

## Ownership and threads

`archsem_lifter`, `archsem_fragment` (from `archsem_lift_instruction`),
`archsem_function`, `archsem_machine`, `archsem_cil_module`, `archsem_wasm_module`,
`archsem_lua_module`,
`archsem_register_ssa`, `archsem_memory_ssa`, `archsem_symbolic_report`, and
`archsem_error` are owned by the caller and freed with their `*_free` function. Every
other pointer is borrowed from its owner and valid until the owner is freed (machine
results until the machine next changes). Lifters, fragments, functions, modules, and
reports are immutable, so they can be read from any number of threads, and one lifter
can lift on many threads at once. A machine is single-threaded. Callbacks (image
readers, memory classifiers, FP, opaque, and choice handlers) must not unwind into the
library; the C++ wrapper catches and rethrows their exceptions for you. No Rust panic
crosses the boundary; one surfaces as `ARCHSEM_STATUS_INTERNAL`.

## ABI stability

The header is hand-written and checked: `cargo test -p archsem-capi` compiles a generated
C program against it and compares every constant and every record's size and field
offsets with the Rust definitions, then builds and runs the C++ smoke test and examples
against the freshly built library. `ARCHSEM_ABI_VERSION` changes on any incompatible
change; `archsem_abi_version()` reports what a dynamically loaded library implements, and
`archsem_abi_minor_version()` which compatible additions (`ARCHSEM_ABI_MINOR_VERSION`) it
has. Options records begin with `struct_size`, so a library accepts records from the same,
an older, or a newer header of its ABI version: fields an older header lacks take their
zero default, and fields a newer one adds are ignored. New node, control, terminator, and exit kinds may be added in compatible
releases: treat an unknown kind as unknown, not as an error.

## Licensing

Licensed under the MIT License. All workspace crates and dependencies—including
[`bitwright`](https://crates.io/crates/bitwright)—are MIT-licensed (with `evm-disassembler`
dual-licensed under `MIT OR Apache-2.0`).
