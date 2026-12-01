# archsem-cil

`archsem-cil` is the ECMA-335 (.NET CIL) integration for Architectura. It is
the third virtual-ISA frontend after `archsem-wasm`, and it is built the same
way: the decoder starts from a validated method body rather than a raw byte
stream, normalizes the evaluation stack into stable synthetic registers, and
every instruction semantic is authored in ASEM under `semantics/cil/` and
compiled into checked-in Rust by `archsemc`.

Instruction decoding uses [`fNET`](https://github.com/valeria-org/fNET) 0.1.
The normalizer decodes raw method code with `DecoderOptions::ECMA335`, groups
semantic prefixes, and validates their operands and targets using fNET's
runtime prefix policy, retaining compatibility with redundant `no.` check
bits on typed array operations. Mono extensions are disabled because the lifter authors
standard CIL semantics. Branches and switches retain method-relative offsets;
macro operands and raw float bits come from fNET's typed instruction helpers.

Assembly metadata, method headers, signatures, and exception clauses still use
[`cildec`](https://github.com/valeria-org/cildec). fNET accepts raw IL and does not
parse those structures. Both dependencies are re-exported: `archsem_cil::fnet`
provides the disassembler API, and `archsem_cil::cildec` names metadata types.
`CilInsn::opcode()` returns `fnet::Code`, `CilInsn::prefixes()` returns
`CilPrefixes`, and instruction/prefix failures carry fNET errors in
`CilDecodeError::Decode` and `CilDecodeError::Prefix`.

## Usage

Add `archsem-cil` to your `Cargo.toml` (the `cil` feature is enabled by default):

```toml
[dependencies]
archsem-cil = "0.1"
```

```text
cargo test -p archsem-cil
```

## Status

Phases 0–5 of the plan are in place: manifest, per-method context, the
evaluation-stack normalizer, the semantics of every CIL instruction, and
whole-method CFG lifting with exception regions.

`CilFunction::normalize` runs a worklist abstract interpretation of the type
stack over a method's flat control-flow graph (ECMA-335 III.1.1, III.1.5,
III.1.8), starting from the entry and every exception handler, and rewrites
each reachable instruction so that:

- the stack value at depth `d` is the register `eval-stack[d]` at the width
  its type implies, so join points share one slot identity;
- arguments and locals are registers in their banks unless their address is
  taken (`ldarga`/`ldloca`), in which case every access is routed to frame
  memory at a stable offset;
- the instruction is named by a [`Route`] whose display form is the ASEM
  route name, with concrete widths, mixed-width extensions, folded prefixes,
  and direct-versus-external call targets already decided;
- a `leave` that exits `finally` handlers becomes a chain of `LEAVE_CALL`
  steps, innermost handler first, ending in the jump; the steps are
  synthesized instructions just past the body's code.

Stacks that disagree at a join, overflow `MaxStack`, branch into the middle
of an instruction, or are non-empty at `ret` are rejected with the offending
IL offset. `CilDecoder` serves the normalized instructions to the generic CFG
driver by address, and `lift` runs the route's generated program.

`lift_method_cfg` lifts one method to a complete `archsem-ir` function: it
seeds every handler and filter entry as an additional block (the driver's
`additional_entries`), lifts every instruction, and `attach_unwind_edges`
connects each potentially faulting event inside a protected range to the
clause's handler, innermost clause first, with the declared fault kind where
the event has one. Return addresses live on the stack the manifest's stack
pointer addresses, one slot per activation, so recursion and nested handlers
stay faithful.

The semantics live in `semantics/cil/` in the
[Architectura repository](https://github.com/valeria-org/architectura):

- `scalar.asem` — slot loads and stores with their widening and truncation,
  constants, `dup`/`pop`, every binary numeric and integer operation
  including the partial divisions and overflow-checked forms with their
  exceptions, shifts (an out-of-range count is an unspecified value, as
  III.3.58 says), comparisons including the unordered floating-point forms,
  every `conv.*` including the checked ranges, and `ckfinite`.
- `core.asem` — branches, `switch`, `call`/`callvirt`/`calli`/`newobj`/`jmp`
  with the return-address link and opaque results, `ret` (the value is
  exposed in `CIL_RET`), `throw`/`rethrow`, `leave`, `endfinally`, and
  `endfilter`.
- `object.asem` — `ldind`/`stind`/`ldobj`/`stobj`/`cpobj`/`initobj`, instance
  and static fields, arrays with their null and bounds checks, frame-resident
  slots, `ldstr`/`ldtoken`/`ldftn`/`ldvirtftn`, `box`/`unbox`/`unbox.any`,
  `castclass`/`isinst`, `sizeof`, `localloc`, the typed-reference
  instructions, `arglist`, and `cpblk`/`initblk`. The facts the runtime
  fixes and the image does not — a field's offset, a static's address, an
  array's header layout, a frame's base, an interned string — are
  deterministic opaque functions of their token, so two sites naming the
  same token reach the same place.

The route matrix (widths × extensions × operations, call arities up to 32)
is mechanical, so `tools/gen_asem.py` emits all three
files; the templates in it are the semantic source of truth and the generated
`src/generated/*.rs` are produced by `archsemc` and byte-checked by
`tests/asem_parity.rs`:

```text
python3 archsem-cil/tools/gen_asem.py semantics/cil/scalar.asem semantics/cil/core.asem semantics/cil/object.asem
archsemc build --emit rust --out archsem-cil/src/generated/scalar_programs.rs --write semantics/cil/scalar.asem
archsemc build --emit rust --out archsem-cil/src/generated/core_programs.rs --write semantics/cil/core.asem
archsemc build --emit rust --out archsem-cil/src/generated/object_programs.rs --write semantics/cil/object.asem
```

Every instruction in both fixtures lifts, and every admitted fixture method
lifts to a complete CFG. Three framework gaps surfaced while authoring and
were closed rather than worked around: `fp_binop rem` is the new
floating-point remainder, `switch` is the exact switch terminal (up to 64
cases; larger tables are an opaque indirect jump whose edges the decoder
still supplies), and `load`/`store … volatile [ORDERING]` gives the `_VOL`
routes their acquire and release contracts.

Known coarseness, all reported rather than guessed: a value type on the
evaluation stack is an opaque pointer-width handle whose fields and copies
go through `cil.value.*`; a value type or enum defined in another assembly
is a value type of unknown width; a generic parameter is `Unknown`; `newobj`
on a `TypeRef` pushes `Unknown` because the image cannot say whether the
constructed type is a value type; and a static field access does not model
the type initializer it may trigger.

The test fixtures under `tests/fixtures/` are `cildec`'s own, copied with
their provenance; see the README there.

## State model

`CIL_MANIFEST` declares:

- Two modes, `CIL32` and `CIL64`, selecting the width of `native int`, object
  references, and managed pointers. The image's CLI header only sometimes
  fixes this (`mode_for_image_flags`); otherwise it is a property of the
  runtime and the caller chooses.
- Four register banks: `runtime` (return-address link, stack pointer, and the
  in-flight exception object), `eval-stack` (one synthetic register per
  evaluation-stack depth), `args`, and `locals`. CIL numbers arguments and
  locals separately, so they are separate banks.
- One flat little-endian process memory in which the managed heap, statics,
  and the frame all live, plus a `Code` space in the same alias group for the
  image itself. Aliasing between them is the consumer's concern.
- No condition flags and no privilege model.

## License

Licensed under the MIT License.
