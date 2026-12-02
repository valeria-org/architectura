# Asem language specification

**Asem** ("Architectura Semantics") is the source language for authoring
instruction semantics in Architectura. An `.asem` file is compiled by
`archsem-lang` (driven by the `archsemc` CLI) into the canonical `archsem-core`
`SemProgram` representation.

This document specifies the language as implemented. It is normative for
*syntax*; the *semantics* of the micro-ops an Asem program lowers to are defined
by `archsem-core` (the interpreter and the verifier), which this language targets
but does not redefine.

- **Version:** dialect `asem 1.0`.
- **Status:** the vocabulary here is what the compiler accepts today. Constructs
  not listed are not part of the language.

---

## 1. Design model

```
source ─▶ lex ─▶ parse (AST) ─▶ lower (resolve / typecheck / instantiate)
       ─▶ SemProgramBuilder ─▶ canonical verifier ─▶ emit Rust / .asemc
```

- A program is **lowered to `archsem-core` micro-ops** and then run through the
  authoritative semantic **verifier**. Compilation fails if verification fails;
  a well-typed Asem program that the verifier rejects is a compile error, not a
  runtime one.
- `archsem-core`'s `SemProgram` + verifier remain **normative**. Asem is a
  convenience for authoring them; it adds no semantics of its own beyond
  compile-time instantiation (templates, `static if`, `static for`).
- The compiler emits either checked-in **Rust** (`--emit rust`) or a portable,
  re-verifiable **`.asemc`** package (`--emit asemc`). Both are byte-stable
  functions of the source. The Rust module has one micro-op per line (crates
  declare generated modules `#[rustfmt::skip]`), and every distinct opaque
  intrinsic descriptor is one module-level `const OPAQUE_<n>` (numbered in
  first-use order) that the ops name instead of repeating the literal; the
  programs' values are those of the inline form.

---

## 2. Lexical structure

- **Comments:** line comments `// … <eol>` and block comments `/* … */`.
- **Identifiers:** letters, digits, and `_`, not starting with a digit. Keywords
  are *contextual* — they are lexed as identifiers and recognized by position, so
  a keyword may appear as an ordinary name where the grammar does not expect the
  keyword.
- **Integer literals:** decimal (e.g. `0`, `8`, `64`), optionally negative
  (`-1`), or hexadecimal `0x…` (`0xfffc`, `-0x10`, `_` separators allowed). A
  hex literal of up to 64 bits is its two's-complement `i64`
  (`0xffff_ffff_ffff_ffff` is `-1`). Literals are accepted wherever an integer
  is: meta-expressions, `const`, program value arguments, table values.
- **String literals:** `"…"`, used for decoder routes and fault mnemonics.
- **Punctuation / tokens:** `; , . ( ) { } < > [ ]`, `=`, `<-`, `:`, `..`, `>=`,
  `@`.
- Whitespace is insignificant except as a token separator.

---

## 3. File structure

Every file begins with a language header and a module declaration, followed by
zero or more imports and then zero or more items:

```
language asem 1.0;
module <dotted.name>;

import "<path.asem>";*
<item>*
```

- `language asem 1.0;` — dialect and version. The compiler only understands
  `asem`.
- `module x86.opmask;` — the dotted module path the generated programs belong to.

### Imports

```asem
language asem 1.0;
module arm64.sve_fp;

import "sve_common.asem";          // relative to this file's directory
```

`import "PATH";` makes another file's **declarations** available to this
unit: fragments (splice and hygienic), templates, registers, faults, tables,
opaque intrinsics and atomic events, under their own names. The imported
file's programs, patterns, subprograms, forms and write hooks are **not** compiled by the
importer and generate nothing in its output; the file may well be a full unit
with programs of its own, compiled on its own.

- `PATH` is relative to the directory of the file containing the `import`.
- Imports are transitive: a fragment from `a.asem` that expands a fragment
  `a.asem` imported resolves (fragments, registers and faults resolve at the
  expansion site, so the whole closure shares one namespace). Each file is
  loaded once however many paths reach it.
- A name declared by two files of the unit (or by an imported file and the
  importer) is a collision error, exactly like a duplicate within one file;
  there is no shadowing. An import cycle is an error.
- Every imported file is parsed and checked as Asem (header and dialect).
  Diagnostics inside an imported file name that file.
- Compiler API: `archsem_lang::compile_with_loader(name, source, registers,
  loader)` resolves imports through a `SourceLoader` — `FileLoader::new(name,
  path)` on disk (what `archsemc`, the drift tests and the LSP use), or a
  `HashMap<String, String>` of in-memory sources. `compile`/`compile_with`
  have no loader and reject `import`.

### Items

| Item | Form |
|-|-|
| Template | `template NAME<TypeParams>(ValueParams) [stack evm …] { <stmt>* }` |
| Fragment | `fragment NAME { <stmt>* }` |
| Pattern | `pattern NAME [@revision(n)] { <stmt>* }` |
| Program | `program SYM route "ROUTE" [compound(..)] = TEMPLATE<TypeArgs>(ValueArgs);` |
| Form | `form NAME for SEMANTIC { <form-field>* }` |
| Register | `register NAME = KIND <cid> [arch <n>] [count <n>];` |
| Table | `table NAME : bits<W> = { v0, v1, … };` |
| Fault | `fault NAME = "MNEMONIC" trigger TRIGGER class CLASS;` |
| Write hook | `write_hook NAME on register BANK max_bits N { … }` (§3, *Write hooks*) |

- A **fragment** is a named statement block spliced verbatim at each `expand`
  site. It is not a program and produces none.

  A `template` is a whole program, so a statement *sequence* reused across
  programs had no way to be written once. A fragment is that: `expand NAME;`
  lowers exactly as if its statements had been typed at the expansion point.

  A fragment without a parameter list is a *splice*. Its free names resolve in
  the **caller's** scope, so the interface is simply which names it reads, and
  ordinary name resolution enforces it: expanding where one of them is unbound
  is the same error as any other unbound name. Names the fragment itself *binds*
  must not already exist at the splice point. Re-binding is a deliberate feature
  elsewhere (it reuses the slot in place), but a splice cannot know what its
  caller has bound, so that case is a compile error rather than a silent
  overwrite.

  A fragment *with* a parameter list (it may be empty) is **hygienic**:

  ```asem
  fragment lane_body(acc: inout bits<64>, src: bits<64>, n: const, k: fault, r: reg, op: binop) -> (out) {
      let t @slot(34) = binop op(acc, src) : bits<64>;   // private to this expansion
      let acc = binop add(acc, t) : bits<64>;            // updates the caller's binding in place
      let out = binop xor(t, src) : bits<64>;
  }
  expand lane_body(inout acc1, a1, add(elem_bits, 1), GP, ST0, xor) -> (out1 @slot(112));
  ```

  - `bits<W>` is a read-only caller value alias. The compiler must prove the
    caller binding has width `W`, which can refer to the fragment's meta
    parameters. `inout bits<W>` allows rebinding that slot without copying
    it, must retain its width, and requires `inout NAME` at the call site.
    An `inout` slot cannot alias another value argument or output of that call.
    Untyped `value` parameters keep their in-place alias behavior; use them
    for deliberately polymorphic or width-changing fragments. `array` is a
    caller value array (§5.2), passed by bare name: `z[k]` in the body
    is the caller's element `ARG[k]`.
  - Other parameter kinds include `const` or `width` (any
    meta-expression, usable in `bits<>`, `const`, meta calls and as a
    compile-time `static if n` nonzero test), `pred` (a static predicate flag
    name such as `is_vector`, an enclosing `pred` parameter, or a constant;
    `static if p` in the body emits that `StaticIf` or picks the arm for a
    constant), `fault`, `reg`, `binop`, `unop`.
  - `-> (outs)` declares output names. `expand f(args) -> (names)` binds each
    to a caller name: a fresh slot, the caller-side `@slot(n)` pin, or in place
    when that name is already bound. An output the body never binds is an error.
  - Every other value name the body binds is **local to one expansion**: it is
    invisible afterwards, and its slot is released when the expansion ends, so
    the fragment can be expanded any number of times in one scope and a second
    expansion allocates (or re-pins with the same `@slot(n)`) the same slots.
    `fragment f(..) -> (..) @retain_slots { … }` keeps the names private but
    leaves their slots claimed after each expansion, so the caller allocates
    exactly as if the body had been written inline (sharing one value graph
    between a pattern and other programs without changing either's slots).
    A value name that is neither a parameter, an output nor a local is an
    unknown-value error.
  - Only value names are hygienic. Meta names (template parameters, the
    caller's `static for` variable, builtins), registers, faults and opaque
    intrinsics resolve as at the call site. Fragments may expand fragments.

  A fragment has no terminal; the caller still owns its `finish`.

- A **pattern** is a complete, non-parameterized program authored inline; it
  compiles to one program whose symbol and route are the pattern name.
- A **template** is a parameterized program body; it produces no program on its
  own and must be instantiated by a `program` item. Both parameter lists are
  optional: `template t() { … }`, `template t<Op: binop>() { … }`, and
  `template t(w: width) { … }` are all valid.
- A **program** instantiates a template, binding its parameters and giving the
  result a symbol and a decoder `route`. The type-argument list is optional and
  may be omitted (`t(8)`), empty (`t<>(8)`), or supplied (`t<and>(8)`).
- A **form** declares one allowable machine-code realization of a routed semantic
  program or pattern in the same Asem unit. It does not add or alter micro-op
  behaviour: it is the checked data consumed by decoder admission and by
  lowering/code-generation clients.

#### Machine-code forms

Forms keep architectural semantics and encoding legality distinct. A semantic
program answers what the instruction does; a form answers which explicit
operand shape, execution modes, and feature/family conditions can realize that
behaviour. The `decoder` field is a **symbolic** architecture-adapter identity
(for x86, an iced `Code` spelling such as `Mov_rm64_r64`), never a decoder enum
discriminant.

```asem
form MOV_R32_RM32 for move {
    decoder "Mov_r32_rm32";
    family legacy;
    modes(64);
    lowering copy;
    operand 0 write reg gpr : bits<32> parent bits<64> zero_extend;
    operand 1 read rm gpr : bits<32>;
}

form MOVSX_R64_RM8 for load_extend {
    decoder "Movsx_r64_rm8";
    family legacy;
    modes(64);
    lowering copy;
    operand 0 write reg gpr : bits<64>;
    operand 1 read rm gpr : bits<8> value sign_extend to bits<64>;
}
```

Each form requires exactly one `decoder`, `family`, and `modes(...)` field.
`features(...)` and `lowering NAME` are optional. `features` names the required
architecture feature spellings; `lowering` is a target-neutral intent label
(for example, `copy` or `alu_add`) rather than a request to synthesize an
instruction. A decoder identity is deliberately **not** unique: one iced
`Code` can have distinct ordinary and `LOCK`-qualified semantic realizations.
Consumers query all forms for a decoder identity, then apply the form's prefix
and decorator contracts.

Operands are declared in source order and their indices must be contiguous from
zero. Their grammar is:

```text
operand INDEX ACCESS KIND REGISTER_CLASS : bits<RAW>
    [value identity|zero_extend|sign_extend|truncate to bits<VALUE>]
    [parent bits<PARENT> preserve|zero_extend|sign_extend];
```

`KIND` is `reg`, `mem`, `rm`, `imm`, `rel`, or `address`; `REGISTER_CLASS` is
`any`, `gpr`, `vector`, `mask`, `mmx`, `x87`, `fp`, `tile`, `system`, or
`segment`; and
`ACCESS` is `read`, `write`, `read_write`, `address`, or `predicate`.

`value …` is the conversion of an encoded raw input to the value the semantic
program observes. A sign- or zero-extension must strictly widen; a truncation
must strictly narrow; omitted `value` is same-width `identity`. It is therefore
the field for, for example, `MOVSX r64, r/m8` or a sign-extended immediate.
The semantic program must still explicitly model that conversion — form metadata
is an admission contract, not an implicit micro-op.

`parent …` is intentionally a different contract: it describes what a writable
register slice does to a larger architectural parent. For example an x86 32-bit
GPR write uses `parent bits<64> zero_extend`; an x86 8- or 16-bit GPR write
normally uses `preserve`. It applies only to a writable operand capable of being
a register. Separating these contracts prevents confusing source sign-extension
with an x86 subregister write's zeroing behaviour.

#### Decorators, prefixes, and non-explicit state

The following optional fields complete a form when explicit operands alone are
not enough to admit an encoding:

```asem
form VADDPS_ZMM for vector_fp_add {
    decoder "EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32";
    family evex;
    modes(64);
    features(AVX512F);
    operand 0 write reg vector : bits<512>;
    operand 1 read reg vector : bits<512>;
    operand 2 read rm vector : bits<512>;
    mask operand 0 : bits<64> optional zeroing optional;
    sae optional;
    rounding(nearest, down, up, zero);
    implicit "MXCSR" state read_write;
}

form LOCK_ADD for atomic_add {
    decoder "Add_rm64_r64";
    family legacy;
    modes(64);
    operand 0 read_write mem any : bits<64>;
    operand 1 read reg gpr : bits<64>;
    prefix lock required;
}

form VGATHERDPS for gather {
    decoder "EVEX_Vgatherdps_zmm_k1_vm32z";
    family evex;
    modes(64);
    operand 0 write reg vector : bits<512>;
    operand 1 read mem any : bits<32>;
    vsib operand 1 index bits<32> vector bits<512>;
    implicit "K1" reg read_write mask : bits<64>;
}
```

- `mask operand N : bits<W> [AVAILABILITY] zeroing AVAILABILITY;` states that
  an encoded mask register predicates writable destination operand `N`. The
  first availability independently governs `{k}` and defaults to `optional`
  for the concise spelling; `zeroing` governs `{z}`. Both use `forbidden`,
  `optional`, or `required`; the semantic program still owns merge/zero effects.
  `optional` is the right default because `k0` names the unmasked realization
  and is a legal encoding wherever EVEX masking is supported at all. Spell
  `required` explicitly on the few forms whose mask is architecturally
  mandatory — an EVEX gather or scatter, where `k` must be non-zero.
- `sae AVAILABILITY;` admits a standalone suppress-all-exceptions decorator.
  `rounding(nearest, down, up, zero);` lists supported embedded-rounding modes;
  embedded rounding intrinsically carries its own SAE behavior and is separate
  from standalone `sae`.
- `prefix lock|rep|repne AVAILABILITY;` records the exact prefix contract.
  This permits a normal and a LOCK-routed form to share decoder identity without
  conflating their semantic programs. A form cannot require both `rep` and
  `repne`.
- `fixed operand N "REGISTER";` pins an explicit register-capable operand to an
  architecture-local symbolic register such as `ST0`, `RAX`, or `CL`.
- `implicit "ROLE" reg|flag|state|memory ACCESS [REGISTER_CLASS] [: bits<W>];`
  declares non-explicit architectural state. A `reg` implicit requires a class;
  `state` is allowed to omit a width for objects such as a VMCS/VMCB.
- `vsib operand N index bits<I> vector bits<V>;` marks memory-capable operand
  `N` as vector-scaled-index addressing. It records both index-lane width and
  full vector-index width, distinguishing gather/scatter from ordinary SIB.
- `evex_b broadcast operand N bits<E> AVAILABILITY;`, `evex_b rounding
  AVAILABILITY;`, and `evex_b sae AVAILABILITY;` make the exact interpretation
  of EVEX.b explicit. Broadcast is not interchangeable with rounding or SAE.
  `evex_b broadcast operand N bits<E> register rounding|sae AVAILABILITY;`
  declares a form whose one decoder identity uses EVEX.b both ways: broadcast
  when operand `N` is memory, embedded rounding (needs `rounding(...)`) or SAE
  (needs `sae`) when every operand is a register — the 512-bit `{er}`/`{sae}`
  FP forms. A `mask` may predicate a read-only VSIB memory operand (the
  AVX512PF prefetches' `{k1}` lane selection) when `{z}` is `forbidden`.
- `immediate operand N bits|signed|unsigned priority P;` records the immediate
  domain (whose range follows its encoded width) and ranking among otherwise
  legal immediate encodings. Lower values win.
- `upper_lanes operand N parent bits<W> preserve|zero|undefined;` records AVX
  destination-parent behavior beyond the explicit vector width. `alternative
  operand N KIND CLASS : bits<W>;` supplies an exact physical realization when
  the shared decoder identity has different register and memory widths.
- `memory operand N ACCESS FAULT ALIAS ATOMICITY;` and `memory implicit "ROLE"
  ...;` are transformation-legality contracts. `FAULT` is `may_fault`,
  `suppressible`, or `no_fault`; `ALIAS` is `may_alias`, `no_alias`, or
  `volatile`; `ATOMICITY` is `nonatomic`, `atomic`, or `locked`.
- `address operand N memory|relative|rip_relative|absolute|moffs|far
  sizes(16, 32, 64) override AVAILABILITY [displacement bits<D>];` carries
  address-size override admission and exact relative/address-kind data.
- `mvex operand N [convert(CONVERSION bits<W>, ...)] [swizzle(SWIZZLE, ...)];`
  and `mvex eviction_hint optional|ignored|opcode 0|opcode 1;` state a Knights
  Corner form's MVEX decorations. `convert` lists the `MVEX.SSS` memory
  conversions operand `N` admits as memory — `none`, `broadcast_1`,
  `broadcast_4`, `float16`, `uint8`, `sint8`, `uint16`, `sint16`: the load
  up-conversion or broadcast on a source, the store down-conversion on a
  destination — each with the exact width of the memory access it performs.
  `swizzle` lists the `MVEX.EH = 0` register swizzles it admits as a register
  (`dcba` is identity; then `cdab`, `badc`, `dacb`, `aaaa`, `bbbb`, `cccc`,
  `dddd`). A list is present exactly when the operand has that realization; a
  broadcast needs a read-only memory source, and a swizzle a read-only register
  source; no conversion may be wider than the memory realization (the operand
  width, or its `alternative` memory width). `eviction_hint` says what
  `MVEX.EH` means on memory: `optional` (the non-temporal hint, both values
  admitted), `ignored` (both values decode alike, no hint), or `opcode B` (a
  fixed opcode bit). Every `mvex operand` needs exactly one `eviction_hint`.
  Register-form `EH = 1` rounding/SAE stays in `rounding(...)`/`sae`.

These details are emitted in an additive extension catalog keyed by base form
name and travel in `.asemc` packages with the base form. This leaves existing
base-only generated catalogs source-compatible while allowing consumers to
require the richer contract when needed. MVEX contracts are emitted in their
own `FORM_MVEX_CATALOG` (with `form_mvex_for(name)`), only by units that
declare one, so no other generated module changes.

#### Compound phases

A non-delay compound instruction can declare its ordered phases in the body:

```asem
template call_indirect64() {
    phase operation 0 {
        let target = read operand 0 : bits<64>;
        let link = const next_addr : bits<64>;
        let sp = read reg stack_pointer : bits<64>;
        let slot_bytes = const 8 : bits<64>;
        let new_sp = binop sub(sp, slot_bytes) : bits<64>;
    }
    phase memory 0 {
        store(new_sp, link);
    }
    phase completion {
        write reg stack_pointer <- new_sp : bits<64>;
        call indirect(target) link link timing before_transfer;
    }
}
program CALL route "CALL" = call_indirect64();
```

`phase` blocks must be top-level and cover the whole body. They share the
body's value bindings and each must emit at least one op. `completion` is
last. A phase is an ordered member, **not** a `commit` or a change to fault
visibility. The same typed compound metadata is verified and retained in
memory, generated Rust, and `.asemc`.

Existing numeric `compound(ROLE = FIRST .. LAST, …)` clauses also work.
Their inclusive top-level op ranges must partition the program. A program
cannot mix the two spellings.

#### Write hooks

A `write_hook` is not a program: it is a dispatch-time **program transformer**
that brackets every write to a member of a register bank, applied by the
architecture to whichever program a decoded instruction selects. ARM64 uses
one for the AdvSIMD V registers, whose writes must also settle the overlapping
scalable Z storage above bit 127 (zeroed up to the current vector length, or
preserved by a constrained-unpredictable choice).

```asem
register V = physical 256 arch 1 count 32;

write_hook vector_overlap on register V max_bits 128 {
    identity "aarch64.simd.{mnemonic}.overlap.{hash}";
    list_spill @slot(9) count 4;
    prologue {
        opaque (extent) = write_extent() : bits<16>;
        let zero_upper = choose constrained_unpredictable scope instruction_execution key 0x5356455a4552_4f55 : bits<1>;
    }
    before_write(target) {
        let saved = read decoded operand target parent bits<2048> zero_extend;
    }
    after_write(target, guard) {
        let low = read decoded operand target parent bits<128> preserve;
        let merged = const 0 : bits<2048>;
        let merged = vec_insert(merged, low, 0);
        let zero @slot(8) = const 0 : bits<128>;
        static for part in {1 .. 16} {
            let offset = const lit(mul(part, 128)) : bits<16>;
            let inside = cmp ult(offset, extent);
            let inside = binop or(inside, zero_upper) : bits<1>;
            let upper = vec_extract(saved, part) : bits<128>;
            let upper = select(inside, zero, upper);
            let merged = vec_insert(merged, upper, part);
        }
        when guard {
            write decoded operand target <- merged : bits<2048> parent bits<2048> zero_extend;
        }
    }
}
```

- **Class.** `BANK` is a `register … count N;` bank; a register is a member
  when its architecture and `cid` fall in the bank (offset and role are
  ignored). An instruction is hooked only if some decoded operand (a register
  or a member of a register list) is a member and none is wider than
  `max_bits`; a program that writes no member is left as it is.
- **Clauses**, in any order, each at most once: `identity` and the two write
  blocks are required, `prologue` and `list_spill` optional. The blocks are
  statement lists without a terminal, lowered exactly as written (no hoisting,
  no dead-value check) into one shared scope and one **hook-relative** slot
  space: hook slot `k` becomes `n_slots + k` of the program it is applied to,
  which grows by the hook's slot count (its highest bound slot + 1, or the end
  of the spill area if larger). Prologue names are visible to both write
  blocks, `before_write` names to `after_write`.
- **Vocabulary.** Hook blocks may use `let` of `const`, `binop`, `unop`,
  `cmp`, `zext`/`sext`/`trunc`, `snapshot`, `select`, `vec_extract`,
  `vec_insert`, `choose`, `read reg`/`read decoded operand`, `opaque`, plus
  `write reg`/`write decoded operand` (also under `when`) and compile-time
  `static if`/set `static for`. Anything else is a compile error.
- **`target`** (the parameter of `before_write`/`after_write`) is the written
  register, usable only as `decoded operand target parent bits<P> EXT`. At a
  write to decoded operand `k` it is `DecodedOperand { k, P, EXT }`; at a write
  to a named member it is that register at offset 0 (the parent clause is then
  irrelevant); at an indexed bank write it is the original reference.
- **`guard`** (the second `after_write` parameter) is the original write's
  condition, usable only as `when guard { write … }`: for a `WriteRegCond`
  site that write is guarded by the same condition, for an unconditional site
  it is a plain write.
- **Write sites.** `write operand` to a member register operand, register
  writes (named, decoded, or indexed bank; guarded or not) to a member, and
  `vector_table_lookup` into a member register operand. Each becomes
  `before_write`, the original op, `after_write`; `static if` arms and
  `static for` bodies are rewritten recursively. With `list_spill @slot(S)
  count C`, a `structured_load` whose list holds members is a site for each of
  them (up to `C`; a longer list leaves the program unhooked): `before_write`
  runs per register with its single bound value placed at slot `S + i`, then
  the load, then per register `snapshot` of that slot back into the bound
  slot followed by an unguarded `after_write`. `before_write` must then bind
  exactly one value of constant width. Without `list_spill` structured loads
  are not sites.
- **Result.** The original revision is kept, compound phase boundaries are
  remapped onto the rewritten top-level ops, and the identity is the
  `identity` pattern with `{mnemonic}` replaced by the lower-cased mnemonic
  and `{hash}` by the 16-digit FNV-1a/64 hash of the program's canonical
  encoding.

The Rust emitter renders `pub static NAME_UPPER: archsem_core::WriteHookRef`
and `pub fn NAME(original, insn, mnemonic) -> Option<&'static SemProgram>`,
which calls `archsem_core::apply_write_hook` (cached per hook, program,
mnemonic and member-operand shape); `.asemc` packages carry the hook in
`write_hooks` (`package::load_write_hooks`).

---

## 4. Parameters, types, and meta-expressions

### Template parameters

- **Type parameters** `<Name: kind>` where `kind` is `binop` or `unop` (an
  operator name, §7), `cmp` (an integer comparison, `cmp Name(a, b)`),
  `fp_binop` / `fp_unop` (`fp_binop Name(a, b)`, `fp_unop Name(a)`), `opaque`
  (a declared opaque intrinsic, `opaque (r) = Name(a) : bits<W>`), `round` (a
  static rounding mode, `round(static Name)`), or `signedness` (`signed` /
  `unsigned`, e.g. `fp_to_int_ex Name(a)`). The argument is checked against
  the kind at instantiation and substituted at each use:
  `program FCVTZU route "FCVTZU" = cvt<zero, unsigned>();`. Hygienic fragment
  parameters accept the same kinds (`fragment f(h: cmp) { … }`).
- **Value parameters** `(name: width)`. A value argument is an integer literal
  bound as a compile-time width.

### EVM operand-stack templates

```asem
template binary<Op: binop>() stack evm (a, b) -> (r) {
    let r = binop Op(a, b) : bits<256>;
}
template dup() stack evm peek(value) -> (value) {}
```

The signature is **top first**. In `(a, b) -> (r)`, both inputs are
consumed and one 256-bit result is produced. `-> ()` produces none.
`peek(x) -> (x)` consumes nothing and appends the **same value** at the
top. Its decoder supplies the indexed source cell, result cell and a
one-based depth immediate; this is one template for `DUP1` through `DUP16`.
`swap()` exchanges the top word with a decoder-selected deeper word (depth
in operand 2); the body is empty. An input `_` consumes a word and checks
its depth **without reading it**. This is distinct from an unused named input.

The EVM profile uses a 64-bit word count (`EVM_SP`), 256-bit cells and a
1024-word limit. It generates the necessary underflow and overflow checks
before any cell read, binds the inputs, executes the body in source order,
writes any result, adjusts `EVM_SP` if needed, then executes the terminal
(fallthrough by default).
A body fault therefore skips the implicit commit; effects already performed
by the body are **not** rolled back by this syntax. Non-stack effects such
as `MSTORE`'s data-memory write belong in the body.

Stack bodies may compute scalar values, use checked static loops, access
ordinary memory and non-stack registers, and invoke declared fallthrough
opaque services whose contracts cannot touch the operand stack or SP.
Guarded body faults occur before commit. An explicit final `jump`, `branch`,
`switch`, `stop` or `trap` occurs **after** commit: a `REVERT` terminal and
an out-of-gas body fault do not see the same stack height.

For ordinary signatures, a literal `read operand N` beyond the input and
result cells reads a decoder-supplied operand (e.g. PUSH data or jump table
entries). It cannot reread a declared stack cell. The decoder still owns
the layout of these trailing operands. Stack bodies cannot write SP directly
or mutate it through an alias. The stack clause precedes template annotations.

The compiler emits a `stack_effects::<SYMBOL>` constant alongside annotated
Rust programs. This describes normal operand transport, not purity, gas
cost, or permission to elide faults. `.asemc` carries the lowered executable
program, not the separate Rust analysis constant.

### Widths and `bits< >`

Every value has a bit width, written `: bits<M>` where `M` is a
**meta-expression**. Meta-expressions are evaluated at compile time to an
`archsem-core` `ImmExpr` (a literal or a symbolic, decoder-derived width).

- **Literals:** `bits<8>`, `bits<64>`.
- **Template width parameters:** `bits<w>` (a bound value parameter).
- **Loop variable:** the variable of a numeric `static for` resolves to the lane
  index; a set `static for` binds it to each member's constant. Inside a nested
  numeric `static for`, an enclosing loop's variable resolves to that loop's
  lane (`ImmExpr::OuterLane(k)`, `k` loops out; see §8).
- **Symbolic width leaves:** `dst_width`, `dst_width_x2`, `half_dst`,
  `addr_width`, `stack_width`, `elem_bits`, `lane_count`, `entry_narrow_bits`,
  `insn_addr`, `next_addr`, `lane`, `operand_width`, `embedded_rounding`,
  `insn_word`, `guest_addr_width`, `x86_fpu_opcode`.
- **`insn_word`** is the raw 32-bit instruction word (the first four encoding
  bytes, little-endian); **`x86_fpu_opcode`** is the x87 FOP, `((escape & 7) <<
  8) | modrm` after legacy (and, in 64-bit mode, REX) prefixes. On a view that
  retains no encoding, the lift reads the instruction's bytes from the code
  image (`LiftCtx::image`); without a readable image it is rejected.
  **`guest_addr_width`** is the width of a guest linear data address in the
  lift (`LiftCtx::guest_address_bits`: the mode's address width, widened to 32
  in modes with segmentation semantics).
- **`embedded_rounding`** is the instruction's embedded static-rounding
  decorator (`{rn-sae}`…) as a selector: `0` nearest-even, `1` toward −∞, `2`
  toward +∞, `3` toward zero, and `4` when no decorator is present (the dynamic
  control register rounds). FP statements take the decorator through
  `round(embedded)`; `const embedded_rounding : bits<8>` exists to hand it to an
  opaque intrinsic, whose descriptor declares that input `rounding_control`
  (`inputs: (value, value, rounding_control);`). Read it only under
  `static if has_embedded_rounding` unless the `4` fallback is what you want.
- **Operand-indexed builtins** `name(n)` (n = an operand index; any
  meta-expression folding to a constant — a literal, a template value or
  fragment `const` parameter, a set-`for` constant, `add(p, 1)`):
  `operand_width`, `imm_of_operand`, `operand_reg_num`, `mem_scale`, `mem_disp`,
  `operand_lane`, `operand_lane_bits`, `operand_shift`,
  `operand_register_shift_amount`, `operand_register_extend_amount` (the
  amount of a shifted-/extended-register modifier, `0` without one), and
  `mem_segment` (memory operand `n`'s segment, `0`=ES … `5`=GS, DS by default).
  The static predicate `operand_imm_bit(n, bit)` accepts the same constant
  operand index (`0..=255`); `bit` remains a literal (`0..=65535`).
- **Arithmetic builtins:** `add(a,b)`, `sub(a,b)`, `mul(a,b)`, `shl(a,b)`,
  `shr(a,b)`, `and(a,b)`, `xor(a,b)`, `div(a,b)`.
- **Comparison builtins:** `eq(a,b)`, `ne(a,b)`, `lt(a,b)`, `le(a,b)`,
  `gt(a,b)`, `ge(a,b)` are `1` when the signed comparison holds and `0`
  otherwise. Both arguments must fold to compile-time constants (there is no
  symbolic comparison); combine them with `and`/`xor` (`and(ge(n, 1), le(n, 2))`).
- **Unary builtin:** `mask(x)` (the low-`x`-bits mask).
- **`lit(x)`** folds every all-literal subtree of `x` to one literal:
  `lit(div(2048, shl(8, size)))` is `Lit(128)` for `size = 1`, and
  `lit(mul(lane, shl(1, size)))` is `Mul(Lane, Lit(2))`. Without `lit` the
  expression is kept as written (the generated tables stay unchanged).
- **Table elements:** `NAME[k]` (sugar for `table_at(NAME, k)`) is element `k`
  of a source `table`, `k` a compile-time constant (bounds-checked).

Meta-expressions nest: `bits<mul(elem_bits, lane_count)>`, `const sub(dst_width, 1)`.

---

## 5. Statements

A body is a sequence of statements ending in a terminal (`finish` or an
unconditional `fault`). Statements execute in order; each `let` introduces a
value bound to a fresh slot (see §8).

| Statement | Meaning |
|-|-|
| `let NAME = <rvalue>;` | Bind a value. Re-binding an existing name updates it **in place** (reuses its slot). |
| `write operand N <- V;` | Write value `V` to operand `N`. |
| `write reg NAME <- V : bits<W>;` | Write `V` to named/declared register `NAME`. |
| `write flag NAME <- V;` | Write the one-bit `V` to flag `NAME`. |
| `store(ADDR, V);` | Store `V` to memory at `ADDR`. |
| `probe_write(ADDR) : bits<W>;` / `probe_write(ADDR, C) : bits<W>;` | Write-permission probe: fault exactly as a `W`-bit store to `ADDR` would, without transferring data or changing memory. With the one-bit `C` it is performed (and can fault) only when `C` is set. Used where a whole operand faults although some of its bytes are not written (E##NF masked memory destinations, unwritten FXSAVE/FNSTENV image bytes, ENTER's final stack top). |
| `emit_flags RULE(result: R, a: X, b: Y) : bits<W>;` | Drive the flag engine. `RULE` ∈ `entry`, `logic`, `add`, `sub`, `adc`, `sbb`. |
| `flags [over(…)] [when C] [covers G] { FLAG <- E; … }` | Declare one symbolic expression per status flag (see §5.1). |
| `static if PRED { … } else { … }` | Compile-time branch (see §6). The `else` arm is optional. |
| `static for I in 0 .. COUNT { … }` | Compile-time bounded loop → runtime `Unroll`; `I` is the lane index. |
| `static for X in { A, B, C } { … }` | Compile-time expansion; the body is emitted once per member with `X` bound to that constant. A member `A .. B` stands for every constant `A, …, B - 1` (`{0 .. 256}`, `{0 .. 4, 7}`); set loops nest and may contain a numeric `static for`. |
| `structured_load(list: operand L, mem: operand M, interleave: B, replicate: B);` | NEON `LD1`–`LD4`/`LD1R`–`LD4R` over register-list operand `L` and memory operand `M` (`MicroOpRef::StructuredLoad`); allocates no slot. |
| `structured_store(list: operand L, mem: operand M, interleave: B);` | NEON `ST1`–`ST4` (`MicroOpRef::StructuredStore`). |
| `fault NAME when C code V;` | Guarded fault carrying the 32-bit error code `V` (`TrapIfCode`). |
| `require C "reason";` | Continue only if `C` holds; otherwise stop as unsupported (`Require`). Rejected under `when`. |
| `store linear(A, V);` / `store_cond linear(A, V, C);` | Store to an untranslated linear address (`StoreLinear`). |
| `write reg R <- V : bits<W> raw;` | Plain register write (`RegRef::Raw`): no stack-pointer merge, no flag-demand suppression. |
| `expand NAME;` | Splice fragment `NAME`'s statements here, in this scope. |
| `when COND { … }` | Predicated commits: register writes, flag writes and decoded operand writeback use the one-bit `COND`. |
| `fault NAME [when COND];` | Raise declared fault `NAME`, optionally guarded by `COND`. Unguarded is terminal. |
| `finish fallthrough;` | Terminal: fall through to the next instruction. |
| `switch SEL : bits<W> { case K to direct(M); … default to direct(M); }` | Terminal: multiway transfer on the `W`-bit selector `SEL`. Each case is an exact `W`-bit constant with a direct target; every other value takes the default. Targets are direct because the table is data of the program. The closing brace ends the statement. |
| `stop halt;` / `stop wait;` / `stop unreachable;` | Terminal: execution stops at this instruction and nothing follows it. `halt` ends execution (the EVM's `STOP` and `RETURN` end the message call), `wait` suspends it until an external event, `unreachable` states the point cannot be reached architecturally. The CFG driver closes the block with no successor. |
| `call direct(T) link V timing W;` / `call indirect(V) [mode M] link V timing W;` | Terminal: call `T`, continuing at the next instruction on return (`EffectSpec::Call`). The link value `V` must be written architecturally exactly once on every path (`write reg LR <- V`); `W` ∈ `before_transfer` (the only timing the verifier admits for programs today), `before_delay_slots`, `after_delay_slots`. |
| `call … link next_instruction timing W;` | Terminal call whose link is the next instruction's address (`EffectSpec::CallNextInstruction` → `ControlLink(ControlLinkValue::NextInstruction, W)`), with no link write bound to it: the program saves the return address itself (x86 `CALL` pushes it, possibly only on some guarded paths) or not at all. The near-target code-limit check and the `Direct(next)` return continuation are those of `call … link V`. |
| `store(ADDR, V) [volatile [ORDERING] [space SPACE]];` | Store; `volatile` states the access's own memory contract, with an optional ordering (`relaxed`, `acquire`, `release`, `acquire_release`, `sequentially_consistent`; unordered when absent) and address space (`data` when absent, `code`, or `io`). |

Notes:

- `when` predicates commits, not evaluation. Local pure calculations run
  unconditionally. The guard binding cannot be rebound inside the block,
  even through a fragment. Bind architectural reads and choices before
  the block. For conditional memory effects, use `load_cond`, `store_cond`,
  or `probe_write(ADDR, COND)` outside the block.
- A statement after the terminal is an error.
- A `flags` block cannot appear inside a `when` guard; use its own `when` clause.

### 5.1 `flags` blocks

`emit_flags` covers the canonical ALU families and nothing else, so every other
flag-setting instruction had to hand-build ZF/SF/PF and the preserve selects out
of raw micro-ops. A `flags` block is the middle ground: **one symbolic expression
per flag**, declared in one place.

```
flags over(result: result, a: source, b: masked_count) : bits<dst_width>
when count_nonzero
{
    zero      <- zf;
    sign      <- sf;
    parity    <- pf;
    carry     <- select(carry_defined, shifted_carry, undefined);
    overflow  <- xor(sf, shifted_carry);
    aux_carry <- undefined;
}
```

**Header.** `over(result: R, a: X, b: Y) : bits<W>` binds the three roles the
derived primitives read, at width `W`. Optional — omit it for a block built only
from values, constants, `undefined`, and `preserve`. A width-dependent primitive
without a header is an error — and that includes the derived predicates
`is_zero`, `lsb`, `msb`, `parity`, and `bit`, which read `W` even when they are
applied to a named value rather than to a role. `W` is the width the flags are
derived *at*, which need not be the instruction's operand width: `pcmpstr` reads
128-bit lanes but derives every flag from a 32-bit element mask, so its blocks
are `: bits<32>`.

**Guards.** `when C` on the block makes every arm `select(C, arm, preserve)`. An
arm may carry its own `when C`; the two are combined by conjunction.

**Coverage.** `covers G` names the checked flag group — built-in `status` (all six:
`carry`, `overflow`, `sign`, `zero`, `aux_carry`, `parity`; the default) or `nzcv`
(`zero`, `sign`, `carry`, `overflow`). Every member must be assigned, by name, by
a group arm, or by a trailing `rest <- …;`. An unassigned flag is a compile error:
silently keeping the prior value is indistinguishable from an intended `preserve`,
and that is the flag bug class that otherwise verifies clean.

**Targets.** A flag name, a built-in group name (every member takes that arm), or
`rest` (every covered flag no other arm claimed, regardless of source order).

**Flag expressions.**

| Form | Result |
|-|-|
| `zf`, `sf`, `pf` | `result == 0`, MSB of `result`, even parity of `result`'s low byte |
| `carry_add` | unsigned carry out of `a + b` |
| `carry_adc` | two-step `ADC` carry-out (correct when `b` is all-ones and `CF_in` is set) |
| `carry_sub`, `carry_sbb` | CF on subtraction, **with the manifest's carry polarity** — canonical-only (see below) |
| `borrow_sub`, `borrow_sbb` | the raw borrow of `a - b` / `a - b - CF_in`, polarity-free |
| `overflow_add`, `overflow_sub` | signed overflow |
| `aux_add`, `aux_sub`, `aux` | bit-4 carry (one recipe serves both directions) |
| `bit(V, N)` | bit `N` of `V` at the role width; `N` is a meta-expression |
| `msb(V)`, `lsb(V)`, `is_zero(V)`, `parity(V)` | the derived predicates over an arbitrary value |
| `V` | a bare one-bit let-bound value (the `write flag` case) |
| `0`, `1` | constants |
| `and`/`or`/`xor`/`xnor`/`eq`/`ne`(E, E), `not`(E) | logic over flag expressions |
| `select(COND, E, E)` | `COND` is a one-bit let-bound value |
| `undefined` | a fresh `unspecified` choice at `produced_value` scope |
| `preserve` | the flag's architectural prior value |

**Name collisions.** The derived-primitive names are reserved inside a block. A
`let` binding with the same name (`let zf = …;` next to `zero <- zf;`) is a
compile error rather than a shadowing rule, because either reading would compile
and one of them silently is not what the author wrote. Rename the binding
(`zf_bit`).

**Lowering.** A block with roles, no guards, and arms that exactly reproduce a
canonical recipe compiles to the *single* shared flag-engine micro-op — the same
program `emit_flags` produces, so `flags` is a strict superset of it and the
simplifier keeps seeing one canonical shape. The recognized recipes are:

| Recipe | `carry` | `overflow` | `aux_carry` | (with `zero <- zf; sign <- sf; parity <- pf;`) |
|-|-|-|-|-|
| `add` | `carry_add` | `overflow_add` | `aux_*` | |
| `adc` | `carry_adc` | `overflow_add` | `aux_*` | |
| `sub` | `carry_sub` | `overflow_sub` | `aux_*` | |
| `sbb` | `carry_sbb` | `overflow_sub` | `aux_*` | |
| `logic` | `0` | `0` | `undefined` | |

**Recipe arms.** A group or `rest` arm may name a recipe instead of an
expression, and later per-flag arms then override it:

```
flags over(result: r, a: x, b: y) : bits<dst_width> {
    status <- logic;        // one shared-engine op, all six flags
    carry  <- carry_out;    // written after it, so it wins
}
```

This is the shape a hand-written `emit_flags logic` plus one deviating
`write flag` had. Without it, a single non-conforming flag forces the whole block
into a derived-bit expansion, so use a recipe arm whenever most flags follow one
recipe. A recipe arm satisfies coverage for every flag the recipe writes, needs
an `over(..)` header, and cannot be guarded — the engine writes unconditionally,
so guard the overriding arms instead. An overriding arm that needs the flag's
architectural prior value (because it is guarded or mentions `preserve`) has that
read hoisted above the engine op automatically.

Anything else expands to the derived-bit micro-op sequence, using the same
expression shapes the shared engine builds (PF masks at the operand width rather
than truncating to `bits<8>`) so the two forms stay one expression for the
simplifier and for symbolic execution. Flags commit in the engine's order —
ZF, SF, PF, then CF, OF, AF. Guarded arms read the flag's prior value once per
flag, always before this block writes it; an unguarded bare `preserve` emits no
effect at all.

Because CF's polarity on subtraction is the manifest's (x86 sets it on borrow,
ARM64 clears it), `carry_sub` and `carry_sbb` are legal **only** where the block
is recognized as canonical and the shared engine applies the polarity. Outside
that, use `borrow_sub`/`borrow_sbb` and be explicit.

### 5.2 Value arrays

A value name may carry a compile-time index: `NAME[I]`, where `I` is a
meta-expression that must fold to a non-negative constant where it is lowered
(a literal, a set-`for` variable, a template value or fragment `const`
parameter, arithmetic such as `add(r, 1)` or `div(r, 2)`). Each element is an
independent value with its own slot, exactly as if it were a distinct name;
there is no runtime indexing and no array value.

```asem
static for r in {0 .. count} {
    let old[r] = read operand r : bits<2048>;
    let result[r] = snapshot(old[r]) : bits<2048>;
}
static for r in {0 .. count} {
    static for lane in 0 .. 16 {
        let result[r] = vec_insert(result[r], v, lane);   // in place
    }
    write operand r <- result[r];
}
expand f(old[0], table[1]) -> (out[r]);
```

- An element is written anywhere a value name is: a `let` destination
  (re-binding an element updates its slot in place), rvalue arguments, write
  sources, guards, opaque arguments/destinations, fragment value arguments and
  `-> (..)` outputs, and a dynamic register-bank index.
- The range-`for` lane variable is not a constant, so `x[lane]` is an error;
  an outer set-`for` variable is usable inside a nested range loop.
- Elements follow ordinary scoping: one bound in only one arm of a
  `static if` exists afterwards only as that arm's slot; inside a hygienic
  fragment a local array is private to the expansion. A caller's array is
  visible in a hygienic fragment only through an `array` parameter
  (`fragment pick(z: array, n: const) { … z[k] … }`, `expand pick(old, 4)`).
- Diagnostics and slot names use the folded element name (`old[3]`).

---

## 6. `static if` predicates

`static if PRED { … } else { … }` selects a branch at instantiation time. `PRED`
is one of:

- `entry.has_narrow`, `entry.is_extend`, `entry.carry_in` — dispatch-entry
  predicates.
- `is_vector` — the instruction operates on vector operands.
- `long_mode` — the execution mode is 64-bit (x86 long mode; A64). This is the
  only mode predicate, and it exists for the narrow case of an instruction whose
  *architectural* effect set differs by mode: `VZEROUPPER`/`VZEROALL` clear
  `ymm0-15` in 64-bit mode and `ymm0-7` otherwise, because the upper eight
  registers do not exist outside it. Mode-dependent *widths* — addresses, the
  stack, the PC — are not this: they come from the mode profile the shared
  helpers already read (`addr_width`, `stack_width`), and a program that branches
  on `long_mode` to pick a width is writing the same instruction twice.
- `operand_count >= N` — operand-count threshold (N = literal).
- `operand_register_shift(N, lsl|lsr|asr|ror)` / `operand_register_extend(N,
  uxtb|uxth|uxtw|uxtx|sxtb|sxth|sxtw|sxtx)` — operand `N` carries exactly that
  shifted-/extended-register modifier (`OperandRegisterShiftIs`/`ExtendIs`).
- `predicate_is(COND)` — the decoded instruction predicate is exactly `COND`
  (`eq`, `ne`, `ult`, `uge`, `ule`, `ugt`, `slt`, `sge`, `sle`, `sgt`, `neg`,
  `pos`, `ovf`, `no_ovf`, `parity_even`, `parity_odd`); false when the
  instruction carries no predicate. It exists for primitives whose condition
  must be static rather than a runtime `eval_cond` value: the atomic
  `atomic_rmw compare_add_COND(ADDR, PAIR)` evaluates its condition inside the
  indivisible event, against the memory it reads. `PAIR` is `bits<2W>` with the
  comparand in lane 0 and the addend in lane 1; the event stores `old + addend`
  when `COND` holds over `old - comparand` and rewrites `old` otherwise, and
  returns `old`.
- a bare identifier — a **template width parameter** (or fragment `const`
  parameter, or set-`for` constant), if one is in scope by that name, otherwise
  a named flag/mode predicate. A parameter
  is known at instantiation, so the compiler picks the arm and emits no
  `StaticIf` at all; write `static if is_left { … } else { … }` rather than
  materializing `const is_left : bits<1>` and feeding it to a `select`, which
  leaves a runtime select on a compile-time constant in the table.
- any other **meta-expression** — a builtin call (`eq(count, 3)`,
  `lit(div(bits, source_bits))`, `and(ge(n, 1), le(n, 2))`), a table element
  `T[k]`, or an integer literal — is a nonzero test resolved at instantiation.
  It must fold to a constant there; the chosen arm is lowered and no
  `StaticIf` is emitted. One exception: `eq(X, N)` / `ne(X, N)` (either
  operand order) where `X` is the symbolic `elem_bits` or `dst_width` leaf
  (directly or through a fragment `const` argument) and `N` a constant emits
  `StaticIf(ElemBitsEq(N))` / `StaticIf(DstWidthEq(N))`, with the arms
  swapped for `ne`, so one fragment serves callers that know the width and
  callers that do not.
- a fragment **`pred` parameter** — its argument's static predicate is
  emitted as the `StaticIf`, or its constant argument picks the arm.

`static if` arms may assign to the same `let` name to share a destination slot
across branches.

---

## 7. Right-hand sides (rvalues)

| Rvalue | Result |
|-|-|
| `read operand N : bits<W>` | Operand `N` read at width `W`. |
| `read reg NAME : bits<W>` | Register read. |
| `read flag NAME` | One-bit flag read. |
| `load(ADDR) : bits<W> [volatile [ORDERING] [space SPACE]]` | Memory load. `volatile` states the access's own memory contract (volatile, the given ordering or unordered, and the given address space or `data`) instead of the data space's defaults. |
| `const M : bits<W>` | Constant with value meta-expression `M`. |
| `binop OP(A, B) : bits<W>` | Binary op. `OP` is an operator name or `entry`. |
| `unop OP(A) : bits<W>` | Unary op. |
| `extend(A) : bits<W>` | Entry-driven zero/sign extend. |
| `zext(A) : bits<W>` / `sext(A) : bits<W>` | Explicit zero / sign extend. |
| `snapshot(A) : bits<W>` | Identity copy (captures a value before a later in-place update). |
| `funnel_shift left\|right(HI, LO, COUNT) : bits<W>` | Shift `HI:LO` by `COUNT` (taken modulo `W`) and keep the high (`left`) or low (`right`) half. |
| `vec_binop OP(A, B) lanes(ELEM, N)` | Per-lane binary op over `N` lanes of `ELEM` bits. |
| `vec_funnel_shift left\|right(HI, LO, COUNT) lanes(ELEM, N)` | Per-lane funnel shift; `COUNT` is a vector of per-lane counts. |
| `vec_fp_unop_ex OP(A) lanes(E, N) round(SRC)` | Per-lane floating-point unary op with an explicit rounding source. |
| `vec_fp_fma_ex(A, B, C) lanes(E, N) round(SRC)` | Per-lane fused multiply-add with an explicit rounding source. |
| `vec_fp_convert_ex(A) from(F) lanes(T, N) round(SRC)` | Per-lane floating-point width conversion with an explicit rounding source. |
| `vec_fp_to_int_ex signed\|unsigned(A) from(F) lanes(T, N) round(SRC)` | Per-lane floating-point → integer with an explicit rounding source. |
| `vec_int_to_fp_ex signed\|unsigned(A) from(F) lanes(T, N) round(SRC)` | Per-lane integer → floating-point with an explicit rounding source. |
| `vec_resize signed\|unsigned(A) from(F) lanes(T, N)` | Per-lane width cast: each `F`-bit lane becomes a `T`-bit lane, sign- or zero-extended when widening and truncated when narrowing. `A` may be wider than `F × N`; only the low lanes are read. |
| `vec_unop OP(A) lanes(ELEM, N)` | Per-lane unary op. |
| `vec_fp_unop OP(A) lanes(ELEM, N)` | Per-lane floating-point unary op. |
| `vec_extract(VEC, LANE) : bits<E>` | Extract one lane. |
| `vec_insert(VEC, ELEM, LANE)` | Insert one lane. |
| `fp_binop OP(A, B) : bits<W>` | Floating-point binary op. |
| `cmp OP(A, B)` | One-bit comparison. |
| `select(COND, A, B)` | Whole-value selection. Inline arms must be pure and cannot rebind an earlier value. |
| `choose KIND [scope S] [key N] : bits<W>` | A modeled nondeterministic choice (§9). |
| `eval_cond insn_predicate` | The instruction's predicate as a one-bit value. |
| `effective_address operand N` | The computed effective address of operand `N`. |
| `read reg BANK[I] : bits<W>` | A register-bank element (§9). |
| `lut TABLE(X) : bits<W>` | Byte-table lookup through a builtin or source `table`. |
| `load linear(A) : bits<W>` / `load_cond linear(A, C) : bits<W>` | Load from an untranslated linear address (`LoadLinear`). |
| `segment_address SEG(OFF) : bits<W> data bits<D> access read\|write [stack] [when G] [code C]` | Linear address of `OFF` in segment `SEG` (`es`…`gs`) for a `D`-bit access, limit/attribute checked (`SegmentAddress`); `stack` marks a stack access, `when G` a guarded check, `code C` the fault error code. |
| `operand_guest_base operand N bytes(B) read\|write : bits<W>` | Guest base of memory operand `N`, its `B`-byte extent checked once (`OperandGuestBase`). |
| `vec_shift_var signed\|unsigned(A, COUNT) lanes(E, N)` | Per-lane shift by a signed per-lane count (`VecShiftVar`). |
| `read reg BANK[operand N from F count C [xor K]] : bits<W>` | The register decoded in operand `N` (cid in `F .. F + C`) rebased onto `BANK`, offset xor `K` (`RegRef::RebasedOperand`); also in `write reg`. |
| `resize(A) : bits<W>` | `zext`, `trunc`, or identity (`snapshot`), chosen at instantiation from `A`'s width and `W`. Both must fold to constants, or be the same expression. |
| `V[HI:LO]` | Inclusive bit slice, where `HI` and `LO` are compile-time indices; `V[6:6]` extracts one bit. |

An inline `select` arm is evaluated eagerly. For a fault-suppressing read,
write `let loaded = load_cond(addr, active) : bits<32>;` followed by
`let result = select(active, loaded, old_lane);`. For an unconditional read,
put a plain `load` on its own line before the `select`.

Operand indices (`read operand N`, `write operand N`, `effective_address`,
`effective_offset`, `memory_base`, `memory_index`, `structured_*`) are
meta-expressions folded to a constant at instantiation.

`OP` = `entry` defers the operation to the ambient dispatch entry. Programs that
are resolved directly (not through a dispatch entry) must use an **explicit**
operator, since there is no entry to supply the operation.

### 7.1 Operators

- **binop:** `and`, `andnot`, `or`, `ornot`, `xor`, `xnor`, `add`, `add_sat_s`,
  `add_sat_u`, `sub`, `sub_sat_s`, `sub_sat_u`, `mul`, `mul_wide_s`,
  `mul_wide_u`, `udiv`, `sdiv`, `urem`, `srem`, `shl`, `lshr`, `ashr`, `rol`,
  `ror`, `smin`, `smax`, `umin`, `umax`.
- **unop:** `not`, `neg`, `popcnt`, `clz`, `ctz`, `bswap`, `bit_reverse`.
- **cmp:** `eq`, `ne`, `ult`, `ule`, `ugt`, `uge`, `slt`, `sle`, `sgt`, `sge`.
- **fp_binop:** `add`, `sub`, `mul`, `div`, `rem`, `min`, `max`, `mulx`,
  `minnm`, `maxnm`. `rem` is the IEEE truncated remainder (C `fmod`), not the
  round-to-nearest `remainder`.
- **fp_unop:** `sqrt`, `neg`, `abs`, `round`, `sin`, `cos`, `tan`, `exp2m1`,
  and `round_<mode>` (`round_nearest`, `round_nearest_away`, `round_zero`,
  `round_up`, `round_down`, `round_odd`). `round` rounds to integral in the
  mode the rounding source selects (`FpUnOp::Round(Dynamic)`); `round_<mode>`
  fixes the mode in the operator itself (`FpUnOp::Round(<Mode>)`), e.g.
  `fp_unop_ex round_nearest(a) : bits<32> round(static nearest) status(st)`.

`andnot(a, b)` is `a & ~b`, `ornot(a, b)` is `a | ~b`, and `xnor(a, b)` is
`~(a ^ b)` — the second operand is the inverted one.

---

## 8. Static semantics: slots and instantiation

Asem has no runtime control flow of its own. Everything reduces at compile time
to a straight-line (plus `StaticIf`/`Unroll`) micro-op program over a flat set of
value **slots**.

- **Sequential slot allocation.** Each new `let` name reserves the next slot, in
  source order. Effects (`write`, `store`, …) reserve no slot. This is why the
  order of `let` bindings determines slot numbers.
- **In-place update.** Re-binding an existing name (`let x = f(x, …);`) reuses
  its slot, producing a micro-op whose destination equals one of its inputs.
  This is the idiom for accumulation and for reproducing hand-written programs
  slot-for-slot.
- **Shared-slot branches.** Assigning the same `let` name in both arms of a
  `static if` makes both arms write one shared slot.
- **`static for` over a range** lowers to a runtime `Unroll { count, body }`; the
  loop variable is the lane index (`ImmExpr::Lane`). The start must be literal
  `0`. Ranges nest: inside an inner range loop, the variable of the loop `k`
  levels out is `ImmExpr::OuterLane(k)`, the VM's enclosing-lane stack, so
  `static for row in 0 .. R { static for col in 0 .. C { … add(mul(row, C),
  col) … } }` lifts exactly as the compile-time `static for row in {0 .. R}`
  expansion does. This holds wherever a meta-expression is accepted (`const`
  values, `vec_extract`/`vec_insert` lanes, meta arithmetic), inside a
  hygienic fragment's own range loop (the caller's loop variable, or a `const`
  argument computed from it, is shifted out by the fragment's loops), and
  through `lit(..)`. Ops that read an outer lane are never hoisted out of
  their loop. The verifier rejects an `OuterLane(k)` that has fewer than
  `k + 1` enclosing loops.
- **`static for` over a set** is pure compile-time expansion: the body is emitted
  once per member with the loop variable bound to that member's constant value
  (members must reduce to constants).

---

## 9. Choices, faults, and registers

### Choices

`choose KIND [scope S] [key N] : bits<W>` models a nondeterministic value.

- **KIND:** `unspecified`, `constrained_unpredictable`, `implementation_defined`,
  `environment`, `entropy`, `uninitialized`.
- **scope S** (optional; default `produced_value`): `fresh_per_observation`,
  `produced_value`, `instruction_execution`, `execution_session`,
  `machine_profile`, `externally_supplied`.
- **key N** (optional): a correlation key. Scopes that correlate across sites
  require a key; omitting it is a compile error.

### Faults

Declared at file scope:

```
fault NAME = "MNEMONIC" trigger TRIGGER class CLASS;
```

- **TRIGGER:** `privileged`, `div_by_zero`, `alignment`, `undefined`, `page`,
  `software`, `breakpoint`, `overflow`, `bound_range`.
- **CLASS:** `fault`, `trap`, `abort`.

Used in a body as `fault NAME;` (unconditional, terminal) or
`fault NAME when COND;` (guarded).

### Registers

A register name resolves in this order: the compile-time register environment
supplied by the host (`compile_with`), then file-scoped `register` declarations,
then the always-available `stack_pointer`.

```
register NAME = KIND <cid> [arch <n>];
```

- **KIND:** `physical`, `flag`, `system`. `cid` is the canonical id; `arch` is an
  optional architecture tag.
- **`count N`** declares a bank of `N` registers `cid .. cid + N`
  (`register ZA = system 1024 arch 1 count 256;`). An element is `NAME[I]` in
  `read reg` and `write reg` (also under `when`). If `I` is a name bound as a
  value it is a **dynamic** index (`RegRef::Indexed`; the index width is the
  literal width of the value's defining op). Otherwise `I` is a
  meta-expression. When it folds to a constant `k` it names register `cid + k`
  statically, bounds-checked against the count. When it does not (it reads a
  `static for` lane, `insn_word`, an operand leaf, …) it is a **computed**
  index: `ReadRegComputed`/`WriteRegComputed`/`WriteRegCondComputed { base,
  offset, count, … }`, resolved per instruction (and lane) to the one named
  register `cid + I` — no select over the bank. The bank needs a count, and
  verification for a concrete instruction rejects an offset outside
  `0 .. count` (`ComputedRegisterOffsetOutOfBounds`); the whole bank is the
  op's static effect footprint. Example, inside `static for lane in 0 .. 128`:
  `let r = read reg ZA[add(and(shr(insn_word, 5), 1), mul(lane, 2))] :
  bits<2048>;`. `NAME[I; N]` supplies the count when the declaration has none.

### Tables

```
table qarma_sub : bits<4> = { 11, 6, 8, 15, 12, 0, 9, 14, 3, 7, 4, 5, 13, 2, 1, 10 };
```

Values must fit `bits<W>` (1 ≤ W ≤ 64). A table backs `lut NAME(x) : bits<W>`
when its length is a power of two, W ≤ 8, and values are non-negative; it is
emitted as an inline `&[…]` slice. Any table may be read at compile time as
`NAME[k]`.

---

## 10. Annotations

- `@revision(n)` on a `pattern` sets the program's semantic-contract revision
  (`SemanticProgramRevision`). It is provenance carried through to the emitted
  program.
- `@identity("aarch64.sve.saddv")` on a `pattern`, `program`, or `template`
  (after the value parameters) sets the program's explicit semantic identity
  (`SemProgram::with_identity`). A program's own `@identity` overrides its
  template's.
- `@no_hoist` on a `pattern`, `program`, or `template` keeps loop-invariant ops
  inside their `static for` body instead of hoisting them before the `Unroll`.
- `@exact` on a `pattern`, `program`, or `template` emits the body exactly as
  written: no loop-invariant hoisting and no dead-value check.
- `@fidelity(exact[, error_codes][, reasons(R, …)])` on a `pattern`,
  `program`, or `template` (a program's own overrides its template's) declares
  the program's fidelity (`SemProgram::with_fidelity(ProgramFidelity::Exact
  { error_codes, reasons })`; `EXACT` / `EXACT_WITH_ERROR_CODES` when
  `reasons` is absent). Each run then reports, instead of the dispatch entry's
  fidelity, exact coverage of every observable facet whose determinism follows
  the `choose` ops the selected path executes: none → `deterministic`, any
  `environment` choice → `environment_input`, otherwise
  `architectural_choice`, with `choice_kinds` their union. `reasons` are joined
  into every run's record; with `error_codes`, an emitter that does not
  preserve fault error codes (`IrEmitter::preserves_fault_error_codes`) adds
  `missing_fault_detail`.
- `@fidelity(exact, determinism(D)[, choice_kinds(K, …)][, reasons(R, …)])`
  instead declares one fixed record for every run
  (`ProgramFidelity::Fixed(SemanticFidelity::exact(ALL, D)…)`); `D` ∈
  `deterministic`, `architectural_choice`, `implementation_defined`,
  `environment_input`. The record must validate (a non-deterministic class
  needs choice kinds; `deterministic` admits none); `error_codes` is rejected
  here (state `reasons(missing_fault_detail)`).
- `@preserve_form` on a `pattern`, `program`, or `template` makes the program
  the preserved-form boundary of a `RecompilationDisposition::PreserveForm`
  row (`SemProgram::with_preserved_form()`). The body must be exactly
  `opaque () = NAME() : bits<W>; finish fallthrough;` (one zero-operand,
  zero-output declared `opaque intrinsic`; verifier error
  `MalformedPreservedForm` otherwise). The VM then admits the row through
  `preflight_preserved_opaque_form` with that descriptor instead of rejecting
  `PreserveForm`, and runs it as the `Pattern::Opaque` dispatch fallback does:
  no semantic site, one `opaque_intrinsic(descriptor, &[])`, fall-through. A
  `Lower` row cannot run such a program, and an ordinary program cannot serve a
  `PreserveForm` row. x86 `PAUSE` spells `OpaqueIntrinsic::pattern_opaque` as
  `reason: pattern_opaque; inputs: (); outputs: (); registers:
  (all_architectural_state conservative_clobber); memory: unknown; faults:
  unknown; control: fall_through; choices: (); volatile: true;` with fidelity
  `opaque_dataflow`/`unknown`, facets `(external, memory, faults, ordering,
  registers, flags)`, reasons `(opaque_primitive, unsupported_form,
  missing_architectural_state)`.
- `@slot(n)` pins a destination slot on a `let`, on each `opaque (d @slot(n), …)`
  destination, and on each `expand f(..) -> (x @slot(n))` output.

### Opaque intrinsic and atomic event fields

- `default_input: ROLE;` (default `value`) and `default_output: ROLE STATE;`
  (default `value unknown`) set the descriptor's defaults; `inputs: ()` and
  `outputs: ()` then describe every argument/output by those defaults.
- Input and output roles accept `custom(n)`; an output state may be
  `choice(KIND, SCOPE)`, e.g. `default_output: value choice(entropy, produced_value);`.
- `choices: (output(0) entropy produced_value, …);` lists the declared opaque
  choices (`none` is the empty list).
- A memory event's `atomicity:` is `non_atomic`, `unknown`,
  `atomic(UNIT, SCOPE, DOMAIN)` (one atomic access, e.g. `atomic(access, system,
  full_system)`), or `guest_defined(ARCH, SELECTOR[, GROUP, INDEX, COUNT])`.
- An `atomic event` takes an optional `privilege: current|unprivileged;`.
- Fault triggers include `floating_point` (x87 `#MF`).
- `read decoded operand N parent bits<P> [preserve|zero_extend|sign_extend]`
  names the decoded register reference with that parent effect (default
  `preserve`), matching the paired decoded write.

---

## 11. Verification and obligations

Compilation runs the canonical `archsem-core` verifier on every program. In
addition to hard errors (width mismatches, malformed dataflow, missing
terminals), the verifier may attach **obligations** — proof requirements a
program must satisfy or defer, e.g. `NonZeroDivisor` for `udiv`/`sdiv`. An
obligation may be **discharged** in-program by a proving construct (for a
divisor, `select(cmp eq(d, 0), one, d)` makes it provably nonzero) or **deferred**
to be resolved per-instruction. Deferral is legitimate and does not fail
compilation.

---

## 12. Grammar summary (informative)

```
file        := "language" "asem" version ";" "module" dotted ";" import* item*
import      := "import" string ";"
item        := template | fragment | pattern | program | register | fault
template    := "template" ident typeparams? valueparams? block
fragment    := "fragment" ident fragment_params? ("->" "(" ident ("," ident)* ")")? block
fragment_params := "(" (fragment_param ("," fragment_param)*)? ")"
fragment_param  := ident ":" ("inout"? "bits" "<" metaexpr ">" | ident)
pattern     := "pattern" ident revision? block
program     := "program" ident annots? "atomic"? "route" string compound? "=" ident typeargs? valueargs ";"
compound    := "compound" "(" member ("," member)* ","? ")"
member      := phase_role "=" int ".." int
phase_role  := "operation" int | "memory" int | "completion"
phase       := "phase" phase_role block
write_hook  := "write_hook" ident "on" "register" ident "max_bits" int "{" hookclause* "}"
hookclause  := "identity" string ";" | "list_spill" "@" "slot" "(" int ")" "count" int ";"
             | "prologue" block | "before_write" "(" ident ")" block
             | "after_write" "(" ident "," ident ")" block
register    := "register" ident "=" regkind int ("arch" int)? ("count" int)? ";"
table       := "table" ident ":" "bits" "<" int ">" "=" "{" int ("," int)* "}" ";"
fault       := "fault" ident "=" string "trigger" ident "class" ident ";"

typeparams  := "<" (ident ":" ("binop"|"unop"|"cmp"|"fp_binop"|"fp_unop"|"opaque"|"round"|"signedness")) ("," …)* ">"
valueparams := "(" (ident ":" "width") ("," …)* ")"
typeargs    := "<" ident? ("," ident)* ">"
valueargs   := "(" (int ("," int)*)? ")"
revision    := "@" "revision" "(" int ")"
fidelity    := "@" "fidelity" "(" "exact" ("," ("error_codes"
               | "determinism" "(" ident ")" | "choice_kinds" "(" ident ("," ident)* ")"
               | "reasons" "(" ident ("," ident)* ")"))* ")"
call        := "call" ("direct" "(" metaexpr ")" | "indirect" "(" ident ")" ("mode" ident)?)
               "link" (ident | "next_instruction") "timing" ident ";"

block       := "{" stmt* "}"
stmt        := let | write | writereg | writeflag | store | probewrite | emitflags
             | flags | staticif | staticfor | expand | when | faultstmt | finish | phase
probewrite  := "probe_write" "(" ident ("," ident)? ")" ":" "bits" "<" metaexpr ">" ";"
expand      := "expand" ident ("(" (arg ("," arg)*)? ")")? ("->" "(" value ("," value)* ")")? ";"
arg         := "inout" value | metaexpr | rvalue
let         := "let" value "=" rvalue ";"
value       := ident ("[" metaexpr "]")?
flags       := "flags" roles? ("when" ident)? ("covers" ident)? "{" flagarm* "}"
roles       := "over" "(" "result" ":" ident "," "a" ":" ident "," "b" ":" ident ")"
               ":" "bits" "<" metaexpr ">"
flagarm     := (ident | "rest") "<-" flagexpr ("when" ident)? ";"
flagexpr    := ident | int | "bit" "(" ident "," metaexpr ")"
             | ident "(" flagexpr ("," flagexpr)* ")"
             | "select" "(" ident "," flagexpr "," flagexpr ")"
staticif    := "static" "if" (pred | metaexpr) block ("else" block)?
staticfor   := "static" "for" ident "in" (metaexpr ".." metaexpr | set) block
when        := "when" ident block
finish      := "finish" "fallthrough" ";"

rvalue      := (see §7)
metaexpr    := int | ident | ident "(" (metaexpr ("," metaexpr)*)? ")"
```

---

## 13. Example

```
language asem 1.0;
module x86.bmi2_shift;

// dst <- Op(operand1, operand2 & (dst_width - 1)) at the destination width.
template shift_to_dest<Op: binop>() {
    let src    = read operand 1 : bits<dst_width>;
    let count  = read operand 2 : bits<dst_width>;
    let mask   = const sub(dst_width, 1) : bits<dst_width>;
    let masked = binop and(count, mask) : bits<dst_width>;
    let result = binop Op(src, masked) : bits<dst_width>;
    write operand 0 <- result;
    finish fallthrough;
}

program RORX route "RORX" = shift_to_dest<ror>();
program SARX route "SARX" = shift_to_dest<ashr>();
program SHRX route "SHRX" = shift_to_dest<lshr>();
program SHLX route "SHLX" = shift_to_dest<shl>();
```

For more worked sources see the `.asem` files alongside this document
(`opmask.asem`, `vector.asem`, `divide.asem`,
`undefined_flags.asem`, `kshift.asem`, `kunpck.asem`). For migrating existing
Rust programs to Asem, see `PORTING_SWARM_PROMPT.md`.
