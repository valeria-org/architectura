# architectura-lang — the Asem source language

**Asem** ("Architectura Semantics") is the hand-authored source language for
Architectura instruction semantics. `architectura-lang` is its compiler
front/middle/back-end and `build.rs` driver (`SemanticsBuild`, published on
`crates.io` with `publish = ["crates-io"]`); the `archsemc` crate in the
[Architectura repository](https://github.com/valeria-org/architectura) is the
host CLI.

`architectura` stores its `.asem` sources in `architectura/semantics/<arch>/*.asem` and
invokes `architectura_lang::build_support::SemanticsBuild` from `build.rs` to
compile, canonically verify, and emit Rust bodies directly into `OUT_DIR` at
build time (no checked-in generated `.rs` files).

## Pipeline

```text
source ─▶ lex ─▶ parse (AST) ─▶ lower (resolve · typeck · instantiate)
       ─▶ architectura_core::SemProgramBuilder ─▶ canonical verifier ─▶ emit Rust
```

The compiler does **not** re-implement the verifier. Every program is lowered to
`architectura_core::SemProgramBuilder`, so `SemProgramBuilder::finish` runs the
authoritative `architectura-core` semantic verification. Front-end checks only turn
raw slot/operand failures into source-located diagnostics, and wrap any
surviving verifier error with the program's span and semantic path.

## Machine-code forms

Asem can also declare a checked **form catalog** beside the semantic program.
Each form gives one legal encoded operand shape (`reg`, `mem`, `rm`, immediate,
and so on), mode/features/encoding family, and optional lowering intent. The
catalog is emitted as static `FORM_CATALOG` data and is carried in `.asemc`
packages for runtime consumers.

The accompanying extension catalog carries EVEX predicate masking/`{z}`, SAE
and embedded rounding, LOCK/REP prefixes, VSIB addressing, fixed operands, and
implicit architectural state. It keeps a normal and prefix-qualified form with
the same iced `Code` identity distinct, so decoder lookup returns candidate
forms rather than assuming a decoder spelling uniquely determines semantics.

Forms intentionally do not make a `SemProgram` reversible. They are the shared
legality layer for lifting and lowering; allocation, scheduling, and byte
encoding remain consumer responsibilities. Source-value extension and a
subregister write's parent-register effect are independently described, so x86
`MOVSX r64, r/m8` and an x86 write to a 32-bit GPR cannot be conflated. See the
form specification in `architectura-lang/ASEM_SPEC.md` (`ASEM_SPEC.md`) for syntax.

| Module | Responsibility |
|-|-|
| `lexer` | tokens + spans |
| `parser` | recursive-descent → `ast` |
| `lower` | resolve templates, type-check, instantiate, lower to the verified builder |
| `emit` | render Rust module bodies (`render_body` for `OUT_DIR`) or standalone modules (`render_module`) |
| `build_support` | parallel `SemanticsBuild` driver for crate `build.rs` scripts |
| `diag` | spans + `file:line:col` caret diagnostics |

## First slice: the AVX-512 opmask family

`architectura/semantics/x86/opmask.asem` is the single
hand-authored source for the narrow opmask (K-register) programs. `architectura/build.rs`
compiles it into `OUT_DIR/x86/opmask_programs.rs` at build time, and `tests/opmask_parity.rs`
verifies its compilation, emission, and routes.

This validates the lexer, parser, typed template system, lowering, verifier
integration, source-mapped diagnostics, and build-time generation model **without**
changing the runtime dispatch contract — Phase 1 of the migration plan.

## Language, by example

```asem
language asem 1.0;
module x86.opmask;

// A reusable, typed semantic template.
template binary_to_dest<Op: binop>(w: width) {
    let lhs    = read operand 1 : bits<w>;
    let rhs    = read operand 2 : bits<w>;
    let result = binop Op(lhs, rhs) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

// A concrete program: instantiate a template for one mnemonic + width.
program KANDB route "KANDB" = binary_to_dest<and>(8);

// Preserve seven value slots even though the instantiated body uses fewer.
program EXAMPLE @slots(7) route "EXAMPLE" = binary_to_dest<and>(8);

// A distinct LOCK-sensitive route may use the same decoder mnemonic.
program ATOMIC_EXAMPLE @slots(7) atomic route "EXAMPLE" = binary_to_dest<and>(8);
```

Unqualified `route "MNEMONIC"` declarations are ordinary routes, preserving the
original grammar and generated `program_for` behavior. `atomic route
"MNEMONIC"` places a program in a separate atomic dispatch namespace, queried
from generated Rust with `atomic_program_for`; one ordinary and one atomic route
may therefore share a mnemonic without colliding.

`let` bindings are by-value SSA reads; `binop`/`unop` name either a template type
parameter (`Op`) or a concrete operator (`and`, `andnot`, `or`, `xor`, `xnor`,
`add`, `add_sat_s`, `add_sat_u`, `sub`, `sub_sat_s`, `sub_sat_u`, `mul`,
`mul_wide_s`, `mul_wide_u`, `not`, `neg`, `popcnt`, `clz`, `ctz`, `bswap`);
the `_sat_s` and `_sat_u` suffixes select signed and unsigned saturation,
respectively. `mul_wide_s` and `mul_wide_u` select signed and unsigned
widening multiplication, whose result is twice the `bits<w>` operand width.
`bits<w>` widths are literals or `width` parameters.

`@slots(n)` declares the value-slot capacity of a concrete `program` or
`pattern`, including intentionally unused trailing slots. The declaration does
not add dummy operations or change slot numbering. When omitted, capacity is
inferred from the body as before. The value must be positive and at least the
number of slots referenced by the lowered body; invalid declarations receive a
source-located diagnostic. Because the annotation belongs to each concrete
program declaration, multiple routes may instantiate one shared template body
with different capacities.

An individual value-producing binding can target an exact destination with
`let value @slot(n) = expression;`. The compiler reserves capacity through slot
`n` but leaves any skipped lower slots available to later ordinary `let`
bindings, which always take the lowest free slot. This preserves source operation
order while reproducing handwritten programs with non-monotonic destinations;
for example, `let aux @slot(5) = choose ...;` may be followed by bindings that
land in slots 1 through 4. Explicit slots must be in `0..=65534`, cannot collide
with another binding or compiler temporary, and a repeated binding name cannot
change its slot.

## CLI

```bash
archsemc check architectura/semantics/x86/opmask.asem
archsemc build --emit rust architectura/semantics/x86/opmask.asem            # to stdout
archsemc build --emit rust --out <path> --check architectura/semantics/x86/opmask.asem
archsemc build --emit rust --out <path> --write architectura/semantics/x86/opmask.asem
```

## Schematic and graph dump

`archsemc schematic` reads a verified program back out as folded, architecturally
named expressions — the flags spelled the way the architecture spells them, the
encoded immediate shown as the field it selects, and each value that is read once
folded into the line that reads it:

```bash
archsemc schematic architectura/semantics/arm64/conditional_ops.asem --program CCMP
```

```text
program CCMP    route "CCMP"    arm64.conditional_ops · 22 slot(s), 27 top-level op(s)
  reads    op0  op1  cond
  writes   N  Z  C  V
  memory   none
  control  fall-through
  render   complete

  %cond : 1 = cond_holds(insn.cond)
  %r    : W = op0 - op1
  N <- %cond ? %r <s 0 : imm(op2)[3]
  Z <- %cond ? %r == 0 : imm(op2)[2]
  C <- %cond ? op0 >=u op1 : imm(op2)[1]
  V <- %cond ? ((op0 ^ op1) & (op0 ^ %r)) <s 0 : imm(op2)[0]
  end fall-through
```

`--emit dot` and `--emit json` produce the same program as a dataflow graph —
one node per micro-op, whether or not the schematic folded it — for Graphviz or
for external tooling. `--program` selects one program, `--internal` includes
subprograms, `--out` writes to a file.

Two properties make the output safe to reason from. Folding is conservative: a
value is inlined only where the program has exactly one definition and exactly
one read of it in the same block, and an op whose slot use the renderer does not
model disables folding for that program rather than risk showing a value in a
place nothing consumes it. And every op appears: a micro-op with no symbolic form
is printed structurally, marked `unrendered`, and counted in the header as
`render partial`. `architectura-lang/tests/schematic.rs` holds the whole checked-in
corpus at `render complete`, so a new micro-op in a `.asem` file fails that test
instead of quietly degrading the view.

Register names come from the file's own `register` declarations, so the renderer
needs no architecture crate; flag and condition spelling comes from the module
namespace (`arm64.*` → `N Z C V`, `x86.*` → `ZF SF CF OF PF AF`), falling back to
the architecture-neutral names for anything else.

## Phase 2: the shared declarative patterns

Asem `pattern`s are the shared, **entry-parameterized** declarative bodies.
They began as the Asem form of the hand-written `architectura-core` `templates.rs`
programs; that shared-template tier and its `architectura/semantics/x86/patterns.asem`
mirror are deleted, so no table row runs a shared template any more. Unlike
a `template`, a `pattern` takes no compile-time arguments: its operator, flags,
and extend come from the dispatching `SemEntry` at runtime, via the
entry-parameterized micro-ops.

```asem
pattern compare @slots(7) {             // optional capacity; one shared body
    let a = read operand 0 : bits<dst_width>;
    let b = read operand 1 : bits<dst_width>;
    let result = binop entry(a, b) : bits<dst_width>;      // -> BinOpEntry
    emit_flags entry(result: result, a: a, b: b) : bits<dst_width>;  // -> EmitFlagsEntry
    finish fallthrough;
}
```

Surface this covers: `pattern` items; `binop entry(..)` / `unop entry(..)`
(entry-parameterized ops); `extend entry(..)`; `eval_cond insn_predicate`;
`effective_address operand N`; `emit_flags entry|logic|add|sub(..)`; `select(..)`;
`static if <pred> { } else { }` (predicates `entry.has_narrow`/`is_extend`/`carry_in`,
`is_vector`, `operand_count >= n`, `operand_is_immediate(i)`,
`operand_is_memory(i)`, `operand_is_register(i)`, `operand_register_is(i, NAME)`,
`operand_imm_bit(i, bit)`,
`dst_width_eq(n)`, `elem_bits_eq(n)`, `operand_width(i) >= n`, `lane_even`,
`long_mode`, and `mode16` (the 16-bit default mode)); registers (`read reg` / `write reg
stack_pointer`); memory (`load(..)`, `load_cond(..)`, `store(..)`, and
`store_cond(..)`, and `probe_write(..)`); `const <meta-expr>`; and
emit-time meta-expressions inside `bits<>` — leaf widths (`dst_width`, `half_dst`,
`addr_width`, `stack_width`, `elem_bits`, `lane_count`, `entry_narrow_bits`, ...),
operand-indexed builtins (`operand_width(n)`, ...), and arithmetic
(`shr(a, b)`, `mul(a, b)`, ...).

`elem_bits_eq(n)` selects the decoded vector element width, or the scalar
operand width when there is no vector shape.

`operand_register_is(i, NAME)` compares an operand against a declared register's
architecture, role, slice offset, and number; width aliases share an identity.
`operand_register_in_range(i, FIRST, COUNT)` uses the same qualified identity
within a contiguous register-number range. `writeback_overlaps_register(i, m)`
tests whether memory operand `m` writes back to register operand `i`'s identity.
`operand_has_writeback(m)` tests pre/post-index memory form metadata, regardless
of which register is the base. Its index must fit `u8`. RCpc3 STILP uses it to
retain reversed member order for pre-index stores.
`operands_same_register(i, j)` compares two register operand identities using
the same architecture, role, slice offset and number rules; widths can differ.
It returns false for non-register operands. Both indices must fit `u8`.

Ordered memory accesses use `load(address) : bits<W> ordered acquire` and
`store(address, value) ordered release;`. These are non-volatile atomic accesses
whose single-access atomicity has system scope and full-system domain. This
is independent of the ordering region. Accepted orderings are `relaxed`,
`acquire`, `acquire_per_location`, `acquire_limited_region`,
`release_limited_region`, `relaxed_limited_region`, `release`, `acquire_release`, and
`sequentially_consistent`. `acquire_per_location` retains Arm's RCpc/AcquirePC
contract separately from ordinary acquire; unsupported backends must preserve
the contract or reject it.
The three `*_limited_region` orderings preserve Arm FEAT_LOR descriptors.
They require a guest adapter for LORegion state and physical-address selection,
with `relaxed_limited_region` retaining a load whose acquisition is suppressed.
They are distinct from ordinary acquire/release and RCpc acquire.
`volatile [ORDERING]` retains the separate volatile access contract.
`load(address) : bits<W> unprivileged` and `store(address, value) unprivileged;`
retain the architecture's unprivileged-instruction permission policy. Optional
`volatile [ORDERING]` or `ordered ORDERING` follows `unprivileged`; the policy
is independent of volatility and atomic ordering. Guest permission adapters
resolve the policy, including Arm's EL/UAO/HCR rules, before accessing memory.

`guest_atomicity(architecture, selector)` after any memory qualifiers replaces
the default atomicity with an explicit guest policy. Optional compound identity
uses `guest_atomicity(architecture, selector, group, member_index, member_count)`.
For example, `load(address) : bits<64> ordered acquire_per_location
guest_atomicity(1, 19, 41, 0, 2)` retains an Arm policy and its first member.
These numbers illustrate the syntax; a provider must define and resolve the
selected policy before executing it.
The architecture and member fields are unsigned 16-bit literals; selector and
group are unsigned 32-bit literals. Groups must have a positive count and an
index below it. The same syntax works on conditional loads/stores. Portable
programs and Rust emission preserve it; execution requires explicit policy
admission before instruction mutation. This syntax does not supply a resolver
or implement a complete compound transfer's fault behavior.

Conditional memory reads use
`let value = load_cond(address, condition) : bits<W>;`. The address and
condition are existing value bindings, and the condition must be one bit. This
lowers directly to `LoadCond { dst, addr, cond, w: W }`: when the condition is
false the result is zero, memory is not touched, and no memory fault is raised.
This is the bounded primitive used to express masked load lanes; merge versus
zero behavior remains an explicit composition in the surrounding Asem body.

Conditional memory writes use `store_cond(address, value, condition);`. All
three arguments are existing value bindings, and the condition must be one bit.
This lowers directly to `StoreCond { addr, src, cond }`, with no implicit load
or merge. When the condition is false memory is not touched and no memory fault
is raised; when true, fault behavior is identical to an ordinary store.

Write-permission probes use `probe_write(address) : bits<W>;` or
`probe_write(address, condition) : bits<W>;`. The probe faults exactly as a
`W`-bit store to `address` would, but transfers no data and changes no memory;
it lowers to `ProbeWrite { addr, cond, w: W }` and reaches emitters through
`IrEmitter::probe_write`. With a condition it is performed (and can fault) only
when the one-bit condition is set, under the conventional guarded-store policy.
It replaces a discarded read (which reports a read access and misses a
read-only page) or a read-and-rewrite (which adds a store event) wherever a
whole operand faults although some of its bytes are not written. It is
rejected inside `when`; pass the condition as the second argument.
Both conditional forms accept the same memory qualifiers as ordinary accesses:
`load_cond(address, condition) : bits<W> ordered acquire_per_location` and
`store_cond(address, value, condition) ordered release;`, for example. Qualified
forms lower to `LoadContractCond` and `StoreContractCond`, retaining privilege,
volatility, ordering and atomicity in portable packages and effect summaries.
A false condition suppresses the access, its faults and its ordering edges;
a true condition uses the full declared contract. Conditional loads still
produce zero when false. Register writes and address writeback require their
own guards; guarding the memory access alone does not express a complete NOP.

`when condition { write reg X0 <- value : bits<64>; }` predicates the register
commit itself, using `WriteRegCond`. The same guard applies to
`write decoded operand N ... parent bits<P> ...` and `writeback operand N;`
(`ApplyWritebackCond`). False guards perform no register mutation, including
parent clearing and write-policy effects, and require no old destination read.
Predicates must be one bit. Conditional PC writes are rejected because they
need an explicit conditional control contract. Flag guards retain their existing
select expansion; generic `write operand` remains unavailable inside `when`.
Emitters must declare guarded-register support before checked execution begins.
The reference emitter and recorder preserve the operations. RTL retains the
guard through normalization and register SSA; LLVM lowers complete commits on
the true edge. STLR/LDAPR overlap routes use these guards for NOP and UNKNOWN
alternatives. LLVM retains guarded faults and places unsupported
memory-contract calls behind conventional access predicates.

Lowering is **manual-slot** (`reserve_slot` + `push_untyped`): sequential
reservation reproduces the exact slot numbering and verified op stream of both
the opmask output and the former `templates.rs` shared programs. A `let` reuses an
already-bound name's slot. Each arm of a `static if` is lowered from the same
entry environment, so mutually exclusive branch-local bindings may explicitly
reuse a destination slot even when their widths differ; a collision within one
arm is still rejected. A name introduced by the conditional is visible
afterwards only when both arms bind it to the same slot, so shared outputs still
occupy one slot (matching the former hand-written templates) without leaking one arm's
locals into its sibling. Structured ops
(`static if`) and nested meta-expressions are leaked to `'static`, as befits a
host compile tool.

**Every one of the 17 former shared `templates.rs` programs** compiled from Asem
with structural parity: `nop`, `binary_rmw` (= `BinaryRmw`/`ShiftRmw`),
`binary`, `unary`, `move` (= `Move`/`Load`), `store`, `lea`, `xchg`, `compare`,
`test`, `cond_set`, `cond_select`, `multiply`, `load_extend`, `inc_dec`, `push`,
`pop`. Once every row had an architecture-specific Asem program, `templates.rs`,
its `pattern_program` dispatch tier, `architectura/semantics/x86/patterns.asem` and the
`patterns_parity.rs` test were
deleted. There is no `Opaque`/`Native` tier outside the language either: a row
lifts through an Asem-generated program or is refused before emission.

## SIMD / vector support

The three widest templates (`binary_rmw`, `binary`, `unary`) branch on
`static if is_vector` and fold the entry op per lane. Asem expresses this with
`vec_binop entry(a, b) lanes(elem_bits, lane_count)` → `VecBinOpEntry` and
`vec_unop entry(a) lanes(...)` → `VecUnOpEntry`, plus concrete `zext(x)`/`sext(x)`
(the ADC/SBB carry path zero-extends the flag). Vector element widths come from
the `elem_bits`/`lane_count` meta-builtins and `mul(elem_bits, lane_count)`.

Explicit integer vector comparison and reduction use the same shape suffix:
`vec_compare eq(a, b) lanes(elem_bits, lane_count)` lowers to `VecCompare` and
produces an all-ones/all-zeros mask in each lane. Predicates are
`eq/ne/ult/ule/ugt/uge/slt/sle/sgt/sge`. Cross-lane folds use
`vec_reduce add(v) lanes(elem_bits, lane_count)` and lower to `VecReduce`; the
supported kinds are `add/smax/umax/smin/umin`, and the result is one
`elem_bits`-wide scalar.

`vec_broadcast(scalar) lanes(elem_bits, lane_count)` → `VBroadcast` splats one
`elem_bits`-wide scalar across the requested lane count. The static predicate
`has_broadcast` → `BuildPred::HasBroadcast` selects AVX/EVEX `{1toN}` paths.

Deeply nested emit-time selection composes naturally: `unary` is a four-level
`static if` tree (operand-count → extend → vector → scalar), and the shared-slot
`let` rule keeps the output value in one slot across every arm — matching the
hand-written macro exactly.

**Emit-time unrolling.** `static for lane in 0 .. N { body }` lowers to
`MicroOpRef::Unroll { count, body }`; the loop variable resolves to
`ImmExpr::Lane` inside the body. Paired with the per-lane element ops
`vec_extract(vec, lane) : bits<E>` (→ `VExtract`), `vec_insert(vec, elem, lane)`
(→ `VInsert`), `fp_binop op(a, b) : bits<W>` (→ `FpBinOp`), and
`fp_unop sqrt(a) : bits<W>` (→ `FpUnary`), this expresses packed-SIMD
instructions. Concrete low-bit narrowing is `trunc(a) : bits<W>` (→ `Trunc`),
complementing `zext`/`sext` for mask extraction and shuffle streams.

Numeric `static for` loops may be nested. The VM exposes the innermost loop
index as `ImmExpr::Lane` and restores the enclosing index after the inner
`Unroll` completes. Consequently an inner loop body may use its own index and
values computed by an outer body, but it may not directly reference an outer
loop variable; that unrepresentable form is rejected instead of being lowered
to the wrong lane. This is sufficient for byte-lane operations containing
fixed per-byte bit loops, including GF(2^8) affine transforms.

**Runtime REP control.** A named `subprogram` is a non-routed semantic program:
it is emitted as a private Rust `SemProgram` static, omitted from mnemonic
dispatch and package route lists, and may be referenced by a runtime terminal:

```asem
subprogram REP_LATCH @slots(1) {
    let keep_going @slot(0) = read reg ZF : bits<1>;
    finish loop_latch keep_going;
}

subprogram STRING_BODY {
    // one architectural string iteration
    finish fallthrough;
}

pattern STRING_ROOT {
    let run = const 1 : bits<1>;
    finish rep run body STRING_BODY latch REP_LATCH;
}
```

`finish rep` lowers directly to `EffectSpec::Rep { cond, body, latch }`; both
names must resolve to declared subprograms. `finish loop_latch` lowers directly
to `EffectSpec::LoopLatch`. Subprogram references are concrete before canonical
verification, so nested bodies and latches receive the core VM's ordinary slot,
resource, and effect checks. A subprogram containing its own REP may reference
only an earlier subprogram declaration, preventing cyclic program graphs.
`static if has_repne_prefix` lowers to `BuildPred::HasRepNePrefix`, allowing an
x86 compare-string latch to combine the decremented count with ZF for exact
REPE/REPNE behavior. These runtime effects are distinct from compile-time
`static for`; no unrolling approximation is performed.

Packed floating-point arithmetic also has a direct typed form:
`vec_fp_binop add(a, b) lanes(32, 4)` lowers exactly to `VecFpBinOp`, with
`add`/`sub`/`mul`/`div`/`min`/`max` sharing the scalar `fp_binop` operator set.
The result width and both source widths are `elem_bits * lanes`; invalid widths
or lane counts are rejected by the same verifier rules as other vector ops.

An explicit scalar rounding source uses
`fp_binop_ex add(a, b) : bits<32> round(embedded)`, which lowers exactly to
`FpBinOpEx { status: None, round: RoundSrc::Embedded, .. }`. The status output
is deliberately discarded; Asem's single-value `let` binding names the FP
result while preserving the handwritten AVX `{er}` operation shape.

Unary floating-point operations use the same bounded rounding-source syntax:
`fp_unop_ex sqrt(a) : bits<64> round(embedded)` lowers exactly to
`FpUnaryEx { round: RoundSrc::Embedded, .. }`. As with `fp_binop_ex` and
`fp_fma_ex`, `round(static mode)` accepts the named static modes documented
below; no conversion operation is implied by this form.

Immediate-controlled round-to-integral operations use
`fp_unop_ex round(a) : bits<32> round(operand N)`, where `N` is the literal
instruction operand index containing the rounding control. This lowers exactly
to `FpUnaryEx { op: FpUnOp::Round(RoundMode::Dynamic), round:
RoundSrc::Operand(N), .. }`: the unary operation's `Dynamic` payload is the
core's placeholder, while the selected immediate determines the actual mode at
run time. Asem does not approximate it as a static or embedded mode. Operand
indices must be in `0..=255`.

`architectura/semantics/x86/vector.asem`
is a 4-lane packed FP add whose lowering is checked against a hand-built
`Unroll{…[VExtract, VExtract, FpBinOp, VInsert]}` program in
`tests/vector_ops.rs` — the same shape the hand-written x86 packed-FP programs
use.

Fused multiply-add is exposed without expansion into separate multiply and add
steps. `fp_fma(a, b, c) : bits<32>` lowers exactly to `FpFma` and
`fp_fma_ex(a, b, c) : bits<64> round(static zero)` lowers to `FpFmaEx` with a
typed `RoundSrc::Static(RoundMode::Zero)`. `round(embedded)` selects the exact
`RoundSrc::Embedded` form. The packed spelling
`vec_fp_fma(a, b, c) lanes(32, 4)` lowers directly to one `VecFpFma`; it does
not manually unroll lanes. Scalar operands must match the result width, while
packed operands and the result must match `elem_bits * lanes`, as enforced by
the core verifier.

Bare `static if has_embedded_rounding` and `static if mask_zeroing` predicates
lower to `BuildPred::HasEmbeddedRounding` and `BuildPred::MaskZeroing`. They
select exact AVX/EVEX operation bodies at emit time, including `{er}` FP paths
and zero-versus-merge masked fallbacks.

Packed floating-point comparisons use the analogous typed form:
`vec_fp_compare eq(a, b) lanes(32, 2)` lowers exactly to `VecFpCompare` and
produces an all-ones/all-zeros mask in each lane. Predicates are `eq`, `ne`,
`lt`, `le`, `gt`, and `ge` for ordered comparisons, `ord`/`uno` for ordered or
unordered operands, and `ueq`/`une` for unordered-or-equal/not-equal. The result
and both operands have width `elem_bits * lanes`, checked by the core verifier.

Scalar floating-point comparisons use
`let r = fp_compare oeq(a, b) : bits<32>;`, which lowers exactly to
`FpCompare { dst, pred: FpCmp::Oeq, a, b, w: Lit(32) }` and produces a one-bit
result. The width ascription is the floating-point operand width. The complete
predicate set is `oeq`, `one`, `olt`, `ole`, `ogt`, `oge`, `ord`, `uno`, `ueq`,
and `une`; the ordered shorthand spellings `eq`, `ne`, `lt`, `le`, `gt`, and
`ge` remain accepted for consistency with `vec_fp_compare`.

Packed integer/floating-point conversions use explicit signedness keywords:
`vec_int_to_fp signed(a) lanes(32, 4)` and
`vec_int_to_fp unsigned(a) lanes(32, 4)` lower exactly to `VecIntToFp`, while
`vec_fp_to_int signed(a) lanes(32, 4)` and
`vec_fp_to_int unsigned(a) lanes(32, 4)` lower exactly to `VecFpToInt`.
`elem_bits` and `lanes` are ordinary meta-expressions. The source and result
both have width `elem_bits * lanes`, and invalid or mismatched shapes are
rejected by the same core vector verifier rules as the other packed forms.

Scalar integer/floating-point conversions use the same explicit signedness and
a result-width ascription: `fp_to_int signed(a) : bits<32>`,
`fp_to_int unsigned(a) : bits<64>`, `int_to_fp signed(a) : bits<32>`, and
`int_to_fp unsigned(a) : bits<64>` lower exactly to `FpToInt` and `IntToFp`.
An explicit static rounding source uses
`fp_to_int_ex signed(a) : bits<32> round(static zero)`, which lowers exactly to
`FpToIntEx { round: RoundSrc::Static(RoundMode::Zero), .. }`. Other static mode
spellings are `dynamic`, `nearest_away`, `nearest`, `up`, `down`, and `odd`.
Widths remain ordinary meta-expressions and are checked by the core verifier.

Integer-to-FP conversion also has the exact explicit-rounding form
`int_to_fp_ex signed(a) : bits<64> round(control_reg MXCSR)`, lowering to
`IntToFpEx { signed: true, round: RoundSrc::ControlReg(MXCSR), .. }`.
`MXCSR` is an ordinary declared or environment-bound register name; Asem does
not replace control-register rounding with a static or dynamic mode.

FP width conversions spell both widths explicitly:
`fp_convert(a) from bits<32> to bits<64>` lowers to `FpConvert`, while
`fp_convert_ex(a) from bits<64> to bits<32> round(control_reg MXCSR)` lowers to
`FpConvertEx`. The explicit form accepts every rounding source supported by the
other `_ex` operations: `round(static <mode>)`, `round(embedded)`, and
`round(control_reg <register>)`. A control-register source must resolve to a
direct named architectural register (for example MXCSR, FPCR, or `frm`).

## Architectural write masks

Asem exposes the core write-mask operations without expanding lanes or
reconstructing them from ordinary writes and selects:

```asem
let result = read operand 1 : bits<mul(elem_bits, lane_count)>;
let mask = read write_mask : bits<lane_count>;
write masked operand 0 <- result lanes(elem_bits, lane_count);
write write_mask <- mask : bits<lane_count>;
```

`write masked operand N <- value lanes(E, L)` lowers exactly to
`WriteMasked { op: N, src: value, elem_bits: E, lanes: L }`. At execution time
the decoded instruction's `InsnView::write_mask` selects merge or `{z}` zeroing;
when the instruction has no write mask, the core treats the operation exactly
like `WriteOp`. `read write_mask : bits<W>` lowers to `ReadWriteMask` and yields
all ones for an unmasked instruction. `write write_mask <- value : bits<W>`
lowers to `WriteWriteMask` and is a no-op when no mask register is present.
Widths and vector shapes are ordinary meta-expressions and remain subject to
the canonical verifier.

`read operand N` of a memory source is also mask-aware when the decoder
reports memory fault suppression for it (`InsnView::memory_fault_suppression`,
the AVX-512 `E##` exception classes): the core splits the read into one
guarded `LoadCond` per memory element, each predicated on "some mask lane that
uses this element is set", so a masked-off element is never read and never
faults (an embedded-broadcast element is read when any lane is active). Classes
without fault suppression (`E##NF`) and KNC load-ops keep the whole-operand
load. Memory destinations author their own per-element `store_cond` loops; an
`E##NF` memory destination first write-probes the whole operand with
`probe_write`.

## The `Snapshot` micro-op

The four entry-parameterized bodies of the former `templates.rs` (`BinaryRmw`, `Binary`, `IncDec`,
`Unary`) historically forced a by-value snapshot of a `let` with an artificial
`x | 0`, because a neutral emitter value may still name mutable architectural
storage. That hack is now a first-class `architectura_core::vm::MicroOpRef::Snapshot`
micro-op (with an `IrEmitter::snapshot` seam whose default reproduces the old
materialization, so runtime behavior is unchanged and no manifest fingerprint
moves). All four templates were rewritten to use it (dropping slots: 8→7, 8→6,
5→4), and Asem gained `snapshot(x)`, `read flag`, and `write flag`.

All four now round-trip through Asem with full structural parity (`inc_dec`, plus
`binary_rmw`/`binary`/`unary` once SIMD support landed).

## Scope

Covered so far: straight-line read/op/write bodies, typed `binop`/`unop`/`width`
template parameters, entry-parameterized ops, condition evaluation, effective
address, flag emission, symbolic widths, and `finish fallthrough`.

## Named registers and faults

Beyond the shared declarative layer, Asem reaches everything the former
hand-written native handlers did. Architectural registers are named through a compile-time
[`RegisterEnv`](src/lower.rs) (`name → RegisterId`) passed to `compile_with`, so
the language stays architecture-agnostic: `read reg RAX : bits<64>` /
`write reg RAX <- v : bits<64>` resolve `Named(id)` from the environment
(`stack_pointer` remains built in). Faults are declared module-scoped —
`fault div_error = "#DE" trigger div_by_zero class fault;` — and raised with
`fault div_error when <cond>;` (→ `TrapIf`) or `fault div_error;` (→ terminal
`Fault`). Comparisons use `cmp eq(a, b)` (→ `Cmp`, one-bit; `eq`/`ne`/`u*`/`s*`).

Control-terminal traps use `trap <fault>;` and may carry an architectural
immediate payload. The payload role is `vector` or `exception_immediate`; its
source is either fixed by the instruction or read from a decoded immediate
operand:

```asem
trap software_interrupt payload vector encoded_operand(0) : bits<8>;
trap breakpoint payload vector implicit(3) : bits<8>;
trap overflow payload vector implicit(4) : bits<8> when overflow_set;
```

These forms lower to `TrapPayloadSpec::EncodedOperand` or `Implicit` on both
unconditional and conditional trap terminals. The original payload-free syntax
continues to lower to `TrapPayloadSpec::None`.

`tests/faults_and_registers.rs` compiles a divide-guard-shaped pattern (read a
named register, compare to zero, guarded fault, named-register write) and checks
it lowers to exactly `ReadReg(Named) / Const / Cmp / TrapIf / WriteReg(Named)` —
the shape the x86 `DIV`/`#DE` handlers use.

A file can also declare its registers inline so it is self-contained and
CLI-checkable without an architecture crate: `register RAX = physical 0;`
(`physical`/`flag`/`system`, optional `arch <n>` and bit-slice `offset <bits>`
fields in either order). For example, `register AH = physical 0 arch 1 offset 8;`
identifies the high-byte slice of RAX. A compile-time `RegisterEnv`
entry of the same name wins (it carries the architecture's real ids).

## Division and partial-operation obligations

Integer division is `binop udiv|sdiv|urem|srem(a, b) : bits<W>`. Division carries
the verifier's `NonZeroDivisor` partial-operation obligation. Sanitizing the
divisor — `select(cmp eq(d, 0), one, d)` — lets the canonical verifier prove it
non-zero instruction-independently and **discharge** the obligation; the raw
divisor instead leaves the obligation deferred (for per-instruction
verification), visible in the compiled program's `report().obligations`.
`architectura/semantics/x86/divide.asem` is the self-contained,
CLI-checkable sanitized form; `tests/division_obligations.rs` asserts the
discharged-vs-deferred distinction.

## Choices — implementation-defined values

Architecturally unspecified / implementation-defined / environment / entropy /
uninitialized values are first-class, not target-IR poison:
`choose <kind> [scope <s>] [key <n>] [values(n, ...)] : bits<W>` → `MicroOpRef::Choice`. Kinds:
`unspecified`, `constrained_unpredictable`, `implementation_defined`,
`environment`, `entropy`, `uninitialized`; scopes default to `produced_value`.
Scopes that correlate across sites (`instruction_execution`, `machine_profile`,
...) require a `key`, checked up front. `architectura/semantics/x86/undefined_flags.asem`
writes the six arithmetic flags a `DIV` leaves undefined — each a fresh
`unspecified` choice — and `tests/choices.rs` checks it against the canonical
`ChoiceTemplate::unspecified()` template.

The optional `values` qualifier restricts the choice to a nonempty finite set
of non-negative integer literals that fit the resolved width. For example,
`choose constrained_unpredictable scope instruction_execution key 42 values(0, 1, 2) : bits<2>`
admits exactly three outcomes. Portable packages, canonical encoding and Rust
output retain the domain; omitting `values` retains the unrestricted domain.

## Fences

`fence <kind> <ordering> <access> [completion <completion>];` emits a typed
`MicroOpRef::Fence`. Supported kinds are `memory`, `combined`,
`instruction_synchronization`, and `speculation`; `fence memory acquire reads;`
exactly matches the RDTSCP request, while `fence combined acquire reads;`
provides the exact x86 LFENCE kind. Scope and domain are fixed to the x86
defaults, `System` and `FullSystem`; completion defaults to
`complete_accesses` and may be `ordering_only` or
`synchronize_instruction_stream` (x86 SERIALIZE is
`fence combined sequentially_consistent all completion synchronize_instruction_stream;`).
Supported orderings are `relaxed`, `acquire`, `release`, `acquire_release`, and
`sequentially_consistent`; access is `reads`, `writes`, `reads_and_writes`,
`instruction_fetch`, or `all`.

## Memory contracts and address spaces

`load(a) : bits<W> volatile [ORDERING] [space SPACE]` and
`store(a, v) volatile [ORDERING] [space SPACE];` lower to `LoadContract` /
`StoreContract`. `SPACE` is `data` (the default), `code`, or `io`; x86 port
I/O (`IN`/`OUT`/`INS`/`OUTS`) is a volatile access to the `io` space whose
address is the port number.

`clear_reservation(0);` emits a typed clear of local exclusive monitor 0.
Monitor IDs are unsigned 32-bit constants. Runtime `when` blocks reject this
unconditional statement; guarded monitor clearing needs a distinct contract.
Rust rendering and portable packages retain the monitor ID.

## Roadmap

Every live x86 and AArch64 instruction semantic is authored in Asem and
generated by `architectura-lang` (`archsemc`); the shared-template layer, the native handler tiers and
all hand-written Rust programs are gone. `architectura` keeps route
selection, decoder plumbing, and host-side guest bindings/evaluators. Future
work: general typed parameter blocks (to retire the `*Entry` ops in favor of
program parameters) and smaller generated modules for the largest families.

## License

Licensed under the MIT License.
