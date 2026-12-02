//! The Asem language vocabulary, with a one-paragraph explanation per entry.
//!
//! This is the only hand-maintained catalog in the server. It exists because the
//! compiler's keywords are *contextual* — `architectura_lang::lexer` emits every
//! keyword as a plain identifier and the parser recognizes it by position — so
//! there is no table inside the compiler an editor could read. Entries are kept
//! in step with `archsem-lang/ASEM_SPEC.md` and `archsem-lang/src/parser.rs`; the
//! `vocabulary_matches_the_parser` test pins the ones the parser dispatches on.

/// Which part of the grammar an entry belongs to. Completion filters on this,
/// so the grouping is finer than "keyword vs. not".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// The `language` / `module` file header.
    Header,
    /// A top-level item introducer.
    Item,
    /// An `@name(..)` annotation.
    Annotation,
    /// A statement introducer.
    Statement,
    /// An rvalue introducer (the right-hand side of a `let`).
    Rvalue,
    /// A type-level word (`bits`, `width`, `binop`, `unop`).
    Type,
    BinOp,
    UnOp,
    CmpOp,
    FpBinOp,
    FpUnOp,
    /// An `atomic_rmw` operation.
    AtomicOp,
    /// A `vec_reduce` kind.
    VecReduce,
    /// A symbolic width leaf usable inside `bits< >`.
    MetaLeaf,
    /// A meta-expression function usable inside `bits< >`.
    MetaFn,
    /// A `static if` predicate.
    Predicate,
    /// A status-flag name assignable in a `flags` block.
    FlagName,
    /// A derived primitive usable on the right of a `flags` arm.
    FlagExpr,
    /// A checked flag group (`covers`) or a group arm target.
    FlagGroup,
    ChoiceKind,
    ChoiceScope,
    FaultTrigger,
    FaultClass,
    RegisterKind,
    /// A field inside a `form { .. }` body.
    FormField,
    FormAccess,
    FormOperandKind,
    FormRegisterClass,
    FormFamily,
    /// `forbidden` / `optional` / `required`.
    Availability,
    /// A word that only ever appears as a modifier of another construct.
    Modifier,
}

impl Group {
    /// A human label used as the hover heading.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Header => "file header",
            Self::Item => "item",
            Self::Annotation => "annotation",
            Self::Statement => "statement",
            Self::Rvalue => "rvalue",
            Self::Type => "type",
            Self::BinOp => "binary operator",
            Self::UnOp => "unary operator",
            Self::CmpOp => "comparison",
            Self::FpBinOp => "floating-point binary operator",
            Self::FpUnOp => "floating-point unary operator",
            Self::AtomicOp => "atomic operation",
            Self::VecReduce => "lane reduction",
            Self::MetaLeaf => "symbolic width",
            Self::MetaFn => "meta-expression builtin",
            Self::Predicate => "static-if predicate",
            Self::FlagName => "status flag",
            Self::FlagExpr => "flag expression",
            Self::FlagGroup => "flag group",
            Self::ChoiceKind => "choice kind",
            Self::ChoiceScope => "choice scope",
            Self::FaultTrigger => "fault trigger",
            Self::FaultClass => "fault class",
            Self::RegisterKind => "register kind",
            Self::FormField => "form field",
            Self::FormAccess => "operand access",
            Self::FormOperandKind => "operand kind",
            Self::FormRegisterClass => "register class",
            Self::FormFamily => "encoding family",
            Self::Availability => "availability",
            Self::Modifier => "modifier",
        }
    }
}

/// One documented word of the language.
pub struct Entry {
    pub name: &'static str,
    pub group: Group,
    /// The shape the word appears in, rendered as an Asem snippet.
    pub signature: &'static str,
    pub doc: &'static str,
}

/// Look a word up. The first entry wins when a word appears in two groups,
/// which is why the ambiguous ones (`add`, `and`, `not`, ...) are ordered with
/// their most common role first.
///
/// It is indexed rather than scanned because semantic-token classification
/// calls it once per identifier in the buffer — a third of a million times on
/// the largest checked-in source.
#[must_use]
pub fn lookup(name: &str) -> Option<&'static Entry> {
    static INDEX: std::sync::OnceLock<std::collections::HashMap<&'static str, &'static Entry>> =
        std::sync::OnceLock::new();
    INDEX
        .get_or_init(|| {
            let mut index = std::collections::HashMap::with_capacity(ENTRIES.len());
            for entry in ENTRIES {
                // `or_insert` keeps the catalog's first-wins ordering.
                index.entry(entry.name).or_insert(entry);
            }
            index
        })
        .get(name)
        .copied()
}

/// Every entry in a group, in catalog order.
pub fn group(group: Group) -> impl Iterator<Item = &'static Entry> {
    ENTRIES.iter().filter(move |entry| entry.group == group)
}

/// Whether a word is a keyword in any position. Used by rename to refuse a
/// rename that would produce a word the parser reads as syntax.
#[must_use]
pub fn is_reserved(name: &str) -> bool {
    lookup(name).is_some_and(|entry| {
        matches!(
            entry.group,
            Group::Header | Group::Item | Group::Statement | Group::Rvalue | Group::Type
        )
    })
}

macro_rules! entries {
    ($($name:literal, $group:ident, $signature:literal, $doc:literal;)*) => {
        pub static ENTRIES: &[Entry] = &[$(Entry {
            name: $name,
            group: Group::$group,
            signature: $signature,
            doc: $doc,
        },)*];
    };
}

entries! {
    // ---------------------------------------------------------------- header
    "language", Header, "language asem 1.0;",
        "Declares the source dialect and version. `asem` is the only dialect the compiler understands.";
    "module", Header, "module x86.opmask;",
        "The dotted module path the programs in this file belong to. It selects the generated module and is carried into `.asemc` packages.";

    // ----------------------------------------------------------------- items
    "template", Item, "template NAME<Op: binop>(w: width) { <stmt>* }",
        "A parameterized program body. It produces no program on its own — a `program` item instantiates it. Both parameter lists are optional.";
    "pattern", Item, "pattern NAME [@revision(n)] { <stmt>* }",
        "A complete, non-parameterized program authored inline. Its symbol and route are the pattern name.";
    "program", Item, "program SYM route \"ROUTE\" = TEMPLATE<Args>(Widths);",
        "Instantiates a template, binding its parameters and giving the result a symbol and a decoder route.";
    "form", Item, "form NAME for SEMANTIC { <field>* }",
        "One legal machine-code realization of a routed program: explicit operand shape, execution modes, and feature conditions. Forms are an admission contract for the decoder, never extra micro-op behavior.";
    "fragment", Item, "fragment NAME[(parameters)] [-> (outputs)] { <stmt>* }",
        "A reusable statement block. Without parameters it splices into the caller's scope. A parameter list makes the fragment hygienic; `bits<W>` is a checked read-only input.";
    "subprogram", Item, "subprogram NAME { <stmt>* }",
        "A program body that is emitted but deliberately kept out of mnemonic dispatch, for use as the target of a control effect.";
    "register", Item, "register NAME = physical|flag|system CID [arch N] [: bits<W> [{ FIELD: [HI:LO], .. }]];",
        "Declares an architectural register by canonical id so a body can name it, optionally with its bit width and named bitfields. A host-supplied register environment takes precedence over this declaration.";
    "choice", Item, "choice NAME = KIND [scope S] [key N] [values(..)] : bits<W>;",
        "Declares a named nondeterministic choice contract so bodies can reference `choose NAME` without repeating raw correlation keys.";
    "fault", Item, "fault NAME = \"MNEMONIC\" trigger TRIGGER class CLASS;",
        "Declares a fault that a body may raise with `fault NAME;` or `fault NAME when COND;`.";
    "opaque", Item, "opaque intrinsic NAME { <field>* }",
        "Declares a structured opaque contract: an operation whose effects are described to a backend rather than modeled as micro-ops. As a statement, `opaque(dst, ..) = NAME(args) : bits<W>;` invokes one.";
    "intrinsic", Modifier, "opaque intrinsic NAME { .. }",
        "The second word of an `opaque intrinsic` declaration.";
    "atomic", Item, "atomic event NAME { <field>* }",
        "Declares a named atomic event — ordering, unit, scope, domain, interleaving, and reservation action — referenced by `atomic_rmw`, `atomic_cmpxchg`, and the exclusive accesses. Also the route modifier that puts a program on the LOCK-sensitive route.";
    "event", Modifier, "atomic event NAME { .. }",
        "The second word of an `atomic event` declaration, and the `using EVENT` reference in an atomic access.";

    // ----------------------------------------------------------- annotations
    "revision", Annotation, "pattern NAME @revision(n) { .. }",
        "Sets the program's semantic-contract revision. It is provenance carried through to the emitted program.";
    "slots", Annotation, "program SYM @slots(n) route \"..\" = ..;",
        "Declares the program's value-slot capacity explicitly, including slots that are intentionally left unused.";
    "slot", Annotation, "let NAME @slot(n) = <rvalue>;",
        "Pins a binding to an exact destination slot instead of the next sequentially allocated one.";
    "lint", Annotation, "@lint",
        "Enables static Form-Program, fault-after-commit, and hygiene lints on a file or declaration.";
    "allow", Annotation, "@allow(form_mismatch, fault_after_commit)",
        "Suppresses specific static lints on a file or declaration.";
    "compound", Modifier, "compound(operation 0 = 0 .. 4, memory 0 = 5 .. 5, completion = 6 .. 7)",
        "Declares the architecturally ordered phases of a compound instruction over inclusive top-level op indices. The phases must partition the program exactly: the first starts at op 0, each following one resumes where the previous ended, and the last ends on the final op.";
    "operation", Modifier, "operation N = FIRST .. LAST",
        "A compute phase of a `compound(..)` clause.";
    "memory", Modifier, "memory N = FIRST .. LAST",
        "A memory phase of a `compound(..)` clause. As a form field, `memory operand N ACCESS FAULT ALIAS ATOMICITY;` records a transformation-legality contract.";
    "completion", Modifier, "completion = FIRST .. LAST",
        "The final phase of a `compound(..)` clause.";
    "inout", Modifier, "name: inout bits<W>   |   expand f(inout name);",
        "A writable, width-checked fragment argument. Mark the corresponding caller binding `inout` to update its slot in place.";
    "route", Modifier, "route \"MNEMONIC\"",
        "The decoder mnemonic this program answers to.";

    // ------------------------------------------------------------ statements
    "let", Statement, "let NAME = <rvalue>;",
        "Binds a value. A new name reserves the next slot in source order; re-binding an existing name updates it **in place**, reusing its slot. That is the idiom for accumulation and for reproducing a hand-written program slot-for-slot.";
    "phase", Statement, "phase operation N | memory N | completion { .. }",
        "Declares an ordered top-level phase. Phases share the program's value bindings, partition its operations, and do not insert a commit.";
    "write", Statement, "write operand N <- V;",
        "Commits a value. `write operand N <- V;`, `write reg NAME <- V : bits<W>;`, `write flag NAME <- V;`, `write mask ..`, and `write decoded ..` are the spellings.";
    "store", Statement, "store(ADDR, V);",
        "Stores a value to memory at a computed address.";
    "store_cond", Statement, "store_cond(ADDR, V, COND);",
        "Stores only when the one-bit condition is set, leaving memory untouched otherwise.";
    "probe_write", Statement, "probe_write(ADDR[, COND]) : bits<W>;",
        "Write-permission probe: faults exactly as a `W`-bit store to ADDR would (only when COND is set, if given), without moving data or changing memory.";
    "store_excl", Statement, "store_excl SUCCESS = (ADDR, V) using EVENT : bits<W>;",
        "Store-exclusive: writes only if the reservation still holds, and binds the one-bit success result.";
    "atomic_cmpxchg", Statement, "atomic_cmpxchg OLD, SUCCESS = (ADDR, EXPECTED, DESIRED) using EVENT : bits<W>;",
        "Atomic compare-and-exchange, binding both the observed old value and the one-bit success result.";
    "emit_flags", Statement, "emit_flags RULE(result: R, a: X, b: Y) : bits<W>;",
        "Drives the shared flag engine with one of the canonical recipes: `entry`, `logic`, `add`, `sub`, `adc`, `sbb`.";
    "flags", Statement, "flags [over(result: R, a: X, b: Y) : bits<W>] [when C] [covers G] { FLAG <- E; .. }",
        "Declares one symbolic expression per status flag in one place. Every flag in the covered group must be assigned — an unassigned flag is a compile error, because silently keeping the prior value is indistinguishable from an intended `preserve`. A block that exactly reproduces a canonical recipe compiles to the single shared flag-engine micro-op.";
    "static", Statement, "static if PRED { .. } else { .. }   |   static for I in 0 .. N { .. }",
        "Compile-time control flow. `static if` selects a branch at instantiation; `static for` over a range lowers to a runtime `Unroll`, and over a `{ A, B, C }` set expands the body once per member.";
    "expand", Statement, "expand NAME;",
        "Splices fragment `NAME`'s statements here, in this scope. Names the fragment binds must not already be bound at the splice point.";
    "when", Statement, "when COND { .. }",
        "Predicates register, flag and decoded writeback commits, not evaluation. Keep architectural reads outside the block and use an explicit memory predicate when needed. The guard cannot be rebound.";
    "finish", Statement, "finish fallthrough;",
        "The terminal statement. Every body must end in a terminal — `finish` or an unguarded `fault`.";
    "writeback", Statement, "writeback operand N;",
        "Commits a memory operand's decoded pre-/post-index address-register update. It is a no-op for the plain-offset addressing form.";
    "table_lookup", Statement, "table_lookup DST = table T indices I;",
        "A vector table lookup, optionally preserving out-of-range lanes.";
    "transaction", Statement, "transaction MODEL;",
        "Declares the program's transactional-execution model.";
    "progress", Statement, "progress MODEL;",
        "Declares the program's forward-progress model.";
    "commit", Statement, "commit MODEL;",
        "Declares the program's commit model.";
    "fence", Statement, "fence <kind> scope .. domain .. access ..;",
        "Emits a typed memory fence. A backend must preserve its kind, scope, domain, access, and completion.";
    "jump", Statement, "jump TARGET;",
        "An unconditional control transfer.";
    "branch", Statement, "branch COND TARGET;",
        "A conditional control transfer.";
    "call", Statement, "call TARGET link LINK;",
        "A call control effect, carrying the link value.";
    "return", Statement, "return TARGET;",
        "A return control effect.";
    "trap", Statement, "trap ..;",
        "A trap control effect.";
    "else", Modifier, "static if PRED { .. } else { .. }",
        "The optional second arm of a `static if`. Assigning the same `let` name in both arms makes them share one destination slot.";
    "for", Modifier, "static for I in 0 .. COUNT { .. }",
        "The loop form of `static`. A numeric range must start at literal `0` and ranges do not nest.";
    "if", Modifier, "static if PRED { .. }",
        "The branch form of `static`.";
    "in", Modifier, "static for I in 0 .. COUNT",
        "Separates a `static for` variable from its source.";
    "covers", Modifier, "flags .. covers nzcv { .. }",
        "Names the flag group a `flags` block must assign completely. Defaults to `status`.";
    "over", Modifier, "over(result: R, a: X, b: Y) : bits<W>",
        "Binds the three roles a `flags` block's derived primitives read, at the width the flags are derived at — which need not be the instruction's operand width.";
    "using", Modifier, "using EVENT",
        "Names the declared `atomic event` that governs an atomic access.";

    // --------------------------------------------------------------- rvalues
    "read", Rvalue, "read operand N : bits<W>",
        "Reads an operand, a register (`read reg NAME : bits<W>`), a flag (`read flag NAME`), the write mask (`read write_mask`), or a decoded operand's architectural parent (`read decoded operand N parent bits<P>`).";
    "load", Rvalue, "load(ADDR) : bits<W>",
        "Reads memory at a computed address.";
    "load_cond", Rvalue, "load_cond(ADDR, COND) : bits<W>",
        "Loads when the one-bit condition is set, otherwise produces zero without touching memory.";
    "load_excl", Rvalue, "load_excl(ADDR) using EVENT : bits<W>",
        "Load-exclusive: takes a reservation that a later `store_excl` tests.";
    "atomic_rmw", Rvalue, "atomic_rmw OP(ADDR, V) using EVENT : bits<W>",
        "An atomic read-modify-write returning the pre-operation value.";
    "const", Rvalue, "const M : bits<W>",
        "A constant whose value is the meta-expression `M`.";
    "binop", Rvalue, "binop OP(A, B) : bits<W>",
        "A binary operation. `OP` is an operator name or `entry`, which defers the operation to the ambient dispatch entry.";
    "unop", Rvalue, "unop OP(A) : bits<W>",
        "A unary operation. `OP` is an operator name or `entry`.";
    "cmp", Rvalue, "cmp OP(A, B)",
        "A one-bit comparison.";
    "select", Rvalue, "select(COND, A, B)",
        "A whole-value `COND ? A : B`. It is also how a divisor is proved nonzero: `select(cmp eq(d, 0), one, d)` discharges the `NonZeroDivisor` obligation in-program.";
    "extend", Rvalue, "extend entry(A) : bits<W>",
        "Zero- or sign-extends according to the ambient dispatch entry.";
    "zext", Rvalue, "zext(A) : bits<W>",
        "An explicit zero-extension. It must strictly widen.";
    "sext", Rvalue, "sext(A) : bits<W>",
        "An explicit sign-extension. It must strictly widen.";
    "trunc", Rvalue, "trunc(A) : bits<W>",
        "An explicit low-bit truncation. It must strictly narrow.";
    "snapshot", Rvalue, "snapshot(A) : bits<W>",
        "An identity copy that captures a value before a later in-place update of its slot. It replaces the older `const 0` plus `or` idiom and costs one op instead of two.";
    "funnel_shift", Rvalue, "funnel_shift left|right(HI, LO, COUNT) : bits<W>",
        "Shifts the double-width `HI:LO` by `COUNT` taken modulo `W`, keeping the high (`left`) or low (`right`) half.";
    "choose", Rvalue, "choose KIND [scope S] [key N] : bits<W>",
        "A modeled nondeterministic value. Scopes that correlate across sites require a `key`; omitting it is a compile error.";
    "eval_cond", Rvalue, "eval_cond insn_predicate",
        "The instruction's own predicate, as a one-bit value.";
    "effective_address", Rvalue, "effective_address operand N",
        "The computed effective address of a memory-capable operand.";
    "lut", Rvalue, "lut(IDX) ..",
        "A constant lookup table indexed by a value.";
    "vec_binop", Rvalue, "vec_binop OP(A, B) lanes(ELEM, N)",
        "A per-lane binary operation over `N` lanes of `ELEM` bits.";
    "vec_unop", Rvalue, "vec_unop OP(A) lanes(ELEM, N)",
        "A per-lane unary operation.";
    "vec_compare", Rvalue, "vec_compare PRED(A, B) lanes(ELEM, N)",
        "A per-lane integer comparison producing a lane mask.";
    "vec_reduce", Rvalue, "vec_reduce KIND(A) lanes(ELEM, N)",
        "A cross-lane reduction.";
    "vec_broadcast", Rvalue, "vec_broadcast(SCALAR) lanes(ELEM, N)",
        "Splats one scalar into every lane.";
    "vec_extract", Rvalue, "vec_extract(VEC, LANE) : bits<E>",
        "Extracts one lane element.";
    "vec_insert", Rvalue, "vec_insert(VEC, ELEM, LANE)",
        "Inserts one lane element, returning the updated vector.";
    "vec_blend", Rvalue, "vec_blend(MASK, ON_TRUE, ON_FALSE) lanes(ELEM, N)",
        "Selects per lane between `ON_TRUE` (when the corresponding bit of `MASK` is 1) and `ON_FALSE` (when 0).";
    "with", Rvalue, "with BASE[HI:LO] = VAL : bits<W>",
        "Replaces bit-slice `[HI:LO]` (or named register field `[REG.FIELD]`) of `BASE` with `VAL`, preserving all other bits.";
    "vec_resize", Rvalue, "vec_resize signed|unsigned(A) from(F) lanes(T, N)",
        "A per-lane width cast: each `F`-bit lane becomes a `T`-bit lane, extended when widening and truncated when narrowing. `A` may be wider than `F x N`; only the low lanes are read.";
    "vec_funnel_shift", Rvalue, "vec_funnel_shift left|right(HI, LO, COUNT) lanes(ELEM, N)",
        "A per-lane funnel shift whose `COUNT` is a vector of per-lane counts.";
    "vec_fp_binop", Rvalue, "vec_fp_binop OP(A, B) lanes(ELEM, N)",
        "A per-lane floating-point binary operation.";
    "vec_fp_unop", Rvalue, "vec_fp_unop OP(A) lanes(ELEM, N)",
        "A per-lane floating-point unary operation.";
    "vec_fp_unop_ex", Rvalue, "vec_fp_unop_ex OP(A) lanes(E, N) round(SRC)",
        "A per-lane floating-point unary operation with an explicit rounding source.";
    "vec_fp_compare", Rvalue, "vec_fp_compare PRED(A, B) lanes(ELEM, N)",
        "A per-lane floating-point comparison.";
    "vec_fp_fma", Rvalue, "vec_fp_fma(A, B, C) lanes(E, N)",
        "A per-lane fused multiply-add.";
    "vec_fp_fma_ex", Rvalue, "vec_fp_fma_ex(A, B, C) lanes(E, N) round(SRC)",
        "A per-lane fused multiply-add with an explicit rounding source.";
    "vec_fp_convert_ex", Rvalue, "vec_fp_convert_ex(A) from(F) lanes(T, N) round(SRC)",
        "A per-lane floating-point width conversion with an explicit rounding source.";
    "vec_fp_to_int", Rvalue, "vec_fp_to_int signed|unsigned(A) from(F) lanes(T, N)",
        "A per-lane floating-point to integer conversion.";
    "vec_fp_to_int_ex", Rvalue, "vec_fp_to_int_ex signed|unsigned(A) from(F) lanes(T, N) round(SRC)",
        "A per-lane floating-point to integer conversion with an explicit rounding source.";
    "vec_int_to_fp", Rvalue, "vec_int_to_fp signed|unsigned(A) from(F) lanes(T, N)",
        "A per-lane integer to floating-point conversion.";
    "vec_int_to_fp_ex", Rvalue, "vec_int_to_fp_ex signed|unsigned(A) from(F) lanes(T, N) round(SRC)",
        "A per-lane integer to floating-point conversion with an explicit rounding source.";
    "fp_binop", Rvalue, "fp_binop OP(A, B) : bits<W>",
        "A scalar floating-point binary operation.";
    "fp_binop_ex", Rvalue, "fp_binop_ex OP(A, B) : bits<W> round(SRC)",
        "A scalar floating-point binary operation with an explicit rounding source. The IEEE status output is intentionally discarded.";
    "fp_unop", Rvalue, "fp_unop OP(A) : bits<W>",
        "A scalar floating-point unary operation.";
    "fp_unop_ex", Rvalue, "fp_unop_ex OP(A) : bits<W> round(SRC)",
        "A scalar floating-point unary operation with an explicit rounding source.";
    "fp_compare", Rvalue, "fp_compare PRED(A, B) : bits<W>",
        "A scalar floating-point comparison.";
    "fp_fma", Rvalue, "fp_fma(A, B, C) : bits<W>",
        "A scalar fused multiply-add.";
    "fp_fma_ex", Rvalue, "fp_fma_ex(A, B, C) : bits<W> round(SRC)",
        "A scalar fused multiply-add with an explicit rounding source.";
    "fp_convert", Rvalue, "fp_convert(A) from bits<F> to bits<T>",
        "A scalar floating-point width conversion with exact source and destination widths.";
    "fp_convert_ex", Rvalue, "fp_convert_ex(A) from bits<F> to bits<T> round(SRC)",
        "A scalar floating-point width conversion with an explicit rounding source.";
    "fp_to_int", Rvalue, "fp_to_int signed|unsigned(A) from bits<F> to bits<T>",
        "A scalar floating-point to integer conversion.";
    "fp_to_int_ex", Rvalue, "fp_to_int_ex signed|unsigned(A) from bits<F> to bits<T> round(SRC)",
        "A scalar floating-point to integer conversion with an explicit rounding source.";
    "int_to_fp", Rvalue, "int_to_fp signed|unsigned(A) from bits<F> to bits<T>",
        "A scalar integer to floating-point conversion.";
    "int_to_fp_ex", Rvalue, "int_to_fp_ex signed|unsigned(A) from bits<F> to bits<T> round(SRC)",
        "A scalar integer to floating-point conversion with an explicit rounding source.";

    // ----------------------------------------------------------------- types
    "bits", Type, "bits<M>",
        "The width of a value, where `M` is a meta-expression evaluated at compile time to a literal or a symbolic decoder-derived width.";
    "width", Type, "template NAME(w: width)",
        "The type of a template value parameter. A value argument is an integer literal bound as a compile-time width.";
    "lanes", Modifier, "lanes(ELEM, N)",
        "The lane shape of a vector operation: `N` lanes of `ELEM` bits each.";
    "round", Modifier, "round(SRC)",
        "The rounding source of an `_ex` floating-point operation.";
    "daz", Modifier, "daz(MXCSR)",
        "Flushes subnormal floating-point inputs to signed zero when bit 6 (DAZ) of the given control register is set.";
    "field", Modifier, "read field REG.FIELD   |   write field REG.FIELD <- V;",
        "Reads or updates a named bitfield declared on an architectural register.";
    "from", Modifier, "from(F)   |   from bits<F>",
        "The source width of a conversion.";
    "to", Modifier, "to bits<T>",
        "The destination width of a conversion.";
    "entry", Modifier, "binop entry(A, B) : bits<W>",
        "Defers the operation to the ambient dispatch entry. A program resolved directly rather than through a dispatch entry has no entry to supply the operation and must use an explicit operator.";
    "reg", Modifier, "read reg NAME : bits<W>   |   write reg NAME <- V : bits<W>",
        "Selects the register form of a read, a write, or a form operand.";
    "flag", Modifier, "read flag NAME   |   write flag NAME <- V",
        "Selects the one-bit flag form of a read or a write, and is also a `register` declaration kind.";
    "operand", Modifier, "read operand N : bits<W>   |   write operand N <- V;",
        "Selects the operand form of a read or a write, and introduces a form operand declaration.";
    "decoded", Modifier, "read decoded operand N parent bits<P>",
        "Reads or writes the architectural parent of a register selected by an explicit decoded operand.";
    "write_mask", Modifier, "read write_mask : bits<W>",
        "The instruction's encoded write mask, as a value.";
    "mask", Modifier, "write mask operand N <- V mask M;   |   mask operand N : bits<W> optional zeroing optional;",
        "Masked writeback in a body, and the EVEX mask decorator in a form.";
    "signed", Modifier, "vec_resize signed(A) from(F) lanes(T, N)",
        "Selects the sign-extending / signed-interpretation variant of a conversion.";
    "unsigned", Modifier, "vec_resize unsigned(A) from(F) lanes(T, N)",
        "Selects the zero-extending / unsigned-interpretation variant of a conversion.";
    "left", Modifier, "funnel_shift left(HI, LO, COUNT) : bits<W>",
        "Keeps the high half of a funnel shift.";
    "right", Modifier, "funnel_shift right(HI, LO, COUNT) : bits<W>",
        "Keeps the low half of a funnel shift.";
    "fallthrough", Modifier, "finish fallthrough;",
        "The terminal effect that falls through to the next instruction.";
    "scope", Modifier, "choose KIND scope S : bits<W>",
        "The correlation scope of a modeled choice.";
    "key", Modifier, "choose KIND scope S key N : bits<W>",
        "The correlation key of a modeled choice. Scopes that correlate across sites require one.";
    "trigger", Modifier, "fault NAME = \"..\" trigger TRIGGER class CLASS;",
        "The architectural trigger of a declared fault.";
    "class", Modifier, "fault NAME = \"..\" trigger TRIGGER class CLASS;",
        "Whether a declared fault is a fault, a trap, or an abort.";
    "arch", Modifier, "register NAME = physical CID arch N;",
        "The optional architecture tag of a register declaration.";
    "parent", Modifier, "parent bits<P> preserve|zero_extend|sign_extend",
        "What a writable register slice does to its larger architectural parent — the x86 32-bit-GPR zeroing rule, as opposed to a source-value extension.";
    "value", Modifier, "value identity|zero_extend|sign_extend|truncate to bits<V>",
        "The conversion from an encoded raw input to the value the semantic program observes. The program must still model that conversion explicitly; form metadata is an admission contract, not an implicit micro-op.";

    // -------------------------------------------------------------- operators
    "and", BinOp, "binop and(A, B) : bits<W>", "Bitwise AND.";
    "andnot", BinOp, "binop andnot(A, B) : bits<W>", "`A & ~B` — the second operand is the inverted one.";
    "or", BinOp, "binop or(A, B) : bits<W>", "Bitwise OR.";
    "ornot", BinOp, "binop ornot(A, B) : bits<W>", "`A | ~B` — the second operand is the inverted one.";
    "xor", BinOp, "binop xor(A, B) : bits<W>", "Bitwise XOR.";
    "xnor", BinOp, "binop xnor(A, B) : bits<W>", "`~(A ^ B)`.";
    "add", BinOp, "binop add(A, B) : bits<W>", "Wrapping addition.";
    "add_sat_s", BinOp, "binop add_sat_s(A, B) : bits<W>", "Signed saturating addition.";
    "add_sat_u", BinOp, "binop add_sat_u(A, B) : bits<W>", "Unsigned saturating addition.";
    "sub", BinOp, "binop sub(A, B) : bits<W>", "Wrapping subtraction.";
    "sub_sat_s", BinOp, "binop sub_sat_s(A, B) : bits<W>", "Signed saturating subtraction.";
    "sub_sat_u", BinOp, "binop sub_sat_u(A, B) : bits<W>", "Unsigned saturating subtraction.";
    "mul", BinOp, "binop mul(A, B) : bits<W>", "Low-half multiplication.";
    "mul_wide_s", BinOp, "binop mul_wide_s(A, B) : bits<W>", "Signed widening multiplication.";
    "mul_wide_u", BinOp, "binop mul_wide_u(A, B) : bits<W>", "Unsigned widening multiplication.";
    "udiv", BinOp, "binop udiv(A, B) : bits<W>", "Unsigned division. It raises a `NonZeroDivisor` obligation unless the divisor is proved nonzero in-program.";
    "sdiv", BinOp, "binop sdiv(A, B) : bits<W>", "Signed division. It raises a `NonZeroDivisor` obligation unless the divisor is proved nonzero in-program.";
    "urem", BinOp, "binop urem(A, B) : bits<W>", "Unsigned remainder.";
    "srem", BinOp, "binop srem(A, B) : bits<W>", "Signed remainder.";
    "shl", BinOp, "binop shl(A, B) : bits<W>", "Left shift.";
    "lshr", BinOp, "binop lshr(A, B) : bits<W>", "Logical (zero-filling) right shift.";
    "ashr", BinOp, "binop ashr(A, B) : bits<W>", "Arithmetic (sign-filling) right shift.";
    "rol", BinOp, "binop rol(A, B) : bits<W>", "Rotate left.";
    "ror", BinOp, "binop ror(A, B) : bits<W>", "Rotate right.";
    "smin", BinOp, "binop smin(A, B) : bits<W>", "Signed minimum.";
    "smax", BinOp, "binop smax(A, B) : bits<W>", "Signed maximum.";
    "umin", BinOp, "binop umin(A, B) : bits<W>", "Unsigned minimum.";
    "umax", BinOp, "binop umax(A, B) : bits<W>", "Unsigned maximum.";

    "not", UnOp, "unop not(A) : bits<W>", "Bitwise complement.";
    "neg", UnOp, "unop neg(A) : bits<W>", "Two's-complement negation. Also the `fp_unop` sign flip.";
    "popcnt", UnOp, "unop popcnt(A) : bits<W>", "Population count.";
    "clz", UnOp, "unop clz(A) : bits<W>", "Count leading zeros.";
    "ctz", UnOp, "unop ctz(A) : bits<W>", "Count trailing zeros.";
    "bswap", UnOp, "unop bswap(A) : bits<W>", "Byte-order reversal.";
    "bit_reverse", UnOp, "unop bit_reverse(A) : bits<W>", "Bit-order reversal.";

    "eq", CmpOp, "cmp eq(A, B)", "Equal.";
    "ne", CmpOp, "cmp ne(A, B)", "Not equal.";
    "ult", CmpOp, "cmp ult(A, B)", "Unsigned less-than.";
    "ule", CmpOp, "cmp ule(A, B)", "Unsigned less-or-equal.";
    "ugt", CmpOp, "cmp ugt(A, B)", "Unsigned greater-than.";
    "uge", CmpOp, "cmp uge(A, B)", "Unsigned greater-or-equal.";
    "slt", CmpOp, "cmp slt(A, B)", "Signed less-than.";
    "sle", CmpOp, "cmp sle(A, B)", "Signed less-or-equal.";
    "sgt", CmpOp, "cmp sgt(A, B)", "Signed greater-than.";
    "sge", CmpOp, "cmp sge(A, B)", "Signed greater-or-equal.";

    "div", FpBinOp, "fp_binop div(A, B) : bits<W>", "Floating-point division. Also the `div(a, b)` meta-expression builtin.";
    "min", FpBinOp, "fp_binop min(A, B) : bits<W>", "Floating-point minimum (the architecture's non-NaN-propagating form).";
    "max", FpBinOp, "fp_binop max(A, B) : bits<W>", "Floating-point maximum (the architecture's non-NaN-propagating form).";
    "mulx", FpBinOp, "fp_binop mulx(A, B) : bits<W>", "The AArch64 `FMULX` multiply.";
    "minnm", FpBinOp, "fp_binop minnm(A, B) : bits<W>", "IEEE `minNum` — the NaN-quieting minimum.";
    "maxnm", FpBinOp, "fp_binop maxnm(A, B) : bits<W>", "IEEE `maxNum` — the NaN-quieting maximum.";

    "sqrt", FpUnOp, "fp_unop sqrt(A) : bits<W>", "Floating-point square root.";
    "abs", FpUnOp, "fp_unop abs(A) : bits<W>", "Floating-point absolute value.";

    "xchg", AtomicOp, "atomic_rmw xchg(ADDR, V) using EVENT : bits<W>", "Atomic exchange.";
    "clr", AtomicOp, "atomic_rmw clr(ADDR, V) using EVENT : bits<W>", "Atomic bit-clear.";
    "compare_add_ult", AtomicOp, "atomic_rmw compare_add_COND(ADDR, PAIR) using EVENT : bits<W>",
        "Atomic compare-then-add (`CMPccXADD`). `PAIR` is `bits<2W>`: lane 0 the comparand, lane 1 the addend. Stores `old + addend` when `COND` (`eq`, `ne`, `ult`, `uge`, `ule`, `ugt`, `slt`, `sge`, `sle`, `sgt`, `neg`, `pos`, `ovf`, `no_ovf`, `parity_even`, `parity_odd`) holds over `old - comparand`, else rewrites `old`; returns `old`.";

    // ------------------------------------------------------- meta-expressions
    "dst_width", MetaLeaf, "bits<dst_width>", "The destination operand's width, from the dispatch entry.";
    "dst_width_x2", MetaLeaf, "bits<dst_width_x2>", "Twice the destination width, for a widening result.";
    "half_dst", MetaLeaf, "bits<half_dst>", "Half the destination width.";
    "addr_width", MetaLeaf, "bits<addr_width>", "The mode's address width. Prefer this over branching on `long_mode` to pick a width.";
    "stack_width", MetaLeaf, "bits<stack_width>", "The mode's stack-slot width.";
    "elem_bits", MetaLeaf, "bits<elem_bits>", "The vector element width.";
    "lane_count", MetaLeaf, "bits<lane_count>", "The vector lane count.";
    "entry_narrow_bits", MetaLeaf, "bits<entry_narrow_bits>", "The dispatch entry's narrow-operation width.";
    "insn_addr", MetaLeaf, "const insn_addr : bits<addr_width>", "The address of this instruction.";
    "next_addr", MetaLeaf, "const next_addr : bits<addr_width>", "The address of the next instruction.";
    "embedded_rounding", MetaLeaf, "const embedded_rounding : bits<8>", "The embedded static-rounding decorator as a selector: 0 nearest, 1 down, 2 up, 3 zero, 4 when absent (the control register rounds). Pass it to an opaque intrinsic's `rounding_control` input.";
    "lane", MetaLeaf, "vec_extract(V, lane) : bits<elem_bits>", "The current lane index inside a `static for` range body.";
    "operand_width", MetaFn, "bits<operand_width(N)>", "The width of operand `N`. Used bare, it is the ambient operand width.";
    "operand_vector_width", MetaFn, "bits<operand_vector_width(N)>", "The full vector width of operand `N` after embedded broadcast expansion, falling back to `operand_width(N)`.";
    "operand_memory_width", MetaFn, "bits<operand_memory_width(N)>", "The memory/encoded width of operand `N` before embedded broadcast expansion.";
    "bitnot", MetaFn, "bits<bitnot(X)>", "Compile-time bitwise complement (`~X`).";
    "imm_of_operand", MetaFn, "const imm_of_operand(N) : bits<W>", "The immediate value encoded in operand `N`.";
    "operand_reg_num", MetaFn, "const operand_reg_num(N) : bits<W>", "The encoded register number of operand `N`.";
    "mem_scale", MetaFn, "const mem_scale(N) : bits<W>", "The scale factor of memory operand `N`.";
    "mem_disp", MetaFn, "const mem_disp(N) : bits<W>", "The displacement of memory operand `N`.";
    "operand_lane", MetaFn, "const operand_lane(N) : bits<W>", "The selected lane index of operand `N`.";
    "operand_lane_bits", MetaFn, "bits<operand_lane_bits(N)>", "The lane width of operand `N`.";
    "operand_shift", MetaFn, "const operand_shift(N) : bits<W>", "The decoded shift amount attached to operand `N`.";
    "shr", MetaFn, "bits<shr(A, B)>", "Compile-time right shift.";
    "mask", MetaFn, "bits<mask(X)>", "The low-`X`-bits mask.";

    // ------------------------------------------------------ static-if predicates
    "is_vector", Predicate, "static if is_vector { .. }", "True when the instruction operates on vector operands.";
    "long_mode", Predicate, "static if long_mode { .. } else { .. }",
        "True in 64-bit mode. This is the only mode predicate and exists for the narrow case of an instruction whose *architectural effect set* differs by mode, such as `VZEROUPPER` clearing `ymm0-15` rather than `ymm0-7`. Mode-dependent widths are not this — use `addr_width` and `stack_width`.";
    "operand_count", Predicate, "static if operand_count >= N { .. }", "An operand-count threshold, where `N` is a literal.";
    "predicate_is", Predicate, "static if predicate_is(ult) { .. }", "True when the decoded instruction predicate is exactly this condition. Selects a per-condition primitive, such as an atomic `compare_add_COND`, whose condition must be static.";
    "has_narrow", Predicate, "static if entry.has_narrow { .. }", "True when the dispatch entry declares a narrow operation width.";
    "is_extend", Predicate, "static if entry.is_extend { .. }", "True when the dispatch entry's operation is an extension.";
    "carry_in", Predicate, "static if entry.carry_in { .. }", "True when the dispatch entry's operation consumes a carry input.";
    "insn_predicate", Predicate, "eval_cond insn_predicate", "The instruction's own architectural condition.";

    // ------------------------------------------------------------- flag names
    "carry", FlagName, "carry <- carry_add;", "The carry flag. On subtraction its polarity is the manifest's — x86 sets it on borrow, AArch64 clears it.";
    "overflow", FlagName, "overflow <- overflow_add;", "The signed-overflow flag.";
    "sign", FlagName, "sign <- sf;", "The sign flag.";
    "zero", FlagName, "zero <- zf;", "The zero flag.";
    "aux_carry", FlagName, "aux_carry <- aux;", "The bit-4 (auxiliary) carry flag.";
    "parity", FlagName, "parity <- pf;", "The parity flag — even parity of the result's low byte.";
    "status", FlagGroup, "flags .. covers status { .. }", "All six status flags: carry, overflow, sign, zero, aux_carry, parity. The default `covers` group.";
    "nzcv", FlagGroup, "flags .. covers nzcv { .. }", "The AArch64 condition flags: zero, sign, carry, overflow.";
    "rest", FlagGroup, "rest <- preserve;", "Every covered flag no other arm claimed, regardless of source order.";
    "zf", FlagExpr, "zero <- zf;", "`result == 0` at the role width.";
    "sf", FlagExpr, "sign <- sf;", "The MSB of `result`.";
    "pf", FlagExpr, "parity <- pf;", "Even parity of `result`'s low byte.";
    "carry_add", FlagExpr, "carry <- carry_add;", "Unsigned carry out of `a + b`.";
    "carry_adc", FlagExpr, "carry <- carry_adc;", "The two-step `ADC` carry-out, correct when `b` is all-ones and `CF_in` is set.";
    "carry_sub", FlagExpr, "carry <- carry_sub;", "CF on subtraction, **with the manifest's carry polarity**. It is legal only where the block is recognized as canonical and the shared engine applies that polarity; elsewhere use `borrow_sub`.";
    "carry_sbb", FlagExpr, "carry <- carry_sbb;", "CF on subtract-with-borrow, with the manifest's polarity. Canonical blocks only.";
    "borrow_sub", FlagExpr, "carry <- borrow_sub;", "The raw borrow of `a - b`, polarity-free.";
    "borrow_sbb", FlagExpr, "carry <- borrow_sbb;", "The raw borrow of `a - b - CF_in`, polarity-free.";
    "overflow_add", FlagExpr, "overflow <- overflow_add;", "Signed overflow of an addition.";
    "overflow_sub", FlagExpr, "overflow <- overflow_sub;", "Signed overflow of a subtraction.";
    "aux", FlagExpr, "aux_carry <- aux;", "Bit-4 carry. One recipe serves both directions.";
    "aux_add", FlagExpr, "aux_carry <- aux_add;", "Bit-4 carry of an addition.";
    "aux_sub", FlagExpr, "aux_carry <- aux_sub;", "Bit-4 borrow of a subtraction.";
    "bit", FlagExpr, "carry <- bit(V, N);", "Bit `N` of `V` at the role width, where `N` is a meta-expression.";
    "msb", FlagExpr, "sign <- msb(V);", "The most significant bit of a value, at the role width.";
    "lsb", FlagExpr, "carry <- lsb(V);", "The least significant bit of a value.";
    "is_zero", FlagExpr, "zero <- is_zero(V);", "Whether a value is zero, at the role width.";
    "undefined", FlagExpr, "aux_carry <- undefined;", "A fresh `unspecified` choice at `produced_value` scope. As a fault trigger, the undefined-instruction trigger.";
    "preserve", FlagExpr, "rest <- preserve;", "The flag's architectural prior value. An unguarded bare `preserve` emits no effect at all.";
    "logic", FlagExpr, "status <- logic;", "The logic recipe: carry and overflow cleared, aux_carry undefined, ZF/SF/PF derived. As a recipe arm it compiles to the single shared flag-engine op.";
    "adc", FlagExpr, "emit_flags adc(result: R, a: X, b: Y) : bits<W>;", "The add-with-carry flag recipe.";
    "sbb", FlagExpr, "emit_flags sbb(result: R, a: X, b: Y) : bits<W>;", "The subtract-with-borrow flag recipe.";
    "result", Modifier, "over(result: R, a: X, b: Y)", "The result role a `flags` block's derived primitives read.";

    // --------------------------------------------------------------- choices
    "unspecified", ChoiceKind, "choose unspecified : bits<W>", "An unspecified value: the architecture does not constrain it.";
    "constrained_unpredictable", ChoiceKind, "choose constrained_unpredictable : bits<W>", "One of an architecturally constrained set of unpredictable outcomes.";
    "implementation_defined", ChoiceKind, "choose implementation_defined : bits<W>", "A value each implementation defines and documents.";
    "environment", ChoiceKind, "choose environment : bits<W>", "A value supplied by the execution environment.";
    "entropy", ChoiceKind, "choose entropy : bits<W>", "A hardware entropy source.";
    "uninitialized", ChoiceKind, "choose uninitialized : bits<W>", "The contents of uninitialized architectural state.";
    "fresh_per_observation", ChoiceScope, "choose KIND scope fresh_per_observation : bits<W>", "A new value at every observation.";
    "produced_value", ChoiceScope, "choose KIND scope produced_value : bits<W>", "One value per produced result. This is the default scope.";
    "instruction_execution", ChoiceScope, "choose KIND scope instruction_execution key N : bits<W>", "One value per instruction execution, correlated by key.";
    "execution_session", ChoiceScope, "choose KIND scope execution_session key N : bits<W>", "One value per execution session, correlated by key.";
    "machine_profile", ChoiceScope, "choose KIND scope machine_profile key N : bits<W>", "One value per machine profile, correlated by key.";
    "externally_supplied", ChoiceScope, "choose KIND scope externally_supplied key N : bits<W>", "A value the embedder supplies, correlated by key.";

    // ------------------------------------------------------- faults, registers
    "privileged", FaultTrigger, "trigger privileged", "A privilege-level violation.";
    "div_by_zero", FaultTrigger, "trigger div_by_zero", "A division by zero.";
    "alignment", FaultTrigger, "trigger alignment", "An alignment violation.";
    "page", FaultTrigger, "trigger page", "A paging fault.";
    "software", FaultTrigger, "trigger software", "A software-raised exception.";
    "breakpoint", FaultTrigger, "trigger breakpoint", "A breakpoint exception.";
    "bound_range", FaultTrigger, "trigger bound_range", "An index outside an array-bounds operand (x86 `#BR`).";
    "physical", RegisterKind, "register NAME = physical CID;", "An architectural register with a canonical id.";
    "system", RegisterKind, "register NAME = system CID;", "A system register. Also a form register class.";
    "stack_pointer", MetaLeaf, "read reg stack_pointer : bits<stack_width>", "The always-available stack-pointer register; no declaration is needed.";

    // ------------------------------------------------------------ form fields
    "decoder", FormField, "decoder \"Mov_r32_rm32\";",
        "The symbolic architecture-adapter identity of this encoding — for x86, an iced `Code` spelling. It is deliberately not unique: one identity can have distinct ordinary and LOCK-qualified realizations.";
    "family", FormField, "family legacy;", "The encoding family this form belongs to.";
    "modes", FormField, "modes(64);", "The execution modes that admit this encoding.";
    "features", FormField, "features(AVX512F);", "The architecture feature spellings this encoding requires.";
    "lowering", FormField, "lowering copy;", "A target-neutral intent label, not a request to synthesize an instruction.";
    "fixed", FormField, "fixed operand N \"RAX\";", "Pins a register-capable operand to an architecture-local symbolic register.";
    "implicit", FormField, "implicit \"ROLE\" reg|flag|state|memory ACCESS [CLASS] [: bits<W>];",
        "Non-explicit architectural state. A `reg` implicit requires a class; `state` may omit a width for an object such as a VMCS.";
    "sae", FormField, "sae optional;", "Admits a standalone suppress-all-exceptions decorator. Embedded rounding carries its own SAE behavior and is separate.";
    "rounding", FormField, "rounding(nearest, down, up, zero);", "The embedded-rounding modes this encoding supports.";
    "prefix", FormField, "prefix lock required;", "The exact prefix contract. A form cannot require both `rep` and `repne`.";
    "vsib", FormField, "vsib operand N index bits<I> vector bits<V>;", "Marks a memory operand as vector-scaled-index addressing, recording both the index-lane and full vector-index widths.";
    "evex_b", FormField, "evex_b broadcast operand N bits<E> optional;", "The exact interpretation of EVEX.b. Broadcast is not interchangeable with rounding or SAE.";
    "immediate", FormField, "immediate operand N signed priority P;", "The immediate domain and its ranking among otherwise legal immediate encodings. Lower priority values win.";
    "upper_lanes", FormField, "upper_lanes operand N parent bits<W> zero;", "AVX destination-parent behavior beyond the explicit vector width.";
    "alternative", FormField, "alternative operand N mem any : bits<W>;", "The exact physical realization when a shared decoder identity has different register and memory widths.";
    "address", FormField, "address operand N rip_relative sizes(32, 64) override optional displacement bits<32>;",
        "Address-size override admission plus the exact relative or address-kind data.";
    "mvex", FormField, "mvex operand N convert(none bits<512>, broadcast_1 bits<32>) swizzle(dcba, cdab);",
        "Knights Corner MVEX decorations: the MVEX.SSS memory conversions (with access widths) and register swizzles an operand admits, or `mvex eviction_hint optional|ignored|opcode B;`.";
    "convert", Modifier, "mvex operand N convert(none bits<512>, uint8 bits<128>);", "The MVEX.SSS memory up-/down-conversions and broadcasts an operand admits, each with its memory access width.";
    "swizzle", Modifier, "mvex operand N swizzle(dcba, cdab, badc, dacb, aaaa, bbbb, cccc, dddd);", "The MVEX.SSS register swizzles a register source admits; `dcba` is identity.";
    "eviction_hint", Modifier, "mvex eviction_hint optional;", "What MVEX.EH means on memory: `optional` non-temporal hint, `ignored`, or a fixed `opcode` bit.";
    "index", Modifier, "vsib operand N index bits<I> vector bits<V>;", "The index-lane width of a VSIB address.";
    "vector", FormRegisterClass, "operand 0 write reg vector : bits<512>;", "The vector register class; also the full vector-index width of a VSIB address.";
    "priority", Modifier, "immediate operand N signed priority P;", "The rank of an immediate encoding among otherwise legal ones. Lower wins.";
    "sizes", Modifier, "sizes(16, 32, 64)", "The admitted address sizes.";
    "override", Modifier, "override optional", "Whether an address-size override prefix is admitted.";
    "displacement", Modifier, "displacement bits<D>", "The displacement width of an address encoding.";
    "broadcast", Modifier, "evex_b broadcast operand N bits<E> optional;", "The embedded-broadcast interpretation of EVEX.b.";
    "zeroing", Modifier, "mask operand N : bits<W> optional zeroing optional;", "Whether `{z}` is admitted. The semantic program still owns the merge and zero effects.";
    "read_write", FormAccess, "operand 0 read_write mem any : bits<64>;", "The operand is both read and written.";
    "predicate", FormAccess, "operand 1 predicate reg mask : bits<64>;", "The operand predicates the operation.";
    "rm", FormOperandKind, "operand 1 read rm gpr : bits<32>;", "A register-or-memory operand.";
    "imm", FormOperandKind, "operand 2 read imm any : bits<8>;", "An immediate operand.";
    "rel", FormOperandKind, "operand 0 read rel any : bits<32>;", "A relative displacement operand.";
    "mem", FormOperandKind, "operand 1 read mem any : bits<64>;", "A memory operand.";
    "any", FormRegisterClass, "operand 1 read mem any : bits<64>;", "No register-class constraint.";
    "gpr", FormRegisterClass, "operand 0 write reg gpr : bits<32>;", "A general-purpose register.";
    "mmx", FormRegisterClass, "operand 0 write reg mmx : bits<64>;", "An MMX register.";
    "x87", FormRegisterClass, "operand 0 write reg x87 : bits<80>;", "An x87 stack register.";
    "fp", FormRegisterClass, "operand 0 write reg fp : bits<64>;", "A scalar floating-point register.";
    "tile", FormRegisterClass, "operand 0 write reg tile : bits<8192>;", "An AMX tile register.";
    "segment", FormRegisterClass, "operand 0 read reg segment : bits<16>;", "A segment register.";
    "legacy", FormFamily, "family legacy;", "The legacy (non-VEX, non-EVEX) encoding family.";
    "evex", FormFamily, "family evex;", "The EVEX encoding family.";
    "forbidden", Availability, "prefix lock forbidden;", "The decorator or prefix must not be present.";
    "optional", Availability, "sae optional;", "The decorator or prefix may be present. This is the right default for a mask, because `k0` names the unmasked realization.";
    "required", Availability, "prefix lock required;", "The decorator or prefix must be present.";
    "lock", Modifier, "prefix lock required;", "The LOCK prefix.";
    "rep", Modifier, "prefix rep optional;", "The REP prefix.";
    "repne", Modifier, "prefix repne optional;", "The REPNE prefix.";
    "may_fault", Modifier, "memory operand N read may_fault may_alias nonatomic;", "The access may fault.";
    "suppressible", Modifier, "memory operand N read suppressible may_alias nonatomic;", "The access's fault is suppressible by masking.";
    "no_fault", Modifier, "memory operand N read no_fault no_alias nonatomic;", "The access cannot fault.";
    "may_alias", Modifier, "memory operand N read may_fault may_alias nonatomic;", "The access may alias another.";
    "no_alias", Modifier, "memory operand N read may_fault no_alias nonatomic;", "The access provably aliases nothing else in this instruction.";
    "volatile", Modifier, "memory operand N read may_fault volatile nonatomic;", "The access is volatile and must not be reordered or elided.";
    "nonatomic", Modifier, "memory operand N read may_fault may_alias nonatomic;", "An ordinary, non-atomic access.";
    "locked", Modifier, "memory operand N read_write may_fault may_alias locked;", "A LOCK-qualified access.";
    "identity", Modifier, "value identity to bits<W>", "The same-width conversion — the default when `value` is omitted.";
    "zero_extend", Modifier, "value zero_extend to bits<W>", "A zero-extending conversion. It must strictly widen.";
    "sign_extend", Modifier, "value sign_extend to bits<W>", "A sign-extending conversion. It must strictly widen.";
    "truncate", Modifier, "value truncate to bits<W>", "A narrowing conversion. It must strictly narrow.";
    "nearest", Modifier, "rounding(nearest, down, up, zero);", "Round to nearest, ties to even.";
    "nearest_away", Modifier, "rounding(nearest_away);", "Round to nearest, ties away from zero.";
    "down", Modifier, "rounding(down);", "Round toward negative infinity.";
    "up", Modifier, "rounding(up);", "Round toward positive infinity.";
    "copy", Modifier, "lowering copy;", "The copy lowering intent.";
    "for", Modifier, "form NAME for SEMANTIC { .. }", "Names the routed program or pattern a form realizes.";
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parser dispatches statements and rvalues on these exact words. A
    /// missing entry would silently drop hover and completion for a construct
    /// that exists, which is the failure mode this catalog is here to prevent.
    #[test]
    fn vocabulary_matches_the_parser() {
        const DISPATCHED: &[&str] = &[
            // parse_item
            "atomic",
            "opaque",
            "template",
            "program",
            "form",
            "pattern",
            "fragment",
            "subprogram",
            "fault",
            "register",
            "choice",
            // parse_stmt
            "let",
            "atomic_cmpxchg",
            "store_excl",
            "writeback",
            "table_lookup",
            "transaction",
            "progress",
            "commit",
            "phase",
            "jump",
            "branch",
            "call",
            "return",
            "trap",
            "fence",
            "write",
            "store_cond",
            "probe_write",
            "store",
            "emit_flags",
            "flags",
            "static",
            "expand",
            "when",
            "finish",
            // parse_rvalue
            "atomic_rmw",
            "load_excl",
            "read",
            "load_cond",
            "load",
            "const",
            "select",
            "binop",
            "unop",
            "extend",
            "snapshot",
            "zext",
            "sext",
            "trunc",
            "vec_binop",
            "vec_unop",
            "vec_compare",
            "lut",
            "vec_reduce",
            "vec_broadcast",
            "choose",
            "cmp",
            "vec_extract",
            "vec_insert",
            "vec_blend",
            "with",
            "fp_unop",
            "fp_unop_ex",
            "fp_binop",
            "fp_binop_ex",
            "fp_compare",
            "fp_fma",
            "fp_fma_ex",
            "fp_convert",
            "fp_convert_ex",
            "fp_to_int",
            "fp_to_int_ex",
            "int_to_fp",
            "int_to_fp_ex",
            "vec_fp_binop",
            "vec_fp_unop_ex",
            "vec_fp_fma_ex",
            "vec_fp_convert_ex",
            "vec_fp_to_int_ex",
            "vec_int_to_fp_ex",
            "vec_resize",
            "funnel_shift",
            "vec_funnel_shift",
            "eval_cond",
            "effective_address",
        ];
        let missing: Vec<_> = DISPATCHED
            .iter()
            .copied()
            .filter(|word| lookup(word).is_none())
            .collect();
        assert!(
            missing.is_empty(),
            "undocumented parser keywords: {missing:?}"
        );
    }

    #[test]
    fn every_operator_group_is_populated() {
        for kind in [Group::BinOp, Group::UnOp, Group::CmpOp, Group::FpBinOp] {
            assert!(group(kind).count() > 1, "{kind:?} is empty");
        }
    }

    #[test]
    fn reserved_words_exclude_ordinary_operator_names() {
        assert!(is_reserved("let"));
        assert!(is_reserved("binop"));
        // `add` is an operator name, not a statement keyword: a `let add = ..;`
        // binding is legal and rename must not refuse it.
        assert!(!is_reserved("add"));
    }
}
