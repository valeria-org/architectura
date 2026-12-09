//! Untyped syntax tree for Asem.
//!
//! This is the direct product of [`crate::parser`]. It is intentionally close to
//! the source: names are still strings, operator/width references are
//! unresolved, and template instantiation has not happened. Resolution, type
//! checking, and lowering all consume this tree in [`crate::lower`].

use crate::diag::Span;

/// A syntax node paired with the source span it was parsed from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spanned<T> {
    pub node: T,
    pub span: Span,
}

impl<T> Spanned<T> {
    #[must_use]
    pub const fn new(node: T, span: Span) -> Self {
        Self { node, span }
    }
}

/// A complete parsed `.asem` file.
#[derive(Clone, Debug)]
pub struct File {
    pub language: LanguageHeader,
    pub module: Spanned<String>,
    /// `import "PATH";` declarations, in source order: files (relative to
    /// this one) whose declarations — fragments, templates, registers, faults,
    /// tables, choices, opaque intrinsics, atomic events — this unit may use.
    pub imports: Vec<Spanned<String>>,
    /// File-level `@lint` opt-in.
    pub lint: bool,
    /// File-level `@allow(...)` lint suppressions.
    pub allows: Vec<Spanned<String>>,
    pub items: Vec<Item>,
}

/// The mandatory `language asem <version>;` preamble.
#[derive(Clone, Debug)]
pub struct LanguageHeader {
    pub dialect: Spanned<String>,
    pub version: Spanned<String>,
}

#[derive(Clone, Debug)]
pub enum Item {
    AtomicEvent(AtomicEventDecl),
    OpaqueIntrinsic(OpaqueIntrinsicDecl),
    Template(TemplateDecl),
    Fragment(FragmentDecl),
    Program(ProgramDecl),
    // Boxed: `FormDecl` is 800 bytes against 320 for the next-largest
    // variant, and `Item` is held by the vector-full for an entire file.
    Form(Box<FormDecl>),
    Pattern(PatternDecl),
    Subprogram(SubprogramDecl),
    Fault(FaultDecl),
    Register(RegisterDecl),
    Choice(ChoiceDecl),
    Table(TableDecl),
    // Boxed: three statement blocks plus header fields.
    WriteHook(Box<WriteHookDecl>),
}

/// `choice NAME = <kind> [scope <s>] [key <n>] [values(n, ...)] : bits<W>;`
/// — a named, reusable architectural choice contract.
#[derive(Clone, Debug)]
pub struct ChoiceDecl {
    pub name: Spanned<String>,
    pub kind: Spanned<String>,
    pub scope: Option<Spanned<String>>,
    pub key: Option<Spanned<i64>>,
    pub values: Option<Vec<Spanned<i64>>>,
    pub width: Spanned<i64>,
    pub span: Span,
}

/// `write_hook NAME on register BANK max_bits N { … }`: a dispatch-time
/// transformer bracketing every write to a `BANK` register (see
/// `architectura_core::write_hook`). Template slots are hook-relative.
#[derive(Clone, Debug)]
pub struct WriteHookDecl {
    pub name: Spanned<String>,
    /// The `register NAME = … count N;` bank whose members are hooked.
    pub register: Spanned<String>,
    pub max_bits: Spanned<i64>,
    /// `identity "…{mnemonic}…{hash}…";`
    pub identity: Spanned<String>,
    /// `list_spill @slot(FIRST) count N;`
    pub list_spill: Option<(Spanned<i64>, Spanned<i64>)>,
    /// `prologue { … }` (optional).
    pub prologue: Vec<Stmt>,
    /// `before_write(TARGET) { … }`.
    pub before_target: Spanned<String>,
    pub before_write: Vec<Stmt>,
    /// `after_write(TARGET, GUARD) { … }`.
    pub after_target: Spanned<String>,
    pub after_guard: Spanned<String>,
    pub after_write: Vec<Stmt>,
    pub span: Span,
}

/// The register operand of `decoded operand …`: a decoded operand index, or
/// inside a `write_hook` the hook's written-register parameter.
#[derive(Clone, Debug)]
pub enum DecodedOperandRef {
    Index(Spanned<i64>),
    HookTarget(Spanned<String>),
}

/// A module-scoped, fully typed structured opaque contract.
///
/// The declaration stores the owned core descriptor directly: Asem does not
/// introduce a second, lossy interpretation of opaque effects.
#[derive(Clone, Debug)]
pub struct OpaqueIntrinsicDecl {
    pub name: Spanned<String>,
    pub spec: architectura_core::OpaqueIntrinsicSpec,
    /// Source form of `spec.registers`. Named-register targets (`register`/
    /// `flag`/`storage`) name an architectural register that is only
    /// resolvable once the compile-time register environment is known, so
    /// `spec.registers` is built as an empty placeholder at parse time and
    /// `lower_file` overwrites it from this field before leaking the spec.
    /// Aggregate targets (`all_flags`/`all_registers`/`all_architectural_state`)
    /// need no such resolution and pass straight through.
    pub registers_decl: Vec<OpaqueRegisterEffectDecl>,
    pub span: Span,
}

/// Source form of one `registers:` entry in an `opaque intrinsic` declaration.
#[derive(Clone, Debug)]
pub struct OpaqueRegisterEffectDecl {
    pub target: OpaqueRegisterTargetDecl,
    pub effect: architectura_core::OpaqueRegisterEffectKind,
    pub span: Span,
}

/// A `registers:` target, before register-name resolution.
#[derive(Clone, Debug)]
pub enum OpaqueRegisterTargetDecl {
    /// `all_flags` / `all_registers` / `all_architectural_state` — data-free,
    /// already the final core type.
    Aggregate(architectura_core::OpaqueRegisterTarget),
    /// `register(NAME) : bits<W>` — a named architectural register slice.
    Register {
        name: Spanned<String>,
        width: Spanned<i64>,
    },
    /// `flag(NAME)` — a named one-bit architectural flag.
    Flag { name: Spanned<String> },
    /// `storage(NAME)` — a named physical storage cell of unknown width.
    Storage { name: Spanned<String> },
}

/// A module-scoped atomic memory-event contract.
#[derive(Clone, Debug)]
pub struct AtomicEventDecl {
    pub name: Spanned<String>,
    pub memory_operand: Spanned<i64>,
    pub ordering: Spanned<architectura_core::vm::MemoryOrderingSource>,
    pub unit: Spanned<architectura_core::AtomicUnit>,
    pub scope: Spanned<architectura_core::AtomicScope>,
    pub domain: Spanned<architectura_core::AtomicDomain>,
    pub interleaving: Spanned<architectura_core::AtomicInterleaving>,
    pub reservation: Spanned<architectura_core::ReservationAction>,
    /// Optional `privilege: current|unprivileged;` (default `current`).
    pub privilege: Option<Spanned<architectura_core::MemoryPrivilegePolicy>>,
    pub span: Span,
}

/// A named, non-routed semantic program referenced by runtime control effects.
///
/// Subprograms are emitted as private Rust statics and never appear in the
/// generated mnemonic resolver. REP bodies and latches use this form.
#[derive(Clone, Debug)]
pub struct SubprogramDecl {
    pub name: Spanned<String>,
    pub slots: Option<Spanned<i64>>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// `register <name> = <kind> <cid> [arch <n>] [offset <bits>];` — a source-declared
/// architectural register, so a file naming registers is self-contained and
/// CLI-checkable. A compile-time [`crate::RegisterEnv`] entry of the same name
/// takes precedence (it carries the architecture's real ids).
#[derive(Clone, Debug)]
pub struct RegisterDecl {
    pub name: Spanned<String>,
    pub kind: Spanned<String>,
    pub cid: Spanned<i64>,
    pub arch: Option<Spanned<i64>>,
    pub offset: Option<Spanned<i64>>,
    /// `count N` — the declaration names a bank of `N` consecutive registers
    /// (`cid .. cid + N`), indexable as `NAME[INDEX]`.
    pub count: Option<Spanned<i64>>,
    /// Optional `: bits<W>` architectural width, required when `fields` is non-empty.
    pub bits: Option<Spanned<i64>>,
    /// Optional `{ FIELD: [HI:LO], BIT: [B], ... }` named bitfield layout.
    pub fields: Vec<RegisterFieldDecl>,
    pub span: Span,
}

/// One named bit or bit-range inside a [`RegisterDecl`].
#[derive(Clone, Debug)]
pub struct RegisterFieldDecl {
    pub name: Spanned<String>,
    pub hi: Spanned<i64>,
    pub lo: Spanned<i64>,
    pub span: Span,
}

/// `fault <name> = "<mnemonic>" trigger <trigger> class <class>;` — a module-
/// scoped fault-kind declaration referenced by `fault <name> when ...`.
#[derive(Clone, Debug)]
pub struct FaultDecl {
    pub name: Spanned<String>,
    pub mnemonic: Spanned<String>,
    pub trigger: Spanned<String>,
    pub class: Spanned<String>,
    pub span: Span,
}

/// A semantic body taking no compile-time parameters. Unlike a `template`, any
/// variation (operator, flags, extend) comes from the dispatching `SemEntry`
/// at runtime via the entry-parameterized micro-ops.
#[derive(Clone, Debug)]
pub struct PatternDecl {
    pub name: Spanned<String>,
    /// Optional `@revision(n)` semantic-contract revision.
    pub revision: Option<Spanned<i64>>,
    /// Optional `@slots(n)` value-slot capacity, including intentionally unused slots.
    pub slots: Option<Spanned<i64>>,
    /// Optional `@identity("…")` explicit semantic identity.
    pub identity: Option<Spanned<String>>,
    /// `@no_hoist`: keep loop-invariant ops inside their `static for` body.
    pub no_hoist: bool,
    /// `@exact`: emit the body exactly as written — no loop-invariant hoisting
    /// and no dead-value check.
    pub exact: bool,
    /// Optional `@fidelity(…)` authored program fidelity.
    pub fidelity: Option<Spanned<architectura_core::ProgramFidelity>>,
    /// `@preserve_form`: the program is a preserved-form opaque boundary.
    pub preserve_form: bool,
    pub lint: bool,
    pub allows: Vec<Spanned<String>>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// The static kind of a template type parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaKind {
    BinOp,
    UnOp,
    /// `cmp` — an integer comparison (`eq`, `ult`, …).
    Cmp,
    /// `fp_binop` — a floating-point binary operator (`add`, `minnm`, …).
    FpBinOp,
    /// `fp_unop` — a floating-point unary operator (`sqrt`, `abs`, …).
    FpUnOp,
    /// `opaque` — a declared opaque intrinsic name.
    Opaque,
    /// `round` — a static rounding mode for `round(static R)`.
    Round,
    /// `signedness` — `signed` or `unsigned` for the integer/FP conversions.
    Signedness,
}

/// `signed` / `unsigned`, or a `signedness` template/fragment parameter.
#[derive(Clone, Debug)]
pub enum Signedness {
    Signed,
    Unsigned,
    Param(Spanned<String>),
}

/// The static type of a template value parameter. Only `width` exists so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueMetaType {
    Width,
}

#[derive(Clone, Debug)]
pub struct TypeParam {
    pub name: Spanned<String>,
    pub kind: Spanned<MetaKind>,
}

#[derive(Clone, Debug)]
pub struct ValueParam {
    pub name: Spanned<String>,
    pub ty: Spanned<ValueMetaType>,
}

/// A named statement block spliced verbatim at each `expand` site.
///
/// Asem has no inline templates — a `template` is a whole program — so a
/// statement sequence reused across programs had no way to be written once. The
/// MXCSR exception-status fold is the motivating case: fourteen lines repeated
/// per template, and repeating it across the conversion families would have
/// meant roughly fifty copies.
///
/// A fragment without a parameter list is a *splice*: its free names resolve
/// in the caller's scope at the expansion site, so the interface is simply
/// which names it reads, and names the fragment itself binds must not already
/// exist at the splice point — silently reusing a caller's slot is exactly the
/// bug this would otherwise introduce.
///
/// A fragment *with* a parameter list (`fragment f(x: bits<64>, n: const) ->
/// (out) { … }`, the list may be empty) is *hygienic*: every value name it
/// uses is a parameter, an output, or a local. Locals are private to one
/// expansion, so the fragment can be expanded any number of times in one
/// scope. A value parameter aliases the caller's binding (a `let` of it
/// updates the caller's slot in place); an output binds the caller's name.
#[derive(Clone, Debug)]
pub struct FragmentDecl {
    pub name: Spanned<String>,
    /// `None` for a splice fragment, `Some` (possibly empty) for a hygienic one.
    pub params: Option<Vec<FragmentParam>>,
    /// `-> (a, b)`: the fragment's output names (hygienic fragments only).
    pub outputs: Vec<Spanned<String>>,
    /// `@retain_slots`: each expansion's locals stay private names but keep
    /// their slots afterwards, so later bindings allocate exactly as if the
    /// body had been written inline.
    pub retain_slots: bool,
    pub allows: Vec<Spanned<String>>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// The kind of a hygienic fragment parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FragmentParamKind {
    /// A caller value binding. Typed parameters also carry a checked width.
    Value,
    /// `z: array` — a caller value array (aliased): `z[k]` in the body is the
    /// caller's element `ARG[k]`.
    Array,
    /// `n: const` / `n: width` — a compile-time meta-expression.
    Meta,
    /// `p: pred` — a static predicate (`is_vector`, …) or a constant; `static
    /// if p` in the body emits that predicate's `StaticIf` or picks an arm.
    Pred,
    /// `k: fault` — a declared fault name.
    Fault,
    /// `r: reg` — a register name.
    Register,
    /// `op: binop` — a binary operator.
    BinOp,
    /// `op: unop` — a unary operator.
    UnOp,
    /// `c: cmp`, `f: fp_binop`, `f: fp_unop`, `i: opaque`, `r: round`,
    /// `s: signedness` — a name substituted at each use.
    Name(MetaKind),
}

#[derive(Clone, Debug)]
pub struct FragmentParam {
    pub name: Spanned<String>,
    pub kind: FragmentParamKind,
    pub width: Option<MetaExpr>,
    pub inout: bool,
}

#[derive(Clone, Debug)]
pub struct FragmentArg {
    pub value: MetaExpr,
    pub inout: bool,
}

/// `expand NAME;` / `expand NAME(args) [-> (outs)];` — splice a
/// [`FragmentDecl`]'s statements here.
#[derive(Clone, Debug)]
pub struct ExpandStmt {
    pub name: Spanned<String>,
    /// `None` for `expand NAME;`, `Some` for a call with an argument list.
    pub args: Option<Vec<FragmentArg>>,
    /// `-> (a @slot(n), b)`: caller names bound to the fragment's outputs.
    pub outputs: Vec<(Spanned<String>, Option<Spanned<i64>>)>,
    pub span: Span,
}
/// An EVM operand stack transition. Inputs are listed top first. A peek
/// pushes the very same word the decoder selected, without consuming it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StackEffectDecl {
    Apply {
        inputs: Vec<Spanned<String>>,
        output: Option<Spanned<String>>,
    },
    Peek {
        value: Spanned<String>,
    },
    /// Exchange the top and decoder-selected deeper word, without changing SP.
    Swap,
}

/// A reusable, parameterized semantic template body.
#[derive(Clone, Debug)]
pub struct TemplateDecl {
    pub name: Spanned<String>,
    pub type_params: Vec<TypeParam>,
    pub value_params: Vec<ValueParam>,
    /// When present, `body` already includes the corresponding checked stack
    /// reads and commits; the declaration also describes the analysis transfer.
    pub stack_effect: Option<StackEffectDecl>,
    /// Optional `@identity("…")` explicit semantic identity for every
    /// instantiation (a program's own `@identity` overrides it).
    pub identity: Option<Spanned<String>>,
    /// `@no_hoist` for every instantiation.
    pub no_hoist: bool,
    /// `@exact` for every instantiation.
    pub exact: bool,
    /// `@fidelity(…)` for every instantiation (a program's own overrides it).
    pub fidelity: Option<Spanned<architectura_core::ProgramFidelity>>,
    /// `@preserve_form` for every instantiation.
    pub preserve_form: bool,
    pub lint: bool,
    pub allows: Vec<Spanned<String>>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// The dispatch namespace a mnemonic route belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RouteKind {
    /// The ordinary, non-LOCK-sensitive mnemonic route.
    #[default]
    Ordinary,
    /// An atomic or otherwise LOCK-sensitive route for the same mnemonic.
    Atomic,
}

/// A concrete program produced by instantiating a template.
#[derive(Clone, Debug)]
pub struct ProgramDecl {
    /// The generated Rust `static` symbol (e.g. `KANDB`).
    pub symbol: Spanned<String>,
    /// Optional `@slots(n)` value-slot capacity, including intentionally unused slots.
    pub slots: Option<Spanned<i64>>,
    /// Optional `@identity("…")` explicit semantic identity.
    pub identity: Option<Spanned<String>>,
    /// `@no_hoist`: keep loop-invariant ops inside their `static for` body.
    pub no_hoist: bool,
    /// `@exact`: no loop-invariant hoisting and no dead-value check.
    pub exact: bool,
    /// Optional `@fidelity(…)`; overrides the template's.
    pub fidelity: Option<Spanned<architectura_core::ProgramFidelity>>,
    /// `@preserve_form`: the program is a preserved-form opaque boundary.
    pub preserve_form: bool,
    pub lint: bool,
    pub allows: Vec<Spanned<String>>,
    /// The decoder mnemonic route (e.g. `"KANDB"`).
    pub route: Spanned<String>,
    /// The route namespace; omitted route modifiers default to ordinary.
    pub route_kind: RouteKind,
    pub template: Spanned<String>,
    pub type_args: Vec<Spanned<String>>,
    pub width_args: Vec<Spanned<i64>>,
    /// Optional `compound(..)` clause declaring the ordered execute-once phases
    /// of a non-delay compound instruction.
    pub compound: Vec<CompoundMemberDecl>,
    pub span: Span,
}

/// One legal machine realization of a routed semantic program.
///
/// Forms are intentionally separate from program bodies.  A program describes
/// architectural behavior; a form describes which encoded operand shapes may
/// realize it for lifting or lowering.  The architecture crate validates the
/// decoder spelling and architecture-local details against its decoder.
#[derive(Clone, Debug)]
pub struct FormDecl {
    pub name: Spanned<String>,
    /// Symbol of the routed semantic declaration this form realizes.
    pub semantic: Spanned<String>,
    pub decoder: Spanned<String>,
    pub family: Spanned<String>,
    pub modes: Vec<Spanned<i64>>,
    pub features: Vec<Spanned<String>>,
    pub lowering: Option<Spanned<String>>,
    pub operands: Vec<FormOperandDecl>,
    /// Fixed-register constraints for explicit operands (for example x87 ST0).
    pub fixed_operands: Vec<FormFixedOperandDecl>,
    /// Named non-explicit architectural inputs/outputs.
    pub implicit_operands: Vec<FormImplicitOperandDecl>,
    /// EVEX-style predicate-mask decorator, if the form admits one.
    pub mask: Option<FormMaskDecoratorDecl>,
    /// Standalone SAE decorator availability; embedded rounding separately
    /// carries its SAE-implying rounding controls.
    pub sae: Option<Spanned<architectura_core::FormDecoratorAvailability>>,
    pub embedded_rounding: Vec<Spanned<architectura_core::FormRoundingMode>>,
    pub prefixes: FormPrefixesDecl,
    pub vsib: Vec<FormVsibAddressDecl>,
    pub evex_b: Option<FormEvexBDecl>,
    pub immediates: Vec<FormImmediateEncodingDecl>,
    pub upper_lane_writes: Vec<FormUpperLaneWriteDecl>,
    pub operand_alternatives: Vec<FormOperandEncodingAlternativeDecl>,
    pub memory_effects: Vec<FormMemoryEffectDecl>,
    pub addresses: Vec<FormAddressEncodingDecl>,
    /// Knights Corner `mvex operand N ...;` transform contracts.
    pub mvex_operands: Vec<FormMvexOperandDecl>,
    /// Knights Corner `mvex eviction_hint ...;`; required exactly when
    /// `mvex_operands` is non-empty.
    pub mvex_eviction_hint: Option<Spanned<architectura_core::FormMvexEvictionHint>>,
    pub allows: Vec<Spanned<String>>,
    pub span: Span,
}

/// One ordered explicit operand in a [`FormDecl`].
#[derive(Clone, Debug)]
pub struct FormOperandDecl {
    pub index: Spanned<i64>,
    pub access: Spanned<architectura_core::FormOperandAccess>,
    pub kind: Spanned<architectura_core::FormOperandKind>,
    pub register_class: Spanned<architectura_core::FormRegisterClass>,
    pub bits: Spanned<i64>,
    pub value_extension: Option<FormValueExtensionDecl>,
    pub register_write: Option<FormRegisterWriteDecl>,
    pub span: Span,
}

/// The width-changing contract for a semantic input value.
#[derive(Clone, Debug)]
pub struct FormValueExtensionDecl {
    pub extension: Spanned<architectura_core::FormValueExtension>,
    pub bits: Spanned<i64>,
    pub span: Span,
}

/// The parent-register effect of a writable register realization.
#[derive(Clone, Debug)]
pub struct FormRegisterWriteDecl {
    pub parent_bits: Spanned<i64>,
    pub extension: Spanned<architectura_core::FormRegisterWriteExtension>,
    pub span: Span,
}

/// `fixed operand N "REGISTER";` — a symbolic fixed-register constraint on an
/// explicit register-capable operand.
#[derive(Clone, Debug)]
pub struct FormFixedOperandDecl {
    pub operand: Spanned<i64>,
    pub register: Spanned<String>,
    pub span: Span,
}

/// One named non-explicit architectural form input/output.
#[derive(Clone, Debug)]
pub struct FormImplicitOperandDecl {
    pub name: Spanned<String>,
    pub kind: Spanned<architectura_core::FormImplicitOperandKind>,
    pub access: Spanned<architectura_core::FormOperandAccess>,
    pub register_class: Spanned<architectura_core::FormRegisterClass>,
    pub bits: Option<Spanned<i64>>,
    pub span: Span,
}

/// An EVEX predicate-mask decorator applying to one explicit destination.
#[derive(Clone, Debug)]
pub struct FormMaskDecoratorDecl {
    pub operand: Spanned<i64>,
    pub bits: Spanned<i64>,
    pub availability: Spanned<architectura_core::FormDecoratorAvailability>,
    pub zeroing: Spanned<architectura_core::FormDecoratorAvailability>,
    pub span: Span,
}

/// Source form of independent x86 prefix admission.
#[derive(Clone, Debug, Default)]
pub struct FormPrefixesDecl {
    pub lock: Option<Spanned<architectura_core::FormDecoratorAvailability>>,
    pub rep: Option<Spanned<architectura_core::FormDecoratorAvailability>>,
    pub repne: Option<Spanned<architectura_core::FormDecoratorAvailability>>,
}

/// One vector-scaled-index address contract attached to an explicit operand.
#[derive(Clone, Debug)]
pub struct FormVsibAddressDecl {
    pub operand: Spanned<i64>,
    pub index_bits: Spanned<i64>,
    pub vector_bits: Spanned<i64>,
    pub span: Span,
}

/// Exact purpose of an EVEX.b field.
#[derive(Clone, Debug)]
pub enum FormEvexBDecl {
    /// Memory broadcast; with `register`, EVEX.b on the all-register
    /// realization selects that rounding/SAE meaning instead.
    Broadcast {
        operand: Spanned<i64>,
        element_bits: Spanned<i64>,
        register: Option<Spanned<architectura_core::FormEvexBRegisterMeaning>>,
        availability: Spanned<architectura_core::FormDecoratorAvailability>,
        span: Span,
    },
    EmbeddedRounding {
        availability: Spanned<architectura_core::FormDecoratorAvailability>,
        span: Span,
    },
    SuppressAllExceptions {
        availability: Spanned<architectura_core::FormDecoratorAvailability>,
        span: Span,
    },
}

/// `mvex operand N convert(CONVERSION bits<W>, ...) swizzle(SWIZZLE, ...);` —
/// the `MVEX.SSS` memory conversions (with access widths) and register
/// swizzles one explicit operand admits.
#[derive(Clone, Debug)]
pub struct FormMvexOperandDecl {
    pub operand: Spanned<i64>,
    pub conversions: Vec<(Spanned<architectura_core::FormMvexConversion>, Spanned<i64>)>,
    pub swizzles: Vec<Spanned<architectura_core::FormMvexSwizzle>>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct FormImmediateEncodingDecl {
    pub operand: Spanned<i64>,
    pub domain: Spanned<architectura_core::FormImmediateDomain>,
    pub priority: Spanned<i64>,
    /// Optional exact encoded value admitted for this immediate realization.
    pub constant: Option<Spanned<i64>>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct FormUpperLaneWriteDecl {
    pub operand: Spanned<i64>,
    pub parent_bits: Spanned<i64>,
    pub behavior: Spanned<architectura_core::FormUpperLaneBehavior>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct FormOperandEncodingAlternativeDecl {
    pub operand: Spanned<i64>,
    pub kind: Spanned<architectura_core::FormOperandKind>,
    pub register_class: Spanned<architectura_core::FormRegisterClass>,
    pub bits: Spanned<i64>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum FormMemoryTargetDecl {
    Operand(Spanned<i64>),
    Implicit(Spanned<String>),
}

#[derive(Clone, Debug)]
pub struct FormMemoryEffectDecl {
    pub target: FormMemoryTargetDecl,
    pub access: Spanned<architectura_core::FormOperandAccess>,
    pub fault: Spanned<architectura_core::FormMemoryFault>,
    pub alias: Spanned<architectura_core::FormMemoryAlias>,
    pub atomicity: Spanned<architectura_core::FormMemoryAtomicity>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct FormAddressEncodingDecl {
    pub operand: Spanned<i64>,
    pub kind: Spanned<architectura_core::FormAddressKind>,
    pub address_sizes: Vec<Spanned<i64>>,
    pub override_availability: Spanned<architectura_core::FormDecoratorAvailability>,
    pub displacement_bits: Option<Spanned<i64>>,
    pub span: Span,
}

/// One phase of a `compound(..)` clause: a role plus the inclusive range of
/// top-level program ops that implement it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompoundMemberDecl {
    pub role: CompoundRoleDecl,
    /// Inclusive first top-level op index.
    pub first: Spanned<i64>,
    /// Inclusive last top-level op index.
    pub last: Spanned<i64>,
    pub span: Span,
}

/// The three roles `architectura_core::CompoundMemberRole` distinguishes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompoundRoleDecl {
    Operation(i64),
    MemoryAccess(i64),
    Completion,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Let(LetStmt),
    OpaqueIntrinsic(OpaqueIntrinsicStmt),
    AtomicCmpxchg(AtomicCmpxchgStmt),
    StoreExcl(StoreExclStmt),
    Transaction(TransactionStmt),
    Progress(ProgressStmt),
    Commit(CommitStmt),
    Phase(PhaseStmt),
    /// Temporaries introduced by an inline `select` arm, evaluated eagerly.
    SelectArm {
        body: Vec<Stmt>,
        span: Span,
    },
    Control(ControlStmt),
    Fence(FenceStmt),
    /// Clear one local reservation monitor; no byte access or memory fence.
    ClearReservation(Spanned<architectura_core::ReservationId>),
    Write(WriteStmt),
    WriteMasked(WriteMaskedStmt),
    WriteWriteMask(WriteWriteMaskStmt),
    WriteReg(WriteRegStmt),
    WriteField(WriteFieldStmt),
    WriteDecodedReg(WriteDecodedRegStmt),
    WriteFlag(WriteFlagStmt),
    Store(StoreStmt),
    StoreCond(StoreCondStmt),
    ProbeWrite(ProbeWriteStmt),
    EmitFlags(EmitFlagsStmt),
    Flags(FlagsStmt),
    StaticIf(StaticIfStmt),
    StaticFor(StaticForStmt),
    Expand(ExpandStmt),
    When(WhenStmt),
    Fault(FaultStmt),
    Finish(FinishStmt),
    Writeback(WritebackStmt),
    VectorTableLookup(VectorTableLookupStmt),
    Structured(StructuredStmt),
    /// `require COND "reason";`
    Require(RequireStmt),
    /// `store linear(ADDR, V);` / `store_cond linear(ADDR, V, C);`
    StoreLinear(StoreLinearStmt),
}

#[derive(Clone, Debug)]
pub struct PhaseStmt {
    pub role: CompoundRoleDecl,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// `require COND "reason";` — continue only if the one-bit `COND` holds;
/// otherwise execution stops as unsupported (`MicroOpRef::Require`).
#[derive(Clone, Debug)]
pub struct RequireStmt {
    pub condition: Spanned<String>,
    pub reason: Spanned<String>,
    pub span: Span,
}

/// A store to an untranslated linear address (`MicroOpRef::StoreLinear`).
#[derive(Clone, Debug)]
pub struct StoreLinearStmt {
    pub address: Spanned<String>,
    pub value: Spanned<String>,
    pub condition: Option<Spanned<String>>,
    pub span: Span,
}

/// `writeback operand N;` — commit a memory operand's decoded pre-/post-index
/// address-register update (a no-op for the plain-offset addressing form).
#[derive(Clone, Debug)]
pub struct WritebackStmt {
    pub operand: Spanned<i64>,
    pub span: Span,
}

/// `table_lookup [preserving] operand D <- operand T, operand I;` — per-lane
/// byte-table lookup against a register-list table operand (`TBL`/`TBX`).
/// `preserving` sets `preserve_out_of_range` (TBX keeps the prior destination
/// byte for out-of-range indices; plain `table_lookup`/TBL zeroes it).
#[derive(Clone, Debug)]
pub struct VectorTableLookupStmt {
    pub dst: Spanned<i64>,
    pub table: Spanned<i64>,
    pub indices: Spanned<i64>,
    pub preserve_out_of_range: bool,
    pub span: Span,
}

/// `structured_load(list: operand L, mem: operand M, interleave: B, replicate: B);`
/// / `structured_store(list: operand L, mem: operand M, interleave: B);` — NEON
/// `LD1`–`LD4`/`LD1R`–`LD4R`/`ST1`–`ST4` over a decoded register-list operand.
/// Operand indices are meta-expressions folded to a constant.
#[derive(Clone, Debug)]
pub struct StructuredStmt {
    pub store: bool,
    pub list: MetaExpr,
    pub mem: MetaExpr,
    pub interleave: bool,
    pub replicate: bool,
    pub span: Span,
}

/// `opaque (dst, ...) = intrinsic(arg, ...) : bits<W>;`
///
/// All destinations are allocated before the one structured invocation is
/// emitted, preserving joint multi-output dataflow.
#[derive(Clone, Debug)]
pub struct OpaqueIntrinsicStmt {
    pub destinations: Vec<Spanned<String>>,
    /// Parallel to `destinations`: an optional `@slot(n)` pin for each.
    pub destination_slots: Vec<Option<Spanned<i64>>>,
    pub intrinsic: Spanned<String>,
    pub arguments: Vec<Spanned<String>>,
    pub width: MetaExpr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct AtomicCmpxchgStmt {
    pub old: Spanned<String>,
    pub success: Spanned<String>,
    pub old_slot: Option<Spanned<i64>>,
    pub success_slot: Option<Spanned<i64>>,
    pub address: Spanned<String>,
    pub expected: Spanned<String>,
    pub desired: Spanned<String>,
    pub event: Spanned<String>,
    pub failure_ordering: Spanned<architectura_core::vm::CompareExchangeFailureOrderingSource>,
    pub writeback_on_failure: bool,
    pub width: MetaExpr,
    pub span: Span,
}

/// `store_excl (success) = (addr, value) using EVENT : bits<W>;` — a
/// store-conditional against a previously-established exclusive-monitor
/// reservation (ARM `STXR`, RISC-V `SC`, PPC `stwcx.`). `success` is bound as a
/// fresh one-bit value; `W` is the width of the stored data (not of `success`).
#[derive(Clone, Debug)]
pub struct StoreExclStmt {
    pub success: Spanned<String>,
    pub address: Spanned<String>,
    pub value: Spanned<String>,
    pub event: Spanned<String>,
    pub width: MetaExpr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct TransactionStmt {
    pub model: Spanned<architectura_core::TransactionModel>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct ProgressStmt {
    pub model: Spanned<architectura_core::ProgressModel>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct CommitStmt {
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum ControlTarget {
    Direct(MetaExpr),
    Indirect(Spanned<String>),
    /// `direct(M) mode KIND` / `indirect(V) mode KIND`: the target selects
    /// the CPU mode named by `mode` (x86 far transfers: `mode dynamic`).
    Moded {
        target: Box<ControlTarget>,
        mode: Spanned<architectura_core::ModeSwitch>,
    },
}

#[derive(Clone, Debug)]
pub enum ControlEffect {
    Jump {
        target: ControlTarget,
    },
    Branch {
        condition: Spanned<String>,
        target: ControlTarget,
    },
    Call {
        target: ControlTarget,
        /// The authored link value; `None` for `link next_instruction`, whose
        /// link is the next instruction's address with no authored write.
        link: Option<Spanned<String>>,
        timing: Spanned<architectura_core::LinkTiming>,
    },
    Return {
        target: Option<Spanned<String>>,
        /// `return V mode KIND`: the return lands in the named CPU mode.
        mode: Option<Spanned<architectura_core::ModeSwitch>>,
    },
    Trap {
        fault: Spanned<String>,
        /// Optional architectural immediate carried by the trap. Absence is
        /// the backward-compatible payload-free form (`trap <fault>;`).
        payload: Option<Spanned<architectura_core::TrapPayloadSpec>>,
        condition: Option<Spanned<String>>,
    },
    /// `switch SEL : bits<W> { case K to direct(M); … default to direct(M); }`
    ///
    /// A multiway transfer on an integer selector: each case constant is an
    /// exact `W`-bit value with a direct target, and the default takes any
    /// other value. Targets are direct because the table is data of the
    /// program, not a computed value.
    Switch {
        selector: Spanned<String>,
        width: MetaExpr,
        cases: Vec<(Spanned<i64>, ControlTarget)>,
        default: ControlTarget,
    },
    /// `stop halt;` / `stop wait;` / `stop unreachable;`
    ///
    /// Execution stops at this instruction and nothing follows it: the
    /// machine halts (the EVM's `STOP` and `RETURN` end the message call),
    /// waits, or cannot architecturally get here.
    Stop {
        reason: Spanned<architectura_core::ControlStopReason>,
    },
}

#[derive(Clone, Debug)]
pub struct ControlStmt {
    pub effect: ControlEffect,
    pub span: Span,
}

/// `fence <kind> <ordering> <access>;`
///
/// Scope, domain, and completion use the established x86 fence defaults during
/// lowering: system, full-system, and complete-accesses.
#[derive(Clone, Debug)]
pub struct FenceStmt {
    pub request: FenceRequestKind,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum FenceRequestKind {
    Explicit {
        kind: Spanned<architectura_core::FenceKind>,
        ordering: Spanned<architectura_core::MemoryOrdering>,
        access: Spanned<architectura_core::FenceAccess>,
        /// `completion …` clause; `complete_accesses` when omitted.
        completion: Spanned<architectura_core::FenceCompletion>,
    },
    /// `fence instruction;` — the decoder supplies the fence's actual
    /// kind/ordering/scope/access at runtime (e.g. ARM `DMB`/`DSB`/`ISB`,
    /// whose barrier option is a decoded operand, not fixed by the mnemonic).
    /// Lowers to `FenceSpec::Instruction` with a fully-unknown fallback.
    Instruction,
}

/// `fault <name> when <cond>;` (guarded trap) or `fault <name>;` (unconditional,
/// terminal). `cond` is a one-bit value slot.
#[derive(Clone, Debug)]
pub struct FaultStmt {
    pub name: Spanned<String>,
    pub condition: Option<Spanned<String>>,
    /// `code V`: the guarded fault's 32-bit error code (`TrapIfCode`).
    pub code: Option<Spanned<String>>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct LetStmt {
    pub name: Spanned<String>,
    /// Optional exact destination slot: `let name @slot(n) = ...;`.
    pub slot: Option<Spanned<i64>>,
    pub value: Rvalue,
    pub span: Span,
}

/// `write operand N <- value;`
#[derive(Clone, Debug)]
pub struct WriteStmt {
    /// A meta-expression folded to a constant operand index.
    pub operand: MetaExpr,
    pub value: Spanned<String>,
    /// Compiler-authored stack writes must write exactly one full word.
    pub expected_width: Option<u16>,
    pub span: Span,
}

/// `write masked operand N <- value lanes(E, L);`
#[derive(Clone, Debug)]
pub struct WriteMaskedStmt {
    pub operand: Spanned<i64>,
    pub value: Spanned<String>,
    pub elem_bits: MetaExpr,
    pub lanes: MetaExpr,
    pub span: Span,
}

/// `write write_mask <- value : bits<W>;`
#[derive(Clone, Debug)]
pub struct WriteWriteMaskStmt {
    pub value: Spanned<String>,
    pub width: MetaExpr,
    pub span: Span,
}

/// `write reg <name>[[INDEX]] <- value : bits<W>;`
#[derive(Clone, Debug)]
pub struct WriteRegStmt {
    pub register: Spanned<String>,
    /// `NAME[INDEX]` / `NAME[INDEX; COUNT]` — an element of a register bank.
    pub index: Option<RegIndexAst>,
    pub value: Spanned<String>,
    /// Trailing `raw`: a plain register write (`RegRef::Raw`).
    pub raw: bool,
    pub width: MetaExpr,
    pub span: Span,
}

/// `write field <reg>[[INDEX]].<field> <- value [raw];`
#[derive(Clone, Debug)]
pub struct WriteFieldStmt {
    pub register: Spanned<String>,
    pub index: Option<RegIndexAst>,
    pub field: Spanned<String>,
    pub value: Spanned<String>,
    pub raw: bool,
    pub span: Span,
}

/// `write decoded operand N <- value : bits<W> parent bits<P> <effect>;`
///
/// The destination register is supplied by the decoded instruction operand;
/// the explicit parent clause prevents a consumer from guessing how a narrow
/// architectural slice updates its full register.
#[derive(Clone, Debug)]
pub struct WriteDecodedRegStmt {
    pub operand: DecodedOperandRef,
    pub value: Spanned<String>,
    pub width: MetaExpr,
    pub parent_bits: Spanned<i64>,
    pub extension: Spanned<architectura_core::FormRegisterWriteExtension>,
    pub span: Span,
}

/// `store(addr, value);`
#[derive(Clone, Debug)]
pub struct StoreStmt {
    pub address: Spanned<String>,
    pub value: Spanned<String>,
    /// `volatile [ORDERING]` before the `;`, as on a `load`.
    pub contract: Option<MemoryContractAst>,
    pub span: Span,
}

/// An explicit memory contract on a `load` or `store`: `unprivileged`,
/// `volatile [ORDERING]`, or `ordered ORDERING`. The privilege modifier may
/// precede either other qualifier and is independent of atomicity/volatility.
/// A trailing `guest_atomicity(..)` specifies a guest policy and optional group.
#[derive(Clone, Debug)]
pub struct MemoryContractAst {
    pub volatile: bool,
    pub unprivileged: bool,
    pub ordering: Option<Spanned<String>>,
    /// `space data|code|io` clause; the data space when omitted.
    pub space: Option<Spanned<String>>,
    /// `guest_atomicity(architecture, selector [, group, member, count])`.
    pub atomicity: Option<Spanned<architectura_core::Atomicity>>,
    pub span: Span,
}

/// `store_cond(address, value, condition);` — store only when the one-bit
/// condition is set, without reading memory or merging values.
#[derive(Clone, Debug)]
pub struct StoreCondStmt {
    pub address: Spanned<String>,
    pub value: Spanned<String>,
    pub condition: Spanned<String>,
    pub contract: Option<MemoryContractAst>,
    pub span: Span,
}

/// `probe_write(address) : bits<W>;` or `probe_write(address, condition) :
/// bits<W>;` — fault exactly as a `W`-bit store to `address` would (with the
/// condition: only when the one-bit condition is set), without moving data or
/// changing memory.
#[derive(Clone, Debug)]
pub struct ProbeWriteStmt {
    pub address: Spanned<String>,
    pub condition: Option<Spanned<String>>,
    pub width: MetaExpr,
    pub span: Span,
}

/// `write flag <name> <- value;`
#[derive(Clone, Debug)]
pub struct WriteFlagStmt {
    pub flag: Spanned<String>,
    pub value: Spanned<String>,
    pub span: Span,
}

/// `emit_flags <rule>(result: r, a: x, b: y) : bits<W>;`
///
/// `rule` is either `entry` (drive the shared flag engine from `entry.flags`)
/// or a concrete arithmetic kind such as `logic`.
#[derive(Clone, Debug)]
pub struct EmitFlagsStmt {
    pub rule: Spanned<String>,
    pub result: Spanned<String>,
    pub a: Spanned<String>,
    pub b: Spanned<String>,
    pub width: MetaExpr,
    pub span: Span,
}

/// ```text
/// flags [over(result: r, a: x, b: y) : bits<W>] [when cond] [covers GROUP] {
///     zero      <- zf;
///     carry     <- bit(source, index) when count_inclusive;
///     aux_carry <- undefined;
/// }
/// ```
///
/// One declaration of every status flag's symbolic expression. Each arm names a
/// flag (or a built-in group / `rest`) and gives the one-bit expression that
/// produces it. Coverage of the `covers` group is checked, so a silently omitted
/// flag is a compile error rather than an implicit preserve.
///
/// A block whose arms exactly reproduce a canonical [`architectura_core::ArithKind`]
/// recipe lowers to the single shared flag-engine micro-op; anything else
/// expands to the derived-bit micro-op sequence, in both cases matching the
/// expression shapes `architectura_core::Ctx::emit_flags` builds.
#[derive(Clone, Debug)]
pub struct FlagsStmt {
    /// The canonical `result`/`a`/`b` roles the derived primitives read. Absent
    /// for blocks built only from values, constants, `undefined`, and `preserve`.
    pub roles: Option<FlagRoles>,
    /// Block-level guard: every arm is committed only when this one-bit value is
    /// set, and preserves the architectural prior value otherwise.
    pub guard: Option<Spanned<String>>,
    /// The flag group whose coverage is checked (default `status`).
    pub covers: Option<Spanned<String>>,
    pub arms: Vec<FlagArm>,
    pub span: Span,
}

/// The `over(result: r, a: x, b: y) : bits<W>` header of a [`FlagsStmt`].
#[derive(Clone, Debug)]
pub struct FlagRoles {
    pub result: Spanned<String>,
    pub a: Spanned<String>,
    pub b: Spanned<String>,
    pub width: MetaExpr,
}

/// One `FLAG <- <flag-expr> [when cond];` arm of a [`FlagsStmt`].
#[derive(Clone, Debug)]
pub struct FlagArm {
    pub target: FlagArmTarget,
    pub value: FlagExpr,
    /// Per-arm guard, combined with the block guard by conjunction.
    pub guard: Option<Spanned<String>>,
    pub span: Span,
}

/// What a [`FlagArm`] assigns to.
#[derive(Clone, Debug)]
pub enum FlagArmTarget {
    /// A single named flag.
    Flag(Spanned<String>),
    /// A built-in flag group (`status`, `nzcv`) — every member takes this arm.
    Group(Spanned<String>),
    /// `rest` — every member of the `covers` group not named by another arm.
    Rest(Span),
}

/// A one-bit flag expression.
#[derive(Clone, Debug)]
pub enum FlagExpr {
    /// A role-derived primitive: `zf`, `sf`, `pf`, `carry_add`, `carry_adc`,
    /// `carry_sub`, `borrow_sub`, `borrow_sbb`, `overflow_add`, `overflow_sub`,
    /// `aux_add`/`aux_sub`/`aux`.
    Derived(Spanned<String>),
    /// `bit(V, N)` — bit `N` of the value `V`, at the block's role width.
    Bit {
        value: Spanned<String>,
        index: MetaExpr,
        span: Span,
    },
    /// `msb(V)`, `lsb(V)`, `is_zero(V)`, `parity(V)` — a derived predicate over
    /// an arbitrary value rather than over the `result` role.
    Over {
        name: Spanned<String>,
        value: Spanned<String>,
    },
    /// A bare one-bit let-bound value (today's `write flag` case).
    Value(Spanned<String>),
    /// Literal `0` / `1`.
    Const { value: bool, span: Span },
    /// `not(E)`.
    Not { inner: Box<FlagExpr>, span: Span },
    /// `and`/`or`/`xor`/`xnor`/`eq`/`ne` over two flag expressions.
    Bin {
        op: Spanned<String>,
        lhs: Box<FlagExpr>,
        rhs: Box<FlagExpr>,
        span: Span,
    },
    /// `select(COND, E, E)` — `COND` is a one-bit let-bound value.
    Select {
        condition: Spanned<String>,
        then_expr: Box<FlagExpr>,
        else_expr: Box<FlagExpr>,
        span: Span,
    },
    /// `undefined` — a fresh `unspecified` choice at `produced_value` scope.
    Undefined(Span),
    /// `preserve` — keep the flag's architectural prior value.
    Preserve(Span),
}

impl FlagExpr {
    pub fn span(&self) -> Span {
        match self {
            FlagExpr::Derived(name) => name.span,
            FlagExpr::Bit { span, .. } => *span,
            FlagExpr::Over { name, .. } => name.span,
            FlagExpr::Value(value) => value.span,
            FlagExpr::Const { span, .. } => *span,
            FlagExpr::Not { span, .. } => *span,
            FlagExpr::Bin { span, .. } => *span,
            FlagExpr::Select { span, .. } => *span,
            FlagExpr::Undefined(span) | FlagExpr::Preserve(span) => *span,
        }
    }
}

/// `static if <pred> { body } [else { body }]` — emit-time branch.
#[derive(Clone, Debug)]
pub struct StaticIfStmt {
    pub predicate: PredExpr,
    pub then_body: Vec<Stmt>,
    pub else_body: Vec<Stmt>,
    pub span: Span,
}

/// `static for <var> in <source> { body }` — an emit-time loop.
///
/// The loop variable is bound differently depending on the source: over a
/// numeric range it resolves to the runtime lane index, and over a literal set
/// it resolves to each member's constant value in turn.
#[derive(Clone, Debug)]
pub struct StaticForStmt {
    pub var: Spanned<String>,
    pub source: ForSource,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// What a `static for` iterates.
#[derive(Clone, Debug)]
pub enum ForSource {
    /// `<start> .. <count>` — a bounded runtime unroll; the loop variable is the
    /// lane index. `start` must be literal `0`.
    Range { start: MetaExpr, count: MetaExpr },
    /// `{ A, B, C }` — a compile-time expansion; the body is emitted once per
    /// member with the loop variable bound to that member's constant value.
    Set(Vec<MetaExpr>),
}

/// `when <cond> { body }` — predicated effects.
///
/// Register and flag commits use the one-bit predicate. Local computations
/// execute eagerly and cannot hide an architectural input or effect.
#[derive(Clone, Debug)]
pub struct WhenStmt {
    pub condition: Spanned<String>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinishEffect {
    FallThrough,
    /// Driver-instantiated runtime repetition using two named subprograms.
    Rep {
        cond: Spanned<String>,
        body: Spanned<String>,
        latch: Spanned<String>,
    },
    /// Return the post-iteration continuation predicate to the REP driver.
    LoopLatch {
        cond: Spanned<String>,
    },
}

#[derive(Clone, Debug)]
pub struct FinishStmt {
    pub effect: Spanned<FinishEffect>,
    pub span: Span,
}
/// The optional trailing `status(NAME [@slot(n)])` clause on an `*_ex` rvalue.
///
/// The slot pin exists for the same reason `let`'s does: a body that pins its
/// slots to reproduce a specific layout has to be able to place this binding
/// too. Unpinned bindings are allocated from the lowest free index without
/// reserving pins that appear later, so in such a body an unpinned status would
/// land on a pinned index and the pin would then be rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StatusBinding {
    pub name: Spanned<String>,
    pub slot: Option<Spanned<i64>>,
}

/// The right-hand side of a `let` binding.
#[derive(Clone, Debug)]
pub enum Rvalue {
    /// `atomic_rmw OP(addr, value) using EVENT : bits<W>`.
    AtomicRmw {
        op: Spanned<architectura_core::AtomicOp>,
        address: Spanned<String>,
        value: Spanned<String>,
        event: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// The operand index is a meta-expression folded to a constant.
    ReadOperand {
        operand: MetaExpr,
        width: MetaExpr,
        span: Span,
    },
    /// `read vector operand N : lanes(elem_bits, lanes)` — reads vector operand `N`
    /// with automatic EVEX embedded-broadcast handling (`has_broadcast`).
    ReadVectorOperand {
        operand: MetaExpr,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `read field REG[[INDEX]].FIELD` — reads a named register bitfield.
    ReadField {
        register: Spanned<String>,
        index: Option<RegIndexAst>,
        field: Spanned<String>,
        span: Span,
    },
    /// `val[hi:lo]` or `val[REG.FIELD]` — extracts an inclusive bit-slice.
    BitSlice {
        value: Spanned<String>,
        hi: MetaExpr,
        lo: MetaExpr,
        field: Option<(Spanned<String>, Spanned<String>)>,
        span: Span,
    },
    /// `with base[hi:lo] = value` or `with base[REG.FIELD] = value` — pure bitfield insertion.
    BitInsert {
        base: Spanned<String>,
        value: Spanned<String>,
        hi: MetaExpr,
        lo: MetaExpr,
        field: Option<(Spanned<String>, Spanned<String>)>,
        span: Span,
    },
    /// `vec_blend(mask, on_true, on_false) lanes(elem_bits, lanes)` — per-lane blend under bitmask.
    VecBlend {
        mask: Spanned<String>,
        on_true: Spanned<String>,
        on_false: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `choose NAME [: bits<W>]` — instantiates a declared `choice` item.
    ChooseNamed {
        name: Spanned<String>,
        width: Option<MetaExpr>,
        span: Span,
    },
    /// `read decoded operand N parent bits<P> [preserve|zero_extend|sign_extend]`
    /// reads the architectural parent of a register selected by an explicit
    /// decoded operand. The parent effect names the `RegRef` identity (it must
    /// match the paired decoded write's); it defaults to `preserve`.
    ReadDecodedOperand {
        operand: DecodedOperandRef,
        parent_bits: Spanned<i64>,
        extension: architectura_core::FormRegisterWriteExtension,
        span: Span,
    },
    ReadReg {
        register: Spanned<String>,
        /// `NAME[INDEX]` / `NAME[INDEX; COUNT]` — an element of a register bank.
        index: Option<RegIndexAst>,
        width: MetaExpr,
        span: Span,
    },
    Load {
        address: Spanned<String>,
        width: MetaExpr,
        /// `volatile [ORDERING]` after the width: the access states its own
        /// memory contract instead of taking the data space's defaults.
        contract: Option<MemoryContractAst>,
        span: Span,
    },
    /// `load_cond(address, condition) : bits<W>` — load when the one-bit
    /// condition is set, otherwise produce zero without touching memory.
    LoadCond {
        address: Spanned<String>,
        condition: Spanned<String>,
        width: MetaExpr,
        contract: Option<MemoryContractAst>,
        span: Span,
    },
    /// `load_try(address, condition) : bits<W> status(fault)` reports an access fault as one bit.
    LoadTry {
        address: Spanned<String>,
        condition: Spanned<String>,
        width: MetaExpr,
        status: StatusBinding,
        span: Span,
    },
    Const {
        value: MetaExpr,
        width: MetaExpr,
        span: Span,
    },
    BinOp {
        op: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    UnOp {
        op: Spanned<String>,
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `extend entry(arg) : bits<W>` — sign/zero extend chosen by `entry.op`.
    Extend {
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `snapshot(arg) : bits<W>` — a by-value copy decoupled from later writes.
    /// `vec_shift_var signed|unsigned(a, count) lanes(E, N)` — per-lane shift
    /// by a signed per-lane count (`VecShiftVar`).
    VecShiftVar {
        signed: bool,
        a: Spanned<String>,
        count: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `segment_address SEG(offset) : bits<W> data bits<D> access read|write
    /// [stack] [when G] [code C]` (`SegmentAddress`).
    SegmentAddress {
        segment: Spanned<String>,
        offset: Spanned<String>,
        width: MetaExpr,
        data: MetaExpr,
        write: bool,
        stack: bool,
        guard: Option<Spanned<String>>,
        code: Option<Spanned<String>>,
        span: Span,
    },
    /// `load linear(a) : bits<W>` / `load_cond linear(a, c) : bits<W>`.
    LoadLinear {
        address: Spanned<String>,
        condition: Option<Spanned<String>>,
        width: MetaExpr,
        span: Span,
    },
    /// `operand_guest_base operand N bytes(B) read|write : bits<W>`.
    OperandGuestBase {
        operand: MetaExpr,
        bytes: MetaExpr,
        write: bool,
        width: MetaExpr,
        span: Span,
    },
    /// `resize(a) : bits<W>` — `zext`, `trunc`, or identity, whichever the
    /// source and target widths call for at instantiation.
    Resize {
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    Snapshot {
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `zext(arg) : bits<W>` — concrete zero-extension.
    Zext {
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `sext(arg) : bits<W>` — concrete sign-extension.
    Sext {
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `trunc(arg) : bits<W>` — concrete low-bit truncation.
    Trunc {
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `vec_binop entry(a, b) lanes(elem_bits, lanes)` — per-lane entry binop.
    VecBinOp {
        op: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_unop entry(a) lanes(elem_bits, lanes)` — per-lane entry unop.
    VecUnOp {
        op: Spanned<String>,
        arg: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_compare <pred>(a, b) lanes(elem_bits, lanes)` — integer lane compare.
    VecCompare {
        pred: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_reduce <kind>(arg) lanes(elem_bits, lanes)` — cross-lane reduction.
    VecReduce {
        kind: Spanned<String>,
        arg: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_broadcast(scalar) lanes(elem_bits, lanes)` — splat one scalar lane.
    VecBroadcast {
        scalar: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_extract(vec, lane) : bits<E>` — extract one lane element.
    VecExtract {
        vec: Spanned<String>,
        lane: MetaExpr,
        elem_bits: MetaExpr,
        span: Span,
    },
    /// `vec_insert(vec, elem, lane)` — insert `elem` into lane `lane` of `vec`.
    VecInsert {
        vec: Spanned<String>,
        elem: Spanned<String>,
        lane: MetaExpr,
        span: Span,
    },
    /// `fp_binop <op>(a, b) : bits<W>` — floating-point binary op.
    FpBinOp {
        op: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `fp_binop_ex <op>(a, b) : bits<W> round(source) [status(NAME)]` —
    /// floating-point binary op with an explicit rounding source.
    ///
    /// The optional trailing `status(NAME)` clause binds the op's IEEE exception
    /// output to a second slot named `NAME`, carrying
    /// [`architectura_core::FpExceptionFlags`]. Omitting it lowers to
    /// `FpBinOpEx::status = None`, which means "this program does not model FP
    /// exception status" — not "this operation raises none".
    FpBinOpEx {
        op: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        width: MetaExpr,
        round: RoundSource,
        daz: Option<Spanned<String>>,
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `fp_compare <pred>(a, b) : bits<W>` — scalar floating-point comparison.
    FpCompare {
        pred: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        width: MetaExpr,
        daz: Option<Spanned<String>>,
        /// Optional `status(NAME)`: binds the IEEE exceptions the comparison
        /// raised. A comparison rounds nothing but still signals on NaN
        /// operands. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `fp_fma(a, b, c) : bits<W>` — scalar fused multiply-add.
    FpFma {
        a: Spanned<String>,
        b: Spanned<String>,
        c: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `fp_fma_ex(a, b, c) : bits<W> round(source)` — scalar fused
    /// multiply-add with an explicit rounding source.
    FpFmaEx {
        a: Spanned<String>,
        b: Spanned<String>,
        c: Spanned<String>,
        width: MetaExpr,
        round: RoundSource,
        daz: Option<Spanned<String>>,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `fp_convert(a) from bits<F> to bits<T>` — scalar floating-point width
    /// conversion with exact source and destination widths.
    FpConvert {
        arg: Spanned<String>,
        from: MetaExpr,
        to: MetaExpr,
        daz: Option<Spanned<String>>,
        span: Span,
        /// Optional `status(NAME)`: binds the IEEE exceptions this conversion
        /// raised. Exactness is not exception-freedom — an sNaN operand is
        /// invalid and a subnormal one raises denormal even when the conversion
        /// rounds nothing.
        status: Option<StatusBinding>,
    },
    /// `fp_convert_ex(a) from bits<F> to bits<T> round(source)` — scalar
    /// floating-point width conversion with an explicit rounding source.
    FpConvertEx {
        arg: Spanned<String>,
        from: MetaExpr,
        to: MetaExpr,
        round: RoundSource,
        daz: Option<Spanned<String>>,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `fp_to_int signed|unsigned(a) : bits<W>` — scalar FP-to-integer conversion.
    FpToInt {
        arg: Spanned<String>,
        to: MetaExpr,
        signed: Signedness,
        span: Span,
    },
    /// `fp_to_int_ex signed|unsigned(a) : bits<W> round(static mode)` — scalar
    /// FP-to-integer conversion with an explicit static rounding mode.
    FpToIntEx {
        arg: Spanned<String>,
        to: MetaExpr,
        signed: Signedness,
        round: RoundSource,
        daz: Option<Spanned<String>>,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `int_to_fp signed|unsigned(a) : bits<W>` — scalar integer-to-FP conversion.
    IntToFp {
        arg: Spanned<String>,
        to: MetaExpr,
        signed: Signedness,
        span: Span,
    },
    /// `int_to_fp_ex signed|unsigned(a) : bits<W> round(source)` — scalar
    /// integer-to-FP conversion with an explicit rounding source.
    IntToFpEx {
        arg: Spanned<String>,
        to: MetaExpr,
        signed: Signedness,
        round: RoundSource,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `vec_fp_binop <op>(a, b) lanes(E, N)` — packed floating-point binary op.
    VecFpBinOp {
        op: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_fp_binop_ex <op>(a, b) lanes(E, N) round(SRC)` — packed FP binary op
    /// with an explicit rounding source.
    VecFpBinOpEx {
        op: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        round: RoundSource,
        /// Optional `status(NAME)`: binds one IEEE status for the whole vector,
        /// the union of what every lane raised. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `vec_fp_unop_ex OP(A) lanes(E, N) round(SRC)` — packed FP unary op with
    /// an explicit rounding source.
    VecFpUnOpEx {
        op: Spanned<String>,
        arg: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        round: RoundSource,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `vec_fp_fma_ex(A, B, C) lanes(E, N) round(SRC)`.
    VecFpFmaEx {
        a: Spanned<String>,
        b: Spanned<String>,
        c: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        round: RoundSource,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `vec_fp_convert_ex(A) from(F) lanes(T, N) round(SRC)`.
    VecFpConvertEx {
        arg: Spanned<String>,
        from: MetaExpr,
        to: MetaExpr,
        lanes: MetaExpr,
        round: RoundSource,
        daz: Option<Spanned<String>>,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `vec_fp_to_int_ex signed|unsigned(A) from(F) lanes(T, N) round(SRC)` and
    /// its `vec_int_to_fp_ex` counterpart.
    VecFpToIntEx {
        signed: Signedness,
        arg: Spanned<String>,
        from: MetaExpr,
        to: MetaExpr,
        lanes: MetaExpr,
        round: RoundSource,
        daz: Option<Spanned<String>>,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    VecIntToFpEx {
        signed: Signedness,
        arg: Spanned<String>,
        from: MetaExpr,
        to: MetaExpr,
        lanes: MetaExpr,
        round: RoundSource,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `vec_resize signed|unsigned(A) from(F) lanes(T, N)` — per-lane width
    /// cast from `F`-bit to `T`-bit lanes.
    VecResize {
        signed: Signedness,
        arg: Spanned<String>,
        from: MetaExpr,
        to: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `funnel_shift left|right(HI, LO, COUNT) : bits<W>` — shift `HI:LO` by
    /// `COUNT` and keep the high (`left`) or low (`right`) half.
    FunnelShift {
        left: bool,
        hi: Spanned<String>,
        lo: Spanned<String>,
        count: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `vec_funnel_shift left|right(HI, LO, COUNT) lanes(E, N)` — packed form.
    VecFunnelShift {
        left: bool,
        hi: Spanned<String>,
        lo: Spanned<String>,
        count: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_fp_unop OP(A) lanes(E, N)` — packed FP unary op.
    VecFpUnOp {
        op: Spanned<String>,
        arg: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_fp_fma(a, b, c) lanes(E, N)` — packed fused multiply-add.
    VecFpFma {
        a: Spanned<String>,
        b: Spanned<String>,
        c: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        span: Span,
    },
    /// `vec_int_to_fp signed|unsigned(a) lanes(E, N)` — packed integer-to-FP conversion.
    VecIntToFp {
        arg: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        signed: Signedness,
        span: Span,
    },
    /// `vec_fp_to_int signed|unsigned(a) lanes(E, N)` — packed FP-to-integer conversion.
    VecFpToInt {
        arg: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        signed: Signedness,
        span: Span,
    },
    /// `vec_fp_compare <pred>(a, b) lanes(E, N)` — packed floating-point compare.
    VecFpCompare {
        pred: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        elem_bits: MetaExpr,
        lanes: MetaExpr,
        /// Optional `status(NAME)`: binds the IEEE exceptions the comparison
        /// raised. A comparison rounds nothing but still signals on NaN
        /// operands. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `fp_unop <op>(arg) : bits<W>` — floating-point unary op.
    FpUnOp {
        op: Spanned<String>,
        arg: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `fp_unop_ex <op>(arg) : bits<W> round(source)` — floating-point unary
    /// op with an explicit rounding source.
    FpUnOpEx {
        op: Spanned<String>,
        arg: Spanned<String>,
        width: MetaExpr,
        round: RoundSource,
        daz: Option<Spanned<String>>,
        /// Optional `status(NAME)`: binds this operation's IEEE exception
        /// output. See [`Rvalue::FpBinOpEx`].
        status: Option<StatusBinding>,
        span: Span,
    },
    /// `cmp <op>(a, b)` — integer comparison producing a one-bit predicate.
    Cmp {
        op: Spanned<String>,
        lhs: Spanned<String>,
        rhs: Spanned<String>,
        span: Span,
    },
    /// `choose <kind> [scope <s>] [key <n>] [values(n, ...)] : bits<W>` — an architecturally
    /// implementation-defined / unspecified / environment / entropy value.
    Choose {
        kind: Spanned<String>,
        scope: Option<Spanned<String>>,
        key: Option<Spanned<i64>>,
        /// Optional finite domain of non-negative literal alternatives.
        values: Option<Vec<Spanned<i64>>>,
        width: MetaExpr,
        span: Span,
    },
    /// `select(cond, a, b)` — runtime value choice on a one-bit predicate.
    Select {
        cond: Spanned<String>,
        a: Spanned<String>,
        b: Spanned<String>,
        span: Span,
    },
    /// `read flag <name>` — read an architectural flag as a one-bit value.
    ReadFlag { flag: Spanned<String>, span: Span },
    /// `read write_mask : bits<W>` — read the current architectural write mask,
    /// or an all-ones value when the decoded instruction is unmasked.
    ReadWriteMask { width: MetaExpr, span: Span },
    /// `eval_cond insn_predicate` — evaluate the instruction's own predicate.
    EvalCond { source: Spanned<String>, span: Span },
    /// `effective_address operand N` — the computed address of a memory operand.
    EffectiveAddress { operand: MetaExpr, span: Span },
    /// `effective_offset operand N` — a memory operand's offset: its effective
    /// address without any segment base (x86 `LEA`).
    EffectiveOffset { operand: MetaExpr, span: Span },
    /// `memory_base operand N` — the scalar base component of a memory operand.
    MemoryBase { operand: MetaExpr, span: Span },
    /// `memory_index operand N` — the vector/scalar index component of a memory operand.
    MemoryIndex { operand: MetaExpr, span: Span },
    /// `load_excl(addr) using EVENT : bits<W>` — load-linked against an
    /// exclusive-monitor reservation (ARM `LDXR`, RISC-V `LR`, PPC `lwarx`).
    LoadExcl {
        address: Spanned<String>,
        event: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
    /// `lut <table>(idx) : bits<W>` — constant byte-table lookup (an S-box:
    /// AES/SM4/etc.), reading a compiler-known, architecture-shared table by
    /// name. `table` must name one of the builtin tables (see
    /// `crate::lower::builtin_lut_table`).
    Lut {
        table: Spanned<String>,
        index: Spanned<String>,
        width: MetaExpr,
        span: Span,
    },
}

impl Rvalue {
    /// The trailing `status(NAME)` binding, for the variants that can carry one.
    #[must_use]
    pub const fn status_binding(&self) -> Option<&StatusBinding> {
        match self {
            Self::LoadTry { status, .. } => Some(status),
            Self::FpBinOpEx { status, .. }
            | Self::FpCompare { status, .. }
            | Self::FpFmaEx { status, .. }
            | Self::FpConvertEx { status, .. }
            | Self::FpToIntEx { status, .. }
            | Self::IntToFpEx { status, .. }
            | Self::VecFpBinOpEx { status, .. }
            | Self::VecFpUnOpEx { status, .. }
            | Self::VecFpFmaEx { status, .. }
            | Self::VecFpConvertEx { status, .. }
            | Self::VecFpToIntEx { status, .. }
            | Self::VecIntToFpEx { status, .. }
            | Self::VecFpCompare { status, .. }
            | Self::FpUnOpEx { status, .. }
            | Self::FpConvert { status, .. } => status.as_ref(),
            _ => None,
        }
    }

    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Rvalue::AtomicRmw { span, .. }
            | Rvalue::ReadOperand { span, .. }
            | Rvalue::ReadVectorOperand { span, .. }
            | Rvalue::ReadField { span, .. }
            | Rvalue::BitSlice { span, .. }
            | Rvalue::BitInsert { span, .. }
            | Rvalue::VecBlend { span, .. }
            | Rvalue::ChooseNamed { span, .. }
            | Rvalue::Resize { span, .. }
            | Rvalue::VecShiftVar { span, .. }
            | Rvalue::SegmentAddress { span, .. }
            | Rvalue::LoadLinear { span, .. }
            | Rvalue::OperandGuestBase { span, .. }
            | Rvalue::ReadDecodedOperand { span, .. }
            | Rvalue::ReadReg { span, .. }
            | Rvalue::Load { span, .. }
            | Rvalue::LoadTry { span, .. }
            | Rvalue::LoadCond { span, .. }
            | Rvalue::Const { span, .. }
            | Rvalue::BinOp { span, .. }
            | Rvalue::UnOp { span, .. }
            | Rvalue::Extend { span, .. }
            | Rvalue::Snapshot { span, .. }
            | Rvalue::Zext { span, .. }
            | Rvalue::Sext { span, .. }
            | Rvalue::Trunc { span, .. }
            | Rvalue::VecBinOp { span, .. }
            | Rvalue::VecUnOp { span, .. }
            | Rvalue::VecCompare { span, .. }
            | Rvalue::VecReduce { span, .. }
            | Rvalue::VecBroadcast { span, .. }
            | Rvalue::VecExtract { span, .. }
            | Rvalue::VecInsert { span, .. }
            | Rvalue::FpBinOp { span, .. }
            | Rvalue::FpBinOpEx { span, .. }
            | Rvalue::FpCompare { span, .. }
            | Rvalue::FpFma { span, .. }
            | Rvalue::FpFmaEx { span, .. }
            | Rvalue::FpConvert { span, .. }
            | Rvalue::FpConvertEx { span, .. }
            | Rvalue::FpToInt { span, .. }
            | Rvalue::FpToIntEx { span, .. }
            | Rvalue::IntToFp { span, .. }
            | Rvalue::IntToFpEx { span, .. }
            | Rvalue::VecFpBinOp { span, .. }
            | Rvalue::VecFpBinOpEx { span, .. }
            | Rvalue::VecFpUnOpEx { span, .. }
            | Rvalue::VecFpFmaEx { span, .. }
            | Rvalue::VecFpConvertEx { span, .. }
            | Rvalue::VecFpToIntEx { span, .. }
            | Rvalue::VecIntToFpEx { span, .. }
            | Rvalue::VecResize { span, .. }
            | Rvalue::FunnelShift { span, .. }
            | Rvalue::VecFunnelShift { span, .. }
            | Rvalue::VecFpUnOp { span, .. }
            | Rvalue::VecFpFma { span, .. }
            | Rvalue::VecIntToFp { span, .. }
            | Rvalue::VecFpToInt { span, .. }
            | Rvalue::VecFpCompare { span, .. }
            | Rvalue::FpUnOp { span, .. }
            | Rvalue::FpUnOpEx { span, .. }
            | Rvalue::Cmp { span, .. }
            | Rvalue::Choose { span, .. }
            | Rvalue::Select { span, .. }
            | Rvalue::ReadFlag { span, .. }
            | Rvalue::ReadWriteMask { span, .. }
            | Rvalue::EvalCond { span, .. }
            | Rvalue::EffectiveAddress { span, .. }
            | Rvalue::EffectiveOffset { span, .. }
            | Rvalue::MemoryBase { span, .. }
            | Rvalue::MemoryIndex { span, .. }
            | Rvalue::LoadExcl { span, .. }
            | Rvalue::Lut { span, .. } => *span,
        }
    }
}

/// An explicit floating-point rounding source.
#[derive(Clone, Debug)]
pub enum RoundSource {
    /// `round(static zero)` (or another named [`RoundMode`]).
    Static {
        mode: Spanned<RoundMode>,
        span: Span,
    },
    /// `round(static R)` where `R` is not a mode keyword: a `round` parameter.
    StaticParam { name: Spanned<String>, span: Span },
    /// `round(operand N)` — rounding control encoded by instruction operand `N`.
    Operand { operand: Spanned<i64>, span: Span },
    /// `round(embedded)` — the instruction's embedded rounding decorator.
    Embedded { span: Span },
    /// `round(embedded, control_reg REG)` — embedded static rounding combined
    /// with an architectural control register whose non-rounding mode bits
    /// (such as x86 MXCSR.DAZ/FTZ) still apply.
    EmbeddedWithControlReg {
        register: Spanned<String>,
        span: Span,
    },
    /// `round(control_reg REG)` — a named architectural rounding-control
    /// register such as x86 MXCSR, ARM FPCR, or RISC-V `frm`.
    ControlReg {
        register: Spanned<String>,
        span: Span,
    },
}

impl RoundSource {
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Static { span, .. }
            | Self::StaticParam { span, .. }
            | Self::Operand { span, .. }
            | Self::Embedded { span }
            | Self::EmbeddedWithControlReg { span, .. }
            | Self::ControlReg { span, .. } => *span,
        }
    }
}

/// Source spelling of an `architectura_core::RoundMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundMode {
    Dynamic,
    NearestAway,
    Nearest,
    Zero,
    Up,
    Down,
    Odd,
}

/// An emit-time meta expression: the value of a `bits<..>` width or a `const`.
///
/// Leaves are literals or named builtins (`dst_width`, `stack_width`, a template
/// width parameter, ...). Calls are the builtin arithmetic/selector forms
/// (`shr(a, b)`, `operand_width(n)`, ...). Resolution in [`crate::lower`] maps
/// these to `architectura_core::ImmExpr`.
#[derive(Clone, Debug)]
pub enum MetaExpr {
    Lit(Spanned<i64>),
    Name(Spanned<String>),
    Call(Spanned<String>, Vec<MetaExpr>, Span),
}

impl MetaExpr {
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            MetaExpr::Lit(value) => value.span,
            MetaExpr::Name(name) => name.span,
            MetaExpr::Call(_, _, span) => *span,
        }
    }
}

/// `table NAME : bits<W> = { v0, v1, … };` — a module-scoped constant table:
/// the byte table of `lut NAME(x) : bits<W>` (entries `0..2^W`, length a power
/// of two, `W <= 8`), and a compile-time array indexed by `NAME[k]` in
/// meta-expressions.
#[derive(Clone, Debug)]
pub struct TableDecl {
    pub name: Spanned<String>,
    pub elem_bits: Spanned<i64>,
    pub values: Vec<Spanned<i64>>,
    pub span: Span,
}

/// The bracketed selector of a register-bank element, `NAME[INDEX]` or
/// `NAME[INDEX; COUNT]`.
///
/// An `INDEX` that is a bare name bound as a value is a *dynamic* index (a
/// runtime `RegRef::Indexed` over the bank); anything else is a meta-expression
/// folded to a constant `k`, naming the register `cid + k` statically. `COUNT`
/// gives the bank size when the declaration carries no `count`.
#[derive(Clone, Debug)]
pub enum RegIndexAst {
    Expr {
        index: MetaExpr,
        count: Option<MetaExpr>,
        span: Span,
    },
    /// `NAME[operand N from F count C [xor K]]` — the register decoded in
    /// operand `N` (cid in `F .. F + C`), rebased onto the bank at `NAME`
    /// with its offset xor `K` (`RegRef::RebasedOperand`).
    Operand {
        operand: MetaExpr,
        from: MetaExpr,
        count: MetaExpr,
        xor: Option<MetaExpr>,
        span: Span,
    },
}

/// An emit-time predicate — the guard of a `static if`.
#[derive(Clone, Debug)]
pub enum PredExpr {
    /// `entry.<field>` — `has_narrow`, `is_extend`, or `carry_in`.
    Entry(Spanned<String>),
    /// A bare flag predicate such as `is_vector`.
    Flag(Spanned<String>),
    /// `operand_count >= n`.
    OperandCountGe(Spanned<i64>),
    /// `operand_is_immediate(index)`.
    OperandIsImmediate(Spanned<i64>),
    /// `operand_is_memory(index)`.
    OperandIsMemory(Spanned<i64>),
    /// `operand_is_register(index)`.
    OperandIsRegister(Spanned<i64>),
    /// `operand_is_system_register(index)`.
    OperandIsSystemRegister(Spanned<i64>),
    /// `operand_imm_bit(index, bit)`.
    OperandImmBit {
        operand: MetaExpr,
        bit: Spanned<i64>,
    },
    /// `dst_width_eq(width)`.
    DstWidthEq(Spanned<i64>),
    /// `elem_bits_eq(width)` specializes SIMD element width or scalar width.
    ElemBitsEq(Spanned<i64>),
    /// `operand_width(index) >= width`.
    OperandWidthGe {
        operand: Spanned<i64>,
        width: Spanned<i64>,
    },
    /// `lane_even` — true for even iterations of an enclosing lane loop.
    LaneEven,
    /// `operand_has_lane(index)` — operand `index` carries an explicit
    /// vector-lane suffix (e.g. `Vm.S[2]`), as opposed to a plain register.
    OperandHasLane(Spanned<i64>),
    /// `operand_imm_zero(index)` — operand `index` is an immediate equal to 0.
    OperandImmZero(Spanned<i64>),
    /// `predicate_is(cond)` — the decoded instruction predicate is `cond`.
    PredicateIs(Spanned<architectura_core::Cond>),
    /// `operand_register_is(index, NAME)` compares a declared register identity.
    OperandRegisterIs {
        operand: Spanned<i64>,
        register: Spanned<String>,
    },
    /// `memory_base_is(index, NAME)` compares the base of a memory operand.
    MemoryBaseIs {
        operand: Spanned<i64>,
        register: Spanned<String>,
    },
    OperandRegisterInRange {
        operand: Spanned<i64>,
        register: Spanned<String>,
        count: Spanned<i64>,
    },
    WritebackOverlapsRegister {
        register: Spanned<i64>,
        memory: Spanned<i64>,
    },
    OperandHasWriteback(Spanned<i64>),
    /// `operand_register_shift(N, lsl|lsr|asr|ror)`.
    OperandRegisterShift {
        operand: Spanned<i64>,
        kind: Spanned<String>,
    },
    /// `operand_register_extend(N, uxtb|…|sxtx)`.
    OperandRegisterExtend {
        operand: Spanned<i64>,
        kind: Spanned<String>,
    },
    OperandsSameRegister {
        left: Spanned<i64>,
        right: Spanned<i64>,
    },
    /// `static if META` — any meta-expression call (`eq(count, 3)`,
    /// `lit(div(bits, 16))`) or literal; a nonzero test resolved at
    /// instantiation, which requires it to fold to a constant.
    Meta(MetaExpr),
}
