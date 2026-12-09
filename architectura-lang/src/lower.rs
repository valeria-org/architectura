//! Resolution, type checking, template instantiation, and lowering to the
//! canonical `archsem-core` [`SemProgramBuilder`].
//!
//! This is the semantic middle-end. It does not re-implement the verifier: each
//! program is lowered to [`SemProgramBuilder`], and
//! `SemProgramBuilder::finish` runs the authoritative canonical verification.
//! Front-end checks here exist only to turn raw slot/operand failures into
//! source-located diagnostics before the verifier ever sees them, and to wrap
//! any surviving verifier error with the program's span and semantic path.
//!
//! Lowering is **manual-slot**: produced values reserve slots with
//! [`SemProgramBuilder::reserve_slot`]. Ordinary `let` bindings use the lowest
//! free slot, while `let name @slot(n)` targets an exact destination and may
//! reserve a gap for later bindings. A `let` reuses an already-bound name's slot,
//! so a value assigned in both arms of a `static if` occupies one slot.
//!
//! Structured operations (`static if`) and nested emit-time expressions
//! (`shr(stack_width, 3)`) reference `'static` slices/nodes. Because this is a
//! host compile tool, the nested op arrays and expression nodes are leaked into
//! process-lifetime storage, exactly like `BuiltSemProgram::leak_static`.

use std::collections::{BTreeMap, HashMap, HashSet};

use architectura_core::vm::{AtomicEventSpec, FenceSpec, TargetSpecRef};
use architectura_core::{
    AnnulRule, ArithKind, AtomicAccess, BinOp, BuildPred, BuiltSemProgram, ChoiceDomain, ChoiceKey,
    ChoiceKind, ChoiceScope, ChoiceTemplateRef, CmpOp, CondSrc, EffectSpecRef, FaultClass,
    FaultKindRef, FaultTrigger, FenceDomain, FenceRequest, FenceScope, Flag, FormAddressEncoding,
    FormDecoratorAvailability, FormDescriptor, FormEvexB, FormEvexBMeaning, FormExtensions,
    FormFixedOperand, FormImmediateConstant, FormImmediateEncoding, FormImplicitOperand,
    FormMaskDecorator, FormMemoryEffect, FormMemoryTarget, FormMvex, FormMvexMemoryConversion,
    FormMvexOperand, FormOperand, FormOperandEncodingAlternative, FormPrefixes, FormRegisterWrite,
    FormUpperLaneWrite, FormVsibAddress, FpCmp, FpOp, FpUnOp, ImmExpr, MicroOpRef,
    OpaqueIntrinsicSpec, OpaqueIntrinsicTemplateRef, OperandStackEffect, ReduceKind, RegRef,
    RegisterId, RoundSrc, SemProgramBuildError, SemProgramBuilder, SemProgramRef, TrapPayloadSpec,
    UnOp,
};
use architectura_core::{CompoundMemberRole, CompoundMemberSpec, MvexPred, WriteHookRef};

use crate::ast::{
    AtomicEventDecl, CompoundMemberDecl, CompoundRoleDecl, ControlEffect, ControlTarget,
    DecodedOperandRef, FaultDecl, File, FinishEffect, FlagArm, FlagArmTarget, FlagExpr, FlagRoles,
    FlagsStmt, ForSource, FragmentArg, FragmentDecl, Item, MetaExpr, MetaKind, PatternDecl,
    PredExpr, ProgramDecl, RoundMode, RoundSource, RouteKind, Rvalue, Spanned, StackEffectDecl,
    Stmt, SubprogramDecl, TemplateDecl, WriteHookDecl,
};
use crate::diag::{Diagnostic, Span};

/// A name → [`RegisterId`] map supplied at compile time so architecture-agnostic
/// Asem source can name architectural registers (`read reg RAX`). The stack
/// pointer is always available as `stack_pointer` without an entry here.
#[derive(Clone, Debug, Default)]
pub struct RegisterEnv {
    map: std::collections::HashMap<String, RegisterId>,
}

impl RegisterEnv {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a register name to its architectural id.
    pub fn insert(&mut self, name: impl Into<String>, id: RegisterId) {
        self.map.insert(name.into(), id);
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<RegisterId> {
        self.map.get(name).copied()
    }

    /// Every binding, for renderers that need the name back from the id.
    pub fn iter(&self) -> impl Iterator<Item = (&str, RegisterId)> {
        self.map.iter().map(|(name, id)| (name.as_str(), *id))
    }
}

/// A validated, module-scoped `choice` declaration.
#[derive(Clone, Copy)]
struct ResolvedChoice {
    request: ChoiceTemplateRef<'static>,
    width: u16,
}

/// File-scoped resolution context: named registers and declared fault kinds.
struct LowerCtx<'a> {
    registers: &'a RegisterEnv,
    /// Statement blocks spliced at `expand` sites. Keyed by name; the bodies are
    /// borrowed from the parsed file and lowered in the caller's scope.
    fragments: HashMap<&'a str, &'a FragmentDecl>,
    source_registers: HashMap<&'a str, RegisterId>,
    /// Bank sizes of source `register NAME = … count N;` declarations.
    register_counts: HashMap<&'a str, u16>,
    /// Declared bit widths of source `register NAME = … : bits<W>` declarations.
    register_bits: HashMap<&'a str, u16>,
    /// Named register bitfields `(reg_name, field_name) -> (reg_bits, hi, lo)`.
    register_fields: HashMap<(&'a str, &'a str), (u16, u16, u16)>,
    /// Named `choice` declarations.
    choices: HashMap<&'a str, ResolvedChoice>,
    /// Source `table` declarations.
    tables: HashMap<&'a str, UserTable<'a>>,
    faults: HashMap<&'a str, &'a FaultDecl>,
    atomic_events: HashMap<&'a str, AtomicEventSpec>,
    opaque_intrinsics: HashMap<&'a str, &'static OpaqueIntrinsicSpec>,
}

/// A single fully-lowered, canonically verified program plus the metadata the
/// emitter needs to render its `static` and route.
#[derive(Clone, Debug)]
pub struct CompiledProgram {
    pub symbol: String,
    pub route: String,
    pub route_kind: RouteKind,
    /// Whether this program participates in mnemonic dispatch. Internal
    /// subprograms are emitted but deliberately omitted from route lookup.
    pub routed: bool,
    /// Operand-stack contract inherited from the instantiated template, if declared.
    pub stack_effect: Option<OperandStackEffect>,
    pub program: BuiltSemProgram<'static>,
    /// The authored `let` name bound to each slot, for tools that render the
    /// program back to a reader (`archsemc schematic`). Presentation metadata
    /// only: lowering, emission, and verification never consult it, and a slot
    /// with no authored name is simply absent.
    pub slot_names: BTreeMap<u16, String>,
}

/// One machine-code form linked to an already verified routed semantic program.
///
/// Form descriptors deliberately remain separate from [`CompiledProgram`]: a
/// program specifies architectural behaviour, while any number of forms may
/// specify legal encoded realizations of it for a lifter or a target backend.
#[derive(Clone, Debug)]
pub struct CompiledForm {
    pub descriptor: FormDescriptor,
    /// Additive decorator/prefix/addressing constraints for this base form.
    pub extensions: FormExtensions,
    /// Knights Corner MVEX decorator contract, for `family mvex` forms that
    /// declare one.
    pub mvex: Option<FormMvex>,
}

/// The result of compiling one `.asem` file: its module path and every program
/// in source order.
#[derive(Clone, Debug)]
pub struct CompiledUnit {
    pub module: String,
    pub dialect: String,
    pub version: String,
    pub programs: Vec<CompiledProgram>,
    /// Legal machine-code forms declared in this source unit, in source order.
    pub forms: Vec<CompiledForm>,
    /// Every register name in scope for this unit — the file's own `register`
    /// declarations plus the caller's [`RegisterEnv`] — inverted so a renderer
    /// can turn a `RegRef::Named` back into the name the source used. A source
    /// can only name a register it declared, so for a `.asem` file this map is
    /// complete; it carries no architecture knowledge of its own.
    pub register_names: BTreeMap<RegisterId, String>,
    /// Address-to-symbol map for named programs referenced by control effects.
    /// This is emission metadata only; the referenced programs themselves are
    /// already embedded in the canonically verified `BuiltSemProgram` graph.
    pub(crate) program_references: HashMap<usize, String>,
    /// `write_hook` declarations, in source order, each validated by
    /// `WriteHookRef::validate`.
    pub write_hooks: Vec<CompiledWriteHook>,
    /// Keyed `choice` declarations authored in this root file, emitted as
    /// `pub const <NAME>_KEY: u64 = <KEY>;` constants.
    pub choice_keys: Vec<(String, u64)>,
}

/// One lowered `write_hook`: process-lifetime template data for
/// `architectura_core::apply_write_hook`.
#[derive(Clone, Debug)]
pub struct CompiledWriteHook {
    pub hook: &'static WriteHookRef<'static>,
}

/// A concrete operator a template type argument resolved to.
#[derive(Clone, Copy)]
enum ResolvedOp {
    Bin(BinOp),
    Un(UnOp),
}

/// Compile-time bindings supplied to a body: template parameters resolved to
/// concrete operators and widths. Patterns supply an empty set.
#[derive(Default)]
struct Bindings<'a> {
    ops: HashMap<&'a str, ResolvedOp>,
    /// `cmp`/`fp_binop`/`fp_unop`/`opaque`/`round`/`signedness` parameters →
    /// the argument name substituted at each use.
    names: HashMap<&'a str, Spanned<String>>,
    widths: HashMap<&'a str, i64>,
}

/// Leak an op array into process-lifetime storage for a structured operation.
fn leak_ops(ops: Vec<MicroOpRef<'static>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into_boxed_slice())
}

fn leak_slots(slots: Vec<u16>) -> &'static [u16] {
    Box::leak(slots.into_boxed_slice())
}

/// Leak an emit-time expression node so a parent expression can reference it.
fn leak_imm(expr: ImmExpr) -> &'static ImmExpr {
    Box::leak(Box::new(expr))
}

/// Re-express `expr`, resolved `by` loops further out, from inside those
/// loops: `Lane` becomes `OuterLane(by)` and `OuterLane(k)` `OuterLane(k +
/// by)`. An expression naming no lane is returned as is. `None` when a depth
/// would exceed `u8`.
fn shift_lanes(expr: ImmExpr, by: usize) -> Option<ImmExpr> {
    fn names_lane(expr: &ImmExpr) -> bool {
        match expr {
            ImmExpr::Lane | ImmExpr::OuterLane(_) => true,
            ImmExpr::Add(a, b)
            | ImmExpr::Sub(a, b)
            | ImmExpr::Mul(a, b)
            | ImmExpr::Shl(a, b)
            | ImmExpr::Shr(a, b)
            | ImmExpr::And(a, b)
            | ImmExpr::Xor(a, b)
            | ImmExpr::Div(a, b) => names_lane(a) || names_lane(b),
            ImmExpr::Mask(a) => names_lane(a),
            _ => false,
        }
    }
    if by == 0 || !names_lane(&expr) {
        return Some(expr);
    }
    let shift = |inner: &ImmExpr| shift_lanes(*inner, by).map(leak_imm);
    Some(match expr {
        ImmExpr::Lane => ImmExpr::OuterLane(u8::try_from(by).ok()?),
        ImmExpr::OuterLane(depth) => {
            ImmExpr::OuterLane(u8::try_from(usize::from(depth) + by).ok()?)
        }
        ImmExpr::Add(a, b) => ImmExpr::Add(shift(a)?, shift(b)?),
        ImmExpr::Sub(a, b) => ImmExpr::Sub(shift(a)?, shift(b)?),
        ImmExpr::Mul(a, b) => ImmExpr::Mul(shift(a)?, shift(b)?),
        ImmExpr::Shl(a, b) => ImmExpr::Shl(shift(a)?, shift(b)?),
        ImmExpr::Shr(a, b) => ImmExpr::Shr(shift(a)?, shift(b)?),
        ImmExpr::And(a, b) => ImmExpr::And(shift(a)?, shift(b)?),
        ImmExpr::Xor(a, b) => ImmExpr::Xor(shift(a)?, shift(b)?),
        ImmExpr::Div(a, b) => ImmExpr::Div(shift(a)?, shift(b)?),
        ImmExpr::Mask(a) => ImmExpr::Mask(shift(a)?),
        leaf => leaf,
    })
}

/// Compile a parsed file into verified programs, or collect diagnostics.
pub fn lower_file(file: &File, registers: &RegisterEnv) -> Result<CompiledUnit, Vec<Diagnostic>> {
    lower_unit(file, &[], registers)
}

/// Compile a parsed file that imports `imports` (already loaded, transitively,
/// each once). Imported files contribute only their declarations — fragments,
/// templates, registers, faults, tables, opaque intrinsics, atomic events — to
/// `file`'s namespace; their programs, patterns, subprograms, forms and write
/// hooks are not compiled. A name declared twice across the unit is a collision error.
pub fn lower_unit<'a>(
    file: &'a File,
    imports: &'a [File],
    registers: &RegisterEnv,
) -> Result<CompiledUnit, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();

    let mut templates: HashMap<&str, &TemplateDecl> = HashMap::new();
    let mut fragments: HashMap<&str, &FragmentDecl> = HashMap::new();
    let mut faults: HashMap<&str, &FaultDecl> = HashMap::new();
    let mut source_registers: HashMap<&str, RegisterId> = HashMap::new();
    let mut register_counts: HashMap<&str, u16> = HashMap::new();
    let mut register_bits: HashMap<&str, u16> = HashMap::new();
    let mut register_fields: HashMap<(&str, &str), (u16, u16, u16)> = HashMap::new();
    let mut choices: HashMap<&str, ResolvedChoice> = HashMap::new();
    let mut seen_choice_keys: HashMap<(ChoiceScope, u64), (&str, Span)> = HashMap::new();
    let mut tables: HashMap<&str, UserTable<'_>> = HashMap::new();
    let mut atomic_events: HashMap<&str, AtomicEventSpec> = HashMap::new();
    let mut opaque_intrinsics: HashMap<&str, &'static OpaqueIntrinsicSpec> = HashMap::new();
    let declarations = imports
        .iter()
        .flat_map(|import| &import.items)
        .chain(&file.items);
    for item in declarations {
        match item {
            Item::AtomicEvent(event) => match atomic_event_spec(event) {
                Ok(spec) => {
                    if atomic_events
                        .insert(event.name.node.as_str(), spec)
                        .is_some()
                    {
                        diagnostics.push(Diagnostic::error(
                            event.name.span,
                            format!("atomic event `{}` is already defined", event.name.node),
                        ));
                    }
                }
                Err(diagnostic) => diagnostics.push(diagnostic),
            },
            Item::Fragment(fragment) => {
                if fragments
                    .insert(fragment.name.node.as_str(), fragment)
                    .is_some()
                {
                    diagnostics.push(Diagnostic::error(
                        fragment.name.span,
                        format!("fragment `{}` is already defined", fragment.name.node),
                    ));
                }
            }
            Item::Template(template) => {
                if templates
                    .insert(template.name.node.as_str(), template)
                    .is_some()
                {
                    diagnostics.push(Diagnostic::error(
                        template.name.span,
                        format!("template `{}` is already defined", template.name.node),
                    ));
                }
            }
            Item::OpaqueIntrinsic(intrinsic) => {
                let mut spec = intrinsic.spec.clone();
                spec.registers = resolve_opaque_register_effects(
                    &intrinsic.registers_decl,
                    registers,
                    &source_registers,
                    &mut diagnostics,
                );
                let spec = Box::leak(Box::new(spec));
                if opaque_intrinsics
                    .insert(intrinsic.name.node.as_str(), spec)
                    .is_some()
                {
                    diagnostics.push(Diagnostic::error(
                        intrinsic.name.span,
                        format!(
                            "opaque intrinsic `{}` is already defined",
                            intrinsic.name.node
                        ),
                    ));
                }
            }
            Item::Fault(fault) => {
                if faults.insert(fault.name.node.as_str(), fault).is_some() {
                    diagnostics.push(Diagnostic::error(
                        fault.name.span,
                        format!("fault `{}` is already defined", fault.name.node),
                    ));
                }
            }
            Item::Register(register) => match source_register_id(register) {
                Ok(id) => {
                    if let Some(count) = &register.count {
                        match u16::try_from(count.node) {
                            Ok(bank) if bank > 0 => {
                                register_counts.insert(register.name.node.as_str(), bank);
                            }
                            _ => diagnostics.push(Diagnostic::error(
                                count.span,
                                format!("register bank count {} must be in 1..=65535", count.node),
                            )),
                        }
                    }
                    if let Some(bits) = &register.bits {
                        let max_bits = if register.fields.is_empty() {
                            65535
                        } else {
                            64
                        };
                        match u16::try_from(bits.node) {
                            Ok(reg_w) if reg_w >= 1 && reg_w <= max_bits => {
                                register_bits.insert(register.name.node.as_str(), reg_w);
                                for field in &register.fields {
                                    let valid_bounds = field.lo.node >= 0
                                        && field.hi.node >= field.lo.node
                                        && field.hi.node < i64::from(reg_w);
                                    if !valid_bounds {
                                        diagnostics.push(Diagnostic::error(
                                            field.span,
                                            format!(
                                                "field `{}.{}` bounds [{}:{}] are out of range for bits<{reg_w}>",
                                                register.name.node,
                                                field.name.node,
                                                field.hi.node,
                                                field.lo.node
                                            ),
                                        ));
                                        continue;
                                    }
                                    if register_fields
                                        .insert(
                                            (register.name.node.as_str(), field.name.node.as_str()),
                                            (reg_w, field.hi.node as u16, field.lo.node as u16),
                                        )
                                        .is_some()
                                    {
                                        diagnostics.push(Diagnostic::error(
                                            field.name.span,
                                            format!(
                                                "duplicate field `{}` on register `{}`",
                                                field.name.node, register.name.node
                                            ),
                                        ));
                                    }
                                }
                            }
                            _ => diagnostics.push(Diagnostic::error(
                                bits.span,
                                format!("register width {} must be in 1..={max_bits}", bits.node),
                            )),
                        }
                    }
                    if source_registers
                        .insert(register.name.node.as_str(), id)
                        .is_some()
                    {
                        diagnostics.push(Diagnostic::error(
                            register.name.span,
                            format!("register `{}` is already defined", register.name.node),
                        ));
                    }
                }
                Err(diagnostic) => diagnostics.push(diagnostic),
            },
            Item::Choice(choice) => match resolve_choice_decl(choice) {
                Ok((resolved, scope_key)) => {
                    if choices
                        .insert(choice.name.node.as_str(), resolved)
                        .is_some()
                    {
                        diagnostics.push(Diagnostic::error(
                            choice.name.span,
                            format!("choice `{}` is already defined", choice.name.node),
                        ));
                    }
                    if let Some((scope, key)) = scope_key
                        && let Some((prev_name, _)) =
                            seen_choice_keys.insert((scope, key), (&choice.name.node, choice.span))
                    {
                        diagnostics.push(Diagnostic::error(
                                choice.span,
                                format!(
                                    "choice `{}` reuses correlation key {key} in scope `{scope:?}`, already claimed by `{prev_name}`",
                                    choice.name.node
                                ),
                            ));
                    }
                }
                Err(diagnostic) => diagnostics.push(diagnostic),
            },
            Item::Table(table) => {
                if builtin_lut_table(&table.name.node).is_some()
                    || tables.contains_key(table.name.node.as_str())
                {
                    diagnostics.push(Diagnostic::error(
                        table.name.span,
                        format!("table `{}` is already defined", table.name.node),
                    ));
                } else {
                    match user_table(table) {
                        Ok(entry) => {
                            tables.insert(table.name.node.as_str(), entry);
                        }
                        Err(diagnostic) => diagnostics.push(diagnostic),
                    }
                }
            }
            Item::Subprogram(_)
            | Item::Program(_)
            | Item::Form(_)
            | Item::Pattern(_)
            | Item::WriteHook(_) => {}
        }
    }
    // Inverted before `source_registers` is moved into the context. The
    // caller's environment is inserted first so a file-local declaration of the
    // same id wins, matching name resolution order in `resolve_register`.
    let mut register_names: BTreeMap<RegisterId, String> = BTreeMap::new();
    for (name, id) in registers.iter() {
        register_names.insert(id, name.to_string());
    }
    for (name, id) in &source_registers {
        register_names.insert(*id, (*name).to_string());
    }

    let ctx = LowerCtx {
        registers,
        fragments,
        source_registers,
        register_counts,
        register_bits,
        register_fields,
        choices,
        tables,
        faults,
        atomic_events,
        opaque_intrinsics,
    };

    let mut programs = Vec::new();
    let mut references: HashMap<String, &'static SemProgramRef<'static>> = HashMap::new();
    let mut program_references = HashMap::new();
    let mut seen_symbols: HashMap<String, ()> = HashMap::new();
    let mut seen_routes: HashMap<(RouteKind, String), ()> = HashMap::new();

    // Subprograms are resolved first and in declaration order. This keeps the
    // implementation acyclic and makes every reference concrete before the
    // canonical verifier sees a REP effect. REP bodies/latches are naturally
    // leaves; a subprogram that itself uses REP may reference an earlier helper.
    for item in &file.items {
        let Item::Subprogram(subprogram) = item else {
            continue;
        };
        dedupe(
            &mut diagnostics,
            &mut seen_symbols,
            &subprogram.name,
            "program symbol",
        );
        match lower_subprogram(subprogram, &ctx, &references) {
            Ok(compiled) => {
                let leaked = Box::leak(Box::new(compiled.program.clone()));
                let reference = Box::leak(Box::new(leaked.as_program()));
                references.insert(subprogram.name.node.clone(), reference);
                program_references.insert(
                    reference as *const SemProgramRef<'static> as usize,
                    subprogram.name.node.clone(),
                );
                programs.push(compiled);
            }
            Err(mut program_diagnostics) => diagnostics.append(&mut program_diagnostics),
        }
    }

    for item in &file.items {
        let compiled = match item {
            Item::AtomicEvent(_)
            | Item::OpaqueIntrinsic(_)
            | Item::Template(_)
            | Item::Fragment(_)
            | Item::Fault(_)
            | Item::Register(_)
            | Item::Choice(_)
            | Item::Table(_)
            | Item::Subprogram(_)
            | Item::Form(_)
            | Item::WriteHook(_) => continue,
            Item::Program(program) => {
                dedupe(
                    &mut diagnostics,
                    &mut seen_symbols,
                    &program.symbol,
                    "program symbol",
                );
                dedupe_route(
                    &mut diagnostics,
                    &mut seen_routes,
                    &program.route,
                    program.route_kind,
                );
                lower_program(program, &templates, &ctx, &references)
            }
            Item::Pattern(pattern) => {
                dedupe(
                    &mut diagnostics,
                    &mut seen_symbols,
                    &pattern.name,
                    "pattern",
                );
                lower_pattern(pattern, &ctx, &references)
            }
        };
        match compiled {
            Ok(compiled) => programs.push(compiled),
            Err(mut program_diagnostics) => diagnostics.append(&mut program_diagnostics),
        }
    }

    let mut forms = Vec::new();
    let mut seen_form_names: HashMap<String, ()> = HashMap::new();
    for item in &file.items {
        let Item::Form(form) = item else {
            continue;
        };
        dedupe(&mut diagnostics, &mut seen_form_names, &form.name, "form");
        match lower_form(form, &programs) {
            Ok(compiled) => forms.push(compiled),
            Err(mut form_diagnostics) => diagnostics.append(&mut form_diagnostics),
        }
    }

    let mut write_hooks = Vec::new();
    let mut seen_hooks: HashMap<String, ()> = HashMap::new();
    for item in &file.items {
        let Item::WriteHook(hook) = item else {
            continue;
        };
        dedupe(&mut diagnostics, &mut seen_hooks, &hook.name, "write hook");
        match lower_write_hook(hook, &ctx, &references) {
            Ok(compiled) => write_hooks.push(compiled),
            Err(mut hook_diagnostics) => diagnostics.append(&mut hook_diagnostics),
        }
    }

    let choice_keys = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Choice(choice) => choice
                .key
                .as_ref()
                .and_then(|k| u64::try_from(k.node).ok())
                .map(|key| (choice.name.node.clone(), key)),
            _ => None,
        })
        .collect();

    if diagnostics.is_empty() {
        Ok(CompiledUnit {
            module: file.module.node.clone(),
            dialect: file.language.dialect.node.clone(),
            version: file.language.version.node.clone(),
            programs,
            forms,
            register_names,
            program_references,
            write_hooks,
            choice_keys,
        })
    } else {
        Err(diagnostics)
    }
}

fn lower_form(
    form: &crate::ast::FormDecl,
    programs: &[CompiledProgram],
) -> Result<CompiledForm, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();

    if !programs
        .iter()
        .any(|program| program.routed && program.symbol == form.semantic.node)
    {
        diagnostics.push(Diagnostic::error(
            form.semantic.span,
            format!(
                "form `{}` references routed semantic program `{}`, which is not declared in this unit",
                form.name.node, form.semantic.node
            ),
        ));
    }

    let modes = form
        .modes
        .iter()
        .filter_map(|mode| match form_u16(mode, "execution-mode width") {
            Ok(value) => Some(value),
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                None
            }
        })
        .collect();

    let mut operands = Vec::with_capacity(form.operands.len());
    for (expected_index, operand) in form.operands.iter().enumerate() {
        if operand.index.node != expected_index as i64 {
            diagnostics.push(Diagnostic::error(
                operand.index.span,
                format!(
                    "form operands must be declared once in order starting at 0; expected operand {expected_index}, found {}",
                    operand.index.node
                ),
            ));
        }

        let bits = match form_u16(&operand.bits, "operand width") {
            Ok(value) => value,
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                continue;
            }
        };
        let (value_bits, value_extension) = match &operand.value_extension {
            Some(value) => match form_u16(&value.bits, "extended value width") {
                Ok(value_bits) => (value_bits, value.extension.node),
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    continue;
                }
            },
            None => (bits, architectura_core::FormValueExtension::Identity),
        };
        let register_write = match &operand.register_write {
            Some(write) => match form_u16(&write.parent_bits, "parent-register width") {
                Ok(parent_bits) => Some(FormRegisterWrite {
                    parent_bits,
                    extension: write.extension.node,
                }),
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    continue;
                }
            },
            None => None,
        };
        operands.push(FormOperand {
            kind: operand.kind.node,
            register_class: operand.register_class.node,
            access: operand.access.node,
            bits,
            value_bits,
            value_extension,
            register_write,
        });
    }

    let descriptor = FormDescriptor {
        name: form.name.node.clone(),
        semantic: form.semantic.node.clone(),
        decoder: form.decoder.node.clone(),
        family: form.family.node.clone(),
        modes,
        features: form
            .features
            .iter()
            .map(|feature| feature.node.clone())
            .collect(),
        operands,
        lowering: form.lowering.as_ref().map(|lowering| lowering.node.clone()),
    };
    if let Err(error) = descriptor.validate() {
        diagnostics.push(Diagnostic::error(
            form.span,
            format!("invalid form `{}`: {error}", form.name.node),
        ));
    }

    let fixed_operands = form
        .fixed_operands
        .iter()
        .filter_map(
            |fixed| match form_u16(&fixed.operand, "fixed operand index") {
                Ok(operand) => Some(FormFixedOperand {
                    operand,
                    register: fixed.register.node.clone(),
                }),
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    None
                }
            },
        )
        .collect();
    let implicit_operands = form
        .implicit_operands
        .iter()
        .filter_map(|implicit| {
            let bits = match implicit.bits.as_ref() {
                Some(bits) => match form_u16(bits, "implicit operand width") {
                    Ok(bits) => Some(bits),
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                None => None,
            };
            Some(FormImplicitOperand {
                name: implicit.name.node.clone(),
                kind: implicit.kind.node,
                access: implicit.access.node,
                register_class: implicit.register_class.node,
                bits,
            })
        })
        .collect();
    let mask = form.mask.as_ref().and_then(|mask| {
        let operand = match form_u16(&mask.operand, "masked destination operand index") {
            Ok(operand) => operand,
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                return None;
            }
        };
        let bits = match form_u16(&mask.bits, "mask width") {
            Ok(bits) => bits,
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                return None;
            }
        };
        Some(FormMaskDecorator {
            operand,
            bits,
            availability: mask.availability.node,
            zeroing: mask.zeroing.node,
        })
    });
    let vsib = form
        .vsib
        .iter()
        .filter_map(|address| {
            let operand = match form_u16(&address.operand, "VSIB operand index") {
                Ok(operand) => operand,
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    return None;
                }
            };
            let index_bits = match form_u16(&address.index_bits, "VSIB index width") {
                Ok(bits) => bits,
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    return None;
                }
            };
            let vector_bits = match form_u16(&address.vector_bits, "VSIB vector width") {
                Ok(bits) => bits,
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    return None;
                }
            };
            Some(FormVsibAddress {
                operand,
                index_bits,
                vector_bits,
            })
        })
        .collect();
    let evex_b = form.evex_b.as_ref().and_then(|evex_b| match evex_b {
        crate::ast::FormEvexBDecl::Broadcast {
            operand,
            element_bits,
            register,
            availability,
            ..
        } => {
            let operand = match form_u16(operand, "EVEX.b broadcast operand index") {
                Ok(value) => value,
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    return None;
                }
            };
            let element_bits = match form_u16(element_bits, "EVEX.b broadcast element width") {
                Ok(value) => value,
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    return None;
                }
            };
            Some(FormEvexB {
                availability: availability.node,
                meaning: match register {
                    Some(register) => FormEvexBMeaning::BroadcastOrRegister {
                        operand,
                        element_bits,
                        register: register.node,
                    },
                    None => FormEvexBMeaning::Broadcast {
                        operand,
                        element_bits,
                    },
                },
            })
        }
        crate::ast::FormEvexBDecl::EmbeddedRounding { availability, .. } => Some(FormEvexB {
            availability: availability.node,
            meaning: FormEvexBMeaning::EmbeddedRounding,
        }),
        crate::ast::FormEvexBDecl::SuppressAllExceptions { availability, .. } => Some(FormEvexB {
            availability: availability.node,
            meaning: FormEvexBMeaning::SuppressAllExceptions,
        }),
    });
    let immediates = form
        .immediates
        .iter()
        .filter_map(|immediate| {
            Some(FormImmediateEncoding {
                operand: match form_u16(&immediate.operand, "immediate operand index") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                domain: immediate.domain.node,
                priority: match form_u16(&immediate.priority, "immediate priority") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
            })
        })
        .collect();
    let immediate_constants = form
        .immediates
        .iter()
        .filter_map(|immediate| {
            let value = immediate.constant.as_ref()?;
            Some(FormImmediateConstant {
                operand: match form_u16(&immediate.operand, "immediate operand index") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                value: value.node,
            })
        })
        .collect();
    let upper_lane_writes = form
        .upper_lane_writes
        .iter()
        .filter_map(|write| {
            Some(FormUpperLaneWrite {
                operand: match form_u16(&write.operand, "upper-lane operand index") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                parent_bits: match form_u16(&write.parent_bits, "upper-lane parent width") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                behavior: write.behavior.node,
            })
        })
        .collect();
    let operand_alternatives = form
        .operand_alternatives
        .iter()
        .filter_map(|alternative| {
            Some(FormOperandEncodingAlternative {
                operand: match form_u16(&alternative.operand, "alternative operand index") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                kind: alternative.kind.node,
                register_class: alternative.register_class.node,
                bits: match form_u16(&alternative.bits, "alternative operand width") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
            })
        })
        .collect();
    let memory_effects = form
        .memory_effects
        .iter()
        .filter_map(|effect| {
            let target = match &effect.target {
                crate::ast::FormMemoryTargetDecl::Operand(operand) => FormMemoryTarget::Operand(
                    match form_u16(operand, "memory-effect operand index") {
                        Ok(value) => value,
                        Err(diagnostic) => {
                            diagnostics.push(diagnostic);
                            return None;
                        }
                    },
                ),
                crate::ast::FormMemoryTargetDecl::Implicit(name) => {
                    FormMemoryTarget::Implicit(name.node.clone())
                }
            };
            Some(FormMemoryEffect {
                target,
                access: effect.access.node,
                fault: effect.fault.node,
                alias: effect.alias.node,
                atomicity: effect.atomicity.node,
            })
        })
        .collect();
    let addresses = form
        .addresses
        .iter()
        .filter_map(|address| {
            let mut address_sizes = Vec::with_capacity(address.address_sizes.len());
            for size in &address.address_sizes {
                match form_u16(size, "address size") {
                    Ok(value) => address_sizes.push(value),
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                }
            }
            let displacement_bits = match &address.displacement_bits {
                Some(bits) => match form_u16(bits, "address displacement width") {
                    Ok(value) => Some(value),
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                None => None,
            };
            Some(FormAddressEncoding {
                operand: match form_u16(&address.operand, "address operand index") {
                    Ok(value) => value,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        return None;
                    }
                },
                kind: address.kind.node,
                address_sizes,
                override_availability: address.override_availability.node,
                displacement_bits,
            })
        })
        .collect();
    let extensions = FormExtensions {
        fixed_operands,
        implicit_operands,
        mask,
        sae: form
            .sae
            .as_ref()
            .map_or(FormDecoratorAvailability::Forbidden, |sae| sae.node),
        embedded_rounding: form
            .embedded_rounding
            .iter()
            .map(|rounding| rounding.node)
            .collect(),
        prefixes: FormPrefixes {
            lock: form
                .prefixes
                .lock
                .as_ref()
                .map_or(FormDecoratorAvailability::Forbidden, |prefix| prefix.node),
            rep: form
                .prefixes
                .rep
                .as_ref()
                .map_or(FormDecoratorAvailability::Forbidden, |prefix| prefix.node),
            repne: form
                .prefixes
                .repne
                .as_ref()
                .map_or(FormDecoratorAvailability::Forbidden, |prefix| prefix.node),
        },
        vsib,
        evex_b,
        immediates,
        immediate_constants,
        upper_lane_writes,
        operand_alternatives,
        memory_effects,
        addresses,
    };
    if let Err(error) = extensions.validate_against(&descriptor) {
        diagnostics.push(Diagnostic::error(
            form.span,
            format!("invalid form extension for `{}`: {error}", form.name.node),
        ));
    }
    let mvex = lower_form_mvex(form, &descriptor, &extensions, &mut diagnostics);

    if diagnostics.is_empty() {
        Ok(CompiledForm {
            descriptor,
            extensions,
            mvex,
        })
    } else {
        Err(diagnostics)
    }
}

fn lower_form_mvex(
    form: &crate::ast::FormDecl,
    descriptor: &FormDescriptor,
    extensions: &FormExtensions,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<FormMvex> {
    let eviction_hint = match (&form.mvex_eviction_hint, form.mvex_operands.is_empty()) {
        (None, true) => return None,
        (Some(hint), false) => hint.node,
        (Some(hint), true) => {
            diagnostics.push(Diagnostic::error(
                hint.span,
                "`mvex eviction_hint` needs at least one `mvex operand` contract",
            ));
            return None;
        }
        (None, false) => {
            diagnostics.push(Diagnostic::error(
                form.mvex_operands[0].span,
                "an MVEX form must state `mvex eviction_hint optional|ignored|opcode 0|opcode 1;`",
            ));
            return None;
        }
    };
    let mut operands = Vec::with_capacity(form.mvex_operands.len());
    for entry in &form.mvex_operands {
        let operand = match form_u16(&entry.operand, "MVEX operand index") {
            Ok(value) => value,
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                return None;
            }
        };
        let mut conversions = Vec::with_capacity(entry.conversions.len());
        for (conversion, bits) in &entry.conversions {
            match form_u16(bits, "MVEX memory conversion width") {
                Ok(bits) => conversions.push(FormMvexMemoryConversion {
                    conversion: conversion.node,
                    bits,
                }),
                Err(diagnostic) => {
                    diagnostics.push(diagnostic);
                    return None;
                }
            }
        }
        operands.push(FormMvexOperand {
            operand,
            conversions,
            swizzles: entry.swizzles.iter().map(|swizzle| swizzle.node).collect(),
        });
    }
    let mvex = FormMvex {
        operands,
        eviction_hint,
    };
    if let Err(error) = mvex.validate_against(descriptor, extensions) {
        diagnostics.push(Diagnostic::error(
            form.span,
            format!("invalid MVEX contract for `{}`: {error}", form.name.node),
        ));
        return None;
    }
    Some(mvex)
}

fn form_u16(value: &Spanned<i64>, what: &str) -> Result<u16, Diagnostic> {
    u16::try_from(value.node).map_err(|_| {
        Diagnostic::error(
            value.span,
            format!(
                "{what} {} is out of range (expected 0..={})",
                value.node,
                u16::MAX
            ),
        )
    })
}

fn dedupe(
    diagnostics: &mut Vec<Diagnostic>,
    seen: &mut HashMap<String, ()>,
    name: &Spanned<String>,
    what: &str,
) {
    if seen.insert(name.node.clone(), ()).is_some() {
        diagnostics.push(Diagnostic::error(
            name.span,
            format!("{what} `{}` is already defined", name.node),
        ));
    }
}

fn dedupe_route(
    diagnostics: &mut Vec<Diagnostic>,
    seen: &mut HashMap<(RouteKind, String), ()>,
    route: &Spanned<String>,
    kind: RouteKind,
) {
    if seen.insert((kind, route.node.clone()), ()).is_some() {
        diagnostics.push(Diagnostic::error(
            route.span,
            format!(
                "{kind:?} mnemonic route `{}` is already defined",
                route.node
            ),
        ));
    }
}

fn lower_pattern(
    pattern: &PatternDecl,
    ctx: &LowerCtx,
    references: &HashMap<String, &'static SemProgramRef<'static>>,
) -> Result<CompiledProgram, Vec<Diagnostic>> {
    let bindings = Bindings::default();
    let revision = pattern.revision.as_ref().map(|r| r.node);
    let identity = pattern.identity.as_ref();
    lower_body(LowerBody {
        symbol: &pattern.name.node,
        route: &pattern.name.node,
        span: pattern.span,
        body: &pattern.body,
        bindings: &bindings,
        ctx,
        revision,
        identity,
        fidelity: pattern.fidelity.as_ref().map(|fidelity| fidelity.node),
        preserve_form: pattern.preserve_form,
        declared_slots: pattern.slots.as_ref(),
        routed: true,
        stack_effect: None,
        route_kind: RouteKind::Ordinary,
        references,
        compound: &[],
        hoist_invariants: !pattern.no_hoist && !pattern.exact,
        exact: pattern.exact,
    })
}

fn lower_subprogram(
    subprogram: &SubprogramDecl,
    ctx: &LowerCtx,
    references: &HashMap<String, &'static SemProgramRef<'static>>,
) -> Result<CompiledProgram, Vec<Diagnostic>> {
    let bindings = Bindings::default();
    lower_body(LowerBody {
        symbol: &subprogram.name.node,
        route: &subprogram.name.node,
        span: subprogram.span,
        body: &subprogram.body,
        bindings: &bindings,
        ctx,
        revision: None,
        identity: None,
        fidelity: None,
        preserve_form: false,
        declared_slots: subprogram.slots.as_ref(),
        routed: false,
        stack_effect: None,
        route_kind: RouteKind::Ordinary,
        references,
        compound: &[],
        hoist_invariants: true,
        exact: false,
    })
}

fn lower_program(
    program: &ProgramDecl,
    templates: &HashMap<&str, &TemplateDecl>,
    ctx: &LowerCtx,
    references: &HashMap<String, &'static SemProgramRef<'static>>,
) -> Result<CompiledProgram, Vec<Diagnostic>> {
    let Some(template) = templates.get(program.template.node.as_str()) else {
        return Err(vec![Diagnostic::error(
            program.template.span,
            format!("unknown template `{}`", program.template.node),
        )]);
    };

    if program.type_args.len() != template.type_params.len() {
        return Err(vec![Diagnostic::error(
            program.span,
            format!(
                "template `{}` expects {} type argument(s), but {} were supplied",
                template.name.node,
                template.type_params.len(),
                program.type_args.len()
            ),
        )]);
    }
    if program.width_args.len() != template.value_params.len() {
        return Err(vec![Diagnostic::error(
            program.span,
            format!(
                "template `{}` expects {} value argument(s), but {} were supplied",
                template.name.node,
                template.value_params.len(),
                program.width_args.len()
            ),
        )]);
    }

    let mut bindings = Bindings::default();
    for (parameter, argument) in template.type_params.iter().zip(&program.type_args) {
        let kind = parameter.kind.node;
        if !matches!(kind, MetaKind::BinOp | MetaKind::UnOp) {
            if !name_kind_accepts(kind, &argument.node, ctx) {
                return Err(vec![Diagnostic::error(
                    argument.span,
                    format!(
                        "`{}` is not a valid argument for parameter `{}: {}`",
                        argument.node,
                        parameter.name.node,
                        meta_kind_name(kind)
                    ),
                )]);
            }
            bindings
                .names
                .insert(parameter.name.node.as_str(), argument.clone());
            continue;
        }
        let resolved = match kind {
            MetaKind::BinOp => match concrete_binop(&argument.node) {
                Some(op) => ResolvedOp::Bin(op),
                None => {
                    return Err(vec![Diagnostic::error(
                        argument.span,
                        format!(
                            "`{}` is not a known binary operator for parameter `{}: binop`",
                            argument.node, parameter.name.node
                        ),
                    )]);
                }
            },
            MetaKind::UnOp => match concrete_unop(&argument.node) {
                Some(op) => ResolvedOp::Un(op),
                None => {
                    return Err(vec![Diagnostic::error(
                        argument.span,
                        format!(
                            "`{}` is not a known unary operator for parameter `{}: unop`",
                            argument.node, parameter.name.node
                        ),
                    )]);
                }
            },
            _ => unreachable!("name kinds are bound above"),
        };
        bindings.ops.insert(parameter.name.node.as_str(), resolved);
    }
    for (parameter, argument) in template.value_params.iter().zip(&program.width_args) {
        bindings
            .widths
            .insert(parameter.name.node.as_str(), argument.node);
    }

    let stack_effect = match &template.stack_effect {
        Some(StackEffectDecl::Apply { inputs, output }) => Some(OperandStackEffect::Apply {
            pops: u8::try_from(inputs.len()).map_err(|_| {
                vec![Diagnostic::error(
                    template.name.span,
                    "stack effect cannot consume more than 255 words",
                )]
            })?,
            pushes: u8::from(output.is_some()),
        }),
        Some(StackEffectDecl::Peek { .. }) => Some(OperandStackEffect::Peek),
        Some(StackEffectDecl::Swap) => Some(OperandStackEffect::Swap),
        None => None,
    };

    lower_body(LowerBody {
        symbol: &program.symbol.node,
        route: &program.route.node,
        span: program.span,
        body: &template.body,
        bindings: &bindings,
        ctx,
        revision: None,
        identity: program.identity.as_ref().or(template.identity.as_ref()),
        fidelity: program
            .fidelity
            .as_ref()
            .or(template.fidelity.as_ref())
            .map(|fidelity| fidelity.node),
        preserve_form: program.preserve_form || template.preserve_form,
        declared_slots: program.slots.as_ref(),
        routed: true,
        stack_effect,
        route_kind: program.route_kind,
        references,
        compound: &program.compound,
        hoist_invariants: !program.no_hoist
            && !template.no_hoist
            && !program.exact
            && !template.exact,
        exact: program.exact || template.exact,
    })
}

/// The inputs to `lower_body`. Named fields rather than a twelve-argument
/// signature: `symbol` and `route` are both `&str` and are equal for patterns
/// but not for programs, and `routed` and `hoist_invariants` are bare `bool`s
/// four positions apart. Every one of those is a silent swap positionally.
struct LowerBody<'a, 'b, 'c> {
    symbol: &'a str,
    route: &'a str,
    span: Span,
    body: &'a [Stmt],
    bindings: &'a Bindings<'b>,
    ctx: &'a LowerCtx<'c>,
    revision: Option<i64>,
    /// `@identity("…")`: the program's explicit semantic identity.
    identity: Option<&'a Spanned<String>>,
    /// `@fidelity(…)`: the program's authored fidelity declaration.
    fidelity: Option<architectura_core::ProgramFidelity>,
    /// `@preserve_form`: the program is a preserved-form opaque boundary.
    preserve_form: bool,
    declared_slots: Option<&'a Spanned<i64>>,
    routed: bool,
    stack_effect: Option<OperandStackEffect>,
    route_kind: RouteKind,
    references: &'a HashMap<String, &'static SemProgramRef<'static>>,
    compound: &'a [CompoundMemberDecl],
    hoist_invariants: bool,
    /// `@exact`: the body is the table — exempt from the dead-value check.
    exact: bool,
}

fn lower_body(request: LowerBody<'_, '_, '_>) -> Result<CompiledProgram, Vec<Diagnostic>> {
    let LowerBody {
        symbol,
        route,
        span,
        body,
        bindings,
        ctx,
        revision,
        identity,
        fidelity,
        preserve_form,
        declared_slots,
        routed,
        stack_effect,
        route_kind,
        references,
        compound,
        hoist_invariants,
        exact,
    } = request;
    let mut builder = SemProgramBuilder::new();
    if let Some(revision) = revision {
        match u32::try_from(revision) {
            Ok(revision) => {
                builder = builder
                    .with_revision(architectura_core::SemanticProgramRevision::new(revision));
            }
            Err(_) => {
                return Err(vec![Diagnostic::error(
                    span,
                    format!("revision {revision} is out of range (expected 0..=u32::MAX)"),
                )]);
            }
        }
    }
    if let Some(identity) = identity {
        let leaked: &'static str = Box::leak(identity.node.clone().into_boxed_str());
        builder = builder.with_identity(leaked);
    }
    if let Some(fidelity) = fidelity {
        builder = builder.with_fidelity(fidelity);
    }
    if preserve_form {
        builder = builder.with_preserved_form();
    }
    let mut lowering = BodyLowering::new(builder, bindings, ctx, references);
    lowering.evm_stack = stack_effect;

    lowering.pinned_slots = collect_pinned_slots(body, lowering.ctx);

    let mut top: Vec<MicroOpRef<'static>> = Vec::new();
    let phased = body.iter().any(|stmt| matches!(stmt, Stmt::Phase(_)));
    let members = if phased {
        if !compound.is_empty() {
            return Err(vec![Diagnostic::error(
                span,
                "cannot mix `phase` blocks with a numeric `compound(..)` clause",
            )]);
        }
        let mut members = Vec::with_capacity(body.len());
        for stmt in body {
            let Stmt::Phase(phase) = stmt else {
                return Err(vec![Diagnostic::error(
                    stmt_span(stmt),
                    "unphased statement: all top-level statements must be inside a `phase` block",
                )]);
            };
            let start = top.len();
            lowering.lower_stmts(&mut top, &phase.body);
            if !lowering.diagnostics.is_empty() {
                return Err(lowering.diagnostics);
            }
            if top.len() == start {
                return Err(vec![Diagnostic::error(
                    phase.span,
                    "`phase` block emits no operations",
                )]);
            }
            let role = compound_role(&phase.role, phase.span).map_err(|d| vec![d])?;
            members.push(CompoundMemberSpec::new(
                role,
                start as u32,
                (top.len() - 1) as u32,
            ));
        }
        members
    } else {
        lowering.lower_stmts(&mut top, body);
        if !lowering.diagnostics.is_empty() {
            return Err(lowering.diagnostics);
        }
        lower_compound_members(compound, symbol, span, top.len())?
    };

    // Nothing on the `.asem` -> `SemProgram` -> `IrEmitter` path ran a
    // simplifier, so a computation that did not vary between lanes was
    // re-emitted once per lane on every lift. See `cleanup` for why the
    // analysis is sound in the presence of micro-ops it does not model.
    if hoist_invariants && members.is_empty() {
        crate::cleanup::run(&mut top);
    }

    // A value nothing reads is an authoring mistake, not something to quietly
    // delete: the checked-in table is meant to be a faithful transcription of
    // the source, so the source is what has to change. Opt-in, because it
    // rejects sources that are legal today -- see `deny_dead_values`.
    let dead = if !exact && crate::cleanup::deny_dead_values() {
        crate::cleanup::dead_values(&top, lowering.allocated_slots)
    } else {
        Default::default()
    };
    if !dead.is_empty() {
        let names = dead
            .iter()
            .map(|slot| match lowering.name_of_slot(*slot) {
                Some(name) => format!("`{name}` (slot {slot})"),
                None => format!("slot {slot}"),
            })
            .collect::<Vec<_>>()
            .join(", ");
        return Err(vec![Diagnostic::error(
            span,
            format!(
                "`{symbol}` computes {} value(s) that nothing reads: {names}",
                dead.len()
            ),
        )
        .with_note(
            "remove the binding, or feed it into the result the program writes",
        )]);
    }

    if let Some(declared) = declared_slots {
        let capacity = match u16::try_from(declared.node) {
            Ok(0) => {
                return Err(vec![Diagnostic::error(
                    declared.span,
                    "slot capacity must be a positive integer",
                )]);
            }
            Ok(capacity) => capacity,
            Err(_) => {
                return Err(vec![Diagnostic::error(
                    declared.span,
                    format!(
                        "slot capacity {} is out of range (expected 1..=u16::MAX)",
                        declared.node
                    ),
                )]);
            }
        };
        if capacity < lowering.allocated_slots {
            return Err(vec![Diagnostic::error(
                declared.span,
                format!(
                    "declared slot capacity {capacity} is smaller than the {} slot(s) referenced by the program",
                    lowering.allocated_slots
                ),
            )]);
        }
        while lowering.allocated_slots < capacity {
            if lowering.reserve(declared.span).is_none() {
                break;
            }
        }
        if !lowering.diagnostics.is_empty() {
            return Err(lowering.diagnostics);
        }
    }

    // Replay the collected top-level ops into the builder (which enforces
    // terminal ordering and resource limits) and run the canonical verifier.
    for op in top {
        if let Err(error) = lowering.builder.push_untyped(op) {
            return Err(vec![Diagnostic::error(
                span,
                format!("could not assemble `{symbol}`: {error}"),
            )]);
        }
    }

    let slot_names = lowering.slot_names();
    if !members.is_empty() {
        lowering.builder = lowering.builder.with_compound_members(members);
    }
    match lowering.builder.finish() {
        Ok(built) => Ok(CompiledProgram {
            symbol: symbol.to_string(),
            route: route.to_string(),
            route_kind,
            routed,
            stack_effect,
            program: built,
            slot_names,
        }),
        Err(error) => Err(vec![verification_error(symbol, span, &error)]),
    }
}

fn compound_role(role: &CompoundRoleDecl, span: Span) -> Result<CompoundMemberRole, Diagnostic> {
    let index = |index| {
        u16::try_from(index)
            .map_err(|_| Diagnostic::error(span, "compound phase index must be in 0..=65535"))
    };
    Ok(match *role {
        CompoundRoleDecl::Operation(i) => CompoundMemberRole::Operation { index: index(i)? },
        CompoundRoleDecl::MemoryAccess(i) => CompoundMemberRole::MemoryAccess { index: index(i)? },
        CompoundRoleDecl::Completion => CompoundMemberRole::Completion,
    })
}

/// Check the legacy numeric ranges before handing the typed partition to the verifier.
fn lower_compound_members(
    members: &[CompoundMemberDecl],
    symbol: &str,
    span: Span,
    op_count: usize,
) -> Result<Vec<CompoundMemberSpec>, Vec<Diagnostic>> {
    if members.is_empty() {
        return Ok(Vec::new());
    }
    let mut lowered = Vec::with_capacity(members.len());
    let mut expected_first: i64 = 0;
    let last_index = op_count as i64 - 1;
    for member in members {
        if member.first.node != expected_first {
            return Err(vec![Diagnostic::error(
                member.first.span,
                format!(
                    "`{symbol}`: compound phases must partition the program contiguously — \
                     expected this phase to start at op {expected_first}, found {}",
                    member.first.node
                ),
            )]);
        }
        if member.last.node < member.first.node {
            return Err(vec![Diagnostic::error(
                member.last.span,
                format!(
                    "`{symbol}`: compound phase ends at op {} before it starts at op {}",
                    member.last.node, member.first.node
                ),
            )]);
        }
        if member.last.node > last_index {
            return Err(vec![Diagnostic::error(
                member.last.span,
                format!(
                    "`{symbol}`: compound phase ends at op {} but the program emits {op_count} \
                     top-level op(s), so the last valid index is {last_index}",
                    member.last.node
                ),
            )]);
        }
        let role = compound_role(&member.role, member.span).map_err(|d| vec![d])?;
        lowered.push(CompoundMemberSpec::new(
            role,
            member.first.node as u32,
            member.last.node as u32,
        ));
        expected_first = member.last.node + 1;
    }
    if expected_first != op_count as i64 {
        return Err(vec![Diagnostic::error(
            members.last().map_or(span, |member| member.span),
            format!(
                "`{symbol}`: compound phases must cover every top-level op — they stop at op {} \
                 but the program emits {op_count}",
                expected_first - 1
            ),
        )]);
    }
    Ok(lowered)
}

struct BodyLowering<'a> {
    builder: SemProgramBuilder<'static>,
    env: HashMap<String, u16>,
    bindings: &'a Bindings<'a>,
    ctx: &'a LowerCtx<'a>,
    /// Enforce the EVM stack boundary on resolved identities and decoder operands.
    evm_stack: Option<OperandStackEffect>,
    /// Active numeric `static for` loop variables, from outermost to innermost,
    /// paired with an optional non-zero start offset (`None` for `0 .. end`).
    ///
    /// The innermost variable's 0-based counter is `ImmExpr::Lane`; one `k`
    /// loops further out is `ImmExpr::OuterLane(k)`.
    loop_vars: Vec<(String, Option<ImmExpr>)>,
    /// Emit-time constants bound by set-iteration `static for` loops, resolved to
    /// `ImmExpr::Lit`. Saved and restored around each expansion so members don't
    /// leak past the loop.
    meta_consts: HashMap<String, i64>,
    /// Widths of `let`-bound slots, as far as the defining op states one: the
    /// index width of a bank selector `NAME[idx]`, the source of `resize`.
    slot_widths: HashMap<u16, ImmExpr>,
    /// Results of external evaluators, for explicit masking at field writes.
    opaque_results: HashSet<u16>,
    /// Width equalities established by the currently selected static branches.
    width_equalities: Vec<(ImmExpr, i64)>,
    /// The active `when` guard: a one-bit condition slot that register and flag
    /// writes in scope must be selected against. `None` outside any guard.
    active_guard: Option<u16>,
    /// Slots visible before each eagerly evaluated inline `select` arm.
    select_arm_inputs: Vec<HashSet<u16>>,
    /// Preferred slots for names declared in a mutually exclusive sibling arm.
    /// Hints affect allocation only; they never make the hinted name readable.
    slot_hints: HashMap<String, u16>,
    /// Every `@slot(n)` that appears anywhere in this body, collected before
    /// lowering starts. Unpinned bindings skip these indices.
    ///
    /// Without the reservation an unpinned binding takes the lowest free slot
    /// and a pin appearing later in the body is then rejected as already in
    /// use. That makes any unpinned binding unusable in a pinned body — which
    /// an `expand` of a shared fragment necessarily is, since a fragment cannot
    /// pin its own names without committing to one caller's layout.
    pinned_slots: std::collections::BTreeSet<u16>,
    /// The `over(..)` roles of the `flags` block currently being lowered, which
    /// the derived primitives (`zf`, `carry_add`, …) read. `None` outside one.
    flag_roles: Option<FlagRoles>,
    /// Prior-value reads materialized for the `flags` block currently being
    /// lowered, so several `preserve`s of one flag share a single read, always
    /// ordered before this block writes that flag.
    flag_priors: HashMap<Flag, u16>,
    /// Constants materialized for the `flags` block currently being lowered,
    /// keyed by value and width. A six-flag block otherwise re-materializes
    /// `0` three times (ZF, SF, OF) and `1` twice; sharing them keeps the
    /// symbolic expression graph free of redundant leaves.
    flag_consts: HashMap<(i64, String), u16>,
    /// Role-derived primitives already materialized for the `flags` block being
    /// lowered. They are pure functions of the block's roles, which do not change
    /// within a block, so a primitive named by two arms — `sf` by both the sign
    /// arm and x86's shift-OF recipe — is computed once.
    flag_derived_cache: HashMap<String, u16>,
    /// Slots reserved so far, including trailing capacity requested by `@slots`.
    allocated_slots: u16,
    /// Whether each reserved builder slot has been claimed by a binding or an
    /// internal lowering temporary. Explicit bindings may leave `false` gaps.
    occupied_slots: Vec<bool>,
    diagnostics: Vec<Diagnostic>,
    references: &'a HashMap<String, &'static SemProgramRef<'static>>,
    /// Active hygienic fragment expansions, innermost last.
    frames: Vec<FragmentFrame>,
    /// Expansions started so far; numbers each frame's private locals.
    expansions: u32,
    /// Inside a `write_hook` block: the name of its written-register
    /// parameter, which `decoded operand NAME` resolves to.
    hook_target: Option<String>,
}

/// The register a `read reg`/`write reg` names: a plain [`RegRef`], or a bank
/// member whose meta index is not a compile-time constant and is resolved per
/// instruction (`ReadRegComputed` and its writes).
enum RegAccess {
    Reg(RegRef),
    Computed {
        base: RegisterId,
        offset: ImmExpr,
        count: u16,
    },
}

/// One hygienic fragment expansion: how the fragment's own names map to the
/// caller's. Value names not in `values` are the expansion's private locals.
struct FragmentFrame {
    id: u32,
    /// Value parameters and outputs → the caller's (resolved) env key.
    values: HashMap<String, String>,
    readonly: HashSet<u16>,
    inout_widths: HashMap<u16, ImmExpr>,
    /// Caller-side `@slot(n)` pins on outputs, by resolved env key.
    output_pins: HashMap<String, Spanned<i64>>,
    /// Meta parameters → their value, evaluated at the expansion site.
    metas: HashMap<String, ImmExpr>,
    /// `loop_vars.len()` at the expansion site. `metas` name lanes relative to
    /// it, so a use inside the fragment's own `static for` is shifted out.
    loop_depth: usize,
    /// Fault parameters → the caller's fault name.
    faults: HashMap<String, Spanned<String>>,
    /// Register parameters → the caller's register name.
    registers: HashMap<String, Spanned<String>>,
    /// Operator parameters.
    ops: HashMap<String, ResolvedOp>,
    /// Name-kind parameters (`cmp`, `fp_binop`, `opaque`, `round`, …) → the
    /// substituted argument name.
    names: HashMap<String, Spanned<String>>,
    /// Array parameters → the caller's array name, resolved in the caller's
    /// scope (the enclosing frame) element by element.
    arrays: HashMap<String, String>,
    /// `pred` parameters → their static predicate or constant.
    preds: HashMap<String, PredArg>,
}

/// The argument of a `pred` fragment parameter.
#[derive(Clone, Copy)]
enum PredArg {
    /// A constant: `static if p` picks an arm at expansion.
    Const(bool),
    /// A static predicate: `static if p` emits a `StaticIf` on it.
    Pred(BuildPred),
}

impl<'a> BodyLowering<'a> {
    fn new(
        builder: SemProgramBuilder<'static>,
        bindings: &'a Bindings<'a>,
        ctx: &'a LowerCtx<'a>,
        references: &'a HashMap<String, &'static SemProgramRef<'static>>,
    ) -> Self {
        BodyLowering {
            builder,
            env: HashMap::new(),
            bindings,
            ctx,
            evm_stack: None,
            loop_vars: Vec::new(),
            meta_consts: HashMap::new(),
            slot_widths: HashMap::new(),
            opaque_results: HashSet::new(),
            width_equalities: Vec::new(),
            active_guard: None,
            select_arm_inputs: Vec::new(),
            slot_hints: HashMap::new(),
            pinned_slots: std::collections::BTreeSet::new(),
            flag_roles: None,
            flag_priors: HashMap::new(),
            flag_consts: HashMap::new(),
            flag_derived_cache: HashMap::new(),
            allocated_slots: 0,
            occupied_slots: Vec::new(),
            diagnostics: Vec::new(),
            references,
            frames: Vec::new(),
            expansions: 0,
            hook_target: None,
        }
    }
}

/// Lower a `write_hook`: its three blocks share one hook-relative slot space
/// and one scope (prologue names are visible to both write blocks,
/// `before_write` names to `after_write`), are emitted exactly as written, and
/// are checked by `WriteHookRef::validate`.
fn lower_write_hook(
    decl: &WriteHookDecl,
    ctx: &LowerCtx,
    references: &HashMap<String, &'static SemProgramRef<'static>>,
) -> Result<CompiledWriteHook, Vec<Diagnostic>> {
    let error = |span: Span, message: String| vec![Diagnostic::error(span, message)];
    let bank = decl.register.node.as_str();
    let Some(first) = ctx
        .source_registers
        .get(bank)
        .copied()
        .or_else(|| ctx.registers.get(bank))
    else {
        return Err(error(
            decl.register.span,
            format!("unknown register bank `{bank}`"),
        ));
    };
    let Some(&count) = ctx.register_counts.get(bank) else {
        return Err(error(
            decl.register.span,
            format!("write hook class `{bank}` is not a register bank; declare it with `count N`"),
        ));
    };
    let max_bits = match u16::try_from(decl.max_bits.node) {
        Ok(bits) if bits > 0 => bits,
        _ => {
            return Err(error(
                decl.max_bits.span,
                format!("max_bits {} must be in 1..=65535", decl.max_bits.node),
            ))
        }
    };
    let spill = match &decl.list_spill {
        None => None,
        Some((slot, count)) => match (u16::try_from(slot.node), u16::try_from(count.node)) {
            (Ok(slot), Ok(count)) if count > 0 && slot.checked_add(count).is_some() => {
                Some((slot, count))
            }
            _ => {
                return Err(error(
                    count.span,
                    format!(
                        "list_spill @slot({}) count {} is out of range",
                        slot.node, count.node
                    ),
                ))
            }
        },
    };

    let bindings = Bindings::default();
    let mut lowering = BodyLowering::new(SemProgramBuilder::new(), &bindings, ctx, references);
    for block in [&decl.prologue, &decl.before_write, &decl.after_write] {
        let pins = collect_pinned_slots(block, ctx);
        lowering.pinned_slots.extend(pins);
    }
    if let Some((first, count)) = spill {
        lowering.pinned_slots.extend(first..first + count);
    }

    let mut prologue = Vec::new();
    lowering.lower_stmts(&mut prologue, &decl.prologue);
    let bound_before: std::collections::HashSet<String> = lowering.env.keys().cloned().collect();
    lowering.hook_target = Some(decl.before_target.node.clone());
    let mut before = Vec::new();
    lowering.lower_stmts(&mut before, &decl.before_write);
    let saved: Vec<(String, u16)> = lowering
        .env
        .iter()
        .filter(|(name, _)| !bound_before.contains(*name))
        .map(|(name, slot)| (name.clone(), *slot))
        .collect();
    if lowering.env.contains_key(&decl.after_guard.node) {
        return Err(error(
            decl.after_guard.span,
            format!(
                "write-guard name `{}` is already bound in the hook",
                decl.after_guard.node
            ),
        ));
    }
    lowering.env.insert(
        decl.after_guard.node.clone(),
        architectura_core::HOOK_GUARD_SLOT,
    );
    lowering
        .slot_widths
        .insert(architectura_core::HOOK_GUARD_SLOT, ImmExpr::Lit(1));
    lowering.hook_target = Some(decl.after_target.node.clone());
    let mut after = Vec::new();
    lowering.lower_stmts(&mut after, &decl.after_write);
    if !lowering.diagnostics.is_empty() {
        return Err(lowering.diagnostics);
    }

    let list_spill = match spill {
        None => None,
        Some((first, count)) => {
            let [(name, saved)] = saved.as_slice() else {
                return Err(error(
                    decl.span,
                    format!(
                        "with `list_spill`, `before_write` must bind exactly one value (it binds {})",
                        saved.len()
                    ),
                ));
            };
            let width = lowering
                .slot_widths
                .get(saved)
                .and_then(fold_const_imm)
                .and_then(|width| u16::try_from(width).ok());
            let Some(width) = width else {
                return Err(error(
                    decl.span,
                    format!("the width of `before_write` value `{name}` must be a constant"),
                ));
            };
            if let Some(used) = (first..first + count)
                .find(|slot| lowering.occupied_slots.get(usize::from(*slot)) == Some(&true))
            {
                return Err(error(
                    decl.span,
                    format!("list_spill slot {used} is also bound by the hook"),
                ));
            }
            Some(architectura_core::WriteHookListSpill {
                first,
                count,
                saved: *saved,
                width,
            })
        }
    };
    let slots = spill.map_or(lowering.allocated_slots, |(first, count)| {
        lowering.allocated_slots.max(first + count)
    });
    let hook: &'static WriteHookRef<'static> = Box::leak(Box::new(WriteHookRef {
        name: Box::leak(decl.name.node.clone().into_boxed_str()),
        class: architectura_core::RegisterClassSpec {
            arch: first.arch,
            first_cid: first.cid,
            count: u32::from(count),
        },
        max_bits,
        identity: Box::leak(decl.identity.node.clone().into_boxed_str()),
        slots,
        list_spill,
        prologue: leak_ops(prologue),
        before_write: leak_ops(before),
        after_write: leak_ops(after),
    }));
    hook.validate()
        .map_err(|problem| error(decl.span, problem.to_string()))?;
    Ok(CompiledWriteHook { hook })
}

impl BodyLowering<'_> {
    fn lower_stmts(&mut self, sink: &mut Vec<MicroOpRef<'static>>, stmts: &[Stmt]) {
        let mut terminated = false;
        for statement in stmts {
            if terminated {
                self.diagnostics.push(Diagnostic::error(
                    stmt_span(statement),
                    "statement appears after the terminal `finish`",
                ));
                continue;
            }
            if matches!(statement, Stmt::Finish(_) | Stmt::Control(_)) {
                terminated = true;
            }
            self.lower_stmt(sink, statement);
        }
    }

    fn lower_stmt(&mut self, sink: &mut Vec<MicroOpRef<'static>>, statement: &Stmt) {
        if !self.select_arm_inputs.is_empty()
            && !matches!(
                statement,
                Stmt::Let(_)
                    | Stmt::Expand(_)
                    | Stmt::StaticIf(_)
                    | Stmt::StaticFor(_)
                    | Stmt::SelectArm { .. }
            )
        {
            self.diagnostics.push(Diagnostic::error(
                stmt_span(statement),
                "an inline `select` arm cannot perform effects; bind the value before `select`",
            ));
            return;
        }
        match statement {
            Stmt::Let(binding) => {
                if let Some(dst) = self.binding_slot(&binding.name, binding.slot.as_ref()) {
                    let ops_before = sink.len();
                    if self.lower_rvalue_into(sink, dst, &binding.value).is_some()
                        && sink.len() > ops_before
                    {
                        let width = match &binding.value {
                            Rvalue::ReadVectorOperand { .. } | Rvalue::VecBlend { .. } => {
                                self.slot_widths.get(&dst).copied()
                            }
                            _ => self.infer_op_width(sink.last().unwrap(), dst),
                        };
                        self.record_slot_width(dst, width, binding.span);
                        if let Some(status) = binding.value.status_binding()
                            && let Some(slot) = self.slot_of(&status.name)
                        {
                            let bits = if matches!(binding.value, Rvalue::LoadTry { .. }) {
                                1
                            } else {
                                32
                            };
                            self.record_slot_width(
                                slot,
                                Some(ImmExpr::Lit(bits)),
                                status.name.span,
                            );
                        }
                    }
                }
            }
            Stmt::Phase(phase) => self.diagnostics.push(Diagnostic::error(
                phase.span,
                "nested `phase` block; phases must be at the top level of a program",
            )),
            Stmt::SelectArm { body, .. } => {
                self.select_arm_inputs
                    .push(self.env.values().copied().collect());
                self.lower_stmts(sink, body);
                self.select_arm_inputs.pop();
            }
            Stmt::OpaqueIntrinsic(invocation) => {
                if self.reject_under_guard(
                    invocation.span,
                    "`opaque`",
                    "a structured opaque execution cannot be conditionally committed",
                ) {
                    return;
                }
                let intrinsic = self.alias(&invocation.intrinsic);
                let Some(spec) = self
                    .ctx
                    .opaque_intrinsics
                    .get(intrinsic.node.as_str())
                    .copied()
                else {
                    self.diagnostics.push(Diagnostic::error(
                        intrinsic.span,
                        format!("unknown opaque intrinsic `{}`", intrinsic.node),
                    ));
                    return;
                };
                if self.evm_stack.is_some() && !evm_stack_safe_opaque(spec) {
                    self.diagnostics.push(Diagnostic::error(
                        intrinsic.span,
                        "stack body opaque contract must fall through, have no register effects, and access only known nonstack EVM spaces",
                    ));
                    return;
                }

                // Claim every output before resolving inputs or width. This keeps
                // multi-output allocation one transaction in source order, while
                // the core materializer remains authoritative for arity/typing.
                let mut dsts = Vec::with_capacity(invocation.destinations.len());
                for (destination, pin) in invocation
                    .destinations
                    .iter()
                    .zip(&invocation.destination_slots)
                {
                    let Some(dst) = self.binding_slot(destination, pin.as_ref()) else {
                        return;
                    };
                    dsts.push(dst);
                }
                let mut args = Vec::with_capacity(invocation.arguments.len());
                for argument in &invocation.arguments {
                    let Some(arg) = self.slot_of(argument) else {
                        return;
                    };
                    args.push(arg);
                }
                let Some(w) = self.meta(&invocation.width) else {
                    return;
                };
                for &dst in &dsts {
                    self.record_slot_width(dst, Some(w), invocation.span);
                    self.opaque_results.insert(dst);
                }
                sink.push(MicroOpRef::OpaqueIntrinsic {
                    dsts: leak_slots(dsts),
                    args: leak_slots(args),
                    w,
                    descriptor: OpaqueIntrinsicTemplateRef::Owned(spec),
                });
            }
            Stmt::AtomicCmpxchg(compare) => {
                if self.reject_under_guard(
                    compare.span,
                    "`atomic_cmpxchg`",
                    "an atomic event cannot be conditionally committed",
                ) {
                    return;
                }
                let (Some(old), Some(ok)) = (
                    self.binding_slot(&compare.old, compare.old_slot.as_ref()),
                    self.binding_slot(&compare.success, compare.success_slot.as_ref()),
                ) else {
                    return;
                };
                let (Some(addr), Some(expected), Some(desired), Some(w), Some(event)) = (
                    self.slot_of(&compare.address),
                    self.slot_of(&compare.expected),
                    self.slot_of(&compare.desired),
                    self.meta(&compare.width),
                    self.atomic_event(&compare.event),
                ) else {
                    return;
                };
                self.record_slot_width(old, Some(w), compare.old.span);
                self.record_slot_width(ok, Some(ImmExpr::Lit(1)), compare.success.span);
                sink.push(MicroOpRef::AtomicCmpxchg {
                    old,
                    ok,
                    addr,
                    expected,
                    desired,
                    w,
                    event,
                    failure_ordering: compare.failure_ordering.node,
                    writeback_on_failure: compare.writeback_on_failure,
                });
            }
            Stmt::StoreExcl(store) => {
                let Some(dst) = self.binding_slot(&store.success, None) else {
                    return;
                };
                let (Some(addr), Some(src), Some(w), Some(event)) = (
                    self.slot_of(&store.address),
                    self.slot_of(&store.value),
                    self.meta(&store.width),
                    self.atomic_event(&store.event),
                ) else {
                    return;
                };
                self.record_slot_width(dst, Some(ImmExpr::Lit(1)), store.success.span);
                sink.push(match self.active_guard {
                    Some(cond) => MicroOpRef::StoreExclCond {
                        dst,
                        addr,
                        src,
                        cond,
                        w,
                        event,
                    },
                    None => MicroOpRef::StoreExcl {
                        dst,
                        addr,
                        src,
                        w,
                        event,
                    },
                });
            }
            Stmt::Transaction(transaction) => {
                if self.reject_under_guard(
                    transaction.span,
                    "`transaction`",
                    "transaction metadata applies to the whole authored region",
                ) {
                    return;
                }
                sink.push(MicroOpRef::Transaction {
                    model: transaction.model.node,
                });
            }
            Stmt::Progress(progress) => {
                if self.reject_under_guard(
                    progress.span,
                    "`progress`",
                    "progress metadata applies to the whole authored region",
                ) {
                    return;
                }
                sink.push(MicroOpRef::Progress {
                    model: progress.model.node,
                });
            }
            Stmt::Commit(commit) => {
                if self.reject_under_guard(
                    commit.span,
                    "`commit`",
                    "a conditional checkpoint has no canonical effect ordering",
                ) {
                    return;
                }
                sink.push(MicroOpRef::Commit);
            }
            Stmt::Control(control) => {
                if self.reject_under_guard(
                    control.span,
                    "control terminal",
                    "a terminal cannot be predicated by `when`",
                ) {
                    return;
                }
                let effect = match &control.effect {
                    ControlEffect::Jump { target } => {
                        EffectSpecRef::Jump(match self.control_target(target) {
                            Some(v) => v,
                            None => return,
                        })
                    }
                    ControlEffect::Branch { condition, target } => {
                        let (Some(cond), Some(taken)) =
                            (self.slot_of(condition), self.control_target(target))
                        else {
                            return;
                        };
                        EffectSpecRef::Branch {
                            cond,
                            taken,
                            delay_slots: 0,
                            annul: AnnulRule::None,
                        }
                    }
                    ControlEffect::Switch {
                        selector,
                        width,
                        cases,
                        default,
                    } => {
                        let Some(value) = self.slot_of(selector) else {
                            return;
                        };
                        let bits = match self.meta(width) {
                            Some(ImmExpr::Lit(bits)) if (1..=64).contains(&bits) => bits as u16,
                            Some(_) => {
                                self.diagnostics.push(Diagnostic::error(
                                    selector.span,
                                    "a switch selector width must be a literal from 1 to 64 bits",
                                ));
                                return;
                            }
                            None => return,
                        };
                        let direct = |this: &mut Self, target: &ControlTarget| match target {
                            ControlTarget::Direct(expr) => this.meta(expr),
                            ControlTarget::Indirect(value) => {
                                this.diagnostics.push(Diagnostic::error(
                                    value.span,
                                    "switch targets are direct: the table is data of the program",
                                ));
                                None
                            }
                            ControlTarget::Moded { mode, .. } => {
                                this.diagnostics.push(Diagnostic::error(
                                    mode.span,
                                    "switch targets stay in the current mode",
                                ));
                                None
                            }
                        };
                        let mut specs = Vec::with_capacity(cases.len());
                        for (constant, target) in cases {
                            let limit = if bits == 64 {
                                u64::MAX
                            } else {
                                (1u64 << bits) - 1
                            };
                            let unsigned = constant.node as u64;
                            let fits = if constant.node < 0 {
                                bits == 64
                            } else {
                                unsigned <= limit
                            };
                            if !fits {
                                self.diagnostics.push(Diagnostic::error(
                                    constant.span,
                                    format!("case constant does not fit in {bits} bits"),
                                ));
                                return;
                            }
                            let Some(target) = direct(self, target) else {
                                return;
                            };
                            specs.push(architectura_core::vm::ControlCaseSpecRef::u64(
                                unsigned, bits, target,
                            ));
                        }
                        let Some(default) = direct(self, default) else {
                            return;
                        };
                        EffectSpecRef::Switch {
                            value,
                            cases: Box::leak(specs.into_boxed_slice()),
                            default,
                        }
                    }
                    ControlEffect::Call {
                        target,
                        link,
                        timing,
                    } => {
                        let target = self.control_target(target);
                        let link = link.as_ref().map(|link| self.slot_of(link));
                        match (target, link) {
                            (Some(target), Some(Some(link))) => EffectSpecRef::Call {
                                target,
                                link,
                                timing: timing.node,
                            },
                            (Some(target), None) => EffectSpecRef::CallNextInstruction {
                                target,
                                timing: timing.node,
                            },
                            _ => return,
                        }
                    }
                    ControlEffect::Return { target, mode } => {
                        let target = match target {
                            Some(value) => Some(match self.slot_of(value) {
                                Some(v) => v,
                                None => return,
                            }),
                            None => None,
                        };
                        match (target, mode) {
                            (Some(slot), Some(mode)) => EffectSpecRef::RetMode(slot, mode.node),
                            (target, _) => EffectSpecRef::Ret(target),
                        }
                    }
                    ControlEffect::Trap {
                        fault,
                        payload,
                        condition,
                    } => {
                        let Some(kind) = self.fault_kind(fault) else {
                            return;
                        };
                        let payload = payload
                            .as_ref()
                            .map(|payload| payload.node)
                            .unwrap_or(TrapPayloadSpec::None);
                        match condition {
                            Some(condition) => {
                                let Some(cond) = self.slot_of(condition) else {
                                    return;
                                };
                                EffectSpecRef::ConditionalTrap {
                                    cond,
                                    kind,
                                    payload,
                                }
                            }
                            None => EffectSpecRef::Trap { kind, payload },
                        }
                    }
                    ControlEffect::Stop { reason } => EffectSpecRef::Stop(reason.node),
                };
                sink.push(MicroOpRef::Return(effect));
            }
            Stmt::ClearReservation(reservation) => {
                if self.reject_under_guard(
                    reservation.span,
                    "`clear_reservation`",
                    "a local monitor clear cannot be conditionally committed",
                ) {
                    return;
                }
                sink.push(MicroOpRef::ClearReservation {
                    reservation: reservation.node,
                });
            }
            Stmt::Fence(fence) => {
                if self.reject_under_guard(
                    fence.span,
                    "`fence`",
                    "a fence cannot be conditionally committed",
                ) {
                    return;
                }
                let request = match &fence.request {
                    crate::ast::FenceRequestKind::Explicit {
                        kind,
                        ordering,
                        access,
                        completion,
                    } => FenceSpec::Explicit(FenceRequest::new(
                        kind.node,
                        ordering.node,
                        FenceScope::System,
                        FenceDomain::FullSystem,
                        access.node,
                        completion.node,
                    )),
                    crate::ast::FenceRequestKind::Instruction => FenceSpec::Instruction {
                        fallback: FenceRequest::unknown(),
                    },
                };
                sink.push(MicroOpRef::Fence { request });
            }
            Stmt::Write(write) => {
                if self.reject_under_guard(
                    write.span,
                    "`write operand`",
                    "operand writes carry no declared width to select against",
                ) {
                    return;
                }
                let (Some(op), Some(src)) = (
                    self.operand_meta(&write.operand),
                    self.slot_of(&write.value),
                ) else {
                    return;
                };
                if let Some(bits) = write.expected_width
                    && !self.check_slot_width(
                        src,
                        ImmExpr::Lit(i64::from(bits)),
                        write.value.span,
                        format_args!("stack output `{}`", write.value.node),
                    )
                {
                    return;
                }
                sink.push(MicroOpRef::WriteOp { op, src });
            }
            Stmt::Writeback(writeback) => {
                let Some(op) = self.operand(&writeback.operand) else {
                    return;
                };
                if let Some(cond) = self.active_guard {
                    sink.push(MicroOpRef::ApplyWritebackCond { op, cond });
                } else {
                    sink.push(MicroOpRef::ApplyWriteback { op });
                }
            }
            Stmt::VectorTableLookup(lookup) => {
                if self.reject_under_guard(
                    lookup.span,
                    "`table_lookup`",
                    "the runtime index/table registers are the operation's only predicate",
                ) {
                    return;
                }
                let (Some(dst), Some(table), Some(indices)) = (
                    self.operand(&lookup.dst),
                    self.operand(&lookup.table),
                    self.operand(&lookup.indices),
                ) else {
                    return;
                };
                sink.push(MicroOpRef::VectorTableLookup {
                    dst,
                    table,
                    indices,
                    preserve_out_of_range: lookup.preserve_out_of_range,
                });
            }
            Stmt::Require(require) => {
                if self.reject_under_guard(
                    require.span,
                    "`require`",
                    "the requirement is its own condition",
                ) {
                    return;
                }
                let Some(cond) = self.slot_of(&require.condition) else {
                    return;
                };
                let reason: &'static str = Box::leak(require.reason.node.clone().into_boxed_str());
                sink.push(MicroOpRef::Require { cond, reason });
            }
            Stmt::StoreLinear(store) => {
                if self.reject_under_guard(
                    store.span,
                    "`store linear`",
                    "use `store_cond linear(addr, value, cond)`",
                ) {
                    return;
                }
                let (Some(addr), Some(src)) =
                    (self.slot_of(&store.address), self.slot_of(&store.value))
                else {
                    return;
                };
                let cond = match &store.condition {
                    Some(condition) => {
                        let Some(cond) = self.slot_of(condition) else {
                            return;
                        };
                        Some(cond)
                    }
                    None => None,
                };
                sink.push(MicroOpRef::StoreLinear { addr, src, cond });
            }
            Stmt::Structured(access) => {
                let what = if access.store {
                    "`structured_store`"
                } else {
                    "`structured_load`"
                };
                if self.reject_under_guard(
                    access.span,
                    what,
                    "a structured access transfers every listed register unconditionally",
                ) {
                    return;
                }
                let (Some(list), Some(mem)) = (
                    self.operand_meta(&access.list),
                    self.operand_meta(&access.mem),
                ) else {
                    return;
                };
                sink.push(if access.store {
                    MicroOpRef::StructuredStore {
                        list,
                        mem,
                        interleave: access.interleave,
                    }
                } else {
                    MicroOpRef::StructuredLoad {
                        list,
                        mem,
                        interleave: access.interleave,
                        replicate: access.replicate,
                    }
                });
            }
            Stmt::WriteMasked(write) => {
                if self.reject_under_guard(
                    write.span,
                    "`write masked operand`",
                    "the architectural write mask is the operation's only predicate",
                ) {
                    return;
                }
                let (Some(op), Some(src), Some(elem_bits), Some(lanes)) = (
                    self.operand(&write.operand),
                    self.slot_of(&write.value),
                    self.meta(&write.elem_bits),
                    self.meta(&write.lanes),
                ) else {
                    return;
                };
                sink.push(MicroOpRef::WriteMasked {
                    op,
                    src,
                    elem_bits,
                    lanes,
                });
            }
            Stmt::WriteWriteMask(write) => {
                if self.reject_under_guard(
                    write.span,
                    "`write write_mask`",
                    "write-mask writeback cannot be conditionally committed",
                ) {
                    return;
                }
                let (Some(src), Some(w)) = (self.slot_of(&write.value), self.meta(&write.width))
                else {
                    return;
                };
                sink.push(MicroOpRef::WriteWriteMask { src, w });
            }
            Stmt::WriteReg(write) => {
                let (Some(access), Some(src), Some(w)) = (
                    self.register_ref(&write.register, write.index.as_ref()),
                    self.slot_of(&write.value),
                    self.meta(&write.width),
                ) else {
                    return;
                };
                let reg = match (write.raw, access) {
                    (false, RegAccess::Reg(reg)) => reg,
                    (true, RegAccess::Reg(RegRef::Named(id))) => RegRef::Raw(id),
                    (
                        false,
                        RegAccess::Computed {
                            base,
                            offset,
                            count,
                        },
                    ) => {
                        sink.push(match self.active_guard {
                            Some(cond) => MicroOpRef::WriteRegCondComputed {
                                base,
                                offset,
                                count,
                                src,
                                cond,
                                w,
                            },
                            None => MicroOpRef::WriteRegComputed {
                                base,
                                offset,
                                count,
                                src,
                                w,
                            },
                        });
                        return;
                    }
                    (true, _) => {
                        self.diagnostics.push(Diagnostic::error(
                            write.span,
                            "`raw` applies only to a directly named register",
                        ));
                        return;
                    }
                };
                if let Some(cond) = self.active_guard {
                    sink.push(MicroOpRef::WriteRegCond { reg, src, cond, w });
                } else {
                    sink.push(MicroOpRef::WriteReg { reg, src, w });
                }
            }
            Stmt::WriteField(write) => {
                let Some((reg_bits, hi, lo)) =
                    self.resolve_reg_field(&write.register, &write.field)
                else {
                    return;
                };
                let (Some(access), Some(val_slot), Some(cur_slot), Some(merged_slot)) = (
                    self.register_ref(&write.register, write.index.as_ref()),
                    self.slot_of(&write.value),
                    self.reserve(write.span),
                    self.reserve(write.span),
                ) else {
                    return;
                };
                let w = ImmExpr::Lit(i64::from(reg_bits));
                match &access {
                    RegAccess::Reg(reg) => sink.push(MicroOpRef::ReadReg {
                        dst: cur_slot,
                        reg: *reg,
                        w,
                    }),
                    RegAccess::Computed {
                        base,
                        offset,
                        count,
                    } => sink.push(MicroOpRef::ReadRegComputed {
                        dst: cur_slot,
                        base: *base,
                        offset: *offset,
                        count: *count,
                        w,
                    }),
                }
                self.slot_widths.insert(cur_slot, w);
                if self
                    .emit_bit_insert_into(
                        sink,
                        merged_slot,
                        cur_slot,
                        val_slot,
                        i64::from(reg_bits),
                        i64::from(hi),
                        i64::from(lo),
                        write.span,
                    )
                    .is_none()
                {
                    return;
                }
                let reg = match (write.raw, access) {
                    (false, RegAccess::Reg(reg)) => reg,
                    (true, RegAccess::Reg(RegRef::Named(id))) => RegRef::Raw(id),
                    (
                        false,
                        RegAccess::Computed {
                            base,
                            offset,
                            count,
                        },
                    ) => {
                        sink.push(match self.active_guard {
                            Some(cond) => MicroOpRef::WriteRegCondComputed {
                                base,
                                offset,
                                count,
                                src: merged_slot,
                                cond,
                                w,
                            },
                            None => MicroOpRef::WriteRegComputed {
                                base,
                                offset,
                                count,
                                src: merged_slot,
                                w,
                            },
                        });
                        return;
                    }
                    (true, _) => {
                        self.diagnostics.push(Diagnostic::error(
                            write.span,
                            "`raw` applies only to a directly named register",
                        ));
                        return;
                    }
                };
                if let Some(cond) = self.active_guard {
                    sink.push(MicroOpRef::WriteRegCond {
                        reg,
                        src: merged_slot,
                        cond,
                        w,
                    });
                } else {
                    sink.push(MicroOpRef::WriteReg {
                        reg,
                        src: merged_slot,
                        w,
                    });
                }
            }
            Stmt::WriteDecodedReg(write) => {
                let Some(operand) = self.decoded_operand(&write.operand) else {
                    return;
                };
                let Some(src) = self.slot_of(&write.value) else {
                    return;
                };
                let Some(w) = self.meta(&write.width) else {
                    return;
                };
                let parent_bits =
                    match form_u16(&write.parent_bits, "decoded-register parent width") {
                        Ok(bits) => bits,
                        Err(diagnostic) => {
                            self.diagnostics.push(diagnostic);
                            return;
                        }
                    };
                if parent_bits == 0 {
                    self.diagnostics.push(Diagnostic::error(
                        write.parent_bits.span,
                        "decoded-register parent width must be nonzero",
                    ));
                    return;
                }
                let reg = RegRef::DecodedOperand {
                    operand,
                    parent_bits,
                    extension: write.extension.node,
                };
                if let Some(cond) = self.active_guard {
                    sink.push(MicroOpRef::WriteRegCond { reg, src, cond, w });
                } else {
                    sink.push(MicroOpRef::WriteReg { reg, src, w });
                }
            }
            Stmt::WriteFlag(write) => {
                let (Some(flag), Some(src)) = (self.flag(&write.flag), self.slot_of(&write.value))
                else {
                    return;
                };
                // Flags are one bit wide, so a guarded write selects the new bit
                // against the flag's prior bit.
                let src = if let Some(cond) = self.active_guard {
                    let (Some(old), Some(merged)) =
                        (self.reserve(write.span), self.reserve(write.span))
                    else {
                        return;
                    };
                    sink.push(MicroOpRef::ReadFlag { dst: old, flag });
                    sink.push(MicroOpRef::Select {
                        dst: merged,
                        cond,
                        a: src,
                        b: old,
                    });
                    merged
                } else {
                    src
                };
                sink.push(MicroOpRef::WriteFlag { flag, src });
            }
            Stmt::Store(store) => {
                if self.reject_under_guard(
                    store.span,
                    "`store`",
                    "a guarded store would need a load of matching width",
                ) {
                    return;
                }
                let (Some(addr), Some(src)) =
                    (self.slot_of(&store.address), self.slot_of(&store.value))
                else {
                    return;
                };
                match &store.contract {
                    Some(contract) => {
                        let Some(contract) = self.memory_contract(contract) else {
                            return;
                        };
                        sink.push(MicroOpRef::StoreContract {
                            addr,
                            src,
                            contract,
                        });
                    }
                    None => sink.push(MicroOpRef::Store { addr, src }),
                }
            }
            Stmt::StoreCond(store) => {
                if self.reject_under_guard(
                    store.span,
                    "`store_cond`",
                    "the conditional store already has an explicit predicate",
                ) {
                    return;
                }
                let (Some(addr), Some(src), Some(cond)) = (
                    self.slot_of(&store.address),
                    self.slot_of(&store.value),
                    self.slot_of(&store.condition),
                ) else {
                    return;
                };
                match &store.contract {
                    Some(contract) => {
                        let Some(contract) = self.memory_contract(contract) else {
                            return;
                        };
                        sink.push(MicroOpRef::StoreContractCond {
                            addr,
                            src,
                            cond,
                            contract,
                        });
                    }
                    None => sink.push(MicroOpRef::StoreCond { addr, src, cond }),
                }
            }
            Stmt::ProbeWrite(probe) => {
                if self.reject_under_guard(
                    probe.span,
                    "`probe_write`",
                    "pass the predicate as `probe_write(address, condition)`",
                ) {
                    return;
                }
                let Some(addr) = self.slot_of(&probe.address) else {
                    return;
                };
                let cond = match &probe.condition {
                    Some(condition) => match self.slot_of(condition) {
                        Some(cond) => Some(cond),
                        None => return,
                    },
                    None => None,
                };
                let Some(w) = self.meta(&probe.width) else {
                    return;
                };
                sink.push(MicroOpRef::ProbeWrite { addr, cond, w });
            }
            Stmt::EmitFlags(emit) => {
                if self.reject_under_guard(
                    emit.span,
                    "`emit_flags`",
                    "predicate the individual `write flag` effects instead",
                ) {
                    return;
                }
                let (Some(result), Some(a), Some(b), Some(w)) = (
                    self.slot_of(&emit.result),
                    self.slot_of(&emit.a),
                    self.slot_of(&emit.b),
                    self.meta(&emit.width),
                ) else {
                    return;
                };
                let op = match emit.rule.node.as_str() {
                    "entry" => MicroOpRef::EmitFlagsEntry { result, a, b, w },
                    other => match concrete_arith_kind(other) {
                        Some(kind) => MicroOpRef::EmitFlags {
                            kind,
                            result,
                            a,
                            b,
                            w,
                        },
                        None => {
                            self.diagnostics.push(Diagnostic::error(
                                emit.rule.span,
                                format!("unknown flag rule `{other}`; expected `entry`, `logic`, `add`, `sub`, `adc`, or `sbb`"),
                            ));
                            return;
                        }
                    },
                };
                sink.push(op);
            }
            Stmt::Flags(block) => {
                self.lower_flags(sink, block);
            }
            Stmt::StaticIf(static_if) => {
                // A `pred` fragment parameter: its constant picks an arm here;
                // its static predicate becomes this `StaticIf`'s predicate.
                let frame_pred = match &static_if.predicate {
                    PredExpr::Flag(name) => self
                        .frames
                        .last()
                        .and_then(|frame| frame.preds.get(name.node.as_str()))
                        .copied(),
                    _ => None,
                };
                if let Some(PredArg::Const(value)) = frame_pred {
                    let taken = if value {
                        &static_if.then_body
                    } else {
                        &static_if.else_body
                    };
                    self.lower_stmts(sink, taken);
                    return;
                }
                // A bare identifier naming a *template width parameter* is
                // known at instantiation, so pick the arm here rather than
                // emitting a `StaticIf` the consumer has to resolve. Without
                // this, `template t(is_left: width)` had to spell the choice
                // as `const is_left : bits<1>` fed to a `select`, leaving a
                // runtime select on a compile-time constant in the table --
                // exactly the residue the ROL/ROR rewrite removed by hand.
                if let (PredExpr::Flag(name), None) = (&static_if.predicate, frame_pred) {
                    let frame_meta = self
                        .frames
                        .last()
                        .and_then(|frame| frame.metas.get(name.node.as_str()))
                        .cloned();
                    let known = match frame_meta {
                        Some(ImmExpr::Lit(value)) => Some(value),
                        Some(_) => {
                            self.diagnostics.push(Diagnostic::error(
                                name.span,
                                format!(
                                    "`static if {}` needs a compile-time constant, but this fragment argument is decoder-dependent",
                                    name.node
                                ),
                            ));
                            return;
                        }
                        None => self
                            .bindings
                            .widths
                            .get(name.node.as_str())
                            .or_else(|| self.meta_consts.get(name.node.as_str()))
                            .copied(),
                    };
                    if let Some(value) = known {
                        let taken = if value != 0 {
                            &static_if.then_body
                        } else {
                            &static_if.else_body
                        };
                        self.lower_stmts(sink, taken);
                        return;
                    }
                }
                let mut negate = false;
                let pred = if let Some(PredArg::Pred(pred)) = frame_pred {
                    pred
                } else if let PredExpr::Meta(expr) = &static_if.predicate {
                    if let Some((pred, negated)) = self.symbolic_width_pred(expr) {
                        negate = negated;
                        pred
                    } else {
                        let Some(value) = self.const_meta(expr, "a `static if` meta-expression")
                        else {
                            return;
                        };
                        let taken = if value != 0 {
                            &static_if.then_body
                        } else {
                            &static_if.else_body
                        };
                        self.lower_stmts(sink, taken);
                        return;
                    }
                } else {
                    let Some(pred) = self.resolve_pred(&static_if.predicate) else {
                        return;
                    };
                    pred
                };
                let (then_body, else_body) = if negate {
                    (&static_if.else_body, &static_if.then_body)
                } else {
                    (&static_if.then_body, &static_if.else_body)
                };

                // Static branches are mutually exclusive at specialization time. Lower each
                // arm from the same lexical/slot-allocation entry state so branch-local
                // bindings may use the same explicit destination slots (including with
                // different widths) without appearing to collide. The builder's physical
                // capacity remains global and only grows, while each arm gets its own logical
                // occupancy map padded to that capacity.
                let entry_env = self.env.clone();
                let entry_occupied = self.occupied_slots.clone();
                let entry_slot_hints = self.slot_hints.clone();
                let entry_widths = self.slot_widths.clone();
                let entry_opaque = self.opaque_results.clone();

                let mut then_ops = Vec::new();
                let equality = match pred {
                    BuildPred::DstWidthEq(w) => Some((ImmExpr::DstWidth, i64::from(w))),
                    BuildPred::ElemBitsEq(w) => Some((ImmExpr::ElemBits, i64::from(w))),
                    _ => None,
                };
                self.width_equalities.extend(equality);
                self.lower_stmts(&mut then_ops, then_body);
                if equality.is_some() {
                    self.width_equalities.pop();
                }
                let then_widths = std::mem::replace(&mut self.slot_widths, entry_widths);
                let then_opaque = std::mem::replace(&mut self.opaque_results, entry_opaque);
                let then_env = self.env.clone();
                let mut then_occupied = self.occupied_slots.clone();

                self.env = entry_env.clone();
                self.occupied_slots = entry_occupied;
                self.occupied_slots
                    .resize(usize::from(self.allocated_slots), false);
                self.slot_hints = entry_slot_hints.clone();
                self.slot_hints
                    .extend(then_env.iter().map(|(name, slot)| (name.clone(), *slot)));

                let mut else_ops = Vec::new();
                self.lower_stmts(&mut else_ops, else_body);
                let else_env = self.env.clone();
                let mut else_occupied = self.occupied_slots.clone();

                // A value introduced inside the conditional is visible afterwards only when
                // both arms bind that name to the same slot. Slot claims themselves are
                // conservatively joined so later statements cannot overwrite a destination
                // produced by either arm.
                let mut continuation_hints = entry_slot_hints;
                for name in then_env.keys().chain(else_env.keys()) {
                    if entry_env.contains_key(name) || continuation_hints.contains_key(name) {
                        continue;
                    }
                    match (then_env.get(name), else_env.get(name)) {
                        (Some(then_slot), Some(else_slot)) if then_slot != else_slot => {}
                        (Some(slot), _) | (_, Some(slot)) => {
                            continuation_hints.insert(name.clone(), *slot);
                        }
                        (None, None) => unreachable!(),
                    }
                }

                self.env = entry_env;
                self.slot_hints = continuation_hints;
                for (name, then_slot) in then_env {
                    if else_env.get(&name) == Some(&then_slot) {
                        self.env.insert(name, then_slot);
                    }
                }
                self.slot_widths.retain(|slot, width| {
                    then_widths
                        .get(slot)
                        .is_some_and(|other| widths_match(*width, *other))
                });
                self.opaque_results.extend(then_opaque);
                let capacity = usize::from(self.allocated_slots);
                then_occupied.resize(capacity, false);
                else_occupied.resize(capacity, false);
                self.occupied_slots = then_occupied
                    .into_iter()
                    .zip(else_occupied)
                    .map(|(then_claimed, else_claimed)| then_claimed || else_claimed)
                    .collect();

                sink.push(MicroOpRef::StaticIf {
                    pred,
                    then: leak_ops(then_ops),
                    els: leak_ops(else_ops),
                });
            }
            // A fragment is spliced verbatim into the caller's scope, which is
            // what lets a statement sequence be written once. Its free names
            // resolve here, so ordinary name resolution enforces the interface:
            // expanding where a name it reads is unbound is the same error as
            // any other unbound name.
            //
            // Names the fragment *binds* must be new. Re-binding an existing
            // name is a deliberate Asem feature — it reuses the slot in place —
            // but a fragment cannot know what its caller has bound, so silently
            // overwriting a caller's value is exactly the bug splicing would
            // otherwise introduce.
            Stmt::Expand(expand) => {
                let Some(fragment) = self.ctx.fragments.get(expand.name.node.as_str()) else {
                    self.diagnostics.push(Diagnostic::error(
                        expand.name.span,
                        format!("unknown fragment `{}`", expand.name.node),
                    ));
                    return;
                };
                match (&fragment.params, &expand.args) {
                    (Some(params), Some(args)) => {
                        self.expand_hygienic(sink, expand, fragment, params, args);
                        return;
                    }
                    (Some(_), None) => {
                        self.diagnostics.push(Diagnostic::error(
                            expand.span,
                            format!(
                                "fragment `{}` declares a parameter list; expand it with arguments: `expand {}(..);`",
                                expand.name.node, expand.name.node
                            ),
                        ));
                        return;
                    }
                    (None, Some(_)) => {
                        self.diagnostics.push(Diagnostic::error(
                            expand.span,
                            format!(
                                "fragment `{}` takes no arguments; expand it as `expand {};`",
                                expand.name.node, expand.name.node
                            ),
                        ));
                        return;
                    }
                    (None, None) => {}
                }
                if !expand.outputs.is_empty() {
                    self.diagnostics.push(Diagnostic::error(
                        expand.span,
                        format!("fragment `{}` declares no outputs", expand.name.node),
                    ));
                    return;
                }
                for bound in fragment_bindings(&fragment.body) {
                    // An array element whose index is bound only inside the
                    // fragment (its own `static for`) cannot be resolved yet;
                    // it is checked when lowered.
                    let Some(key) = self.try_value_key(bound) else {
                        continue;
                    };
                    if self.env.contains_key(&key) {
                        self.diagnostics.push(Diagnostic::error(
                            expand.span,
                            format!(
                                "fragment `{}` binds `{}`, which is already bound here; \
                                 rename one of them — splicing would silently reuse the slot",
                                expand.name.node, bound.node
                            ),
                        ));
                        return;
                    }
                }
                self.lower_stmts(sink, &fragment.body);
            }
            Stmt::StaticFor(static_for) => match &static_for.source {
                ForSource::Range { start, count } => {
                    let (Some(start_imm), Some(end_imm)) = (self.meta(start), self.meta(count))
                    else {
                        return;
                    };
                    let (offset, trip_count) = if fold_const_imm(&start_imm) == Some(0) {
                        (None, end_imm)
                    } else {
                        let trip = fold_literal_subtrees(ImmExpr::Sub(
                            leak_imm(end_imm),
                            leak_imm(start_imm),
                        ));
                        (Some(start_imm), trip)
                    };
                    self.loop_vars.push((static_for.var.node.clone(), offset));
                    let iterations = fold_const_imm(&trip_count);
                    let entry_widths = iterations
                        .is_none_or(|n| n <= 0)
                        .then(|| self.slot_widths.clone());
                    let mut body = Vec::new();
                    self.lower_stmts(&mut body, &static_for.body);
                    self.loop_vars.pop();
                    if let Some(entry) = entry_widths {
                        if iterations == Some(0) {
                            self.slot_widths = entry;
                        } else {
                            self.slot_widths.retain(|slot, width| {
                                entry
                                    .get(slot)
                                    .is_some_and(|other| widths_match(*width, *other))
                            });
                        }
                    }
                    sink.push(MicroOpRef::Unroll {
                        count: trip_count,
                        body: leak_ops(body),
                    });
                }
                ForSource::Set(members) => {
                    // A set is expanded at compile time: emit the body once per
                    // member with the loop variable bound to that member's value.
                    // Members must reduce to a constant so the binding is a `Lit`.
                    let name = static_for.var.node.clone();
                    let mut values = Vec::with_capacity(members.len());
                    for member in members {
                        if let MetaExpr::Call(head, bounds, _) = member
                            && head.node == "range"
                        {
                            // `A .. B` inside a set: every constant in `A..B`.
                            let [first, end] = bounds.as_slice() else {
                                unreachable!("the parser builds `range` with two bounds")
                            };
                            let (Some(first), Some(end)) = (
                                self.const_meta(first, "a `static for` set range bound"),
                                self.const_meta(end, "a `static for` set range bound"),
                            ) else {
                                return;
                            };
                            values.extend(first..end);
                            continue;
                        }
                        let Some(value) = self.meta(member) else {
                            return;
                        };
                        let Some(literal) = fold_const_imm(&value) else {
                            self.diagnostics.push(Diagnostic::error(
                                member.span(),
                                "`static for` set members must be constant values",
                            ));
                            return;
                        };
                        values.push(literal);
                    }
                    for literal in values {
                        let previous = self.meta_consts.insert(name.clone(), literal);
                        self.lower_stmts(sink, &static_for.body);
                        match previous {
                            Some(prior) => {
                                self.meta_consts.insert(name.clone(), prior);
                            }
                            None => {
                                self.meta_consts.remove(&name);
                            }
                        }
                    }
                }
            },
            Stmt::When(when) => {
                if self.active_guard.is_some() {
                    self.diagnostics.push(Diagnostic::error(
                        when.span,
                        "nested `when` is not supported (guard a single block at a time)",
                    ));
                    return;
                }
                let Some(cond) = self.slot_of(&when.condition) else {
                    return;
                };
                self.active_guard = Some(cond);
                self.lower_stmts(sink, &when.body);
                self.active_guard = None;
            }
            Stmt::Fault(fault) => {
                if self.reject_under_guard(
                    fault.span,
                    "`fault`",
                    "use `fault <name> when <cond>` for a guarded trap",
                ) {
                    return;
                }
                let Some(kind) = self.fault_kind(&fault.name) else {
                    return;
                };
                match &fault.condition {
                    Some(condition) => {
                        let Some(cond) = self.slot_of(condition) else {
                            return;
                        };
                        match &fault.code {
                            Some(code) => {
                                let Some(code) = self.slot_of(code) else {
                                    return;
                                };
                                sink.push(MicroOpRef::TrapIfCode { cond, kind, code });
                            }
                            None => sink.push(MicroOpRef::TrapIf { cond, kind }),
                        }
                    }
                    None => sink.push(MicroOpRef::Fault { kind }),
                }
            }
            Stmt::Finish(finish) => {
                if self.reject_under_guard(
                    finish.span,
                    "`finish`",
                    "a terminal cannot be predicated",
                ) {
                    return;
                }
                let effect = match &finish.effect.node {
                    FinishEffect::FallThrough => EffectSpecRef::FallThrough,
                    FinishEffect::Rep { cond, body, latch } => {
                        let Some(cond) = self.slot_of(cond) else {
                            return;
                        };
                        let Some(body_program) = self.references.get(body.node.as_str()).copied()
                        else {
                            self.diagnostics.push(Diagnostic::error(
                                body.span,
                                format!(
                                    "unknown REP body subprogram `{}` (subprograms may reference only earlier subprogram declarations)",
                                    body.node
                                ),
                            ));
                            return;
                        };
                        let Some(latch_program) = self.references.get(latch.node.as_str()).copied()
                        else {
                            self.diagnostics.push(Diagnostic::error(
                                latch.span,
                                format!(
                                    "unknown REP latch subprogram `{}` (subprograms may reference only earlier subprogram declarations)",
                                    latch.node
                                ),
                            ));
                            return;
                        };
                        EffectSpecRef::Rep {
                            cond,
                            body: body_program,
                            latch: latch_program,
                        }
                    }
                    FinishEffect::LoopLatch { cond } => {
                        let Some(cond) = self.slot_of(cond) else {
                            return;
                        };
                        EffectSpecRef::LoopLatch { cond }
                    }
                };
                sink.push(MicroOpRef::Return(effect));
            }
        }
    }

    // ───────────────────────── `flags` blocks ─────────────────────────

    /// Lower a `flags` block.
    ///
    /// Two paths. A block whose arms exactly reproduce a canonical
    /// [`ArithKind`] recipe becomes the single shared flag-engine micro-op —
    /// byte-identical to `emit_flags`, which keeps the shape
    /// [`architectura_core::Ctx::emit_flags`] builds available to the simplifier and
    /// to equivalence checking. Anything else expands to the derived-bit
    /// sequence, using the same expression shapes so the two agree.
    fn lower_flags(&mut self, sink: &mut Vec<MicroOpRef<'static>>, block: &FlagsStmt) {
        if self.reject_under_guard(
            block.span,
            "a `flags` block",
            "use the block's own `when` clause instead of nesting it in a guard",
        ) {
            return;
        }

        // A binding whose name collides with a derived primitive would otherwise
        // be silently ignored in favour of the primitive, and the arm would
        // compile meaning something the author did not write. Checked before
        // recognition, since the canonical path never evaluates the arms at all.
        let mut shadowed: Vec<&Spanned<String>> = Vec::new();
        let mut dispositions: Vec<(&'static str, Span)> = Vec::new();
        for arm in &block.arms {
            collect_derived_names(&arm.value, &mut shadowed);
            collect_disposition_keywords(&arm.value, &mut dispositions);
        }
        let mut rejected = false;
        for name in shadowed {
            if self.env.contains_key(&self.resolve_value_name(&name.node)) {
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!(
                        "`{}` is both a bound value here and a derived flag primitive; rename the binding (for example `{}_bit`) so the arm is unambiguous",
                        name.node, name.node
                    ),
                ));
                rejected = true;
            }
        }
        for (keyword, span) in dispositions {
            if self.env.contains_key(&self.resolve_value_name(keyword)) {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!(
                        "`{keyword}` is both a bound value here and a reserved flag disposition; rename the binding (for example `{keyword}_bit`) so the arm is unambiguous"
                    ),
                ));
                rejected = true;
            }
        }
        if rejected {
            return;
        }

        let Some(covered) = self.flag_group(block.covers.as_ref(), block.span) else {
            return;
        };

        // An explicit recipe arm (`status <- logic;`) drives the shared engine for
        // the flags it covers; later per-flag arms override it by writing after
        // it. This is the shape a hand-written `emit_flags logic` + one deviating
        // `write flag` had, and it keeps that single canonical micro-op instead of
        // falling back to a full derived-bit expansion for the whole block.
        let recipe = recipe_arm(block).map(|(kind, arm)| (carry_preserving(kind, block), arm));
        if let Some((kind, arm)) = recipe {
            if arm.guard.is_some() || block.guard.is_some() {
                self.diagnostics.push(Diagnostic::error(
                    arm.span,
                    format!(
                        "a `{}` recipe arm cannot be guarded; the shared flag engine writes unconditionally (guard the individual overriding arms instead)",
                        arith_kind_name(kind)
                    ),
                ));
                return;
            }
            if block.roles.is_none() {
                self.diagnostics.push(Diagnostic::error(
                    arm.span,
                    format!(
                        "a `{}` recipe arm needs an `over(result: .., a: .., b: ..) : bits<W>` header",
                        arith_kind_name(kind)
                    ),
                ));
                return;
            }
        }

        let Some(assigned) = self.flag_arms(block, &covered, recipe.map(|(kind, _)| kind)) else {
            return;
        };

        if recipe.is_none()
            && let Some(kind) = canonical_arith_kind(block, &assigned)
        {
            let Some(roles) = block.roles.as_ref() else {
                return;
            };
            let (Some(result), Some(a), Some(b), Some(w)) = (
                self.slot_of(&roles.result),
                self.slot_of(&roles.a),
                self.slot_of(&roles.b),
                self.meta(&roles.width),
            ) else {
                return;
            };
            sink.push(MicroOpRef::EmitFlags {
                kind,
                result,
                a,
                b,
                w,
            });
            return;
        }

        let block_guard = match block.guard.as_ref() {
            Some(guard) => match self.slot_of(guard) {
                Some(slot) => Some(slot),
                None => return,
            },
            None => None,
        };

        // Roles and prior-value reads are scoped to this block.
        self.flag_roles = block.roles.clone();
        self.flag_priors.clear();
        self.flag_consts.clear();
        self.flag_derived_cache.clear();

        if let Some((kind, _)) = recipe {
            // An overriding arm that needs the flag's *architectural* prior value
            // must read it before the engine overwrites that flag, or the select
            // would merge against the recipe's value instead.
            let written = arith_kind_flags(kind);
            for arm in &assigned {
                // A flag the recipe does not write needs no prior value: there
                // is nothing to restore it over, and hoisting it would publish
                // a read the instruction does not perform.
                if !written.contains(&arm.flag) && arm.guard.is_none() {
                    continue;
                }
                if (arm.guard.is_some() || mentions_preserve(arm.value))
                    && self.flag_prior(sink, arm.flag, arm.span).is_none()
                {
                    return;
                }
            }

            let roles = block.roles.as_ref().expect("checked above");
            let (Some(result), Some(a), Some(b), Some(w)) = (
                self.slot_of(&roles.result),
                self.slot_of(&roles.a),
                self.slot_of(&roles.b),
                self.meta(&roles.width),
            ) else {
                return;
            };
            sink.push(MicroOpRef::EmitFlags {
                kind,
                result,
                a,
                b,
                w,
            });
        }

        // Commit in the shared engine's order — result-derived flags first, then
        // the operand-family flags — so a general expansion and a recognized
        // block produce the same op sequence for the same recipe.
        for flag in FLAG_COMMIT_ORDER {
            let Some(arm) = assigned.iter().find(|arm| arm.flag == flag) else {
                continue;
            };

            let guard = match self.flag_arm_guard(sink, block_guard, arm) {
                Ok(guard) => guard,
                Err(()) => return,
            };

            let bit = match self.flag_expr(sink, flag, arm.value, arm.span) {
                Some(bit) => bit,
                None => return,
            };
            let src = match (bit, guard) {
                // Without a recipe arm nothing has written this flag, so an
                // unguarded bare `preserve` is the absence of an effect. After a
                // recipe arm it is not: the shared engine has already overwritten
                // the flag, so the architectural prior value hoisted above it has
                // to be written back. `INC`/`DEC` are exactly this shape —
                // `status <- add; carry <- preserve;` — and skipping the
                // write-back silently gave them `ADD`'s carry-out.
                (FlagBit::Preserve, None)
                    if recipe.is_none_or(|(kind, _)| !arith_kind_flags(kind).contains(&flag)) =>
                {
                    continue;
                }
                (FlagBit::Preserve, None) => match self.flag_prior(sink, flag, arm.span) {
                    Some(slot) => slot,
                    None => return,
                },
                (bit, None) => match self.flag_bit_slot(sink, flag, bit, arm.span) {
                    Some(slot) => slot,
                    None => return,
                },
                (bit, Some(cond)) => {
                    let (Some(new), Some(old), Some(merged)) = (
                        self.flag_bit_slot(sink, flag, bit, arm.span),
                        self.flag_prior(sink, flag, arm.span),
                        self.reserve(arm.span),
                    ) else {
                        return;
                    };
                    sink.push(MicroOpRef::Select {
                        dst: merged,
                        cond,
                        a: new,
                        b: old,
                    });
                    merged
                }
            };
            sink.push(MicroOpRef::WriteFlag { flag, src });
        }

        self.flag_roles = None;
        self.flag_priors.clear();
        self.flag_consts.clear();
        self.flag_derived_cache.clear();
    }

    /// Resolve the built-in flag group a block covers (default `status`).
    fn flag_group(&mut self, name: Option<&Spanned<String>>, span: Span) -> Option<Vec<Flag>> {
        let Some(name) = name else {
            return Some(FLAG_COMMIT_ORDER.to_vec());
        };
        match name.node.as_str() {
            "status" => Some(FLAG_COMMIT_ORDER.to_vec()),
            "nzcv" => Some(vec![Flag::Zero, Flag::Sign, Flag::Carry, Flag::Overflow]),
            other => {
                let _ = span;
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!("unknown flag group `{other}`; expected `status` or `nzcv`"),
                ));
                None
            }
        }
    }

    /// Flatten a block's arms to one entry per flag, then check that every flag
    /// in the covered group is accounted for. A flag that is never mentioned
    /// would silently keep its prior value, which is indistinguishable from an
    /// intended `preserve`; requiring it to be stated is the point of the block.
    fn flag_arms<'stmt>(
        &mut self,
        block: &'stmt FlagsStmt,
        covered: &[Flag],
        recipe: Option<ArithKind>,
    ) -> Option<Vec<ResolvedFlagArm<'stmt>>> {
        let mut resolved: Vec<ResolvedFlagArm<'stmt>> = Vec::new();
        let mut failed = false;

        let push = |diagnostics: &mut Vec<Diagnostic>,
                    resolved: &mut Vec<ResolvedFlagArm<'stmt>>,
                    flag: Flag,
                    arm: &'stmt FlagArm| {
            if resolved.iter().any(|existing| existing.flag == flag) {
                diagnostics.push(Diagnostic::error(
                    arm.span,
                    format!("flag `{}` is assigned more than once", flag_name(flag)),
                ));
                return false;
            }
            resolved.push(ResolvedFlagArm {
                flag,
                value: &arm.value,
                guard: arm.guard.as_ref(),
                span: arm.span,
            });
            true
        };

        // `rest` arms are applied last, so they can only pick up what no explicit
        // arm claimed regardless of source order.
        let mut rest: Option<&'stmt FlagArm> = None;
        for arm in &block.arms {
            // The recipe arm itself produces no per-flag arm: the shared engine
            // writes its flags, and the remaining arms override on top.
            if recipe.is_some() && recipe_of(arm).is_some() {
                continue;
            }
            match &arm.target {
                FlagArmTarget::Flag(name) => {
                    let Some(flag) = self.flag(name) else {
                        failed = true;
                        continue;
                    };
                    if !push(&mut self.diagnostics, &mut resolved, flag, arm) {
                        failed = true;
                    }
                }
                FlagArmTarget::Group(name) => {
                    let Some(members) = self.flag_group(Some(name), arm.span) else {
                        failed = true;
                        continue;
                    };
                    for flag in members {
                        if !push(&mut self.diagnostics, &mut resolved, flag, arm) {
                            failed = true;
                        }
                    }
                }
                FlagArmTarget::Rest(span) => {
                    if rest.is_some() {
                        self.diagnostics.push(Diagnostic::error(
                            *span,
                            "a `flags` block may have only one `rest` arm".to_string(),
                        ));
                        failed = true;
                        continue;
                    }
                    rest = Some(arm);
                }
            }
        }

        if let Some(arm) = rest {
            for flag in covered {
                if resolved.iter().all(|existing| existing.flag != *flag) {
                    resolved.push(ResolvedFlagArm {
                        flag: *flag,
                        value: &arm.value,
                        guard: arm.guard.as_ref(),
                        span: arm.span,
                    });
                }
            }
        }

        // Flags the recipe writes are covered even without an arm of their own.
        let by_recipe = recipe.map_or(&[][..], arith_kind_flags);
        let missing: Vec<&str> = covered
            .iter()
            .filter(|flag| {
                resolved.iter().all(|existing| existing.flag != **flag) && !by_recipe.contains(flag)
            })
            .map(|flag| flag_name(*flag))
            .collect();
        if !missing.is_empty() {
            self.diagnostics.push(Diagnostic::error(
                block.span,
                format!(
                    "`flags` block does not cover {}; assign each flag, or add `rest <- preserve;` / `rest <- undefined;`",
                    missing.join(", ")
                ),
            ));
            failed = true;
        }

        if failed {
            None
        } else {
            Some(resolved)
        }
    }

    /// The effective guard for one arm: the block guard, the arm guard, or their
    /// conjunction.
    fn flag_arm_guard(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        block_guard: Option<u16>,
        arm: &ResolvedFlagArm<'_>,
    ) -> Result<Option<u16>, ()> {
        let arm_guard = match arm.guard {
            Some(guard) => Some(self.slot_of(guard).ok_or(())?),
            None => None,
        };
        Ok(match (block_guard, arm_guard) {
            (None, None) => None,
            (Some(one), None) | (None, Some(one)) => Some(one),
            (Some(outer), Some(inner)) => {
                let dst = self.reserve(arm.span).ok_or(())?;
                sink.push(MicroOpRef::BinOp {
                    dst,
                    op: BinOp::And,
                    a: outer,
                    b: inner,
                    w: ImmExpr::Lit(1),
                });
                Some(dst)
            }
        })
    }

    /// The flag's architectural prior value, read once per flag per block and
    /// always before this block writes it.
    fn flag_prior(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        flag: Flag,
        span: Span,
    ) -> Option<u16> {
        if let Some(slot) = self.flag_priors.get(&flag) {
            return Some(*slot);
        }
        let dst = self.reserve(span)?;
        sink.push(MicroOpRef::ReadFlag { dst, flag });
        self.flag_priors.insert(flag, dst);
        Some(dst)
    }

    fn flag_bit_slot(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        flag: Flag,
        bit: FlagBit,
        span: Span,
    ) -> Option<u16> {
        match bit {
            FlagBit::Slot(slot) => Some(slot),
            FlagBit::Preserve => self.flag_prior(sink, flag, span),
        }
    }

    /// The width the role-derived and width-dependent primitives operate at.
    fn flag_width(&mut self, span: Span, what: &str) -> Option<ImmExpr> {
        let Some(roles) = self.flag_roles.clone() else {
            self.diagnostics.push(Diagnostic::error(
                span,
                format!(
                    "`{what}` needs the block's operand width; add an `over(result: .., a: .., b: ..) : bits<W>` header"
                ),
            ));
            return None;
        };
        self.meta(&roles.width)
    }

    /// Lower one flag expression to a one-bit slot (or to `preserve`).
    fn flag_expr(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        flag: Flag,
        expr: &FlagExpr,
        _span: Span,
    ) -> Option<FlagBit> {
        match expr {
            FlagExpr::Preserve(_) => Some(FlagBit::Preserve),
            FlagExpr::Undefined(span) => {
                let dst = self.reserve(*span)?;
                sink.push(MicroOpRef::Choice {
                    dst,
                    w: ImmExpr::Lit(1),
                    request: ChoiceTemplateRef::new(
                        ChoiceKind::Unspecified,
                        ChoiceScope::ProducedValue,
                        None,
                        ChoiceDomain::Any,
                    ),
                });
                Some(FlagBit::Slot(dst))
            }
            FlagExpr::Const { value, span } => {
                // Through `flag_const`, so several `<- 0` arms share one constant
                // instead of materializing an identical zero per flag.
                let slot = self.flag_const(
                    sink,
                    *span,
                    ImmExpr::Lit(i64::from(*value)),
                    ImmExpr::Lit(1),
                )?;
                Some(FlagBit::Slot(slot))
            }
            FlagExpr::Value(name) => Some(FlagBit::Slot(self.slot_of(name)?)),
            FlagExpr::Derived(name) => self.flag_derived(sink, name).map(FlagBit::Slot),
            FlagExpr::Bit { value, index, span } => {
                let w = self.flag_width(*span, "bit")?;
                let value = self.slot_of(value)?;
                let index = self.meta(index)?;
                let shift = self.flag_const(sink, *span, index, w)?;
                let shifted = self.flag_binop(sink, *span, BinOp::LShr, value, shift, w)?;
                self.flag_low_bit(sink, *span, shifted, w)
                    .map(FlagBit::Slot)
            }
            FlagExpr::Over { name, value } => {
                let span = name.span;
                let w = self.flag_width(span, &name.node)?;
                let value = self.slot_of(value)?;
                let slot = match name.node.as_str() {
                    "is_zero" => {
                        let zero = self.flag_const(sink, span, ImmExpr::Lit(0), w)?;
                        self.flag_cmp(sink, span, CmpOp::Eq, value, zero)?
                    }
                    "msb" => {
                        let zero = self.flag_const(sink, span, ImmExpr::Lit(0), w)?;
                        self.flag_cmp(sink, span, CmpOp::SLt, value, zero)?
                    }
                    "lsb" => self.flag_low_bit(sink, span, value, w)?,
                    "parity" => self.flag_parity(sink, span, value, w)?,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            span,
                            format!("unknown flag predicate `{other}`"),
                        ));
                        return None;
                    }
                };
                Some(FlagBit::Slot(slot))
            }
            FlagExpr::Not { inner, span } => {
                let inner = self.flag_expr(sink, flag, inner, *span)?;
                let a = self.flag_bit_slot(sink, flag, inner, *span)?;
                let dst = self.reserve(*span)?;
                sink.push(MicroOpRef::UnOp {
                    dst,
                    op: UnOp::Not,
                    a,
                    w: ImmExpr::Lit(1),
                });
                Some(FlagBit::Slot(dst))
            }
            FlagExpr::Bin { op, lhs, rhs, span } => {
                let lhs = self.flag_expr(sink, flag, lhs, *span)?;
                let lhs = self.flag_bit_slot(sink, flag, lhs, *span)?;
                let rhs = self.flag_expr(sink, flag, rhs, *span)?;
                let rhs = self.flag_bit_slot(sink, flag, rhs, *span)?;
                let slot = match op.node.as_str() {
                    "and" => self.flag_binop(sink, *span, BinOp::And, lhs, rhs, ImmExpr::Lit(1))?,
                    "or" => self.flag_binop(sink, *span, BinOp::Or, lhs, rhs, ImmExpr::Lit(1))?,
                    "xor" => self.flag_binop(sink, *span, BinOp::Xor, lhs, rhs, ImmExpr::Lit(1))?,
                    "xnor" => {
                        self.flag_binop(sink, *span, BinOp::Xnor, lhs, rhs, ImmExpr::Lit(1))?
                    }
                    "eq" => self.flag_cmp(sink, *span, CmpOp::Eq, lhs, rhs)?,
                    "ne" => self.flag_cmp(sink, *span, CmpOp::Ne, lhs, rhs)?,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            op.span,
                            format!("unknown flag operator `{other}`"),
                        ));
                        return None;
                    }
                };
                Some(FlagBit::Slot(slot))
            }
            FlagExpr::Select {
                condition,
                then_expr,
                else_expr,
                span,
            } => {
                let cond = self.slot_of(condition)?;
                let then_bit = self.flag_expr(sink, flag, then_expr, *span)?;
                let a = self.flag_bit_slot(sink, flag, then_bit, *span)?;
                let else_bit = self.flag_expr(sink, flag, else_expr, *span)?;
                let b = self.flag_bit_slot(sink, flag, else_bit, *span)?;
                let dst = self.reserve(*span)?;
                sink.push(MicroOpRef::Select { dst, cond, a, b });
                Some(FlagBit::Slot(dst))
            }
        }
    }

    /// The role-derived primitives, expanded to match `Ctx::emit_flags`.
    fn flag_derived(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        name: &Spanned<String>,
    ) -> Option<u16> {
        if let Some(slot) = self.flag_derived_cache.get(&name.node) {
            return Some(*slot);
        }
        let span = name.span;
        let w = self.flag_width(span, &name.node)?;
        let roles = self.flag_roles.clone()?;
        let result = self.slot_of(&roles.result)?;
        let a = self.slot_of(&roles.a)?;
        let b = self.slot_of(&roles.b)?;

        let computed = match name.node.as_str() {
            "zf" => {
                let zero = self.flag_const(sink, span, ImmExpr::Lit(0), w)?;
                self.flag_cmp(sink, span, CmpOp::Eq, result, zero)
            }
            "sf" => {
                let zero = self.flag_const(sink, span, ImmExpr::Lit(0), w)?;
                self.flag_cmp(sink, span, CmpOp::SLt, result, zero)
            }
            "pf" => self.flag_parity(sink, span, result, w),
            "carry_add" => self.flag_cmp(sink, span, CmpOp::ULt, result, a),
            "carry_adc" => {
                // `result = a + b + CF_in`. A single `result <u a` misses
                // `b == all-ones && CF_in == 1`, so recompute the pre-carry sum
                // and OR both carry stages.
                let mid = self.flag_binop(sink, span, BinOp::Add, a, b, w)?;
                let c1 = self.flag_cmp(sink, span, CmpOp::ULt, mid, a)?;
                let c2 = self.flag_cmp(sink, span, CmpOp::ULt, result, mid)?;
                self.flag_binop(sink, span, BinOp::Or, c1, c2, ImmExpr::Lit(1))
            }
            "borrow_sub" => self.flag_cmp(sink, span, CmpOp::ULt, a, b),
            "borrow_sbb" => {
                let mid = self.flag_binop(sink, span, BinOp::Sub, a, b, w)?;
                let carry_in = self.flag_binop(sink, span, BinOp::Sub, mid, result, w)?;
                let b1 = self.flag_cmp(sink, span, CmpOp::ULt, a, b)?;
                let b2 = self.flag_cmp(sink, span, CmpOp::ULt, mid, carry_in)?;
                self.flag_binop(sink, span, BinOp::Or, b1, b2, ImmExpr::Lit(1))
            }
            "overflow_add" => {
                let ar = self.flag_binop(sink, span, BinOp::Xor, a, result, w)?;
                let br = self.flag_binop(sink, span, BinOp::Xor, b, result, w)?;
                let both = self.flag_binop(sink, span, BinOp::And, ar, br, w)?;
                let zero = self.flag_const(sink, span, ImmExpr::Lit(0), w)?;
                self.flag_cmp(sink, span, CmpOp::SLt, both, zero)
            }
            "overflow_sub" => {
                let ab = self.flag_binop(sink, span, BinOp::Xor, a, b, w)?;
                let ar = self.flag_binop(sink, span, BinOp::Xor, a, result, w)?;
                let both = self.flag_binop(sink, span, BinOp::And, ab, ar, w)?;
                let zero = self.flag_const(sink, span, ImmExpr::Lit(0), w)?;
                self.flag_cmp(sink, span, CmpOp::SLt, both, zero)
            }
            "aux" | "aux_add" | "aux_sub" => {
                let ab = self.flag_binop(sink, span, BinOp::Xor, a, b, w)?;
                let t = self.flag_binop(sink, span, BinOp::Xor, ab, result, w)?;
                let four = self.flag_const(sink, span, ImmExpr::Lit(4), w)?;
                let shifted = self.flag_binop(sink, span, BinOp::LShr, t, four, w)?;
                let dst = self.reserve(span)?;
                sink.push(MicroOpRef::Trunc {
                    dst,
                    a: shifted,
                    w: ImmExpr::Lit(1),
                });
                Some(dst)
            }
            // CF on a subtraction depends on the manifest's carry polarity
            // (x86 sets CF on borrow, ARM64 clears it), which only the shared
            // engine knows. These are legal, but only through recognition.
            polarity @ ("carry_sub" | "carry_sbb") => {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!(
                        "`{polarity}` depends on the architecture's carry polarity, so it can only be lowered through the canonical flag engine; this block did not match a canonical rule (use `borrow_sub`/`borrow_sbb` for the raw borrow, or make the block an exact `add`/`sub`/`adc`/`sbb`/`logic` recipe)"
                    ),
                ));
                None
            }
            other => {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!("unknown derived flag `{other}`"),
                ));
                None
            }
        };
        if let Some(slot) = computed {
            self.flag_derived_cache.insert(name.node.clone(), slot);
        }
        computed
    }

    /// Even parity of the low byte — the same shape as `Ctx::parity`, masking at
    /// the operand width rather than truncating to `bits<8>`, so a `flags`-written
    /// PF and the shared engine's PF are one expression.
    fn flag_parity(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        span: Span,
        value: u16,
        w: ImmExpr,
    ) -> Option<u16> {
        let mask = self.flag_const(sink, span, ImmExpr::Lit(0xff), w)?;
        let low = self.flag_binop(sink, span, BinOp::And, value, mask, w)?;
        let count = self.reserve(span)?;
        sink.push(MicroOpRef::UnOp {
            dst: count,
            op: UnOp::Popcnt,
            a: low,
            w,
        });
        let one = self.flag_const(sink, span, ImmExpr::Lit(1), w)?;
        let lsb = self.flag_binop(sink, span, BinOp::And, count, one, w)?;
        let zero = self.flag_const(sink, span, ImmExpr::Lit(0), w)?;
        self.flag_cmp(sink, span, CmpOp::Eq, lsb, zero)
    }

    /// Bit 0 of `value`, narrowed to one bit.
    fn flag_low_bit(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        span: Span,
        value: u16,
        w: ImmExpr,
    ) -> Option<u16> {
        let one = self.flag_const(sink, span, ImmExpr::Lit(1), w)?;
        let bit = self.flag_binop(sink, span, BinOp::And, value, one, w)?;
        let dst = self.reserve(span)?;
        sink.push(MicroOpRef::Trunc {
            dst,
            a: bit,
            w: ImmExpr::Lit(1),
        });
        Some(dst)
    }

    /// A constant, shared across the arms of one block. Constants are immutable,
    /// so reusing a slot is always sound, and it keeps a six-flag expansion from
    /// carrying three separate zeroes.
    fn flag_const(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        span: Span,
        val: ImmExpr,
        w: ImmExpr,
    ) -> Option<u16> {
        // Only literal values are cached; a symbolic value expression is left
        // alone rather than compared structurally.
        let cache_key = match &val {
            ImmExpr::Lit(literal) => Some((*literal, format!("{w:?}"))),
            _ => None,
        };
        if let Some(cache_key) = cache_key.as_ref()
            && let Some(slot) = self.flag_consts.get(cache_key)
        {
            return Some(*slot);
        }
        let dst = self.reserve(span)?;
        sink.push(MicroOpRef::Const { dst, val, w });
        if let Some(cache_key) = cache_key {
            self.flag_consts.insert(cache_key, dst);
        }
        Some(dst)
    }

    fn flag_binop(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        span: Span,
        op: BinOp,
        a: u16,
        b: u16,
        w: ImmExpr,
    ) -> Option<u16> {
        let dst = self.reserve(span)?;
        sink.push(MicroOpRef::BinOp { dst, op, a, b, w });
        Some(dst)
    }

    fn flag_cmp(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        span: Span,
        op: CmpOp,
        a: u16,
        b: u16,
    ) -> Option<u16> {
        let dst = self.reserve(span)?;
        sink.push(MicroOpRef::Cmp { dst, op, a, b });
        Some(dst)
    }

    /// If a `when` guard is active, report that `what` is not allowed inside it
    /// (with `because` as the reason) and return `true`. Otherwise return `false`.
    fn reject_under_guard(&mut self, span: Span, what: &str, because: &str) -> bool {
        if self.active_guard.is_some() {
            self.diagnostics.push(Diagnostic::error(
                span,
                format!("{what} cannot appear inside a `when` guard ({because})"),
            ));
            true
        } else {
            false
        }
    }

    fn atomic_event(&mut self, name: &Spanned<String>) -> Option<AtomicEventSpec> {
        self.ctx
            .atomic_events
            .get(name.node.as_str())
            .copied()
            .or_else(|| {
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!("unknown atomic event `{}`", name.node),
                ));
                None
            })
    }

    /// A volatile or ordered memory contract, with optional address space,
    /// privilege and guest atomicity. Volatility is independent of ordering.
    fn memory_contract(
        &mut self,
        contract: &crate::ast::MemoryContractAst,
    ) -> Option<architectura_core::vm::MemoryContractSpec> {
        let ordering = match &contract.ordering {
            None => architectura_core::MemoryOrdering::Unordered,
            Some(name) => match name.node.as_str() {
                "relaxed" => architectura_core::MemoryOrdering::Relaxed,
                "acquire" => architectura_core::MemoryOrdering::Acquire,
                "acquire_per_location" => architectura_core::MemoryOrdering::AcquirePerLocation,
                "acquire_limited_region" => architectura_core::MemoryOrdering::AcquireLimitedRegion,
                "release_limited_region" => architectura_core::MemoryOrdering::ReleaseLimitedRegion,
                "relaxed_limited_region" => architectura_core::MemoryOrdering::RelaxedLimitedRegion,
                "release" => architectura_core::MemoryOrdering::Release,
                "acquire_release" => architectura_core::MemoryOrdering::AcquireRelease,
                "sequentially_consistent" => {
                    architectura_core::MemoryOrdering::SequentiallyConsistent
                }
                other => {
                    self.diagnostics.push(Diagnostic::error(
                        name.span,
                        format!("unknown memory ordering `{other}`"),
                    ));
                    return None;
                }
            },
        };
        // An ordering of atomic strength is only meaningful on an atomic
        // access: the access is then single-copy atomic as a whole, at
        // system scope, which is what a `volatile.` CIL access or an
        // acquire load means. Unordered stays non-atomic.
        let atomicity = if let Some(atomicity) = &contract.atomicity {
            atomicity.node
        } else if ordering.is_atomic_strength() {
            architectura_core::Atomicity::Atomic(architectura_core::AtomicAccess::single(
                architectura_core::AtomicUnit::Access,
                architectura_core::AtomicScope::System,
                architectura_core::AtomicDomain::FullSystem,
            ))
        } else {
            architectura_core::Atomicity::NonAtomic
        };
        let space = match &contract.space {
            None => architectura_core::AddrSpace::Data,
            Some(name) => match name.node.as_str() {
                "data" => architectura_core::AddrSpace::Data,
                "code" => architectura_core::AddrSpace::Code,
                "io" => architectura_core::AddrSpace::Io,
                other => {
                    self.diagnostics.push(Diagnostic::error(
                        name.span,
                        format!("unknown memory address space `{other}`; expected `data`, `code`, or `io`"),
                    ));
                    return None;
                }
            },
        };
        Some(architectura_core::vm::MemoryContractSpec {
            space,
            privilege: if contract.unprivileged {
                architectura_core::MemoryPrivilegePolicy::Unprivileged
            } else {
                architectura_core::MemoryPrivilegePolicy::Current
            },
            volatility: if contract.volatile {
                architectura_core::MemoryVolatility::Volatile
            } else {
                architectura_core::MemoryVolatility::NonVolatile
            },
            ordering,
            atomicity,
        })
    }

    fn control_target(&mut self, target: &ControlTarget) -> Option<TargetSpecRef<'static>> {
        match target {
            ControlTarget::Direct(expr) => self.meta(expr).map(TargetSpecRef::Direct),
            ControlTarget::Indirect(value) => self.slot_of(value).map(TargetSpecRef::Indirect),
            ControlTarget::Moded { target, mode } => match target.as_ref() {
                ControlTarget::Direct(expr) => self
                    .meta(expr)
                    .map(|expr| TargetSpecRef::DirectMode(expr, mode.node)),
                ControlTarget::Indirect(value) => self
                    .slot_of(value)
                    .map(|slot| TargetSpecRef::IndirectMode(slot, mode.node)),
                ControlTarget::Moded { mode, .. } => {
                    self.diagnostics.push(Diagnostic::error(
                        mode.span,
                        "a control target names its mode once",
                    ));
                    None
                }
            },
        }
    }

    fn lower_rvalue_into(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        dst: u16,
        rvalue: &Rvalue,
    ) -> Option<()> {
        if (self.active_guard.is_some() || !self.select_arm_inputs.is_empty())
            && matches!(
                rvalue,
                Rvalue::AtomicRmw { .. }
                    | Rvalue::Load { .. }
                    | Rvalue::LoadCond { .. }
                    | Rvalue::LoadTry { .. }
                    | Rvalue::LoadLinear { .. }
                    | Rvalue::LoadExcl { .. }
                    | Rvalue::ReadOperand { .. }
                    | Rvalue::ReadVectorOperand { .. }
                    | Rvalue::ReadReg { .. }
                    | Rvalue::ReadDecodedOperand { .. }
                    | Rvalue::ReadField { .. }
                    | Rvalue::ReadFlag { .. }
                    | Rvalue::ReadWriteMask { .. }
                    | Rvalue::EvalCond { .. }
                    | Rvalue::EffectiveAddress { .. }
                    | Rvalue::EffectiveOffset { .. }
                    | Rvalue::MemoryBase { .. }
                    | Rvalue::MemoryIndex { .. }
                    | Rvalue::SegmentAddress { .. }
                    | Rvalue::OperandGuestBase { .. }
                    | Rvalue::Choose { .. }
                    | Rvalue::ChooseNamed { .. }
            )
        {
            let scope = if self.select_arm_inputs.is_empty() {
                "`when`"
            } else {
                "an inline `select` arm"
            };
            self.diagnostics.push(Diagnostic::error(
                rvalue.span(),
                format!("an architectural read, access, or choice cannot be hidden inside {scope}; bind it before the construct and use `load_cond` for a predicated memory read"),
            ));
            return None;
        }
        match rvalue {
            Rvalue::AtomicRmw {
                op,
                address,
                value,
                event,
                width,
                span,
            } => {
                if self.reject_under_guard(
                    *span,
                    "`atomic_rmw`",
                    "an atomic event cannot be conditionally committed",
                ) {
                    return None;
                }
                let addr = self.slot_of(address)?;
                let val = self.slot_of(value)?;
                let w = self.meta(width)?;
                let event = self.atomic_event(event)?;
                sink.push(MicroOpRef::AtomicRmw {
                    dst,
                    op: op.node,
                    addr,
                    val,
                    w,
                    event,
                });
            }
            Rvalue::LoadExcl {
                address,
                event,
                width,
                span,
            } => {
                if self.reject_under_guard(
                    *span,
                    "`load_excl`",
                    "an atomic event cannot be conditionally committed",
                ) {
                    return None;
                }
                let addr = self.slot_of(address)?;
                let w = self.meta(width)?;
                let event = self.atomic_event(event)?;
                sink.push(MicroOpRef::LoadExcl {
                    dst,
                    addr,
                    w,
                    event,
                });
            }
            Rvalue::Resize { arg, width, span } => {
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                let Some(source) = self.slot_widths.get(&a).copied() else {
                    self.diagnostics.push(Diagnostic::error(
                        arg.span,
                        format!("cannot infer the width of `{}` for `resize`", arg.node),
                    ));
                    return None;
                };
                let op = match (fold_const_imm(&source), fold_const_imm(&w)) {
                    (Some(from), Some(to)) if to > from => MicroOpRef::Zext { dst, a, w },
                    (Some(from), Some(to)) if to < from => MicroOpRef::Trunc { dst, a, w },
                    (Some(_), Some(_)) => MicroOpRef::Snapshot { dst, a, w },
                    _ if source == w => MicroOpRef::Snapshot { dst, a, w },
                    _ => {
                        self.diagnostics.push(Diagnostic::error(
                            *span,
                            format!(
                                "`resize` needs both widths to fold to constants (or to be the same expression); `{}` is bits<{source:?}>, the target bits<{w:?}> — use `zext`/`trunc` under a `static if` on the width",
                                arg.node
                            ),
                        ));
                        return None;
                    }
                };
                sink.push(op);
            }
            Rvalue::ReadOperand { operand, width, .. } => {
                let op = self.operand_meta(operand)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::ReadOp { dst, op, w });
            }
            Rvalue::ReadVectorOperand {
                operand,
                elem_bits,
                lanes,
                span,
            } => {
                let op = self.operand_meta(operand)?;
                let elem_w = self.meta(elem_bits)?;
                let lane_cnt = self.meta(lanes)?;
                let vec_w =
                    fold_literal_subtrees(ImmExpr::Mul(leak_imm(elem_w), leak_imm(lane_cnt)));
                let scalar_slot = self.reserve(*span)?;
                let then_ops = vec![
                    MicroOpRef::ReadOp {
                        dst: scalar_slot,
                        op,
                        w: elem_w,
                    },
                    MicroOpRef::VBroadcast {
                        dst,
                        scalar: scalar_slot,
                        elem_bits: elem_w,
                        lanes: lane_cnt,
                    },
                ];
                let else_ops = vec![MicroOpRef::ReadOp { dst, op, w: vec_w }];
                sink.push(MicroOpRef::StaticIf {
                    pred: BuildPred::HasBroadcast,
                    then: leak_ops(then_ops),
                    els: leak_ops(else_ops),
                });
                self.slot_widths.insert(dst, vec_w);
            }
            Rvalue::ReadField {
                register,
                index,
                field,
                span,
            } => {
                let (reg_bits, hi, lo) = self.resolve_reg_field(register, field)?;
                let access = self.register_ref(register, index.as_ref())?;
                let reg_w = ImmExpr::Lit(i64::from(reg_bits));
                let slice_bits = hi - lo + 1;
                let full_slot = if lo == 0 && slice_bits == reg_bits {
                    dst
                } else {
                    self.reserve(*span)?
                };
                sink.push(match access {
                    RegAccess::Reg(reg) => MicroOpRef::ReadReg {
                        dst: full_slot,
                        reg,
                        w: reg_w,
                    },
                    RegAccess::Computed {
                        base,
                        offset,
                        count,
                    } => MicroOpRef::ReadRegComputed {
                        dst: full_slot,
                        base,
                        offset,
                        count,
                        w: reg_w,
                    },
                });
                self.slot_widths.insert(full_slot, reg_w);
                if full_slot != dst {
                    self.emit_bit_slice_into(
                        sink,
                        dst,
                        full_slot,
                        reg_w,
                        i64::from(hi),
                        i64::from(lo),
                        *span,
                    )?;
                }
                self.slot_widths
                    .insert(dst, ImmExpr::Lit(i64::from(slice_bits)));
            }
            Rvalue::BitSlice {
                value,
                hi,
                lo,
                field,
                span,
            } => {
                let src_slot = self.slot_of(value)?;
                let (hi_val, lo_val, fallback_w) = if let Some((reg, fld)) = field {
                    let (reg_bits, h, l) = self.resolve_reg_field(reg, fld)?;
                    (
                        i64::from(h),
                        i64::from(l),
                        Some(ImmExpr::Lit(i64::from(reg_bits))),
                    )
                } else {
                    let h = self.const_meta(hi, "the high bit of a bit-slice")?;
                    let l = self.const_meta(lo, "the low bit of a bit-slice")?;
                    (h, l, None)
                };
                if lo_val < 0 || hi_val < lo_val {
                    self.diagnostics.push(Diagnostic::error(
                        *span,
                        format!(
                            "invalid bit-slice bounds [{hi_val}:{lo_val}] (expected 0 <= lo <= hi)"
                        ),
                    ));
                    return None;
                }
                let Some(src_w) = self.slot_widths.get(&src_slot).copied().or(fallback_w) else {
                    self.diagnostics.push(Diagnostic::error(
                        value.span,
                        format!("cannot infer width of `{}` for bit-slice", value.node),
                    ));
                    return None;
                };
                if let Some(src_bits) = fold_const_imm(&src_w)
                    && hi_val >= src_bits
                {
                    self.diagnostics.push(Diagnostic::error(
                        *span,
                        format!(
                            "bit-slice [{hi_val}:{lo_val}] exceeds width bits<{src_bits}> of `{}`",
                            value.node
                        ),
                    ));
                    return None;
                }
                let slice_w = hi_val - lo_val + 1;
                self.emit_bit_slice_into(sink, dst, src_slot, src_w, hi_val, lo_val, *span)?;
                self.slot_widths.insert(dst, ImmExpr::Lit(slice_w));
            }
            Rvalue::BitInsert {
                base,
                value,
                hi,
                lo,
                field,
                span,
            } => {
                let base_slot = self.slot_of(base)?;
                let val_slot = self.slot_of(value)?;
                let (hi_val, lo_val, fallback_bits) = if let Some((reg, fld)) = field {
                    let (reg_bits, h, l) = self.resolve_reg_field(reg, fld)?;
                    (i64::from(h), i64::from(l), Some(i64::from(reg_bits)))
                } else {
                    let h = self.const_meta(hi, "the high bit of `with` bitfield insertion")?;
                    let l = self.const_meta(lo, "the low bit of `with` bitfield insertion")?;
                    (h, l, None)
                };
                let base_bits = self
                    .slot_widths
                    .get(&base_slot)
                    .and_then(fold_const_imm)
                    .or(fallback_bits);
                let Some(base_bits) = base_bits else {
                    self.diagnostics.push(Diagnostic::error(
                        base.span,
                        format!(
                            "cannot infer constant bit width (1..=64) of `{}` for `with` bitfield insertion",
                            base.node
                        ),
                    ));
                    return None;
                };
                self.emit_bit_insert_into(
                    sink, dst, base_slot, val_slot, base_bits, hi_val, lo_val, *span,
                )?;
                self.slot_widths.insert(dst, ImmExpr::Lit(base_bits));
            }
            Rvalue::VecBlend {
                mask,
                on_true,
                on_false,
                elem_bits,
                lanes,
                span,
            } => {
                let mask_slot = self.slot_of(mask)?;
                let true_slot = self.slot_of(on_true)?;
                let false_slot = self.slot_of(on_false)?;
                let elem_w = self.meta(elem_bits)?;
                let lane_cnt = self.meta(lanes)?;
                let computed_vec_w =
                    fold_literal_subtrees(ImmExpr::Mul(leak_imm(elem_w), leak_imm(lane_cnt)));
                let vec_w = match self.slot_widths.get(&false_slot).copied() {
                    Some(false_w) if fold_const_imm(&computed_vec_w).is_none() => false_w,
                    _ => computed_vec_w,
                };
                let mask_w = self
                    .slot_widths
                    .get(&mask_slot)
                    .copied()
                    .unwrap_or(ImmExpr::Lit(64));
                let lane_idx = self.reserve(*span)?;
                let shifted = self.reserve(*span)?;
                let bit = self.reserve(*span)?;
                let t_elem = self.reserve(*span)?;
                let f_elem = self.reserve(*span)?;
                let chosen = self.reserve(*span)?;
                sink.push(MicroOpRef::Snapshot {
                    dst,
                    a: false_slot,
                    w: vec_w,
                });
                let mut loop_ops = vec![MicroOpRef::Const {
                    dst: lane_idx,
                    val: ImmExpr::Lane,
                    w: mask_w,
                }];
                loop_ops.push(MicroOpRef::BinOp {
                    dst: shifted,
                    op: BinOp::LShr,
                    a: mask_slot,
                    b: lane_idx,
                    w: mask_w,
                });
                if fold_const_imm(&mask_w) == Some(1) {
                    loop_ops.push(MicroOpRef::Snapshot {
                        dst: bit,
                        a: shifted,
                        w: ImmExpr::Lit(1),
                    });
                } else {
                    loop_ops.push(MicroOpRef::Trunc {
                        dst: bit,
                        a: shifted,
                        w: ImmExpr::Lit(1),
                    });
                }
                loop_ops.push(MicroOpRef::VExtract {
                    dst: t_elem,
                    vec: true_slot,
                    lane: ImmExpr::Lane,
                    elem_bits: elem_w,
                });
                loop_ops.push(MicroOpRef::VExtract {
                    dst: f_elem,
                    vec: false_slot,
                    lane: ImmExpr::Lane,
                    elem_bits: elem_w,
                });
                loop_ops.push(MicroOpRef::Select {
                    dst: chosen,
                    cond: bit,
                    a: t_elem,
                    b: f_elem,
                });
                loop_ops.push(MicroOpRef::VInsert {
                    dst,
                    vec: dst,
                    elem: chosen,
                    lane: ImmExpr::Lane,
                });
                sink.push(MicroOpRef::Unroll {
                    count: lane_cnt,
                    body: leak_ops(loop_ops),
                });
                self.slot_widths.insert(dst, vec_w);
            }
            Rvalue::ChooseNamed { name, width, span } => {
                let Some(choice) = self.ctx.choices.get(name.node.as_str()).copied() else {
                    self.diagnostics.push(Diagnostic::error(
                        name.span,
                        format!(
                            "unknown choice `{}`; declare it with `choice {} = ... : bits<W>;`",
                            name.node, name.node
                        ),
                    ));
                    return None;
                };
                let w = match width {
                    Some(explicit) => self.meta(explicit)?,
                    None => ImmExpr::Lit(i64::from(choice.width)),
                };
                let _ = span;
                sink.push(MicroOpRef::Choice {
                    dst,
                    w,
                    request: choice.request,
                });
                self.slot_widths.insert(dst, w);
            }
            Rvalue::ReadDecodedOperand {
                operand,
                parent_bits,
                extension,
                ..
            } => {
                let operand = self.decoded_operand(operand)?;
                let parent_span = parent_bits.span;
                let parent_bits = match form_u16(parent_bits, "decoded-register parent width") {
                    Ok(bits) => bits,
                    Err(diagnostic) => {
                        self.diagnostics.push(diagnostic);
                        return None;
                    }
                };
                if parent_bits == 0 {
                    self.diagnostics.push(Diagnostic::error(
                        parent_span,
                        "decoded-register parent width must be nonzero",
                    ));
                    return None;
                }
                sink.push(MicroOpRef::ReadReg {
                    dst,
                    reg: RegRef::DecodedOperand {
                        operand,
                        parent_bits,
                        extension: *extension,
                    },
                    w: ImmExpr::Lit(i64::from(parent_bits)),
                });
            }
            Rvalue::ReadReg {
                register,
                index,
                width,
                ..
            } => {
                let access = self.register_ref(register, index.as_ref())?;
                let w = self.meta(width)?;
                sink.push(match access {
                    RegAccess::Reg(reg) => MicroOpRef::ReadReg { dst, reg, w },
                    RegAccess::Computed {
                        base,
                        offset,
                        count,
                    } => MicroOpRef::ReadRegComputed {
                        dst,
                        base,
                        offset,
                        count,
                        w,
                    },
                });
            }
            Rvalue::Load {
                address,
                width,
                contract,
                ..
            } => {
                let addr = self.slot_of(address)?;
                let w = self.meta(width)?;
                match contract {
                    Some(contract) => {
                        let contract = self.memory_contract(contract)?;
                        sink.push(MicroOpRef::LoadContract {
                            dst,
                            addr,
                            w,
                            contract,
                        });
                    }
                    None => sink.push(MicroOpRef::Load { dst, addr, w }),
                }
            }
            Rvalue::LoadTry {
                address,
                condition,
                width,
                status,
                ..
            } => {
                let addr = self.slot_of(address)?;
                let cond = self.slot_of(condition)?;
                let w = self.meta(width)?;
                let fault = self.binding_slot(&status.name, status.slot.as_ref())?;
                sink.push(MicroOpRef::LoadTry {
                    dst,
                    fault,
                    addr,
                    cond,
                    w,
                });
            }
            Rvalue::LoadCond {
                address,
                condition,
                width,
                contract,
                ..
            } => {
                let addr = self.slot_of(address)?;
                let cond = self.slot_of(condition)?;
                let w = self.meta(width)?;
                match contract {
                    Some(contract) => {
                        let contract = self.memory_contract(contract)?;
                        sink.push(MicroOpRef::LoadContractCond {
                            dst,
                            addr,
                            cond,
                            w,
                            contract,
                        });
                    }
                    None => sink.push(MicroOpRef::LoadCond { dst, addr, cond, w }),
                }
            }
            Rvalue::Const { value, width, .. } => {
                let val = self.meta(value)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::Const { dst, val, w });
            }
            Rvalue::BinOp {
                op,
                lhs,
                rhs,
                width,
                ..
            } => {
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let w = self.meta(width)?;
                let node = if op.node == "entry" {
                    MicroOpRef::BinOpEntry { dst, a, b, w }
                } else {
                    match self.resolve_op(op)? {
                        ResolvedOp::Bin(operation) => MicroOpRef::BinOp {
                            dst,
                            op: operation,
                            a,
                            b,
                            w,
                        },
                        ResolvedOp::Un(_) => {
                            self.diagnostics.push(Diagnostic::error(
                                op.span,
                                format!(
                                    "`{}` is a unary operator, but `binop` expects a binary one",
                                    op.node
                                ),
                            ));
                            return None;
                        }
                    }
                };
                sink.push(node);
            }
            Rvalue::UnOp { op, arg, width, .. } => {
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                let node = if op.node == "entry" {
                    MicroOpRef::UnOpEntry { dst, a, w }
                } else {
                    match self.resolve_op(op)? {
                        ResolvedOp::Un(operation) => MicroOpRef::UnOp {
                            dst,
                            op: operation,
                            a,
                            w,
                        },
                        ResolvedOp::Bin(_) => {
                            self.diagnostics.push(Diagnostic::error(
                                op.span,
                                format!(
                                    "`{}` is a binary operator, but `unop` expects a unary one",
                                    op.node
                                ),
                            ));
                            return None;
                        }
                    }
                };
                sink.push(node);
            }
            Rvalue::Extend { arg, width, .. } => {
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::ExtendEntry { dst, a, w });
            }
            Rvalue::Snapshot { arg, width, .. } => {
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::Snapshot { dst, a, w });
            }
            Rvalue::Zext { arg, width, .. } => {
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::Zext { dst, a, w });
            }
            Rvalue::Sext { arg, width, .. } => {
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::Sext { dst, a, w });
            }
            Rvalue::Trunc { arg, width, .. } => {
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::Trunc { dst, a, w });
            }
            Rvalue::VecBinOp {
                op,
                lhs,
                rhs,
                elem_bits,
                lanes,
                ..
            } => {
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                // `entry` defers the operation to the dispatching entry; a
                // concrete operator carries it explicitly.
                let node = if op.node == "entry" {
                    MicroOpRef::VecBinOpEntry {
                        dst,
                        a,
                        b,
                        elem_bits,
                        lanes,
                    }
                } else {
                    match self.resolve_op(op)? {
                        ResolvedOp::Bin(operation) => MicroOpRef::VecBinOp {
                            dst,
                            op: operation,
                            a,
                            b,
                            elem_bits,
                            lanes,
                        },
                        ResolvedOp::Un(_) => {
                            self.diagnostics.push(Diagnostic::error(
                                op.span,
                                format!("`{}` is a unary operator, but `vec_binop` expects a binary one", op.node),
                            ));
                            return None;
                        }
                    }
                };
                sink.push(node);
            }
            Rvalue::VecUnOp {
                op,
                arg,
                elem_bits,
                lanes,
                ..
            } => {
                let a = self.slot_of(arg)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                let node = if op.node == "entry" {
                    MicroOpRef::VecUnOpEntry {
                        dst,
                        a,
                        elem_bits,
                        lanes,
                    }
                } else {
                    match self.resolve_op(op)? {
                        ResolvedOp::Un(operation) => MicroOpRef::VecUnOp {
                            dst,
                            op: operation,
                            a,
                            elem_bits,
                            lanes,
                        },
                        ResolvedOp::Bin(_) => {
                            self.diagnostics.push(Diagnostic::error(
                                op.span,
                                format!(
                                    "`{}` is a binary operator, but `vec_unop` expects a unary one",
                                    op.node
                                ),
                            ));
                            return None;
                        }
                    }
                };
                sink.push(node);
            }
            Rvalue::VecCompare {
                pred,
                lhs,
                rhs,
                elem_bits,
                lanes,
                ..
            } => {
                let pred = self.cmp_op(pred)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecCompare {
                    dst,
                    pred,
                    a,
                    b,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::VecReduce {
                kind,
                arg,
                elem_bits,
                lanes,
                ..
            } => {
                let kind = self.reduce_kind(kind)?;
                let a = self.slot_of(arg)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecReduce {
                    dst,
                    kind,
                    a,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::VecBroadcast {
                scalar,
                elem_bits,
                lanes,
                ..
            } => {
                let scalar = self.slot_of(scalar)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VBroadcast {
                    dst,
                    scalar,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::VecExtract {
                vec,
                lane,
                elem_bits,
                ..
            } => {
                let vec = self.slot_of(vec)?;
                let lane = self.meta(lane)?;
                let elem_bits = self.meta(elem_bits)?;
                sink.push(MicroOpRef::VExtract {
                    dst,
                    vec,
                    lane,
                    elem_bits,
                });
            }
            Rvalue::VecInsert {
                vec, elem, lane, ..
            } => {
                let vec = self.slot_of(vec)?;
                let elem = self.slot_of(elem)?;
                let lane = self.meta(lane)?;
                sink.push(MicroOpRef::VInsert {
                    dst,
                    vec,
                    elem,
                    lane,
                });
            }
            Rvalue::FpBinOp {
                op,
                lhs,
                rhs,
                width,
                ..
            } => {
                let operation = self.fp_op(op)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::FpBinOp {
                    dst,
                    op: operation,
                    a,
                    b,
                    w,
                });
            }
            Rvalue::FpBinOpEx {
                op,
                lhs,
                rhs,
                width,
                round,
                daz,
                status,
                span,
            } => {
                let operation = self.fp_op(op)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let w = self.meta(width)?;
                let (a, b) =
                    self.maybe_flush_daz_pair(sink, a, b, Some(&w), daz.as_ref(), *span)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),
                    None => None,
                };
                sink.push(MicroOpRef::FpBinOpEx {
                    dst,
                    status,
                    op: operation,
                    a,
                    b,
                    w,
                    round,
                });
            }
            Rvalue::FpCompare {
                pred,
                lhs,
                rhs,
                width,
                daz,
                status,
                span,
            } => {
                let predicate = self.fp_cmp(pred)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let w = self.meta(width)?;
                let (a, b) =
                    self.maybe_flush_daz_pair(sink, a, b, Some(&w), daz.as_ref(), *span)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::FpCompare {
                    dst,
                    status,
                    pred: predicate,
                    a,
                    b,
                    w,
                });
            }
            Rvalue::FpFma { a, b, c, width, .. } => {
                let a = self.slot_of(a)?;
                let b = self.slot_of(b)?;
                let c = self.slot_of(c)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::FpFma { dst, a, b, c, w });
            }
            Rvalue::FpFmaEx {
                a,
                b,
                c,
                width,
                round,
                daz,
                status,
                span,
            } => {
                let a = self.slot_of(a)?;
                let b = self.slot_of(b)?;
                let c = self.slot_of(c)?;
                let w = self.meta(width)?;
                let (a, b, c) =
                    self.maybe_flush_daz_triple(sink, a, b, c, Some(&w), daz.as_ref(), *span)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::FpFmaEx {
                    dst,
                    status,
                    a,
                    b,
                    c,
                    w,
                    round,
                });
            }
            Rvalue::FpConvert {
                arg,
                from,
                to,
                daz,
                status,
                span,
            } => {
                let a = self.slot_of(arg)?;
                let from = self.meta(from)?;
                let to = self.meta(to)?;
                let a = self.maybe_flush_daz_scalar(sink, a, Some(&from), daz.as_ref(), *span)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),
                    None => None,
                };
                sink.push(MicroOpRef::FpConvert {
                    dst,
                    status,
                    a,
                    from,
                    to,
                });
            }
            Rvalue::FpConvertEx {
                arg,
                from,
                to,
                round,
                daz,
                status,
                span,
            } => {
                let a = self.slot_of(arg)?;
                let from = self.meta(from)?;
                let to = self.meta(to)?;
                let a = self.maybe_flush_daz_scalar(sink, a, Some(&from), daz.as_ref(), *span)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::FpConvertEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    round,
                });
            }
            Rvalue::FpToInt {
                arg, to, signed, ..
            } => {
                let a = self.slot_of(arg)?;
                let to = self.meta(to)?;
                sink.push(MicroOpRef::FpToInt {
                    dst,
                    a,
                    to,
                    signed: self.signedness(signed)?,
                });
            }
            Rvalue::FpToIntEx {
                arg,
                to,
                signed,
                round,
                daz,
                status,
                span,
            } => {
                let a = self.slot_of(arg)?;
                let a = self.maybe_flush_daz_scalar(sink, a, None, daz.as_ref(), *span)?;
                let to = self.meta(to)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::FpToIntEx {
                    dst,
                    status,
                    a,
                    to,
                    signed: self.signedness(signed)?,
                    round,
                });
            }
            Rvalue::IntToFp {
                arg, to, signed, ..
            } => {
                let a = self.slot_of(arg)?;
                let to = self.meta(to)?;
                sink.push(MicroOpRef::IntToFp {
                    dst,
                    a,
                    to,
                    signed: self.signedness(signed)?,
                });
            }
            Rvalue::IntToFpEx {
                arg,
                to,
                signed,
                round,
                status,
                ..
            } => {
                let a = self.slot_of(arg)?;
                let to = self.meta(to)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::IntToFpEx {
                    dst,
                    status,
                    a,
                    to,
                    signed: self.signedness(signed)?,
                    round,
                });
            }
            Rvalue::VecFpBinOp {
                op,
                lhs,
                rhs,
                elem_bits,
                lanes,
                ..
            } => {
                let operation = self.fp_op(op)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecFpBinOp {
                    dst,
                    op: operation,
                    a,
                    b,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::VecFpBinOpEx {
                op,
                lhs,
                rhs,
                elem_bits,
                lanes,
                round,
                status,
                ..
            } => {
                let operation = self.fp_op(op)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),
                    None => None,
                };
                sink.push(MicroOpRef::VecFpBinOpEx {
                    dst,
                    status,
                    op: operation,
                    a,
                    b,
                    elem_bits,
                    lanes,
                    round,
                });
            }
            Rvalue::VecFpUnOpEx {
                op,
                arg,
                elem_bits,
                lanes,
                round,
                status,
                ..
            } => {
                let operation = self.fp_unop(op)?;
                let a = self.slot_of(arg)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::VecFpUnaryEx {
                    dst,
                    status,
                    op: operation,
                    a,
                    elem_bits,
                    lanes,
                    round,
                });
            }
            Rvalue::VecFpFmaEx {
                a,
                b,
                c,
                elem_bits,
                lanes,
                round,
                status,
                ..
            } => {
                let a = self.slot_of(a)?;
                let b = self.slot_of(b)?;
                let c = self.slot_of(c)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::VecFpFmaEx {
                    dst,
                    status,
                    a,
                    b,
                    c,
                    elem_bits,
                    lanes,
                    round,
                });
            }
            Rvalue::VecFpConvertEx {
                arg,
                from,
                to,
                lanes,
                round,
                daz,
                status,
                span,
            } => {
                let a = self.slot_of(arg)?;
                let from = self.meta(from)?;
                let to = self.meta(to)?;
                let lanes = self.meta(lanes)?;
                let a = self.maybe_flush_daz_vector(sink, a, from, lanes, daz.as_ref(), *span)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::VecFpConvertEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    lanes,
                    round,
                });
            }
            Rvalue::VecFpToIntEx {
                signed,
                arg,
                from,
                to,
                lanes,
                round,
                daz,
                status,
                span,
            } => {
                let a = self.slot_of(arg)?;
                let from = self.meta(from)?;
                let to = self.meta(to)?;
                let lanes = self.meta(lanes)?;
                let a = self.maybe_flush_daz_vector(sink, a, from, lanes, daz.as_ref(), *span)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::VecFpToIntEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    lanes,
                    signed: self.signedness(signed)?,
                    round,
                });
            }
            Rvalue::VecIntToFpEx {
                signed,
                arg,
                from,
                to,
                lanes,
                round,
                status,
                ..
            } => {
                let a = self.slot_of(arg)?;
                let from = self.meta(from)?;
                let to = self.meta(to)?;
                let lanes = self.meta(lanes)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::VecIntToFpEx {
                    dst,
                    status,
                    a,
                    from,
                    to,
                    lanes,
                    signed: self.signedness(signed)?,
                    round,
                });
            }
            Rvalue::VecResize {
                signed,
                arg,
                from,
                to,
                lanes,
                ..
            } => {
                let a = self.slot_of(arg)?;
                let from = self.meta(from)?;
                let to = self.meta(to)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecResize {
                    dst,
                    a,
                    from,
                    to,
                    lanes,
                    signed: self.signedness(signed)?,
                });
            }
            Rvalue::FunnelShift {
                left,
                hi,
                lo,
                count,
                width,
                ..
            } => {
                let hi = self.slot_of(hi)?;
                let lo = self.slot_of(lo)?;
                let count = self.slot_of(count)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::FunnelShift {
                    dst,
                    hi,
                    lo,
                    count,
                    left: *left,
                    w,
                });
            }
            Rvalue::VecShiftVar {
                signed,
                a,
                count,
                elem_bits,
                lanes,
                ..
            } => {
                let a = self.slot_of(a)?;
                let count = self.slot_of(count)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecShiftVar {
                    dst,
                    a,
                    count,
                    signed: *signed,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::SegmentAddress {
                segment,
                offset,
                width,
                data,
                write,
                stack,
                guard,
                code,
                ..
            } => {
                use architectura_core::Segment as S;
                let seg = match segment.node.to_ascii_lowercase().as_str() {
                    "es" => S::Es,
                    "cs" => S::Cs,
                    "ss" => S::Ss,
                    "ds" => S::Ds,
                    "fs" => S::Fs,
                    "gs" => S::Gs,
                    _ => {
                        self.diagnostics.push(Diagnostic::error(
                            segment.span,
                            format!(
                                "unknown segment `{}`; expected es/cs/ss/ds/fs/gs",
                                segment.node
                            ),
                        ));
                        return None;
                    }
                };
                let offset = self.slot_of(offset)?;
                let w = self.meta(width)?;
                let data = self.meta(data)?;
                let guard = match guard {
                    Some(guard) => Some(self.slot_of(guard)?),
                    None => None,
                };
                let code = match code {
                    Some(code) => Some(self.slot_of(code)?),
                    None => None,
                };
                sink.push(MicroOpRef::SegmentAddress {
                    dst,
                    segment: seg,
                    offset,
                    data,
                    access: if *write {
                        architectura_core::SegmentAccess::Write
                    } else {
                        architectura_core::SegmentAccess::Read
                    },
                    stack: *stack,
                    guard,
                    code,
                    w,
                });
            }
            Rvalue::LoadLinear {
                address,
                condition,
                width,
                ..
            } => {
                let addr = self.slot_of(address)?;
                let cond = match condition {
                    Some(condition) => Some(self.slot_of(condition)?),
                    None => None,
                };
                let w = self.meta(width)?;
                sink.push(MicroOpRef::LoadLinear { dst, addr, cond, w });
            }
            Rvalue::OperandGuestBase {
                operand,
                bytes,
                write,
                width,
                ..
            } => {
                let op = self.operand_meta(operand)?;
                let bytes = self.meta(bytes)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::OperandGuestBase {
                    dst,
                    op,
                    bytes,
                    access: if *write {
                        architectura_core::SegmentAccess::Write
                    } else {
                        architectura_core::SegmentAccess::Read
                    },
                    w,
                });
            }
            Rvalue::VecFunnelShift {
                left,
                hi,
                lo,
                count,
                elem_bits,
                lanes,
                ..
            } => {
                let hi = self.slot_of(hi)?;
                let lo = self.slot_of(lo)?;
                let count = self.slot_of(count)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecFunnelShift {
                    dst,
                    hi,
                    lo,
                    count,
                    left: *left,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::VecFpUnOp {
                op,
                arg,
                elem_bits,
                lanes,
                ..
            } => {
                let operation = self.fp_unop(op)?;
                let a = self.slot_of(arg)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecFpUnary {
                    dst,
                    op: operation,
                    a,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::VecFpFma {
                a,
                b,
                c,
                elem_bits,
                lanes,
                ..
            } => {
                let a = self.slot_of(a)?;
                let b = self.slot_of(b)?;
                let c = self.slot_of(c)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecFpFma {
                    dst,
                    a,
                    b,
                    c,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::VecIntToFp {
                arg,
                elem_bits,
                lanes,
                signed,
                ..
            } => {
                let a = self.slot_of(arg)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecIntToFp {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                    signed: self.signedness(signed)?,
                });
            }
            Rvalue::VecFpToInt {
                arg,
                elem_bits,
                lanes,
                signed,
                ..
            } => {
                let a = self.slot_of(arg)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                sink.push(MicroOpRef::VecFpToInt {
                    dst,
                    a,
                    elem_bits,
                    lanes,
                    signed: self.signedness(signed)?,
                });
            }
            Rvalue::VecFpCompare {
                pred,
                lhs,
                rhs,
                elem_bits,
                lanes,
                status,
                ..
            } => {
                let predicate = self.fp_cmp(pred)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                let elem_bits = self.meta(elem_bits)?;
                let lanes = self.meta(lanes)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::VecFpCompare {
                    dst,
                    status,
                    pred: predicate,
                    a,
                    b,
                    elem_bits,
                    lanes,
                });
            }
            Rvalue::FpUnOp { op, arg, width, .. } => {
                let operation = self.fp_unop(op)?;
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                sink.push(MicroOpRef::FpUnary {
                    dst,
                    op: operation,
                    a,
                    w,
                });
            }
            Rvalue::FpUnOpEx {
                op,
                arg,
                width,
                round,
                daz,
                status,
                span,
            } => {
                let operation = self.fp_unop(op)?;
                let a = self.slot_of(arg)?;
                let w = self.meta(width)?;
                let a = self.maybe_flush_daz_scalar(sink, a, Some(&w), daz.as_ref(), *span)?;
                let round = self.lower_round_source(round)?;
                let status = match status {
                    Some(binding) => Some(self.binding_slot(&binding.name, binding.slot.as_ref())?),

                    None => None,
                };
                sink.push(MicroOpRef::FpUnaryEx {
                    dst,
                    status,
                    op: operation,
                    a,
                    w,
                    round,
                });
            }
            Rvalue::Cmp { op, lhs, rhs, .. } => {
                let operation = self.cmp_op(op)?;
                let a = self.slot_of(lhs)?;
                let b = self.slot_of(rhs)?;
                sink.push(MicroOpRef::Cmp {
                    dst,
                    op: operation,
                    a,
                    b,
                });
            }
            Rvalue::Choose {
                kind,
                scope,
                key,
                values,
                width,
                span,
            } => {
                let choice_kind = self.choice_kind(kind)?;
                let choice_scope = match scope {
                    Some(scope) => self.choice_scope(scope)?,
                    None => ChoiceScope::ProducedValue,
                };
                let correlation = key.as_ref().map(|k| ChoiceKey::new(k.node as u64));
                // A scope that correlates across sites needs a key to correlate by.
                if choice_scope.requires_correlation_key() && correlation.is_none() {
                    self.diagnostics.push(Diagnostic::error(
                        *span,
                        format!(
                            "choice scope `{}` requires a correlation `key`",
                            scope.as_ref().map_or("", |s| s.node.as_str())
                        ),
                    ));
                    return None;
                }
                let w = self.meta(width)?;
                let domain = if let Some(values) = values {
                    let mut alternatives = Vec::with_capacity(values.len());
                    for value in values {
                        let Ok(value_bits) = u64::try_from(value.node) else {
                            self.diagnostics.push(Diagnostic::error(
                                value.span,
                                "finite choice alternatives must be non-negative literals",
                            ));
                            return None;
                        };
                        alternatives.push(architectura_core::ChoiceAlternativeRef::new(Box::leak(
                            vec![value_bits].into_boxed_slice(),
                        )));
                    }
                    ChoiceDomain::Finite(Box::leak(alternatives.into_boxed_slice()))
                } else {
                    ChoiceDomain::Any
                };
                let request =
                    ChoiceTemplateRef::new(choice_kind, choice_scope, correlation, domain);
                sink.push(MicroOpRef::Choice { dst, w, request });
            }
            Rvalue::Select { cond, a, b, .. } => {
                let cond = self.slot_of(cond)?;
                let a = self.slot_of(a)?;
                let b = self.slot_of(b)?;
                sink.push(MicroOpRef::Select { dst, cond, a, b });
            }
            Rvalue::ReadFlag { flag, .. } => {
                let flag = self.flag(flag)?;
                sink.push(MicroOpRef::ReadFlag { dst, flag });
            }
            Rvalue::ReadWriteMask { width, .. } => {
                let w = self.meta(width)?;
                sink.push(MicroOpRef::ReadWriteMask { dst, w });
            }
            Rvalue::EvalCond { source, .. } => {
                let cond = match source.node.as_str() {
                    "insn_predicate" => CondSrc::InsnPredicate,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            source.span,
                            format!(
                                "unknown condition source `{other}`; expected `insn_predicate`"
                            ),
                        ));
                        return None;
                    }
                };
                sink.push(MicroOpRef::EvalCond { dst, cond });
            }
            Rvalue::EffectiveAddress { operand, .. } => {
                let op = self.operand_meta(operand)?;
                sink.push(MicroOpRef::EffAddr { dst, op });
            }
            Rvalue::EffectiveOffset { operand, .. } => {
                let op = self.operand_meta(operand)?;
                sink.push(MicroOpRef::EffOffset { dst, op });
            }
            Rvalue::MemoryBase { operand, .. } => {
                let op = self.operand_meta(operand)?;
                sink.push(MicroOpRef::MemBase { dst, op });
            }
            Rvalue::MemoryIndex { operand, .. } => {
                let op = self.operand_meta(operand)?;
                sink.push(MicroOpRef::MemIndex { dst, op });
            }
            Rvalue::Lut {
                table,
                index,
                width,
                ..
            } => {
                let idx = self.slot_of(index)?;
                let elem_bits = self.meta(width)?;
                let user = self.ctx.tables.get(table.node.as_str()).copied();
                let table = match (builtin_lut_table(&table.node), user) {
                    (Some(table), _) => table,
                    (None, Some(user)) => {
                        let Some(bytes) = user.bytes else {
                            self.diagnostics.push(Diagnostic::error(
                                table.span,
                                format!(
                                    "table `{}` cannot back a `lut`: it needs a power-of-two length and `bits<W>` entries with W <= 8",
                                    table.node
                                ),
                            ));
                            return None;
                        };
                        if let ImmExpr::Lit(bits) = elem_bits
                            && bits != user.decl.elem_bits.node
                        {
                            self.diagnostics.push(Diagnostic::error(
                                    width.span(),
                                    format!(
                                        "`lut {}` reads bits<{bits}>, but the table is declared bits<{}>",
                                        table.node, user.decl.elem_bits.node
                                    ),
                                ));
                            return None;
                        }
                        bytes
                    }
                    (None, None) => {
                        self.diagnostics.push(Diagnostic::error(
                            table.span,
                            format!(
                                "unknown lookup table `{}`; expected one of: {}",
                                table.node,
                                BUILTIN_LUT_TABLES
                                    .iter()
                                    .map(|(name, ..)| *name)
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ),
                        ));
                        return None;
                    }
                };
                sink.push(MicroOpRef::Lut {
                    dst,
                    idx,
                    table,
                    elem_bits,
                });
            }
        }
        Some(())
    }

    /// Resolve the slot written by a `let`. An explicit `@slot(n)` reserves
    /// builder capacity through `n` but claims only `n`; subsequent implicit
    /// bindings fill the lowest unclaimed gap. Repeated bindings of one name
    /// keep sharing a slot for structured branches.
    fn binding_slot(
        &mut self,
        name: &Spanned<String>,
        explicit: Option<&Spanned<i64>>,
    ) -> Option<u16> {
        let key = self.value_key(name);
        let output_pin = self
            .frames
            .last()
            .and_then(|frame| frame.output_pins.get(&key))
            .cloned();
        let explicit = explicit.or(output_pin.as_ref());
        let explicit = match explicit {
            Some(requested) => match u16::try_from(requested.node) {
                Ok(slot) if slot < u16::MAX => Some((slot, requested.span)),
                _ => {
                    self.diagnostics.push(Diagnostic::error(
                        requested.span,
                        format!(
                            "explicit destination slot {} is out of range (expected 0..={})",
                            requested.node,
                            u16::MAX - 1
                        ),
                    ));
                    return None;
                }
            },
            None => None,
        };

        if let Some(slot) = self.env.get(&key).copied() {
            let violation = if self.active_guard == Some(slot) {
                Some("cannot rebind the active `when` predicate")
            } else if self
                .select_arm_inputs
                .iter()
                .any(|inputs| inputs.contains(&slot))
            {
                Some("an inline `select` arm cannot rebind an earlier value")
            } else if self
                .frames
                .iter()
                .any(|frame| frame.readonly.contains(&slot))
            {
                Some("cannot rebind a read-only fragment parameter; declare and pass `inout` to mutate it")
            } else {
                None
            };
            if let Some(message) = violation {
                self.diagnostics.push(Diagnostic::error(name.span, message));
                return None;
            }
            if let Some((requested, span)) = explicit
                && requested != slot
            {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!(
                        "binding `{}` already uses slot {slot}, not explicit slot {requested}",
                        name.node
                    ),
                ));
                return None;
            }
            return Some(slot);
        }

        let hinted_slot = self.slot_hints.get(&key).copied();
        let slot = if let Some((slot, span)) = explicit {
            while self.allocated_slots <= slot {
                self.reserve_capacity(span)?;
            }
            if self.occupied_slots[usize::from(slot)] && hinted_slot != Some(slot) {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!("explicit destination slot {slot} is already in use"),
                ));
                return None;
            }
            self.occupied_slots[usize::from(slot)] = true;
            self.slot_hints.retain(|_, hinted| *hinted != slot);
            slot
        } else if let Some(slot) = hinted_slot {
            self.occupied_slots[usize::from(slot)] = true;
            self.slot_hints.retain(|_, hinted| *hinted != slot);
            slot
        } else if let Some(slot) =
            self.occupied_slots
                .iter()
                .enumerate()
                .find_map(|(slot, occupied)| {
                    (!occupied
                        && !self
                            .slot_hints
                            .values()
                            .any(|hinted| usize::from(*hinted) == slot)
                        && u16::try_from(slot).is_ok_and(|slot| !self.pinned_slots.contains(&slot)))
                    .then_some(slot)
                })
        {
            self.occupied_slots[slot] = true;
            u16::try_from(slot).expect("slot vector cannot exceed u16 capacity")
        } else {
            self.reserve(name.span)?
        };
        self.slot_widths.remove(&slot);
        self.env.insert(key, slot);
        Some(slot)
    }

    /// The env key of value name `name` in the current scope: inside a
    /// hygienic fragment expansion a parameter or output maps to the caller's
    /// key, an element of an array parameter to the caller's element, and
    /// every other name is the expansion's private local.
    fn resolve_value_name(&self, name: &str) -> String {
        self.resolve_value_name_at(self.frames.len(), name)
    }

    /// [`Self::resolve_value_name`] in the scope of the first `depth` frames.
    fn resolve_value_name_at(&self, depth: usize, name: &str) -> String {
        let Some(frame) = depth.checked_sub(1).map(|top| &self.frames[top]) else {
            return name.to_owned();
        };
        if let Some(key) = frame.values.get(name) {
            return key.clone();
        }
        if let Some((base, index)) = name.split_once('[')
            && let Some(caller) = frame.arrays.get(base)
        {
            return self.resolve_value_name_at(depth - 1, &format!("{caller}[{index}"));
        }
        format!("{name}#{}", frame.id)
    }

    /// Whether value array `base` has a bound element (or is an array
    /// parameter) in the current scope.
    fn array_is_bound(&self, base: &str) -> bool {
        let prefix = format!("{base}[");
        match self.frames.last() {
            Some(frame) if frame.arrays.contains_key(base) => true,
            Some(frame) => {
                let suffix = format!("]#{}", frame.id);
                self.env
                    .keys()
                    .any(|key| key.starts_with(&prefix) && key.ends_with(&suffix))
            }
            None => self
                .env
                .keys()
                .any(|key| key.starts_with(&prefix) && key.ends_with(']')),
        }
    }

    /// The env key of value name `name`, with a value-array element
    /// `NAME[INDEX]` first folded to `NAME[k]`.
    fn value_key(&mut self, name: &Spanned<String>) -> String {
        match self.fold_value_element(name) {
            Some(folded) => self.resolve_value_name(&folded),
            None => self.resolve_value_name(&name.node),
        }
    }

    /// [`Self::value_key`] without diagnostics: `None` when an element index
    /// does not fold here.
    fn try_value_key(&mut self, name: &Spanned<String>) -> Option<String> {
        let before = self.diagnostics.len();
        let folded = self.fold_value_element(name);
        self.diagnostics.truncate(before);
        folded.map(|folded| self.resolve_value_name(&folded))
    }

    /// Fold a value-array element name `NAME[INDEX]` (as rendered by the
    /// parser) to `NAME[k]`; any other name is returned unchanged. The index
    /// is evaluated in the current scope and must fold to a non-negative
    /// constant; its diagnostics point at the whole element.
    fn fold_value_element(&mut self, name: &Spanned<String>) -> Option<String> {
        let Some(open) = name.node.find('[') else {
            return Some(name.node.clone());
        };
        let base = &name.node[..open];
        let text = &name.node[open + 1..name.node.len() - 1];
        let before = self.diagnostics.len();
        let index = match crate::parser::parse_meta_text(text) {
            Ok(expr) => self.const_meta(&expr, "a value-array index"),
            Err(diagnostic) => {
                self.diagnostics.push(diagnostic);
                None
            }
        };
        let index = match index {
            Some(index) if index < 0 => {
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!("value-array index {index} of `{}` is negative", name.node),
                ));
                None
            }
            other => other,
        };
        for diagnostic in &mut self.diagnostics[before..] {
            diagnostic.span = name.span;
        }
        Some(format!("{base}[{}]", index?))
    }

    /// A value name written in meta-expression position (a fragment
    /// argument, a register-bank index): a bare name, or `NAME[k]` — parsed as
    /// `table_at(NAME, k)` — when `NAME` is not a source table.
    fn meta_value_name(&self, expr: &MetaExpr) -> Option<Spanned<String>> {
        match expr {
            MetaExpr::Name(name) => Some(name.clone()),
            MetaExpr::Call(builtin, args, span) if builtin.node == "table_at" => {
                match args.as_slice() {
                    [MetaExpr::Name(base), index]
                        if !self.ctx.tables.contains_key(base.node.as_str()) =>
                    {
                        Some(Spanned::new(
                            crate::parser::value_element_name(&base.node, index),
                            *span,
                        ))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Lower one expansion of a hygienic fragment: bind its parameters and
    /// outputs to the caller's names, lower the body with every other value
    /// name private to this expansion, then drop those locals and release
    /// their slots, so a later expansion allocates (or re-pins) them again.
    fn expand_hygienic(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        expand: &crate::ast::ExpandStmt,
        fragment: &crate::ast::FragmentDecl,
        params: &[crate::ast::FragmentParam],
        args: &[FragmentArg],
    ) {
        use crate::ast::FragmentParamKind as K;
        const MAX_DEPTH: usize = 64;
        if self.frames.len() >= MAX_DEPTH {
            self.diagnostics.push(Diagnostic::error(
                expand.span,
                format!(
                    "fragment expansion nests deeper than {MAX_DEPTH}; is `{}` recursive?",
                    expand.name.node
                ),
            ));
            return;
        }
        if params.len() != args.len() {
            self.diagnostics.push(Diagnostic::error(
                expand.span,
                format!(
                    "fragment `{}` takes {} argument(s), but {} were supplied",
                    expand.name.node,
                    params.len(),
                    args.len()
                ),
            ));
            return;
        }
        if fragment.outputs.len() != expand.outputs.len() {
            self.diagnostics.push(Diagnostic::error(
                expand.span,
                format!(
                    "fragment `{}` has {} output(s), but `-> (..)` names {}",
                    expand.name.node,
                    fragment.outputs.len(),
                    expand.outputs.len()
                ),
            ));
            return;
        }
        self.expansions += 1;
        let mut frame = FragmentFrame {
            id: self.expansions,
            values: HashMap::new(),
            readonly: HashSet::new(),
            inout_widths: HashMap::new(),
            output_pins: HashMap::new(),
            metas: HashMap::new(),
            loop_depth: self.loop_vars.len(),
            faults: HashMap::new(),
            registers: HashMap::new(),
            ops: HashMap::new(),
            names: HashMap::new(),
            arrays: HashMap::new(),
            preds: HashMap::new(),
        };
        let mut declared: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for name in params
            .iter()
            .map(|param| &param.name)
            .chain(&fragment.outputs)
        {
            if !declared.insert(name.node.as_str()) {
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!(
                        "fragment `{}` declares `{}` twice",
                        fragment.name.node, name.node
                    ),
                ));
                return;
            }
        }
        // Arguments resolve in the caller's scope (the enclosing frame).
        let mut value_args = HashMap::<u16, bool>::new();
        let mut typed_args = Vec::new();
        for (param, arg) in params.iter().zip(args) {
            let name = param.name.node.clone();
            if param.inout != arg.inout {
                let message = if param.inout {
                    format!("fragment parameter `{name}` requires an explicit `inout` argument")
                } else {
                    format!("fragment parameter `{name}` does not accept `inout`")
                };
                self.diagnostics
                    .push(Diagnostic::error(arg.value.span(), message));
                return;
            }
            let arg = &arg.value;
            if param.kind == K::Pred {
                let Some(binding) = self.pred_argument(arg, &name) else {
                    return;
                };
                frame.preds.insert(name, binding);
                continue;
            }
            if param.kind == K::Meta {
                let Some(value) = self.meta(arg) else {
                    return;
                };
                frame.metas.insert(name, value);
                continue;
            }
            let Some(argument) = self.meta_value_name(arg) else {
                self.diagnostics.push(Diagnostic::error(
                    arg.span(),
                    format!("argument for fragment parameter `{name}` must be a name"),
                ));
                return;
            };
            let argument = &argument;
            let caller = self.frames.last();
            match param.kind {
                K::Array => {
                    if argument.node.contains('[') {
                        self.diagnostics.push(Diagnostic::error(
                            argument.span,
                            format!("argument for array parameter `{name}` must be a bare array name, not an element"),
                        ));
                        return;
                    }
                    if !self.array_is_bound(&argument.node) {
                        self.diagnostics.push(Diagnostic::error(
                            argument.span,
                            format!("unknown value array `{}`", argument.node),
                        ));
                        return;
                    }
                    frame.arrays.insert(name, argument.node.clone());
                }
                K::Value => {
                    let key = self.value_key(argument);
                    let Some(slot) = self.env.get(&key).copied() else {
                        self.diagnostics.push(Diagnostic::error(
                            argument.span,
                            format!("unknown value `{}`", argument.node),
                        ));
                        return;
                    };
                    if value_args
                        .insert(slot, param.inout)
                        .is_some_and(|prior| prior || param.inout)
                    {
                        self.diagnostics.push(Diagnostic::error(
                            argument.span,
                            "an `inout` argument cannot alias another fragment argument",
                        ));
                        return;
                    }
                    if param.inout
                        && self
                            .frames
                            .iter()
                            .any(|frame| frame.readonly.contains(&slot))
                    {
                        self.diagnostics.push(Diagnostic::error(
                            argument.span,
                            "a read-only fragment parameter cannot be passed as `inout`",
                        ));
                        return;
                    }
                    if param.width.is_some() {
                        typed_args.push((param, slot, argument.span));
                        if !param.inout {
                            frame.readonly.insert(slot);
                        }
                    }
                    frame.values.insert(name, key);
                }
                K::Fault => {
                    let resolved = caller
                        .and_then(|frame| frame.faults.get(&argument.node))
                        .cloned()
                        .unwrap_or_else(|| argument.clone());
                    frame.faults.insert(name, resolved);
                }
                K::Register => {
                    let resolved = caller
                        .and_then(|frame| frame.registers.get(&argument.node))
                        .cloned()
                        .unwrap_or_else(|| argument.clone());
                    frame.registers.insert(name, resolved);
                }
                K::BinOp | K::UnOp => {
                    let Some(resolved) = self.resolve_op(argument) else {
                        return;
                    };
                    let matches = matches!(
                        (param.kind, resolved),
                        (K::BinOp, ResolvedOp::Bin(_)) | (K::UnOp, ResolvedOp::Un(_))
                    );
                    if !matches {
                        self.diagnostics.push(Diagnostic::error(
                            argument.span,
                            format!(
                                "`{}` is not a {} operator for fragment parameter `{name}`",
                                argument.node,
                                if param.kind == K::BinOp {
                                    "binary"
                                } else {
                                    "unary"
                                }
                            ),
                        ));
                        return;
                    }
                    frame.ops.insert(name, resolved);
                }
                K::Name(kind) => {
                    let resolved = self.alias(argument);
                    if !name_kind_accepts(kind, &resolved.node, self.ctx) {
                        self.diagnostics.push(Diagnostic::error(
                            argument.span,
                            format!(
                                "`{}` is not a valid argument for fragment parameter `{name}: {}`",
                                resolved.node,
                                meta_kind_name(kind)
                            ),
                        ));
                        return;
                    }
                    frame.names.insert(name, resolved);
                }
                K::Meta | K::Pred => unreachable!("handled above"),
            }
        }
        let mut output_keys = Vec::with_capacity(expand.outputs.len());
        let mut seen_outputs = HashSet::new();
        for (output, (caller_name, pin)) in fragment.outputs.iter().zip(&expand.outputs) {
            let key = self.value_key(caller_name);
            if !seen_outputs.insert(key.clone())
                || self.env.get(&key).is_some_and(|slot| {
                    value_args.get(slot) == Some(&true) || frame.readonly.contains(slot)
                })
            {
                self.diagnostics.push(Diagnostic::error(
                    caller_name.span,
                    "fragment output aliases another output or a typed input",
                ));
                return;
            }
            if let Some(pin) = pin {
                frame.output_pins.insert(key.clone(), pin.clone());
            }
            frame.values.insert(output.node.clone(), key.clone());
            output_keys.push((caller_name, key));
        }

        let suffix = format!("#{}", frame.id);
        self.frames.push(frame);
        let valid = typed_args.into_iter().all(|(param, slot, span)| {
            let Some(expected) = self.meta(param.width.as_ref().unwrap()) else {
                return false;
            };
            if !self.check_slot_width(
                slot,
                expected,
                span,
                format_args!("fragment parameter `{}`", param.name.node),
            ) {
                return false;
            }
            if param.inout {
                self.frames
                    .last_mut()
                    .unwrap()
                    .inout_widths
                    .insert(slot, expected);
            }
            true
        });
        if valid {
            self.lower_stmts(sink, &fragment.body);
        }
        self.frames.pop();
        if !valid {
            return;
        }

        // Drop this expansion's locals and release their slots (a
        // `@retain_slots` fragment keeps them claimed).
        let locals: Vec<(String, u16)> = self
            .env
            .iter()
            .filter(|(name, _)| name.ends_with(&suffix))
            .map(|(name, slot)| (name.clone(), *slot))
            .collect();
        for (name, slot) in locals {
            self.env.remove(&name);
            if !fragment.retain_slots
                && !self.env.values().any(|held| *held == slot)
                && let Some(occupied) = self.occupied_slots.get_mut(usize::from(slot))
            {
                *occupied = false;
            }
        }
        self.slot_hints.retain(|name, _| !name.ends_with(&suffix));
        for (caller_name, key) in output_keys {
            if !self.env.contains_key(&key) {
                self.diagnostics.push(Diagnostic::error(
                    caller_name.span,
                    format!(
                        "fragment `{}` did not bind the output assigned to `{}`",
                        fragment.name.node, caller_name.node
                    ),
                ));
            }
        }
    }

    /// Resolve a `pred` fragment argument in the caller's scope: an enclosing
    /// `pred` parameter, a static predicate flag (`is_vector`, …), or a
    /// constant meta-expression.
    fn pred_argument(&mut self, arg: &MetaExpr, param: &str) -> Option<PredArg> {
        if let MetaExpr::Name(name) = arg {
            if let Some(binding) = self
                .frames
                .last()
                .and_then(|frame| frame.preds.get(name.node.as_str()))
            {
                return Some(*binding);
            }
            if let Some(pred) = flag_pred(&name.node) {
                return Some(PredArg::Pred(pred));
            }
        }
        let what = format!(
            "the argument for `pred` parameter `{param}` (a static predicate name or a constant)"
        );
        let value = self.const_meta(arg, &what)?;
        Some(PredArg::Const(value != 0))
    }

    /// `static if eq(X, N)` / `ne(X, N)` (either order) where `X` is the
    /// symbolic `elem_bits` or `dst_width` leaf (e.g. a `const` fragment
    /// argument bound to it) and `N` a constant: the static predicate
    /// `ElemBitsEq(N)` / `DstWidthEq(N)` and whether the arms swap (`ne`).
    /// `None`, with no diagnostics, for anything else (two constants fold in
    /// the caller).
    fn symbolic_width_pred(&mut self, expr: &MetaExpr) -> Option<(BuildPred, bool)> {
        let MetaExpr::Call(name, args, _) = expr else {
            return None;
        };
        let negate = match name.node.as_str() {
            "eq" => false,
            "ne" => true,
            _ => return None,
        };
        let [left, right] = args.as_slice() else {
            return None;
        };
        let mark = self.diagnostics.len();
        let lowered = (self.meta(left), self.meta(right));
        self.diagnostics.truncate(mark);
        let (Some(left), Some(right)) = lowered else {
            return None;
        };
        let (leaf, width) = match (fold_const_imm(&left), fold_const_imm(&right)) {
            (None, Some(width)) => (left, width),
            (Some(width), None) => (right, width),
            _ => return None,
        };
        let width = u16::try_from(width).ok()?;
        match leaf {
            ImmExpr::ElemBits => Some((BuildPred::ElemBitsEq(width), negate)),
            ImmExpr::DstWidth => Some((BuildPred::DstWidthEq(width), negate)),
            _ => None,
        }
    }

    fn reserve(&mut self, span: Span) -> Option<u16> {
        let slot = self.reserve_capacity(span)?;
        self.occupied_slots[usize::from(slot)] = true;
        Some(slot)
    }

    /// Grow the builder's slot capacity without claiming the new slot. This is
    /// what makes an explicit high destination leave reusable gaps.
    fn reserve_capacity(&mut self, span: Span) -> Option<u16> {
        match self.builder.reserve_slot() {
            Ok(slot) => {
                self.allocated_slots += 1;
                self.occupied_slots.push(false);
                Some(slot.index())
            }
            Err(error) => {
                self.diagnostics
                    .push(build_error(span, "reserve slot", &error));
                None
            }
        }
    }

    /// The most recent binding name for a slot, for diagnostics. Slots are
    /// reused by in-place rebinding, so this is a best-effort label.
    /// The authored name of every named slot, for `CompiledProgram::slot_names`.
    ///
    /// Two names can alias one slot (an explicit `slot` hint, or a template
    /// parameter passed straight through). The rendered name is then the
    /// lexicographically first, which keeps the output deterministic without
    /// pretending the aliasing is not there.
    fn slot_names(&self) -> BTreeMap<u16, String> {
        let mut names: BTreeMap<u16, String> = BTreeMap::new();
        for (name, slot) in &self.env {
            if name.starts_with("__asem_") {
                continue;
            }
            names
                .entry(*slot)
                .and_modify(|existing| {
                    if name < existing {
                        existing.clone_from(name);
                    }
                })
                .or_insert_with(|| name.clone());
        }
        names
    }

    fn name_of_slot(&self, slot: u16) -> Option<&str> {
        self.env
            .iter()
            .find(|(name, bound)| **bound == slot && !name.starts_with("__asem_"))
            .or_else(|| self.env.iter().find(|(_, bound)| **bound == slot))
            .map(|(name, _)| name.as_str())
    }

    fn check_slot_width(
        &mut self,
        slot: u16,
        expected: ImmExpr,
        span: Span,
        subject: std::fmt::Arguments<'_>,
    ) -> bool {
        let actual = self.slot_widths.get(&slot).copied();
        let refine = |width| {
            self.width_equalities
                .iter()
                .rev()
                .find_map(|(symbol, literal)| (*symbol == width).then_some(ImmExpr::Lit(*literal)))
                .unwrap_or(width)
        };
        if actual.is_some_and(|width| widths_match(refine(width), refine(expected))) {
            return true;
        }
        let format_width = |width| match width {
            ImmExpr::Lit(bits) => format!("bits<{bits}>"),
            symbolic => format!("bits<{symbolic:?}>"),
        };
        let actual = actual.map_or_else(|| "unknown width".into(), format_width);
        let expected = format_width(expected);
        self.diagnostics.push(Diagnostic::error(
            span,
            format!("{subject} width mismatch: expected {expected}, found {actual}"),
        ));
        false
    }

    fn record_slot_width(&mut self, slot: u16, width: Option<ImmExpr>, span: Span) {
        self.opaque_results.remove(&slot);
        if let Some(width) = width {
            self.slot_widths.insert(slot, width);
        } else {
            self.slot_widths.remove(&slot);
        }
        if let Some(expected) = self
            .frames
            .iter()
            .rev()
            .find_map(|frame| frame.inout_widths.get(&slot))
            .copied()
        {
            self.check_slot_width(
                slot,
                expected,
                span,
                format_args!("fragment parameter `inout`"),
            );
        }
    }

    fn infer_op_width(&self, op: &MicroOpRef<'static>, dst: u16) -> Option<ImmExpr> {
        if let Some(width) = op_result_width(op, dst) {
            return Some(width);
        }
        if let MicroOpRef::Select {
            dst: defined, a, ..
        } = op
            && *defined == dst
        {
            return self.slot_widths.get(a).copied();
        }
        if let MicroOpRef::VInsert {
            dst: defined, vec, ..
        } = op
            && *defined == dst
        {
            return self.slot_widths.get(vec).copied();
        }
        None
    }

    fn resolve_reg_field(
        &mut self,
        register: &Spanned<String>,
        field: &Spanned<String>,
    ) -> Option<(u16, u16, u16)> {
        let substituted = self
            .frames
            .last()
            .and_then(|frame| frame.registers.get(&register.node))
            .cloned();
        let reg = substituted.as_ref().unwrap_or(register);
        if let Some(entry) = self
            .ctx
            .register_fields
            .get(&(reg.node.as_str(), field.node.as_str()))
            .copied()
        {
            return Some(entry);
        }
        self.diagnostics.push(Diagnostic::error(
            field.span,
            format!(
                "unknown bitfield `{}.{}` (declare `{}` on `register {} = ... : bits<W> {{ ... }}`)",
                reg.node, field.node, field.node, reg.node
            ),
        ));
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bit_slice_into(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        dst: u16,
        src_slot: u16,
        src_w: ImmExpr,
        hi: i64,
        lo: i64,
        span: Span,
    ) -> Option<()> {
        let slice_w = hi - lo + 1;
        let same_width = fold_const_imm(&src_w) == Some(slice_w);
        if lo == 0 {
            if same_width {
                sink.push(MicroOpRef::Snapshot {
                    dst,
                    a: src_slot,
                    w: ImmExpr::Lit(slice_w),
                });
            } else {
                sink.push(MicroOpRef::Trunc {
                    dst,
                    a: src_slot,
                    w: ImmExpr::Lit(slice_w),
                });
            }
            return Some(());
        }
        let shift_slot = self.reserve(span)?;
        sink.push(MicroOpRef::Const {
            dst: shift_slot,
            val: ImmExpr::Lit(lo),
            w: src_w,
        });
        if same_width {
            sink.push(MicroOpRef::BinOp {
                dst,
                op: BinOp::LShr,
                a: src_slot,
                b: shift_slot,
                w: src_w,
            });
        } else {
            let shifted = self.reserve(span)?;
            sink.push(MicroOpRef::BinOp {
                dst: shifted,
                op: BinOp::LShr,
                a: src_slot,
                b: shift_slot,
                w: src_w,
            });
            sink.push(MicroOpRef::Trunc {
                dst,
                a: shifted,
                w: ImmExpr::Lit(slice_w),
            });
        }
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bit_insert_into(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        dst: u16,
        base_slot: u16,
        val_slot: u16,
        base_bits: i64,
        hi: i64,
        lo: i64,
        span: Span,
    ) -> Option<()> {
        if !(1..=64).contains(&base_bits) || lo < 0 || hi < lo || hi >= base_bits {
            self.diagnostics.push(Diagnostic::error(
                span,
                format!("bitfield insertion bounds [{hi}:{lo}] are invalid for bits<{base_bits}>"),
            ));
            return None;
        }
        let field_bits = hi - lo + 1;
        let base_w = ImmExpr::Lit(base_bits);
        let val_bits = self.slot_widths.get(&val_slot).and_then(fold_const_imm);
        // Keep the field mask explicit at an opaque evaluator boundary, even
        // when a newly tracked output width proves the mask redundant.
        let opaque_result = self.opaque_results.contains(&val_slot);
        let widened_val = match val_bits {
            Some(vb) if vb < base_bits => {
                let z = self.reserve(span)?;
                sink.push(MicroOpRef::Zext {
                    dst: z,
                    a: val_slot,
                    w: base_w,
                });
                if vb > field_bits || opaque_result {
                    let m_slot = self.reserve(span)?;
                    let masked = self.reserve(span)?;
                    let field_mask = ((1u128 << field_bits) - 1) as i64;
                    sink.push(MicroOpRef::Const {
                        dst: m_slot,
                        val: ImmExpr::Lit(field_mask),
                        w: base_w,
                    });
                    sink.push(MicroOpRef::BinOp {
                        dst: masked,
                        op: BinOp::And,
                        a: z,
                        b: m_slot,
                        w: base_w,
                    });
                    masked
                } else {
                    z
                }
            }
            Some(vb) if vb > base_bits => {
                let t = self.reserve(span)?;
                sink.push(MicroOpRef::Trunc {
                    dst: t,
                    a: val_slot,
                    w: base_w,
                });
                if field_bits < base_bits {
                    let m_slot = self.reserve(span)?;
                    let masked = self.reserve(span)?;
                    let field_mask = ((1u128 << field_bits) - 1) as i64;
                    sink.push(MicroOpRef::Const {
                        dst: m_slot,
                        val: ImmExpr::Lit(field_mask),
                        w: base_w,
                    });
                    sink.push(MicroOpRef::BinOp {
                        dst: masked,
                        op: BinOp::And,
                        a: t,
                        b: m_slot,
                        w: base_w,
                    });
                    masked
                } else {
                    t
                }
            }
            _ => {
                if field_bits < base_bits {
                    let m_slot = self.reserve(span)?;
                    let masked = self.reserve(span)?;
                    let field_mask = ((1u128 << field_bits) - 1) as i64;
                    sink.push(MicroOpRef::Const {
                        dst: m_slot,
                        val: ImmExpr::Lit(field_mask),
                        w: base_w,
                    });
                    sink.push(MicroOpRef::BinOp {
                        dst: masked,
                        op: BinOp::And,
                        a: val_slot,
                        b: m_slot,
                        w: base_w,
                    });
                    masked
                } else {
                    val_slot
                }
            }
        };
        if field_bits == base_bits {
            sink.push(MicroOpRef::Snapshot {
                dst,
                a: widened_val,
                w: base_w,
            });
            return Some(());
        }
        let positioned_val = if lo > 0 {
            let sh_const = self.reserve(span)?;
            let shifted = self.reserve(span)?;
            sink.push(MicroOpRef::Const {
                dst: sh_const,
                val: ImmExpr::Lit(lo),
                w: base_w,
            });
            sink.push(MicroOpRef::BinOp {
                dst: shifted,
                op: BinOp::Shl,
                a: widened_val,
                b: sh_const,
                w: base_w,
            });
            shifted
        } else {
            widened_val
        };
        let clear_mask = !((((1u128 << field_bits) - 1) << lo) as u64) as i64;
        let clear_const = self.reserve(span)?;
        let cleared_base = self.reserve(span)?;
        sink.push(MicroOpRef::Const {
            dst: clear_const,
            val: ImmExpr::Lit(clear_mask),
            w: base_w,
        });
        sink.push(MicroOpRef::BinOp {
            dst: cleared_base,
            op: BinOp::And,
            a: base_slot,
            b: clear_const,
            w: base_w,
        });
        sink.push(MicroOpRef::BinOp {
            dst,
            op: BinOp::Or,
            a: cleared_base,
            b: positioned_val,
            w: base_w,
        });
        Some(())
    }

    fn read_daz_bit(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        daz_reg: &Spanned<String>,
        span: Span,
    ) -> Option<u16> {
        let reg = self.register(daz_reg)?;
        let substituted = self
            .frames
            .last()
            .and_then(|frame| frame.registers.get(&daz_reg.node))
            .cloned();
        let reg_name = substituted.as_ref().unwrap_or(daz_reg);
        let reg_bits = self
            .ctx
            .register_bits
            .get(reg_name.node.as_str())
            .copied()
            .unwrap_or(32);
        let reg_w = ImmExpr::Lit(i64::from(reg_bits));
        let ctrl = self.reserve(span)?;
        let six = self.reserve(span)?;
        let shifted = self.reserve(span)?;
        let daz = self.reserve(span)?;
        sink.push(MicroOpRef::ReadReg {
            dst: ctrl,
            reg,
            w: reg_w,
        });
        sink.push(MicroOpRef::Const {
            dst: six,
            val: ImmExpr::Lit(6),
            w: reg_w,
        });
        sink.push(MicroOpRef::BinOp {
            dst: shifted,
            op: BinOp::LShr,
            a: ctrl,
            b: six,
            w: reg_w,
        });
        sink.push(MicroOpRef::Trunc {
            dst: daz,
            a: shifted,
            w: ImmExpr::Lit(1),
        });
        Some(daz)
    }

    fn emit_daz_flush_with_bit(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        scalar: u16,
        fp_bits: i64,
        daz_bit: u16,
        span: Span,
    ) -> Option<u16> {
        let mant_bits: u32 = match fp_bits {
            16 => 10,
            32 => 23,
            64 => 52,
            other => {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!("`daz(...)` supports IEEE binary16/32/64 inputs, found bits<{other}>"),
                ));
                return None;
            }
        };
        let w = ImmExpr::Lit(fp_bits);
        let mag_mask_val = ((1u128 << (fp_bits - 1)) - 1) as i64;
        let min_norm_val = 1i64 << mant_bits;
        let mag_mask = self.reserve(span)?;
        let min_norm = self.reserve(span)?;
        let mag = self.reserve(span)?;
        let tiny = self.reserve(span)?;
        let flush_now = self.reserve(span)?;
        let zeroed = self.reserve(span)?;
        let out = self.reserve(span)?;
        sink.push(MicroOpRef::Const {
            dst: mag_mask,
            val: ImmExpr::Lit(mag_mask_val),
            w,
        });
        sink.push(MicroOpRef::Const {
            dst: min_norm,
            val: ImmExpr::Lit(min_norm_val),
            w,
        });
        sink.push(MicroOpRef::BinOp {
            dst: mag,
            op: BinOp::And,
            a: scalar,
            b: mag_mask,
            w,
        });
        sink.push(MicroOpRef::Cmp {
            dst: tiny,
            op: CmpOp::ULt,
            a: mag,
            b: min_norm,
        });
        sink.push(MicroOpRef::BinOp {
            dst: flush_now,
            op: BinOp::And,
            a: tiny,
            b: daz_bit,
            w: ImmExpr::Lit(1),
        });
        sink.push(MicroOpRef::BinOp {
            dst: zeroed,
            op: BinOp::Xor,
            a: scalar,
            b: mag,
            w,
        });
        sink.push(MicroOpRef::Select {
            dst: out,
            cond: flush_now,
            a: zeroed,
            b: scalar,
        });
        self.slot_widths.insert(out, w);
        Some(out)
    }

    fn resolve_daz_fp_bits(
        &mut self,
        slot: u16,
        explicit_w: Option<&ImmExpr>,
        span: Span,
    ) -> Option<i64> {
        let imm = explicit_w
            .copied()
            .or_else(|| self.slot_widths.get(&slot).copied());
        let Some(bits) = imm.as_ref().and_then(fold_const_imm) else {
            self.diagnostics.push(Diagnostic::error(
                span,
                "cannot infer constant IEEE source width (16, 32, or 64) for `daz(...)`",
            ));
            return None;
        };
        Some(bits)
    }

    fn maybe_flush_daz_scalar(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        slot: u16,
        explicit_w: Option<&ImmExpr>,
        daz: Option<&Spanned<String>>,
        span: Span,
    ) -> Option<u16> {
        let Some(daz_reg) = daz else {
            return Some(slot);
        };
        let fp_bits = self.resolve_daz_fp_bits(slot, explicit_w, span)?;
        let daz_bit = self.read_daz_bit(sink, daz_reg, span)?;
        self.emit_daz_flush_with_bit(sink, slot, fp_bits, daz_bit, span)
    }

    fn maybe_flush_daz_pair(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        a: u16,
        b: u16,
        explicit_w: Option<&ImmExpr>,
        daz: Option<&Spanned<String>>,
        span: Span,
    ) -> Option<(u16, u16)> {
        let Some(daz_reg) = daz else {
            return Some((a, b));
        };
        let fp_bits = self.resolve_daz_fp_bits(a, explicit_w, span)?;
        let daz_bit = self.read_daz_bit(sink, daz_reg, span)?;
        let fa = self.emit_daz_flush_with_bit(sink, a, fp_bits, daz_bit, span)?;
        let fb = self.emit_daz_flush_with_bit(sink, b, fp_bits, daz_bit, span)?;
        Some((fa, fb))
    }

    #[allow(clippy::too_many_arguments)]
    fn maybe_flush_daz_triple(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        a: u16,
        b: u16,
        c: u16,
        explicit_w: Option<&ImmExpr>,
        daz: Option<&Spanned<String>>,
        span: Span,
    ) -> Option<(u16, u16, u16)> {
        let Some(daz_reg) = daz else {
            return Some((a, b, c));
        };
        let fp_bits = self.resolve_daz_fp_bits(a, explicit_w, span)?;
        let daz_bit = self.read_daz_bit(sink, daz_reg, span)?;
        let fa = self.emit_daz_flush_with_bit(sink, a, fp_bits, daz_bit, span)?;
        let fb = self.emit_daz_flush_with_bit(sink, b, fp_bits, daz_bit, span)?;
        let fc = self.emit_daz_flush_with_bit(sink, c, fp_bits, daz_bit, span)?;
        Some((fa, fb, fc))
    }

    fn maybe_flush_daz_vector(
        &mut self,
        sink: &mut Vec<MicroOpRef<'static>>,
        vec_slot: u16,
        from: ImmExpr,
        lanes: ImmExpr,
        daz: Option<&Spanned<String>>,
        span: Span,
    ) -> Option<u16> {
        let Some(daz_reg) = daz else {
            return Some(vec_slot);
        };
        let Some(fp_bits) = fold_const_imm(&from) else {
            self.diagnostics.push(Diagnostic::error(
                span,
                "`daz(...)` on vector FP conversions requires a constant `from(...)` element width",
            ));
            return None;
        };
        let daz_bit = self.read_daz_bit(sink, daz_reg, span)?;
        let vec_w = self.slot_widths.get(&vec_slot).copied().unwrap_or_else(|| {
            fold_literal_subtrees(ImmExpr::Mul(leak_imm(from), leak_imm(lanes)))
        });
        let acc = self.reserve(span)?;
        let elem = self.reserve(span)?;
        sink.push(MicroOpRef::Snapshot {
            dst: acc,
            a: vec_slot,
            w: vec_w,
        });
        let mut loop_ops = vec![MicroOpRef::VExtract {
            dst: elem,
            vec: vec_slot,
            lane: ImmExpr::Lane,
            elem_bits: from,
        }];
        let flushed = self.emit_daz_flush_with_bit(&mut loop_ops, elem, fp_bits, daz_bit, span)?;
        loop_ops.push(MicroOpRef::VInsert {
            dst: acc,
            vec: acc,
            elem: flushed,
            lane: ImmExpr::Lane,
        });
        sink.push(MicroOpRef::Unroll {
            count: lanes,
            body: leak_ops(loop_ops),
        });
        self.slot_widths.insert(acc, vec_w);
        Some(acc)
    }

    fn slot_of(&mut self, name: &Spanned<String>) -> Option<u16> {
        let key = self.value_key(name);
        match self.env.get(&key) {
            Some(slot) => Some(*slot),
            None => {
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!("unknown value `{}`", name.node),
                ));
                None
            }
        }
    }

    /// An operand index written as a meta-expression (a literal, a template
    /// value parameter, a set-`for` constant, or arithmetic over them), folded
    /// to the constant `u8` it must reduce to at instantiation.
    fn operand_meta(&mut self, expr: &MetaExpr) -> Option<u8> {
        let value = self.const_meta(expr, "an operand index")?;
        match u8::try_from(value) {
            Ok(operand) => Some(operand),
            Err(_) => {
                self.diagnostics.push(Diagnostic::error(
                    expr.span(),
                    format!("operand index {value} is out of range (expected 0..=255)"),
                ));
                None
            }
        }
    }

    /// Resolve a meta-expression that must fold to a compile-time constant.
    fn const_meta(&mut self, expr: &MetaExpr, what: &str) -> Option<i64> {
        let imm = self.meta(expr)?;
        let folded = fold_const_imm(&imm);
        if folded.is_none() {
            self.diagnostics.push(Diagnostic::error(
                expr.span(),
                format!("{what} must fold to a compile-time constant"),
            ));
        }
        folded
    }

    fn operand(&mut self, operand: &Spanned<i64>) -> Option<u8> {
        match u8::try_from(operand.node) {
            Ok(operand) => Some(operand),
            Err(_) => {
                self.diagnostics.push(Diagnostic::error(
                    operand.span,
                    format!(
                        "operand index {} is out of range (expected 0..=255)",
                        operand.node
                    ),
                ));
                None
            }
        }
    }

    /// The register of `decoded operand N` / `decoded operand TARGET`.
    fn decoded_operand(&mut self, operand: &DecodedOperandRef) -> Option<u8> {
        match operand {
            DecodedOperandRef::Index(index) => {
                let operand = self.operand(index)?;
                if self.hook_target.is_some() && operand == architectura_core::HOOK_TARGET_OPERAND {
                    self.diagnostics.push(Diagnostic::error(
                        index.span,
                        "operand index 255 is reserved for the written register inside a write hook",
                    ));
                    return None;
                }
                Some(operand)
            }
            DecodedOperandRef::HookTarget(name) => {
                if self.hook_target.as_deref() == Some(name.node.as_str()) {
                    return Some(architectura_core::HOOK_TARGET_OPERAND);
                }
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!(
                        "`decoded operand {}` names no register: outside a write hook's `before_write`/`after_write` the operand is an index",
                        name.node
                    ),
                ));
                None
            }
        }
    }

    /// Vector entry-ops currently accept only the `entry` operator.
    fn choice_kind(&mut self, kind: &Spanned<String>) -> Option<ChoiceKind> {
        match kind.node.as_str() {
            "unspecified" => Some(ChoiceKind::Unspecified),
            "constrained_unpredictable" => Some(ChoiceKind::ConstrainedUnpredictable),
            "implementation_defined" => Some(ChoiceKind::ImplementationDefined),
            "environment" => Some(ChoiceKind::Environment),
            "entropy" => Some(ChoiceKind::Entropy),
            "uninitialized" => Some(ChoiceKind::Uninitialized),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    kind.span,
                    format!("unknown choice kind `{other}`; expected unspecified/constrained_unpredictable/implementation_defined/environment/entropy/uninitialized"),
                ));
                None
            }
        }
    }

    fn choice_scope(&mut self, scope: &Spanned<String>) -> Option<ChoiceScope> {
        match scope.node.as_str() {
            "fresh_per_observation" => Some(ChoiceScope::FreshPerObservation),
            "produced_value" => Some(ChoiceScope::ProducedValue),
            "instruction_execution" => Some(ChoiceScope::InstructionExecution),
            "execution_session" => Some(ChoiceScope::ExecutionSession),
            "machine_profile" => Some(ChoiceScope::MachineProfile),
            "externally_supplied" => Some(ChoiceScope::ExternallySupplied),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    scope.span,
                    format!("unknown choice scope `{other}`"),
                ));
                None
            }
        }
    }

    /// Substitute a name-kind parameter (`cmp`, `fp_binop`, `opaque`, …) by its
    /// argument: the innermost fragment frame first, then the template's.
    fn alias(&self, name: &Spanned<String>) -> Spanned<String> {
        self.frames
            .last()
            .and_then(|frame| frame.names.get(&name.node))
            .or_else(|| self.bindings.names.get(name.node.as_str()))
            .cloned()
            .unwrap_or_else(|| name.clone())
    }

    fn signedness(&mut self, signedness: &crate::ast::Signedness) -> Option<bool> {
        use crate::ast::Signedness as S;
        match signedness {
            S::Signed => Some(true),
            S::Unsigned => Some(false),
            S::Param(name) => {
                let resolved = self.alias(name);
                match resolved.node.as_str() {
                    "signed" => Some(true),
                    "unsigned" => Some(false),
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            resolved.span,
                            format!("unknown signedness `{other}`; expected `signed`, `unsigned`, or a `signedness` parameter"),
                        ));
                        None
                    }
                }
            }
        }
    }

    fn cmp_op(&mut self, op: &Spanned<String>) -> Option<CmpOp> {
        let op = &self.alias(op);
        match op.node.as_str() {
            "eq" => Some(CmpOp::Eq),
            "ne" => Some(CmpOp::Ne),
            "ult" => Some(CmpOp::ULt),
            "ule" => Some(CmpOp::ULe),
            "ugt" => Some(CmpOp::UGt),
            "uge" => Some(CmpOp::UGe),
            "slt" => Some(CmpOp::SLt),
            "sle" => Some(CmpOp::SLe),
            "sgt" => Some(CmpOp::SGt),
            "sge" => Some(CmpOp::SGe),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    op.span,
                    format!("unknown comparison `{other}`; expected eq/ne/ult/ule/ugt/uge/slt/sle/sgt/sge"),
                ));
                None
            }
        }
    }

    fn reduce_kind(&mut self, kind: &Spanned<String>) -> Option<ReduceKind> {
        match kind.node.as_str() {
            "add" => Some(ReduceKind::Add),
            "smax" => Some(ReduceKind::SMax),
            "umax" => Some(ReduceKind::UMax),
            "smin" => Some(ReduceKind::SMin),
            "umin" => Some(ReduceKind::UMin),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    kind.span,
                    format!("unknown vector reduction `{other}`; expected add/smax/umax/smin/umin"),
                ));
                None
            }
        }
    }

    fn fp_op(&mut self, op: &Spanned<String>) -> Option<FpOp> {
        let op = &self.alias(op);
        match op.node.as_str() {
            "add" => Some(FpOp::Add),
            "sub" => Some(FpOp::Sub),
            "mul" => Some(FpOp::Mul),
            "div" => Some(FpOp::Div),
            "rem" => Some(FpOp::Rem),
            "min" => Some(FpOp::Min),
            "max" => Some(FpOp::Max),
            "mulx" => Some(FpOp::MulX),
            "minnm" => Some(FpOp::MinNm),
            "maxnm" => Some(FpOp::MaxNm),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    op.span,
                    format!("unknown floating-point operator `{other}`; expected add/sub/mul/div/min/max/mulx/minnm/maxnm"),
                ));
                None
            }
        }
    }

    fn fp_cmp(&mut self, pred: &Spanned<String>) -> Option<FpCmp> {
        match pred.node.as_str() {
            "eq" | "oeq" => Some(FpCmp::Oeq),
            "ne" | "one" => Some(FpCmp::One),
            "lt" | "olt" => Some(FpCmp::Olt),
            "le" | "ole" => Some(FpCmp::Ole),
            "gt" | "ogt" => Some(FpCmp::Ogt),
            "ge" | "oge" => Some(FpCmp::Oge),
            "ord" => Some(FpCmp::Ord),
            "uno" => Some(FpCmp::Uno),
            "ueq" => Some(FpCmp::Ueq),
            "une" => Some(FpCmp::Une),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    pred.span,
                    format!("unknown floating-point comparison predicate `{other}`; expected oeq/one/olt/ole/ogt/oge/ord/uno/ueq/une (ordered aliases eq/ne/lt/le/gt/ge are also accepted)"),
                ));
                None
            }
        }
    }

    fn fp_unop(&mut self, op: &Spanned<String>) -> Option<FpUnOp> {
        let op = &self.alias(op);
        match concrete_fp_unop(&op.node) {
            Some(operation) => Some(operation),
            None => {
                self.diagnostics.push(Diagnostic::error(
                    op.span,
                    format!(
                        "unknown floating-point unary operator `{}`; expected sqrt/neg/abs/round/round_<mode>/sin/cos/tan/exp2m1",
                        op.node
                    ),
                ));
                None
            }
        }
    }

    fn flag(&mut self, flag: &Spanned<String>) -> Option<Flag> {
        match flag.node.as_str() {
            "carry" => Some(Flag::Carry),
            "zero" => Some(Flag::Zero),
            "sign" => Some(Flag::Sign),
            "overflow" => Some(Flag::Overflow),
            "parity" => Some(Flag::Parity),
            "aux_carry" => Some(Flag::AuxCarry),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    flag.span,
                    format!(
                        "unknown flag `{other}`; expected carry/zero/sign/overflow/parity/aux_carry"
                    ),
                ));
                None
            }
        }
    }

    fn lower_round_source(&mut self, source: &RoundSource) -> Option<RoundSrc> {
        Some(match source {
            RoundSource::Static { mode, .. } => RoundSrc::Static(match mode.node {
                RoundMode::Dynamic => architectura_core::RoundMode::Dynamic,
                RoundMode::NearestAway => architectura_core::RoundMode::NearestAway,
                RoundMode::Nearest => architectura_core::RoundMode::Nearest,
                RoundMode::Zero => architectura_core::RoundMode::Zero,
                RoundMode::Up => architectura_core::RoundMode::Up,
                RoundMode::Down => architectura_core::RoundMode::Down,
                RoundMode::Odd => architectura_core::RoundMode::Odd,
            }),
            RoundSource::StaticParam { name, .. } => {
                let resolved = self.alias(name);
                let Some(mode) = core_round_mode(&resolved.node) else {
                    self.diagnostics.push(Diagnostic::error(
                        resolved.span,
                        format!(
                            "unknown static rounding mode `{}`; expected dynamic/nearest_away/nearest/zero/up/down/odd or a `round` parameter",
                            resolved.node
                        ),
                    ));
                    return None;
                };
                RoundSrc::Static(mode)
            }
            RoundSource::Operand { operand, .. } => RoundSrc::Operand(self.operand(operand)?),
            RoundSource::Embedded { .. } => RoundSrc::Embedded,
            RoundSource::EmbeddedWithControlReg { register, .. } => {
                match self.register(register)? {
                    RegRef::Named(register) => RoundSrc::EmbeddedWithControlReg(register),
                    RegRef::Indexed { .. } | RegRef::StackPointer | _ => {
                        self.diagnostics.push(Diagnostic::error(
                            register.span,
                            "a rounding control source must name a direct architectural register",
                        ));
                        return None;
                    }
                }
            }
            RoundSource::ControlReg { register, .. } => match self.register(register)? {
                RegRef::Named(register) => RoundSrc::ControlReg(register),
                RegRef::Indexed { .. } | RegRef::StackPointer | _ => {
                    self.diagnostics.push(Diagnostic::error(
                        register.span,
                        "a rounding control source must name a direct architectural register",
                    ));
                    return None;
                }
            },
        })
    }

    /// Resolve `NAME` or a register-bank element `NAME[INDEX]`.
    #[allow(clippy::too_many_lines)]
    fn register_ref(
        &mut self,
        register: &Spanned<String>,
        index: Option<&crate::ast::RegIndexAst>,
    ) -> Option<RegAccess> {
        let Some(index) = index else {
            return self.register(register).map(RegAccess::Reg);
        };
        if let crate::ast::RegIndexAst::Operand {
            operand,
            from,
            count,
            xor,
            span,
        } = index
        {
            let RegRef::Named(base) = self.register(register)? else {
                self.diagnostics.push(Diagnostic::error(
                    register.span,
                    format!(
                        "`{}` is not a named register and cannot be rebased onto",
                        register.node
                    ),
                ));
                return None;
            };
            let operand = self.operand_meta(operand)?;
            let from = self.const_meta(from, "a rebased register's first cid")?;
            let count = self.const_meta(count, "a rebased register count")?;
            let xor = match xor {
                Some(xor) => self.const_meta(xor, "a rebased register xor")?,
                None => 0,
            };
            let (Ok(from_cid), Ok(count), Ok(xor)) = (
                u32::try_from(from),
                u16::try_from(count),
                u16::try_from(xor),
            ) else {
                self.diagnostics.push(Diagnostic::error(
                    *span,
                    "rebased register `from` must fit u32, `count` and `xor` u16",
                ));
                return None;
            };
            return Some(RegAccess::Reg(RegRef::RebasedOperand {
                operand,
                base,
                from_cid,
                count,
                xor,
            }));
        }
        let RegRef::Named(base) = self.register(register)? else {
            self.diagnostics.push(Diagnostic::error(
                register.span,
                format!(
                    "`{}` is not a named register bank and cannot be indexed",
                    register.node
                ),
            ));
            return None;
        };
        let bank_name = self
            .frames
            .last()
            .and_then(|frame| frame.registers.get(&register.node))
            .map_or(register.node.as_str(), |name| name.node.as_str())
            .to_owned();
        let declared = self.ctx.register_counts.get(bank_name.as_str()).copied();
        let crate::ast::RegIndexAst::Expr { index, count, span } = index else {
            unreachable!("the rebased form returned above");
        };
        let count = match (declared, count) {
            (declared, None) => declared,
            (declared, Some(explicit)) => {
                let value = self.const_meta(explicit, "a register-bank count")?;
                let Some(value) = u16::try_from(value).ok().filter(|value| *value > 0) else {
                    self.diagnostics.push(Diagnostic::error(
                        explicit.span(),
                        format!("register bank count {value} must be in 1..=65535"),
                    ));
                    return None;
                };
                if declared.is_some_and(|declared: u16| declared != value) {
                    self.diagnostics.push(Diagnostic::error(
                        explicit.span(),
                        format!(
                            "bank count {value} contradicts `count {}` on register `{bank_name}`",
                            declared.unwrap_or_default()
                        ),
                    ));
                    return None;
                }
                Some(value)
            }
        };
        let dynamic = match self.meta_value_name(index) {
            Some(name) => {
                let key = self.try_value_key(&name);
                key.is_some_and(|key| self.env.contains_key(&key))
                    .then_some(name)
            }
            None => None,
        };
        if let Some(name) = dynamic {
            let Some(count) = count else {
                self.diagnostics.push(Diagnostic::error(
                    *span,
                    format!(
                        "a dynamic index into `{}` needs the bank size: declare `count N` or write `{}[{}; N]`",
                        register.node, register.node, name.node
                    ),
                ));
                return None;
            };
            let slot = self.slot_of(&name)?;
            let index_bits = match self.slot_widths.get(&slot) {
                Some(ImmExpr::Lit(bits)) => u16::try_from(*bits).ok(),
                _ => None,
            };
            let Some(index_bits) = index_bits else {
                self.diagnostics.push(Diagnostic::error(
                    name.span,
                    format!(
                        "cannot infer the literal width of index `{}`; bind it with an explicit literal width (e.g. `let {} = zext(x) : bits<8>;`)",
                        name.node, name.node
                    ),
                ));
                return None;
            };
            return Some(RegAccess::Reg(RegRef::Indexed {
                base,
                index: slot,
                count,
                index_bits,
            }));
        }
        // A meta index that folds to a constant names one register statically;
        // otherwise (a lane, an encoding field, an operand leaf) the member is
        // resolved per instruction.
        let offset = self.meta(index)?;
        let Some(k) = fold_const_imm(&offset) else {
            let Some(count) = count else {
                self.diagnostics.push(Diagnostic::error(
                    *span,
                    format!(
                        "a computed index into `{}` needs the bank size: declare `count N` or write `{}[I; N]`",
                        register.node, register.node
                    ),
                ));
                return None;
            };
            if base
                .cid
                .checked_add(u32::from(count.saturating_sub(1)))
                .is_none()
            {
                self.diagnostics.push(Diagnostic::error(
                    *span,
                    format!(
                        "register bank `{}` overflows the register id space",
                        register.node
                    ),
                ));
                return None;
            }
            return Some(RegAccess::Computed {
                base,
                offset,
                count,
            });
        };
        let in_range = k >= 0 && count.is_none_or(|count| k < i64::from(count));
        let cid = u32::try_from(k)
            .ok()
            .filter(|_| in_range)
            .and_then(|k| base.cid.checked_add(k));
        let Some(cid) = cid else {
            self.diagnostics.push(Diagnostic::error(
                index.span(),
                match count {
                    Some(count) => format!(
                        "register-bank index {k} is out of range for `{}` (count {count})",
                        register.node
                    ),
                    None => format!("register-bank index {k} is out of range"),
                },
            ));
            return None;
        };
        Some(RegAccess::Reg(RegRef::Named(RegisterId { cid, ..base })))
    }

    fn register(&mut self, register: &Spanned<String>) -> Option<RegRef> {
        let substituted = self
            .frames
            .last()
            .and_then(|frame| frame.registers.get(&register.node))
            .cloned();
        let register = substituted.as_ref().unwrap_or(register);
        if register.node == "stack_pointer" {
            return Some(RegRef::StackPointer);
        }
        // A compile-time environment entry (real architecture ids) takes
        // precedence over a source `register` declaration.
        if let Some(id) = self.ctx.registers.get(&register.node).or_else(|| {
            self.ctx
                .source_registers
                .get(register.node.as_str())
                .copied()
        }) {
            if self.evm_stack.is_some() {
                // The parser reserves the literal name EVM_SP for the generated
                // prologue/commit. A body must not evade that via a register alias.
                const SP: RegisterId = RegisterId::physical(4094, 6);
                const MSIZE: RegisterId = RegisterId::physical(4093, 6);
                let error = match register.node.as_str() {
                    "EVM_SP" if id != SP => {
                        Some("`stack evm` requires EVM_SP = physical 4094 arch 6")
                    }
                    "EVM_SP" => None,
                    _ if id.at_offset(0) == SP => Some("stack body register aliases EVM_SP"),
                    "EVM_MSIZE" if id != MSIZE => {
                        Some("`stack evm` requires EVM_MSIZE = physical 4093 arch 6")
                    }
                    _ => None,
                };
                if let Some(error) = error {
                    self.diagnostics
                        .push(Diagnostic::error(register.span, error));
                    return None;
                }
            }
            return Some(RegRef::Named(id));
        }
        self.diagnostics.push(Diagnostic::error(
            register.span,
            format!(
                "unknown register `{}`; declare it (`register {} = physical <cid>;`), bind it in the compile-time register environment, or use `stack_pointer`",
                register.node, register.node
            ),
        ));
        None
    }

    /// Resolve a declared fault name to a leaked `'static` fault kind.
    fn fault_kind(&mut self, name: &Spanned<String>) -> Option<FaultKindRef<'static>> {
        let substituted = self
            .frames
            .last()
            .and_then(|frame| frame.faults.get(&name.node))
            .cloned();
        let name = substituted.as_ref().unwrap_or(name);
        let Some(decl) = self.ctx.faults.get(name.node.as_str()) else {
            self.diagnostics.push(Diagnostic::error(
                name.span,
                format!("unknown fault `{}`; declare it with `fault {} = \"...\" trigger ... class ...;`", name.node, name.node),
            ));
            return None;
        };
        let trigger = match fault_trigger(&decl.trigger.node) {
            Some(trigger) => trigger,
            None => {
                self.diagnostics.push(Diagnostic::error(
                    decl.trigger.span,
                    format!("unknown fault trigger `{}`", decl.trigger.node),
                ));
                return None;
            }
        };
        let class = match fault_class(&decl.class.node) {
            Some(class) => class,
            None => {
                self.diagnostics.push(Diagnostic::error(
                    decl.class.span,
                    format!("unknown fault class `{}`", decl.class.node),
                ));
                return None;
            }
        };
        if self.evm_stack.is_some() {
            for (symbol, mnemonic) in [
                ("EVM_STACK_UNDERFLOW", "evm.stack_underflow"),
                ("EVM_STACK_OVERFLOW", "evm.stack_overflow"),
            ] {
                if name.node == symbol {
                    if decl.mnemonic.node != mnemonic
                        || trigger != FaultTrigger::Software
                        || class != FaultClass::Trap
                    {
                        self.diagnostics.push(Diagnostic::error(
                            decl.mnemonic.span,
                            format!(
                                "`stack evm` requires {symbol} = {mnemonic:?} trigger software class trap"
                            ),
                        ));
                        return None;
                    }
                } else if decl.mnemonic.node == mnemonic {
                    self.diagnostics.push(Diagnostic::error(
                        name.span,
                        format!("stack body fault `{}` aliases {symbol}", name.node),
                    ));
                    return None;
                }
            }
        }
        let mnemonic: &'static str = Box::leak(decl.mnemonic.node.clone().into_boxed_str());
        Some(FaultKindRef::new(mnemonic, trigger, class))
    }

    fn resolve_op(&mut self, op: &Spanned<String>) -> Option<ResolvedOp> {
        if let Some(resolved) = self
            .frames
            .last()
            .and_then(|frame| frame.ops.get(op.node.as_str()))
        {
            return Some(*resolved);
        }
        if let Some(resolved) = self.bindings.ops.get(op.node.as_str()) {
            return Some(*resolved);
        }
        if let Some(operation) = concrete_binop(&op.node) {
            return Some(ResolvedOp::Bin(operation));
        }
        if let Some(operation) = concrete_unop(&op.node) {
            return Some(ResolvedOp::Un(operation));
        }
        self.diagnostics.push(Diagnostic::error(
            op.span,
            format!("unknown operator `{}`", op.node),
        ));
        None
    }

    fn resolve_pred(&mut self, predicate: &PredExpr) -> Option<BuildPred> {
        match predicate {
            PredExpr::Entry(field) => match field.node.as_str() {
                "has_narrow" => Some(BuildPred::EntryHasNarrow),
                "is_extend" => Some(BuildPred::EntryIsExtend),
                "carry_in" => Some(BuildPred::EntryCarryIn),
                other => {
                    self.diagnostics.push(Diagnostic::error(
                        field.span,
                        format!("unknown entry predicate `entry.{other}`; expected `has_narrow`, `is_extend`, or `carry_in`"),
                    ));
                    None
                }
            },
            PredExpr::Flag(name) => match flag_pred(&name.node) {
                Some(pred) => Some(pred),
                None => {
                    self.diagnostics.push(Diagnostic::error(
                        name.span,
                        format!("unknown static predicate `{}`", name.node),
                    ));
                    None
                }
            },
            PredExpr::OperandCountGe(count) => match u8::try_from(count.node) {
                Ok(n) => Some(BuildPred::OperandCountGe(n)),
                Err(_) => {
                    self.diagnostics.push(Diagnostic::error(
                        count.span,
                        format!(
                            "operand count {} is out of range (expected 0..=255)",
                            count.node
                        ),
                    ));
                    None
                }
            },
            PredExpr::OperandIsImmediate(operand) => self
                .predicate_operand_index(operand)
                .map(BuildPred::OperandIsImmediate),
            PredExpr::OperandIsMemory(operand) => self
                .predicate_operand_index(operand)
                .map(BuildPred::OperandIsMemory),
            PredExpr::OperandIsRegister(operand) => self
                .predicate_operand_index(operand)
                .map(BuildPred::OperandIsRegister),
            PredExpr::OperandIsSystemRegister(operand) => self
                .predicate_operand_index(operand)
                .map(BuildPred::OperandIsSystemRegister),
            PredExpr::OperandImmBit { operand, bit } => {
                let op = self.operand_meta(operand)?;
                let bit = match u16::try_from(bit.node) {
                    Ok(bit) => bit,
                    Err(_) => {
                        self.diagnostics.push(Diagnostic::error(
                            bit.span,
                            format!(
                                "immediate bit index {} is out of range (expected 0..=65535)",
                                bit.node
                            ),
                        ));
                        return None;
                    }
                };
                Some(BuildPred::OperandImmBit { op, bit })
            }
            PredExpr::ElemBitsEq(width) => match u16::try_from(width.node) {
                Ok(width) => Some(BuildPred::ElemBitsEq(width)),
                Err(_) => {
                    self.diagnostics.push(Diagnostic::error(
                        width.span,
                        format!(
                            "element width {} is out of range (expected 0..=65535)",
                            width.node
                        ),
                    ));
                    None
                }
            },
            PredExpr::DstWidthEq(width) => match u16::try_from(width.node) {
                Ok(width) => Some(BuildPred::DstWidthEq(width)),
                Err(_) => {
                    self.diagnostics.push(Diagnostic::error(
                        width.span,
                        format!(
                            "destination width {} is out of range (expected 0..=65535)",
                            width.node
                        ),
                    ));
                    None
                }
            },
            PredExpr::OperandWidthGe { operand, width } => {
                let op = self.predicate_operand_index(operand)?;
                let n = match u16::try_from(width.node) {
                    Ok(width) => width,
                    Err(_) => {
                        self.diagnostics.push(Diagnostic::error(
                            width.span,
                            format!(
                                "operand width {} is out of range (expected 0..=65535)",
                                width.node
                            ),
                        ));
                        return None;
                    }
                };
                Some(BuildPred::OperandWidthGe { op, n })
            }
            PredExpr::LaneEven => Some(BuildPred::LaneEven),
            PredExpr::OperandHasLane(operand) => self
                .predicate_operand_index(operand)
                .map(BuildPred::OperandHasLane),
            PredExpr::OperandImmZero(operand) => self
                .predicate_operand_index(operand)
                .map(BuildPred::OperandImmZero),
            PredExpr::PredicateIs(cond) => Some(BuildPred::PredicateIs(cond.node)),
            PredExpr::OperandRegisterIs { operand, register }
            | PredExpr::MemoryBaseIs { operand, register } => {
                let op = self.predicate_operand_index(operand)?;
                let RegRef::Named(id) = self.register(register)? else {
                    self.diagnostics.push(Diagnostic::error(
                        register.span,
                        "register predicate needs a directly named register",
                    ));
                    return None;
                };
                Some(if matches!(predicate, PredExpr::MemoryBaseIs { .. }) {
                    BuildPred::MemoryBaseIs { op, id }
                } else {
                    BuildPred::OperandRegisterIs { op, id }
                })
            }
            PredExpr::OperandRegisterInRange {
                operand,
                register,
                count,
            } => {
                let op = self.predicate_operand_index(operand)?;
                let RegRef::Named(first) = self.register(register)? else {
                    self.diagnostics.push(Diagnostic::error(
                        register.span,
                        "register range needs a directly named register",
                    ));
                    return None;
                };
                let Ok(count_value) = u32::try_from(count.node) else {
                    self.diagnostics
                        .push(Diagnostic::error(count.span, "register count must fit u32"));
                    return None;
                };
                Some(BuildPred::OperandRegisterInRange {
                    op,
                    first,
                    count: count_value,
                })
            }
            PredExpr::WritebackOverlapsRegister { register, memory } => {
                Some(BuildPred::WritebackOverlapsRegister {
                    register: self.predicate_operand_index(register)?,
                    memory: self.predicate_operand_index(memory)?,
                })
            }
            PredExpr::OperandRegisterShift { operand, kind } => {
                use architectura_core::RegisterShiftKind as K;
                let op = self.predicate_operand_index(operand)?;
                let kind = match kind.node.as_str() {
                    "lsl" => K::Lsl,
                    "lsr" => K::Lsr,
                    "asr" => K::Asr,
                    "ror" => K::Ror,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            kind.span,
                            format!("unknown register shift `{other}`; expected lsl/lsr/asr/ror"),
                        ));
                        return None;
                    }
                };
                Some(BuildPred::OperandRegisterShiftIs { op, kind })
            }
            PredExpr::OperandRegisterExtend { operand, kind } => {
                use architectura_core::RegisterExtendKind as K;
                let op = self.predicate_operand_index(operand)?;
                let kind = match kind.node.as_str() {
                    "uxtb" => K::Uxtb,
                    "uxth" => K::Uxth,
                    "uxtw" => K::Uxtw,
                    "uxtx" => K::Uxtx,
                    "sxtb" => K::Sxtb,
                    "sxth" => K::Sxth,
                    "sxtw" => K::Sxtw,
                    "sxtx" => K::Sxtx,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            kind.span,
                            format!("unknown register extend `{other}`; expected uxtb/uxth/uxtw/uxtx/sxtb/sxth/sxtw/sxtx"),
                        ));
                        return None;
                    }
                };
                Some(BuildPred::OperandRegisterExtendIs { op, kind })
            }
            PredExpr::OperandHasWriteback(operand) => Some(BuildPred::OperandHasWriteback(
                self.predicate_operand_index(operand)?,
            )),
            PredExpr::OperandsSameRegister { left, right } => {
                Some(BuildPred::OperandsSameRegister {
                    left: self.predicate_operand_index(left)?,
                    right: self.predicate_operand_index(right)?,
                })
            }
            PredExpr::Meta(_) => {
                unreachable!("a meta `static if` is resolved before lowering a `StaticIf`")
            }
        }
    }

    fn predicate_operand_index(&mut self, operand: &Spanned<i64>) -> Option<u8> {
        match u8::try_from(operand.node) {
            Ok(index) => Some(index),
            Err(_) => {
                self.diagnostics.push(Diagnostic::error(
                    operand.span,
                    format!(
                        "operand index {} is out of range (expected 0..=255)",
                        operand.node
                    ),
                ));
                None
            }
        }
    }

    /// Resolve an emit-time meta expression to an `architectura_core::ImmExpr`.
    fn meta(&mut self, expr: &MetaExpr) -> Option<ImmExpr> {
        match expr {
            MetaExpr::Lit(value) => Some(ImmExpr::Lit(value.node)),
            MetaExpr::Name(name) => {
                if let Some(frame) = self.frames.last()
                    && let Some(value) = frame.metas.get(name.node.as_str())
                {
                    let deeper = self.loop_vars.len().saturating_sub(frame.loop_depth);
                    return match shift_lanes(*value, deeper) {
                        Some(value) => Some(value),
                        None => {
                            self.diagnostics.push(Diagnostic::error(
                                    name.span,
                                    format!(
                                        "fragment argument `{}` names a loop lane nested more than 255 loops out",
                                        name.node
                                    ),
                                ));
                            None
                        }
                    };
                }
                if let Some(position) = self
                    .loop_vars
                    .iter()
                    .rposition(|(loop_var, _)| loop_var == &name.node)
                {
                    let out = self.loop_vars.len() - 1 - position;
                    let lane_expr = if out == 0 {
                        ImmExpr::Lane
                    } else {
                        match u8::try_from(out) {
                            Ok(depth) => ImmExpr::OuterLane(depth),
                            Err(_) => {
                                self.diagnostics.push(Diagnostic::error(
                                    name.span,
                                    format!(
                                        "`static for` variable `{}` is more than 255 loops out",
                                        name.node
                                    ),
                                ));
                                return None;
                            }
                        }
                    };
                    if let Some(start_offset) = self.loop_vars[position].1 {
                        let shift_by = self.loop_vars.len() - position;
                        let Some(shifted_start) = shift_lanes(start_offset, shift_by) else {
                            self.diagnostics.push(Diagnostic::error(
                                name.span,
                                format!(
                                    "`static for` start offset for `{}` nests more than 255 loops deep",
                                    name.node
                                ),
                            ));
                            return None;
                        };
                        return Some(fold_literal_subtrees(ImmExpr::Add(
                            leak_imm(shifted_start),
                            leak_imm(lane_expr),
                        )));
                    }
                    return Some(lane_expr);
                }
                if let Some(value) = self.meta_consts.get(name.node.as_str()) {
                    return Some(ImmExpr::Lit(*value));
                }
                if let Some(value) = self.bindings.widths.get(name.node.as_str()) {
                    return Some(ImmExpr::Lit(*value));
                }
                match builtin_leaf(&name.node) {
                    Some(expr) => Some(expr),
                    None => {
                        self.diagnostics.push(Diagnostic::error(
                            name.span,
                            format!("unknown width or builtin `{}`", name.node),
                        ));
                        None
                    }
                }
            }
            MetaExpr::Call(name, args, span) => self.meta_call(name, args, *span),
        }
    }

    fn meta_call(
        &mut self,
        name: &Spanned<String>,
        args: &[MetaExpr],
        span: Span,
    ) -> Option<ImmExpr> {
        // Operand-indexed builtins take one operand index that folds to a
        // constant (a literal, a template value parameter, arithmetic, …).
        if let Some(build) = operand_index_builtin(&name.node) {
            let [index] = args else {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!("`{}` takes one operand index", name.node),
                ));
                return None;
            };
            if let Some(effect) = self.evm_stack
                && !matches!((effect, index), (OperandStackEffect::Apply { pops, pushes }, MetaExpr::Lit(i))
                    if i.node >= i64::from(pops) + i64::from(pushes))
            {
                self.diagnostics.push(Diagnostic::error(
                    index.span(),
                    "stack body operand metadata requires a literal trailing decoder operand",
                ));
                return None;
            }
            let index = self.operand_meta(index)?;
            return Some(build(index));
        }

        // `table_at(TABLE, k)` / `TABLE[k]`: a compile-time table element.
        if name.node == "table_at" {
            let [MetaExpr::Name(table), index] = args else {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    "`table_at` takes a table name and an index",
                ));
                return None;
            };
            let Some(user) = self.ctx.tables.get(table.node.as_str()).copied() else {
                self.diagnostics.push(Diagnostic::error(
                    table.span,
                    format!("unknown table `{}`", table.node),
                ));
                return None;
            };
            let k = self.const_meta(index, "a table index")?;
            let Some(value) = usize::try_from(k)
                .ok()
                .and_then(|k| user.decl.values.get(k))
            else {
                self.diagnostics.push(Diagnostic::error(
                    index.span(),
                    format!(
                        "index {k} is out of range for table `{}` (length {})",
                        table.node,
                        user.decl.values.len()
                    ),
                ));
                return None;
            };
            return Some(ImmExpr::Lit(value.node));
        }
        // `lit(expr)`: fold every all-literal subtree of `expr` to a literal.
        if name.node == "lit" {
            let [arg] = args else {
                self.diagnostics
                    .push(Diagnostic::error(span, "`lit` takes one argument"));
                return None;
            };
            let inner = self.meta(arg)?;
            return Some(fold_literal_subtrees(inner));
        }
        if name.node == "range" {
            self.diagnostics.push(Diagnostic::error(
                span,
                "`A .. B` is only valid as a member of a `static for` set",
            ));
            return None;
        }

        // Unary expression builtins.
        if name.node == "mask" {
            let [arg] = args else {
                self.diagnostics
                    .push(Diagnostic::error(span, "`mask` takes one argument"));
                return None;
            };
            let inner = self.meta(arg)?;
            return Some(ImmExpr::Mask(leak_imm(inner)));
        }
        if name.node == "bitnot" {
            let [arg] = args else {
                self.diagnostics
                    .push(Diagnostic::error(span, "`bitnot` takes one argument"));
                return None;
            };
            let inner = self.meta(arg)?;
            if let Some(val) = fold_const_imm(&inner) {
                return Some(ImmExpr::Lit(!val));
            }
            return Some(ImmExpr::Xor(leak_imm(ImmExpr::Lit(-1)), leak_imm(inner)));
        }
        if name.node == "or" {
            let [a, b] = args else {
                self.diagnostics
                    .push(Diagnostic::error(span, "`or` takes two arguments"));
                return None;
            };
            let a = self.meta(a)?;
            let b = self.meta(b)?;
            if let (Some(va), Some(vb)) = (fold_const_imm(&a), fold_const_imm(&b)) {
                return Some(ImmExpr::Lit(va | vb));
            }
            let na = ImmExpr::Xor(leak_imm(ImmExpr::Lit(-1)), leak_imm(a));
            let nb = ImmExpr::Xor(leak_imm(ImmExpr::Lit(-1)), leak_imm(b));
            return Some(ImmExpr::Xor(
                leak_imm(ImmExpr::Lit(-1)),
                leak_imm(ImmExpr::And(leak_imm(na), leak_imm(nb))),
            ));
        }

        // Compile-time comparisons: `eq(a, b)` … `ge(a, b)` are `1` or `0`
        // (signed). Both sides must fold to constants; there is no symbolic
        // comparison expression.
        if let Some(compare) = meta_comparison(&name.node) {
            let [a, b] = args else {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!("`{}` takes two arguments", name.node),
                ));
                return None;
            };
            let what = format!("an argument of `{}`", name.node);
            let a = self.const_meta(a, &what);
            let b = self.const_meta(b, &what);
            return Some(ImmExpr::Lit(i64::from(compare(a?, b?))));
        }

        // Binary arithmetic builtins.
        if let Some(build) = binary_expr_builtin(&name.node) {
            let [a, b] = args else {
                self.diagnostics.push(Diagnostic::error(
                    span,
                    format!("`{}` takes two arguments", name.node),
                ));
                return None;
            };
            let a = self.meta(a)?;
            let b = self.meta(b)?;
            return Some(build(leak_imm(a), leak_imm(b)));
        }

        self.diagnostics.push(Diagnostic::error(
            name.span,
            format!("unknown meta builtin `{}`", name.node),
        ));
        None
    }
}

/// The conceptual status flags in the order a `flags` block commits them:
/// result-derived first (ZF, SF, PF), then the operand-family flags (CF, OF, AF).
/// This is [`architectura_core::Ctx::emit_flags`]'s order, so a canonically recognized
/// block and a general expansion of the same recipe agree op-for-op.
const FLAG_COMMIT_ORDER: [Flag; 6] = [
    Flag::Zero,
    Flag::Sign,
    Flag::Parity,
    Flag::Carry,
    Flag::Overflow,
    Flag::AuxCarry,
];

/// [`FLAG_COMMIT_ORDER`] without the carry, for the recipes that preserve it.
const FLAG_COMMIT_ORDER_NO_CARRY: [Flag; 5] = [
    Flag::Zero,
    Flag::Sign,
    Flag::Parity,
    Flag::Overflow,
    Flag::AuxCarry,
];

/// A structured invocation can fault before commit, but cannot alias SP or
/// the stack, nor replace the enclosing program's control transfer. Unknown
/// address spaces (including future vendor IDs) carry no disjointness proof.
fn evm_stack_safe_opaque(spec: &OpaqueIntrinsicSpec) -> bool {
    use architectura_core::{
        AddrSpace, MemoryEventKind, OpaqueAddressSpace, OpaqueControlBehavior, OpaqueMemoryBehavior,
    };

    spec.registers.is_empty()
        && spec.control == OpaqueControlBehavior::FallThrough
        && match &spec.memory {
            OpaqueMemoryBehavior::None => true,
            OpaqueMemoryBehavior::Events(events) => events.iter().all(|event| {
                event.kind != MemoryEventKind::Opaque
                    && matches!(
                        event.address_space,
                        OpaqueAddressSpace::Exact(
                            AddrSpace::Data | AddrSpace::Code | AddrSpace::Vendor(1..=5)
                        )
                    )
            }),
            _ => false,
        }
}

/// One `flags` arm after group and `rest` expansion: exactly one flag.
/// Every name a fragment body binds with `let`, including inside nested
/// `static if`/`static for`/`when` blocks. Used to reject a splice that would
/// overwrite a caller's binding.
/// Every `@slot(n)` appearing anywhere in a body, including inside the
/// fragments it expands. Collected before lowering so unpinned bindings can
/// skip these indices instead of claiming one and making the pin unsatisfiable.
fn collect_pinned_slots<'a>(
    stmts: &'a [Stmt],
    ctx: &LowerCtx<'a>,
) -> std::collections::BTreeSet<u16> {
    let mut out = std::collections::BTreeSet::new();
    // A fragment that (directly or not) expands itself would not terminate; the
    // visited set makes this walk total without duplicating the cycle check the
    // expansion itself performs.
    let mut visiting: Vec<&'a str> = Vec::new();
    fn walk<'a>(
        stmts: &'a [Stmt],
        ctx: &LowerCtx<'a>,
        visiting: &mut Vec<&'a str>,
        out: &mut std::collections::BTreeSet<u16>,
    ) {
        for statement in stmts {
            match statement {
                Stmt::Let(binding) => {
                    for pin in binding
                        .slot
                        .iter()
                        .chain(binding.value.status_binding().and_then(|s| s.slot.as_ref()))
                    {
                        if let Ok(slot) = u16::try_from(pin.node) {
                            out.insert(slot);
                        }
                    }
                }
                Stmt::StaticIf(static_if) => {
                    walk(&static_if.then_body, ctx, visiting, out);
                    walk(&static_if.else_body, ctx, visiting, out);
                }
                Stmt::StaticFor(static_for) => walk(&static_for.body, ctx, visiting, out),
                Stmt::When(when) => walk(&when.body, ctx, visiting, out),
                Stmt::Phase(phase) => walk(&phase.body, ctx, visiting, out),
                Stmt::SelectArm { body, .. } => walk(body, ctx, visiting, out),
                Stmt::Expand(expand) => {
                    let name = expand.name.node.as_str();
                    for pin in expand.outputs.iter().filter_map(|(_, pin)| pin.as_ref()) {
                        if let Ok(slot) = u16::try_from(pin.node) {
                            out.insert(slot);
                        }
                    }
                    if let Some(fragment) = ctx.fragments.get(name)
                        && !visiting.contains(&name)
                    {
                        visiting.push(name);
                        walk(&fragment.body, ctx, visiting, out);
                        visiting.pop();
                    }
                }
                Stmt::OpaqueIntrinsic(invocation) => {
                    for pin in invocation.destination_slots.iter().flatten() {
                        if let Ok(slot) = u16::try_from(pin.node) {
                            out.insert(slot);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    walk(stmts, ctx, &mut visiting, &mut out);
    out
}

fn fragment_bindings(stmts: &[Stmt]) -> Vec<&Spanned<String>> {
    let mut out = Vec::new();
    fn walk<'a>(stmts: &'a [Stmt], out: &mut Vec<&'a Spanned<String>>) {
        for statement in stmts {
            match statement {
                Stmt::Let(binding) => out.push(&binding.name),
                Stmt::StaticIf(static_if) => {
                    walk(&static_if.then_body, out);
                    walk(&static_if.else_body, out);
                }
                Stmt::StaticFor(static_for) => walk(&static_for.body, out),
                Stmt::When(when) => walk(&when.body, out),
                Stmt::SelectArm { body, .. } => walk(body, out),
                _ => {}
            }
        }
    }
    walk(stmts, &mut out);
    out
}

struct ResolvedFlagArm<'stmt> {
    flag: Flag,
    value: &'stmt FlagExpr,
    guard: Option<&'stmt Spanned<String>>,
    span: Span,
}

/// The lowered form of a flag expression.
#[derive(Clone, Copy)]
enum FlagBit {
    /// A one-bit value slot.
    Slot(u16),
    /// The flag's architectural prior value, not yet materialized.
    Preserve,
}

/// The flags the shared engine writes for one [`ArithKind`], matching
/// `architectura_core::Ctx::emit_flags`. `Other` writes nothing.
fn arith_kind_flags(kind: ArithKind) -> &'static [Flag] {
    match kind {
        ArithKind::Other => &[],
        ArithKind::Logic
        | ArithKind::Add
        | ArithKind::Sub
        | ArithKind::AddCarry
        | ArithKind::SubBorrow => &FLAG_COMMIT_ORDER,
        // CF is preserved, so the recipe does not write it. That is what makes
        // the accompanying bare `carry <- preserve` the absence of an effect
        // again, rather than a write-back of a hoisted prior value.
        ArithKind::AddKeepCarry | ArithKind::SubKeepCarry => &FLAG_COMMIT_ORDER_NO_CARRY,
    }
}

fn arith_kind_name(kind: ArithKind) -> &'static str {
    match kind {
        ArithKind::Add => "add",
        ArithKind::Sub => "sub",
        ArithKind::AddKeepCarry => "add-keep-carry",
        ArithKind::SubKeepCarry => "sub-keep-carry",
        ArithKind::AddCarry => "adc",
        ArithKind::SubBorrow => "sbb",
        ArithKind::Logic => "logic",
        ArithKind::Other => "other",
    }
}

/// A group or `rest` arm whose value names a flag-engine recipe (`status <- logic;`)
/// rather than a per-flag expression.
fn recipe_of(arm: &FlagArm) -> Option<ArithKind> {
    match (&arm.target, &arm.value) {
        (
            FlagArmTarget::Group(_) | FlagArmTarget::Rest(_),
            FlagExpr::Value(name) | FlagExpr::Derived(name),
        ) => concrete_arith_kind(&name.node),
        _ => None,
    }
}

/// Upgrade an `add`/`sub` recipe to its carry-preserving form when the same
/// block also says `carry <- preserve` unguarded.
///
/// `INC`/`DEC` are exactly `status <- add; carry <- preserve;`. Left as plain
/// `add`, the shared engine writes a carry-out that the bare `preserve` then has
/// to undo by hoisting the architectural prior CF and writing it back — correct
/// architecturally, but it publishes a carry DEPENDENCY the instruction does not
/// have, so every consumer tracking flag liveness sees `INC` reading CF. Naming
/// the preservation in the recipe means the engine never writes CF, and the
/// accompanying `preserve` is the absence of an effect again.
fn carry_preserving(kind: ArithKind, block: &FlagsStmt) -> ArithKind {
    let preserved = block.arms.iter().any(|arm| {
        arm.guard.is_none()
            && matches!(&arm.target, FlagArmTarget::Flag(name) if name.node == "carry")
            && matches!(arm.value, FlagExpr::Preserve(_))
    });
    match (kind, preserved) {
        (ArithKind::Add, true) => ArithKind::AddKeepCarry,
        (ArithKind::Sub, true) => ArithKind::SubKeepCarry,
        (kind, _) => kind,
    }
}

fn recipe_arm(block: &FlagsStmt) -> Option<(ArithKind, &FlagArm)> {
    block
        .arms
        .iter()
        .find_map(|arm| recipe_of(arm).map(|kind| (kind, arm)))
}

/// Every derived-primitive name a flag expression mentions, including nested ones.
fn collect_derived_names<'stmt>(expr: &'stmt FlagExpr, out: &mut Vec<&'stmt Spanned<String>>) {
    match expr {
        FlagExpr::Derived(name) => out.push(name),
        FlagExpr::Not { inner, .. } => collect_derived_names(inner, out),
        FlagExpr::Bin { lhs, rhs, .. } => {
            collect_derived_names(lhs, out);
            collect_derived_names(rhs, out);
        }
        FlagExpr::Select {
            then_expr,
            else_expr,
            ..
        } => {
            collect_derived_names(then_expr, out);
            collect_derived_names(else_expr, out);
        }
        _ => {}
    }
}

/// Every reserved *disposition* keyword a flag expression mentions, with the span
/// that spelled it.
///
/// `undefined` and `preserve` are resolved by the parser from a bare identifier
/// without consulting scope, exactly as the derived primitives are, so a `let`
/// binding of either name is silently ignored in favour of the keyword. They are
/// collected separately from [`collect_derived_names`] only because the AST
/// carries them as a bare `Span` rather than a `Spanned<String>`; the collision
/// rule that applies to them is the same one, and the `preserve` direction is the
/// more dangerous of the two — the arm emits no `WriteFlag` at all while still
/// satisfying the block's coverage check, leaving a flag the author explicitly
/// assigned at its architectural prior value.
fn collect_disposition_keywords(expr: &FlagExpr, out: &mut Vec<(&'static str, Span)>) {
    match expr {
        FlagExpr::Undefined(span) => out.push(("undefined", *span)),
        FlagExpr::Preserve(span) => out.push(("preserve", *span)),
        FlagExpr::Not { inner, .. } => collect_disposition_keywords(inner, out),
        FlagExpr::Bin { lhs, rhs, .. } => {
            collect_disposition_keywords(lhs, out);
            collect_disposition_keywords(rhs, out);
        }
        FlagExpr::Select {
            then_expr,
            else_expr,
            ..
        } => {
            collect_disposition_keywords(then_expr, out);
            collect_disposition_keywords(else_expr, out);
        }
        _ => {}
    }
}

/// Whether a flag expression reads the flag's architectural prior value anywhere,
/// which decides if that read has to be hoisted above a recipe arm's engine op.
fn mentions_preserve(expr: &FlagExpr) -> bool {
    match expr {
        FlagExpr::Preserve(_) => true,
        FlagExpr::Not { inner, .. } => mentions_preserve(inner),
        FlagExpr::Bin { lhs, rhs, .. } => mentions_preserve(lhs) || mentions_preserve(rhs),
        FlagExpr::Select {
            then_expr,
            else_expr,
            ..
        } => mentions_preserve(then_expr) || mentions_preserve(else_expr),
        _ => false,
    }
}

fn flag_name(flag: Flag) -> &'static str {
    match flag {
        Flag::Zero => "zero",
        Flag::Sign => "sign",
        Flag::Carry => "carry",
        Flag::Overflow => "overflow",
        Flag::Parity => "parity",
        Flag::AuxCarry => "aux_carry",
        _ => "flag",
    }
}

/// Recognize a `flags` block as one of the shared flag engine's canonical
/// recipes, so it can lower to a single [`MicroOpRef::EmitFlags`] instead of an
/// expansion. Recognition requires roles, no guards anywhere, and all six status
/// flags assigned to exactly the recipe's expressions.
///
/// This is what keeps `flags`-authored ALU semantics a strict superset of
/// `emit_flags` rather than a divergent second spelling: the emitted program is
/// identical, so the simplifier and any equivalence check see one canonical
/// shape.
fn canonical_arith_kind(block: &FlagsStmt, assigned: &[ResolvedFlagArm<'_>]) -> Option<ArithKind> {
    if block.roles.is_none() || block.guard.is_some() {
        return None;
    }
    if assigned.len() != FLAG_COMMIT_ORDER.len() || assigned.iter().any(|arm| arm.guard.is_some()) {
        return None;
    }

    let derived = |flag: Flag| -> Option<&str> {
        let arm = assigned.iter().find(|arm| arm.flag == flag)?;
        match arm.value {
            FlagExpr::Derived(name) => Some(name.node.as_str()),
            _ => None,
        }
    };
    let is_const = |flag: Flag, expected: bool| -> bool {
        assigned.iter().find(|arm| arm.flag == flag).is_some_and(
            |arm| matches!(arm.value, FlagExpr::Const { value, .. } if *value == expected),
        )
    };
    let is_undefined = |flag: Flag| -> bool {
        assigned
            .iter()
            .find(|arm| arm.flag == flag)
            .is_some_and(|arm| matches!(arm.value, FlagExpr::Undefined(_)))
    };

    let result_derived = derived(Flag::Zero) == Some("zf")
        && derived(Flag::Sign) == Some("sf")
        && derived(Flag::Parity) == Some("pf");
    if !result_derived {
        return None;
    }

    // `Logic` clears CF/OF and leaves AF architecturally undefined.
    if is_const(Flag::Carry, false)
        && is_const(Flag::Overflow, false)
        && is_undefined(Flag::AuxCarry)
    {
        return Some(ArithKind::Logic);
    }

    let aux = derived(Flag::AuxCarry)?;
    if !matches!(aux, "aux" | "aux_add" | "aux_sub") {
        return None;
    }
    match (derived(Flag::Carry)?, derived(Flag::Overflow)?) {
        ("carry_add", "overflow_add") => Some(ArithKind::Add),
        ("carry_adc", "overflow_add") => Some(ArithKind::AddCarry),
        ("carry_sub", "overflow_sub") => Some(ArithKind::Sub),
        ("carry_sbb", "overflow_sub") => Some(ArithKind::SubBorrow),
        _ => None,
    }
}

pub(crate) fn stmt_span(statement: &Stmt) -> Span {
    match statement {
        Stmt::Let(binding) => binding.span,
        Stmt::OpaqueIntrinsic(invocation) => invocation.span,
        Stmt::AtomicCmpxchg(compare) => compare.span,
        Stmt::StoreExcl(store) => store.span,
        Stmt::Transaction(transaction) => transaction.span,
        Stmt::Progress(progress) => progress.span,
        Stmt::Commit(commit) => commit.span,
        Stmt::Phase(phase) => phase.span,
        Stmt::SelectArm { span, .. } => *span,
        Stmt::Control(control) => control.span,
        Stmt::Fence(fence) => fence.span,
        Stmt::ClearReservation(reservation) => reservation.span,
        Stmt::Write(write) => write.span,
        Stmt::WriteMasked(write) => write.span,
        Stmt::WriteWriteMask(write) => write.span,
        Stmt::WriteReg(write) => write.span,
        Stmt::WriteField(write) => write.span,
        Stmt::WriteDecodedReg(write) => write.span,
        Stmt::WriteFlag(write) => write.span,
        Stmt::Store(store) => store.span,
        Stmt::StoreCond(store) => store.span,
        Stmt::ProbeWrite(probe) => probe.span,
        Stmt::EmitFlags(emit) => emit.span,
        Stmt::Flags(block) => block.span,
        Stmt::StaticIf(static_if) => static_if.span,
        Stmt::StaticFor(static_for) => static_for.span,
        Stmt::Expand(expand) => expand.span,
        Stmt::When(when) => when.span,
        Stmt::Fault(fault) => fault.span,
        Stmt::Finish(finish) => finish.span,
        Stmt::Writeback(writeback) => writeback.span,
        Stmt::VectorTableLookup(lookup) => lookup.span,
        Stmt::Structured(access) => access.span,
        Stmt::Require(require) => require.span,
        Stmt::StoreLinear(store) => store.span,
    }
}

fn atomic_event_spec(decl: &AtomicEventDecl) -> Result<AtomicEventSpec, Diagnostic> {
    let memory_operand = u8::try_from(decl.memory_operand.node).map_err(|_| {
        Diagnostic::error(
            decl.memory_operand.span,
            format!(
                "memory operand index {} is out of range",
                decl.memory_operand.node
            ),
        )
    })?;
    let event = AtomicEventSpec::new(
        memory_operand,
        decl.ordering.node,
        AtomicAccess {
            unit: decl.unit.node,
            scope: decl.scope.node,
            domain: decl.domain.node,
            group: None,
            interleaving: decl.interleaving.node,
        },
        decl.reservation.node,
    );
    Ok(match &decl.privilege {
        Some(privilege) => event.with_privilege(privilege.node),
        None => event,
    })
}

/// Resolve an `opaque intrinsic`'s `registers:` field from its source form.
///
/// Named targets (`register`/`flag`/`storage`) require the compile-time
/// register environment, so this runs inline in `lower_file`'s first item
/// pass; a `register NAME = physical <cid>;` declaration must therefore
/// precede any `opaque intrinsic` that names it in the same file (unlike
/// `read reg`/`write reg` inside template bodies, which lower in a later
/// pass and see the fully-populated environment regardless of order).
fn resolve_opaque_register_effects(
    decls: &[crate::ast::OpaqueRegisterEffectDecl],
    registers: &RegisterEnv,
    source_registers: &HashMap<&str, RegisterId>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<architectura_core::OpaqueRegisterEffect> {
    use crate::ast::OpaqueRegisterTargetDecl as D;
    use architectura_core::{OpaqueRegisterEffect, OpaqueRegisterTarget as T, RegisterDesc};

    let resolve_id = |name: &Spanned<String>,
                      diagnostics: &mut Vec<Diagnostic>|
     -> Option<RegisterId> {
        if let Some(id) = registers
            .get(&name.node)
            .or_else(|| source_registers.get(name.node.as_str()).copied())
        {
            return Some(id);
        }
        diagnostics.push(Diagnostic::error(
            name.span,
            format!(
                "unknown register `{}`; declare it (`register {} = physical <cid>;`) before this `opaque intrinsic`, or bind it in the compile-time register environment",
                name.node, name.node
            ),
        ));
        None
    };
    let resolve_bits = |width: &Spanned<i64>, diagnostics: &mut Vec<Diagnostic>| -> Option<u16> {
        u16::try_from(width.node).ok().or_else(|| {
            diagnostics.push(Diagnostic::error(
                width.span,
                format!(
                    "register width {} is out of range (expected 0..=65535)",
                    width.node
                ),
            ));
            None
        })
    };

    let mut effects = Vec::new();
    for decl in decls {
        let target = match &decl.target {
            D::Aggregate(target) => Some(*target),
            D::Register { name, width } => {
                let (Some(id), Some(bits)) = (
                    resolve_id(name, diagnostics),
                    resolve_bits(width, diagnostics),
                ) else {
                    continue;
                };
                Some(T::Slice(RegisterDesc { id, bits }))
            }
            D::Flag { name } => {
                resolve_id(name, diagnostics).map(|id| T::Flag(RegisterDesc { id, bits: 1 }))
            }
            D::Storage { name } => resolve_id(name, diagnostics).map(T::Storage),
        };
        if let Some(target) = target {
            effects.push(OpaqueRegisterEffect {
                target,
                effect: decl.effect,
            });
        }
    }
    effects
}

/// The symbolic, decoder-derived leaf widths a program body may name.
fn builtin_leaf(name: &str) -> Option<ImmExpr> {
    Some(match name {
        "dst_width" => ImmExpr::DstWidth,
        "dst_width_x2" => ImmExpr::DstWidthX2,
        "half_dst" => ImmExpr::HalfDst,
        "addr_width" => ImmExpr::AddrWidth,
        "address_size" => ImmExpr::AddressSize,
        "stack_width" => ImmExpr::StackWidth,
        "elem_bits" => ImmExpr::ElemBits,
        "lane_count" => ImmExpr::LaneCount,
        "entry_narrow_bits" => ImmExpr::EntryNarrowBits,
        "insn_addr" => ImmExpr::InsnAddr,
        "next_addr" => ImmExpr::NextAddr,
        "embedded_rounding" => ImmExpr::EmbeddedRounding,
        "insn_word" => ImmExpr::InsnWord,
        "guest_addr_width" => ImmExpr::GuestAddrWidth,
        "x86_fpu_opcode" => ImmExpr::X86FpuOpcode,
        "lane" => ImmExpr::Lane,
        _ => return None,
    })
}

/// Operand-indexed emit-time builtins, each taking one literal operand index.
fn operand_index_builtin(name: &str) -> Option<fn(u8) -> ImmExpr> {
    Some(match name {
        "operand_width" | "operand_memory_width" => ImmExpr::OperandWidth,
        "imm_of_operand" => ImmExpr::ImmOfOperand,
        "operand_reg_num" => ImmExpr::OperandRegNum,
        "mem_scale" => ImmExpr::MemScale,
        "mem_disp" => ImmExpr::MemDisp,
        "mem_index_width" => ImmExpr::MemIndexWidth,
        "operand_lane" => ImmExpr::OperandLane,
        "operand_lane_bits" => ImmExpr::OperandLaneBits,
        "operand_shift" => ImmExpr::OperandShift,
        "operand_register_shift_amount" => ImmExpr::OperandRegisterShiftAmount,
        "operand_register_extend_amount" => ImmExpr::OperandRegisterExtendAmount,
        "operand_vector_width" => ImmExpr::OperandVectorWidth,
        "mem_segment" => ImmExpr::MemSegment,
        "system_register_selector" => ImmExpr::SystemRegisterSelectorOfOperand,
        _ => return None,
    })
}

/// Compile-time meta comparisons (`eq` … `ge`), signed over `i64`.
fn meta_comparison(name: &str) -> Option<fn(i64, i64) -> bool> {
    Some(match name {
        "eq" => |a, b| a == b,
        "ne" => |a, b| a != b,
        "lt" => |a, b| a < b,
        "le" => |a, b| a <= b,
        "gt" => |a, b| a > b,
        "ge" => |a, b| a >= b,
        _ => return None,
    })
}

/// Binary emit-time arithmetic builtins.
fn binary_expr_builtin(name: &str) -> Option<fn(&'static ImmExpr, &'static ImmExpr) -> ImmExpr> {
    Some(match name {
        "add" => ImmExpr::Add,
        "sub" => ImmExpr::Sub,
        "mul" => ImmExpr::Mul,
        "shl" => ImmExpr::Shl,
        "shr" => ImmExpr::Shr,
        "and" => ImmExpr::And,
        "xor" => ImmExpr::Xor,
        "div" => ImmExpr::Div,
        _ => return None,
    })
}

/// Construct a [`RegisterId`] from a source `register` declaration.
fn source_register_id(decl: &crate::ast::RegisterDecl) -> Result<RegisterId, Diagnostic> {
    let cid = u32::try_from(decl.cid.node).map_err(|_| {
        Diagnostic::error(
            decl.cid.span,
            format!("register id {} is out of range", decl.cid.node),
        )
    })?;
    let arch = match &decl.arch {
        Some(arch) => u8::try_from(arch.node).map_err(|_| {
            Diagnostic::error(
                arch.span,
                format!("architecture discriminator {} is out of range", arch.node),
            )
        })?,
        None => 0,
    };
    let offset = match &decl.offset {
        Some(offset) => u16::try_from(offset.node).map_err(|_| {
            Diagnostic::error(
                offset.span,
                format!("register bit offset {} is out of range", offset.node),
            )
        })?,
        None => 0,
    };
    let id = match decl.kind.node.as_str() {
        "physical" => RegisterId::physical(cid, arch),
        "flag" => RegisterId::flag(cid, arch),
        "system" => RegisterId::system(cid, arch),
        other => {
            return Err(Diagnostic::error(
                decl.kind.span,
                format!(
                    "unknown register kind `{other}`; expected `physical`, `flag`, or `system`"
                ),
            ));
        }
    };
    Ok(id.at_offset(offset))
}

fn fault_trigger(name: &str) -> Option<FaultTrigger> {
    Some(match name {
        "privileged" => FaultTrigger::Privileged,
        "div_by_zero" => FaultTrigger::DivByZero,
        "alignment" => FaultTrigger::Alignment,
        "undefined" => FaultTrigger::Undefined,
        "page" => FaultTrigger::Page,
        "software" => FaultTrigger::Software,
        "breakpoint" => FaultTrigger::Breakpoint,
        "overflow" => FaultTrigger::Overflow,
        "bound_range" => FaultTrigger::BoundRange,
        "floating_point" => FaultTrigger::FloatingPoint,
        _ => return None,
    })
}

fn fault_class(name: &str) -> Option<FaultClass> {
    Some(match name {
        "fault" => FaultClass::Fault,
        "trap" => FaultClass::Trap,
        "abort" => FaultClass::Abort,
        _ => return None,
    })
}

/// Builtin byte-lookup tables `lut <name>(idx)` may reference. Each entry is a
/// `(asem name, table, Rust path)` triple; the tables themselves are the single
/// canonical copy shared by every architecture crate
/// (`architectura_core::aes_tables`/`sm4_tables`). `rust_path` is what the emitter
/// prints back into generated Rust (see `render_lut_table` in `emit.rs`).
pub(crate) const BUILTIN_LUT_TABLES: &[(&str, &[u8], &str)] = &[
    (
        "aes_sbox",
        &architectura_core::AES_SBOX,
        "architectura_core::AES_SBOX",
    ),
    (
        "aes_inv_sbox",
        &architectura_core::AES_INV_SBOX,
        "architectura_core::AES_INV_SBOX",
    ),
    (
        "sm4_sbox",
        &architectura_core::SM4_SBOX,
        "architectura_core::SM4_SBOX",
    ),
    (
        "gf256_inv",
        &architectura_core::GF256_INV,
        "architectura_core::GF256_INV",
    ),
    // Byte planes of the coefficient ROMs in Intel's reference implementations of
    // VRCP14/VRSQRT14/VRCP28/VRSQRT28/VEXP2 (`architectura_core::approx_tables`).
    (
        "rcp14_a0",
        &architectura_core::approx_tables::RCP14_A0,
        "architectura_core::approx_tables::RCP14_A0",
    ),
    (
        "rcp14_a1",
        &architectura_core::approx_tables::RCP14_A1,
        "architectura_core::approx_tables::RCP14_A1",
    ),
    (
        "rcp14_a2",
        &architectura_core::approx_tables::RCP14_A2,
        "architectura_core::approx_tables::RCP14_A2",
    ),
    (
        "rcp14_b0",
        &architectura_core::approx_tables::RCP14_B0,
        "architectura_core::approx_tables::RCP14_B0",
    ),
    (
        "rcp14_b1",
        &architectura_core::approx_tables::RCP14_B1,
        "architectura_core::approx_tables::RCP14_B1",
    ),
    (
        "rsqrt14_c0",
        &architectura_core::approx_tables::RSQRT14_C0,
        "architectura_core::approx_tables::RSQRT14_C0",
    ),
    (
        "rsqrt14_c1",
        &architectura_core::approx_tables::RSQRT14_C1,
        "architectura_core::approx_tables::RSQRT14_C1",
    ),
    (
        "rsqrt14_c2",
        &architectura_core::approx_tables::RSQRT14_C2,
        "architectura_core::approx_tables::RSQRT14_C2",
    ),
    (
        "rsqrt14_d0",
        &architectura_core::approx_tables::RSQRT14_D0,
        "architectura_core::approx_tables::RSQRT14_D0",
    ),
    (
        "rsqrt14_d1",
        &architectura_core::approx_tables::RSQRT14_D1,
        "architectura_core::approx_tables::RSQRT14_D1",
    ),
    (
        "rcp28_a0",
        &architectura_core::approx_tables::RCP28_A0,
        "architectura_core::approx_tables::RCP28_A0",
    ),
    (
        "rcp28_a1",
        &architectura_core::approx_tables::RCP28_A1,
        "architectura_core::approx_tables::RCP28_A1",
    ),
    (
        "rcp28_a2",
        &architectura_core::approx_tables::RCP28_A2,
        "architectura_core::approx_tables::RCP28_A2",
    ),
    (
        "rcp28_a3",
        &architectura_core::approx_tables::RCP28_A3,
        "architectura_core::approx_tables::RCP28_A3",
    ),
    (
        "rcp28_a4",
        &architectura_core::approx_tables::RCP28_A4,
        "architectura_core::approx_tables::RCP28_A4",
    ),
    (
        "rcp28_b0",
        &architectura_core::approx_tables::RCP28_B0,
        "architectura_core::approx_tables::RCP28_B0",
    ),
    (
        "rcp28_b1",
        &architectura_core::approx_tables::RCP28_B1,
        "architectura_core::approx_tables::RCP28_B1",
    ),
    (
        "rcp28_b2",
        &architectura_core::approx_tables::RCP28_B2,
        "architectura_core::approx_tables::RCP28_B2",
    ),
    (
        "rcp28_c0",
        &architectura_core::approx_tables::RCP28_C0,
        "architectura_core::approx_tables::RCP28_C0",
    ),
    (
        "rcp28_c1",
        &architectura_core::approx_tables::RCP28_C1,
        "architectura_core::approx_tables::RCP28_C1",
    ),
    (
        "rsqrt28_a0",
        &architectura_core::approx_tables::RSQRT28_A0,
        "architectura_core::approx_tables::RSQRT28_A0",
    ),
    (
        "rsqrt28_a1",
        &architectura_core::approx_tables::RSQRT28_A1,
        "architectura_core::approx_tables::RSQRT28_A1",
    ),
    (
        "rsqrt28_a2",
        &architectura_core::approx_tables::RSQRT28_A2,
        "architectura_core::approx_tables::RSQRT28_A2",
    ),
    (
        "rsqrt28_a3",
        &architectura_core::approx_tables::RSQRT28_A3,
        "architectura_core::approx_tables::RSQRT28_A3",
    ),
    (
        "rsqrt28_a4",
        &architectura_core::approx_tables::RSQRT28_A4,
        "architectura_core::approx_tables::RSQRT28_A4",
    ),
    (
        "rsqrt28_b0",
        &architectura_core::approx_tables::RSQRT28_B0,
        "architectura_core::approx_tables::RSQRT28_B0",
    ),
    (
        "rsqrt28_b1",
        &architectura_core::approx_tables::RSQRT28_B1,
        "architectura_core::approx_tables::RSQRT28_B1",
    ),
    (
        "rsqrt28_b2",
        &architectura_core::approx_tables::RSQRT28_B2,
        "architectura_core::approx_tables::RSQRT28_B2",
    ),
    (
        "rsqrt28_c0",
        &architectura_core::approx_tables::RSQRT28_C0,
        "architectura_core::approx_tables::RSQRT28_C0",
    ),
    (
        "rsqrt28_c1",
        &architectura_core::approx_tables::RSQRT28_C1,
        "architectura_core::approx_tables::RSQRT28_C1",
    ),
    (
        "exp2_a0",
        &architectura_core::approx_tables::EXP2_A0,
        "architectura_core::approx_tables::EXP2_A0",
    ),
    (
        "exp2_a1",
        &architectura_core::approx_tables::EXP2_A1,
        "architectura_core::approx_tables::EXP2_A1",
    ),
    (
        "exp2_a2",
        &architectura_core::approx_tables::EXP2_A2,
        "architectura_core::approx_tables::EXP2_A2",
    ),
    (
        "exp2_a3",
        &architectura_core::approx_tables::EXP2_A3,
        "architectura_core::approx_tables::EXP2_A3",
    ),
    (
        "exp2_b0",
        &architectura_core::approx_tables::EXP2_B0,
        "architectura_core::approx_tables::EXP2_B0",
    ),
    (
        "exp2_b1",
        &architectura_core::approx_tables::EXP2_B1,
        "architectura_core::approx_tables::EXP2_B1",
    ),
    (
        "exp2_b2",
        &architectura_core::approx_tables::EXP2_B2,
        "architectura_core::approx_tables::EXP2_B2",
    ),
    (
        "exp2_c0",
        &architectura_core::approx_tables::EXP2_C0,
        "architectura_core::approx_tables::EXP2_C0",
    ),
    (
        "exp2_c1",
        &architectura_core::approx_tables::EXP2_C1,
        "architectura_core::approx_tables::EXP2_C1",
    ),
];

pub(crate) fn builtin_lut_table(name: &str) -> Option<&'static [u8]> {
    BUILTIN_LUT_TABLES
        .iter()
        .find(|(candidate, ..)| *candidate == name)
        .map(|(_, table, _)| *table)
}

fn concrete_binop(name: &str) -> Option<BinOp> {
    Some(match name {
        "and" => BinOp::And,
        "andnot" => BinOp::AndNot,
        "or" => BinOp::Or,
        "ornot" => BinOp::OrNot,
        "xor" => BinOp::Xor,
        "xnor" => BinOp::Xnor,
        "add" => BinOp::Add,
        "add_sat_s" => BinOp::AddSatS,
        "add_sat_u" => BinOp::AddSatU,
        "sub" => BinOp::Sub,
        "sub_sat_s" => BinOp::SubSatS,
        "sub_sat_u" => BinOp::SubSatU,
        "mul" => BinOp::Mul,
        "mul_wide_s" => BinOp::MulWideS,
        "mul_wide_u" => BinOp::MulWideU,
        "udiv" => BinOp::UDiv,
        "sdiv" => BinOp::SDiv,
        "urem" => BinOp::URem,
        "srem" => BinOp::SRem,
        "shl" => BinOp::Shl,
        "lshr" => BinOp::LShr,
        "ashr" => BinOp::AShr,
        "rol" => BinOp::Rol,
        "ror" => BinOp::Ror,
        "smin" => BinOp::SMin,
        "smax" => BinOp::SMax,
        "umin" => BinOp::UMin,
        "umax" => BinOp::UMax,
        _ => return None,
    })
}

fn concrete_unop(name: &str) -> Option<UnOp> {
    Some(match name {
        "not" => UnOp::Not,
        "neg" => UnOp::Neg,
        "popcnt" => UnOp::Popcnt,
        "clz" => UnOp::Clz,
        "ctz" => UnOp::Ctz,
        "bswap" => UnOp::Bswap,
        "bit_reverse" => UnOp::BitReverse,
        _ => return None,
    })
}

fn concrete_arith_kind(name: &str) -> Option<ArithKind> {
    Some(match name {
        "logic" => ArithKind::Logic,
        "add" => ArithKind::Add,
        "sub" => ArithKind::Sub,
        // The two-step carry-out forms. Previously only reachable through a
        // dispatch entry with `entry.carry_in`, so a directly resolved `ADC`/`SBB`
        // had no spelling for its own carry rule.
        "adc" => ArithKind::AddCarry,
        "sbb" => ArithKind::SubBorrow,
        _ => return None,
    })
}

/// Wrap a builder-level construction failure with the source span of the
/// statement that triggered it.
fn build_error(span: Span, operation: &str, error: &SemProgramBuildError) -> Diagnostic {
    Diagnostic::error(span, format!("could not lower `{operation}`: {error}"))
}

/// Wrap the canonical verifier's rejection with the program's span and a
/// semantic-path note, matching the diagnostic shape the plan specifies.
fn verification_error(symbol: &str, span: Span, error: &SemProgramBuildError) -> Diagnostic {
    Diagnostic::error(
        span,
        format!("program `{symbol}` failed canonical verification"),
    )
    .with_note(error.to_string())
    .with_note(format!("semantic path: {symbol}"))
}

fn mvex_transform(transform: architectura_core::MvexTransform) -> BuildPred {
    BuildPred::Mvex(architectura_core::MvexPred::Transform(transform))
}

/// Fold an `ImmExpr` built only from literals, with the interpreter's
/// arithmetic (`architectura_core` `resolve`); `None` when any leaf is symbolic.
fn fold_const_imm(expr: &ImmExpr) -> Option<i64> {
    let pair = |a: &ImmExpr, b: &ImmExpr| Some((fold_const_imm(a)?, fold_const_imm(b)?));
    Some(match expr {
        ImmExpr::Lit(value) => *value,
        ImmExpr::Add(a, b) => pair(a, b).map(|(a, b)| a.wrapping_add(b))?,
        ImmExpr::Sub(a, b) => pair(a, b).map(|(a, b)| a.wrapping_sub(b))?,
        ImmExpr::Mul(a, b) => pair(a, b).map(|(a, b)| a.wrapping_mul(b))?,
        ImmExpr::Shl(a, b) => pair(a, b).map(|(a, b)| a.wrapping_shl(b as u32))?,
        ImmExpr::Shr(a, b) => pair(a, b).map(|(a, b)| a.wrapping_shr(b as u32))?,
        ImmExpr::And(a, b) => pair(a, b).map(|(a, b)| a & b)?,
        ImmExpr::Xor(a, b) => pair(a, b).map(|(a, b)| a ^ b)?,
        ImmExpr::Div(a, b) => {
            pair(a, b).map(|(a, b)| if b == 0 { 0 } else { a.wrapping_div(b) })?
        }
        ImmExpr::Mask(n) => match fold_const_imm(n)? {
            bits if bits <= 0 => 0,
            bits if bits >= 64 => -1,
            bits => (1i64 << bits) - 1,
        },
        _ => return None,
    })
}

fn widths_match(a: ImmExpr, b: ImmExpr) -> bool {
    a == b || fold_const_imm(&a).is_some_and(|a| Some(a) == fold_const_imm(&b))
}

/// The literal result width `op` gives slot `dst`, when it states one.
fn op_result_width(op: &MicroOpRef<'static>, dst: u16) -> Option<ImmExpr> {
    use MicroOpRef as M;
    let (defined, width) = match op {
        M::BinOp {
            dst,
            op: BinOp::MulWideS | BinOp::MulWideU,
            w,
            ..
        } => (
            *dst,
            fold_literal_subtrees(ImmExpr::Mul(leak_imm(*w), leak_imm(ImmExpr::Lit(2)))),
        ),
        M::Const { dst, w, .. }
        | M::ReadOp { dst, w, .. }
        | M::ReadReg { dst, w, .. }
        | M::ReadRegComputed { dst, w, .. }
        | M::ReadWriteMask { dst, w, .. }
        | M::Choice { dst, w, .. }
        | M::BinOp { dst, w, .. }
        | M::BinOpEntry { dst, w, .. }
        | M::UnOp { dst, w, .. }
        | M::UnOpEntry { dst, w, .. }
        | M::ExtendEntry { dst, w, .. }
        | M::Zext { dst, w, .. }
        | M::Sext { dst, w, .. }
        | M::Trunc { dst, w, .. }
        | M::Snapshot { dst, w, .. }
        | M::FunnelShift { dst, w, .. }
        | M::Load { dst, w, .. }
        | M::LoadCond { dst, w, .. }
        | M::LoadTry { dst, w, .. }
        | M::LoadContract { dst, w, .. }
        | M::LoadContractCond { dst, w, .. }
        | M::LoadLinear { dst, w, .. }
        | M::LoadExcl { dst, w, .. }
        | M::AtomicRmw { dst, w, .. }
        | M::SegmentAddress { dst, w, .. }
        | M::OperandGuestBase { dst, w, .. }
        | M::FpBinOp { dst, w, .. }
        | M::FpBinOpEx { dst, w, .. }
        | M::FpUnary { dst, w, .. }
        | M::FpUnaryEx { dst, w, .. }
        | M::FpFma { dst, w, .. }
        | M::FpFmaEx { dst, w, .. } => (*dst, *w),
        M::FpConvert { dst, to, .. }
        | M::FpConvertEx { dst, to, .. }
        | M::FpToInt { dst, to, .. }
        | M::FpToIntEx { dst, to, .. }
        | M::IntToFp { dst, to, .. }
        | M::IntToFpEx { dst, to, .. } => (*dst, *to),
        M::Lut { dst, elem_bits, .. } | M::VExtract { dst, elem_bits, .. } => (*dst, *elem_bits),
        M::Cmp { dst, .. }
        | M::FpCompare { dst, .. }
        | M::ReadFlag { dst, .. }
        | M::EvalCond { dst, .. } => (*dst, ImmExpr::Lit(1)),
        M::VBroadcast {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecBinOp {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecBinOpEntry {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecUnOp {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecUnOpEntry {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecCompare {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecShiftVar {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFunnelShift {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpBinOp {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpBinOpEx {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpUnary {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpUnaryEx {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpFma {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpFmaEx {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpCompare {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecIntToFp {
            dst,
            elem_bits,
            lanes,
            ..
        }
        | M::VecFpToInt {
            dst,
            elem_bits,
            lanes,
            ..
        } => (
            *dst,
            fold_literal_subtrees(ImmExpr::Mul(leak_imm(*elem_bits), leak_imm(*lanes))),
        ),
        M::VecFpConvertEx { dst, to, lanes, .. }
        | M::VecFpToIntEx { dst, to, lanes, .. }
        | M::VecIntToFpEx { dst, to, lanes, .. }
        | M::VecResize { dst, to, lanes, .. } => (
            *dst,
            fold_literal_subtrees(ImmExpr::Mul(leak_imm(*to), leak_imm(*lanes))),
        ),
        _ => return None,
    };
    (defined == dst).then_some(width)
}

fn resolve_choice_decl(
    decl: &crate::ast::ChoiceDecl,
) -> Result<(ResolvedChoice, Option<(ChoiceScope, u64)>), Diagnostic> {
    let kind = match decl.kind.node.as_str() {
        "unspecified" => ChoiceKind::Unspecified,
        "constrained_unpredictable" => ChoiceKind::ConstrainedUnpredictable,
        "implementation_defined" => ChoiceKind::ImplementationDefined,
        "environment" => ChoiceKind::Environment,
        "entropy" => ChoiceKind::Entropy,
        "uninitialized" => ChoiceKind::Uninitialized,
        other => {
            return Err(Diagnostic::error(
                decl.kind.span,
                format!("unknown choice kind `{other}`; expected unspecified/constrained_unpredictable/implementation_defined/environment/entropy/uninitialized"),
            ));
        }
    };
    let scope = match &decl.scope {
        Some(s) => match s.node.as_str() {
            "fresh_per_observation" => ChoiceScope::FreshPerObservation,
            "produced_value" => ChoiceScope::ProducedValue,
            "instruction_execution" => ChoiceScope::InstructionExecution,
            "execution_session" => ChoiceScope::ExecutionSession,
            "machine_profile" => ChoiceScope::MachineProfile,
            "externally_supplied" => ChoiceScope::ExternallySupplied,
            other => {
                return Err(Diagnostic::error(
                    s.span,
                    format!("unknown choice scope `{other}`"),
                ));
            }
        },
        None => ChoiceScope::ProducedValue,
    };
    let correlation = match &decl.key {
        Some(k) => {
            let key_u64 = u64::try_from(k.node).map_err(|_| {
                Diagnostic::error(k.span, "choice correlation key must be non-negative")
            })?;
            Some((key_u64, ChoiceKey::new(key_u64)))
        }
        None => None,
    };
    if scope.requires_correlation_key() && correlation.is_none() {
        return Err(Diagnostic::error(
            decl.span,
            format!(
                "choice `{}` in scope `{scope:?}` requires a correlation `key`",
                decl.name.node
            ),
        ));
    }
    let width = match u16::try_from(decl.width.node) {
        Ok(w) if w > 0 => w,
        _ => {
            return Err(Diagnostic::error(
                decl.width.span,
                format!("choice width {} must be in 1..=65535", decl.width.node),
            ));
        }
    };
    let domain = if let Some(values) = &decl.values {
        let mut alternatives = Vec::with_capacity(values.len());
        for value in values {
            let value_bits = u64::try_from(value.node).map_err(|_| {
                Diagnostic::error(
                    value.span,
                    "finite choice alternatives must be non-negative literals",
                )
            })?;
            alternatives.push(architectura_core::ChoiceAlternativeRef::new(Box::leak(
                vec![value_bits].into_boxed_slice(),
            )));
        }
        ChoiceDomain::Finite(Box::leak(alternatives.into_boxed_slice()))
    } else {
        ChoiceDomain::Any
    };
    let request = ChoiceTemplateRef::new(kind, scope, correlation.map(|(_, k)| k), domain);
    Ok((
        ResolvedChoice { request, width },
        correlation.map(|(k, _)| (scope, k)),
    ))
}

/// A source `table` declaration, with its byte form when it can back a `lut`.
#[derive(Clone, Copy)]
struct UserTable<'a> {
    decl: &'a crate::ast::TableDecl,
    bytes: Option<&'static [u8]>,
}

fn user_table(decl: &crate::ast::TableDecl) -> Result<UserTable<'_>, Diagnostic> {
    let bits = decl.elem_bits.node;
    if !(1..=64).contains(&bits) {
        return Err(Diagnostic::error(
            decl.elem_bits.span,
            format!("table element width {bits} must be in 1..=64"),
        ));
    }
    if decl.values.is_empty() {
        return Err(Diagnostic::error(
            decl.span,
            "a table needs at least one value",
        ));
    }
    for value in &decl.values {
        let fits = if bits == 64 {
            true
        } else {
            value.node >= -(1i64 << (bits - 1)) && value.node < (1i64 << bits)
        };
        if !fits {
            return Err(Diagnostic::error(
                value.span,
                format!("table value {} does not fit bits<{bits}>", value.node),
            ));
        }
    }
    let bytes = (bits <= 8
        && decl.values.len().is_power_of_two()
        && decl.values.iter().all(|value| value.node >= 0))
    .then(|| {
        let bytes: Vec<u8> = decl.values.iter().map(|value| value.node as u8).collect();
        &*Box::leak(bytes.into_boxed_slice())
    });
    Ok(UserTable { decl, bytes })
}

/// A static predicate flag name (`static if is_vector`).
fn flag_pred(name: &str) -> Option<BuildPred> {
    use architectura_core::MvexTransform as T;
    Some(match name {
        "is_vector" => BuildPred::IsVector,
        "has_predicate" => BuildPred::HasPredicate,
        "has_rep_prefix" => BuildPred::HasRepPrefix,
        "has_repne_prefix" => BuildPred::HasRepNePrefix,
        "has_broadcast" => BuildPred::HasBroadcast,
        "has_embedded_rounding" => BuildPred::HasEmbeddedRounding,
        "suppresses_all_exceptions" => BuildPred::SuppressAllExceptions,
        "mask_zeroing" => BuildPred::MaskZeroing,
        "has_write_mask" => BuildPred::HasWriteMask,
        "long_mode" => BuildPred::LongMode,
        "mode16" => BuildPred::LegacyMode16,
        // Knights Corner MVEX decorators (`InsnView::mvex`).
        "mvex_swizzle_cdab" => mvex_transform(T::SwizzleCdab),
        "mvex_swizzle_badc" => mvex_transform(T::SwizzleBadc),
        "mvex_swizzle_dacb" => mvex_transform(T::SwizzleDacb),
        "mvex_swizzle_aaaa" => mvex_transform(T::SwizzleAaaa),
        "mvex_swizzle_bbbb" => mvex_transform(T::SwizzleBbbb),
        "mvex_swizzle_cccc" => mvex_transform(T::SwizzleCccc),
        "mvex_swizzle_dddd" => mvex_transform(T::SwizzleDddd),
        "mvex_broadcast_1" => mvex_transform(T::Broadcast1),
        "mvex_broadcast_4" => mvex_transform(T::Broadcast4),
        "mvex_float16" => mvex_transform(T::Float16),
        "mvex_uint8" => mvex_transform(T::Uint8),
        "mvex_sint8" => mvex_transform(T::Sint8),
        "mvex_uint16" => mvex_transform(T::Uint16),
        "mvex_sint16" => mvex_transform(T::Sint16),
        "mvex_eviction_hint" => BuildPred::Mvex(MvexPred::EvictionHint),
        "mvex_sae" => BuildPred::Mvex(MvexPred::SuppressAllExceptions),
        _ => return None,
    })
}

/// A floating-point unary operator name: `sqrt`/`neg`/`abs`/`round` (dynamic
/// mode)/`sin`/`cos`/`tan`/`exp2m1`, or `round_<mode>` for a round-to-integral
/// with a fixed mode (`round_nearest` → `FpUnOp::Round(RoundMode::Nearest)`).
fn concrete_fp_unop(name: &str) -> Option<FpUnOp> {
    Some(match name {
        "sqrt" => FpUnOp::Sqrt,
        "neg" => FpUnOp::Neg,
        "abs" => FpUnOp::Abs,
        "round" => FpUnOp::Round(architectura_core::RoundMode::Dynamic),
        "sin" => FpUnOp::Sin,
        "cos" => FpUnOp::Cos,
        "tan" => FpUnOp::Tan,
        "exp2m1" => FpUnOp::Exp2M1,
        _ => match name.strip_prefix("round_").and_then(core_round_mode)? {
            architectura_core::RoundMode::Dynamic => return None,
            mode => FpUnOp::Round(mode),
        },
    })
}

fn core_round_mode(name: &str) -> Option<architectura_core::RoundMode> {
    Some(match name {
        "dynamic" => architectura_core::RoundMode::Dynamic,
        "nearest_away" => architectura_core::RoundMode::NearestAway,
        "nearest" => architectura_core::RoundMode::Nearest,
        "zero" => architectura_core::RoundMode::Zero,
        "up" => architectura_core::RoundMode::Up,
        "down" => architectura_core::RoundMode::Down,
        "odd" => architectura_core::RoundMode::Odd,
        _ => return None,
    })
}

const fn meta_kind_name(kind: MetaKind) -> &'static str {
    match kind {
        MetaKind::BinOp => "binop",
        MetaKind::UnOp => "unop",
        MetaKind::Cmp => "cmp",
        MetaKind::FpBinOp => "fp_binop",
        MetaKind::FpUnOp => "fp_unop",
        MetaKind::Opaque => "opaque",
        MetaKind::Round => "round",
        MetaKind::Signedness => "signedness",
    }
}

/// Whether `name` is a valid argument for a name-kind parameter.
fn name_kind_accepts(kind: MetaKind, name: &str, ctx: &LowerCtx<'_>) -> bool {
    match kind {
        MetaKind::BinOp => concrete_binop(name).is_some(),
        MetaKind::UnOp => concrete_unop(name).is_some(),
        MetaKind::Cmp => matches!(
            name,
            "eq" | "ne" | "ult" | "ule" | "ugt" | "uge" | "slt" | "sle" | "sgt" | "sge"
        ),
        MetaKind::FpBinOp => matches!(
            name,
            "add" | "sub" | "mul" | "div" | "rem" | "min" | "max" | "mulx" | "minnm" | "maxnm"
        ),
        MetaKind::FpUnOp => concrete_fp_unop(name).is_some(),
        MetaKind::Opaque => ctx.opaque_intrinsics.contains_key(name),
        MetaKind::Round => core_round_mode(name).is_some(),
        MetaKind::Signedness => matches!(name, "signed" | "unsigned"),
    }
}

/// `lit(expr)`: replace every all-literal subtree of `expr` by its value.
fn fold_literal_subtrees(expr: ImmExpr) -> ImmExpr {
    if let Some(value) = fold_const_imm(&expr) {
        return ImmExpr::Lit(value);
    }
    let fold = |inner: &'static ImmExpr| leak_imm(fold_literal_subtrees(*inner));
    match expr {
        ImmExpr::Add(a, b) => ImmExpr::Add(fold(a), fold(b)),
        ImmExpr::Sub(a, b) => ImmExpr::Sub(fold(a), fold(b)),
        ImmExpr::Mul(a, b) => ImmExpr::Mul(fold(a), fold(b)),
        ImmExpr::Shl(a, b) => ImmExpr::Shl(fold(a), fold(b)),
        ImmExpr::Shr(a, b) => ImmExpr::Shr(fold(a), fold(b)),
        ImmExpr::And(a, b) => ImmExpr::And(fold(a), fold(b)),
        ImmExpr::Xor(a, b) => ImmExpr::Xor(fold(a), fold(b)),
        ImmExpr::Div(a, b) => ImmExpr::Div(fold(a), fold(b)),
        ImmExpr::Mask(a) => ImmExpr::Mask(fold(a)),
        other => other,
    }
}
