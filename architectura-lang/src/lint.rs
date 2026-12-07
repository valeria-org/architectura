//! Opt-in static lints over lowered Asem units (`archsemc check --lint` / `@lint`).
//!
//! Canonical verification (`SemProgramBuilder::finish`) proves each semantic
//! program is internally well-typed and SSA/slot-sound in isolation. This module
//! layers four cross-cutting static checks on top:
//!
//! 1. **`form_mismatch`**: Cross-checks every `form` contract against the
//!    concrete [`architectura_core::ProgramEffectSummary`] inferred across synthetic
//!    [`architectura_core::InsnView`] realizations of that form (operand read/write
//!    directions, `memory operand` declarations, and `implicit` status flags).
//! 2. **`fault_after_commit`**: Detects uncommitted architectural register,
//!    flag, or operand writes occurring before a potentially faulting memory
//!    access or architectural trap/fault check on the same execution path
//!    without an intervening `commit;` or `transaction progressive;`.
//! 3. **`unhygienic_fragment`**: Flags legacy parameterless splice fragments
//!    (`fragment NAME { ... }`) in favor of hygienic parameterized fragments.
//! 4. **`duplicate_register`**: Flags distinct `register` declarations in the
//!    compilation unit that alias the exact same `(role, cid, arch, offset)`
//!    identity.

use std::collections::{HashMap, HashSet};

use architectura_core::vm::EffectSpecRef;
use architectura_core::{
    Architecture, BinOp, BuildPred, Cond, DecodedImmediate, EffectDimensions, Flag, FlagBehavior,
    FlowClass, FormDecoratorAvailability, FormEvexBMeaning, FormEvexBRegisterMeaning,
    FormImplicitOperandKind, FormMemoryTarget, FormOperandAccess, FormOperandKind,
    FormRegisterClass, ImmExprRef, InsnEncoding, InsnView, MemoryEventKind, MemoryView, OpKind,
    OpaqueFaultBehavior, OpaqueFaultBehaviorRef, OpaqueIntrinsicTemplateRef, OperandView, Pattern,
    ProgramEffectSummary, ProgramFlagEffectKind, ProgramFlagTarget, ProgramMemorySource,
    ProgramRegisterEffectKind, ProgramRegisterTarget, RegRef, RegisterDesc, RegisterId, RepPrefix,
    RoundMode, RoundSrc, SemEntry, SemProgramRef, SystemRegisterSelector, TargetSpecRef,
    TransactionModel, TrapPayloadSpec, UnOp, WriteMask,
};

use crate::ast::{File, FormDecl, Item, RegisterDecl, Spanned};
use crate::diag::{Diagnostic, Span};
use crate::lower::{CompiledForm, CompiledProgram, CompiledUnit};

const KNOWN_LINTS: &[&str] = &[
    "form_mismatch",
    "fault_after_commit",
    "unhygienic_fragment",
    "duplicate_register",
];

const SYNTHETIC_ARCH: u8 = 0xFE;
const OP_REG_CID_BASE: u32 = 0x0010_0000;
const MEM_BASE_CID_BASE: u32 = 0x0020_0000;
const MEM_INDEX_CID_BASE: u32 = 0x0030_0000;
const MASK_REG_CID: u32 = 0x0040_0000;

/// Run static lints on `unit` when requested by `cli_lint`, `@lint` on `file`,
/// or `@lint` on individual declarations.
pub fn lint_unit(
    file: &File,
    imports: &[File],
    unit: &CompiledUnit,
    cli_lint: bool,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();

    validate_allows(&file.allows, &mut diagnostics);
    for imported in imports {
        validate_file_item_allows(imported, &mut diagnostics);
    }
    validate_file_item_allows(file, &mut diagnostics);

    let file_lint = cli_lint || file.lint;

    // Map template names to their `@lint` / `@allow(...)` annotations.
    let mut template_meta: HashMap<&str, (bool, &[Spanned<String>])> = HashMap::new();
    for source in imports.iter().chain(std::iter::once(file)) {
        for item in &source.items {
            if let Item::Template(tpl) = item {
                template_meta.insert(tpl.name.node.as_str(), (tpl.lint, tpl.allows.as_slice()));
            }
        }
    }

    // 1. Unhygienic splice fragments (root file only).
    if file_lint {
        for item in &file.items {
            if let Item::Fragment(frag) = item
                && frag.params.is_none()
                && !is_allowed(file, &frag.allows, &[], "unhygienic_fragment")
            {
                diagnostics.push(Diagnostic::error(
                    frag.name.span,
                    format!(
                        "lint(unhygienic_fragment): fragment `{}` has no parameter list; declare explicit inputs/outputs `fragment {}(...)` or add `@allow(unhygienic_fragment)`",
                        frag.name.node, frag.name.node
                    ),
                ));
            }
        }
    }

    // 2. Duplicate register `(RegisterId, is_bank)` checks.
    if file_lint {
        let mut seen_regs: HashMap<(RegisterId, bool), (&str, bool)> = HashMap::new();
        for imported in imports {
            for item in &imported.items {
                if let Item::Register(reg) = item
                    && let Some(id) = parse_register_id(reg)
                {
                    seen_regs
                        .entry((id, reg.count.is_some()))
                        .or_insert((reg.name.node.as_str(), true));
                }
            }
        }
        for item in &file.items {
            if let Item::Register(reg) = item
                && let Some(id) = parse_register_id(reg)
            {
                let key = (id, reg.count.is_some());
                if let Some(&(prev_name, from_import)) = seen_regs.get(&key) {
                    if prev_name != reg.name.node.as_str()
                        && !is_allowed(file, &[], &[], "duplicate_register")
                    {
                        let origin = if from_import {
                            "imported register"
                        } else {
                            "earlier register"
                        };
                        diagnostics.push(Diagnostic::error(
                            reg.name.span,
                            format!(
                                "lint(duplicate_register): register `{}` aliases the same canonical RegisterId ({:?} {} arch {} offset {}) as {origin} `{prev_name}`",
                                reg.name.node, id.role, id.cid, id.arch, id.offset
                            ),
                        ));
                    }
                } else {
                    seen_regs.insert(key, (reg.name.node.as_str(), false));
                }
            }
        }
    }

    // Index program AST metadata (span, per-item lint, per-item + template allows).
    struct ProgMeta<'a> {
        span: Span,
        lint: bool,
        allows: &'a [Spanned<String>],
        tpl_allows: &'a [Spanned<String>],
    }
    let mut prog_meta: HashMap<&str, ProgMeta<'_>> = HashMap::new();
    for item in &file.items {
        match item {
            Item::Pattern(pat) => {
                prog_meta.insert(
                    pat.name.node.as_str(),
                    ProgMeta {
                        span: pat.name.span,
                        lint: pat.lint,
                        allows: &pat.allows,
                        tpl_allows: &[],
                    },
                );
            }
            Item::Program(prog) => {
                let (tpl_lint, tpl_allows) = template_meta
                    .get(prog.template.node.as_str())
                    .copied()
                    .unwrap_or((false, &[]));
                prog_meta.insert(
                    prog.symbol.node.as_str(),
                    ProgMeta {
                        span: prog.symbol.span,
                        lint: prog.lint || tpl_lint,
                        allows: &prog.allows,
                        tpl_allows,
                    },
                );
            }
            Item::Subprogram(sub) => {
                prog_meta.insert(
                    sub.name.node.as_str(),
                    ProgMeta {
                        span: sub.name.span,
                        lint: false,
                        allows: &[],
                        tpl_allows: &[],
                    },
                );
            }
            _ => {}
        }
    }

    // Index compiled programs and forms by name.
    let compiled_programs: HashMap<&str, &CompiledProgram> = unit
        .programs
        .iter()
        .map(|p| (p.symbol.as_str(), p))
        .collect();
    let compiled_forms: HashMap<&str, &CompiledForm> = unit
        .forms
        .iter()
        .map(|f| (f.descriptor.name.as_str(), f))
        .collect();

    // Map register name -> RegisterId for resolving fixed operands.
    let mut name_to_reg: HashMap<String, RegisterId> = HashMap::new();
    for (&id, name) in &unit.register_names {
        name_to_reg.insert(name.to_ascii_uppercase(), id);
    }

    // 3. Fault-after-commit check on compiled programs.
    for program in &unit.programs {
        let Some(meta) = prog_meta.get(program.symbol.as_str()) else {
            continue;
        };
        if !(file_lint || meta.lint) {
            continue;
        }
        if is_allowed(file, meta.allows, meta.tpl_allows, "fault_after_commit") {
            continue;
        }
        check_fault_after_commit(program, &unit.forms, meta.span, &mut diagnostics);
    }

    // 4. Form <-> Program cross-checking.
    for item in &file.items {
        let Item::Form(form_ast) = item else {
            continue;
        };
        let Some(&compiled_form) = compiled_forms.get(form_ast.name.node.as_str()) else {
            continue;
        };
        let Some(&compiled_prog) = compiled_programs.get(form_ast.semantic.node.as_str()) else {
            continue;
        };
        let p_meta = prog_meta.get(form_ast.semantic.node.as_str());
        let active = file_lint || p_meta.is_some_and(|m| m.lint);
        if !active {
            continue;
        }
        let inherited_allows = p_meta.map_or(&[][..], |m| m.allows);
        let tpl_allows = p_meta.map_or(&[][..], |m| m.tpl_allows);
        if is_allowed(file, &form_ast.allows, inherited_allows, "form_mismatch")
            || is_allowed(file, &form_ast.allows, tpl_allows, "form_mismatch")
        {
            continue;
        }
        check_form_against_program(
            form_ast,
            compiled_form,
            compiled_prog,
            &name_to_reg,
            &mut diagnostics,
        );
    }

    diagnostics
}

fn validate_allows(allows: &[Spanned<String>], diagnostics: &mut Vec<Diagnostic>) {
    for allow in allows {
        if !KNOWN_LINTS.contains(&allow.node.as_str()) {
            diagnostics.push(Diagnostic::error(
                allow.span,
                format!(
                    "unknown lint `{}` in `@allow(...)`; expected one of: {}",
                    allow.node,
                    KNOWN_LINTS.join(", ")
                ),
            ));
        }
    }
}

fn validate_file_item_allows(file: &File, diagnostics: &mut Vec<Diagnostic>) {
    for item in &file.items {
        match item {
            Item::Template(d) => validate_allows(&d.allows, diagnostics),
            Item::Fragment(d) => validate_allows(&d.allows, diagnostics),
            Item::Pattern(d) => validate_allows(&d.allows, diagnostics),
            Item::Program(d) => validate_allows(&d.allows, diagnostics),
            Item::Form(d) => validate_allows(&d.allows, diagnostics),
            _ => {}
        }
    }
}

fn is_allowed(
    file: &File,
    item_allows: &[Spanned<String>],
    extra_allows: &[Spanned<String>],
    lint: &str,
) -> bool {
    file.allows.iter().any(|a| a.node == lint)
        || item_allows.iter().any(|a| a.node == lint)
        || extra_allows.iter().any(|a| a.node == lint)
}

fn parse_register_id(decl: &RegisterDecl) -> Option<RegisterId> {
    let cid = u32::try_from(decl.cid.node).ok()?;
    let arch = match &decl.arch {
        Some(a) => u8::try_from(a.node).ok()?,
        None => 0,
    };
    let offset = match &decl.offset {
        Some(o) => u16::try_from(o.node).ok()?,
        None => 0,
    };
    let base = match decl.kind.node.as_str() {
        "physical" => RegisterId::physical(cid, arch),
        "flag" => RegisterId::flag(cid, arch),
        "system" => RegisterId::system(cid, arch),
        _ => return None,
    };
    Some(base.at_offset(offset))
}

// ---------------------------------------------------------------------------
// Check 3: Fault-after-commit ordering
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct CommitState {
    /// Earliest uncommitted register/flag/operand write on the current path.
    reg_or_flag_write: Option<&'static str>,
    /// Earliest uncommitted explicit memory store on the current path.
    mem_store: Option<&'static str>,
}

impl CommitState {
    fn merge(self, other: Self) -> Self {
        Self {
            reg_or_flag_write: self.reg_or_flag_write.or(other.reg_or_flag_write),
            mem_store: self.mem_store.or(other.mem_store),
        }
    }
}

fn check_fault_after_commit(
    program: &CompiledProgram,
    forms: &[CompiledForm],
    span: Span,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let prog_ref = program.program.as_program();
    if has_non_atomic_transaction(prog_ref.ops) {
        return;
    }

    // Collect explicit operands that can realize as memory in any form of this program.
    let mut mem_capable_ops = HashSet::new();
    for form in forms {
        if form.descriptor.semantic != program.symbol {
            continue;
        }
        for (idx, op) in form.descriptor.operands.iter().enumerate() {
            if op.kind.admits_memory()
                && !matches!(op.kind, FormOperandKind::Address)
                && !matches!(op.access, FormOperandAccess::Address)
                && let Ok(idx_u8) = u8::try_from(idx)
            {
                mem_capable_ops.insert(idx_u8);
            }
        }
    }

    let mut state = CommitState::default();
    let mut violation: Option<(&'static str, &'static str)> = None;
    let _ = walk_fault_order(prog_ref.ops, &mem_capable_ops, &mut state, &mut violation);

    if let Some((write_desc, fault_desc)) = violation {
        diagnostics.push(Diagnostic::error(
            span,
            format!(
                "lint(fault_after_commit): program `{}` may fault at {fault_desc} after uncommitted {write_desc}; perform loads/checks before architectural writes, add `commit;`, or declare `transaction progressive;` / `@allow(fault_after_commit)`",
                program.symbol
            ),
        ));
    }
}

fn has_non_atomic_transaction(ops: &[architectura_core::MicroOpRef<'_>]) -> bool {
    for op in ops {
        match op {
            architectura_core::MicroOpRef::Transaction {
                model:
                    TransactionModel::Progressive
                    | TransactionModel::PermittedMemorySubset
                    | TransactionModel::Aarch64StructuredStore,
            } => return true,
            architectura_core::MicroOpRef::StaticIf { then, els, .. }
                if has_non_atomic_transaction(then) || has_non_atomic_transaction(els) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Returns `true` when the sequence unconditionally terminates (`Fault` or `Return`).
fn walk_fault_order(
    ops: &[architectura_core::MicroOpRef<'_>],
    mem_capable_ops: &HashSet<u8>,
    state: &mut CommitState,
    violation: &mut Option<(&'static str, &'static str)>,
) -> bool {
    use architectura_core::MicroOpRef;

    for op in ops {
        if violation.is_some() {
            return true;
        }
        match op {
            MicroOpRef::Commit => {
                *state = CommitState::default();
                continue;
            }
            MicroOpRef::StaticIf { pred, then, els } => {
                let mut then_mem = mem_capable_ops.clone();
                let mut else_mem = mem_capable_ops.clone();
                match *pred {
                    BuildPred::OperandIsMemory(op) => {
                        else_mem.remove(&op);
                    }
                    BuildPred::OperandIsRegister(op)
                    | BuildPred::OperandIsImmediate(op)
                    | BuildPred::OperandIsSystemRegister(op) => {
                        then_mem.remove(&op);
                    }
                    _ => {}
                }
                let mut then_state = *state;
                let mut else_state = *state;
                let then_term = walk_fault_order(then, &then_mem, &mut then_state, violation);
                let else_term = walk_fault_order(els, &else_mem, &mut else_state, violation);
                match (then_term, else_term) {
                    (true, true) => return true,
                    (true, false) => *state = else_state,
                    (false, true) => *state = then_state,
                    (false, false) => *state = then_state.merge(else_state),
                }
                continue;
            }
            MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => {
                // Two iterations expose loop-carried write-before-fault hazards.
                for _ in 0..2 {
                    if walk_fault_order(body, mem_capable_ops, state, violation) {
                        return true;
                    }
                    if violation.is_some() {
                        return true;
                    }
                }
                continue;
            }
            _ => {}
        }

        // Check whether `op` can fault before completing.
        let fault_after_reg = match op {
            MicroOpRef::Load { .. }
            | MicroOpRef::LoadLinear { .. }
            | MicroOpRef::LoadContract { .. }
            | MicroOpRef::LoadExcl { .. } => Some(("memory load", true)),
            MicroOpRef::Store { .. }
            | MicroOpRef::StoreCond { .. }
            | MicroOpRef::StoreLinear { .. }
            | MicroOpRef::StoreContract { .. }
            | MicroOpRef::StoreContractCond { .. }
            | MicroOpRef::StoreExcl { .. }
            | MicroOpRef::StoreExclCond { .. } => Some(("memory store", false)),
            MicroOpRef::ProbeWrite { .. } => Some(("probe_write", true)),
            MicroOpRef::AtomicRmw { .. } | MicroOpRef::AtomicCmpxchg { .. } => {
                Some(("atomic memory operation", true))
            }
            MicroOpRef::SegmentAddress { .. } | MicroOpRef::OperandGuestBase { .. } => {
                Some(("segment check", true))
            }
            MicroOpRef::TrapIf { .. }
            | MicroOpRef::TrapIfCode { .. }
            | MicroOpRef::Fault { .. } => Some(("fault/trap check", true)),
            MicroOpRef::ReadOp { op, .. } if mem_capable_ops.contains(op) => {
                Some(("memory operand read", true))
            }
            MicroOpRef::WriteOp { op, .. } | MicroOpRef::WriteMasked { op, .. }
                if mem_capable_ops.contains(op) =>
            {
                Some(("memory operand write", false))
            }
            MicroOpRef::OpaqueIntrinsic { descriptor, .. }
                if match descriptor {
                    OpaqueIntrinsicTemplateRef::Borrowed(s) => {
                        !matches!(s.faults, OpaqueFaultBehaviorRef::None)
                    }
                    OpaqueIntrinsicTemplateRef::Owned(s) => {
                        !matches!(s.faults, OpaqueFaultBehavior::None)
                    }
                } =>
            {
                Some(("faulting opaque intrinsic", true))
            }
            _ => None,
        };

        if let Some((fault_desc, also_invalid_after_store)) = fault_after_reg {
            if let Some(write_desc) = state.reg_or_flag_write {
                *violation = Some((write_desc, fault_desc));
                return true;
            }
            if also_invalid_after_store && let Some(store_desc) = state.mem_store {
                *violation = Some((store_desc, fault_desc));
                return true;
            }
        }

        // Record architectural state mutations.
        match op {
            MicroOpRef::WriteReg { .. }
            | MicroOpRef::WriteRegCond { .. }
            | MicroOpRef::WriteRegComputed { .. }
            | MicroOpRef::WriteRegCondComputed { .. } => {
                state.reg_or_flag_write.get_or_insert("register write");
            }
            MicroOpRef::WriteFlag { .. }
            | MicroOpRef::EmitFlags { .. }
            | MicroOpRef::EmitFlagsEntry { .. } => {
                state.reg_or_flag_write.get_or_insert("flag write");
            }
            MicroOpRef::WriteOp { .. }
            | MicroOpRef::WriteMasked { .. }
            | MicroOpRef::WriteWriteMask { .. }
            | MicroOpRef::ApplyWriteback { .. }
            | MicroOpRef::ApplyWritebackCond { .. } => {
                state.reg_or_flag_write.get_or_insert("operand write");
            }
            MicroOpRef::Store { .. }
            | MicroOpRef::StoreCond { .. }
            | MicroOpRef::StoreLinear { .. }
            | MicroOpRef::StoreContract { .. }
            | MicroOpRef::StoreContractCond { .. }
            | MicroOpRef::StoreExcl { .. }
            | MicroOpRef::StoreExclCond { .. }
            | MicroOpRef::AtomicRmw { .. }
            | MicroOpRef::AtomicCmpxchg { .. } => {
                state.mem_store.get_or_insert("memory store");
            }
            MicroOpRef::Fault { .. } | MicroOpRef::Return(_) => return true,
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Check 4: Form <-> Program cross-checking
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ProgramOperandHints {
    rebased_ops: HashMap<u8, Vec<(RegisterId, u32, u16, u16)>>,
    range_ops: HashMap<u8, (RegisterId, u32)>,
    exact_reg_ops: HashMap<u8, RegisterId>,
    meta_read_ops: HashSet<u8>,
    reg_num_ops: HashSet<u8>,
    read_op_indices: HashSet<u8>,
    eff_addr_ops: HashSet<u8>,
    uses_insn_predicate: bool,
    predicate_cond: Option<Cond>,
    has_binop_entry: bool,
    has_unop_entry: bool,
    has_extend_entry: bool,
    has_flags_entry: bool,
    has_narrow_entry: bool,
}

fn scan_program_hints(program: &SemProgramRef<'_>) -> ProgramOperandHints {
    let mut hints = ProgramOperandHints::default();
    scan_ops_for_hints(program.ops, &mut hints);
    hints
}

fn scan_round_hints(round: RoundSrc, hints: &mut ProgramOperandHints) {
    if let RoundSrc::Operand(op) = round {
        hints.meta_read_ops.insert(op);
    }
}

fn scan_target_hints(target: TargetSpecRef<'_>, hints: &mut ProgramOperandHints) {
    match target {
        TargetSpecRef::Direct(imm) | TargetSpecRef::DirectMode(imm, _) => {
            scan_imm_hints(imm, hints);
        }
        _ => {}
    }
}

fn scan_payload_hints(payload: TrapPayloadSpec, hints: &mut ProgramOperandHints) {
    if let TrapPayloadSpec::EncodedOperand { operand, .. } = payload {
        hints.meta_read_ops.insert(operand);
    }
}

fn scan_ops_for_hints(ops: &[architectura_core::MicroOpRef<'_>], hints: &mut ProgramOperandHints) {
    use architectura_core::MicroOpRef;
    for op in ops {
        match op {
            MicroOpRef::ReadOp { op: idx, w, .. } => {
                hints.read_op_indices.insert(*idx);
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::WriteMasked {
                elem_bits, lanes, ..
            } => {
                scan_imm_hints(*elem_bits, hints);
                scan_imm_hints(*lanes, hints);
            }
            MicroOpRef::BinOpEntry { w, .. } => {
                hints.has_binop_entry = true;
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::VecBinOpEntry {
                elem_bits, lanes, ..
            } => {
                hints.has_binop_entry = true;
                scan_imm_hints(*elem_bits, hints);
                scan_imm_hints(*lanes, hints);
            }
            MicroOpRef::UnOpEntry { w, .. } => {
                hints.has_unop_entry = true;
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::VecUnOpEntry {
                elem_bits, lanes, ..
            } => {
                hints.has_unop_entry = true;
                scan_imm_hints(*elem_bits, hints);
                scan_imm_hints(*lanes, hints);
            }
            MicroOpRef::ExtendEntry { w, .. } => {
                hints.has_extend_entry = true;
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::EmitFlagsEntry { w, .. } => {
                hints.has_flags_entry = true;
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::ReadReg { reg, w, .. }
            | MicroOpRef::WriteReg { reg, w, .. }
            | MicroOpRef::WriteRegCond { reg, w, .. } => {
                if let RegRef::RebasedOperand {
                    operand,
                    base,
                    from_cid,
                    count,
                    xor,
                } = *reg
                {
                    let list = hints.rebased_ops.entry(operand).or_default();
                    let entry = (base, from_cid, count, xor);
                    if !list.contains(&entry) {
                        list.push(entry);
                    }
                }
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::ReadRegComputed { offset, w, .. }
            | MicroOpRef::WriteRegComputed { offset, w, .. }
            | MicroOpRef::WriteRegCondComputed { offset, w, .. } => {
                scan_imm_hints(*offset, hints);
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::EffAddr { op, .. }
            | MicroOpRef::EffOffset { op, .. }
            | MicroOpRef::OperandGuestBase { op, .. }
            | MicroOpRef::MemBase { op, .. }
            | MicroOpRef::MemIndex { op, .. } => {
                hints.eff_addr_ops.insert(*op);
            }
            MicroOpRef::Const { val, w, .. } => {
                scan_imm_hints(*val, hints);
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::VExtract {
                lane, elem_bits, ..
            } => {
                scan_imm_hints(*lane, hints);
                scan_imm_hints(*elem_bits, hints);
            }
            MicroOpRef::VInsert { lane, .. } => {
                scan_imm_hints(*lane, hints);
            }
            MicroOpRef::FpFmaEx { round, w, .. }
            | MicroOpRef::FpBinOpEx { round, w, .. }
            | MicroOpRef::FpUnaryEx { round, w, .. } => {
                scan_round_hints(*round, hints);
                scan_imm_hints(*w, hints);
            }
            MicroOpRef::FpConvertEx {
                round, from, to, ..
            } => {
                scan_round_hints(*round, hints);
                scan_imm_hints(*from, hints);
                scan_imm_hints(*to, hints);
            }
            MicroOpRef::FpToIntEx { round, to, .. } | MicroOpRef::IntToFpEx { round, to, .. } => {
                scan_round_hints(*round, hints);
                scan_imm_hints(*to, hints);
            }
            MicroOpRef::VecFpBinOpEx {
                round,
                elem_bits,
                lanes,
                ..
            }
            | MicroOpRef::VecFpUnaryEx {
                round,
                elem_bits,
                lanes,
                ..
            }
            | MicroOpRef::VecFpFmaEx {
                round,
                elem_bits,
                lanes,
                ..
            } => {
                scan_round_hints(*round, hints);
                scan_imm_hints(*elem_bits, hints);
                scan_imm_hints(*lanes, hints);
            }
            MicroOpRef::VecFpConvertEx {
                round,
                from,
                to,
                lanes,
                ..
            }
            | MicroOpRef::VecFpToIntEx {
                round,
                from,
                to,
                lanes,
                ..
            }
            | MicroOpRef::VecIntToFpEx {
                round,
                from,
                to,
                lanes,
                ..
            } => {
                scan_round_hints(*round, hints);
                scan_imm_hints(*from, hints);
                scan_imm_hints(*to, hints);
                scan_imm_hints(*lanes, hints);
            }
            MicroOpRef::EvalCond { cond, .. } => match *cond {
                architectura_core::CondSrc::Operand(idx) => {
                    hints.meta_read_ops.insert(idx);
                }
                architectura_core::CondSrc::InsnPredicate => {
                    hints.uses_insn_predicate = true;
                }
                _ => {}
            },
            MicroOpRef::Return(effect) => match *effect {
                EffectSpecRef::Jump(target) => scan_target_hints(target, hints),
                EffectSpecRef::Branch { taken, .. } => scan_target_hints(taken, hints),
                EffectSpecRef::Call { target, .. }
                | EffectSpecRef::CallNextInstruction { target, .. } => {
                    scan_target_hints(target, hints);
                }
                EffectSpecRef::Trap { payload, .. }
                | EffectSpecRef::ConditionalTrap { payload, .. } => {
                    scan_payload_hints(payload, hints);
                }
                EffectSpecRef::Switch { cases, default, .. } => {
                    for case in cases {
                        scan_imm_hints(case.target(), hints);
                    }
                    scan_imm_hints(default, hints);
                }
                _ => {}
            },
            MicroOpRef::StaticIf { pred, then, els } => {
                scan_pred_hints(pred, hints);
                scan_ops_for_hints(then, hints);
                scan_ops_for_hints(els, hints);
            }
            MicroOpRef::Unroll { count, body } => {
                scan_imm_hints(*count, hints);
                scan_ops_for_hints(body, hints);
            }
            MicroOpRef::VLoop { max, body, .. } => {
                scan_imm_hints(*max, hints);
                scan_ops_for_hints(body, hints);
            }
            _ => {}
        }
    }
}

fn scan_pred_hints(pred: &BuildPred, hints: &mut ProgramOperandHints) {
    match *pred {
        BuildPred::OperandRegisterIs { op, id } => {
            hints.exact_reg_ops.entry(op).or_insert(id);
        }
        BuildPred::OperandRegisterInRange { op, first, count } => {
            hints.range_ops.entry(op).or_insert((first, count));
        }
        BuildPred::OperandImmZero(op) | BuildPred::OperandImmBit { op, .. } => {
            hints.meta_read_ops.insert(op);
        }
        BuildPred::HasPredicate => {
            hints.uses_insn_predicate = true;
        }
        BuildPred::PredicateIs(cond) => {
            hints.uses_insn_predicate = true;
            hints.predicate_cond.get_or_insert(cond);
        }
        _ => {}
    }
}

fn scan_imm_hints(imm: ImmExprRef<'_>, hints: &mut ProgramOperandHints) {
    match imm {
        ImmExprRef::ImmOfOperand(op)
        | ImmExprRef::SystemRegisterSelectorOfOperand(op)
        | ImmExprRef::OperandLane(op)
        | ImmExprRef::OperandLaneBits(op)
        | ImmExprRef::OperandShift(op)
        | ImmExprRef::OperandRegisterShiftAmount(op)
        | ImmExprRef::OperandRegisterExtendAmount(op) => {
            hints.meta_read_ops.insert(op);
        }
        ImmExprRef::OperandRegNum(op) => {
            hints.reg_num_ops.insert(op);
        }
        ImmExprRef::MemScale(op)
        | ImmExprRef::MemDisp(op)
        | ImmExprRef::MemIndexWidth(op)
        | ImmExprRef::MemSegment(op) => {
            hints.eff_addr_ops.insert(op);
        }
        ImmExprRef::EntryNarrowBits => {
            hints.has_narrow_entry = true;
        }
        ImmExprRef::Add(a, b)
        | ImmExprRef::Sub(a, b)
        | ImmExprRef::Mul(a, b)
        | ImmExprRef::Shl(a, b)
        | ImmExprRef::Shr(a, b)
        | ImmExprRef::And(a, b)
        | ImmExprRef::Xor(a, b)
        | ImmExprRef::Div(a, b) => {
            scan_imm_hints(*a, hints);
            scan_imm_hints(*b, hints);
        }
        ImmExprRef::Mask(a) => scan_imm_hints(*a, hints),
        _ => {}
    }
}

fn synthesize_entry(hints: &ProgramOperandHints) -> SemEntry {
    let op = if hints.has_binop_entry {
        OpKind::Bin(BinOp::Add)
    } else if hints.has_unop_entry {
        OpKind::Un(UnOp::Not)
    } else if hints.has_extend_entry {
        OpKind::Zext
    } else {
        OpKind::None
    };
    let flags = if hints.has_flags_entry {
        FlagBehavior::Add
    } else {
        FlagBehavior::None
    };
    let mut entry = SemEntry::sem("LINT", Pattern::Native, op, flags);
    if hints.has_narrow_entry {
        entry = entry.narrow(8);
    }
    entry
}

struct SyntheticInsn {
    operands: Vec<OperandView>,
    dominant_width: u16,
    mode_bits: u16,
    predicate: Option<Cond>,
    write_mask: Option<WriteMask>,
    is_broadcast: bool,
    broadcast_vec_bits: HashMap<usize, u16>,
    embedded_rounding: Option<RoundMode>,
    sae: bool,
    has_lock: bool,
    rep_prefix: Option<RepPrefix>,
    /// Maps any RegisterId assigned to explicit register operand `i` (or its rebased target) back to `i`.
    reg_id_to_operand: HashMap<RegisterId, usize>,
}

impl InsnView for SyntheticInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, i: usize) -> OperandView {
        self.operands[i].clone()
    }

    fn operand_width(&self) -> u16 {
        self.dominant_width
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        4
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1004
    }

    fn mode_addr_bits(&self) -> Option<u16> {
        Some(self.mode_bits)
    }

    fn predicate(&self) -> Option<Cond> {
        self.predicate
    }

    fn write_mask(&self) -> Option<WriteMask> {
        self.write_mask
    }

    fn is_broadcast(&self) -> bool {
        self.is_broadcast
    }

    fn operand_vector_bits(&self, index: usize) -> Option<u16> {
        self.broadcast_vec_bits.get(&index).copied()
    }

    fn embedded_rounding(&self) -> Option<RoundMode> {
        self.embedded_rounding
    }

    fn suppresses_all_exceptions(&self) -> bool {
        self.sae
    }

    fn has_lock_prefix(&self) -> bool {
        self.has_lock
    }

    fn rep_prefix(&self) -> Option<RepPrefix> {
        self.rep_prefix
    }

    fn operand_size_attribute(&self) -> Option<u16> {
        Some(self.dominant_width.clamp(16, 64))
    }

    fn encoding(&self) -> Option<InsnEncoding> {
        // Valid 4-byte encoding starting with an x87 escape (`0xD8 0xC0`) so
        // both `InsnWord` and `X86FpuOpcode` succeed without verifier rejection.
        InsnEncoding::new(&[0xD8, 0xC0, 0x00, 0x00])
    }
}

fn resolve_fixed_reg_name(
    name: &str,
    name_to_reg: &HashMap<String, RegisterId>,
) -> Option<RegisterId> {
    let upper = name.to_ascii_uppercase();
    if let Some(&id) = name_to_reg.get(&upper) {
        return Some(id);
    }
    match upper.as_str() {
        "AL" | "AX" | "EAX" | "RAX" => Some(RegisterId::physical(0, 0)),
        "AH" => Some(RegisterId::physical(0, 0).at_offset(8)),
        "CL" | "CX" | "ECX" | "RCX" => Some(RegisterId::physical(1, 0)),
        "CH" => Some(RegisterId::physical(1, 0).at_offset(8)),
        "DL" | "DX" | "EDX" | "RDX" => Some(RegisterId::physical(2, 0)),
        "DH" => Some(RegisterId::physical(2, 0).at_offset(8)),
        "BL" | "BX" | "EBX" | "RBX" => Some(RegisterId::physical(3, 0)),
        "BH" => Some(RegisterId::physical(3, 0).at_offset(8)),
        "SPL" | "SP" | "ESP" | "RSP" => Some(RegisterId::physical(4, 0)),
        "BPL" | "BP" | "EBP" | "RBP" => Some(RegisterId::physical(5, 0)),
        "SIL" | "SI" | "ESI" | "RSI" => Some(RegisterId::physical(6, 0)),
        "DIL" | "DI" | "EDI" | "RDI" => Some(RegisterId::physical(7, 0)),
        "ST0" | "ST(0)" => Some(RegisterId::physical(128, 0)),
        "XMM0" | "YMM0" | "ZMM0" => Some(RegisterId::physical(256, 0)),
        "ES" => Some(RegisterId::system(560, 0)),
        "CS" => Some(RegisterId::system(561, 0)),
        "SS" => Some(RegisterId::system(562, 0)),
        "DS" => Some(RegisterId::system(563, 0)),
        "FS" => Some(RegisterId::system(564, 0)),
        "GS" => Some(RegisterId::system(565, 0)),
        _ => None,
    }
}

fn check_form_against_program(
    form_ast: &FormDecl,
    form: &CompiledForm,
    program: &CompiledProgram,
    name_to_reg: &HashMap<String, RegisterId>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let prog_ref = program.program.as_program();
    let hints = scan_program_hints(&prog_ref);
    let entry = synthesize_entry(&hints);

    let modes: Vec<u16> = if form.descriptor.modes.is_empty() {
        vec![64]
    } else {
        form.descriptor.modes.clone()
    };

    // Build concrete realization configurations: `(mode_bits, mem_operand_idx, mask_state, broadcast, er, sae)`.
    #[derive(Clone, Copy)]
    struct RealizationSpec {
        mode_bits: u16,
        mem_operand: Option<usize>,
        mask: Option<bool>, // None = unmasked, Some(false) = merge, Some(true) = zeroing
        broadcast: bool,
        er: bool,
        sae: bool,
    }

    let default_mask = match form.extensions.mask {
        Some(m) if m.availability == FormDecoratorAvailability::Required => Some(false),
        _ => None,
    };
    let primary_mode = *modes.last().unwrap_or(&64);

    let mut specs = Vec::new();
    for &mode_bits in &modes {
        specs.push(RealizationSpec {
            mode_bits,
            mem_operand: None,
            mask: default_mask,
            broadcast: false,
            er: false,
            sae: false,
        });
    }

    for (idx, op) in form.descriptor.operands.iter().enumerate() {
        if op.kind == FormOperandKind::RegisterOrMemory {
            specs.push(RealizationSpec {
                mode_bits: primary_mode,
                mem_operand: Some(idx),
                mask: default_mask,
                broadcast: false,
                er: false,
                sae: false,
            });
        }
    }

    if let Some(mask) = form.extensions.mask
        && mask.availability != FormDecoratorAvailability::Forbidden
    {
        specs.push(RealizationSpec {
            mode_bits: primary_mode,
            mem_operand: None,
            mask: Some(false),
            broadcast: false,
            er: false,
            sae: false,
        });
        if mask.zeroing != FormDecoratorAvailability::Forbidden {
            specs.push(RealizationSpec {
                mode_bits: primary_mode,
                mem_operand: None,
                mask: Some(true),
                broadcast: false,
                er: false,
                sae: false,
            });
        }
    }

    if let Some(evex_b) = form.extensions.evex_b
        && evex_b.availability != FormDecoratorAvailability::Forbidden
    {
        match evex_b.meaning {
            FormEvexBMeaning::Broadcast { operand, .. } => {
                specs.push(RealizationSpec {
                    mode_bits: primary_mode,
                    mem_operand: Some(usize::from(operand)),
                    mask: default_mask,
                    broadcast: true,
                    er: false,
                    sae: false,
                });
            }
            FormEvexBMeaning::EmbeddedRounding => {
                specs.push(RealizationSpec {
                    mode_bits: primary_mode,
                    mem_operand: None,
                    mask: default_mask,
                    broadcast: false,
                    er: true,
                    sae: false,
                });
            }
            FormEvexBMeaning::SuppressAllExceptions => {
                specs.push(RealizationSpec {
                    mode_bits: primary_mode,
                    mem_operand: None,
                    mask: default_mask,
                    broadcast: false,
                    er: false,
                    sae: true,
                });
            }
            FormEvexBMeaning::BroadcastOrRegister {
                operand, register, ..
            } => {
                specs.push(RealizationSpec {
                    mode_bits: primary_mode,
                    mem_operand: Some(usize::from(operand)),
                    mask: default_mask,
                    broadcast: true,
                    er: false,
                    sae: false,
                });
                specs.push(RealizationSpec {
                    mode_bits: primary_mode,
                    mem_operand: None,
                    mask: default_mask,
                    broadcast: false,
                    er: matches!(register, FormEvexBRegisterMeaning::EmbeddedRounding),
                    sae: matches!(register, FormEvexBRegisterMeaning::SuppressAllExceptions),
                });
            }
            _ => {}
        }
    }

    let op_count = form.descriptor.operands.len();
    let mut op_ever_read = vec![false; op_count];
    let mut op_ever_merge_read = vec![false; op_count];
    let mut op_ever_written = vec![false; op_count];
    let mut mem_op_ever_read = vec![false; op_count];
    let mut mem_op_ever_written = vec![false; op_count];
    let mut any_unknown_regs = false;
    let mut any_unknown_mem = false;
    let mut any_unknown_flags = false;
    let mut only_unconditional_trap_or_fault = true;
    let mut flags_read: HashSet<Flag> = HashSet::new();
    let mut flags_written: HashSet<Flag> = HashSet::new();
    let mut any_verified = false;

    for spec in &specs {
        let insns = build_synthetic_insns(
            form,
            &hints,
            name_to_reg,
            spec.mode_bits,
            spec.mem_operand,
            spec.mask,
            spec.broadcast,
            spec.er,
            spec.sae,
        );
        // Try candidate dominant widths until one passes per-insn verification.
        let mut summary_opt: Option<(ProgramEffectSummary, SyntheticInsn)> = None;
        for insn in insns {
            if let Ok(summary) =
                architectura_core::infer_program_effects_for_insn(&prog_ref, &insn, &entry)
            {
                summary_opt = Some((summary, insn));
                break;
            }
        }
        let Some((summary, insn)) = summary_opt else {
            continue;
        };
        any_verified = true;

        if summary
            .unknown_dimensions
            .contains(EffectDimensions::REGISTERS)
            || summary.register_effects.iter().any(|e| {
                matches!(
                    e.target,
                    ProgramRegisterTarget::AllRegisters
                        | ProgramRegisterTarget::AllArchitecturalState
                )
            })
        {
            any_unknown_regs = true;
        }
        if summary
            .unknown_dimensions
            .contains(EffectDimensions::MEMORY)
        {
            any_unknown_mem = true;
        }
        if summary.unknown_dimensions.contains(EffectDimensions::FLAGS) {
            any_unknown_flags = true;
        }
        if summary.control_effects.iter().any(|(ctrl, _)| {
            !matches!(
                ctrl,
                architectura_core::program_effects::ProgramControlEffect::Trap
                    | architectura_core::program_effects::ProgramControlEffect::Fault
            )
        }) {
            only_unconditional_trap_or_fault = false;
        }

        let is_merge_masked_on = |op_idx: usize| -> bool {
            spec.mask == Some(false)
                && form
                    .extensions
                    .mask
                    .is_some_and(|m| usize::from(m.operand) == op_idx)
        };

        for reg_eff in &summary.register_effects {
            match reg_eff.target {
                ProgramRegisterTarget::Slice(desc) => {
                    if let Some(&op_idx) = insn.reg_id_to_operand.get(&desc.id) {
                        match reg_eff.kind {
                            ProgramRegisterEffectKind::Read => {
                                if is_merge_masked_on(op_idx) {
                                    op_ever_merge_read[op_idx] = true;
                                } else {
                                    op_ever_read[op_idx] = true;
                                }
                            }
                            ProgramRegisterEffectKind::Write
                            | ProgramRegisterEffectKind::Undefined
                            | ProgramRegisterEffectKind::ConservativeClobber => {
                                op_ever_written[op_idx] = true;
                            }
                            ProgramRegisterEffectKind::Preserved => {}
                        }
                    }
                }
                ProgramRegisterTarget::Storage(id) => {
                    if let Some(&op_idx) = insn.reg_id_to_operand.get(&id) {
                        match reg_eff.kind {
                            ProgramRegisterEffectKind::Read => op_ever_read[op_idx] = true,
                            ProgramRegisterEffectKind::Write
                            | ProgramRegisterEffectKind::Undefined
                            | ProgramRegisterEffectKind::ConservativeClobber => {
                                op_ever_written[op_idx] = true;
                            }
                            ProgramRegisterEffectKind::Preserved => {}
                        }
                    }
                }
                ProgramRegisterTarget::DecodedOperand { operand, .. } => {
                    let op_idx = usize::from(operand);
                    if op_idx < op_count {
                        match reg_eff.kind {
                            ProgramRegisterEffectKind::Read => op_ever_read[op_idx] = true,
                            ProgramRegisterEffectKind::Write
                            | ProgramRegisterEffectKind::Undefined
                            | ProgramRegisterEffectKind::ConservativeClobber => {
                                op_ever_written[op_idx] = true;
                            }
                            ProgramRegisterEffectKind::Preserved => {}
                        }
                    }
                }
                _ => {}
            }
        }

        for mem_eff in &summary.memory_effects {
            if let ProgramMemorySource::DecodedOperand(op)
            | ProgramMemorySource::StructuredOperand(op) = mem_eff.source
            {
                let op_idx = usize::from(op);
                if op_idx < op_count {
                    match mem_eff.kind {
                        MemoryEventKind::Read | MemoryEventKind::LoadExclusive => {
                            op_ever_read[op_idx] = true;
                            mem_op_ever_read[op_idx] = true;
                        }
                        MemoryEventKind::Write
                        | MemoryEventKind::WriteProbe
                        | MemoryEventKind::StoreExclusive => {
                            op_ever_written[op_idx] = true;
                            mem_op_ever_written[op_idx] = true;
                        }
                        MemoryEventKind::ReadModifyWrite | MemoryEventKind::CompareExchange => {
                            op_ever_read[op_idx] = true;
                            op_ever_written[op_idx] = true;
                            mem_op_ever_read[op_idx] = true;
                            mem_op_ever_written[op_idx] = true;
                        }
                        _ => {}
                    }
                }
            } else if matches!(
                mem_eff.source,
                ProgramMemorySource::ExplicitAddress | ProgramMemorySource::Opaque
            ) {
                // Programs that compute `let addr = effective_address operand i` and
                // then `load(addr)` / `store(addr, ...)` (or pass `addr` to a memory-bearing
                // opaque intrinsic) access memory through `i`. When operand `i` is declared
                // as `address`, the operand itself only supplies the base address.
                for &eff_op in &hints.eff_addr_ops {
                    let op_idx = usize::from(eff_op);
                    if op_idx < op_count && matches!(insn.operands[op_idx], OperandView::Memory(_))
                    {
                        let declared_access = form.descriptor.operands[op_idx].access;
                        if declared_access == FormOperandAccess::Address {
                            op_ever_read[op_idx] = true;
                            continue;
                        }
                        let is_opaque = mem_eff.source == ProgramMemorySource::Opaque;
                        match mem_eff.kind {
                            MemoryEventKind::Read | MemoryEventKind::LoadExclusive => {
                                if !is_opaque
                                    || matches!(
                                        declared_access,
                                        FormOperandAccess::Read | FormOperandAccess::ReadWrite
                                    )
                                {
                                    op_ever_read[op_idx] = true;
                                    mem_op_ever_read[op_idx] = true;
                                }
                            }
                            MemoryEventKind::Write
                            | MemoryEventKind::WriteProbe
                            | MemoryEventKind::StoreExclusive => {
                                if !is_opaque || declared_access.writes() {
                                    op_ever_written[op_idx] = true;
                                    mem_op_ever_written[op_idx] = true;
                                }
                            }
                            MemoryEventKind::ReadModifyWrite | MemoryEventKind::CompareExchange => {
                                op_ever_read[op_idx] = true;
                                op_ever_written[op_idx] = true;
                                mem_op_ever_read[op_idx] = true;
                                mem_op_ever_written[op_idx] = true;
                            }
                            _ => {
                                // Cache maintenance / prefetch events on `eff_addr_ops` consume
                                // a `read`/`address` operand, while a no-read/ordering hint on a
                                // `write` memory operand accompanies the store without reading data.
                                if !declared_access.writes() {
                                    op_ever_read[op_idx] = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        for flag_eff in &summary.flag_effects {
            match flag_eff.target {
                ProgramFlagTarget::Conceptual(flag) => match flag_eff.kind {
                    ProgramFlagEffectKind::Read => {
                        flags_read.insert(flag);
                    }
                    ProgramFlagEffectKind::Write
                    | ProgramFlagEffectKind::Undefined
                    | ProgramFlagEffectKind::ConservativeClobber => {
                        flags_written.insert(flag);
                    }
                    ProgramFlagEffectKind::Preserved => {}
                },
                ProgramFlagTarget::AllFlags | ProgramFlagTarget::AllArchitecturalState => {
                    any_unknown_flags = true;
                }
                _ => {}
            }
        }
    }

    if !any_verified {
        return;
    }

    // Account for immediate operand reads (`ReadOp` on `Immediate`/`Relative` emits no register/memory effect)
    // and meta-level operand reads (`imm_of_operand(i)`, `operand_reg_num(i)`, `effective_address operand i`).
    for &op in &hints.read_op_indices {
        let idx = usize::from(op);
        if idx < op_count
            && matches!(
                form.descriptor.operands[idx].kind,
                FormOperandKind::Immediate | FormOperandKind::Relative
            )
        {
            op_ever_read[idx] = true;
        }
    }
    for &op in &hints.meta_read_ops {
        let idx = usize::from(op);
        if idx < op_count {
            op_ever_read[idx] = true;
        }
    }
    for &op in &hints.reg_num_ops {
        let idx = usize::from(op);
        if idx < op_count {
            let access = form.descriptor.operands[idx].access;
            if matches!(
                access,
                FormOperandAccess::Read | FormOperandAccess::ReadWrite
            ) {
                op_ever_read[idx] = true;
            }
            if access.writes() {
                op_ever_written[idx] = true;
            }
        }
    }
    for &op in &hints.eff_addr_ops {
        let idx = usize::from(op);
        if idx < op_count
            && matches!(
                form.descriptor.operands[idx].access,
                FormOperandAccess::Address
            )
        {
            op_ever_read[idx] = true;
        }
    }

    let is_nop_or_hint = only_unconditional_trap_or_fault
        || matches!(
            form.descriptor.lowering.as_deref(),
            Some("nop" | "prefetch" | "hint" | "cache_flush")
        );

    // Cross-check each explicit operand.
    for (idx, op) in form.descriptor.operands.iter().enumerate() {
        if is_nop_or_hint {
            break;
        }
        let op_span = form_ast
            .operands
            .get(idx)
            .map_or(form_ast.name.span, |o| o.span);
        let is_fixed = form
            .extensions
            .fixed_operands
            .iter()
            .any(|f| usize::from(f.operand) == idx);
        let is_special_bank = matches!(
            op.register_class,
            FormRegisterClass::X87 | FormRegisterClass::Tile | FormRegisterClass::System
        );

        // Program reads an operand declared `write`-only?
        if op.access == FormOperandAccess::Write && op_ever_read[idx] && !is_fixed {
            diagnostics.push(Diagnostic::error(
                op_span,
                format!(
                    "lint(form_mismatch): form `{}` declares operand {idx} as `write`, but program `{}` reads its value",
                    form.descriptor.name, program.symbol
                ),
            ));
        }

        // Program writes an operand declared `read`, `address`, or `predicate`?
        if !op.access.writes() && op_ever_written[idx] && !is_fixed {
            diagnostics.push(Diagnostic::error(
                op_span,
                format!(
                    "lint(form_mismatch): form `{}` declares operand {idx} as `{:?}`, but program `{}` writes to it",
                    form.descriptor.name, op.access, program.symbol
                ),
            ));
        }

        if !any_unknown_regs && !is_fixed && !is_special_bank {
            // Form declares `write` or `read_write`, but program never writes operand `idx`.
            if op.access.writes() && !op_ever_written[idx] {
                diagnostics.push(Diagnostic::error(
                    op_span,
                    format!(
                        "lint(form_mismatch): form `{}` declares operand {idx} as writable (`{:?}`), but program `{}` never writes operand {idx}",
                        form.descriptor.name, op.access, program.symbol
                    ),
                ));
            }

            // Form declares `read`, `address`, or `predicate`, but program never reads operand `idx`.
            if matches!(
                op.access,
                FormOperandAccess::Read | FormOperandAccess::Address
            ) && !op_ever_read[idx]
            {
                diagnostics.push(Diagnostic::error(
                    op_span,
                    format!(
                        "lint(form_mismatch): form `{}` declares operand {idx} as `{:?}`, but program `{}` never reads operand {idx}",
                        form.descriptor.name, op.access, program.symbol
                    ),
                ));
            }

            // Form declares `read_write`, check that operand `idx` is actually read (unless partial-register preserve).
            let preserves_upper = op.register_write.is_some_and(|rw| {
                rw.extension == architectura_core::FormRegisterWriteExtension::Preserve
            }) || form.extensions.upper_lane_writes.iter().any(|u| {
                usize::from(u.operand) == idx
                    && u.behavior == architectura_core::FormUpperLaneBehavior::Preserve
            }) || (op.register_class == FormRegisterClass::GeneralPurpose
                && op.bits < 32);

            if op.access == FormOperandAccess::ReadWrite
                && !op_ever_read[idx]
                && !op_ever_merge_read[idx]
                && !preserves_upper
            {
                diagnostics.push(Diagnostic::error(
                    op_span,
                    format!(
                        "lint(form_mismatch): form `{}` declares operand {idx} as `read_write`, but program `{}` overwrites operand {idx} without reading its prior value",
                        form.descriptor.name, program.symbol
                    ),
                ));
            }
        }
    }

    // Cross-check `memory operand N` declarations when `memory_effects` are authored on the form.
    if !any_unknown_mem && !form.extensions.memory_effects.is_empty() {
        for idx in 0..op_count {
            let declared = form.extensions.memory_effects.iter().find(
                |m| matches!(m.target, FormMemoryTarget::Operand(op) if usize::from(op) == idx),
            );
            if (mem_op_ever_read[idx] || mem_op_ever_written[idx]) && declared.is_none() {
                diagnostics.push(Diagnostic::error(
                    form_ast.name.span,
                    format!(
                        "lint(form_mismatch): form `{}` performs memory access through operand {idx} in program `{}`, but omits `memory operand {idx} ...;`",
                        form.descriptor.name, program.symbol
                    ),
                ));
            }
            if let Some(mem_decl) = declared {
                if mem_op_ever_read[idx]
                    && !matches!(
                        mem_decl.access,
                        FormOperandAccess::Read | FormOperandAccess::ReadWrite
                    )
                {
                    diagnostics.push(Diagnostic::error(
                        form_ast.name.span,
                        format!(
                            "lint(form_mismatch): form `{}` declares `memory operand {idx}` without read access, but program `{}` loads from operand {idx}",
                            form.descriptor.name, program.symbol
                        ),
                    ));
                }
                if mem_op_ever_written[idx] && !mem_decl.access.writes() {
                    diagnostics.push(Diagnostic::error(
                        form_ast.name.span,
                        format!(
                            "lint(form_mismatch): form `{}` declares `memory operand {idx}` without write access, but program `{}` stores to operand {idx}",
                            form.descriptor.name, program.symbol
                        ),
                    ));
                }
            }
        }
    }

    // Cross-check explicit `implicit "..." flag` declarations when the form authors conceptual
    // status-flag implicits (and does not declare an `ArchitectureState` or whole-`RFLAGS` catch-all).
    let flag_implicits: Vec<_> = form
        .extensions
        .implicit_operands
        .iter()
        .filter(|imp| {
            imp.kind == FormImplicitOperandKind::Flag && is_conceptual_status_flag_name(&imp.name)
        })
        .collect();
    let has_state_catchall = form.extensions.implicit_operands.iter().any(|imp| {
        imp.kind == FormImplicitOperandKind::ArchitectureState
            || matches!(
                imp.name.to_ascii_uppercase().as_str(),
                "RFLAGS" | "EFLAGS" | "FLAGS" | "NZCV"
            )
    });

    if !any_unknown_flags && !flag_implicits.is_empty() && !has_state_catchall {
        for &flag in &flags_written {
            let expected = conceptual_flag_names(flag);
            let covered = flag_implicits.iter().any(|imp| {
                expected.contains(&imp.name.to_ascii_uppercase().as_str()) && imp.access.writes()
            });
            if !covered {
                diagnostics.push(Diagnostic::error(
                    form_ast.name.span,
                    format!(
                        "lint(form_mismatch): program `{}` writes/modifies status flag `{}` (`{:?}`), which is missing write access in form `{}`'s `implicit` flag declarations",
                        program.symbol, expected[0], flag, form.descriptor.name
                    ),
                ));
            }
        }
        for &flag in &flags_read {
            let expected = conceptual_flag_names(flag);
            let covered = flag_implicits.iter().any(|imp| {
                expected.contains(&imp.name.to_ascii_uppercase().as_str())
                    && matches!(
                        imp.access,
                        FormOperandAccess::Read | FormOperandAccess::ReadWrite
                    )
            });
            if !covered {
                diagnostics.push(Diagnostic::error(
                    form_ast.name.span,
                    format!(
                        "lint(form_mismatch): program `{}` reads status flag `{}` (`{:?}`), which is missing read access in form `{}`'s `implicit` flag declarations",
                        program.symbol, expected[0], flag, form.descriptor.name
                    ),
                ));
            }
        }
    }
}

fn is_conceptual_status_flag_name(name: &str) -> bool {
    matches!(
        name.to_ascii_uppercase().as_str(),
        "CF" | "CARRY"
            | "C"
            | "ZF"
            | "ZERO"
            | "Z"
            | "SF"
            | "SIGN"
            | "N"
            | "OF"
            | "OVERFLOW"
            | "V"
            | "PF"
            | "PARITY"
            | "AF"
            | "AUX_CARRY"
    )
}

fn conceptual_flag_names(flag: Flag) -> &'static [&'static str] {
    match flag {
        Flag::Carry => &["CF", "CARRY", "C"],
        Flag::Zero => &["ZF", "ZERO", "Z"],
        Flag::Sign => &["SF", "SIGN", "N"],
        Flag::Overflow => &["OF", "OVERFLOW", "V"],
        Flag::Parity => &["PF", "PARITY"],
        Flag::AuxCarry => &["AF", "AUX_CARRY"],
        _ => &[],
    }
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_insns(
    form: &CompiledForm,
    hints: &ProgramOperandHints,
    name_to_reg: &HashMap<String, RegisterId>,
    mode_bits: u16,
    mem_operand: Option<usize>,
    mask_zeroing: Option<bool>,
    broadcast: bool,
    er: bool,
    sae: bool,
) -> Vec<SyntheticInsn> {
    let mut operands = Vec::with_capacity(form.descriptor.operands.len());
    let mut reg_id_to_operand = HashMap::new();
    let mut broadcast_vec_bits = HashMap::new();

    let broadcast_elem_bits = form.extensions.evex_b.and_then(|b| match b.meaning {
        FormEvexBMeaning::Broadcast {
            operand,
            element_bits,
        }
        | FormEvexBMeaning::BroadcastOrRegister {
            operand,
            element_bits,
            ..
        } if mem_operand == Some(usize::from(operand)) && broadcast => Some(element_bits),
        _ => None,
    });

    for (idx, op) in form.descriptor.operands.iter().enumerate() {
        let idx_u8 = idx as u8;
        let as_memory = match op.kind {
            FormOperandKind::Memory | FormOperandKind::Address => true,
            FormOperandKind::RegisterOrMemory => mem_operand == Some(idx),
            FormOperandKind::Register | FormOperandKind::Immediate | FormOperandKind::Relative => {
                false
            }
            _ => false,
        };

        if as_memory {
            let alt_bits = form
                .extensions
                .operand_alternatives
                .iter()
                .find(|alt| usize::from(alt.operand) == idx && alt.kind.admits_memory())
                .map(|alt| alt.bits);
            let mem_bits = if broadcast {
                if let Some(eb) = broadcast_elem_bits {
                    broadcast_vec_bits.insert(idx, op.bits);
                    eb
                } else {
                    alt_bits.unwrap_or(op.bits)
                }
            } else {
                alt_bits.unwrap_or(op.bits)
            };
            let base = RegisterDesc::new(
                RegisterId::physical(MEM_BASE_CID_BASE + idx as u32, SYNTHETIC_ARCH),
                mode_bits,
            );
            let index = form
                .extensions
                .vsib
                .iter()
                .find(|v| usize::from(v.operand) == idx)
                .map(|v| {
                    (
                        RegisterDesc::new(
                            RegisterId::physical(MEM_INDEX_CID_BASE + idx as u32, SYNTHETIC_ARCH),
                            v.vector_bits,
                        ),
                        1u8,
                    )
                });
            let mut mem = MemoryView::base(base, mem_bits.max(8));
            mem.index = index;
            operands.push(OperandView::Memory(mem));
            continue;
        }

        match op.kind {
            FormOperandKind::Immediate | FormOperandKind::Relative => {
                let raw_val = form
                    .extensions
                    .immediate_constants
                    .iter()
                    .find(|c| usize::from(c.operand) == idx)
                    .map_or(0u64, |c| c.value as u64);
                let width = op.bits.clamp(1, 64);
                let masked = if width >= 64 {
                    raw_val
                } else {
                    raw_val & ((1u64 << width) - 1)
                };
                let imm = DecodedImmediate::try_from_u64(masked, width)
                    .unwrap_or_else(|_| DecodedImmediate::try_from_u64(0, 8).expect("valid imm8"));
                operands.push(OperandView::Immediate(imm));
            }
            _ if op.register_class == FormRegisterClass::System => {
                let width = op.bits.clamp(1, 64);
                let sel = SystemRegisterSelector::try_new(Architecture(0), (idx as u64) & 1, width)
                    .expect("valid system selector");
                operands.push(OperandView::SystemRegister(sel));
            }
            _ => {
                let fixed_name = form
                    .extensions
                    .fixed_operands
                    .iter()
                    .find(|f| usize::from(f.operand) == idx)
                    .map(|f| f.register.as_str());

                let reg_id = if let Some(rebased_list) = hints.rebased_ops.get(&idx_u8)
                    && let Some(&(base, from_cid, count, _)) = rebased_list.first()
                {
                    let step = ((idx as u32) * 2) % u32::from(count.max(1));
                    let cid = from_cid + step;
                    for &(b, _, _, xor) in rebased_list {
                        if xor == 0 {
                            let rebased_id = RegisterId {
                                cid: b.cid + step,
                                ..b
                            };
                            reg_id_to_operand.insert(rebased_id, idx);
                        }
                    }
                    RegisterId {
                        cid,
                        arch: base.arch,
                        offset: 0,
                        role: base.role,
                    }
                } else if let Some(name) = fixed_name
                    && let Some(id) = resolve_fixed_reg_name(name, name_to_reg)
                {
                    id
                } else if let Some(&id) = hints.exact_reg_ops.get(&idx_u8) {
                    id
                } else if let Some(&(first, count)) = hints.range_ops.get(&idx_u8) {
                    RegisterId {
                        cid: first.cid + ((idx as u32) % count.max(1)),
                        ..first
                    }
                } else {
                    RegisterId::physical(OP_REG_CID_BASE + idx as u32, SYNTHETIC_ARCH)
                };

                reg_id_to_operand.insert(reg_id, idx);
                operands.push(OperandView::Register(RegisterDesc::new(
                    reg_id,
                    op.bits.max(1),
                )));
            }
        }
    }

    let write_mask = mask_zeroing.map(|zeroing| WriteMask {
        reg: RegisterId::physical(MASK_REG_CID, SYNTHETIC_ARCH),
        zeroing,
    });
    let has_lock = form.extensions.prefixes.lock == FormDecoratorAvailability::Required;
    let rep_prefix = if form.extensions.prefixes.rep == FormDecoratorAvailability::Required {
        Some(RepPrefix::Rep)
    } else if form.extensions.prefixes.repne == FormDecoratorAvailability::Required {
        Some(RepPrefix::RepNe)
    } else {
        None
    };

    // Candidate dominant operand widths: operand 0, max non-imm operand width, mode_bits.
    let mut candidate_widths = Vec::new();
    if let Some(first) = form.descriptor.operands.first() {
        candidate_widths.push(first.bits.max(8));
    }
    if let Some(max_op) = form
        .descriptor
        .operands
        .iter()
        .filter(|o| !matches!(o.kind, FormOperandKind::Immediate))
        .map(|o| o.bits)
        .max()
        && !candidate_widths.contains(&max_op)
    {
        candidate_widths.push(max_op.max(8));
    }
    if !candidate_widths.contains(&mode_bits) {
        candidate_widths.push(mode_bits);
    }

    let predicate = hints
        .uses_insn_predicate
        .then(|| hints.predicate_cond.unwrap_or(Cond::Eq));

    candidate_widths
        .into_iter()
        .map(|dominant_width| SyntheticInsn {
            operands: operands.clone(),
            dominant_width,
            mode_bits,
            predicate,
            write_mask,
            is_broadcast: broadcast,
            broadcast_vec_bits: broadcast_vec_bits.clone(),
            embedded_rounding: er.then_some(RoundMode::Nearest),
            sae,
            has_lock,
            rep_prefix,
            reg_id_to_operand: reg_id_to_operand.clone(),
        })
        .collect()
}
