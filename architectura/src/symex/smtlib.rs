//! Deterministic SMT-LIB2 (`QF_BV`) export and in-process equivalence checking
//! for [`ProofObligation`] and [`InstructionValidationObligation`].
//!
//! Every exported script uses pure SMT-LIB 2.6 `QF_BV` (`declare-const`,
//! `define-fun`, standard fixed-width bitvectors) with exact Architectura
//! partial-operation definedness guards (`_def` booleans) and architectural
//! choice domain constraints.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::{self, Write as _};

use architectura_core::{BinOp, ChoiceKey, ChoiceKind, ChoiceScope, CmpOp, ExactBitVec, UnOp};
use bitwright::engine::{Allowance, Engine, Run};
use bitwright::{BitVec, Context, Expr, Query, SymbolKey, Truth, Width};

use crate::symex::guarded::Value as Meaning;
use crate::symex::shadow::{compare, unary};
use crate::symex::{
    InstructionValidationChoiceQuantifier, InstructionValidationObligation, ProofChoice,
    ProofChoiceDomain, ProofObligation, ProofObligationError, ProofObligationLimits,
    ProofOutputKind, ProofRootKind, ProofTerm, ProofTermName, ProofTermOp,
};

/// Formatting and assertion options for exporting a single obligation to
/// SMT-LIB2 (`QF_BV`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmtLibConfig {
    /// Optional `(set-logic ...)` header. Defaults to `Some("QF_BV")`.
    pub set_logic: Option<String>,
    /// Emit `(check-sat)` at the end of the script. Defaults to `true`.
    pub emit_check_sat: bool,
    /// Emit `(get-model)` after `(check-sat)`. Defaults to `false`.
    pub emit_get_model: bool,
    /// Emit descriptive `; ...` comments naming inputs, choices, and outputs.
    pub emit_comments: bool,
    /// Assert every [`ProofRootKind::Assumption`] root (`t = #b1` and defined).
    pub assert_assumptions: bool,
    /// Assert every [`ProofRootKind::Definedness`] root (`t = #b1`).
    pub assert_definedness_roots: bool,
}

impl Default for SmtLibConfig {
    fn default() -> Self {
        Self {
            set_logic: Some("QF_BV".to_owned()),
            emit_check_sat: true,
            emit_get_model: false,
            emit_comments: true,
            assert_assumptions: true,
            assert_definedness_roots: true,
        }
    }
}

/// Options for exporting an SMT-LIB2 refutation query checking whether two
/// [`ProofObligation`]s agree on their observable outputs.
///
/// The emitted query asserts the negation of equivalence: `unsat` proves the
/// obligations equivalent under the selected domains and path assumptions,
/// while `sat` yields a counterexample model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmtLibEquivConfig {
    /// Unlike single-obligation export, equivalence leaves definedness roots
    /// unasserted by default. Forcing both sides to be defined would exclude
    /// the very inputs on which output validity differs. Set
    /// `assert_definedness_roots` only for an explicitly restricted domain.
    pub smtlib: SmtLibConfig,
    /// Explicit subset of outputs to compare. When `None`, the sorted union of
    /// outputs from both obligations is checked.
    pub outputs: Option<Vec<ProofOutputKind>>,
    /// Unify choices with identical `(kind, scope, correlation, occurrence)`
    /// across both obligations when widths match. Both domain restrictions
    /// apply to the shared choice, so disjoint domains make the query vacuous.
    /// Leave `false` when comparing independent sequences.
    pub correlate_choices: bool,
    /// Require both sides to agree on definedness (`lhs_def == rhs_def`) as
    /// well as on values wherever defined. Defaults to `true`.
    pub check_definedness: bool,
    /// Reject obligations whose output sets differ instead of treating a
    /// register untouched by one side as preserving its initial architectural
    /// value. Defaults to `false`.
    pub require_matching_outputs: bool,
}

impl Default for SmtLibEquivConfig {
    fn default() -> Self {
        Self {
            smtlib: SmtLibConfig {
                assert_definedness_roots: false,
                ..SmtLibConfig::default()
            },
            outputs: None,
            correlate_choices: false,
            check_definedness: true,
            require_matching_outputs: false,
        }
    }
}

/// Errors produced while exporting obligations to SMT-LIB2 or checking
/// obligation equivalence.
#[derive(Debug)]
#[non_exhaustive]
pub enum SmtLibError {
    /// The input obligation failed structural validation.
    Validation(ProofObligationError),
    /// A term declared an invalid zero bit width.
    InvalidWidth { term: ProofTermName, bits: u16 },
    /// A term referenced another term not defined earlier in topological order.
    MissingTerm { term: ProofTermName },
    /// A binary operator has no exact `QF_BV` translation (e.g. floating point).
    UnsupportedBinOp { term: ProofTermName, op: BinOp },
    /// A unary operator has no exact `QF_BV` translation.
    UnsupportedUnOp { term: ProofTermName, op: UnOp },
    /// A comparison operator has no exact `QF_BV` translation (e.g. float cmp).
    UnsupportedCmpOp { term: ProofTermName, op: CmpOp },
    /// A semantic projection cannot be lowered to `QF_BV` without an explicit
    /// theory expansion.
    UnsupportedSemanticProjection {
        term: ProofTermName,
        namespace: String,
        operation: String,
        revision: u32,
    },
    /// Two obligations declared the same named input with different widths.
    InputWidthMismatch {
        name: String,
        lhs_bits: u16,
        rhs_bits: u16,
    },
    /// Two obligations declared the same output with different widths.
    OutputWidthMismatch {
        output: ProofOutputKind,
        lhs_bits: u16,
        rhs_bits: u16,
    },
    /// One obligation exposed a non-register output (or unmatched register when
    /// `require_matching_outputs` is set) that the other side lacks.
    MissingOutput {
        output: ProofOutputKind,
        side: &'static str,
    },
    /// No outputs were selected for an equivalence query.
    EmptyEquivalenceQuery,
}

impl fmt::Display for SmtLibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(error) => write!(f, "invalid proof obligation: {error}"),
            Self::InvalidWidth { term, bits } => {
                write!(f, "term {term} has invalid bit width {bits}")
            }
            Self::MissingTerm { term } => write!(f, "unknown proof term {term}"),
            Self::UnsupportedBinOp { term, op } => {
                write!(f, "term {term} uses non-QF_BV binary op {op:?}")
            }
            Self::UnsupportedUnOp { term, op } => {
                write!(f, "term {term} uses non-QF_BV unary op {op:?}")
            }
            Self::UnsupportedCmpOp { term, op } => {
                write!(f, "term {term} uses non-QF_BV comparison {op:?}")
            }
            Self::UnsupportedSemanticProjection {
                term,
                namespace,
                operation,
                revision,
            } => write!(
                f,
                "term {term} uses semantic projection {namespace}.{operation}@{revision}, which has no direct QF_BV lowering"
            ),
            Self::InputWidthMismatch {
                name,
                lhs_bits,
                rhs_bits,
            } => write!(
                f,
                "shared input {name:?} has width {lhs_bits} on lhs and {rhs_bits} on rhs"
            ),
            Self::OutputWidthMismatch {
                output,
                lhs_bits,
                rhs_bits,
            } => write!(
                f,
                "output {output:?} has width {lhs_bits} on lhs and {rhs_bits} on rhs"
            ),
            Self::MissingOutput { output, side } => {
                write!(f, "output {output:?} is missing on {side}")
            }
            Self::EmptyEquivalenceQuery => {
                f.write_str("equivalence query has no observable outputs to compare")
            }
        }
    }
}

impl std::error::Error for SmtLibError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Validation(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ProofObligationError> for SmtLibError {
    fn from(value: ProofObligationError) -> Self {
        Self::Validation(value)
    }
}

impl ProofObligation {
    /// Export this solver-neutral proof obligation as a self-contained SMT-LIB2
    /// (`QF_BV`) script.
    pub fn to_smtlib2(&self, config: &SmtLibConfig) -> Result<String, SmtLibError> {
        self.validate(&ProofObligationLimits::STANDARD)?;

        let mut out = String::new();
        if config.emit_comments {
            writeln!(
                out,
                "; Architectura ProofObligation (path_ordinal = {}, terms = {}, roots = {})",
                self.path_ordinal,
                self.terms.len(),
                self.roots.len()
            )
            .unwrap();
        }
        if let Some(logic) = &config.set_logic {
            writeln!(out, "(set-logic {})", sanitize_comment(logic)).unwrap();
        }

        let mut ctx = EmitContext::new("", config.emit_comments);
        ctx.emit_obligation_terms(&mut out, self, None, None)?;

        if config.assert_assumptions {
            for root in &self.roots {
                if matches!(root.kind, ProofRootKind::Assumption) {
                    let v = ctx.val_name(&root.term)?;
                    let d = ctx.def_name(&root.term)?;
                    writeln!(out, "(assert (and {d} (= {v} #b1)))").unwrap();
                }
            }
        }
        if config.assert_definedness_roots {
            for root in &self.roots {
                if matches!(root.kind, ProofRootKind::Definedness { .. }) {
                    let v = ctx.val_name(&root.term)?;
                    writeln!(out, "(assert (= {v} #b1))").unwrap();
                }
            }
        }

        let mut out_index = 0usize;
        for root in &self.roots {
            if let ProofRootKind::Output(kind) = &root.kind {
                let bits = ctx.term_bits(&root.term)?;
                let v = ctx.val_name(&root.term)?;
                let d = ctx.def_name(&root.term)?;
                if config.emit_comments {
                    writeln!(
                        out,
                        "; output[{out_index}]: {}",
                        sanitize_comment(&format_output_kind(kind))
                    )
                    .unwrap();
                }
                writeln!(out, "(define-fun out_{out_index} () (_ BitVec {bits}) {v})").unwrap();
                writeln!(out, "(define-fun out_{out_index}_def () Bool {d})").unwrap();
                out_index += 1;
            }
        }

        if config.emit_check_sat {
            writeln!(out, "(check-sat)").unwrap();
            if config.emit_get_model {
                writeln!(out, "(get-model)").unwrap();
            }
        }
        Ok(out)
    }
}

impl InstructionValidationObligation {
    /// Export this instruction-validation obligation (including identity
    /// metadata, fixed concolic inputs, fixed choice quantifiers,
    /// preconditions, and outputs) as a self-contained SMT-LIB2 (`QF_BV`)
    /// script.
    pub fn to_smtlib2(&self, config: &SmtLibConfig) -> Result<String, SmtLibError> {
        self.proof.validate(&ProofObligationLimits::STANDARD)?;

        let mut out = String::new();
        if config.emit_comments {
            writeln!(
                out,
                "; Architectura InstructionValidationObligation ({} {} case={})",
                sanitize_comment(&self.identity.architecture),
                sanitize_comment(&self.identity.mnemonic),
                sanitize_comment(&self.identity.case_id)
            )
            .unwrap();
            if let Some(address) = self.identity.address {
                writeln!(out, "; address = 0x{address:016x}").unwrap();
            }
        }
        if let Some(logic) = &config.set_logic {
            writeln!(out, "(set-logic {})", sanitize_comment(logic)).unwrap();
        }

        let mut ctx = EmitContext::new("", config.emit_comments);
        ctx.emit_obligation_terms(&mut out, &self.proof, None, None)?;

        // Concolic input constraints.
        for input in &self.inputs {
            if let Some(concrete) = &input.concrete {
                let v = ctx.val_name(&input.term)?;
                let lit = bv_literal(concrete.limbs(), concrete.bits())?;
                writeln!(out, "(assert (= {v} {lit}))").unwrap();
            }
        }

        // Fixed choice quantifiers.
        for choice in &self.choices {
            if let InstructionValidationChoiceQuantifier::Fixed(fixed) = &choice.quantifier {
                let v = ctx.val_name(&choice.term)?;
                let lit = bv_literal(fixed.limbs(), fixed.bits())?;
                writeln!(out, "(assert (= {v} {lit}))").unwrap();
            }
        }

        // Preconditions + proof assumptions.
        let mut emitted_assumptions = BTreeSet::new();
        if config.assert_assumptions {
            for pre in &self.preconditions {
                if emitted_assumptions.insert(pre.clone()) {
                    let v = ctx.val_name(pre)?;
                    let d = ctx.def_name(pre)?;
                    writeln!(out, "(assert (and {d} (= {v} #b1)))").unwrap();
                }
            }
            for root in &self.proof.roots {
                if matches!(root.kind, ProofRootKind::Assumption)
                    && emitted_assumptions.insert(root.term.clone())
                {
                    let v = ctx.val_name(&root.term)?;
                    let d = ctx.def_name(&root.term)?;
                    writeln!(out, "(assert (and {d} (= {v} #b1)))").unwrap();
                }
            }
        }

        if config.assert_definedness_roots {
            for root in &self.proof.roots {
                if matches!(root.kind, ProofRootKind::Definedness { .. }) {
                    let v = ctx.val_name(&root.term)?;
                    writeln!(out, "(assert (= {v} #b1))").unwrap();
                }
            }
        }

        for (index, output) in self.outputs.iter().enumerate() {
            let bits = ctx.term_bits(&output.term)?;
            let v = ctx.val_name(&output.term)?;
            let d = ctx.def_name(&output.term)?;
            if config.emit_comments {
                writeln!(
                    out,
                    "; output[{index}]: {}",
                    sanitize_comment(&format_output_kind(&output.kind))
                )
                .unwrap();
            }
            writeln!(out, "(define-fun out_{index} () (_ BitVec {bits}) {v})").unwrap();
            writeln!(out, "(define-fun out_{index}_def () Bool {d})").unwrap();
        }

        if config.emit_check_sat {
            writeln!(out, "(check-sat)").unwrap();
            if config.emit_get_model {
                writeln!(out, "(get-model)").unwrap();
            }
        }
        Ok(out)
    }
}

/// Export an SMT-LIB2 (`QF_BV`) refutation query testing whether `lhs` and
/// `rhs` agree on every selected observable output (both definedness and value
/// whenever defined) across all shared inputs.
///
/// The solver returns `unsat` iff `lhs` and `rhs` are equivalent under the
/// selected outputs and assumptions; `sat` produces a counterexample model.
pub fn export_equivalence_smtlib2(
    lhs: &ProofObligation,
    rhs: &ProofObligation,
    config: &SmtLibEquivConfig,
) -> Result<String, SmtLibError> {
    lhs.validate(&ProofObligationLimits::STANDARD)?;
    rhs.validate(&ProofObligationLimits::STANDARD)?;

    let (lhs_outputs, rhs_outputs, selected_outputs) = resolve_output_pairs(
        lhs,
        rhs,
        config.outputs.as_deref(),
        config.require_matching_outputs,
    )?;

    // Collect shared named inputs from both obligations + any untouched
    // architectural registers needed as identity fallbacks.
    let mut shared_inputs: BTreeMap<String, u16> = BTreeMap::new();
    let mut register_shared = |name: &str, bits: u16, is_lhs: bool| -> Result<(), SmtLibError> {
        if let Some(&existing) = shared_inputs.get(name) {
            if existing != bits {
                let (lhs_bits, rhs_bits) = if is_lhs {
                    (bits, existing)
                } else {
                    (existing, bits)
                };
                return Err(SmtLibError::InputWidthMismatch {
                    name: name.to_owned(),
                    lhs_bits,
                    rhs_bits,
                });
            }
        } else {
            shared_inputs.insert(name.to_owned(), bits);
        }
        Ok(())
    };

    for term in &lhs.terms {
        if let ProofTermOp::Symbol { name: Some(name) } = &term.op {
            register_shared(name, term.bits, true)?;
        }
    }
    for term in &rhs.terms {
        if let ProofTermOp::Symbol { name: Some(name) } = &term.op {
            register_shared(name, term.bits, false)?;
        }
    }
    for kind in &selected_outputs {
        if let ProofOutputKind::Register { id, bits } = kind
            && (!lhs_outputs.contains_key(kind) || !rhs_outputs.contains_key(kind))
        {
            let name = entry_register_symbol_name(*id, *bits);
            register_shared(&name, *bits, true)?;
        }
    }

    let mut out = String::new();
    if config.smtlib.emit_comments {
        writeln!(
            out,
            "; Architectura equivalence refutation query (unsat = equivalent, sat = counterexample)"
        )
        .unwrap();
        writeln!(
            out,
            "; outputs checked: {}, correlate_choices: {}, check_definedness: {}",
            selected_outputs.len(),
            config.correlate_choices,
            config.check_definedness
        )
        .unwrap();
    }
    if let Some(logic) = &config.smtlib.set_logic {
        writeln!(out, "(set-logic {})", sanitize_comment(logic)).unwrap();
    }

    let mut shared_smt_names: HashMap<String, String> = HashMap::new();
    for (index, (name, &bits)) in shared_inputs.iter().enumerate() {
        let smt_name = format!("in_{index}");
        if config.smtlib.emit_comments {
            writeln!(out, "; {smt_name} = {}", sanitize_comment(name)).unwrap();
        }
        writeln!(out, "(declare-const {smt_name} (_ BitVec {bits}))").unwrap();
        shared_smt_names.insert(name.clone(), smt_name);
    }

    let mut shared_choices: HashMap<ChoiceCorrelationKey, (String, u16)> = HashMap::new();
    let choice_map = config.correlate_choices.then_some(&mut shared_choices);

    if config.smtlib.emit_comments {
        writeln!(out, "; --- LHS obligation ---").unwrap();
    }
    let mut lhs_ctx = EmitContext::new("lhs_", config.smtlib.emit_comments);
    lhs_ctx.emit_obligation_terms(&mut out, lhs, Some(&shared_smt_names), choice_map)?;

    let choice_map = config.correlate_choices.then_some(&mut shared_choices);
    if config.smtlib.emit_comments {
        writeln!(out, "; --- RHS obligation ---").unwrap();
    }
    let mut rhs_ctx = EmitContext::new("rhs_", config.smtlib.emit_comments);
    rhs_ctx.emit_obligation_terms(&mut out, rhs, Some(&shared_smt_names), choice_map)?;

    if config.smtlib.assert_assumptions {
        for root in &lhs.roots {
            if matches!(root.kind, ProofRootKind::Assumption) {
                let v = lhs_ctx.val_name(&root.term)?;
                let d = lhs_ctx.def_name(&root.term)?;
                writeln!(out, "(assert (and {d} (= {v} #b1)))").unwrap();
            }
        }
        for root in &rhs.roots {
            if matches!(root.kind, ProofRootKind::Assumption) {
                let v = rhs_ctx.val_name(&root.term)?;
                let d = rhs_ctx.def_name(&root.term)?;
                writeln!(out, "(assert (and {d} (= {v} #b1)))").unwrap();
            }
        }
    }

    if config.smtlib.assert_definedness_roots {
        for root in &lhs.roots {
            if matches!(root.kind, ProofRootKind::Definedness { .. }) {
                let v = lhs_ctx.val_name(&root.term)?;
                writeln!(out, "(assert (= {v} #b1))").unwrap();
            }
        }
        for root in &rhs.roots {
            if matches!(root.kind, ProofRootKind::Definedness { .. }) {
                let v = rhs_ctx.val_name(&root.term)?;
                writeln!(out, "(assert (= {v} #b1))").unwrap();
            }
        }
    }

    let mut mismatches = Vec::with_capacity(selected_outputs.len());
    for (index, kind) in selected_outputs.iter().enumerate() {
        let (lhs_val, lhs_def, lhs_bits) =
            resolve_smt_output(kind, &lhs_outputs, &lhs_ctx, &shared_smt_names, "lhs")?;
        let (rhs_val, rhs_def, rhs_bits) =
            resolve_smt_output(kind, &rhs_outputs, &rhs_ctx, &shared_smt_names, "rhs")?;
        if lhs_bits != rhs_bits {
            return Err(SmtLibError::OutputWidthMismatch {
                output: kind.clone(),
                lhs_bits,
                rhs_bits,
            });
        }
        if config.smtlib.emit_comments {
            writeln!(
                out,
                "; compare[{index}]: {}",
                sanitize_comment(&format_output_kind(kind))
            )
            .unwrap();
        }
        let diff_expr = if config.check_definedness {
            format!(
                "(or (not (= {lhs_def} {rhs_def})) (and {lhs_def} (not (= {lhs_val} {rhs_val}))))"
            )
        } else {
            format!("(not (= {lhs_val} {rhs_val}))")
        };
        let diff_name = format!("mismatch_{index}");
        writeln!(out, "(define-fun {diff_name} () Bool {diff_expr})").unwrap();
        mismatches.push(diff_name);
    }

    if mismatches.len() == 1 {
        writeln!(out, "(assert {})", mismatches[0]).unwrap();
    } else {
        writeln!(out, "(assert (or {}))", mismatches.join(" ")).unwrap();
    }

    if config.smtlib.emit_check_sat {
        writeln!(out, "(check-sat)").unwrap();
        if config.smtlib.emit_get_model {
            writeln!(out, "(get-model)").unwrap();
        }
    }
    Ok(out)
}

// ───────────────────── in-process equivalence checking ─────────────────────

/// Configuration for in-process bitwright equivalence checking between two
/// [`ProofObligation`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObligationEquivConfig {
    /// Explicit subset of outputs to check. When `None`, the sorted union of
    /// outputs from both obligations is checked.
    pub outputs: Option<Vec<ProofOutputKind>>,
    /// Unify choices with identical `(kind, scope, correlation, occurrence)`
    /// across both obligations. Defaults to `false`.
    pub correlate_choices: bool,
    /// Require both obligations to agree on definedness in addition to values.
    /// Defaults to `true`.
    pub check_definedness: bool,
    /// Reject obligations whose output sets differ instead of treating an
    /// untouched register as preserving its initial architectural value.
    pub require_matching_outputs: bool,
    /// Exhaustively test every input combination when total input bits <= this.
    pub max_exhaustive_bits: u32,
    /// Random assignments sampled for refutation when exhaustion is infeasible.
    pub samples: u32,
    /// Work per Bitwright rewrite call (each side, then their XOR if needed).
    pub max_engine_work: u64,
    /// Deterministic PRNG seed for refutation sampling.
    pub seed: u64,
}

impl Default for ObligationEquivConfig {
    fn default() -> Self {
        Self {
            outputs: None,
            correlate_choices: false,
            check_definedness: true,
            require_matching_outputs: false,
            max_exhaustive_bits: 16,
            samples: 128,
            max_engine_work: 200_000,
            seed: 0x7a11_d8e5_c4ec_0001,
        }
    }
}

/// Which obligation failed when two proof obligations were refuted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObligationEquivMismatchKind {
    Definedness,
    Value,
}

/// Result of checking equivalence between two [`ProofObligation`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObligationEquivOutcome {
    /// Every checked output was proven equivalent (definedness and value).
    Equivalent,
    /// At least one checked output was refuted.
    Inequivalent {
        output: ProofOutputKind,
        reason: ObligationEquivMismatchKind,
        counterexample: Option<Vec<(String, ExactBitVec)>>,
    },
    /// In-process checking could not decide equivalence (e.g. path assumptions,
    /// constrained choices, wide >512-bit terms, or solver budget). Export via
    /// [`export_equivalence_smtlib2`] for an external SMT solver.
    Unknown {
        output: Option<ProofOutputKind>,
        reason: String,
    },
}

/// Structured report returned by [`check_obligation_equivalence`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObligationEquivReport {
    pub checked_outputs: Vec<ProofOutputKind>,
    pub outcome: ObligationEquivOutcome,
}

/// Check equivalence between two [`ProofObligation`]s in-process using
/// bitwright.
///
/// Soundness: never reports `Equivalent` without a proof and never reports
/// `Inequivalent` without a valid refutation. Obligations carrying path
/// assumptions or non-`Any` choice domains return `Unknown` (use
/// [`export_equivalence_smtlib2`] with an external SMT solver for those).
pub fn check_obligation_equivalence(
    lhs: &ProofObligation,
    rhs: &ProofObligation,
    config: &ObligationEquivConfig,
) -> Result<ObligationEquivReport, SmtLibError> {
    lhs.validate(&ProofObligationLimits::STANDARD)?;
    rhs.validate(&ProofObligationLimits::STANDARD)?;

    let (lhs_outputs, rhs_outputs, selected_outputs) = resolve_output_pairs(
        lhs,
        rhs,
        config.outputs.as_deref(),
        config.require_matching_outputs,
    )?;

    let has_assumptions = |obligation: &ProofObligation| {
        obligation.roots.iter().any(|root| {
            matches!(
                root.kind,
                ProofRootKind::Assumption | ProofRootKind::Definedness { .. }
            )
        })
    };
    if has_assumptions(lhs) || has_assumptions(rhs) {
        return Ok(ObligationEquivReport {
            checked_outputs: selected_outputs,
            outcome: ObligationEquivOutcome::Unknown {
                output: None,
                reason: "obligations carry path assumptions or definedness roots; use SMT-LIB2 export with an external solver".to_owned(),
            },
        });
    }

    let has_constrained_choice = |obligation: &ProofObligation| {
        obligation.terms.iter().any(|term| {
            matches!(
                &term.op,
                ProofTermOp::Choice(choice) if !matches!(choice.domain, ProofChoiceDomain::Any)
            )
        })
    };
    if has_constrained_choice(lhs) || has_constrained_choice(rhs) {
        return Ok(ObligationEquivReport {
            checked_outputs: selected_outputs,
            outcome: ObligationEquivOutcome::Unknown {
                output: None,
                reason: "obligations carry domain-constrained choices; use SMT-LIB2 export with an external solver".to_owned(),
            },
        });
    }

    let mut cx = Context::new();
    let mut symbols = BwSymbolTable::default();
    let mut shared_choices: HashMap<ChoiceCorrelationKey, (Expr, u16)> = HashMap::new();

    let lhs_terms = match translate_obligation_bw(
        &mut cx,
        &mut symbols,
        lhs,
        "lhs",
        config.correlate_choices.then_some(&mut shared_choices),
    ) {
        Ok(terms) => terms,
        Err(BwStop::Smt(error)) => return Err(error),
        Err(BwStop::Unsupported(reason)) => {
            return Ok(ObligationEquivReport {
                checked_outputs: selected_outputs,
                outcome: ObligationEquivOutcome::Unknown {
                    output: None,
                    reason,
                },
            });
        }
    };
    let rhs_terms = match translate_obligation_bw(
        &mut cx,
        &mut symbols,
        rhs,
        "rhs",
        config.correlate_choices.then_some(&mut shared_choices),
    ) {
        Ok(terms) => terms,
        Err(BwStop::Smt(error)) => return Err(error),
        Err(BwStop::Unsupported(reason)) => {
            return Ok(ObligationEquivReport {
                checked_outputs: selected_outputs,
                outcome: ObligationEquivOutcome::Unknown {
                    output: None,
                    reason,
                },
            });
        }
    };

    let mut prover = BwProver {
        engine: Engine::standard(),
        config,
        rng: config.seed,
    };
    let mut first_unknown: Option<(ProofOutputKind, String)> = None;

    for kind in &selected_outputs {
        let lhs_meaning =
            match resolve_bw_output(kind, &lhs_outputs, &lhs_terms, &mut cx, &mut symbols, "lhs") {
                Ok(m) => m,
                Err(BwStop::Smt(error)) => return Err(error),
                Err(BwStop::Unsupported(reason)) => {
                    first_unknown.get_or_insert_with(|| (kind.clone(), reason));
                    continue;
                }
            };
        let rhs_meaning =
            match resolve_bw_output(kind, &rhs_outputs, &rhs_terms, &mut cx, &mut symbols, "rhs") {
                Ok(m) => m,
                Err(BwStop::Smt(error)) => return Err(error),
                Err(BwStop::Unsupported(reason)) => {
                    first_unknown.get_or_insert_with(|| (kind.clone(), reason));
                    continue;
                }
            };
        if lhs_meaning.bits != rhs_meaning.bits {
            return Err(SmtLibError::OutputWidthMismatch {
                output: kind.clone(),
                lhs_bits: lhs_meaning.bits,
                rhs_bits: rhs_meaning.bits,
            });
        }

        match prover.check_pair(&mut cx, lhs_meaning, rhs_meaning, config.check_definedness) {
            Ok(BwDecision::Proven) => {}
            Ok(BwDecision::Refuted(reason, model)) => {
                let output = kind.clone();
                let counterexample = model.and_then(|values| symbols.describe(&values));
                return Ok(ObligationEquivReport {
                    checked_outputs: selected_outputs,
                    outcome: ObligationEquivOutcome::Inequivalent {
                        output,
                        reason,
                        counterexample,
                    },
                });
            }
            Ok(BwDecision::Unknown) => {
                first_unknown.get_or_insert_with(|| {
                    (
                        kind.clone(),
                        "in-process prover could not decide equivalence; export via SMT-LIB2 for an external solver".to_owned(),
                    )
                });
            }
            Err(reason) => {
                first_unknown.get_or_insert_with(|| (kind.clone(), reason));
            }
        }
    }

    let outcome = match first_unknown {
        None => ObligationEquivOutcome::Equivalent,
        Some((output, reason)) => ObligationEquivOutcome::Unknown {
            output: Some(output),
            reason,
        },
    };
    Ok(ObligationEquivReport {
        checked_outputs: selected_outputs,
        outcome,
    })
}

// ───────────────────── SMT-LIB2 emission internals ─────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ChoiceCorrelationKey {
    kind: ChoiceKind,
    scope: ChoiceScope,
    correlation: Option<ChoiceKey>,
    occurrence: u32,
}

struct EmitContext<'a> {
    prefix: &'a str,
    emit_comments: bool,
    term_bits: HashMap<ProofTermName, u16>,
    val_names: HashMap<ProofTermName, String>,
    def_names: HashMap<ProofTermName, String>,
}

impl<'a> EmitContext<'a> {
    fn new(prefix: &'a str, emit_comments: bool) -> Self {
        Self {
            prefix,
            emit_comments,
            term_bits: HashMap::new(),
            val_names: HashMap::new(),
            def_names: HashMap::new(),
        }
    }

    fn term_bits(&self, name: &ProofTermName) -> Result<u16, SmtLibError> {
        self.term_bits
            .get(name)
            .copied()
            .ok_or_else(|| SmtLibError::MissingTerm { term: name.clone() })
    }

    fn val_name(&self, name: &ProofTermName) -> Result<&str, SmtLibError> {
        self.val_names
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| SmtLibError::MissingTerm { term: name.clone() })
    }

    fn def_name(&self, name: &ProofTermName) -> Result<&str, SmtLibError> {
        self.def_names
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| SmtLibError::MissingTerm { term: name.clone() })
    }

    fn emit_obligation_terms(
        &mut self,
        out: &mut String,
        obligation: &ProofObligation,
        shared_inputs: Option<&HashMap<String, String>>,
        mut shared_choices: Option<&mut HashMap<ChoiceCorrelationKey, (String, u16)>>,
    ) -> Result<(), SmtLibError> {
        let mut choice_occurrences: HashMap<(ChoiceKind, ChoiceScope, Option<ChoiceKey>), u32> =
            HashMap::new();

        for term in &obligation.terms {
            if term.bits == 0 {
                return Err(SmtLibError::InvalidWidth {
                    term: term.name.clone(),
                    bits: 0,
                });
            }
            let local_val = format!("{}{}", self.prefix, term.name.as_str());
            let local_def = format!("{local_val}_def");

            match &term.op {
                ProofTermOp::Constant { limbs } => {
                    let lit = bv_literal(limbs, term.bits)?;
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec {}) {lit})",
                        term.bits
                    )
                    .unwrap();
                    writeln!(out, "(define-fun {local_def} () Bool true)").unwrap();
                }
                ProofTermOp::Symbol { name } => {
                    if let (Some(shared), Some(sym_name)) = (shared_inputs, name.as_deref())
                        && let Some(shared_smt) = shared.get(sym_name)
                    {
                        writeln!(
                            out,
                            "(define-fun {local_val} () (_ BitVec {}) {shared_smt})",
                            term.bits
                        )
                        .unwrap();
                        writeln!(out, "(define-fun {local_def} () Bool true)").unwrap();
                    } else {
                        if self.emit_comments
                            && let Some(sym_name) = name
                        {
                            writeln!(out, "; {local_val} = {}", sanitize_comment(sym_name))
                                .unwrap();
                        }
                        writeln!(out, "(declare-const {local_val} (_ BitVec {}))", term.bits)
                            .unwrap();
                        writeln!(out, "(define-fun {local_def} () Bool true)").unwrap();
                    }
                }
                ProofTermOp::Choice(choice) => {
                    let base = (choice.kind, choice.scope, choice.correlation);
                    let occurrence = *choice_occurrences.entry(base).or_insert(0);
                    *choice_occurrences.get_mut(&base).unwrap() += 1;
                    let key = ChoiceCorrelationKey {
                        kind: choice.kind,
                        scope: choice.scope,
                        correlation: choice.correlation,
                        occurrence,
                    };

                    if let Some(shared) = shared_choices.as_deref_mut() {
                        if let Some((shared_name, shared_bits)) = shared.get(&key)
                            && *shared_bits == term.bits
                        {
                            writeln!(
                                out,
                                "(define-fun {local_val} () (_ BitVec {}) {shared_name})",
                                term.bits
                            )
                            .unwrap();
                            writeln!(out, "(define-fun {local_def} () Bool true)").unwrap();
                        } else {
                            if self.emit_comments {
                                writeln!(
                                    out,
                                    "; {local_val}: choice {:?} ({:?})",
                                    choice.kind, choice.scope
                                )
                                .unwrap();
                            }
                            writeln!(out, "(declare-const {local_val} (_ BitVec {}))", term.bits)
                                .unwrap();
                            writeln!(out, "(define-fun {local_def} () Bool true)").unwrap();
                            shared.insert(key, (local_val.clone(), term.bits));
                        }
                    } else {
                        if self.emit_comments {
                            writeln!(
                                out,
                                "; {local_val}: choice {:?} ({:?})",
                                choice.kind, choice.scope
                            )
                            .unwrap();
                        }
                        writeln!(out, "(declare-const {local_val} (_ BitVec {}))", term.bits)
                            .unwrap();
                        writeln!(out, "(define-fun {local_def} () Bool true)").unwrap();
                    }

                    // A shared symbol may have a different restriction on each side.
                    emit_choice_domain(out, &local_val, term.bits, choice)?;
                }
                ProofTermOp::Binary { op, left, right } => {
                    let in_bits = self.term_bits(left)?;
                    let a = self.val_name(left)?.to_owned();
                    let b = self.val_name(right)?.to_owned();
                    let a_def = self.def_name(left)?.to_owned();
                    let b_def = self.def_name(right)?.to_owned();
                    let (val_expr, own_def) =
                        smt_binop(&term.name, *op, &a, &b, in_bits, term.bits)?;
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec {}) {val_expr})",
                        term.bits
                    )
                    .unwrap();
                    let def_expr = combine_def(&[Some(a_def), Some(b_def), own_def]);
                    writeln!(out, "(define-fun {local_def} () Bool {def_expr})").unwrap();
                }
                ProofTermOp::Unary { op, value } => {
                    let a = self.val_name(value)?.to_owned();
                    let a_def = self.def_name(value)?.to_owned();
                    let (val_expr, own_def) = smt_unop(&term.name, *op, &a, term.bits)?;
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec {}) {val_expr})",
                        term.bits
                    )
                    .unwrap();
                    let def_expr = combine_def(&[Some(a_def), own_def]);
                    writeln!(out, "(define-fun {local_def} () Bool {def_expr})").unwrap();
                }
                ProofTermOp::Compare { op, left, right } => {
                    let a = self.val_name(left)?.to_owned();
                    let b = self.val_name(right)?.to_owned();
                    let a_def = self.def_name(left)?.to_owned();
                    let b_def = self.def_name(right)?.to_owned();
                    let pred = smt_compare(&term.name, *op, &a, &b)?;
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec 1) (ite {pred} #b1 #b0))"
                    )
                    .unwrap();
                    let def_expr = combine_def(&[Some(a_def), Some(b_def)]);
                    writeln!(out, "(define-fun {local_def} () Bool {def_expr})").unwrap();
                }
                ProofTermOp::ZeroExtend { value } => {
                    let in_bits = self.term_bits(value)?;
                    let a = self.val_name(value)?.to_owned();
                    let a_def = self.def_name(value)?.to_owned();
                    let val_expr = if term.bits == in_bits {
                        a
                    } else {
                        let extra = term.bits - in_bits;
                        format!("((_ zero_extend {extra}) {a})")
                    };
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec {}) {val_expr})",
                        term.bits
                    )
                    .unwrap();
                    writeln!(out, "(define-fun {local_def} () Bool {a_def})").unwrap();
                }
                ProofTermOp::SignExtend { value } => {
                    let in_bits = self.term_bits(value)?;
                    let a = self.val_name(value)?.to_owned();
                    let a_def = self.def_name(value)?.to_owned();
                    let val_expr = if term.bits == in_bits {
                        a
                    } else {
                        let extra = term.bits - in_bits;
                        format!("((_ sign_extend {extra}) {a})")
                    };
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec {}) {val_expr})",
                        term.bits
                    )
                    .unwrap();
                    writeln!(out, "(define-fun {local_def} () Bool {a_def})").unwrap();
                }
                ProofTermOp::Truncate { value } => {
                    let in_bits = self.term_bits(value)?;
                    let a = self.val_name(value)?.to_owned();
                    let a_def = self.def_name(value)?.to_owned();
                    let val_expr = if term.bits == in_bits {
                        a
                    } else {
                        format!("((_ extract {} 0) {a})", term.bits - 1)
                    };
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec {}) {val_expr})",
                        term.bits
                    )
                    .unwrap();
                    writeln!(out, "(define-fun {local_def} () Bool {a_def})").unwrap();
                }
                ProofTermOp::Select {
                    condition,
                    if_true,
                    if_false,
                } => {
                    let c = self.val_name(condition)?.to_owned();
                    let t = self.val_name(if_true)?.to_owned();
                    let f = self.val_name(if_false)?.to_owned();
                    let c_def = self.def_name(condition)?.to_owned();
                    let t_def = self.def_name(if_true)?.to_owned();
                    let f_def = self.def_name(if_false)?.to_owned();
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec {}) (ite (= {c} #b1) {t} {f}))",
                        term.bits
                    )
                    .unwrap();
                    let def_expr = combine_def(&[Some(c_def), Some(t_def), Some(f_def)]);
                    writeln!(out, "(define-fun {local_def} () Bool {def_expr})").unwrap();
                }
                ProofTermOp::Defined { value } => {
                    let a_def = self.def_name(value)?.to_owned();
                    writeln!(
                        out,
                        "(define-fun {local_val} () (_ BitVec 1) (ite {a_def} #b1 #b0))"
                    )
                    .unwrap();
                    writeln!(out, "(define-fun {local_def} () Bool true)").unwrap();
                }
                ProofTermOp::SemanticProjection {
                    namespace,
                    operation,
                    revision,
                    ..
                } => {
                    return Err(SmtLibError::UnsupportedSemanticProjection {
                        term: term.name.clone(),
                        namespace: namespace.clone(),
                        operation: operation.clone(),
                        revision: *revision,
                    });
                }
            }

            self.term_bits.insert(term.name.clone(), term.bits);
            self.val_names.insert(term.name.clone(), local_val);
            self.def_names.insert(term.name.clone(), local_def);
        }

        Ok(())
    }
}

fn emit_choice_domain(
    out: &mut String,
    var: &str,
    bits: u16,
    choice: &ProofChoice,
) -> Result<(), SmtLibError> {
    match &choice.domain {
        ProofChoiceDomain::Any => {}
        ProofChoiceDomain::Masked {
            known_zero,
            known_one,
        } => {
            if known_zero.iter().any(|&limb| limb != 0) {
                let mask = bv_literal(known_zero, bits)?;
                let zero = bv_zero(bits);
                writeln!(out, "(assert (= (bvand {var} {mask}) {zero}))").unwrap();
            }
            if known_one.iter().any(|&limb| limb != 0) {
                let mask = bv_literal(known_one, bits)?;
                writeln!(out, "(assert (= (bvand {var} {mask}) {mask}))").unwrap();
            }
        }
        ProofChoiceDomain::UnsignedRange { min, max } => {
            let min_lit = bv_literal(min, bits)?;
            let max_lit = bv_literal(max, bits)?;
            writeln!(
                out,
                "(assert (and (bvule {min_lit} {var}) (bvule {var} {max_lit})))"
            )
            .unwrap();
        }
        ProofChoiceDomain::Finite(values) => match values.as_slice() {
            [] => writeln!(out, "(assert false)").unwrap(),
            [only] => {
                let lit = bv_literal(only, bits)?;
                writeln!(out, "(assert (= {var} {lit}))").unwrap();
            }
            many => {
                let mut parts = Vec::with_capacity(many.len());
                for limbs in many {
                    let lit = bv_literal(limbs, bits)?;
                    parts.push(format!("(= {var} {lit})"));
                }
                writeln!(out, "(assert (or {}))", parts.join(" ")).unwrap();
            }
        },
    }
    Ok(())
}

fn smt_binop(
    term: &ProofTermName,
    op: BinOp,
    a: &str,
    b: &str,
    in_bits: u16,
    out_bits: u16,
) -> Result<(String, Option<String>), SmtLibError> {
    let simple = match op {
        BinOp::Add => Some(format!("(bvadd {a} {b})")),
        BinOp::Sub => Some(format!("(bvsub {a} {b})")),
        BinOp::Mul => Some(format!("(bvmul {a} {b})")),
        BinOp::And => Some(format!("(bvand {a} {b})")),
        BinOp::Or => Some(format!("(bvor {a} {b})")),
        BinOp::Xor => Some(format!("(bvxor {a} {b})")),
        BinOp::AndNot => Some(format!("(bvand {a} (bvnot {b}))")),
        BinOp::OrNot => Some(format!("(bvor {a} (bvnot {b}))")),
        BinOp::Xnor => Some(format!("(bvnot (bvxor {a} {b}))")),
        BinOp::SMin => Some(format!("(ite (bvslt {a} {b}) {a} {b})")),
        BinOp::SMax => Some(format!("(ite (bvslt {a} {b}) {b} {a})")),
        BinOp::UMin => Some(format!("(ite (bvult {a} {b}) {a} {b})")),
        BinOp::UMax => Some(format!("(ite (bvult {a} {b}) {b} {a})")),
        _ => None,
    };
    if let Some(expr) = simple {
        return Ok((expr, None));
    }

    match op {
        BinOp::MulWideU => {
            let ext = out_bits - in_bits;
            Ok((
                format!("(bvmul ((_ zero_extend {ext}) {a}) ((_ zero_extend {ext}) {b}))"),
                None,
            ))
        }
        BinOp::MulWideS => {
            let ext = out_bits - in_bits;
            Ok((
                format!("(bvmul ((_ sign_extend {ext}) {a}) ((_ sign_extend {ext}) {b}))"),
                None,
            ))
        }
        BinOp::UDiv | BinOp::URem => {
            let zero = bv_zero(in_bits);
            let sym = if matches!(op, BinOp::UDiv) {
                "bvudiv"
            } else {
                "bvurem"
            };
            Ok((
                format!("({sym} {a} {b})"),
                Some(format!("(not (= {b} {zero}))")),
            ))
        }
        BinOp::SDiv | BinOp::SRem => {
            let zero = bv_zero(in_bits);
            let smin = bv_signed_min(in_bits);
            let all_ones = bv_all_ones(in_bits);
            let sym = if matches!(op, BinOp::SDiv) {
                "bvsdiv"
            } else {
                "bvsrem"
            };
            let def =
                format!("(and (not (= {b} {zero})) (not (and (= {a} {smin}) (= {b} {all_ones}))))");
            Ok((format!("({sym} {a} {b})"), Some(def)))
        }
        BinOp::Shl | BinOp::LShr | BinOp::AShr => {
            let w_lit = bv_u64(u64::from(in_bits), in_bits);
            let sym = match op {
                BinOp::Shl => "bvshl",
                BinOp::LShr => "bvlshr",
                BinOp::AShr => "bvashr",
                _ => unreachable!(),
            };
            Ok((
                format!("({sym} {a} {b})"),
                Some(format!("(bvult {b} {w_lit})")),
            ))
        }
        BinOp::Rol | BinOp::Ror => {
            let w_lit = bv_u64(u64::from(in_bits), in_bits);
            let (first, second) = if matches!(op, BinOp::Rol) {
                ("bvshl", "bvlshr")
            } else {
                ("bvlshr", "bvshl")
            };
            // Match Bitwright's totalized value when definedness is ignored.
            // A zero rotation shifts the second term by the full width, yielding zero.
            let expr = format!(
                "(let ((rot_count (bvurem {b} {w_lit}))) (bvor ({first} {a} rot_count) ({second} {a} (bvsub {w_lit} rot_count))))"
            );
            Ok((expr, Some(format!("(bvult {b} {w_lit})"))))
        }
        BinOp::AddSatU => {
            let ones = bv_all_ones(in_bits);
            let hi = in_bits;
            let lo_top = in_bits - 1;
            Ok((
                format!(
                    "(let ((sat_sum (bvadd ((_ zero_extend 1) {a}) ((_ zero_extend 1) {b})))) (ite (= ((_ extract {hi} {hi}) sat_sum) #b1) {ones} ((_ extract {lo_top} 0) sat_sum)))"
                ),
                None,
            ))
        }
        BinOp::SubSatU => {
            let zero = bv_zero(in_bits);
            Ok((
                format!("(ite (bvult {a} {b}) {zero} (bvsub {a} {b}))"),
                None,
            ))
        }
        BinOp::AddSatS | BinOp::SubSatS => {
            let op_sym = if matches!(op, BinOp::AddSatS) {
                "bvadd"
            } else {
                "bvsub"
            };
            let smax = bv_signed_max(in_bits);
            let smin = bv_signed_min(in_bits);
            let smax_ext = format!("((_ sign_extend 1) {smax})");
            let smin_ext = format!("((_ sign_extend 1) {smin})");
            let lo_top = in_bits - 1;
            Ok((
                format!(
                    "(let ((sat_res ({op_sym} ((_ sign_extend 1) {a}) ((_ sign_extend 1) {b})))) (ite (bvsgt sat_res {smax_ext}) {smax} (ite (bvslt sat_res {smin_ext}) {smin} ((_ extract {lo_top} 0) sat_res))))"
                ),
                None,
            ))
        }
        _ => Err(SmtLibError::UnsupportedBinOp {
            term: term.clone(),
            op,
        }),
    }
}

fn smt_unop(
    term: &ProofTermName,
    op: UnOp,
    a: &str,
    bits: u16,
) -> Result<(String, Option<String>), SmtLibError> {
    match op {
        UnOp::Not => Ok((format!("(bvnot {a})"), None)),
        UnOp::Neg => Ok((format!("(bvneg {a})"), None)),
        UnOp::Bswap => {
            if !bits.is_multiple_of(8) {
                return Ok((bv_zero(bits), Some("false".to_owned())));
            }
            if bits == 8 {
                return Ok((a.to_owned(), None));
            }
            let bytes = bits / 8;
            let parts: Vec<String> = (0..bytes)
                .map(|byte| {
                    let lo = byte * 8;
                    let hi = lo + 7;
                    format!("((_ extract {hi} {lo}) {a})")
                })
                .collect();
            Ok((balanced_fold("concat", &parts), None))
        }
        UnOp::BitReverse => {
            if bits == 1 {
                return Ok((a.to_owned(), None));
            }
            let parts: Vec<String> = (0..bits)
                .map(|bit| format!("((_ extract {bit} {bit}) {a})"))
                .collect();
            Ok((balanced_fold("concat", &parts), None))
        }
        UnOp::Popcnt => {
            if bits == 1 {
                return Ok((a.to_owned(), None));
            }
            let ext = bits - 1;
            let parts: Vec<String> = (0..bits)
                .map(|bit| format!("((_ zero_extend {ext}) ((_ extract {bit} {bit}) {a}))"))
                .collect();
            Ok((balanced_fold("bvadd", &parts), None))
        }
        UnOp::Clz => {
            let mut acc = bv_u64(u64::from(bits), bits);
            for bit in 0..bits {
                let leading = bv_u64(u64::from(bits - 1 - bit), bits);
                acc = format!("(ite (= ((_ extract {bit} {bit}) {a}) #b1) {leading} {acc})");
            }
            Ok((acc, None))
        }
        UnOp::Ctz => {
            let mut acc = bv_u64(u64::from(bits), bits);
            for bit in (0..bits).rev() {
                let trailing = bv_u64(u64::from(bit), bits);
                acc = format!("(ite (= ((_ extract {bit} {bit}) {a}) #b1) {trailing} {acc})");
            }
            Ok((acc, None))
        }
        _ => Err(SmtLibError::UnsupportedUnOp {
            term: term.clone(),
            op,
        }),
    }
}

fn smt_compare(term: &ProofTermName, op: CmpOp, a: &str, b: &str) -> Result<String, SmtLibError> {
    Ok(match op {
        CmpOp::Eq => format!("(= {a} {b})"),
        CmpOp::Ne => format!("(not (= {a} {b}))"),
        CmpOp::ULt => format!("(bvult {a} {b})"),
        CmpOp::ULe => format!("(bvule {a} {b})"),
        CmpOp::UGt => format!("(bvugt {a} {b})"),
        CmpOp::UGe => format!("(bvuge {a} {b})"),
        CmpOp::SLt => format!("(bvslt {a} {b})"),
        CmpOp::SLe => format!("(bvsle {a} {b})"),
        CmpOp::SGt => format!("(bvsgt {a} {b})"),
        CmpOp::SGe => format!("(bvsge {a} {b})"),
        _ => {
            return Err(SmtLibError::UnsupportedCmpOp {
                term: term.clone(),
                op,
            })
        }
    })
}

fn balanced_fold(op: &str, items: &[String]) -> String {
    debug_assert!(!items.is_empty());
    if items.len() == 1 {
        return items[0].clone();
    }
    let mid = items.len() / 2;
    let left = balanced_fold(op, &items[..mid]);
    let right = balanced_fold(op, &items[mid..]);
    format!("({op} {left} {right})")
}

fn combine_def(parts: &[Option<String>]) -> String {
    let mut active = Vec::new();
    for part in parts.iter().flatten() {
        if part == "false" {
            return "false".to_owned();
        }
        if part != "true" && !active.contains(part) {
            active.push(part.clone());
        }
    }
    match active.len() {
        0 => "true".to_owned(),
        1 => active.pop().unwrap(),
        _ => format!("(and {})", active.join(" ")),
    }
}

fn bit_at(limbs: &[u64], bit: u16) -> u8 {
    let word = usize::from(bit / 64);
    let offset = bit % 64;
    limbs.get(word).map_or(0, |&w| ((w >> offset) & 1) as u8)
}

fn bv_literal(limbs: &[u64], bits: u16) -> Result<String, SmtLibError> {
    assert!(bits > 0, "bv_literal requires non-zero width");
    if bits.is_multiple_of(4) {
        let nibbles = usize::from(bits / 4);
        let mut out = String::with_capacity(2 + nibbles);
        out.push_str("#x");
        for nibble in (0..nibbles).rev() {
            let base = (nibble * 4) as u16;
            let val = bit_at(limbs, base)
                | (bit_at(limbs, base + 1) << 1)
                | (bit_at(limbs, base + 2) << 2)
                | (bit_at(limbs, base + 3) << 3);
            let ch = char::from_digit(u32::from(val), 16).unwrap();
            out.push(ch);
        }
        Ok(out)
    } else {
        let mut out = String::with_capacity(2 + usize::from(bits));
        out.push_str("#b");
        for bit in (0..bits).rev() {
            out.push(if bit_at(limbs, bit) != 0 { '1' } else { '0' });
        }
        Ok(out)
    }
}

fn bv_u64(value: u64, bits: u16) -> String {
    bv_literal(&[value], bits).expect("non-zero width")
}

fn bv_zero(bits: u16) -> String {
    bv_literal(&[0], bits).expect("non-zero width")
}

fn bv_all_ones(bits: u16) -> String {
    let words = usize::from(bits).div_ceil(64);
    let limbs = vec![u64::MAX; words];
    bv_literal(&limbs, bits).expect("non-zero width")
}

fn bv_signed_min(bits: u16) -> String {
    let words = usize::from(bits).div_ceil(64);
    let mut limbs = vec![0u64; words];
    let msb = bits - 1;
    limbs[usize::from(msb / 64)] = 1u64 << (msb % 64);
    bv_literal(&limbs, bits).expect("non-zero width")
}

fn bv_signed_max(bits: u16) -> String {
    let words = usize::from(bits).div_ceil(64);
    let mut limbs = vec![u64::MAX; words];
    let msb = bits - 1;
    limbs[usize::from(msb / 64)] &= !(1u64 << (msb % 64));
    bv_literal(&limbs, bits).expect("non-zero width")
}

fn sanitize_comment(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
}

fn entry_register_symbol_name(id: architectura_core::RegisterId, bits: u16) -> String {
    format!("entry.{id:?}.{bits}")
}

fn format_output_kind(kind: &ProofOutputKind) -> String {
    match kind {
        ProofOutputKind::Register { id, bits } => {
            format!("reg({:?}:{}, {}b)", id.role, id.cid, bits)
        }
        ProofOutputKind::ReturnTarget => "return_target".to_owned(),
        ProofOutputKind::ExternalTarget => "external_target".to_owned(),
        ProofOutputKind::CallTarget => "call_target".to_owned(),
        ProofOutputKind::CallContinuation => "call_continuation".to_owned(),
        ProofOutputKind::Named(name) => format!("named({name})"),
    }
}

fn collect_outputs(obligation: &ProofObligation) -> BTreeMap<ProofOutputKind, ProofTermName> {
    obligation
        .roots
        .iter()
        .filter_map(|root| match &root.kind {
            ProofRootKind::Output(kind) => Some((kind.clone(), root.term.clone())),
            _ => None,
        })
        .collect()
}

type OutputMap = BTreeMap<ProofOutputKind, ProofTermName>;
type ResolvedOutputs = (OutputMap, OutputMap, Vec<ProofOutputKind>);

fn resolve_output_pairs(
    lhs: &ProofObligation,
    rhs: &ProofObligation,
    filter: Option<&[ProofOutputKind]>,
    require_matching: bool,
) -> Result<ResolvedOutputs, SmtLibError> {
    let lhs_outputs = collect_outputs(lhs);
    let rhs_outputs = collect_outputs(rhs);

    let selected: Vec<ProofOutputKind> = match filter {
        Some(requested) => requested.to_vec(),
        None => {
            let mut union = BTreeSet::new();
            union.extend(lhs_outputs.keys().cloned());
            union.extend(rhs_outputs.keys().cloned());
            union.into_iter().collect()
        }
    };
    if selected.is_empty() {
        return Err(SmtLibError::EmptyEquivalenceQuery);
    }

    for kind in &selected {
        let in_lhs = lhs_outputs.contains_key(kind);
        let in_rhs = rhs_outputs.contains_key(kind);
        let is_register = matches!(kind, ProofOutputKind::Register { .. });
        if !in_lhs && (!is_register || require_matching) {
            return Err(SmtLibError::MissingOutput {
                output: kind.clone(),
                side: "lhs",
            });
        }
        if !in_rhs && (!is_register || require_matching) {
            return Err(SmtLibError::MissingOutput {
                output: kind.clone(),
                side: "rhs",
            });
        }
    }

    Ok((lhs_outputs, rhs_outputs, selected))
}

fn resolve_smt_output(
    kind: &ProofOutputKind,
    outputs: &BTreeMap<ProofOutputKind, ProofTermName>,
    ctx: &EmitContext<'_>,
    shared_inputs: &HashMap<String, String>,
    side: &'static str,
) -> Result<(String, String, u16), SmtLibError> {
    if let Some(term) = outputs.get(kind) {
        return Ok((
            ctx.val_name(term)?.to_owned(),
            ctx.def_name(term)?.to_owned(),
            ctx.term_bits(term)?,
        ));
    }
    if let ProofOutputKind::Register { id, bits } = kind {
        let name = entry_register_symbol_name(*id, *bits);
        if let Some(smt) = shared_inputs.get(&name) {
            return Ok((smt.clone(), "true".to_owned(), *bits));
        }
    }
    Err(SmtLibError::MissingOutput {
        output: kind.clone(),
        side,
    })
}

// ───────────────────── bitwright in-process prover internals ─────────────────────

#[derive(Debug)]
enum BwStop {
    Smt(SmtLibError),
    Unsupported(String),
}

#[derive(Clone, Copy)]
struct BwMeaning {
    value: Expr,
    invalid: Option<Expr>,
    bits: u16,
}

impl From<BwMeaning> for Meaning {
    fn from(v: BwMeaning) -> Self {
        Self {
            value: v.value,
            invalid: v.invalid,
        }
    }
}

#[derive(Default)]
struct BwSymbolTable {
    by_name: HashMap<String, (u64, u16, Expr)>,
    names: HashMap<u64, String>,
    next_id: u64,
}

impl BwSymbolTable {
    fn intern_named(&mut self, cx: &mut Context, name: &str, bits: u16) -> Result<Expr, BwStop> {
        if let Some(&(_, existing_bits, expr)) = self.by_name.get(name) {
            if existing_bits != bits {
                return Err(BwStop::Smt(SmtLibError::InputWidthMismatch {
                    name: name.to_owned(),
                    lhs_bits: existing_bits,
                    rhs_bits: bits,
                }));
            }
            return Ok(expr);
        }
        let width = bw_width(bits)?;
        let id = self.next_id;
        self.next_id += 1;
        let expr = cx
            .symbol(SymbolKey::U64(id), width)
            .map_err(|e| BwStop::Unsupported(e.to_string()))?;
        self.by_name.insert(name.to_owned(), (id, bits, expr));
        self.names.insert(id, name.to_owned());
        Ok(expr)
    }

    fn fresh(&mut self, cx: &mut Context, label: String, bits: u16) -> Result<Expr, BwStop> {
        let width = bw_width(bits)?;
        let id = self.next_id;
        self.next_id += 1;
        let expr = cx
            .symbol(SymbolKey::U64(id), width)
            .map_err(|e| BwStop::Unsupported(e.to_string()))?;
        self.names.insert(id, label);
        Ok(expr)
    }

    fn describe(&self, model: &[(SymbolKey, BitVec)]) -> Option<Vec<(String, ExactBitVec)>> {
        // A choice occurrence is local to its scope and correlation key. Reserve
        // all original labels, even if a partial witness omits one of the choices.
        let mut counts = HashMap::new();
        for label in self.names.values() {
            *counts.entry(label.as_str()).or_insert(0_usize) += 1;
        }
        let mut out = Vec::with_capacity(model.len());
        for (key, value) in model {
            let SymbolKey::U64(id) = *key else {
                continue;
            };
            let mut label = self.names.get(&id)?.clone();
            if counts[label.as_str()] > 1
                && self
                    .by_name
                    .get(&label)
                    .is_none_or(|(named, _, _)| *named != id)
            {
                // Keep caller-chosen names unchanged, including names with suffixes.
                write!(label, "#{id}").unwrap();
                while counts.contains_key(label.as_str()) {
                    label.push('~');
                }
            }
            let exact = ExactBitVec::new(value.width().bits(), value.limbs()).ok()?;
            out.push((label, exact));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Some(out)
    }
}

fn bw_width(bits: u16) -> Result<Width, BwStop> {
    Width::new(bits).map_err(|_| {
        BwStop::Unsupported(format!(
            "width {bits} exceeds in-process bitwright maximum ({}); export via SMT-LIB2",
            Width::MAX_BITS
        ))
    })
}

fn bw_either(cx: &mut Context, a: Option<Expr>, b: Option<Expr>) -> Result<Option<Expr>, BwStop> {
    Ok(match (a, b) {
        (None, g) | (g, None) => g,
        (Some(x), Some(y)) => Some(
            cx.or(x, y)
                .map_err(|e| BwStop::Unsupported(e.to_string()))?,
        ),
    })
}

fn translate_obligation_bw(
    cx: &mut Context,
    symbols: &mut BwSymbolTable,
    obligation: &ProofObligation,
    side: &str,
    mut shared_choices: Option<&mut HashMap<ChoiceCorrelationKey, (Expr, u16)>>,
) -> Result<HashMap<ProofTermName, BwMeaning>, BwStop> {
    let mut map: HashMap<ProofTermName, BwMeaning> = HashMap::new();
    let mut choice_occurrences: HashMap<(ChoiceKind, ChoiceScope, Option<ChoiceKey>), u32> =
        HashMap::new();

    for term in &obligation.terms {
        let width = bw_width(term.bits)?;
        let meaning = translate_term_bw(
            cx,
            symbols,
            &map,
            term,
            width,
            side,
            &mut choice_occurrences,
            shared_choices.as_deref_mut(),
        )?;
        map.insert(term.name.clone(), meaning);
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
fn translate_term_bw(
    cx: &mut Context,
    symbols: &mut BwSymbolTable,
    map: &HashMap<ProofTermName, BwMeaning>,
    term: &ProofTerm,
    width: Width,
    side: &str,
    choice_occurrences: &mut HashMap<(ChoiceKind, ChoiceScope, Option<ChoiceKey>), u32>,
    shared_choices: Option<&mut HashMap<ChoiceCorrelationKey, (Expr, u16)>>,
) -> Result<BwMeaning, BwStop> {
    let get = |name: &ProofTermName| -> Result<BwMeaning, BwStop> {
        map.get(name)
            .copied()
            .ok_or_else(|| BwStop::Smt(SmtLibError::MissingTerm { term: name.clone() }))
    };
    let bw = |e: bitwright::Error| BwStop::Unsupported(e.to_string());

    Ok(match &term.op {
        ProofTermOp::Constant { limbs } => {
            let bv =
                BitVec::from_limbs(width, limbs).map_err(|e| BwStop::Unsupported(e.to_string()))?;
            BwMeaning {
                value: cx.constant(&bv).map_err(bw)?,
                invalid: None,
                bits: term.bits,
            }
        }
        ProofTermOp::Symbol { name } => {
            let expr = match name {
                Some(name) => symbols.intern_named(cx, name, term.bits)?,
                None => symbols.fresh(cx, format!("{side}.{}", term.name), term.bits)?,
            };
            BwMeaning {
                value: expr,
                invalid: None,
                bits: term.bits,
            }
        }
        ProofTermOp::Choice(choice) => {
            let base = (choice.kind, choice.scope, choice.correlation);
            let occurrence = *choice_occurrences.entry(base).or_insert(0);
            *choice_occurrences.get_mut(&base).unwrap() += 1;
            let key = ChoiceCorrelationKey {
                kind: choice.kind,
                scope: choice.scope,
                correlation: choice.correlation,
                occurrence,
            };
            let expr = if let Some(shared) = shared_choices {
                if let Some(&(expr, bits)) = shared.get(&key)
                    && bits == term.bits
                {
                    expr
                } else {
                    let expr = symbols.fresh(
                        cx,
                        format!("choice.{:?}.{occurrence}", choice.kind),
                        term.bits,
                    )?;
                    shared.insert(key, (expr, term.bits));
                    expr
                }
            } else {
                symbols.fresh(
                    cx,
                    format!("{side}.choice.{:?}.{occurrence}", choice.kind),
                    term.bits,
                )?
            };
            BwMeaning {
                value: expr,
                invalid: None,
                bits: term.bits,
            }
        }
        ProofTermOp::Binary { op, left, right } => {
            let a = get(left)?;
            let b = get(right)?;
            let Some(result) = Meaning::architectural_binary(cx, *op, a.into(), b.into())
                .map_err(|e| BwStop::Unsupported(e.to_string()))?
            else {
                return Err(BwStop::Smt(SmtLibError::UnsupportedBinOp {
                    term: term.name.clone(),
                    op: *op,
                }));
            };
            BwMeaning {
                value: result.value,
                invalid: result.invalid,
                bits: term.bits,
            }
        }
        ProofTermOp::Unary { op, value } => {
            let a = get(value)?;
            let Some((val, trap)) =
                unary(cx, *op, a.value, width).map_err(|e| BwStop::Unsupported(e.to_string()))?
            else {
                return Err(BwStop::Smt(SmtLibError::UnsupportedUnOp {
                    term: term.name.clone(),
                    op: *op,
                }));
            };
            BwMeaning {
                value: val,
                invalid: bw_either(cx, a.invalid, trap)?,
                bits: term.bits,
            }
        }
        ProofTermOp::Compare { op, left, right } => {
            let a = get(left)?;
            let b = get(right)?;
            let Some(cmp) = compare(*op) else {
                return Err(BwStop::Smt(SmtLibError::UnsupportedCmpOp {
                    term: term.name.clone(),
                    op: *op,
                }));
            };
            let val = cx.cmp(cmp, a.value, b.value).map_err(bw)?;
            BwMeaning {
                value: val,
                invalid: bw_either(cx, a.invalid, b.invalid)?,
                bits: 1,
            }
        }
        ProofTermOp::ZeroExtend { value } => {
            let a = get(value)?;
            let val = if a.bits == term.bits {
                a.value
            } else {
                cx.zext(a.value, width).map_err(bw)?
            };
            BwMeaning {
                value: val,
                invalid: a.invalid,
                bits: term.bits,
            }
        }
        ProofTermOp::SignExtend { value } => {
            let a = get(value)?;
            let val = if a.bits == term.bits {
                a.value
            } else {
                cx.sext(a.value, width).map_err(bw)?
            };
            BwMeaning {
                value: val,
                invalid: a.invalid,
                bits: term.bits,
            }
        }
        ProofTermOp::Truncate { value } => {
            let a = get(value)?;
            let val = if a.bits == term.bits {
                a.value
            } else {
                cx.trunc(a.value, width).map_err(bw)?
            };
            BwMeaning {
                value: val,
                invalid: a.invalid,
                bits: term.bits,
            }
        }
        ProofTermOp::Select {
            condition,
            if_true,
            if_false,
        } => {
            let c = get(condition)?;
            let t = get(if_true)?;
            let f = get(if_false)?;
            let result = Meaning::strict_select(cx, c.into(), t.into(), f.into())
                .map_err(|e| BwStop::Unsupported(e.to_string()))?;
            BwMeaning {
                value: result.value,
                invalid: result.invalid,
                bits: term.bits,
            }
        }
        ProofTermOp::Defined { value } => {
            let a = get(value)?;
            let val = match a.invalid {
                None => cx.constant(&BitVec::one(Width::W1)).map_err(bw)?,
                Some(inv) => cx.not(inv).map_err(bw)?,
            };
            BwMeaning {
                value: val,
                invalid: None,
                bits: 1,
            }
        }
        ProofTermOp::SemanticProjection {
            namespace,
            operation,
            revision,
            ..
        } => {
            return Err(BwStop::Smt(SmtLibError::UnsupportedSemanticProjection {
                term: term.name.clone(),
                namespace: namespace.clone(),
                operation: operation.clone(),
                revision: *revision,
            }));
        }
    })
}

fn resolve_bw_output(
    kind: &ProofOutputKind,
    outputs: &BTreeMap<ProofOutputKind, ProofTermName>,
    terms: &HashMap<ProofTermName, BwMeaning>,
    cx: &mut Context,
    symbols: &mut BwSymbolTable,
    side: &'static str,
) -> Result<BwMeaning, BwStop> {
    if let Some(term) = outputs.get(kind) {
        return terms
            .get(term)
            .copied()
            .ok_or_else(|| BwStop::Smt(SmtLibError::MissingTerm { term: term.clone() }));
    }
    if let ProofOutputKind::Register { id, bits } = kind {
        let name = entry_register_symbol_name(*id, *bits);
        let value = symbols.intern_named(cx, &name, *bits)?;
        return Ok(BwMeaning {
            value,
            invalid: None,
            bits: *bits,
        });
    }
    Err(BwStop::Smt(SmtLibError::MissingOutput {
        output: kind.clone(),
        side,
    }))
}

enum BwDecision {
    Proven,
    Refuted(
        ObligationEquivMismatchKind,
        Option<Vec<(SymbolKey, BitVec)>>,
    ),
    Unknown,
}

enum BwEquality {
    Equal,
    Different(Option<Vec<(SymbolKey, BitVec)>>),
    Unknown,
}

struct BwProver<'a> {
    engine: Engine,
    config: &'a ObligationEquivConfig,
    rng: u64,
}

impl BwProver<'_> {
    fn check_pair(
        &mut self,
        cx: &mut Context,
        lhs: BwMeaning,
        rhs: BwMeaning,
        check_definedness: bool,
    ) -> Result<BwDecision, String> {
        let bw = |e: bitwright::Error| e.to_string();
        let def_result = if check_definedness {
            let zero = cx.zero(Width::W1).map_err(bw)?;
            let (g, h) = (lhs.invalid.unwrap_or(zero), rhs.invalid.unwrap_or(zero));
            let eq = self.equal(cx, g, h)?;
            if let BwEquality::Different(model) = eq {
                return Ok(BwDecision::Refuted(
                    ObligationEquivMismatchKind::Definedness,
                    model,
                ));
            }
            eq
        } else {
            BwEquality::Equal
        };

        let (a, b) = match (check_definedness, lhs.invalid) {
            (true, Some(g)) => {
                let w = cx.width(lhs.value).map_err(bw)?;
                let zero = cx.zero(w).map_err(bw)?;
                (
                    cx.select(g, zero, lhs.value).map_err(bw)?,
                    cx.select(g, zero, rhs.value).map_err(bw)?,
                )
            }
            _ => (lhs.value, rhs.value),
        };
        let val_result = self.equal(cx, a, b)?;
        Ok(match (def_result, val_result) {
            (_, BwEquality::Different(model)) => {
                BwDecision::Refuted(ObligationEquivMismatchKind::Value, model)
            }
            (BwEquality::Equal, BwEquality::Equal) => BwDecision::Proven,
            _ => BwDecision::Unknown,
        })
    }

    fn next(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn simplify(&mut self, cx: &mut Context, e: Expr) -> Expr {
        let budget = super::simplify::rewrite_budget(self.config.max_engine_work);
        let mut allowance = Allowance::new(budget);
        self.engine
            .run(cx, &[e], Run::default().with_allowance(&mut allowance))
            .map_or(e, |outcome| outcome.roots[0].expr)
    }

    /// Rewriting can eliminate an input. Complete the assignment at its original
    /// widths and require the original, guarded pair to reproduce the mismatch.
    fn replay(
        cx: &mut Context,
        a: Expr,
        b: Expr,
        values: Vec<(SymbolKey, BitVec)>,
    ) -> Result<BwEquality, String> {
        let mut model: BTreeMap<_, _> = values.into_iter().collect();
        for id in cx.symbols_in(&[a, b]).map_err(|e| e.to_string())? {
            let key = cx.symbol_key(id).ok_or("missing input key")?;
            let width = cx.symbol_width(id).ok_or("missing input width")?;
            model
                .entry(key.clone())
                .or_insert_with(|| BitVec::zero(width));
        }
        let model: Vec<_> = model.into_iter().collect();
        let out = cx
            .eval(&[a, b], model.as_slice())
            .map_err(|e| e.to_string())?;
        if out[0] == out[1] {
            return Err("counterexample failed to replay on original terms".to_owned());
        }
        Ok(BwEquality::Different(Some(model)))
    }

    fn equal(&mut self, cx: &mut Context, a: Expr, b: Expr) -> Result<BwEquality, String> {
        let bw = |e: bitwright::Error| e.to_string();
        if a == b {
            return Ok(BwEquality::Equal);
        }
        match cx.prove(Query::Eq(a, b)).map_err(bw)? {
            Truth::True => return Ok(BwEquality::Equal),
            Truth::False => return Ok(BwEquality::Different(None)),
            Truth::Unknown => {}
        }
        let sa = self.simplify(cx, a);
        let sb = self.simplify(cx, b);
        if sa == sb {
            return Ok(BwEquality::Equal);
        }
        let diff = cx.xor(sa, sb).map_err(bw)?;
        let diff = self.simplify(cx, diff);
        if cx.as_const(diff).map_err(bw)?.is_some_and(|v| v.is_zero()) {
            return Ok(BwEquality::Equal);
        }

        let symbols = cx.symbols_in(&[sa, sb]).map_err(bw)?;
        let widths: Vec<(SymbolKey, Width)> = symbols
            .iter()
            .filter_map(|&s| Some((cx.symbol_key(s)?.clone(), cx.symbol_width(s)?)))
            .collect();
        let differs = |cx: &mut Context, values: &[(SymbolKey, BitVec)]| -> Result<bool, String> {
            let out = cx.eval(&[sa, sb], values).map_err(bw)?;
            Ok(out[0] != out[1])
        };

        if let Some(cases) = super::exhaustive_cases(&widths, self.config.max_exhaustive_bits) {
            for k in 0..cases {
                let mut at = 0;
                let values: Vec<(SymbolKey, BitVec)> = widths
                    .iter()
                    .map(|(key, w)| {
                        let v = (k >> at) & ((1u64 << w.bits()) - 1);
                        at += u32::from(w.bits());
                        Ok((
                            key.clone(),
                            BitVec::from_limbs(*w, &[v]).map_err(|e| e.to_string())?,
                        ))
                    })
                    .collect::<Result<_, String>>()?;
                if differs(cx, &values)? {
                    return Self::replay(cx, a, b, values);
                }
            }
            return Ok(BwEquality::Equal);
        }

        for sample in 0..self.config.samples {
            let values: Vec<(SymbolKey, BitVec)> = widths
                .iter()
                .map(|(key, w)| {
                    let v = match sample {
                        0 => BitVec::zero(*w),
                        1 => BitVec::ones(*w),
                        2 => {
                            let mut limbs = vec![0u64; usize::from(w.bits()).div_ceil(64)];
                            let msb = w.bits() - 1;
                            limbs[usize::from(msb / 64)] = 1u64 << (msb % 64);
                            BitVec::wrapping_from_limbs(*w, &limbs)
                        }
                        _ => {
                            let limbs: Vec<u64> = (0..8).map(|_| self.next()).collect();
                            BitVec::wrapping_from_limbs(*w, &limbs)
                        }
                    };
                    (key.clone(), v)
                })
                .collect();
            if differs(cx, &values)? {
                return Self::replay(cx, a, b, values);
            }
        }
        Ok(BwEquality::Unknown)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symex::{ExprArena, ProofObligationBuilder};

    #[test]
    fn rotations_wrap_only_the_payload_count() {
        for (op, expected, first) in [(BinOp::Rol, 2, "bvshl"), (BinOp::Ror, 128, "bvlshr")] {
            let mut arena = ExprArena::default();
            let one = arena.constant(&[1], 8).unwrap();
            let nine = arena.constant(&[9], 8).unwrap();
            let rotated = arena.binop(op, one, nine, 8).unwrap();
            let expected = arena.constant(&[expected], 8).unwrap();
            let side = |value| {
                let mut builder = ProofObligationBuilder::new(&arena, 0);
                builder
                    .output(ProofOutputKind::Named("out".into()), value)
                    .unwrap();
                builder.build(&ProofObligationLimits::STANDARD).unwrap()
            };
            let (lhs, rhs) = (side(rotated), side(expected));
            // The builder adds a separate definedness root. The native checker
            // defers such obligations to SMT rather than dropping the guard.
            let report = check_obligation_equivalence(&lhs, &rhs, &Default::default()).unwrap();
            assert!(matches!(
                report.outcome,
                ObligationEquivOutcome::Unknown { .. }
            ));
            let term = lhs
                .terms
                .iter()
                .find(|t| matches!(t.op, ProofTermOp::Binary { .. }))
                .unwrap();
            let ProofTermOp::Binary { left, right, .. } = &term.op else {
                unreachable!()
            };
            let mut cx = Context::new();
            let terms =
                translate_obligation_bw(&mut cx, &mut BwSymbolTable::default(), &lhs, "lhs", None)
                    .unwrap();
            let result = terms[&term.name];
            let inputs: &[(SymbolKey, BitVec)] = &[];
            let out = cx
                .eval(&[result.value, result.invalid.unwrap()], inputs)
                .unwrap();
            assert_eq!(out[0].to_u64(), arena.constant_u64(expected).unwrap());
            assert_eq!(out[1], BitVec::one(Width::W1));

            let mut config = SmtLibEquivConfig::default();
            let script = export_equivalence_smtlib2(&lhs, &rhs, &config).unwrap();
            let guard = lhs
                .roots
                .iter()
                .find(|r| matches!(r.kind, ProofRootKind::Definedness { .. }))
                .unwrap();
            let restriction = format!("(assert (= lhs_{} #b1))", guard.term);
            assert!(!script.contains(&restriction));
            assert!(script.contains(&format!("(not (= lhs_{}_def rhs_", term.name)));
            config.smtlib.assert_definedness_roots = true;
            let restricted = export_equivalence_smtlib2(&lhs, &rhs, &config).unwrap();
            assert!(restricted.contains(&restriction));
            assert!(script.contains(&format!("(bvurem lhs_{right} #x08)")));
            assert!(script.contains(&format!("({first} lhs_{left} rot_count)")));
            assert!(script.contains(&format!("(bvult lhs_{right} #x08)")));
        }
    }

    #[test]
    fn replay_labels_distinguish_choices_and_keep_named_inputs() {
        let mut cx = Context::new();
        let mut symbols = BwSymbolTable::default();
        let choice = "lhs.choice.Unspecified.0";
        for label in [choice, choice, "unique"] {
            assert!(symbols.fresh(&mut cx, label.into(), 8).is_ok());
        }
        let suffixed = format!("{choice}#0");
        for name in [choice, suffixed.as_str()] {
            assert!(symbols.intern_named(&mut cx, name, 8).is_ok());
        }
        let model: Vec<_> = (0..5)
            .map(|id| {
                (
                    SymbolKey::U64(id),
                    BitVec::from_limbs(Width::W8, &[id]).unwrap(),
                )
            })
            .collect();
        let described = symbols.describe(&model).unwrap();
        let labels: BTreeMap<_, _> = described.iter().cloned().collect();
        assert_eq!(labels.len(), model.len());
        assert_eq!(labels[choice].as_u64(), Some(3));
        assert_eq!(labels[&suffixed].as_u64(), Some(4));
        assert_eq!(labels["unique"].as_u64(), Some(2));
        let partial = symbols.describe(&model[..1]).unwrap();
        assert!(described.contains(&partial[0]));
    }

    #[test]
    fn replay_completes_eliminated_inputs_and_rejects_spurious_witnesses() {
        let mut cx = Context::new();
        let x = cx.symbol(SymbolKey::U64(0), Width::W128).unwrap();
        let narrow = Width::new(7).unwrap();
        let y = cx.symbol(SymbolKey::U64(1), narrow).unwrap();
        let b = cx.sext(y, Width::W128).unwrap();
        let a = cx.add(x, b).unwrap();
        // The reduced question x != 0 no longer mentions y.
        let candidate = |x| vec![(SymbolKey::U64(0), x)];
        let found = BwProver::replay(&mut cx, a, b, candidate(BitVec::ones(Width::W128))).unwrap();
        let BwEquality::Different(Some(model)) = found else {
            panic!("missing counterexample");
        };
        assert_eq!(model[1], (SymbolKey::U64(1), BitVec::zero(narrow)));
        let out = cx.eval(&[a, b], model.as_slice()).unwrap();
        assert_ne!(out[0], out[1]);
        assert!(BwProver::replay(&mut cx, a, b, candidate(BitVec::zero(Width::W128))).is_err());
    }

    #[test]
    fn samples_can_refute_definedness_but_cannot_prove_it() {
        let mut cx = Context::new();
        let x = cx.symbol(SymbolKey::U64(0), Width::W128).unwrap();
        let zero = cx.zero(Width::W128).unwrap();
        let total = BwMeaning {
            value: x,
            invalid: None,
            bits: 128,
        };
        let partial = BwMeaning {
            invalid: Some(cx.ne(x, zero).unwrap()),
            ..total
        };
        let check = |cx: &mut Context, samples| {
            let config = ObligationEquivConfig {
                max_exhaustive_bits: 0,
                max_engine_work: 0,
                samples,
                ..ObligationEquivConfig::default()
            };
            BwProver {
                engine: Engine::standard(),
                config: &config,
                rng: config.seed,
            }
            .check_pair(cx, partial, total, true)
            .unwrap()
        };
        // At x = 0 both are defined. A second sample refutes equality elsewhere.
        assert!(matches!(check(&mut cx, 1), BwDecision::Unknown));
        let BwDecision::Refuted(ObligationEquivMismatchKind::Definedness, Some(model)) =
            check(&mut cx, 2)
        else {
            panic!("missing definedness counterexample");
        };
        assert_eq!(model, [(SymbolKey::U64(0), BitVec::ones(Width::W128))]);
    }

    #[test]
    fn native_unknown_keeps_path_guards_in_the_smt_query() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 7).unwrap();
        let y = arena.named_symbol("y", 7).unwrap();
        let guard = arena.compare(CmpOp::Eq, x, y).unwrap();
        let side = |value| {
            let mut builder = ProofObligationBuilder::new(&arena, 0);
            builder.assumption(guard).unwrap();
            builder
                .output(ProofOutputKind::Named("out".into()), value)
                .unwrap();
            builder.build(&ProofObligationLimits::STANDARD).unwrap()
        };
        let (lhs, rhs) = (side(x), side(y));
        let report =
            check_obligation_equivalence(&lhs, &rhs, &ObligationEquivConfig::default()).unwrap();
        assert!(matches!(
            report.outcome,
            ObligationEquivOutcome::Unknown { .. }
        ));
        let script = export_equivalence_smtlib2(&lhs, &rhs, &SmtLibEquivConfig::default()).unwrap();
        assert!(script.contains("(assert (and lhs_"));
        assert!(script.contains("(assert (and rhs_"));
    }

    #[test]
    fn correlated_choices_keep_both_domain_restrictions() {
        let side = |min: &'static [u64], max: &'static [u64]| {
            let mut arena = ExprArena::default();
            let value = arena
                .choice(architectura_core::ChoiceRequest {
                    kind: ChoiceKind::Unspecified,
                    scope: ChoiceScope::ProducedValue,
                    correlation: None,
                    bits: 8,
                    domain: architectura_core::ChoiceDomainRef::UnsignedRange { min, max },
                })
                .unwrap();
            let mut builder = ProofObligationBuilder::new(&arena, 0);
            builder
                .output(ProofOutputKind::Named("out".into()), value)
                .unwrap();
            builder.build(&ProofObligationLimits::STANDARD).unwrap()
        };
        let (lhs, rhs) = (side(&[2], &[5]), side(&[3], &[6]));
        let config = SmtLibEquivConfig {
            correlate_choices: true,
            ..Default::default()
        };
        let script = export_equivalence_smtlib2(&lhs, &rhs, &config).unwrap();
        assert!(script.contains("(bvule #x02 lhs_"));
        assert!(script.contains("(bvule #x03 rhs_"));
        assert!(!script.contains("(declare-const rhs_"));
    }

    #[test]
    fn bv_literal_formats_exact_widths_and_hex_or_binary() {
        assert_eq!(bv_literal(&[0], 1).unwrap(), "#b0");
        assert_eq!(bv_literal(&[1], 1).unwrap(), "#b1");
        assert_eq!(bv_literal(&[5], 3).unwrap(), "#b101");
        assert_eq!(bv_literal(&[0xa], 4).unwrap(), "#xa");
        assert_eq!(bv_literal(&[0x05], 8).unwrap(), "#x05");
        assert_eq!(bv_literal(&[1], 64).unwrap(), "#x0000000000000001");
        assert_eq!(
            bv_literal(&[1, 2], 128).unwrap(),
            "#x00000000000000020000000000000001"
        );
        assert_eq!(bv_signed_min(8), "#x80");
        assert_eq!(bv_signed_max(8), "#x7f");
        assert_eq!(bv_signed_min(1), "#b1");
        assert_eq!(bv_signed_max(1), "#b0");
    }

    #[test]
    fn obligation_smtlib2_covers_ops_definedness_and_choice_domains() {
        let mut arena = ExprArena::default();
        let x = arena.named_symbol("x", 8).unwrap();
        let y = arena.named_symbol("y", 8).unwrap();
        let c_range = arena
            .choice(architectura_core::ChoiceRequest {
                kind: ChoiceKind::Unspecified,
                scope: ChoiceScope::ProducedValue,
                correlation: None,
                bits: 8,
                domain: architectura_core::ChoiceDomainRef::UnsignedRange {
                    min: &[2],
                    max: &[5],
                },
            })
            .unwrap();
        let sum = arena.binop(BinOp::AddSatS, x, y, 8).unwrap();
        let div = arena.binop(BinOp::SDiv, sum, c_range, 8).unwrap();
        let pop = arena.unop(UnOp::Popcnt, div, 8).unwrap();
        let clz = arena.unop(UnOp::Clz, pop, 8).unwrap();
        let ctz = arena.unop(UnOp::Ctz, clz, 8).unwrap();
        let rev = arena.unop(UnOp::BitReverse, ctz, 8).unwrap();
        let cmp = arena.compare(CmpOp::SLe, x, rev).unwrap();
        let sel = arena.select(cmp, rev, y).unwrap();

        let mut builder = ProofObligationBuilder::new(&arena, 0);
        builder.definedness_of(sel).unwrap();
        builder
            .output(ProofOutputKind::Named("result".to_owned()), sel)
            .unwrap();
        let obligation = builder.build(&ProofObligationLimits::STANDARD).unwrap();

        let script = obligation.to_smtlib2(&SmtLibConfig::default()).unwrap();
        assert!(script.contains("(set-logic QF_BV)"));
        assert!(script.contains("(bvule #x02"));
        assert!(script.contains("bvsdiv"));
        assert!(script.contains("bvsle"));
        assert!(script.contains("(define-fun out_0 () (_ BitVec 8)"));
        assert!(script.contains("(check-sat)"));
    }

    #[cfg(feature = "x86")]
    #[test]
    fn x86_instruction_equivalence_and_smtlib2_export() {
        use crate::ir::{BasicBlock, BlockId, Function, Terminator};
        use crate::lifter::Lifter;
        use crate::symex::{build_symbolic_program, execute, ExecutionConfig, PathExit};
        use architectura_core::{ChoiceId, ChoiceKey, ChoiceScope, RegisterRole};

        const LOGIC_CLEARS_AUXILIARY_CARRY: ChoiceKey = ChoiceKey(8733);

        let lifter = Lifter::x86_64().unwrap();
        let build_obligation = |bytes: &[u8]| -> ProofObligation {
            let seq = lifter.lift_sequence(bytes, 0x1000).unwrap();
            let mut func = Function::new(BlockId(0));
            let mut block = BasicBlock::new(BlockId(0), 0x1000);
            for insn in seq {
                block.fragments.push(insn.fragment);
            }
            block.terminator = Terminator::Return { target: None };
            func.insert_block(block);
            func.mark_complete().unwrap();

            let mut prog = build_symbolic_program(&func, lifter.manifest()).unwrap();
            let arena = prog.arena();
            let clears_auxiliary_carry = (0..arena.choice_count())
                .filter_map(|index| arena.choice_expr(ChoiceId(u32::try_from(index).unwrap())))
                .find(|&choice| {
                    let request = arena.choice_spec(choice).unwrap().unwrap().request;
                    request.scope == ChoiceScope::MachineProfile
                        && request.correlation == Some(LOGIC_CLEARS_AUXILIARY_CARRY)
                });
            let mut bindings = HashMap::new();
            if let Some(choice) = clears_auxiliary_carry {
                // Leave the selected machine profile symbolic so the RAX
                // proof covers both values of the logical AF policy.
                let selected = prog
                    .arena_mut()
                    .named_symbol("x86.logic_clears_auxiliary_carry", 1)
                    .unwrap();
                bindings.insert(choice, selected);
            }
            let report = execute(&mut prog, &ExecutionConfig::default(), &bindings);
            assert_eq!(report.paths.len(), 1);
            assert!(
                matches!(report.paths[0].exit, PathExit::Return { target: None }),
                "{bytes:02x?}: {:?}",
                report.paths[0].exit
            );
            ProofObligation::from_program_path(
                &prog,
                &report.paths[0],
                &ProofObligationLimits::STANDARD,
            )
            .unwrap()
        };

        // add rax, rbx (48 01 d8) vs lea rax, [rax+rbx] (48 8d 04 18)
        let add_obl = build_obligation(&[0x48, 0x01, 0xd8]);
        let lea_obl = build_obligation(&[0x48, 0x8d, 0x04, 0x18]);

        // Ignoring flags: RAX is equivalent.
        let non_flag_outputs: Vec<ProofOutputKind> = add_obl
            .roots
            .iter()
            .filter_map(|r| match &r.kind {
                ProofRootKind::Output(k @ ProofOutputKind::Register { id, .. })
                    if id.role != RegisterRole::Flag =>
                {
                    Some(k.clone())
                }
                _ => None,
            })
            .collect();
        let eq_report = check_obligation_equivalence(
            &add_obl,
            &lea_obl,
            &ObligationEquivConfig {
                outputs: Some(non_flag_outputs.clone()),
                ..ObligationEquivConfig::default()
            },
        )
        .unwrap();
        assert_eq!(eq_report.outcome, ObligationEquivOutcome::Equivalent);

        // Including flags: add mutates flags while lea preserves them -> Inequivalent.
        let neq_report =
            check_obligation_equivalence(&add_obl, &lea_obl, &ObligationEquivConfig::default())
                .unwrap();
        assert!(matches!(
            neq_report.outcome,
            ObligationEquivOutcome::Inequivalent { .. }
        ));

        // xor eax, eax (31 c0) vs sub eax, eax (29 c0): equivalent on RAX
        // for every profile. AF can differ on the unspecified profile.
        let xor_obl = build_obligation(&[0x31, 0xc0]);
        let sub_obl = build_obligation(&[0x29, 0xc0]);
        let rax_only = vec![ProofOutputKind::Register {
            id: architectura_core::RegisterId::physical(
                crate::x86::regmap::RAX,
                crate::x86::regmap::ARCH,
            ),
            bits: 64,
        }];
        let xor_sub_rax = check_obligation_equivalence(
            &xor_obl,
            &sub_obl,
            &ObligationEquivConfig {
                outputs: Some(rax_only.clone()),
                ..ObligationEquivConfig::default()
            },
        )
        .unwrap();
        assert_eq!(xor_sub_rax.outcome, ObligationEquivOutcome::Equivalent);

        let xor_sub_all =
            check_obligation_equivalence(&xor_obl, &sub_obl, &ObligationEquivConfig::default())
                .unwrap();
        assert!(matches!(
            xor_sub_all.outcome,
            ObligationEquivOutcome::Inequivalent { .. }
        ));

        // Export SMT-LIB2 refutation queries and cross-check with z3 / bitwuzla if installed.
        let smt_eq = export_equivalence_smtlib2(
            &add_obl,
            &lea_obl,
            &SmtLibEquivConfig {
                outputs: Some(non_flag_outputs),
                ..SmtLibEquivConfig::default()
            },
        )
        .unwrap();
        let smt_neq =
            export_equivalence_smtlib2(&add_obl, &lea_obl, &SmtLibEquivConfig::default()).unwrap();

        for (solver, args) in [("z3", &["-in"][..]), ("bitwuzla", &["--lang", "smt2"][..])] {
            let Ok(mut child) = std::process::Command::new(solver)
                .args(args)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
            else {
                continue;
            };
            use std::io::Write as _;
            child
                .stdin
                .take()
                .unwrap()
                .write_all(smt_eq.as_bytes())
                .unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "{solver} failed on smt_eq: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&output.stdout).trim(),
                "unsat",
                "{solver} should prove add == lea on non-flag regs"
            );

            let mut child = std::process::Command::new(solver)
                .args(args)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            child
                .stdin
                .take()
                .unwrap()
                .write_all(smt_neq.as_bytes())
                .unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(output.status.success());
            assert_eq!(
                String::from_utf8_lossy(&output.stdout).trim(),
                "sat",
                "{solver} should refute add == lea when flags are included"
            );
        }
    }
}
