//! x86 performance-scenario resolution and query adapters.
//!
//! Performance data remains independent from semantic entries. This module
//! joins a checked native iced instruction to Architectura-owned form identity,
//! retains the concrete operand/addressing scenario, and queries independently
//! versioned performance and fusion records without inventing defaults.

use std::fmt;
use std::sync::OnceLock;

use architectura_core::{
    AddressingScenario, Architecture, CacheLevel, Cond, DataDependence, DecoratorKind,
    DisplacementClass, FusionEffect, FusionPlacement, InsnView, InstructionFormId,
    InstructionPerformance, InstructionScenario, MacroFusionRule, MicroFusionRule,
    MicroFusionSelection, MicroarchitectureId, ProvenanceKind, RoundingScenario, ScenarioFact,
    ScenarioOperandKind, ScenarioPredicate, ValueClass,
};
use iced_x86::{Instruction, Mnemonic, OpKind, Register, RoundingControl};

use crate::x86::decode::IcedInsn;
use crate::x86::form::{
    resolve_iced_form, ResolvedX86Form, X86ExecutionMode, X86FormId, X86FormResolutionError,
};

/// Independent stable namespace for x86 CPU tuning models.
pub const X86_MICROARCHITECTURE_KEY_NAMESPACE: &str = "architectura.x86.microarchitecture.v1";

const FNV1A64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV1A64_OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(FNV1A64_PRIME)
    })
}

/// Mint an x86 CPU-tuning identity from an exact canonical name.
///
/// Names are deliberately case-sensitive and are neither trimmed nor folded.
/// Dataset importers must validate aliases before selecting one canonical name.
pub fn x86_microarchitecture_id(canonical_name: &str) -> MicroarchitectureId {
    let key = format!("{X86_MICROARCHITECTURE_KEY_NAMESPACE}/{canonical_name}");
    MicroarchitectureId::new(Architecture::AMD64, fnv1a64(key.as_bytes()))
}

/// CPU identity plus the canonical name retained for diagnostics and coverage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct X86Microarchitecture {
    pub id: MicroarchitectureId,
    pub canonical_name: String,
}

impl X86Microarchitecture {
    pub fn new(canonical_name: impl Into<String>) -> Self {
        let canonical_name = canonical_name.into();
        Self {
            id: x86_microarchitecture_id(&canonical_name),
            canonical_name,
        }
    }
}

/// Stable form plus all concrete facts available from one checked decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedX86Scenario {
    pub form: ResolvedX86Form,
    pub scenario: InstructionScenario,
}

/// Caller-known environmental facts that cannot be recovered from instruction
/// bytes. Unknown is the conservative default and is never replaced by a
/// guessed cache hit or data-independent timing claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct X86PerformanceAssumptions {
    pub cache_level: CacheLevel,
    pub data_dependence: DataDependence,
}

impl Default for X86PerformanceAssumptions {
    fn default() -> Self {
        Self {
            cache_level: CacheLevel::Unknown,
            data_dependence: DataDependence::Unknown,
        }
    }
}

/// Independently loaded x86 measurements and fusion rules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct X86PerformanceDatabase {
    pub instructions: Vec<InstructionPerformance>,
    pub macro_fusion: Vec<MacroFusionRule>,
    pub micro_fusion: Vec<MicroFusionRule>,
}

impl X86PerformanceDatabase {
    pub const fn empty() -> Self {
        Self {
            instructions: Vec::new(),
            macro_fusion: Vec::new(),
            micro_fusion: Vec::new(),
        }
    }

    /// All CPU/form records, without guessing which concrete scenario will
    /// apply. This is the conservative pre-register-allocation query surface.
    pub fn candidates_for_form(
        &self,
        microarchitecture: MicroarchitectureId,
        form: InstructionFormId,
    ) -> Vec<&InstructionPerformance> {
        self.instructions
            .iter()
            .filter(|record| {
                record.microarchitecture == microarchitecture
                    && record.form == form
                    && record.validate().is_ok()
            })
            .collect()
    }

    fn exact_matches(
        &self,
        microarchitecture: MicroarchitectureId,
        form: InstructionFormId,
        scenario: &InstructionScenario,
    ) -> Vec<&InstructionPerformance> {
        let mut matches = self
            .candidates_for_form(microarchitecture, form)
            .into_iter()
            .filter(|record| record.applies_to(scenario))
            .collect::<Vec<_>>();
        if let Some(specificity) = matches
            .iter()
            .map(|record| scenario_predicates_specificity(&record.applicable_when))
            .max()
        {
            // A specialized scenario row overrides a generic fallback. Equal
            // specificity remains ambiguous so conflicting sources are never
            // silently selected by table order.
            matches.retain(|record| {
                scenario_predicates_specificity(&record.applicable_when) == specificity
            });
        }
        // Multi-source datasets (measured hardware alongside IACA / documented
        // rows for the same microarchitecture and scenario) leave measurement
        // rows and tool-derived rows equally scenario-specific. Break that
        // remaining tie by preferring the stronger evidence class so real
        // hardware measurements never lose to a co-located tool derivation.
        // Equal-strength records still surface as `AmbiguousMeasurement`.
        if let Some(strength) = matches
            .iter()
            .map(|record| record_provenance_strength(record))
            .max()
        {
            matches.retain(|record| record_provenance_strength(record) == strength);
        }
        matches
    }
}

/// Count independently constrained scenario dimensions. This keeps a fully
/// specified operand or address fact more specific than its partial predicate
/// form while leaving genuinely equal constraints ambiguous.
fn scenario_predicate_specificity(predicate: &ScenarioPredicate) -> u16 {
    match predicate {
        ScenarioPredicate::Fact(fact) => match fact {
            ScenarioFact::Operand { .. } | ScenarioFact::SameRegister { .. } => 3,
            ScenarioFact::Addressing(_) => 6,
            ScenarioFact::Decorator { .. } | ScenarioFact::ValueClass { .. } => 2,
            _ => 1,
        },
        ScenarioPredicate::Operand {
            kind, width_bits, ..
        } => 1 + u16::from(kind.is_some()) + u16::from(width_bits.is_some()),
        ScenarioPredicate::Addressing(predicate) => {
            1 + u16::from(predicate.has_base.is_some())
                + u16::from(predicate.has_index.is_some())
                + u16::from(predicate.scale.is_some())
                + u16::from(predicate.displacement.is_some())
                + u16::from(predicate.rip_relative.is_some())
        }
        _ => 1,
    }
}

fn scenario_predicates_specificity(predicates: &[ScenarioPredicate]) -> u64 {
    predicates
        .iter()
        .map(|predicate| u64::from(scenario_predicate_specificity(predicate)))
        .sum()
}

/// Rank one [`ProvenanceKind`] so measured hardware evidence outranks
/// documentation, documentation outranks tool derivations, and tool
/// derivations outrank inference. The `imported` flag on a
/// [`architectura_core::PerformanceProvenance`] is orthogonal — a measurement
/// carried in from another dataset is still stronger evidence than a locally
/// generated tool derivation.
fn provenance_kind_strength(kind: ProvenanceKind) -> u8 {
    match kind {
        ProvenanceKind::Measured => 4,
        ProvenanceKind::Documented => 3,
        ProvenanceKind::ToolDerived => 2,
        ProvenanceKind::Inferred => 1,
        ProvenanceKind::Imported => 1,
        _ => 0,
    }
}

fn record_provenance_strength(record: &InstructionPerformance) -> u8 {
    record
        .provenance
        .iter()
        .map(|provenance| provenance_kind_strength(provenance.kind))
        .max()
        .unwrap_or(0)
}

/// Fully resolved context shared by every non-form-error query result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X86ResolvedPerformanceQuery {
    pub microarchitecture: X86Microarchitecture,
    pub form: ResolvedX86Form,
    pub scenario: InstructionScenario,
}

/// Why an exact form had no applicable measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum X86UnknownMeasurementReason {
    NoRecordsForForm,
    NoApplicableScenario,
}

/// Exact performance-query outcome. No variant fabricates a zero or exact cost.
#[derive(Debug)]
pub enum X86PerformanceQueryResult<'a> {
    Available {
        query: X86ResolvedPerformanceQuery,
        measurement: &'a InstructionPerformance,
    },
    UnknownForm {
        microarchitecture: X86Microarchitecture,
        reason: X86FormResolutionError,
    },
    UnknownMeasurement {
        query: X86ResolvedPerformanceQuery,
        reason: X86UnknownMeasurementReason,
    },
    AmbiguousMeasurement {
        query: X86ResolvedPerformanceQuery,
        measurements: Vec<&'a InstructionPerformance>,
    },
}

/// Conservative form-level result used before concrete scenario facts exist.
#[derive(Debug)]
pub struct X86PerformanceCandidates<'a> {
    pub microarchitecture: X86Microarchitecture,
    pub form: X86FormId,
    pub measurements: Vec<&'a InstructionPerformance>,
}

/// Return every measurement candidate for a stable form without collapsing
/// register/memory or other scenario-specific alternatives.
pub fn performance_candidates_for_form_in<'a>(
    database: &'a X86PerformanceDatabase,
    microarchitecture: &X86Microarchitecture,
    form: X86FormId,
) -> X86PerformanceCandidates<'a> {
    let measurements =
        database.candidates_for_form(microarchitecture.id, form.instruction_form_id());
    X86PerformanceCandidates {
        microarchitecture: microarchitecture.clone(),
        form,
        measurements,
    }
}

/// Canonical-name convenience for [`performance_candidates_for_form_in`].
pub fn performance_candidates_for_named_form_in<'a>(
    database: &'a X86PerformanceDatabase,
    canonical_microarchitecture: &str,
    form: X86FormId,
) -> X86PerformanceCandidates<'a> {
    performance_candidates_for_form_in(
        database,
        &X86Microarchitecture::new(canonical_microarchitecture),
        form,
    )
}

fn operand_kind(kind: OpKind) -> ScenarioOperandKind {
    match kind {
        OpKind::Register => ScenarioOperandKind::Register,
        OpKind::Memory
        | OpKind::MemorySegSI
        | OpKind::MemorySegESI
        | OpKind::MemorySegRSI
        | OpKind::MemorySegDI
        | OpKind::MemorySegEDI
        | OpKind::MemorySegRDI
        | OpKind::MemoryESDI
        | OpKind::MemoryESEDI
        | OpKind::MemoryESRDI => ScenarioOperandKind::Memory,
        OpKind::Immediate8
        | OpKind::Immediate8_2nd
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => ScenarioOperandKind::Immediate,
        OpKind::NearBranch16
        | OpKind::NearBranch32
        | OpKind::NearBranch64
        | OpKind::FarBranch16
        | OpKind::FarBranch32 => ScenarioOperandKind::Branch,
    }
}

fn memory_width_bits(native: &Instruction, mode: X86ExecutionMode) -> u16 {
    let bytes = native.memory_size().size();
    if bytes == 0 {
        mode.bits()
    } else {
        u16::try_from(bytes.saturating_mul(8)).unwrap_or(u16::MAX)
    }
}

fn operand_width_bits(
    native: &Instruction,
    operand: u32,
    kind: OpKind,
    mode: X86ExecutionMode,
) -> u16 {
    match kind {
        OpKind::Register => {
            u16::try_from(native.op_register(operand).size().saturating_mul(8)).unwrap_or(u16::MAX)
        }
        OpKind::Memory
        | OpKind::MemorySegSI
        | OpKind::MemorySegESI
        | OpKind::MemorySegRSI
        | OpKind::MemorySegDI
        | OpKind::MemorySegEDI
        | OpKind::MemorySegRDI
        | OpKind::MemoryESDI
        | OpKind::MemoryESEDI
        | OpKind::MemoryESRDI => memory_width_bits(native, mode),
        OpKind::Immediate8 | OpKind::Immediate8_2nd => 8,
        OpKind::Immediate16 | OpKind::Immediate8to16 | OpKind::NearBranch16 => 16,
        OpKind::Immediate32
        | OpKind::Immediate8to32
        | OpKind::NearBranch32
        | OpKind::FarBranch32 => 32,
        OpKind::Immediate64
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64
        | OpKind::NearBranch64 => 64,
        OpKind::FarBranch16 => 16,
    }
}

fn displacement_class(bytes: u32) -> DisplacementClass {
    match bytes {
        0 => DisplacementClass::None,
        1 => DisplacementClass::Disp8,
        2 => DisplacementClass::Disp16,
        4 => DisplacementClass::Disp32,
        8 => DisplacementClass::Disp64,
        other => DisplacementClass::Other(u8::try_from(other).unwrap_or(u8::MAX)),
    }
}

fn implicit_string_base(kind: OpKind) -> Option<Register> {
    Some(match kind {
        OpKind::MemorySegSI => Register::SI,
        OpKind::MemorySegESI => Register::ESI,
        OpKind::MemorySegRSI => Register::RSI,
        OpKind::MemorySegDI | OpKind::MemoryESDI => Register::DI,
        OpKind::MemorySegEDI | OpKind::MemoryESEDI => Register::EDI,
        OpKind::MemorySegRDI | OpKind::MemoryESRDI => Register::RDI,
        _ => return None,
    })
}

fn addressing_scenario(
    native: &Instruction,
    operand: u8,
    kind: OpKind,
) -> Option<AddressingScenario> {
    if kind == OpKind::Memory {
        let rip_relative = native.is_ip_rel_memory_operand();
        let has_index = !rip_relative && native.memory_index() != Register::None;
        return Some(AddressingScenario {
            operand,
            // RIP/EIP is not a schedulable GPR address-base dependency.
            has_base: !rip_relative && native.memory_base() != Register::None,
            has_index,
            scale: if has_index {
                u8::try_from(native.memory_index_scale()).unwrap_or(u8::MAX)
            } else {
                1
            },
            displacement: displacement_class(native.memory_displ_size()),
            rip_relative,
        });
    }
    implicit_string_base(kind).map(|_| AddressingScenario {
        operand,
        has_base: true,
        has_index: false,
        scale: 1,
        displacement: DisplacementClass::None,
        rip_relative: false,
    })
}

fn value_class(value: u64, bits: u16) -> ValueClass {
    if bits == 0 {
        return ValueClass::Unknown;
    }
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    let value = value & mask;
    if value == 0 {
        ValueClass::Zero
    } else if value == 1 {
        ValueClass::One
    } else if value == mask {
        ValueClass::NegativeOne
    } else if value.is_power_of_two() {
        ValueClass::PowerOfTwo
    } else {
        ValueClass::Other
    }
}

fn same_register(native: &Instruction, first: u32, second: u32) -> bool {
    native.op_kind(first) == OpKind::Register
        && native.op_kind(second) == OpKind::Register
        && native.op_register(first) == native.op_register(second)
}

fn is_zero_idiom(native: &Instruction) -> bool {
    let same = |first, second| {
        first < native.op_count()
            && second < native.op_count()
            && same_register(native, first, second)
    };
    match native.mnemonic() {
        Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Pxor | Mnemonic::Xorps | Mnemonic::Xorpd => {
            same(0, 1)
        }
        Mnemonic::Vpxor
        | Mnemonic::Vpxord
        | Mnemonic::Vpxorq
        | Mnemonic::Vxorps
        | Mnemonic::Vxorpd => same(1, 2),
        _ => false,
    }
}

fn push_prefix_facts(native: &Instruction, facts: &mut Vec<ScenarioFact>) {
    let mut push = |enabled: bool, name: &str| {
        if enabled {
            facts.push(ScenarioFact::Prefix(name.to_string()));
        }
    };
    push(native.has_lock_prefix(), "lock");
    push(native.has_rep_prefix(), "rep");
    push(native.has_repne_prefix(), "repne");
    push(native.has_xacquire_prefix(), "xacquire");
    push(native.has_xrelease_prefix(), "xrelease");
    if native.has_segment_prefix() {
        facts.push(ScenarioFact::Prefix(format!(
            "segment:{:?}",
            native.segment_prefix()
        )));
    }
}

fn rounding_scenario(rounding: RoundingControl) -> RoundingScenario {
    match rounding {
        RoundingControl::None => RoundingScenario::Dynamic,
        RoundingControl::RoundToNearest => RoundingScenario::Nearest,
        RoundingControl::RoundDown => RoundingScenario::Down,
        RoundingControl::RoundUp => RoundingScenario::Up,
        RoundingControl::RoundTowardZero => RoundingScenario::TowardZero,
    }
}

/// Resolve a concrete performance scenario directly from the retained native
/// iced instruction. In particular, this does not use normalized `MemoryView`,
/// which intentionally resolves away RIP-relative encoding shape.
pub fn resolve_instruction_scenario_with_assumptions(
    insn: &IcedInsn,
    assumptions: X86PerformanceAssumptions,
) -> Result<ResolvedX86Scenario, X86FormResolutionError> {
    let form = resolve_iced_form(insn)?;
    let native = insn.instruction();
    let mut facts = Vec::with_capacity(16 + native.op_count() as usize * 3);
    facts.push(ScenarioFact::ExecutionMode(form.mode.bits()));
    facts.push(ScenarioFact::EncodingFamily(
        form.encoding_family.as_str().to_string(),
    ));
    push_prefix_facts(native, &mut facts);

    for operand in 0..native.op_count() {
        let operand_u8 = u8::try_from(operand).expect("iced has at most five operands");
        let kind = native.op_kind(operand);
        let width_bits = operand_width_bits(native, operand, kind, form.mode);
        facts.push(ScenarioFact::Operand {
            operand: operand_u8,
            kind: operand_kind(kind),
            width_bits,
        });
        if let Some(addressing) = addressing_scenario(native, operand_u8, kind) {
            facts.push(ScenarioFact::Addressing(addressing));
        }
        if operand_kind(kind) == ScenarioOperandKind::Immediate {
            facts.push(ScenarioFact::ValueClass {
                operand: operand_u8,
                class: value_class(native.immediate(operand), width_bits),
            });
        }
    }

    for first in 0..native.op_count() {
        if native.op_kind(first) != OpKind::Register {
            continue;
        }
        for second in (first + 1)..native.op_count() {
            if native.op_kind(second) != OpKind::Register {
                continue;
            }
            facts.push(ScenarioFact::SameRegister {
                first: u8::try_from(first).expect("iced operand index fits u8"),
                second: u8::try_from(second).expect("iced operand index fits u8"),
                same: same_register(native, first, second),
            });
        }
    }

    let decorators = [
        (DecoratorKind::Mask, native.has_op_mask()),
        (DecoratorKind::Zeroing, native.zeroing_masking()),
        (DecoratorKind::Broadcast, native.is_broadcast()),
        (
            DecoratorKind::SuppressAllExceptions,
            native.suppress_all_exceptions(),
        ),
        (
            DecoratorKind::EmbeddedRounding,
            native.rounding_control() != RoundingControl::None,
        ),
    ];
    facts.extend(
        decorators
            .into_iter()
            .map(|(kind, enabled)| ScenarioFact::Decorator { kind, enabled }),
    );
    facts.push(ScenarioFact::Rounding(rounding_scenario(
        native.rounding_control(),
    )));
    facts.push(ScenarioFact::ZeroIdiom(is_zero_idiom(native)));
    facts.push(ScenarioFact::CacheLevel(assumptions.cache_level));
    facts.push(ScenarioFact::DataDependence(assumptions.data_dependence));

    Ok(ResolvedX86Scenario {
        form,
        scenario: InstructionScenario { facts },
    })
}

/// Resolve a concrete scenario with conservative unknown environmental facts.
pub fn resolve_instruction_scenario(
    insn: &IcedInsn,
) -> Result<ResolvedX86Scenario, X86FormResolutionError> {
    resolve_instruction_scenario_with_assumptions(insn, X86PerformanceAssumptions::default())
}

/// Query one caller-supplied database with explicit environmental assumptions.
pub fn performance_for_instruction_with_assumptions_in<'a>(
    database: &'a X86PerformanceDatabase,
    microarchitecture: &X86Microarchitecture,
    insn: &IcedInsn,
    assumptions: X86PerformanceAssumptions,
) -> X86PerformanceQueryResult<'a> {
    let resolved = match resolve_instruction_scenario_with_assumptions(insn, assumptions) {
        Ok(resolved) => resolved,
        Err(reason) => {
            return X86PerformanceQueryResult::UnknownForm {
                microarchitecture: microarchitecture.clone(),
                reason,
            }
        }
    };
    let query = X86ResolvedPerformanceQuery {
        microarchitecture: microarchitecture.clone(),
        form: resolved.form,
        scenario: resolved.scenario,
    };
    let candidates = database.candidates_for_form(
        query.microarchitecture.id,
        query.form.id.instruction_form_id(),
    );
    if candidates.is_empty() {
        return X86PerformanceQueryResult::UnknownMeasurement {
            query,
            reason: X86UnknownMeasurementReason::NoRecordsForForm,
        };
    }
    let measurements = database.exact_matches(
        query.microarchitecture.id,
        query.form.id.instruction_form_id(),
        &query.scenario,
    );
    match measurements.as_slice() {
        [] => X86PerformanceQueryResult::UnknownMeasurement {
            query,
            reason: X86UnknownMeasurementReason::NoApplicableScenario,
        },
        [measurement] => X86PerformanceQueryResult::Available { query, measurement },
        _ => X86PerformanceQueryResult::AmbiguousMeasurement {
            query,
            measurements,
        },
    }
}

/// Typed exact query with conservative unknown environmental assumptions.
pub fn performance_for_instruction_in<'a>(
    database: &'a X86PerformanceDatabase,
    microarchitecture: &X86Microarchitecture,
    insn: &IcedInsn,
) -> X86PerformanceQueryResult<'a> {
    performance_for_instruction_with_assumptions_in(
        database,
        microarchitecture,
        insn,
        X86PerformanceAssumptions::default(),
    )
}

/// Canonical-name convenience for [`performance_for_instruction_in`].
pub fn performance_for_named_instruction_in<'a>(
    database: &'a X86PerformanceDatabase,
    canonical_microarchitecture: &str,
    insn: &IcedInsn,
) -> X86PerformanceQueryResult<'a> {
    performance_for_instruction_in(
        database,
        &X86Microarchitecture::new(canonical_microarchitecture),
        insn,
    )
}

fn built_in_database() -> &'static X86PerformanceDatabase {
    static DATABASE: OnceLock<X86PerformanceDatabase> = OnceLock::new();
    DATABASE.get_or_init(X86PerformanceDatabase::empty)
}

/// Query Architectura's built-in x86 measurements.
///
/// The table is intentionally empty until redistribution terms for imported
/// datasets are clarified, so ordinary decoded forms resolve to
/// [`X86PerformanceQueryResult::UnknownMeasurement`].
pub fn performance_for_instruction(
    microarchitecture: &X86Microarchitecture,
    insn: &IcedInsn,
) -> X86PerformanceQueryResult<'static> {
    performance_for_instruction_in(built_in_database(), microarchitecture, insn)
}

/// Built-in-table query with caller-supplied cache/data assumptions.
pub fn performance_for_instruction_with_assumptions(
    microarchitecture: &X86Microarchitecture,
    insn: &IcedInsn,
    assumptions: X86PerformanceAssumptions,
) -> X86PerformanceQueryResult<'static> {
    performance_for_instruction_with_assumptions_in(
        built_in_database(),
        microarchitecture,
        insn,
        assumptions,
    )
}

/// Canonical-name convenience for [`performance_for_instruction`].
pub fn performance_for_named_instruction(
    canonical_microarchitecture: &str,
    insn: &IcedInsn,
) -> X86PerformanceQueryResult<'static> {
    performance_for_instruction(
        &X86Microarchitecture::new(canonical_microarchitecture),
        insn,
    )
}

/// Why a fusion query could not select one exact rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum X86FusionUnknownReason {
    NoMatchingRule,
    AmbiguousRules,
}

/// Macro-fusion query outcome over an exact decoded ordered pair.
#[derive(Debug)]
pub enum X86MacroFusionQueryResult<'a> {
    Matched {
        microarchitecture: X86Microarchitecture,
        first: ResolvedX86Scenario,
        second: ResolvedX86Scenario,
        second_condition: Option<Cond>,
        rule: &'a MacroFusionRule,
        effect: &'a FusionEffect,
    },
    UnknownForm {
        microarchitecture: X86Microarchitecture,
        reason: X86FormResolutionError,
    },
    Unknown {
        microarchitecture: X86Microarchitecture,
        first: ResolvedX86Scenario,
        second: ResolvedX86Scenario,
        second_condition: Option<Cond>,
        reason: X86FusionUnknownReason,
    },
}

/// Query CPU-specific macro fusion for a decoded ordered pair and placement.
pub fn macro_fusion_for_pair_in<'a>(
    database: &'a X86PerformanceDatabase,
    microarchitecture: &X86Microarchitecture,
    first: &IcedInsn,
    second: &IcedInsn,
    placement: FusionPlacement,
) -> X86MacroFusionQueryResult<'a> {
    macro_fusion_for_pair_with_condition_in(
        database,
        microarchitecture,
        first,
        second,
        second.predicate(),
        placement,
    )
}

// Kept separate so callers with an already classified Jcc condition can avoid
// re-deriving it, while the decoded wrapper below always supplies the exact cc.
#[allow(clippy::too_many_arguments)]
pub fn macro_fusion_for_pair_with_condition_in<'a>(
    database: &'a X86PerformanceDatabase,
    microarchitecture: &X86Microarchitecture,
    first_insn: &IcedInsn,
    second_insn: &IcedInsn,
    second_condition: Option<Cond>,
    placement: FusionPlacement,
) -> X86MacroFusionQueryResult<'a> {
    let first = match resolve_instruction_scenario(first_insn) {
        Ok(resolved) => resolved,
        Err(reason) => {
            return X86MacroFusionQueryResult::UnknownForm {
                microarchitecture: microarchitecture.clone(),
                reason,
            }
        }
    };
    let second = match resolve_instruction_scenario(second_insn) {
        Ok(resolved) => resolved,
        Err(reason) => {
            return X86MacroFusionQueryResult::UnknownForm {
                microarchitecture: microarchitecture.clone(),
                reason,
            }
        }
    };
    let matching = database
        .macro_fusion
        .iter()
        .filter(|rule| {
            rule.matches(
                microarchitecture.id,
                first.form.id.instruction_form_id(),
                &first.scenario,
                second.form.id.instruction_form_id(),
                second_condition,
                &second.scenario,
                placement,
            )
        })
        .collect::<Vec<_>>();
    match matching.as_slice() {
        [rule] => X86MacroFusionQueryResult::Matched {
            microarchitecture: microarchitecture.clone(),
            first,
            second,
            second_condition,
            rule,
            effect: &rule.result,
        },
        [] => X86MacroFusionQueryResult::Unknown {
            microarchitecture: microarchitecture.clone(),
            first,
            second,
            second_condition,
            reason: X86FusionUnknownReason::NoMatchingRule,
        },
        _ => X86MacroFusionQueryResult::Unknown {
            microarchitecture: microarchitecture.clone(),
            first,
            second,
            second_condition,
            reason: X86FusionUnknownReason::AmbiguousRules,
        },
    }
}

/// Canonical-name convenience for [`macro_fusion_for_pair_in`].
pub fn macro_fusion_for_named_pair_in<'a>(
    database: &'a X86PerformanceDatabase,
    canonical_microarchitecture: &str,
    first: &IcedInsn,
    second: &IcedInsn,
    placement: FusionPlacement,
) -> X86MacroFusionQueryResult<'a> {
    macro_fusion_for_pair_in(
        database,
        &X86Microarchitecture::new(canonical_microarchitecture),
        first,
        second,
        placement,
    )
}

/// Micro-fusion/unlamination query outcome for one exact decoded form.
#[derive(Debug)]
pub enum X86MicroFusionQueryResult<'a> {
    Matched {
        microarchitecture: X86Microarchitecture,
        resolved: ResolvedX86Scenario,
        source_count: u8,
        rule: &'a MicroFusionRule,
        selection: MicroFusionSelection<'a>,
    },
    UnknownForm {
        microarchitecture: X86Microarchitecture,
        reason: X86FormResolutionError,
    },
    Unknown {
        microarchitecture: X86Microarchitecture,
        resolved: ResolvedX86Scenario,
        source_count: u8,
        reason: X86FusionUnknownReason,
    },
}

/// Query per-form micro fusion and CPU-specific unlamination.
pub fn micro_fusion_for_instruction_in<'a>(
    database: &'a X86PerformanceDatabase,
    microarchitecture: &X86Microarchitecture,
    insn: &IcedInsn,
    source_count: u8,
) -> X86MicroFusionQueryResult<'a> {
    let resolved = match resolve_instruction_scenario(insn) {
        Ok(resolved) => resolved,
        Err(reason) => {
            return X86MicroFusionQueryResult::UnknownForm {
                microarchitecture: microarchitecture.clone(),
                reason,
            }
        }
    };
    let matching = database
        .micro_fusion
        .iter()
        .filter_map(|rule| {
            rule.select(
                microarchitecture.id,
                resolved.form.id.instruction_form_id(),
                &resolved.scenario,
                source_count,
            )
            .map(|selection| (rule, selection))
        })
        .collect::<Vec<_>>();
    match matching.as_slice() {
        [(rule, selection)] => X86MicroFusionQueryResult::Matched {
            microarchitecture: microarchitecture.clone(),
            resolved,
            source_count,
            rule,
            selection: *selection,
        },
        [] => X86MicroFusionQueryResult::Unknown {
            microarchitecture: microarchitecture.clone(),
            resolved,
            source_count,
            reason: X86FusionUnknownReason::NoMatchingRule,
        },
        _ => X86MicroFusionQueryResult::Unknown {
            microarchitecture: microarchitecture.clone(),
            resolved,
            source_count,
            reason: X86FusionUnknownReason::AmbiguousRules,
        },
    }
}

/// Canonical-name convenience for [`micro_fusion_for_instruction_in`].
pub fn micro_fusion_for_named_instruction_in<'a>(
    database: &'a X86PerformanceDatabase,
    canonical_microarchitecture: &str,
    insn: &IcedInsn,
    source_count: u8,
) -> X86MicroFusionQueryResult<'a> {
    micro_fusion_for_instruction_in(
        database,
        &X86Microarchitecture::new(canonical_microarchitecture),
        insn,
        source_count,
    )
}

impl fmt::Display for X86UnknownMeasurementReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRecordsForForm => formatter.write_str("no measurement records for CPU/form"),
            Self::NoApplicableScenario => {
                formatter.write_str("no measurement applies to the resolved scenario")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{
        AddressingPredicate, ConditionPredicate, CostBound, CyclesPerInstruction, FormPredicate,
        FusionEffect, MacroFusionRestrictions, MicroFusionKind, PerformanceField,
        PerformanceFieldProvenance, PerformanceProvenance, PipelineDomainCounts, PipelineUopCounts,
        ProvenanceKind, Rational, ScenarioPredicate, ThroughputCosts, UnlaminationRule,
    };
    use iced_x86::{Decoder, DecoderOptions};

    fn decode_at(bytes: &[u8], address: u64) -> IcedInsn {
        let mut decoder = Decoder::with_ip(64, bytes, address, DecoderOptions::NONE);
        IcedInsn::try_from(decoder.decode()).expect("valid checked x86 instruction")
    }

    fn decode(bytes: &[u8]) -> IcedInsn {
        decode_at(bytes, 0x1000)
    }

    fn cpu() -> X86Microarchitecture {
        X86Microarchitecture::new("test.cpu.v1")
    }

    fn provenance(source: &str) -> PerformanceProvenance {
        PerformanceProvenance {
            source: source.to_string(),
            source_version: None,
            source_date: None,
            generator_version: "test".to_string(),
            schema_version: 1,
            kind: ProvenanceKind::Documented,
            imported: false,
            locator: None,
        }
    }

    fn measurement(
        form: X86FormId,
        cpu: &X86Microarchitecture,
        predicates: Vec<ScenarioPredicate>,
        source: &str,
    ) -> InstructionPerformance {
        InstructionPerformance {
            form: form.instruction_form_id(),
            microarchitecture: cpu.id,
            applicable_when: predicates,
            latency_edges: vec![],
            resources: vec![],
            pipeline_uops: PipelineUopCounts::default(),
            throughput: ThroughputCosts {
                measured_loop: CostBound::Exact(CyclesPerInstruction(Rational::ONE)),
                ..ThroughputCosts::default()
            },
            provenance: vec![provenance(source)],
            field_provenance: vec![],
        }
    }

    fn operand(operand: u8, kind: ScenarioOperandKind, width_bits: u16) -> ScenarioFact {
        ScenarioFact::Operand {
            operand,
            kind,
            width_bits,
        }
    }

    fn addressing(scenario: &InstructionScenario, operand: u8) -> &AddressingScenario {
        scenario
            .facts
            .iter()
            .find_map(|fact| match fact {
                ScenarioFact::Addressing(address) if address.operand == operand => Some(address),
                _ => None,
            })
            .expect("addressing fact")
    }

    #[test]
    fn microarchitecture_id_has_stable_independent_namespace() {
        let id = x86_microarchitecture_id("intel.skylake");
        assert_eq!(id.architecture(), Architecture::AMD64);
        assert_eq!(id.local(), 0x0c99_4621_abfa_cdc9);
        assert_ne!(
            id.local(),
            x86_microarchitecture_id("Intel.Skylake").local()
        );
    }

    #[test]
    fn same_code_register_and_memory_realizations_share_form_but_not_scenario() {
        let register = resolve_instruction_scenario(&decode(&[0x48, 0x01, 0xd8])).unwrap();
        let memory = resolve_instruction_scenario(&decode(&[0x48, 0x01, 0x18])).unwrap();
        assert_eq!(register.form.iced_symbolic_code, "Add_rm64_r64");
        assert_eq!(register.form.id, memory.form.id);
        assert!(register
            .scenario
            .facts
            .contains(&operand(0, ScenarioOperandKind::Register, 64)));
        assert!(memory
            .scenario
            .facts
            .contains(&operand(0, ScenarioOperandKind::Memory, 64)));
        assert_ne!(register.scenario, memory.scenario);
    }

    #[test]
    fn native_addressing_keeps_index_scale_and_rip_relative_shape() {
        let indexed =
            resolve_instruction_scenario(&decode(&[0x48, 0x03, 0x5c, 0x88, 0x08])).unwrap();
        let address = addressing(&indexed.scenario, 1);
        assert!(address.has_base);
        assert!(address.has_index);
        assert_eq!(address.scale, 4);
        assert_eq!(address.displacement, DisplacementClass::Disp8);
        assert!(!address.rip_relative);

        let rip =
            resolve_instruction_scenario(&decode(&[0x48, 0x03, 0x1d, 0x00, 0x00, 0x00, 0x00]))
                .unwrap();
        let address = addressing(&rip.scenario, 1);
        assert!(address.rip_relative);
        assert!(!address.has_base, "RIP must not become a GPR dependency");
        assert!(!address.has_index);
    }

    #[test]
    fn scenario_keeps_decorators_immediates_zero_idiom_and_assumptions() {
        let masked =
            resolve_instruction_scenario(&decode(&[0x62, 0xf1, 0x6e, 0x89, 0x58, 0xc3])).unwrap();
        assert!(masked.scenario.facts.contains(&ScenarioFact::Decorator {
            kind: DecoratorKind::Mask,
            enabled: true,
        }));
        assert!(masked.scenario.facts.contains(&ScenarioFact::Decorator {
            kind: DecoratorKind::Zeroing,
            enabled: true,
        }));

        let push_one = resolve_instruction_scenario(&decode(&[0x6a, 0x01])).unwrap();
        assert!(push_one.scenario.facts.contains(&ScenarioFact::ValueClass {
            operand: 0,
            class: ValueClass::One,
        }));

        let zero = resolve_instruction_scenario(&decode(&[0x31, 0xc0])).unwrap();
        assert!(zero.scenario.facts.contains(&ScenarioFact::SameRegister {
            first: 0,
            second: 1,
            same: true,
        }));
        assert!(zero.scenario.facts.contains(&ScenarioFact::ZeroIdiom(true)));

        let assumed = resolve_instruction_scenario_with_assumptions(
            &decode(&[0x48, 0x01, 0xd8]),
            X86PerformanceAssumptions {
                cache_level: CacheLevel::L2,
                data_dependence: DataDependence::Dependent,
            },
        )
        .unwrap();
        assert!(assumed
            .scenario
            .facts
            .contains(&ScenarioFact::CacheLevel(CacheLevel::L2)));
        assert!(assumed
            .scenario
            .facts
            .contains(&ScenarioFact::DataDependence(DataDependence::Dependent)));
    }

    #[test]
    fn empty_builtin_table_reports_unknown_measurement_with_resolved_context() {
        let cpu = cpu();
        let instruction = decode(&[0x48, 0x01, 0xd8]);
        match performance_for_instruction(&cpu, &instruction) {
            X86PerformanceQueryResult::UnknownMeasurement { query, reason } => {
                assert_eq!(query.microarchitecture, cpu);
                assert_eq!(query.form.iced_symbolic_code, "Add_rm64_r64");
                assert_eq!(reason, X86UnknownMeasurementReason::NoRecordsForForm);
            }
            result => panic!("unexpected built-in query result: {result:?}"),
        }
    }

    #[test]
    fn exact_query_separates_realizations_and_prefers_most_specific_row() {
        let cpu = cpu();
        let register = decode(&[0x48, 0x01, 0xd8]);
        let memory = decode(&[0x48, 0x01, 0x18]);
        let form = resolve_instruction_scenario(&register).unwrap().form.id;
        let register_predicate =
            ScenarioPredicate::Fact(operand(0, ScenarioOperandKind::Register, 64));
        let memory_predicate = ScenarioPredicate::Fact(operand(0, ScenarioOperandKind::Memory, 64));
        let database = X86PerformanceDatabase {
            instructions: vec![
                measurement(form, &cpu, vec![], "generic"),
                measurement(
                    form,
                    &cpu,
                    vec![ScenarioPredicate::Operand {
                        operand: 0,
                        kind: Some(ScenarioOperandKind::Register),
                        width_bits: None,
                    }],
                    "partial-register",
                ),
                measurement(form, &cpu, vec![register_predicate], "register"),
                measurement(form, &cpu, vec![memory_predicate], "memory"),
            ],
            ..X86PerformanceDatabase::default()
        };

        for (instruction, expected) in [(&register, "register"), (&memory, "memory")] {
            match performance_for_instruction_in(&database, &cpu, instruction) {
                X86PerformanceQueryResult::Available { measurement, .. } => {
                    assert_eq!(measurement.provenance[0].source, expected);
                }
                result => panic!("unexpected exact query result: {result:?}"),
            }
        }

        let candidates = performance_candidates_for_form_in(&database, &cpu, form);
        assert_eq!(candidates.measurements.len(), 4);
    }

    #[test]
    fn equal_specificity_conflicts_remain_ambiguous() {
        let cpu = cpu();
        let instruction = decode(&[0x48, 0x01, 0xd8]);
        let form = resolve_instruction_scenario(&instruction).unwrap().form.id;
        let predicate = ScenarioPredicate::Fact(operand(0, ScenarioOperandKind::Register, 64));
        let database = X86PerformanceDatabase {
            instructions: vec![
                measurement(form, &cpu, vec![predicate.clone()], "source-a"),
                measurement(form, &cpu, vec![predicate], "source-b"),
            ],
            ..X86PerformanceDatabase::default()
        };
        assert!(matches!(
            performance_for_instruction_in(&database, &cpu, &instruction),
            X86PerformanceQueryResult::AmbiguousMeasurement { measurements, .. }
                if measurements.len() == 2
        ));
    }

    #[test]
    fn malformed_records_are_not_exposed_as_candidates() {
        let cpu = cpu();
        let instruction = decode(&[0x48, 0x01, 0xd8]);
        let form = resolve_instruction_scenario(&instruction).unwrap().form.id;
        let mut malformed = measurement(form, &cpu, vec![], "invalid");
        malformed.field_provenance = vec![PerformanceFieldProvenance {
            field: PerformanceField::MeasuredLoopThroughput,
            provenance_index: 99,
        }];
        assert!(malformed.validate().is_err());
        let database = X86PerformanceDatabase {
            instructions: vec![malformed],
            ..X86PerformanceDatabase::default()
        };
        assert!(performance_candidates_for_form_in(&database, &cpu, form)
            .measurements
            .is_empty());
        assert!(matches!(
            performance_for_instruction_in(&database, &cpu, &instruction),
            X86PerformanceQueryResult::UnknownMeasurement {
                reason: X86UnknownMeasurementReason::NoRecordsForForm,
                ..
            }
        ));
    }

    #[test]
    fn macro_fusion_matches_exact_decoded_jcc_condition_and_order() {
        let cpu = cpu();
        let cmp = decode_at(&[0x39, 0xd8], 0x1000);
        let je = decode_at(&[0x74, 0x00], 0x1002);
        let jne = decode_at(&[0x75, 0x00], 0x1002);
        let first = resolve_instruction_scenario(&cmp).unwrap().form.id;
        let second = resolve_instruction_scenario(&je).unwrap().form.id;
        let rule = MacroFusionRule {
            microarchitecture: cpu.id,
            first: FormPredicate::Exact(first.instruction_form_id()),
            second: FormPredicate::Exact(second.instruction_form_id()),
            second_condition: ConditionPredicate::Exact(Cond::Eq),
            restrictions: MacroFusionRestrictions {
                allowed_modes: vec![64],
                required_adjacency: true,
                ..MacroFusionRestrictions::default()
            },
            result: FusionEffect::default(),
            provenance: vec![provenance("curated")],
        };
        let database = X86PerformanceDatabase {
            macro_fusion: vec![rule],
            ..X86PerformanceDatabase::default()
        };
        let placement = FusionPlacement {
            adjacent: true,
            first_address: 0x1000,
            first_len: 2,
            second_len: 2,
        };
        assert!(matches!(
            macro_fusion_for_pair_in(&database, &cpu, &cmp, &je, placement),
            X86MacroFusionQueryResult::Matched {
                second_condition: Some(Cond::Eq),
                ..
            }
        ));
        assert!(matches!(
            macro_fusion_for_pair_in(&database, &cpu, &cmp, &jne, placement),
            X86MacroFusionQueryResult::Unknown {
                reason: X86FusionUnknownReason::NoMatchingRule,
                ..
            }
        ));
    }

    #[test]
    fn indexed_address_selects_microfusion_unlamination() {
        let cpu = cpu();
        let base = decode(&[0x48, 0x03, 0x18]);
        let indexed = decode(&[0x48, 0x03, 0x5c, 0x88, 0x08]);
        let form = resolve_instruction_scenario(&base).unwrap().form.id;
        assert_eq!(
            form,
            resolve_instruction_scenario(&indexed).unwrap().form.id
        );
        let rule = MicroFusionRule {
            microarchitecture: cpu.id,
            form: FormPredicate::Exact(form.instruction_form_id()),
            kind: MicroFusionKind::LoadAndOperation,
            when: vec![],
            maximum_source_count: None,
            counts: PipelineDomainCounts::default(),
            unlamination: vec![UnlaminationRule {
                when: vec![ScenarioPredicate::Addressing(AddressingPredicate {
                    operand: 1,
                    has_base: None,
                    has_index: Some(true),
                    scale: None,
                    displacement: None,
                    rip_relative: None,
                })],
                source_count_above: Some(2),
                resulting_unfused: PipelineUopCounts::default(),
                provenance: vec![provenance("curated")],
            }],
            provenance: vec![provenance("curated")],
        };
        let database = X86PerformanceDatabase {
            micro_fusion: vec![rule],
            ..X86PerformanceDatabase::default()
        };
        assert!(matches!(
            micro_fusion_for_instruction_in(&database, &cpu, &base, 3),
            X86MicroFusionQueryResult::Matched {
                selection: MicroFusionSelection::Fused(_),
                ..
            }
        ));
        assert!(matches!(
            micro_fusion_for_instruction_in(&database, &cpu, &indexed, 3),
            X86MicroFusionQueryResult::Matched {
                selection: MicroFusionSelection::Unlaminated(_),
                ..
            }
        ));
    }

    #[test]
    fn semantic_manifest_fingerprint_is_independent_of_performance_tables() {
        let manifest_before = format!("{:?}", crate::x86::X86_MANIFEST);
        let fingerprint = manifest_before
            .as_bytes()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
            });
        // FX state exposes x87 environment, CPU policy and pointer precision
        // cells; the segmentation model adds the hidden descriptor caches,
        // GDTR/IDTR/LDTR/TR caches and segment-cache layout, and the vendor,
        // user-interrupt and KNC slices add their state banks.
        // The x87-top bank declares TOP's 3- and 8-bit views as one cell.
        assert_eq!(fingerprint, 0x84ed_1180_86dc_53a4);

        let cpu = cpu();
        let form = resolve_instruction_scenario(&decode(&[0x48, 0x01, 0xd8]))
            .unwrap()
            .form
            .id;
        let _performance = X86PerformanceDatabase {
            instructions: vec![measurement(form, &cpu, vec![], "synthetic")],
            ..X86PerformanceDatabase::default()
        };
        assert_eq!(manifest_before, format!("{:?}", crate::x86::X86_MANIFEST));
    }

    #[test]
    fn measured_records_outrank_tool_derived_records_for_the_same_scenario() {
        let cpu = cpu();
        let form = resolve_instruction_scenario(&decode(&[0x48, 0x01, 0xd8]))
            .unwrap()
            .form
            .id;
        let mut tool = measurement(form, &cpu, vec![], "iaca");
        tool.provenance[0].kind = ProvenanceKind::ToolDerived;
        tool.throughput = ThroughputCosts {
            measured_loop: CostBound::Exact(CyclesPerInstruction(Rational::integer(2))),
            ..ThroughputCosts::default()
        };
        let mut measured = measurement(form, &cpu, vec![], "hardware");
        measured.provenance[0].kind = ProvenanceKind::Measured;
        measured.throughput = ThroughputCosts {
            measured_loop: CostBound::Exact(CyclesPerInstruction(Rational::ONE)),
            ..ThroughputCosts::default()
        };
        let database = X86PerformanceDatabase {
            instructions: vec![tool.clone(), measured.clone()],
            ..X86PerformanceDatabase::default()
        };
        match performance_for_instruction_in(&database, &cpu, &decode(&[0x48, 0x01, 0xd8])) {
            X86PerformanceQueryResult::Available { measurement, .. } => {
                assert_eq!(measurement.throughput, measured.throughput);
                assert_eq!(measurement.provenance[0].kind, ProvenanceKind::Measured);
            }
            other => panic!("measurement must outrank a co-located IACA row, got {other:?}"),
        }

        // Two measured rows with the same scenario stay ambiguous — the
        // provenance tie-breaker never silently picks a winner among equal
        // evidence classes.
        let mut second_measured = measured.clone();
        second_measured.throughput = ThroughputCosts {
            measured_loop: CostBound::Exact(CyclesPerInstruction(Rational::integer(3))),
            ..ThroughputCosts::default()
        };
        let ambiguous = X86PerformanceDatabase {
            instructions: vec![measured.clone(), second_measured],
            ..X86PerformanceDatabase::default()
        };
        match performance_for_instruction_in(&ambiguous, &cpu, &decode(&[0x48, 0x01, 0xd8])) {
            X86PerformanceQueryResult::AmbiguousMeasurement { measurements, .. } => {
                assert_eq!(measurements.len(), 2);
            }
            other => {
                panic!("two equally strong measured rows must remain ambiguous, got {other:?}")
            }
        }
    }
}
