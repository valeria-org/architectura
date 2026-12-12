//! `archsem-export` — emit declarative semantic tables and generated coverage.
//!
//! Because L1/L2 entries are pure data, the whole declarative model is
//! machine-readable and lossless for those tiers; L3 (`Pattern::Native`) and
//! opaque (`Pattern::Opaque`) entries export their structured contract, not the
//! native handler body. Coverage schema 9 additionally exports each exact resolved
//! program, implementation dispositions, and decoder-catalog mappings, including
//! aliases, intentional flow-only branches, explicit unsupported forms, and
//! unreachable table rows. Reviewed release labels are checked against the
//! independently resolved implementation disposition before JSON is emitted.
//!
//! ```text
//! archsem-export x86                 > x86.json
//! archsem-export arm64               > arm64.json
//! archsem-export coverage x86        > x86-coverage.json
//! archsem-export coverage arm64      > arm64-coverage.json
//! archsem-export coverage x86 --profile x86.avx > x86-avx-coverage.json
//! archsem-export inspect x86 4801d8 [address]
//! archsem-export inspect arm64 d2800020 [address]
//! archsem-export smtlib x86 4801d8 [--simplify] [--address 0x1000]
//! archsem-export equiv x86 "48 01 c0" "48 d1 e0" --no-flags [--smtlib]
//! ```

mod equiv;
mod inspect;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use architectura_core::{
    infer_program_effects_for_insn, program_coverage_features, AddrSpace, ArchManifest,
    Architecture, ArchitectureProfileId, CanonicalEncode, CanonicalEncoder, Cond, CoverageLabel,
    FlowClass, InsnView, MemoryEventKind, MemoryView, OpaqueIntrinsic, OperandView, Pattern,
    ProgramMemorySource, ProgramRegisterEffectKind, ProgramRegisterTarget, RegisterDesc,
    RegisterId, SemEntry, SemProgram, SemanticFidelity, SemanticImplementationDisposition,
    ValidationEvidence, WriteMask, Writeback,
};
use serde::Serialize;

type FidelityAudit = fn(&SemEntry) -> SemanticFidelity;
type ModeledOpaqueBoundary = fn(&str) -> bool;

fn export(table: &[SemEntry], audit: FidelityAudit) -> String {
    let audited: Vec<_> = table
        .iter()
        .map(|entry| {
            let mut audited = *entry;
            audited.fidelity = audit(entry);
            audited
        })
        .collect();
    serde_json::to_string_pretty(&audited).expect("SemEntry is Serialize")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ResolutionKind {
    /// The architecture's `program_for` migration layer shadows the table row.
    ArchitectureProgram,
    /// The table row carries a program directly.
    EntryProgram,
    /// No program resolves the row: lift refuses it (explicit unsupported).
    NativeHandler,
    /// A declared structured opaque boundary.
    StructuredOpaque,
}

/// Whether a selected provider executes modeled semantics, preserves a typed
/// opaque boundary, or explicitly declines the instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ImplementationDisposition {
    Implemented,
    ImplementedWithOpaqueBoundary,
    ExplicitOpaque,
    ExplicitUnsupported,
}

impl ImplementationDisposition {
    const fn semantic(self) -> SemanticImplementationDisposition {
        match self {
            Self::Implemented => SemanticImplementationDisposition::Modeled,
            Self::ImplementedWithOpaqueBoundary => {
                SemanticImplementationDisposition::ModeledWithOpaqueBoundary
            }
            Self::ExplicitOpaque => SemanticImplementationDisposition::StructuredOpaque,
            Self::ExplicitUnsupported => SemanticImplementationDisposition::Unsupported,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DecoderRoute {
    SemanticTable,
    ControlFlowMetadata,
    Unsupported,
    /// A decoder pseudo-code that is not an instruction (iced's `INVALID`
    /// sentinel and the `db`/`dw`/`dd`/`dq`/zero-length directives). Nothing
    /// executes, so it is neither modeled nor a coverage gap.
    NotAnInstruction,
    /// An encoding a decoder recognizes from observed hardware behaviour that
    /// no vendor reference or other public source defines (iced's KNC
    /// `Undoc` opcodes). There is no specification to model, so it is a
    /// reserved encoding rather than a coverage gap.
    UndocumentedReservedEncoding,
}

impl DecoderRoute {
    /// Routes for decoder identities that are not specified instructions and
    /// therefore never count as coverage gaps.
    const fn is_non_instruction(self) -> bool {
        matches!(
            self,
            Self::NotAnInstruction | Self::UndocumentedReservedEncoding
        )
    }
}

/// The label of one decoder-catalog entry or semantic record: the four
/// reviewed [`CoverageLabel`]s of a specified instruction, plus the explicit
/// non-gap classifications of decoder identities that are not specified
/// instructions. `absent` stays reserved for a specified instruction the
/// model does not execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DecoderLabel {
    Faithful,
    Partial,
    Opaque,
    Absent,
    NotAnInstruction,
    UndocumentedReservedEncoding,
}

impl From<CoverageLabel> for DecoderLabel {
    fn from(label: CoverageLabel) -> Self {
        match label {
            CoverageLabel::Faithful => Self::Faithful,
            CoverageLabel::Partial => Self::Partial,
            CoverageLabel::Opaque => Self::Opaque,
            CoverageLabel::Absent => Self::Absent,
            _ => unreachable!("coverage label variants are release-schema exhaustive"),
        }
    }
}

impl PartialEq<CoverageLabel> for DecoderLabel {
    fn eq(&self, other: &CoverageLabel) -> bool {
        *self == Self::from(*other)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
struct DecoderModes {
    mode16: bool,
    mode32: bool,
    mode64: bool,
}

#[derive(Clone, Debug, Serialize)]
struct DecoderCoverageEntry {
    /// Encoding identity for encoding-level semantic catalogs; absent when
    /// dispositions are keyed by mnemonic and encodings are supplemental
    /// inventory instead.
    encoding: Option<String>,
    decoder_mnemonic: String,
    /// Canonical architecture-owned selector membership. Membership may
    /// overlap and is never inferred from whether a backend currently models
    /// the form.
    profiles: Vec<ArchitectureProfileId>,
    modes: Option<DecoderModes>,
    route: DecoderRoute,
    disposition: ImplementationDisposition,
    label: DecoderLabel,
    semantic_index: Option<u16>,
    semantic_mnemonic: Option<&'static str>,
    reason: Option<&'static str>,
    /// Decoder-form evidence for explicit operand count, normalized kind/access
    /// role, and width. This is deliberately not a claim over every immediate
    /// value or decorator combination.
    operand_contracts: Vec<DecoderFormContract>,
}

/// Supplemental decoder encoding inventory when semantic dispositions are
/// naturally keyed by mnemonic. Canonical mnemonics are descriptive only:
/// concrete decoding may select a form-specific alias.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct DecoderEncodingInventoryEntry {
    encoding: String,
    canonical_mnemonic: String,
    profiles: Vec<ArchitectureProfileId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ContractOperandKind {
    Register,
    Immediate,
    Memory,
    Condition,
    RegisterList,
    SystemRegister,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ContractOperandAccess {
    None,
    Read,
    ConditionalRead,
    Write,
    ConditionalWrite,
    ReadWrite,
    ReadConditionalWrite,
    Address,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ContractOperand {
    kind: ContractOperandKind,
    bits: u16,
    access: ContractOperandAccess,
    memory_index_width: Option<u16>,
    register_list_len: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum DecoderContractEvidence {
    /// A concrete decoder form discharged the resolved SemProgram's operand
    /// preconditions and its decoded access roles cover inferred effects.
    Validated,
    /// The form is rejected before semantic execution by an explicit profile
    /// gate or lack of a semantic-table route.
    ExplicitUnsupported,
    /// A whole-row opaque contract intentionally has no modeled operand body.
    WholeRowOpaque,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct DecoderFormContract {
    /// Decoder-native form identity when the enclosing catalog is mnemonic-only.
    encoding: Option<String>,
    /// Concrete evidence input when the decoder has no public form iterator.
    representative: Option<String>,
    /// Form-local profile membership. x86 forms inherit their enclosing exact
    /// encoding membership; AArch64 forms retain alias-sensitive membership.
    profiles: Vec<ArchitectureProfileId>,
    dominant_width: u16,
    vector_shape: Option<(u16, u16)>,
    has_write_mask: bool,
    operands: Vec<ContractOperand>,
    evidence: DecoderContractEvidence,
    /// Form-local rejection reason when one mnemonic spans both supported and
    /// explicitly unsupported architectural profiles.
    reason: Option<&'static str>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
struct DecoderCoverageCounts {
    catalog_entries: usize,
    encoding_inventory_entries: usize,
    semantic_table: usize,
    control_flow_metadata: usize,
    not_an_instruction: usize,
    undocumented_reserved_encoding: usize,
    implemented: usize,
    implemented_with_opaque_boundary: usize,
    explicit_opaque: usize,
    explicit_unsupported: usize,
    faithful: usize,
    partial: usize,
    opaque: usize,
    absent: usize,
    unreachable_table_rows: usize,
}

#[derive(Clone, Debug, Serialize)]
struct DecoderCoverageReport {
    catalog: &'static str,
    /// A stable FNV-1a digest over catalog identities, supplemental encoding
    /// inventory, routes, dispositions, labels, and semantic targets. Checked
    /// baselines make decoder upgrades or implementation/claim changes fail loud.
    mapping_fingerprint: String,
    counts: DecoderCoverageCounts,
    unreachable_table_rows: Vec<&'static str>,
    /// Complete encoding identities supplied by a decoder whose primary
    /// semantic catalog is mnemonic-level. The invalid sentinel is excluded;
    /// this inventory is not itself a semantic-routing claim.
    encoding_inventory: Vec<DecoderEncodingInventoryEntry>,
    entries: Vec<DecoderCoverageEntry>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
struct CoverageCounts {
    rows: usize,
    architecture_programs: usize,
    entry_programs: usize,
    native_handlers: usize,
    structured_opaque: usize,
    verified_program_rows: usize,
    exact: usize,
    conservative_overapproximation: usize,
    underapproximation: usize,
    mixed_partial: usize,
    opaque_dataflow: usize,
    unsupported: usize,
    unknown_fidelity: usize,
    implemented_dispositions: usize,
    implemented_with_opaque_boundary_dispositions: usize,
    explicit_opaque_dispositions: usize,
    explicit_unsupported_dispositions: usize,
    faithful_labels: usize,
    partial_labels: usize,
    opaque_labels: usize,
    absent_labels: usize,
}

#[derive(Clone, Debug, Serialize)]
struct CoverageEntry {
    mnemonic: &'static str,
    declared_pattern: Pattern,
    resolution: ResolutionKind,
    program_slots: Option<u16>,
    program_ops: Option<usize>,
    /// The exact resolved program, including const-authored opaque descriptor
    /// templates. This also exposes architecture shadow programs that are not
    /// embedded in the generated semantic table row.
    resolved_program: Option<&'static SemProgram>,
    opaque_contract: Option<OpaqueIntrinsic>,
    disposition: ImplementationDisposition,
    label: CoverageLabel,
    fidelity: architectura_core::SemanticFidelity,
}

/// Major version of the coverage and profile-coverage report schemas.
const COVERAGE_SCHEMA_MAJOR: u16 = 10;

#[derive(Clone, Debug, Serialize)]
struct CoverageReport {
    schema: &'static str,
    schema_major: u16,
    architecture: &'static str,
    /// Stable digest over reviewed row labels, dispositions, and every
    /// orthogonal fidelity dimension. A classification or metadata change
    /// requires review.
    label_fingerprint: String,
    counts: CoverageCounts,
    decoder: Option<DecoderCoverageReport>,
    profiles: Vec<ArchitectureProfileRecord>,
    semantic_record_fingerprint: String,
    semantic_records: Vec<SemanticCoverageRecord>,
    profile_milestones: Vec<ProfileMilestone>,
    entries: Vec<CoverageEntry>,
}

/// Stable manifest metadata exported without turning a profile selector into a
/// decoder feature or a release-readiness claim.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ArchitectureProfileRecord {
    id: u16,
    name: &'static str,
    description: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct SemanticDefinitionRecord {
    identity: String,
    revision: u32,
    /// Canonical executable-body digest. Identity and revision alone are not
    /// sufficient to bind reviewed coverage baselines to the semantics.
    body_fingerprint: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum SemanticRecordGrain {
    /// An exact x86 decoder encoding whose Code identity includes operand form.
    ExactEncoding,
    /// One real alias-sensitive AArch64 representative decoded from bytes.
    RepresentativeForm,
    /// A decoder mnemonic route for which no concrete representative is kept.
    MnemonicRoute,
    /// Supplemental AArch64 Code identity. Canonical metadata alone is not
    /// sufficient to claim concrete form admission.
    EncodingInventory,
}

/// One exact point in the decoder/profile/semantic-definition coverage space.
/// AArch64 representative forms are emitted separately; one iced x86 `Code`
/// retains all of its normalized operand contracts in one encoding record.
#[derive(Clone, Debug, Serialize)]
struct SemanticCoverageRecord {
    grain: SemanticRecordGrain,
    decoder_mnemonic: String,
    encoding: Option<String>,
    /// Stable decoder/form discriminator. `form_ordinal` is only a diagnostic
    /// position in the current corpus and must not be used as identity.
    form_identity: Option<String>,
    representative: Option<String>,
    form_ordinal: Option<usize>,
    profile_id: u16,
    profile: &'static str,
    modes: Option<DecoderModes>,
    route: DecoderRoute,
    disposition: ImplementationDisposition,
    label: DecoderLabel,
    /// Candidate shared row selected by mnemonic canonicalization. A record
    /// with an unsupported disposition has no executable semantic definition
    /// even when these diagnostic candidate fields are present.
    candidate_semantic_index: Option<u16>,
    candidate_semantic_mnemonic: Option<&'static str>,
    semantic_definition: Option<SemanticDefinitionRecord>,
    fidelity: SemanticFidelity,
    required_evidence: ValidationEvidence,
    reason: Option<&'static str>,
    form_contracts: Vec<DecoderFormContract>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ProfileMilestoneStatus {
    Absent,
    Partial,
    Complete,
}

/// Derived readiness for one independent optional-ISA selector. No global
/// `all instructions ever specified` boolean is exported.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ProfileMilestone {
    profile_id: u16,
    profile: &'static str,
    status: ProfileMilestoneStatus,
    catalog_records: usize,
    faithful_records: usize,
    partial_records: usize,
    opaque_records: usize,
    absent_records: usize,
    /// Records that are not specified instructions (`not_an_instruction`,
    /// `undocumented_reserved_encoding`); they never block completion.
    non_instruction_records: usize,
    evidence_satisfied_records: usize,
    record_fingerprint: String,
}

#[derive(Clone, Debug, Serialize)]
struct ProfileCoverageReport {
    schema: &'static str,
    schema_major: u16,
    architecture: &'static str,
    decoder_mapping_fingerprint: String,
    profiles: Vec<ArchitectureProfileRecord>,
    selected_profile: ArchitectureProfileRecord,
    milestone: ProfileMilestone,
    semantic_records: Vec<SemanticCoverageRecord>,
}

#[derive(Debug)]
enum CoverageError {
    DuplicateMnemonic(&'static str),
    InvalidProgram {
        mnemonic: &'static str,
        source: architectura_core::VerifyErrors,
    },
    InvalidFidelity {
        mnemonic: &'static str,
        source: architectura_core::FidelityValidationError,
    },
    InvalidOpaque {
        mnemonic: &'static str,
        source: architectura_core::OpaqueValidationError,
    },
    InvalidCoverageLabel {
        mnemonic: &'static str,
        source: architectura_core::CoverageLabelError,
    },
    InvalidModeledOpaqueBoundary {
        mnemonic: &'static str,
        reason: &'static str,
    },
    DuplicateDecoderIdentity(String),
    DecoderIndexOutOfRange {
        identity: String,
        index: u16,
        rows: usize,
    },
    DecoderContract {
        identity: String,
        reason: String,
    },
}

impl fmt::Display for CoverageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateMnemonic(mnemonic) => {
                write!(f, "duplicate semantic-table mnemonic {mnemonic:?}")
            }
            Self::InvalidProgram { mnemonic, source } => {
                write!(f, "resolved program for {mnemonic} is invalid: {source}")
            }
            Self::InvalidFidelity { mnemonic, source } => {
                write!(
                    f,
                    "fidelity declaration for {mnemonic} is invalid: {source}"
                )
            }
            Self::InvalidOpaque { mnemonic, source } => {
                write!(f, "opaque contract for {mnemonic} is invalid: {source}")
            }
            Self::InvalidCoverageLabel { mnemonic, source } => {
                write!(f, "coverage label for {mnemonic} is invalid: {source}")
            }
            Self::InvalidModeledOpaqueBoundary { mnemonic, reason } => {
                write!(
                    f,
                    "modeled-with-opaque-boundary disposition for {mnemonic} is invalid: {reason}"
                )
            }
            Self::DuplicateDecoderIdentity(identity) => {
                write!(f, "duplicate decoder catalog identity {identity:?}")
            }
            Self::DecoderIndexOutOfRange {
                identity,
                index,
                rows,
            } => write!(
                f,
                "decoder catalog identity {identity:?} resolved to row {index}, but the table has {rows} rows"
            ),
            Self::DecoderContract { identity, reason } => write!(
                f,
                "decoder form contract {identity:?} is incompatible with its resolved semantic program: {reason}"
            ),
        }
    }
}

fn implementation_disposition(
    mnemonic: &'static str,
    resolution: ResolutionKind,
    program: Option<&SemProgram>,
    modeled_opaque_boundary: ModeledOpaqueBoundary,
) -> Result<ImplementationDisposition, CoverageError> {
    let declared_hybrid = modeled_opaque_boundary(mnemonic);
    if let Some(program) = program {
        return match (
            program_coverage_features(program).opaque_boundary,
            declared_hybrid,
        ) {
            (false, false) => Ok(ImplementationDisposition::Implemented),
            (true, false) => Ok(ImplementationDisposition::ExplicitOpaque),
            (true, true) => Ok(ImplementationDisposition::ImplementedWithOpaqueBoundary),
            (false, true) => Err(CoverageError::InvalidModeledOpaqueBoundary {
                mnemonic,
                reason: "resolved program has no opaque boundary",
            }),
        };
    }

    if declared_hybrid {
        return Err(CoverageError::InvalidModeledOpaqueBoundary {
            mnemonic,
            reason: "row has no resolved program",
        });
    }

    Ok(match resolution {
        ResolutionKind::StructuredOpaque => ImplementationDisposition::ExplicitOpaque,
        ResolutionKind::NativeHandler => ImplementationDisposition::ExplicitUnsupported,
        ResolutionKind::ArchitectureProgram | ResolutionKind::EntryProgram => {
            unreachable!("program-backed resolution has no resolved program")
        }
    })
}

fn coverage(
    architecture: &'static str,
    table: &'static [SemEntry],
    architecture_program: fn(&str) -> Option<&'static SemProgram>,
    fidelity_audit: FidelityAudit,
    modeled_opaque_boundary: ModeledOpaqueBoundary,
) -> Result<CoverageReport, CoverageError> {
    let mut seen = BTreeSet::new();
    for entry in table {
        if !seen.insert(entry.mnemonic) {
            return Err(CoverageError::DuplicateMnemonic(entry.mnemonic));
        }
    }
    let mut counts = CoverageCounts {
        rows: table.len(),
        ..CoverageCounts::default()
    };
    let mut entries = Vec::with_capacity(table.len());

    for entry in table {
        let (resolution, program) = if let Some(program) = architecture_program(entry.mnemonic) {
            counts.architecture_programs += 1;
            (ResolutionKind::ArchitectureProgram, Some(program))
        } else if let Some(program) = entry.program {
            counts.entry_programs += 1;
            (ResolutionKind::EntryProgram, Some(program))
        } else if matches!(entry.pattern, Pattern::Opaque) {
            counts.structured_opaque += 1;
            (ResolutionKind::StructuredOpaque, None)
        } else {
            // Core runs no pattern: a row without a program is refused.
            counts.native_handlers += 1;
            (ResolutionKind::NativeHandler, None)
        };

        if let Some(program) = program {
            program
                .verify()
                .map_err(|source| CoverageError::InvalidProgram {
                    mnemonic: entry.mnemonic,
                    source,
                })?;
            counts.verified_program_rows += 1;
        }

        let opaque_contract = matches!(resolution, ResolutionKind::StructuredOpaque)
            .then(|| OpaqueIntrinsic::pattern_opaque(entry.mnemonic, 0, entry.clobbers));
        if let Some(descriptor) = &opaque_contract {
            descriptor
                .validate(0)
                .map_err(|source| CoverageError::InvalidOpaque {
                    mnemonic: entry.mnemonic,
                    source,
                })?;
        }
        let disposition = implementation_disposition(
            entry.mnemonic,
            resolution,
            program,
            modeled_opaque_boundary,
        )?;
        let fidelity = fidelity_audit(entry);
        fidelity
            .validate()
            .map_err(|source| CoverageError::InvalidFidelity {
                mnemonic: entry.mnemonic,
                source,
            })?;
        let label = fidelity
            .coverage_label(disposition.semantic())
            .map_err(|source| CoverageError::InvalidCoverageLabel {
                mnemonic: entry.mnemonic,
                source,
            })?;

        match fidelity.coverage {
            architectura_core::SemanticCoverage::Exact => counts.exact += 1,
            architectura_core::SemanticCoverage::ConservativeOverapproximation => {
                counts.conservative_overapproximation += 1;
            }
            architectura_core::SemanticCoverage::Underapproximation => {
                counts.underapproximation += 1;
            }
            architectura_core::SemanticCoverage::MixedPartial => counts.mixed_partial += 1,
            architectura_core::SemanticCoverage::OpaqueDataflow => counts.opaque_dataflow += 1,
            architectura_core::SemanticCoverage::Unsupported => counts.unsupported += 1,
            architectura_core::SemanticCoverage::Unknown => counts.unknown_fidelity += 1,
            _ => counts.unknown_fidelity += 1,
        }
        match disposition {
            ImplementationDisposition::Implemented => counts.implemented_dispositions += 1,
            ImplementationDisposition::ImplementedWithOpaqueBoundary => {
                counts.implemented_with_opaque_boundary_dispositions += 1;
            }
            ImplementationDisposition::ExplicitOpaque => {
                counts.explicit_opaque_dispositions += 1;
            }
            ImplementationDisposition::ExplicitUnsupported => {
                counts.explicit_unsupported_dispositions += 1;
            }
        }
        match label {
            CoverageLabel::Faithful => counts.faithful_labels += 1,
            CoverageLabel::Partial => counts.partial_labels += 1,
            CoverageLabel::Opaque => counts.opaque_labels += 1,
            CoverageLabel::Absent => counts.absent_labels += 1,
            _ => unreachable!("coverage label variants are release-schema exhaustive"),
        }
        entries.push(CoverageEntry {
            mnemonic: entry.mnemonic,
            declared_pattern: entry.pattern,
            resolution,
            program_slots: program.map(|program| program.n_slots),
            program_ops: program.map(|program| program.ops.len()),
            resolved_program: program,
            opaque_contract,
            disposition,
            label,
            fidelity,
        });
    }

    let label_fingerprint = coverage_label_fingerprint(&entries);
    Ok(CoverageReport {
        schema: "archsem-implementation-coverage",
        schema_major: COVERAGE_SCHEMA_MAJOR,
        architecture,
        label_fingerprint,
        counts,
        decoder: None,
        profiles: Vec::new(),
        semantic_record_fingerprint: String::new(),
        semantic_records: Vec::new(),
        profile_milestones: Vec::new(),
        entries,
    })
}

fn coverage_label_fingerprint(entries: &[CoverageEntry]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |text: &str| {
        for byte in text.bytes().chain(core::iter::once(0xff)) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for entry in entries {
        feed(entry.mnemonic);
        feed(&format!("{:?}", entry.label));
        feed(&format!("{:?}", entry.disposition));
        feed(&format!("{:?}", entry.fidelity.coverage));
        feed(&format!("{:?}", entry.fidelity.approximation));
        feed(&format!("{:?}", entry.fidelity.determinism));
        feed(&format!("{:04x}", entry.fidelity.choice_kinds.bits()));
        feed(&format!("{:08x}", entry.fidelity.facets.bits()));
        feed(&format!("{:08x}", entry.fidelity.evidence.bits()));
        feed(&format!("{:016x}", entry.fidelity.reasons.bits()));
    }
    format!("{hash:016x}")
}

fn decoder_mapping_fingerprint(
    entries: &[DecoderCoverageEntry],
    encoding_inventory: &[DecoderEncodingInventoryEntry],
) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |text: &str| {
        for byte in text.bytes().chain(core::iter::once(0xff)) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for entry in entries {
        feed(entry.encoding.as_deref().unwrap_or(""));
        feed(&entry.decoder_mnemonic);
        for profile in &entry.profiles {
            feed(&format!("profile:{}", profile.get()));
        }
        feed(&format!("{:?}", entry.route));
        feed(&format!("{:?}", entry.disposition));
        feed(&format!("{:?}", entry.label));
        feed(entry.semantic_mnemonic.unwrap_or(""));
        feed(entry.reason.unwrap_or(""));
        if let Some(modes) = entry.modes {
            feed(if modes.mode16 { "16" } else { "" });
            feed(if modes.mode32 { "32" } else { "" });
            feed(if modes.mode64 { "64" } else { "" });
        }
        for contract in &entry.operand_contracts {
            feed(contract.encoding.as_deref().unwrap_or(""));
            feed(contract.representative.as_deref().unwrap_or(""));
            for profile in &contract.profiles {
                feed(&format!("form-profile:{}", profile.get()));
            }
            feed(&format!("{:?}", contract.evidence));
            feed(contract.reason.unwrap_or(""));
            feed(&format!("{}", contract.dominant_width));
            feed(&format!("{:?}", contract.vector_shape));
            feed(if contract.has_write_mask { "mask" } else { "" });
            for operand in &contract.operands {
                feed(&format!("{:?}", operand.kind));
                feed(&format!("{}", operand.bits));
                feed(&format!("{:?}", operand.access));
                feed(&format!("{:?}", operand.memory_index_width));
                feed(&format!("{:?}", operand.register_list_len));
            }
        }
    }
    for identity in encoding_inventory {
        feed("encoding_inventory");
        feed(&identity.encoding);
        feed(&identity.canonical_mnemonic);
        for profile in &identity.profiles {
            feed(&format!("inventory-profile:{}", profile.get()));
        }
    }
    format!("{hash:016x}")
}

fn finish_decoder_coverage(
    catalog: &'static str,
    report: &CoverageReport,
    reachable: Vec<bool>,
    entries: Vec<DecoderCoverageEntry>,
    encoding_inventory: Vec<DecoderEncodingInventoryEntry>,
) -> DecoderCoverageReport {
    let unreachable_table_rows: Vec<_> = report
        .entries
        .iter()
        .zip(reachable)
        .filter_map(|(entry, reachable)| (!reachable).then_some(entry.mnemonic))
        .collect();
    let mut counts = DecoderCoverageCounts {
        catalog_entries: entries.len(),
        encoding_inventory_entries: encoding_inventory.len(),
        unreachable_table_rows: unreachable_table_rows.len(),
        ..DecoderCoverageCounts::default()
    };
    for entry in &entries {
        match entry.route {
            DecoderRoute::SemanticTable => counts.semantic_table += 1,
            DecoderRoute::ControlFlowMetadata => counts.control_flow_metadata += 1,
            DecoderRoute::Unsupported => {}
            DecoderRoute::NotAnInstruction => counts.not_an_instruction += 1,
            DecoderRoute::UndocumentedReservedEncoding => {
                counts.undocumented_reserved_encoding += 1;
            }
        }
        match entry.disposition {
            ImplementationDisposition::Implemented => counts.implemented += 1,
            ImplementationDisposition::ImplementedWithOpaqueBoundary => {
                counts.implemented_with_opaque_boundary += 1;
            }
            ImplementationDisposition::ExplicitOpaque => counts.explicit_opaque += 1,
            ImplementationDisposition::ExplicitUnsupported => counts.explicit_unsupported += 1,
        }
        // The non-instruction labels are counted by their routes above and
        // are deliberately not `absent`: they are not gaps.
        match entry.label {
            DecoderLabel::Faithful => counts.faithful += 1,
            DecoderLabel::Partial => counts.partial += 1,
            DecoderLabel::Opaque => counts.opaque += 1,
            DecoderLabel::Absent => counts.absent += 1,
            DecoderLabel::NotAnInstruction | DecoderLabel::UndocumentedReservedEncoding => {}
        }
    }
    DecoderCoverageReport {
        catalog,
        mapping_fingerprint: decoder_mapping_fingerprint(&entries, &encoding_inventory),
        counts,
        unreachable_table_rows,
        encoding_inventory,
        entries,
    }
}

fn semantic_target<'report>(
    report: &'report CoverageReport,
    entry: &DecoderCoverageEntry,
) -> Option<&'report CoverageEntry> {
    entry
        .semantic_index
        .and_then(|index| report.entries.get(usize::from(index)))
}

fn record_fidelity(report: &CoverageReport, entry: &DecoderCoverageEntry) -> SemanticFidelity {
    if entry.disposition == ImplementationDisposition::ExplicitUnsupported {
        return SemanticFidelity::unsupported(
            architectura_core::ObservableFacets::NONE,
            architectura_core::FidelityReasons::UNSUPPORTED_FORM,
        );
    }
    if let Some(target) = semantic_target(report, entry) {
        return target.fidelity;
    }
    match entry.route {
        DecoderRoute::ControlFlowMetadata => SemanticFidelity::exact(
            architectura_core::ObservableFacets::CONTROL,
            architectura_core::DeterminismClass::Deterministic,
        )
        .with_evidence(ValidationEvidence::SPECIFICATION_REVIEW),
        DecoderRoute::Unsupported
        | DecoderRoute::NotAnInstruction
        | DecoderRoute::UndocumentedReservedEncoding
        | DecoderRoute::SemanticTable => SemanticFidelity::unsupported(
            architectura_core::ObservableFacets::NONE,
            architectura_core::FidelityReasons::UNSUPPORTED_FORM,
        ),
    }
}

fn record_required_evidence(
    report: &CoverageReport,
    entry: &DecoderCoverageEntry,
) -> ValidationEvidence {
    if entry.disposition == ImplementationDisposition::ExplicitUnsupported {
        return ValidationEvidence::NONE;
    }
    if entry.route == DecoderRoute::ControlFlowMetadata {
        return ValidationEvidence::SPECIFICATION_REVIEW;
    }
    let Some(target) = semantic_target(report, entry) else {
        return ValidationEvidence::NONE;
    };
    if target.resolved_program.is_some() {
        ValidationEvidence::STATIC_VERIFICATION
    } else if target.disposition == ImplementationDisposition::ExplicitOpaque {
        ValidationEvidence::SPECIFICATION_REVIEW
    } else {
        ValidationEvidence::BACKEND_CONFORMANCE
    }
}

fn record_definition(
    report: &CoverageReport,
    entry: &DecoderCoverageEntry,
    forms: &[DecoderFormContract],
) -> Option<SemanticDefinitionRecord> {
    if entry.disposition == ImplementationDisposition::ExplicitUnsupported {
        return None;
    }
    if report.architecture == "aarch64"
        && let Some(program) = arm64_scalable_form_program(forms)
    {
        return Some(SemanticDefinitionRecord {
            identity: program
                .explicit_identity()
                .unwrap_or(&entry.decoder_mnemonic)
                .to_string(),
            revision: program.revision().get(),
            body_fingerprint: Some(program_body_fingerprint(program)),
        });
    }
    if let Some(target) = semantic_target(report, entry) {
        if let Some(program) = target.resolved_program {
            return Some(SemanticDefinitionRecord {
                identity: program
                    .explicit_identity()
                    .unwrap_or(target.mnemonic)
                    .to_string(),
                revision: program.revision().get(),
                body_fingerprint: Some(program_body_fingerprint(program)),
            });
        }
        if let Some(descriptor) = &target.opaque_contract {
            return Some(SemanticDefinitionRecord {
                identity: descriptor.identity.name.clone(),
                revision: descriptor.identity.revision,
                body_fingerprint: None,
            });
        }
        return Some(SemanticDefinitionRecord {
            identity: target.mnemonic.to_string(),
            revision: 0,
            body_fingerprint: None,
        });
    }
    (entry.route == DecoderRoute::ControlFlowMetadata).then(|| SemanticDefinitionRecord {
        identity: format!(
            "decoder.flow.{}",
            entry.decoder_mnemonic.to_ascii_lowercase()
        ),
        revision: 0,
        body_fingerprint: None,
    })
}

fn arm64_scalable_form_program(
    forms: &[DecoderFormContract],
) -> Option<&'static architectura_core::SemProgram> {
    let representative = forms.first()?.representative.as_deref()?;
    let word = u32::from_str_radix(representative.strip_prefix("0x")?, 16).ok()?;
    let bytes = word.to_le_bytes();
    let mut decoder = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE);
    let decoded = decoder.decode();
    architectura::arm64::scalable::program_for(&decoded)
}

fn program_body_fingerprint(program: &architectura_core::SemProgram) -> String {
    const MAX_STATIC_PROGRAM_ENCODING: usize = 64 * 1024 * 1024;
    let mut encoder = CanonicalEncoder::new(MAX_STATIC_PROGRAM_ENCODING)
        .expect("static program encoding limit is nonzero");
    program
        .encode_canonical(&mut encoder)
        .expect("verified static semantic program has a canonical encoding");
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in encoder.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn semantic_records_fingerprint<'record>(
    records: impl IntoIterator<Item = &'record SemanticCoverageRecord>,
) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for record in records {
        let encoded = serde_json::to_string(record).expect("coverage record is serializable");
        for byte in encoded.bytes().chain(core::iter::once(0xff)) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

fn build_semantic_records(
    report: &CoverageReport,
    manifest: &'static ArchManifest,
) -> Result<Vec<SemanticCoverageRecord>, CoverageError> {
    let decoder = report
        .decoder
        .as_ref()
        .expect("decoder coverage is attached before profile records");
    let mut records = Vec::new();
    for entry in &decoder.entries {
        let form_specific = entry
            .operand_contracts
            .iter()
            .any(|contract| contract.encoding.is_some());
        let groups: Vec<_> = if form_specific {
            entry
                .operand_contracts
                .iter()
                .enumerate()
                .map(|(ordinal, contract)| {
                    (
                        SemanticRecordGrain::RepresentativeForm,
                        contract.encoding.clone(),
                        Some(ordinal),
                        vec![contract.clone()],
                        contract.profiles.clone(),
                    )
                })
                .collect()
        } else {
            vec![(
                if entry.encoding.is_some() {
                    SemanticRecordGrain::ExactEncoding
                } else {
                    SemanticRecordGrain::MnemonicRoute
                },
                entry.encoding.clone(),
                None,
                entry.operand_contracts.clone(),
                entry.profiles.clone(),
            )]
        };

        for (grain, encoding, form_ordinal, forms, profiles) in groups {
            if profiles.is_empty() {
                return Err(CoverageError::DecoderContract {
                    identity: encoding
                        .clone()
                        .unwrap_or_else(|| entry.decoder_mnemonic.clone()),
                    reason: "coverage record has no architecture profile".to_string(),
                });
            }
            for profile_id in profiles {
                let profile = manifest.architecture_profile(profile_id).ok_or_else(|| {
                    CoverageError::DecoderContract {
                        identity: encoding
                            .clone()
                            .unwrap_or_else(|| entry.decoder_mnemonic.clone()),
                        reason: format!(
                            "coverage record references unknown architecture profile {}",
                            profile_id.get()
                        ),
                    }
                })?;
                let form_rejected = entry.route == DecoderRoute::SemanticTable
                    && forms.iter().any(|contract| {
                        contract.evidence == DecoderContractEvidence::ExplicitUnsupported
                    });
                let representative = forms
                    .first()
                    .and_then(|contract| contract.representative.clone());
                let form_identity = representative.as_ref().map(|representative| {
                    format!(
                        "{}:{}:{}",
                        entry.decoder_mnemonic,
                        encoding.as_deref().unwrap_or(""),
                        representative
                    )
                });
                let scalable_form = report.architecture == "aarch64"
                    && arm64_scalable_form_program(&forms).is_some();
                records.push(SemanticCoverageRecord {
                    grain,
                    decoder_mnemonic: entry.decoder_mnemonic.clone(),
                    encoding: encoding.clone(),
                    form_identity,
                    representative,
                    form_ordinal,
                    profile_id: profile.id.get(),
                    profile: profile.name,
                    modes: entry.modes,
                    route: if form_rejected {
                        DecoderRoute::Unsupported
                    } else {
                        entry.route
                    },
                    disposition: if form_rejected {
                        ImplementationDisposition::ExplicitUnsupported
                    } else if scalable_form {
                        ImplementationDisposition::ImplementedWithOpaqueBoundary
                    } else {
                        entry.disposition
                    },
                    label: if form_rejected {
                        DecoderLabel::Absent
                    } else if scalable_form {
                        DecoderLabel::Partial
                    } else {
                        entry.label
                    },
                    candidate_semantic_index: entry.semantic_index,
                    candidate_semantic_mnemonic: entry.semantic_mnemonic,
                    semantic_definition: (!form_rejected)
                        .then(|| record_definition(report, entry, &forms))
                        .flatten(),
                    fidelity: if form_rejected {
                        SemanticFidelity::unsupported(
                            architectura_core::ObservableFacets::NONE,
                            architectura_core::FidelityReasons::UNSUPPORTED_FORM,
                        )
                    } else if scalable_form {
                        architectura::arm64::sve_integer::program_fidelity(
                            arm64_scalable_form_program(&forms).unwrap(),
                        )
                    } else {
                        record_fidelity(report, entry)
                    },
                    required_evidence: if form_rejected {
                        ValidationEvidence::NONE
                    } else {
                        record_required_evidence(report, entry)
                    },
                    reason: forms
                        .iter()
                        .find_map(|contract| contract.reason)
                        .or(entry.reason),
                    form_contracts: forms.clone(),
                });
            }
        }
    }
    for identity in &decoder.encoding_inventory {
        for profile_id in &identity.profiles {
            let profile = manifest.architecture_profile(*profile_id).ok_or_else(|| {
                CoverageError::DecoderContract {
                    identity: identity.encoding.clone(),
                    reason: format!(
                        "encoding inventory references unknown architecture profile {}",
                        profile_id.get()
                    ),
                }
            })?;
            records.push(SemanticCoverageRecord {
                grain: SemanticRecordGrain::EncodingInventory,
                decoder_mnemonic: identity.canonical_mnemonic.clone(),
                encoding: Some(identity.encoding.clone()),
                form_identity: None,
                representative: None,
                form_ordinal: None,
                profile_id: profile.id.get(),
                profile: profile.name,
                modes: None,
                route: DecoderRoute::Unsupported,
                disposition: ImplementationDisposition::ExplicitUnsupported,
                label: DecoderLabel::Absent,
                candidate_semantic_index: None,
                candidate_semantic_mnemonic: None,
                semantic_definition: None,
                fidelity: SemanticFidelity::unsupported(
                    architectura_core::ObservableFacets::NONE,
                    architectura_core::FidelityReasons::UNSUPPORTED_FORM,
                ),
                required_evidence: ValidationEvidence::NONE,
                reason: Some("encoding_inventory_requires_concrete_form"),
                form_contracts: Vec::new(),
            });
        }
    }
    Ok(records)
}

fn build_profile_milestones(
    manifest: &'static ArchManifest,
    records: &[SemanticCoverageRecord],
) -> Vec<ProfileMilestone> {
    manifest
        .profiles
        .iter()
        .map(|profile| {
            let members: Vec<_> = records
                .iter()
                .filter(|record| record.profile_id == profile.id.get())
                .collect();
            let faithful_records = members
                .iter()
                .filter(|record| record.label == CoverageLabel::Faithful)
                .count();
            let partial_records = members
                .iter()
                .filter(|record| record.label == CoverageLabel::Partial)
                .count();
            let opaque_records = members
                .iter()
                .filter(|record| record.label == CoverageLabel::Opaque)
                .count();
            let absent_records = members
                .iter()
                .filter(|record| record.label == CoverageLabel::Absent)
                .count();
            let non_instruction_records = members
                .iter()
                .filter(|record| record.route.is_non_instruction())
                .count();
            let evidence_satisfied_records = members
                .iter()
                .filter(|record| {
                    record.required_evidence.bits() != 0
                        && record.fidelity.evidence.contains(record.required_evidence)
                })
                .count();
            // Completion is judged over the specified instructions only: a
            // pseudo-code or an undocumented reserved encoding has nothing to
            // model, so it neither blocks `complete` nor counts as coverage.
            let instruction_records = members.len() - non_instruction_records;
            let status = if instruction_records == 0 || absent_records == instruction_records {
                ProfileMilestoneStatus::Absent
            } else if faithful_records == instruction_records {
                ProfileMilestoneStatus::Complete
            } else {
                ProfileMilestoneStatus::Partial
            };
            ProfileMilestone {
                profile_id: profile.id.get(),
                profile: profile.name,
                status,
                catalog_records: members.len(),
                faithful_records,
                partial_records,
                opaque_records,
                absent_records,
                non_instruction_records,
                evidence_satisfied_records,
                record_fingerprint: semantic_records_fingerprint(members),
            }
        })
        .collect()
}

fn attach_profile_coverage(
    report: &mut CoverageReport,
    manifest: &'static ArchManifest,
) -> Result<(), CoverageError> {
    manifest
        .validate_architecture_profiles(&architectura_core::ResourceLimits::STANDARD)
        .map_err(|source| CoverageError::DecoderContract {
            identity: format!("{} architecture profiles", manifest.name),
            reason: source.to_string(),
        })?;
    let records = build_semantic_records(report, manifest)?;
    report.profiles = manifest
        .profiles
        .iter()
        .map(|profile| ArchitectureProfileRecord {
            id: profile.id.get(),
            name: profile.name,
            description: profile.description,
        })
        .collect();
    report.semantic_record_fingerprint = semantic_records_fingerprint(&records);
    report.profile_milestones = build_profile_milestones(manifest, &records);
    report.semantic_records = records;
    Ok(())
}

fn decoder_target<'a>(
    report: &'a CoverageReport,
    identity: &str,
    index: u16,
) -> Result<&'a CoverageEntry, CoverageError> {
    report
        .entries
        .get(usize::from(index))
        .ok_or_else(|| CoverageError::DecoderIndexOutOfRange {
            identity: identity.to_string(),
            index,
            rows: report.entries.len(),
        })
}

const CONTRACT_ARCH: u8 = 0xfe;
const CONTRACT_REGISTER_BASE: u32 = 0x1000;
const CONTRACT_ADDRESS_BASE: u32 = 0x2000;
const CONTRACT_OPERAND_STRIDE: u32 = 0x100;

#[derive(Clone)]
struct ContractInsn {
    operands: Vec<OperandView>,
    dominant_width: u16,
    vector_shape: Option<(u16, u16)>,
    write_mask: Option<WriteMask>,
    predicate: Option<Cond>,
    flow: FlowClass,
    operand_lanes: Vec<Option<(u16, u32)>>,
    operand_shifts: Vec<Option<u32>>,
    byte_len: usize,
    address: u64,
    atomic_ordering: architectura_core::MemoryOrdering,
    compare_exchange_failure_ordering: architectura_core::CompareExchangeFailureOrdering,
    aarch64_load_barrier_read_excluded: bool,
    aarch64_non_temporal_pair_read: bool,
    fence_request: Option<architectura_core::FenceRequest>,
}

impl InsnView for ContractInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        self.dominant_width
    }

    fn flow_control(&self) -> FlowClass {
        self.flow
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn next_address(&self) -> u64 {
        self.address + u64::try_from(self.byte_len).expect("instruction length fits u64")
    }

    fn predicate(&self) -> Option<Cond> {
        self.predicate
    }

    fn vector_shape(&self) -> Option<(u16, u16)> {
        self.vector_shape
    }

    fn write_mask(&self) -> Option<WriteMask> {
        self.write_mask
    }

    fn operand_lane(&self, index: usize) -> Option<(u16, u32)> {
        self.operand_lanes.get(index).copied().flatten()
    }

    fn operand_shift(&self, index: usize) -> Option<u32> {
        self.operand_shifts.get(index).copied().flatten()
    }

    fn atomic_ordering(&self) -> architectura_core::MemoryOrdering {
        self.atomic_ordering
    }

    fn compare_exchange_failure_ordering(
        &self,
    ) -> architectura_core::CompareExchangeFailureOrdering {
        self.compare_exchange_failure_ordering
    }

    fn aarch64_load_barrier_read_excluded(&self) -> bool {
        self.aarch64_load_barrier_read_excluded
    }

    fn aarch64_non_temporal_pair_read(&self) -> bool {
        self.aarch64_non_temporal_pair_read
    }

    fn fence_request(&self) -> Option<architectura_core::FenceRequest> {
        self.fence_request
    }
}

fn contract_register(index: usize, bits: u16) -> RegisterDesc {
    contract_register_member(index, 0, bits)
}

fn contract_register_member(index: usize, member: usize, bits: u16) -> RegisterDesc {
    RegisterDesc::new(
        RegisterId::physical(
            CONTRACT_REGISTER_BASE
                + u32::try_from(index).unwrap_or(u32::MAX) * CONTRACT_OPERAND_STRIDE
                + u32::try_from(member).unwrap_or(u32::MAX),
            CONTRACT_ARCH,
        ),
        bits,
    )
}

fn contract_address_register(index: usize) -> RegisterDesc {
    contract_address_register_member(index, 0, 64)
}

fn contract_address_register_member(index: usize, member: usize, bits: u16) -> RegisterDesc {
    RegisterDesc::new(
        RegisterId::physical(
            CONTRACT_ADDRESS_BASE
                + u32::try_from(index).unwrap_or(u32::MAX) * CONTRACT_OPERAND_STRIDE
                + u32::try_from(member).unwrap_or(u32::MAX),
            CONTRACT_ARCH,
        ),
        bits,
    )
}

fn contract_operand_view(index: usize, operand: &ContractOperand) -> OperandView {
    match operand.kind {
        ContractOperandKind::Register => {
            OperandView::Register(contract_register(index, operand.bits))
        }
        ContractOperandKind::Immediate => OperandView::Immediate(
            architectura_core::DecodedImmediate::try_from_u64(0, operand.bits)
                .expect("decoder contract immediate width is valid"),
        ),
        ContractOperandKind::Memory => OperandView::Memory(MemoryView {
            base: Some(contract_address_register(index)),
            index: operand
                .memory_index_width
                .map(|bits| (contract_address_register(index).resize(bits), 1)),
            index_signed: false,
            displacement: 0,
            size_bits: operand.bits,
            segment: None,
            writeback: Writeback::None,
            space: AddrSpace::Data,
        }),
        ContractOperandKind::Condition => OperandView::Condition(Cond::Eq),
        ContractOperandKind::RegisterList => OperandView::MultiReg(
            (0..usize::from(operand.register_list_len.unwrap_or(1)))
                .map(|member| contract_register_member(index, member, operand.bits))
                .collect(),
        ),
        ContractOperandKind::SystemRegister => OperandView::SystemRegister(
            architectura_core::SystemRegisterSelector::try_new(
                Architecture(u16::from(CONTRACT_ARCH)),
                0,
                operand.bits,
            )
            .expect("decoder contract system-selector width is valid"),
        ),
    }
}

fn access_allows_read(access: ContractOperandAccess) -> bool {
    matches!(
        access,
        ContractOperandAccess::Read
            | ContractOperandAccess::ConditionalRead
            | ContractOperandAccess::ReadWrite
            | ContractOperandAccess::ReadConditionalWrite
    )
}

fn access_allows_write(access: ContractOperandAccess) -> bool {
    matches!(
        access,
        ContractOperandAccess::Write
            | ContractOperandAccess::ConditionalWrite
            | ContractOperandAccess::ReadWrite
            | ContractOperandAccess::ReadConditionalWrite
    )
}

fn synthetic_contract_insn(
    form: &DecoderFormContract,
    flow: FlowClass,
    has_predicate: bool,
) -> ContractInsn {
    ContractInsn {
        operands: form
            .operands
            .iter()
            .enumerate()
            .map(|(index, operand)| contract_operand_view(index, operand))
            .collect(),
        dominant_width: form.dominant_width,
        vector_shape: form.vector_shape,
        write_mask: form.has_write_mask.then_some(WriteMask {
            reg: RegisterId::physical(0x3000, CONTRACT_ARCH),
            zeroing: false,
        }),
        predicate: has_predicate.then_some(Cond::Eq),
        flow,
        operand_lanes: vec![None; form.operands.len()],
        operand_shifts: vec![None; form.operands.len()],
        byte_len: 1,
        address: 0x1000,
        atomic_ordering: architectura_core::MemoryOrdering::SequentiallyConsistent,
        compare_exchange_failure_ordering:
            architectura_core::CompareExchangeFailureOrdering::SameAsEvent,
        aarch64_load_barrier_read_excluded: false,
        aarch64_non_temporal_pair_read: false,
        fence_request: None,
    }
}

fn validate_decoder_form(
    identity: &str,
    table_entry: &SemEntry,
    target: &CoverageEntry,
    form: DecoderFormContract,
    flow: FlowClass,
    has_predicate: bool,
) -> Result<DecoderFormContract, CoverageError> {
    let mut insn = synthetic_contract_insn(&form, flow, has_predicate);
    // An MMX register operand is decoded in the MMX bank, which the program's
    // x87-aliased (rebased) register access requires of it.
    if identity.contains("mm") {
        for (operand, register) in architectura::x86::decode::mmx_operand_registers(identity)
            .into_iter()
            .enumerate()
        {
            if let (Some(register), Some(OperandView::Register(_))) =
                (register, insn.operands.get(operand))
            {
                insn.operands[operand] = OperandView::Register(register);
            }
        }
    }
    validate_decoder_form_with_insn(identity, table_entry, target, form, &insn)
}

#[derive(Clone, Copy, Debug, Default)]
struct ContractOperandRoles {
    read: bool,
    read_always: bool,
    write: bool,
    write_always: bool,
    address: bool,
}

fn contract_operand_index(cid: u32, base: u32, operand_count: usize) -> Option<usize> {
    let delta = cid.checked_sub(base)?;
    let index = usize::try_from(delta / CONTRACT_OPERAND_STRIDE).ok()?;
    (index < operand_count).then_some(index)
}

fn infer_contract_operand_roles(
    identity: &str,
    program: &SemProgram,
    insn: &dyn InsnView,
    table_entry: &SemEntry,
    operand_count: usize,
) -> Result<Vec<ContractOperandRoles>, CoverageError> {
    let effects = infer_program_effects_for_insn(program, insn, table_entry).map_err(|source| {
        CoverageError::DecoderContract {
            identity: identity.to_string(),
            reason: source.to_string(),
        }
    })?;
    let mut roles = vec![ContractOperandRoles::default(); operand_count];
    for effect in effects.register_effects {
        let index = match effect.target {
            ProgramRegisterTarget::DecodedOperand { operand, .. } => {
                let index = usize::from(operand);
                if index >= operand_count {
                    continue;
                }
                index
            }
            ProgramRegisterTarget::Slice(register) => {
                if register.id.arch != CONTRACT_ARCH {
                    continue;
                }
                if let Some(index) =
                    contract_operand_index(register.id.cid, CONTRACT_ADDRESS_BASE, operand_count)
                {
                    roles[index].address = true;
                    continue;
                }
                let Some(index) =
                    contract_operand_index(register.id.cid, CONTRACT_REGISTER_BASE, operand_count)
                else {
                    continue;
                };
                index
            }
            _ => continue,
        };
        let always = effect.certainty == architectura_core::EffectCertainty::Always;
        match effect.kind {
            ProgramRegisterEffectKind::Read | ProgramRegisterEffectKind::Preserved => {
                roles[index].read = true;
                roles[index].read_always |= always;
            }
            ProgramRegisterEffectKind::Write
            | ProgramRegisterEffectKind::Undefined
            | ProgramRegisterEffectKind::ConservativeClobber => {
                roles[index].write = true;
                roles[index].write_always |= always;
            }
        }
    }
    for effect in effects.memory_effects {
        let operand = match effect.source {
            ProgramMemorySource::DecodedOperand(operand)
            | ProgramMemorySource::StructuredOperand(operand) => operand,
            ProgramMemorySource::ExplicitAddress | ProgramMemorySource::Opaque => continue,
        };
        let index = usize::from(operand);
        let Some(role) = roles.get_mut(index) else {
            continue;
        };
        role.address = true;
        let always = effect.certainty == architectura_core::EffectCertainty::Always;
        match effect.kind {
            MemoryEventKind::Read | MemoryEventKind::LoadExclusive => {
                role.read = true;
                role.read_always |= always;
            }
            MemoryEventKind::Write | MemoryEventKind::StoreExclusive => {
                role.write = true;
                role.write_always |= always;
            }
            MemoryEventKind::ReadModifyWrite | MemoryEventKind::CompareExchange => {
                role.read = true;
                role.read_always |= always;
                role.write = true;
                role.write_always |= always;
            }
            MemoryEventKind::CacheOrPrefetchVisible => {}
            MemoryEventKind::Opaque => continue,
            _ => continue,
        }
    }
    Ok(roles)
}

fn access_from_roles(role: ContractOperandRoles) -> ContractOperandAccess {
    match (role.read, role.write) {
        (true, true) if role.read_always && !role.write_always => {
            ContractOperandAccess::ReadConditionalWrite
        }
        (true, true) => ContractOperandAccess::ReadWrite,
        (true, false) if role.read_always => ContractOperandAccess::Read,
        (true, false) => ContractOperandAccess::ConditionalRead,
        (false, true) if role.write_always => ContractOperandAccess::Write,
        (false, true) => ContractOperandAccess::ConditionalWrite,
        (false, false) if role.address => ContractOperandAccess::Address,
        (false, false) => ContractOperandAccess::None,
    }
}

fn contract_operand_shape(operand: &OperandView) -> ContractOperand {
    match operand {
        OperandView::Register(register) => ContractOperand {
            kind: ContractOperandKind::Register,
            bits: register.bits,
            access: ContractOperandAccess::None,
            memory_index_width: None,
            register_list_len: None,
        },
        OperandView::Immediate(immediate) => ContractOperand {
            kind: ContractOperandKind::Immediate,
            bits: immediate.bits(),
            access: ContractOperandAccess::None,
            memory_index_width: None,
            register_list_len: None,
        },
        OperandView::Memory(memory) => ContractOperand {
            kind: ContractOperandKind::Memory,
            bits: memory.size_bits,
            access: ContractOperandAccess::None,
            memory_index_width: memory.index.map(|(register, _)| register.bits),
            register_list_len: None,
        },
        OperandView::Condition(_) => ContractOperand {
            kind: ContractOperandKind::Condition,
            bits: 1,
            access: ContractOperandAccess::None,
            memory_index_width: None,
            register_list_len: None,
        },
        OperandView::MultiReg(registers) => ContractOperand {
            kind: ContractOperandKind::RegisterList,
            bits: registers.first().map_or(0, |register| register.bits),
            access: ContractOperandAccess::None,
            memory_index_width: None,
            register_list_len: u16::try_from(registers.len()).ok(),
        },
        OperandView::SystemRegister(selector) => ContractOperand {
            kind: ContractOperandKind::SystemRegister,
            bits: selector.encoding_bits(),
            access: ContractOperandAccess::None,
            memory_index_width: None,
            register_list_len: None,
        },
    }
}

fn validate_form_shape(
    identity: &str,
    form: &DecoderFormContract,
    insn: &dyn InsnView,
) -> Result<(), CoverageError> {
    if form.operands.len() != insn.operand_count() {
        return Err(CoverageError::DecoderContract {
            identity: identity.to_string(),
            reason: format!(
                "operand count mismatch: contract {}, decoded {}",
                form.operands.len(),
                insn.operand_count()
            ),
        });
    }
    if form.dominant_width != insn.operand_width() {
        return Err(CoverageError::DecoderContract {
            identity: identity.to_string(),
            reason: format!(
                "dominant width mismatch: contract {}, decoded {}",
                form.dominant_width,
                insn.operand_width()
            ),
        });
    }
    if form.vector_shape != insn.vector_shape() {
        return Err(CoverageError::DecoderContract {
            identity: identity.to_string(),
            reason: format!(
                "vector shape mismatch: contract {:?}, decoded {:?}",
                form.vector_shape,
                insn.vector_shape()
            ),
        });
    }
    if form.has_write_mask != insn.write_mask().is_some() {
        return Err(CoverageError::DecoderContract {
            identity: identity.to_string(),
            reason: format!(
                "write-mask mismatch: contract {}, decoded {}",
                form.has_write_mask,
                insn.write_mask().is_some()
            ),
        });
    }
    for (index, contract) in form.operands.iter().enumerate() {
        let decoded = contract_operand_shape(&insn.operand(index));
        if contract.kind != decoded.kind
            || contract.bits != decoded.bits
            || contract.memory_index_width != decoded.memory_index_width
            || contract.register_list_len != decoded.register_list_len
        {
            return Err(CoverageError::DecoderContract {
                identity: identity.to_string(),
                reason: format!(
                    "operand {index} shape mismatch: contract {:?}/{}/{:?}/{:?}, decoded {:?}/{}/{:?}/{:?}",
                    contract.kind,
                    contract.bits,
                    contract.memory_index_width,
                    contract.register_list_len,
                    decoded.kind,
                    decoded.bits,
                    decoded.memory_index_width,
                    decoded.register_list_len,
                ),
            });
        }
    }
    Ok(())
}

fn validate_decoder_form_with_insn(
    identity: &str,
    table_entry: &SemEntry,
    target: &CoverageEntry,
    form: DecoderFormContract,
    insn: &dyn InsnView,
) -> Result<DecoderFormContract, CoverageError> {
    if target.disposition == ImplementationDisposition::ExplicitOpaque {
        return Ok(DecoderFormContract {
            evidence: DecoderContractEvidence::WholeRowOpaque,
            ..form
        });
    }
    let Some(program) = target.resolved_program else {
        return Err(CoverageError::DecoderContract {
            identity: identity.to_string(),
            reason: "modeled decoder form has no resolved SemProgram".to_string(),
        });
    };
    validate_form_shape(identity, &form, insn)?;
    program
        .verify_for_insn(insn, table_entry)
        .map_err(|source| CoverageError::DecoderContract {
            identity: identity.to_string(),
            reason: source.to_string(),
        })?;
    let roles =
        infer_contract_operand_roles(identity, program, insn, table_entry, form.operands.len())?;
    for (index, operand) in form.operands.iter().enumerate() {
        // A write-only decoder destination may still be materialized by a
        // generic merge-capable program before a concrete no-mask path folds
        // the old value away (for example VEX VMOVSS sharing EVEX code). That
        // extra read is not an architectural side effect. It is admitted only
        // when the same form provably writes the operand; source-only role
        // mismatches remain fail-closed.
        let generic_old_destination_read =
            roles[index].read && roles[index].write && access_allows_write(operand.access);
        if roles[index].read && !access_allows_read(operand.access) && !generic_old_destination_read
        {
            return Err(CoverageError::DecoderContract {
                identity: identity.to_string(),
                reason: format!(
                    "semantic program reads operand {index}, decoder role is {:?}",
                    operand.access
                ),
            });
        }
        if roles[index].write && !access_allows_write(operand.access) {
            return Err(CoverageError::DecoderContract {
                identity: identity.to_string(),
                reason: format!(
                    "semantic program writes operand {index}, decoder role is {:?}",
                    operand.access
                ),
            });
        }
        if roles[index].address
            && !matches!(
                operand.access,
                ContractOperandAccess::Address
                    | ContractOperandAccess::Read
                    | ContractOperandAccess::ConditionalRead
                    | ContractOperandAccess::Write
                    | ContractOperandAccess::ConditionalWrite
                    | ContractOperandAccess::ReadWrite
                    | ContractOperandAccess::ReadConditionalWrite
            )
        {
            return Err(CoverageError::DecoderContract {
                identity: identity.to_string(),
                reason: format!(
                    "semantic program addresses through operand {index}, decoder role is {:?}",
                    operand.access
                ),
            });
        }
    }
    Ok(form)
}

fn x86_operand_kind(kind: architectura::x86::decode::DecoderOperandKind) -> ContractOperandKind {
    match kind {
        architectura::x86::decode::DecoderOperandKind::Register => ContractOperandKind::Register,
        architectura::x86::decode::DecoderOperandKind::Immediate => ContractOperandKind::Immediate,
        architectura::x86::decode::DecoderOperandKind::Memory => ContractOperandKind::Memory,
    }
}

fn x86_operand_access(
    access: architectura::x86::decode::DecoderOperandAccess,
) -> ContractOperandAccess {
    use architectura::x86::decode::DecoderOperandAccess as Access;
    match access {
        Access::None => ContractOperandAccess::None,
        Access::Read => ContractOperandAccess::Read,
        Access::ConditionalRead => ContractOperandAccess::ConditionalRead,
        Access::Write => ContractOperandAccess::Write,
        Access::ConditionalWrite => ContractOperandAccess::ConditionalWrite,
        Access::ReadWrite => ContractOperandAccess::ReadWrite,
        Access::ReadConditionalWrite => ContractOperandAccess::ReadConditionalWrite,
        Access::Address => ContractOperandAccess::Address,
    }
}

fn x86_form_contracts(
    decoded: &architectura::x86::decode::DecoderCatalogEntry,
    evidence: DecoderContractEvidence,
) -> Vec<DecoderFormContract> {
    decoded
        .operand_profiles
        .iter()
        .map(|profile| DecoderFormContract {
            encoding: None,
            representative: None,
            profiles: decoded.profiles.clone(),
            dominant_width: profile.dominant_width,
            vector_shape: profile.vector_shape,
            has_write_mask: profile.has_write_mask,
            operands: profile
                .operands
                .iter()
                .map(|operand| ContractOperand {
                    kind: x86_operand_kind(operand.kind),
                    bits: operand.bits,
                    access: x86_operand_access(operand.access),
                    memory_index_width: operand.memory_index_width,
                    register_list_len: None,
                })
                .collect(),
            evidence,
            reason: None,
        })
        .collect()
}

fn x86_decoder_coverage(report: &CoverageReport) -> Result<DecoderCoverageReport, CoverageError> {
    use architectura::x86::{decode::IcedX86Decoder, LONG64, X86_MANIFEST};
    use architectura_core::Decoder;

    let mut seen = BTreeSet::new();
    let mut reachable = vec![false; report.entries.len()];
    let mut entries = Vec::new();
    for decoded in architectura::x86::decode::decoder_catalog() {
        if !seen.insert(decoded.encoding.clone()) {
            return Err(CoverageError::DuplicateDecoderIdentity(decoded.encoding));
        }
        let modes = Some(DecoderModes {
            mode16: decoded.mode16,
            mode32: decoded.mode32,
            mode64: decoded.mode64,
        });
        // Refused before semantic emission, published with the reason the
        // refusal states. This is the same answer `sem_index` acts on, so the
        // catalog cannot claim an encoding lifts when it does not, or call one
        // `absent` when it does.
        let entry = if let Some(unmodelled) = decoded.unmodelled {
            let (semantic_index, semantic_mnemonic) = if let Some(index) = decoded.semantic_index {
                let target = decoder_target(report, &decoded.encoding, index.get())?;
                reachable[usize::from(index.get())] = true;
                (Some(index.get()), Some(target.mnemonic))
            } else {
                (None, None)
            };
            // Pseudo-codes and undocumented reserved encodings are refused
            // too, but they are not specified instructions: they get their
            // own route and label instead of `absent`.
            let (route, label) = match unmodelled {
                "not_an_instruction" => (
                    DecoderRoute::NotAnInstruction,
                    DecoderLabel::NotAnInstruction,
                ),
                "undocumented_reserved_encoding" => (
                    DecoderRoute::UndocumentedReservedEncoding,
                    DecoderLabel::UndocumentedReservedEncoding,
                ),
                _ => (DecoderRoute::Unsupported, DecoderLabel::Absent),
            };
            DecoderCoverageEntry {
                encoding: Some(decoded.encoding.clone()),
                decoder_mnemonic: decoded.mnemonic.clone(),
                profiles: decoded.profiles.clone(),
                modes,
                route,
                disposition: ImplementationDisposition::ExplicitUnsupported,
                label,
                semantic_index,
                semantic_mnemonic,
                reason: Some(unmodelled),
                operand_contracts: x86_form_contracts(
                    &decoded,
                    DecoderContractEvidence::ExplicitUnsupported,
                ),
            }
        } else if let Some(index) = decoded.semantic_index {
            let target = decoder_target(report, &decoded.encoding, index.get())?;
            reachable[usize::from(index.get())] = true;
            let table_entry = &architectura::x86::X86_SEMANTICS[usize::from(index.get())];
            let has_predicate = decoded
                .operand_profiles
                .first()
                .is_some_and(|profile| profile.has_predicate);
            let operand_contracts = match target.disposition {
                ImplementationDisposition::ExplicitUnsupported => {
                    x86_form_contracts(&decoded, DecoderContractEvidence::ExplicitUnsupported)
                }
                ImplementationDisposition::ExplicitOpaque => {
                    x86_form_contracts(&decoded, DecoderContractEvidence::WholeRowOpaque)
                        .into_iter()
                        .map(|form| {
                            validate_decoder_form(
                                &decoded.encoding,
                                table_entry,
                                target,
                                form,
                                decoded.flow,
                                has_predicate,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?
                }
                ImplementationDisposition::Implemented
                | ImplementationDisposition::ImplementedWithOpaqueBoundary
                    if target.resolved_program.is_some() =>
                {
                    x86_form_contracts(&decoded, DecoderContractEvidence::Validated)
                        .into_iter()
                        .map(|form| {
                            validate_decoder_form(
                                &decoded.encoding,
                                table_entry,
                                target,
                                form,
                                decoded.flow,
                                has_predicate,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?
                }
                ImplementationDisposition::Implemented
                | ImplementationDisposition::ImplementedWithOpaqueBoundary => {
                    return Err(CoverageError::DecoderContract {
                        identity: decoded.encoding.clone(),
                        reason: "modeled decoder form has no resolved SemProgram".to_string(),
                    });
                }
            };
            DecoderCoverageEntry {
                encoding: Some(decoded.encoding.clone()),
                decoder_mnemonic: decoded.mnemonic.clone(),
                profiles: decoded.profiles.clone(),
                modes,
                route: DecoderRoute::SemanticTable,
                disposition: target.disposition,
                label: target.label.into(),
                semantic_index: Some(index.get()),
                semantic_mnemonic: Some(target.mnemonic),
                reason: None,
                operand_contracts,
            }
        } else {
            DecoderCoverageEntry {
                encoding: Some(decoded.encoding.clone()),
                decoder_mnemonic: decoded.mnemonic.clone(),
                profiles: decoded.profiles.clone(),
                modes,
                route: DecoderRoute::Unsupported,
                disposition: ImplementationDisposition::ExplicitUnsupported,
                label: DecoderLabel::Absent,
                semantic_index: None,
                semantic_mnemonic: None,
                reason: Some("no_semantic_table_mapping"),
                operand_contracts: x86_form_contracts(
                    &decoded,
                    DecoderContractEvidence::ExplicitUnsupported,
                ),
            }
        };
        entries.push(entry);
    }

    // iced has one reserved-NOP identity for both the ordinary NOP route and
    // the adapter's MPX-state-dependent fault route. Decode a reserved BND
    // register encoding to account for the alternate row without duplicating
    // the encoding in the catalog.
    let mpx_invalid = "MPX_INVALID";
    let contract_error = |reason| CoverageError::DecoderContract {
        identity: mpx_invalid.to_owned(),
        reason,
    };
    let context = inspect::context(&X86_MANIFEST, LONG64).map_err(contract_error)?;
    let decoded = IcedX86Decoder
        .decode(&[0xf3, 0x0f, 0x1a, 0xe0], 0x1000, &context)
        .map_err(|error| contract_error(error.to_string()))?;
    if let Some(index) = decoded.instruction.semantic_index()
        && decoder_target(report, mpx_invalid, index.get())?.mnemonic == mpx_invalid
    {
        reachable[usize::from(index.get())] = true;
    }

    Ok(finish_decoder_coverage(
        "iced-x86::Code::values (all executable modes)",
        report,
        reachable,
        entries,
        Vec::new(),
    ))
}

fn contract_register_like(operand: usize, member: usize, original: RegisterDesc) -> RegisterDesc {
    let mut register = contract_register_member(operand, member, original.bits);
    register.id.role = original.id.role;
    register
}

fn normalized_arm64_contract_insn(insn: &dyn InsnView) -> ContractInsn {
    let direct_registers: Vec<_> = (0..insn.operand_count())
        .map(|index| match insn.operand(index) {
            OperandView::Register(original) => {
                Some((original, contract_register_like(index, 0, original)))
            }
            _ => None,
        })
        .collect();

    let operands = (0..insn.operand_count())
        .map(|index| match insn.operand(index) {
            OperandView::Register(original) => {
                OperandView::Register(contract_register_like(index, 0, original))
            }
            OperandView::Immediate(immediate) => OperandView::Immediate(immediate),
            OperandView::Condition(condition) => OperandView::Condition(condition),
            OperandView::SystemRegister(selector) => OperandView::SystemRegister(selector),
            OperandView::MultiReg(registers) => OperandView::MultiReg(
                registers
                    .into_iter()
                    .enumerate()
                    .map(|(member, original)| contract_register_like(index, member, original))
                    .collect(),
            ),
            OperandView::Memory(memory) => {
                let base = memory.base.map(|original| {
                    let mut register = contract_address_register_member(index, 0, original.bits);
                    register.id.role = original.id.role;
                    register
                });
                let address_index = memory.index.map(|(original, scale)| {
                    let mut register = contract_address_register_member(index, 1, original.bits);
                    register.id.role = original.id.role;
                    (register, scale)
                });
                let writeback = match memory.writeback {
                    Writeback::None => Writeback::None,
                    Writeback::Pre => Writeback::Pre,
                    Writeback::Post => Writeback::Post,
                    Writeback::PostRegister(original) => {
                        let register = direct_registers
                            .iter()
                            .flatten()
                            .find_map(|(decoded, normalized)| {
                                (decoded.id == original.id).then_some(*normalized)
                            })
                            .unwrap_or_else(|| {
                                let mut register =
                                    contract_address_register_member(index, 2, original.bits);
                                register.id.role = original.id.role;
                                register
                            });
                        Writeback::PostRegister(register)
                    }
                };
                OperandView::Memory(MemoryView {
                    base,
                    index: address_index,
                    index_signed: memory.index_signed,
                    displacement: memory.displacement,
                    size_bits: memory.size_bits,
                    segment: memory.segment,
                    writeback,
                    space: memory.space,
                })
            }
        })
        .collect();
    ContractInsn {
        operands,
        dominant_width: insn.operand_width(),
        vector_shape: insn.vector_shape(),
        write_mask: insn.write_mask(),
        predicate: insn.predicate(),
        flow: insn.flow_control(),
        operand_lanes: (0..insn.operand_count())
            .map(|index| insn.operand_lane(index))
            .collect(),
        operand_shifts: (0..insn.operand_count())
            .map(|index| insn.operand_shift(index))
            .collect(),
        byte_len: insn.byte_len(),
        address: insn.address(),
        atomic_ordering: insn.atomic_ordering(),
        compare_exchange_failure_ordering: insn.compare_exchange_failure_ordering(),
        aarch64_load_barrier_read_excluded: insn.aarch64_load_barrier_read_excluded(),
        aarch64_non_temporal_pair_read: insn.aarch64_non_temporal_pair_read(),
        fence_request: insn.fence_request(),
    }
}

fn arm64_form_contract(
    decoded: &architectura::arm64::decode::DecoderFormCatalogEntry,
    table_entry: &SemEntry,
    target: &CoverageEntry,
) -> Result<DecoderFormContract, CoverageError> {
    let identity = format!(
        "{}:{}:0x{:08x}",
        decoded.mnemonic, decoded.encoding, decoded.representative_word
    );
    if target.disposition == ImplementationDisposition::ExplicitOpaque {
        return Ok(DecoderFormContract {
            encoding: Some(decoded.encoding.clone()),
            representative: Some(format!("0x{:08x}", decoded.representative_word)),
            profiles: decoded.profiles.clone(),
            dominant_width: decoded.insn.operand_width(),
            vector_shape: decoded.insn.vector_shape(),
            has_write_mask: decoded.insn.write_mask().is_some(),
            operands: (0..decoded.insn.operand_count())
                .map(|index| contract_operand_shape(&decoded.insn.operand(index)))
                .collect(),
            evidence: DecoderContractEvidence::WholeRowOpaque,
            reason: None,
        });
    }
    let Some(program) = architectura::arm64::scalable::program_for(decoded.insn.instruction())
        .or(target.resolved_program)
    else {
        return Err(CoverageError::DecoderContract {
            identity,
            reason: "modeled AArch64 decoder form has no resolved SemProgram".to_string(),
        });
    };
    // The production adapter itself must satisfy every value-sensitive
    // precondition (lane, shift, writeback, atomic ordering, fence metadata).
    program
        .verify_for_insn(&decoded.insn, table_entry)
        .map_err(|source| CoverageError::DecoderContract {
            identity: identity.clone(),
            reason: source.to_string(),
        })?;

    // Give each syntactic operand disjoint storage before role inference so an
    // adversarial representative with aliased registers cannot blur source and
    // destination roles. Decoder-hidden post-register writeback retains its
    // association with the explicit update operand.
    let normalized = normalized_arm64_contract_insn(&decoded.insn);
    program
        .verify_for_insn(&normalized, table_entry)
        .map_err(|source| CoverageError::DecoderContract {
            identity: identity.clone(),
            reason: format!("normalized structural representative failed: {source}"),
        })?;
    let roles = infer_contract_operand_roles(
        &identity,
        program,
        &normalized,
        table_entry,
        normalized.operand_count(),
    )?;
    let operands = (0..normalized.operand_count())
        .map(|index| {
            let mut contract = contract_operand_shape(&normalized.operand(index));
            contract.access = match contract.kind {
                // UDF and CLREX retain immediates for decoding/disassembly, but hardware
                // ignores it; it is neither a data input nor a trap payload.
                ContractOperandKind::Immediate
                    if matches!(table_entry.mnemonic, "UDF" | "CLREX") =>
                {
                    ContractOperandAccess::None
                }
                ContractOperandKind::Immediate
                | ContractOperandKind::Condition
                | ContractOperandKind::SystemRegister => ContractOperandAccess::Read,
                _ => access_from_roles(roles[index]),
            };
            contract
        })
        .collect();
    let form = DecoderFormContract {
        encoding: Some(decoded.encoding.clone()),
        representative: Some(format!("0x{:08x}", decoded.representative_word)),
        profiles: decoded.profiles.clone(),
        dominant_width: normalized.operand_width(),
        vector_shape: normalized.vector_shape(),
        has_write_mask: normalized.write_mask().is_some(),
        operands,
        evidence: DecoderContractEvidence::Validated,
        reason: None,
    };
    let concrete_target = CoverageEntry {
        resolved_program: Some(program),
        ..target.clone()
    };
    validate_decoder_form_with_insn(&identity, table_entry, &concrete_target, form, &normalized)
}

fn arm64_unsupported_form_contract(
    decoded: &architectura::arm64::decode::DecoderFormCatalogEntry,
) -> DecoderFormContract {
    let operands = (0..decoded.insn.operand_count())
        .map(|index| {
            let mut operand = contract_operand_shape(&decoded.insn.operand(index));
            operand.access = match operand.kind {
                ContractOperandKind::Immediate
                | ContractOperandKind::Condition
                | ContractOperandKind::SystemRegister => ContractOperandAccess::Read,
                ContractOperandKind::Memory => ContractOperandAccess::Address,
                ContractOperandKind::Register | ContractOperandKind::RegisterList => {
                    ContractOperandAccess::None
                }
            };
            operand
        })
        .collect();
    DecoderFormContract {
        encoding: Some(decoded.encoding.clone()),
        representative: Some(format!("0x{:08x}", decoded.representative_word)),
        profiles: decoded.profiles.clone(),
        dominant_width: decoded.insn.operand_width(),
        vector_shape: decoded.insn.vector_shape(),
        has_write_mask: decoded.insn.write_mask().is_some(),
        operands,
        evidence: DecoderContractEvidence::ExplicitUnsupported,
        reason: decoded.unsupported_reason,
    }
}

fn arm64_decoder_coverage(report: &CoverageReport) -> Result<DecoderCoverageReport, CoverageError> {
    const CONTROL_ONLY: &[&str] = &["B", "BC", "CBZ", "CBNZ", "TBZ", "TBNZ"];

    let mnemonic_catalog = architectura::arm64::decode::decoder_mnemonic_catalog();
    if mnemonic_catalog
        .first()
        .is_none_or(|entry| !entry.mnemonic.is_empty())
    {
        return Err(CoverageError::DecoderContract {
            identity: "farm64::Mnemonic::values".to_string(),
            reason: "catalog must begin with the invalid sentinel".to_string(),
        });
    }
    let mut mnemonic_names = BTreeSet::new();
    let mut mnemonic_routes = BTreeMap::new();
    for (index, decoded) in mnemonic_catalog.iter().enumerate() {
        if !mnemonic_names.insert(decoded.mnemonic.clone()) {
            return Err(CoverageError::DuplicateDecoderIdentity(
                decoded.mnemonic.clone(),
            ));
        }
        if index != 0 && decoded.mnemonic.is_empty() {
            return Err(CoverageError::DecoderContract {
                identity: "farm64::Mnemonic::values".to_string(),
                reason: "invalid sentinel must be the catalog's only empty identity".to_string(),
            });
        }
        mnemonic_routes.insert(decoded.mnemonic.clone(), decoded.semantic_index);
    }

    let code_catalog = architectura::arm64::decode::decoder_code_catalog();
    if code_catalog
        .first()
        .is_none_or(|entry| entry.encoding != "Invalid" || !entry.canonical_mnemonic.is_empty())
    {
        return Err(CoverageError::DecoderContract {
            identity: "farm64::Code::values".to_string(),
            reason: "catalog must begin with the invalid encoding sentinel".to_string(),
        });
    }
    let mut encoding_names = BTreeSet::new();
    let mut encoding_inventory = Vec::with_capacity(code_catalog.len());
    let mut code_profiles_by_mnemonic = BTreeMap::<String, Vec<ArchitectureProfileId>>::new();
    let mut code_profiles_by_semantic_index = BTreeMap::<u16, Vec<ArchitectureProfileId>>::new();
    for (index, decoded) in code_catalog.into_iter().enumerate() {
        if !encoding_names.insert(decoded.encoding.clone()) {
            return Err(CoverageError::DuplicateDecoderIdentity(decoded.encoding));
        }
        if !mnemonic_names.contains(&decoded.canonical_mnemonic) {
            return Err(CoverageError::DecoderContract {
                identity: decoded.encoding,
                reason: format!(
                    "canonical mnemonic {} is absent from Mnemonic::values",
                    decoded.canonical_mnemonic
                ),
            });
        }
        if index == 0 {
            continue;
        }
        if decoded.canonical_mnemonic.is_empty() {
            return Err(CoverageError::DecoderContract {
                identity: decoded.encoding,
                reason: "only the invalid encoding may have an empty canonical mnemonic"
                    .to_string(),
            });
        }
        code_profiles_by_mnemonic
            .entry(decoded.canonical_mnemonic.clone())
            .or_default()
            .extend(decoded.profiles.iter().copied());
        if let Some(index) = mnemonic_routes
            .get(&decoded.canonical_mnemonic)
            .copied()
            .flatten()
        {
            code_profiles_by_semantic_index
                .entry(index.get())
                .or_default()
                .extend(decoded.profiles.iter().copied());
        }
        encoding_inventory.push(DecoderEncodingInventoryEntry {
            encoding: decoded.encoding,
            canonical_mnemonic: decoded.canonical_mnemonic,
            profiles: decoded.profiles,
        });
    }

    let mut forms_by_mnemonic = BTreeMap::<String, Vec<_>>::new();
    for form in architectura::arm64::decode::decoder_form_catalog().map_err(|source| {
        CoverageError::DecoderContract {
            identity: "farm64 representative corpus".to_string(),
            reason: source.to_string(),
        }
    })? {
        forms_by_mnemonic
            .entry(form.mnemonic.clone())
            .or_default()
            .push(form);
    }
    let mut reachable = vec![false; report.entries.len()];
    let mut entries = Vec::new();
    for decoded in mnemonic_catalog
        .into_iter()
        .filter(|decoded| !decoded.mnemonic.is_empty())
    {
        let mut profiles = code_profiles_by_mnemonic
            .remove(&decoded.mnemonic)
            .unwrap_or_default();
        if let Some(forms) = forms_by_mnemonic.get(&decoded.mnemonic) {
            profiles.extend(forms.iter().flat_map(|form| form.profiles.iter().copied()));
        }
        if profiles.is_empty()
            && let Some(index) = decoded.semantic_index
        {
            profiles.extend(
                code_profiles_by_semantic_index
                    .get(&index.get())
                    .into_iter()
                    .flatten()
                    .copied(),
            );
        }
        profiles.sort_unstable();
        profiles.dedup();
        if profiles.is_empty() {
            // farm64 exposes a complete mnemonic enum that includes identities
            // with no Code identity and no observed decoded representative.
            // There is no executable form from which to infer a narrower
            // family, so retain it in the explicit unknown-extension selector.
            profiles.push(architectura::arm64::ARM64_PROFILE_UNKNOWN_EXTENSION);
        }
        let entry = if let Some(index) = decoded.semantic_index {
            let target = decoder_target(report, &decoded.mnemonic, index.get())?;
            reachable[usize::from(index.get())] = true;
            let table_entry = &architectura::arm64::ARM64_SEMANTICS[usize::from(index.get())];
            let form_entries = forms_by_mnemonic
                .remove(&decoded.mnemonic)
                .unwrap_or_default();
            for form in &form_entries {
                if form
                    .semantic_index
                    .is_some_and(|form_index| form_index != index)
                {
                    return Err(CoverageError::DecoderContract {
                        identity: format!(
                            "{}:{}:0x{:08x}",
                            form.mnemonic, form.encoding, form.representative_word
                        ),
                        reason: format!(
                            "representative maps to row {:?}, mnemonic catalog maps to row {}",
                            form.semantic_index.map(architectura_core::SemIndex::get),
                            index.get()
                        ),
                    });
                }
            }
            if matches!(
                target.disposition,
                ImplementationDisposition::Implemented
                    | ImplementationDisposition::ImplementedWithOpaqueBoundary
            ) && target.resolved_program.is_some()
                // A catalog base spelling can be decoder-unemitted (LSLV is
                // printed as LSL). Empty evidence stays an inventory gap;
                // concrete forms must still agree with the semantic row.
                && !form_entries.is_empty()
                && !form_entries
                    .iter()
                    .any(|form| form.semantic_index == Some(index))
            {
                return Err(CoverageError::DecoderContract {
                    identity: decoded.mnemonic.clone(),
                    reason: "modeled AArch64 row has no real decoder-form representative"
                        .to_string(),
                });
            }
            let operand_contracts = form_entries
                .iter()
                .map(|form| {
                    if form.semantic_index == Some(index) {
                        arm64_form_contract(form, table_entry, target)
                    } else {
                        Ok(arm64_unsupported_form_contract(form))
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            DecoderCoverageEntry {
                encoding: None,
                decoder_mnemonic: decoded.mnemonic,
                profiles,
                modes: None,
                route: DecoderRoute::SemanticTable,
                disposition: target.disposition,
                label: target.label.into(),
                semantic_index: Some(index.get()),
                semantic_mnemonic: Some(target.mnemonic),
                reason: None,
                operand_contracts,
            }
        } else if CONTROL_ONLY.contains(&decoded.mnemonic.as_str()) {
            DecoderCoverageEntry {
                encoding: None,
                decoder_mnemonic: decoded.mnemonic,
                profiles,
                modes: None,
                route: DecoderRoute::ControlFlowMetadata,
                disposition: ImplementationDisposition::Implemented,
                label: DecoderLabel::Faithful,
                semantic_index: None,
                semantic_mnemonic: None,
                reason: Some("pure_branch_flow_metadata"),
                operand_contracts: Vec::new(),
            }
        } else {
            let form_entries = forms_by_mnemonic
                .remove(&decoded.mnemonic)
                .unwrap_or_default();
            if form_entries
                .iter()
                .any(|form| form.semantic_index.is_some())
            {
                return Err(CoverageError::DecoderContract {
                    identity: decoded.mnemonic.clone(),
                    reason: "supported representative has no mnemonic-catalog semantic route"
                        .to_string(),
                });
            }
            DecoderCoverageEntry {
                encoding: None,
                decoder_mnemonic: decoded.mnemonic,
                profiles,
                modes: None,
                route: DecoderRoute::Unsupported,
                disposition: ImplementationDisposition::ExplicitUnsupported,
                label: DecoderLabel::Absent,
                semantic_index: None,
                semantic_mnemonic: None,
                reason: Some("no_semantic_table_mapping"),
                operand_contracts: form_entries
                    .iter()
                    .map(arm64_unsupported_form_contract)
                    .collect(),
            }
        };
        entries.push(entry);
    }
    if let Some((mnemonic, forms)) = forms_by_mnemonic.into_iter().next() {
        return Err(CoverageError::DecoderContract {
            identity: mnemonic,
            reason: format!(
                "{} checked-in representatives have no mnemonic-catalog entry",
                forms.len()
            ),
        });
    }
    Ok(finish_decoder_coverage(
        "farm64::Mnemonic::values + Code::values + real fixed-width representative corpus",
        report,
        reachable,
        entries,
        encoding_inventory,
    ))
}

fn coverage_for(architecture: &str) -> Result<CoverageReport, String> {
    match architecture {
        "arm64" | "aarch64" => {
            let mut report = coverage(
                "aarch64",
                architectura::arm64::ARM64_SEMANTICS,
                architectura::arm64::programs::program_for,
                architectura::arm64::coverage::audited_fidelity,
                architectura::arm64::coverage::modeled_with_opaque_boundary,
            )
            .map_err(|error| error.to_string())?;
            report.decoder =
                Some(arm64_decoder_coverage(&report).map_err(|error| error.to_string())?);
            attach_profile_coverage(&mut report, &architectura::arm64::ARM64_MANIFEST)
                .map_err(|error| error.to_string())?;
            Ok(report)
        }
        "x86" | "x86-64" | "amd64" => {
            let mut report = coverage(
                "x86-64",
                architectura::x86::X86_SEMANTICS,
                architectura::x86::programs::program_for,
                architectura::x86::coverage::audited_fidelity,
                architectura::x86::coverage::modeled_with_opaque_boundary,
            )
            .map_err(|error| error.to_string())?;
            report.decoder =
                Some(x86_decoder_coverage(&report).map_err(|error| error.to_string())?);
            attach_profile_coverage(&mut report, &architectura::x86::X86_MANIFEST)
                .map_err(|error| error.to_string())?;
            Ok(report)
        }
        other => Err(format!(
            "unknown architecture {other:?} (expected x86 | arm64)"
        )),
    }
}

fn profile_coverage_for(
    architecture: &str,
    profile_name: &str,
) -> Result<ProfileCoverageReport, String> {
    let report = coverage_for(architecture)?;
    let profile = report
        .profiles
        .iter()
        .find(|profile| profile.name == profile_name)
        .cloned()
        .ok_or_else(|| {
            let available = report
                .profiles
                .iter()
                .map(|profile| profile.name)
                .collect::<Vec<_>>()
                .join(", ");
            format!("unknown architecture profile {profile_name:?} (available: {available})")
        })?;
    let milestone = report
        .profile_milestones
        .iter()
        .find(|milestone| milestone.profile_id == profile.id)
        .cloned()
        .expect("every validated profile has one derived milestone");
    let semantic_records = report
        .semantic_records
        .into_iter()
        .filter(|record| record.profile_id == profile.id)
        .collect();
    Ok(ProfileCoverageReport {
        schema: "archsem-profile-coverage",
        schema_major: COVERAGE_SCHEMA_MAJOR,
        architecture: report.architecture,
        decoder_mapping_fingerprint: report
            .decoder
            .expect("coverage report includes a decoder catalog")
            .mapping_fingerprint,
        profiles: report.profiles,
        selected_profile: profile,
        milestone,
        semantic_records,
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let first = args.next().unwrap_or_else(|| "x86".to_string());
    if first == "inspect" {
        let architecture = args.next().unwrap_or_else(|| "x86".to_string());
        let Some(encoded) = args.next() else {
            eprintln!("inspect requires one encoded instruction");
            std::process::exit(2);
        };
        let address = args.next();
        if args.next().is_some() {
            eprintln!("inspect accepts at most one optional hexadecimal address");
            std::process::exit(2);
        }
        match inspect::inspect_command(&architecture, &encoded, address.as_deref()) {
            Ok(report) => print!("{report}"),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
        return;
    }
    if first == "smtlib" {
        let rest: Vec<String> = args.collect();
        match equiv::parse_smtlib_args(&rest).and_then(|parsed| equiv::smtlib_command(&parsed)) {
            Ok(script) => print!("{script}"),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
        return;
    }
    if first == "equiv" {
        let rest: Vec<String> = args.collect();
        match equiv::parse_equiv_args(&rest).and_then(|parsed| equiv::equiv_command(&parsed)) {
            Ok((output, code)) => {
                print!("{output}");
                if code != equiv::EquivExitCode::Equivalent {
                    std::process::exit(code as i32);
                }
            }
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
        return;
    }
    let json = if first == "coverage" {
        let architecture = args.next().unwrap_or_else(|| "x86".to_string());
        let profile = match args.next() {
            Some(flag) if flag == "--profile" => args.next().or_else(|| {
                eprintln!("--profile requires one architecture-profile name");
                std::process::exit(2);
            }),
            Some(profile) => Some(profile),
            None => None,
        };
        if args.next().is_some() {
            eprintln!("coverage accepts at most one architecture profile");
            std::process::exit(2);
        }
        let result = if let Some(profile) = profile {
            profile_coverage_for(&architecture, &profile)
                .and_then(|report| serde_json::to_string_pretty(&report).map_err(|e| e.to_string()))
        } else {
            coverage_for(&architecture)
                .and_then(|report| serde_json::to_string_pretty(&report).map_err(|e| e.to_string()))
        };
        match result {
            Ok(json) => json,
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(2);
            }
        }
    } else {
        match first.as_str() {
            "arm64" | "aarch64" => export(
                architectura::arm64::ARM64_SEMANTICS,
                architectura::arm64::coverage::audited_fidelity,
            ),
            "x86" | "x86-64" | "amd64" => export(
                architectura::x86::X86_SEMANTICS,
                architectura::x86::coverage::audited_fidelity,
            ),
            other => {
                eprintln!("unknown command or architecture {other:?}");
                std::process::exit(2);
            }
        }
    };
    println!("{json}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A modeled fixture row's program: a bare fall-through.
    static FALL_THROUGH: SemProgram = SemProgram::new(
        0,
        &[architectura_core::vm::MicroOp::Return(
            architectura_core::vm::EffectSpec::FallThrough,
        )],
    );

    // Reuse immutable reports across independent assertions. The scalable
    // corpus makes a report expensive to verify, while cloning its borrowed
    // definitions is cheap. Production CLI generation remains uncached.
    fn coverage_for(architecture: &str) -> Result<CoverageReport, String> {
        static ARM64: std::sync::OnceLock<Result<CoverageReport, String>> =
            std::sync::OnceLock::new();
        static X86: std::sync::OnceLock<Result<CoverageReport, String>> =
            std::sync::OnceLock::new();
        let cache = match architecture {
            "arm64" | "aarch64" => &ARM64,
            "x86" | "x86-64" | "amd64" => &X86,
            other => return super::coverage_for(other),
        };
        cache
            .get_or_init(|| super::coverage_for(architecture))
            .clone()
    }

    fn no_architecture_program(_: &str) -> Option<&'static SemProgram> {
        None
    }

    fn no_modeled_opaque_boundary(_: &str) -> bool {
        false
    }

    fn always_modeled_opaque_boundary(_: &str) -> bool {
        true
    }

    fn declared_fidelity(entry: &SemEntry) -> SemanticFidelity {
        entry.fidelity
    }

    fn assert_no_legacy_intrinsic(mnemonic: &str, ops: &[architectura_core::vm::MicroOpRef<'_>]) {
        use architectura_core::vm::{EffectSpecRef, MicroOpRef};

        for op in ops {
            match op {
                MicroOpRef::Intrinsic { .. } => {
                    panic!("{mnemonic} still authors the compatibility-only Intrinsic micro-op")
                }
                MicroOpRef::StaticIf { then, els, .. } => {
                    assert_no_legacy_intrinsic(mnemonic, then);
                    assert_no_legacy_intrinsic(mnemonic, els);
                }
                MicroOpRef::Unroll { body, .. } | MicroOpRef::VLoop { body, .. } => {
                    assert_no_legacy_intrinsic(mnemonic, body);
                }
                MicroOpRef::Return(EffectSpecRef::Rep { body, latch, .. }) => {
                    assert_no_legacy_intrinsic(mnemonic, body.ops);
                    assert_no_legacy_intrinsic(mnemonic, latch.ops);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn built_in_coverage_is_duplicate_free_and_statically_verified() {
        for architecture in ["x86", "arm64"] {
            let report = coverage_for(architecture).expect("built-in coverage must be valid");
            assert_eq!(report.counts.rows, report.entries.len());
            assert_eq!(
                report.counts.rows,
                report.counts.architecture_programs
                    + report.counts.entry_programs
                    + report.counts.native_handlers
                    + report.counts.structured_opaque
            );
            assert_eq!(
                report.counts.rows,
                report.counts.exact
                    + report.counts.conservative_overapproximation
                    + report.counts.underapproximation
                    + report.counts.mixed_partial
                    + report.counts.opaque_dataflow
                    + report.counts.unsupported
                    + report.counts.unknown_fidelity
            );
            assert_eq!(
                report.counts.verified_program_rows,
                report.counts.architecture_programs + report.counts.entry_programs
            );
            assert_eq!(
                report.counts.rows,
                report.counts.implemented_dispositions
                    + report.counts.implemented_with_opaque_boundary_dispositions
                    + report.counts.explicit_opaque_dispositions
                    + report.counts.explicit_unsupported_dispositions
            );
            assert_eq!(report.counts.unknown_fidelity, 0);
            assert_eq!(
                report.counts.rows,
                report.counts.faithful_labels
                    + report.counts.partial_labels
                    + report.counts.opaque_labels
                    + report.counts.absent_labels
            );
            for entry in &report.entries {
                assert_eq!(
                    CoverageLabel::classify(entry.fidelity.coverage, entry.disposition.semantic())
                        .unwrap(),
                    entry.label,
                    "{}",
                    entry.mnemonic
                );
            }

            let decoder = report.decoder.as_ref().expect("built-in decoder coverage");
            assert_eq!(decoder.counts.catalog_entries, decoder.entries.len());
            assert_eq!(
                decoder.counts.encoding_inventory_entries,
                decoder.encoding_inventory.len()
            );
            assert_eq!(
                decoder.counts.catalog_entries,
                decoder.counts.implemented
                    + decoder.counts.implemented_with_opaque_boundary
                    + decoder.counts.explicit_opaque
                    + decoder.counts.explicit_unsupported
            );
            assert_eq!(
                decoder.counts.catalog_entries,
                decoder.counts.faithful
                    + decoder.counts.partial
                    + decoder.counts.opaque
                    + decoder.counts.absent
                    + decoder.counts.not_an_instruction
                    + decoder.counts.undocumented_reserved_encoding
            );
            assert_eq!(
                decoder.counts.unreachable_table_rows,
                decoder.unreachable_table_rows.len()
            );
            for decoded in &decoder.entries {
                match decoded.route {
                    DecoderRoute::SemanticTable => {
                        let index = decoded.semantic_index.expect("semantic-table index");
                        let target = &report.entries[usize::from(index)];
                        assert_eq!(decoded.semantic_mnemonic, Some(target.mnemonic));
                        assert_eq!(decoded.disposition, target.disposition);
                        assert_eq!(decoded.label, target.label);
                    }
                    DecoderRoute::ControlFlowMetadata => {
                        assert_eq!(decoded.disposition, ImplementationDisposition::Implemented);
                        assert_eq!(decoded.label, CoverageLabel::Faithful);
                        assert!(decoded.semantic_index.is_none());
                    }
                    DecoderRoute::Unsupported => {
                        assert_eq!(
                            decoded.disposition,
                            ImplementationDisposition::ExplicitUnsupported
                        );
                        assert_eq!(decoded.label, CoverageLabel::Absent);
                        if let Some(index) = decoded.semantic_index {
                            // A refused encoding keeps its row only when the
                            // refusal is a stated gate — a profile the model
                            // rejects, or a part of the encoding space the
                            // `.asem` unit says it does not cover. The row is
                            // what the catalog annotates the refusal with; a
                            // refusal with no stated reason must not keep one.
                            assert!(
                                matches!(decoded.reason, Some("legacy_mmx_profile_unsupported")),
                                "an unsupported encoding may retain a shared table mapping only \
                                 for an explicit profile gate, not for {:?}",
                                decoded.reason
                            );
                            assert_eq!(
                                decoded.semantic_mnemonic,
                                Some(report.entries[usize::from(index)].mnemonic)
                            );
                        } else {
                            assert!(decoded.semantic_mnemonic.is_none());
                        }
                    }
                    DecoderRoute::NotAnInstruction => {
                        assert_eq!(decoded.reason, Some("not_an_instruction"));
                        assert!(decoded.semantic_index.is_none());
                        assert_eq!(decoded.label, DecoderLabel::NotAnInstruction);
                    }
                    DecoderRoute::UndocumentedReservedEncoding => {
                        assert_eq!(decoded.reason, Some("undocumented_reserved_encoding"));
                        assert!(decoded.semantic_index.is_none());
                        assert_eq!(decoded.label, DecoderLabel::UndocumentedReservedEncoding);
                    }
                }
            }
        }
    }

    /// iced's pseudo-codes and the KNC opcodes no public source defines are
    /// classified explicitly — never `absent`, never counted as gaps — and
    /// every other x86 decoder identity has a route: the export has no
    /// `absent` label left.
    #[test]
    fn x86_non_instructions_are_classified_and_nothing_is_absent() {
        let report = coverage_for("x86").unwrap();
        let decoder = report.decoder.as_ref().expect("x86 decoder coverage");
        let entry = |encoding: &str| {
            decoder
                .entries
                .iter()
                .find(|entry| entry.encoding.as_deref() == Some(encoding))
                .unwrap_or_else(|| panic!("{encoding} is in the catalog"))
        };
        for encoding in [
            "DeclareByte",
            "DeclareWord",
            "DeclareDword",
            "DeclareQword",
            "Zero_bytes",
        ] {
            let pseudo = entry(encoding);
            assert_eq!(pseudo.route, DecoderRoute::NotAnInstruction, "{encoding}");
            assert_eq!(pseudo.label, DecoderLabel::NotAnInstruction, "{encoding}");
        }
        for encoding in [
            "MVEX_Undoc_zmm_k1_zmmmt_512_66_0F38_W0_48",
            "VEX_KNC_Undoc_r32_rm32_128_F3_0F38_W0_F0",
        ] {
            let reserved = entry(encoding);
            assert_eq!(
                reserved.route,
                DecoderRoute::UndocumentedReservedEncoding,
                "{encoding}"
            );
            assert_eq!(
                reserved.label,
                DecoderLabel::UndocumentedReservedEncoding,
                "{encoding}"
            );
        }
        let undocumented = decoder
            .entries
            .iter()
            .filter(|entry| entry.route == DecoderRoute::UndocumentedReservedEncoding)
            .count();
        assert_eq!(decoder.counts.undocumented_reserved_encoding, undocumented);
        assert_eq!(undocumented, 38);
        assert!(decoder.counts.not_an_instruction > 0);
        let absent: Vec<_> = decoder
            .entries
            .iter()
            .filter(|entry| entry.label == DecoderLabel::Absent)
            .filter_map(|entry| entry.encoding.as_deref())
            .collect();
        assert!(absent.is_empty(), "x86 encodings still absent: {absent:?}");
        assert_eq!(decoder.counts.absent, 0);
        // The once-absent singletons are routed rows now.
        for (encoding, mnemonic) in [
            ("Cl1invmb", "CL1INVMB"),
            ("Rdudbg", "RDUDBG"),
            ("Wrudbg", "WRUDBG"),
            ("Popw_CS", "POP_CS"),
        ] {
            let routed = entry(encoding);
            assert_eq!(routed.route, DecoderRoute::SemanticTable, "{encoding}");
            assert_eq!(routed.semantic_mnemonic, Some(mnemonic), "{encoding}");
            assert_ne!(routed.label, DecoderLabel::Absent, "{encoding}");
        }
        // Non-instruction records never count as absent in a milestone.
        for milestone in &report.profile_milestones {
            assert!(
                milestone.absent_records + milestone.non_instruction_records
                    <= milestone.catalog_records
            );
        }
    }

    #[test]
    fn ffree_route_is_the_exact_x87_program() {
        let report = coverage_for("x86").expect("x86 coverage must resolve FFREE");
        let ffree = report
            .entries
            .iter()
            .find(|entry| entry.mnemonic == "FFREE")
            .expect("FFREE coverage row");
        // FFREE (like every x87 data/control row) runs its exact
        // `x87_exact.asem` program, which records the last-instruction
        // pointer.
        assert!(ffree.resolved_program.is_some());
        assert_eq!(
            ffree.fidelity.coverage,
            architectura_core::SemanticCoverage::Exact
        );
        assert_eq!(
            ffree.fidelity.reasons,
            architectura_core::FidelityReasons::MISSING_FAULT_DETAIL
        );
        assert_eq!(ffree.disposition, ImplementationDisposition::Implemented);
        assert_eq!(ffree.label, CoverageLabel::Faithful);
    }

    #[test]
    fn duplicate_table_rows_are_rejected_before_export() {
        static DUPLICATE: [SemEntry; 2] = [SemEntry::nop("DUP"), SemEntry::nop("DUP")];
        assert!(matches!(
            coverage(
                "test",
                &DUPLICATE,
                no_architecture_program,
                declared_fidelity,
                no_modeled_opaque_boundary,
            ),
            Err(CoverageError::DuplicateMnemonic("DUP"))
        ));
    }

    #[test]
    fn unreviewed_and_drifted_coverage_claims_are_rejected() {
        use architectura_core::FidelityReasons;

        static UNKNOWN: [SemEntry; 1] = [SemEntry::nop("UNKNOWN")];
        assert!(matches!(
            coverage(
                "test",
                &UNKNOWN,
                no_architecture_program,
                declared_fidelity,
                no_modeled_opaque_boundary,
            ),
            Err(CoverageError::InvalidCoverageLabel {
                source: architectura_core::CoverageLabelError::UnreviewedCoverage,
                ..
            })
        ));

        static OPAQUE_CLAIMED_EXACT: [SemEntry; 1] =
            [
                SemEntry::sys("DRIFT", &[]).fidelity(SemanticFidelity::coverage_claim(
                    CoverageLabel::Faithful,
                    FidelityReasons::NONE,
                )),
            ];
        assert!(matches!(
            coverage(
                "test",
                &OPAQUE_CLAIMED_EXACT,
                no_architecture_program,
                declared_fidelity,
                no_modeled_opaque_boundary,
            ),
            Err(CoverageError::InvalidCoverageLabel {
                source: architectura_core::CoverageLabelError::DispositionMismatch { .. },
                ..
            })
        ));

        static MODELED_CLAIMED_ABSENT: [SemEntry; 1] = [SemEntry::nop("DRIFT")
            .program(&FALL_THROUGH)
            .fidelity(SemanticFidelity::coverage_claim(
                CoverageLabel::Absent,
                FidelityReasons::UNSUPPORTED_INSTRUCTION,
            ))];
        assert!(matches!(
            coverage(
                "test",
                &MODELED_CLAIMED_ABSENT,
                no_architecture_program,
                declared_fidelity,
                no_modeled_opaque_boundary,
            ),
            Err(CoverageError::InvalidCoverageLabel {
                source: architectura_core::CoverageLabelError::DispositionMismatch { .. },
                ..
            })
        ));
    }

    #[test]
    fn modeled_opaque_boundary_metadata_is_structurally_checked() {
        use architectura_core::FidelityReasons;

        static MODELED: [SemEntry; 1] = [SemEntry::nop("MODELED").program(&FALL_THROUGH).fidelity(
            SemanticFidelity::coverage_claim(CoverageLabel::Faithful, FidelityReasons::NONE),
        )];
        assert!(matches!(
            coverage(
                "test",
                &MODELED,
                no_architecture_program,
                declared_fidelity,
                always_modeled_opaque_boundary,
            ),
            Err(CoverageError::InvalidModeledOpaqueBoundary {
                mnemonic: "MODELED",
                reason: "resolved program has no opaque boundary",
            })
        ));

        let report = coverage_for("x86").expect("built-in hybrid metadata is coherent");
        let fld = report
            .entries
            .iter()
            .find(|entry| entry.mnemonic == "FLD")
            .expect("FLD row");
        // FLD is the exact `x87_exact.asem` route, not a tag-intrinsic hybrid.
        assert_eq!(fld.disposition, ImplementationDisposition::Implemented);
        assert_eq!(fld.label, CoverageLabel::Faithful);

        for mnemonic in ["FSIN", "CPUID"] {
            let opaque = report
                .entries
                .iter()
                .find(|entry| entry.mnemonic == mnemonic)
                .expect("whole-row opaque fixture");
            assert_eq!(
                opaque.disposition,
                ImplementationDisposition::ExplicitOpaque
            );
            assert_eq!(opaque.label, CoverageLabel::Opaque);
        }

        let decoder = report.decoder.expect("x86 decoder coverage");
        for mnemonic in ["FSIN", "CPUID"] {
            let contracts = decoder
                .entries
                .iter()
                .filter(|entry| entry.semantic_mnemonic == Some(mnemonic))
                .flat_map(|entry| &entry.operand_contracts)
                .collect::<Vec<_>>();
            assert!(!contracts.is_empty(), "{mnemonic} decoder contracts");
            assert!(contracts
                .iter()
                .all(|contract| { contract.evidence == DecoderContractEvidence::WholeRowOpaque }));
        }
    }

    #[test]
    fn legacy_mmx_profile_lifts_per_encoding_not_per_shared_mnemonic() {
        let report = coverage_for("x86").expect("x86 coverage");
        let decoder = report.decoder.expect("x86 decoder coverage");
        let find = |encoding: &str| {
            decoder
                .entries
                .iter()
                .find(|entry| entry.encoding.as_deref() == Some(encoding))
                .unwrap_or_else(|| panic!("missing decoder encoding {encoding}"))
        };

        // No legacy-MMX encoding is refused any more: `mmx.asem` lifts the
        // whole profile over the x87-aliased register file, never through the
        // 128-bit XMM program that shares the mnemonic.
        assert!(decoder
            .entries
            .iter()
            .all(|entry| entry.reason != Some("legacy_mmx_profile_unsupported")));
        for (encoding, mnemonic) in [
            ("Paddb_mm_mmm64", "PADDB"),
            ("Movq2dq_xmm_mm", "MOVQ2DQ"),
            ("Emms", "EMMS"),
            ("Femms", "FEMMS"),
            ("D3NOW_Pfadd_mm_mmm64", "PFADD"),
            ("Pmulhrw_mm_mmm64", "PMULHRW_CYRIX"),
        ] {
            let mmx = find(encoding);
            assert_eq!(mmx.route, DecoderRoute::SemanticTable, "{encoding}");
            assert_eq!(
                mmx.disposition,
                ImplementationDisposition::Implemented,
                "{encoding}"
            );
            assert_eq!(mmx.label, CoverageLabel::Faithful, "{encoding}");
            assert_eq!(mmx.semantic_mnemonic, Some(mnemonic), "{encoding}");
            assert_eq!(mmx.reason, None, "{encoding}");
        }

        let sse = find("Paddb_xmm_xmmm128");
        assert_eq!(sse.route, DecoderRoute::SemanticTable);
        assert_eq!(sse.disposition, ImplementationDisposition::Implemented);
        assert_eq!(sse.label, CoverageLabel::Faithful);
        assert_eq!(sse.reason, None);

        // The PFRCP family is an implementation-defined estimate: a declared
        // opaque numeric boundary, not a refusal.
        let estimate = find("D3NOW_Pfrcp_mm_mmm64");
        assert_eq!(estimate.route, DecoderRoute::SemanticTable);
        assert_eq!(estimate.label, CoverageLabel::Opaque);
    }

    #[test]
    fn x86_gather_and_narrowing_decoder_profiles_preserve_real_form_shapes() {
        let report = coverage_for("x86").expect("x86 coverage");
        let decoder = report.decoder.expect("x86 decoder coverage");
        let find = |encoding: &str| {
            decoder
                .entries
                .iter()
                .find(|entry| entry.encoding.as_deref() == Some(encoding))
                .unwrap_or_else(|| panic!("missing decoder encoding {encoding}"))
        };

        let vex = find("VEX_Vpgatherdd_ymm_vm32y_ymm");
        let vex_form = &vex.operand_contracts[0];
        assert_eq!(vex_form.evidence, DecoderContractEvidence::Validated);
        assert_eq!(vex_form.operands.len(), 3);
        assert_eq!(vex_form.vector_shape, Some((32, 8)));
        assert!(!vex_form.has_write_mask);
        assert_eq!(vex_form.operands[0].bits, 256);
        assert_eq!(vex_form.operands[1].bits, 32);
        assert_eq!(vex_form.operands[1].memory_index_width, Some(256));
        assert_eq!(vex_form.operands[2].bits, 256);

        let evex = find("EVEX_Vpgatherdd_ymm_k1_vm32y");
        let evex_form = &evex.operand_contracts[0];
        assert_eq!(evex_form.evidence, DecoderContractEvidence::Validated);
        assert_eq!(evex_form.operands.len(), 2);
        assert_eq!(evex_form.vector_shape, Some((32, 8)));
        assert!(evex_form.has_write_mask);
        assert_eq!(evex_form.operands[0].bits, 256);
        assert_eq!(evex_form.operands[1].bits, 32);
        assert_eq!(evex_form.operands[1].memory_index_width, Some(256));

        // Knights Corner MVEX routes to its own KNC row. Every MVEX memory form
        // carries the structured `x86.knc.eviction_hint` boundary, so the row
        // is a whole-row structured opaque, admitted for lift. iced reports no
        // static memory size for `*_mvt` (MVEX.SSS picks the conversion); the
        // catalog's representative is the no-conversion form, a 32-bit element
        // per lane of a 512-bit VSIB index.
        let mvex = find("MVEX_Vpgatherdd_zmm_k1_mvt");
        assert_eq!(mvex.route, DecoderRoute::SemanticTable);
        assert_eq!(mvex.semantic_mnemonic, Some("KNC_VPGATHERDD"));
        assert_eq!(mvex.label, CoverageLabel::Opaque);
        let mvex_form = &mvex.operand_contracts[0];
        assert_eq!(mvex_form.evidence, DecoderContractEvidence::WholeRowOpaque);
        assert_eq!(mvex_form.operands.len(), 2);
        assert_eq!(mvex_form.operands[0].bits, 512);
        assert_eq!(mvex_form.operands[1].kind, ContractOperandKind::Memory);
        assert_eq!(mvex_form.operands[1].bits, 32);
        assert_eq!(mvex_form.operands[1].memory_index_width, Some(512));
        assert_eq!(mvex_form.vector_shape, Some((32, 16)));
        assert!(mvex_form.has_write_mask);
        let mvex_q = find("MVEX_Vpgatherdq_zmm_k1_mvt");
        assert_eq!(mvex_q.operand_contracts[0].operands[1].bits, 64);
        assert_eq!(mvex_q.operand_contracts[0].vector_shape, Some((64, 8)));

        for (encoding, register_bits, memory_bits, source_bits) in [
            ("EVEX_Vpmovuswb_xmmm64_k1z_xmm", 128, 64, 128),
            ("EVEX_Vpmovuswb_xmmm128_k1z_ymm", 128, 128, 256),
            ("EVEX_Vpmovuswb_ymmm256_k1z_zmm", 256, 256, 512),
        ] {
            let entry = find(encoding);
            let register = entry
                .operand_contracts
                .iter()
                .find(|contract| contract.operands[0].kind == ContractOperandKind::Register)
                .expect("VPMOVUSWB register destination form");
            let memory = entry
                .operand_contracts
                .iter()
                .find(|contract| contract.operands[0].kind == ContractOperandKind::Memory)
                .expect("VPMOVUSWB memory destination form");
            assert_eq!(register.evidence, DecoderContractEvidence::Validated);
            assert_eq!(memory.evidence, DecoderContractEvidence::Validated);
            assert_eq!(register.operands[0].bits, register_bits);
            assert_eq!(register.operands[1].bits, source_bits);
            assert_eq!(memory.operands[0].bits, memory_bits);
            assert_eq!(memory.operands[1].bits, source_bits);
        }
    }

    /// The x87/SSE state-image rows resolve to their canonical generated route
    /// (`x87_projection::canonical_state_image_route`), so every decoder form
    /// of theirs is `Validated` against a `SemProgram`: x86 has no residual
    /// native tier.
    #[test]
    fn x86_state_image_decoder_forms_validate_against_generated_programs() {
        let report = coverage_for("x86").expect("x86 coverage");
        assert_eq!(report.counts.native_handlers, 0);
        for &mnemonic in architectura::x86::x87_projection::STATE_IMAGE_ROWS {
            let entry = report
                .entries
                .iter()
                .find(|entry| entry.mnemonic == mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} row"));
            assert_eq!(
                entry.resolution,
                ResolutionKind::ArchitectureProgram,
                "{mnemonic}"
            );
        }
        let decoder = report.decoder.expect("x86 decoder coverage");
        let mut validated = std::collections::BTreeSet::new();
        for entry in &decoder.entries {
            let Some(mnemonic) = entry.semantic_mnemonic else {
                continue;
            };
            if !architectura::x86::x87_projection::owns(mnemonic) {
                continue;
            }
            assert_eq!(entry.disposition, ImplementationDisposition::Implemented);
            for contract in &entry.operand_contracts {
                assert_eq!(
                    contract.evidence,
                    DecoderContractEvidence::Validated,
                    "{mnemonic} {:?}",
                    entry.encoding
                );
            }
            validated.insert(mnemonic);
        }
        let owned: std::collections::BTreeSet<&str> =
            architectura::x86::x87_projection::STATE_IMAGE_ROWS
                .iter()
                .copied()
                .collect();
        assert_eq!(validated, owned);
    }

    #[test]
    fn aarch64_decoder_profiles_preserve_scalar_vector_and_scalable_boundaries() {
        let report = coverage_for("arm64").expect("AArch64 coverage");
        let decoder = report.decoder.as_ref().expect("AArch64 decoder coverage");
        let find = |mnemonic: &str| {
            decoder
                .entries
                .iter()
                .find(|entry| entry.decoder_mnemonic == mnemonic)
                .unwrap_or_else(|| panic!("missing decoder mnemonic {mnemonic}"))
        };

        for mnemonic in ["CMTST", "FACGE", "FACGT"] {
            let entry = find(mnemonic);
            let supported = entry
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().all(|op| op.bits <= 128)
                })
                .collect::<Vec<_>>();
            assert!(!supported.is_empty());
            assert!(supported
                .iter()
                .any(|contract| contract.vector_shape.is_none()));
            assert!(supported
                .iter()
                .any(|contract| contract.vector_shape.is_some()));
            assert!(supported
                .iter()
                .all(|contract| contract.operands.len() == 3));
        }

        for mnemonic in ["FACGE", "FACGT"] {
            let entry = find(mnemonic);
            assert_eq!(
                entry.disposition,
                ImplementationDisposition::ImplementedWithOpaqueBoundary
            );
            assert_eq!(entry.label, CoverageLabel::Partial);
        }

        for mnemonic in ["SADDLP", "UADDLP", "SADALP", "UADALP"] {
            let entry = find(mnemonic);
            let supported = entry
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().all(|op| op.bits <= 128)
                })
                .collect::<Vec<_>>();
            assert!(!supported.is_empty());
            assert!(supported.iter().all(|contract| {
                contract.vector_shape.is_some() && contract.operands.len() == 2
            }));
        }

        for mnemonic in ["FADDP", "FMAXP", "FMINP", "FMAXNMP", "FMINNMP"] {
            let entry = find(mnemonic);
            let supported = entry
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().all(|op| op.bits <= 128)
                })
                .collect::<Vec<_>>();
            assert!(!supported.is_empty());
            assert!(supported
                .iter()
                .any(|contract| contract.operands.len() == 2));
            assert!(supported
                .iter()
                .any(|contract| contract.operands.len() == 3));
        }

        for mnemonic in ["FMAXV", "FMINV", "FMAXNMV", "FMINNMV"] {
            let entry = find(mnemonic);
            let supported = entry
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().all(|op| op.bits <= 128)
                })
                .collect::<Vec<_>>();
            assert!(!supported.is_empty());
            assert!(supported.iter().all(|contract| {
                contract.vector_shape.is_some() && contract.operands.len() == 2
            }));
        }

        for mnemonic in [
            "FACGE", "FACGT", "SADALP", "UADALP", "FADDP", "FMAXP", "FMINP", "FMAXNMP", "FMINNMP",
            "FMAXV", "FMINV", "FMAXNMV", "FMINNMV",
        ] {
            let entry = find(mnemonic);
            assert!(entry
                .operand_contracts
                .iter()
                .all(|contract| contract.evidence == DecoderContractEvidence::Validated));
        }

        let udiv = find("UDIV");
        assert!(udiv
            .operand_contracts
            .iter()
            .any(|contract| contract.evidence == DecoderContractEvidence::Validated));
        assert!(udiv.operand_contracts.iter().any(|contract| {
            contract.evidence == DecoderContractEvidence::Validated
                && contract.operands.iter().any(|operand| operand.bits > 128)
        }));
        let udiv_records = report
            .semantic_records
            .iter()
            .filter(|record| {
                record.grain == SemanticRecordGrain::RepresentativeForm
                    && record.decoder_mnemonic == "UDIV"
            })
            .collect::<Vec<_>>();
        assert!(udiv_records.iter().any(|record| {
            record.disposition == ImplementationDisposition::Implemented
                && record.semantic_definition.is_some()
        }));
        assert!(udiv_records.iter().any(|record| {
            record.profile == "aarch64.sve"
                && record.disposition == ImplementationDisposition::ImplementedWithOpaqueBoundary
                && record.semantic_definition.is_some()
        }));

        let fixed_width_uxtw = find("UXTW");
        assert_eq!(fixed_width_uxtw.route, DecoderRoute::SemanticTable);
        assert!(fixed_width_uxtw.operand_contracts.iter().all(|contract|
            contract.operands.iter().any(|operand|operand.bits > 128)),
            "fixed-width UXTW aliases still decode as UBFX; only exact scalable UXTW forms belong here");

        for (mnemonic, destination_access, expected_scalable_forms, fixed_representatives) in [
            (
                "TBL",
                ContractOperandAccess::ReadWrite,
                2,
                ["0x0e000000", "0x4e006000"],
            ),
            (
                "TBX",
                ContractOperandAccess::ReadWrite,
                1,
                ["0x0e001000", "0x4e007000"],
            ),
        ] {
            let entry = find(mnemonic);
            assert_eq!(entry.route, DecoderRoute::SemanticTable, "{mnemonic}");
            assert_eq!(
                entry.disposition,
                ImplementationDisposition::Implemented,
                "{mnemonic}"
            );
            assert_eq!(entry.label, CoverageLabel::Faithful, "{mnemonic}");

            let fixed = entry
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().all(|op| op.bits <= 128)
                })
                .collect::<Vec<_>>();
            assert_eq!(fixed.len(), 8, "{mnemonic} Q × list-length forms");
            for contract in &fixed {
                assert!(matches!(contract.vector_shape, Some((8, 8 | 16))));
                assert_eq!(contract.operands.len(), 3);
                assert_eq!(
                    contract.operands[0],
                    ContractOperand {
                        kind: ContractOperandKind::Register,
                        bits: 128,
                        access: destination_access,
                        memory_index_width: None,
                        register_list_len: None,
                    }
                );
                assert_eq!(contract.operands[1].kind, ContractOperandKind::RegisterList);
                assert_eq!(contract.operands[1].bits, 128);
                assert_eq!(contract.operands[1].access, ContractOperandAccess::Read);
                assert!(matches!(
                    contract.operands[1].register_list_len,
                    Some(1..=4)
                ));
                assert_eq!(
                    contract.operands[2],
                    ContractOperand {
                        kind: ContractOperandKind::Register,
                        bits: 128,
                        access: ContractOperandAccess::Read,
                        memory_index_width: None,
                        register_list_len: None,
                    }
                );
            }
            for shape in [(8, 8), (8, 16)] {
                let lengths = fixed
                    .iter()
                    .filter(|contract| contract.vector_shape == Some(shape))
                    .filter_map(|contract| contract.operands[1].register_list_len)
                    .collect::<BTreeSet<_>>();
                assert_eq!(lengths, BTreeSet::from([1, 2, 3, 4]), "{mnemonic}");
            }
            for representative in fixed_representatives {
                assert!(
                    fixed.iter().any(|contract| {
                        contract.representative.as_deref() == Some(representative)
                    }),
                    "{mnemonic} fixed representative {representative}"
                );
            }

            let scalable = entry
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().any(|operand| operand.bits > 128)
                })
                .collect::<Vec<_>>();
            assert!(scalable.len() >= expected_scalable_forms, "{mnemonic}");
            assert!(scalable.iter().all(|contract| {
                contract.vector_shape.is_some()
                    && contract
                        .operands
                        .iter()
                        .any(|operand| operand.access != ContractOperandAccess::None)
            }));
        }

        for mnemonic in [
            "SADDW", "SADDW2", "UADDW", "UADDW2", "SSUBW", "SSUBW2", "USUBW", "USUBW2", "ADDHN",
            "ADDHN2", "SUBHN", "SUBHN2", "RADDHN", "RADDHN2", "RSUBHN", "RSUBHN2", "SQXTN",
            "SQXTN2", "UQXTN", "UQXTN2", "SQXTUN", "SQXTUN2", "SMULL", "SMULL2", "UMULL", "UMULL2",
        ] {
            let entry = find(mnemonic);
            assert_eq!(entry.route, DecoderRoute::SemanticTable, "{mnemonic}");
            assert_eq!(
                entry.disposition,
                ImplementationDisposition::Implemented,
                "{mnemonic}"
            );
            assert_eq!(entry.label, CoverageLabel::Faithful, "{mnemonic}");
            assert!(!entry.operand_contracts.is_empty(), "{mnemonic}");
            assert!(
                entry
                    .operand_contracts
                    .iter()
                    .all(|contract| contract.evidence == DecoderContractEvidence::Validated),
                "{mnemonic}"
            );
        }

        for mnemonic in ["SQXTN", "UQXTN", "SQXTUN", "SMULL", "UMULL"] {
            let contracts = &find(mnemonic).operand_contracts;
            assert!(
                contracts
                    .iter()
                    .any(|contract| contract.vector_shape.is_none()),
                "{mnemonic} scalar form"
            );
            assert!(
                contracts
                    .iter()
                    .any(|contract| contract.vector_shape.is_some()),
                "{mnemonic} vector form"
            );
        }

        for (mnemonic, representatives) in [
            ("SMULL", ["0x0f40a000", "0x0f80a000"]),
            ("UMULL", ["0x2f40a000", "0x2f80a000"]),
            ("SMULL2", ["0x4f40a000", "0x4f80a000"]),
            ("UMULL2", ["0x6f40a000", "0x6f80a000"]),
        ] {
            let contracts = &find(mnemonic).operand_contracts;
            for representative in representatives {
                assert!(
                    contracts.iter().any(|contract| {
                        contract.representative.as_deref() == Some(representative)
                            && contract.evidence == DecoderContractEvidence::Validated
                    }),
                    "{mnemonic} indexed form {representative}"
                );
            }
        }

        let saturating_multiply = [
            "SQDMULH", "SQRDMULH", "SQRDMLAH", "SQRDMLSH", "SQDMULL", "SQDMULL2", "SQDMLAL",
            "SQDMLAL2", "SQDMLSL", "SQDMLSL2",
        ];
        for mnemonic in saturating_multiply {
            let entry = find(mnemonic);
            assert_eq!(entry.route, DecoderRoute::SemanticTable, "{mnemonic}");
            assert_eq!(
                entry.disposition,
                ImplementationDisposition::Implemented,
                "{mnemonic}"
            );
            assert_eq!(entry.label, CoverageLabel::Faithful, "{mnemonic}");

            let fixed = entry
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().all(|op| op.bits <= 128)
                })
                .collect::<Vec<_>>();
            assert!(!fixed.is_empty(), "{mnemonic} fixed forms");
            for contract in fixed {
                assert_eq!(contract.operands.len(), 3, "{mnemonic}");
                assert_eq!(
                    contract.operands[0].access,
                    // Fixed V results preserve the permitted upper Z storage.
                    ContractOperandAccess::ReadWrite,
                    "{mnemonic} destination"
                );
                assert_eq!(
                    contract.operands[1].access,
                    ContractOperandAccess::Read,
                    "{mnemonic} left source"
                );
                assert_eq!(
                    contract.operands[2].access,
                    ContractOperandAccess::Read,
                    "{mnemonic} right source"
                );
                assert!(contract
                    .operands
                    .iter()
                    .all(|operand| operand.kind == ContractOperandKind::Register));
            }
        }

        for mnemonic in [
            "SQDMULH", "SQRDMULH", "SQRDMLAH", "SQRDMLSH", "SQDMULL", "SQDMLAL", "SQDMLSL",
        ] {
            let contracts = &find(mnemonic).operand_contracts;
            assert!(
                contracts.iter().any(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.vector_shape.is_none()
                }),
                "{mnemonic} scalar form"
            );
            assert!(
                contracts.iter().any(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.vector_shape.is_some()
                }),
                "{mnemonic} vector form"
            );
        }

        for (mnemonic, representatives) in [
            ("SQDMULH", ["0x0f40c000", "0x0f80c000"]),
            ("SQRDMULH", ["0x0f40d000", "0x0f80d000"]),
            ("SQRDMLAH", ["0x2f40d000", "0x2f80d000"]),
            ("SQRDMLSH", ["0x2f40f000", "0x2f80f000"]),
            ("SQDMULL", ["0x0f40b000", "0x0f80b000"]),
            ("SQDMULL2", ["0x4f40b000", "0x4f80b000"]),
            ("SQDMLAL", ["0x0f403000", "0x0f803000"]),
            ("SQDMLAL2", ["0x4f403000", "0x4f803000"]),
            ("SQDMLSL", ["0x0f407000", "0x0f807000"]),
            ("SQDMLSL2", ["0x4f407000", "0x4f807000"]),
        ] {
            let contracts = &find(mnemonic).operand_contracts;
            for representative in representatives {
                assert!(
                    contracts.iter().any(|contract| {
                        contract.representative.as_deref() == Some(representative)
                            && contract.evidence == DecoderContractEvidence::Validated
                    }),
                    "{mnemonic} indexed form {representative}"
                );
            }
        }

        for mnemonic in ["SQDMULH", "SQRDMULH", "SQRDMLAH", "SQRDMLSH"] {
            let scalable = find(mnemonic)
                .operand_contracts
                .iter()
                .filter(|contract| {
                    contract.evidence == DecoderContractEvidence::Validated
                        && contract.operands.iter().any(|operand| operand.bits > 128)
                })
                .collect::<Vec<_>>();
            assert!(
                !scalable.is_empty(),
                "{mnemonic} exact scalable admission evidence"
            );
            assert!(scalable.iter().all(|contract| {
                contract.vector_shape.is_some()
                    && contract
                        .operands
                        .iter()
                        .any(|operand| operand.access != ContractOperandAccess::None)
            }));
        }

        let fmov_top = find("FMOV")
            .operand_contracts
            .iter()
            .find(|contract| contract.representative.as_deref() == Some("0x9eae0000"))
            .expect("FMOV Xd, Vn.D[1] fixed-width representative");
        assert_eq!(fmov_top.evidence, DecoderContractEvidence::Validated);
        assert_eq!(fmov_top.operands.len(), 2);
    }

    #[test]
    fn decoder_form_contracts_reject_count_kind_width_and_role_mutations() {
        let x86_report = coverage(
            "x86-64",
            architectura::x86::X86_SEMANTICS,
            architectura::x86::programs::program_for,
            architectura::x86::coverage::audited_fidelity,
            architectura::x86::coverage::modeled_with_opaque_boundary,
        )
        .expect("x86 row coverage");
        let decoded = architectura::x86::decode::decoder_catalog()
            .into_iter()
            .find(|decoded| {
                decoded.mnemonic == "ADD"
                    && decoded.operand_profiles.iter().any(|profile| {
                        profile.operands.len() == 2
                            && profile.operands.iter().all(|operand| {
                                operand.kind
                                    == architectura::x86::decode::DecoderOperandKind::Register
                                    && operand.bits == 64
                            })
                    })
            })
            .expect("64-bit register ADD decoder form");
        let index = decoded.semantic_index.expect("ADD semantic row");
        let target = decoder_target(&x86_report, &decoded.encoding, index.get()).unwrap();
        let table_entry = &architectura::x86::X86_SEMANTICS[usize::from(index.get())];
        let form = x86_form_contracts(&decoded, DecoderContractEvidence::Validated)
            .into_iter()
            .find(|form| {
                form.operands.len() == 2
                    && form.operands.iter().all(|operand| {
                        operand.kind == ContractOperandKind::Register && operand.bits == 64
                    })
            })
            .expect("64-bit register profile");
        let original = synthetic_contract_insn(&form, decoded.flow, false);
        validate_decoder_form_with_insn(
            &decoded.encoding,
            table_entry,
            target,
            form.clone(),
            &original,
        )
        .expect("unmodified x86 form");

        let mut count = form.clone();
        count.operands.pop();
        assert!(validate_decoder_form_with_insn(
            &decoded.encoding,
            table_entry,
            target,
            count,
            &original,
        )
        .is_err());
        let mut kind = form.clone();
        kind.operands[0].kind = ContractOperandKind::Immediate;
        assert!(validate_decoder_form_with_insn(
            &decoded.encoding,
            table_entry,
            target,
            kind,
            &original,
        )
        .is_err());
        let mut width = form.clone();
        width.operands[0].bits = 32;
        assert!(validate_decoder_form_with_insn(
            &decoded.encoding,
            table_entry,
            target,
            width,
            &original,
        )
        .is_err());
        let mut role = form;
        let source = role
            .operands
            .iter()
            .position(|operand| access_allows_read(operand.access))
            .expect("ADD source role");
        role.operands[source].access = ContractOperandAccess::None;
        assert!(validate_decoder_form_with_insn(
            &decoded.encoding,
            table_entry,
            target,
            role,
            &original,
        )
        .is_err());

        let arm_report = coverage(
            "aarch64",
            architectura::arm64::ARM64_SEMANTICS,
            architectura::arm64::programs::program_for,
            architectura::arm64::coverage::audited_fidelity,
            architectura::arm64::coverage::modeled_with_opaque_boundary,
        )
        .expect("AArch64 row coverage");
        let decoded = architectura::arm64::decode::decoder_form_catalog()
            .expect("AArch64 form corpus")
            .into_iter()
            .find(|decoded| {
                decoded.mnemonic == "ADD"
                    && decoded.semantic_index.is_some()
                    && decoded.insn.operand_count() == 3
                    && (0..3).all(|index| {
                        matches!(decoded.insn.operand(index), OperandView::Register(_))
                    })
            })
            .expect("fixed-width AArch64 register ADD form");
        let index = decoded.semantic_index.expect("ADD semantic row");
        let target = decoder_target(&arm_report, &decoded.encoding, index.get()).unwrap();
        let table_entry = &architectura::arm64::ARM64_SEMANTICS[usize::from(index.get())];
        let form = arm64_form_contract(&decoded, table_entry, target).expect("valid ARM form");
        let original = normalized_arm64_contract_insn(&decoded.insn);
        let mut count = form.clone();
        count.operands.pop();
        assert!(validate_decoder_form_with_insn(
            "mutated ARM ADD",
            table_entry,
            target,
            count,
            &original,
        )
        .is_err());
        let mut kind = form.clone();
        kind.operands[0].kind = ContractOperandKind::Immediate;
        assert!(validate_decoder_form_with_insn(
            "mutated ARM ADD",
            table_entry,
            target,
            kind,
            &original,
        )
        .is_err());
        let mut width = form.clone();
        width.operands[0].bits = if width.operands[0].bits == 64 { 32 } else { 64 };
        assert!(validate_decoder_form_with_insn(
            "mutated ARM ADD",
            table_entry,
            target,
            width,
            &original,
        )
        .is_err());
        let mut role = form.clone();
        let source = role
            .operands
            .iter()
            .position(|operand| access_allows_read(operand.access))
            .expect("ADD source role");
        role.operands[source].access = ContractOperandAccess::None;
        assert!(validate_decoder_form_with_insn(
            "mutated ARM ADD",
            table_entry,
            target,
            role,
            &original,
        )
        .is_err());
    }

    #[test]
    fn decoded_parent_operand_roles_also_validate_x86_cet() {
        // Exercise the shared inference without the unrelated whole-x86
        // FXRSTOR coverage-label failure preventing this regression check.
        let entry = architectura::x86::X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == "RDSSPD")
            .unwrap();
        let program = architectura::x86::programs::program_for("RDSSPD").unwrap();
        let form = DecoderFormContract {
            encoding: None,
            representative: None,
            profiles: vec![],
            dominant_width: 32,
            vector_shape: None,
            has_write_mask: false,
            operands: vec![ContractOperand {
                kind: ContractOperandKind::Register,
                bits: 32,
                access: ContractOperandAccess::ReadWrite,
                memory_index_width: None,
                register_list_len: None,
            }],
            evidence: DecoderContractEvidence::Validated,
            reason: None,
        };
        let insn = synthetic_contract_insn(&form, FlowClass::Sequential, false);
        let roles =
            infer_contract_operand_roles("RDSSPD parent", program, &insn, entry, 1).unwrap();
        assert_eq!(
            access_from_roles(roles[0]),
            ContractOperandAccess::ReadWrite
        );
    }

    #[test]
    fn aarch64_decoded_parent_accesses_retain_operand_roles() {
        let report = coverage_for("arm64").unwrap();
        let decoder = report.decoder.as_ref().unwrap();
        for mnemonic in ["FCVTXN", "FNMUL", "LDAPUR"] {
            let route = decoder
                .entries
                .iter()
                .find(|entry| entry.decoder_mnemonic == mnemonic)
                .unwrap();
            let forms: Vec<_> = route
                .operand_contracts
                .iter()
                .filter(|form| form.evidence == DecoderContractEvidence::Validated)
                .collect();
            assert!(!forms.is_empty());
            for form in forms {
                assert!(
                    access_allows_write(form.operands[0].access),
                    "{mnemonic}: {form:?}"
                );
                if mnemonic == "FCVTXN" && form.vector_shape.is_none() {
                    assert_eq!(form.operands[0].access, ContractOperandAccess::ReadWrite);
                }
                if matches!(mnemonic, "FCVTXN" | "FNMUL") {
                    assert!(access_allows_read(form.operands[1].access));
                }
            }
        }
    }

    #[test]
    fn aarch64_clrex_exports_the_local_monitor_and_unused_crm_in_both_forms() {
        let report = coverage_for("arm64").unwrap();
        let entry = report
            .entries
            .iter()
            .find(|e| e.mnemonic == "CLREX")
            .unwrap();
        assert_eq!(entry.label, CoverageLabel::Faithful);
        assert!(matches!(
            entry.resolved_program.unwrap().ops,
            [
                architectura_core::vm::MicroOp::ClearReservation {
                    reservation: architectura_core::ReservationId(0)
                },
                architectura_core::vm::MicroOp::Return(
                    architectura_core::vm::EffectSpec::FallThrough
                )
            ]
        ));
        let route = report
            .decoder
            .as_ref()
            .unwrap()
            .entries
            .iter()
            .find(|e| e.decoder_mnemonic == "CLREX")
            .unwrap();
        assert_eq!(route.semantic_index, Some(499));
        assert_eq!(route.operand_contracts.len(), 2);
        assert!(route.operand_contracts.iter().all(|form| form.evidence
            == DecoderContractEvidence::Validated
            && form
                .operands
                .iter()
                .all(|operand| operand.access == ContractOperandAccess::None)));
        assert!(route
            .operand_contracts
            .iter()
            .any(|form| form.operands.is_empty()));
        assert!(route
            .operand_contracts
            .iter()
            .any(|form| form.operands.len() == 1));
    }

    #[test]
    fn aarch64_udf_exports_ignored_immediate_and_the_remaining_exception_boundary() {
        let report = coverage_for("arm64").unwrap();
        let entry = report.entries.iter().find(|e| e.mnemonic == "UDF").unwrap();
        assert_eq!(entry.label, CoverageLabel::Partial);
        assert_eq!(
            entry.fidelity.reasons,
            architectura_core::FidelityReasons::MISSING_ARCHITECTURAL_STATE
                .union(architectura_core::FidelityReasons::MISSING_FAULT_DETAIL)
        );
        let program = entry.resolved_program.unwrap();
        let [architectura_core::vm::MicroOp::Return(architectura_core::vm::EffectSpec::Trap {
            kind,
            payload,
        })] = program.ops
        else {
            panic!("UDF must retain a single terminal exception");
        };
        assert_eq!(kind.trigger, architectura_core::FaultTrigger::Undefined);
        assert_eq!(kind.class, architectura_core::FaultClass::Fault);
        assert_eq!(*payload, architectura_core::vm::TrapPayloadSpec::None);
        let route = report
            .decoder
            .as_ref()
            .unwrap()
            .entries
            .iter()
            .find(|e| e.decoder_mnemonic == "UDF")
            .unwrap();
        assert_eq!(route.semantic_index, Some(498));
        assert_eq!(route.operand_contracts.len(), 1);
        let form = &route.operand_contracts[0];
        assert_eq!(form.evidence, DecoderContractEvidence::Validated);
        assert_eq!(form.operands.len(), 1);
        assert_eq!(form.operands[0].kind, ContractOperandKind::Immediate);
        assert_eq!(form.operands[0].access, ContractOperandAccess::None);
    }

    #[test]
    fn aarch64_fp_value_plus_state_markers_are_hybrid_not_whole_row_opaque() {
        assert!(architectura::arm64::coverage::modeled_with_opaque_boundary(
            "SCVTF"
        ));
        assert!(!architectura::arm64::coverage::modeled_with_opaque_boundary("PRFM"));
        let report = coverage_for("arm64").expect("AArch64 coverage");
        let scvtf = report
            .entries
            .iter()
            .find(|entry| entry.mnemonic == "SCVTF")
            .expect("SCVTF row");
        assert_eq!(
            scvtf.disposition,
            ImplementationDisposition::ImplementedWithOpaqueBoundary
        );
        assert_eq!(scvtf.label, CoverageLabel::Partial);
    }

    #[test]
    fn coverage_schema_is_versioned_and_deterministic() {
        let left = serde_json::to_string(&super::coverage_for("x86").unwrap()).unwrap();
        let right = serde_json::to_string(&super::coverage_for("x86").unwrap()).unwrap();
        assert_eq!(left, right);
        assert!(left.contains("archsem-implementation-coverage"));
        assert!(left.contains(&format!(
            "\"schema_major\":{}",
            super::COVERAGE_SCHEMA_MAJOR
        )));
        assert!(left.contains("\"semantic_records\""));
        assert!(left.contains("\"profile_milestones\""));
    }

    #[test]
    fn semantic_records_bind_profiles_forms_fidelity_and_definitions() {
        for architecture in ["x86", "arm64"] {
            let report = coverage_for(architecture).unwrap();
            assert!(!report.profiles.is_empty());
            assert!(!report.semantic_records.is_empty());
            assert_ne!(report.semantic_record_fingerprint, "cbf29ce484222325");
            for record in &report.semantic_records {
                assert!(report.profiles.iter().any(
                    |profile| profile.id == record.profile_id && profile.name == record.profile
                ));
                record.fidelity.validate().unwrap();
                assert_eq!(
                    record.semantic_definition.is_some(),
                    record.disposition != ImplementationDisposition::ExplicitUnsupported,
                    "{} {:?}",
                    record.decoder_mnemonic,
                    record.encoding
                );
                if record.form_ordinal.is_some() {
                    assert_eq!(record.form_contracts.len(), 1);
                    assert!(record.form_contracts[0].encoding.is_some());
                }
            }
        }
        let x86 = coverage_for("x86").unwrap();
        assert!(x86.semantic_records.iter().all(|record| {
            record.grain == SemanticRecordGrain::ExactEncoding && record.encoding.is_some()
        }));
    }

    #[test]
    fn profile_selection_is_exact_and_optional_absence_is_independent() {
        let crypto = profile_coverage_for("x86", "x86.crypto").unwrap();
        assert_eq!(crypto.selected_profile.name, "x86.crypto");
        assert_eq!(
            crypto.profiles.len(),
            architectura::x86::X86_MANIFEST.profiles.len()
        );
        assert!(!crypto.semantic_records.is_empty());
        assert!(crypto
            .semantic_records
            .iter()
            .all(|record| record.profile == "x86.crypto"));
        for record in &crypto.semantic_records {
            for profile_id in record
                .form_contracts
                .iter()
                .flat_map(|contract| &contract.profiles)
            {
                assert!(crypto
                    .profiles
                    .iter()
                    .any(|profile| profile.id == profile_id.get()));
            }
        }
        assert!(profile_coverage_for("x86", "x86.not-a-profile").is_err());

        let full = coverage_for("x86").unwrap();
        let baseline = profile_coverage_for("x86", "x86-64.baseline").unwrap();
        let full_baseline = full
            .profile_milestones
            .iter()
            .find(|milestone| milestone.profile == "x86-64.baseline")
            .unwrap();
        assert_eq!(&baseline.milestone, full_baseline);
        assert!(baseline
            .semantic_records
            .iter()
            .all(|record| record.profile != "x86.mvex"));
        // The MVEX profile's undocumented reserved encodings do not block
        // completion, but its gathers/scatters are structured opaque
        // boundaries, so it is not `complete`.
        assert_ne!(
            full.profile_milestones
                .iter()
                .find(|milestone| milestone.profile == "x86.mvex")
                .unwrap()
                .status,
            ProfileMilestoneStatus::Complete
        );
    }

    #[test]
    fn profile_milestones_cannot_claim_completion_with_gaps() {
        for architecture in ["x86", "arm64"] {
            let report = coverage_for(architecture).unwrap();
            for milestone in &report.profile_milestones {
                if milestone.partial_records != 0
                    || milestone.opaque_records != 0
                    || milestone.absent_records != 0
                {
                    assert_ne!(milestone.status, ProfileMilestoneStatus::Complete);
                }
            }
        }
    }

    #[test]
    fn profile_fingerprints_isolate_decoder_inventory_drift() {
        let report = coverage_for("x86").unwrap();
        let mut records = report.semantic_records.clone();
        let target_profile = records[0].profile_id;
        records[0]
            .encoding
            .as_mut()
            .expect("x86 semantic record carries an encoding")
            .push_str("_DRIFT");
        let changed = build_profile_milestones(&architectura::x86::X86_MANIFEST, &records);
        for (before, after) in report.profile_milestones.iter().zip(changed) {
            if before.profile_id == target_profile {
                assert_ne!(before.record_fingerprint, after.record_fingerprint);
            } else {
                assert_eq!(before.record_fingerprint, after.record_fingerprint);
            }
        }
    }

    #[test]
    fn decoder_catalog_mapping_baselines_are_reviewed() {
        assert_decoder_catalog_mapping_baseline("x86");
    }

    #[test]
    fn arm64_decoder_catalog_mapping_baseline_is_reviewed() {
        assert_decoder_catalog_mapping_baseline("arm64");
    }

    fn assert_decoder_catalog_mapping_baseline(selected_architecture: &str) {
        // These are machine baselines, not documentation counts. A decoder
        // upgrade, table-row change, alias change, or opaque/implemented route
        // change must update this test after reviewing the JSON diff.
        let expectations = [
            (
                "x86",
                6_538,
                0,
                7_164,
                // SLDT/STR/SMSW moved from `explicit_opaque` to `implemented`:
                // their stores are now modeled as reads of LDTR/TR/CR0 rather
                // than opaque environment queries, so coverage goes
                // OpaqueDataflow -> Exact and the reasons narrow from
                // (opaque_primitive, missing_architectural_state,
                // missing_fault_detail) to just missing_fault_detail — the
                // CR4.UMIP / real-mode privilege policy. Diff verified as
                // exactly those three rows; no row added, removed, or remapped,
                // and both row counts are unchanged. (The prior accepted diff
                // was the semantics-audit fix wave: AMX `faults: unknown`,
                // RSTORSSP's locked token RMW, x87 trig C2 and FCOMI zeros, and
                // the RDFSBASE/RDGSBASE base-register reads.)
                // The MXCSR audit fix wave, on top of the SLDT/STR/SMSW change.
                // 36 rows relabelled, in exactly two groups, and no row added,
                // removed, remapped, or moved between coverage labels — every
                // count is unchanged and no `label`/`disposition`/`coverage`
                // field moved:
                //   * 28 rows (VSCALEF/VGETEXP/VGETMANT/VREDUCE/VRANGE/
                //     VRNDSCALE/VFIXUPIMM, packed and scalar) gain the `faults`
                //     and `fp_status` facets with `missing_fault_detail |
                //     missing_flag_detail`. Their descriptors stopped asserting
                //     `faults: none` for instructions whose PDFs list SIMD FP
                //     exceptions, and their MXCSR effect became a conservative
                //     clobber so `derive_preserved` no longer reports MXCSR
                //     untouched across them.
                //   * 8 rows (RCPPS/RCPSS/RSQRTPS/RSQRTSS and the VEX forms)
                //     lose the `registers` facet, having dropped an MXCSR read
                //     their PDFs deny them — rcpps.pdf states the denormal and
                //     tiny-result flushes unconditionally, never mentions DAZ,
                //     and says the instruction is not affected by MXCSR.RC.
                // Then the coverage-honesty half of the same wave, again with no
                // row added, removed, or remapped:
                //   * 256 SSE/AVX FP routes gain `missing_fault_detail` next to
                //     the two reasons they already carried. The MXCSR exception
                //     masks, the masked-vs-unmasked response and #XM delivery
                //     are unmodeled, which is a fault-facet gap; three sibling
                //     arms of `audited_fidelity_for_form` already name it for
                //     the identical policy.
                //   * STMXCSR and VSTMXCSR move faithful -> partial. Their
                //     program is `read reg MXCSR` + `write operand 0`, which the
                //     structural classifier could not distinguish from a
                //     complete relation, so they claimed `FidelityReasons::NONE`
                //     — for the one instruction whose documented job is to
                //     publish the MXCSR *status* half this library never writes.
                //     `X87_STATE_PARTIAL` already forces exactly this for the
                //     structurally identical FSTCW/FNSTCW/FSTSW.
                // Finally the EFLAGS audit adds four rows and relabels none:
                // VPCMPESTRI/VPCMPESTRM/VPCMPISTRI/VPCMPISTRM. iced gives the
                // AVX encodings their own mnemonics and the route key is the
                // uppercased mnemonic with no V-prefix stripping, so
                // `VEX.128.66.0F3A 60..63 /r ib` previously resolved to no route
                // and produced none of the six documented flag writes. They bind
                // to the same templates as the legacy rows and land `faithful`,
                // matching their siblings. The REX.W explicit-length forms
                // (PCMPESTRI64/PCMPESTRM64 and their VEX twins) add four more
                // rows on the same terms, backed by separate `len_bits = 64`
                // template instantiations rather than aliased onto the 32-bit
                // programs — pcmpestri.pdf's "Effective Operand Size" table
                // reads their lengths from RAX/RDX, and a low-32 read of
                // `RAX = 0xFFFF_FFFF_0000_0005` would set SF where the
                // architecture resets it.
                // Then the LWP removal: `SLWPCB`, `LLWPCB`, `LWPINS`, and
                // `LWPVAL` lose their table rows entirely, so this fingerprint
                // moves for the first reason it can — four rows leaving, not a
                // relabelling. AMD shipped LWP only on Family 15h and dropped
                // it in Zen, and the retired native handler only raised an
                // opaque intrinsic over state (the LWP control block and its
                // event ring) that was never modeled. Diff verified as exactly
                // those four rows and nothing else: 1,356 -> 1,352 rows, no
                // other entry changed in any field.
                // Then the RAO-INT and SSE4a migration off the native tier.
                // Diff verified as exactly eight entries, all moving
                // `native_handler` -> `architecture_program`: AADD, AAND, AOR,
                // and AXOR go `absent`/unsupported_instruction -> `faithful`
                // (they had no handler at all, so this is new capability, not a
                // re-homing); EXTRQ and INSERTQ go `partial`/legacy_fallback ->
                // `faithful`; and MOVNTSS/MOVNTSD stay `partial` but trade the
                // placeholder legacy_fallback reason for the specific
                // missing_ordering_detail their whole MOVNT* family carries —
                // their value relation is exact and only the non-temporal
                // cache-policy hint is unmodeled. No row added or removed.
                // Then MOVNTSS/MOVNTSD becoming a structured opaque boundary
                // and CMPccXADD moving to `semantics/x86/cmpccxadd.asem`. Diff
                // verified as exactly three entries: the two non-temporal
                // scalar stores go `partial`/missing_ordering_detail ->
                // `opaque`/(opaque_primitive, missing_ordering_detail), which
                // is what admits them for lift — a plain store micro-op would
                // have carried x86's normal store ordering, which these do not
                // have; and CMPccXADD changes resolution only, keeping its
                // `partial`/missing_ordering_detail claim because its atomic
                // identity is still load/select/store. No row added or removed.
                // Then the rest of the non-temporal and direct-store family
                // joining MOVNTSS/MOVNTSD as structured opaque boundaries. Diff
                // verified as exactly eleven entries. Ten go
                // `partial`/missing_ordering_detail ->
                // `opaque`/(opaque_primitive, missing_ordering_detail): MOVNTI,
                // MOVDIRI, MOVNTPS, MOVNTPD, MOVNTDQ, MOVNTDQA, VMOVNTDQ,
                // VMOVNTPS, VMOVNTPD, VMOVNTDQA. The eleventh is MOVNTQ, and it
                // is the one that was wrong rather than merely refused: it
                // shared `plain_moves.asem`'s typed-store template and was
                // labelled `faithful`, asserting the store ordering a
                // non-temporal write does not have. `exact` 752 -> 751 is that
                // single row. No row added or removed.
                // Then the native tier emptying. Diff verified as exactly
                // eighteen entries, all `native_handler` -> `architecture_program`
                // and all landing on `opaque`: the eleven Key Locker routes, the
                // six segmentation routes, and MOVDIR64B. Five of them —
                // VERR, VERW, LFS, LSS, MOVDIR64B — were `absent`, so
                // `absent_labels` goes 5 -> 0 and no x86 row is left carrying the
                // label that means checked lifting has nothing to offer.
                // `native_handlers` goes 18 -> 0. No row added or removed.
                // Then the first MXCSR exception-status slice. Eight entries —
                // ADDSS/SD, SUBSS/SD, MULSS/SD, DIVSS/SD — narrow their reasons
                // from (missing_architectural_state, missing_flag_detail,
                // missing_fault_detail) to missing_fault_detail alone. They now
                // bind the IEEE status output of `FpBinOpEx` and accumulate it
                // into MXCSR's sticky flags, so the state and flag facets are
                // modelled; what remains is #XM delivery, which needs the mask
                // bits. They stay `partial` and no count moves — this narrows a
                // claim rather than admitting a row. Every other FP route still
                // reports all three, because `FpBinOpEx` is the only micro-op
                // with a status slot.
                // Then the packed half of the same facet. `VecFpBinOpEx` gains
                // the `status` slot the scalar `FpBinOpEx` already had, and the
                // SSE packed arithmetic binds it: ADDPS/PD, SUBPS/PD, MULPS/PD,
                // DIVPS/PD narrow from three reasons to missing_fault_detail.
                // Sixteen entries move in total — the other eight are the VEX
                // VADDPS/VSUBPS/VMULPS/VDIVPS pairs, whose *reasons* do not
                // change at all: `avx_packed_fp.asem` names its rounding source
                // but does not yet bind the status, so only the new
                // `status: None` field appears in their serialized program.
                // No count moves and no row is admitted.
                // Then the status slot reaching `FpCompare`/`VecFpCompare`, which
                // closes the last exclusion: a comparison rounds nothing, so it
                // has no `*Ex` form to move to, but an sNaN operand still raises
                // IE. The compare-and-select MIN/MAX family binds it —
                // MINSS/SD, MAXSS/SD, MINPS/PD, MAXPS/PD narrow from three
                // reasons to missing_fault_detail. 37 entries move; the other 29
                // are compare-using routes (CMPPS, COMISS, …) showing only the
                // new `status: None` field. No count moves.
                // Then the SSE3/SSE4.1 lane-special family — HADD/HSUB, ADDSUB,
                // ROUND and the DP dot products, 24 routes over 33 per-form
                // records. Every rounding-bearing operation in them now binds
                // its IEEE status and folds it into MXCSR, so each record's
                // reasons narrow from (missing_architectural_state,
                // missing_flag_detail, missing_fault_detail) to
                // missing_fault_detail alone. Verified against the JSON: those
                // 33 records differ in `fidelity` and `semantic_definition` and
                // in nothing else, no record's `label` moves, and no record is
                // added or removed. The label fingerprint covers the reason set,
                // which is why it moves without any label text changing.
                // Then the conversion families — packed, scalar, MMX, wide and
                // unsigned-dword — 50 routes over 143 per-form records. 135 of
                // those narrow from (missing_architectural_state,
                // missing_flag_detail, missing_fault_detail) to
                // missing_fault_detail alone; the other 8 change only in
                // `semantic_definition`. Those 8 are the `*SI2SD` routes, whose
                // 32-bit-source arm converts exactly through the rounding-free
                // `IntToFp`: that op has no status slot, so the coverage rule
                // still counts it as an unmodelled status even though an exact
                // conversion raises nothing. An under-claim, which is the safe
                // direction. No record's `label` moves and none is added or
                // removed.
                //
                // The same commit exempts an op whose rounding source is
                // `Embedded` from needing a status: EVEX.b static rounding
                // implies SAE, so that arm raises nothing and has no status to
                // model. Without the exemption every `{er}`-capable route would
                // sit at missing_flag_detail forever. It moves no route outside
                // these families.
                // Then the exact conversions. `FpConvert` gained a status slot —
                // rounding-free is not exception-free, since a widening
                // conversion is exact for every input and still raises Invalid
                // on an sNaN operand and Denormal on a subnormal one — and the
                // five widening routes bind and fold it. The rounding-free
                // integer-to-float form is exempted instead: it is reached only
                // when the conversion is exact, and an exact integer-to-float
                // conversion raises nothing at all. 31 more records narrow to
                // missing_fault_detail across CVTPS2PD, CVTSS2SD, VCVTPH2PS,
                // VCVTPS2PD, VCVTSS2SD and the exact integer sources
                // CVTDQ2PD, VCVTDQ2PD, VCVTUDQ2PD and the 32-bit arm of
                // CVT*SI2SD. No label moves, none added or removed.
                // Then the comparisons. `FpCmp` is the quiet vocabulary, so a bound
                // status is IE on a signalling NaN; x86's signalling predicates
                // — COMIS, and the relational arms of CMPPS/VCMPPS — add the
                // unordered mask as a second INVALID term, which widens it to
                // any NaN. All 30 records across the 16 COMIS/UCOMIS/CMP*
                // routes narrow to missing_fault_detail. No label moves, none
                // added or removed.
                //
                // Then twenty-five commits reviewed together, because CI was
                // not running to gate them one at a time. The MXCSR and
                // FP-status audit waves relabel 237 rows partial -> faithful:
                // the SSE/AVX arithmetic, conversion and comparison families
                // bind their status and their reasons narrow to
                // missing_fault_detail. The crypto boundary moves 19 AES/SHA
                // rows faithful -> opaque, their compact form now
                // explicit_opaque and expanded only under
                // `OpaqueExpansion::crypto`; VMASKMOVDQU goes the other way,
                // opaque -> faithful, as an architecture program. 24 rows are
                // added: the ten AVX-VNNI-INT8/INT16 sign variants, six
                // AVX-NE-CONVERT routes, SHA512 (3), SM3 (3) and SM4 (2). No
                // row is removed.
                //
                // Then full 32-bit (PROT32) support. 20 rows are appended in
                // `table/legacy_mode.rs`: AAA, AAS, DAA, DAS, AAM, AAD, SALC,
                // PUSHA, PUSHAD, POPA, POPAD, JCXZ, JECXZ, JRCXZ, BOUND and
                // PUSH_SREG are faithful; CALLF, JMPF, RETF and POP_SREG are
                // opaque (descriptor-load boundaries). LDS/LES/LGS gain the
                // LFS/LSS far-pointer program (opaque) and ARPL an exact one
                // (faithful). FNOP, FFREE, FENI, FDISI, FNENI and FNDISI move
                // faithful -> partial: the default route never recorded the x87
                // last-instruction pointer. FXRSTOR/FXRSTOR64 and FLDENV/FRSTOR/
                // FNSTENV/FNSAVE rows derive their label from the resolved
                // structured opaque program (FXRSTOR previously failed export
                // with a hard-coded Exact claim); their exact native routes set
                // per-form fidelity. Totals: 995 faithful, 101 partial, 300
                // opaque over 1,396 rows.
                //
                // Then closing every remaining x86 gap: 541 rows appended in ten
                // new slices (JMP/Jcc, XOP, Knights Corner, AVX512-FP16, AVX-512
                // gaps, system/misc, legacy MMX/3DNow!/EMMI, vendor PadLock/CCS/
                // Cyrix/286-386, exact x87, undocumented legacy). Every former
                // Partial row is now exact: the x87 rows through `x87_exact`, the
                // lock-capable rows through proven first-class atomic events,
                // SQRT*/STMXCSR with bound status, 3DNow! with declared choices.
                // State-image rows (FXSAVE/FXRSTOR, FNSTENV/FNSAVE/FLDENV/FRSTOR)
                // and EMMS/FEMMS move opaque -> faithful; the AVX-512
                // approximations (VRCP14/VRSQRT14/VRCP28/VRSQRT28/VEXP2) move
                // opaque -> faithful through Intel's reference code. Totals: 1,394
                // faithful, 543 opaque, 0 partial, 0 absent over 1,937 rows.
                // Then the Asem cutover: every row resolves to a generated
                // architecture program (1,925) or is refused (the 12 structured-
                // opaque BND*/MSRLIST/SAVEPREVSSP/BF16 rows); no native handler
                // remains. No label or disposition moved; the 96 exact x87 rows
                // and the state images now report their declared fixed fidelity
                // record (ArchitecturalChoice, 13 choice kinds, all facets).
                // Then the system/hint descriptor audit that landed in the
                // public release without this update. Diffed against the
                // pre-cutover export (c21cfe74): beyond the cutover's
                // fidelity records above, exactly 14 rows move and none is
                // added or removed. ENDBR32/ENDBR64 go `explicit_opaque`/opaque
                // -> `implemented`/faithful as an exact fall-through
                // (`cet_ibt.asem`; the unmodelled IBT tracker is the residual
                // missing_architectural_state). The rest keep their opaque
                // label and change only facets/reasons with their corrected
                // descriptors: PAUSE and HLT carry the descriptor of their Asem
                // program; XEND/XABORT declare the RTM abort's rollback
                // register/memory clobber; CLI/STI model their #GP privilege
                // check and drop missing_fault_detail; SYSEXIT/SYSEXITQ,
                // MCOMMIT, RDPRU, LWPINS and LWPVAL drop the flags clobber
                // their PDFs deny. Totals: 1,396 faithful, 541 opaque over
                // 1,937 rows.
                // The SIMD audit implements 42 previously opaque FP routes. Four
                // distinct control/debug-register move rows replace generic MOV:
                // the reads are faithful and the writes have guest side effects.
                // SLDT, SMSW, STR, VMREAD and VMWRITE also refine their fidelity.
                // The x86 semantics audit adds APX forms and revises existing
                // scalar, vector, and system-state contracts.
                "0b1eaceb24bfdfc8",
                // The same three rows through the decoder mapping: their nine
                // `Sldt_*` / `Str_*` / `Smsw_*` encodings relabel opaque ->
                // faithful. No decoder identity moved. (Prior accepted diffs:
                // the fix wave moved nothing here, and before that `PAUSE` was
                // reclassified as a preserved opaque instruction form.)
                // Plus the MXCSR wave, which touches exactly two decoder rows —
                // the `Stmxcsr_m32` and `VEX_Vstmxcsr_m32` encodings following
                // their route from faithful to partial. Nothing added, removed,
                // or remapped. Note what is *absent* from this diff: the new
                // EVEX COMIS/UCOMIS, VPTEST ymm and widened KORTEST/KTEST form
                // declarations move nothing here, because the generated
                // FORM_CATALOG has no consumer on the decode or lift path —
                // those are encoding-inventory fixes, not behavioural ones.
                // The four VEX PCMPxSTRx encodings *do* move here, because they
                // gained a route where they had none — the one place in this
                // wave where a decoder identity changes disposition rather than
                // just its label. The four REX.W PCMPxSTRx encodings move here
                // for the same reason: `Pcmpestri64_xmm_xmmm128_imm8` and its
                // three siblings gained a route where they previously resolved
                // to none and were refused.
                // Plus the LWP removal, which moves exactly the eight XOP
                // encodings `XOP_Slwpcb_r32/r64`, `XOP_Llwpcb_r32/r64`,
                // `XOP_Lwpins_r32/r64_rm32_imm32`, and
                // `XOP_Lwpval_r32/r64_rm32_imm32` from a `partial` route to
                // `absent`. iced still decodes them; they simply resolve to no
                // semantic candidate now, which is the honest answer rather
                // than a silent one. `catalog_entries` is unchanged at 4,936
                // and `unreachable_table_rows` stays 0.
                // Then the RAO-INT and SSE4a migration, which moves exactly
                // fourteen decoder identities: the eight `Aadd`/`Aand`/`Aor`/
                // `Axor` m32/m64 encodings gain a route where they had none,
                // and `Extrq_xmm_imm8_imm8`, `Extrq_xmm_xmm`,
                // `Insertq_xmm_xmm_imm8_imm8`, `Insertq_xmm_xmm`,
                // `Movntss_m32_xmm`, and `Movntsd_m64_xmm` change label on the
                // route they already had. Nothing added, removed, or remapped.
                // Then the MOVNTSS/MOVNTSD and CMPccXADD wave, which relabels
                // exactly thirty-four decoder identities on routes they already
                // had: `Movntss_m32_xmm` and `Movntsd_m64_xmm`, plus the
                // thirty-two `VEX_Cmp*xadd_m32/m64` encodings, whose contracts
                // become `validated` from the new ASEM form catalog instead of
                // `native_checked` from the admission descriptor. Nothing added,
                // removed, or remapped, and `LAR` takes over as the residual-
                // native exemplar the contract tests pin.
                // Then the non-temporal family, which relabels exactly
                // twenty-eight decoder identities on routes they already had:
                // the MOVNTI/MOVDIRI m32/m64 pairs, the legacy MOVNTPS/MOVNTPD/
                // MOVNTDQ/MOVNTDQA m128 forms, and the five VEX+EVEX encodings
                // each of VMOVNTDQ/VMOVNTPS/VMOVNTPD/VMOVNTDQA. Their contracts
                // become `validated` from the new `non_temporal.asem` catalog,
                // where most previously had none. Nothing added, removed, or
                // remapped.
                // Then the native tier emptying, which relabels exactly
                // forty-nine decoder identities: the LAR/LSL/VERR/VERW/LFS/LSS
                // encodings (five apiece), MOVDIR64B's three, and the eleven Key
                // Locker forms. Their contracts become `validated` from the new
                // `segmentation.asem`/`keylocker.asem`/`non_temporal.asem`
                // catalogs instead of `native_checked` from an admission
                // descriptor; no x86 contract is `native_checked` any more, which
                // `no_x86_decoder_form_still_publishes_native_admission_evidence`
                // now asserts directly.
                //
                // Then `ENTER` at the 16- and 32-bit stack sizes. Exactly two
                // decoder identities move, `Enterw_imm16_imm8` and
                // `Enterd_imm16_imm8`, from `implemented`/`faithful` to
                // `explicit_unsupported`/`absent` with reason
                // `unmodelled_stack_size`. `control_misc.asem` has always said
                // it models only the 64-bit stack size and declares only
                // `Enterq_imm16_imm8`; the catalog published all three as
                // faithful anyway, while lifting sent the other two to the same
                // program and produced 8-byte pushes through 64-bit addresses in
                // real and protected mode. This is the catalog agreeing with the
                // module. No other identity, and no contract evidence kind,
                // moves.
                //
                // `LEAVE` is the same two-identity move for the same reason —
                // `leave.asem` is written at 64 bits throughout and declares
                // only `Leaveq` — so `Leavew` and `Leaved` join them.
                //
                // Then the reverse error, in the same place. The legacy-MMX
                // disposition was keyed on profile membership — "is this an MMX
                // encoding" — rather than on whether a program exists, so the
                // 31 encodings whose `mmx` forms *are* declared were published
                // as `absent` while `sem_index` resolved them and lifting ran a
                // real program for each. Exactly those 31 move, and only those:
                // 22 to `implemented`/`partial`, 8 to `implemented`/`faithful`,
                // and `Movntq_m64_mm` to `explicit_opaque`/`opaque`, which is
                // the non-temporal store's own routing now that its fidelity is
                // evaluated instead of pre-empted. `explicit_unsupported` falls
                // 1024 → 993 and nothing is added or removed.
                //
                // Both directions of that disagreement are closed the same way:
                // `unmodelled_encoding_reason` is the only answer to "may this
                // be lifted", and the catalog publishes it rather than deriving
                // a second one.
                //
                // Then the same twenty-five commits through the decoder
                // mapping: 643 encodings partial -> faithful and 35 faithful ->
                // opaque (the audit waves and the crypto boundary); 42
                // encodings of the 24 new rows leave `no_semantic_table_mapping`
                // and 31 legacy-MMX encodings leave
                // `legacy_mmx_profile_unsupported`, 50 of them implemented and
                // 23 explicit_opaque; 31 go implemented -> explicit_unsupported
                // under the two new stated gates, 27 segment stack moves
                // (`segment_stack_slot_unmodelled`) and 4 ENTER/LEAVE stack
                // sizes (`unmodelled_stack_size`). Operand contracts move on
                // 140 encodings with the audited forms. No identity is added
                // or removed.
                //
                // Then full 32-bit support through the decoder mapping. Far
                // CALL/JMP (ptr16:xx and m16:xx, including `FF /3`, which
                // resolved to the near CALL row) map to CALLF/JMPF, RETF* to RETF,
                // segment PUSH/POP to PUSH_SREG/POP_SREG (leaving
                // `segment_stack_slot_unmodelled`; Popw_CS gets
                // `pop_cs_nonexistent`), ENTER/LEAVE w/d leave
                // `unmodelled_stack_size`, and the BCD, SALC, PUSHA/POPA, BOUND
                // and JCXZ/JECXZ/JRCXZ encodings gain rows. VEX/EVEX/XOP/MVEX
                // entries report mode16 = false (real-address-mode #UD), and
                // dominant operand widths follow the operand size for stack and
                // far-transfer encodings. No identity is added or removed.
                //
                // Then closing every remaining gap through the decoder mapping:
                // 0 partial and 0 absent encodings. Jcc/JMP leave
                // `control_flow_metadata` for semantic rows; every legacy-MMX,
                // MVEX, XOP, FP16 and vendor encoding resolves; the iced
                // pseudo-codes are `not_an_instruction` (6) and the undocumented
                // KNC slots `undocumented_reserved_encoding` (38). 4,074 encodings
                // are faithful and 818 opaque. Form contracts change with the
                // ~2,075 newly declared forms. No identity is added or removed.
                // Then the Asem cutover, which removes the always-`None`
                // native admission fields from every form contract. No
                // encoding changes route, label or disposition.
                // The same 4,936 decoder keys remain. Eight MOV encodings
                // select the new system-register rows and 80 AVX-512 encodings
                // acquire the implemented FP contracts.
                "f8ed74081a698cdf",
                // The semantics-audit fix waves, on top of the earlier IR-form
                // audit. Wave one corrected semantic bodies (HADD/HSUB lane
                // pairing, x86 MIN/MAX select form, 64-bit packed-shift
                // counts, MPSADBW 4-tap window, VPMOVUS* unsigned clamps,
                // VNNI single saturation, unordered CMP predicates, CRC32
                // flag preservation, KTEST CF polarity, VALIGN imm masking,
                // VFIXUPIMM dest input, gather fault-path merges, x87
                // TOP-relative stack access) and refined form contracts
                // (decoder-identity spellings, LOCK prefixes, mode lists,
                // CPUID feature tiers, operand classes/parents, EVEX
                // broadcast/mask declarations). Wave two finished the
                // deferrals: mode-split VZEROUPPER/VZEROALL bodies via the
                // new `long_mode` predicate, gated x87 trig commits behind
                // the range predicate, the AMD legacy-mode SYSRET program and
                // form, the `x86.cpuid` identity rename, and 96 new EVEX
                // conversion/compare form declarations. On top of all of that,
                // the SLDT/STR/SMSW fidelity change above reaches the 15
                // baseline/legacy-mode profile records for those three rows.
                // On top of that, the MXCSR audit fix wave changes 86 records
                // and adds/removes none: the 28 AVX-512 FP special mnemonics
                // (new faults/fp_status facets and reasons, MXCSR clobber), the
                // 8 legacy approximations (dropped MXCSR read), the 14
                // XSAVE/XRSTOR-family records (aggregate register effects where
                // the list had been empty, which reads as *absent* rather than
                // unknown), and VTESTPS/VTESTPD, whose raw `write flag` tail
                // became a coverage-checked `flags` block — same six flag
                // writes, canonical commit order.
                // The wave then reaches the per-form records through: the 256
                // FP routes' new `missing_fault_detail`; STMXCSR/VSTMXCSR going
                // partial and masking bits 31:16 out of the stored image
                // ("The reserved bits in the MXCSR register are stored as 0s.");
                // ROUND*/VROUND* gaining the `static if operand_imm_bit(_, 2)`
                // split so imm8[2]=1 reads MXCSR.RC as roundps.pdf specifies;
                // and the new EVEX COMIS/UCOMIS, VPTEST ymm, and widened
                // KORTEST/KTEST `modes(32, 64)` form declarations. Last, the
                // four new VEX PCMPxSTRx routes bring their own per-form
                // records, bound to the same templates as the legacy rows.
                // Finally the FP-arithmetic rounding fix: ADDPS/SUBPS/MULPS/
                // DIVPS/SQRTPS, their scalar and VEX forms, now name MXCSR as
                // their rounding source via the new `VecFpBinOpEx` micro-op
                // (rounding source, deliberately no status slot) instead of
                // reaching a rounding-free `VecFpBinOp`/`FpBinOp` that had
                // nowhere to say `MXCSR.RC`. `RoundMode::Dynamic` resolves to
                // the untagged intrinsic name, so the *emitted IR* is unchanged
                // for every dynamically-rounded encoding — only the declared
                // rounding dependency is new. No row added, removed, or
                // relabelled; the label fingerprint above does not move. On top
                // of that, the 128 FP forms that now declare the `implicit
                // "MXCSR"` read their program's rounding source already named,
                // and the four REX.W PCMPxSTRx per-form records.
                // Finally the CMOVcc migration onto `conditional_move.asem`.
                // Diff verified as exactly that: the `CMOVcc` entry's resolution
                // moves `shared_template` -> `architecture_program` (counts
                // follow: architecture_programs 1228 -> 1229, shared_templates
                // 40 -> 39), and the 80 CMOVcc records — 16 conditions at three
                // operand sizes, across the baseline and legacy-mode profiles —
                // change only `semantic_definition.body_fingerprint`, because
                // the Asem body drops the pattern's `OperandCountGe(3)` arm,
                // which is AArch64 `CSEL`'s and which x86 could never take. No
                // record added, removed, or relabelled; no fidelity, route,
                // disposition, or form-contract change, so the label
                // fingerprint above does not move.
                // Finally the scalar-GPR/opmask/stack migration onto
                // `scalar_alu.asem`, `scalar_gpr_moves.asem`,
                // `stack_push_pop.asem`, `nop_family.asem`,
                // `direct_stores.asem` (later folded into `non_temporal.asem`),
                // `opmask_transfer.asem`, and the
                // Q-width additions to `opmask_q.asem`. Diff verified as
                // exactly 39 entries moving `shared_template` ->
                // `architecture_program` — ADC, AND, BSWAP, CLDEMOTE, DEC,
                // FDISI, FENI, FNDISI, FNENI, INC, KADDQ, KANDQ, KMOVB,
                // KMOVD, KMOVQ, KMOVW, KNOTQ, KORQ, KXNORQ, KXORQ, LEA,
                // MOVDIRI, MOVNTI, MOVSX, MOVSXD, MOVZX, NEG, NOP, NOT, OR,
                // POP, PUSH, RESERVEDNOP, SBB, SETcc, SUB, TEST, XCHG, XOR —
                // with counts following (architecture_programs 1229 -> 1268,
                // shared_templates 39 -> 0, so no x86 row resolves through a
                // shared Pattern template any more). Per entry the only
                // changed fields are `resolution` and the program shape
                // (`program_ops`/`program_slots`/`resolved_program`); the
                // semantic-record universe stays at 5,542 with none added,
                // removed, or relabelled, and every fidelity claim is
                // byte-identical, so the label fingerprint above does not
                // move.
                // Finally the LWP removal. The record universe stays at 5,542:
                // the eight XOP LWP per-form records go `partial` -> `absent`
                // with their `candidate_semantic_mnemonic` becoming null, and
                // nine later records shift `candidate_semantic_index` down by
                // four because the rows ahead of them were removed. Verified
                // index-independently: exactly those eight records change, and
                // no other field of any record moves.
                // Then the RAO-INT and SSE4a migration. The record universe
                // stays at 5,542 and the change is exactly fourteen records
                // replaced in place — the same fourteen encodings listed above,
                // each keeping its identity while gaining an authored form
                // contract and its new label. Verified index-independently: no
                // record is added or removed and nothing else moves.
                // Then the MOVNTSS/MOVNTSD and CMPccXADD wave. The record
                // universe stays at 5,542 and the change is exactly thirty-four
                // records replaced in place — the same thirty-four encodings
                // above, each keeping its identity while gaining an authored
                // form contract and its new label. Verified index-independently:
                // no record added or removed and nothing else moves.
                // Then the non-temporal family. The record universe stays at
                // 5,542 and the change is exactly twenty-eight records replaced
                // in place — the same twenty-eight encodings above, each keeping
                // its identity while gaining an authored form contract and its
                // new label. `MOVNTQ` is deliberately absent from that count:
                // its single `Movntq_m64_mm` record is `absent` both before and
                // after, so only its row entry moves. Verified
                // index-independently: no record added or removed.
                // Then the native tier emptying. The record universe stays at
                // 5,542 and the change is exactly forty-nine records replaced in
                // place — the same forty-nine encodings above, each keeping its
                // identity while gaining an authored form contract and its new
                // label. Verified index-independently: no record added or removed.
                // Then the FP rounding-source completion. 100 entries change
                // and the *only* field that moves on any of them is
                // `resolved_program`: 93 arithmetic operations that reached a
                // rounding-free `FpFma`/`VecFpFma`/`FpBinOp`/`VecFpBinOp`/
                // `FpUnary` now use the `*Ex` form naming
                // `round(control_reg MXCSR)`. No row is relabelled, no count
                // moves, and neither the label nor the decoder fingerprint above
                // does either — the routes stay `partial` because the MXCSR
                // *status* and #XM half is still unmodeled. The 329 per-form
                // records that move differ in `semantic_definition.body_fingerprint`
                // and nothing else; none is added or removed. `RoundMode::Dynamic`
                // resolves to the untagged intrinsic name, so the emitted IR for
                // every dynamically-rounded encoding is unchanged and only the
                // declared dependency is new.
                // Then the first MXCSR exception-status slice: the same eight
                // scalar arithmetic routes, whose per-form records pick up the
                // narrowed reason set and the new body. Exactly eight records
                // change, none added or removed.
                // Then the packed half: forty-eight per-form records, for the
                // sixteen routes above across their profiles. None added or
                // removed.
                // Then the status slot reaching the remaining ten rounding-bearing
                // FP micro-ops — FpUnaryEx, VecFpUnaryEx, FpFmaEx, VecFpFmaEx,
                // FpConvertEx, VecFpConvertEx, FpToIntEx, VecFpToIntEx,
                // IntToFpEx, VecIntToFpEx. Nothing binds them yet, so this is a
                // pure shape change: 157 entries move and the only field that
                // moves on any of them is `resolved_program`, carrying the new
                // `status: None`. No count changes, no reason changes on any
                // route, and neither the label nor the decoder fingerprint above
                // moves either. The 474 per-form records differ in
                // `semantic_definition.body_fingerprint` and nothing else.
                // Then the compare status slot: 66 per-form records, for the
                // eight MIN/MAX routes that narrow plus the compare-using routes
                // whose program shape gains the field. None added or removed.
                // Then the QNaN correction to MIN/MAX: `FpCmp` is a quiet
                // predicate vocabulary, so the bound `olt`/`ogt` status reports
                // INVALID only for an sNaN operand, while minps.pdf lists
                // "Invalid (including QNaN source operand)". Each of the eight
                // routes gains a second `uno` comparison supplying that half.
                // Eight per-form records change in body_fingerprint; the label
                // fingerprint above does not move, because the claim was already
                // `partial`/missing_fault_detail — what changed is that it is now
                // true.
                // Then the dedup: the fourteen-line MXCSR fold became one
                // `fragment accumulate_mxcsr_status` per unit, expanded at each
                // site. The twelve arithmetic routes regenerate byte-identically.
                // The eight MIN/MAX routes do not, because a fragment cannot take
                // the extra unordered term as a parameter: the term now merges
                // into the neutral `raised` set before the expansion instead of
                // into the folded MXCSR image after it. Both are the same
                // architecturally — the fold maps bit 0 to bit 0, INVALID to IE —
                // so the eight records differ in `semantic_definition` and in
                // nothing else. Verified against the JSON: fidelity, label and
                // disposition are byte-identical on all eight, and the label and
                // decoder fingerprints above do not move.
                // The lane-special family's own record movement: the same 33
                // records, in `fidelity` and `semantic_definition` only.
                // The conversion families' own record movement: the same 143
                // records, in `fidelity` and `semantic_definition` only.
                // Then the real SAE predicate. The fold guards moved from
                // `has_embedded_rounding` to `suppresses_all_exceptions`, which
                // is the disjunction of `{sae}` and `{er}`, and the truncating
                // `{sae}` routes gained a guard they never had. 141 records
                // change in `semantic_definition` and in nothing else — no
                // fidelity, no label, none added or removed — because the
                // coverage claim was already correct and only the encodings it
                // holds for got wider.
                // The exact conversions' own record movement: 59 records, in
                // `fidelity` and `semantic_definition` only. The x87 routes are
                // in there for `semantic_definition` alone — their handwritten
                // `FpConvert`s gained the new `status: None` field.
                // The comparisons' own record movement: 30 records, in `fidelity`
                // and `semantic_definition` only.
                // Then closing the two lift defects the fuzzer found. 28 records
                // change in `semantic_definition` and nothing else — the PEXTR*
                // family now extends to its operand's own width rather than the
                // entry's `dst_width`, and RDFSBASE/RDGSBASE narrow to theirs
                // instead of writing 64 bits at a 32-bit destination. No label
                // and no fidelity moves.
                //
                // Refusing the unmodelled legacy-MMX encodings at `sem_index`
                // changes *no* decoder entry, because the catalog already
                // published every one of them as `explicit_unsupported` with
                // reason `legacy_mmx_profile_unsupported`. That is the point:
                // resolution now agrees with the disposition the catalog was
                // already reporting.
                //
                // Then the fixed-direction width casts. 67 records across 50
                // mnemonics move, in `semantic_definition.body_fingerprint` and
                // nothing else: `LEA`, `PUSH`/`POP`, `BT`/`BTC`/`BTR`/`BTS`, the
                // VSIB gathers and scatters, `EXTRACTPS` and `VPMOVZXBW` — each
                // cast a value between two widths that different prefixes select
                // independently, so no fixed `zext`/`sext`/`trunc` was correct —
                // plus the `K*` opmask family, which now widens its suffix-width
                // result back to the 64-bit mask register. No row is added or
                // removed, and no label, fidelity, disposition or form contract
                // moves; the four newly declared forms (`EXTRACTPS` and
                // `VEXTRACTPS` at `r64/m32`, `VPMOVZXBW` at `xmm` and `ymm`)
                // attach to rows that already existed.
                //
                // Then refusing `ENTER` and `LEAVE` at the stack sizes their
                // modules do not model: four identities, no row added or
                // removed. Then admitting the 31 legacy-MMX encodings whose
                // forms are declared, which the catalog had been calling
                // `absent` while they lifted; again no row added or removed.
                //
                // Then the same twenty-five commits at record grain: 643
                // partial -> faithful, 70 faithful -> opaque, 35 absent ->
                // faithful, 33 absent -> opaque, 15 absent -> partial, one
                // opaque -> faithful, and 37 faithful -> absent (31 segment
                // stack slots, 6 ENTER/LEAVE stack sizes). 790 semantic
                // definitions and 191 form contracts move with the audited
                // bodies, and 126 records change their required evidence. No
                // record is added or removed.
                //
                // Then the PCMPxSTRx Equal Ordered tail fix (79dc701), which
                // landed without this update: 12 records (PCMPESTRI/M,
                // PCMPISTRI/M, their VEX and 64-bit forms) move in
                // `semantic_definition` and nothing else.
                //
                // Then full 32-bit support at record grain: the record universe
                // stays 5,542, while the encodings of the new legacy-mode rows,
                // the segment stack moves, ENTER/LEAVE w/d, far transfers,
                // LDS/LES/LGS/ARPL and the relabelled x87 no-op rows change label,
                // semantic definition and form contract; the near CALL/RET,
                // string, CET, SYSCALL/SYSRET/SYSENTER/SYSEXIT/IRET and
                // FXSAVE/FXRSTOR bodies move in `semantic_definition`; and 153
                // corrected form `modes` move form contracts.
                //
                // Then closing every remaining gap at record grain: the record
                // universe stays 5,542; labels, semantic definitions and form
                // contracts move for every record under a newly modeled or
                // relabelled row, as summarised for the row labels above.
                // Regenerating Cyrix/PadLock/port I/O after guarded-write
                // lowering replaces unconditional read/select/write expansions
                // with WriteRegCond in RSDC and CBC/CFB/OFB. Memory privilege
                // defaults, labels and the record universe are unchanged.
                // Then the Asem cutover at record grain: the record universe
                // stays 5,542 and no label or disposition moves; 221 records
                // move in `semantic_definition` (x87, MMX/3DNow!, the state
                // images gaining a body, PAUSE and HLT).
                // Then the semantic-body changes of the public release at
                // record grain: the record universe stays 5,542 and the
                // decoder mapping is unchanged; records move in
                // `semantic_definition` with the audited bodies (among them the
                // ENDBR rows and the system descriptors above, and the
                // qword-index gathers, whose upper-lane completion clear is now
                // a trunc/zext instead of an upper-lane loop the verifier could
                // not bound on vm64y/vm64z forms, and the CVTT*2SI/USI routes,
                // which now always truncate instead of rounding by EVEX.b).
                // The register moves and revised SIMD, x87 and system programs
                // change executable definitions while preserving all 5,542 keys.
                // CPU-profile choices change only the bodies of the 14 CMPS/SCAS
                // profile records and the two FXSAVE records.
                // The PCMPxSTRx activation checks (SDM Exceptions Type 4) change
                // only `semantic_definition` of the 12 PCMPxSTRx records.
                "3c79096f8805c897",
            ),
            (
                "arm64",
                1_737,
                3_017,
                11_388,
                // #47: exact Code/shape routes for scalable and optional public
                // extensions. The original 388 row indices remain stable.
                // 1,482 rows: 396 faithful, 1,071 partial, 12 opaque, 3 absent.
                // Exact public and vendor routes retain explicit guest contracts.
                // Four adapter-owned identities augment the native catalog.
                // All checked-in concrete representatives are admitted and verify.
                // Then the AArch64 decode-alias fix wave. Diff verified against
                // HEAD's JSON; no row added, removed or relabelled by it:
                //   * register-form MVN/NEG/NEGS/CMP/CMN/TST representatives
                //     run on their base rows, so their form contracts move from
                //     those decoder mnemonics to ORN/SUB/SUBS/ADDS/ANDS (MVN and
                //     NEG keep only their vector/SVE forms and lose the base
                //     profile). NEGS, already routed to SUBS, is left with no
                //     representative and gains one `mnemonic_route` record:
                //     11,251 -> 11,252 records.
                //   * LDR/LDRSW (literal) contracts expose a memory operand
                //     instead of an address immediate.
                // The label fingerprint moved with the FPSR-cumulative-flag and
                // vector by-element/CLS fixes landed alongside: FABD, FCVT,
                // FCVT{A,M,N,P}{S,U}, FMADD/FMSUB/FNMADD/FNMSUB and FSQRT go
                // `implemented` -> `implemented_with_opaque_boundary` with
                // deterministic FP-status facets (labels and counts unchanged),
                // and MUL leaves the shared template for an architecture
                // program; the rest are program-body changes.
                // Then the Asem cutover: every live row resolves to a generated
                // architecture program (1,472); the shared-template tier is gone
                // (its 51 rows plus FCSEL now resolve to their own programs) and
                // YIELD is a `@preserve_form` program with its descriptor's
                // fidelity record. The native admission fields leave every form
                // contract. The record universe stays 11,252 with no label or
                // disposition change; 4,413 records move in
                // `semantic_definition` (program bodies re-authored in Asem and
                // the reported cache-key and element-index fixes).
                // Then YIELD's decoder representative 0xd503203f joins the
                // checked-in decoder corpus: its one decoder-mapping entry gains
                // that representative's whole-row-opaque operand contract, and
                // its one record moves from mnemonic-route grain to
                // representative grain; label, disposition, fidelity and every
                // count are unchanged.
                // The Arm 2026-09 census adds 24 names and 28 encoding identities.
                // Acquire-on-ZR, writeback overlap and compound pair transfers
                // change existing form contracts.
                // Add encoding witnesses for the corrected PACM and SME forms,
                // declare the execution hints, and resolve LSCP pair accesses.
                // Two DC ZVA witnesses retain its completed byte-store prefix.
                // Re-exporting the published census (2d160918) gives all 1,506
                // current row labels and the same 3,010 encoding identities.
                // The new SVE COMPACT witnesses add two semantic records. Only
                // COMPACT and PRFM change representative operand contracts or
                // form ordinals. All earlier representative keys remain present.
                // The 0.3.0 AArch64 guest and Apple profile wave (6dc5018), diff
                // reviewed against the v0.2.0 coverage JSON: seven Apple rows
                // (MUL53LO/HI, WKDMC/D, AT_AS1ELX, SDSB, DC_INCPA4K) add seven
                // catalog entries, seven encoding identities and 27 records.
                // CHKFEAT (GCS-enabled query) and RPRFM (explicit range
                // prefetch) narrow their opaque facets. The 26 PAC/AUT/XPAC
                // routes make the destination a conditional write (NOP for an
                // absent-feature hint). 791 records move only in
                // `semantic_definition` (re-authored bodies, scalar NEP via
                // IsMerging(FPCR())).
                "250e3a820dd7312b",
                "fbf0972d580267c9",
                // Ordinary writeback no longer requires guarded-register support.
                // Only the definitions of 35 ordered and RCpc transfer records change.
                // Then the 0.3.0 record changes listed with the label fingerprint.
                // ARM64 destination writes and indexed SME2 multiply change only
                // semantic_definition on 154 records: 70 load, 47 FP move/select
                // and pairwise-add, and 37 SME records. All 11,388 record keys,
                // decoder mappings, row labels and fidelity fields are preserved.
                "ea910479e0b03ca9",
            ),
        ];
        for (
            architecture,
            catalog_entries,
            encoding_inventory_entries,
            semantic_records,
            label_fingerprint,
            decoder_fingerprint,
            semantic_fingerprint,
        ) in expectations
            .into_iter()
            .filter(|expectation| expectation.0 == selected_architecture)
        {
            let report = coverage_for(architecture).unwrap();
            assert_eq!(
                report.label_fingerprint, label_fingerprint,
                "{architecture} row labels changed; review every fidelity/disposition diff"
            );
            assert_eq!(
                report.semantic_records.len(),
                semantic_records,
                "{architecture} semantic record universe changed"
            );
            assert_eq!(
                report.semantic_record_fingerprint, semantic_fingerprint,
                "{architecture} profile/form/revision/fidelity records changed; review the coverage JSON diff"
            );
            let decoder = report.decoder.unwrap();
            assert_eq!(
                decoder.counts.catalog_entries, catalog_entries,
                "{architecture} decoder catalog changed; review every new/removed disposition"
            );
            assert_eq!(
                decoder.counts.encoding_inventory_entries, encoding_inventory_entries,
                "{architecture} encoding inventory changed; review every new/removed identity"
            );
            assert_eq!(
                decoder.mapping_fingerprint, decoder_fingerprint,
                "{architecture} decoder mapping changed; review the coverage JSON diff"
            );
            assert!(
                decoder.unreachable_table_rows.is_empty(),
                "{architecture} has unreachable semantic rows: {:?}",
                decoder.unreachable_table_rows
            );
        }
    }

    #[test]
    fn arm64_code_inventory_does_not_override_decoded_alias_routing() {
        let report = coverage_for("arm64").expect("AArch64 coverage");
        let decoder = report.decoder.expect("AArch64 decoder coverage");
        let inventory = decoder
            .encoding_inventory
            .iter()
            .find(|entry| entry.encoding == "InsGeneral")
            .expect("InsGeneral Code identity");
        assert_eq!(inventory.canonical_mnemonic, "INS");

        let mov_route = decoder
            .entries
            .iter()
            .find(|entry| entry.decoder_mnemonic == "MOV")
            .expect("alias-resolved MOV route");
        assert_eq!(mov_route.semantic_mnemonic, Some("MOV"));
        assert!(mov_route.operand_contracts.iter().any(|contract| {
            contract.encoding.as_deref() == Some("InsGeneral")
                && contract.evidence == DecoderContractEvidence::Validated
        }));
    }

    #[test]
    fn arm64_code_inventory_and_representative_records_have_explicit_grain() {
        let report = coverage_for("arm64").unwrap();
        let decoder = report.decoder.as_ref().unwrap();
        let expected_inventory_records = decoder
            .encoding_inventory
            .iter()
            .map(|identity| identity.profiles.len())
            .sum::<usize>();
        let inventory_records = report
            .semantic_records
            .iter()
            .filter(|record| record.grain == SemanticRecordGrain::EncodingInventory)
            .collect::<Vec<_>>();
        assert_eq!(inventory_records.len(), expected_inventory_records);
        for identity in &decoder.encoding_inventory {
            for profile in &identity.profiles {
                assert!(inventory_records.iter().any(|record| {
                    record.encoding.as_deref() == Some(identity.encoding.as_str())
                        && record.profile_id == profile.get()
                }));
            }
        }

        let representative_records = report
            .semantic_records
            .iter()
            .filter(|record| record.grain == SemanticRecordGrain::RepresentativeForm)
            .collect::<Vec<_>>();
        assert!(representative_records
            .iter()
            .all(|record| record.form_identity.is_some() && record.representative.is_some()));
        let unique = representative_records
            .iter()
            .map(|record| (record.profile_id, record.form_identity.as_deref().unwrap()))
            .collect::<BTreeSet<_>>();
        assert_eq!(unique.len(), representative_records.len());
    }

    #[test]
    fn readme_does_not_embed_stale_table_counts_or_parity_claims() {
        let readme = include_str!("../../README.md");
        assert!(readme.contains(&format!(
            "Coverage schema major {}",
            super::COVERAGE_SCHEMA_MAJOR
        )));
        assert!(readme.contains("disposition completeness"));
        assert!(
            !readme.contains("-row table"),
            "README table counts must come from archsem-export"
        );
        assert!(
            !readme.contains("is at feature parity"),
            "decoder disposition coverage is not ISA feature parity"
        );
    }

    #[test]
    fn structured_opaque_rows_export_the_full_contract() {
        for architecture in ["x86", "arm64"] {
            let report = coverage_for(architecture).unwrap();
            for entry in report.entries {
                assert_eq!(
                    entry.opaque_contract.is_some(),
                    matches!(entry.resolution, ResolutionKind::StructuredOpaque),
                    "{}",
                    entry.mnemonic
                );
            }
        }
    }

    #[test]
    fn authored_opaque_programs_export_the_lossless_owned_schema() {
        let report = coverage_for("x86").unwrap();
        let cpuid = report
            .entries
            .iter()
            .find(|entry| entry.mnemonic == "CPUID")
            .expect("CPUID coverage row");
        let program = cpuid.resolved_program.expect("CPUID resolved program");
        let json = serde_json::to_string(program).unwrap();
        assert!(json.contains("OpaqueIntrinsic"));
        let owned: architectura_core::OwnedProgram = serde_json::from_str(&json).unwrap();
        assert_eq!(json, serde_json::to_string(&owned).unwrap());
    }

    #[test]
    fn resolved_architecture_programs_use_structured_opaque_micro_ops() {
        for architecture in ["x86", "arm64"] {
            let report = coverage_for(architecture).unwrap();
            for entry in report.entries {
                if let Some(program) = entry.resolved_program {
                    assert_no_legacy_intrinsic(entry.mnemonic, program.ops);
                }
            }
        }
    }
}
