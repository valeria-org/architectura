//! Offline-only import of a caller-supplied, pinned uops.info XML snapshot.
//!
//! This is a host tool, not a runtime dependency or build script. The parser
//! reads XML incrementally, validates an explicit XED-to-iced crosswalk by
//! exact symbolic `iced_x86::Code` spelling, and emits deterministic compact
//! JSON plus a separate coverage report. No code in this crate performs
//! network access.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::str;

use architectura::x86::form::{
    resolve_iced_symbolic_form, x86_form_catalog, ResolvedX86Form, X86ExecutionMode,
};
use architectura::x86::performance::{x86_microarchitecture_id, X86PerformanceDatabase};
use architectura_core::{
    AddressingPredicate, CostBound, Cycles, CyclesPerInstruction, DependencyKind, Flag,
    InstructionFormId, InstructionPerformance, LatencyEdge, MicroarchitectureId, OperandRole,
    PerformanceField, PerformanceFieldProvenance, PerformanceProvenance, PipelineUopCounts,
    ProvenanceKind, Rational, ResourceAlternative, ResourceId, ResourceUsage, ScenarioFact,
    ScenarioOperandKind, ScenarioPredicate, ThroughputCosts,
};
use quick_xml::events::{BytesStart, Event};
use quick_xml::{Reader, XmlVersion};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Generated table schema. Increment when the serialized shape changes.
pub const SCHEMA_VERSION: &str = "architectura.uops-info.v1";
/// Coverage-report schema, versioned independently from the compact tables.
pub const COVERAGE_SCHEMA_VERSION: &str = "architectura.uops-info.coverage.v1";
/// Provenance source recorded for imported data.
pub const UOPS_INFO_SOURCE: &str = "https://www.uops.info/instructions.xml";
const PROVENANCE_SCHEMA_VERSION: u32 = 1;

/// Caller-controlled paths and optional pinned dataset labels.
#[derive(Clone, Debug)]
pub struct ImportConfig {
    pub input: PathBuf,
    pub crosswalk: PathBuf,
    pub dataset_version: Option<String>,
    pub dataset_date: Option<String>,
}

impl ImportConfig {
    #[must_use]
    pub fn new(input: impl Into<PathBuf>, crosswalk: impl Into<PathBuf>) -> Self {
        Self {
            input: input.into(),
            crosswalk: crosswalk.into(),
            dataset_version: None,
            dataset_date: None,
        }
    }
}

/// Generated dataset provenance and compatibility metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetMetadata {
    pub schema_version: String,
    pub generator_version: String,
    pub source: String,
    pub input_sha256: String,
    pub dataset_version: String,
    pub dataset_date: Option<String>,
}

/// A stable target name paired with its architecture-qualified ID.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroarchitectureEntry {
    pub name: String,
    pub id: MicroarchitectureId,
}

/// Source predicate that cannot always be expressed completely in core types.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceScenarioPredicate {
    Default,
    IndexedAddressing,
    SameRegisterUnspecifiedOperands,
    /// An indexed/non-indexed source split could not be tied to one explicit
    /// iced memory operand and therefore cannot be queried safely.
    UnmappedAddressingShape,
}

/// Deduplicated scenario table entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedScenario {
    pub predicates: Vec<ScenarioPredicate>,
    pub source_predicates: Vec<SourceScenarioPredicate>,
}

/// Which XML latency attribute supplied a source edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLatencyComponent {
    General,
    AddressBase,
    AddressIndex,
    MemoryData,
    SameRegister,
}

/// Lossless operand-index edge retained alongside mapped compiler roles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLatencyEdge {
    pub start_operand: u8,
    pub target_operand: u8,
    pub component: SourceLatencyComponent,
    pub cycles: CostBound<Cycles>,
    pub upper_bound_marked: bool,
    pub upper_bound_markers: Vec<String>,
}

/// Deduplicated latency table with both source and compiler-facing views.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedLatencyTable {
    pub source_edges: Vec<SourceLatencyEdge>,
    pub mapped_edges: Vec<LatencyEdge>,
}

/// Parsed port/resource data while retaining the exact source notation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedResources {
    pub source_notation: Option<String>,
    pub usages: Vec<ResourceUsage>,
}

/// Scalar and source-specific values that do not have an honest core slot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedSourceDetails {
    pub reported_throughput: CostBound<CyclesPerInstruction>,
    pub reported_scalar_latency: CostBound<Cycles>,
    pub reported_uops: CostBound<Rational>,
    pub division_cycles: CostBound<Cycles>,
    pub raw_attributes: BTreeMap<String, String>,
}

impl Default for ImportedSourceDetails {
    fn default() -> Self {
        Self {
            reported_throughput: CostBound::Unknown,
            reported_scalar_latency: CostBound::Unknown,
            reported_uops: CostBound::Unknown,
            division_cycles: CostBound::Unknown,
            raw_attributes: BTreeMap::new(),
        }
    }
}

/// Compact record referring into deduplicated component tables.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CompactPerformanceRecord {
    pub form: InstructionFormId,
    pub form_key: String,
    pub xed_iform: String,
    pub microarchitecture: u32,
    pub scenario: u32,
    pub latency: u32,
    pub resources: u32,
    pub pipeline_uops: u32,
    pub throughput: u32,
    pub provenance: u32,
    pub source_details: u32,
}

/// Deterministic generated table set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactDataset {
    pub metadata: DatasetMetadata,
    pub microarchitectures: Vec<MicroarchitectureEntry>,
    pub scenarios: Vec<ImportedScenario>,
    pub latency_tables: Vec<ImportedLatencyTable>,
    pub resource_tables: Vec<ImportedResources>,
    pub pipeline_uop_tables: Vec<PipelineUopCounts>,
    pub throughput_tables: Vec<ThroughputCosts>,
    pub provenance_tables: Vec<Vec<PerformanceProvenance>>,
    pub source_detail_tables: Vec<ImportedSourceDetails>,
    pub records: Vec<CompactPerformanceRecord>,
}

/// A compact row intentionally omitted from the compiler-facing database.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkippedCompactRecord {
    pub record_index: usize,
    pub form: InstructionFormId,
    pub xed_iform: String,
    pub reason: CompactRecordSkipReason,
}

/// Source conditions that cannot be matched honestly by the x86 query adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompactRecordSkipReason {
    /// uops.info says only that some unspecified operand pair uses one register.
    SameRegisterUnspecifiedOperands,
    /// The source addressing variant could not be expressed over one decoded
    /// explicit memory operand.
    UnmappedAddressingShape,
}

/// Result of adapting compact imported rows to Architectura's query database.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X86PerformanceDatabaseLoad {
    pub database: X86PerformanceDatabase,
    pub skipped_records: Vec<SkippedCompactRecord>,
}

/// Convenience loader for [`CompactDataset`] backed by a compact JSON file
/// written by the offline importer. Consumers who already control the JSON
/// bytes can call [`CompactDataset::from_json_slice`] or
/// [`CompactDataset::from_json_reader`] directly and skip the file read.
pub fn load_compact_dataset_from_path(path: &Path) -> Result<CompactDataset, ImportError> {
    CompactDataset::from_json_path(path)
}

/// One-call convenience that loads a compact dataset from a JSON file, runs
/// [`CompactDataset::load_x86_performance_database`], and returns the load
/// report ready to drive the `archsem-x86` query surface.
pub fn load_x86_performance_database_from_path(
    path: &Path,
) -> Result<X86PerformanceDatabaseLoad, ImportError> {
    CompactDataset::from_json_path(path)?.load_x86_performance_database()
}

impl CompactDataset {
    /// Deserialize a compact dataset from previously written JSON bytes and
    /// verify its schema version matches this importer build.
    ///
    /// The importer bumps [`SCHEMA_VERSION`] whenever the serialized shape
    /// changes, so a dataset produced by a materially different importer must
    /// be regenerated rather than silently consumed.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, ImportError> {
        let dataset: Self = serde_json::from_slice(bytes).map_err(|error| {
            ImportError::Invalid(format!("could not deserialize compact dataset: {error}"))
        })?;
        dataset.verify_schema_version()?;
        Ok(dataset)
    }

    /// Deserialize a compact dataset from a streaming JSON reader.
    pub fn from_json_reader<R: Read>(reader: R) -> Result<Self, ImportError> {
        let dataset: Self = serde_json::from_reader(reader).map_err(|error| {
            ImportError::Invalid(format!("could not deserialize compact dataset: {error}"))
        })?;
        dataset.verify_schema_version()?;
        Ok(dataset)
    }

    /// Read a compact JSON file from disk and deserialize it.
    pub fn from_json_path(path: &Path) -> Result<Self, ImportError> {
        let file = File::open(path).map_err(|source| ImportError::Io {
            action: "open",
            path: path.to_path_buf(),
            source,
        })?;
        let reader = BufReader::new(file);
        let dataset: Self = serde_json::from_reader(reader).map_err(|error| {
            ImportError::Invalid(format!(
                "could not deserialize compact dataset {}: {error}",
                path.display()
            ))
        })?;
        dataset.verify_schema_version()?;
        Ok(dataset)
    }

    fn verify_schema_version(&self) -> Result<(), ImportError> {
        if self.metadata.schema_version != SCHEMA_VERSION {
            return Err(ImportError::Invalid(format!(
                "compact dataset schema {:?} is not the {:?} expected by this build",
                self.metadata.schema_version, SCHEMA_VERSION,
            )));
        }
        Ok(())
    }

    /// Build a validated x86 query database from the compiler-facing portions
    /// of this compact dataset.
    ///
    /// Source-only scalar fields remain in `source_detail_tables`; this adapter
    /// never guesses core meanings for them. Rows whose same-register source
    /// condition omits the operand pair are reported in `skipped_records`
    /// rather than being exposed as dangerously generic applicable rows.
    pub fn load_x86_performance_database(&self) -> Result<X86PerformanceDatabaseLoad, ImportError> {
        let mut instructions = Vec::with_capacity(self.records.len());
        let mut skipped_records = Vec::new();
        for (record_index, compact) in self.records.iter().enumerate() {
            let microarchitecture = compact_table_entry(
                &self.microarchitectures,
                compact.microarchitecture,
                "microarchitectures",
                record_index,
            )?;
            let scenario =
                compact_table_entry(&self.scenarios, compact.scenario, "scenarios", record_index)?;
            let latency = compact_table_entry(
                &self.latency_tables,
                compact.latency,
                "latency_tables",
                record_index,
            )?;
            let resources = compact_table_entry(
                &self.resource_tables,
                compact.resources,
                "resource_tables",
                record_index,
            )?;
            let pipeline_uops = compact_table_entry(
                &self.pipeline_uop_tables,
                compact.pipeline_uops,
                "pipeline_uop_tables",
                record_index,
            )?;
            let throughput = compact_table_entry(
                &self.throughput_tables,
                compact.throughput,
                "throughput_tables",
                record_index,
            )?;
            let provenance = compact_table_entry(
                &self.provenance_tables,
                compact.provenance,
                "provenance_tables",
                record_index,
            )?;
            // Validate this reference even though source-only details are not
            // copied into InstructionPerformance.
            let _source_details = compact_table_entry(
                &self.source_detail_tables,
                compact.source_details,
                "source_detail_tables",
                record_index,
            )?;

            if scenario
                .source_predicates
                .contains(&SourceScenarioPredicate::SameRegisterUnspecifiedOperands)
            {
                skipped_records.push(SkippedCompactRecord {
                    record_index,
                    form: compact.form,
                    xed_iform: compact.xed_iform.clone(),
                    reason: CompactRecordSkipReason::SameRegisterUnspecifiedOperands,
                });
                continue;
            }
            if scenario
                .source_predicates
                .contains(&SourceScenarioPredicate::UnmappedAddressingShape)
            {
                skipped_records.push(SkippedCompactRecord {
                    record_index,
                    form: compact.form,
                    xed_iform: compact.xed_iform.clone(),
                    reason: CompactRecordSkipReason::UnmappedAddressingShape,
                });
                continue;
            }
            if provenance.is_empty() {
                return Err(ImportError::Invalid(format!(
                    "compact record {record_index} references an empty provenance table"
                )));
            }

            let mut field_provenance = Vec::new();
            for index in 0..latency.mapped_edges.len() {
                field_provenance.push(PerformanceFieldProvenance {
                    field: PerformanceField::LatencyEdge(compact_field_index(
                        index,
                        "latency edge",
                    )?),
                    provenance_index: 0,
                });
            }
            for index in 0..resources.usages.len() {
                field_provenance.push(PerformanceFieldProvenance {
                    field: PerformanceField::ResourceUsage(compact_field_index(
                        index,
                        "resource usage",
                    )?),
                    provenance_index: 0,
                });
            }
            let count_fields = [
                (
                    &pipeline_uops.frontend_decoded,
                    PerformanceField::FrontendDecodedUops,
                ),
                (
                    &pipeline_uops.allocation_slots,
                    PerformanceField::AllocationSlots,
                ),
                (&pipeline_uops.retire_slots, PerformanceField::RetireSlots),
                (
                    &pipeline_uops.backend_executed,
                    PerformanceField::BackendExecutedUops,
                ),
                (
                    &pipeline_uops.legacy_decode_mite,
                    PerformanceField::LegacyDecodeMiteUops,
                ),
                (
                    &pipeline_uops.microcode_sequencer,
                    PerformanceField::MicrocodeSequencerUops,
                ),
            ];
            field_provenance.extend(count_fields.into_iter().filter_map(|(bound, field)| {
                (!bound.is_unknown()).then_some(PerformanceFieldProvenance {
                    field,
                    provenance_index: 0,
                })
            }));
            let throughput_fields = [
                (
                    &throughput.measured_loop,
                    PerformanceField::MeasuredLoopThroughput,
                ),
                (
                    &throughput.measured_unrolled,
                    PerformanceField::MeasuredUnrolledThroughput,
                ),
                (
                    &throughput.port_derived,
                    PerformanceField::PortDerivedThroughput,
                ),
            ];
            field_provenance.extend(throughput_fields.into_iter().filter_map(|(bound, field)| {
                (!bound.is_unknown()).then_some(PerformanceFieldProvenance {
                    field,
                    provenance_index: 0,
                })
            }));

            let instruction = InstructionPerformance {
                form: compact.form,
                microarchitecture: microarchitecture.id,
                applicable_when: scenario.predicates.clone(),
                latency_edges: latency.mapped_edges.clone(),
                resources: resources.usages.clone(),
                pipeline_uops: pipeline_uops.clone(),
                throughput: throughput.clone(),
                provenance: provenance.clone(),
                field_provenance,
            };
            instruction.validate().map_err(|error| {
                ImportError::Invalid(format!(
                    "compact record {record_index} cannot populate the x86 performance database: {error}"
                ))
            })?;
            instructions.push(instruction);
        }
        Ok(X86PerformanceDatabaseLoad {
            database: X86PerformanceDatabase {
                instructions,
                ..X86PerformanceDatabase::default()
            },
            skipped_records,
        })
    }
}

fn compact_table_entry<'a, T>(
    table: &'a [T],
    index: u32,
    table_name: &str,
    record_index: usize,
) -> Result<&'a T, ImportError> {
    table.get(index as usize).ok_or_else(|| {
        ImportError::Invalid(format!(
            "compact record {record_index} has out-of-range {table_name} index {index}"
        ))
    })
}

fn compact_field_index(index: usize, field: &str) -> Result<u32, ImportError> {
    u32::try_from(index)
        .map_err(|_| ImportError::Invalid(format!("too many {field} entries for u32 indexing")))
}

/// One successfully validated source-to-Architectura form join.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MatchedFormCoverage {
    pub xed_iform: String,
    pub mode: u16,
    pub iced_symbolic_code: String,
    pub architectura_form: String,
    pub generated_records: usize,
}

/// A join intentionally rejected instead of guessed.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AmbiguousMappingCoverage {
    pub xed_iform: String,
    pub mode: Option<u16>,
    pub candidates: Vec<String>,
    pub reason: String,
}

/// Deterministic mapping and field coverage report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageReport {
    pub schema_version: String,
    pub input_sha256: String,
    pub dataset_version: String,
    pub dataset_date: Option<String>,
    pub matched_forms: Vec<MatchedFormCoverage>,
    pub ambiguous_mappings: Vec<AmbiguousMappingCoverage>,
    pub unmatched_architectura_forms: Vec<String>,
    pub unmatched_uops_forms: Vec<String>,
    pub unsupported_fields_or_predicates: Vec<String>,
}

impl CoverageReport {
    /// Deserialize a coverage report from JSON bytes and verify its schema
    /// version matches this importer build.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, ImportError> {
        let report: Self = serde_json::from_slice(bytes).map_err(|error| {
            ImportError::Invalid(format!("could not deserialize coverage report: {error}"))
        })?;
        report.verify_schema_version()?;
        Ok(report)
    }

    /// Deserialize a coverage report from a streaming JSON reader.
    pub fn from_json_reader<R: Read>(reader: R) -> Result<Self, ImportError> {
        let report: Self = serde_json::from_reader(reader).map_err(|error| {
            ImportError::Invalid(format!("could not deserialize coverage report: {error}"))
        })?;
        report.verify_schema_version()?;
        Ok(report)
    }

    /// Read a coverage report from a JSON file.
    pub fn from_json_path(path: &Path) -> Result<Self, ImportError> {
        let file = File::open(path).map_err(|source| ImportError::Io {
            action: "open",
            path: path.to_path_buf(),
            source,
        })?;
        let reader = BufReader::new(file);
        let report: Self = serde_json::from_reader(reader).map_err(|error| {
            ImportError::Invalid(format!(
                "could not deserialize coverage report {}: {error}",
                path.display()
            ))
        })?;
        report.verify_schema_version()?;
        Ok(report)
    }

    fn verify_schema_version(&self) -> Result<(), ImportError> {
        if self.schema_version != COVERAGE_SCHEMA_VERSION {
            return Err(ImportError::Invalid(format!(
                "coverage report schema {:?} is not the {:?} expected by this build",
                self.schema_version, COVERAGE_SCHEMA_VERSION,
            )));
        }
        Ok(())
    }
}

/// In-memory and byte-exact results of one generation pass.
#[derive(Clone, Debug)]
pub struct ImportArtifacts {
    pub dataset: CompactDataset,
    pub coverage: CoverageReport,
    pub dataset_json: Vec<u8>,
    pub coverage_json: Vec<u8>,
}

/// Import or validation failure.
#[derive(Debug)]
pub enum ImportError {
    Io {
        action: &'static str,
        path: PathBuf,
        source: io::Error,
    },
    Invalid(String),
}

impl fmt::Display for ImportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                action,
                path,
                source,
            } => write!(formatter, "could not {action} {}: {source}", path.display()),
            Self::Invalid(reason) => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for ImportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Invalid(_) => None,
        }
    }
}

/// Stream a pinned local snapshot and generate deterministic JSON artifacts.
pub fn generate(config: &ImportConfig) -> Result<ImportArtifacts, ImportError> {
    let input_sha256 = sha256_file(&config.input)?;
    let crosswalk = CrosswalkAnalysis::load(&config.crosswalk)?;
    let parsed = parse_xml(config, &crosswalk, &input_sha256)?;
    let dataset_json = serde_json::to_vec(&parsed.dataset)
        .map_err(|error| ImportError::Invalid(format!("could not serialize dataset: {error}")))?;
    let coverage_json = serde_json::to_vec(&parsed.coverage)
        .map_err(|error| ImportError::Invalid(format!("could not serialize coverage: {error}")))?;
    Ok(ImportArtifacts {
        dataset: parsed.dataset,
        coverage: parsed.coverage,
        dataset_json,
        coverage_json,
    })
}

/// Write already-generated bytes to explicitly supplied output paths.
pub fn write_artifacts(
    artifacts: &ImportArtifacts,
    output: &Path,
    coverage: &Path,
) -> Result<(), ImportError> {
    write_file(output, &artifacts.dataset_json)?;
    write_file(coverage, &artifacts.coverage_json)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), ImportError> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(|source| ImportError::Io {
            action: "create output directory for",
            path: parent.to_path_buf(),
            source,
        })?;
    }
    fs::write(path, bytes).map_err(|source| ImportError::Io {
        action: "write",
        path: path.to_path_buf(),
        source,
    })
}

fn sha256_file(path: &Path) -> Result<String, ImportError> {
    let mut file = File::open(path).map_err(|source| ImportError::Io {
        action: "open",
        path: path.to_path_buf(),
        source,
    })?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(|source| ImportError::Io {
            action: "hash",
            path: path.to_path_buf(),
            source,
        })?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

struct ParsedArtifacts {
    dataset: CompactDataset,
    coverage: CoverageReport,
}

#[derive(Clone, Debug)]
struct ValidatedMapping {
    xed_iform: String,
    resolved: ResolvedX86Form,
}

struct CrosswalkAnalysis {
    usable: BTreeMap<String, Vec<ValidatedMapping>>,
    ambiguous: Vec<AmbiguousMappingCoverage>,
    catalog_keys: Vec<String>,
}

#[derive(Clone, Debug)]
struct CsvCrosswalkRow {
    line: usize,
    xed_iform: String,
    iced_code: String,
    mode: String,
}

impl CrosswalkAnalysis {
    fn load(path: &Path) -> Result<Self, ImportError> {
        let source = fs::read_to_string(path).map_err(|source| ImportError::Io {
            action: "read",
            path: path.to_path_buf(),
            source,
        })?;
        let rows = parse_crosswalk_csv(&source)?;
        let catalog = x86_form_catalog().map_err(|error| {
            ImportError::Invalid(format!("could not audit the x86 form catalog: {error}"))
        })?;
        let mut catalog_keys = catalog
            .iter()
            .map(|form| form.key.to_string())
            .collect::<Vec<_>>();
        catalog_keys.sort();

        let mut groups = BTreeMap::<(String, String), Vec<CsvCrosswalkRow>>::new();
        for row in rows {
            groups
                .entry((row.xed_iform.clone(), row.mode.clone()))
                .or_default()
                .push(row);
        }

        let mut usable = BTreeMap::<String, Vec<ValidatedMapping>>::new();
        let mut ambiguous = Vec::new();
        for ((xed_iform, mode_text), group) in groups {
            let mode = parse_mode(&mode_text);
            let candidates = group
                .iter()
                .map(|row| format!("line {}: {} (mode {})", row.line, row.iced_code, row.mode))
                .collect::<Vec<_>>();
            if group.len() != 1 {
                ambiguous.push(AmbiguousMappingCoverage {
                    xed_iform,
                    mode: mode.map(X86ExecutionMode::bits),
                    candidates,
                    reason: "duplicate or conflicting crosswalk rows for one XED iform and mode"
                        .to_string(),
                });
                continue;
            }
            let Some(mode) = mode else {
                ambiguous.push(AmbiguousMappingCoverage {
                    xed_iform,
                    mode: None,
                    candidates,
                    reason: "mode must be exactly 16, 32, or 64".to_string(),
                });
                continue;
            };
            let row = &group[0];
            match resolve_iced_symbolic_form(&row.iced_code, mode) {
                Ok(resolved) => {
                    usable
                        .entry(xed_iform.clone())
                        .or_default()
                        .push(ValidatedMapping {
                            xed_iform,
                            resolved,
                        })
                }
                Err(error) => ambiguous.push(AmbiguousMappingCoverage {
                    xed_iform,
                    mode: Some(mode.bits()),
                    candidates,
                    reason: format!("exact iced Code validation failed: {error}"),
                }),
            }
        }
        for mappings in usable.values_mut() {
            mappings
                .sort_by(|left, right| left.resolved.key.as_str().cmp(right.resolved.key.as_str()));
        }
        ambiguous.sort();
        Ok(Self {
            usable,
            ambiguous,
            catalog_keys,
        })
    }
}

fn parse_mode(value: &str) -> Option<X86ExecutionMode> {
    match value.trim() {
        "16" => Some(X86ExecutionMode::Mode16),
        "32" => Some(X86ExecutionMode::Mode32),
        "64" => Some(X86ExecutionMode::Mode64),
        _ => None,
    }
}

fn parse_crosswalk_csv(source: &str) -> Result<Vec<CsvCrosswalkRow>, ImportError> {
    let records = parse_csv(source)?;
    let Some(header) = records.first() else {
        return Err(ImportError::Invalid("crosswalk CSV is empty".to_string()));
    };
    let normalized_header = header
        .iter()
        .enumerate()
        .map(|(index, name)| {
            if index == 0 {
                name.trim_start_matches('\u{feff}').trim()
            } else {
                name.trim()
            }
        })
        .collect::<Vec<_>>();
    if normalized_header != ["xed_iform", "iced_code", "mode"] {
        return Err(ImportError::Invalid(
            "crosswalk CSV header must contain exactly xed_iform,iced_code,mode in that order"
                .to_string(),
        ));
    }
    let mut positions = BTreeMap::new();
    for (index, name) in header.iter().enumerate() {
        positions.insert(name.trim_start_matches('\u{feff}').trim(), index);
    }
    let required = ["xed_iform", "iced_code", "mode"];
    for name in required {
        if !positions.contains_key(name) {
            return Err(ImportError::Invalid(format!(
                "crosswalk CSV is missing required column {name:?}"
            )));
        }
    }
    let mut rows = Vec::new();
    for (record_index, record) in records.iter().enumerate().skip(1) {
        if record.iter().all(|field| field.trim().is_empty()) {
            continue;
        }
        if record.len() != 3 {
            return Err(ImportError::Invalid(format!(
                "crosswalk line {} must contain exactly three columns",
                record_index + 1
            )));
        }
        let field = |name: &str| -> Result<String, ImportError> {
            let index = positions[name];
            record
                .get(index)
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    ImportError::Invalid(format!(
                        "crosswalk line {} has no {name}",
                        record_index + 1
                    ))
                })
        };
        rows.push(CsvCrosswalkRow {
            line: record_index + 1,
            xed_iform: field("xed_iform")?,
            iced_code: field("iced_code")?,
            mode: field("mode")?,
        });
    }
    Ok(rows)
}

/// Small RFC-4180 reader used to keep the host tool's dependency surface low.
fn parse_csv(source: &str) -> Result<Vec<Vec<String>>, ImportError> {
    let mut records = Vec::new();
    let mut record = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = source.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                field.push('"');
            }
            '"' => quoted = !quoted,
            ',' if !quoted => record.push(std::mem::take(&mut field)),
            '\n' if !quoted => {
                if field.ends_with('\r') {
                    field.pop();
                }
                record.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut record));
            }
            character => field.push(character),
        }
    }
    if quoted {
        return Err(ImportError::Invalid(
            "crosswalk CSV ends inside a quoted field".to_string(),
        ));
    }
    if !field.is_empty() || !record.is_empty() {
        record.push(field);
        records.push(record);
    }
    Ok(records)
}

#[derive(Clone, Debug, Serialize)]
struct RawOperand {
    index: u8,
    kind: String,
    width: Option<u16>,
    read: bool,
    written: bool,
    implicit: bool,
    suppressed: bool,
    opmask: bool,
    flags: BTreeMap<String, String>,
}

impl RawOperand {
    fn from_attributes(attributes: &BTreeMap<String, String>) -> Result<Self, ImportError> {
        let index = required_u8(attributes, "idx", "operand")?;
        let kind = attributes
            .get("type")
            .cloned()
            .ok_or_else(|| ImportError::Invalid("operand has no type".to_string()))?;
        let width = attributes
            .get("width")
            .map(|value| value.parse::<u16>())
            .transpose()
            .map_err(|error| ImportError::Invalid(format!("invalid operand width: {error}")))?;
        let flags = attributes
            .iter()
            .filter(|(name, _)| name.starts_with("flag_"))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        Ok(Self {
            index,
            kind,
            width,
            read: truthy(attributes.get("r")),
            written: truthy(attributes.get("w")),
            implicit: truthy(attributes.get("implicit")),
            suppressed: truthy(attributes.get("suppressed")),
            opmask: truthy(attributes.get("opmask")),
            flags,
        })
    }

    fn is_iced_explicit(&self) -> bool {
        !self.implicit && !self.suppressed && !self.opmask && self.kind != "flags"
    }
}

#[derive(Clone, Debug)]
struct InstructionContext {
    xed_iform: String,
    attributes: BTreeMap<String, String>,
    operands: Vec<RawOperand>,
}

impl InstructionContext {
    fn new(attributes: BTreeMap<String, String>) -> Result<Self, ImportError> {
        let xed_iform = attributes
            .get("iform")
            .cloned()
            .ok_or_else(|| ImportError::Invalid("instruction has no iform".to_string()))?;
        Ok(Self {
            xed_iform,
            attributes,
            operands: Vec::new(),
        })
    }

    fn fingerprint(&self) -> Result<String, ImportError> {
        let attributes = self
            .attributes
            .iter()
            .filter(|(name, _)| !matches!(name.as_str(), "url" | "url-ref" | "summary"))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect::<BTreeMap<_, _>>();
        serde_json::to_string(&(attributes, &self.operands)).map_err(|error| {
            ImportError::Invalid(format!("could not fingerprint XML instruction: {error}"))
        })
    }

    fn label(&self) -> String {
        self.attributes
            .get("string")
            .cloned()
            .unwrap_or_else(|| self.xed_iform.clone())
    }

    /// XED indices include suppressed flags and decorator operands. iced's
    /// `op_count()` does not, so every compiler-facing role/predicate must use
    /// this normalized, explicit-only order.
    fn normalized_explicit_operands(&self) -> Vec<(u8, &RawOperand)> {
        let mut operands = self
            .operands
            .iter()
            .filter(|operand| operand.is_iced_explicit())
            .collect::<Vec<_>>();
        operands.sort_by_key(|operand| operand.index);
        operands
            .into_iter()
            .enumerate()
            .filter_map(|(index, operand)| u8::try_from(index).ok().map(|index| (index, operand)))
            .collect()
    }

    fn normalized_explicit_index(&self, source_index: u8) -> Option<u8> {
        self.normalized_explicit_operands()
            .into_iter()
            .find_map(|(index, operand)| (operand.index == source_index).then_some(index))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SourceRecordKind {
    Measurement,
    Documentation,
    Iaca,
}

impl SourceRecordKind {
    fn provenance_kind(self) -> ProvenanceKind {
        match self {
            Self::Measurement => ProvenanceKind::Measured,
            Self::Documentation => ProvenanceKind::Documented,
            Self::Iaca => ProvenanceKind::ToolDerived,
        }
    }

    fn source_name(self) -> &'static str {
        match self {
            Self::Measurement => "uops.info measurement",
            Self::Documentation => "uops.info imported documentation",
            Self::Iaca => "Intel IACA via uops.info",
        }
    }
}

#[derive(Clone, Debug)]
struct RawRecord {
    kind: SourceRecordKind,
    attributes: BTreeMap<String, String>,
    latencies: Vec<BTreeMap<String, String>>,
}

impl RawRecord {
    fn new(kind: SourceRecordKind, attributes: BTreeMap<String, String>) -> Self {
        Self {
            kind,
            attributes,
            latencies: Vec::new(),
        }
    }
}

fn parse_xml(
    config: &ImportConfig,
    crosswalk: &CrosswalkAnalysis,
    input_sha256: &str,
) -> Result<ParsedArtifacts, ImportError> {
    let file = File::open(&config.input).map_err(|source| ImportError::Io {
        action: "open",
        path: config.input.clone(),
        source,
    })?;
    let mut reader = Reader::from_reader(BufReader::new(file));
    reader.config_mut().trim_text(true);
    let mut buffer = Vec::new();
    let mut root_date = None;
    let mut instruction: Option<InstructionContext> = None;
    let mut architecture: Option<String> = None;
    let mut measurement: Option<RawRecord> = None;
    let mut collector = Collector::new(crosswalk);

    loop {
        let event = reader.read_event_into(&mut buffer).map_err(|error| {
            ImportError::Invalid(format!(
                "XML parse error at byte {}: {error}",
                reader.buffer_position()
            ))
        })?;
        match event {
            Event::Start(start) => {
                let attributes = xml_attributes(&reader, &start)?;
                match start.name().as_ref() {
                    b"root" => {
                        collector.observe_attributes("root", &attributes);
                        root_date = attributes.get("date").cloned();
                    }
                    b"extension" => {
                        collector.observe_attributes("extension", &attributes);
                    }
                    b"instruction" => {
                        collector.observe_attributes("instruction", &attributes);
                        instruction = Some(InstructionContext::new(attributes)?);
                    }
                    b"operand" => {
                        collector.observe_attributes("operand", &attributes);
                        if let Some(instruction) = instruction.as_mut() {
                            instruction
                                .operands
                                .push(RawOperand::from_attributes(&attributes)?);
                        }
                    }
                    b"architecture" => {
                        collector.observe_attributes("architecture", &attributes);
                        architecture = attributes.get("name").cloned();
                    }
                    b"measurement" => {
                        collector.observe_attributes("measurement", &attributes);
                        measurement =
                            Some(RawRecord::new(SourceRecordKind::Measurement, attributes));
                    }
                    b"latency" => {
                        collector.observe_attributes("latency", &attributes);
                        if let Some(measurement) = measurement.as_mut() {
                            measurement.latencies.push(attributes);
                        }
                    }
                    b"doc" => {
                        collector.observe_attributes("doc", &attributes);
                        emit_raw_record(
                            &mut collector,
                            instruction.as_ref(),
                            architecture.as_deref(),
                            RawRecord::new(SourceRecordKind::Documentation, attributes),
                        )?;
                    }
                    b"IACA" => {
                        collector.observe_attributes("IACA", &attributes);
                        emit_raw_record(
                            &mut collector,
                            instruction.as_ref(),
                            architecture.as_deref(),
                            RawRecord::new(SourceRecordKind::Iaca, attributes),
                        )?;
                    }
                    _ => collector.observe_unknown_tag(start.name().as_ref()),
                }
            }
            Event::Empty(start) => {
                let attributes = xml_attributes(&reader, &start)?;
                match start.name().as_ref() {
                    b"extension" => {
                        collector.observe_attributes("extension", &attributes);
                    }
                    b"instruction" => {
                        collector.observe_attributes("instruction", &attributes);
                        let instruction = InstructionContext::new(attributes)?;
                        collector.finish_instruction(&instruction)?;
                    }
                    b"operand" => {
                        collector.observe_attributes("operand", &attributes);
                        if let Some(instruction) = instruction.as_mut() {
                            instruction
                                .operands
                                .push(RawOperand::from_attributes(&attributes)?);
                        }
                    }
                    b"measurement" => {
                        collector.observe_attributes("measurement", &attributes);
                        emit_raw_record(
                            &mut collector,
                            instruction.as_ref(),
                            architecture.as_deref(),
                            RawRecord::new(SourceRecordKind::Measurement, attributes),
                        )?;
                    }
                    b"latency" => {
                        collector.observe_attributes("latency", &attributes);
                        if let Some(measurement) = measurement.as_mut() {
                            measurement.latencies.push(attributes);
                        }
                    }
                    b"doc" => {
                        collector.observe_attributes("doc", &attributes);
                        emit_raw_record(
                            &mut collector,
                            instruction.as_ref(),
                            architecture.as_deref(),
                            RawRecord::new(SourceRecordKind::Documentation, attributes),
                        )?;
                    }
                    b"IACA" => {
                        collector.observe_attributes("IACA", &attributes);
                        emit_raw_record(
                            &mut collector,
                            instruction.as_ref(),
                            architecture.as_deref(),
                            RawRecord::new(SourceRecordKind::Iaca, attributes),
                        )?;
                    }
                    _ => collector.observe_unknown_tag(start.name().as_ref()),
                }
            }
            Event::End(end) => match end.name().as_ref() {
                b"measurement" => {
                    if let Some(measurement) = measurement.take() {
                        emit_raw_record(
                            &mut collector,
                            instruction.as_ref(),
                            architecture.as_deref(),
                            measurement,
                        )?;
                    }
                }
                b"architecture" => architecture = None,
                b"instruction" => {
                    if let Some(instruction) = instruction.take() {
                        collector.finish_instruction(&instruction)?;
                    }
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
        buffer.clear();
    }

    let dataset_date = config.dataset_date.clone().or(root_date);
    let dataset_version = config
        .dataset_version
        .clone()
        .or_else(|| dataset_date.clone())
        .unwrap_or_else(|| "unknown".to_string());
    let metadata = DatasetMetadata {
        schema_version: SCHEMA_VERSION.to_string(),
        generator_version: env!("CARGO_PKG_VERSION").to_string(),
        source: UOPS_INFO_SOURCE.to_string(),
        input_sha256: input_sha256.to_string(),
        dataset_version,
        dataset_date,
    };
    collector.finish(metadata)
}

fn emit_raw_record(
    collector: &mut Collector<'_>,
    instruction: Option<&InstructionContext>,
    architecture: Option<&str>,
    record: RawRecord,
) -> Result<(), ImportError> {
    let Some(instruction) = instruction else {
        return Err(ImportError::Invalid(
            "performance record appears outside an instruction".to_string(),
        ));
    };
    let Some(architecture) = architecture else {
        return Err(ImportError::Invalid(format!(
            "performance record for {} appears outside an architecture",
            instruction.xed_iform
        )));
    };
    collector.emit_record(instruction, architecture, &record)
}

fn xml_attributes<R: BufRead>(
    reader: &Reader<R>,
    start: &BytesStart<'_>,
) -> Result<BTreeMap<String, String>, ImportError> {
    let mut result = BTreeMap::new();
    for attribute in start.attributes() {
        let attribute = attribute
            .map_err(|error| ImportError::Invalid(format!("invalid XML attribute: {error}")))?;
        let name = str::from_utf8(attribute.key.as_ref())
            .map_err(|error| ImportError::Invalid(format!("non-UTF-8 XML attribute: {error}")))?
            .to_string();
        let value = attribute
            .decoded_and_normalized_value(XmlVersion::Implicit1_0, reader.decoder())
            .map_err(|error| {
                ImportError::Invalid(format!("invalid XML attribute value for {name}: {error}"))
            })?
            .into_owned();
        if result.insert(name.clone(), value).is_some() {
            return Err(ImportError::Invalid(format!(
                "duplicate XML attribute {name:?}"
            )));
        }
    }
    Ok(result)
}

fn required_u8(
    attributes: &BTreeMap<String, String>,
    name: &str,
    context: &str,
) -> Result<u8, ImportError> {
    attributes
        .get(name)
        .ok_or_else(|| ImportError::Invalid(format!("{context} has no {name}")))?
        .parse::<u8>()
        .map_err(|error| ImportError::Invalid(format!("invalid {context} {name}: {error}")))
}

fn truthy(value: Option<&String>) -> bool {
    value.is_some_and(|value| matches!(value.as_str(), "1" | "true" | "yes" | "r" | "w"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScenarioVariant {
    Base,
    Indexed,
    SameRegister,
}

#[derive(Clone, Debug)]
struct PendingRecord {
    form: InstructionFormId,
    form_key: String,
    iced_symbolic_code: String,
    mode: u16,
    xed_iform: String,
    source_variant: String,
    source_variant_label: String,
    source_kind: SourceRecordKind,
    microarchitecture: String,
    scenario: String,
    latency: String,
    resources: String,
    pipeline_uops: String,
    throughput: String,
    provenance: String,
    source_details: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct VariantScenarioKey {
    xed_iform: String,
    mode: u16,
    form_key: String,
    microarchitecture: String,
    source_kind: SourceRecordKind,
    scenario: String,
}

struct InternTable<T> {
    values: BTreeMap<String, T>,
}

impl<T> Default for InternTable<T> {
    fn default() -> Self {
        Self {
            values: BTreeMap::new(),
        }
    }
}

impl<T> InternTable<T>
where
    T: Serialize,
{
    fn intern(&mut self, value: T) -> Result<String, ImportError> {
        let key = serde_json::to_string(&value).map_err(|error| {
            ImportError::Invalid(format!(
                "could not canonicalize generated table entry: {error}"
            ))
        })?;
        self.values.entry(key.clone()).or_insert(value);
        Ok(key)
    }

    fn finish_used(
        self,
        used: &BTreeSet<String>,
    ) -> Result<(Vec<T>, BTreeMap<String, u32>), ImportError> {
        let mut values = Vec::with_capacity(used.len());
        let mut indices = BTreeMap::new();
        for key in used {
            let value = self.values.get(key).ok_or_else(|| {
                ImportError::Invalid("internal generated-table key was lost".to_string())
            })?;
            let index = u32::try_from(indices.len()).map_err(|_| {
                ImportError::Invalid("generated table has more than u32::MAX entries".to_string())
            })?;
            // Move is not available through a shared lookup, so remove below.
            indices.insert(key.clone(), index);
            let _ = value;
        }
        let mut owned = self.values;
        for key in used {
            values.push(owned.remove(key).expect("validated interner key exists"));
        }
        Ok((values, indices))
    }
}

struct Collector<'a> {
    crosswalk: &'a CrosswalkAnalysis,
    observed_uops_forms: BTreeSet<String>,
    variants: BTreeMap<String, BTreeMap<String, String>>,
    unsupported: BTreeSet<String>,
    pending: Vec<PendingRecord>,
    scenarios: InternTable<ImportedScenario>,
    latencies: InternTable<ImportedLatencyTable>,
    resources: InternTable<ImportedResources>,
    pipeline_uops: InternTable<PipelineUopCounts>,
    throughputs: InternTable<ThroughputCosts>,
    provenances: InternTable<Vec<PerformanceProvenance>>,
    source_details: InternTable<ImportedSourceDetails>,
}

impl<'a> Collector<'a> {
    fn new(crosswalk: &'a CrosswalkAnalysis) -> Self {
        Self {
            crosswalk,
            observed_uops_forms: BTreeSet::new(),
            variants: BTreeMap::new(),
            unsupported: BTreeSet::new(),
            pending: Vec::new(),
            scenarios: InternTable::default(),
            latencies: InternTable::default(),
            resources: InternTable::default(),
            pipeline_uops: InternTable::default(),
            throughputs: InternTable::default(),
            provenances: InternTable::default(),
            source_details: InternTable::default(),
        }
    }

    fn observe_unknown_tag(&mut self, name: &[u8]) {
        self.unsupported
            .insert(format!("xml element <{}>", String::from_utf8_lossy(name)));
    }

    fn observe_attributes(&mut self, tag: &str, attributes: &BTreeMap<String, String>) {
        for name in attributes.keys() {
            let unsupported = match tag {
                "measurement" => {
                    if name == "macro_fusible" {
                        Some("measurement@macro_fusible (preserved raw; no relational fusion rule generated)")
                    } else if name.starts_with("available_simple_decoders")
                        || name.starts_with("complex_decoder")
                    {
                        Some("measurement decoder-availability fields (preserved raw)")
                    } else if measurement_attribute_supported(name) {
                        None
                    } else {
                        Some("unknown measurement attribute")
                    }
                }
                "latency" if !latency_attribute_supported(name) => {
                    Some("unknown latency attribute")
                }
                "doc" if !matches!(name.as_str(), "TP" | "latency" | "ports" | "uops") => {
                    Some("unknown documentation attribute")
                }
                "IACA" => {
                    if name == "fusion_occurred" {
                        Some("IACA@fusion_occurred (preserved raw; no relational fusion rule generated)")
                    } else if name == "TP_no_interiteration" {
                        Some("IACA@TP_no_interiteration (preserved raw)")
                    } else if iaca_attribute_supported(name) {
                        None
                    } else {
                        Some("unknown IACA attribute")
                    }
                }
                "instruction" => {
                    if matches!(
                        name.as_str(),
                        "iform" | "mask" | "zeroing" | "bcast" | "sae" | "roundc"
                    ) {
                        None
                    } else if name == "prefix" {
                        Some("instruction prefix predicate is not mapped to decoded semantic-prefix facts")
                    } else {
                        Some("instruction attribute is source metadata or an unrepresented predicate")
                    }
                }
                "operand" => {
                    if name.starts_with("flag_") {
                        flag_from_xml(name).is_none().then_some(
                            "operand flag outside archsem-core individual-flag vocabulary",
                        )
                    } else if matches!(
                        name.as_str(),
                        "idx" | "type" | "width" | "r" | "w" | "implicit" | "suppressed"
                    ) {
                        None
                    } else if name == "opmask" {
                        Some("opmask decorator operand is excluded from iced explicit-operand numbering; no concrete mask predicate is inferred")
                    } else if matches!(name.as_str(), "fixed" | "value") {
                        Some("fixed/value operand predicate is retained only by the XML variant fingerprint")
                    } else {
                        Some("operand attribute is source metadata or an unrepresented predicate")
                    }
                }
                _ => None,
            };
            if let Some(reason) = unsupported {
                self.unsupported.insert(format!("{tag}@{name}: {reason}"));
            }
        }
    }

    fn finish_instruction(&mut self, instruction: &InstructionContext) -> Result<(), ImportError> {
        self.observed_uops_forms
            .insert(instruction.xed_iform.clone());
        self.variants
            .entry(instruction.xed_iform.clone())
            .or_default()
            .entry(instruction.fingerprint()?)
            .or_insert_with(|| instruction.label());
        Ok(())
    }

    fn emit_record(
        &mut self,
        instruction: &InstructionContext,
        architecture: &str,
        record: &RawRecord,
    ) -> Result<(), ImportError> {
        let Some(mappings) = self.crosswalk.usable.get(&instruction.xed_iform) else {
            return Ok(());
        };
        let source_variant = instruction.fingerprint()?;
        let source_variant_label = instruction.label();
        for mapping in mappings {
            for variant in scenario_variants(record) {
                if variant == ScenarioVariant::SameRegister {
                    self.unsupported.insert(
                        "same-register source predicate does not identify the operand pair"
                            .to_string(),
                    );
                }
                let scenario = build_scenario(
                    instruction,
                    &mapping.resolved,
                    record,
                    variant,
                    &mut self.unsupported,
                );
                let latency =
                    build_latency_table(instruction, record, variant, &mut self.unsupported)?;
                let resources = build_resources(record, variant, &mut self.unsupported)?;
                let pipeline_uops = build_pipeline_uops(record, variant, &mut self.unsupported)?;
                let throughput = build_throughput(record, variant, &mut self.unsupported)?;
                let provenance = build_provenance_placeholder(instruction, architecture, record);
                let source_details = build_source_details(record, variant, &mut self.unsupported)?;
                self.pending.push(PendingRecord {
                    form: mapping.resolved.id.instruction_form_id(),
                    form_key: mapping.resolved.key.to_string(),
                    iced_symbolic_code: mapping.resolved.iced_symbolic_code.clone(),
                    mode: mapping.resolved.mode.bits(),
                    xed_iform: mapping.xed_iform.clone(),
                    source_variant: source_variant.clone(),
                    source_variant_label: source_variant_label.clone(),
                    source_kind: record.kind,
                    microarchitecture: architecture.to_string(),
                    scenario: self.scenarios.intern(scenario)?,
                    latency: self.latencies.intern(latency)?,
                    resources: self.resources.intern(resources)?,
                    pipeline_uops: self.pipeline_uops.intern(pipeline_uops)?,
                    throughput: self.throughputs.intern(throughput)?,
                    provenance: self.provenances.intern(provenance)?,
                    source_details: self.source_details.intern(source_details)?,
                });
            }
        }
        Ok(())
    }

    fn finish(mut self, metadata: DatasetMetadata) -> Result<ParsedArtifacts, ImportError> {
        let mut ambiguous = self.crosswalk.ambiguous.clone();
        let mut variant_groups =
            BTreeMap::<VariantScenarioKey, BTreeMap<String, (String, BTreeSet<String>)>>::new();
        for pending in &self.pending {
            if self
                .variants
                .get(&pending.xed_iform)
                .is_none_or(|variants| variants.len() < 2)
            {
                continue;
            }
            let key = VariantScenarioKey {
                xed_iform: pending.xed_iform.clone(),
                mode: pending.mode,
                form_key: pending.form_key.clone(),
                microarchitecture: pending.microarchitecture.clone(),
                source_kind: pending.source_kind,
                scenario: pending.scenario.clone(),
            };
            let (_, payloads) = variant_groups
                .entry(key)
                .or_default()
                .entry(pending.source_variant.clone())
                .or_insert_with(|| (pending.source_variant_label.clone(), BTreeSet::new()));
            payloads.insert(pending_payload_key(pending)?);
        }
        let mut collision_keys = BTreeSet::new();
        let mut collision_labels = BTreeMap::<(String, u16), BTreeSet<String>>::new();
        for (key, variants) in variant_groups {
            if variants.len() < 2 {
                continue;
            }
            let mut payload_sets = variants.values().map(|(_, payloads)| payloads);
            let Some(first) = payload_sets.next() else {
                continue;
            };
            if payload_sets.all(|payloads| payloads == first) {
                // Byte-distinct XML metadata that generates identical rows is
                // safely deduplicated below; it is not a query ambiguity.
                continue;
            }
            collision_labels
                .entry((key.xed_iform.clone(), key.mode))
                .or_default()
                .extend(variants.into_values().map(|(label, _)| label));
            collision_keys.insert(key);
        }
        for ((xed_iform, mode), candidates) in collision_labels {
            ambiguous.push(AmbiguousMappingCoverage {
                xed_iform,
                mode: Some(mode),
                candidates: candidates.into_iter().collect(),
                reason: "distinct XML instruction variants collapse to the same Architectura form, target, source kind, and scenario but carry different performance payloads"
                    .to_string(),
            });
        }
        self.pending.retain(|pending| {
            !collision_keys.contains(&VariantScenarioKey {
                xed_iform: pending.xed_iform.clone(),
                mode: pending.mode,
                form_key: pending.form_key.clone(),
                microarchitecture: pending.microarchitecture.clone(),
                source_kind: pending.source_kind,
                scenario: pending.scenario.clone(),
            })
        });
        self.pending
            .sort_by(|left, right| pending_sort_key(left).cmp(&pending_sort_key(right)));
        self.pending
            .dedup_by(|left, right| pending_equal(left, right));

        let microarchitecture_names = self
            .pending
            .iter()
            .map(|record| record.microarchitecture.clone())
            .collect::<BTreeSet<_>>();
        let mut microarchitectures = Vec::new();
        let mut microarchitecture_indices = BTreeMap::new();
        let mut microarchitecture_ids = BTreeMap::<u64, String>::new();
        for name in microarchitecture_names {
            let id = x86_microarchitecture_id(&name);
            if let Some(first) = microarchitecture_ids.insert(id.local(), name.clone()) {
                return Err(ImportError::Invalid(format!(
                    "microarchitecture names {first:?} and {name:?} collide at stable id {:#018x}",
                    id.local()
                )));
            }
            let index = u32::try_from(microarchitectures.len()).map_err(|_| {
                ImportError::Invalid("too many microarchitectures for compact output".to_string())
            })?;
            microarchitecture_indices.insert(name.clone(), index);
            microarchitectures.push(MicroarchitectureEntry { name, id });
        }

        // Replace placeholder dataset labels in every used provenance before
        // table finalization, then re-intern to keep provenance deduplicated.
        let old_provenances = std::mem::take(&mut self.provenances.values);
        let mut provenance_key_remap = BTreeMap::new();
        for pending in &mut self.pending {
            if provenance_key_remap.contains_key(&pending.provenance) {
                continue;
            }
            let mut values = old_provenances
                .get(&pending.provenance)
                .cloned()
                .ok_or_else(|| ImportError::Invalid("lost provenance table entry".to_string()))?;
            for provenance in &mut values {
                provenance.source_version = Some(match provenance.source_version.take() {
                    Some(version) => {
                        format!("{version}; uops.info dataset {}", metadata.dataset_version)
                    }
                    None => metadata.dataset_version.clone(),
                });
                provenance.source_date = metadata.dataset_date.clone();
                provenance.generator_version = metadata.generator_version.clone();
            }
            let new_key = self.provenances.intern(values)?;
            provenance_key_remap.insert(pending.provenance.clone(), new_key);
        }
        for pending in &mut self.pending {
            pending.provenance = provenance_key_remap[&pending.provenance].clone();
        }

        let used_scenarios = keys_used(&self.pending, |record| &record.scenario);
        let used_latencies = keys_used(&self.pending, |record| &record.latency);
        let used_resources = keys_used(&self.pending, |record| &record.resources);
        let used_pipeline = keys_used(&self.pending, |record| &record.pipeline_uops);
        let used_throughput = keys_used(&self.pending, |record| &record.throughput);
        let used_provenance = keys_used(&self.pending, |record| &record.provenance);
        let used_details = keys_used(&self.pending, |record| &record.source_details);
        let (scenarios, scenario_indices) = self.scenarios.finish_used(&used_scenarios)?;
        let (latency_tables, latency_indices) = self.latencies.finish_used(&used_latencies)?;
        let (resource_tables, resource_indices) = self.resources.finish_used(&used_resources)?;
        let (pipeline_uop_tables, pipeline_indices) =
            self.pipeline_uops.finish_used(&used_pipeline)?;
        let (throughput_tables, throughput_indices) =
            self.throughputs.finish_used(&used_throughput)?;
        let (provenance_tables, provenance_indices) =
            self.provenances.finish_used(&used_provenance)?;
        let (source_detail_tables, detail_indices) =
            self.source_details.finish_used(&used_details)?;

        let mut records = self
            .pending
            .iter()
            .map(|pending| CompactPerformanceRecord {
                form: pending.form,
                form_key: pending.form_key.clone(),
                xed_iform: pending.xed_iform.clone(),
                microarchitecture: microarchitecture_indices[&pending.microarchitecture],
                scenario: scenario_indices[&pending.scenario],
                latency: latency_indices[&pending.latency],
                resources: resource_indices[&pending.resources],
                pipeline_uops: pipeline_indices[&pending.pipeline_uops],
                throughput: throughput_indices[&pending.throughput],
                provenance: provenance_indices[&pending.provenance],
                source_details: detail_indices[&pending.source_details],
            })
            .collect::<Vec<_>>();
        records.sort();
        records.dedup();

        let mut matched_counts = BTreeMap::<(String, u16, String, String), usize>::new();
        for pending in &self.pending {
            *matched_counts
                .entry((
                    pending.xed_iform.clone(),
                    pending.mode,
                    pending.iced_symbolic_code.clone(),
                    pending.form_key.clone(),
                ))
                .or_default() += 1;
        }
        let matched_forms = matched_counts
            .into_iter()
            .map(
                |((xed_iform, mode, iced_symbolic_code, architectura_form), generated_records)| {
                    MatchedFormCoverage {
                        xed_iform,
                        mode,
                        iced_symbolic_code,
                        architectura_form,
                        generated_records,
                    }
                },
            )
            .collect::<Vec<_>>();
        let matched_form_keys = matched_forms
            .iter()
            .map(|matched| matched.architectura_form.clone())
            .collect::<BTreeSet<_>>();
        let unmatched_architectura_forms = self
            .crosswalk
            .catalog_keys
            .iter()
            .filter(|key| !matched_form_keys.contains(*key))
            .cloned()
            .collect();
        let matched_uops = matched_forms
            .iter()
            .map(|matched| matched.xed_iform.as_str())
            .collect::<BTreeSet<_>>();
        let unmatched_uops_forms = self
            .observed_uops_forms
            .iter()
            .filter(|iform| !matched_uops.contains(iform.as_str()))
            .cloned()
            .collect();
        ambiguous.sort();
        ambiguous.dedup();

        let coverage = CoverageReport {
            schema_version: COVERAGE_SCHEMA_VERSION.to_string(),
            input_sha256: metadata.input_sha256.clone(),
            dataset_version: metadata.dataset_version.clone(),
            dataset_date: metadata.dataset_date.clone(),
            matched_forms,
            ambiguous_mappings: ambiguous,
            unmatched_architectura_forms,
            unmatched_uops_forms,
            unsupported_fields_or_predicates: self.unsupported.into_iter().collect(),
        };
        let dataset = CompactDataset {
            metadata,
            microarchitectures,
            scenarios,
            latency_tables,
            resource_tables,
            pipeline_uop_tables,
            throughput_tables,
            provenance_tables,
            source_detail_tables,
            records,
        };
        Ok(ParsedArtifacts { dataset, coverage })
    }
}

fn keys_used(
    records: &[PendingRecord],
    key: impl Fn(&PendingRecord) -> &String,
) -> BTreeSet<String> {
    records.iter().map(|record| key(record).clone()).collect()
}

fn pending_payload_key(record: &PendingRecord) -> Result<String, ImportError> {
    serde_json::to_string(&(
        &record.latency,
        &record.resources,
        &record.pipeline_uops,
        &record.throughput,
        &record.provenance,
        &record.source_details,
    ))
    .map_err(|error| {
        ImportError::Invalid(format!(
            "could not compare repeated XML instruction payloads: {error}"
        ))
    })
}

fn pending_sort_key(
    record: &PendingRecord,
) -> (&str, &str, &str, &str, &str, &str, &str, &str, &str, &str) {
    (
        &record.form_key,
        &record.xed_iform,
        &record.microarchitecture,
        &record.scenario,
        &record.latency,
        &record.resources,
        &record.pipeline_uops,
        &record.throughput,
        &record.provenance,
        &record.source_details,
    )
}

fn pending_equal(left: &PendingRecord, right: &PendingRecord) -> bool {
    pending_sort_key(left) == pending_sort_key(right)
}

fn scenario_variants(record: &RawRecord) -> Vec<ScenarioVariant> {
    let mut variants = vec![ScenarioVariant::Base];
    if has_indexed_variant(record) {
        variants.push(ScenarioVariant::Indexed);
    }
    if record
        .attributes
        .keys()
        .any(|name| name.ends_with("_same_reg"))
        || record
            .latencies
            .iter()
            .any(|latency| latency.keys().any(|name| name.contains("cycles_same_reg")))
    {
        variants.push(ScenarioVariant::SameRegister);
    }
    variants
}

fn has_indexed_variant(record: &RawRecord) -> bool {
    record
        .attributes
        .keys()
        .any(|name| name.ends_with("_indexed"))
        || record.latencies.iter().any(|latency| {
            latency.keys().any(|name| {
                matches!(
                    name.as_str(),
                    "cycles_addr_index"
                        | "min_cycles_addr_index"
                        | "max_cycles_addr_index"
                        | "cycles_addr_index_is_upper_bound"
                        | "min_cycles_addr_index_is_upper_bound"
                        | "max_cycles_addr_index_is_upper_bound"
                )
            })
        })
}

fn measurement_attribute_supported(name: &str) -> bool {
    const ROOTS: &[&str] = &[
        "TP_loop",
        "TP_unrolled",
        "TP_ports",
        "ports",
        "uops",
        "uops_MITE",
        "uops_MS",
        "uops_retire_slots",
        "div_cycles",
        "macro_fusible",
        "available_simple_decoders",
        "complex_decoder",
    ];
    ROOTS.iter().any(|root| {
        name == *root || name == format!("{root}_indexed") || name == format!("{root}_same_reg")
    })
}

fn latency_attribute_supported(name: &str) -> bool {
    if matches!(name, "start_op" | "target_op") {
        return true;
    }
    const ROOTS: &[&str] = &[
        "cycles",
        "min_cycles",
        "max_cycles",
        "cycles_addr",
        "min_cycles_addr",
        "max_cycles_addr",
        "cycles_addr_index",
        "min_cycles_addr_index",
        "max_cycles_addr_index",
        "cycles_mem",
        "min_cycles_mem",
        "max_cycles_mem",
        "cycles_same_reg",
        "min_cycles_same_reg",
        "max_cycles_same_reg",
    ];
    ROOTS
        .iter()
        .any(|root| name == *root || name == format!("{root}_is_upper_bound"))
}

fn iaca_attribute_supported(name: &str) -> bool {
    const ROOTS: &[&str] = &[
        "TP",
        "TP_ports",
        "ports",
        "uops",
        "latency",
        "div_cycles",
        "version",
        "fusion_occurred",
        "TP_no_interiteration",
    ];
    ROOTS.iter().any(|root| {
        name == *root || name == format!("{root}_indexed") || name == format!("{root}_same_reg")
    })
}

fn build_scenario(
    instruction: &InstructionContext,
    resolved: &ResolvedX86Form,
    record: &RawRecord,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> ImportedScenario {
    let mut predicates = vec![
        ScenarioPredicate::Fact(ScenarioFact::ExecutionMode(resolved.mode.bits())),
        ScenarioPredicate::Fact(ScenarioFact::EncodingFamily(
            resolved.encoding_family.as_str().to_string(),
        )),
    ];
    for (operand_index, operand) in instruction.normalized_explicit_operands() {
        let kind = match operand.kind.as_str() {
            "reg" => ScenarioOperandKind::Register,
            "mem" | "agen" => ScenarioOperandKind::Memory,
            "imm" => ScenarioOperandKind::Immediate,
            "absbr" | "relbr" => ScenarioOperandKind::Branch,
            other => {
                unsupported.insert(format!(
                    "explicit XML operand type {other:?} has no precise scenario kind"
                ));
                ScenarioOperandKind::Other
            }
        };
        if operand.width == Some(0) {
            unsupported.insert(
                "operand width 0 is treated as unknown rather than an exact zero-bit predicate"
                    .to_string(),
            );
        }
        predicates.push(ScenarioPredicate::Operand {
            operand: operand_index,
            kind: Some(kind),
            width_bits: operand.width.filter(|width| *width != 0),
        });
    }

    let decorators = [
        ("mask", architectura_core::DecoratorKind::Mask),
        ("zeroing", architectura_core::DecoratorKind::Zeroing),
        ("bcast", architectura_core::DecoratorKind::Broadcast),
        (
            "sae",
            architectura_core::DecoratorKind::SuppressAllExceptions,
        ),
        ("roundc", architectura_core::DecoratorKind::EmbeddedRounding),
    ];
    for (attribute, kind) in decorators {
        if let Some(value) = instruction.attributes.get(attribute) {
            predicates.push(ScenarioPredicate::Fact(ScenarioFact::Decorator {
                kind,
                enabled: truthy(Some(value)),
            }));
        }
    }

    let source_predicates = match variant {
        ScenarioVariant::Base => {
            let mut source_predicates = vec![SourceScenarioPredicate::Default];
            if has_indexed_variant(record) {
                if let Some(operand) = unique_memory_operand(instruction, unsupported) {
                    predicates.push(ScenarioPredicate::Addressing(AddressingPredicate {
                        operand,
                        has_base: None,
                        has_index: Some(false),
                        scale: None,
                        displacement: None,
                        rip_relative: None,
                    }));
                } else {
                    source_predicates.push(SourceScenarioPredicate::UnmappedAddressingShape);
                }
            }
            source_predicates
        }
        ScenarioVariant::Indexed => {
            let mut source_predicates = vec![SourceScenarioPredicate::IndexedAddressing];
            if let Some(operand) = unique_memory_operand(instruction, unsupported) {
                predicates.push(ScenarioPredicate::Addressing(AddressingPredicate {
                    operand,
                    has_base: None,
                    has_index: Some(true),
                    scale: None,
                    displacement: None,
                    rip_relative: None,
                }));
            } else {
                source_predicates.push(SourceScenarioPredicate::UnmappedAddressingShape);
            }
            source_predicates
        }
        ScenarioVariant::SameRegister => {
            vec![SourceScenarioPredicate::SameRegisterUnspecifiedOperands]
        }
    };
    ImportedScenario {
        predicates,
        source_predicates,
    }
}

fn unique_memory_operand(
    instruction: &InstructionContext,
    unsupported: &mut BTreeSet<String>,
) -> Option<u8> {
    let memory = instruction
        .normalized_explicit_operands()
        .into_iter()
        .filter(|(_, operand)| matches!(operand.kind.as_str(), "mem" | "agen"))
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    match memory.as_slice() {
        [operand] => Some(*operand),
        [] => {
            unsupported
                .insert("indexed measurement has no identifiable XML memory operand".to_string());
            None
        }
        _ => {
            unsupported.insert("indexed measurement has multiple XML memory operands".to_string());
            None
        }
    }
}

fn build_latency_table(
    instruction: &InstructionContext,
    record: &RawRecord,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<ImportedLatencyTable, ImportError> {
    if record.kind != SourceRecordKind::Measurement {
        return Ok(ImportedLatencyTable {
            source_edges: Vec::new(),
            mapped_edges: Vec::new(),
        });
    }
    let mut source_edges = Vec::new();
    let mut mapped_edges = Vec::new();
    for attributes in &record.latencies {
        let start_operand = required_u8(attributes, "start_op", "latency")?;
        let target_operand = required_u8(attributes, "target_op", "latency")?;
        let mut components = Vec::new();
        match variant {
            ScenarioVariant::SameRegister => components.push((
                SourceLatencyComponent::SameRegister,
                "cycles_same_reg",
                "min_cycles_same_reg",
                "max_cycles_same_reg",
            )),
            ScenarioVariant::Base | ScenarioVariant::Indexed => components.push((
                SourceLatencyComponent::General,
                "cycles",
                "min_cycles",
                "max_cycles",
            )),
        }
        components.push((
            SourceLatencyComponent::AddressBase,
            "cycles_addr",
            "min_cycles_addr",
            "max_cycles_addr",
        ));
        if variant == ScenarioVariant::Indexed {
            components.push((
                SourceLatencyComponent::AddressIndex,
                "cycles_addr_index",
                "min_cycles_addr_index",
                "max_cycles_addr_index",
            ));
        }
        components.push((
            SourceLatencyComponent::MemoryData,
            "cycles_mem",
            "min_cycles_mem",
            "max_cycles_mem",
        ));
        for (component, exact, minimum, maximum) in components {
            let (cycles, upper_bound_markers) =
                latency_bound(attributes, exact, minimum, maximum, unsupported)?;
            if cycles.is_unknown() {
                continue;
            }
            let source_edge = SourceLatencyEdge {
                start_operand,
                target_operand,
                component,
                cycles: cycles.clone(),
                upper_bound_marked: !upper_bound_markers.is_empty(),
                upper_bound_markers,
            };
            let role_component = if component == SourceLatencyComponent::SameRegister {
                SourceLatencyComponent::General
            } else {
                component
            };
            let from = endpoint_roles(
                instruction,
                start_operand,
                true,
                role_component,
                unsupported,
            );
            let to = endpoint_roles(
                instruction,
                target_operand,
                false,
                role_component,
                unsupported,
            );
            for from in &from {
                for to in &to {
                    mapped_edges.push(LatencyEdge {
                        from: from.clone(),
                        to: to.clone(),
                        dependency: DependencyKind::ExecutionLatency,
                        cycles: cycles.clone(),
                    });
                }
            }
            source_edges.push(source_edge);
        }
    }
    source_edges.sort_by_key(|edge| {
        (
            edge.start_operand,
            edge.target_operand,
            latency_component_order(edge.component),
            serde_json::to_string(&edge.cycles).unwrap_or_default(),
        )
    });
    mapped_edges.sort_by_key(|edge| serde_json::to_string(edge).unwrap_or_default());
    mapped_edges.dedup();
    Ok(ImportedLatencyTable {
        source_edges,
        mapped_edges,
    })
}

fn latency_component_order(component: SourceLatencyComponent) -> u8 {
    match component {
        SourceLatencyComponent::General => 0,
        SourceLatencyComponent::AddressBase => 1,
        SourceLatencyComponent::AddressIndex => 2,
        SourceLatencyComponent::MemoryData => 3,
        SourceLatencyComponent::SameRegister => 4,
    }
}

fn latency_bound(
    attributes: &BTreeMap<String, String>,
    exact: &str,
    minimum: &str,
    maximum: &str,
    unsupported: &mut BTreeSet<String>,
) -> Result<(CostBound<Cycles>, Vec<String>), ImportError> {
    let upper_names = [
        format!("{exact}_is_upper_bound"),
        format!("{minimum}_is_upper_bound"),
        format!("{maximum}_is_upper_bound"),
    ];
    let upper_bound_markers = upper_names
        .iter()
        .filter(|name| truthy(attributes.get(*name)))
        .cloned()
        .collect::<Vec<_>>();
    let exact_upper_bound = truthy(attributes.get(&upper_names[0]));
    let exact_value = numeric_attribute(attributes, exact, unsupported)?.map(Cycles);
    let minimum_value = numeric_attribute(attributes, minimum, unsupported)?.map(Cycles);
    let maximum_value = numeric_attribute(attributes, maximum, unsupported)?.map(Cycles);
    let bound = match (exact_value, minimum_value, maximum_value) {
        (Some(value), None, None) if exact_upper_bound => CostBound::UpperBound(value),
        (Some(value), None, None) => CostBound::Exact(value),
        (None, Some(lower), Some(upper)) => {
            if lower.0 > upper.0 {
                return Err(ImportError::Invalid(format!(
                    "latency range {minimum}..{maximum} has lower bound above upper bound"
                )));
            }
            CostBound::Range { lower, upper }
        }
        (None, Some(lower), None) => CostBound::LowerBound(lower),
        (None, None, Some(upper)) => CostBound::UpperBound(upper),
        (None, None, None) => CostBound::Unknown,
        _ => {
            unsupported.insert(format!(
                "latency record contains overlapping exact/range fields for {exact}"
            ));
            exact_value
                .map(|value| {
                    if exact_upper_bound {
                        CostBound::UpperBound(value)
                    } else {
                        CostBound::Exact(value)
                    }
                })
                .unwrap_or(CostBound::Unknown)
        }
    };
    Ok((bound, upper_bound_markers))
}

fn endpoint_roles(
    instruction: &InstructionContext,
    source_index: u8,
    is_source: bool,
    component: SourceLatencyComponent,
    unsupported: &mut BTreeSet<String>,
) -> Vec<OperandRole> {
    let Some(operand) = instruction
        .operands
        .iter()
        .find(|operand| operand.index == source_index)
    else {
        unsupported.insert("latency references a missing XML operand".to_string());
        return Vec::new();
    };
    let operand_index = instruction.normalized_explicit_index(source_index);
    if operand.kind != "flags" && operand_index.is_none() {
        unsupported.insert(
            "implicit/suppressed/decorator latency operand retained only by source operand index"
                .to_string(),
        );
        return Vec::new();
    }
    let operand_index = operand_index.unwrap_or(0);
    match (operand.kind.as_str(), is_source, component) {
        ("mem" | "agen", true, SourceLatencyComponent::AddressBase) => {
            vec![OperandRole::AddressBase {
                operand: operand_index,
            }]
        }
        ("mem" | "agen", true, SourceLatencyComponent::AddressIndex) => {
            vec![OperandRole::AddressIndex {
                operand: operand_index,
            }]
        }
        ("mem", true, _) => vec![OperandRole::MemoryDataInput {
            operand: operand_index,
        }],
        ("mem", false, _) => vec![OperandRole::MemoryDataOutput {
            operand: operand_index,
        }],
        ("reg", true, _) if !operand.implicit && !operand.suppressed => {
            vec![OperandRole::ExplicitRegisterInput {
                operand: operand_index,
            }]
        }
        ("reg", false, _) if !operand.implicit && !operand.suppressed => {
            vec![OperandRole::ExplicitRegisterOutput {
                operand: operand_index,
            }]
        }
        ("imm", true, _) => vec![OperandRole::ImmediateInput {
            operand: operand_index,
        }],
        ("flags", _, _) if operand.flags.is_empty() => {
            let selected = if is_source {
                operand.read
            } else {
                operand.written
            };
            [
                Flag::Zero,
                Flag::Sign,
                Flag::Carry,
                Flag::Overflow,
                Flag::Parity,
                Flag::AuxCarry,
            ]
            .into_iter()
            .filter(|_| selected)
            .map(|flag| {
                if is_source {
                    OperandRole::FlagInput { flag }
                } else {
                    OperandRole::FlagOutput { flag }
                }
            })
            .collect()
        }
        ("flags", _, _) => operand
            .flags
            .iter()
            .filter_map(|(name, access)| {
                // Individual access is authoritative. Aggregate flags-operand
                // r/w is only a fallback when no per-flag attributes exist.
                let selected = if is_source {
                    access.contains('r')
                } else {
                    access.contains('w')
                };
                selected.then(|| flag_from_xml(name)).flatten().map(|flag| {
                    if is_source {
                        OperandRole::FlagInput { flag }
                    } else {
                        OperandRole::FlagOutput { flag }
                    }
                })
            })
            .collect(),
        _ => {
            unsupported.insert(format!(
                "latency endpoint operand type {:?} has no compiler-role mapping",
                operand.kind
            ));
            Vec::new()
        }
    }
}

fn flag_from_xml(name: &str) -> Option<Flag> {
    Some(match name {
        "flag_ZF" => Flag::Zero,
        "flag_SF" => Flag::Sign,
        "flag_CF" => Flag::Carry,
        "flag_OF" => Flag::Overflow,
        "flag_PF" => Flag::Parity,
        "flag_AF" => Flag::AuxCarry,
        _ => return None,
    })
}

fn build_resources(
    record: &RawRecord,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<ImportedResources, ImportError> {
    let source_notation = variant_value(&record.attributes, "ports", variant).cloned();
    let usages = match source_notation.as_deref() {
        Some(notation) => parse_port_usage(notation, unsupported)?,
        None => Vec::new(),
    };
    Ok(ImportedResources {
        source_notation,
        usages,
    })
}

fn parse_port_usage(
    notation: &str,
    unsupported: &mut BTreeSet<String>,
) -> Result<Vec<ResourceUsage>, ImportError> {
    let mut usages = Vec::new();
    for term in notation
        .split('+')
        .map(str::trim)
        .filter(|term| !term.is_empty())
    {
        let Some((operations, resource_set)) = term.split_once('*') else {
            unsupported.insert(format!(
                "port term {term:?} has no count*resource-set structure"
            ));
            continue;
        };
        let Some(operations) = parse_rational(operations.trim()) else {
            unsupported.insert(format!("port term {term:?} has a non-rational count"));
            continue;
        };
        let resource_set = resource_set.trim();
        if resource_set.is_empty() {
            unsupported.insert(format!("port term {term:?} has an empty resource set"));
            continue;
        }
        let resources = if let Some(suffix) = resource_set.strip_prefix('p') {
            if suffix.is_empty() {
                unsupported.insert(format!("port term {term:?} has an empty p-set"));
                Vec::new()
            } else {
                suffix
                    .chars()
                    .map(|port| ResourceId::new(format!("p{port}")))
                    .collect::<Vec<_>>()
            }
        } else {
            // Newer datasets use abstract target-owned names such as ALU, LD,
            // FP01, and V23. Preserve them atomically instead of guessing how
            // the source groups their physical alternatives.
            vec![ResourceId::new(resource_set)]
        };
        if resources.is_empty() {
            continue;
        }
        usages.push(ResourceUsage {
            alternatives: resources
                .into_iter()
                .map(|resource| ResourceAlternative {
                    resources: vec![resource],
                    occupancy: CostBound::Exact(Cycles::integer(1)),
                })
                .collect(),
            operations: CostBound::Exact(operations),
        });
    }
    Ok(usages)
}

fn build_pipeline_uops(
    record: &RawRecord,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<PipelineUopCounts, ImportError> {
    let mut counts = PipelineUopCounts::default();
    match record.kind {
        SourceRecordKind::Measurement => {
            counts.backend_executed =
                rational_field(&record.attributes, "uops", variant, unsupported)?;
            counts.retire_slots = rational_field(
                &record.attributes,
                "uops_retire_slots",
                variant,
                unsupported,
            )?;
            counts.allocation_slots = CostBound::Unknown;
            counts.legacy_decode_mite =
                rational_field(&record.attributes, "uops_MITE", variant, unsupported)?;
            counts.microcode_sequencer =
                rational_field(&record.attributes, "uops_MS", variant, unsupported)?;
            // uops.info exposes MITE and MS separately but does not expose a
            // distinct total decoded/front-end count. Never substitute MITE.
            counts.frontend_decoded = CostBound::Unknown;
        }
        SourceRecordKind::Iaca => {
            counts.backend_executed =
                rational_field(&record.attributes, "uops", variant, unsupported)?;
        }
        SourceRecordKind::Documentation => {}
    }
    Ok(counts)
}

fn build_throughput(
    record: &RawRecord,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<ThroughputCosts, ImportError> {
    let mut throughput = ThroughputCosts::default();
    match record.kind {
        SourceRecordKind::Measurement => {
            throughput.measured_loop =
                cycles_per_instruction_field(&record.attributes, "TP_loop", variant, unsupported)?;
            throughput.measured_unrolled = cycles_per_instruction_field(
                &record.attributes,
                "TP_unrolled",
                variant,
                unsupported,
            )?;
            throughput.port_derived =
                cycles_per_instruction_field(&record.attributes, "TP_ports", variant, unsupported)?;
        }
        SourceRecordKind::Iaca => {
            throughput.port_derived =
                cycles_per_instruction_field(&record.attributes, "TP_ports", variant, unsupported)?;
        }
        SourceRecordKind::Documentation => {}
    }
    Ok(throughput)
}

fn build_source_details(
    record: &RawRecord,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<ImportedSourceDetails, ImportError> {
    let mut details = ImportedSourceDetails {
        raw_attributes: record.attributes.clone(),
        ..ImportedSourceDetails::default()
    };
    match record.kind {
        SourceRecordKind::Measurement => {
            details.division_cycles =
                cycles_field(&record.attributes, "div_cycles", variant, unsupported)?;
        }
        SourceRecordKind::Documentation => {
            details.reported_throughput = cycles_per_instruction_field(
                &record.attributes,
                "TP",
                ScenarioVariant::Base,
                unsupported,
            )?;
            details.reported_scalar_latency = cycles_field(
                &record.attributes,
                "latency",
                ScenarioVariant::Base,
                unsupported,
            )?;
            details.reported_uops = rational_field(
                &record.attributes,
                "uops",
                ScenarioVariant::Base,
                unsupported,
            )?;
        }
        SourceRecordKind::Iaca => {
            details.reported_throughput =
                cycles_per_instruction_field(&record.attributes, "TP", variant, unsupported)?;
            details.reported_scalar_latency =
                cycles_field(&record.attributes, "latency", variant, unsupported)?;
            details.reported_uops =
                rational_field(&record.attributes, "uops", variant, unsupported)?;
            details.division_cycles =
                cycles_field(&record.attributes, "div_cycles", variant, unsupported)?;
        }
    }
    Ok(details)
}

fn build_provenance_placeholder(
    instruction: &InstructionContext,
    architecture: &str,
    record: &RawRecord,
) -> Vec<PerformanceProvenance> {
    let source_version = (record.kind == SourceRecordKind::Iaca)
        .then(|| record.attributes.get("version"))
        .flatten()
        .map(|version| format!("IACA {version}"));
    vec![PerformanceProvenance {
        source: record.kind.source_name().to_string(),
        source_version,
        source_date: None,
        generator_version: String::new(),
        schema_version: PROVENANCE_SCHEMA_VERSION,
        kind: record.kind.provenance_kind(),
        imported: true,
        locator: Some(format!(
            "{}#iform={};architecture={architecture}",
            UOPS_INFO_SOURCE, instruction.xed_iform
        )),
    }]
}

fn variant_value<'a>(
    attributes: &'a BTreeMap<String, String>,
    root: &str,
    variant: ScenarioVariant,
) -> Option<&'a String> {
    let specific = match variant {
        ScenarioVariant::Base => None,
        ScenarioVariant::Indexed => Some(format!("{root}_indexed")),
        ScenarioVariant::SameRegister => Some(format!("{root}_same_reg")),
    };
    specific
        .as_ref()
        .and_then(|name| attributes.get(name))
        .or_else(|| attributes.get(root))
}

fn rational_field(
    attributes: &BTreeMap<String, String>,
    root: &str,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<CostBound<Rational>, ImportError> {
    let Some(value) = variant_value(attributes, root, variant) else {
        return Ok(CostBound::Unknown);
    };
    Ok(parse_reported_bound(value).unwrap_or_else(|| {
        unsupported.insert(format!(
            "{root} value {value:?} is not a supported rational or range"
        ));
        CostBound::Unknown
    }))
}

fn cycles_field(
    attributes: &BTreeMap<String, String>,
    root: &str,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<CostBound<Cycles>, ImportError> {
    rational_field(attributes, root, variant, unsupported)?
        .try_map(Cycles)
        .map_err(|error| ImportError::Invalid(format!("invalid cycle bound for {root}: {error}")))
}

fn cycles_per_instruction_field(
    attributes: &BTreeMap<String, String>,
    root: &str,
    variant: ScenarioVariant,
    unsupported: &mut BTreeSet<String>,
) -> Result<CostBound<CyclesPerInstruction>, ImportError> {
    rational_field(attributes, root, variant, unsupported)?
        .try_map(CyclesPerInstruction)
        .map_err(|error| {
            ImportError::Invalid(format!("invalid throughput bound for {root}: {error}"))
        })
}

fn numeric_attribute(
    attributes: &BTreeMap<String, String>,
    name: &str,
    unsupported: &mut BTreeSet<String>,
) -> Result<Option<Rational>, ImportError> {
    let Some(value) = attributes.get(name) else {
        return Ok(None);
    };
    match parse_rational(value) {
        Some(value) => Ok(Some(value)),
        None => {
            unsupported.insert(format!(
                "{name} value {value:?} is not a supported rational"
            ));
            Ok(None)
        }
    }
}

fn parse_reported_bound(value: &str) -> Option<CostBound<Rational>> {
    let value = value.trim();
    if matches!(value, "" | "NA" | "N/A" | "None" | "none" | "ucode") {
        return None;
    }
    if let Some(upper) = value.strip_prefix("<=").or_else(|| value.strip_prefix('≤')) {
        return parse_rational(upper.trim()).map(CostBound::UpperBound);
    }
    if let Some(lower) = value.strip_prefix(">=").or_else(|| value.strip_prefix('≥')) {
        return parse_rational(lower.trim()).map(CostBound::LowerBound);
    }
    if let Some((lower, upper)) = value.split_once('-') {
        let lower = parse_rational(lower.trim())?;
        let upper = parse_rational(upper.trim())?;
        if lower > upper {
            return None;
        }
        return Some(CostBound::Range { lower, upper });
    }
    parse_rational(value).map(CostBound::Exact)
}

fn parse_rational(value: &str) -> Option<Rational> {
    let value = value.trim();
    if value.is_empty() || value.starts_with('-') {
        return None;
    }
    let value = value.strip_prefix('+').unwrap_or(value);
    let (whole, fraction) = value.split_once('.').unwrap_or((value, ""));
    if whole.is_empty()
        || !whole.bytes().all(|byte| byte.is_ascii_digit())
        || !fraction.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let denominator = 10_u64.checked_pow(u32::try_from(fraction.len()).ok()?)?;
    let whole = whole.parse::<u64>().ok()?;
    let fraction = if fraction.is_empty() {
        0
    } else {
        fraction.parse::<u64>().ok()?
    };
    let numerator = whole.checked_mul(denominator)?.checked_add(fraction)?;
    Rational::new(numerator, denominator).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura::x86::decode::IcedInsn;
    use architectura::x86::performance::{
        performance_for_instruction_in, X86Microarchitecture, X86PerformanceQueryResult,
    };
    use iced_x86::{Decoder, DecoderOptions};

    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join(name)
    }

    fn fixture_config() -> ImportConfig {
        let mut config = ImportConfig::new(
            fixture("synthetic-instructions.xml"),
            fixture("synthetic-crosswalk.csv"),
        );
        config.dataset_version = Some("synthetic-v1".to_string());
        config
    }

    fn exact_rational(bound: &CostBound<Rational>) -> Rational {
        match bound {
            CostBound::Exact(value) => *value,
            other => panic!("expected exact rational, got {other:?}"),
        }
    }

    fn exact_cpi(bound: &CostBound<CyclesPerInstruction>) -> Rational {
        match bound {
            CostBound::Exact(value) => value.0,
            other => panic!("expected exact throughput, got {other:?}"),
        }
    }

    fn scenario<'a>(
        dataset: &'a CompactDataset,
        record: &CompactPerformanceRecord,
    ) -> &'a ImportedScenario {
        &dataset.scenarios[record.scenario as usize]
    }

    fn provenance_kind(
        dataset: &CompactDataset,
        record: &CompactPerformanceRecord,
    ) -> ProvenanceKind {
        dataset.provenance_tables[record.provenance as usize][0].kind
    }

    #[derive(Debug, PartialEq, Eq, Deserialize)]
    struct ExpectedCoverageSummary {
        input_sha256: String,
        dataset_version: String,
        dataset_date: String,
        matched_forms: Vec<MatchedFormCoverage>,
        ambiguous_mappings: Vec<AmbiguousMappingCoverage>,
        unmatched_architectura_form_count: usize,
        unmatched_uops_forms: Vec<String>,
        unsupported_fields_or_predicates: Vec<String>,
    }

    #[test]
    fn fixture_generation_is_byte_deterministic_and_matches_expected_coverage() {
        let first = generate(&fixture_config()).expect("first synthetic import");
        let second = generate(&fixture_config()).expect("second synthetic import");
        assert_eq!(first.dataset_json, second.dataset_json);
        assert_eq!(first.coverage_json, second.coverage_json);
        assert_eq!(
            first.dataset.metadata.input_sha256,
            "09887653abe61856e24ac73ba2685304b5f43a371976e973f3f1815fa25db929"
        );
        assert_eq!(first.dataset.metadata.dataset_version, "synthetic-v1");
        assert_eq!(
            first.dataset.metadata.dataset_date.as_deref(),
            Some("2025-01-02")
        );

        let expected: ExpectedCoverageSummary =
            serde_json::from_slice(&fs::read(fixture("synthetic-expected-coverage.json")).unwrap())
                .unwrap();
        let actual = ExpectedCoverageSummary {
            input_sha256: first.coverage.input_sha256.clone(),
            dataset_version: first.coverage.dataset_version.clone(),
            dataset_date: first.coverage.dataset_date.clone().unwrap(),
            matched_forms: first.coverage.matched_forms.clone(),
            ambiguous_mappings: first.coverage.ambiguous_mappings.clone(),
            unmatched_architectura_form_count: first.coverage.unmatched_architectura_forms.len(),
            unmatched_uops_forms: first.coverage.unmatched_uops_forms.clone(),
            unsupported_fields_or_predicates: first
                .coverage
                .unsupported_fields_or_predicates
                .clone(),
        };
        assert_eq!(actual, expected);
    }

    #[test]
    fn measurement_preserves_latency_throughput_and_pipeline_domains() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let dataset = &artifacts.dataset;
        let base = dataset
            .records
            .iter()
            .find(|record| {
                record.xed_iform == "SYN_ADD_MEM"
                    && provenance_kind(dataset, record) == ProvenanceKind::Measured
                    && scenario(dataset, record).source_predicates
                        == [SourceScenarioPredicate::Default]
            })
            .expect("base measured memory record");
        let indexed = dataset
            .records
            .iter()
            .find(|record| {
                record.xed_iform == "SYN_ADD_MEM"
                    && provenance_kind(dataset, record) == ProvenanceKind::Measured
                    && scenario(dataset, record).source_predicates
                        == [SourceScenarioPredicate::IndexedAddressing]
            })
            .expect("indexed measured memory record");

        let throughput = &dataset.throughput_tables[base.throughput as usize];
        assert_eq!(
            exact_cpi(&throughput.measured_loop),
            Rational::new(1, 2).unwrap()
        );
        assert_eq!(
            exact_cpi(&throughput.measured_unrolled),
            Rational::new(67, 100).unwrap()
        );
        assert_eq!(
            exact_cpi(&throughput.port_derived),
            Rational::new(1, 2).unwrap()
        );

        let counts = &dataset.pipeline_uop_tables[base.pipeline_uops as usize];
        assert!(counts.frontend_decoded.is_unknown());
        assert!(counts.allocation_slots.is_unknown());
        assert_eq!(exact_rational(&counts.retire_slots), Rational::ONE);
        assert_eq!(
            exact_rational(&counts.backend_executed),
            Rational::integer(2)
        );
        assert_eq!(exact_rational(&counts.legacy_decode_mite), Rational::ONE);
        assert_eq!(exact_rational(&counts.microcode_sequencer), Rational::ZERO);
        let indexed_counts = &dataset.pipeline_uop_tables[indexed.pipeline_uops as usize];
        assert_eq!(
            exact_rational(&indexed_counts.retire_slots),
            Rational::integer(2)
        );
        assert_eq!(
            exact_rational(&indexed_counts.legacy_decode_mite),
            Rational::integer(2)
        );

        let latency = &dataset.latency_tables[base.latency as usize];
        assert!(latency.source_edges.iter().any(|edge| {
            edge.start_operand == 2
                && edge.target_operand == 1
                && edge.component == SourceLatencyComponent::MemoryData
                && edge.upper_bound_marked
                && matches!(
                    &edge.cycles,
                    CostBound::UpperBound(Cycles(value)) if *value == Rational::integer(5)
                )
        }));
        assert!(latency.mapped_edges.iter().any(|edge| {
            matches!(edge.from, OperandRole::AddressBase { operand: 1 })
                && matches!(edge.to, OperandRole::ExplicitRegisterOutput { operand: 0 })
        }));
        assert!(!latency.mapped_edges.iter().any(|edge| {
            matches!(edge.from, OperandRole::AddressIndex { operand: 1 })
                && matches!(edge.to, OperandRole::ExplicitRegisterOutput { operand: 0 })
        }));
        let indexed_latency = &dataset.latency_tables[indexed.latency as usize];
        assert!(indexed_latency.mapped_edges.iter().any(|edge| {
            matches!(edge.from, OperandRole::AddressIndex { operand: 1 })
                && matches!(edge.to, OperandRole::ExplicitRegisterOutput { operand: 0 })
        }));
        assert!(!latency
            .source_edges
            .iter()
            .any(|edge| edge.component == SourceLatencyComponent::AddressIndex));
        assert!(indexed_latency
            .source_edges
            .iter()
            .any(|edge| edge.component == SourceLatencyComponent::AddressIndex));
        assert!(latency
            .mapped_edges
            .iter()
            .any(|edge| { matches!(edge.to, OperandRole::FlagOutput { flag: Flag::Carry }) }));
        assert!(latency
            .mapped_edges
            .iter()
            .any(|edge| { matches!(edge.to, OperandRole::FlagOutput { flag: Flag::Zero }) }));
    }

    #[test]
    fn form_scenarios_and_provenance_remain_distinct() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let dataset = &artifacts.dataset;
        let memory = dataset
            .records
            .iter()
            .find(|record| record.xed_iform == "SYN_ADD_MEM")
            .unwrap();
        let register = dataset
            .records
            .iter()
            .find(|record| record.xed_iform == "SYN_ADD_REG")
            .unwrap();
        assert_eq!(memory.form, register.form);
        assert_ne!(memory.scenario, register.scenario);
        assert!(scenario(dataset, memory)
            .predicates
            .iter()
            .any(|predicate| {
                matches!(
                    predicate,
                    ScenarioPredicate::Operand {
                        operand: 1,
                        kind: Some(ScenarioOperandKind::Memory),
                        ..
                    }
                )
            }));
        assert!(scenario(dataset, register)
            .predicates
            .iter()
            .any(|predicate| {
                matches!(
                    predicate,
                    ScenarioPredicate::Operand {
                        operand: 1,
                        kind: Some(ScenarioOperandKind::Register),
                        ..
                    }
                )
            }));

        let kinds = dataset
            .records
            .iter()
            .filter(|record| record.xed_iform == "SYN_ADD_MEM")
            .map(|record| provenance_kind(dataset, record))
            .collect::<Vec<_>>();
        assert!(kinds.contains(&ProvenanceKind::Measured));
        assert!(kinds.contains(&ProvenanceKind::Documented));
        assert!(kinds.contains(&ProvenanceKind::ToolDerived));
        for table in &dataset.provenance_tables {
            for provenance in table {
                assert!(provenance.imported);
                assert_eq!(provenance.source_date.as_deref(), Some("2025-01-02"));
                assert!(!provenance.generator_version.is_empty());
            }
        }
        let id = dataset
            .microarchitectures
            .iter()
            .find(|microarchitecture| microarchitecture.name == "HSW")
            .expect("HSW target")
            .id;
        assert_eq!(id, x86_microarchitecture_id("HSW"));
    }

    #[test]
    fn ambiguous_invalid_and_missing_joins_never_fall_back_to_mnemonics() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        assert!(artifacts
            .coverage
            .ambiguous_mappings
            .iter()
            .any(|mapping| mapping.xed_iform == "SYN_AMBIG"));
        assert!(artifacts
            .coverage
            .ambiguous_mappings
            .iter()
            .any(|mapping| mapping.xed_iform == "SYN_INVALID"));
        assert!(artifacts
            .coverage
            .unmatched_uops_forms
            .contains(&"SYN_UNMATCHED".to_string()));
        assert!(artifacts
            .dataset
            .records
            .iter()
            .all(|record| record.xed_iform != "SYN_AMBIG"));
    }

    #[test]
    fn explicit_operand_normalization_loads_and_queries_end_to_end() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let query_record = artifacts
            .dataset
            .records
            .iter()
            .find(|record| record.xed_iform == "SYN_QUERY")
            .expect("query fixture record");
        let predicates = &scenario(&artifacts.dataset, query_record).predicates;
        assert!(predicates.contains(&ScenarioPredicate::Operand {
            operand: 0,
            kind: Some(ScenarioOperandKind::Register),
            width_bits: Some(64),
        }));
        assert!(predicates.contains(&ScenarioPredicate::Operand {
            operand: 1,
            kind: Some(ScenarioOperandKind::Memory),
            width_bits: None,
        }));
        assert!(!predicates
            .iter()
            .any(|predicate| matches!(predicate, ScenarioPredicate::Operand { operand: 2, .. })));
        let latency = &artifacts.dataset.latency_tables[query_record.latency as usize];
        assert!(latency.mapped_edges.iter().any(|edge| {
            matches!(edge.from, OperandRole::MemoryDataInput { operand: 1 })
                && matches!(edge.to, OperandRole::ExplicitRegisterOutput { operand: 0 })
        }));

        let loaded = artifacts
            .dataset
            .load_x86_performance_database()
            .expect("valid compact adapter");
        assert!(loaded.skipped_records.iter().any(|skipped| {
            skipped.xed_iform == "SYN_ADD_REG"
                && skipped.reason == CompactRecordSkipReason::SameRegisterUnspecifiedOperands
        }));
        let mut decoder = Decoder::new(64, &[0x48, 0x2b, 0x18], DecoderOptions::NONE);
        let instruction = IcedInsn::try_from(decoder.decode()).expect("checked SUB decode");
        match performance_for_instruction_in(
            &loaded.database,
            &X86Microarchitecture::new("QUERY"),
            &instruction,
        ) {
            X86PerformanceQueryResult::Available { measurement, .. } => {
                assert_eq!(measurement.form, query_record.form);
                assert_eq!(
                    exact_cpi(&measurement.throughput.measured_loop),
                    Rational::new(5, 4).unwrap()
                );
                assert!(!measurement.field_provenance.is_empty());
                measurement.validate().expect("adapter record validates");
            }
            X86PerformanceQueryResult::UnknownMeasurement { reason, .. } => {
                panic!("normalized operands must be applicable, got {reason:?}")
            }
            other => panic!("expected one available query record, got {other:?}"),
        }
    }

    #[test]
    fn repeated_iforms_survive_when_scenarios_distinguish_them() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let repeated = artifacts
            .dataset
            .records
            .iter()
            .filter(|record| record.xed_iform == "SYN_REPEAT")
            .collect::<Vec<_>>();
        assert_eq!(repeated.len(), 2);
        assert_ne!(repeated[0].scenario, repeated[1].scenario);
        assert!(!artifacts
            .coverage
            .ambiguous_mappings
            .iter()
            .any(|mapping| mapping.xed_iform == "SYN_REPEAT"));

        let collapsed = artifacts
            .coverage
            .ambiguous_mappings
            .iter()
            .find(|mapping| mapping.xed_iform == "SYN_REPEAT_COLLAPSE")
            .expect("collapsed variants are reported");
        assert_eq!(collapsed.candidates.len(), 2);
        assert!(artifacts
            .dataset
            .records
            .iter()
            .all(|record| record.xed_iform != "SYN_REPEAT_COLLAPSE"));
    }

    #[test]
    fn individual_flag_access_overrides_aggregate_operand_direction() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let record = artifacts
            .dataset
            .records
            .iter()
            .find(|record| record.xed_iform == "SYN_FLAG_MIX")
            .expect("mixed flags record");
        let edges = &artifacts.dataset.latency_tables[record.latency as usize].mapped_edges;
        assert!(edges
            .iter()
            .any(|edge| matches!(edge.from, OperandRole::FlagInput { flag: Flag::Carry })));
        assert!(!edges
            .iter()
            .any(|edge| matches!(edge.from, OperandRole::FlagInput { flag: Flag::Zero })));
        assert!(edges
            .iter()
            .any(|edge| matches!(edge.to, OperandRole::FlagOutput { flag: Flag::Zero })));
        assert!(!edges
            .iter()
            .any(|edge| matches!(edge.to, OperandRole::FlagOutput { flag: Flag::Carry })));
    }

    #[test]
    fn crosswalk_rejects_any_columns_beyond_the_exact_contract() {
        let error =
            parse_crosswalk_csv("xed_iform,iced_code,mode,notes\nSYN,Add_r64_rm64,64,forbidden\n")
                .expect_err("four-column crosswalk must fail");
        assert!(error.to_string().contains("must contain exactly"));
    }

    #[test]
    fn compact_dataset_roundtrips_through_from_json_slice() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let restored = CompactDataset::from_json_slice(&artifacts.dataset_json)
            .expect("roundtrip through JSON must succeed");
        assert_eq!(restored, artifacts.dataset);
    }

    #[test]
    fn compact_dataset_reads_back_from_disk_and_drives_x86_query_database() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let temp_dir =
            std::env::temp_dir().join(format!("archsem-uops-info-loader-{}", std::process::id()));
        std::fs::create_dir_all(&temp_dir).expect("temp dir");
        let path = temp_dir.join("performance.json");
        std::fs::write(&path, &artifacts.dataset_json).expect("write compact json");
        let restored = CompactDataset::from_json_path(&path).expect("compact JSON load");
        assert_eq!(restored.metadata.schema_version, SCHEMA_VERSION);
        let expected = artifacts
            .dataset
            .load_x86_performance_database()
            .expect("adapter over live dataset");
        let load = load_x86_performance_database_from_path(&path)
            .expect("convenience loader must drive the x86 adapter");
        assert_eq!(load.database, expected.database);
        assert_eq!(load.skipped_records, expected.skipped_records);
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&temp_dir).ok();
    }

    #[test]
    fn compact_dataset_rejects_mismatched_schema_version() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let mut mutated = artifacts.dataset.clone();
        mutated.metadata.schema_version = "architectura.uops-info.vTOMORROW".to_string();
        let json = serde_json::to_vec(&mutated).expect("serialize mutated dataset");
        let error = CompactDataset::from_json_slice(&json)
            .expect_err("mismatched schema versions must not silently deserialize");
        assert!(
            error.to_string().contains("architectura.uops-info.v1"),
            "error mentions the expected schema version, got {error}",
        );
    }

    #[test]
    fn coverage_report_roundtrips_and_rejects_mismatched_schema() {
        let artifacts = generate(&fixture_config()).expect("synthetic import");
        let restored = CoverageReport::from_json_slice(&artifacts.coverage_json)
            .expect("valid coverage JSON round-trips");
        assert_eq!(restored, artifacts.coverage);

        let mut mutated = artifacts.coverage.clone();
        mutated.schema_version = "architectura.uops-info.coverage.v99".to_string();
        let json = serde_json::to_vec(&mutated).expect("serialize mutated coverage");
        let error = CoverageReport::from_json_slice(&json)
            .expect_err("mismatched coverage schema versions must not silently deserialize");
        assert!(
            error
                .to_string()
                .contains("architectura.uops-info.coverage.v1"),
            "error mentions the expected coverage schema version, got {error}",
        );
    }
}
