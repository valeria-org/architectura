mod format;
mod forward;
mod graph;
mod names;
mod sandbox;
mod sequence;

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use architectura::ir::{
    register_view, EffectBoundaryKind, EffectSummary, EffectSummaryConfig, Fragment, Function,
    RtlEmitter, WriteKind,
};
use architectura::record::ActionRecorder;
use architectura::simplify::{
    analyze_demanded_bits, analyze_known_bits, register_bit_effects,
    simplify_fragment_with_summary, OutputDemand,
};
use architectura_core::{
    lookup_checked, ArchManifest, BinaryMode, ChoiceDomain, ChoiceKind, CpuMode, DecodeContext,
    DecodeFeature, Decoder, EnabledFeatures, InsnView, IrEmitter, LiftCtx, LiftError,
    NoDecodeState, NoState, RegisterDesc, RegisterWritePolicy, ResourceLimits, SemEntry,
    SemProgram, SemanticControl, SemanticFidelity, UnsupportedSemanticsReason, ValidatedInsn,
};
use serde::{Deserialize, Serialize};

use crate::format::{
    demand_mask_pattern, format_bytes_hex, format_fragment_rtl, known_bits_pattern, known_one_hex,
    known_zero_hex, limbs_to_dec, limbs_to_hex,
};
use crate::names::{register_name, ArchFamily};

// ── C-ABI Wasm Bridge ────────────────────────────────────────────────────

/// Allocate `len` bytes in Wasm linear memory for host-to-guest transfers.
/// Returns a valid non-null pointer even when `len == 0`.
#[unsafe(no_mangle)]
pub extern "C" fn playground_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Free a buffer previously allocated by [`playground_alloc`].
///
/// # Safety
///
/// If `len > 0`, `ptr` must have been returned by `playground_alloc(len)` and
/// must not have been freed already.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn playground_free(ptr: *mut u8, len: usize) {
    if len == 0 || ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ptr` came from `playground_alloc(len)` and is still live.
    unsafe {
        drop(Vec::from_raw_parts(ptr, 0, len));
    }
}

/// Analyze bytecode described by a UTF-8 JSON request at `[req_ptr..req_ptr + req_len]`.
/// Writes the output byte length to `out_len` and returns a newly allocated UTF-8 JSON
/// buffer (to be released by the caller via `playground_free(out_ptr, out_len)`).
///
/// # Safety
///
/// `req_ptr` must be readable for `req_len` bytes when `req_len > 0`, and
/// `out_len` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn playground_analyze(
    req_ptr: *const u8,
    req_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    if out_len.is_null() {
        return std::ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input_bytes = if req_len == 0 {
            &[][..]
        } else if req_ptr.is_null() {
            return error_json("null request pointer with non-zero length");
        } else {
            // SAFETY: Caller guarantees `req_ptr` is readable for `req_len` bytes.
            unsafe { std::slice::from_raw_parts(req_ptr, req_len) }
        };
        let input = match std::str::from_utf8(input_bytes) {
            Ok(s) => s,
            Err(err) => return error_json(&format!("invalid UTF-8 request: {err}")),
        };
        analyze_json(input)
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => error_json("internal panic while analyzing bytecode"),
    };
    let bytes = json.into_bytes();
    let len = bytes.len();
    let ptr = playground_alloc(len);
    if len > 0 {
        // SAFETY: `ptr` was just allocated with capacity `len`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, len);
        }
    }
    // SAFETY: `out_len` was verified non-null above.
    unsafe {
        *out_len = len;
    }
    ptr
}

// ── Public Rust Entrypoint ───────────────────────────────────────────────

#[derive(Deserialize)]
struct AnalyzeRequest {
    arch: String,
    #[serde(default)]
    base: Option<BaseAddress>,
    hex: String,
    #[serde(default)]
    sequence: Option<sequence::SequenceOptions>,
    #[serde(default)]
    sandbox: Option<sandbox::SandboxConfig>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum BaseAddress {
    Num(u64),
    Text(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetArch {
    X86_64,
    X86_32,
    X86_16,
    Aarch64,
    Evm,
    Wasm,
}

impl TargetArch {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "x86_64" | "x86-64" | "amd64" | "long64" => Ok(Self::X86_64),
            "x86_32" | "x86-32" | "x86" | "i386" | "prot32" => Ok(Self::X86_32),
            "x86_16" | "x86-16" | "real16" => Ok(Self::X86_16),
            "aarch64" | "arm64" | "a64" => Ok(Self::Aarch64),
            "evm" => Ok(Self::Evm),
            "wasm" | "webassembly" => Ok(Self::Wasm),
            other => Err(format!("unsupported architecture: {other:?}")),
        }
    }

    fn canonical_name(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::X86_32 => "x86_32",
            Self::X86_16 => "x86_16",
            Self::Aarch64 => "aarch64",
            Self::Evm => "evm",
            Self::Wasm => "wasm",
        }
    }

    fn default_base(self) -> u64 {
        match self {
            Self::X86_64 | Self::X86_32 | Self::X86_16 | Self::Aarch64 => 0x401000,
            Self::Evm | Self::Wasm => 0,
        }
    }
}

/// Analyze bytecode from a JSON request string and return a JSON response string.
pub fn analyze_json(input: &str) -> String {
    match analyze_inner(input) {
        Ok(resp) => serde_json::to_string(&resp)
            .unwrap_or_else(|err| error_json(&format!("serialization failed: {err}"))),
        Err(err) => error_json(&err),
    }
}

fn error_json(message: &str) -> String {
    serde_json::to_string(&ErrorResponse {
        ok: false,
        error: message.to_string(),
    })
    .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"serialization error\"}".to_string())
}

fn analyze_inner(input: &str) -> Result<AnalyzeResponse, String> {
    let req: AnalyzeRequest =
        serde_json::from_str(input).map_err(|err| format!("invalid JSON request: {err}"))?;
    let arch = TargetArch::parse(&req.arch)?;
    let base_va = parse_base(req.base.as_ref(), arch.default_base())?;
    let bytes = parse_hex_bytes(&req.hex)?;
    if bytes.is_empty() {
        return Err("bytecode input is empty".to_string());
    }
    if bytes.len() > 64 * 1024 {
        return Err("bytecode input exceeds 64 KiB playground limit".to_string());
    }

    let seq_opts = req.sequence.unwrap_or_default();
    let sandbox_cfg = req.sandbox.unwrap_or_default();

    match arch {
        TargetArch::X86_64 => analyze_x86(
            arch,
            architectura::x86::LONG64,
            "LONG64",
            &bytes,
            base_va,
            &seq_opts,
            &sandbox_cfg,
        ),
        TargetArch::X86_32 => analyze_x86(
            arch,
            architectura::x86::PROT32,
            "PROT32",
            &bytes,
            base_va,
            &seq_opts,
            &sandbox_cfg,
        ),
        TargetArch::X86_16 => analyze_x86(
            arch,
            architectura::x86::REAL16,
            "REAL16",
            &bytes,
            base_va,
            &seq_opts,
            &sandbox_cfg,
        ),
        TargetArch::Aarch64 => analyze_aarch64(arch, &bytes, base_va, &seq_opts, &sandbox_cfg),
        TargetArch::Evm => analyze_evm(arch, &bytes, base_va, &seq_opts, &sandbox_cfg),
        TargetArch::Wasm => analyze_wasm(arch, &bytes, base_va, &seq_opts, &sandbox_cfg),
    }
}

fn parse_base(base: Option<&BaseAddress>, default: u64) -> Result<u64, String> {
    match base {
        None => Ok(default),
        Some(BaseAddress::Num(v)) => Ok(*v),
        Some(BaseAddress::Text(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(default);
            }
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16)
                    .map_err(|err| format!("invalid base address {trimmed:?}: {err}"))
            } else {
                trimmed
                    .parse::<u64>()
                    .map_err(|err| format!("invalid base address {trimmed:?}: {err}"))
            }
        }
    }
}

fn parse_hex_bytes(input: &str) -> Result<Vec<u8>, String> {
    let mut cleaned = String::with_capacity(input.len());
    for raw_line in input.lines() {
        let mut line = raw_line;
        if let Some(idx) = line.find("//") {
            line = &line[..idx];
        }
        if let Some(idx) = line.find('#') {
            line = &line[..idx];
        }
        if let Some(idx) = line.find(';') {
            line = &line[..idx];
        }
        let replaced = line
            .replace("0x", " ")
            .replace("0X", " ")
            .replace("\\x", " ")
            .replace("\\X", " ");
        for ch in replaced.chars() {
            if ch.is_ascii_hexdigit() {
                cleaned.push(ch);
            } else if ch.is_ascii_whitespace() || matches!(ch, ',' | ':' | '-' | '_') {
                continue;
            } else {
                return Err(format!("unexpected character {ch:?} in hex bytecode"));
            }
        }
    }
    if !cleaned.len().is_multiple_of(2) {
        return Err(format!(
            "odd number of hex digits ({}): expected complete byte pairs",
            cleaned.len()
        ));
    }
    let mut out = Vec::with_capacity(cleaned.len() / 2);
    for pair in cleaned.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(pair).map_err(|e| e.to_string())?;
        let byte = u8::from_str_radix(s, 16).map_err(|e| format!("invalid hex byte {s:?}: {e}"))?;
        out.push(byte);
    }
    Ok(out)
}

// ── Serialized Response Models ───────────────────────────────────────────

#[derive(Serialize)]
struct ErrorResponse {
    ok: bool,
    error: String,
}

#[derive(Serialize)]
struct AnalyzeResponse {
    ok: bool,
    arch: String,
    mode: String,
    base_va: String,
    byte_len: usize,
    summary: StreamSummary,
    instructions: Vec<InstructionReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cfg_blocks: Option<Vec<CfgBlockInfo>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sequence: Option<sequence::SequencePipelineReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    execution: Option<sandbox::ExecutionTraceReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<String>,
}

#[derive(Serialize)]
struct StreamSummary {
    instruction_count: usize,
    lifted_count: usize,
    raw_rtl_nodes: usize,
    simplified_rtl_nodes: usize,
    rules_fired: usize,
}

#[derive(Serialize)]
struct CfgBlockInfo {
    block_id: u32,
    start_address: String,
    fragment_count: usize,
    terminator: String,
}

#[derive(Serialize)]
struct InstructionReport {
    index: usize,
    address: String,
    raw_hex: String,
    byte_len: usize,
    disassembly: String,
    mnemonic: String,
    decoder_form: String,
    profiles: Vec<String>,
    operand_width: u16,
    flow_control: String,
    lift_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    lift_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    block_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sem_program: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    analysis: Option<FragmentAnalysisReport>,
}

#[derive(Serialize)]
struct FragmentAnalysisReport {
    raw_rtl: Vec<String>,
    raw_control: String,
    simplified_rtl: Vec<String>,
    simplified_control: String,
    simplifier: SimplifierSummary,
    known_bits: Vec<KnownBitsEntry>,
    demanded_bits: Vec<DemandedBitsEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    demand_unsupported_reason: Option<String>,
    register_reads: Vec<RegisterReadEntry>,
    register_writes: Vec<RegisterWriteEntry>,
    indexed_register_access: bool,
    fidelity: FidelityReport,
    effects: EffectsReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    recorded_json: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct SimplifierSummary {
    outcome: String,
    raw_nodes: usize,
    simplified_nodes: usize,
    reduction_pct: f64,
    iterations: usize,
    nodes_visited: usize,
    nodes_aliased: usize,
    nodes_replaced: usize,
    dead_nodes_eliminated: usize,
    aliases: Vec<AliasEntry>,
    fired_rules: Vec<RuleFireInfo>,
}

#[derive(Serialize)]
struct AliasEntry {
    from: String,
    to: String,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct RuleFireInfo {
    pub(crate) rule: String,
    pub(crate) applied: usize,
    pub(crate) considered: usize,
    pub(crate) declined: usize,
    pub(crate) choice_sensitive: usize,
    pub(crate) potentially_invalid: usize,
}

#[derive(Serialize)]
struct KnownBitsEntry {
    value: String,
    bits: u16,
    pattern: String,
    known_zeros_hex: String,
    known_ones_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    known_const_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    known_const_dec: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unsigned_range: Option<UnsignedRangeEntry>,
    choice_dependent: bool,
    may_be_invalid: bool,
}

#[derive(Serialize)]
struct UnsignedRangeEntry {
    min_hex: String,
    max_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_dec: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_dec: Option<String>,
}

#[derive(Serialize)]
struct DemandedBitsEntry {
    value: String,
    width: u16,
    demanded_bits: u16,
    total_bits: u16,
    mask_hex: String,
    pattern: String,
}

#[derive(Serialize)]
struct RegisterReadEntry {
    register: String,
    parent_register: String,
    offset: u16,
    bits: u16,
    demanded_bits: u16,
    total_bits: u16,
    mask_hex: String,
    pattern: String,
}

#[derive(Serialize)]
struct RegisterWriteEntry {
    register: String,
    parent_register: String,
    parent_bits: u16,
    offset: u16,
    bits: u16,
    policy: String,
    write_kind: String,
    conditional: bool,
    written_mask_hex: String,
    preserved_mask_hex: String,
    known_zero_mask_hex: String,
    known_one_mask_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    known_const_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unsigned_range: Option<UnsignedRangeEntry>,
    choice_dependent: bool,
    may_be_invalid: bool,
}

#[derive(Serialize)]
struct FidelityReport {
    coverage: String,
    determinism: String,
    approximation: String,
    choice_kinds: Vec<String>,
    facets: Vec<String>,
    reasons: Vec<String>,
    evidence: Vec<String>,
    terminal_coverage: String,
    terminal_determinism: String,
}

#[derive(Serialize)]
struct EffectsReport {
    register_reads: Vec<String>,
    register_writes: Vec<EffectRegWrite>,
    preserved_registers_count: usize,
    memory_effects: Vec<MemoryEffectEntry>,
    faults: Vec<String>,
    choices: Vec<ChoiceEntry>,
    requirements: Vec<String>,
}

#[derive(Serialize)]
struct EffectRegWrite {
    register: String,
    policy: String,
    conditional: bool,
    discarded: bool,
    architecturally_undefined: bool,
    choice_kinds: Vec<String>,
}

#[derive(Serialize)]
struct MemoryEffectEntry {
    kind: String,
    space: String,
    addr_width_bits: u16,
    data_width_bits: u16,
    endian: String,
    ordering: String,
    atomicity: String,
    fault_policy: String,
    fault_reporting: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    atomic_op: Option<String>,
}

#[derive(Serialize)]
struct ChoiceEntry {
    value: String,
    kind: String,
    scope: String,
    bits: u16,
    domain: String,
}

// ── Shared Fragment Analysis Pipeline ────────────────────────────────────

fn all_features(manifest: &ArchManifest) -> Result<EnabledFeatures, String> {
    let iter = (0..manifest.extensions.len()).map(|i| DecodeFeature(i as u16));
    EnabledFeatures::try_from_iter(iter, &ResourceLimits::STANDARD)
        .map_err(|err| format!("failed to build decode features: {err}"))
}

fn resolve_profile_names(
    manifest: &ArchManifest,
    ids: &[architectura_core::ArchitectureProfileId],
) -> Vec<String> {
    ids.iter()
        .filter_map(|id| {
            manifest
                .architecture_profile(*id)
                .map(|p| p.name.to_string())
        })
        .collect()
}

fn analyze_fragment(
    raw: &Fragment,
    manifest: &ArchManifest,
    family: ArchFamily,
) -> Result<FragmentAnalysisReport, String> {
    let (raw_rtl, raw_control) = format_fragment_rtl(raw, family);

    let mut simplified = raw.clone();
    let report = simplify_fragment_with_summary(
        &mut simplified,
        EffectSummaryConfig::with_manifest(manifest, &[]),
    )
    .map_err(|err| format!("simplification failed: {err}"))?;
    let (simplified_rtl, simplified_control) = format_fragment_rtl(&simplified, family);

    let raw_nodes = raw.nodes.len();
    let simplified_nodes = simplified.nodes.len();
    let reduction_pct = if raw_nodes == 0 {
        0.0
    } else {
        let removed = raw_nodes.saturating_sub(simplified_nodes) as f64;
        ((removed / raw_nodes as f64) * 1000.0).round() / 10.0
    };

    let aliases = report
        .aliases
        .iter()
        .map(|(from, to)| AliasEntry {
            from: format!("v{}", from.0),
            to: format!("v{}", to.0),
        })
        .collect();

    let fired_rules = report
        .stats
        .rules
        .decisions()
        .filter(|(_, d)| d.applied > 0)
        .map(|(rule, d)| RuleFireInfo {
            rule: format!("{rule:?}"),
            applied: d.applied,
            considered: d.considered,
            declined: d.declined,
            choice_sensitive: d.choice_sensitive,
            potentially_invalid: d.potentially_invalid,
        })
        .collect();

    let simplifier = SimplifierSummary {
        outcome: format!("{:?}", report.outcome),
        raw_nodes,
        simplified_nodes,
        reduction_pct,
        iterations: report.stats.iterations,
        nodes_visited: report.stats.nodes_visited,
        nodes_aliased: report.stats.nodes_aliased,
        nodes_replaced: report.stats.nodes_replaced,
        dead_nodes_eliminated: report.stats.dead_nodes_eliminated,
        aliases,
        fired_rules,
    };

    let known_analysis = analyze_known_bits(&simplified)
        .map_err(|err| format!("known-bits analysis failed: {err}"))?;
    let known_bits = known_analysis
        .iter()
        .map(|(vid, facts)| {
            let bits = facts.known.width();
            let known_const_hex = facts
                .known
                .constant_limbs()
                .map(|limbs| limbs_to_hex(limbs, bits));
            let known_const_dec = facts
                .known
                .constant_limbs()
                .and_then(|limbs| limbs_to_dec(limbs, bits));
            let unsigned_range = facts.unsigned_range.map(|r| UnsignedRangeEntry {
                min_hex: limbs_to_hex(r.minimum_limbs(), bits),
                max_hex: limbs_to_hex(r.maximum_limbs(), bits),
                min_dec: limbs_to_dec(r.minimum_limbs(), bits),
                max_dec: limbs_to_dec(r.maximum_limbs(), bits),
            });
            KnownBitsEntry {
                value: format!("v{}", vid.0),
                bits,
                pattern: known_bits_pattern(&facts.known),
                known_zeros_hex: known_zero_hex(&facts.known),
                known_ones_hex: known_one_hex(&facts.known),
                known_const_hex,
                known_const_dec,
                unsigned_range,
                choice_dependent: facts.choice_dependent,
                may_be_invalid: facts.may_be_invalid,
            }
        })
        .collect();

    let demand = OutputDemand::default();
    let mut demanded_bits = Vec::new();
    let mut register_reads = Vec::new();
    let mut register_writes = Vec::new();
    let mut indexed_register_access = false;
    let mut demand_unsupported_reason = None;

    match (
        analyze_demanded_bits(&simplified, &demand),
        register_bit_effects(&simplified, &demand),
    ) {
        (Ok(dem), Ok(reg_fx)) => {
            demanded_bits = dem
                .iter()
                .map(|(vid, mask)| DemandedBitsEntry {
                    value: format!("v{}", vid.0),
                    width: mask.width(),
                    demanded_bits: mask.count(),
                    total_bits: mask.width(),
                    mask_hex: limbs_to_hex(mask.limbs(), mask.width()),
                    pattern: demand_mask_pattern(&mask),
                })
                .collect();

            indexed_register_access = reg_fx.indexed_access;

            register_reads = reg_fx
                .reads
                .iter()
                .map(|read| {
                    let view = register_view(read.register, &manifest.register_file);
                    let parent_desc = RegisterDesc::new(view.parent.id, view.parent.bits);
                    RegisterReadEntry {
                        register: register_name(family, read.register),
                        parent_register: register_name(family, parent_desc),
                        offset: read.register.id.offset,
                        bits: read.register.bits,
                        demanded_bits: read.demanded.count(),
                        total_bits: read.demanded.width(),
                        mask_hex: limbs_to_hex(read.demanded.limbs(), read.demanded.width()),
                        pattern: demand_mask_pattern(&read.demanded),
                    }
                })
                .collect();

            register_writes = reg_fx
                .writes
                .iter()
                .map(|w| build_register_write_entry(w, manifest, family))
                .collect();
        }
        (Err(architectura::simplify::AnalysisError::UnsupportedDemand { reason }), _)
        | (_, Err(architectura::simplify::AnalysisError::UnsupportedDemand { reason })) => {
            demand_unsupported_reason = Some(reason.to_string());
        }
        (Err(err), _) | (_, Err(err)) => {
            demand_unsupported_reason = Some(err.to_string());
        }
    }

    let fidelity_analysis = simplified
        .analyze_fidelity()
        .map_err(|err| format!("fidelity analysis failed: {err}"))?;
    let decl = fidelity_analysis.declaration();
    let term = fidelity_analysis.terminal();
    let summary = EffectSummary::from_fragment(
        &simplified,
        EffectSummaryConfig::with_manifest(manifest, &[]),
    )
    .map_err(|err| format!("effect summary failed: {err}"))?;
    let eff_fid = summary.effective_fidelity();

    let fidelity = FidelityReport {
        coverage: format!("{:?}", eff_fid.coverage),
        determinism: format!("{:?}", eff_fid.determinism),
        approximation: format!("{:?}", eff_fid.approximation),
        choice_kinds: choice_kind_names(eff_fid.choice_kinds),
        facets: facet_names(eff_fid.facets),
        reasons: eff_fid.reasons.codes().map(|c| format!("{c:?}")).collect(),
        evidence: evidence_names(decl.evidence),
        terminal_coverage: format!("{:?}", term.coverage),
        terminal_determinism: format!("{:?}", term.determinism),
    };

    let effects = build_effects_report(&summary, family);
    let recorded_json = record_fragment(&simplified);

    Ok(FragmentAnalysisReport {
        raw_rtl,
        raw_control,
        simplified_rtl,
        simplified_control,
        simplifier,
        known_bits,
        demanded_bits,
        demand_unsupported_reason,
        register_reads,
        register_writes,
        indexed_register_access,
        fidelity,
        effects,
        recorded_json,
    })
}

fn build_register_write_entry(
    w: &architectura::simplify::RegisterWriteFacts,
    manifest: &ArchManifest,
    family: ArchFamily,
) -> RegisterWriteEntry {
    let mut view = register_view(w.register, &manifest.register_file);
    match w.policy {
        RegisterWritePolicy::Default => {}
        RegisterWritePolicy::Merge if view.bits < view.parent.bits => view.write = WriteKind::Merge,
        RegisterWritePolicy::ZeroUpper if view.bits < view.parent.bits => {
            view.write = WriteKind::ZeroExtend;
        }
        RegisterWritePolicy::Merge | RegisterWritePolicy::ZeroUpper => {}
    }

    let parent_desc = RegisterDesc::new(view.parent.id, view.parent.bits);
    let parent_bits = view.parent.bits;
    let limb_count = usize::from(parent_bits).div_ceil(64).max(1);

    let full_mask = |bits: u16| -> Vec<u64> {
        let count = usize::from(bits).div_ceil(64).max(1);
        let mut out = vec![0u64; count];
        for (i, limb) in out.iter_mut().enumerate() {
            let rem = usize::from(bits).saturating_sub(i * 64);
            *limb = if rem >= 64 {
                u64::MAX
            } else if rem == 0 {
                0
            } else {
                (1u64 << rem) - 1
            };
        }
        out
    };

    let set_bit = |limbs: &mut [u64], bit: u16| {
        let idx = usize::from(bit / 64);
        if let Some(slot) = limbs.get_mut(idx) {
            *slot |= 1u64 << (bit % 64);
        }
    };

    let all_parent = full_mask(parent_bits);
    let mut written = vec![0u64; limb_count];
    let mut preserved = vec![0u64; limb_count];
    let mut known_zero = vec![0u64; limb_count];
    let mut known_one = vec![0u64; limb_count];

    let val_width = w.facts.known.width();
    let get_val_zero = |b: u16| -> bool {
        let limb = usize::from(b / 64);
        w.facts.known.known_zero_limb(limb).unwrap_or(0) & (1u64 << (b % 64)) != 0
    };
    let get_val_one = |b: u16| -> bool {
        let limb = usize::from(b / 64);
        w.facts.known.known_one_limb(limb).unwrap_or(0) & (1u64 << (b % 64)) != 0
    };

    match view.write {
        WriteKind::Replace | WriteKind::Exact => {
            written = all_parent;
            for b in 0..val_width.min(parent_bits) {
                if get_val_zero(b) {
                    set_bit(&mut known_zero, b);
                }
                if get_val_one(b) {
                    set_bit(&mut known_one, b);
                }
            }
        }
        WriteKind::ZeroExtend => {
            written = all_parent;
            for pb in 0..parent_bits {
                if pb >= view.offset && pb < view.offset.saturating_add(view.bits) {
                    let vb = pb - view.offset;
                    if vb < val_width {
                        if get_val_zero(vb) {
                            set_bit(&mut known_zero, pb);
                        }
                        if get_val_one(vb) {
                            set_bit(&mut known_one, pb);
                        }
                    }
                } else {
                    set_bit(&mut known_zero, pb);
                }
            }
        }
        WriteKind::Merge => {
            for pb in 0..parent_bits {
                if pb >= view.offset && pb < view.offset.saturating_add(view.bits) {
                    set_bit(&mut written, pb);
                    let vb = pb - view.offset;
                    if vb < val_width {
                        if get_val_zero(vb) {
                            set_bit(&mut known_zero, pb);
                        }
                        if get_val_one(vb) {
                            set_bit(&mut known_one, pb);
                        }
                    }
                } else {
                    set_bit(&mut preserved, pb);
                }
            }
        }
    }

    let known_const_hex = w
        .facts
        .known
        .constant_limbs()
        .map(|limbs| limbs_to_hex(limbs, val_width));
    let unsigned_range = w.facts.unsigned_range.map(|r| UnsignedRangeEntry {
        min_hex: limbs_to_hex(r.minimum_limbs(), val_width),
        max_hex: limbs_to_hex(r.maximum_limbs(), val_width),
        min_dec: limbs_to_dec(r.minimum_limbs(), val_width),
        max_dec: limbs_to_dec(r.maximum_limbs(), val_width),
    });

    RegisterWriteEntry {
        register: register_name(family, w.register),
        parent_register: register_name(family, parent_desc),
        parent_bits,
        offset: view.offset,
        bits: w.register.bits,
        policy: format!("{:?}", w.policy),
        write_kind: format!("{:?}", view.write),
        conditional: w.conditional,
        written_mask_hex: limbs_to_hex(&written, parent_bits),
        preserved_mask_hex: limbs_to_hex(&preserved, parent_bits),
        known_zero_mask_hex: limbs_to_hex(&known_zero, parent_bits),
        known_one_mask_hex: limbs_to_hex(&known_one, parent_bits),
        known_const_hex,
        unsigned_range,
        choice_dependent: w.facts.choice_dependent,
        may_be_invalid: w.facts.may_be_invalid,
    }
}

fn build_effects_report(summary: &EffectSummary, family: ArchFamily) -> EffectsReport {
    let mut register_reads: Vec<String> = summary
        .register_reads()
        .map(|(_, r)| register_name(family, r.access.register))
        .collect();
    register_reads.sort();
    register_reads.dedup();

    let register_writes = summary
        .register_writes()
        .map(|(_, w)| EffectRegWrite {
            register: register_name(family, w.access.register),
            policy: format!("{:?}", w.policy),
            conditional: w.condition.is_some(),
            discarded: w.discarded,
            architecturally_undefined: w.influence.architecturally_undefined,
            choice_kinds: choice_kind_names(w.influence.choice_kinds),
        })
        .collect();

    let memory_effects = summary
        .memory_effects()
        .map(|(_, m)| {
            let req = m.contract.request();
            MemoryEffectEntry {
                kind: format!("{:?}", m.kind),
                space: format!("{:?}", req.address_space),
                addr_width_bits: req.address_width_bits,
                data_width_bits: req.data_width_bits,
                endian: format!("{:?}", req.endian),
                ordering: format!("{:?}", req.ordering),
                atomicity: format!("{:?}", req.atomicity),
                fault_policy: format!("{:?}", req.may_fault),
                fault_reporting: m.fault_reporting,
                atomic_op: m.atomic_op.map(|op| format!("{op:?}")),
            }
        })
        .collect();

    let faults = summary
        .fault_behaviors()
        .map(|(_, fb)| format!("{fb:?}"))
        .collect();

    let mut choices = Vec::new();
    let mut requirements = Vec::new();
    for b in summary.boundaries() {
        match &b.kind {
            EffectBoundaryKind::Uncertainty(architectura::ir::UncertaintyEffect::Choice {
                output,
                spec,
            }) => {
                choices.push(ChoiceEntry {
                    value: format!("v{}", output.value.0),
                    kind: format!("{:?}", spec.request.kind),
                    scope: format!("{:?}", spec.request.scope),
                    bits: spec.request.bits,
                    domain: format_choice_domain(&spec.request.domain),
                });
            }
            EffectBoundaryKind::Requirement(req) => {
                requirements.push(format!("v{}: {}", req.predicate.value.0, req.reason));
            }
            _ => {}
        }
    }

    EffectsReport {
        register_reads,
        register_writes,
        preserved_registers_count: summary.preserved_registers().len(),
        memory_effects,
        faults,
        choices,
        requirements,
    }
}

fn format_choice_domain(domain: &ChoiceDomain) -> String {
    match domain {
        ChoiceDomain::Any => "Any".to_string(),
        ChoiceDomain::Masked {
            known_zero,
            known_one,
        } => format!("Masked(zero={known_zero:?}, one={known_one:?})"),
        ChoiceDomain::UnsignedRange { min, max } => format!("UnsignedRange({min:?}..={max:?})"),
        ChoiceDomain::Finite(alts) => format!("Finite({} alternatives)", alts.len()),
        _ => format!("{domain:?}"),
    }
}

fn choice_kind_names(kinds: architectura_core::ChoiceKinds) -> Vec<String> {
    const ALL: [(ChoiceKind, &str); 6] = [
        (ChoiceKind::Unspecified, "Unspecified"),
        (
            ChoiceKind::ConstrainedUnpredictable,
            "ConstrainedUnpredictable",
        ),
        (ChoiceKind::ImplementationDefined, "ImplementationDefined"),
        (ChoiceKind::Environment, "Environment"),
        (ChoiceKind::Entropy, "Entropy"),
        (ChoiceKind::Uninitialized, "Uninitialized"),
    ];
    ALL.iter()
        .filter(|(k, _)| kinds.contains_kind(*k))
        .map(|(_, name)| (*name).to_string())
        .collect()
}

fn facet_names(facets: architectura_core::ObservableFacets) -> Vec<String> {
    use architectura_core::ObservableFacets as F;
    const ALL: [(F, &str); 10] = [
        (F::REGISTERS, "Registers"),
        (F::FLAGS, "Flags"),
        (F::MEMORY, "Memory"),
        (F::CONTROL, "Control"),
        (F::FAULTS, "Faults"),
        (F::ORDERING, "Ordering"),
        (F::EXTERNAL, "External"),
        (F::FP_STATUS, "FpStatus"),
        (F::DECODE_CONTEXT, "DecodeContext"),
        (F::PROGRESS, "Progress"),
    ];
    ALL.iter()
        .filter(|(flag, _)| facets.contains(*flag))
        .map(|(_, name)| (*name).to_string())
        .collect()
}

fn evidence_names(ev: architectura_core::ValidationEvidence) -> Vec<String> {
    use architectura_core::ValidationEvidence as E;
    const ALL: [(E, &str); 10] = [
        (E::SPECIFICATION_REVIEW, "SpecificationReview"),
        (E::STATIC_VERIFICATION, "StaticVerification"),
        (E::EXECUTABLE_REFERENCE, "ExecutableReference"),
        (E::INDEPENDENT_MODEL, "IndependentModel"),
        (E::HARDWARE_DIFFERENTIAL, "HardwareDifferential"),
        (E::FORMAL_CHECKING, "FormalChecking"),
        (E::EXHAUSTIVE_SMALL_WIDTH, "ExhaustiveSmallWidth"),
        (E::RANDOMIZED_WIDE, "RandomizedWide"),
        (E::PROPERTY_TESTED, "PropertyTested"),
        (E::BACKEND_CONFORMANCE, "BackendConformance"),
    ];
    ALL.iter()
        .filter(|(flag, _)| ev.contains(*flag))
        .map(|(_, name)| (*name).to_string())
        .collect()
}

fn record_fragment(fragment: &Fragment) -> Option<serde_json::Value> {
    let mut recorder = ActionRecorder::new();
    let replayed = fragment.replay_with_values(&mut recorder).ok()?;
    let recorded = recorder.finish(replayed.into_control()).ok()?;
    serde_json::to_value(&recorded).ok()
}

fn display_program_string(program: &SemProgram) -> String {
    architectura_core::display_sem_program(program).to_string()
}

// ── Shared Sequence & Execution Helper ───────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn analyze_native_sequence(
    lifter_arch: architectura::lifter::TargetArch,
    bytes: &[u8],
    base_va: u64,
    instructions: &mut [InstructionReport],
    manifest: &'static ArchManifest,
    family: ArchFamily,
    seq_opts: &sequence::SequenceOptions,
    sandbox_cfg: &sandbox::SandboxConfig,
) -> (
    Option<Vec<CfgBlockInfo>>,
    Option<sequence::SequencePipelineReport>,
    Option<sandbox::ExecutionTraceReport>,
) {
    let mut meta_by_addr: BTreeMap<u64, sequence::FragmentMeta> = BTreeMap::new();
    for insn in instructions.iter() {
        if let Ok(va) = u64::from_str_radix(insn.address.trim_start_matches("0x"), 16) {
            meta_by_addr.insert(
                va,
                sequence::FragmentMeta {
                    insn_index: insn.index,
                    byte_len: if insn.lift_status == "decode_error" {
                        0
                    } else {
                        insn.byte_len
                    },
                    disassembly: insn.disassembly.clone(),
                    mnemonic: insn.mnemonic.clone(),
                },
            );
        }
    }

    let Ok(lifter) = architectura::lifter::Lifter::builder(lifter_arch).build() else {
        return (None, None, None);
    };

    let func = match lifter.discover_slice(bytes, base_va, base_va) {
        Ok(lifted) => lifted.function,
        Err(architectura::lifter::LifterError::Cfg(failure)) => {
            if failure.function.blocks().is_empty() {
                return (None, None, None);
            }
            failure.function
        }
        Err(_) => return (None, None, None),
    };

    let mut addr_to_block = BTreeMap::new();
    let mut cfg_blocks = Vec::new();
    for (block_id, block) in func.blocks() {
        cfg_blocks.push(CfgBlockInfo {
            block_id: block_id.0,
            start_address: format!("{:#x}", block.start_address),
            fragment_count: block.fragments.len(),
            terminator: format!("{:?}", block.terminator),
        });
        for frag in &block.fragments {
            if let Some(a) = frag.source_address {
                addr_to_block.insert(a, block_id.0);
            }
        }
    }
    for insn in instructions.iter_mut() {
        if let Ok(va) = u64::from_str_radix(insn.address.trim_start_matches("0x"), 16)
            && let Some(&bid) = addr_to_block.get(&va)
        {
            insn.block_id = Some(bid);
        }
    }

    let mapped = (sandbox_cfg.map_code && seq_opts.forward_memory)
        .then(|| forward::MappedImage::new(base_va, bytes, sandbox_cfg));
    let seq_report = sequence::run_sequence_pipeline(
        &func,
        &meta_by_addr,
        manifest,
        family,
        seq_opts,
        mapped.as_ref(),
    );
    let exec_report = sandbox::execute_function_trace(
        &func,
        &meta_by_addr,
        manifest,
        family,
        sandbox_cfg,
        sandbox_cfg.map_code.then_some((base_va, bytes)),
    );

    (
        (!cfg_blocks.is_empty()).then_some(cfg_blocks),
        Some(seq_report),
        Some(exec_report),
    )
}

// ── x86 / x86-64 Frontend ────────────────────────────────────────────────

fn analyze_x86(
    arch: TargetArch,
    mode: CpuMode,
    mode_name: &str,
    bytes: &[u8],
    base_va: u64,
    seq_opts: &sequence::SequenceOptions,
    sandbox_cfg: &sandbox::SandboxConfig,
) -> Result<AnalyzeResponse, String> {
    use architectura::x86::decode::IcedX86Decoder;
    use architectura::x86::{profile_of, X86_MANIFEST, X86_SEMANTICS};
    use iced_x86::Formatter as _;

    let features = all_features(&X86_MANIFEST)?;
    let decode_ctx = DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .map_err(|err| format!("decode context failed: {err}"))?;
    let profile = profile_of(mode).ok_or_else(|| format!("unknown x86 mode {mode_name}"))?;

    let mut formatter = iced_x86::IntelFormatter::new();
    let opts = formatter.options_mut();
    opts.set_first_operand_char_index(0);
    opts.set_hex_prefix("0x");
    opts.set_hex_suffix("");
    opts.set_branch_leading_zeros(false);
    opts.set_show_branch_size(false);
    opts.set_space_after_operand_separator(true);
    opts.set_uppercase_hex(false);

    let mut offset = 0usize;
    let mut index = 0usize;
    let mut instructions = Vec::new();
    let mut raw_rtl_nodes = 0usize;
    let mut simplified_rtl_nodes = 0usize;
    let mut rules_fired = 0usize;
    let mut lifted_count = 0usize;

    while offset < bytes.len() {
        let va = base_va.wrapping_add(offset as u64);
        let slice = &bytes[offset..];
        let outcome = match IcedX86Decoder.decode(slice, va, &decode_ctx) {
            Ok(outcome) => outcome,
            Err(err) => {
                instructions.push(InstructionReport {
                    index,
                    address: format!("{va:#x}"),
                    raw_hex: format_bytes_hex(slice),
                    byte_len: slice.len(),
                    disassembly: "<decode error>".to_string(),
                    mnemonic: "INVALID".to_string(),
                    decoder_form: "DecodeFailure".to_string(),
                    profiles: Vec::new(),
                    operand_width: 0,
                    flow_control: "None".to_string(),
                    lift_status: "decode_error".to_string(),
                    lift_error: Some(format!("{err:?}")),
                    block_id: None,
                    sem_program: None,
                    analysis: None,
                });
                break;
            }
        };

        let insn = outcome.instruction;
        let native = insn.instruction();
        let insn_len = insn.byte_len().max(1).min(slice.len());
        let raw_hex = format_bytes_hex(&slice[..insn_len]);

        let disassembly = insn.supplemental_disassembly().unwrap_or_else(|| {
            let mut disassembly = String::new();
            formatter.format(native, &mut disassembly);
            disassembly
        });
        let mnemonic = insn.mnemonic_name();
        let decoder_form = insn.decoder_form_name();
        let profile_ids = insn.architecture_profiles();
        let profiles = resolve_profile_names(&X86_MANIFEST, &profile_ids);
        let operand_width = insn.operand_width();
        let flow_control = format!("{:?}", insn.flow_control());

        let sem_entry = insn
            .semantic_index()
            .and_then(|idx| lookup_checked(X86_SEMANTICS, idx).ok());
        let sem_program = sem_entry.and_then(|entry| {
            architectura::x86::programs::program_for(entry.mnemonic)
                .or(entry.program)
                .map(display_program_string)
        });

        let (lift_status, lift_error, analysis) = match sem_entry {
            Some(entry) => {
                let mut emitter = RtlEmitter::new();
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: &mut emitter,
                    arch: &X86_MANIFEST,
                    mode,
                    profile,
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                match architectura::x86::lift(&mut ctx, &insn, entry) {
                    Ok(control) => {
                        let fragment = emitter.finish(control);
                        match analyze_fragment(&fragment, &X86_MANIFEST, ArchFamily::X86) {
                            Ok(report) => {
                                lifted_count += 1;
                                raw_rtl_nodes += report.simplifier.raw_nodes;
                                simplified_rtl_nodes += report.simplifier.simplified_nodes;
                                rules_fired += report
                                    .simplifier
                                    .fired_rules
                                    .iter()
                                    .map(|r| r.applied)
                                    .sum::<usize>();
                                ("lifted".to_string(), None, Some(report))
                            }
                            Err(err) => ("error".to_string(), Some(err), None),
                        }
                    }
                    Err(err) => ("unsupported".to_string(), Some(format!("{err:?}")), None),
                }
            }
            None => (
                "unsupported".to_string(),
                Some("instruction form has no semantic table route".to_string()),
                None,
            ),
        };

        instructions.push(InstructionReport {
            index,
            address: format!("{va:#x}"),
            raw_hex,
            byte_len: insn_len,
            disassembly,
            mnemonic,
            decoder_form,
            profiles,
            operand_width,
            flow_control,
            lift_status,
            lift_error,
            block_id: None,
            sem_program,
            analysis,
        });

        offset += insn_len;
        index += 1;
    }

    let lifter_arch = match arch {
        TargetArch::X86_64 => architectura::lifter::TargetArch::X86_64,
        TargetArch::X86_32 => architectura::lifter::TargetArch::X86_32,
        TargetArch::X86_16 => architectura::lifter::TargetArch::X86_16,
        _ => architectura::lifter::TargetArch::X86_64,
    };
    let (cfg_blocks, sequence, execution) = analyze_native_sequence(
        lifter_arch,
        bytes,
        base_va,
        &mut instructions,
        &X86_MANIFEST,
        ArchFamily::X86,
        seq_opts,
        sandbox_cfg,
    );

    Ok(AnalyzeResponse {
        ok: true,
        arch: arch.canonical_name().to_string(),
        mode: mode_name.to_string(),
        base_va: format!("{base_va:#x}"),
        byte_len: bytes.len(),
        summary: StreamSummary {
            instruction_count: instructions.len(),
            lifted_count,
            raw_rtl_nodes,
            simplified_rtl_nodes,
            rules_fired,
        },
        instructions,
        cfg_blocks,
        sequence,
        execution,
        note: None,
    })
}

// ── AArch64 Frontend ─────────────────────────────────────────────────────

fn analyze_aarch64(
    arch: TargetArch,
    bytes: &[u8],
    base_va: u64,
    seq_opts: &sequence::SequenceOptions,
    sandbox_cfg: &sandbox::SandboxConfig,
) -> Result<AnalyzeResponse, String> {
    use architectura::arm64::decode::{
        architecture_profiles_for_instruction, sem_index, Farm64Decoder,
    };
    use architectura::arm64::{profile_of, ARM64_MANIFEST, ARM64_SEMANTICS};
    use farm64::format::{BufSink, FmtFormatter, Formatter as _};

    let features = all_features(&ARM64_MANIFEST)?;
    let decode_ctx = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        architectura::arm64::A64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .map_err(|err| format!("decode context failed: {err}"))?;
    let profile = profile_of(architectura::arm64::A64)
        .ok_or_else(|| "missing AArch64 A64 mode profile".to_string())?;

    let mut offset = 0usize;
    let mut index = 0usize;
    let mut instructions = Vec::new();
    let mut raw_rtl_nodes = 0usize;
    let mut simplified_rtl_nodes = 0usize;
    let mut rules_fired = 0usize;
    let mut lifted_count = 0usize;

    while offset < bytes.len() {
        let va = base_va.wrapping_add(offset as u64);
        let slice = &bytes[offset..];
        if slice.len() < 4 {
            instructions.push(InstructionReport {
                index,
                address: format!("{va:#x}"),
                raw_hex: format_bytes_hex(slice),
                byte_len: slice.len(),
                disassembly: "<truncated A64 instruction (<4 bytes)>".to_string(),
                mnemonic: "TRUNCATED".to_string(),
                decoder_form: "TruncatedInput".to_string(),
                profiles: Vec::new(),
                operand_width: 0,
                flow_control: "None".to_string(),
                lift_status: "decode_error".to_string(),
                lift_error: Some("AArch64 instructions are 4-byte little-endian words".to_string()),
                block_id: None,
                sem_program: None,
                analysis: None,
            });
            break;
        }

        let outcome = match Farm64Decoder.decode(slice, va, &decode_ctx) {
            Ok(outcome) => outcome,
            Err(err) => {
                instructions.push(InstructionReport {
                    index,
                    address: format!("{va:#x}"),
                    raw_hex: format_bytes_hex(&slice[..4]),
                    byte_len: 4,
                    disassembly: "<decode error>".to_string(),
                    mnemonic: "INVALID".to_string(),
                    decoder_form: "DecodeFailure".to_string(),
                    profiles: Vec::new(),
                    operand_width: 0,
                    flow_control: "None".to_string(),
                    lift_status: "decode_error".to_string(),
                    lift_error: Some(format!("{err:?}")),
                    block_id: None,
                    sem_program: None,
                    analysis: None,
                });
                offset += 4;
                index += 1;
                continue;
            }
        };

        let insn = outcome.instruction;
        let native = insn.instruction();
        let raw_hex = format_bytes_hex(&slice[..4]);

        let mut buffer = [0u8; 256];
        let mut sink = BufSink::new(&mut buffer);
        FmtFormatter::new().format(native, &mut sink);
        let disassembly = architectura::arm64::decoder_extensions::Form::decode(native.word())
            .map(|form| form.disassembly(native.word()))
            .unwrap_or_else(|| sink.as_str().to_string());
        let mnemonic = insn.mnemonic_name().to_uppercase();
        let decoder_form = format!("{:?}", native.code());
        let profile_ids = architecture_profiles_for_instruction(native);
        let profiles = resolve_profile_names(&ARM64_MANIFEST, &profile_ids);
        let operand_width = insn.operand_width();
        let flow_control = format!("{:?}", insn.flow_control());

        let sem_entry = sem_index(native).and_then(|idx| lookup_checked(ARM64_SEMANTICS, idx).ok());
        let sem_program = resolve_arm64_sem_program(&insn, sem_entry, &ARM64_MANIFEST, profile)
            .map(display_program_string);

        let mut emitter = RtlEmitter::new();
        let mut state = NoState;
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: architectura::arm64::A64,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };

        let (lift_status, lift_error, analysis) = if let Some(entry) = sem_entry {
            match architectura::arm64::lift(&mut ctx, &insn, entry) {
                Ok(control) => {
                    let fragment = emitter.finish(control);
                    match analyze_fragment(&fragment, &ARM64_MANIFEST, ArchFamily::Aarch64) {
                        Ok(report) => {
                            lifted_count += 1;
                            raw_rtl_nodes += report.simplifier.raw_nodes;
                            simplified_rtl_nodes += report.simplifier.simplified_nodes;
                            rules_fired += report
                                .simplifier
                                .fired_rules
                                .iter()
                                .map(|r| r.applied)
                                .sum::<usize>();
                            ("lifted".to_string(), None, Some(report))
                        }
                        Err(err) => ("error".to_string(), Some(err), None),
                    }
                }
                Err(err) => ("unsupported".to_string(), Some(format!("{err:?}")), None),
            }
        } else {
            match lift_arm64_pure_branch(&insn, &mut ctx) {
                Ok(control) => {
                    let fragment = emitter.finish(control);
                    match analyze_fragment(&fragment, &ARM64_MANIFEST, ArchFamily::Aarch64) {
                        Ok(report) => {
                            lifted_count += 1;
                            raw_rtl_nodes += report.simplifier.raw_nodes;
                            simplified_rtl_nodes += report.simplifier.simplified_nodes;
                            rules_fired += report
                                .simplifier
                                .fired_rules
                                .iter()
                                .map(|r| r.applied)
                                .sum::<usize>();
                            ("decoder_branch".to_string(), None, Some(report))
                        }
                        Err(err) => ("error".to_string(), Some(err), None),
                    }
                }
                Err(err) => ("unsupported".to_string(), Some(format!("{err:?}")), None),
            }
        };

        instructions.push(InstructionReport {
            index,
            address: format!("{va:#x}"),
            raw_hex,
            byte_len: 4,
            disassembly,
            mnemonic,
            decoder_form,
            profiles,
            operand_width,
            flow_control,
            lift_status,
            lift_error,
            block_id: None,
            sem_program,
            analysis,
        });

        offset += 4;
        index += 1;
    }

    let (cfg_blocks, sequence, execution) = analyze_native_sequence(
        architectura::lifter::TargetArch::AArch64,
        bytes,
        base_va,
        &mut instructions,
        &ARM64_MANIFEST,
        ArchFamily::Aarch64,
        seq_opts,
        sandbox_cfg,
    );

    Ok(AnalyzeResponse {
        ok: true,
        arch: arch.canonical_name().to_string(),
        mode: "A64".to_string(),
        base_va: format!("{base_va:#x}"),
        byte_len: bytes.len(),
        summary: StreamSummary {
            instruction_count: instructions.len(),
            lifted_count,
            raw_rtl_nodes,
            simplified_rtl_nodes,
            rules_fired,
        },
        instructions,
        cfg_blocks,
        sequence,
        execution,
        note: None,
    })
}

fn resolve_arm64_sem_program(
    insn: &architectura::arm64::decode::FarmInsn,
    sem_entry: Option<&SemEntry>,
    manifest: &ArchManifest,
    profile: architectura_core::ModeProfile,
) -> Option<&'static SemProgram> {
    let validated = ValidatedInsn::new(
        manifest,
        architectura::arm64::A64,
        &profile,
        insn,
        &ResourceLimits::STANDARD,
    )
    .ok();
    if let Some(ref v) = validated {
        if let Some(p) = architectura::arm64::scalable::program_for_view(v, false) {
            return Some(p);
        }
        if let Some(entry) = sem_entry
            && let Some(p) = architectura::arm64::vector_state::program_for_view(v, entry)
        {
            return Some(p);
        }
    }
    sem_entry.and_then(|entry| {
        architectura::arm64::programs::program_for(entry.mnemonic).or(entry.program)
    })
}

fn lift_arm64_pure_branch<E: IrEmitter>(
    insn: &architectura::arm64::decode::FarmInsn,
    ctx: &mut LiftCtx<'_, E>,
) -> Result<SemanticControl<E::Value>, LiftError> {
    use architectura::arm64::decode::{conditional_branch_metadata, ConditionalBranchPredicate};
    use architectura_core::{AnnulRule, BinOp, CmpOp, ControlEffect, FlowClass, Target};

    let native = insn.instruction();
    let unsupported = || {
        LiftError::unsupported(
            native.mnemonic().name().to_uppercase(),
            UnsupportedSemanticsReason::MissingProgram,
        )
    };
    let validated = ValidatedInsn::new(
        ctx.arch,
        ctx.mode,
        &ctx.profile,
        insn,
        &ResourceLimits::STANDARD,
    )?;
    validated.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;

    let effect = if let Some(branch) = conditional_branch_metadata(native) {
        ctx.emitter.begin_instruction();
        let cond = match branch.predicate {
            ConditionalBranchPredicate::Flags(cond) => ctx.eval_cond(cond),
            ConditionalBranchPredicate::Zero {
                value_operand,
                taken_when_zero,
            } => {
                let operand = usize::from(value_operand);
                let bits = ctx.operand_bits(&validated, operand);
                let value = ctx.read_operand(&validated, operand, bits);
                let zero = ctx.emitter.imm(0, bits);
                let op = if taken_when_zero {
                    CmpOp::Eq
                } else {
                    CmpOp::Ne
                };
                ctx.emitter.compare(op, value, zero)
            }
            ConditionalBranchPredicate::Bit {
                value_operand,
                bit_operand,
                taken_when_set,
            } => {
                let operand = usize::from(value_operand);
                let bit = validated.immediate_u64(usize::from(bit_operand))?;
                let bits = ctx.operand_bits(&validated, operand);
                if bit >= u64::from(bits) {
                    return Err(unsupported());
                }
                let value = ctx.read_operand(&validated, operand, bits);
                let shift = ctx.emitter.imm(bit, bits);
                let shifted = ctx.emitter.binop(BinOp::LShr, value, shift, bits);
                let one = ctx.emitter.imm(1, bits);
                let masked = ctx.emitter.binop(BinOp::And, shifted, one, bits);
                let zero = ctx.emitter.imm(0, bits);
                let op = if taken_when_set { CmpOp::Ne } else { CmpOp::Eq };
                ctx.emitter.compare(op, masked, zero)
            }
            _ => return Err(unsupported()),
        };
        ControlEffect::Branch {
            cond,
            taken: Target::direct(branch.taken),
            fallthrough: branch.fallthrough,
            delay_slots: 0,
            annul: AnnulRule::None,
        }
    } else if insn.flow_control() == FlowClass::UnconditionalBranch
        && native.mnemonic() == farm64::Mnemonic::B
    {
        ctx.emitter.begin_instruction();
        ControlEffect::Jump {
            target: Target::direct(native.near_branch_target()),
        }
    } else {
        return Err(unsupported());
    };

    effect
        .into_unified(
            SemanticFidelity::UNKNOWN,
            None,
            &ResourceLimits::STANDARD,
            |_| None,
        )
        .map_err(Into::into)
}

// ── EVM Frontend ─────────────────────────────────────────────────────────

fn analyze_evm(
    arch: TargetArch,
    bytes: &[u8],
    base_va: u64,
    seq_opts: &sequence::SequenceOptions,
    sandbox_cfg: &sandbox::SandboxConfig,
) -> Result<AnalyzeResponse, String> {
    let code = architectura::evm::EvmCode::parse(bytes, architectura::evm::EvmFork::Osaka)
        .map_err(|err| format!("EVM decode failed: {err}"))?;

    let raw_op_map: BTreeMap<u64, &architectura::evm::RawOp> = code
        .ops()
        .iter()
        .map(|op| (u64::from(op.offset), op))
        .collect();

    let (function, evm_fn_opt, note) =
        match architectura::evm::lift_code_cfg(&code, &ResourceLimits::STANDARD) {
            Ok(lifted) => (lifted.outcome.function, Some(lifted.function), None),
            Err(architectura::evm::CfgError::Driver(failure)) => {
                let failure = *failure;
                let msg = format!("partial CFG (driver stopped: {:?})", failure.error);
                (failure.function, None, Some(msg))
            }
            Err(err) => return Err(format!("EVM lift failed: {err}")),
        };

    let evm_insn_map: BTreeMap<u64, &architectura::evm::EvmInsn> = evm_fn_opt
        .as_ref()
        .map(|f| {
            f.instructions()
                .iter()
                .map(|insn| (insn.address(), insn))
                .collect()
        })
        .unwrap_or_default();

    let mut cfg_blocks = Vec::new();
    let mut instructions = Vec::new();
    let mut raw_rtl_nodes = 0usize;
    let mut simplified_rtl_nodes = 0usize;
    let mut rules_fired = 0usize;
    let mut lifted_count = 0usize;
    let mut index = 0usize;

    for (block_id, block) in function.blocks() {
        cfg_blocks.push(CfgBlockInfo {
            block_id: block_id.0,
            start_address: format!("{:#x}", base_va.wrapping_add(block.start_address)),
            fragment_count: block.fragments.len(),
            terminator: format!("{:?}", block.terminator),
        });

        for fragment in &block.fragments {
            let offset = fragment.source_address.unwrap_or(block.start_address);
            let va = base_va.wrapping_add(offset);
            let raw_op = raw_op_map.get(&offset).copied();
            let evm_insn = evm_insn_map.get(&offset).copied();

            let (raw_hex, byte_len, disassembly, mnemonic, decoder_form, flow_control, sem_program) =
                if let Some(op) = raw_op {
                    let start = op.offset as usize;
                    let end = (op.offset + op.len) as usize;
                    let slice = bytes.get(start..end).unwrap_or(&[]);
                    let mnem = format!("{:?}", op.opcode);
                    let disasm = if op.immediate.is_empty() {
                        mnem.clone()
                    } else {
                        format!("{mnem} 0x{}", hex_compact(&op.immediate))
                    };
                    let route_str = evm_insn
                        .map(|i| i.route().to_string())
                        .unwrap_or_else(|| mnem.clone());
                    let sem = architectura::evm::program_for(&route_str)
                        .map(|(_, p)| display_program_string(p));
                    let flow = evm_insn
                        .map(|i| format!("{:?}", i.flow_control()))
                        .unwrap_or_else(|| "Sequential".to_string());
                    (
                        format_bytes_hex(slice),
                        slice.len(),
                        disasm,
                        mnem,
                        route_str,
                        flow,
                        sem,
                    )
                } else {
                    let mnem = fragment
                        .mnemonic
                        .clone()
                        .unwrap_or_else(|| "SYNTHETIC".to_string());
                    let route_str = evm_insn
                        .map(|i| i.route().to_string())
                        .unwrap_or_else(|| mnem.clone());
                    let sem = architectura::evm::program_for(&route_str)
                        .map(|(_, p)| display_program_string(p));
                    (
                        String::new(),
                        0,
                        format!("<{mnem}>"),
                        mnem,
                        route_str,
                        "Synthetic".to_string(),
                        sem,
                    )
                };

            let analysis =
                analyze_fragment(fragment, &architectura::evm::EVM_MANIFEST, ArchFamily::Evm)?;
            lifted_count += 1;
            raw_rtl_nodes += analysis.simplifier.raw_nodes;
            simplified_rtl_nodes += analysis.simplifier.simplified_nodes;
            rules_fired += analysis
                .simplifier
                .fired_rules
                .iter()
                .map(|r| r.applied)
                .sum::<usize>();

            instructions.push(InstructionReport {
                index,
                address: format!("{va:#x}"),
                raw_hex,
                byte_len,
                disassembly,
                mnemonic,
                decoder_form,
                profiles: vec!["EVM-Osaka".to_string()],
                operand_width: 256,
                flow_control,
                lift_status: "lifted".to_string(),
                lift_error: None,
                block_id: Some(block_id.0),
                sem_program,
                analysis: Some(analysis),
            });
            index += 1;
        }
    }

    let mut evm_meta: BTreeMap<u64, sequence::FragmentMeta> = BTreeMap::new();
    for insn in &instructions {
        if let Ok(va) = u64::from_str_radix(insn.address.trim_start_matches("0x"), 16) {
            let rel = va.wrapping_sub(base_va);
            evm_meta.insert(
                rel,
                sequence::FragmentMeta {
                    insn_index: insn.index,
                    byte_len: if insn.lift_status == "decode_error" {
                        0
                    } else {
                        insn.byte_len
                    },
                    disassembly: insn.disassembly.clone(),
                    mnemonic: insn.mnemonic.clone(),
                },
            );
        }
    }
    let sequence = Some(sequence::run_sequence_pipeline(
        &function,
        &evm_meta,
        &architectura::evm::EVM_MANIFEST,
        ArchFamily::Evm,
        seq_opts,
        None,
    ));
    let execution = Some(sandbox::execute_function_trace(
        &function,
        &evm_meta,
        &architectura::evm::EVM_MANIFEST,
        ArchFamily::Evm,
        sandbox_cfg,
        None,
    ));

    Ok(AnalyzeResponse {
        ok: true,
        arch: arch.canonical_name().to_string(),
        mode: "EVM".to_string(),
        base_va: format!("{base_va:#x}"),
        byte_len: bytes.len(),
        summary: StreamSummary {
            instruction_count: instructions.len(),
            lifted_count,
            raw_rtl_nodes,
            simplified_rtl_nodes,
            rules_fired,
        },
        instructions,
        cfg_blocks: Some(cfg_blocks),
        sequence,
        execution,
        note,
    })
}

fn hex_compact(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

// ── WebAssembly Frontend ─────────────────────────────────────────────────

fn analyze_wasm(
    arch: TargetArch,
    bytes: &[u8],
    base_va: u64,
    seq_opts: &sequence::SequenceOptions,
    sandbox_cfg: &sandbox::SandboxConfig,
) -> Result<AnalyzeResponse, String> {
    let (module, note) = if bytes.starts_with(b"\0asm") {
        let m = architectura::wasm::WasmModule::parse(bytes)
            .map_err(|err| format!("WebAssembly module parse failed: {err}"))?;
        (m, None)
    } else {
        let wrapped = wrap_raw_wasm_body(bytes)?;
        let m = architectura::wasm::WasmModule::parse(&wrapped)
            .map_err(|err| format!("wrapped WebAssembly module parse failed: {err}"))?;
        (
            m,
            Some("Input did not begin with `\\0asm`; auto-wrapped raw Wasm function body into a minimal valid `.wasm` module.".to_string()),
        )
    };

    let mode = architectura::wasm::module_mode(&module);
    let mode_name = if mode == architectura::wasm::WASM64 {
        "WASM64"
    } else {
        "WASM32"
    };
    let module_bytes = module.bytes();

    let defined_funcs: Vec<u32> = module
        .functions()
        .iter()
        .filter(|f| !f.is_imported())
        .map(|f| f.index)
        .collect();
    if defined_funcs.is_empty() {
        return Err("WebAssembly module contains no defined functions".to_string());
    }

    let mut cfg_blocks = Vec::new();
    let mut instructions = Vec::new();
    let mut raw_rtl_nodes = 0usize;
    let mut simplified_rtl_nodes = 0usize;
    let mut rules_fired = 0usize;
    let mut lifted_count = 0usize;
    let mut index = 0usize;

    let mut first_func: Option<(Function, BTreeMap<u64, sequence::FragmentMeta>)> = None;

    for func_index in defined_funcs {
        let lifted =
            architectura::wasm::lift_function_cfg(&module, func_index, &ResourceLimits::STANDARD)
                .map_err(|err| format!("WebAssembly function #{func_index} lift failed: {err}"))?;

        let insn_by_addr: BTreeMap<u64, &architectura::wasm::WasmInsn> = lifted
            .function
            .instructions()
            .iter()
            .map(|i| (i.address(), i))
            .collect();

        let start_insn_idx = instructions.len();
        append_wasm_function_blocks(
            &lifted.outcome.function,
            &insn_by_addr,
            module_bytes,
            base_va,
            &mut index,
            &mut cfg_blocks,
            &mut instructions,
            &mut lifted_count,
            &mut raw_rtl_nodes,
            &mut simplified_rtl_nodes,
            &mut rules_fired,
        )?;

        if first_func.is_none() {
            let mut wasm_meta = BTreeMap::new();
            for insn in &instructions[start_insn_idx..] {
                if let Ok(va) = u64::from_str_radix(insn.address.trim_start_matches("0x"), 16) {
                    let rel = va.wrapping_sub(base_va);
                    wasm_meta.insert(
                        rel,
                        sequence::FragmentMeta {
                            insn_index: insn.index,
                            byte_len: if insn.lift_status == "decode_error" {
                                0
                            } else {
                                insn.byte_len
                            },
                            disassembly: insn.disassembly.clone(),
                            mnemonic: insn.mnemonic.clone(),
                        },
                    );
                }
            }
            first_func = Some((lifted.outcome.function, wasm_meta));
        }
    }

    let (sequence, execution) = if let Some((func, wasm_meta)) = first_func {
        let seq = sequence::run_sequence_pipeline(
            &func,
            &wasm_meta,
            &architectura::wasm::WASM_MANIFEST,
            ArchFamily::Wasm,
            seq_opts,
            None,
        );
        let exec = sandbox::execute_function_trace(
            &func,
            &wasm_meta,
            &architectura::wasm::WASM_MANIFEST,
            ArchFamily::Wasm,
            sandbox_cfg,
            None,
        );
        (Some(seq), Some(exec))
    } else {
        (None, None)
    };

    Ok(AnalyzeResponse {
        ok: true,
        arch: arch.canonical_name().to_string(),
        mode: mode_name.to_string(),
        base_va: format!("{base_va:#x}"),
        byte_len: bytes.len(),
        summary: StreamSummary {
            instruction_count: instructions.len(),
            lifted_count,
            raw_rtl_nodes,
            simplified_rtl_nodes,
            rules_fired,
        },
        instructions,
        cfg_blocks: Some(cfg_blocks),
        sequence,
        execution,
        note,
    })
}

#[allow(clippy::too_many_arguments)]
fn append_wasm_function_blocks(
    function: &Function,
    insn_by_addr: &BTreeMap<u64, &architectura::wasm::WasmInsn>,
    module_bytes: &[u8],
    base_va: u64,
    index: &mut usize,
    cfg_blocks: &mut Vec<CfgBlockInfo>,
    instructions: &mut Vec<InstructionReport>,
    lifted_count: &mut usize,
    raw_rtl_nodes: &mut usize,
    simplified_rtl_nodes: &mut usize,
    rules_fired: &mut usize,
) -> Result<(), String> {
    for (block_id, block) in function.blocks() {
        cfg_blocks.push(CfgBlockInfo {
            block_id: block_id.0,
            start_address: format!("{:#x}", base_va.wrapping_add(block.start_address)),
            fragment_count: block.fragments.len(),
            terminator: format!("{:?}", block.terminator),
        });

        for fragment in &block.fragments {
            let offset = fragment.source_address.unwrap_or(block.start_address);
            let va = base_va.wrapping_add(offset);
            let wasm_insn = insn_by_addr.get(&offset).copied();

            let (
                raw_hex,
                byte_len,
                disassembly,
                mnemonic,
                decoder_form,
                operand_width,
                flow_control,
                sem_program,
            ) = if let Some(insn) = wasm_insn {
                let start = offset as usize;
                let len = insn.byte_len();
                let slice = module_bytes.get(start..start + len).unwrap_or(&[]);
                let mnem = insn.mnemonic_id().as_str().to_string();
                let sem = architectura::wasm::generated::program_for(&mnem)
                    .or_else(|| architectura::wasm::scalar_generated::program_for(&mnem))
                    .map(display_program_string);
                let disasm = format!("{:?}", insn.opcode());
                (
                    format_bytes_hex(slice),
                    len,
                    disasm,
                    mnem.to_uppercase(),
                    mnem,
                    insn.operand_width(),
                    format!("{:?}", insn.flow_control()),
                    sem,
                )
            } else {
                let mnem = fragment
                    .mnemonic
                    .clone()
                    .unwrap_or_else(|| "WASM_OP".to_string());
                (
                    String::new(),
                    0,
                    mnem.clone(),
                    mnem.to_uppercase(),
                    mnem,
                    32,
                    "Sequential".to_string(),
                    None,
                )
            };

            let analysis = analyze_fragment(
                fragment,
                &architectura::wasm::WASM_MANIFEST,
                ArchFamily::Wasm,
            )?;
            *lifted_count += 1;
            *raw_rtl_nodes += analysis.simplifier.raw_nodes;
            *simplified_rtl_nodes += analysis.simplifier.simplified_nodes;
            *rules_fired += analysis
                .simplifier
                .fired_rules
                .iter()
                .map(|r| r.applied)
                .sum::<usize>();

            instructions.push(InstructionReport {
                index: *index,
                address: format!("{va:#x}"),
                raw_hex,
                byte_len,
                disassembly,
                mnemonic,
                decoder_form,
                profiles: vec!["WasmCore".to_string()],
                operand_width,
                flow_control,
                lift_status: "lifted".to_string(),
                lift_error: None,
                block_id: Some(block_id.0),
                sem_program,
                analysis: Some(analysis),
            });
            *index += 1;
        }
    }
    Ok(())
}

fn push_leb_u32(out: &mut Vec<u8>, mut value: u32) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn build_minimal_wasm_module(params: &[u8], results: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    // Type section (1)
    let mut type_sec = vec![0x01, 0x60];
    push_leb_u32(&mut type_sec, params.len() as u32);
    type_sec.extend_from_slice(params);
    push_leb_u32(&mut type_sec, results.len() as u32);
    type_sec.extend_from_slice(results);
    out.push(1);
    push_leb_u32(&mut out, type_sec.len() as u32);
    out.extend_from_slice(&type_sec);

    // Function section (3): 1 function of type 0
    out.extend_from_slice(&[3, 2, 1, 0]);

    // Memory section (5): 1 page memory so load/store snippets validate
    out.extend_from_slice(&[5, 3, 1, 0, 1]);

    // Export section (7): export "f" -> func 0
    out.extend_from_slice(&[7, 5, 1, 1, b'f', 0, 0]);

    // Code section (10)
    let mut code_sec = vec![0x01];
    push_leb_u32(&mut code_sec, body.len() as u32);
    code_sec.extend_from_slice(body);
    out.push(10);
    push_leb_u32(&mut out, code_sec.len() as u32);
    out.extend_from_slice(&code_sec);

    out
}

fn wrap_raw_wasm_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    const I32: u8 = 0x7f;
    const I64: u8 = 0x7e;
    const SIGNATURES: &[(&[u8], &[u8])] = &[
        (&[I32], &[I32]),
        (&[I32, I32], &[I32]),
        (&[], &[I32]),
        (&[], &[]),
        (&[I32], &[]),
        (&[I64], &[I64]),
        (&[I64, I64], &[I64]),
    ];

    let mut body_candidates = Vec::new();
    let mut with_zero_locals = Vec::with_capacity(raw.len() + 2);
    with_zero_locals.push(0x00);
    with_zero_locals.extend_from_slice(raw);
    if !raw.ends_with(&[0x0b]) {
        let mut with_end = with_zero_locals.clone();
        with_end.push(0x0b);
        body_candidates.push(with_end);
    }
    body_candidates.push(with_zero_locals);
    body_candidates.push(raw.to_vec());

    let mut last_err = String::new();
    for body in &body_candidates {
        for &(params, results) in SIGNATURES {
            let module_bytes = build_minimal_wasm_module(params, results, body);
            if let Ok(module) = architectura::wasm::WasmModule::parse(&module_bytes) {
                if module.decode_function(0).is_ok() {
                    return Ok(module_bytes);
                }
            } else if let Err(err) = architectura::wasm::WasmModule::parse(&module_bytes) {
                last_err = err.to_string();
            }
        }
    }

    Err(format!(
        "could not parse WebAssembly module or wrap raw function body ({last_err})"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn run_ok(arch: &str, hex: &str) -> Value {
        let req = serde_json::json!({
            "arch": arch,
            "base": "0x401000",
            "hex": hex,
        });
        let raw = analyze_json(&req.to_string());
        let val: Value = serde_json::from_str(&raw).expect("valid JSON output");
        assert_eq!(val["ok"], Value::Bool(true), "failed for {arch}: {raw}");
        val
    }

    #[test]
    fn x86_64_presets_and_known_bits() {
        // Preset 1: mov eax, ebx; and eax, 0xff; add rax, 0
        let v1 = run_ok("x86_64", "89 d8 25 ff 00 00 00 48 83 c0 00");
        assert_eq!(v1["summary"]["instruction_count"], 3);
        assert_eq!(v1["summary"]["lifted_count"], 3);

        // `mov eax, ebx` writes RAX with a 32-to-64 zero-extended value -> upper 32 bits known zero.
        let mov_writes = v1["instructions"][0]["analysis"]["register_writes"]
            .as_array()
            .unwrap();
        let rax_write = mov_writes
            .iter()
            .find(|w| w["parent_register"] == "RAX")
            .unwrap();
        assert!(
            matches!(
                rax_write["write_kind"].as_str(),
                Some("ZeroExtend" | "Replace")
            ),
            "unexpected write_kind: {rax_write:?}"
        );
        assert_eq!(rax_write["known_zero_mask_hex"], "0xffffffff00000000");

        // `and eax, 0xff` -> upper 56 bits of RAX are known zero!
        let and_writes = v1["instructions"][1]["analysis"]["register_writes"]
            .as_array()
            .unwrap();
        let and_rax = and_writes
            .iter()
            .find(|w| w["parent_register"] == "RAX")
            .unwrap();
        assert_eq!(and_rax["known_zero_mask_hex"], "0xffffffffffffff00");

        // `add rax, 0` -> fires AddZero rule!
        let add_rules = v1["instructions"][2]["analysis"]["simplifier"]["fired_rules"]
            .as_array()
            .unwrap();
        assert!(
            add_rules.iter().any(|r| r["rule"] == "AddZero"),
            "expected AddZero rule in {add_rules:?}"
        );

        // Preset 2: xor eax, eax; add rax, 42; jz +4
        let v2 = run_ok("x86_64", "31 c0 48 83 c0 2a 74 04");
        assert_eq!(v2["summary"]["instruction_count"], 3);
        assert_eq!(v2["summary"]["lifted_count"], 3);
        let xor_writes = v2["instructions"][0]["analysis"]["register_writes"]
            .as_array()
            .unwrap();
        let xor_rax = xor_writes
            .iter()
            .find(|w| w["parent_register"] == "RAX")
            .unwrap();
        assert_eq!(xor_rax["known_zero_mask_hex"], "0xffffffffffffffff");

        // Constant write: mov eax, 0 -> known_const_hex == 0x0
        let v_zero = run_ok("x86_64", "b8 00 00 00 00");
        let mov0_rax = v_zero["instructions"][0]["analysis"]["register_writes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|w| w["parent_register"] == "RAX")
            .unwrap();
        assert_eq!(mov0_rax["known_const_hex"], "0x0");

        // Preset 3: shl rax, cl -> Unspecified choice kinds (AF/OF)
        let v3 = run_ok("x86_64", "48 d3 e0");
        assert_eq!(v3["summary"]["lifted_count"], 1);
        let choices = v3["instructions"][0]["analysis"]["effects"]["choices"]
            .as_array()
            .unwrap();
        assert!(
            !choices.is_empty(),
            "expected Unspecified choices for shl rax, cl"
        );
    }

    #[test]
    fn x86_32_and_x86_16_presets() {
        let v32a = run_ok("x86_32", "31 c0 40 c1 e0 04");
        assert_eq!(v32a["mode"], "PROT32");
        assert_eq!(v32a["summary"]["instruction_count"], 3);
        assert_eq!(v32a["summary"]["lifted_count"], 3);

        let v32b = run_ok("x86_32", "8b 44 24 04 83 c0 10 c3");
        assert_eq!(v32b["summary"]["instruction_count"], 3);
        assert_eq!(v32b["summary"]["lifted_count"], 3);

        let v16a = run_ok("x86_16", "31 c0 b0 55 05 00 01");
        assert_eq!(v16a["mode"], "REAL16");
        assert_eq!(v16a["summary"]["instruction_count"], 3);
        assert_eq!(v16a["summary"]["lifted_count"], 3);

        let v16b = run_ok("x86_16", "55 89 e5 5d c3");
        assert_eq!(v16b["summary"]["instruction_count"], 4);
        assert_eq!(v16b["summary"]["lifted_count"], 4);
    }

    #[test]
    fn aarch64_presets_and_branches() {
        // ubfx x0, x1, #4, #8; add x0, x0, #0
        let v1 = run_ok("aarch64", "20 2c 44 d3 00 00 00 91");
        assert_eq!(v1["summary"]["instruction_count"], 2);
        assert_eq!(v1["summary"]["lifted_count"], 2);
        let d0 = v1["instructions"][0]["disassembly"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase();
        assert!(d0.contains("ubfx"), "expected ubfx disassembly, got {d0}");
        assert_eq!(v1["instructions"][1]["mnemonic"], "ADD");

        // `ubfx x0, x1, #4, #8` leaves upper 56 bits of X0 known zero!
        let ubfx_writes = v1["instructions"][0]["analysis"]["register_writes"]
            .as_array()
            .unwrap();
        let x0_write = ubfx_writes
            .iter()
            .find(|w| w["parent_register"] == "X0")
            .unwrap();
        assert_eq!(x0_write["known_zero_mask_hex"], "0xffffffffffffff00");

        // movz x0, #0x1234; adds x0, x0, #1; b.eq +8
        let v2 = run_ok("aarch64", "80 46 82 d2 00 04 00 b1 40 00 00 54");
        assert_eq!(v2["summary"]["instruction_count"], 3);
        assert_eq!(v2["summary"]["lifted_count"], 3);
        assert_eq!(v2["instructions"][2]["lift_status"], "decoder_branch");

        // and w0, w1, #0xff; lsl x0, x0, #3
        let v3 = run_ok("aarch64", "20 1c 00 12 00 f0 7d d3");
        assert_eq!(v3["summary"]["instruction_count"], 2);
        assert_eq!(v3["summary"]["lifted_count"], 2);
    }

    #[test]
    fn evm_presets() {
        // PUSH1 0x05; PUSH1 0x07; ADD; PUSH1 0x00; MSTORE; STOP
        let v1 = run_ok("evm", "60 05 60 07 01 60 00 52 00");
        assert!(v1["summary"]["lifted_count"].as_u64().unwrap() >= 6);
        assert!(v1["cfg_blocks"].is_array());

        // CALLDATASIZE; PUSH1 0; EQ; PUSH1 8; JUMPI; STOP; JUMPDEST; PUSH1 0x2a; STOP
        let v2 = run_ok("evm", "36 60 00 14 60 08 57 00 5b 60 2a 00");
        assert!(v2["summary"]["lifted_count"].as_u64().unwrap() >= 6);

        // PUSH1 0xff; CALLVALUE; AND; PUSH1 0x00; SSTORE; STOP
        let v3 = run_ok("evm", "60 ff 34 16 60 00 55 00");
        assert!(v3["summary"]["lifted_count"].as_u64().unwrap() >= 6);
    }

    #[test]
    fn wasm_module_and_raw_body_presets() {
        // Full minimal .wasm module: (param i32) (result i32): local.get 0; i32.const 0xff; i32.and; i32.const 0; i32.add
        let raw_expr = [0x20, 0x00, 0x41, 0xff, 0x01, 0x71, 0x41, 0x00, 0x6a, 0x0b];
        let mut body = vec![0x00];
        body.extend_from_slice(&raw_expr);
        let module_bytes = build_minimal_wasm_module(&[0x7f], &[0x7f], &body);
        let module_hex = format_bytes_hex(&module_bytes);

        let v1 = run_ok("wasm", &module_hex);
        assert!(v1["summary"]["lifted_count"].as_u64().unwrap() >= 4);
        assert!(v1["note"].is_null());

        // Raw expression auto-wrapping: local.get 0; local.get 1; i32.add; i32.const 0; i32.add; end
        let v2 = run_ok("wasm", "20 00 20 01 6a 41 00 6a 0b");
        assert!(v2["summary"]["lifted_count"].as_u64().unwrap() >= 4);
        assert!(v2["note"].is_string());

        // Raw expression with shift/and: local.get 0; i32.const 4; i32.shl; i32.const 0xf0; i32.and
        let v3 = run_ok("wasm", "20 00 41 04 74 41 f0 01 71");
        assert!(v3["summary"]["lifted_count"].as_u64().unwrap() >= 4);
    }

    #[test]
    fn c_abi_roundtrip_and_error_handling() {
        let p0 = playground_alloc(0);
        assert!(!p0.is_null());
        unsafe { playground_free(p0, 0) };

        let req =
            br#"{"arch":"x86_64","base":"0x1000","hex":"// comment\n48 01 d8 # add rax, rbx"}"#;
        let in_ptr = playground_alloc(req.len());
        unsafe {
            std::ptr::copy_nonoverlapping(req.as_ptr(), in_ptr, req.len());
        }
        let mut out_len = 0usize;
        let out_ptr = unsafe { playground_analyze(in_ptr, req.len(), &mut out_len) };
        unsafe { playground_free(in_ptr, req.len()) };

        assert!(!out_ptr.is_null());
        let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
        let out_str = std::str::from_utf8(out_slice).unwrap().to_string();
        unsafe { playground_free(out_ptr, out_len) };

        let val: Value = serde_json::from_str(&out_str).unwrap();
        assert_eq!(val["ok"], Value::Bool(true));
        assert_eq!(val["instructions"][0]["address"], "0x1000");

        let bad: Value =
            serde_json::from_str(&analyze_json(r#"{"arch":"unknown","hex":"90"}"#)).unwrap();
        assert_eq!(bad["ok"], Value::Bool(false));
        assert!(bad["error"].as_str().unwrap().contains("unsupported"));
    }

    #[test]
    fn x86_64_sequence_simplification_dead_flags_and_stepping() {
        // xor eax, eax; add rax, 42; cmp rax, rbx; je +8; mov rcx, 1; ret; mov rcx, 2; ret
        let hex =
            "31 c0 48 83 c0 2a 48 39 d8 74 08 48 c7 c1 01 00 00 00 c3 48 c7 c1 02 00 00 00 c3";

        // Case 1: RBX = 42 -> branch taken -> RCX = 2
        let req_taken = serde_json::json!({
            "arch": "x86_64",
            "base": "0x401000",
            "hex": hex,
            "sequence": { "exit_liveness": "ignore_flags" },
            "sandbox": {
                "registers": { "RAX": "0xdead", "RBX": "42", "RCX": "0", "RSP": "0x7fff0020" },
                "memory": [{ "address": "0x7fff0020", "hex": "00 20 40 00 00 00 00 00" }]
            }
        });
        let v_taken: Value = serde_json::from_str(&analyze_json(&req_taken.to_string())).unwrap();
        assert_eq!(v_taken["ok"], Value::Bool(true), "{v_taken}");

        // Must have all 4 simplification stages and eliminate dead flags in Stage 3!
        let stages = v_taken["sequence"]["stages"].as_array().unwrap();
        assert_eq!(stages.len(), 4);
        let raw_nodes = stages[0]["stats"]["total_nodes"].as_u64().unwrap();
        let final_nodes = stages[3]["stats"]["total_nodes"].as_u64().unwrap();
        assert!(
            final_nodes < raw_nodes,
            "expected simplification reduction: raw={raw_nodes} final={final_nodes}"
        );
        let dead_flags = stages[3]["stats"]["flag_writes_eliminated"]
            .as_u64()
            .unwrap();
        assert!(
            dead_flags >= 6,
            "expected dead flags eliminated across xor/add/cmp, got {dead_flags}"
        );

        // Regression checks: stable instruction ordering, zero bogus cross-branch edges or diffs!
        let s3_insns = stages[3]["instructions"].as_array().unwrap();
        let indices: Vec<u64> = s3_insns
            .iter()
            .map(|i| i["insn_index"].as_u64().unwrap())
            .collect();
        assert_eq!(indices, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        for (i, insn) in s3_insns.iter().enumerate().skip(4) {
            let elim_outs = insn["outputs"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|o| o["status"] == "eliminated")
                .count();
            assert_eq!(
                elim_outs, 0,
                "branch instruction I{i} must have zero bogus eliminated writes: {:?}",
                insn["outputs"]
            );
        }
        // Mutually exclusive branches (I4/I5 vs I6/I7) must have NO cross-branch edges.
        let s3_edges = stages[3]["edges"].as_array().unwrap();
        for e in s3_edges {
            let from = e["from_insn"].as_u64().unwrap();
            let to = e["to_insn"].as_u64().unwrap();
            assert!(
                !((from == 4 || from == 5) && (to == 6 || to == 7))
                    && !((from == 6 || from == 7) && (to == 4 || to == 5)),
                "mutually exclusive branches must not have data/killed edge: {e:?}"
            );
        }
        // Both branch RCX writes (0x1 and 0x2) must appear in net sequence_modifies.
        let s3_mods = stages[3]["sequence_modifies"].as_array().unwrap();
        assert!(
            s3_mods
                .iter()
                .any(|m| m["name"] == "RCX" && m["formula"] == "0x1")
                && s3_mods
                    .iter()
                    .any(|m| m["name"] == "RCX" && m["formula"] == "0x2"),
            "expected both branch RCX outputs in sequence_modifies: {s3_mods:?}"
        );
        // Self-contained ret formula must show mem[RSP], not dangling mem1.
        assert!(
            s3_mods
                .iter()
                .any(|m| m["parent"] == "PC" && m["formula"] == "mem[RSP]"),
            "expected self-contained mem[RSP] formula on ret: {s3_mods:?}"
        );

        // Must execute step-by-step and take the branch to mov rcx, 2 -> RCX == 0x2!
        let steps_taken = v_taken["execution"]["steps"].as_array().unwrap();
        assert!(
            steps_taken.iter().any(|s| s["outcome"] == "BranchTaken"),
            "expected BranchTaken in {steps_taken:?}"
        );
        let last_regs = steps_taken.last().unwrap()["registers"].as_array().unwrap();
        let rcx = last_regs.iter().find(|r| r["name"] == "RCX").unwrap();
        assert_eq!(rcx["hex"], "0x2", "expected RCX=2 on taken branch: {rcx:?}");

        // Case 2: RBX = 10 -> branch not taken -> RCX = 1
        let req_not_taken = serde_json::json!({
            "arch": "x86_64",
            "base": "0x401000",
            "hex": hex,
            "sequence": { "exit_liveness": "ignore_flags" },
            "sandbox": {
                "registers": { "RAX": "0xdead", "RBX": "10", "RCX": "0", "RSP": "0x7fff0020" },
                "memory": [{ "address": "0x7fff0020", "hex": "00 20 40 00 00 00 00 00" }]
            }
        });
        let v_not: Value = serde_json::from_str(&analyze_json(&req_not_taken.to_string())).unwrap();
        let steps_not = v_not["execution"]["steps"].as_array().unwrap();
        assert!(
            steps_not.iter().any(|s| s["outcome"] == "BranchNotTaken"),
            "expected BranchNotTaken in {steps_not:?}"
        );
        let last_regs_not = steps_not.last().unwrap()["registers"].as_array().unwrap();
        let rcx_not = last_regs_not.iter().find(|r| r["name"] == "RCX").unwrap();
        assert_eq!(
            rcx_not["hex"], "0x1",
            "expected RCX=1 on fallthrough: {rcx_not:?}"
        );
    }

    #[test]
    fn x86_64_carry_chain_and_stack_memory_stepping() {
        // add rax, rbx; adc rcx, rdx -> carry propagation from RAX wrap into RCX
        let req = serde_json::json!({
            "arch": "x86_64",
            "base": "0x401000",
            "hex": "48 01 d8 48 11 d1",
            "sequence": { "exit_liveness": "ignore_flags" },
            "sandbox": {
                "registers": {
                    "RAX": "0xffffffffffffffff",
                    "RBX": "1",
                    "RCX": "10",
                    "RDX": "5"
                }
            }
        });
        let v: Value = serde_json::from_str(&analyze_json(&req.to_string())).unwrap();
        assert_eq!(v["ok"], Value::Bool(true));
        // Cross-instruction CF edge between I0 and I1 in Raw stage
        let raw_edges = v["sequence"]["stages"][0]["edges"].as_array().unwrap();
        assert!(
            raw_edges
                .iter()
                .any(|e| e["kind"] == "flag" && e["label"] == "CF"),
            "expected live CF edge in {raw_edges:?}"
        );
        let final_regs = v["execution"]["steps"].as_array().unwrap().last().unwrap()["registers"]
            .as_array()
            .unwrap();
        assert_eq!(
            final_regs.iter().find(|r| r["name"] == "RAX").unwrap()["hex"],
            "0x0"
        );
        // 10 + 5 + 1 (CF) = 16 = 0x10
        assert_eq!(
            final_regs.iter().find(|r| r["name"] == "RCX").unwrap()["hex"],
            "0x10"
        );

        // Stack frame preset: push rbp; mov rbp, rsp; add rax, [rsp+8]; pop rbp; ret
        let req_stack = serde_json::json!({
            "arch": "x86_64",
            "base": "0x401000",
            "hex": "55 48 89 e5 48 03 44 24 08 5d c3",
            "sandbox": {
                "registers": { "RAX": "0x100", "RBP": "0x7fff0040", "RSP": "0x7fff0020" },
                "memory": [{ "address": "0x7fff0020", "hex": "2a 00 00 00 00 00 00 00" }]
            }
        });
        let vs: Value = serde_json::from_str(&analyze_json(&req_stack.to_string())).unwrap();
        assert_eq!(vs["ok"], Value::Bool(true));
        let final_s = vs["execution"]["steps"].as_array().unwrap().last().unwrap()["registers"]
            .as_array()
            .unwrap();
        assert_eq!(
            final_s.iter().find(|r| r["name"] == "RAX").unwrap()["hex"],
            "0x12a"
        );
    }

    #[test]
    fn aarch64_dead_nzcv_and_branch_stepping() {
        // adds x0, x1, x2; subs x3, x0, #10; b.eq +8
        let hex = "20 00 02 ab 03 28 00 f1 40 00 00 54";
        let req = serde_json::json!({
            "arch": "aarch64",
            "base": "0x401000",
            "hex": hex,
            "sequence": { "exit_liveness": "ignore_flags" },
            "sandbox": { "registers": { "X1": "6", "X2": "4" } }
        });
        let v: Value = serde_json::from_str(&analyze_json(&req.to_string())).unwrap();
        assert_eq!(v["ok"], Value::Bool(true), "{v}");
        let stages = v["sequence"]["stages"].as_array().unwrap();
        assert!(
            stages[3]["stats"]["flag_writes_eliminated"]
                .as_u64()
                .unwrap()
                >= 4,
            "expected ADDS dead NZCV eliminated: {:?}",
            stages[3]["stats"]
        );
        let steps = v["execution"]["steps"].as_array().unwrap();
        assert!(
            steps.iter().any(|s| s["outcome"] == "BranchTaken"),
            "expected b.eq taken when X1+X2 == 10: {steps:?}"
        );
    }

    #[test]
    fn evm_and_wasm_concrete_stepping_and_traps() {
        // EVM conditional JUMPI taken when calldatasize == 0 -> JUMPDEST -> PUSH1 0x2a -> STOP
        let req_evm_taken = serde_json::json!({
            "arch": "evm",
            "base": "0x0",
            "hex": "36 60 00 14 60 08 57 00 5b 60 2a 00",
            "sandbox": { "registers": { "calldatasize": "0" } }
        });
        let ve: Value = serde_json::from_str(&analyze_json(&req_evm_taken.to_string())).unwrap();
        assert_eq!(ve["ok"], Value::Bool(true));
        let evm_steps = ve["execution"]["steps"].as_array().unwrap();
        assert!(
            evm_steps.iter().any(|s| s["outcome"] == "BranchTaken"),
            "expected JUMPI BranchTaken when calldatasize == 0: {evm_steps:?}"
        );
        assert!(
            evm_steps.iter().any(|s| s["disassembly"] == "PUSH1 0x2a"),
            "expected taken branch to execute PUSH1 0x2a: {evm_steps:?}"
        );
        assert_eq!(
            evm_steps.last().unwrap()["outcome"],
            "Stop",
            "expected final STOP on taken branch"
        );

        // EVM conditional JUMPI fallthrough when calldatasize == 32 -> STOP directly
        let req_evm_fall = serde_json::json!({
            "arch": "evm",
            "base": "0x0",
            "hex": "36 60 00 14 60 08 57 00 5b 60 2a 00",
            "sandbox": { "registers": { "calldatasize": "32" } }
        });
        let vf: Value = serde_json::from_str(&analyze_json(&req_evm_fall.to_string())).unwrap();
        assert_eq!(vf["ok"], Value::Bool(true));
        let fall_steps = vf["execution"]["steps"].as_array().unwrap();
        assert!(
            fall_steps.iter().any(|s| s["outcome"] == "BranchNotTaken"),
            "expected JUMPI BranchNotTaken when calldatasize == 32: {fall_steps:?}"
        );
        assert!(
            !fall_steps.iter().any(|s| s["disassembly"] == "PUSH1 0x2a"),
            "fallthrough must not execute PUSH1 0x2a: {fall_steps:?}"
        );
        assert_eq!(
            fall_steps.last().unwrap()["outcome"],
            "Stop",
            "expected final STOP on fallthrough"
        );

        // Wasm i32.div_s normal: 42 / 7 == 6
        let req_div_ok = serde_json::json!({
            "arch": "wasm",
            "base": "0x0",
            "hex": "20 00 20 01 6d 0b",
            "sandbox": { "registers": { "local0": "42", "local1": "7" } }
        });
        let vw_ok: Value = serde_json::from_str(&analyze_json(&req_div_ok.to_string())).unwrap();
        assert_eq!(vw_ok["ok"], Value::Bool(true), "{vw_ok}");
        let ok_steps = vw_ok["execution"]["steps"].as_array().unwrap();
        assert!(
            !ok_steps.iter().any(|s| s["outcome"] == "Fault"),
            "42/7 must not trap: {ok_steps:?}"
        );

        // Wasm i32.div_s trap: 42 / 0 -> Fault
        let req_div_zero = serde_json::json!({
            "arch": "wasm",
            "base": "0x0",
            "hex": "20 00 20 01 6d 0b",
            "sandbox": { "registers": { "local0": "42", "local1": "0" } }
        });
        let vw_zero: Value =
            serde_json::from_str(&analyze_json(&req_div_zero.to_string())).unwrap();
        assert_eq!(vw_zero["ok"], Value::Bool(true));
        let zero_steps = vw_zero["execution"]["steps"].as_array().unwrap();
        assert!(
            zero_steps.iter().any(|s| s["outcome"] == "Fault"),
            "42/0 must trap: {zero_steps:?}"
        );
    }
}
