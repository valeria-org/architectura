//! Multi-instruction sequence lifting and 4-stage live simplification pipeline.
//!
//! Runs Architectura's real whole-function passes (`simplify_function_with_summary`,
//! `Function::optimize_function`, `fuse_flag_conditions`, and `register_dce`) on
//! a lifted `Function` and captures inspectable snapshots + diffs at every stage:
//!
//! - **Stage 0 (`raw`)**: Raw lifted semantics directly from `.asem`.
//! - **Stage 1 (`local_simplify`)**: Per-fragment algebraic & known-bits simplification.
//! - **Stage 2 (`forward_sccp`)**: Cross-instruction expression forwarding, SCCP & constant CFG.
//! - **Stage 3 (`flag_fusion_dce`)**: Flag condition fusion & dead flag / register removal.

use std::collections::{BTreeMap, BTreeSet};

use architectura::ir::{
    register_view, CfgTarget, EffectSummaryConfig, ExitLiveness, Function, FunctionOptimizeConfig,
    FunctionOptimizePasses, Node, ParentReg, RegisterDceConfig, Terminator,
};
use architectura::simplify::{
    fuse_flag_conditions, simplify_function_unsummarized, simplify_function_with_summary,
    SimplifyStats,
};
use architectura_core::ArchManifest;
use serde::{Deserialize, Serialize};

use crate::graph::{
    analyze_sequence_interactions, build_fragment_graph, diff_stage_against_raw, InsnSemanticGraph,
    SemanticPort, SequenceEdge, SequenceNetOutput,
};
use crate::names::{is_flag_register, parse_register_name, register_name, ArchFamily};
use crate::RuleFireInfo;

// ── Request Options & Response Models ────────────────────────────────────

#[derive(Clone, Debug, Default, Deserialize)]
pub struct SequenceOptions {
    /// `"all_written"` (default) | `"ignore_flags"` | `"custom"`
    #[serde(default)]
    pub exit_liveness: Option<String>,
    /// Explicit live-out register names when `exit_liveness == "custom"`.
    #[serde(default)]
    pub live_out_regs: Vec<String>,
    /// Whether to assume fault boundaries don't observe register state during DCE.
    #[serde(default)]
    pub assume_fault_unobserved: bool,
    /// Resolve eligible private stack and fixed image loads as ordinary,
    /// non-faulting memory. The concrete trace always runs the original IR.
    #[serde(default)]
    pub forward_memory: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct CfgEdgeInfo {
    pub from_block: u32,
    pub to_block: Option<u32>,
    pub target_va: Option<String>,
    /// `"fallthrough"` | `"taken"` | `"jump"` | `"call"` | `"return"` | `"trap"` | `"stop"`
    pub kind: String,
    pub label: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct StageStats {
    pub total_nodes: usize,
    pub raw_nodes: usize,
    pub nodes_removed: usize,
    pub reduction_pct: f64,
    pub register_writes_eliminated: usize,
    pub flag_writes_eliminated: usize,
    pub expressions_forwarded: usize,
    pub register_reads_replaced: usize,
    pub branches_folded: usize,
    pub blocks_removed: usize,
    pub rules_fired: usize,
    pub fired_rules: Vec<RuleFireInfo>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SequenceStageReport {
    pub stage_id: String,
    pub label: String,
    pub description: String,
    pub stats: StageStats,
    pub instructions: Vec<InsnSemanticGraph>,
    pub edges: Vec<SequenceEdge>,
    pub sequence_reads: Vec<SemanticPort>,
    pub sequence_modifies: Vec<SequenceNetOutput>,
    pub cfg_edges: Vec<CfgEdgeInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SequencePipelineReport {
    pub exit_liveness_mode: String,
    /// All parent registers/flags written anywhere in the raw sequence (for live-out picker UI).
    pub written_registers: Vec<String>,
    pub written_flags: Vec<String>,
    pub stages: Vec<SequenceStageReport>,
    pub forwarded_loads: Vec<crate::forward::ForwardedLoad>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forwarding_note: Option<&'static str>,
}

/// Metadata lookup for mapping lifted `Function` fragments back to their
/// disassembly, mnemonic, and original stream index.
#[derive(Clone, Debug)]
pub struct FragmentMeta {
    pub insn_index: usize,
    pub byte_len: usize,
    pub disassembly: String,
    pub mnemonic: String,
}

// ── Pipeline Runner ──────────────────────────────────────────────────────

pub fn run_sequence_pipeline(
    raw_func: &Function,
    meta_by_addr: &BTreeMap<u64, FragmentMeta>,
    manifest: &ArchManifest,
    family: ArchFamily,
    options: &SequenceOptions,
    image: Option<&crate::forward::MappedImage<'_>>,
) -> SequencePipelineReport {
    let (written_regs_list, written_flags_list, non_flag_parents) =
        collect_written_universe(raw_func, manifest, family);

    let (exit_mode_label, exit_liveness) = build_exit_liveness(options, &non_flag_parents, family);

    let raw_nodes_total = count_function_nodes(raw_func);

    // ── Stage 0: Raw Lifted ──────────────────────────────────────────────
    let raw_insns = extract_stage_insns(raw_func, meta_by_addr, manifest, family);
    let raw_cfg_edges = extract_cfg_edges(raw_func);
    let raw_cfg_pairs = internal_cfg_pairs(&raw_cfg_edges);
    let (raw_edges, raw_reads, raw_modifies) =
        analyze_sequence_interactions(&raw_insns, &raw_cfg_pairs);

    let stage0 = SequenceStageReport {
        stage_id: "raw".to_string(),
        label: "Raw Lifted".to_string(),
        description: "Direct .asem semantics before any simplification or dead-write removal."
            .to_string(),
        stats: StageStats {
            total_nodes: raw_nodes_total,
            raw_nodes: raw_nodes_total,
            nodes_removed: 0,
            reduction_pct: 0.0,
            register_writes_eliminated: 0,
            flag_writes_eliminated: 0,
            expressions_forwarded: 0,
            register_reads_replaced: 0,
            branches_folded: 0,
            blocks_removed: 0,
            rules_fired: 0,
            fired_rules: Vec::new(),
        },
        instructions: raw_insns.clone(),
        edges: raw_edges.clone(),
        sequence_reads: raw_reads,
        sequence_modifies: raw_modifies,
        cfg_edges: raw_cfg_edges,
        note: None,
    };

    // ── Stage 1: Local Simplification (Known-Bits + Algebraic Rules) ─────
    let mut f1 = raw_func.clone();
    let (s1_rules, s1_note) = run_local_simplify(&mut f1, manifest);
    let stage1 = build_derived_stage(
        "local_simplify",
        "Local Simplify",
        "Per-instruction algebraic rewrites, constant folding, and known-bits simplification.",
        &f1,
        &raw_insns,
        &raw_edges,
        raw_nodes_total,
        meta_by_addr,
        manifest,
        family,
        s1_rules,
        0,
        0,
        0,
        0,
        s1_note,
    );

    // ── Stage 2: Cross-Instruction Forwarding & SCCP ─────────────────────
    let mut f2 = f1.clone();
    let (forwarded_loads, forwarding_note) =
        if options.forward_memory && matches!(family, ArchFamily::X86 | ArchFamily::Aarch64) {
            crate::forward::apply(&mut f2, meta_by_addr, manifest, image)
        } else {
            (Vec::new(), None)
        };
    let mut fwd_cfg = if options.assume_fault_unobserved {
        FunctionOptimizeConfig::assume_fault_boundary_register_state_unobserved()
    } else {
        FunctionOptimizeConfig::strict()
    };
    fwd_cfg.passes = FunctionOptimizePasses {
        expression_forward: true,
        register_sccp: true,
        constant_control_flow: true,
        register_dce: false,
    };
    let mut s2_note = None;
    let (s2_fwd, s2_reads_rep, s2_br_fold, s2_blk_rem) =
        match f2.optimize_function(manifest, &fwd_cfg) {
            Ok(stats) => (
                stats.expressions_forwarded,
                stats.register_reads_replaced,
                stats.branches_folded + stats.switches_folded,
                stats.blocks_removed,
            ),
            Err(err) => {
                s2_note = Some(format!("Whole-function forwarding skipped: {err}"));
                (0, 0, 0, 0)
            }
        };
    // Follow up with local simplification so forwarded constants (e.g. `0 + 42`) fold cleanly!
    let (s2_rules, _) = run_local_simplify(&mut f2, manifest);
    let stage2 = build_derived_stage(
        "forward_sccp",
        "Forward & SCCP",
        "Propagates register values and constants across instruction boundaries and folds constant branches.",
        &f2,
        &raw_insns,
        &raw_edges,
        raw_nodes_total,
        meta_by_addr,
        manifest,
        family,
        s2_rules,
        s2_fwd,
        s2_reads_rep,
        s2_br_fold,
        s2_blk_rem,
        s2_note,
    );

    // ── Stage 3: Flag Fusion & Dead Flag / Register Removal ──────────────
    let mut f3 = f2.clone();
    let mut dce_cfg = if options.assume_fault_unobserved {
        FunctionOptimizeConfig::assume_fault_boundary_register_state_unobserved()
    } else {
        FunctionOptimizeConfig::strict()
    };
    dce_cfg.register_dce = RegisterDceConfig {
        exit_liveness,
        ..dce_cfg.register_dce
    };
    dce_cfg.passes = FunctionOptimizePasses::ALL;

    let mut s3_notes = Vec::new();
    let mut s3_rules = Vec::new();
    // Run flag condition fusion first (`cmp + jz`, `adds + b.eq` -> direct comparison!).
    match fuse_flag_conditions(&mut f3, manifest, &dce_cfg) {
        Ok(rep) => {
            s3_rules.extend(extract_fired_rules(&rep.stats));
        }
        Err(err) => {
            s3_notes.push(format!("Flag fusion note: {err}"));
        }
    }
    // Run full optimize_function (including register_dce under the selected ExitLiveness!).
    let (s3_fwd, s3_reads_rep, s3_br_fold, s3_blk_rem) =
        match f3.optimize_function(manifest, &dce_cfg) {
            Ok(stats) => (
                s2_fwd + stats.expressions_forwarded,
                s2_reads_rep + stats.register_reads_replaced,
                s2_br_fold + stats.branches_folded + stats.switches_folded,
                s2_blk_rem + stats.blocks_removed,
            ),
            Err(err) => {
                s3_notes.push(format!("Dead-write elimination note: {err}"));
                (s2_fwd, s2_reads_rep, s2_br_fold, s2_blk_rem)
            }
        };
    let (extra_rules, _) = run_local_simplify(&mut f3, manifest);
    merge_rules(&mut s3_rules, extra_rules);

    let stage3 = build_derived_stage(
        "flag_fusion_dce",
        "Flag Fusion & Dead Removal",
        "Fuses flag producer/branch pairs and eliminates overwritten or unused dead flag & register writes.",
        &f3,
        &raw_insns,
        &raw_edges,
        raw_nodes_total,
        meta_by_addr,
        manifest,
        family,
        s3_rules,
        s3_fwd,
        s3_reads_rep,
        s3_br_fold,
        s3_blk_rem,
        if s3_notes.is_empty() {
            None
        } else {
            Some(s3_notes.join(" · "))
        },
    );

    SequencePipelineReport {
        exit_liveness_mode: exit_mode_label,
        written_registers: written_regs_list,
        written_flags: written_flags_list,
        stages: vec![stage0, stage1, stage2, stage3],
        forwarded_loads,
        forwarding_note,
    }
}

// ── Internal Helpers ─────────────────────────────────────────────────────

fn run_local_simplify(
    function: &mut Function,
    manifest: &ArchManifest,
) -> (Vec<RuleFireInfo>, Option<String>) {
    match simplify_function_with_summary(
        function,
        EffectSummaryConfig::with_manifest(manifest, &[]),
    ) {
        Ok(report) => (extract_fired_rules(&report.stats), None),
        Err(_) => match simplify_function_unsummarized(function) {
            Ok(report) => (extract_fired_rules(&report.stats), None),
            Err(err) => (
                Vec::new(),
                Some(format!("Local simplification note: {err}")),
            ),
        },
    }
}

fn extract_fired_rules(stats: &SimplifyStats) -> Vec<RuleFireInfo> {
    stats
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
        .collect()
}

fn merge_rules(dest: &mut Vec<RuleFireInfo>, extra: Vec<RuleFireInfo>) {
    for item in extra {
        if let Some(existing) = dest.iter_mut().find(|r| r.rule == item.rule) {
            existing.applied += item.applied;
            existing.considered += item.considered;
            existing.declined += item.declined;
            existing.choice_sensitive += item.choice_sensitive;
            existing.potentially_invalid += item.potentially_invalid;
        } else {
            dest.push(item);
        }
    }
}

fn count_function_nodes(function: &Function) -> usize {
    function
        .blocks()
        .values()
        .flat_map(|b| b.fragments.iter())
        .map(|f| f.nodes.len())
        .sum()
}

fn collect_written_universe(
    function: &Function,
    manifest: &ArchManifest,
    family: ArchFamily,
) -> (Vec<String>, Vec<String>, BTreeSet<ParentReg>) {
    let mut regs = BTreeSet::new();
    let mut flags = BTreeSet::new();
    let mut non_flag_parents = BTreeSet::new();

    for block in function.blocks().values() {
        for frag in &block.fragments {
            for node in &frag.nodes {
                let reg_opt = match node {
                    Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } => Some(*reg),
                    _ => None,
                };
                if let Some(reg) = reg_opt {
                    let view = register_view(reg, &manifest.register_file);
                    let parent_desc =
                        architectura_core::RegisterDesc::new(view.parent.id, view.parent.bits);
                    let pname = register_name(family, parent_desc);
                    if is_flag_register(reg) {
                        flags.insert(pname);
                    } else {
                        regs.insert(pname);
                        non_flag_parents.insert(view.parent);
                    }
                }
            }
        }
    }

    (
        regs.into_iter().collect(),
        flags.into_iter().collect(),
        non_flag_parents,
    )
}

fn build_exit_liveness(
    options: &SequenceOptions,
    non_flag_parents: &BTreeSet<ParentReg>,
    family: ArchFamily,
) -> (String, ExitLiveness) {
    match options.exit_liveness.as_deref() {
        Some("ignore_flags") => (
            "ignore_flags".to_string(),
            ExitLiveness::Explicit(non_flag_parents.clone()),
        ),
        Some("custom") if !options.live_out_regs.is_empty() => {
            let slices: Vec<_> = options
                .live_out_regs
                .iter()
                .filter_map(|name| parse_register_name(family, name))
                .collect();
            if slices.is_empty() {
                ("all_written".to_string(), ExitLiveness::AllWritten)
            } else {
                ("custom".to_string(), ExitLiveness::ExplicitSlices(slices))
            }
        }
        _ => ("all_written".to_string(), ExitLiveness::AllWritten),
    }
}

fn extract_stage_insns(
    function: &Function,
    meta_by_addr: &BTreeMap<u64, FragmentMeta>,
    manifest: &ArchManifest,
    family: ArchFamily,
) -> Vec<InsnSemanticGraph> {
    let mut out = Vec::new();
    let mut fallback_idx = 0usize;

    for (block_id, block) in function.blocks() {
        for frag in &block.fragments {
            let addr = frag.source_address.unwrap_or(block.start_address);
            let (insn_idx, disasm, mnem) = if let Some(m) = meta_by_addr.get(&addr) {
                (m.insn_index, m.disassembly.as_str(), m.mnemonic.as_str())
            } else {
                let mnem = frag.mnemonic.as_deref().unwrap_or("OP");
                (fallback_idx, mnem, mnem)
            };
            fallback_idx += 1;
            out.push(build_fragment_graph(
                frag, insn_idx, block_id.0, addr, disasm, mnem, manifest, family,
            ));
        }
    }

    // Preserve stable input-stream order regardless of internal block ID renumbering across passes.
    out.sort_by_key(|i| i.insn_index);
    out
}

fn internal_cfg_pairs(cfg_edges: &[CfgEdgeInfo]) -> Vec<(u32, u32)> {
    cfg_edges
        .iter()
        .filter_map(|e| e.to_block.map(|to| (e.from_block, to)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_derived_stage(
    stage_id: &str,
    label: &str,
    description: &str,
    function: &Function,
    raw_insns: &[InsnSemanticGraph],
    raw_edges: &[SequenceEdge],
    raw_nodes_total: usize,
    meta_by_addr: &BTreeMap<u64, FragmentMeta>,
    manifest: &ArchManifest,
    family: ArchFamily,
    fired_rules: Vec<RuleFireInfo>,
    expressions_forwarded: usize,
    register_reads_replaced: usize,
    branches_folded: usize,
    blocks_removed: usize,
    note: Option<String>,
) -> SequenceStageReport {
    let total_nodes = count_function_nodes(function);
    let nodes_removed = raw_nodes_total.saturating_sub(total_nodes);
    let reduction_pct = if raw_nodes_total == 0 {
        0.0
    } else {
        ((nodes_removed as f64 / raw_nodes_total as f64) * 1000.0).round() / 10.0
    };

    let mut cur_insns = extract_stage_insns(function, meta_by_addr, manifest, family);
    let (reg_elims, flag_elims) =
        diff_stage_against_raw(raw_insns, raw_edges, stage_id, &mut cur_insns);
    let cfg_edges = extract_cfg_edges(function);
    let cfg_pairs = internal_cfg_pairs(&cfg_edges);
    let (edges, seq_reads, seq_modifies) = analyze_sequence_interactions(&cur_insns, &cfg_pairs);
    let rules_fired = fired_rules.iter().map(|r| r.applied).sum();

    SequenceStageReport {
        stage_id: stage_id.to_string(),
        label: label.to_string(),
        description: description.to_string(),
        stats: StageStats {
            total_nodes,
            raw_nodes: raw_nodes_total,
            nodes_removed,
            reduction_pct,
            register_writes_eliminated: reg_elims,
            flag_writes_eliminated: flag_elims,
            expressions_forwarded,
            register_reads_replaced,
            branches_folded,
            blocks_removed,
            rules_fired,
            fired_rules,
        },
        instructions: cur_insns,
        edges,
        sequence_reads: seq_reads,
        sequence_modifies: seq_modifies,
        cfg_edges,
        note,
    }
}

fn extract_cfg_edges(function: &Function) -> Vec<CfgEdgeInfo> {
    let mut out = Vec::new();
    let push_target =
        |out: &mut Vec<CfgEdgeInfo>, from: u32, target: &CfgTarget, kind: &str, label: &str| {
            match target {
                CfgTarget::Block { block, .. } => out.push(CfgEdgeInfo {
                    from_block: from,
                    to_block: Some(block.0),
                    target_va: None,
                    kind: kind.to_string(),
                    label: format!("{label} → B{}", block.0),
                }),
                CfgTarget::Direct { va, .. } => out.push(CfgEdgeInfo {
                    from_block: from,
                    to_block: None,
                    target_va: Some(format!("{va:#x}")),
                    kind: kind.to_string(),
                    label: format!("{label} → {va:#x} (exit)"),
                }),
                CfgTarget::Indirect { .. } => out.push(CfgEdgeInfo {
                    from_block: from,
                    to_block: None,
                    target_va: None,
                    kind: kind.to_string(),
                    label: format!("{label} → indirect"),
                }),
            }
        };

    for (block_id, block) in function.blocks() {
        match &block.terminator {
            Terminator::Jump(t) => push_target(&mut out, block_id.0, t, "jump", "jump"),
            Terminator::Branch {
                taken, fallthrough, ..
            } => {
                push_target(&mut out, block_id.0, taken, "taken", "taken");
                push_target(
                    &mut out,
                    block_id.0,
                    fallthrough,
                    "fallthrough",
                    "fallthrough",
                );
            }
            Terminator::Call {
                target,
                continuation,
            } => {
                push_target(&mut out, block_id.0, target, "call", "call");
                if let Some(cont) = continuation {
                    push_target(&mut out, block_id.0, cont, "fallthrough", "return-to");
                }
            }
            Terminator::Return { .. } => out.push(CfgEdgeInfo {
                from_block: block_id.0,
                to_block: None,
                target_va: None,
                kind: "return".to_string(),
                label: "return".to_string(),
            }),
            Terminator::Trap { trap } => out.push(CfgEdgeInfo {
                from_block: block_id.0,
                to_block: None,
                target_va: None,
                kind: "trap".to_string(),
                label: format!("trap {}", trap.kind().name),
            }),
            Terminator::ConditionalTrap {
                trap, fallthrough, ..
            } => {
                out.push(CfgEdgeInfo {
                    from_block: block_id.0,
                    to_block: None,
                    target_va: None,
                    kind: "trap".to_string(),
                    label: format!("trap {}", trap.kind().name),
                });
                push_target(
                    &mut out,
                    block_id.0,
                    fallthrough,
                    "fallthrough",
                    "fallthrough",
                );
            }
            Terminator::Stop { reason } => out.push(CfgEdgeInfo {
                from_block: block_id.0,
                to_block: None,
                target_va: None,
                kind: "stop".to_string(),
                label: format!("stop {reason:?}"),
            }),
            Terminator::Repeat { continuation } => {
                push_target(
                    &mut out,
                    block_id.0,
                    continuation,
                    "fallthrough",
                    "after-rep",
                );
            }
            Terminator::Switch { cases, default, .. } => {
                for (c, t) in cases {
                    push_target(&mut out, block_id.0, t, "taken", &format!("case {c:?}"));
                }
                push_target(&mut out, block_id.0, default, "fallthrough", "default");
            }
            Terminator::Unreachable => {}
        }
    }

    out
}
