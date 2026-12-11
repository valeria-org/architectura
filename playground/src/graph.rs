//! Human-readable semantic graph and cross-instruction dependency builder.
//!
//! Turns lifted `architectura::ir::Fragment` / `Function` data into structured
//! **Reads → Exact Operations → Modifies** models (for Storyboard, 3-Column
//! Flow Graph, and Spec + Dependency Matrix) alongside full 1:1 low-level RTL
//! DAG nodes (for the Microarchitectural / Bit-Level View).

use std::collections::{BTreeMap, BTreeSet};

use architectura::ir::{register_view, ConvertKind, Fragment, Node, ParentReg, ValueId, WriteKind};
use architectura::simplify::{analyze_demanded_bits, analyze_known_bits, OutputDemand};
use architectura_core::{
    ArchManifest, BinOp, CmpOp, ControlDestination, ControlGuard, ControlTarget,
    ControlTransferInner, RegisterDesc, RegisterWritePolicy, SemanticControl, UnOp,
};
use serde::Serialize;

use crate::format::{demand_mask_pattern, format_fragment_rtl, known_bits_pattern, limbs_to_hex};
use crate::names::{is_flag_register, register_name, ArchFamily};

// ── Serialized Graph Models ──────────────────────────────────────────────

#[derive(Clone, Debug, Serialize)]
pub struct SemanticPort {
    pub id: String,
    pub name: String,
    pub parent: String,
    pub bits: u16,
    /// `"register"` | `"flag"` | `"memory"` | `"choice"`
    pub kind: String,
    pub is_flag: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct SemanticStep {
    pub id: String,
    pub num: usize,
    /// `"compute"` | `"guard"` | `"memory"` | `"write"` | `"flags"` | `"control"` | `"commit"` | `"opaque"` | `"choice"`
    pub kind: String,
    pub title: String,
    pub expr: String,
    pub bits: u16,
    pub note: String,
    /// Names of inputs/registers/flags this step depends on.
    pub deps: Vec<String>,
    /// Output IDs produced by this step.
    pub modifies: Vec<String>,
    /// Underlying RTL `NodeId` values folded into this human step.
    pub event_ids: Vec<u32>,
    /// `"kept"` | `"rewritten"` | `"eliminated"`
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_expr: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SemanticOutput {
    pub id: String,
    pub name: String,
    pub parent: String,
    /// `"register"` | `"flag"` | `"memory"` | `"control"` | `"fault"`
    pub category: String,
    pub is_flag: bool,
    pub action: String,
    pub formula: String,
    pub bits: u16,
    pub conditional: bool,
    pub deps: Vec<String>,
    /// Map from input name -> dependency role (`"value"`, `"condition"`, `"address"`, `"guard"`, ...).
    pub roles: BTreeMap<String, String>,
    pub step_ids: Vec<String>,
    pub event_ids: Vec<u32>,
    /// `"kept"` | `"rewritten"` | `"eliminated"`
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_formula: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_const: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_pattern: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RtlNodeGraphEntry {
    pub id: usize,
    pub event_id: u32,
    /// `"source"` | `"const"` | `"alu"` | `"cmp"` | `"select"` | `"mem"` | `"write_reg"` | `"write_flag"` | `"guard"` | `"choice"` | `"opaque"` | `"commit"` | `"control"`
    pub kind: String,
    pub label: String,
    pub rtl_line: String,
    pub bits: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dst: Option<String>,
    pub srcs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub known_pattern: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub demanded_pattern: Option<String>,
    /// Parent architectural register/flag name or `"MEMORY"` when this RTL node reads/writes architectural state.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch_parent: Option<String>,
    /// `"read"` | `"write"` | `"rw"` when `arch_parent` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch_access: Option<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct InsnSemanticGraph {
    pub insn_index: usize,
    pub block_id: u32,
    pub address: String,
    pub disassembly: String,
    pub mnemonic: String,
    pub raw_node_count: usize,
    pub control_summary: String,
    pub inputs: Vec<SemanticPort>,
    pub steps: Vec<SemanticStep>,
    pub outputs: Vec<SemanticOutput>,
    pub rtl_nodes: Vec<RtlNodeGraphEntry>,
    pub rtl_lines: Vec<String>,
    pub rtl_control: String,
    /// True if all observable writes & traps of this instruction were eliminated.
    pub fully_eliminated: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct SequenceEdge {
    pub from_insn: usize,
    pub from_output: String,
    pub to_insn: usize,
    pub to_input: String,
    /// `"data"` | `"flag"` | `"memory"` | `"killed"`
    pub kind: String,
    pub label: String,
    pub bits: u16,
    /// `"live"` | `"killed"` | `"eliminated"`
    pub status: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct SequenceNetOutput {
    pub name: String,
    pub parent: String,
    pub category: String,
    pub is_flag: bool,
    pub source_insn: usize,
    pub source_block: u32,
    pub source_disasm: String,
    pub formula: String,
    pub bits: u16,
    pub deps: Vec<String>,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_reason: Option<String>,
}

// ── Expression Folding Helpers ───────────────────────────────────────────

#[derive(Clone)]
struct FoldedVal {
    text: String,
    prec: u8,
    /// Self-contained inline expression (used for output formulas so temps like `t3` / `mem1` don't leak out of context).
    full_text: String,
    full_prec: u8,
    cost: usize,
    deps: BTreeSet<String>,
    bits: u16,
    is_const: Option<String>,
    is_choice: bool,
}

const PREC_ATOM: u8 = 9;
const FOLD_MAX_LEN: usize = 52;
const FULL_MAX_LEN: usize = 76;

impl FoldedVal {
    fn atom(text: String, bits: u16, deps: BTreeSet<String>) -> Self {
        Self {
            full_text: text.clone(),
            full_prec: PREC_ATOM,
            text,
            prec: PREC_ATOM,
            cost: 0,
            deps,
            bits,
            is_const: None,
            is_choice: false,
        }
    }

    fn nested(&self, parent_prec: u8) -> String {
        if self.prec < parent_prec {
            format!("({})", self.text)
        } else {
            self.text.clone()
        }
    }

    fn full_nested(&self, parent_prec: u8) -> String {
        if self.full_prec < parent_prec {
            format!("({})", self.full_text)
        } else {
            self.full_text.clone()
        }
    }
}

fn binop_display(op: BinOp) -> (Option<&'static str>, u8, &'static str) {
    match op {
        BinOp::Add => (Some("+"), 5, "add"),
        BinOp::Sub => (Some("-"), 5, "sub"),
        BinOp::Mul => (Some("*"), 6, "mul"),
        BinOp::UDiv => (Some("/u"), 6, "udiv"),
        BinOp::SDiv => (Some("/s"), 6, "sdiv"),
        BinOp::URem => (Some("%u"), 6, "urem"),
        BinOp::SRem => (Some("%s"), 6, "srem"),
        BinOp::And => (Some("&"), 3, "and"),
        BinOp::Or => (Some("|"), 2, "or"),
        BinOp::Xor => (Some("^"), 2, "xor"),
        BinOp::Shl => (Some("<<"), 4, "shl"),
        BinOp::LShr => (Some(">>u"), 4, "lshr"),
        BinOp::AShr => (Some(">>s"), 4, "ashr"),
        BinOp::AndNot => (None, PREC_ATOM, "andnot"),
        BinOp::OrNot => (None, PREC_ATOM, "ornot"),
        BinOp::Xnor => (None, PREC_ATOM, "xnor"),
        BinOp::Rol => (None, PREC_ATOM, "rol"),
        BinOp::Ror => (None, PREC_ATOM, "ror"),
        BinOp::SMin => (None, PREC_ATOM, "smin"),
        BinOp::SMax => (None, PREC_ATOM, "smax"),
        BinOp::UMin => (None, PREC_ATOM, "umin"),
        BinOp::UMax => (None, PREC_ATOM, "umax"),
        _ => (None, PREC_ATOM, "binop"),
    }
}

fn cmp_display(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "==",
        CmpOp::Ne => "!=",
        CmpOp::ULt => "<u",
        CmpOp::ULe => "<=u",
        CmpOp::UGt => ">u",
        CmpOp::UGe => ">=u",
        CmpOp::SLt => "<s",
        CmpOp::SLe => "<=s",
        CmpOp::SGt => ">s",
        CmpOp::SGe => ">=s",
        _ => "cmp",
    }
}

fn unop_display(op: UnOp, arg: &str) -> String {
    match op {
        UnOp::Not => format!("~{arg}"),
        UnOp::Neg => format!("-{arg}"),
        UnOp::Popcnt => format!("popcnt({arg})"),
        UnOp::Clz => format!("clz({arg})"),
        UnOp::Ctz => format!("ctz({arg})"),
        UnOp::Bswap => format!("bswap({arg})"),
        UnOp::BitReverse => format!("rbit({arg})"),
        other => format!("{}({arg})", format!("{other:?}").to_lowercase()),
    }
}

fn format_u64_clean(value: u64) -> String {
    if value <= 16 {
        format!("{value}")
    } else {
        format!("{value:#x}")
    }
}

fn parent_name_of(
    reg: RegisterDesc,
    manifest: &ArchManifest,
    family: ArchFamily,
) -> (String, ParentReg, WriteKind) {
    let view = register_view(reg, &manifest.register_file);
    let parent_desc = RegisterDesc::new(view.parent.id, view.parent.bits);
    (register_name(family, parent_desc), view.parent, view.write)
}

fn effective_write_kind(
    reg: RegisterDesc,
    policy: RegisterWritePolicy,
    manifest: &ArchManifest,
) -> WriteKind {
    let mut view = register_view(reg, &manifest.register_file);
    if view.bits < view.parent.bits {
        match policy {
            RegisterWritePolicy::Merge => view.write = WriteKind::Merge,
            RegisterWritePolicy::ZeroUpper => view.write = WriteKind::ZeroExtend,
            RegisterWritePolicy::Default => {}
        }
    }
    view.write
}

fn rtl_node_kind_and_label(
    fragment: &Fragment,
    node: &Node,
    family: ArchFamily,
) -> (&'static str, String, u16) {
    match node {
        Node::Const { dst, value } => (
            "const",
            format!("const {}", format_u64_clean(*value)),
            fragment.bits(*dst).unwrap_or(0),
        ),
        Node::WideConst { limbs, bits, .. } => (
            "const",
            format!("const {}", limbs_to_hex(limbs, *bits)),
            *bits,
        ),
        Node::OpaqueValue { dst } => ("opaque", "opaque".into(), fragment.bits(*dst).unwrap_or(0)),
        Node::Choice { dst, spec } => (
            "choice",
            format!("choice({:?})", spec.request.kind),
            fragment.bits(*dst).unwrap_or(0),
        ),
        Node::ReadReg { reg, .. } => (
            "source",
            format!("read {}", register_name(family, *reg)),
            reg.bits,
        ),
        Node::BinOp { op, bits, .. } => {
            let (infix, _, name) = binop_display(*op);
            ("alu", infix.unwrap_or(name).to_string(), *bits)
        }
        Node::UnOp { op, bits, .. } => ("alu", format!("{op:?}").to_lowercase(), *bits),
        Node::Compare { op, .. } => ("cmp", format!("cmp {}", cmp_display(*op)), 1),
        Node::Convert { kind, to_bits, .. } => {
            let k = match kind {
                ConvertKind::Zext => "zext",
                ConvertKind::Sext => "sext",
                ConvertKind::Trunc => "trunc",
            };
            ("alu", format!("{k} -> i{to_bits}"), *to_bits)
        }
        Node::Select { dst, .. } => (
            "select",
            "select ? :".into(),
            fragment.bits(*dst).unwrap_or(0),
        ),
        Node::ExtractElement {
            lane, element_bits, ..
        } => ("alu", format!("extract[{lane}]"), *element_bits),
        Node::InsertElement {
            lane, total_bits, ..
        } => ("alu", format!("insert[{lane}]"), *total_bits),
        Node::Load { request, .. } => (
            "mem",
            format!("load i{}", request.data_width_bits),
            request.data_width_bits,
        ),
        Node::LoadCond { request, .. } => (
            "mem",
            format!("load_cond i{}", request.data_width_bits),
            request.data_width_bits,
        ),
        Node::LoadTry { request, .. } => (
            "mem",
            format!("load_try i{}", request.data_width_bits),
            request.data_width_bits,
        ),
        Node::Store { request, .. } => (
            "mem",
            format!("store i{}", request.data_width_bits),
            request.data_width_bits,
        ),
        Node::StoreCond { request, .. } => (
            "mem",
            format!("store_cond i{}", request.data_width_bits),
            request.data_width_bits,
        ),
        Node::ProbeWrite { request, .. } => (
            "mem",
            format!("probe_write i{}", request.data_width_bits),
            request.data_width_bits,
        ),
        Node::WriteReg { reg, .. } => {
            let kind = if is_flag_register(*reg) {
                "write_flag"
            } else {
                "write_reg"
            };
            (
                kind,
                format!("{} <-", register_name(family, *reg)),
                reg.bits,
            )
        }
        Node::WriteRegCond { reg, .. } => {
            let kind = if is_flag_register(*reg) {
                "write_flag"
            } else {
                "write_reg"
            };
            (
                kind,
                format!("{} <- (cond)", register_name(family, *reg)),
                reg.bits,
            )
        }
        Node::AtomicRmw { op, event, .. } => (
            "mem",
            format!("atomic.{op:?}"),
            event.request().data_width_bits,
        ),
        Node::AtomicCmpxchg { event, .. } => (
            "mem",
            "atomic.cmpxchg".into(),
            event.request().data_width_bits,
        ),
        Node::LoadExcl { event, .. } => {
            ("mem", "load.excl".into(), event.request().data_width_bits)
        }
        Node::StoreExcl { event, .. } => {
            ("mem", "store.excl".into(), event.request().data_width_bits)
        }
        Node::Fence { request } => ("commit", format!("fence {:?}", request.ordering), 0),
        Node::ClearReservation { .. } => ("commit", "clear_reservation".into(), 0),
        Node::Commit => ("commit", "COMMIT".into(), 0),
        Node::Fault { kind } => ("guard", format!("fault {}", kind.name), 0),
        Node::TrapIf { kind, .. } => ("guard", format!("trap {} if", kind.name), 0),
        Node::Require { reason, .. } => ("guard", format!("require ({reason})"), 0),
        Node::Intrinsic {
            descriptor, dst, ..
        } => (
            "opaque",
            format!("opaque {}", descriptor.identity.name),
            dst.and_then(|v| fragment.bits(v)).unwrap_or(0),
        ),
        Node::IntrinsicMulti { descriptor, .. } => {
            ("opaque", format!("opaque {}", descriptor.identity.name), 0)
        }
        Node::FpBinOp { op, bits, .. } | Node::FpBinOpStatus { op, bits, .. } => {
            ("alu", format!("fp.{op:?}").to_lowercase(), *bits)
        }
        Node::FpUnary { kind, to_bits, .. } => {
            ("alu", format!("fp.{kind:?}").to_lowercase(), *to_bits)
        }
        Node::FpCompare { pred, .. } => ("cmp", format!("fcmp.{pred:?}").to_lowercase(), 1),
        Node::FpFma { bits, .. } | Node::FpFmaStatus { bits, .. } => {
            ("alu", "fp.fma".into(), *bits)
        }
        _ => ("opaque", "op".into(), 0),
    }
}

// ── Single-Fragment Semantic Graph Builder ───────────────────────────────

#[allow(clippy::too_many_arguments)]
pub fn build_fragment_graph(
    fragment: &Fragment,
    insn_index: usize,
    block_id: u32,
    address: u64,
    disassembly: &str,
    mnemonic: &str,
    manifest: &ArchManifest,
    family: ArchFamily,
) -> InsnSemanticGraph {
    let (rtl_lines, rtl_control) = format_fragment_rtl(fragment, family);
    let known = analyze_known_bits(fragment).ok();
    let demanded = analyze_demanded_bits(fragment, &OutputDemand::default()).ok();

    // Pass 1: count SSA value uses across nodes + terminal control.
    let mut use_counts: BTreeMap<ValueId, usize> = BTreeMap::new();
    for node in &fragment.nodes {
        for v in node.inputs() {
            *use_counts.entry(v).or_insert(0) += 1;
        }
    }
    if let Some(ctrl_inputs) = fragment.control_inputs() {
        for v in ctrl_inputs {
            *use_counts.entry(v).or_insert(0) += 1;
        }
    }

    // Build 1:1 low-level RTL graph entries.
    let mut rtl_nodes = Vec::with_capacity(fragment.nodes.len() + 1);
    for (idx, node) in fragment.nodes.iter().enumerate() {
        let event_id = fragment.node_id(idx).map_or(idx as u32, |id| id.0);
        let (kind, label, bits) = rtl_node_kind_and_label(fragment, node, family);
        let outs = node.outputs();
        let dst_val = outs.first().copied();
        let dst = dst_val.map(|v| format!("v{}", v.0));
        let srcs = node.inputs().iter().map(|v| format!("v{}", v.0)).collect();
        let known_pattern = dst_val.and_then(|v| {
            known
                .as_ref()
                .and_then(|k| k.get(v))
                .map(|f| known_bits_pattern(&f.known))
        });
        let demanded_pattern = dst_val.and_then(|v| {
            demanded
                .as_ref()
                .and_then(|d| d.get(v))
                .map(|m| demand_mask_pattern(&m))
        });
        let (arch_parent, arch_access) = match node {
            Node::ReadReg { reg, .. } => {
                let (p, _, _) = parent_name_of(*reg, manifest, family);
                (Some(p), Some("read".to_string()))
            }
            Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } => {
                let (p, _, _) = parent_name_of(*reg, manifest, family);
                (Some(p), Some("write".to_string()))
            }
            Node::Load { .. }
            | Node::LoadCond { .. }
            | Node::LoadTry { .. }
            | Node::LoadExcl { .. } => (Some("MEMORY".to_string()), Some("read".to_string())),
            Node::Store { .. } | Node::StoreCond { .. } | Node::StoreExcl { .. } => {
                (Some("MEMORY".to_string()), Some("write".to_string()))
            }
            Node::AtomicRmw { .. } | Node::AtomicCmpxchg { .. } => {
                (Some("MEMORY".to_string()), Some("rw".to_string()))
            }
            _ => (None, None),
        };
        let is_unused_pure = dst_val.is_some_and(|v| {
            use_counts.get(&v).copied().unwrap_or(0) == 0
                && matches!(
                    node,
                    Node::Choice { .. }
                        | Node::Const { .. }
                        | Node::WideConst { .. }
                        | Node::ReadReg { .. }
                )
        });
        rtl_nodes.push(RtlNodeGraphEntry {
            id: idx,
            event_id,
            kind: kind.to_string(),
            label,
            rtl_line: rtl_lines.get(idx).cloned().unwrap_or_default(),
            bits,
            dst,
            srcs,
            known_pattern,
            demanded_pattern,
            arch_parent,
            arch_access,
            status: if is_unused_pure { "unused" } else { "kept" }.to_string(),
            status_reason: is_unused_pure
                .then(|| "Unreferenced after dead-write elimination".to_string()),
        });
    }

    // Pass 2: fold pure expressions & emit clean human Steps, Inputs, and Outputs.
    let mut folded: BTreeMap<ValueId, FoldedVal> = BTreeMap::new();
    let mut inputs_map: BTreeMap<String, SemanticPort> = BTreeMap::new();
    let mut steps: Vec<SemanticStep> = Vec::new();
    let mut outputs: Vec<SemanticOutput> = Vec::new();
    let mut pending_flag_events: Vec<(String, String, u32, BTreeSet<String>)> = Vec::new();
    let mut temp_counter = 0usize;

    let flush_flags = |pending: &mut Vec<(String, String, u32, BTreeSet<String>)>,
                       steps: &mut Vec<SemanticStep>| {
        if pending.is_empty() {
            return;
        }
        let step_num = steps.len() + 1;
        let step_id = format!("i{insn_index}_st{step_num}");
        let names: Vec<String> = pending.iter().map(|(n, _, _, _)| n.clone()).collect();
        let modifies: Vec<String> = pending.iter().map(|(_, oid, _, _)| oid.clone()).collect();
        let event_ids: Vec<u32> = pending.iter().map(|(_, _, eid, _)| *eid).collect();
        let mut all_deps = BTreeSet::new();
        for (_, _, _, ds) in pending.iter() {
            all_deps.extend(ds.iter().cloned());
        }
        steps.push(SemanticStep {
            id: step_id,
            num: step_num,
            kind: "flags".to_string(),
            title: format!("Update status flags ({})", names.join(", ")),
            expr: format!("flags ← {}", names.join(", ")),
            bits: 1,
            note: "Status flags computed from the operation result and operands.".to_string(),
            deps: all_deps.into_iter().collect(),
            modifies,
            event_ids,
            status: "kept".to_string(),
            status_reason: None,
            previous_expr: None,
        });
        pending.clear();
    };

    let get_val = |folded: &BTreeMap<ValueId, FoldedVal>, v: ValueId| -> FoldedVal {
        folded.get(&v).cloned().unwrap_or_else(|| {
            FoldedVal::atom(
                format!("v{}", v.0),
                fragment.bits(v).unwrap_or(0),
                BTreeSet::new(),
            )
        })
    };

    for (idx, node) in fragment.nodes.iter().enumerate() {
        let event_id = fragment.node_id(idx).map_or(idx as u32, |id| id.0);
        match node {
            Node::Const { dst, value } => {
                let bits = fragment.bits(*dst).unwrap_or(0);
                let text = format_u64_clean(*value);
                let mut fv = FoldedVal::atom(text.clone(), bits, BTreeSet::new());
                fv.is_const = Some(text);
                folded.insert(*dst, fv);
            }
            Node::WideConst { dst, limbs, bits } => {
                let text = limbs_to_hex(limbs, *bits);
                let mut fv = FoldedVal::atom(text.clone(), *bits, BTreeSet::new());
                fv.is_const = Some(text);
                folded.insert(*dst, fv);
            }
            Node::OpaqueValue { dst } => {
                let bits = fragment.bits(*dst).unwrap_or(0);
                let mut deps = BTreeSet::new();
                deps.insert("opaque".to_string());
                folded.insert(*dst, FoldedVal::atom("opaque".to_string(), bits, deps));
            }
            Node::Choice { dst, spec } => {
                let bits = fragment.bits(*dst).unwrap_or(0);
                let label = format!("choice({:?})", spec.request.kind);
                let port_name = format!("choice:{:?}", spec.request.kind);
                if use_counts.get(dst).copied().unwrap_or(0) > 0 {
                    inputs_map
                        .entry(port_name.clone())
                        .or_insert_with(|| SemanticPort {
                            id: format!("i{insn_index}_in_{port_name}"),
                            name: port_name.clone(),
                            parent: port_name.clone(),
                            bits,
                            kind: "choice".to_string(),
                            is_flag: false,
                        });
                }
                let mut deps = BTreeSet::new();
                deps.insert(port_name);
                let mut fv = FoldedVal::atom(label, bits, deps);
                fv.is_choice = true;
                folded.insert(*dst, fv);
            }
            Node::ReadReg { dst, reg } => {
                let name = register_name(family, *reg);
                let (parent, _, _) = parent_name_of(*reg, manifest, family);
                let is_flag = is_flag_register(*reg);
                if use_counts.get(dst).copied().unwrap_or(0) > 0 {
                    inputs_map
                        .entry(name.clone())
                        .or_insert_with(|| SemanticPort {
                            id: format!("i{insn_index}_in_{name}"),
                            name: name.clone(),
                            parent,
                            bits: reg.bits,
                            kind: if is_flag { "flag" } else { "register" }.to_string(),
                            is_flag,
                        });
                }
                let mut deps = BTreeSet::new();
                deps.insert(name.clone());
                folded.insert(*dst, FoldedVal::atom(name, reg.bits, deps));
            }
            Node::BinOp {
                dst,
                op,
                a,
                b,
                bits,
            } => {
                let fa = get_val(&folded, *a);
                let fb = get_val(&folded, *b);
                let (infix, prec, call_name) = binop_display(*op);
                let expr = if let Some(sym) = infix {
                    format!("{} {sym} {}", fa.nested(prec), fb.nested(prec + 1))
                } else {
                    format!("{call_name}({}, {})", fa.text, fb.text)
                };
                let full_candidate = if let Some(sym) = infix {
                    format!(
                        "{} {sym} {}",
                        fa.full_nested(prec),
                        fb.full_nested(prec + 1)
                    )
                } else {
                    format!("{call_name}({}, {})", fa.full_text, fb.full_text)
                };
                let mut deps = fa.deps.clone();
                deps.extend(fb.deps.iter().cloned());
                let uses = use_counts.get(dst).copied().unwrap_or(0);
                let cost = fa.cost + fb.cost + 1;
                if uses <= 1 && expr.len() <= FOLD_MAX_LEN && cost <= 4 {
                    let (full_text, full_prec) = if full_candidate.len() <= FULL_MAX_LEN {
                        (full_candidate, prec)
                    } else {
                        (expr.clone(), prec)
                    };
                    folded.insert(
                        *dst,
                        FoldedVal {
                            text: expr,
                            prec,
                            full_text,
                            full_prec,
                            cost,
                            deps,
                            bits: *bits,
                            is_const: None,
                            is_choice: fa.is_choice || fb.is_choice,
                        },
                    );
                } else {
                    flush_flags(&mut pending_flag_events, &mut steps);
                    temp_counter += 1;
                    let tname = format!("t{temp_counter}");
                    let step_num = steps.len() + 1;
                    steps.push(SemanticStep {
                        id: format!("i{insn_index}_st{step_num}"),
                        num: step_num,
                        kind: "compute".to_string(),
                        title: format!("Compute {call_name} ({bits}-bit)"),
                        expr: format!("{tname} = {expr}"),
                        bits: *bits,
                        note: format!("Intermediate value reused by {uses} downstream ops."),
                        deps: deps.iter().cloned().collect(),
                        modifies: Vec::new(),
                        event_ids: vec![event_id],
                        status: "kept".to_string(),
                        status_reason: None,
                        previous_expr: None,
                    });
                    let (full_text, full_prec) = if full_candidate.len() <= FULL_MAX_LEN {
                        (full_candidate, prec)
                    } else {
                        (tname.clone(), PREC_ATOM)
                    };
                    folded.insert(
                        *dst,
                        FoldedVal {
                            text: tname,
                            prec: PREC_ATOM,
                            full_text,
                            full_prec,
                            cost: 0,
                            deps,
                            bits: *bits,
                            is_const: None,
                            is_choice: fa.is_choice || fb.is_choice,
                        },
                    );
                }
            }
            Node::UnOp { dst, op, a, bits } => {
                let fa = get_val(&folded, *a);
                let expr = unop_display(*op, &fa.nested(PREC_ATOM));
                let full_candidate = unop_display(*op, &fa.full_nested(PREC_ATOM));
                let full_text = if full_candidate.len() <= FULL_MAX_LEN {
                    full_candidate
                } else {
                    expr.clone()
                };
                folded.insert(
                    *dst,
                    FoldedVal {
                        text: expr,
                        prec: PREC_ATOM,
                        full_text,
                        full_prec: PREC_ATOM,
                        cost: fa.cost + 1,
                        deps: fa.deps,
                        bits: *bits,
                        is_const: None,
                        is_choice: fa.is_choice,
                    },
                );
            }
            Node::Compare { dst, op, a, b } => {
                let fa = get_val(&folded, *a);
                let fb = get_val(&folded, *b);
                let sym = cmp_display(*op);
                let expr = format!("{} {sym} {}", fa.nested(2), fb.nested(2));
                let full_candidate = format!("{} {sym} {}", fa.full_nested(2), fb.full_nested(2));
                let mut deps = fa.deps.clone();
                deps.extend(fb.deps.iter().cloned());
                let uses = use_counts.get(dst).copied().unwrap_or(0);
                if uses <= 1 && expr.len() <= FOLD_MAX_LEN {
                    let (full_text, full_prec) = if full_candidate.len() <= FULL_MAX_LEN {
                        (full_candidate, 1)
                    } else {
                        (expr.clone(), 1)
                    };
                    folded.insert(
                        *dst,
                        FoldedVal {
                            text: expr,
                            prec: 1,
                            full_text,
                            full_prec,
                            cost: fa.cost + fb.cost + 1,
                            deps,
                            bits: 1,
                            is_const: None,
                            is_choice: fa.is_choice || fb.is_choice,
                        },
                    );
                } else {
                    flush_flags(&mut pending_flag_events, &mut steps);
                    temp_counter += 1;
                    let tname = format!("cond{temp_counter}");
                    let step_num = steps.len() + 1;
                    steps.push(SemanticStep {
                        id: format!("i{insn_index}_st{step_num}"),
                        num: step_num,
                        kind: "compute".to_string(),
                        title: format!("Compare ({sym})"),
                        expr: format!("{tname} = {expr}"),
                        bits: 1,
                        note: "Boolean comparison predicate.".to_string(),
                        deps: deps.iter().cloned().collect(),
                        modifies: Vec::new(),
                        event_ids: vec![event_id],
                        status: "kept".to_string(),
                        status_reason: None,
                        previous_expr: None,
                    });
                    let (full_text, full_prec) = if full_candidate.len() <= FULL_MAX_LEN {
                        (full_candidate, 1)
                    } else {
                        (tname.clone(), PREC_ATOM)
                    };
                    folded.insert(
                        *dst,
                        FoldedVal {
                            text: tname,
                            prec: PREC_ATOM,
                            full_text,
                            full_prec,
                            cost: 0,
                            deps,
                            bits: 1,
                            is_const: None,
                            is_choice: fa.is_choice || fb.is_choice,
                        },
                    );
                }
            }
            Node::Convert {
                dst,
                kind,
                a,
                to_bits,
            } => {
                let fa = get_val(&folded, *a);
                let fmt_conv = |inner: &str| match kind {
                    ConvertKind::Zext => format!("zext{}({inner})", to_bits),
                    ConvertKind::Sext => format!("sext{}({inner})", to_bits),
                    ConvertKind::Trunc => format!("trunc{}({inner})", to_bits),
                };
                let text = fmt_conv(&fa.text);
                let full_candidate = fmt_conv(&fa.full_text);
                let full_text = if full_candidate.len() <= FULL_MAX_LEN {
                    full_candidate
                } else {
                    text.clone()
                };
                folded.insert(
                    *dst,
                    FoldedVal {
                        text,
                        prec: PREC_ATOM,
                        full_text,
                        full_prec: PREC_ATOM,
                        cost: fa.cost,
                        deps: fa.deps,
                        bits: *to_bits,
                        is_const: None,
                        is_choice: fa.is_choice,
                    },
                );
            }
            Node::Select {
                dst,
                cond,
                if_true,
                if_false,
            } => {
                let fc = get_val(&folded, *cond);
                let ft = get_val(&folded, *if_true);
                let ff = get_val(&folded, *if_false);
                let bits = fragment.bits(*dst).unwrap_or(ft.bits);
                let expr = format!("{} ? {} : {}", fc.nested(1), ft.nested(1), ff.nested(1));
                let full_candidate = format!(
                    "{} ? {} : {}",
                    fc.full_nested(1),
                    ft.full_nested(1),
                    ff.full_nested(1)
                );
                let mut deps = fc.deps.clone();
                deps.extend(ft.deps.iter().cloned());
                deps.extend(ff.deps.iter().cloned());
                let uses = use_counts.get(dst).copied().unwrap_or(0);
                if uses <= 1 && expr.len() <= FOLD_MAX_LEN + 12 {
                    let (full_text, full_prec) = if full_candidate.len() <= FULL_MAX_LEN + 12 {
                        (full_candidate, 0)
                    } else {
                        (expr.clone(), 0)
                    };
                    folded.insert(
                        *dst,
                        FoldedVal {
                            text: expr,
                            prec: 0,
                            full_text,
                            full_prec,
                            cost: fc.cost + ft.cost + ff.cost + 1,
                            deps,
                            bits,
                            is_const: None,
                            is_choice: fc.is_choice || ft.is_choice || ff.is_choice,
                        },
                    );
                } else {
                    flush_flags(&mut pending_flag_events, &mut steps);
                    temp_counter += 1;
                    let tname = format!("sel{temp_counter}");
                    let step_num = steps.len() + 1;
                    steps.push(SemanticStep {
                        id: format!("i{insn_index}_st{step_num}"),
                        num: step_num,
                        kind: "compute".to_string(),
                        title: "Conditional select".to_string(),
                        expr: format!("{tname} = {expr}"),
                        bits,
                        note: "Chooses between two values based on condition.".to_string(),
                        deps: deps.iter().cloned().collect(),
                        modifies: Vec::new(),
                        event_ids: vec![event_id],
                        status: "kept".to_string(),
                        status_reason: None,
                        previous_expr: None,
                    });
                    let (full_text, full_prec) = if full_candidate.len() <= FULL_MAX_LEN + 12 {
                        (full_candidate, 0)
                    } else {
                        (tname.clone(), PREC_ATOM)
                    };
                    folded.insert(
                        *dst,
                        FoldedVal {
                            text: tname,
                            prec: PREC_ATOM,
                            full_text,
                            full_prec,
                            cost: 0,
                            deps,
                            bits,
                            is_const: None,
                            is_choice: fc.is_choice || ft.is_choice || ff.is_choice,
                        },
                    );
                }
            }
            Node::ExtractElement {
                dst,
                vector,
                lane,
                element_bits,
            } => {
                let fv = get_val(&folded, *vector);
                let text = format!("{}[{lane}]", fv.nested(PREC_ATOM));
                let full_text = format!("{}[{lane}]", fv.full_nested(PREC_ATOM));
                folded.insert(
                    *dst,
                    FoldedVal {
                        text,
                        prec: PREC_ATOM,
                        full_text,
                        full_prec: PREC_ATOM,
                        cost: fv.cost + 1,
                        deps: fv.deps,
                        bits: *element_bits,
                        is_const: None,
                        is_choice: fv.is_choice,
                    },
                );
            }
            Node::InsertElement {
                dst,
                vector,
                element,
                lane,
                total_bits,
            } => {
                let fv = get_val(&folded, *vector);
                let fe = get_val(&folded, *element);
                let mut deps = fv.deps;
                deps.extend(fe.deps);
                let text = format!("insert({}, [{lane}]={})", fv.text, fe.text);
                let full_text = format!("insert({}, [{lane}]={})", fv.full_text, fe.full_text);
                folded.insert(
                    *dst,
                    FoldedVal {
                        text,
                        prec: PREC_ATOM,
                        full_text,
                        full_prec: PREC_ATOM,
                        cost: fv.cost + fe.cost + 1,
                        deps,
                        bits: *total_bits,
                        is_const: None,
                        is_choice: fv.is_choice || fe.is_choice,
                    },
                );
            }
            Node::Load { dst, addr, request } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let fa = get_val(&folded, *addr);
                let bits = request.data_width_bits;
                let mem_label = format!("mem[{}]", fa.text);
                let full_mem = format!("mem[{}]", fa.full_text);
                inputs_map
                    .entry("mem".to_string())
                    .or_insert_with(|| SemanticPort {
                        id: format!("i{insn_index}_in_mem"),
                        name: "mem".to_string(),
                        parent: "MEMORY".to_string(),
                        bits,
                        kind: "memory".to_string(),
                        is_flag: false,
                    });
                let mut deps = fa.deps.clone();
                deps.insert("mem".to_string());
                temp_counter += 1;
                let tname = format!("mem{temp_counter}");
                let step_num = steps.len() + 1;
                steps.push(SemanticStep {
                    id: format!("i{insn_index}_st{step_num}"),
                    num: step_num,
                    kind: "memory".to_string(),
                    title: format!("Load {bits}-bit value from memory"),
                    expr: format!("{tname} = {mem_label} : i{bits}"),
                    bits,
                    note: format!(
                        "{:?} space · {:?} endian · {:?}",
                        request.address_space, request.endian, request.ordering
                    ),
                    deps: deps.iter().cloned().collect(),
                    modifies: Vec::new(),
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                folded.insert(
                    *dst,
                    FoldedVal {
                        text: tname,
                        prec: PREC_ATOM,
                        full_text: full_mem,
                        full_prec: PREC_ATOM,
                        cost: 0,
                        deps,
                        bits,
                        is_const: None,
                        is_choice: false,
                    },
                );
            }
            Node::LoadCond {
                dst,
                addr,
                cond,
                request,
            } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let fa = get_val(&folded, *addr);
                let fc = get_val(&folded, *cond);
                let bits = request.data_width_bits;
                inputs_map
                    .entry("mem".to_string())
                    .or_insert_with(|| SemanticPort {
                        id: format!("i{insn_index}_in_mem"),
                        name: "mem".to_string(),
                        parent: "MEMORY".to_string(),
                        bits,
                        kind: "memory".to_string(),
                        is_flag: false,
                    });
                let mut deps = fa.deps.clone();
                deps.extend(fc.deps.iter().cloned());
                deps.insert("mem".to_string());
                temp_counter += 1;
                let tname = format!("mem{temp_counter}");
                let step_num = steps.len() + 1;
                steps.push(SemanticStep {
                    id: format!("i{insn_index}_st{step_num}"),
                    num: step_num,
                    kind: "memory".to_string(),
                    title: format!("Conditional load ({bits}-bit)"),
                    expr: format!("{tname} = if {} then mem[{}]", fc.text, fa.text),
                    bits,
                    note: "Guarded memory load.".to_string(),
                    deps: deps.iter().cloned().collect(),
                    modifies: Vec::new(),
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                folded.insert(*dst, FoldedVal::atom(tname, bits, deps));
            }
            Node::Store {
                addr,
                value,
                request,
            } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let fa = get_val(&folded, *addr);
                let fv = get_val(&folded, *value);
                let bits = request.data_width_bits;
                let step_num = steps.len() + 1;
                let step_id = format!("i{insn_index}_st{step_num}");
                let out_id = format!("i{insn_index}_out_mem_{step_num}");
                let mut deps = fa.deps.clone();
                deps.extend(fv.deps.iter().cloned());
                let mut roles = BTreeMap::new();
                for d in &fa.deps {
                    roles.insert(d.clone(), "address".to_string());
                }
                for d in &fv.deps {
                    roles
                        .entry(d.clone())
                        .and_modify(|r| {
                            if r != "stored value" {
                                *r = "addr + val".to_string();
                            }
                        })
                        .or_insert_with(|| "stored value".to_string());
                }
                steps.push(SemanticStep {
                    id: step_id.clone(),
                    num: step_num,
                    kind: "memory".to_string(),
                    title: format!("Store {bits}-bit value to memory"),
                    expr: format!("mem[{}] ← {}", fa.text, fv.text),
                    bits,
                    note: format!(
                        "{:?} space · {:?} endian · {:?}",
                        request.address_space, request.endian, request.ordering
                    ),
                    deps: deps.iter().cloned().collect(),
                    modifies: vec![out_id.clone()],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                outputs.push(SemanticOutput {
                    id: out_id,
                    name: format!("mem[{}]", fa.full_text),
                    parent: "MEMORY".to_string(),
                    category: "memory".to_string(),
                    is_flag: false,
                    action: "Store".to_string(),
                    formula: fv.full_text,
                    bits,
                    conditional: false,
                    deps: deps.into_iter().collect(),
                    roles,
                    step_ids: vec![step_id],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_formula: None,
                    known_const: fv.is_const,
                    known_pattern: None,
                });
            }
            Node::StoreCond {
                addr,
                value,
                cond,
                request,
            } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let fa = get_val(&folded, *addr);
                let fv = get_val(&folded, *value);
                let fc = get_val(&folded, *cond);
                let bits = request.data_width_bits;
                let step_num = steps.len() + 1;
                let step_id = format!("i{insn_index}_st{step_num}");
                let out_id = format!("i{insn_index}_out_mem_{step_num}");
                let mut deps = fa.deps.clone();
                deps.extend(fv.deps.iter().cloned());
                deps.extend(fc.deps.iter().cloned());
                let mut roles = BTreeMap::new();
                for d in &fa.deps {
                    roles.insert(d.clone(), "address".to_string());
                }
                for d in &fv.deps {
                    roles.insert(d.clone(), "value".to_string());
                }
                for d in &fc.deps {
                    roles.insert(d.clone(), "guard".to_string());
                }
                steps.push(SemanticStep {
                    id: step_id.clone(),
                    num: step_num,
                    kind: "memory".to_string(),
                    title: format!("Conditional store ({bits}-bit)"),
                    expr: format!("if {} → mem[{}] ← {}", fc.text, fa.text, fv.text),
                    bits,
                    note: "Guarded memory store.".to_string(),
                    deps: deps.iter().cloned().collect(),
                    modifies: vec![out_id.clone()],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                outputs.push(SemanticOutput {
                    id: out_id,
                    name: format!("mem[{}]", fa.text),
                    parent: "MEMORY".to_string(),
                    category: "memory".to_string(),
                    is_flag: false,
                    action: "Conditional Store".to_string(),
                    formula: format!("if {} then {}", fc.text, fv.text),
                    bits,
                    conditional: true,
                    deps: deps.into_iter().collect(),
                    roles,
                    step_ids: vec![step_id],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_formula: None,
                    known_const: None,
                    known_pattern: None,
                });
            }
            Node::WriteReg { reg, value, policy } => {
                let fv = get_val(&folded, *value);
                let name = register_name(family, *reg);
                let (parent, _, _) = parent_name_of(*reg, manifest, family);
                let wkind = effective_write_kind(*reg, *policy, manifest);
                let is_flag = is_flag_register(*reg);
                let known_fact = known.as_ref().and_then(|k| k.get(*value));
                let known_const = known_fact
                    .and_then(|f| f.known.constant_limbs())
                    .map(|l| limbs_to_hex(l, reg.bits))
                    .or_else(|| fv.is_const.clone());
                let known_pattern = known_fact.map(|f| known_bits_pattern(&f.known));

                let mut roles = BTreeMap::new();
                for d in &fv.deps {
                    roles.insert(
                        d.clone(),
                        if is_flag { "derived" } else { "value" }.to_string(),
                    );
                }

                if is_flag {
                    let action = if fv.is_choice {
                        "Undefined / Choice".to_string()
                    } else if let Some(ref c) = known_const {
                        if c == "0x0" || c == "0" {
                            "Cleared (0)".to_string()
                        } else if c == "0x1" || c == "1" {
                            "Set (1)".to_string()
                        } else {
                            "Constant".to_string()
                        }
                    } else {
                        "Computed".to_string()
                    };
                    let out_id = format!("i{insn_index}_out_{name}_{idx}");
                    let future_step_id = format!("i{insn_index}_st{}", steps.len() + 1);
                    pending_flag_events.push((
                        name.clone(),
                        out_id.clone(),
                        event_id,
                        fv.deps.clone(),
                    ));
                    outputs.push(SemanticOutput {
                        id: out_id,
                        name,
                        parent,
                        category: "flag".to_string(),
                        is_flag: true,
                        action,
                        formula: fv.full_text,
                        bits: reg.bits,
                        conditional: false,
                        deps: fv.deps.into_iter().collect(),
                        roles,
                        step_ids: vec![future_step_id],
                        event_ids: vec![event_id],
                        status: "kept".to_string(),
                        status_reason: None,
                        previous_formula: None,
                        known_const,
                        known_pattern,
                    });
                } else {
                    flush_flags(&mut pending_flag_events, &mut steps);
                    let action = match wkind {
                        WriteKind::ZeroExtend => format!("Zero-Ext → {parent}"),
                        WriteKind::Merge => format!("Merge into {parent}"),
                        WriteKind::Replace | WriteKind::Exact => "Overwritten".to_string(),
                    };
                    let step_num = steps.len() + 1;
                    let step_id = format!("i{insn_index}_st{step_num}");
                    let out_id = format!("i{insn_index}_out_{name}_{idx}");
                    let note = match wkind {
                        WriteKind::ZeroExtend => {
                            format!(
                                "Writes {} bits and zero-extends upper bits of {parent}.",
                                reg.bits
                            )
                        }
                        WriteKind::Merge => {
                            format!(
                                "Writes {} bits and preserves the remaining bits of {parent}.",
                                reg.bits
                            )
                        }
                        _ => format!("Writes full {}-bit register {name}.", reg.bits),
                    };
                    steps.push(SemanticStep {
                        id: step_id.clone(),
                        num: step_num,
                        kind: "write".to_string(),
                        title: format!("Write {name}"),
                        expr: format!("{name} ← {}", fv.full_text),
                        bits: reg.bits,
                        note,
                        deps: fv.deps.iter().cloned().collect(),
                        modifies: vec![out_id.clone()],
                        event_ids: vec![event_id],
                        status: "kept".to_string(),
                        status_reason: None,
                        previous_expr: None,
                    });
                    outputs.push(SemanticOutput {
                        id: out_id,
                        name,
                        parent,
                        category: "register".to_string(),
                        is_flag: false,
                        action,
                        formula: fv.full_text,
                        bits: reg.bits,
                        conditional: false,
                        deps: fv.deps.into_iter().collect(),
                        roles,
                        step_ids: vec![step_id],
                        event_ids: vec![event_id],
                        status: "kept".to_string(),
                        status_reason: None,
                        previous_formula: None,
                        known_const,
                        known_pattern,
                    });
                }
            }
            Node::WriteRegCond {
                reg,
                value,
                cond,
                policy,
            } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let fv = get_val(&folded, *value);
                let fc = get_val(&folded, *cond);
                let name = register_name(family, *reg);
                let (parent, _, _) = parent_name_of(*reg, manifest, family);
                let is_flag = is_flag_register(*reg);
                let _ = effective_write_kind(*reg, *policy, manifest);
                let step_num = steps.len() + 1;
                let step_id = format!("i{insn_index}_st{step_num}");
                let out_id = format!("i{insn_index}_out_{name}_{idx}");
                let mut deps = fv.deps.clone();
                deps.extend(fc.deps.iter().cloned());
                let mut roles = BTreeMap::new();
                for d in &fv.deps {
                    roles.insert(d.clone(), "value".to_string());
                }
                for d in &fc.deps {
                    roles.insert(d.clone(), "condition".to_string());
                }
                steps.push(SemanticStep {
                    id: step_id.clone(),
                    num: step_num,
                    kind: if is_flag { "flags" } else { "write" }.to_string(),
                    title: format!("Conditional write to {name}"),
                    expr: format!("if {} → {name} ← {}", fc.text, fv.text),
                    bits: reg.bits,
                    note: "Only commits when guard condition is true.".to_string(),
                    deps: deps.iter().cloned().collect(),
                    modifies: vec![out_id.clone()],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                outputs.push(SemanticOutput {
                    id: out_id,
                    name,
                    parent,
                    category: if is_flag { "flag" } else { "register" }.to_string(),
                    is_flag,
                    action: "Conditional Write".to_string(),
                    formula: format!("if {} then {}", fc.full_text, fv.full_text),
                    bits: reg.bits,
                    conditional: true,
                    deps: deps.into_iter().collect(),
                    roles,
                    step_ids: vec![step_id],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_formula: None,
                    known_const: None,
                    known_pattern: None,
                });
            }
            Node::TrapIf { cond, kind, .. } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let fc = get_val(&folded, *cond);
                let step_num = steps.len() + 1;
                let step_id = format!("i{insn_index}_st{step_num}");
                let out_id = format!("i{insn_index}_out_trap_{step_num}");
                let mut roles = BTreeMap::new();
                for d in &fc.deps {
                    roles.insert(d.clone(), "guard".to_string());
                }
                steps.push(SemanticStep {
                    id: step_id.clone(),
                    num: step_num,
                    kind: "guard".to_string(),
                    title: format!("Guard: trap {}", kind.name),
                    expr: format!("if {} → trap {}", fc.text, kind.name),
                    bits: 1,
                    note: format!(
                        "Raises {:?} ({:?}) if condition holds.",
                        kind.class, kind.trigger
                    ),
                    deps: fc.deps.iter().cloned().collect(),
                    modifies: vec![out_id.clone()],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                outputs.push(SemanticOutput {
                    id: out_id,
                    name: format!("Trap: {}", kind.name),
                    parent: "FAULT".to_string(),
                    category: "fault".to_string(),
                    is_flag: false,
                    action: "Conditional Trap".to_string(),
                    formula: format!("if {}", fc.text),
                    bits: 0,
                    conditional: true,
                    deps: fc.deps.into_iter().collect(),
                    roles,
                    step_ids: vec![step_id],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_formula: None,
                    known_const: None,
                    known_pattern: None,
                });
            }
            Node::Fault { kind } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let step_num = steps.len() + 1;
                let step_id = format!("i{insn_index}_st{step_num}");
                let out_id = format!("i{insn_index}_out_fault_{step_num}");
                steps.push(SemanticStep {
                    id: step_id.clone(),
                    num: step_num,
                    kind: "guard".to_string(),
                    title: format!("Unconditional fault {}", kind.name),
                    expr: format!("fault {}", kind.name),
                    bits: 0,
                    note: format!("Raises {:?} ({:?}).", kind.class, kind.trigger),
                    deps: Vec::new(),
                    modifies: vec![out_id.clone()],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                outputs.push(SemanticOutput {
                    id: out_id,
                    name: format!("Fault: {}", kind.name),
                    parent: "FAULT".to_string(),
                    category: "fault".to_string(),
                    is_flag: false,
                    action: "Fault".to_string(),
                    formula: kind.name.to_string(),
                    bits: 0,
                    conditional: false,
                    deps: Vec::new(),
                    roles: BTreeMap::new(),
                    step_ids: vec![step_id],
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_formula: None,
                    known_const: None,
                    known_pattern: None,
                });
            }
            Node::Commit => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let step_num = steps.len() + 1;
                steps.push(SemanticStep {
                    id: format!("i{insn_index}_st{step_num}"),
                    num: step_num,
                    kind: "commit".to_string(),
                    title: "Architectural Commit Barrier".to_string(),
                    expr: "── COMMIT ──".to_string(),
                    bits: 0,
                    note: "Prior mutations remain visible even if a later operation faults."
                        .to_string(),
                    deps: Vec::new(),
                    modifies: Vec::new(),
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
            }
            Node::Intrinsic {
                descriptor,
                dst,
                args,
                ..
            } => {
                flush_flags(&mut pending_flag_events, &mut steps);
                let arg_vals: Vec<FoldedVal> = args.iter().map(|v| get_val(&folded, *v)).collect();
                let mut deps = BTreeSet::new();
                for av in &arg_vals {
                    deps.extend(av.deps.iter().cloned());
                }
                let arg_list = arg_vals
                    .iter()
                    .map(|a| a.text.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                let bits = dst.and_then(|v| fragment.bits(v)).unwrap_or(0);
                let step_num = steps.len() + 1;
                let expr = if let Some(d) = dst {
                    temp_counter += 1;
                    let tname = format!("op{temp_counter}");
                    folded.insert(*d, FoldedVal::atom(tname.clone(), bits, deps.clone()));
                    format!("{tname} = {}({arg_list})", descriptor.identity.name)
                } else {
                    format!("{}({arg_list})", descriptor.identity.name)
                };
                steps.push(SemanticStep {
                    id: format!("i{insn_index}_st{step_num}"),
                    num: step_num,
                    kind: "opaque".to_string(),
                    title: format!("Opaque intrinsic {}", descriptor.identity.name),
                    expr,
                    bits,
                    note: "Structured opaque semantic boundary.".to_string(),
                    deps: deps.into_iter().collect(),
                    modifies: Vec::new(),
                    event_ids: vec![event_id],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
            }
            _ => {
                // Any other value-producing node (FP, atomics, IntrinsicMulti, etc.)
                let outs = node.outputs();
                let ins = node.inputs();
                let mut deps = BTreeSet::new();
                for v in &ins {
                    deps.extend(get_val(&folded, *v).deps);
                }
                let (_, label, bits) = rtl_node_kind_and_label(fragment, node, family);
                if !outs.is_empty() {
                    flush_flags(&mut pending_flag_events, &mut steps);
                    temp_counter += 1;
                    let tname = format!("v_op{temp_counter}");
                    let step_num = steps.len() + 1;
                    steps.push(SemanticStep {
                        id: format!("i{insn_index}_st{step_num}"),
                        num: step_num,
                        kind: "compute".to_string(),
                        title: label.clone(),
                        expr: rtl_lines.get(idx).cloned().unwrap_or(label),
                        bits,
                        note: "Lower-level semantic operation.".to_string(),
                        deps: deps.iter().cloned().collect(),
                        modifies: Vec::new(),
                        event_ids: vec![event_id],
                        status: "kept".to_string(),
                        status_reason: None,
                        previous_expr: None,
                    });
                    for o in outs {
                        let obits = fragment.bits(o).unwrap_or(bits);
                        folded.insert(o, FoldedVal::atom(tname.clone(), obits, deps.clone()));
                    }
                }
            }
        }
    }
    flush_flags(&mut pending_flag_events, &mut steps);

    // Summarize non-trivial control transfer as an explicit step + output!
    let control_summary = summarize_control(
        &fragment.control,
        &folded,
        &mut steps,
        &mut outputs,
        insn_index,
    );

    // Add terminal control node to RTL DAG so branch/jump dependencies show in Microarch View.
    let ctrl_srcs: Vec<String> = fragment
        .control_inputs()
        .unwrap_or_default()
        .iter()
        .map(|v| format!("v{}", v.0))
        .collect();
    rtl_nodes.push(RtlNodeGraphEntry {
        id: fragment.nodes.len(),
        event_id: u32::MAX,
        kind: "control".to_string(),
        label: control_summary.clone(),
        rtl_line: format!("end {rtl_control}"),
        bits: 0,
        dst: None,
        srcs: ctrl_srcs,
        known_pattern: None,
        demanded_pattern: None,
        arch_parent: None,
        arch_access: None,
        status: "kept".to_string(),
        status_reason: None,
    });

    let fully_eliminated = fragment.nodes.is_empty() && control_summary == "fall-through";

    InsnSemanticGraph {
        insn_index,
        block_id,
        address: format!("{address:#x}"),
        disassembly: disassembly.to_string(),
        mnemonic: mnemonic.to_string(),
        raw_node_count: fragment.nodes.len(),
        control_summary,
        inputs: inputs_map.into_values().collect(),
        steps,
        outputs,
        rtl_nodes,
        rtl_lines,
        rtl_control,
        fully_eliminated,
    }
}

fn format_ctrl_target(
    dest: &ControlDestination<ControlTarget<ValueId>>,
    folded: &BTreeMap<ValueId, FoldedVal>,
) -> (String, BTreeSet<String>) {
    match dest {
        ControlDestination::Target(ControlTarget::NextInstruction) => {
            ("next instruction".to_string(), BTreeSet::new())
        }
        ControlDestination::Target(ControlTarget::Direct(va)) => {
            (format!("{va:#x}"), BTreeSet::new())
        }
        ControlDestination::Target(ControlTarget::Indirect(v)) => {
            if let Some(fv) = folded.get(v) {
                (fv.full_text.clone(), fv.deps.clone())
            } else {
                (format!("v{}", v.0), BTreeSet::new())
            }
        }
        ControlDestination::Trap(t) => (format!("trap {}", t.kind().name), BTreeSet::new()),
        ControlDestination::Stop(s) => (format!("stop {:?}", s.reason()), BTreeSet::new()),
        _ => ("other".to_string(), BTreeSet::new()),
    }
}

fn summarize_control(
    control: &SemanticControl<ValueId>,
    folded: &BTreeMap<ValueId, FoldedVal>,
    steps: &mut Vec<SemanticStep>,
    outputs: &mut Vec<SemanticOutput>,
    insn_index: usize,
) -> String {
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            let succs = edges.successors();
            if succs.len() == 1
                && matches!(succs[0].guard(), ControlGuard::Always)
                && matches!(
                    succs[0].destination(),
                    ControlDestination::Target(ControlTarget::NextInstruction)
                )
            {
                return "fall-through".to_string();
            }
            if succs.len() == 2
                && let ControlGuard::When(cond_v) = succs[0].guard()
            {
                let cond_text = folded
                    .get(cond_v)
                    .map(|f| f.full_text.clone())
                    .unwrap_or_else(|| format!("v{}", cond_v.0));
                let mut deps = folded
                    .get(cond_v)
                    .map(|f| f.deps.clone())
                    .unwrap_or_default();
                let (taken_str, taken_deps) = format_ctrl_target(succs[0].destination(), folded);
                let (fall_str, _) = format_ctrl_target(succs[1].destination(), folded);
                deps.extend(taken_deps);
                let summary = format!("branch if ({cond_text}) → {taken_str} else {fall_str}");
                let step_num = steps.len() + 1;
                let step_id = format!("i{insn_index}_st{step_num}");
                let out_id = format!("i{insn_index}_out_ctrl");
                let mut roles = BTreeMap::new();
                for d in &deps {
                    roles.insert(d.clone(), "branch cond".to_string());
                }
                steps.push(SemanticStep {
                    id: step_id.clone(),
                    num: step_num,
                    kind: "control".to_string(),
                    title: "Conditional branch".to_string(),
                    expr: summary.clone(),
                    bits: 1,
                    note: "Transfers control when predicate holds, otherwise falls through."
                        .to_string(),
                    deps: deps.iter().cloned().collect(),
                    modifies: vec![out_id.clone()],
                    event_ids: vec![u32::MAX],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                outputs.push(SemanticOutput {
                    id: out_id,
                    name: "Control (PC)".to_string(),
                    parent: "PC".to_string(),
                    category: "control".to_string(),
                    is_flag: false,
                    action: "Branch".to_string(),
                    formula: summary.clone(),
                    bits: 64,
                    conditional: true,
                    deps: deps.into_iter().collect(),
                    roles,
                    step_ids: vec![step_id],
                    event_ids: vec![u32::MAX],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_formula: None,
                    known_const: None,
                    known_pattern: None,
                });
                return summary;
            }
            if succs.len() == 1 && matches!(succs[0].guard(), ControlGuard::Always) {
                let (tgt_str, deps) = format_ctrl_target(succs[0].destination(), folded);
                let action = match succs[0].destination() {
                    ControlDestination::Stop(_) => "Stop",
                    ControlDestination::Trap(_) => "Trap",
                    ControlDestination::Target(ControlTarget::Indirect(_)) => {
                        "Return / Indirect Jump"
                    }
                    _ => "Jump",
                };
                let summary = format!("{} → {tgt_str}", action.to_lowercase());
                let step_num = steps.len() + 1;
                let step_id = format!("i{insn_index}_st{step_num}");
                let out_id = format!("i{insn_index}_out_ctrl");
                let mut roles = BTreeMap::new();
                for d in &deps {
                    roles.insert(d.clone(), "target".to_string());
                }
                steps.push(SemanticStep {
                    id: step_id.clone(),
                    num: step_num,
                    kind: "control".to_string(),
                    title: action.to_string(),
                    expr: summary.clone(),
                    bits: 64,
                    note: "Unconditional control transfer.".to_string(),
                    deps: deps.iter().cloned().collect(),
                    modifies: vec![out_id.clone()],
                    event_ids: vec![u32::MAX],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_expr: None,
                });
                outputs.push(SemanticOutput {
                    id: out_id,
                    name: "Control (PC)".to_string(),
                    parent: "PC".to_string(),
                    category: "control".to_string(),
                    is_flag: false,
                    action: action.to_string(),
                    formula: tgt_str,
                    bits: 64,
                    conditional: false,
                    deps: deps.into_iter().collect(),
                    roles,
                    step_ids: vec![step_id],
                    event_ids: vec![u32::MAX],
                    status: "kept".to_string(),
                    status_reason: None,
                    previous_formula: None,
                    known_const: None,
                    known_pattern: None,
                });
                return summary;
            }
            "control transfer".to_string()
        }
        ControlTransferInner::Call(call) => {
            let (tgt_str, deps) = format_ctrl_target(call.target().destination(), folded);
            let summary = format!("call {tgt_str}");
            let step_num = steps.len() + 1;
            let step_id = format!("i{insn_index}_st{step_num}");
            let out_id = format!("i{insn_index}_out_ctrl");
            let mut roles = BTreeMap::new();
            for d in &deps {
                roles.insert(d.clone(), "target".to_string());
            }
            steps.push(SemanticStep {
                id: step_id.clone(),
                num: step_num,
                kind: "control".to_string(),
                title: "Call transfer".to_string(),
                expr: summary.clone(),
                bits: 64,
                note: "Transfers control to callee and records return link.".to_string(),
                deps: deps.iter().cloned().collect(),
                modifies: vec![out_id.clone()],
                event_ids: vec![u32::MAX],
                status: "kept".to_string(),
                status_reason: None,
                previous_expr: None,
            });
            outputs.push(SemanticOutput {
                id: out_id,
                name: "Control (PC)".to_string(),
                parent: "PC".to_string(),
                category: "control".to_string(),
                is_flag: false,
                action: "Call".to_string(),
                formula: summary.clone(),
                bits: 64,
                conditional: false,
                deps: deps.into_iter().collect(),
                roles,
                step_ids: vec![step_id],
                event_ids: vec![u32::MAX],
                status: "kept".to_string(),
                status_reason: None,
                previous_formula: None,
                known_const: None,
                known_pattern: None,
            });
            summary
        }
        ControlTransferInner::Repeat(_) => "repeat loop".to_string(),
        _ => "control".to_string(),
    }
}

// ── Cross-Instruction Sequence Edges & Stage Diffing ─────────────────────

#[derive(Clone, Debug)]
struct WriterRecord {
    insn_index: usize,
    block_id: u32,
    output_name: String,
    bits: u16,
    is_flag: bool,
    was_read: bool,
    net_output: SequenceNetOutput,
}

/// Compute CFG-aware cross-instruction data/flag/memory/killed edges and net
/// sequence reads & modifies across a lifted multi-block function.
pub fn analyze_sequence_interactions(
    instructions: &[InsnSemanticGraph],
    cfg_block_edges: &[(u32, u32)],
) -> (Vec<SequenceEdge>, Vec<SemanticPort>, Vec<SequenceNetOutput>) {
    if instructions.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Group instruction indices by basic block while preserving within-block order.
    let mut block_insns: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (pos, insn) in instructions.iter().enumerate() {
        block_insns.entry(insn.block_id).or_default().push(pos);
    }

    // Build internal CFG predecessor & successor adjacency maps restricted to blocks present here.
    let mut preds: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut succs: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &(from_b, to_b) in cfg_block_edges {
        if block_insns.contains_key(&from_b) && block_insns.contains_key(&to_b) && from_b != to_b {
            let s = succs.entry(from_b).or_default();
            if !s.contains(&to_b) {
                s.push(to_b);
            }
            let p = preds.entry(to_b).or_default();
            if !p.contains(&from_b) {
                p.push(from_b);
            }
        }
    }

    // Order blocks in BFS/topological CFG traversal order starting from entry blocks (0 preds),
    // breaking ties by lowest instruction index in the block.
    let mut block_order: Vec<u32> = Vec::with_capacity(block_insns.len());
    let mut visited: BTreeSet<u32> = BTreeSet::new();
    let mut roots: Vec<u32> = block_insns
        .keys()
        .copied()
        .filter(|b| preds.get(b).is_none_or(|p| p.is_empty()))
        .collect();
    roots.sort_by_key(|b| {
        block_insns[b]
            .first()
            .map_or(usize::MAX, |&pos| instructions[pos].insn_index)
    });

    let mut queue = std::collections::VecDeque::from(roots);
    while let Some(b) = queue.pop_front() {
        if !visited.insert(b) {
            continue;
        }
        block_order.push(b);
        if let Some(nexts) = succs.get(&b) {
            let mut sorted_nexts = nexts.clone();
            sorted_nexts.sort_by_key(|nb| {
                block_insns[nb]
                    .first()
                    .map_or(usize::MAX, |&pos| instructions[pos].insn_index)
            });
            for nb in sorted_nexts {
                if !visited.contains(&nb) {
                    queue.push_back(nb);
                }
            }
        }
    }
    // Append any unreachable / cyclic blocks deterministically by first instruction index.
    let mut remaining: Vec<u32> = block_insns
        .keys()
        .copied()
        .filter(|b| !visited.contains(b))
        .collect();
    remaining.sort_by_key(|b| {
        block_insns[b]
            .first()
            .map_or(usize::MAX, |&pos| instructions[pos].insn_index)
    });
    block_order.extend(remaining);

    // Per-block exit reaching-definition state.
    let mut exit_writers: BTreeMap<u32, BTreeMap<String, Vec<WriterRecord>>> = BTreeMap::new();
    let mut exit_mem: BTreeMap<u32, Vec<(usize, String, u16)>> = BTreeMap::new();
    let mut exit_ext_deps: BTreeMap<u32, BTreeMap<String, BTreeSet<String>>> = BTreeMap::new();

    let mut edges: Vec<SequenceEdge> = Vec::new();
    let mut edge_seen: BTreeSet<(usize, String, usize, String, String)> = BTreeSet::new();
    let mut seq_reads_map: BTreeMap<String, SemanticPort> = BTreeMap::new();
    let mut control_and_mem_outputs: BTreeMap<String, SequenceNetOutput> = BTreeMap::new();
    let mut read_writers: BTreeSet<(usize, String)> = BTreeSet::new();

    for &block_id in &block_order {
        let block_preds: Vec<u32> = preds
            .get(&block_id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|p| exit_writers.contains_key(p))
            .collect();

        // Merge reaching definitions from actual CFG predecessors only.
        let mut cur_writers: BTreeMap<String, Vec<WriterRecord>> = BTreeMap::new();
        let mut cur_mem: Vec<(usize, String, u16)> = Vec::new();
        let mut cur_ext_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

        for &p in &block_preds {
            if let Some(pw) = exit_writers.get(&p) {
                for (parent, recs) in pw {
                    let slot = cur_writers.entry(parent.clone()).or_default();
                    for rec in recs {
                        if !slot.iter().any(|x| {
                            x.insn_index == rec.insn_index && x.output_name == rec.output_name
                        }) {
                            slot.push(rec.clone());
                        }
                    }
                }
            }
            if let Some(pm) = exit_mem.get(&p) {
                for m in pm {
                    if !cur_mem.iter().any(|x| x.0 == m.0 && x.1 == m.1) {
                        cur_mem.push(m.clone());
                    }
                }
            }
            if let Some(pe) = exit_ext_deps.get(&p) {
                for (parent, deps) in pe {
                    cur_ext_deps
                        .entry(parent.clone())
                        .or_default()
                        .extend(deps.iter().cloned());
                }
            }
        }

        let single_linear_pred =
            block_preds.len() == 1 && succs.get(&block_preds[0]).is_some_and(|s| s.len() == 1);

        for &pos in &block_insns[&block_id] {
            let insn = &instructions[pos];
            let insn_idx = insn.insn_index;

            // 1. Inputs read by this instruction
            let mut insn_ext_deps_by_input: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            for inp in &insn.inputs {
                if inp.kind == "choice" {
                    let mut s = BTreeSet::new();
                    s.insert(inp.name.clone());
                    insn_ext_deps_by_input.insert(inp.name.clone(), s);
                    continue;
                }
                if inp.kind == "memory" {
                    if !cur_mem.is_empty() {
                        for (w_idx, w_out, w_bits) in &cur_mem {
                            if *w_idx != insn_idx {
                                let key = (
                                    *w_idx,
                                    w_out.clone(),
                                    insn_idx,
                                    inp.name.clone(),
                                    "memory".to_string(),
                                );
                                if edge_seen.insert(key) {
                                    edges.push(SequenceEdge {
                                        from_insn: *w_idx,
                                        from_output: w_out.clone(),
                                        to_insn: insn_idx,
                                        to_input: inp.name.clone(),
                                        kind: "memory".to_string(),
                                        label: "MEM".to_string(),
                                        bits: *w_bits,
                                        status: "live".to_string(),
                                    });
                                }
                            }
                        }
                    } else {
                        seq_reads_map
                            .entry("MEMORY".to_string())
                            .or_insert_with(|| inp.clone());
                    }
                    let mut s = BTreeSet::new();
                    s.insert("mem".to_string());
                    insn_ext_deps_by_input.insert(inp.name.clone(), s);
                    continue;
                }

                if let Some(recs) = cur_writers.get_mut(&inp.parent)
                    && !recs.is_empty()
                {
                    for rec in recs.iter_mut() {
                        if rec.insn_index != insn_idx {
                            rec.was_read = true;
                            read_writers.insert((rec.insn_index, rec.output_name.clone()));
                            let kind = if rec.is_flag { "flag" } else { "data" }.to_string();
                            let key = (
                                rec.insn_index,
                                rec.output_name.clone(),
                                insn_idx,
                                inp.name.clone(),
                                kind.clone(),
                            );
                            if edge_seen.insert(key) {
                                edges.push(SequenceEdge {
                                    from_insn: rec.insn_index,
                                    from_output: rec.output_name.clone(),
                                    to_insn: insn_idx,
                                    to_input: inp.name.clone(),
                                    kind,
                                    label: inp.parent.clone(),
                                    bits: rec.bits.min(inp.bits),
                                    status: "live".to_string(),
                                });
                            }
                        }
                    }
                    let ext = cur_ext_deps.get(&inp.parent).cloned().unwrap_or_default();
                    insn_ext_deps_by_input.insert(inp.name.clone(), ext);
                } else {
                    seq_reads_map
                        .entry(inp.parent.clone())
                        .or_insert_with(|| SemanticPort {
                            id: format!("seq_in_{}", inp.parent),
                            name: inp.parent.clone(),
                            parent: inp.parent.clone(),
                            bits: inp.bits,
                            kind: inp.kind.clone(),
                            is_flag: inp.is_flag,
                        });
                    let mut s = BTreeSet::new();
                    s.insert(inp.parent.clone());
                    insn_ext_deps_by_input.insert(inp.name.clone(), s);
                }
            }

            // 2. Outputs written by this instruction (skip already-eliminated ghost outputs)
            for out in &insn.outputs {
                if out.status == "eliminated" {
                    continue;
                }
                let mut ext_deps = BTreeSet::new();
                for d in &out.deps {
                    if let Some(mapped) = insn_ext_deps_by_input.get(d) {
                        ext_deps.extend(mapped.iter().cloned());
                    } else {
                        ext_deps.insert(d.clone());
                    }
                }

                if out.category == "memory" {
                    cur_mem = vec![(insn_idx, out.name.clone(), out.bits)];
                    control_and_mem_outputs.insert(
                        format!("MEM@{insn_idx}"),
                        SequenceNetOutput {
                            name: out.name.clone(),
                            parent: "MEMORY".to_string(),
                            category: "memory".to_string(),
                            is_flag: false,
                            source_insn: insn_idx,
                            source_block: block_id,
                            source_disasm: insn.disassembly.clone(),
                            formula: out.formula.clone(),
                            bits: out.bits,
                            deps: ext_deps.into_iter().collect(),
                            status: out.status.clone(),
                            status_reason: out.status_reason.clone(),
                        },
                    );
                    continue;
                }

                if matches!(out.category.as_str(), "control" | "fault") {
                    control_and_mem_outputs.insert(
                        format!("{}@{insn_idx}", out.category.to_uppercase()),
                        SequenceNetOutput {
                            name: out.name.clone(),
                            parent: out.parent.clone(),
                            category: out.category.clone(),
                            is_flag: false,
                            source_insn: insn_idx,
                            source_block: block_id,
                            source_disasm: insn.disassembly.clone(),
                            formula: out.formula.clone(),
                            bits: out.bits,
                            deps: ext_deps.into_iter().collect(),
                            status: out.status.clone(),
                            status_reason: out.status_reason.clone(),
                        },
                    );
                    continue;
                }

                // Register or flag write: check for unread overwrites within the same block
                // or a direct single-successor predecessor (never across sibling branches!).
                let full_overwrite = !out.conditional && !out.action.starts_with("Merge");
                if full_overwrite {
                    if let Some(prev_recs) = cur_writers.get(&out.parent) {
                        for prev in prev_recs {
                            let same_or_linear = prev.block_id == block_id || single_linear_pred;
                            if same_or_linear
                                && prev.insn_index != insn_idx
                                && !prev.was_read
                                && !read_writers
                                    .contains(&(prev.insn_index, prev.output_name.clone()))
                            {
                                let key = (
                                    prev.insn_index,
                                    prev.output_name.clone(),
                                    insn_idx,
                                    out.name.clone(),
                                    "killed".to_string(),
                                );
                                if edge_seen.insert(key) {
                                    edges.push(SequenceEdge {
                                        from_insn: prev.insn_index,
                                        from_output: prev.output_name.clone(),
                                        to_insn: insn_idx,
                                        to_input: out.name.clone(),
                                        kind: "killed".to_string(),
                                        label: format!("{} overwritten", out.parent),
                                        bits: prev.bits,
                                        status: "killed".to_string(),
                                    });
                                }
                            }
                        }
                    }
                } else if let Some(prev_deps) = cur_ext_deps.get(&out.parent) {
                    ext_deps.extend(prev_deps.iter().cloned());
                }

                let net_output = SequenceNetOutput {
                    name: out.name.clone(),
                    parent: out.parent.clone(),
                    category: out.category.clone(),
                    is_flag: out.is_flag,
                    source_insn: insn_idx,
                    source_block: block_id,
                    source_disasm: insn.disassembly.clone(),
                    formula: out.formula.clone(),
                    bits: out.bits,
                    deps: ext_deps.iter().cloned().collect(),
                    status: out.status.clone(),
                    status_reason: out.status_reason.clone(),
                };
                cur_writers.insert(
                    out.parent.clone(),
                    vec![WriterRecord {
                        insn_index: insn_idx,
                        block_id,
                        output_name: out.name.clone(),
                        bits: out.bits,
                        is_flag: out.is_flag,
                        was_read: false,
                        net_output,
                    }],
                );
                cur_ext_deps.insert(out.parent.clone(), ext_deps);
            }
        }

        exit_writers.insert(block_id, cur_writers);
        exit_mem.insert(block_id, cur_mem);
        exit_ext_deps.insert(block_id, cur_ext_deps);
    }

    // Collect surviving register/flag outputs from all exit blocks (no internal CFG successors).
    let mut exit_blocks: Vec<u32> = block_order
        .iter()
        .copied()
        .filter(|b| succs.get(b).is_none_or(|s| s.is_empty()))
        .collect();
    if exit_blocks.is_empty()
        && let Some(&last) = block_order.last()
    {
        exit_blocks.push(last);
    }

    let mut net_outputs_map: BTreeMap<(String, usize), SequenceNetOutput> = BTreeMap::new();
    for b in exit_blocks {
        if let Some(writers) = exit_writers.get(&b) {
            for (parent, recs) in writers {
                for rec in recs {
                    net_outputs_map
                        .entry((parent.clone(), rec.insn_index))
                        .or_insert_with(|| rec.net_output.clone());
                }
            }
        }
    }

    let mut seq_modifies: Vec<SequenceNetOutput> = net_outputs_map.into_values().collect();
    seq_modifies.extend(control_and_mem_outputs.into_values());
    // Sort cleanly: registers first, then memory, then flags, then control/fault, by name & source_insn.
    seq_modifies.sort_by(|a, b| {
        let rank = |cat: &str| match cat {
            "register" => 0u8,
            "memory" => 1,
            "flag" => 2,
            "control" => 3,
            _ => 4,
        };
        rank(&a.category)
            .cmp(&rank(&b.category))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.source_insn.cmp(&b.source_insn))
    });

    (edges, seq_reads_map.into_values().collect(), seq_modifies)
}

/// Annotate `current` instructions against `raw` baseline so removed dead flags,
/// folded writes, and simplified formulas stay clearly inspectable with reasons.
pub fn diff_stage_against_raw(
    raw_insns: &[InsnSemanticGraph],
    raw_edges: &[SequenceEdge],
    stage_id: &str,
    current_insns: &mut [InsnSemanticGraph],
) -> (usize, usize) {
    // Index raw baseline by `(insn_index, address)` and fallback `insn_index`
    // so block renumbering across optimization passes NEVER mismatches instructions.
    let mut raw_by_key: BTreeMap<(usize, &str), &InsnSemanticGraph> = BTreeMap::new();
    let mut raw_by_idx: BTreeMap<usize, &InsnSemanticGraph> = BTreeMap::new();
    for raw in raw_insns {
        raw_by_key.insert((raw.insn_index, raw.address.as_str()), raw);
        raw_by_idx.insert(raw.insn_index, raw);
    }

    // Map (from_insn_index, output_name) -> killer instruction index from Raw analysis.
    let mut killed_by: BTreeMap<(usize, String), usize> = BTreeMap::new();
    for e in raw_edges {
        if e.kind == "killed" {
            killed_by.insert((e.from_insn, e.from_output.clone()), e.to_insn);
        }
    }

    let mut reg_writes_eliminated = 0usize;
    let mut flag_writes_eliminated = 0usize;

    for cur in current_insns.iter_mut() {
        let Some(&raw) = raw_by_key
            .get(&(cur.insn_index, cur.address.as_str()))
            .or_else(|| raw_by_idx.get(&cur.insn_index))
        else {
            continue;
        };

        // Build lookup of kept outputs in current stage by (category, parent)
        let mut cur_out_by_parent: BTreeMap<(String, String), usize> = BTreeMap::new();
        for (oi, out) in cur.outputs.iter().enumerate() {
            cur_out_by_parent.insert((out.category.clone(), out.parent.clone()), oi);
        }

        // Track already-processed raw output keys so duplicate writes to the same flag
        // (e.g., AF unspecified + conditional AF clear on xor) don't double-count.
        let mut handled_raw_keys: BTreeSet<(String, String)> = BTreeSet::new();

        for raw_out in &raw.outputs {
            let key = (raw_out.category.clone(), raw_out.parent.clone());
            if !handled_raw_keys.insert(key.clone()) {
                continue;
            }
            if let Some(&cur_oi) = cur_out_by_parent.get(&key) {
                let cur_out = &mut cur.outputs[cur_oi];
                if cur_out.formula != raw_out.formula {
                    cur_out.status = "rewritten".to_string();
                    cur_out.previous_formula = Some(raw_out.formula.clone());
                    cur_out.status_reason = Some(match stage_id {
                        "local_simplify" => "Simplified by algebraic / known-bits rule".to_string(),
                        "forward_sccp" => {
                            "Forwarded / constant-propagated across instructions".to_string()
                        }
                        "flag_fusion_dce" => {
                            if cur_out.category == "control" {
                                "Fused flag condition directly into branch".to_string()
                            } else {
                                "Simplified after flag fusion & DCE".to_string()
                            }
                        }
                        _ => "Rewritten".to_string(),
                    });
                }
            } else if matches!(raw_out.category.as_str(), "register" | "flag") {
                if raw_out.is_flag {
                    flag_writes_eliminated += 1;
                } else {
                    reg_writes_eliminated += 1;
                }
                let reason = if let Some(&killer_idx) =
                    killed_by.get(&(cur.insn_index, raw_out.name.clone()))
                {
                    let killer_disasm = raw_by_idx
                        .get(&killer_idx)
                        .map(|i| i.disassembly.as_str())
                        .unwrap_or("later instruction");
                    format!(
                        "Dead {}: overwritten by I{killer_idx} (`{killer_disasm}`) before read",
                        if raw_out.is_flag { "flag" } else { "write" }
                    )
                } else if raw_out.is_flag {
                    "Dead flag: fused into branch or not live at exit".to_string()
                } else {
                    "Dead write: forwarded or unused before exit".to_string()
                };

                let mut ghost = raw_out.clone();
                ghost.status = "eliminated".to_string();
                ghost.status_reason = Some(reason);
                cur.outputs.push(ghost);
            }
        }

        // Mark eliminated steps (e.g., flag update step completely removed)
        let cur_step_kinds: BTreeSet<String> = cur
            .steps
            .iter()
            .map(|s| format!("{}:{}", s.kind, s.title))
            .collect();
        for raw_step in &raw.steps {
            if matches!(raw_step.kind.as_str(), "flags" | "write") {
                let any_kept = raw_step.modifies.iter().any(|mid| {
                    raw.outputs.iter().find(|o| &o.id == mid).is_some_and(|ro| {
                        cur_out_by_parent.contains_key(&(ro.category.clone(), ro.parent.clone()))
                    })
                });
                let key = format!("{}:{}", raw_step.kind, raw_step.title);
                if !any_kept && !cur_step_kinds.contains(&key) {
                    let mut ghost_step = raw_step.clone();
                    ghost_step.status = "eliminated".to_string();
                    ghost_step.status_reason = Some(if raw_step.kind == "flags" {
                        "All status flags in this step were eliminated as dead".to_string()
                    } else {
                        "Dead write eliminated".to_string()
                    });
                    cur.steps.push(ghost_step);
                }
            }
        }

        // Mark instruction fully eliminated if it had outputs in Raw and none survived.
        if !raw.outputs.is_empty()
            && cur.outputs.iter().all(|o| o.status == "eliminated")
            && cur.control_summary == "fall-through"
        {
            cur.fully_eliminated = true;
        }
    }

    (reg_writes_eliminated, flag_writes_eliminated)
}
