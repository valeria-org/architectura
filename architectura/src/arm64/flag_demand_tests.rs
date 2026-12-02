//! Consumer flag demand through the AArch64 lift: NZCV-writing forms emit
//! exactly the demanded flags, each with its full-demand program, and a
//! native provider skips the computation of an undemanded flag.

use std::collections::BTreeMap;

use crate::record::{ActionRecorder, SemanticAction, ValueRef};
use architectura_core::{
    BinaryMode, Cond, DecodedImmediate, Flag, FlagDemand, FlowClass, InsnView, LiftCtx, NoState,
    OperandView, RegisterDesc,
};

use crate::arm64::{profile_of, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};

struct MockInsn {
    ops: Vec<OperandView>,
    pred: Option<Cond>,
}

impl InsnView for MockInsn {
    fn operand_count(&self) -> usize {
        self.ops.len()
    }
    fn operand(&self, i: usize) -> OperandView {
        self.ops[i].clone()
    }
    fn operand_width(&self) -> u16 {
        64
    }
    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }
    fn byte_len(&self) -> usize {
        4
    }
    fn address(&self) -> u64 {
        0
    }
    fn next_address(&self) -> u64 {
        4
    }
    fn predicate(&self) -> Option<Cond> {
        self.pred
    }
}

fn xreg(num: u32) -> OperandView {
    OperandView::Register(RegisterDesc::physical(num, regmap::ARCH, 64))
}

fn imm(value: u64, bits: u16) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, bits).expect("fits"))
}

fn with_context<R>(
    demand: Option<FlagDemand>,
    body: impl FnOnce(&mut LiftCtx<'_, ActionRecorder>) -> R,
) -> (Vec<SemanticAction>, R) {
    let mut recorder = ActionRecorder::new();
    if let Some(demand) = demand {
        recorder.set_flag_demand(demand);
    }
    let profile = profile_of(A64).unwrap();
    let mut state = NoState;
    let result = {
        let mut ctx = LiftCtx {
            emitter: &mut recorder,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile,
            insn_va: 0,
            next_va: 4,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        body(&mut ctx)
    };
    (recorder.actions, result)
}

/// Lift `mnemonic` over `insn` through the public entry point.
fn lift_with(insn: &MockInsn, mnemonic: &str, demand: Option<FlagDemand>) -> Vec<SemanticAction> {
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .expect("test mnemonic exists");
    with_context(demand, |ctx| {
        crate::arm64::lift(ctx, insn, entry).expect("valid test semantics");
    })
    .0
}

fn lift(insn: &MockInsn, mnemonic: &str, demand: FlagDemand) -> Vec<SemanticAction> {
    lift_with(insn, mnemonic, Some(demand))
}

fn written_flags(actions: &[SemanticAction]) -> Vec<Flag> {
    actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::WriteReg { reg, .. } => ARM64_MANIFEST.flag_model.flag_of(*reg),
            _ => None,
        })
        .collect()
}

fn flag_value(actions: &[SemanticAction], flag: Flag) -> Option<ValueRef> {
    actions.iter().rev().find_map(|action| match action {
        SemanticAction::WriteReg { reg, value, .. }
            if ARM64_MANIFEST.flag_model.flag_of(*reg) == Some(flag) =>
        {
            Some(value.clone())
        }
        _ => None,
    })
}

fn rewrite_numbers(text: &str, prefix: &str, mut replacement: impl FnMut(u32) -> String) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(prefix) {
        let (head, tail) = rest.split_at(at + prefix.len());
        out.push_str(head);
        let digits = tail
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_digit())
            .count();
        if digits == 0 {
            rest = tail;
            continue;
        }
        let value: u32 = tail[..digits].parse().expect("digit run");
        out.push_str(&replacement(value));
        rest = &tail[digits..];
    }
    out.push_str(rest);
    out
}

fn defined_temps(action: &SemanticAction) -> Vec<u32> {
    let text = format!("{action:?}");
    let mut out = Vec::new();
    for prefix in ["dst: ", "dst: Some(", "old: ", "ok: "] {
        rewrite_numbers(&text, prefix, |value| {
            out.push(value);
            String::new()
        });
    }
    out
}

fn normalize(action: &SemanticAction, mut temp: impl FnMut(u32) -> Option<u32>) -> String {
    let text = format!("{action:?}");
    let text = rewrite_numbers(&text, "Temp(", |value| match temp(value) {
        Some(mapped) => mapped.to_string(),
        None => "?".to_owned(),
    });
    let mut text = rewrite_numbers(&text, "ChoiceId(", |_| "_".to_owned());
    text = rewrite_numbers(&text, "OpaqueExecutionId(", |_| "_".to_owned());
    for prefix in ["dst: ", "dst: Some(", "old: ", "ok: "] {
        text = rewrite_numbers(&text, prefix, |_| "_".to_owned());
    }
    text
}

fn expr(actions: &[SemanticAction], value: &ValueRef) -> String {
    fn render(actions: &[SemanticAction], value: u32, depth: usize) -> String {
        assert!(depth < 64, "expression tree is unexpectedly deep");
        let definition = actions
            .iter()
            .find(|action| defined_temps(action).contains(&value))
            .unwrap_or_else(|| panic!("temp {value} is defined"));
        let text = normalize(definition, Some);
        rewrite_numbers(&text, "Temp(", |inner| {
            format!("<{}>", render(actions, inner, depth + 1))
        })
    }
    match value {
        ValueRef::Temp(temp) => render(actions, *temp, 0),
        other => format!("{other:?}"),
    }
}

fn assert_subsequence_modulo_renaming(narrow: &[SemanticAction], full: &[SemanticAction]) {
    fn search(
        narrow: &[SemanticAction],
        full: &[SemanticAction],
        position: usize,
        cursor: usize,
        rename: &mut BTreeMap<u32, u32>,
    ) -> bool {
        let Some(action) = narrow.get(position) else {
            return true;
        };
        let wanted = normalize(action, |temp| rename.get(&temp).copied());
        for (index, candidate) in full.iter().enumerate().skip(cursor) {
            if normalize(candidate, Some) != wanted {
                continue;
            }
            let bound: Vec<_> = defined_temps(action)
                .into_iter()
                .zip(defined_temps(candidate))
                .collect();
            for &(from, to) in &bound {
                rename.insert(from, to);
            }
            if search(narrow, full, position + 1, index + 1, rename) {
                return true;
            }
            for &(from, _) in &bound {
                rename.remove(&from);
            }
        }
        false
    }
    assert!(
        search(narrow, full, 0, 0, &mut BTreeMap::new()),
        "the narrowed stream is not a subsequence of the full stream\nnarrowed:\n{narrow:#?}\nfull:\n{full:#?}"
    );
}

fn assert_narrowing(name: &str, insn: &MockInsn, demand: FlagDemand) {
    let full = lift(insn, name, FlagDemand::ALL);
    let narrow = lift(insn, name, demand);
    let full_flags = written_flags(&full);
    let expected: Vec<Flag> = full_flags
        .iter()
        .copied()
        .filter(|flag| demand.contains(*flag))
        .collect();
    assert_eq!(
        written_flags(&narrow),
        expected,
        "{name}: demand {demand:?} must write exactly the demanded flags the route writes"
    );
    for flag in expected {
        let wide = flag_value(&full, flag).unwrap();
        let thin = flag_value(&narrow, flag).unwrap();
        assert_eq!(
            expr(&narrow, &thin),
            expr(&full, &wide),
            "{name}: {flag:?} under demand {demand:?} must be the full-demand program"
        );
    }
    assert_subsequence_modulo_renaming(&narrow, &full);
    if !demand.contains_all(full_flags.iter().copied().collect()) {
        assert!(
            narrow.len() < full.len(),
            "{name}: dropping a written flag must remove its computation"
        );
    }
}

fn nzcv_routes() -> Vec<(&'static str, MockInsn)> {
    let rrr = || MockInsn {
        ops: vec![xreg(0), xreg(1), xreg(2)],
        pred: None,
    };
    vec![
        ("ADDS", rrr()),
        ("SUBS", rrr()),
        ("ADCS", rrr()),
        ("SBCS", rrr()),
        ("ANDS", rrr()),
        (
            "CMP",
            MockInsn {
                ops: vec![xreg(1), xreg(2)],
                pred: None,
            },
        ),
        (
            "CCMP",
            MockInsn {
                ops: vec![xreg(0), xreg(1), imm(0b1010, 4)],
                pred: Some(Cond::SGe),
            },
        ),
    ]
}

#[test]
fn default_demand_is_all_and_reproduces_the_unconditional_lift() {
    for (name, insn) in nzcv_routes() {
        assert_eq!(
            lift_with(&insn, name, None),
            lift(&insn, name, FlagDemand::ALL),
            "{name}"
        );
    }
}

#[test]
fn nzcv_forms_emit_exactly_the_demanded_flags_with_their_full_programs() {
    for (name, insn) in nzcv_routes() {
        let full = lift(&insn, name, FlagDemand::ALL);
        assert_eq!(
            written_flags(&full).len(),
            4,
            "{name} writes N, Z, C and V under full demand"
        );
        for flag in Flag::ALL {
            assert_narrowing(name, &insn, FlagDemand::only(flag));
        }
        assert_narrowing(name, &insn, FlagDemand::only(Flag::Zero).with(Flag::Carry));
        assert_narrowing(name, &insn, FlagDemand::NONE);
    }
}

#[test]
fn parity_and_aux_carry_demands_are_inert_on_an_architecture_without_them() {
    // The shared engine never computes a flag the manifest lacks a register
    // for, so demanding only PF or AF on AArch64 writes nothing and emits no
    // more than the flagless program.
    let insn = MockInsn {
        ops: vec![xreg(0), xreg(1), xreg(2)],
        pred: None,
    };
    let none = lift(&insn, "ADDS", FlagDemand::NONE);
    for flag in [Flag::Parity, Flag::AuxCarry] {
        let only = lift(&insn, "ADDS", FlagDemand::only(flag));
        assert!(written_flags(&only).is_empty());
        assert_subsequence_modulo_renaming(&none, &only);
    }
}

#[test]
fn adcs_and_sbcs_keep_their_carry_in_read_under_any_demand() {
    let insn = MockInsn {
        ops: vec![xreg(0), xreg(1), xreg(2)],
        pred: None,
    };
    let carry = regmap::flag(regmap::C);
    let reads_carry = |actions: &[SemanticAction]| {
        actions
            .iter()
            .any(|action| format!("{action:?}").contains(&format!("{:?}", ValueRef::Reg(carry))))
    };
    for name in ["ADCS", "SBCS"] {
        for demand in [FlagDemand::NONE, FlagDemand::only(Flag::Zero)] {
            let actions = lift(&insn, name, demand);
            assert!(reads_carry(&actions), "{name} under {demand:?}");
        }
        let only_carry = lift(&insn, name, FlagDemand::only(Flag::Carry));
        assert_eq!(written_flags(&only_carry), vec![Flag::Carry], "{name}");
    }
}

#[test]
fn the_conditional_compare_route_skips_undemanded_selects() {
    let insn = MockInsn {
        ops: vec![xreg(0), xreg(1), imm(0b1010, 4)],
        pred: Some(Cond::SGe),
    };
    let selects = |actions: &[SemanticAction]| {
        actions
            .iter()
            .filter(|action| matches!(action, SemanticAction::Select { .. }))
            .count()
    };
    let full = lift(&insn, "CCMP", FlagDemand::ALL);
    assert_eq!(selects(&full), 4);
    assert_eq!(
        written_flags(&full),
        vec![Flag::Sign, Flag::Zero, Flag::Carry, Flag::Overflow]
    );
    let only_zero = lift(&insn, "CCMP", FlagDemand::only(Flag::Zero));
    assert_eq!(selects(&only_zero), 1);
    assert_eq!(written_flags(&only_zero), vec![Flag::Zero]);
    assert_eq!(
        expr(&only_zero, &flag_value(&only_zero, Flag::Zero).unwrap()),
        expr(&full, &flag_value(&full, Flag::Zero).unwrap())
    );
    assert_subsequence_modulo_renaming(&only_zero, &full);
    let none = lift(&insn, "CCMP", FlagDemand::NONE);
    assert_eq!(selects(&none), 0);
    assert!(written_flags(&none).is_empty());
}
