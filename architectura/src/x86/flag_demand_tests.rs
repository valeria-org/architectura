//! Consumer flag demand through the x86 lift.
//!
//! Two properties are checked for every flag-writing route: an undemanded
//! flag is neither computed nor written, and a demanded flag's program is
//! op-for-op the program emitted under full demand. The comparison works on
//! the recorded action stream: each demanded flag's value is rendered as a
//! structural expression tree, and the narrowed stream must be an
//! order-preserving subsequence of the full stream modulo the temporaries,
//! choice ids, and opaque execution ids that renumber when earlier actions
//! are elided.

use std::collections::BTreeMap;

use crate::record::{ActionRecorder, SemanticAction, ValueRef};
use architectura_core::{
    infer_flag_effects_for_insn, lookup, BinaryMode, ChoiceKind, DecodeContext, Decoder,
    EnabledFeatures, Flag, FlagDemand, FlagEffects, InsnView, LiftCtx, NoDecodeState, NoState,
    ResourceLimits, SemEntry, SemProgram,
};

use crate::x86::decode::{sem_index, IcedX86Decoder};
use crate::x86::{profile_of, programs, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};

// ─────────────────────────── encodings ───────────────────────────

const ADD_RAX_RBX: &[u8] = &[0x48, 0x01, 0xd8];
const SUB_RAX_RBX: &[u8] = &[0x48, 0x29, 0xd8];
const ADC_RAX_RBX: &[u8] = &[0x48, 0x11, 0xd8];
const SBB_RAX_RBX: &[u8] = &[0x48, 0x19, 0xd8];
const AND_RAX_RBX: &[u8] = &[0x48, 0x21, 0xd8];
const XOR_RAX_RBX: &[u8] = &[0x48, 0x31, 0xd8];
const CMP_RAX_RBX: &[u8] = &[0x48, 0x39, 0xd8];
const TEST_RAX_RBX: &[u8] = &[0x48, 0x85, 0xd8];
const INC_RAX: &[u8] = &[0x48, 0xff, 0xc0];
const DEC_RAX: &[u8] = &[0x48, 0xff, 0xc8];
const NEG_RAX: &[u8] = &[0x48, 0xf7, 0xd8];
const DIV_RBX: &[u8] = &[0x48, 0xf7, 0xf3];
const CMOVZ_RAX_RBX: &[u8] = &[0x48, 0x0f, 0x44, 0xc3];
const SAHF: &[u8] = &[0x9e];
const LAHF: &[u8] = &[0x9f];
const STC: &[u8] = &[0xf9];
const CLD: &[u8] = &[0xfc];
const POPFQ: &[u8] = &[0x9d];
const BSF_RAX_RBX: &[u8] = &[0x48, 0x0f, 0xbc, 0xc3];
const SHR_EAX_CL: &[u8] = &[0xd3, 0xe8];
const SHR_MEM_RAX_CL: &[u8] = &[0xd3, 0x28];
const SHR_EAX_3: &[u8] = &[0xc1, 0xe8, 0x03];
const SHR_EAX_1: &[u8] = &[0xd1, 0xe8];
const SHR_EAX_0: &[u8] = &[0xc1, 0xe8, 0x00];
const SHR_EAX_32: &[u8] = &[0xc1, 0xe8, 0x20];
const SHR_RAX_32: &[u8] = &[0x48, 0xc1, 0xe8, 0x20];
const SHR_RAX_64: &[u8] = &[0x48, 0xc1, 0xe8, 0x40];
const SHR_MEM_RAX_3: &[u8] = &[0xc1, 0x28, 0x03];
const SHL_EAX_3: &[u8] = &[0xc1, 0xe0, 0x03];
const SAR_EAX_3: &[u8] = &[0xc1, 0xf8, 0x03];
const ROL_EAX_3: &[u8] = &[0xc1, 0xc0, 0x03];
const ROR_EAX_3: &[u8] = &[0xc1, 0xc8, 0x03];
const RCL_EAX_3: &[u8] = &[0xc1, 0xd0, 0x03];
const RCR_EAX_3: &[u8] = &[0xc1, 0xd8, 0x03];
const SHLD_EAX_EBX_3: &[u8] = &[0x0f, 0xa4, 0xd8, 0x03];
const SHRD_EAX_EBX_3: &[u8] = &[0x0f, 0xac, 0xd8, 0x03];
const PXOR_XMM0_XMM1: &[u8] = &[0x66, 0x0f, 0xef, 0xc1];
const UCOMISS_XMM0_XMM1: &[u8] = &[0x0f, 0x2e, 0xc1];
const UCOMISS_XMM0_MEM_RAX: &[u8] = &[0x0f, 0x2e, 0x00];
const UCOMISD_XMM0_XMM1: &[u8] = &[0x66, 0x0f, 0x2e, 0xc1];
const COMISS_XMM0_XMM1: &[u8] = &[0x0f, 0x2f, 0xc1];
const COMISD_XMM0_XMM1: &[u8] = &[0x66, 0x0f, 0x2f, 0xc1];
const VUCOMISS_XMM0_XMM1: &[u8] = &[0xc5, 0xf8, 0x2e, 0xc1];
const VCOMISD_XMM0_XMM1: &[u8] = &[0xc5, 0xf9, 0x2f, 0xc1];

const FLAG_ROUTES: &[(&str, &[u8])] = &[
    ("ADD", ADD_RAX_RBX),
    ("SUB", SUB_RAX_RBX),
    ("ADC", ADC_RAX_RBX),
    ("SBB", SBB_RAX_RBX),
    ("AND", AND_RAX_RBX),
    ("XOR", XOR_RAX_RBX),
    ("CMP", CMP_RAX_RBX),
    ("TEST", TEST_RAX_RBX),
    ("INC", INC_RAX),
    ("DEC", DEC_RAX),
    ("NEG", NEG_RAX),
    ("DIV", DIV_RBX),
    ("SAHF", SAHF),
    ("STC", STC),
    ("BSF", BSF_RAX_RBX),
];

// ─────────────────────────── harness ───────────────────────────

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                architectura_core::DecodeFeature(u16::try_from(id).expect("small manifest"))
            }),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn lift_with(bytes: &[u8], demand: Option<FlagDemand>) -> Vec<SemanticAction> {
    let insn = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .expect("decodes")
        .instruction;
    let index = sem_index(insn.instruction()).expect("mnemonic in table");
    let entry = lookup(X86_SEMANTICS, index).expect("valid index");
    let mut recorder = ActionRecorder::new();
    if let Some(demand) = demand {
        recorder.set_flag_demand(demand);
    }
    let profile = profile_of(LONG64).unwrap();
    let mut state = NoState;
    {
        let mut ctx = LiftCtx {
            emitter: &mut recorder,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        crate::x86::lift(&mut ctx, &insn, entry).expect("decoded instruction must lift");
    }
    recorder.actions
}

fn lift(bytes: &[u8], demand: FlagDemand) -> Vec<SemanticAction> {
    lift_with(bytes, Some(demand))
}

fn flag_effects(bytes: &[u8]) -> FlagEffects {
    let insn = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .expect("decodes")
        .instruction;
    let index = sem_index(insn.instruction()).expect("mnemonic in table");
    let entry = lookup(X86_SEMANTICS, index).expect("valid index");
    let program = program_for_entry(entry);
    infer_flag_effects_for_insn(program, &insn, entry, &X86_MANIFEST.flag_model)
        .expect("decoded instruction has inferable effects")
}

fn program_for_entry(entry: &SemEntry) -> &'static SemProgram {
    programs::program_for(entry.mnemonic)
        .or(entry.program)
        .expect("route has a semantic program")
}

/// The conceptual flags written, in emission order (a flag written twice is
/// listed twice).
fn written_flags(actions: &[SemanticAction]) -> Vec<Flag> {
    actions
        .iter()
        .filter_map(|action| match action {
            SemanticAction::WriteReg { reg, .. } | SemanticAction::WriteRegCond { reg, .. } => {
                X86_MANIFEST.flag_model.flag_of(*reg)
            }
            _ => None,
        })
        .collect()
}

/// Faults the lift reported, guarded or unconditional.
fn faults(actions: &[SemanticAction]) -> usize {
    actions
        .iter()
        .filter(|action| {
            matches!(
                action,
                SemanticAction::Fault { .. } | SemanticAction::TrapIf { .. }
            )
        })
        .count()
}

/// The last value written to the non-flag register `cid`.
fn register_value(actions: &[SemanticAction], cid: u32) -> Option<ValueRef> {
    actions.iter().rev().find_map(|action| match action {
        SemanticAction::WriteReg { reg, value, .. }
            if reg.id.cid == cid && reg.id.role != architectura_core::RegisterRole::Flag =>
        {
            Some(value.clone())
        }
        _ => None,
    })
}

fn popcounts(actions: &[SemanticAction]) -> usize {
    actions
        .iter()
        .filter(|action| {
            matches!(
                action,
                SemanticAction::UnOp {
                    op: architectura_core::UnOp::Popcnt,
                    ..
                }
            )
        })
        .count()
}

fn writes_register(actions: &[SemanticAction], cid: u32) -> bool {
    actions.iter().any(|action| {
        matches!(action, SemanticAction::WriteReg { reg, .. } if reg.id.cid == cid && reg.id.role == architectura_core::RegisterRole::Flag)
    })
}

fn flag_value(actions: &[SemanticAction], flag: Flag) -> Option<ValueRef> {
    actions.iter().rev().find_map(|action| match action {
        SemanticAction::WriteReg { reg, value, .. }
        | SemanticAction::WriteRegCond { reg, value, .. }
            if X86_MANIFEST.flag_model.flag_of(*reg) == Some(flag) =>
        {
            Some(value.clone())
        }
        _ => None,
    })
}

/// Replace the digit run after every occurrence of `prefix` with
/// `replacement(digits)`.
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

/// The temporaries an action defines, in field order.
fn defined_temps(action: &SemanticAction) -> Vec<u32> {
    let text = format!("{action:?}");
    let mut out = Vec::new();
    for prefix in ["dst: ", "dst: Some(", "old: ", "ok: "] {
        rewrite_numbers(&text, prefix, |value| {
            out.push(value);
            String::new()
        });
    }
    if let Some(start) = text.find("dsts: [") {
        let list = &text[start + "dsts: [".len()..];
        let end = list.find(']').expect("list end");
        out.extend(
            list[..end]
                .split(',')
                .filter_map(|item| item.trim().parse::<u32>().ok()),
        );
    }
    out
}

/// An action rendered without the identities that renumber when earlier
/// actions are elided. Operand temporaries go through `temp`.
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

/// A value's structural expression tree: every temporary is replaced by the
/// action that defines it, recursively, so two trees are equal exactly when
/// the same operations were emitted over the same registers and immediates.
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
        other => normalize(
            &SemanticAction::WriteReg {
                reg: regmap::flag(regmap::CF),
                value: other.clone(),
                policy: architectura_core::RegisterWritePolicy::Default,
            },
            Some,
        ),
    }
}

/// `narrow` must be an order-preserving subsequence of `full` once the
/// renumbered temporaries are matched up definition by definition. The same
/// operation over the same operands can occur in several per-flag groups
/// (the overflow and auxiliary-carry recipes both start with `a ^ b`), so the
/// match backtracks instead of committing to the first candidate.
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

    let render = |actions: &[SemanticAction]| {
        actions
            .iter()
            .enumerate()
            .map(|(index, action)| format!("  {index}: {}", normalize(action, Some)))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert!(
        search(narrow, full, 0, 0, &mut BTreeMap::new()),
        "the narrowed stream is not a subsequence of the full stream\nnarrowed:\n{}\nfull:\n{}",
        render(narrow),
        render(full)
    );
}

/// The two invariants for one route and one demand: exactly the demanded
/// flags (that the full program writes at all) are written, each with the
/// full program's expression, and nothing else changed.
fn assert_narrowing(name: &str, bytes: &[u8], demand: FlagDemand) {
    let full = lift(bytes, FlagDemand::ALL);
    let narrow = lift(bytes, demand);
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

// ─────────────────────────── tests ───────────────────────────

#[test]
fn default_demand_is_all_and_reproduces_the_unconditional_lift() {
    for (name, bytes) in FLAG_ROUTES {
        let implicit = lift_with(bytes, None);
        let explicit = lift(bytes, FlagDemand::ALL);
        assert_eq!(implicit, explicit, "{name}: the default demand is ALL");
    }
}

#[test]
fn every_single_flag_demand_reproduces_that_flag_of_the_full_program() {
    for (name, bytes) in FLAG_ROUTES {
        for flag in Flag::ALL {
            assert_narrowing(name, bytes, FlagDemand::only(flag));
        }
    }
}

#[test]
fn pair_and_empty_demands_compose_per_flag() {
    let zero_carry = FlagDemand::only(Flag::Zero).with(Flag::Carry);
    let all_but_parity_aux = FlagDemand::ALL
        .without(Flag::Parity)
        .without(Flag::AuxCarry);
    for (name, bytes) in FLAG_ROUTES {
        assert_narrowing(name, bytes, zero_carry);
        assert_narrowing(name, bytes, all_but_parity_aux);
        assert_narrowing(name, bytes, FlagDemand::NONE);
        assert!(
            written_flags(&lift(bytes, FlagDemand::NONE)).is_empty(),
            "{name}: an empty demand writes no status flag"
        );
    }
}

#[test]
fn add_narrowed_to_zero_and_carry_drops_the_other_computations() {
    let full = lift(ADD_RAX_RBX, FlagDemand::ALL);
    let narrow = lift(ADD_RAX_RBX, FlagDemand::only(Flag::Zero).with(Flag::Carry));
    assert_eq!(
        written_flags(&full),
        vec![
            Flag::Zero,
            Flag::Sign,
            Flag::Parity,
            Flag::Carry,
            Flag::Overflow,
            Flag::AuxCarry
        ]
    );
    assert_eq!(written_flags(&narrow), vec![Flag::Zero, Flag::Carry]);
    let popcounts = |actions: &[SemanticAction]| {
        actions
            .iter()
            .filter(|action| {
                matches!(
                    action,
                    SemanticAction::UnOp {
                        op: architectura_core::UnOp::Popcnt,
                        ..
                    }
                )
            })
            .count()
    };
    assert_eq!(
        popcounts(&full),
        1,
        "PF's parity popcount is emitted under full demand"
    );
    assert_eq!(
        popcounts(&narrow),
        0,
        "PF's parity popcount is not emitted when PF is dead"
    );
    assert_subsequence_modulo_renaming(&narrow, &full);
}

#[test]
fn adc_and_sbb_keep_their_two_step_carry_recipe_and_carry_in_read() {
    let cf = regmap::flag(regmap::CF);
    for (name, bytes) in [("ADC", ADC_RAX_RBX), ("SBB", SBB_RAX_RBX)] {
        let full = lift(bytes, FlagDemand::ALL);
        let narrow = lift(bytes, FlagDemand::only(Flag::Carry));
        assert_eq!(written_flags(&narrow), vec![Flag::Carry], "{name}");
        let wide = expr(&full, &flag_value(&full, Flag::Carry).unwrap());
        let thin = expr(&narrow, &flag_value(&narrow, Flag::Carry).unwrap());
        assert_eq!(thin, wide, "{name}: CF keeps the two-step recipe");
        assert!(
            thin.matches("op: Or").count() >= 1 && thin.matches("op: ULt").count() >= 2,
            "{name}: the carry-out folds two unsigned compares: {thin}"
        );
        let reads_carry_in = |actions: &[SemanticAction]| {
            actions
                .iter()
                .any(|action| format!("{action:?}").contains(&format!("{:?}", ValueRef::Reg(cf))))
        };
        assert!(
            reads_carry_in(&narrow),
            "{name}: the carry-in read survives"
        );
        let none = lift(bytes, FlagDemand::NONE);
        assert!(
            reads_carry_in(&none),
            "{name}: the destination still consumes the carry-in with no flag demanded"
        );
        assert!(written_flags(&none).is_empty(), "{name}");
    }
}

#[test]
fn undefined_flags_choose_a_value_only_when_demanded() {
    let choices = |actions: &[SemanticAction]| {
        actions
            .iter()
            .filter_map(|action| match action {
                SemanticAction::Choice { spec } => Some(spec.request.kind),
                _ => None,
            })
            .fold((0, 0), |(unspecified, profiles), kind| match kind {
                ChoiceKind::Unspecified => (unspecified + 1, profiles),
                ChoiceKind::ImplementationDefined => (unspecified, profiles + 1),
                other => panic!("unexpected flag choice: {other:?}"),
            })
    };
    // AND uses an unspecified AF and a machine-profile guard for the
    // optional AF clear. Skipping AF removes the unspecified value and both
    // writes. The lift still records the guard's machine-profile choice.
    let full = lift(AND_RAX_RBX, FlagDemand::ALL);
    assert_eq!(choices(&full), (1, 1));
    let without_aux = lift(AND_RAX_RBX, FlagDemand::ALL.without(Flag::AuxCarry));
    assert_eq!(choices(&without_aux), (0, 1));
    assert!(!written_flags(&without_aux).contains(&Flag::AuxCarry));
    let only_aux = lift(AND_RAX_RBX, FlagDemand::only(Flag::AuxCarry));
    assert_eq!(choices(&only_aux), (1, 1));
    assert_eq!(
        written_flags(&only_aux),
        vec![Flag::AuxCarry, Flag::AuxCarry]
    );
    assert_subsequence_modulo_renaming(&only_aux, &full);

    // DIV has two profile choices and one unspecified value per demanded flag.
    // Demand narrows both the generic writes and Zen-specific writes. The
    // remaining writes share the profile choices, and the divide's fault stays.
    let full = lift(DIV_RBX, FlagDemand::ALL);
    assert_eq!(choices(&full), (6, 2));
    assert_eq!(written_flags(&full).len(), 10);
    let only_zero = lift(DIV_RBX, FlagDemand::only(Flag::Zero));
    assert_eq!(choices(&only_zero), (1, 2));
    assert_eq!(written_flags(&only_zero), vec![Flag::Zero, Flag::Zero]);
    assert!(faults(&only_zero) >= 1);
    assert_eq!(faults(&only_zero), faults(&full));
    assert_subsequence_modulo_renaming(&only_zero, &full);
}

#[test]
fn authored_programs_drop_the_computation_that_feeds_only_undemanded_writes() {
    // SAHF is an authored program: each flag is a shift and a truncation of
    // AH feeding a `WriteFlag`. Demand suppresses the write, and the
    // interpreter skips the shift that fed only that write.
    let shifts = |actions: &[SemanticAction]| {
        actions
            .iter()
            .filter(|action| {
                matches!(
                    action,
                    SemanticAction::BinOp {
                        op: architectura_core::BinOp::LShr,
                        ..
                    }
                )
            })
            .count()
    };
    let full = lift(SAHF, FlagDemand::ALL);
    assert_eq!(shifts(&full), 5);
    assert_eq!(written_flags(&full).len(), 5);
    let only_zero = lift(SAHF, FlagDemand::only(Flag::Zero));
    assert_eq!(shifts(&only_zero), 1);
    assert_eq!(written_flags(&only_zero), vec![Flag::Zero]);
    assert_subsequence_modulo_renaming(&only_zero, &full);
    let none = lift(SAHF, FlagDemand::NONE);
    assert_eq!(shifts(&none), 0);
    assert!(written_flags(&none).is_empty());

    // LAHF only reads flags; demand never suppresses a read.
    let full = lift(LAHF, FlagDemand::ALL);
    let none = lift(LAHF, FlagDemand::NONE);
    assert_eq!(full, none);
}

#[test]
fn a_compare_whose_status_reaches_mxcsr_survives_an_undemanded_predicate() {
    // (U)COMIS compares three times; each compare defines its predicate and
    // its IEEE status, and the statuses accumulate into MXCSR. Under a demand
    // without CF the `olt` predicate is dead, but its status is not: dead-slot
    // elimination must keep the compare, or the accumulation reads a slot the
    // run never wrote (the interpreter's "unwritten slot" program-bug panic).
    let routes: &[(&str, &[u8])] = &[
        ("UCOMISS", UCOMISS_XMM0_XMM1),
        ("UCOMISS m32", UCOMISS_XMM0_MEM_RAX),
        ("UCOMISD", UCOMISD_XMM0_XMM1),
        ("COMISS", COMISS_XMM0_XMM1),
        ("COMISD", COMISD_XMM0_XMM1),
        ("VUCOMISS", VUCOMISS_XMM0_XMM1),
        ("VCOMISD", VCOMISD_XMM0_XMM1),
    ];
    let zero_parity = FlagDemand::only(Flag::Zero).with(Flag::Parity);
    for (name, bytes) in routes {
        let full = lift(bytes, FlagDemand::ALL);
        let full_mxcsr = register_value(&full, regmap::MXCSR)
            .unwrap_or_else(|| panic!("{name}: the full lift accumulates MXCSR status"));
        let demands = Flag::ALL
            .iter()
            .map(|&flag| FlagDemand::only(flag))
            .chain([zero_parity, FlagDemand::NONE]);
        for demand in demands {
            assert_narrowing(name, bytes, demand);
            let narrow = lift(bytes, demand);
            let mxcsr = register_value(&narrow, regmap::MXCSR).unwrap_or_else(|| {
                panic!("{name}: demand {demand:?} must still accumulate MXCSR status")
            });
            assert_eq!(
                expr(&narrow, &mxcsr),
                expr(&full, &full_mxcsr),
                "{name}: demand {demand:?} must accumulate every compare's status"
            );
        }
    }
}

#[test]
fn flag_reads_and_non_conceptual_flag_registers_are_never_suppressed() {
    // CMOVZ reads ZF into its select regardless of demand.
    let zf = regmap::flag(regmap::ZF);
    let none = lift(CMOVZ_RAX_RBX, FlagDemand::NONE);
    assert!(none
        .iter()
        .any(|action| format!("{action:?}").contains(&format!("{:?}", ValueRef::Reg(zf)))));
    assert_eq!(none, lift(CMOVZ_RAX_RBX, FlagDemand::ALL));

    // DF is a flag-role register outside the conceptual vocabulary: CLD and
    // POPF keep writing it with no status flag demanded, while POPF's status
    // flag writes follow the demand.
    let cld = lift(CLD, FlagDemand::NONE);
    assert!(writes_register(&cld, regmap::DF));
    assert_eq!(cld, lift(CLD, FlagDemand::ALL));
    let popf = lift(POPFQ, FlagDemand::NONE);
    assert!(writes_register(&popf, regmap::DF));
    assert!(written_flags(&popf).is_empty());
    let popf_full = lift(POPFQ, FlagDemand::ALL);
    assert_eq!(written_flags(&popf_full).len(), 6);
    assert_subsequence_modulo_renaming(&popf, &popf_full);

    // STC writes only CF; with CF undemanded nothing at all is written.
    assert_eq!(
        written_flags(&lift(STC, FlagDemand::ALL)),
        vec![Flag::Carry]
    );
    assert!(!lift(STC, FlagDemand::NONE)
        .iter()
        .any(|action| matches!(action, SemanticAction::WriteReg { .. })));
}

#[test]
fn flag_effect_masks_describe_decoded_forms() {
    let all = FlagDemand::ALL;
    let add = flag_effects(ADD_RAX_RBX);
    assert_eq!(add.reads, FlagDemand::NONE);
    assert_eq!(add.writes, all);
    assert_eq!(add.always_defined, all);
    assert!(!add.unbounded);
    assert_eq!(add.kills(), all);

    let adc = flag_effects(ADC_RAX_RBX);
    assert_eq!(adc.reads, FlagDemand::only(Flag::Carry));
    assert_eq!(adc.writes, all);
    assert_eq!(adc.always_defined, all);

    // INC preserves CF through the entry's carry-keeping recipe: the engine
    // never writes CF and the pattern never reads it, so the mask shows no
    // carry dependency at all — the property a liveness consumer relies on.
    let inc = flag_effects(INC_RAX);
    assert_eq!(inc.reads, FlagDemand::NONE);
    assert_eq!(inc.writes, all.without(Flag::Carry));
    assert_eq!(inc.always_defined, all.without(Flag::Carry));

    let cmov = flag_effects(CMOVZ_RAX_RBX);
    assert_eq!(cmov.reads, FlagDemand::only(Flag::Zero));
    assert_eq!(cmov.may_define(), FlagDemand::NONE);
    assert_eq!(cmov.kills(), FlagDemand::NONE);

    let cld = flag_effects(CLD);
    assert_eq!(
        cld.may_define(),
        FlagDemand::NONE,
        "DF is not a status flag"
    );
    assert!(!cld.unbounded);

    let div = flag_effects(DIV_RBX);
    assert_eq!(div.may_define(), all);
    assert!(!div.unbounded);
}

/// Not a correctness test: `cargo test --release -p archsem-x86 --lib
/// flag_effect_inference_cost -- --ignored --nocapture` prints the cost of
/// the per-instruction mask next to the cost of the lift it would gate.
#[test]
#[ignore = "timing measurement; run with --release --nocapture"]
fn flag_effect_inference_cost() {
    let rounds = 2_000;
    let started = std::time::Instant::now();
    let mut mask_count = 0_usize;
    for _ in 0..rounds {
        for (_, bytes) in FLAG_ROUTES {
            let effects = flag_effects(bytes);
            mask_count += usize::from(!effects.unbounded);
        }
    }
    let mask = started.elapsed();
    let started = std::time::Instant::now();
    let mut action_count = 0_usize;
    for _ in 0..rounds {
        for (_, bytes) in FLAG_ROUTES {
            action_count += lift(bytes, FlagDemand::ALL).len();
        }
    }
    let lift_time = started.elapsed();
    let per = rounds * FLAG_ROUTES.len();
    println!(
        "flag-effect mask: {:?}/insn ({mask_count} exact); decode+lift: {:?}/insn ({action_count} actions)",
        mask / per as u32,
        lift_time / per as u32
    );
}

#[test]
fn dead_slot_elimination_keeps_the_result_and_drops_the_flag_computation() {
    // A shift by CL computes, besides its result, the carry (a second shift),
    // the parity (a popcount), the zero/sign tests and the count-is-zero
    // merges that preserve the incoming flags. With no flag demanded only the
    // result survives; the result's expression is the one the full lift
    // produced.
    let full = lift(SHR_EAX_CL, FlagDemand::ALL);
    let none = lift(SHR_EAX_CL, FlagDemand::NONE);
    assert!(written_flags(&none).is_empty());
    assert_eq!(popcounts(&full), 1);
    assert_eq!(popcounts(&none), 0);
    assert!(
        none.len() * 2 < full.len(),
        "{} of {} actions survive",
        none.len(),
        full.len()
    );
    let full_result = register_value(&full, regmap::RAX).expect("shr writes eax");
    let none_result = register_value(&none, regmap::RAX).expect("shr still writes eax");
    assert_eq!(expr(&none, &none_result), expr(&full, &full_result));
    assert_subsequence_modulo_renaming(&none, &full);

    // Demanding one flag keeps exactly its computation.
    let carry = lift(SHR_EAX_CL, FlagDemand::only(Flag::Carry));
    assert_eq!(written_flags(&carry), vec![Flag::Carry]);
    assert_eq!(popcounts(&carry), 0);
    assert_eq!(
        expr(&carry, &flag_value(&carry, Flag::Carry).unwrap()),
        expr(&full, &flag_value(&full, Flag::Carry).unwrap())
    );
    assert_subsequence_modulo_renaming(&carry, &full);
}

#[test]
fn dead_slot_elimination_never_drops_effects() {
    let loads = |actions: &[SemanticAction]| {
        actions
            .iter()
            .filter(|action| matches!(action, SemanticAction::Load { .. }))
            .count()
    };
    let stores = |actions: &[SemanticAction]| {
        actions
            .iter()
            .filter(|action| {
                matches!(
                    action,
                    SemanticAction::Store { .. } | SemanticAction::StoreCond { .. }
                )
            })
            .count()
    };
    // The memory form's load and store are effects whatever the flags.
    let full = lift(SHR_MEM_RAX_CL, FlagDemand::ALL);
    let none = lift(SHR_MEM_RAX_CL, FlagDemand::NONE);
    assert_eq!((loads(&full), stores(&full)), (1, 1));
    assert_eq!((loads(&none), stores(&none)), (1, 1));
    assert!(written_flags(&none).is_empty());

    // The divide's fault is reported whatever the flags.
    let full = lift(DIV_RBX, FlagDemand::ALL);
    let none = lift(DIV_RBX, FlagDemand::NONE);
    assert!(faults(&full) >= 1);
    assert_eq!(faults(&none), faults(&full));
    assert!(written_flags(&none).is_empty());
    assert!(register_value(&none, regmap::RAX).is_some());

    // CMP's only outputs are flags: with none demanded it computes nothing.
    let none = lift(CMP_RAX_RBX, FlagDemand::NONE);
    assert!(none.iter().all(|action| !matches!(
        action,
        SemanticAction::WriteReg { .. }
            | SemanticAction::BinOp { .. }
            | SemanticAction::Compare { .. }
    )));

    // An instruction without status-flag effects is lifted identically.
    let full = lift(PXOR_XMM0_XMM1, FlagDemand::ALL);
    let none = lift(PXOR_XMM0_XMM1, FlagDemand::NONE);
    assert_eq!(full, none);
}

// ───────────── immediate counts fold the preserve merge ─────────────

#[test]
fn a_shift_by_a_non_zero_immediate_reads_no_flag() {
    let by_cl = flag_effects(SHR_EAX_CL);
    assert!(
        by_cl.reads.is_all(),
        "a register count may be zero: {by_cl:?}"
    );
    for bytes in [
        SHR_EAX_3,
        SHR_EAX_1,
        SHR_RAX_32,
        SHR_MEM_RAX_3,
        SHL_EAX_3,
        SAR_EAX_3,
        SHLD_EAX_EBX_3,
        SHRD_EAX_EBX_3,
    ] {
        let effects = flag_effects(bytes);
        assert!(!effects.unbounded, "{bytes:02x?}: {effects:?}");
        assert!(effects.reads.is_empty(), "{bytes:02x?}: {effects:?}");
        assert!(!effects.writes.is_empty(), "{bytes:02x?}: {effects:?}");
    }
    assert_eq!(flag_effects(SHR_EAX_3).writes, by_cl.writes);
    assert_eq!(flag_effects(SHR_EAX_3).always_defined, by_cl.always_defined);

    // The Intel first-step profile preserves OF for multi-bit immediate
    // rotates. The other available profiles can write it.
    for bytes in [ROL_EAX_3, ROR_EAX_3] {
        let effects = flag_effects(bytes);
        assert!(!effects.unbounded, "{bytes:02x?}: {effects:?}");
        assert_eq!(effects.reads, FlagDemand::only(Flag::Overflow));
        assert!(effects.writes.contains(Flag::Carry));
        assert!(effects.writes.contains(Flag::Overflow));
    }
}

#[test]
fn a_shift_whose_masked_count_is_zero_still_reads_every_flag() {
    let by_cl = flag_effects(SHR_EAX_CL);
    for bytes in [SHR_EAX_0, SHR_EAX_32, SHR_RAX_64] {
        let effects = flag_effects(bytes);
        assert_eq!(effects.reads, by_cl.reads, "{bytes:02x?}: {effects:?}");
    }
}

#[test]
fn a_rotate_through_carry_by_an_immediate_reads_only_cf() {
    for bytes in [RCL_EAX_3, RCR_EAX_3] {
        let effects = flag_effects(bytes);
        assert_eq!(
            effects.reads,
            FlagDemand::only(Flag::Carry),
            "{bytes:02x?}: {effects:?}"
        );
    }
}
