//! WebAssembly's integer division is partial, and the semantics say so.
//!
//! `div`/`rem` trap on a zero divisor and `div_s` additionally traps on
//! `MIN / -1`. Beyond matching the specification, modelling those traps is what
//! discharges the verifier's `NonZeroDivisor` / `RepresentableSignedQuotient`
//! obligations — without them the programs are rejected outright and no
//! consumer can lift a module that divides.

use architectura::record::ActionRecorder;
use architectura::wasm::{lift, WasmFunction, WASM32, WASM_MANIFEST};
use architectura_core::mode::ModeProfile;
use architectura_core::{BinaryMode, InsnView, LiftCtx, NoState};

/// Lift the operation in `body` — always its third instruction, after the two
/// `local.get`s — and return everything it recorded.
fn record(body: &[u8], sixty_four: bool) -> Vec<architectura::record::SemanticAction> {
    let ty = if sixty_four {
        architectura::wasm::WasmValueType::I64
    } else {
        architectura::wasm::WasmValueType::I32
    };
    let function = WasmFunction::decode(body, &[ty, ty], &[]).expect("body decodes");
    let insn = &function.instructions()[2];

    let mut recorder = ActionRecorder::new();
    let mut state = NoState;
    let mut context = LiftCtx {
        emitter: &mut recorder,
        arch: &WASM_MANIFEST,
        mode: WASM32,
        profile: ModeProfile::flat(32),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = lift(&mut context, insn).expect("the operation lifts");
    assert!(
        !recorder.actions().is_empty(),
        "the operation emits a computation"
    );
    // Every guard here is conditional, so the instruction still falls through:
    // an operation that does not trap produces a value like any other.
    assert_eq!(
        control.kind(),
        architectura_core::ControlTransferKind::Fallthrough
    );
    recorder.actions().to_vec()
}

/// The names of the faults one instruction can raise, in program order.
fn traps(body: &[u8], sixty_four: bool) -> Vec<String> {
    record(body, sixty_four)
        .iter()
        .filter_map(|action| match action {
            architectura::record::SemanticAction::TrapIf { kind, .. } => {
                Some(kind.name.to_string())
            }
            _ => None,
        })
        .collect()
}

/// `local.get 0; local.get 1; <op>; drop; end`
fn operation(opcode: u8) -> Vec<u8> {
    vec![0x20, 0x00, 0x20, 0x01, opcode, 0x1a, 0x0b]
}

const DIVIDE_BY_ZERO: &str = "integer divide by zero";
const OVERFLOW: &str = "integer overflow";

#[test]
fn every_i32_division_guards_a_zero_divisor() {
    // i32.div_u, rem_s, rem_u trap only on a zero divisor.
    for opcode in [0x6e, 0x6f, 0x70] {
        assert_eq!(
            traps(&operation(opcode), false),
            [DIVIDE_BY_ZERO],
            "opcode {opcode:#x}"
        );
    }
    // i32.div_s additionally traps on MIN / -1, the one quotient that is not
    // representable.
    assert_eq!(traps(&operation(0x6d), false), [DIVIDE_BY_ZERO, OVERFLOW]);
}

#[test]
fn every_i64_division_guards_a_zero_divisor() {
    // i64.div_u, rem_s, rem_u
    for opcode in [0x80, 0x81, 0x82] {
        assert_eq!(
            traps(&operation(opcode), true),
            [DIVIDE_BY_ZERO],
            "opcode {opcode:#x}"
        );
    }
    // i64.div_s
    assert_eq!(traps(&operation(0x7f), true), [DIVIDE_BY_ZERO, OVERFLOW]);
}

#[test]
fn a_total_binop_guards_nothing() {
    // i32.add cannot trap, so nothing here may have made it partial.
    let function = WasmFunction::decode(
        &operation(0x6a),
        &[
            architectura::wasm::WasmValueType::I32,
            architectura::wasm::WasmValueType::I32,
        ],
        &[],
    )
    .expect("body decodes");
    let insn = &function.instructions()[2];
    let mut recorder = ActionRecorder::new();
    let mut state = NoState;
    let mut context = LiftCtx {
        emitter: &mut recorder,
        arch: &WASM_MANIFEST,
        mode: WASM32,
        profile: ModeProfile::flat(32),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = lift(&mut context, insn).expect("i32.add lifts");
    assert_eq!(
        control.kind(),
        architectura_core::ControlTransferKind::Fallthrough
    );
    assert!(
        !recorder
            .actions()
            .iter()
            .any(|action| matches!(action, architectura::record::SemanticAction::TrapIf { .. })),
        "a total operation must not have acquired a guard"
    );
}

/// Whether a shift or rotate masked its count with `width - 1` before using it.
fn masks_its_count(body: &[u8], sixty_four: bool) -> bool {
    let expected = if sixty_four { 63 } else { 31 };
    record(body, sixty_four).iter().any(|action| match action {
        architectura::record::SemanticAction::BinOp {
            op: architectura_core::BinOp::And,
            b: architectura::record::ValueRef::Imm { value, .. },
            ..
        } => *value == expected,
        _ => false,
    })
}

#[test]
fn every_i32_shift_and_rotate_masks_its_count() {
    // i32.shl, shr_s, shr_u, rotl, rotr
    for opcode in [0x74, 0x75, 0x76, 0x77, 0x78] {
        assert!(
            masks_its_count(&operation(opcode), false),
            "opcode {opcode:#x} must mask its count modulo 32"
        );
        // Masking is not a trap: these operations are total.
        assert!(traps(&operation(opcode), false).is_empty());
    }
}

#[test]
fn every_i64_shift_and_rotate_masks_its_count() {
    // i64.shl, shr_s, shr_u, rotl, rotr
    for opcode in [0x86, 0x87, 0x88, 0x89, 0x8a] {
        assert!(
            masks_its_count(&operation(opcode), true),
            "opcode {opcode:#x} must mask its count modulo 64"
        );
        assert!(traps(&operation(opcode), true).is_empty());
    }
}
