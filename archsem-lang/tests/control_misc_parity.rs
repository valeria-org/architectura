//! Generated-module sync for ENTER. FNOP and FLDCW are owned by
//! `x87_exact.asem`, which `program_for` consults first.
//!
//! ENTER used to be pinned here against the handwritten stream it was ported
//! from. That pin is retired: the handwritten program ignored ENTER's imm8
//! nesting level entirely — it pushed RBP, set RBP, and subtracted imm16, with
//! no display copies and no `Push(FrameTemp)` — so reproducing it would assert
//! exactly the bug that was fixed. `semantics/x86/control_misc.asem` now models
//! the SDM sequence at every operand size (operand-size slots, stack-size
//! arithmetic), and the structural check below pins that shape instead.

use std::path::PathBuf;

use archsem_core::vm::{ImmExprRef, MicroOpRef, RegRef};
use archsem_core::RegisterId;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn control_misc_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/control_misc.asem"))
        .expect("read control_misc.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/control_misc_programs.rs"))
            .expect("read control_misc_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "control_misc.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "control_misc.asem",
            &root.join("semantics/x86/control_misc.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("control_misc.asem must compile:\n{}", diagnostics.render())
    });
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

/// ENTER models the full SDM sequence at every operand size: the
/// unconditional `Push(RBP)`, a bounded unroll of 31 guarded display
/// load/store pairs (`NestingLevel` is `imm8 MOD 32`, so at most 30 are ever
/// active), the guarded `Push(FrameTemp)`, and the RBP/RSP commits. Both
/// immediates must be read — reading only imm16 is the shape of the retired
/// handwritten program, which ignored the nesting level.
#[test]
fn enter_models_the_nesting_level_display_copies() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/control_misc.asem"))
        .expect("read control_misc.asem");
    let unit = archsem_lang::compile_with_loader(
        "control_misc.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "control_misc.asem",
            &root.join("semantics/x86/control_misc.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("control_misc.asem must compile:\n{}", diagnostics.render())
    });
    let program = unit
        .programs
        .iter()
        .find(|program| program.route == "ENTER")
        .expect("ENTER present");
    let ops = program.program.as_program().ops;

    let reads_immediate = |index: u8| {
        ops.iter().any(|op| {
            matches!(
                op,
                MicroOpRef::Const {
                    val: ImmExprRef::ImmOfOperand(operand),
                    ..
                } if *operand == index
            )
        })
    };
    assert!(reads_immediate(0), "ENTER must read the imm16 frame size");
    assert!(
        reads_immediate(1),
        "ENTER must read the imm8 nesting level, not ignore it"
    );

    let display_loop = ops
        .iter()
        .find_map(|op| match op {
            MicroOpRef::Unroll { count, body } => Some((count, body)),
            _ => None,
        })
        .expect("ENTER copies the display pointers in a bounded unroll");
    assert!(
        matches!(display_loop.0, ImmExprRef::Lit(31)),
        "the display unroll covers the 31 encodable nesting levels"
    );
    assert!(
        display_loop
            .1
            .iter()
            .any(|op| matches!(op, MicroOpRef::LoadCond { .. }))
            && display_loop
                .1
                .iter()
                .any(|op| matches!(op, MicroOpRef::StoreCond { .. })),
        "each display slot is a guarded load/store pair, so inactive slots cannot fault"
    );

    assert!(
        ops.iter().any(|op| matches!(op, MicroOpRef::Store { .. })),
        "Push(RBP) is unconditional"
    );
    assert!(
        ops.iter()
            .any(|op| matches!(op, MicroOpRef::StoreCond { .. })),
        "Push(FrameTemp) happens only when the nesting level is non-zero"
    );
    assert!(
        ops.iter().any(|op| matches!(
            op,
            MicroOpRef::WriteReg {
                reg: RegRef::StackPointer,
                ..
            }
        )),
        "ENTER commits the new stack pointer"
    );
    assert!(
        ops.iter().any(|op| matches!(
            op,
            MicroOpRef::WriteReg {
                reg: RegRef::Named(reg),
                ..
            } if *reg == RegisterId::physical(5, 0)
        )),
        "ENTER commits the new frame pointer"
    );
}
