//! Migration parity for the x86 VZEROUPPER/VZEROALL family.
//!
//! These programs are the one-slot ordered zero streams from
//! `archsem-x86/src/programs.rs`, split by execution mode: a zero constant,
//! eight physical vector-register writes, a `long_mode` static branch carrying
//! the writes of `ymm8-15` (which exist only in 64-bit mode — the SDM's
//! `limit := 15` against `limit := 7`), and a fallthrough return.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef};
use archsem_core::{BuildPred, RegisterId};
use archsem_lang::emit::module_differences;

const VEC_BASE: u32 = 0x100;
const LEGACY_AVX_VECTOR_REGS: u32 = 16;
/// `ymm0-7` are written in every mode; the rest only in 64-bit mode.
const MODE_INDEPENDENT_VECTOR_REGS: u32 = 8;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

/// The expected op count: the constant, the mode-independent writes, the
/// `long_mode` branch, and the return.
const EXPECTED_OPS: usize = MODE_INDEPENDENT_VECTOR_REGS as usize + 3;

fn expected_zero(width: i64, upper: bool) -> String {
    let write = |reg: u32| {
        let id = RegisterId::physical(VEC_BASE + reg, 0);
        let id = if upper { id.at_offset(128) } else { id };
        MicroOpRef::WriteReg {
            reg: RegRef::Named(id),
            src: 0,
            w: ImmExprRef::Lit(width),
        }
    };
    let long_mode_only: Vec<MicroOpRef<'_>> = (MODE_INDEPENDENT_VECTOR_REGS
        ..LEGACY_AVX_VECTOR_REGS)
        .map(write)
        .collect();

    let mut ops = Vec::with_capacity(EXPECTED_OPS);
    ops.push(MicroOpRef::Const {
        dst: 0,
        val: ImmExprRef::Lit(0),
        w: ImmExprRef::Lit(width),
    });
    ops.extend((0..MODE_INDEPENDENT_VECTOR_REGS).map(write));
    ops.push(MicroOpRef::StaticIf {
        pred: BuildPred::LongMode,
        then: &long_mode_only,
        els: &[],
    });
    ops.push(MicroOpRef::Return(EffectSpecRef::FallThrough));
    format!("{}", display_sem_program(&SemProgramRef::new(1, &ops)))
}

#[test]
fn vzero_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/vzero.asem")).expect("read vzero.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/vzero_programs.rs"))
            .expect("read vzero_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "vzero.asem",
        &source,
        &archsem_lang::FileLoader::new("vzero.asem", &root.join("semantics/x86/vzero.asem")),
    )
    .unwrap_or_else(|d| panic!("vzero.asem must compile:\n{}", d.render()));

    // The complete file, header and form catalog included — the same comparison
    // `archsemc build --check` makes, so this test and the CLI cannot disagree
    // about whether the checked-in module is current.
    let differences = module_differences(&generated, &checked_in);
    assert!(
        differences.is_empty(),
        "checked-in vzero module differs from the Asem compiler output ({})",
        differences
            .iter()
            .map(|section| section.name())
            .collect::<Vec<_>>()
            .join(", ")
    );
}

#[test]
fn each_program_is_the_exact_ordered_zero_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vzero.asem")).unwrap();
    let unit = archsem_lang::compile_with_loader(
        "vzero.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new("vzero.asem", &root.join("semantics/x86/vzero.asem")),
    )
    .unwrap_or_else(|d| panic!("vzero.asem must compile:\n{}", d.render()));

    for (route, width, upper) in [("VZEROUPPER", 384, true), ("VZEROALL", 512, false)] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(program.program.slot_count(), 1, "{route} n_slots");
        assert_eq!(
            program.program.ops().len(),
            EXPECTED_OPS,
            "{route} op count"
        );
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected_zero(width, upper),
            "{route} differs from the exact handwritten stream"
        );
    }
    assert_eq!(unit.programs.len(), 2);
}
