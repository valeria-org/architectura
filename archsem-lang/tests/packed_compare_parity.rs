//! Migration parity for the SSE packed integer compare/select family.
//!
//! The source programs reproduce the `packed_minmax!`, `packed_cmp_mask!`,
//! and `packed_abs!` streams from `archsem-x86/src/programs.rs`. The checked-in
//! generated module must be reproducible, and every route must retain its
//! exact seven-slot, eight-entry micro-op structure.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use archsem_core::{BinOp, CmpOp, UnOp};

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

/// The exact `packed_minmax!` stream. `select_a` chooses the `$t`/`$f`
/// operands: min uses `(a, b)`, while max uses `(b, a)`.
fn packed_minmax(op: BinOp, elem_bits: i64, lanes: i64) -> String {
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        // One packed min/max, where this used to be a per-lane
        // extract/extract/cmp/select/insert unroll.
        MicroOpRef::VecBinOp {
            dst: 2,
            op,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

/// The exact `packed_cmp_mask!` stream, including sign extension to a full
/// element-width all-ones/zero mask.
fn packed_cmp_mask(cmp: CmpOp, elem_bits: i64, lanes: i64) -> String {
    let body = [
        MicroOpRef::VExtract {
            dst: 3,
            vec: 0,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VExtract {
            dst: 4,
            vec: 1,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Cmp {
            dst: 5,
            op: cmp,
            a: 3,
            b: 4,
        },
        MicroOpRef::Sext {
            dst: 6,
            a: 5,
            w: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::VInsert {
            dst: 2,
            vec: 2,
            elem: 6,
            lane: ImmExprRef::Lane,
        },
    ];
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(lanes),
            body: &body,
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

/// The exact `packed_abs!` stream: `neg = 0 - x`, then signed compare and
/// select between `x` and `neg` before inserting into the result vector.
fn packed_abs(elem_bits: i64, lanes: i64) -> String {
    // max(x, -x) as two packed ops rather than a per-lane cmp+select.
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::Lit(128),
        },
        MicroOpRef::VecUnOp {
            dst: 1,
            op: UnOp::Neg,
            a: 0,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
        },
        MicroOpRef::VecBinOp {
            dst: 2,
            op: BinOp::SMax,
            a: 0,
            b: 1,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Lit(lanes),
        },
        MicroOpRef::WriteOp { op: 0, src: 2 },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(3, &ops)))
}

#[test]
fn packed_compare_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_compare.asem"))
        .expect("read packed_compare.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/packed_compare_programs.rs"))
            .expect("read packed_compare_programs.rs");

    let generated = archsem_lang::compile_to_rust("packed_compare.asem", &source)
        .unwrap_or_else(|d| panic!("packed_compare.asem must compile:\n{}", d.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "packed_compare module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!(
            "packed_compare module length differs; regenerate with archsemc build --emit rust --write"
        );
    }
}

#[test]
fn each_program_is_the_exact_packed_compare_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/packed_compare.asem"))
        .expect("read packed_compare.asem");
    let unit = archsem_lang::compile("packed_compare.asem", &source)
        .unwrap_or_else(|d| panic!("packed_compare.asem must compile:\n{}", d.render()));

    for (route, want) in [
        ("PMINUB", packed_minmax(BinOp::UMin, 8, 16)),
        ("PMAXUB", packed_minmax(BinOp::UMax, 8, 16)),
        ("PMINUW", packed_minmax(BinOp::UMin, 16, 8)),
        ("PMAXUW", packed_minmax(BinOp::UMax, 16, 8)),
        ("PMINUD", packed_minmax(BinOp::UMin, 32, 4)),
        ("PMAXUD", packed_minmax(BinOp::UMax, 32, 4)),
        ("PMINSB", packed_minmax(BinOp::SMin, 8, 16)),
        ("PMAXSB", packed_minmax(BinOp::SMax, 8, 16)),
        ("PMINSW", packed_minmax(BinOp::SMin, 16, 8)),
        ("PMAXSW", packed_minmax(BinOp::SMax, 16, 8)),
        ("PMINSD", packed_minmax(BinOp::SMin, 32, 4)),
        ("PMAXSD", packed_minmax(BinOp::SMax, 32, 4)),
        ("PCMPEQB", packed_cmp_mask(CmpOp::Eq, 8, 16)),
        ("PCMPEQW", packed_cmp_mask(CmpOp::Eq, 16, 8)),
        ("PCMPEQD", packed_cmp_mask(CmpOp::Eq, 32, 4)),
        ("PCMPEQQ", packed_cmp_mask(CmpOp::Eq, 64, 2)),
        ("PCMPGTB", packed_cmp_mask(CmpOp::SGt, 8, 16)),
        ("PCMPGTW", packed_cmp_mask(CmpOp::SGt, 16, 8)),
        ("PCMPGTD", packed_cmp_mask(CmpOp::SGt, 32, 4)),
        ("PCMPGTQ", packed_cmp_mask(CmpOp::SGt, 64, 2)),
        ("PABSB", packed_abs(8, 16)),
        ("PABSW", packed_abs(16, 8)),
        ("PABSD", packed_abs(32, 4)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(
            got, want,
            "{route} is not the expected packed compare structure"
        );
    }
    assert_eq!(unit.programs.len(), 23);
}
