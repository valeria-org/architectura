//! Structural parity for the AVX-512 block extract/insert family.
//!
//! These programs mirror the hand-written `vextract_block!` and
//! `vinsert_block!` streams in archsem-x86/src/programs.rs.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};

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

/// The block index is imm8 taken modulo the number of blocks the source holds,
/// derived from the real operand widths rather than a shared literal mask: a
/// 128-bit block gives imm8[0] at VL=256 and imm8[1:0] at VL=512.
fn block_index(operand: u8, block: i64) -> ImmExprRef<'static> {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(operand)));
    let block_bits = Box::leak(Box::new(ImmExprRef::Lit(block)));
    let blocks = Box::leak(Box::new(ImmExprRef::Div(width, block_bits)));
    let one = Box::leak(Box::new(ImmExprRef::Lit(1)));
    let selector = Box::leak(Box::new(ImmExprRef::ImmOfOperand(if operand == 1 {
        2
    } else {
        3
    })));
    ImmExprRef::And(selector, Box::leak(Box::new(ImmExprRef::Sub(blocks, one))))
}

fn lit(value: i64) -> &'static ImmExprRef<'static> {
    Box::leak(Box::new(ImmExprRef::Lit(value)))
}

/// Elements of `elem_bits` in one `block`-wide destination.
fn block_lanes(block: i64, elem_bits: i64) -> ImmExprRef<'static> {
    ImmExprRef::Div(lit(block), lit(elem_bits))
}

/// VEXTRACT writes an r/m destination under {k1}{z}. A register destination
/// blends through `WriteMasked`; a memory destination (class E6NF: no fault
/// suppression) is write-probed as a whole, then merges only, storing one
/// element per active mask bit so masked-off elements are never written.
fn extract(block: i64, elem_bits: i64) -> String {
    let store_body: &'static [MicroOpRef<'static>] = Box::leak(Box::new([
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::Lane,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::BinOp {
            dst: 5,
            op: archsem_core::BinOp::LShr,
            a: 3,
            b: 4,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Trunc {
            dst: 6,
            a: 5,
            w: ImmExprRef::Lit(1),
        },
        MicroOpRef::VExtract {
            dst: 7,
            vec: 2,
            lane: ImmExprRef::Lane,
            elem_bits: ImmExprRef::Lit(elem_bits),
        },
        MicroOpRef::Const {
            dst: 8,
            val: ImmExprRef::Mul(
                Box::leak(Box::new(ImmExprRef::Lane)),
                Box::leak(Box::new(ImmExprRef::Div(lit(elem_bits), lit(8)))),
            ),
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::BinOp {
            dst: 9,
            op: archsem_core::BinOp::Add,
            a: 0,
            b: 8,
            w: ImmExprRef::AddrWidth,
        },
        MicroOpRef::StoreCond {
            addr: 9,
            src: 7,
            cond: 6,
        },
    ]));
    let memory: &'static [MicroOpRef<'static>] = Box::leak(Box::new([
        MicroOpRef::EffAddr { dst: 0, op: 0 },
        MicroOpRef::ProbeWrite {
            addr: 0,
            cond: None,
            w: ImmExprRef::Lit(block),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: block_index(1, block),
            elem_bits: ImmExprRef::Lit(block),
        },
        MicroOpRef::ReadWriteMask {
            dst: 3,
            w: ImmExprRef::Lit(64),
        },
        MicroOpRef::Unroll {
            count: block_lanes(block, elem_bits),
            body: store_body,
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]));
    let register: &'static [MicroOpRef<'static>] = Box::leak(Box::new([
        MicroOpRef::ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::OperandWidth(1),
        },
        MicroOpRef::VExtract {
            dst: 2,
            vec: 1,
            lane: block_index(1, block),
            elem_bits: ImmExprRef::Lit(block),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 2,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: block_lanes(block, elem_bits),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ]));
    let ops = [MicroOpRef::StaticIf {
        pred: BuildPred::OperandIsMemory(0),
        then: memory,
        els: register,
    }];
    format!("{}", display_sem_program(&SemProgramRef::new(10, &ops)))
}

/// VINSERT's destination is always a register, so it needs no memory branch —
/// but it is still predicated by {k1}{z} at the instruction's element width.
fn insert(block: i64, elem_bits: i64) -> String {
    let width = Box::leak(Box::new(ImmExprRef::OperandWidth(0)));
    let ops = [
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::OperandWidth(0),
        },
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::Lit(block),
        },
        MicroOpRef::VInsert {
            dst: 0,
            vec: 0,
            elem: 1,
            lane: block_index(0, block),
        },
        MicroOpRef::WriteMasked {
            op: 0,
            src: 0,
            elem_bits: ImmExprRef::Lit(elem_bits),
            lanes: ImmExprRef::Div(width, lit(elem_bits)),
        },
        MicroOpRef::Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(2, &ops)))
}

#[test]
fn vextract_insert_blocks_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vextract_insert_blocks.asem"))
        .expect("read vextract_insert_blocks.asem");
    let checked_in = std::fs::read_to_string(
        root.join("archsem-x86/src/generated/vextract_insert_blocks_programs.rs"),
    )
    .expect("read vextract_insert_blocks_programs.rs");

    let generated = archsem_lang::compile_to_rust("vextract_insert_blocks.asem", &source)
        .unwrap_or_else(|d| panic!("vextract_insert_blocks.asem must compile:\n{}", d.render()));

    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated vextract/insert block module diverges; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn each_route_is_the_exact_block_structure() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vextract_insert_blocks.asem"))
        .expect("read vextract_insert_blocks.asem");
    let unit = archsem_lang::compile("vextract_insert_blocks.asem", &source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));

    for (route, block, elem_bits) in [
        ("VEXTRACTF32X4", 128, 32),
        ("VEXTRACTI32X4", 128, 32),
        ("VEXTRACTF64X2", 128, 64),
        ("VEXTRACTI64X2", 128, 64),
        ("VEXTRACTF32X8", 256, 32),
        ("VEXTRACTI32X8", 256, 32),
        ("VEXTRACTF64X4", 256, 64),
        ("VEXTRACTI64X4", 256, 64),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, extract(block, elem_bits), "{route} mismatch");
    }

    for (route, block, elem_bits) in [
        ("VINSERTF32X4", 128, 32),
        ("VINSERTI32X4", 128, 32),
        ("VINSERTF64X2", 128, 64),
        ("VINSERTI64X2", 128, 64),
        ("VINSERTF32X8", 256, 32),
        ("VINSERTI32X8", 256, 32),
        ("VINSERTF64X4", 256, 64),
        ("VINSERTI64X4", 256, 64),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|p| p.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let got = format!("{}", display_sem_program(&program.program.as_program()));
        assert_eq!(got, insert(block, elem_bits), "{route} mismatch");
    }

    // 8 extracts, 8 inserts, and the 4 VSHUF{F,I}{32X4,64X2} block shuffles.
    assert_eq!(unit.programs.len(), 20);
}
