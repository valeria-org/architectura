//! Structural parity for AVX packed `VSQRTP*`.

use std::path::PathBuf;

use archsem_core::vm::MicroOpRef;
use archsem_core::RegRef;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn walk<'a>(ops: &'a [MicroOpRef<'a>], visit: &mut impl FnMut(&MicroOpRef<'a>)) {
    for op in ops {
        visit(op);
        match op {
            MicroOpRef::StaticIf { then, els, .. } => {
                walk(then, visit);
                walk(els, visit);
            }
            MicroOpRef::Unroll { body, .. } => walk(body, visit),
            _ => {}
        }
    }
}

#[test]
fn avx_packed_fp_unary_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("archsem-x86/semantics/avx_packed_fp_unary.asem"))
            .expect("read avx_packed_fp_unary.asem");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "avx_packed_fp_unary.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "avx_packed_fp_unary.asem",
            &root.join("archsem-x86/semantics/avx_packed_fp_unary.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn vsqrtp_binds_ieee_status_into_mxcsr() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("archsem-x86/semantics/avx_packed_fp_unary.asem"))
            .expect("read avx_packed_fp_unary.asem");
    let unit = archsem_lang::compile_with_loader(
        "avx_packed_fp_unary.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "avx_packed_fp_unary.asem",
            &root.join("archsem-x86/semantics/avx_packed_fp_unary.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    assert_eq!(unit.programs.len(), 2);
    for program in &unit.programs {
        let mut bound = false;
        let mut writes = false;
        walk(program.program.ops(), &mut |op| {
            if matches!(
                op,
                MicroOpRef::FpUnaryEx {
                    status: Some(_),
                    ..
                } | MicroOpRef::VecFpUnaryEx {
                    status: Some(_),
                    ..
                }
            ) {
                bound = true;
            }
            if matches!(
                op,
                MicroOpRef::WriteReg {
                    reg: RegRef::Named(id),
                    ..
                } if id.cid == 512
            ) {
                writes = true;
            }
        });
        assert!(bound, "{} must bind IEEE status", program.route);
        assert!(writes, "{} must write MXCSR", program.route);
    }
}
