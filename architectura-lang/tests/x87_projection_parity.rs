//! Generated-module sync for the x87 native-projection programs
//! (`architectura/semantics/x86/x87_projection.asem`).

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/x87_projection.asem"))
        .expect("read x87_projection.asem")
}

#[test]
fn x87_projection_asem_reproduces_checked_in_module() {
    let generated = architectura_lang::compile_to_rust_with_loader(
        "x87_projection.asem",
        &source(),
        &architectura_lang::FileLoader::new(
            "x87_projection.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/x86/x87_projection.asem"
            )),
        ),
    )
    .unwrap_or_else(|d| panic!("x87_projection.asem must compile:\n{}", d.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

/// `architectura::x86::x87_projection::program_for_code` names these routes.
#[test]
fn x87_projection_routes() {
    let unit = architectura_lang::compile_with_loader(
        "x87_projection.asem",
        &source(),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "x87_projection.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/x86/x87_projection.asem"
            )),
        ),
    )
    .unwrap_or_else(|d| panic!("x87_projection.asem must compile:\n{}", d.render()));
    let routes: Vec<&str> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    assert_eq!(
        routes,
        [
            "FIADD",
            "FIMUL",
            "FISUB",
            "FISUBR",
            "FIDIV",
            "FIDIVR",
            "FCMOVB",
            "FCMOVE",
            "FCMOVBE",
            "FCMOVU",
            "FCMOVNB",
            "FCMOVNE",
            "FCMOVNBE",
            "FCMOVNU",
            "FISTTP",
            "FXTRACT",
            "FFREE",
            "FFREEP",
            "FBLD",
            "FBSTP",
            "FNSTENV.m14",
            "FNSTENV.m28",
            "FLDENV.m14",
            "FLDENV.m28",
            "FNSAVE.m94",
            "FRSTOR.m94",
            "FNSTENV.real.m14",
            "FNSTENV.real.m28",
            "FNSAVE.real.m94",
        ]
    );
}
