//! Parity and structural coverage for the x86 VSIB and FP compress/expand routes.

use std::path::PathBuf;

use archsem_core::display_sem_program;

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
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

fn compile_source(path: &str) -> archsem_lang::lower::CompiledUnit {
    let source = std::fs::read_to_string(repo_root().join(path)).expect("read Asem source");
    archsem_lang::compile_with_loader(
        path,
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(path, &repo_root().join(path)),
    )
    .unwrap_or_else(|d| panic!("{path} must compile:\n{}", d.render()))
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/vector_memory.asem"))
        .expect("read vector_memory.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/vector_memory_programs.rs"))
            .expect("read vector_memory_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "vector_memory.asem",
        &source,
        &archsem_lang::FileLoader::new(
            "vector_memory.asem",
            &root.join("semantics/x86/vector_memory.asem"),
        ),
    )
    .unwrap_or_else(|d| panic!("must emit:\n{}", d.render()));
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn fp_routes_match_the_existing_canonical_compress_expand_streams() {
    let vector_memory = compile_source("semantics/x86/vector_memory.asem");
    let canonical = compile_source("semantics/x86/avx_compress_expand.asem");

    for (route, canonical_route) in [
        ("VCOMPRESSPS", "VPCOMPRESSD"),
        ("VCOMPRESSPD", "VPCOMPRESSQ"),
        ("VEXPANDPS", "VPEXPANDD"),
        ("VEXPANDPD", "VPEXPANDQ"),
    ] {
        let actual = vector_memory
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let expected = canonical
            .programs
            .iter()
            .find(|program| program.route == canonical_route)
            .unwrap_or_else(|| panic!("{canonical_route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&actual.program.as_program())),
            format!("{}", display_sem_program(&expected.program.as_program())),
            "{route} must retain the canonical {canonical_route} mask/merge/memory stream"
        );
    }
}

#[test]
fn vector_memory_routes_keep_vsib_progress_and_lane_width_metadata() {
    let unit = compile_source("semantics/x86/vector_memory.asem");
    assert_eq!(unit.programs.len(), 20);

    // The FP-element scatters store raw element bits: each is its integer
    // twin's exact stream, including the asymmetric qword-index/dword form.
    for (route, twin) in [
        ("VSCATTERDPS", "VPSCATTERDD"),
        ("VSCATTERDPD", "VPSCATTERDQ"),
        ("VSCATTERQPS", "VPSCATTERQD"),
        ("VSCATTERQPD", "VPSCATTERQQ"),
    ] {
        let text = |name: &str| {
            let program = unit
                .programs
                .iter()
                .find(|program| program.route == name)
                .unwrap_or_else(|| panic!("{name} present"));
            format!("{}", display_sem_program(&program.program.as_program()))
        };
        assert_eq!(text(route), text(twin), "{route} must match {twin}");
    }

    let gather = unit
        .programs
        .iter()
        .find(|program| program.route == "VPGATHERDD")
        .expect("VPGATHERDD present");
    let gather_text = format!("{}", display_sem_program(&gather.program.as_program()));
    assert!(gather_text.contains("MemBase { dst: 0, op: 1 }"));
    assert!(gather_text.contains("MemIndex { dst: 1, op: 1 }"));
    assert!(gather_text.contains("LoadCond"));
    assert!(gather_text.contains("Commit"));
    assert!(gather_text.contains("CanonicalPrefix"));

    let asymmetric_gather = unit
        .programs
        .iter()
        .find(|program| program.route == "VPGATHERQD")
        .expect("VPGATHERQD present");
    let asymmetric_gather_text = format!(
        "{}",
        display_sem_program(&asymmetric_gather.program.as_program())
    );
    assert!(asymmetric_gather_text.contains("MemIndexWidth(1)"));

    let scatter = unit
        .programs
        .iter()
        .find(|program| program.route == "VPSCATTERDD")
        .expect("VPSCATTERDD present");
    let scatter_text = format!("{}", display_sem_program(&scatter.program.as_program()));
    assert!(scatter_text.contains("MemBase { dst: 0, op: 0 }"));
    assert!(scatter_text.contains("MemIndex { dst: 1, op: 0 }"));
    assert!(scatter_text.contains("StoreCond"));
    assert!(scatter_text.contains("WriteWriteMask"));
    assert!(scatter_text.contains("Commit"));

    let asymmetric_scatter = unit
        .programs
        .iter()
        .find(|program| program.route == "VPSCATTERQD")
        .expect("VPSCATTERQD present");
    let asymmetric_scatter_text = format!(
        "{}",
        display_sem_program(&asymmetric_scatter.program.as_program())
    );
    assert!(asymmetric_scatter_text.contains("MemIndexWidth(0)"));
}
