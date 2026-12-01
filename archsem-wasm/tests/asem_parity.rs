use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-wasm is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn checked_in_programs_are_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/wasm/core.asem"))
        .expect("read wasm core ASEM source");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-wasm/src/generated/core_programs.rs"))
            .expect("read generated wasm programs");
    let generated = archsem_lang::compile_to_rust("core.asem", &source)
        .unwrap_or_else(|diagnostics| panic!("core.asem must compile:\n{}", diagnostics.render()));
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated wasm programs diverge; regenerate with archsemc build --emit rust --write"
    );
}

#[test]
fn checked_in_scalar_programs_are_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/wasm/scalar.asem"))
        .expect("read wasm scalar ASEM source");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-wasm/src/generated/scalar_programs.rs"))
            .expect("read generated wasm scalar programs");
    let generated =
        archsem_lang::compile_to_rust("scalar.asem", &source).unwrap_or_else(|diagnostics| {
            panic!("scalar.asem must compile:\n{}", diagnostics.render())
        });
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "generated wasm scalar programs diverge; regenerate with archsemc build --emit rust --write"
    );
}
