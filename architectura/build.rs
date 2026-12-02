#[allow(dead_code)]
#[path = "tools/lua_call_schema.rs"]
mod lua_call_schema;

use architectura_lang::build_support::{NamingMode, SemanticsBuild};

fn has_feature(env_suffix: &str) -> bool {
    std::env::var_os(format!("CARGO_FEATURE_{env_suffix}")).is_some()
}

fn main() {
    if has_feature("X86_SEMANTICS") {
        SemanticsBuild::new("semantics/x86")
            .out_subdir("x86")
            .compile_to_out_dir();
    }
    if has_feature("ARM64_SEMANTICS") {
        SemanticsBuild::new("semantics/arm64")
            .out_subdir("arm64")
            .output_naming(NamingMode::StemOnly)
            .compile_to_out_dir();
    }
    if has_feature("WASM") {
        SemanticsBuild::new("semantics/wasm")
            .out_subdir("wasm")
            .compile_to_out_dir();
    }
    if has_feature("EVM") {
        SemanticsBuild::new("semantics/evm")
            .out_subdir("evm")
            .compile_to_out_dir();
    }
    if has_feature("CIL") {
        SemanticsBuild::new("semantics/cil")
            .out_subdir("cil")
            .compile_to_out_dir();
    }
    if has_feature("LUA") {
        SemanticsBuild::new("semantics/lua")
            .out_subdir("lua")
            .rename_stem("calls", "call_programs.rs")
            .rename_stem("loops", "loop_programs.rs")
            .rename_stem("lists", "list_programs.rs")
            .compile_to_out_dir();

        println!("cargo:rerun-if-changed=semantics/lua/calls.asem");
        println!("cargo:rerun-if-changed=tools/lua_call_schema.rs");
        let out_dir =
            std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set")).join("lua");
        std::fs::create_dir_all(&out_dir).expect("create $OUT_DIR/lua");
        let calls_source =
            std::fs::read_to_string("semantics/lua/calls.asem").expect("read calls.asem");
        let rendered = lua_call_schema::render(&calls_source);
        let dest = out_dir.join("call_operands.rs");
        if std::fs::read(&dest).ok().as_deref() != Some(rendered.as_bytes()) {
            std::fs::write(&dest, rendered).expect("write call_operands.rs");
        }
    }
    if has_feature("PYTHON") {
        SemanticsBuild::new("semantics/python")
            .out_subdir("python")
            .compile_to_out_dir();
    }
}
