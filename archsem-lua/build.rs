#[path = "tools/call_schema.rs"]
mod call_schema;

fn main() {
    archsem_lang::build_support::SemanticsBuild::new("semantics")
        .rename_stem("calls", "call_programs.rs")
        .rename_stem("lists", "list_programs.rs")
        .rename_stem("loops", "loop_programs.rs")
        .compile_to_out_dir();

    println!("cargo:rerun-if-changed=tools/call_schema.rs");
    let calls = std::fs::read_to_string("semantics/calls.asem").expect("read semantics/calls.asem");
    let rendered = call_schema::render(&calls);
    let out_dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR set"));
    let dest = out_dir.join("call_operands.rs");
    if std::fs::read(&dest).ok().as_deref() != Some(rendered.as_bytes()) {
        std::fs::write(&dest, rendered).expect("write call_operands.rs");
    }
}
