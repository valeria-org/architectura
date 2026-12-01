#[path = "../tools/call_schema.rs"]
mod call_schema;

fn main() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = std::fs::read_to_string(root.join("../semantics/lua/calls.asem")).unwrap();
    std::fs::write(
        root.join("src/generated/call_operands.rs"),
        call_schema::render(&source),
    )
    .unwrap();
}
