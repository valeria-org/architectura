#[path = "../tools/call_schema.rs"]
mod call_schema;

#[test]
fn checked_in_programs_are_reproducible() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let source = std::fs::read_to_string(root.join("semantics/lua/core.asem")).unwrap();
    let checked_in =
        std::fs::read_to_string(root.join("archsem-lua/src/generated/core_programs.rs")).unwrap();
    let generated = archsem_lang::compile_to_rust("core.asem", &source)
        .unwrap_or_else(|e| panic!("{}", e.render()));
    let body = |s: &str| {
        let s = s.replace("\r\n", "\n");
        s[s.find("//!").unwrap()..].to_owned()
    };
    assert_eq!(body(&generated), body(&checked_in));
}

#[test]
fn checked_in_scalar_programs_are_reproducible() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let source = std::fs::read_to_string(root.join("semantics/lua/scalar.asem")).unwrap();
    let checked_in =
        std::fs::read_to_string(root.join("archsem-lua/src/generated/scalar_programs.rs")).unwrap();
    let generated = archsem_lang::compile_to_rust("scalar.asem", &source)
        .unwrap_or_else(|e| panic!("{}", e.render()));
    let body = |s: &str| {
        let s = s.replace("\r\n", "\n");
        s[s.find("//!").unwrap()..].to_owned()
    };
    assert_eq!(body(&generated), body(&checked_in));
}

#[test]
fn checked_in_loop_programs_are_reproducible() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let source = std::fs::read_to_string(root.join("semantics/lua/loops.asem")).unwrap();
    let checked_in =
        std::fs::read_to_string(root.join("archsem-lua/src/generated/loop_programs.rs")).unwrap();
    let generated = archsem_lang::compile_to_rust("loops.asem", &source)
        .unwrap_or_else(|e| panic!("{}", e.render()));
    let body = |s: &str| {
        let s = s.replace("\r\n", "\n");
        s[s.find("//!").unwrap()..].to_owned()
    };
    assert_eq!(body(&generated), body(&checked_in));
}

#[test]
fn checked_in_object_programs_are_reproducible() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let source = std::fs::read_to_string(root.join("semantics/lua/object.asem")).unwrap();
    let checked =
        std::fs::read_to_string(root.join("archsem-lua/src/generated/object_programs.rs")).unwrap();
    let generated = archsem_lang::compile_to_rust("object.asem", &source)
        .unwrap_or_else(|e| panic!("{}", e.render()));
    let body = |s: &str| {
        let s = s.replace("\r\n", "\n");
        s[s.find("//!").unwrap()..].to_owned()
    };
    assert_eq!(body(&generated), body(&checked));
}

#[test]
fn checked_in_call_programs_are_reproducible() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let source = std::fs::read_to_string(root.join("semantics/lua/calls.asem")).unwrap();
    let checked =
        std::fs::read_to_string(root.join("archsem-lua/src/generated/call_programs.rs")).unwrap();
    let generated = archsem_lang::compile_to_rust("calls.asem", &source)
        .unwrap_or_else(|e| panic!("{}", e.render()));
    let body = |s: &str| {
        let s = s.replace("\r\n", "\n");
        s[s.find("//!").unwrap()..].to_owned()
    };
    assert_eq!(body(&generated), body(&checked));
    let operands = include_str!("../src/generated/call_operands.rs");
    assert_eq!(call_schema::render(&source), operands.replace("\r\n", "\n"));
}

#[test]
#[should_panic(expected = "slot_callable: expected a 128-bit read")]
fn call_schema_rejects_partial_boxed_reads() {
    let source = include_str!("../../semantics/lua/calls.asem").replace(
        "read operand slot_callable : bits<128>",
        "read operand slot_callable : bits<64>",
    );
    call_schema::render(&source);
}

#[test]
#[should_panic(expected = "incomplete input window")]
fn call_schema_rejects_missing_multres_policy() {
    let source = "language asem 1.0; module lua.bad; \
        template Bad(input_base: width, input_count: width) { finish fallthrough; } \
        program BAD route \"BAD\" = Bad(0, 1);";
    call_schema::render(source);
}

#[test]
fn checked_in_list_programs_are_reproducible() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap();
    let source = std::fs::read_to_string(root.join("semantics/lua/lists.asem")).unwrap();
    let checked =
        std::fs::read_to_string(root.join("archsem-lua/src/generated/list_programs.rs")).unwrap();
    let generated = archsem_lang::compile_to_rust("lists.asem", &source)
        .unwrap_or_else(|e| panic!("{}", e.render()));
    let body = |s: &str| {
        let s = s.replace("\r\n", "\n");
        s[s.find("//!").unwrap()..].to_owned()
    };
    assert_eq!(body(&generated), body(&checked));
}
