//! `@revision(n)` sets a program's semantic-contract revision.

use architectura_core::SemanticProgramRevision;

const SOURCE: &str = "language asem 1.0;\nmodule t;\n\
    pattern p @revision(7) {\n\
    \x20 let v = read operand 0 : bits<64>;\n\
    \x20 write operand 0 <- v;\n\
    \x20 finish fallthrough;\n\
    }\n";

#[test]
fn revision_annotation_sets_program_revision() {
    let unit = architectura_lang::compile("t.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let program = &unit.programs[0];
    assert_eq!(
        program.program.as_program().revision(),
        SemanticProgramRevision::new(7)
    );

    // The emitter round-trips the revision.
    let rust = architectura_lang::emit::render_module("t.asem", &unit).expect("renders");
    assert!(
        rust.contains(".with_revision("),
        "expected revision in output:\n{rust}"
    );
}

#[test]
fn absent_revision_is_default() {
    let source = SOURCE.replace(" @revision(7)", "");
    let unit = architectura_lang::compile("t.asem", &source).expect("compiles");
    assert_eq!(
        unit.programs[0].program.as_program().revision(),
        SemanticProgramRevision::DEFAULT
    );
}
