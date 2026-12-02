//! Explicit-operation vector ops (Phase 3 typed parameters for vectors).
//!
//! Previously the Asem `vec_binop`/`vec_unop` forms only accepted `entry`,
//! deferring the operation to the ambient dispatch entry. They now also accept a
//! concrete operator, lowering to the explicit `VecBinOp {op,..}` / `VecUnOp
//! {op,..}` micro-ops that carry the operation as an immutable typed parameter —
//! the same relationship `BinOp{op}` has to `BinOpEntry`.

use architectura_core::display_sem_program;

const EXPLICIT: &str = r##"
language asem 1.0;
module x86.packed;

pattern packed_ops {
    let a = read operand 1 : bits<128>;
    let b = read operand 2 : bits<128>;
    let s = vec_binop add(a, b) lanes(32, 4);
    let n = vec_unop not(s) lanes(32, 4);
    write operand 0 <- n;
    finish fallthrough;
}
"##;

const ENTRY: &str = r##"
language asem 1.0;
module x86.packed;

pattern packed_ops {
    let a = read operand 1 : bits<128>;
    let b = read operand 2 : bits<128>;
    let s = vec_binop entry(a, b) lanes(32, 4);
    let n = vec_unop entry(s) lanes(32, 4);
    write operand 0 <- n;
    finish fallthrough;
}
"##;

const MUL: &str = r##"
language asem 1.0;
module x86.packed;

pattern packed_mul {
    let a = read operand 1 : bits<128>;
    let b = read operand 2 : bits<128>;
    let product = vec_binop mul(a, b) lanes(32, 4);
    write operand 0 <- product;
    finish fallthrough;
}
"##;

#[test]
fn concrete_operators_lower_to_explicit_vector_ops() {
    let unit = architectura_lang::compile("packed.asem", EXPLICIT)
        .unwrap_or_else(|d| panic!("must compile + verify:\n{}", d.render()));
    let text = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    // Explicit forms carry the operation; the entry forms have no `op` field.
    assert!(
        text.contains("VecBinOp") && text.contains("op: Add"),
        "{text}"
    );
    assert!(
        text.contains("VecUnOp") && text.contains("op: Not"),
        "{text}"
    );
    assert!(
        !text.contains("VecBinOpEntry"),
        "should not be the entry form:\n{text}"
    );
    assert!(
        !text.contains("VecUnOpEntry"),
        "should not be the entry form:\n{text}"
    );
}

#[test]
fn entry_operator_still_lowers_to_entry_vector_ops() {
    let unit = architectura_lang::compile("packed.asem", ENTRY)
        .unwrap_or_else(|d| panic!("must compile + verify:\n{}", d.render()));
    let text = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    assert!(text.contains("VecBinOpEntry"), "{text}");
    assert!(text.contains("VecUnOpEntry"), "{text}");
}

#[test]
fn explicit_vector_ops_render_to_rust() {
    let rust = architectura_lang::compile_to_rust("packed.asem", EXPLICIT)
        .unwrap_or_else(|d| panic!("must render:\n{}", d.render()));
    assert!(
        rust.contains("VecBinOp {"),
        "expected explicit VecBinOp in Rust:\n{rust}"
    );
    assert!(rust.contains("architectura_core::BinOp::Add"), "{rust}");
    assert!(
        rust.contains("VecUnOp {"),
        "expected explicit VecUnOp in Rust:\n{rust}"
    );
    assert!(rust.contains("architectura_core::UnOp::Not"), "{rust}");
}

#[test]
fn vector_mul_lowers_and_renders_as_explicit_mul() {
    let unit = architectura_lang::compile("packed_mul.asem", MUL)
        .unwrap_or_else(|d| panic!("must compile + verify:\n{}", d.render()));
    let text = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    assert!(
        text.contains("VecBinOp") && text.contains("op: Mul"),
        "{text}"
    );
    assert!(
        !text.contains("VecBinOpEntry"),
        "should not be the entry form:\n{text}"
    );

    let rust = architectura_lang::compile_to_rust("packed_mul.asem", MUL)
        .unwrap_or_else(|d| panic!("must render:\n{}", d.render()));
    assert!(
        rust.contains("VecBinOp {"),
        "expected explicit VecBinOp in Rust:\n{rust}"
    );
    assert!(rust.contains("architectura_core::BinOp::Mul"), "{rust}");
}

#[test]
fn binary_operator_in_vec_unop_is_rejected() {
    let source = EXPLICIT.replace("vec_unop not(s)", "vec_unop add(s)");
    let error = architectura_lang::compile("bad.asem", &source)
        .expect_err("a binary operator in vec_unop must fail");
    assert!(
        error.render().contains("expects a unary one"),
        "{}",
        error.render()
    );
}
