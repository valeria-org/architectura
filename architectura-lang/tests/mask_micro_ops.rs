//! Typed Asem surfaces for the core architectural write-mask micro-ops.

use architectura_core::vm::EffectSpec;
use architectura_core::vm::ImmExprRef::Lit;
use architectura_core::vm::MicroOpRef::*;
use architectura_core::{display_sem_program, SemProgram};
use architectura_lang::ast::{Item, MetaExpr, Rvalue, Stmt};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module x86.masked;

pattern masked_writeback {
    let value = read operand 1 : bits<128>;
    let mask = read write_mask : bits<8>;
    write masked operand 0 <- value lanes(32, 4);
    write write_mask <- mask : bits<8>;
    finish fallthrough;
}
"#;

static EXPECTED: SemProgram = SemProgram::new(
    2,
    &[
        ReadOp {
            dst: 0,
            op: 1,
            w: Lit(128),
        },
        ReadWriteMask { dst: 1, w: Lit(8) },
        WriteMasked {
            op: 0,
            src: 0,
            elem_bits: Lit(32),
            lanes: Lit(4),
        },
        WriteWriteMask { src: 1, w: Lit(8) },
        Return(EffectSpec::FallThrough),
    ],
);

fn literal(expr: &MetaExpr) -> i64 {
    let MetaExpr::Lit(value) = expr else {
        panic!("expected a literal meta-expression, found {expr:?}");
    };
    value.node
}

#[test]
fn parser_builds_typed_mask_nodes() {
    let tokens = architectura_lang::lexer::lex(SOURCE).expect("source must lex");
    let file = architectura_lang::parser::parse(&tokens).expect("source must parse");
    let Item::Pattern(pattern) = &file.items[0] else {
        panic!("expected a pattern");
    };

    let Stmt::Let(mask) = &pattern.body[1] else {
        panic!("expected the mask binding");
    };
    let Rvalue::ReadWriteMask { width, .. } = &mask.value else {
        panic!("expected a typed write-mask read");
    };
    assert_eq!(literal(width), 8);

    let Stmt::WriteMasked(write) = &pattern.body[2] else {
        panic!("expected a typed masked operand write");
    };
    assert_eq!(write.operand.node, 0);
    assert_eq!(write.value.node, "value");
    assert_eq!(literal(&write.elem_bits), 32);
    assert_eq!(literal(&write.lanes), 4);

    let Stmt::WriteWriteMask(write) = &pattern.body[3] else {
        panic!("expected a typed write-mask writeback");
    };
    assert_eq!(write.value.node, "mask");
    assert_eq!(literal(&write.width), 8);
}

#[test]
fn mask_forms_lower_to_the_exact_core_variants() {
    let unit = architectura_lang::compile("masked.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let got = format!(
        "{}",
        display_sem_program(&unit.programs[0].program.as_program())
    );
    let want = format!("{}", display_sem_program(&EXPECTED));
    assert_eq!(got, want, "mask lowering diverges");
}

#[test]
fn mask_forms_render_to_rust() {
    let rust = architectura_lang::compile_to_rust("masked.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must emit Rust:\n{}", diagnostics.render()));
    assert!(
        emitted::contains(&rust, "ReadWriteMask { dst: 1, w: Lit(8) }"),
        "{rust}"
    );
    assert!(
        emitted::contains(
            &rust,
            "WriteMasked { op: 0, src: 0, elem_bits: Lit(32), lanes: Lit(4) }"
        ),
        "{rust}"
    );
    assert!(
        emitted::contains(&rust, "WriteWriteMask { src: 1, w: Lit(8) }"),
        "{rust}"
    );
}

#[test]
fn verifier_rejects_masked_write_shape_mismatch() {
    let source = SOURCE.replace("bits<128>", "bits<64>");
    let error = architectura_lang::compile("bad-shape.asem", &source)
        .expect_err("the masked source must match elem_bits * lanes");
    assert!(
        error.render().contains("failed canonical verification"),
        "{}",
        error.render()
    );
}

#[test]
fn verifier_rejects_write_mask_width_mismatch() {
    let source = SOURCE.replace(
        "write write_mask <- mask : bits<8>",
        "write write_mask <- mask : bits<16>",
    );
    let error = architectura_lang::compile("bad-mask-width.asem", &source)
        .expect_err("write-mask writeback must preserve its declared width");
    assert!(
        error.render().contains("failed canonical verification"),
        "{}",
        error.render()
    );
}
