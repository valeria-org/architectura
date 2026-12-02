use architectura_core::{BinOp, MicroOpRef};

fn source(op: &str) -> String {
    format!(
        r#"language asem 1.0;
module x86.packed_wide_mul;

pattern packed_wide_mul {{
    let a = read operand 1 : bits<16>;
    let b = read operand 2 : bits<16>;
    let product = binop {op}(a, b) : bits<16>;
    write operand 0 <- product;
    finish fallthrough;
}}
"#
    )
}

#[test]
fn wide_multiply_names_lower_to_exact_binop_variants() {
    for (name, expected) in [
        ("mul_wide_s", BinOp::MulWideS),
        ("mul_wide_u", BinOp::MulWideU),
    ] {
        let unit = architectura_lang::compile("wide_mul.asem", &source(name))
            .unwrap_or_else(|d| panic!("{name} must compile and verify:\n{}", d.render()));
        let lowered = unit.programs[0]
            .program
            .ops()
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::BinOp { op, .. } => Some(*op),
                _ => None,
            })
            .collect::<Vec<_>>();

        assert_eq!(lowered, vec![expected], "wrong lowering for {name}");
    }
}

#[test]
fn wide_multiply_variants_render_exactly_to_rust() {
    for (name, expected) in [
        ("mul_wide_s", "architectura_core::BinOp::MulWideS"),
        ("mul_wide_u", "architectura_core::BinOp::MulWideU"),
    ] {
        let rust = architectura_lang::compile_to_rust("wide_mul.asem", &source(name))
            .unwrap_or_else(|d| panic!("{name} must render:\n{}", d.render()));

        assert!(rust.contains(expected), "missing `{expected}`:\n{rust}");
    }
}
