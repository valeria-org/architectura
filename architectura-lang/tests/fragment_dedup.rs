//! Fragment features for sharing one value graph between scalar patterns and
//! per-lane loops without changing either's program: `@retain_slots`, `pred`
//! parameters, and `static if eq/ne(X, N)` on a symbolic `elem_bits` /
//! `dst_width`.

use architectura_core::vm::MicroOpRef;
use architectura_core::{BinOp, BuildPred};

fn compile(body: &str) -> architectura_lang::CompiledUnit {
    let source = format!("language asem 1.0;\nmodule test.fragment_dedup;\n{body}");
    architectura_lang::compile("fragment_dedup.asem", &source)
        .unwrap_or_else(|error| panic!("must compile:\n{}", error.render()))
}

fn compile_error(body: &str) -> String {
    let source = format!("language asem 1.0;\nmodule test.fragment_dedup;\n{body}");
    architectura_lang::compile("fragment_dedup.asem", &source)
        .expect_err("must fail")
        .render()
}

fn ops<'a>(unit: &'a architectura_lang::CompiledUnit, symbol: &str) -> &'a [MicroOpRef<'static>] {
    unit.programs
        .iter()
        .find(|program| program.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} compiled"))
        .program
        .ops()
}

fn binops(ops: &[MicroOpRef<'_>]) -> Vec<BinOp> {
    ops.iter()
        .filter_map(|op| match op {
            MicroOpRef::BinOp { op, .. } => Some(*op),
            _ => None,
        })
        .collect()
}

const ADD_OR_XOR: &str = r"
    let x = read operand 1 : bits<64>;
    static if COND {
        let out = binop add(x, x) : bits<64>;
    } else {
        let out = binop xor(x, x) : bits<64>;
    }
    write operand 0 <- out;
    finish fallthrough;
";

#[test]
fn retain_slots_allocates_like_the_inline_body() {
    let fragment = |annotation: &str| {
        format!(
            r"
fragment twice(x: bits<64>) -> (out) {annotation} {{
    let t = binop add(x, x) : bits<64>;
    let out = binop add(t, x) : bits<64>;
}}

pattern EXPANDED {{
    let a = read operand 1 : bits<64>;
    expand twice(a) -> (b);
    let c = binop xor(b, b) : bits<64>;
    write operand 0 <- c;
    finish fallthrough;
}}

pattern INLINE {{
    let a = read operand 1 : bits<64>;
    let t = binop add(a, a) : bits<64>;
    let b = binop add(t, a) : bits<64>;
    let c = binop xor(b, b) : bits<64>;
    write operand 0 <- c;
    finish fallthrough;
}}
"
        )
    };
    let retained = compile(&fragment("@retain_slots"));
    assert_eq!(
        format!("{:?}", ops(&retained, "EXPANDED")),
        format!("{:?}", ops(&retained, "INLINE"))
    );
    let released = compile(&fragment(""));
    assert_ne!(
        format!("{:?}", ops(&released, "EXPANDED")),
        format!("{:?}", ops(&released, "INLINE")),
        "without @retain_slots the scratch slot is reused"
    );
    let error = compile_error("fragment f @retain_slots { finish fallthrough; }");
    assert!(error.contains("@retain_slots"), "{error}");
}

#[test]
fn pred_parameters_emit_or_fold_the_static_if() {
    let unit = compile(
        &format!(
            r"
fragment pick(v: pred) -> (out) {{ {body} }}
fragment forward(w: pred) -> (out) {{
    expand pick(w) -> (out);
}}

pattern VECTOR {{ expand pick(is_vector) -> (r); }}
pattern FORWARDED {{ expand forward(is_vector) -> (r); }}
pattern TAKEN {{ expand pick(1) -> (r); }}
pattern SKIPPED {{ expand pick(0) -> (r); }}
",
            body = ADD_OR_XOR
                .replace("COND", "v")
                .replace("    write operand 0 <- out;\n    finish fallthrough;\n", "")
        )
        .replace(
            "-> (r); }",
            "-> (r); write operand 0 <- r; finish fallthrough; }",
        ),
    );
    for symbol in ["VECTOR", "FORWARDED"] {
        assert!(
            ops(&unit, symbol).iter().any(|op| matches!(
                op,
                MicroOpRef::StaticIf { pred: BuildPred::IsVector, then, els }
                    if binops(then) == [BinOp::Add] && binops(els) == [BinOp::Xor]
            )),
            "{symbol}: {:?}",
            ops(&unit, symbol)
        );
    }
    assert_eq!(binops(ops(&unit, "TAKEN")), [BinOp::Add]);
    assert_eq!(binops(ops(&unit, "SKIPPED")), [BinOp::Xor]);
    assert!(!ops(&unit, "TAKEN")
        .iter()
        .any(|op| matches!(op, MicroOpRef::StaticIf { .. })));

    let error = compile_error(
        "fragment f(v: pred) { static if v { } }\npattern P { expand f(elem_bits); finish fallthrough; }",
    );
    assert!(error.contains("`pred` parameter `v`"), "{error}");
}

#[test]
fn eq_and_ne_on_symbolic_widths_become_static_predicates() {
    let unit = compile(&format!(
        r"
fragment by_eq(bits: const) {{ {eq} }}
fragment by_ne(bits: const) {{ {ne} }}

pattern ELEM_EQ {{ expand by_eq(elem_bits); }}
pattern ELEM_NE {{ expand by_ne(elem_bits); }}
pattern DST_EQ {{ expand by_eq(dst_width); }}
pattern LIT_EQ {{ expand by_eq(16); }}
pattern LIT_NE {{ expand by_eq(32); }}
",
        eq = ADD_OR_XOR.replace("COND", "eq(bits, 16)"),
        ne = ADD_OR_XOR.replace("COND", "ne(16, bits)"),
    ));
    let static_if = |symbol: &str| {
        ops(&unit, symbol)
            .iter()
            .find_map(|op| match op {
                MicroOpRef::StaticIf { pred, then, els } => {
                    Some((format!("{pred:?}"), binops(then), binops(els)))
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("{symbol}: {:?}", ops(&unit, symbol)))
    };
    let expected =
        |pred: BuildPred, then: BinOp, els: BinOp| (format!("{pred:?}"), vec![then], vec![els]);
    assert_eq!(
        static_if("ELEM_EQ"),
        expected(BuildPred::ElemBitsEq(16), BinOp::Add, BinOp::Xor)
    );
    assert_eq!(
        static_if("ELEM_NE"),
        expected(BuildPred::ElemBitsEq(16), BinOp::Xor, BinOp::Add)
    );
    assert_eq!(
        static_if("DST_EQ"),
        expected(BuildPred::DstWidthEq(16), BinOp::Add, BinOp::Xor)
    );
    assert_eq!(binops(ops(&unit, "LIT_EQ")), [BinOp::Add]);
    assert_eq!(binops(ops(&unit, "LIT_NE")), [BinOp::Xor]);
}
