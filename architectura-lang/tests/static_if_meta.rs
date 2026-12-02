//! `static if META`: any meta-expression call or literal is a compile-time
//! nonzero test, and `eq/ne/lt/le/gt/ge(a, b)` are 0/1 meta builtins. Bare
//! names keep their flag/width-parameter meaning.

use architectura_core::vm::{BuildPred, ImmExprRef, MicroOpRef};
use architectura_core::BinOp;

const SOURCE: &str = r#"
language asem 1.0;
module test.static_if_meta;

fragment pick(n: const) -> (out) {
    static if gt(n, 2) {
        let out = const 100 : bits<8>;
    } else {
        let out = const 200 : bits<8>;
    }
}

template t(size: width, bits: width) {
    static if eq(size, 2) {
        let a = const 1 : bits<8>;
    } else {
        let a = const 2 : bits<8>;
    }
    static if lit(div(bits, 16)) {
        let a = binop add(a, a) : bits<8>;
    }
    static if and(ge(size, 1), le(size, 2)) {
        let a = binop xor(a, a) : bits<8>;
    }
    static if ne(size, 2) {
        let a = binop or(a, a) : bits<8>;
    }
    static if lt(size, 0) {
        fault BAD;
    }
    static if 0 {
        let a = binop sub(a, a) : bits<8>;
    }
    static for k in {0 .. 2} {
        static if k {
            let a = binop and(a, a) : bits<8>;
        }
    }
    static if is_vector {
        let a = binop add(a, a) : bits<8>;
    }
    let c = const eq(bits, 32) : bits<8>;
    expand pick(size) -> (p);
    write operand 0 <- a;
    write operand 1 <- c;
    write operand 2 <- p;
    finish fallthrough;
}

fault BAD = "bad" trigger undefined class fault;

program T2 route "T2" = t(2, 32);
program T3 route "T3" = t(3, 8);
"#;

fn ops<'a>(unit: &'a architectura_lang::CompiledUnit, symbol: &str) -> &'a [MicroOpRef<'static>] {
    unit.programs
        .iter()
        .find(|program| program.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} compiled"))
        .program
        .ops()
}

#[test]
fn meta_predicates_pick_arms_at_instantiation() {
    let unit = architectura_lang::compile("meta.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let t2 = ops(&unit, "T2");
    // size 2, bits 32: a = 1; add (32/16 = 2); xor (1 <= 2 <= 2); no or;
    // no fault; no sub; one `and` (k = 1); then the runtime `is_vector`.
    let kinds: Vec<String> = t2.iter().map(|op| format!("{op:?}")).collect();
    assert!(
        matches!(
            t2[0],
            MicroOpRef::Const {
                val: ImmExprRef::Lit(1),
                ..
            }
        ),
        "{kinds:?}"
    );
    assert!(
        kinds[1].contains("Add") && kinds[2].contains("Xor") && kinds[3].contains("And"),
        "{kinds:?}"
    );
    assert!(
        matches!(
            t2[4],
            MicroOpRef::StaticIf {
                pred: BuildPred::IsVector,
                ..
            }
        ),
        "{kinds:?}"
    );
    assert!(
        matches!(
            t2[5],
            MicroOpRef::Const {
                val: ImmExprRef::Lit(1),
                ..
            }
        ),
        "eq(32, 32) = 1"
    );
    assert!(
        matches!(
            t2[6],
            MicroOpRef::Const {
                val: ImmExprRef::Lit(200),
                ..
            }
        ),
        "gt(2, 2) = 0"
    );

    let t3 = ops(&unit, "T3");
    let kinds: Vec<String> = t3.iter().map(|op| format!("{op:?}")).collect();
    // size 3, bits 8: a = 2; no add (8/16 = 0); no xor; or; one `and`.
    assert!(
        matches!(
            t3[0],
            MicroOpRef::Const {
                val: ImmExprRef::Lit(2),
                ..
            }
        ),
        "{kinds:?}"
    );
    assert!(
        kinds[1].contains("Or") && kinds[2].contains("And"),
        "{kinds:?}"
    );
    assert!(
        matches!(
            t3[4],
            MicroOpRef::Const {
                val: ImmExprRef::Lit(0),
                ..
            }
        ),
        "eq(8, 32) = 0"
    );
    assert!(
        matches!(
            t3[5],
            MicroOpRef::Const {
                val: ImmExprRef::Lit(100),
                ..
            }
        ),
        "gt(3, 2) = 1"
    );
}

#[test]
fn symbolic_meta_predicate_is_rejected() {
    // An ordering against the symbolic `dst_width` has no static predicate.
    let source = SOURCE.replace(
        "static if lit(div(bits, 16))",
        "static if lt(dst_width, 16)",
    );
    let error =
        architectura_lang::compile("meta.asem", &source).expect_err("dst_width is symbolic");
    assert!(
        error
            .render()
            .contains("an argument of `lt` must fold to a compile-time constant"),
        "{}",
        error.render()
    );
    let source = SOURCE.replace(
        "static if lit(div(bits, 16))",
        "static if add(dst_width, 1)",
    );
    let error = architectura_lang::compile("meta.asem", &source).expect_err("symbolic");
    assert!(
        error
            .render()
            .contains("a `static if` meta-expression must fold to a compile-time constant"),
        "{}",
        error.render()
    );
}

#[test]
fn symbolic_width_equality_becomes_a_build_predicate() {
    // `eq`/`ne` against the symbolic `dst_width` is decided per instantiation
    // by the `W == N` build predicate (`ne` swaps the arms).
    for (condition, negated) in [("eq(dst_width, 16)", false), ("ne(16, dst_width)", true)] {
        let source = SOURCE.replace(
            "static if lit(div(bits, 16))",
            &format!("static if {condition}"),
        );
        let unit = architectura_lang::compile("meta.asem", &source)
            .unwrap_or_else(|d| panic!("{condition} must compile:\n{}", d.render()));
        let t2 = ops(&unit, "T2");
        let kinds: Vec<String> = t2.iter().map(|op| format!("{op:?}")).collect();
        let MicroOpRef::StaticIf { pred, then, els } = &t2[1] else {
            panic!("{condition}: {kinds:?}");
        };
        assert!(
            matches!(pred, BuildPred::DstWidthEq(16)),
            "{condition}: {kinds:?}"
        );
        let (taken, other) = if negated { (els, then) } else { (then, els) };
        assert!(
            matches!(taken, [MicroOpRef::BinOp { op: BinOp::Add, .. }]) && other.is_empty(),
            "{condition}: {kinds:?}"
        );
    }
}
