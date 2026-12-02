//! `lit(expr)` folding, `resize`, name-kind template/fragment parameters
//! (`cmp`, `fp_binop`, `fp_unop`, `opaque`, `round`, `signedness`), and meta
//! operand indices through fragment `const` parameters.

use architectura_core::limits::ResourceLimits;
use architectura_core::vm::{ImmExprRef, MicroOpRef};
use architectura_core::{BinOp, CmpOp, FpOp, FpUnOp};
use architectura_lang::package;

const SOURCE: &str = r#"
language asem 1.0;
module test.kinds;

opaque intrinsic probe {
    identity: "test.probe";
    revision: 0;
    reason: external_environment;
    inputs: (value);
    outputs: ();
    default_output: value defined;
    registers: ();
    memory: none;
    faults: none;
    control: fall_through;
    choices: none;
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: deterministic;
        choice_kinds: (none);
        facets: (external, ordering);
        approximation: unknown;
        evidence: (none);
        reasons: (missing_architectural_state, opaque_primitive);
    };
}

template lits(size: width) {
    let a = const lit(div(2048, shl(8, size))) : bits<lit(shl(8, size))>;
    let b = const lit(mul(dst_width, add(size, 1))) : bits<64>;
    static for lane in 0 .. lit(div(64, shl(8, size))) {
        let c = const lit(mul(lane, shl(1, size))) : bits<8>;
    }
    write operand 0 <- a;
    finish fallthrough;
}

program LITS route "LITS" = lits(1);

template resizes(w: width) {
    let x = read operand 1 : bits<32>;
    let up = resize(x) : bits<64>;
    let down = resize(x) : bits<w>;
    let same = resize(x) : bits<32>;
    write operand 0 <- up;
    finish fallthrough;
}

program RESIZES route "RESIZES" = resizes(16);

template kinds<Holds: cmp, F: fp_binop, U: fp_unop, I: opaque, R: round, S: signedness>() {
    let a = read operand 1 : bits<64>;
    let b = read operand 2 : bits<64>;
    let c = cmp Holds(a, b);
    let f = fp_binop F(a, b) : bits<64>;
    let u = fp_unop U(a) : bits<64>;
    opaque (o) = I(a) : bits<64>;
    let i = fp_to_int_ex S(a) : bits<32> round(static R);
    write operand 0 <- f;
    finish fallthrough;
}

program KINDS route "KINDS" = kinds<slt, minnm, sqrt, probe, zero, unsigned>();

fragment pick(acc_op: const, Holds: cmp) -> (r) {
    let v = read operand acc_op : bits<64>;
    let r = cmp Holds(v, v);
}

pattern FRAG {
    expand pick(add(1, 1), uge) -> (got);
    write operand 0 <- got;
    finish fallthrough;
}

template rounds<U: fp_unop>() {
    let a = read operand 1 : bits<32>;
    let n = fp_unop_ex round_nearest(a) : bits<32> round(static nearest) status(st);
    let u = fp_unop U(n) : bits<32>;
    write operand 0 <- u;
    finish fallthrough;
}

program ROUNDS route "ROUNDS" = rounds<round_up>();
"#;

fn compile() -> architectura_lang::CompiledUnit {
    architectura_lang::compile("kinds.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()))
}

fn ops<'a>(unit: &'a architectura_lang::CompiledUnit, symbol: &str) -> &'a [MicroOpRef<'static>] {
    unit.programs
        .iter()
        .find(|program| program.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} compiled"))
        .program
        .ops()
}

#[test]
fn lit_folds_literal_subtrees() {
    let unit = compile();
    let ops = ops(&unit, "LITS");
    assert!(
        matches!(
            ops[0],
            MicroOpRef::Const {
                val: ImmExprRef::Lit(128),
                w: ImmExprRef::Lit(16),
                ..
            }
        ),
        "{:?}",
        ops[0]
    );
    assert!(
        matches!(
            ops[1],
            MicroOpRef::Const {
                val: ImmExprRef::Mul(ImmExprRef::DstWidth, ImmExprRef::Lit(2)),
                ..
            }
        ),
        "{:?}",
        ops[1]
    );
    let MicroOpRef::Unroll {
        count: ImmExprRef::Lit(4),
        body,
    } = ops[2]
    else {
        panic!("{:?}", ops[2]);
    };
    assert!(matches!(
        body[0],
        MicroOpRef::Const {
            val: ImmExprRef::Mul(ImmExprRef::Lane, ImmExprRef::Lit(2)),
            ..
        }
    ));
}

#[test]
fn resize_picks_extension_truncation_or_identity() {
    let unit = compile();
    let ops = ops(&unit, "RESIZES");
    assert!(matches!(
        ops[1],
        MicroOpRef::Zext {
            w: ImmExprRef::Lit(64),
            ..
        }
    ));
    assert!(matches!(
        ops[2],
        MicroOpRef::Trunc {
            w: ImmExprRef::Lit(16),
            ..
        }
    ));
    assert!(matches!(
        ops[3],
        MicroOpRef::Snapshot {
            w: ImmExprRef::Lit(32),
            ..
        }
    ));
}

#[test]
fn name_kind_parameters_substitute() {
    let unit = compile();
    let ops = ops(&unit, "KINDS");
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::Cmp { op: CmpOp::SLt, .. })));
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::FpBinOp {
            op: FpOp::MinNm,
            ..
        }
    )));
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::FpUnary {
            op: FpUnOp::Sqrt,
            ..
        }
    )));
    let rust = architectura_lang::compile_to_rust("kinds.asem", SOURCE).expect("emits");
    assert!(
        rust.contains("test.probe"),
        "opaque param resolves to the declared intrinsic"
    );
    assert!(rust.contains("signed: false"), "signedness param");
    assert!(rust.contains("RoundMode::Zero"), "round param");
    let _ = BinOp::Add;
}

#[test]
fn bad_name_kind_argument_is_rejected() {
    let source = SOURCE.replace("kinds<slt,", "kinds<frob,");
    let error = architectura_lang::compile("kinds.asem", &source).expect_err("rejects");
    assert!(error.render().contains("Holds: cmp"), "{}", error.render());
}

#[test]
fn fragment_const_and_cmp_params() {
    let unit = compile();
    let ops = ops(&unit, "FRAG");
    assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 2, .. }));
    assert!(matches!(ops[1], MicroOpRef::Cmp { op: CmpOp::UGe, .. }));
}

#[test]
fn kinds_package_round_trips() {
    let unit = compile();
    let text = package::encode(&package::build_package(&unit));
    let loaded = package::load_package(&text, &ResourceLimits::STANDARD).expect("loads + verifies");
    assert_eq!(loaded.len(), unit.programs.len());
}

#[test]
fn round_mode_fp_unops_fix_the_mode() {
    use architectura_core::{RoundMode, RoundSrc};
    let unit = compile();
    let ops = ops(&unit, "ROUNDS");
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::FpUnaryEx {
            op: FpUnOp::Round(RoundMode::Nearest),
            round: RoundSrc::Static(RoundMode::Nearest),
            status: Some(_),
            ..
        }
    )));
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::FpUnary {
            op: FpUnOp::Round(RoundMode::Up),
            ..
        }
    )));
    let source = SOURCE.replace("round_nearest(a)", "round_dynamic(a)");
    let error = architectura_lang::compile("kinds.asem", &source).expect_err("rejects");
    assert!(
        error.render().contains("round_<mode>"),
        "{}",
        error.render()
    );
}
