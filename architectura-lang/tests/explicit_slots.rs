//! Exact destination-slot bindings, including the RDTSCP allocation shape.

use architectura_core::vm::MicroOpRef;

const RDTSCP_SHAPE: &str = r#"
language asem 1.0;
module test.explicit_slots;

pattern RDTSCP @slots(6) {
    fence memory acquire reads;
    let tsc = choose environment : bits<64>;
    let aux @slot(5) = choose environment : bits<32>;
    let low = trunc(tsc) : bits<32>;
    let shift = const 32 : bits<64>;
    let shifted = binop lshr(tsc, shift) : bits<64>;
    let high = trunc(shifted) : bits<32>;
    finish fallthrough;
}
"#;

#[test]
fn explicit_high_slot_preserves_op_order_and_later_bindings_fill_the_gap() {
    let unit = architectura_lang::compile("rdtscp-shape.asem", RDTSCP_SHAPE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let program = &unit.programs[0].program;

    assert_eq!(program.slot_count(), 6);
    let destinations: Vec<u16> = program
        .ops()
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::Choice { dst, .. }
            | MicroOpRef::Trunc { dst, .. }
            | MicroOpRef::Const { dst, .. }
            | MicroOpRef::BinOp { dst, .. } => Some(*dst),
            _ => None,
        })
        .collect();
    assert_eq!(destinations, [0, 5, 1, 2, 3, 4]);
    assert!(matches!(program.ops()[0], MicroOpRef::Fence { .. }));
    assert!(matches!(
        program.ops()[1],
        MicroOpRef::Choice { dst: 0, .. }
    ));
    assert!(matches!(
        program.ops()[2],
        MicroOpRef::Choice { dst: 5, .. }
    ));
}

#[test]
fn rust_emission_keeps_the_exact_non_monotonic_destinations() {
    let rust = architectura_lang::compile_to_rust("rdtscp-shape.asem", RDTSCP_SHAPE)
        .unwrap_or_else(|diagnostics| panic!("must emit:\n{}", diagnostics.render()));

    assert!(rust.contains("SemProgram::new(\n    6,\n    &["), "{rust}");
    let dsts: Vec<usize> = [
        "dst: 0,", "dst: 5,", "dst: 1,", "dst: 2,", "dst: 3,", "dst: 4,",
    ]
    .into_iter()
    .map(|needle| {
        rust.find(needle)
            .unwrap_or_else(|| panic!("missing `{needle}`:\n{rust}"))
    })
    .collect();
    assert!(dsts.windows(2).all(|pair| pair[0] < pair[1]), "{rust}");
}

#[test]
fn explicit_slots_reject_collisions_retargeting_and_out_of_range_indices() {
    let cases = [
        (
            "collision",
            "let first = const 1 : bits<8>;\n    let second @slot(0) = const 2 : bits<8>;",
            "explicit destination slot 0 is already in use",
        ),
        (
            "retarget",
            "let value @slot(1) = const 1 : bits<8>;\n    let value @slot(2) = const 2 : bits<8>;",
            "binding `value` already uses slot 1, not explicit slot 2",
        ),
        (
            "negative",
            "let value @slot(-1) = const 1 : bits<8>;",
            "explicit destination slot -1 is out of range",
        ),
        (
            "too-large",
            "let value @slot(65535) = const 1 : bits<8>;",
            "explicit destination slot 65535 is out of range",
        ),
    ];

    for (name, body, expected) in cases {
        let source = format!(
            "language asem 1.0;\nmodule test.invalid;\npattern P {{\n    {body}\n    finish fallthrough;\n}}\n"
        );
        let error = architectura_lang::compile(&format!("{name}.asem"), &source)
            .expect_err("invalid explicit slot must fail");
        let rendered = error.render();
        assert!(rendered.contains(expected), "{name}: {rendered}");
        assert!(rendered.contains("@slot("), "{name}: {rendered}");
    }
}

#[test]
fn malformed_or_unknown_slot_annotations_have_parser_diagnostics() {
    for (annotation, expected) in [
        ("@slot(next)", "expected an explicit destination slot"),
        (
            "@slots(1)",
            "unknown `let` annotation `@slots`; expected `@slot(n)`",
        ),
    ] {
        let source = format!(
            "language asem 1.0;\nmodule test.invalid;\npattern P {{\n    let value {annotation} = const 1 : bits<8>;\n    finish fallthrough;\n}}\n"
        );
        let error = architectura_lang::compile("annotation.asem", &source)
            .expect_err("invalid annotation must fail");
        let rendered = error.render();
        assert!(rendered.contains(expected), "{rendered}");
        assert!(rendered.contains(annotation), "{rendered}");
    }
}

#[test]
fn declared_capacity_must_include_the_explicit_destination() {
    let source = r#"
language asem 1.0;
module test.invalid;
pattern P @slots(5) {
    let value @slot(5) = const 1 : bits<8>;
    finish fallthrough;
}
"#;
    let error = architectura_lang::compile("capacity.asem", source)
        .expect_err("slot 5 requires capacity 6");
    let rendered = error.render();
    assert!(
        rendered.contains(
            "declared slot capacity 5 is smaller than the 6 slot(s) referenced by the program"
        ),
        "{rendered}"
    );
    assert!(rendered.contains("@slots(5)"), "{rendered}");
}
