//! Branch-sensitive allocation for exact explicit destination slots.

use architectura_core::vm::{ImmExprRef, MicroOpRef};

const BRANCH_LOCAL_REUSE: &str = r#"
language asem 1.0;
module test.branch_local_explicit_slots;

pattern P @slots(4) {
    static if operand_is_memory(0) {
        let memory_vector @slot(0) = const 1 : bits<128>;
        let memory_element @slot(1) = const 2 : bits<32>;
        let memory_address @slot(2) = const 3 : bits<64>;
    } else {
        let register_vector @slot(0) = const 4 : bits<128>;
        let merge_vector @slot(1) = const 5 : bits<128>;
        let register_element @slot(2) = const 6 : bits<32>;
        let extra @slot(3) = const 7 : bits<1>;
    }
    finish fallthrough;
}
"#;

#[test]
fn mutually_exclusive_arms_reuse_explicit_slots_with_different_widths() {
    let unit = architectura_lang::compile("branch-local.asem", BRANCH_LOCAL_REUSE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let program = &unit.programs[0].program;

    assert_eq!(program.slot_count(), 4);
    let MicroOpRef::StaticIf { then, els, .. } = program.ops()[0] else {
        panic!("expected a static conditional");
    };
    let shape = |ops: &[MicroOpRef<'_>]| {
        ops.iter()
            .map(|op| match op {
                MicroOpRef::Const {
                    dst,
                    w: ImmExprRef::Lit(width),
                    ..
                } => (*dst, *width),
                other => panic!("unexpected branch op: {other:?}"),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(shape(then), vec![(0, 128), (1, 32), (2, 64),]);
    assert_eq!(shape(els), vec![(0, 128), (1, 128), (2, 32), (3, 1),]);
}

#[test]
fn a_true_collision_inside_one_arm_is_still_rejected() {
    let source = r#"
language asem 1.0;
module test.branch_collision;
pattern P {
    static if operand_is_memory(0) {
        let first @slot(0) = const 1 : bits<8>;
        let second @slot(0) = const 2 : bits<16>;
    }
    finish fallthrough;
}
"#;
    let error = architectura_lang::compile("branch-collision.asem", source)
        .expect_err("same-arm slot collision must fail");
    assert!(error
        .render()
        .contains("explicit destination slot 0 is already in use"));
}

#[test]
fn one_arm_cannot_see_a_binding_introduced_only_in_the_other() {
    let source = r#"
language asem 1.0;
module test.branch_scope;
pattern P {
    static if operand_is_memory(0) {
        let then_only @slot(0) = const 1 : bits<8>;
    } else {
        write operand 0 <- then_only;
    }
    finish fallthrough;
}
"#;
    let error = architectura_lang::compile("branch-scope.asem", source)
        .expect_err("sibling arm binding must not be visible");
    assert!(error.render().contains("unknown value `then_only`"));
}

#[test]
fn a_same_slot_binding_from_both_arms_remains_available_after_the_join() {
    let source = r#"
language asem 1.0;
module test.branch_join;
pattern P @slots(2) {
    static if operand_is_memory(0) {
        let joined @slot(0) = const 1 : bits<8>;
    } else {
        let joined @slot(0) = const 2 : bits<8>;
    }
    let result @slot(1) = binop add(joined, joined) : bits<8>;
    finish fallthrough;
}
"#;
    let unit = architectura_lang::compile("branch-join.asem", source)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    assert_eq!(unit.programs[0].program.slot_count(), 2);
    assert!(matches!(
        unit.programs[0].program.ops()[1],
        MicroOpRef::BinOp {
            dst: 1,
            a: 0,
            b: 0,
            ..
        }
    ));
}

#[test]
fn a_shared_implicit_name_keeps_its_slot_across_different_arm_orderings() {
    let source = r#"
language asem 1.0;
module test.branch_implicit_join;
pattern P @slots(3) {
    static if operand_is_memory(0) {
        let result = const 1 : bits<8>;
    } else {
        let temporary = const 2 : bits<16>;
        let result = const 3 : bits<8>;
    }
    write operand 0 <- result;
    finish fallthrough;
}
"#;
    let unit = architectura_lang::compile("branch-implicit-join.asem", source)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));
    let MicroOpRef::StaticIf { then, els, .. } = unit.programs[0].program.ops()[0] else {
        panic!("expected a static conditional");
    };
    assert!(matches!(then[0], MicroOpRef::Const { dst: 0, .. }));
    assert!(matches!(els[0], MicroOpRef::Const { dst: 1, .. }));
    assert!(matches!(els[1], MicroOpRef::Const { dst: 0, .. }));
    assert!(matches!(
        unit.programs[0].program.ops()[1],
        MicroOpRef::WriteOp { src: 0, .. }
    ));
}

#[test]
fn reclaiming_a_branch_slot_does_not_allow_a_second_same_path_claim() {
    let source = r#"
language asem 1.0;
module test.branch_reclaim_collision;
pattern P {
    static if operand_is_memory(0) {
        let first @slot(0) = const 1 : bits<8>;
    } else {
        let second @slot(0) = const 2 : bits<16>;
    }
    let first @slot(0) = const 3 : bits<32>;
    let second @slot(0) = const 4 : bits<64>;
    finish fallthrough;
}
"#;
    let error = architectura_lang::compile("branch-reclaim-collision.asem", source)
        .expect_err("the reclaimed slot may only be claimed once on the continuation path");
    assert!(error
        .render()
        .contains("explicit destination slot 0 is already in use"));
}
