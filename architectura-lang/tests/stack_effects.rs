//! Check the authoring contract on the actual micro-ops, independently of the
//! EVM opcode table, stack-analysis metadata, and generated Rust renderer.

use architectura_core::display_sem_program;
use architectura_core::vm::MicroOpRef;
use architectura_lang::{CompiledUnit, Diagnostics};

const HEADER: &str = r#"
language asem 1.0;
module evm.stack_test;
register EVM_SP = physical 4094 arch 6;
register EVM_MSIZE = physical 4093 arch 6;
fault EVM_STACK_UNDERFLOW = "evm.stack_underflow" trigger software class trap;
fault EVM_STACK_OVERFLOW = "evm.stack_overflow" trigger software class trap;
fault OOG = "out_of_gas" trigger software class trap;
"#;

fn compile(decls: &str) -> Result<CompiledUnit, Diagnostics> {
    architectura_lang::compile("stack.asem", &format!("{HEADER}{decls}"))
}

fn assert_same_program(stack: &str, raw: &str, instance: &str) {
    let render = |src: &str| {
        let unit = compile(&format!("{src}\nprogram TEST route \"TEST\" = {instance};"))
            .unwrap_or_else(|err| panic!("{}", err.render()));
        display_sem_program(&unit.programs[0].program.as_program()).to_string()
    };
    assert_eq!(render(stack), render(raw));
}

#[test]
fn top_first_generic_subtract_matches_the_raw_program() {
    // These user bindings deliberately resemble ordinary desugaring temporaries.
    assert_same_program(
        "template rule<Op: binop>() stack evm (sp, depth) -> (next) {
            let next = binop Op(sp, depth) : bits<256>;
        }",
        "template rule<Op: binop>() {
            let pointer = read reg EVM_SP : bits<64>;
            let minimum = const 2 : bits<64>;
            let bad = cmp ult(pointer, minimum);
            fault EVM_STACK_UNDERFLOW when bad;
            let a = read operand 0 : bits<256>;
            let b = read operand 1 : bits<256>;
            let result = binop Op(a, b) : bits<256>;
            write operand 2 <- result;
            let minimum = const 1 : bits<64>;
            let bad = binop sub(pointer, minimum) : bits<64>;
            write reg EVM_SP <- bad : bits<64>;
            finish fallthrough;
        }",
        "rule<sub>()",
    );
}

#[test]
fn peek_reads_depth_before_both_checks_and_never_recomputes_the_value() {
    assert_same_program(
        "template rule() stack evm peek(value) -> (value) {}",
        "template rule() {
            let sp = read reg EVM_SP : bits<64>;
            let depth = read operand 2 : bits<64>;
            let shallow = cmp ult(sp, depth);
            fault EVM_STACK_UNDERFLOW when shallow;
            let depth = const 1023 : bits<64>;
            let shallow = cmp ugt(sp, depth);
            fault EVM_STACK_OVERFLOW when shallow;
            let value = read operand 0 : bits<256>;
            write operand 1 <- value;
            let depth = const 1 : bits<64>;
            let shallow = binop add(sp, depth) : bits<64>;
            write reg EVM_SP <- shallow : bits<64>;
            finish fallthrough;
        }",
        "rule()",
    );
}

#[test]
fn memory_and_conditional_fault_remain_between_reads_and_sp_commit() {
    let effects = "let limit = const 4096 : bits<256>;
        let bad = cmp uge(offset, limit);
        fault OOG when bad;
        let addr = trunc(offset) : bits<64>;
        write reg EVM_MSIZE <- addr : bits<64>;
        store(addr, value);";
    assert_same_program(
        &format!("template rule() stack evm (offset, value) -> () {{ {effects} }}"),
        &format!(
            "template rule() {{
            let sp = read reg EVM_SP : bits<64>;
            let two = const 2 : bits<64>;
            let shallow = cmp ult(sp, two);
            fault EVM_STACK_UNDERFLOW when shallow;
            let offset = read operand 0 : bits<256>;
            let value = read operand 1 : bits<256>;
            {effects}
            let two = const 2 : bits<64>;
            let shallow = binop sub(sp, two) : bits<64>;
            write reg EVM_SP <- shallow : bits<64>;
            finish fallthrough;
        }}"
        ),
        "rule()",
    );
}

#[test]
fn empty_input_push_and_height_preserving_rule() {
    let unit = compile(
        "template push() stack evm () -> (value) { let value = const 7 : bits<256>; }
        program PUSH route \"PUSH\" = push();
        template identity() stack evm (value) -> (value) {}
        program ID route \"ID\" = identity();",
    )
    .unwrap_or_else(|err| panic!("{}", err.render()));
    let push = unit.programs[0].program.ops();
    assert!(matches!(push[3], MicroOpRef::TrapIf { .. }));
    assert!(matches!(push[5], MicroOpRef::WriteOp { op: 0, .. }));
    let identity = unit.programs[1].program.ops();
    assert!(matches!(identity[3], MicroOpRef::TrapIf { .. }));
    assert!(matches!(identity[4], MicroOpRef::ReadOp { op: 0, .. }));
    assert!(matches!(identity[5], MicroOpRef::WriteOp { op: 1, .. }));
    assert!(!identity
        .iter()
        .any(|op| matches!(op, MicroOpRef::WriteReg { .. })));
}

#[test]
fn rejects_invalid_stack_signatures_and_body_escapes() {
    for (rule, reason) in [
        ("() stack evm (a, a) -> () {}", "duplicate stack input"),
        ("() stack evm (a) -> (a, b) {}", "at most one"),
        ("() stack evm (a) -> (b) {}", "unbound EVM stack output"),
        ("() stack evm peek(a) -> (b) {}", "same name"),
        (
            "() stack evm peek(a) -> (a) { let a = const 0 : bits<256>; }",
            "cannot rebind",
        ),
        (
            "<sub: binop>() stack evm (a, b) -> (a) {}",
            "shadows an EVM stack operator",
        ),
        (
            "() stack evm () -> (a) { let a = read operand 0 : bits<256>; }",
            "stack body expression",
        ),
        (
            "() stack evm (a) -> () { write operand 1 <- a; }",
            "stack body statement",
        ),
        (
            "() stack evm (a) -> () { write reg EVM_SP <- a : bits<64>; }",
            "stack body statement",
        ),
        (
            "() stack evm () -> () { let p = read reg stack_pointer : bits<64>; }",
            "stack body expression",
        ),
        (
            "() stack evm () -> () { finish fallthrough; }",
            "stack body statement",
        ),
        (
            "() stack evm () -> () { jump direct(next_addr); stop halt; }",
            "stack body statement",
        ),
        (
            "() stack evm () -> () { expand hidden; }",
            "stack body statement",
        ),
        (
            "() stack evm () -> () { fault OOG; }",
            "stack body statement",
        ),
        (
            "() stack evm () -> (a) { let a = const 7 : bits<64>; }",
            "bits<256>",
        ),
    ] {
        let err = compile(&format!(
            "template rule{rule} program T route \"T\" = rule();"
        ))
        .expect_err(rule);
        assert!(err.render().contains(reason), "{}", err.render());
    }
}

#[test]
fn refuses_256_stack_inputs() {
    let inputs = (0..256)
        .map(|n| format!("a{n}"))
        .collect::<Vec<_>>()
        .join(",");
    let err = compile(&format!(
        "template too_wide() stack evm ({inputs}) -> () {{}}"
    ))
    .expect_err("arity cannot fit in metadata");
    assert!(err.render().contains("at most 255"), "{}", err.render());
}

#[test]
fn register_alias_cannot_overwrite_the_stack_pointer() {
    let err = compile(
        "register ALIAS = physical 4094 arch 6;
         template rule() stack evm (v) -> () {
             let p = trunc(v) : bits<64>;
             write reg ALIAS <- p : bits<64>;
         }
         program BAD route \"BAD\" = rule();",
    )
    .expect_err("SP ownership is by register identity, not just spelling");
    assert!(err.render().contains("aliases EVM_SP"), "{}", err.render());
}

#[test]
fn inline_value_cannot_capture_a_stack_input() {
    assert_same_program(
        "template rule() stack evm (__asem_tmp_0) -> (r) {
             let r = binop sub(const 1 : bits<256>, __asem_tmp_0) : bits<256>;
         }",
        "template rule() {
            let sp = read reg EVM_SP : bits<64>;
            let depth = const 1 : bits<64>;
            let shallow = cmp ult(sp, depth);
            fault EVM_STACK_UNDERFLOW when shallow;
            let a = read operand 0 : bits<256>;
            let one = const 1 : bits<256>;
            let r = binop sub(one, a) : bits<256>;
            write operand 1 <- r;
            finish fallthrough;
         }",
        "rule()",
    );
}

#[test]
fn swap_snapshots_both_cells_before_either_write() {
    assert_same_program(
        "template rule() stack evm swap() {}",
        "template rule() {
            let sp = read reg EVM_SP : bits<64>;
            let depth = read operand 2 : bits<64>;
            let under = cmp ult(sp, depth);
            fault EVM_STACK_UNDERFLOW when under;
            let top = read operand 0 : bits<256>;
            let other = read operand 1 : bits<256>;
            write operand 0 <- other;
            write operand 1 <- top;
            finish fallthrough;
        }",
        "rule()",
    );
    let unit = compile("template s() stack evm swap() {} program S route \"S\" = s();")
        .unwrap_or_else(|err| panic!("{}", err.render()));
    assert_eq!(
        unit.programs[0].stack_effect,
        Some(architectura_core::OperandStackEffect::Swap)
    );
}

#[test]
fn discarded_inputs_keep_their_indices_and_height_but_are_not_read() {
    assert_same_program(
        "template rule() stack evm (_, v, _) -> (v) {}",
        "template rule() {
            let sp = read reg EVM_SP : bits<64>;
            let count = const 3 : bits<64>;
            let tmp = cmp ult(sp, count);
            fault EVM_STACK_UNDERFLOW when tmp;
            let v = read operand 1 : bits<256>;
            write operand 3 <- v;
            let count = const 2 : bits<64>;
            let tmp = binop sub(sp, count) : bits<64>;
            write reg EVM_SP <- tmp : bits<64>;
            finish fallthrough;
        }",
        "rule()",
    );
}

#[test]
fn explicit_sp_observation_is_not_an_implicit_read_on_neutral_routes() {
    let unit = compile(
        "template stop_() stack evm () -> () { let _ = read reg EVM_SP : bits<64>; stop halt; }
         template dest() stack evm () -> () {}
         program STOP route \"STOP\" = stop_(); program DEST route \"DEST\" = dest();",
    )
    .unwrap_or_else(|err| panic!("{}", err.render()));
    assert!(matches!(
        unit.programs[0].program.ops(),
        [
            MicroOpRef::ReadReg { .. },
            MicroOpRef::Return(architectura_core::EffectSpecRef::Stop(_))
        ]
    ));
    assert!(matches!(
        unit.programs[1].program.ops(),
        [MicroOpRef::Return(_)]
    ));
}

#[test]
fn terminal_runs_after_the_result_and_height_commit() {
    for terminal in [
        "stop halt;",
        "trap OOG;",
        "jump direct(imm_of_operand(1));",
        "branch bad to direct(imm_of_operand(1));",
        "switch bad : bits<1> { case 0 to direct(next_addr); default to direct(imm_of_operand(1)); }",
    ] {
        let body = "let word = read operand 1 : bits<256>;
            let bad = cmp ne(word, word);
            fault OOG when bad;";
        assert_same_program(
            &format!("template rule() stack evm () -> (word) {{ {body} {terminal} }}"),
            &format!("template rule() {{
                let sp = read reg EVM_SP : bits<64>;
                let count = const 1023 : bits<64>;
                let tmp = cmp ugt(sp, count);
                fault EVM_STACK_OVERFLOW when tmp;
                {body}
                write operand 0 <- word;
                let count = const 1 : bits<64>;
                let tmp = binop add(sp, count) : bits<64>;
                write reg EVM_SP <- tmp : bits<64>;
                {terminal}
            }}"),
            "rule()",
        );
    }
}

#[test]
fn neutral_jump_continuation_reads_decoder_operand_zero_without_sp() {
    let unit = compile(
        "template more() stack evm () -> () {
             let word = read operand 0 : bits<256>;
             let target = read operand 1 : bits<256>;
             let hit = cmp eq(word, target);
             branch hit to direct(imm_of_operand(1));
         } program MORE route \"MORE\" = more();",
    )
    .unwrap_or_else(|err| panic!("{}", err.render()));
    assert!(matches!(
        unit.programs[0].program.ops(),
        [
            MicroOpRef::ReadOp { op: 0, .. },
            MicroOpRef::ReadOp { op: 1, .. },
            _,
            MicroOpRef::Return(_)
        ]
    ));
}

#[test]
fn bounded_loops_can_update_a_scalar_result() {
    let unit = compile(
        "template pow() stack evm (base, exp) -> (r) {
             let one = const 1 : bits<256>;
             let r = snapshot(base) : bits<256>;
             static for i in 0 .. 2 {
                 static for j in 0 .. 3 {
                     let low = binop and(exp, one) : bits<256>;
                     let use_it = cmp eq(low, one);
                     let product = binop mul(r, base) : bits<256>;
                     let r = select(use_it, product, r);
                 }
             }
         } program POW route \"POW\" = pow();",
    )
    .unwrap_or_else(|err| panic!("{}", err.render()));
    assert!(unit.programs[0]
        .program
        .ops()
        .iter()
        .any(|op| matches!(op, MicroOpRef::Unroll { .. })));
}

#[test]
fn rejects_body_escapes_through_decoded_operands_loops_and_control() {
    for (rule, reason) in [
        ("swap() { stop halt; }", "empty body"),
        ("(_) -> (_) {}", "cannot be an output"),
        (
            "(_, _) -> (v) { let v = snapshot(_) : bits<256>; }",
            "unknown value",
        ),
        (
            "(a) -> (a) { let b = read operand 1 : bits<256>; }",
            "stack body expression",
        ),
        (
            "() -> () { let a = read operand add(0, 1) : bits<256>; }",
            "stack body expression",
        ),
        (
            "peek(a) -> (a) { let b = read operand 3 : bits<256>; }",
            "stack body expression",
        ),
        (
            "(a) -> () { jump direct(imm_of_operand(0)); }",
            "literal trailing decoder operand",
        ),
        (
            "() -> () { jump direct(imm_of_operand(add(0, 1))); }",
            "literal trailing decoder operand",
        ),
        (
            "() -> () { let _ = read reg EVM_SP : bits<32>; }",
            "stack body expression",
        ),
        (
            "() -> () { let height = read reg EVM_SP : bits<64>; }",
            "stack body expression",
        ),
        (
            "() -> (r) { let _ = read reg EVM_SP : bits<64>; let r = zext(_) : bits<256>; }",
            "unknown value",
        ),
        (
            "(a) -> () { static for i in 0 .. 2 { write operand 0 <- a; } }",
            "stack body statement",
        ),
        (
            "(a) -> () { static for i in 0 .. 2 { let a = const 0 : bits<256>; } }",
            "cannot rebind",
        ),
        (
            "() -> () { static for i in 0 .. 2 { stop halt; } }",
            "stack body statement",
        ),
        (
            "() -> () { stop halt; let x = const 0 : bits<64>; }",
            "stack body statement",
        ),
        (
            "() -> () { let c = const 1 : bits<1>; trap OOG when c; }",
            "stack body statement",
        ),
        (
            "() -> () { trap EVM_STACK_OVERFLOW; }",
            "stack body statement",
        ),
        ("() -> () { return; }", "stack body statement"),
    ] {
        let err = compile(&format!(
            "template r() stack evm {rule} program R route \"R\" = r();"
        ))
        .expect_err(rule);
        assert!(err.render().contains(reason), "{rule}\n{}", err.render());
    }
}

const OPAQUE_READ: &str = r#"
opaque intrinsic lookup {
    identity: "stack_test.lookup"; revision: 0; reason: external_environment;
    inputs: (address); outputs: (value defined);
    registers: ();
    memory: events {
        event read {
            address: input(0); data: (); result: output(0);
            address_space: vendor(1); address_width: exact(256); data_width: exact(256);
            endian: big; class: normal_data; volatility: non_volatile;
            ordering: unordered; atomicity: non_atomic; may_fault: never;
        }
    };
    faults: none; control: fall_through; choices: none; volatile: false;
    fidelity: {
        coverage: opaque_dataflow; determinism: deterministic; choice_kinds: ();
        facets: (external, memory); approximation: unknown; evidence: (none);
        reasons: (opaque_primitive, external_summary);
    };
}
template rule<Op: opaque>() stack evm (key) -> (r) {
    opaque (r) = Op(key) : bits<256>;
}
program FETCH route "FETCH" = rule<lookup>();
"#;

#[test]
fn opaque_result_is_checked_and_committed_after_the_disjoint_memory_event() {
    let unit = compile(OPAQUE_READ).unwrap_or_else(|err| panic!("{}", err.render()));
    assert!(matches!(
        unit.programs[0].program.ops(),
        [_, _, _, MicroOpRef::TrapIf { .. }, MicroOpRef::ReadOp { op: 0, .. },
         MicroOpRef::OpaqueIntrinsic { dsts: [result], .. }, MicroOpRef::WriteOp { op: 1, src }, MicroOpRef::Return(_)]
            if result == src
    ));
    for (from, to, reason) in [
        (
            "control: fall_through",
            "control: unknown",
            "stack body opaque contract",
        ),
        (
            "control: fall_through",
            "control: return none",
            "stack body opaque contract",
        ),
        (
            "registers: ()",
            "registers: (storage(EVM_SP) conservative_clobber)",
            "stack body opaque contract",
        ),
        (
            "registers: ()",
            "registers: (all_flags read)",
            "stack body opaque contract",
        ),
        ("vendor(1)", "vendor(0)", "stack body opaque contract"),
        ("vendor(1)", "vendor(6)", "stack body opaque contract"),
        ("vendor(1)", "unknown", "stack body opaque contract"),
        ("event read", "event opaque", "stack body opaque contract"),
        (
            "Op(key) : bits<256>",
            "Op(key) : bits<64>",
            "expected bits<256>",
        ),
        ("opaque (r) =", "opaque (key) =", "cannot rebind"),
    ] {
        let err = compile(&OPAQUE_READ.replace(from, to)).expect_err(to);
        assert!(err.render().contains(reason), "{to}\n{}", err.render());
    }
    let begin = OPAQUE_READ.find("memory: events").unwrap();
    let end = OPAQUE_READ.find("faults:").unwrap();
    let unknown = format!(
        "{}memory: unknown; {}",
        &OPAQUE_READ[..begin],
        &OPAQUE_READ[end..]
    );
    let err = compile(&unknown).expect_err("unknown memory may alias the stack");
    assert!(
        err.render().contains("stack body opaque contract"),
        "{}",
        err.render()
    );
}
