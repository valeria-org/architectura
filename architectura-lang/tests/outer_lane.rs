//! Outer-lane access in nested range `static for` loops (`ImmExpr::OuterLane`).
//!
//! A range loop's variable read inside a nested range loop (directly, or inside
//! a hygienic fragment's own loop, or through a fragment `const` argument)
//! lowers to the enclosing loop's lane. The lifted result must equal the
//! compile-time `{0 .. R}` expansion of the outer loop.
use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::vm::{CursorStep, ImmExprRef, MicroOpRef, ProgramCursor, SemProgramRef};
use architectura_core::{
    BinaryMode, FlowClass, InsnView, LiftCtx, NoState, OperandView, RegisterDesc, ResourceLimits,
    SemEntry, VerifyErrorKind,
};

struct TestInsn;
impl InsnView for TestInsn {
    fn operand_count(&self) -> usize {
        0
    }
    fn operand(&self, _: usize) -> OperandView {
        panic!("no operands")
    }
    fn operand_width(&self) -> u16 {
        64
    }
    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }
    fn byte_len(&self) -> usize {
        4
    }
    fn address(&self) -> u64 {
        0x1000
    }
    fn next_address(&self) -> u64 {
        0x1004
    }
}

fn reg(index: u32) -> RegisterDesc {
    RegisterDesc::physical(index, regmap::ARCH, 64)
}

/// `ROWS` is spliced in as either a runtime range or a compile-time set.
const SOURCE: &str = r##"
language asem 1.0;
module arm64.outer_lane;
register X0 = physical 0 arch 1;
register X1 = physical 1 arch 1;

fragment upper(acc: inout bits<64>, base: const) {
    static for seg in 0 .. 2 {
        let e = const add(mul(row, 32), seg) : bits<8>;
        let acc = vec_insert(acc, e, add(mul(base, 2), seg));
    }
}

pattern NEST {
    let lo = const 0 : bits<64>;
    let hi = const 0 : bits<64>;
    static for row in ROWS {
        static for col in 0 .. 4 {
            let e = const add(mul(row, 16), col) : bits<8>;
            let lo = vec_insert(lo, e, add(mul(row, 4), col));
        }
        expand upper(inout hi, row);
    }
    write reg X0 <- lo : bits<64>;
    write reg X1 <- hi : bits<64>;
    finish fallthrough;
}
"##;

fn compile(rows: &str) -> &'static architectura_lang::CompiledUnit {
    let text = SOURCE.replace("ROWS", rows);
    Box::leak(Box::new(
        architectura_lang::compile("outer-lane.asem", &text)
            .unwrap_or_else(|d| panic!("must compile:\n{}", d.render())),
    ))
}

fn run(program: &SemProgramRef<'static>) -> (BitVector, BitVector) {
    let mut env = ConcreteEnvironment::new();
    let mut state = NoState;
    let result = execute_sem_program(
        &mut env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &TestInsn,
            entry: &SemEntry::native("NEST"),
        },
    );
    assert!(
        matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        result.completion
    );
    (
        env.register(reg(0)).unwrap().clone(),
        env.register(reg(1)).unwrap().clone(),
    )
}

fn contains_outer_lane(ops: &[MicroOpRef<'_>]) -> bool {
    fn imm(expr: &ImmExprRef<'_>) -> bool {
        match expr {
            ImmExprRef::OuterLane(_) => true,
            ImmExprRef::Add(a, b) | ImmExprRef::Mul(a, b) => imm(a) || imm(b),
            _ => false,
        }
    }
    ops.iter().any(|op| match op {
        MicroOpRef::Unroll { body, .. } => contains_outer_lane(body),
        MicroOpRef::Const { val, .. } => imm(val),
        MicroOpRef::VInsert { lane, .. } => imm(lane),
        _ => false,
    })
}

#[test]
fn nested_range_loops_match_compile_time_expansion() {
    let runtime = compile("0 .. 2");
    let expanded = compile("{0 .. 2}");
    let program = runtime.programs[0].program.as_program();
    assert!(contains_outer_lane(program.ops));
    assert!(!contains_outer_lane(
        expanded.programs[0].program.as_program().ops
    ));

    let expected = (
        BitVector::from_u64(0x1312_1110_0302_0100, 64).unwrap(),
        BitVector::from_u64(0x2120_0100, 64).unwrap(),
    );
    assert_eq!(run(&program), expected);
    assert_eq!(run(&expanded.programs[0].program.as_program()), expected);

    program
        .verify_for_insn(&TestInsn, &SemEntry::native("NEST"))
        .unwrap();

    // Rust and `.asemc` carry the leaf; the package round-trips and re-verifies.
    let rust =
        architectura_lang::compile_to_rust("outer-lane.asem", &SOURCE.replace("ROWS", "0 .. 2"))
            .unwrap();
    assert!(rust.contains("OuterLane(1)"), "{rust}");
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(runtime));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    loaded[0]
        .program
        .verify_for_insn(&TestInsn, &SemEntry::native("NEST"))
        .unwrap();

    let naming = architectura_lang::schematic::Naming::for_unit(runtime);
    assert!(
        architectura_lang::schematic::schematic(runtime, &runtime.programs[0], &naming)
            .contains("i.outer1")
    );
}

#[test]
fn cursor_resolves_outer_lanes_like_the_interpreter() {
    let unit = compile("0 .. 2");
    let program: &'static SemProgramRef<'static> =
        Box::leak(Box::new(unit.programs[0].program.as_program()));
    let (lo, hi) = run(program);
    let mut env = ConcreteEnvironment::new();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let mut ctx = LiftCtx {
        emitter: &mut emitter,
        arch: &ARM64_MANIFEST,
        mode: A64,
        profile: profile_of(A64).unwrap(),
        insn_va: 0x1000,
        next_va: 0x1004,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let entry = SemEntry::native("NEST");
    let mut cursor = ProgramCursor::new(
        program,
        &mut ctx,
        &TestInsn,
        &entry,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let control = match cursor.advance(&mut emitter, None, &mut NoState).unwrap() {
        CursorStep::Complete(control) => control,
        CursorStep::Opaque(_) => panic!("no opaque operations"),
    };
    let execution = emitter.finish_vm(Ok(control));
    assert!(execution.completion.is_ok(), "{:?}", execution.completion);
    assert_eq!(env.register(reg(0)), Some(&lo));
    assert_eq!(env.register(reg(1)), Some(&hi));
}

#[test]
fn verifier_rejects_outer_lane_without_enclosing_loop() {
    static BODY: [MicroOpRef<'static>; 1] = [MicroOpRef::Const {
        dst: 0,
        val: ImmExprRef::OuterLane(1),
        w: ImmExprRef::Lit(8),
    }];
    static OPS: [MicroOpRef<'static>; 1] = [MicroOpRef::Unroll {
        count: ImmExprRef::Lit(2),
        body: &BODY,
    }];
    let program = SemProgramRef::new(1, &OPS);
    let error = program.verify().expect_err("one loop has no outer lane");
    assert!(
        error.contains(|kind| matches!(
            kind,
            VerifyErrorKind::OuterLaneOutOfScope {
                depth: 1,
                enclosing_loops: 1
            }
        )),
        "{error:?}"
    );

    static NESTED: [MicroOpRef<'static>; 1] = [MicroOpRef::Unroll {
        count: ImmExprRef::Lit(3),
        body: &OPS,
    }];
    SemProgramRef::new(1, &NESTED)
        .verify()
        .expect("two loops give OuterLane(1) a lane");
}
