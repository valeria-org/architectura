//! Nested numeric `static for` lowering with one faithfully scoped VM lane.

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef};
use architectura_core::BinOp;

const GFNI_SHAPED: &str = r#"
language asem 1.0;
module test.nested_static_for;

pattern affine_shape {
    let result = const 0 : bits<128>;
    static for byte in 0 .. 16 {
        let value = vec_extract(result, byte) : bits<8>;
        static for bit in 0 .. 8 {
            let shift = const bit : bits<8>;
            let value = binop xor(value, shift) : bits<8>;
        }
        let result = vec_insert(result, value, byte);
    }
    finish fallthrough;
}
"#;

#[test]
fn nested_loops_lower_with_exact_lane_scopes_and_implicit_slots() {
    let unit =
        architectura_lang::compile("nested.asem", GFNI_SHAPED).unwrap_or_else(|diagnostics| {
            panic!("nested loops must compile:\n{}", diagnostics.render())
        });
    let program = &unit.programs[0].program;

    // Nested loop support must not perturb historical first-use allocation.
    assert_eq!(program.slot_count(), 3);
    let ops = program.ops();
    assert!(matches!(
        ops,
        [
            MicroOpRef::Const {
                dst: 0,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(128),
            },
            MicroOpRef::Unroll {
                count: ImmExprRef::Lit(16),
                body,
            },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ] if matches!(
            *body,
            [
                MicroOpRef::VExtract {
                    dst: 1,
                    vec: 0,
                    lane: ImmExprRef::Lane,
                    elem_bits: ImmExprRef::Lit(8),
                },
                MicroOpRef::Unroll {
                    count: ImmExprRef::Lit(8),
                    body: inner,
                },
                MicroOpRef::VInsert {
                    dst: 0,
                    vec: 0,
                    elem: 1,
                    lane: ImmExprRef::Lane,
                },
            ] if matches!(
                *inner,
                [
                    MicroOpRef::Const {
                        dst: 2,
                        val: ImmExprRef::Lane,
                        w: ImmExprRef::Lit(8),
                    },
                    MicroOpRef::BinOp {
                        dst: 1,
                        op: BinOp::Xor,
                        a: 1,
                        b: 2,
                        w: ImmExprRef::Lit(8),
                    },
                ]
            )
        )
    ));
}

#[test]
fn three_levels_restore_each_enclosing_lane() {
    let source = r#"
language asem 1.0;
module test.triple_static_for;
pattern inverse_shape {
    static for byte in 0 .. 16 {
        static for exponent in 0 .. 8 {
            static for product in 0 .. 8 {
                let product_lane = const product : bits<8>;
            }
            let exponent_lane = const exponent : bits<8>;
        }
        let byte_lane = const byte : bits<8>;
    }
    finish fallthrough;
}
"#;
    let unit = architectura_lang::compile("triple.asem", source).unwrap_or_else(|diagnostics| {
        panic!("triple nesting must compile:\n{}", diagnostics.render())
    });
    let outer = match unit.programs[0].program.ops()[0] {
        MicroOpRef::Unroll { body, .. } => body,
        ref other => panic!("expected outer unroll, got {other:?}"),
    };
    let middle = match outer[0] {
        MicroOpRef::Unroll { body, .. } => body,
        ref other => panic!("expected middle unroll, got {other:?}"),
    };
    let inner = match middle[0] {
        MicroOpRef::Unroll { body, .. } => body,
        ref other => panic!("expected inner unroll, got {other:?}"),
    };
    assert!(matches!(
        inner[0],
        MicroOpRef::Const {
            val: ImmExprRef::Lane,
            ..
        }
    ));
    assert!(matches!(
        middle[1],
        MicroOpRef::Const {
            val: ImmExprRef::Lane,
            ..
        }
    ));
    assert!(matches!(
        outer[1],
        MicroOpRef::Const {
            val: ImmExprRef::Lane,
            ..
        }
    ));
}

/// An outer loop's variable read inside a nested loop is that outer loop's
/// current lane (not the inner one's): every inner iteration of row `byte`
/// sees `byte`, and the inner variable still steps through its own range.
#[test]
fn direct_outer_index_use_inside_inner_loop_reads_the_outer_lane() {
    use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST};
    use architectura::reference::{
        execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
        ReferenceEmitterConfig, ReferenceProgramInput,
    };
    use architectura_core::{
        BinaryMode, FlowClass, InsnView, NoState, OperandView, RegisterDesc, SemEntry,
    };

    struct NoOperands;
    impl InsnView for NoOperands {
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

    const SOURCE: &str = r#"
language asem 1.0;
module test.outer_index_static_for;
register X0 = physical 0 arch 1;
pattern outer_index {
    let acc = const 0 : bits<64>;
    static for byte in 0 .. 8 {
        static for bit in 0 .. 8 {
            let value = const add(mul(byte, 16), bit) : bits<8>;
            let acc = vec_insert(acc, value, byte);
        }
    }
    write reg X0 <- acc : bits<64>;
    finish fallthrough;
}
"#;
    // The reference executor takes a `'static` program.
    static UNIT: std::sync::LazyLock<architectura_lang::CompiledUnit> =
        std::sync::LazyLock::new(|| {
            architectura_lang::compile("outer-index.asem", SOURCE)
                .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()))
        });
    let unit = &*UNIT;
    let program = unit.programs[0].program.as_program();
    let entry = SemEntry::native("outer_index");
    program.verify_for_insn(&NoOperands, &entry).unwrap();

    let mut env = ConcreteEnvironment::new();
    let mut state = NoState;
    let result = execute_sem_program(
        &mut env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: &program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &NoOperands,
            entry: &entry,
        },
    );
    assert!(
        matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        result.completion
    );
    // Lane `byte` keeps the last inner iteration's value, `byte * 16 + 7`.
    assert_eq!(
        env.register(RegisterDesc::physical(0, regmap::ARCH, 64)),
        Some(&BitVector::from_u64(0x7767_5747_3727_1707, 64).unwrap())
    );
}
