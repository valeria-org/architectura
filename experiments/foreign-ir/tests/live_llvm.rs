#![cfg(feature = "live-llvm")]

#[path = "../src/live_llvm/fixtures.rs"]
mod fixtures;

use bitwright::{
    transform::{self, ir::Ty, Config, Mismatch, Shown, Verdict},
    Context,
};
use fixtures::{Module, PAIRS};
use foreign_ir::{
    live_llvm::{refine, Function, Profile, Witness},
    Budget, Limits, Stop, Work,
};

fn compare(source: &str, target: &str) -> Result<Option<Witness>, Stop> {
    let source = Module::new(source);
    let target = Module::new(target);
    let mut budget = Budget {
        limits: Limits {
            steps: 1024,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled: &mut |_| false,
    };
    refine(
        &source.borrow()?,
        &target.borrow()?,
        &mut Context::new(),
        &mut budget,
        &mut Profile::default(),
    )
}

fn replay(src: &Module, tgt: &Module, witness: &Witness) -> Result<(), Stop> {
    let mut budget = Budget {
        limits: Limits {
            solver_slices: 0,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled: &mut |_| false,
    };
    witness.replay(
        &src.borrow()?,
        &tgt.borrow()?,
        &mut Context::new(),
        &mut budget,
        &mut Profile::default(),
    )
}

#[test]
fn rejected_witnesses_are_inconclusive() {
    let src = Module::new(PAIRS[0].target);
    let tgt = Module::new(PAIRS[0].source);
    for inputs in [vec![], vec![0], vec![256]] {
        let witness = Witness {
            inputs,
            target_choices: vec![],
            reason: Mismatch::TargetPoison,
        };
        assert_eq!(replay(&src, &tgt, &witness), Err(Stop::BadWitness));
    }
}

#[test]
fn both_directions_match_transform_validate() {
    for pair in PAIRS {
        for (src, tgt, expected) in [
            (pair.source, pair.target, None),
            (pair.target, pair.source, pair.reverse),
        ] {
            let native = compare(src, tgt).unwrap();
            let src = Module::new(src);
            let tgt = Module::new(tgt);
            let reports =
                transform::validate(&src.render(), Some(&tgt.render()), &Config::default())
                    .unwrap();
            assert_eq!(reports.len(), 1);
            let oracle = match reports[0].verdict() {
                Verdict::Valid => None,
                Verdict::Invalid(w) => {
                    let bits = |ty: Ty, v: &Shown| match v {
                        Shown::Value(n) => {
                            assert_eq!(ty, Ty::Int(n.width().bits()));
                            n.to_u64().unwrap()
                        }
                        Shown::Poison => panic!("expected a concrete noundef or frozen value"),
                    };
                    let inputs = w.inputs.iter().map(|(_, ty, v)| bits(*ty, v)).collect();
                    // The freeze fixture has two unconditional target choices.
                    let target_choices = if pair.name == "freeze" {
                        ["%a", "%b"]
                            .into_iter()
                            .map(|name| {
                                let (_, ty, v) =
                                    w.target.iter().find(|(n, _, _)| n == name).unwrap();
                                bits(*ty, v)
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let witness = Witness {
                        inputs,
                        target_choices,
                        reason: w.mismatch,
                    };
                    replay(&src, &tgt, &witness).unwrap();
                    Some(w.mismatch)
                }
                other => panic!("{}: {other:?}", pair.name),
            };
            assert_eq!(oracle, expected, "{}", pair.name);
            assert_eq!(native.as_ref().map(|w| w.reason), expected, "{}", pair.name);
            if let Some(w) = native {
                match pair.name {
                    "division" => assert_eq!(w.inputs, [0]),
                    "signed" => assert_eq!(w.inputs, [128]),
                    "shift" | "branch" => assert!(w.inputs[0] >= 8),
                    "freeze" => assert_ne!(w.target_choices[0], w.target_choices[1]),
                    _ => unreachable!(),
                }
            }
        }
    }
}

#[test]
fn signed_overflow_poison_divisor_and_unobserved_ub() {
    let zero = "define i8 @f(i8 noundef %x) { ret i8 0 }";
    let div = "define i8 @f(i8 noundef %x) { %d = sdiv i8 %x, -1 ret i8 0 }";
    let w = compare(zero, div).unwrap().unwrap();
    assert_eq!(w.reason, Mismatch::TargetUb);
    assert_eq!(w.inputs, [128]);
    assert_eq!(compare(div, zero), Ok(None));
    let bad = "define i8 @f(i8 noundef %x) { %d = udiv i8 %x, poison ret i8 0 }";
    assert_eq!(
        compare(zero, bad).unwrap().unwrap().reason,
        Mismatch::TargetUb
    );
    let poison = "define i8 @f(i8 noundef %x) { ret i8 poison }";
    assert_eq!(
        compare(poison, bad).unwrap().unwrap().reason,
        Mismatch::TargetUb
    );
}

#[test]
fn non_byte_shifts_and_definite_value_mismatch() {
    let negative = "define i5 @f(i5 noundef %x) { %r = ashr i5 %x, 4 ret i5 %r }";
    let logical = "define i5 @f(i5 noundef %x) { %r = lshr i5 %x, 4 ret i5 %r }";
    let w = compare(negative, logical).unwrap().unwrap();
    assert_eq!(w.reason, Mismatch::Value);
    assert!(w.inputs[0] >= 16);
    let changed = PAIRS[2].source.replace("42", "41");
    assert!(compare(PAIRS[2].target, &changed).unwrap().unwrap().inputs[0] >= 128);
}

#[test]
fn source_choices_are_existential_and_result_uses_correlate() {
    let any = "define i1 @f() { %a = freeze i1 undef ret i1 %a }";
    let fixed = "define i1 @f() { ret i1 false }";
    assert_eq!(compare(any, any), Ok(None));
    assert_eq!(compare(any, fixed), Ok(None));
    assert_eq!(compare(fixed, any).unwrap().unwrap().target_choices, [1]);
    let wide = "define i64 @f() { %a = freeze i64 poison ret i64 %a }";
    assert_eq!(compare(wide, wide), Err(Stop::Search));
}

#[test]
fn unsupported_contracts_and_incomplete_verification_never_pass() {
    for ir in [
        "define i8 @f(i8 %x) { ret i8 %x }",
        "define noundef i8 @f(i8 noundef %x) { ret i8 %x }",
        "define i8 @f(i8 noundef %x) { %a = add nsw i8 %x, 1 ret i8 %a }",
        "define i8 @f(i8 noundef %x) { %a = shl nuw i8 %x, 1 ret i8 %a }",
        "define i8 @f(i8 noundef %x) { %a = lshr exact i8 %x, 1 ret i8 %a }",
        "define i1 @f(i8 noundef %x) { %a = icmp samesign ult i8 %x, 1 ret i1 %a }",
        "define i8 @f() { ret i8 undef }",
        "define i8 @f() { %p = alloca i8 ret i8 1 }",
        "declare void @effect() define i8 @f() { call void @effect() ret i8 1 }",
        "define i8 @f() { br label %loop loop: br label %loop }",
        "define i65 @f() { ret i65 0 }",
        "define i8 @f() { ret i8 1, !foo !0 } !0 = !{i32 0}",
        // Missing PHI predecessor. Syntactically valid but LLVM verification fails.
        "define i8 @f(i1 noundef %c) { entry: br i1 %c, label %a, label %b a: br label %b b: %x = phi i8 [1, %a] ret i8 %x }",
    ] {
        assert_eq!(compare(ir, ir), Err(Stop::Unsupported), "{ir}");
    }
}

#[test]
fn live_guest_void_abi_is_rejected() {
    use architectura::llvm::LlvmEmitter;
    use llvm_sys::core::*;
    let emitter = LlvmEmitter::new("guest", "f").unwrap();
    // SAFETY: terminate the emitter's empty entry before borrowing the
    // function. No mutation during the visitor's lifetime.
    unsafe {
        let f = emitter.function();
        let builder = LLVMCreateBuilderInContext(LLVMGetTypeContext(LLVMTypeOf(f)));
        LLVMPositionBuilderAtEnd(builder, LLVMGetEntryBasicBlock(f));
        LLVMBuildRetVoid(builder);
        LLVMDisposeBuilder(builder);
        assert!(matches!(
            Function::borrow(&emitter, f),
            Err(Stop::Unsupported)
        ));
    }
}

#[test]
fn cancellation_and_budget_stops_are_inconclusive() {
    let fixture = Module::new(PAIRS[2].source);
    let f = fixture.borrow().unwrap();
    for (limits, expected) in [
        (
            Limits {
                steps: 4,
                ..Limits::default()
            },
            Stop::Steps,
        ),
        (
            Limits {
                solver_slices: 0,
                ..Limits::default()
            },
            Stop::Search,
        ),
        (
            Limits {
                expressions: 1,
                ..Limits::default()
            },
            Stop::Expressions,
        ),
        (Limits::default(), Stop::Cancelled),
    ] {
        let mut b = Budget {
            limits,
            work: Work::default(),
            cancelled: &mut |w| w.questions > 0,
        };
        let mut p = Profile::default();
        assert_eq!(
            refine(&f, &f, &mut Context::new(), &mut b, &mut p),
            Err(expected)
        );
    }
}

#[test]
fn a_solver_circuit_limit_keeps_the_stop_reason_and_node_count() {
    let source = Module::new(PAIRS[0].source);
    let target = Module::new(PAIRS[0].target);
    let mut budget = Budget {
        limits: Limits {
            circuit_nodes: 1,
            ..Limits::default()
        },
        work: Work::default(),
        cancelled: &mut |_| false,
    };
    let result = refine(
        &source.borrow().unwrap(),
        &target.borrow().unwrap(),
        &mut Context::new(),
        &mut budget,
        &mut Profile::default(),
    );
    assert_eq!(result, Err(Stop::Circuit));
    assert_eq!(budget.work.questions, 1);
    // Bitwright may refuse the next gate before allocating it.
    assert!(budget.work.circuit_nodes > 0);
}

#[test]
fn live_builder_handles_can_yield_and_resume_without_text() {
    use architectura::llvm::LlvmEmitter;
    use llvm_sys::core::*;

    let owner = LlvmEmitter::new("integers", "guest").unwrap();
    // SAFETY: build two complete scalar functions in the emitter's context.
    // Finish all writes and dispose the builder before borrowing either one.
    let (a, b) = unsafe {
        let module = LLVMGetGlobalParent(owner.function());
        let context = LLVMGetModuleContext(module);
        let builder = LLVMCreateBuilderInContext(context);
        let byte = LLVMInt8TypeInContext(context);
        let mut params = [byte];
        let ty = LLVMFunctionType(byte, params.as_mut_ptr(), 1, 0);
        let kind = LLVMGetEnumAttributeKindForName(c"noundef".as_ptr(), 7);
        let attr = LLVMCreateEnumAttribute(context, kind, 0);
        let make = |name: &std::ffi::CStr, count| {
            let f = LLVMAddFunction(module, name.as_ptr(), ty);
            LLVMAddAttributeAtIndex(f, 1, attr);
            LLVMPositionBuilderAtEnd(
                builder,
                LLVMAppendBasicBlockInContext(context, f, c"entry".as_ptr()),
            );
            let mut x = LLVMGetParam(f, 0);
            for _ in 0..count {
                x = LLVMBuildXor(builder, x, LLVMConstInt(byte, 42, 0), c"".as_ptr());
            }
            LLVMBuildRet(builder, x);
            f
        };
        let a = make(c"chain", 18);
        let b = make(c"identity", 0);
        LLVMDisposeBuilder(builder);
        (
            Function::borrow(&owner, a).unwrap(),
            Function::borrow(&owner, b).unwrap(),
        )
    };
    let mut budget = Budget {
        limits: Limits::default(),
        work: Work::default(),
        cancelled: &mut |_| false,
    };
    let mut p = Profile::default();
    assert_eq!(
        refine(&a, &b, &mut Context::new(), &mut budget, &mut p),
        Ok(None)
    );
    assert_eq!(budget.work.visits, 2);
    assert!(p.calls > 0);
}

#[test]
fn an_interrupted_proof_keeps_its_cost() {
    let source = Module::new(PAIRS[0].source);
    let target = Module::new(PAIRS[0].target);
    let mut budget = Budget {
        limits: Limits::default(),
        work: Work::default(),
        cancelled: &mut |work| {
            if work.questions == 0 {
                return false;
            }
            // Make the interrupted interval observable even on coarse clocks.
            // There is no performance threshold.
            std::thread::sleep(std::time::Duration::from_millis(2));
            true
        },
    };
    let mut p = Profile::default();
    let result = refine(
        &source.borrow().unwrap(),
        &target.borrow().unwrap(),
        &mut Context::new(),
        &mut budget,
        &mut p,
    );
    assert_eq!(result, Err(Stop::Cancelled));
    assert!(!p.proof.is_zero());
}
