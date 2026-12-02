use super::*;

#[test]
fn persistent_choice_same_key_reuses_one_value() {
    for (index, scope) in [
        ChoiceScope::ExecutionSession,
        ChoiceScope::MachineProfile,
        ChoiceScope::ExternallySupplied,
    ]
    .into_iter()
    .enumerate()
    {
        let mut emitter = LlvmEmitter::new_with_choice_bindings(
            "choice_same",
            "same_key",
            shared_choice_bindings(0x5000 + index as u128 * 0x10),
        )
        .expect("valid LLVM names");
        let request = correlated_choice(scope, 7, ChoiceDomain::Any);
        let first = emitter.choice(request);
        let second = emitter.choice(request);
        assert_eq!(first, second, "scope {scope:?} did not correlate its key");
        unsafe {
            LLVMBuildRetVoid(emitter.builder);
        }
        unsafe { emitter.verify_module() }.unwrap();
        let ir = emitter.to_string();
        assert_eq!(ir.matches("external constant i8").count(), 1, "{ir}");
        assert_eq!(
            ir.matches("load i8, ptr @archsem.choice").count(),
            1,
            "{ir}"
        );
    }
}

#[test]
fn default_constructor_rejects_persistent_choice_scopes_before_mutation() {
    let mut emitter = LlvmEmitter::new("choice_isolated", "isolated").unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        emitter.choice(correlated_choice(
            ChoiceScope::ExecutionSession,
            7,
            ChoiceDomain::Any,
        ));
    }));
    assert!(result.is_err());
    let ir = emitter.to_string();
    assert!(!ir.contains("arch.choice"), "{ir}");
    assert!(!ir.contains("archsem.choice"), "{ir}");
}

#[test]
fn shared_persistent_choices_rematerialize_from_identical_external_symbols() {
    let bindings = shared_choice_bindings(0x1234_0000_0000_0000_0000_0000_0000_0000);
    let mut first = LlvmEmitter::new_with_choice_bindings(
        "choice_shared_first",
        "shared_first",
        bindings.clone(),
    )
    .expect("valid LLVM names");
    let mut second = LlvmEmitter::new_with_choice_bindings(
        "choice_shared_second",
        "shared_second",
        bindings.clone(),
    )
    .expect("valid LLVM names");

    let mut symbols = Vec::new();
    for (index, scope) in [
        ChoiceScope::ExecutionSession,
        ChoiceScope::MachineProfile,
        ChoiceScope::ExternallySupplied,
    ]
    .into_iter()
    .enumerate()
    {
        let request = correlated_choice(scope, 0x40 + index as u64, ChoiceDomain::Any);
        let first_value = first.choice(request);
        let second_value = second.choice(request);
        assert_eq!(
            unsafe { LLVMGetInstructionParent(first_value) },
            first.prologue
        );
        assert_eq!(
            unsafe { LLVMGetInstructionParent(second_value) },
            second.prologue
        );
        symbols.push(choice_binding_symbol(bindings.bind(request).unwrap()));
    }
    unsafe {
        LLVMBuildRetVoid(first.builder);
        LLVMBuildRetVoid(second.builder);
        first.verify_module().unwrap();
        second.verify_module().unwrap();
    }

    let first_ir = first.to_string();
    let second_ir = second.to_string();
    for symbol in symbols {
        let declaration = format!("@{symbol} = external constant i8");
        let load = format!("load i8, ptr @{symbol}");
        assert!(first_ir.contains(&declaration), "{first_ir}");
        assert!(second_ir.contains(&declaration), "{second_ir}");
        assert!(first_ir.contains(&load), "{first_ir}");
        assert!(second_ir.contains(&load), "{second_ir}");
    }
    assert!(!first_ir.contains("freeze i8 undef"), "{first_ir}");
    assert!(!second_ir.contains("freeze i8 undef"), "{second_ir}");
}

#[test]
fn explicit_binding_namespaces_separate_llvm_symbols() {
    let first_bindings = shared_choice_bindings(0x1000);
    let second_bindings = shared_choice_bindings(0x2000);
    let request = correlated_choice(ChoiceScope::ExecutionSession, 7, ChoiceDomain::Any);
    let first_symbol = choice_binding_symbol(first_bindings.bind(request).unwrap());
    let second_symbol = choice_binding_symbol(second_bindings.bind(request).unwrap());
    assert_ne!(first_symbol, second_symbol);

    let mut first = LlvmEmitter::new_with_choice_bindings(
        "choice_namespace_first",
        "namespace_first",
        first_bindings,
    )
    .unwrap();
    let mut second = LlvmEmitter::new_with_choice_bindings(
        "choice_namespace_second",
        "namespace_second",
        second_bindings,
    )
    .unwrap();
    first.choice(request);
    second.choice(request);
    unsafe {
        LLVMBuildRetVoid(first.builder);
        LLVMBuildRetVoid(second.builder);
    }
    let first_ir = first.to_string();
    let second_ir = second.to_string();
    assert!(first_ir.contains(&first_symbol), "{first_ir}");
    assert!(!first_ir.contains(&second_symbol), "{first_ir}");
    assert!(second_ir.contains(&second_symbol), "{second_ir}");
    assert!(!second_ir.contains(&first_symbol), "{second_ir}");
}

#[test]
fn shared_binding_registry_rejects_incompatible_requests_across_llvm_emitters() {
    static KNOWN_ZERO: &[u64] = &[1];

    let bindings = shared_choice_bindings(0x3000);
    let mut first = LlvmEmitter::new_with_choice_bindings(
        "choice_conflict_first",
        "conflict_first",
        bindings.clone(),
    )
    .unwrap();
    let mut second = LlvmEmitter::new_with_choice_bindings(
        "choice_conflict_second",
        "conflict_second",
        bindings,
    )
    .unwrap();
    first.choice(correlated_choice(
        ChoiceScope::MachineProfile,
        9,
        ChoiceDomain::Any,
    ));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        second.choice(correlated_choice(
            ChoiceScope::MachineProfile,
            9,
            ChoiceDomain::Masked {
                known_zero: KNOWN_ZERO,
                known_one: &[],
            },
        ));
    }));
    assert!(result.is_err());
    assert!(!second.to_string().contains("archsem.choice.s"));
}

#[test]
fn persistent_choice_different_keys_materialize_distinct_values() {
    let mut emitter = LlvmEmitter::new_with_choice_bindings(
        "choice_different",
        "different_keys",
        shared_choice_bindings(0x6000),
    )
    .expect("valid LLVM names");
    let first = emitter.choice(correlated_choice(
        ChoiceScope::ExecutionSession,
        7,
        ChoiceDomain::Any,
    ));
    let second = emitter.choice(correlated_choice(
        ChoiceScope::ExecutionSession,
        8,
        ChoiceDomain::Any,
    ));
    assert_ne!(first, second);
    unsafe {
        LLVMBuildRetVoid(emitter.builder);
    }
    unsafe { emitter.verify_module() }.unwrap();
    let ir = emitter.to_string();
    assert_eq!(ir.matches("external constant i8").count(), 2, "{ir}");
    assert_eq!(
        ir.matches("load i8, ptr @archsem.choice").count(),
        2,
        "{ir}"
    );
}

#[test]
fn persistent_choice_predeclare_propagates_binding_error_without_ir_mutation() {
    static KNOWN_ZERO: &[u64] = &[0x80];

    let bindings = shared_choice_bindings(0x10_000);
    let existing = correlated_choice(ChoiceScope::MachineProfile, 0x91, ChoiceDomain::Any);
    let identity = bindings.bind(existing).unwrap();
    let requested = correlated_choice(
        ChoiceScope::MachineProfile,
        0x91,
        ChoiceDomain::Masked {
            known_zero: KNOWN_ZERO,
            known_one: &[],
        },
    );
    let mut emitter =
        LlvmEmitter::new_with_choice_bindings("choice_preflight", "binding_error", bindings)
            .expect("valid LLVM names");
    let before = emitter.to_string();

    let error = emitter
        .predeclare_persistent_choices(&[requested])
        .unwrap_err();
    assert_eq!(
        error,
        ChoiceBindingError::IncompatibleRequest {
            identity,
            existing: Box::new(existing),
            requested: Box::new(requested),
        }
    );
    assert_eq!(emitter.to_string(), before);
}

#[test]
fn persistent_choice_preserves_every_domain_constraint() {
    static KNOWN_ZERO: &[u64] = &[0x80];
    static KNOWN_ONE: &[u64] = &[0x01];
    static RANGE_MIN: &[u64] = &[3];
    static RANGE_MAX: &[u64] = &[9];
    static FINITE_ZERO: &[u64] = &[0x12];
    static FINITE_ONE: &[u64] = &[0x34];
    static FINITE: &[architectura_core::ChoiceAlternative] = &[
        architectura_core::ChoiceAlternative::new(FINITE_ZERO),
        architectura_core::ChoiceAlternative::new(FINITE_ONE),
    ];

    let mut emitter = LlvmEmitter::new_with_choice_bindings(
        "choice_domains",
        "domains",
        shared_choice_bindings(0x7000),
    )
    .expect("valid LLVM names");
    let domains = [
        ChoiceDomain::Any,
        ChoiceDomain::Masked {
            known_zero: KNOWN_ZERO,
            known_one: KNOWN_ONE,
        },
        ChoiceDomain::UnsignedRange {
            min: RANGE_MIN,
            max: RANGE_MAX,
        },
        ChoiceDomain::Finite(FINITE),
    ];
    for (key, domain) in domains.into_iter().enumerate() {
        let value = emitter.choice(correlated_choice(
            ChoiceScope::MachineProfile,
            key as u64,
            domain,
        ));
        assert_eq!(unsafe { LLVMGetInstructionParent(value) }, emitter.prologue);
    }
    unsafe {
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }

    let ir = emitter.to_string();
    assert!(
        ir.contains("and i8"),
        "masked zero constraint missing:\n{ir}"
    );
    assert!(ir.contains("or i8"), "masked one constraint missing:\n{ir}");
    assert!(ir.contains("urem i8"), "range constraint missing:\n{ir}");
    assert!(ir.contains("add i8"), "range offset missing:\n{ir}");
    assert!(ir.contains("urem i8"), "finite selector missing:\n{ir}");
    assert!(
        ir.contains("select i1"),
        "finite alternatives missing:\n{ir}"
    );
}

#[test]
fn instruction_choice_cache_stays_local_and_resets() {
    let mut emitter =
        LlvmEmitter::new("choice_instruction", "instruction_cache").expect("valid LLVM names");
    let request = correlated_choice(ChoiceScope::InstructionExecution, 11, ChoiceDomain::Any);
    emitter.begin_instruction();
    let first = emitter.choice(request);
    assert_eq!(emitter.choice(request), first);
    emitter.set_mnemonic("metadata-only");
    assert_eq!(emitter.choice(request), first);
    emitter.begin_instruction();
    assert_ne!(emitter.choice(request), first);
    unsafe {
        LLVMBuildRetVoid(emitter.builder);
    }
    unsafe { emitter.verify_module() }.unwrap();
    assert_eq!(emitter.to_string().matches("freeze i8 undef").count(), 2);
}

#[test]
fn grouped_body_choice_is_predeclared_in_dominating_root() {
    let mut emitter =
        LlvmEmitter::new("choice_group", "group_predeclare").expect("valid LLVM names");
    let request = correlated_choice(ChoiceScope::InstructionExecution, 0x71, ChoiceDomain::Any);
    let id = InstructionExecutionGroupId::new(9);
    emitter.enter_instruction_execution(InstructionExecutionGroup::new(
        id,
        InstructionExecutionRole::Root,
    ));
    emitter.predeclare_instruction_execution_choices(&[request]);
    let root_value = emitter.choice(request);

    unsafe {
        let body =
            LLVMAppendBasicBlockInContext(emitter.ctx, emitter.func, c"repeat.body".as_ptr());
        LLVMBuildBr(emitter.builder, body);
        LLVMPositionBuilderAtEnd(emitter.builder, body);
        emitter.enter_instruction_execution(InstructionExecutionGroup::new(
            id,
            InstructionExecutionRole::RepeatBody,
        ));
        let body_value = emitter.choice(request);
        assert_eq!(body_value, root_value);
        let one = emitter.imm(1, 8);
        let _ = emitter.binop(BinOp::Add, body_value, one, 8);
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }
    assert_eq!(emitter.to_string().matches("freeze i8 undef").count(), 1);
}

#[test]
fn register_ssa_replay_hoists_grouped_body_choice_to_nonminimal_root() {
    let function = grouped_repeat_choice_function();
    let mut emitter =
        LlvmEmitter::new("archsem_grouped_ssa", "grouped_repeat").expect("valid LLVM names");
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();

    let ir = emitter.to_string();
    assert_eq!(
        ir.matches("freeze i8 undef").count(),
        1,
        "one instruction execution must materialize one correlated choice:\n{ir}"
    );
    let root = ir
        .find("bb2_0x5000:")
        .expect("nonminimal logical root block must be present");
    let choice = ir.find("freeze i8 undef").expect("hoisted choice value");
    assert!(
        root < choice,
        "the body-only choice must be defined in the dominating root block:\n{ir}"
    );
}

#[test]
fn grouped_root_invalidates_static_repeat_continuation() {
    let mut emitter = LlvmEmitter::new("repeat_epoch", "repeat_epoch").expect("valid LLVM names");
    let parent = repeat_parent_site("llvm.repeat.parent");
    emitter.arm_repeat_instruction_execution(parent.as_ref());
    assert!(emitter.can_continue_repeat_instruction_execution(parent.as_ref()));
    emitter.enter_instruction_execution(InstructionExecutionGroup::new(
        InstructionExecutionGroupId::new(10),
        InstructionExecutionRole::Root,
    ));
    assert!(!emitter.can_continue_repeat_instruction_execution(parent.as_ref()));
}

#[test]
fn mnemonic_less_fragment_replay_delimits_instruction_choices() {
    let (fragment, first, repeated) = mnemonic_less_instruction_choice_fragment();
    let mut emitter =
        LlvmEmitter::new("choice_fragment", "mnemonic_less_replay").expect("valid LLVM names");

    let first_instruction = fragment
        .replay_with_values(&mut emitter)
        .expect("first neutral fragment replays");
    let first_value = first_instruction.value(first).unwrap();
    assert_eq!(
        first_value,
        first_instruction.value(repeated).unwrap(),
        "one instruction's correlated observations must share one LLVM value"
    );

    let second_instruction = fragment
        .replay_with_values(&mut emitter)
        .expect("second neutral fragment replays");
    let second_value = second_instruction.value(first).unwrap();
    assert_eq!(
        second_value,
        second_instruction.value(repeated).unwrap(),
        "correlation must also hold inside the second instruction"
    );
    assert_ne!(
        first_value, second_value,
        "mnemonic-less fragments must still establish distinct instruction executions"
    );

    unsafe {
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }
    assert_eq!(
        emitter.to_string().matches("freeze i8 undef").count(),
        2,
        "each fragment must materialize exactly one correlated choice source"
    );
}

#[test]
fn instruction_choice_key_rejects_incompatible_request_without_mutation() {
    static KNOWN_ZERO: &[u64] = &[1];

    let mut emitter = LlvmEmitter::new("choice_instruction_conflict", "instruction_conflict")
        .expect("valid LLVM names");
    emitter.choice(correlated_choice(
        ChoiceScope::InstructionExecution,
        12,
        ChoiceDomain::Any,
    ));
    let before = emitter.to_string();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        emitter.choice(correlated_choice(
            ChoiceScope::InstructionExecution,
            12,
            ChoiceDomain::Masked {
                known_zero: KNOWN_ZERO,
                known_one: &[],
            },
        ));
    }));
    assert!(result.is_err());
    assert_eq!(emitter.to_string(), before);
    unsafe {
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }
}

#[test]
fn persistent_choice_dominates_sibling_blocks_and_join() {
    static KNOWN_ZERO: &[u64] = &[0xf0];
    static KNOWN_ONE: &[u64] = &[0x03];

    let mut emitter = LlvmEmitter::new_with_choice_bindings(
        "choice_cfg",
        "sibling_join",
        shared_choice_bindings(0x8000),
    )
    .expect("valid LLVM names");
    let request = correlated_choice(
        ChoiceScope::ExecutionSession,
        19,
        ChoiceDomain::Masked {
            known_zero: KNOWN_ZERO,
            known_one: KNOWN_ONE,
        },
    );
    unsafe {
        let left = LLVMAppendBasicBlockInContext(emitter.ctx, emitter.func, c"left".as_ptr());
        let right = LLVMAppendBasicBlockInContext(emitter.ctx, emitter.func, c"right".as_ptr());
        let join = LLVMAppendBasicBlockInContext(emitter.ctx, emitter.func, c"join".as_ptr());

        let condition = LLVMBuildFreeze(
            emitter.builder,
            LLVMGetUndef(emitter.int_type(1)),
            c"condition".as_ptr(),
        );
        LLVMBuildCondBr(emitter.builder, condition, left, right);

        LLVMPositionBuilderAtEnd(emitter.builder, left);
        let left_choice = emitter.choice(request);
        assert_eq!(LLVMGetInsertBlock(emitter.builder), left);
        assert_eq!(LLVMGetInstructionParent(left_choice), emitter.prologue);
        let left_use = LLVMBuildXor(
            emitter.builder,
            left_choice,
            LLVMConstInt(emitter.int_type(8), 1, 0),
            c"left.use".as_ptr(),
        );
        LLVMBuildBr(emitter.builder, join);

        LLVMPositionBuilderAtEnd(emitter.builder, right);
        let right_choice = emitter.choice(request);
        assert_eq!(right_choice, left_choice);
        assert_eq!(LLVMGetInsertBlock(emitter.builder), right);
        let right_use = LLVMBuildXor(
            emitter.builder,
            right_choice,
            LLVMConstInt(emitter.int_type(8), 2, 0),
            c"right.use".as_ptr(),
        );
        LLVMBuildBr(emitter.builder, join);

        LLVMPositionBuilderAtEnd(emitter.builder, join);
        let phi = LLVMBuildPhi(emitter.builder, emitter.int_type(8), c"joined".as_ptr());
        let mut values = [left_use, right_use];
        let mut blocks = [left, right];
        LLVMAddIncoming(phi, values.as_mut_ptr(), blocks.as_mut_ptr(), 2);
        LLVMBuildRetVoid(emitter.builder);
    }

    unsafe { emitter.verify_module() }.unwrap();
    let ir = emitter.to_string();
    let entry = ir.split("left:").next().unwrap_or(&ir);
    assert_eq!(
        entry.matches("load i8, ptr @archsem.choice").count(),
        1,
        "{ir}"
    );
    assert!(
        entry.contains("and i8"),
        "masked domain lost its zero mask:\n{ir}"
    );
    assert!(
        entry.contains("or i8"),
        "masked domain lost its one mask:\n{ir}"
    );
    assert!(ir.contains("phi i8"), "join was not materialized:\n{ir}");
}

#[test]
fn persistent_choice_preserves_before_instruction_cursor() {
    let mut emitter = LlvmEmitter::new_with_choice_bindings(
        "choice_cursor",
        "preserve_cursor",
        shared_choice_bindings(0x9000),
    )
    .expect("valid LLVM names");
    unsafe {
        let body = LLVMAppendBasicBlockInContext(emitter.ctx, emitter.func, c"body".as_ptr());
        LLVMBuildBr(emitter.builder, body);
        LLVMPositionBuilderAtEnd(emitter.builder, body);
        let first = LLVMBuildFreeze(
            emitter.builder,
            LLVMGetUndef(emitter.int_type(8)),
            c"first".as_ptr(),
        );
        let second = LLVMBuildFreeze(
            emitter.builder,
            LLVMGetUndef(emitter.int_type(8)),
            c"second".as_ptr(),
        );
        LLVMPositionBuilderBefore(emitter.builder, second);

        let choice = emitter.choice(correlated_choice(
            ChoiceScope::MachineProfile,
            23,
            ChoiceDomain::Any,
        ));
        assert_eq!(LLVMGetInstructionParent(choice), emitter.prologue);
        assert_eq!(LLVMGetInsertBlock(emitter.builder), body);
        let marker = LLVMBuildFreeze(
            emitter.builder,
            LLVMGetUndef(emitter.int_type(8)),
            c"marker".as_ptr(),
        );
        assert_eq!(LLVMGetNextInstruction(first), marker);
        assert_eq!(LLVMGetNextInstruction(marker), second);

        LLVMPositionBuilderAtEnd(emitter.builder, body);
        LLVMBuildRetVoid(emitter.builder);
    }
    unsafe { emitter.verify_module() }.unwrap();
}
