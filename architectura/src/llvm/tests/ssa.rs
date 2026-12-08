use super::*;

#[test]
fn register_ssa_edges_follow_guarded_fault_and_memory_continuations() {
    let rax = RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64);
    let rbx = RegisterDesc::physical(regmap::RBX, regmap::ARCH, 64);
    let mut rtl = RtlEmitter::new();
    let original = rtl.imm(9, 64);
    rtl.write_reg(rax, original);
    let predicate = rtl.choice(architectura_core::ChoiceTemplate::unspecified().resolve(1));
    rtl.trap_if(predicate, crate::arm64::programs::LDAPR_OVERLAP_UNDEFINED);
    let address = rtl.imm(0x4000, 64);
    let mut request = ordinary_memory_request(32).conventional_guarded_load();
    request.endian = MemoryEndian::Big;
    let loaded = rtl.load_cond(address, predicate, request);
    let extended = rtl.zext(loaded, 64);
    rtl.write_reg_cond_with_policy(
        rax,
        extended,
        predicate,
        architectura_core::RegisterWritePolicy::Default,
    );
    let mut entry = BasicBlock::new(BlockId(0), 0x1000);
    entry
        .fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    entry.terminator = Terminator::Jump(cfg_block(BlockId(1)));
    let mut rtl = RtlEmitter::new();
    let observed = rtl.reg(rax);
    rtl.write_reg(rbx, observed);
    let mut continuation = BasicBlock::new(BlockId(1), 0x1010);
    continuation
        .fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    continuation.terminator = Terminator::Jump(cfg_block(BlockId(1)));
    let mut function = Function::new(BlockId(0));
    function.insert_block(entry);
    function.insert_block(continuation);
    function.mark_complete().unwrap();
    let mut emitter = LlvmEmitter::new("guarded_ssa", "continuations").unwrap();
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();
    let ir = emitter.to_string();
    assert!(ir.contains("fault.cond.raise:"), "{ir}");
    assert!(ir.contains("mem.load.cond.cont:"), "{ir}");
    assert!(ir.contains("phi i64"), "{ir}");
    assert!(
        !ir.contains("ssa.edge"),
        "single jumps must feed PHIs without bridge blocks:\n{ir}"
    );
}

#[test]
fn register_ssa_loop_lowers_to_verified_phis_and_edge_blocks() {
    let rax = RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64);
    let rbx = RegisterDesc::physical(regmap::RBX, regmap::ARCH, 64);

    let mut entry_emitter = RtlEmitter::new();
    let one = entry_emitter.imm(1, 64);
    let two = entry_emitter.imm(2, 64);
    entry_emitter.write_reg(rax, one);
    entry_emitter.write_reg(rbx, two);
    let mut entry = BasicBlock::new(BlockId(0), 0x2000);
    entry
        .fragments
        .push(entry_emitter.finish_legacy(ControlEffect::FallThrough));
    entry.terminator = Terminator::Jump(cfg_block(BlockId(1)));

    let mut loop_emitter = RtlEmitter::new();
    let old_rax = loop_emitter.reg(rax);
    let old_rbx = loop_emitter.reg(rbx);
    loop_emitter.write_reg(rax, old_rbx);
    loop_emitter.write_reg(rbx, old_rax);
    let condition = loop_emitter.imm(1, 1);
    let mut loop_block = BasicBlock::new(BlockId(1), 0x2010);
    loop_block
        .fragments
        .push(loop_emitter.finish_legacy(ControlEffect::FallThrough));
    loop_block.terminator = Terminator::Branch {
        condition: Some(crate::ir::BlockValue {
            fragment: 0,
            value: condition,
        }),
        // Duplicate logical targets are intentional: each arm must get a
        // distinct bridge predecessor rather than duplicate PHI entries
        // from the loop block itself.
        taken: cfg_block(BlockId(1)),
        fallthrough: cfg_block(BlockId(1)),
    };

    let mut function = Function::new(BlockId(0));
    function.insert_block(entry);
    function.insert_block(loop_block);
    function.mark_complete().unwrap();

    let mut emitter = LlvmEmitter::new("archsem_ssa", "loop_swap").expect("valid test LLVM names");
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();
    let ir = emitter.to_string();

    assert!(
        ir.contains("phi i64"),
        "expected block parameters as PHIs:\n{ir}"
    );
    assert!(ir.contains("br i1"), "expected conditional CFG edge:\n{ir}");
    assert!(
        ir.matches("ssa.edge").count() >= 4,
        "expected distinct logical-edge bridge blocks:\n{ir}"
    );
    assert!(
        !ir.contains("alloca i64") && !ir.contains("freeze i64 undef"),
        "entry definitions make architectural imports unnecessary:\n{ir}"
    );
}

#[test]
fn register_ssa_preserves_wide_vector_constants_and_state() {
    let xmm0 = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128);
    let mut rtl = RtlEmitter::new();
    let old = rtl.reg(xmm0);
    let constant = rtl.imm_wide(&[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210], 128);
    let updated = rtl.binop(BinOp::Xor, old, constant, 128);
    rtl.write_reg(xmm0, updated);

    let mut block = BasicBlock::new(BlockId(0), 0x2800);
    block
        .fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    block.terminator = Terminator::Jump(cfg_block(BlockId(0)));
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function.mark_complete().unwrap();

    let mut emitter =
        LlvmEmitter::new("archsem_wide_ssa", "wide_loop").expect("valid test LLVM names");
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();
    let ir = emitter.to_string();
    assert!(
        ir.contains("alloca i512"),
        "canonical vector parent must retain ZMM width:\n{ir}"
    );
    assert!(
        ir.contains("phi i512"),
        "canonical vector parameter must retain ZMM width:\n{ir}"
    );
    assert!(
        ir.contains("xor i128"),
        "wide operation was not preserved:\n{ir}"
    );
}

#[test]
fn register_ssa_preserves_wide_switch_case_constants() {
    let mut rtl = RtlEmitter::new();
    let selector = rtl.imm_wide(&[0, 1], 128);
    let mut entry = BasicBlock::new(BlockId(0), 0x2900);
    entry
        .fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    entry.terminator = Terminator::Switch {
        selector: Some(crate::ir::BlockValue {
            fragment: 0,
            value: selector,
        }),
        cases: vec![(
            architectura_core::ControlCaseConstant::try_new(
                128,
                &[0, 1],
                &architectura_core::ResourceLimits::STANDARD,
            )
            .unwrap(),
            cfg_block(BlockId(1)),
        )],
        default: cfg_block(BlockId(2)),
    };
    let mut taken = BasicBlock::new(BlockId(1), 0x2910);
    taken.terminator = Terminator::Jump(cfg_block(BlockId(1)));
    let mut fallback = BasicBlock::new(BlockId(2), 0x2920);
    fallback.terminator = Terminator::Jump(cfg_block(BlockId(2)));
    let mut function = Function::new(BlockId(0));
    for block in [entry, taken, fallback] {
        function.insert_block(block);
    }
    function.mark_complete().unwrap();

    let mut emitter =
        LlvmEmitter::new("archsem_wide_switch", "wide_switch").expect("valid LLVM names");
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();
    let ir = emitter.to_string();
    assert!(ir.contains("switch i128"), "expected a wide switch:\n{ir}");
    assert!(
        ir.contains("18446744073709551616"),
        "wide case constant was narrowed:\n{ir}"
    );
}

#[test]
fn register_ssa_lowers_x86_call_and_return_through_external_abi() {
    // push rbx; mov ebx, edi; call 0x2000; add eax, ebx; pop rbx; ret
    const BYTES: &[u8] = &[
        0x53, 0x89, 0xfb, 0xe8, 0xf8, 0x0f, 0x00, 0x00, 0x01, 0xd8, 0x5b, 0xc3,
    ];
    let function = lift_x86_function(0x1000, BYTES);
    let mut emitter =
        LlvmEmitter::new("archsem_x86_call", "caller").expect("valid test LLVM names");
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();
    let ir = emitter.to_string();

    let call = unique_line(&ir, "@archsem.call.0x2000(");
    assert!(
        call.contains("= call {"),
        "the callee must return its output registers: {call}"
    );
    assert!(
        ir.contains("extractvalue"),
        "the continuation must observe the callee's outputs:\n{ir}"
    );
    let ret = unique_line(&ir, "call void @archsem.return(i64");
    assert!(ret.contains("i64"), "{ret}");
    assert!(ir.contains("ret void"), "{ir}");
    assert!(
        !ir.contains("ssa.edge"),
        "a straight-line function needs no bridge blocks:\n{ir}"
    );
}

#[test]
fn register_ssa_hands_state_to_external_jump_targets() {
    // test edi, edi; jne 0x3000; jmp 0x2000 (both tail calls)
    const BYTES: &[u8] = &[
        0x85, 0xff, 0x0f, 0x85, 0xf8, 0x1f, 0x00, 0x00, 0xe9, 0xf3, 0x0f, 0x00, 0x00,
    ];
    let function = lift_x86_function(0x1000, BYTES);
    let mut emitter = LlvmEmitter::new("archsem_x86_jump", "tail").expect("valid test LLVM names");
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();
    let ir = emitter.to_string();

    let branch_arm = unique_line(&ir, "call void @archsem.jump.0x3000(");
    let jump = unique_line(&ir, "call void @archsem.jump.0x2000(");
    assert_eq!(
        branch_arm.split_once('(').unwrap().1,
        jump.split_once('(').unwrap().1,
        "both transfers hand off the same complete state:\n{ir}"
    );
    assert_eq!(
        ir.lines()
            .filter(|line| line.starts_with("ssa.exit"))
            .count(),
        1,
        "only the branch arm needs an exit block:\n{ir}"
    );
    assert_eq!(ir.matches("ret void").count(), 2, "{ir}");
}

#[test]
fn register_ssa_parameterless_blocks_branch_directly() {
    let rax = RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64);
    let mut rtl = RtlEmitter::new();
    let one = rtl.imm(1, 64);
    rtl.write_reg(rax, one);
    let condition = rtl.imm(1, 1);
    let mut entry = BasicBlock::new(BlockId(0), 0x3000);
    entry
        .fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    entry.terminator = Terminator::Branch {
        condition: Some(crate::ir::BlockValue {
            fragment: 0,
            value: condition,
        }),
        taken: cfg_block(BlockId(1)),
        fallthrough: cfg_block(BlockId(2)),
    };
    let mut function = Function::new(BlockId(0));
    function.insert_block(entry);
    for (id, address) in [(1, 0x3010), (2, 0x3020)] {
        let mut rtl = RtlEmitter::new();
        let old = rtl.reg(rax);
        let two = rtl.imm(2, 64);
        let sum = rtl.binop(BinOp::Add, old, two, 64);
        rtl.write_reg(rax, sum);
        let mut exit = BasicBlock::new(BlockId(id), address);
        exit.fragments
            .push(rtl.finish_legacy(ControlEffect::FallThrough));
        exit.terminator = Terminator::Return { target: None };
        function.insert_block(exit);
    }
    function.mark_complete().unwrap();

    let mut emitter =
        LlvmEmitter::new("archsem_ssa", "direct_edges").expect("valid test LLVM names");
    function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap();
    let ir = emitter.to_string();
    assert!(!ir.contains("phi "), "no block needs parameters:\n{ir}");
    assert!(!ir.contains("ssa.edge"), "no edge needs a bridge:\n{ir}");
    assert!(
        ir.contains("br i1 true, label %bb1_0x3010, label %bb2_0x3020"),
        "{ir}"
    );
    assert_eq!(
        ir.matches("call void @archsem.return.implicit(i64").count(),
        2,
        "{ir}"
    );
}

#[test]
fn register_ssa_call_passes_summary_inputs_and_binds_outputs() {
    let (function, summary) = summarized_call_function();
    let mut emitter =
        LlvmEmitter::new("archsem_ssa", "summarized_call").expect("valid test LLVM names");
    function
        .replay_register_ssa_with_calls(&X86_MANIFEST, &mut emitter, &FixedCallSummary(summary))
        .unwrap();
    let ir = emitter.to_string();
    let call = unique_line(&ir, "@archsem.call.0x9000(");
    assert!(
        call.contains("call { i64 } @archsem.call.0x9000(i64 7)"),
        "only the summary input is passed: {call}"
    );
    let output = unique_line(&ir, "extractvalue { i64 }");
    let output = output.split('=').next().unwrap().trim();
    let exported = unique_line(&ir, "@archsem.return.implicit(");
    assert!(
        ir.contains(&format!("freeze i64 {output}")),
        "the clobbered register must be the callee result:\n{ir}"
    );
    assert!(exported.contains("i64 %call.result"), "{exported}");
}

#[test]
fn register_ssa_nonreturning_call_ends_in_unreachable() {
    let (function, mut summary) = summarized_call_function();
    summary.returns = false;
    let mut emitter =
        LlvmEmitter::new("archsem_ssa", "noreturn_call").expect("valid test LLVM names");
    function
        .replay_register_ssa_with_calls(&X86_MANIFEST, &mut emitter, &FixedCallSummary(summary))
        .unwrap();
    let ir = emitter.to_string();
    let call = unique_line(&ir, "@archsem.call.0x9000(");
    assert!(call.contains("call { i64 }"), "{call}");
    let after = ir.split(call).nth(1).unwrap();
    assert!(
        after.trim_start().starts_with("unreachable"),
        "a non-returning call must not continue:\n{ir}"
    );
}

#[test]
fn exceptional_transaction_capabilities_fail_before_llvm_mutation() {
    let mut rtl = RtlEmitter::new();
    let address = rtl.imm(0x4000, 64);
    let _loaded = rtl.load(address, ordinary_memory_request(8));
    let mut fragment = rtl.finish_legacy(ControlEffect::FallThrough);
    fragment.transaction = architectura_core::TransactionModel::Progressive;
    fragment.progress = architectura_core::ProgressModel::CanonicalPrefix;
    fragment.transaction_region = Some(TransactionRegionId(7));

    let mut entry = BasicBlock::new(BlockId(0), 0x4000);
    entry.fragments.push(fragment);
    entry.exceptional_edges.push(ExceptionalEdge {
        site: ExceptionalSite {
            block: BlockId(0),
            fragment: 0,
            event: EventId(1),
        },
        priority: crate::ir::ExceptionPriority(0),
        kind: None,
        target: BlockId(1),
    });
    entry.terminator = Terminator::Jump(cfg_block(BlockId(0)));
    let mut unwind = BasicBlock::new(BlockId(1), 0x4010);
    unwind.terminator = Terminator::Jump(cfg_block(BlockId(1)));

    let mut function = Function::new(BlockId(0));
    function.insert_block(entry);
    function.insert_block(unwind);
    function.mark_complete().unwrap();

    let mut emitter =
        LlvmEmitter::new("archsem_caps", "capability_gate").expect("valid test LLVM names");
    let before = emitter.to_string();
    let error = function
        .replay_register_ssa(&X86_MANIFEST, &mut emitter)
        .unwrap_err();
    assert!(matches!(
        error,
        crate::ir::RegisterSsaReplayError::UnsupportedCapabilities(ref missing)
            if missing == &vec![
                ReplayCapability::ExceptionalControl,
                ReplayCapability::CrossFragmentTransactions,
                ReplayCapability::ProgressiveExceptionalState,
                ReplayCapability::CanonicalPrefixProgress,
            ]
    ));
    assert_eq!(emitter.to_string(), before);
}

#[test]
fn register_ssa_lowers_trap_conditional_trap_and_stop_terminators() {
    use architectura_core::{
        CmpOp, ControlStopReason, ControlTrap, FaultKind, TrapImmediate, TrapImmediateRole,
        TrapImmediateSource, TrapPayload,
    };

    // 1. Real lifted x86 `ud2` (0f 0b) -> @archsem.trap.* + unreachable.
    let ud2_fn = lift_x86_function(0x1000, &[0x0f, 0x0b]);
    let mut ud2_em = LlvmEmitter::new("archsem_trap", "ud2").unwrap();
    ud2_fn
        .replay_register_ssa(&X86_MANIFEST, &mut ud2_em)
        .unwrap();
    let ud2_ir = ud2_em.to_string();
    assert!(ud2_ir.contains("call void @archsem.trap."), "{ud2_ir}");
    assert!(ud2_ir.contains("unreachable"), "{ud2_ir}");

    // 2. Real lifted x86 `int 0x80` (cd 80) -> trap with immediate payload.
    let int_fn = lift_x86_function(0x1100, &[0xcd, 0x80]);
    let mut int_em = LlvmEmitter::new("archsem_trap", "int80").unwrap();
    int_fn
        .replay_register_ssa(&X86_MANIFEST, &mut int_em)
        .unwrap();
    let int_ir = int_em.to_string();
    assert!(int_ir.contains("call void @archsem.trap."), "{int_ir}");
    assert!(int_ir.contains(".imm8(i8 -128"), "{int_ir}");

    // 3. ConditionalTrap -> branches to ssa.trap block vs fallthrough block.
    let rax = RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64);
    let mut rtl = RtlEmitter::new();
    let old = rtl.reg(rax);
    let zero = rtl.imm(0, 64);
    let cond = rtl.compare(CmpOp::Eq, old, zero);
    let mut entry = BasicBlock::new(BlockId(0), 0x2000);
    entry
        .fragments
        .push(rtl.finish_legacy(ControlEffect::FallThrough));
    entry.terminator = Terminator::ConditionalTrap {
        condition: crate::ir::BlockValue {
            fragment: 0,
            value: cond,
        },
        trap: ControlTrap::new(
            FaultKind::software("BRK"),
            TrapPayload::Immediate(
                TrapImmediate::try_new(
                    TrapImmediateRole::ExceptionImmediate,
                    0x42,
                    16,
                    TrapImmediateSource::EncodedOperand(0),
                )
                .unwrap(),
            ),
        ),
        fallthrough: cfg_block(BlockId(1)),
    };
    let mut cont = BasicBlock::new(BlockId(1), 0x2004);
    cont.terminator = Terminator::Stop {
        reason: ControlStopReason::Halt,
    };
    let mut cond_fn = Function::new(BlockId(0));
    cond_fn.insert_block(entry);
    cond_fn.insert_block(cont);
    cond_fn.mark_complete().unwrap();

    let mut cond_em = LlvmEmitter::new("archsem_ctrap", "cond_trap").unwrap();
    cond_fn
        .replay_register_ssa(&X86_MANIFEST, &mut cond_em)
        .unwrap();
    let cond_ir = cond_em.to_string();
    assert!(cond_ir.contains("ssa.trap"), "{cond_ir}");
    assert!(
        cond_ir.contains("call void @archsem.trap.brk.imm16(i16 66"),
        "{cond_ir}"
    );
    assert!(
        cond_ir.contains("call void @archsem.stop.halt("),
        "{cond_ir}"
    );

    // 4. Stop(ArchitecturallyUnreachable) -> bare unreachable, no external call.
    let mut unreach_block = BasicBlock::new(BlockId(0), 0x3000);
    unreach_block.terminator = Terminator::Stop {
        reason: ControlStopReason::ArchitecturallyUnreachable,
    };
    let mut unreach_fn = Function::new(BlockId(0));
    unreach_fn.insert_block(unreach_block);
    unreach_fn.mark_complete().unwrap();
    let mut unreach_em = LlvmEmitter::new("archsem_stop", "unreach").unwrap();
    unreach_fn
        .replay_register_ssa(&X86_MANIFEST, &mut unreach_em)
        .unwrap();
    let unreach_ir = unreach_em.to_string();
    assert!(unreach_ir.contains("unreachable"), "{unreach_ir}");
    assert!(!unreach_ir.contains("@archsem.stop."), "{unreach_ir}");
}

#[test]
fn register_ssa_lowers_dynamic_fp_and_vector_paddd_and_rep_movsb() {
    // 1. Real lifted x86 `addss xmm0, xmm1; ret` (f3 0f 58 c1 c3)
    let fp_fn = lift_x86_function(0x4000, &[0xf3, 0x0f, 0x58, 0xc1, 0xc3]);

    // Default emitter rejects dynamic FP rounding before mutation.
    let mut strict_em = LlvmEmitter::new("archsem_fp_strict", "addss").unwrap();
    let err = fp_fn
        .replay_register_ssa(&X86_MANIFEST, &mut strict_em)
        .unwrap_err();
    assert!(matches!(
        err,
        crate::ir::RegisterSsaReplayError::UnsupportedFpRounding { .. }
    ));

    // Opt-in dynamic FP control lowers cleanly with SSA MXCSR threaded in.
    let mut dyn_em = LlvmEmitter::new("archsem_fp_dyn", "addss")
        .unwrap()
        .with_dynamic_fp_control(true);
    fp_fn
        .replay_register_ssa(&X86_MANIFEST, &mut dyn_em)
        .unwrap();
    let fp_ir = dyn_em.to_string();
    assert!(
        fp_ir.contains("@archsem.fp.binop.add.i32.c32("),
        "expected dynamic FP binop with 32-bit MXCSR control:\n{fp_ir}"
    );
    assert!(fp_ir.contains("@archsem.return("), "{fp_ir}");

    // 1b. Real lifted x86 `vfmadd132ps xmm0, xmm1, xmm2; ret` (c4 e2 71 98 c2 c3)
    let fma_fn = lift_x86_function(0x4100, &[0xc4, 0xe2, 0x71, 0x98, 0xc2, 0xc3]);
    let mut fma_em = LlvmEmitter::new("archsem_fma_dyn", "vfmadd132ps")
        .unwrap()
        .with_dynamic_fp_control(true);
    fma_fn
        .replay_register_ssa(&X86_MANIFEST, &mut fma_em)
        .unwrap();
    let fma_ir = fma_em.to_string();
    assert!(
        fma_ir.contains("@archsem.fp.fma.i32.c32"),
        "expected dynamic FMA call carrying 32-bit MXCSR:\n{fma_ir}"
    );

    // 2. Real lifted x86 `paddd xmm0, xmm1; ret` (66 0f fe c1 c3) with vector_lanes(true)
    let vec_fn = lift_x86_function(0x5000, &[0x66, 0x0f, 0xfe, 0xc1, 0xc3]);
    let mut vec_em = LlvmEmitter::new("archsem_vec_ssa", "paddd")
        .unwrap()
        .with_vector_lanes(true);
    vec_fn
        .replay_register_ssa(&X86_MANIFEST, &mut vec_em)
        .unwrap();
    let vec_ir = vec_em.to_string();
    assert!(vec_ir.contains("extractelement <4 x i32>"), "{vec_ir}");
    assert!(vec_ir.contains("insertelement <4 x i32>"), "{vec_ir}");

    // 3. Real lifted x86 `rep movsb; ret` (f3 a4 c3) expands to SSA loop in LLVM!
    let rep_fn = lift_x86_function(0x6000, &[0xf3, 0xa4, 0xc3]);
    let mut rep_em = LlvmEmitter::new("archsem_rep_ssa", "rep_movsb").unwrap();
    rep_fn
        .replay_register_ssa(&X86_MANIFEST, &mut rep_em)
        .unwrap();
    let rep_ir = rep_em.to_string();
    assert!(rep_ir.contains("phi i64"), "REP loop needs PHIs:\n{rep_ir}");
    assert!(rep_ir.contains("@archsem.return("), "{rep_ir}");
}
