use super::*;

/// The *same* x86 `ADD` table entry and generated program that drive neutral
/// RTL and reference execution also emit real LLVM IR here — the concrete
/// proof of IR-agnosticism. This test links LLVM and renders the module.
#[test]
fn add_emits_real_llvm_ir() {
    let insn = MockInsn {
        ops: vec![
            OperandView::Register(RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64)),
            OperandView::Register(RegisterDesc::physical(regmap::RBX, regmap::ARCH, 64)),
        ],
    };

    let mut em = LlvmEmitter::new("archsem_test", "lifted").expect("valid test LLVM names");
    let profile = profile_of(LONG64).unwrap();
    let mut state = NoState;
    {
        let mut ctx = LiftCtx {
            emitter: &mut em,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile,
            insn_va: 0x1000,
            next_va: 0x1003,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        crate::x86::lift(&mut ctx, &insn, &X86_SEMANTICS[0]).expect("valid ADD semantics");
    }

    let ir = em.to_string();
    // The neutral BinOp::Add lowered to an LLVM `add`, and RAX/flags stored.
    assert!(ir.contains("add "), "expected an LLVM add:\n{ir}");
    assert!(ir.contains("store"), "expected register/flag stores:\n{ir}");
}

#[test]
fn packed_lane_operations_lower_to_exact_integer_ir() {
    let mut emitter =
        LlvmEmitter::new("archsem_lane", "typed_lanes").expect("valid test LLVM names");
    let vector = emitter.temp(128);
    let element = emitter.temp(16);
    let inserted = emitter.insert_element(vector, element, 3, 128);
    let _ = emitter.extract_element(inserted, 3, 16);

    let ir = emitter.to_string();
    assert!(
        ir.contains("and i128"),
        "lane insertion must clear one lane:\n{ir}"
    );
    assert!(
        ir.contains("zext i16"),
        "lane insertion must widen its element:\n{ir}"
    );
    assert!(
        ir.contains("shl i128"),
        "lane insertion must position its element:\n{ir}"
    );
    assert!(
        ir.contains("or i128"),
        "lane insertion must merge its element:\n{ir}"
    );
    assert!(
        ir.contains("lshr i128"),
        "lane extraction must position its lane:\n{ir}"
    );
    assert!(
        ir.contains("trunc i128"),
        "lane extraction must narrow its lane:\n{ir}"
    );
    assert!(emitter.opaque_diagnostics().is_empty());
}

#[test]
fn integer_count_and_saturating_operations_have_exact_llvm_intrinsics() {
    let mut emitter = LlvmEmitter::new("integer", "counts").unwrap();
    let value = emitter.imm(0x1234, 64);
    for op in [
        UnOp::Popcnt,
        UnOp::Clz,
        UnOp::Ctz,
        UnOp::Bswap,
        UnOp::BitReverse,
    ] {
        let _ = emitter.unop(op, value, 64);
    }
    let rhs = emitter.imm(1, 64);
    for op in [
        BinOp::AddSatS,
        BinOp::AddSatU,
        BinOp::SubSatS,
        BinOp::SubSatU,
    ] {
        let _ = emitter.binop(op, value, rhs, 64);
    }
    unsafe {
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }
    let ir = emitter.to_string();
    for name in [
        "llvm.ctpop.i64",
        "llvm.ctlz.i64",
        "llvm.cttz.i64",
        "llvm.bswap.i64",
        "llvm.bitreverse.i64",
        "llvm.sadd.sat.i64",
        "llvm.uadd.sat.i64",
        "llvm.ssub.sat.i64",
        "llvm.usub.sat.i64",
    ] {
        assert!(ir.contains(name), "{name}");
    }
}

#[test]
fn vector_lanes_opt_in_lowers_packed_lanes_to_llvm_vectors() {
    let mut emitter = LlvmEmitter::new("archsem_vec", "vector_lanes")
        .unwrap()
        .with_vector_lanes(true);
    let vector = emitter.temp(128);
    let element = emitter.temp(32);
    let inserted = emitter.insert_element(vector, element, 2, 128);
    let _extracted = emitter.extract_element(inserted, 2, 32);
    unsafe {
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }
    let ir = emitter.to_string();
    assert!(
        ir.contains("bitcast i128") && ir.contains("to <4 x i32>"),
        "vector_lanes must cast packed integer to LLVM vector:\n{ir}"
    );
    assert!(
        ir.contains("insertelement <4 x i32>"),
        "vector_lanes must emit insertelement:\n{ir}"
    );
    assert!(
        ir.contains("extractelement <4 x i32>"),
        "vector_lanes must emit extractelement:\n{ir}"
    );
    assert!(
        ir.contains("bitcast <4 x i32>") && ir.contains("to i128"),
        "vector_lanes must cast vector back to i128:\n{ir}"
    );
    assert!(emitter.opaque_diagnostics().is_empty());
}
