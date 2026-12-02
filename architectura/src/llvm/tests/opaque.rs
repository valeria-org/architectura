use super::*;

#[test]
fn opaque_preflight_failure_does_not_mutate_llvm() {
    let mut emitter = LlvmEmitter::new("opaque", "preflight").expect("valid LLVM names");
    let argument = emitter.imm(0, 64);
    let mut descriptor = OpaqueIntrinsic::legacy_value("typed", 1, 32);
    descriptor.inputs[0] = architectura_core::OpaqueInput::value(32);
    let before = emitter.to_string();

    assert!(matches!(
        emitter.try_opaque_intrinsic(descriptor, &[argument]),
        Err(OpaqueLoweringError::InputWidthMismatch {
            input: 0,
            expected: OpaqueBitWidth::Exact(32),
            actual: 64,
        })
    ));
    assert!(emitter.opaque_diagnostics().is_empty());
    assert_eq!(emitter.to_string(), before);
}

#[test]
fn trait_multi_output_opaque_is_one_revisioned_external_call() {
    let mut emitter = LlvmEmitter::new("opaque", "multi").expect("valid LLVM names");
    let argument = emitter.imm(7, 32);
    let mut descriptor = OpaqueIntrinsic::legacy_multi("pair", 1, &[8, 16], &[], false);
    descriptor.identity.revision = 7;

    let outputs = IrEmitter::opaque_intrinsic(&mut emitter, descriptor.clone(), &[argument]);
    assert_eq!(outputs.len(), 2);
    assert_eq!(unsafe { emitter.width(outputs[0]) }, 8);
    assert_eq!(unsafe { emitter.width(outputs[1]) }, 16);
    assert_eq!(emitter.opaque_diagnostics().len(), 1);
    assert_eq!(emitter.opaque_diagnostics()[0].descriptor, descriptor);

    let text = emitter.to_string();
    assert_eq!(text.matches("call { i8, i16 }").count(), 1, "{text}");
    assert!(text.contains("@archsem.opaque.70616972.v7.i32.r8.r16"));
}

#[test]
fn conflicting_opaque_identity_is_rejected_without_second_call() {
    let mut emitter = LlvmEmitter::new("opaque", "identity").expect("valid LLVM names");
    let first = OpaqueIntrinsic::legacy_value("same", 0, 8);
    emitter.try_opaque_intrinsic(first.clone(), &[]).unwrap();
    let before = emitter.to_string();
    let mut second = first.clone();
    second.outputs[0].role = architectura_core::OpaqueOutputRole::Status;

    assert!(matches!(
        emitter.try_opaque_intrinsic(second, &[]),
        Err(OpaqueLoweringError::ConflictingIdentityContract(identity))
            if identity == first.identity
    ));
    assert_eq!(emitter.opaque_diagnostics().len(), 1);
    assert_eq!(emitter.to_string(), before);
}

#[test]
fn opaque_numeric_identity_accepts_distinct_typed_signatures() {
    let mut emitter = LlvmEmitter::new("opaque", "polymorphic").unwrap();
    let first = OpaqueIntrinsic::legacy_value("numeric", 0, 16);
    let second = OpaqueIntrinsic::legacy_value("numeric", 0, 32);
    let a = emitter.try_opaque_intrinsic(first, &[]).unwrap()[0];
    let b = emitter.try_opaque_intrinsic(second, &[]).unwrap()[0];
    unsafe {
        assert_eq!(LLVMGetIntTypeWidth(LLVMTypeOf(a)), 16);
        assert_eq!(LLVMGetIntTypeWidth(LLVMTypeOf(b)), 32);
        LLVMBuildRetVoid(emitter.builder);
        emitter.verify_module().unwrap();
    }
    assert_eq!(emitter.opaque_diagnostics().len(), 2);
}
