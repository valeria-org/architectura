use archsem_arm64::{
    decode::{self, FarmInsn},
    A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use archsem_core::{BinaryMode, InsnView, LiftCtx, NoState};

/// Admission regressions verify the retained program and its typed RTL,
/// alongside the numerical oracles in the calling test module.
pub fn assert_admitted(insn: &FarmInsn) {
    assert!(decode::decoder_profile_supported(insn.instruction()));
    let index = decode::sem_index(insn.instruction()).expect("implemented exact form");
    let entry = &ARM64_SEMANTICS[usize::from(index.get())];
    let mut emitter = archsem_ir::RtlEmitter::new();
    let control = archsem_arm64::lift(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: archsem_arm64::profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        insn,
        entry,
    )
    .expect("admitted extension must retain a valid program");
    emitter.finish(control).validate().unwrap();
}
