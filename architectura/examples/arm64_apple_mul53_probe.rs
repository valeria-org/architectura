//! Export symbolic results from the decoded Apple MUL53 instructions.

use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::manifest::ARM64_FEATURE_APPLE_MUL53;
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::ir::{register_view, BasicBlock, BlockId, Function, RtlEmitter, Terminator};
use architectura::symex::{
    build_symbolic_program, execute, ExecutionConfig, PathExit, ProofObligationArtifact,
    ProofObligationBuilder, ProofObligationLimits, ProofOutputKind, SymbolicStateDelta,
    SymbolicTarget, SymbolicTerminator,
};
use architectura_core::{
    BinaryMode, DecodeContext, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    ResourceLimits,
};
use std::collections::HashMap;

fn prove(context: &DecodeContext<NoDecodeState>, word: u32) -> ProofObligationArtifact {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, context)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = RtlEmitter::new();
    let control = arm64::lift_checked(
        &mut LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: arm64::profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        &insn,
        entry,
    )
    .unwrap();
    let mut block = BasicBlock::new(BlockId(0), 0);
    block.fragments.push(emitter.finish(control));
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function.mark_complete().unwrap();
    let mut program = build_symbolic_program(&function, &ARM64_MANIFEST).unwrap();
    let registers = [1, 0].map(|index| {
        register_view(
            regmap::scalable_vector(index),
            &ARM64_MANIFEST.register_file,
        )
        .parent
    });
    let SymbolicTerminator::Jump(SymbolicTarget::Block { arguments, .. }) =
        &program.block(program.entry()).unwrap().terminator
    else {
        panic!("expected a prologue entry");
    };
    let original = registers.map(|reg| {
        arguments
            .assignments
            .iter()
            .find(|input| input.reg == reg)
            .unwrap()
            .argument
    });
    let inputs = ["destination_before", "source"]
        .map(|name| (name, program.arena_mut().named_symbol(name, 2048).unwrap()));
    let bindings = HashMap::from_iter(original.into_iter().zip(inputs.map(|(_, term)| term)));
    let report = execute(&mut program, &ExecutionConfig::default(), &bindings);
    let [path] = report.paths.as_slice() else {
        panic!("expected one instruction path");
    };
    assert!(matches!(path.exit, PathExit::Return { target: None }));
    assert_eq!(program.arena().choice_count(), 0);
    let SymbolicStateDelta::Complete { registers: updated } = &path.state_delta else {
        panic!("expected complete state");
    };
    assert_eq!(updated.len(), 1);
    let after = updated[&registers[0]].after.unwrap();
    let limits = ProofObligationLimits::default();
    let mut builder = ProofObligationBuilder::from_path(program.arena(), path);
    for (name, value) in inputs.into_iter().chain([("result", after)]) {
        builder
            .output(ProofOutputKind::Named(name.to_owned()), value)
            .unwrap();
    }
    builder.definedness_of(after).unwrap();
    ProofObligationArtifact::new(builder.build(&limits).unwrap(), &limits).unwrap()
}

fn main() {
    let limits = ResourceLimits::STANDARD;
    let decode_context = |features| {
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits).unwrap()
    };
    let baseline_context = decode_context(EnabledFeatures::empty());
    let features = EnabledFeatures::try_from_iter([ARM64_FEATURE_APPLE_MUL53], &limits).unwrap();
    let context = decode_context(features);
    for (mnemonic, word) in [("MUL53LO", 0x0020_0001u32), ("MUL53HI", 0x0020_0401)] {
        assert!(Farm64Decoder
            .decode(&word.to_le_bytes(), 0, &baseline_context)
            .is_err());
        let proof = prove(&context, word);
        println!(
            "{}",
            serde_json::json!({"mnemonic": mnemonic, "proof": proof})
        );
    }
}
