//! Export bounded proofs for decoded BEXT, BDEP and BGRP instructions.

use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::guest::Bindings;
use architectura::arm64::sve::{AccessKind, BitPermuteFeatures, ScalableState};
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::ir::{register_view, BasicBlock, BlockId, Function, RtlEmitter, Terminator};
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    RegisterEnvironment,
};
use architectura::symex::{
    build_symbolic_program, execute_with_context, ExecutionConfig, ExecutionContext, ExprArena,
    IntrinsicCall, IntrinsicDecision, IntrinsicPolicy, PathExit, PolicyError,
    ProofObligationArtifact, ProofObligationBuilder, ProofObligationLimits, ProofOutputKind,
    SymbolicStateDelta, SymbolicTarget, SymbolicTerminator, UnsupportedCallPolicy,
    UnsupportedEffectPolicy, UnsupportedMemoryPolicy,
};
use architectura_core::{
    BinaryMode, ChoiceId, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FaultClass,
    FaultKind, FaultTrigger, InsnView, IrEmitter, LiftCtx, LiftError, NoDecodeState, NoState,
    ResourceLimits, SemanticControl,
};
use std::collections::HashMap;
use std::io::{self, Write};

const SVE_AND_SME: u64 = 0x37;
const ORDINARY: BitPermuteFeatures = BitPermuteFeatures {
    sve: true,
    streaming: false,
};
const STREAMING: BitPermuteFeatures = BitPermuteFeatures {
    sve: true,
    streaming: true,
};
const ABSENT: BitPermuteFeatures = BitPermuteFeatures {
    sve: false,
    streaming: false,
};

struct BitPermuteAccess(ScalableState);

impl IntrinsicPolicy<UnsupportedMemoryPolicy> for BitPermuteAccess {
    type State = ();

    fn initial_state(&self) -> Self::State {}

    fn invoke(
        &self,
        _memory: &UnsupportedMemoryPolicy,
        arena: &mut ExprArena,
        _memory_state: &mut (),
        _state: &mut (),
        call: IntrinsicCall<'_>,
    ) -> Result<IntrinsicDecision, PolicyError> {
        assert_eq!(call.descriptor.identity.name, "aarch64.sve.vector_length");
        let [kind] = call.arguments else {
            panic!("expected one access argument");
        };
        assert_eq!(
            arena.constant_u64(*kind)?,
            Some(AccessKind::BitPermute as u64)
        );
        let vl = self.0.bit_permute_vector_length(ORDINARY).unwrap();
        Ok(IntrinsicDecision::Results(vec![
            arena.imm(u64::from(vl.bits()), 16)?
        ]))
    }
}

fn lift<E: IrEmitter>(
    decode: &DecodeContext<NoDecodeState>,
    word: u32,
    bits: u16,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
    assert_eq!(insn.vector_shape(), Some((bits, 2048 / bits)));
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    arm64::lift_checked(
        &mut LiftCtx {
            emitter,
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
}

fn prove(decode: &DecodeContext<NoDecodeState>, word: u32, bits: u16) -> ProofObligationArtifact {
    let mut emitter = RtlEmitter::new();
    let control = lift(decode, word, bits, &mut emitter).unwrap();
    let mut block = BasicBlock::new(BlockId(0), 0);
    block.fragments.push(emitter.finish(control));
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function.mark_complete().unwrap();
    let mut program = build_symbolic_program(&function, &ARM64_MANIFEST).unwrap();
    let registers = [0, 1, 2].map(|register| {
        register_view(
            regmap::scalable_vector(register),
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
    let arena = program.arena_mut();
    let named_inputs = ["destination_before", "data", "mask"]
        .map(|name| (name, arena.named_symbol(name, 2048).unwrap()));
    let initial_bindings =
        HashMap::from_iter(original.into_iter().zip(named_inputs.map(|(_, term)| term)));
    let choice_index = arena.choice_count();
    let state = Bindings::configured(128, 256, SVE_AND_SME, 3, None)
        .unwrap()
        .scalable;
    let context = ExecutionContext::new(
        ExecutionConfig::default(),
        UnsupportedMemoryPolicy,
        BitPermuteAccess(state),
        UnsupportedCallPolicy,
        UnsupportedEffectPolicy,
    );
    let report = execute_with_context(&mut program, &context, &initial_bindings);
    let [path] = report.paths.as_slice() else {
        panic!("expected one instruction path")
    };
    assert!(
        matches!(path.exit, PathExit::Return { target: None }),
        "{path:?}"
    );
    let zero_upper = program
        .arena()
        .choice_expr(ChoiceId(choice_index as u32))
        .unwrap();
    assert_eq!(program.arena().choice_count(), choice_index + 1);
    let SymbolicStateDelta::Complete { registers: updated } = &path.state_delta else {
        panic!("expected complete state");
    };
    assert_eq!(updated.len(), 1);
    let after = updated[&registers[0]].after.unwrap();
    let limits = ProofObligationLimits::default();
    let mut builder = ProofObligationBuilder::from_path(program.arena(), path);
    for (name, value) in named_inputs
        .into_iter()
        .chain([("zero_upper", zero_upper), ("result", after)])
    {
        builder
            .output(ProofOutputKind::Named(name.to_owned()), value)
            .unwrap();
    }
    builder.definedness_of(after).unwrap();
    ProofObligationArtifact::new(builder.build(&limits).unwrap(), &limits).unwrap()
}

fn observed_lane(value: u8, bits: u16, length: u16) -> BitVector {
    let step = usize::from(bits);
    let mut limbs = [0; 32];
    for bit in (0..usize::from(length)).step_by(step) {
        limbs[bit / 64] |= u64::from(value) << (bit % 64);
    }
    BitVector::from_limbs(2048, &limbs).unwrap()
}

fn verify_profiles(decode: &DecodeContext<NoDecodeState>, word: u32, bits: u16, lane: u8) {
    let access_trap = FaultKind::new(
        "probe.bit_permute.access",
        FaultTrigger::Privileged,
        FaultClass::Fault,
    );
    let undefined = arm64::programs::AARCH64_UNDEFINED_INSTRUCTION;
    for (capabilities, streaming, permissions, expected) in [
        (ABSENT, false, 0, Err(undefined)),
        (ORDINARY, false, 3, Ok(2048)),
        (ORDINARY, true, 3, Err(access_trap)),
        (ORDINARY, true, 11, Ok(256)),
        (STREAMING, true, 3, Ok(256)),
        (STREAMING, true, 1, Err(access_trap)),
    ] {
        let bindings = Bindings::configured(2048, 256, SVE_AND_SME, permissions, Some(access_trap))
            .unwrap()
            .with_bit_permute(capabilities);
        let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
        let destination = regmap::scalable_vector(0);
        let old = BitVector::from_limbs(2048, &[0; 32]).unwrap();
        for (reg, value) in [
            (destination, old.clone()),
            (regmap::scalable_vector(1), observed_lane(0xb2, bits, 2048)),
            (regmap::scalable_vector(2), observed_lane(0xd6, bits, 2048)),
            (
                regmap::REG_STREAMING,
                BitVector::from_u64(u64::from(streaming), 1).unwrap(),
            ),
        ] {
            env.set_register(reg, value).unwrap();
        }
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        let control = lift(decode, word, bits, &mut emitter);
        let report = emitter.finish_vm(control);
        match expected {
            Ok(length) => {
                assert!(matches!(
                    report.completion,
                    Ok(ReferenceCompletion::Control(_))
                ));
                assert_eq!(
                    env.read_register(destination).unwrap(),
                    observed_lane(lane, bits, length)
                );
            }
            Err(kind) => {
                assert!(
                    matches!(report.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == kind)
                );
                assert!(report.outcome.state_delta.registers.is_empty());
                assert_eq!(env.read_register(destination).unwrap(), old);
            }
        }
    }
}

fn main() -> io::Result<()> {
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|index| DecodeFeature(index as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    let mut output = io::BufWriter::new(io::stdout().lock());
    for (op, base, expected) in [
        ("BEXT", 0x4502_b020, 0x15),
        ("BDEP", 0x4502_b420, 0x84),
        ("BGRP", 0x4502_b820, 0x95),
    ] {
        for (size, bits) in [8, 16, 32, 64].into_iter().enumerate() {
            let word = base | ((size as u32) << 22);
            verify_profiles(&decode, word, bits, expected);
            serde_json::to_writer(
                &mut output,
                &serde_json::json!({
                    "op": op, "lane_bits": bits, "proof": prove(&decode, word, bits),
                }),
            )?;
            writeln!(output)?;
        }
    }
    output.flush()
}
