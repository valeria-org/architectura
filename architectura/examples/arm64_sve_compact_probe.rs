//! Export bounded SVE COMPACT and EXPAND proofs and exercise their access policies.

use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::guest::Bindings;
use architectura::arm64::sve::{AccessKind, ScalableState, ScalableStateError};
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
    RegisterDesc, ResourceLimits, SemanticControl,
};
use std::collections::HashMap;
use std::io::{self, Write};

const COMPACT: u32 = 0x0521_8020;
const EXPAND: u32 = 0x0531_9c20;
const SVE: u64 = 1;
const SME: u64 = 1 << 1;
const SME2: u64 = 1 << 4;
const SME2_P2: u64 = 1 << 6;

struct PermuteAccess {
    state: ScalableState,
    kind: AccessKind,
    sve2p2: bool,
}

impl IntrinsicPolicy<UnsupportedMemoryPolicy> for PermuteAccess {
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
        assert_eq!(arena.constant_u64(*kind)?, Some(self.kind as u64));
        let vl = self
            .state
            .vector_length_with_sve2p2(self.kind, self.sve2p2)
            .unwrap();
        Ok(IntrinsicDecision::Results(vec![
            arena.imm(u64::from(vl.bits()), 16)?
        ]))
    }
}

fn state(features: u64, streaming: bool, permissions: u8) -> ScalableState {
    let mut state = Bindings::configured(128, 256, features, permissions, None)
        .unwrap()
        .scalable;
    state.streaming = streaming;
    state
}

fn verify_access_policy() {
    use ScalableStateError::{AccessTrap, FeatureUnavailable, NotStreaming, StreamingTrap};
    let streaming_features = SVE | SME | SME2 | SME2_P2;
    for (features, streaming, permissions, expected) in [
        (SVE, false, 1, Ok(128)),
        (SVE | SME, true, 3, Err(StreamingTrap)),
        (SVE | SME, true, 11, Ok(256)),
        (streaming_features, true, 3, Ok(256)),
        (streaming_features & !SVE, true, 2, Ok(256)),
        (streaming_features & !SVE, false, 2, Err(NotStreaming)),
        (streaming_features, true, 1, Err(AccessTrap)),
        (SVE, false, 0, Err(AccessTrap)),
        (SME, true, 2, Err(FeatureUnavailable)),
    ] {
        let result = state(features, streaming, permissions)
            .vector_length(AccessKind::Compact)
            .map(|length| length.bits());
        assert_eq!(
            result, expected,
            "features {features:#x}, SM={streaming}, permissions {permissions:#x}"
        );
    }
    for (features, streaming, permissions, sve2p2, expected) in [
        (SVE, false, 1, false, Err(FeatureUnavailable)),
        (SVE, false, 1, true, Ok(128)),
        (SVE | SME, true, 3, true, Err(StreamingTrap)),
        (SVE | SME, true, 11, true, Ok(256)),
        (streaming_features, true, 3, false, Ok(256)),
    ] {
        for kind in [AccessKind::CompactNarrow, AccessKind::Expand] {
            let result = state(features, streaming, permissions)
                .vector_length_with_sve2p2(kind, sve2p2)
                .map(|length| length.bits());
            assert_eq!(result, expected);
        }
    }
}

fn lift<E: IrEmitter>(
    decode: &DecodeContext<NoDecodeState>,
    word: u32,
    emitter: &mut E,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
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

fn prove(
    decode: &DecodeContext<NoDecodeState>,
    word: u32,
    access: PermuteAccess,
) -> ProofObligationArtifact {
    let mut emitter = RtlEmitter::new();
    let control = lift(decode, word, &mut emitter).unwrap();
    let mut block = BasicBlock::new(BlockId(0), 0);
    block.fragments.push(emitter.finish(control));
    block.terminator = Terminator::Return { target: None };
    let mut function = Function::new(BlockId(0));
    function.insert_block(block);
    function.mark_complete().unwrap();
    let mut program = build_symbolic_program(&function, &ARM64_MANIFEST).unwrap();

    let file = &ARM64_MANIFEST.register_file;
    let g = predicate_register(word);
    let registers = [regmap::scalable_vector(0), regmap::scalable_vector(1), g]
        .map(|register| register_view(register, file).parent);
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
    let before = arena.named_symbol("destination_before", 2048).unwrap();
    let source = arena.named_symbol("source", 2048).unwrap();
    let predicate = arena.named_symbol("predicate", 256).unwrap();
    let initial_bindings =
        HashMap::from_iter(original.into_iter().zip([before, source, predicate]));
    let choice_index = arena.choice_count();
    let context = ExecutionContext::new(
        ExecutionConfig::default(),
        UnsupportedMemoryPolicy,
        access,
        UnsupportedCallPolicy,
        UnsupportedEffectPolicy,
    );
    let report = execute_with_context(&mut program, &context, &initial_bindings);
    let [path] = report.paths.as_slice() else {
        panic!("expected one instruction path");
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
    for (name, value) in [
        ("destination_before", before),
        ("destination_after", after),
        ("source", source),
        ("predicate", predicate),
        ("zero_upper", zero_upper),
    ] {
        builder
            .output(ProofOutputKind::Named(name.to_owned()), value)
            .unwrap();
    }
    builder.definedness_of(after).unwrap();
    ProofObligationArtifact::new(builder.build(&limits).unwrap(), &limits).unwrap()
}

fn predicate_register(word: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::PRED_BASE + ((word >> 10) & 7), regmap::ARCH, 256)
}

fn check_concrete_lanes(
    decode: &DecodeContext<NoDecodeState>,
    word: u32,
    bits: usize,
    expand: bool,
) {
    let bindings = Bindings::configured(2048, 256, SVE, 1, None)
        .unwrap()
        .with_sve2p2(true);
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    let mut source = [0; 32];
    let mut expected = [0; 32];
    let mut mask = [0; 4];
    let mut count = 0;
    for lane in 0..2048 / bits {
        let lane_mask = ((1u128 << bits) - 1) as u64;
        let value = (lane as u64 + 1) & lane_mask;
        source[lane * bits / 64] |= value << (lane * bits % 64);
        if lane % 5 != 2 {
            let predicate_bit = lane * bits / 8;
            mask[predicate_bit / 64] |= 1 << (predicate_bit % 64);
            if expand {
                let packed_value = (count as u64 + 1) & lane_mask;
                expected[lane * bits / 64] |= packed_value << (lane * bits % 64);
            } else {
                expected[count * bits / 64] |= value << (count * bits % 64);
            }
            count += 1;
        }
    }
    let g = predicate_register(word);
    env.set_register(g, BitVector::from_limbs(256, &mask).unwrap())
        .unwrap();
    env.set_register(
        regmap::scalable_vector(0),
        BitVector::from_limbs(2048, &[0xabab; 32]).unwrap(),
    )
    .unwrap();
    env.set_register(
        regmap::scalable_vector(1),
        BitVector::from_limbs(2048, &source).unwrap(),
    )
    .unwrap();
    env.set_register(regmap::REG_STREAMING, BitVector::from_u64(0, 1).unwrap())
        .unwrap();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let control = lift(decode, word, &mut emitter);
    assert!(matches!(
        emitter.finish_vm(control).completion,
        Ok(ReferenceCompletion::Control(_))
    ));
    assert_eq!(
        env.read_register(regmap::scalable_vector(0))
            .unwrap()
            .limbs(),
        &expected
    );
}

fn check_denied(
    decode: &DecodeContext<NoDecodeState>,
    word: u32,
    streaming: bool,
    sve2p2: bool,
    expected: FaultKind,
) {
    let bindings = Bindings::configured(128, 256, SVE | SME, 3, Some(expected))
        .unwrap()
        .with_sve2p2(sve2p2);
    let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
    let old = BitVector::from_limbs(2048, &[0xabab; 32]).unwrap();
    let destination = regmap::scalable_vector(0);
    env.set_register(destination, old.clone()).unwrap();
    env.set_register(
        regmap::REG_STREAMING,
        BitVector::from_u64(u64::from(streaming), 1).unwrap(),
    )
    .unwrap();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let control = lift(decode, word, &mut emitter);
    let report = emitter.finish_vm(control);
    assert!(
        matches!(report.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == expected)
    );
    assert!(report.outcome.state_delta.registers.is_empty());
    assert_eq!(env.read_register(destination).unwrap(), old);
}

fn main() -> io::Result<()> {
    let expand = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--expand") => true,
        Some(other) => panic!("unexpected argument {other}"),
    };
    let base = if expand { EXPAND } else { COMPACT };
    let limits = ResourceLimits::STANDARD;
    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|index| DecodeFeature(index as u16)),
        &limits,
    )
    .unwrap();
    let decode =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .unwrap();
    verify_access_policy();
    let streaming_trap = FaultKind::new(
        "probe.compact.streaming",
        FaultTrigger::Privileged,
        FaultClass::Fault,
    );
    check_denied(&decode, base | (1 << 23), true, expand, streaming_trap);
    let mut output = io::BufWriter::new(io::stdout().lock());
    for (bits, size) in [(8, 0), (16, 1), (32, 2), (64, 3)] {
        let word = base | (size << 22);
        let kind = if expand {
            AccessKind::Expand
        } else if bits < 32 {
            AccessKind::CompactNarrow
        } else {
            AccessKind::Compact
        };
        let needs_sve2p2 = kind != AccessKind::Compact;
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), 0, &decode)
            .unwrap()
            .instruction;
        assert_eq!(
            insn.vector_shape(),
            Some((bits as u16, (2048 / bits) as u16))
        );
        if needs_sve2p2 {
            check_denied(
                &decode,
                word,
                false,
                false,
                arm64::programs::AARCH64_UNDEFINED_INSTRUCTION,
            );
        }
        check_concrete_lanes(&decode, word, bits, expand);
        for (vl, state, sve2p2) in [
            (128, state(SVE, false, 1), needs_sve2p2),
            (256, state(SVE | SME | SME2 | SME2_P2, true, 3), false),
        ] {
            let artifact = prove(
                &decode,
                word,
                PermuteAccess {
                    state,
                    kind,
                    sve2p2,
                },
            );
            serde_json::to_writer(
                &mut output,
                &serde_json::json!({
                    "lane_bits": bits, "vl": vl, "proof": artifact,
                }),
            )?;
            writeln!(output)?;
        }
    }
    output.flush()
}
