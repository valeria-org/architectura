//! Export symbolic paths for the decoded SVE predicated divide forms.

use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::{self, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::ir::{register_view, BasicBlock, BlockId, Function, RtlEmitter, Terminator};
use architectura::symex::{
    build_symbolic_program, execute_with_context, ExecutionConfig, ExecutionContext, ExprArena,
    ExprId, IntrinsicCall, IntrinsicDecision, IntrinsicPolicy, PathExit, PolicyError,
    ProofObligationArtifact, ProofObligationBuilder, ProofObligationLimits, ProofOutputKind,
    SymbolicStateDelta, SymbolicTarget, SymbolicTerminator, UnsupportedCallPolicy,
    UnsupportedEffectPolicy, UnsupportedMemoryPolicy,
};
use architectura_core::{
    BinaryMode, ChoiceId, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView,
    LiftCtx, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};
use std::collections::HashMap;
use std::io::{self, Write};

const FORMS: [(&str, u32); 4] = [
    ("SDIV", 0x0494_0020),
    ("SDIVR", 0x0496_0020),
    ("UDIV", 0x0495_0020),
    ("UDIVR", 0x0497_0020),
];

struct VectorLength(ExprId);

impl IntrinsicPolicy<UnsupportedMemoryPolicy> for VectorLength {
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
        assert_eq!(call.result_widths, [16]);
        let [access] = call.arguments else {
            panic!("expected one SVE access parameter");
        };
        assert_eq!(arena.constant_u64(*access)?, Some(0));
        Ok(IntrinsicDecision::Results(vec![self.0]))
    }
}

fn prove(decode: &DecodeContext<NoDecodeState>, word: u32) -> ProofObligationArtifact {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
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

    let file = &ARM64_MANIFEST.register_file;
    let predicate = RegisterDesc::physical(regmap::PRED_BASE, regmap::ARCH, 256);
    let registers = [
        regmap::scalable_vector(0),
        regmap::scalable_vector(1),
        predicate,
    ]
    .map(|reg| register_view(reg, file).parent);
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
    let destination = arena.named_symbol("destination_before", 2048).unwrap();
    let source = arena.named_symbol("source", 2048).unwrap();
    let predicate = arena.named_symbol("predicate", 256).unwrap();
    let active_vl = arena.named_symbol("active_vl", 16).unwrap();
    let initial_bindings =
        HashMap::from_iter(original.into_iter().zip([destination, source, predicate]));
    let choice_index = arena.choice_count();
    let context = ExecutionContext::new(
        ExecutionConfig::default(),
        UnsupportedMemoryPolicy,
        VectorLength(active_vl),
        UnsupportedCallPolicy,
        UnsupportedEffectPolicy,
    );
    let report = execute_with_context(&mut program, &context, &initial_bindings);
    let [path] = report.paths.as_slice() else {
        panic!("expected one SVE path");
    };
    assert!(
        matches!(path.exit, PathExit::Return { target: None }),
        "{path:?}"
    );
    assert_eq!(program.arena().choice_count(), choice_index + 1);
    let zero_upper = program
        .arena()
        .choice_expr(ChoiceId(choice_index as u32))
        .unwrap();
    let SymbolicStateDelta::Complete { registers: updated } = &path.state_delta else {
        panic!("expected complete state");
    };
    assert_eq!(updated.len(), 1);
    let after = updated[&registers[0]].after.unwrap();
    assert_eq!(updated[&registers[0]].before, Some(destination));
    let limits = ProofObligationLimits::default();
    let mut builder = ProofObligationBuilder::from_path(program.arena(), path);
    for (name, value) in [
        ("destination_before", destination),
        ("destination_after", after),
        ("source", source),
        ("predicate", predicate),
        ("active_vl", active_vl),
        ("zero_upper", zero_upper),
    ] {
        builder
            .output(ProofOutputKind::Named(name.to_owned()), value)
            .unwrap();
    }
    builder.definedness_of(after).unwrap();
    ProofObligationArtifact::new(builder.build(&limits).unwrap(), &limits).unwrap()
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
    for bits in [32, 64] {
        for (mnemonic, base_word) in FORMS {
            let word = base_word | if bits == 64 { 1 << 22 } else { 0 };
            let artifact = prove(&decode, word);
            serde_json::to_writer(
                &mut output,
                &serde_json::json!({ "instruction": mnemonic, "lane_bits": bits, "proof": artifact }),
            )?;
            writeln!(output)?;
        }
    }
    output.flush()
}
