//! AArch64 `YIELD` is a form-preservation boundary authored in
//! `archsem-arm64/semantics/execution_hints.asem` (`@preserve_form`). The decoded word
//! must lift through its generated program and execute exactly as the generic
//! `Pattern::Opaque` row it replaces: the same environment mutations, trace and
//! completion, one zero-argument intrinsic whose descriptor is
//! `OpaqueIntrinsic::pattern_opaque("YIELD")`, and no architectural register or
//! flag change. The wait/event and barrier hints `WFE`, `WFI`, `SEV`, `SEVL`,
//! `ESB`, `PSB CSYNC` and `CSDB` have no program and are refused before any
//! emission.
//!
//! `FCSEL` left the shared core `CondSelect` template for its generated
//! `fp_scalar_arith.asem` program; decoded `FCSEL` words select the right
//! source bits for a taken and an untaken condition.
#![cfg(feature = "arm64-guest")]

use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, ReferenceExecution, ReferenceProgramInput,
};
use architectura_core::{
    BinaryMode, ControlTransfer, DecodeContext, DecodeFeature, DecodeTransitionIntent, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, LiftError, NoDecodeState, NoState,
    OpaqueIntrinsic, OperandView, RecompilationDisposition, ResourceLimits, SemEntry,
    SemanticControl, UnsupportedSemanticsReason,
};

const YIELD: u32 = 0xd503_203f;

const REFUSED_HINTS: &[(u32, &str)] = &[
    (0xd503_205f, "WFE"),
    (0xd503_207f, "WFI"),
    (0xd503_209f, "SEV"),
    (0xd503_20bf, "SEVL"),
    (0xd503_221f, "ESB"),
    (0xd503_223f, "PSB"),
    (0xd503_229f, "CSDB"),
];

const FLAG_CIDS: [u32; 4] = [regmap::N, regmap::Z, regmap::C, regmap::V];

fn context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn decoded(word: u32) -> (FarmInsn, &'static SemEntry) {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context())
        .unwrap_or_else(|error| panic!("{word:08x} decodes: {error:?}"))
        .instruction;
    let index = decode::sem_index(insn.instruction())
        .unwrap_or_else(|| panic!("{word:08x} has a semantic row"));
    (insn, &ARM64_SEMANTICS[usize::from(index.get())])
}

fn seeded_environment() -> ConcreteEnvironment {
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(
            regmap::gpr(0, 64),
            BitVector::from_u64(0x1122_3344_5566_7788, 64).unwrap(),
        )
        .unwrap();
    for cid in FLAG_CIDS {
        environment
            .set_register(regmap::flag(cid), BitVector::from_u64(1, 1).unwrap())
            .unwrap();
    }
    environment
}

/// The emission of the deleted core `Pattern::Opaque` dispatch fallback,
/// reproduced as the oracle: admit the zero-operand `pattern_opaque`
/// descriptor as a preserved form, open the instruction without a semantic
/// site, emit one zero-argument intrinsic and fall through.
fn legacy_opaque_row<E: IrEmitter>(
    context: &mut LiftCtx<E>,
    entry: &SemEntry,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let entry = architectura::arm64::coverage::audited_entry(entry);
    let descriptor = OpaqueIntrinsic::pattern_opaque(entry.mnemonic, 0, entry.clobbers);
    architectura_core::preflight_preserved_opaque_form(
        &*context.emitter,
        entry.mnemonic,
        entry.recompilation,
        &descriptor,
        &ResourceLimits::STANDARD,
    )?;
    context.emitter.begin_instruction();
    context.emitter.set_semantic_site(None);
    context.emitter.set_terminal_semantic_site(None);
    context
        .emitter
        .set_recompilation_disposition(entry.recompilation);
    context.emitter.set_semantic_fidelity(entry.fidelity);
    let outputs = context.emitter.opaque_intrinsic(descriptor, &[]);
    assert!(outputs.is_empty());
    ControlTransfer::fallthrough(DecodeTransitionIntent::Preserve, entry.fidelity)
        .map_err(Into::into)
}

fn execute(word: u32, through_lifter: bool) -> (ReferenceExecution, ConcreteEnvironment) {
    let (insn, entry) = decoded(word);
    let mut environment = seeded_environment();
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        if through_lifter {
            architectura::arm64::lift(&mut context, &insn, entry)
        } else {
            legacy_opaque_row(&mut context, entry)
        }
    };
    assert!(control.is_ok(), "{word:08x} must lift: {control:?}");
    let execution = emitter.finish_vm(control);
    (execution, environment)
}

#[test]
fn yield_executes_exactly_as_the_preserved_opaque_row() {
    for (word, mnemonic) in [(YIELD, "YIELD")] {
        let (_, entry) = decoded(word);
        assert_eq!(entry.mnemonic, mnemonic, "{word:08x}");
        assert_eq!(
            entry.recompilation,
            RecompilationDisposition::PreserveForm,
            "{mnemonic}"
        );

        let (lifted, lifted_environment) = execute(word, true);
        let (legacy, legacy_environment) = execute(word, false);
        assert_eq!(
            format!("{:?}", lifted.outcome),
            format!("{:?}", legacy.outcome),
            "{mnemonic}"
        );
        assert_eq!(
            format!("{:?}", lifted.trace),
            format!("{:?}", legacy.trace),
            "{mnemonic}"
        );
        assert_eq!(
            format!("{:?}", lifted.completion),
            format!("{:?}", legacy.completion),
            "{mnemonic}"
        );

        let seeded = seeded_environment();
        let mut observed = vec![regmap::gpr(0, 64)];
        observed.extend(FLAG_CIDS.map(regmap::flag));
        for register in observed {
            assert_eq!(
                lifted_environment.register(register),
                seeded.register(register),
                "{mnemonic}"
            );
            assert_eq!(
                legacy_environment.register(register),
                seeded.register(register),
                "{mnemonic}"
            );
        }
    }
}

#[test]
fn wait_event_and_barrier_hints_are_refused_before_emission() {
    for &(word, mnemonic) in REFUSED_HINTS {
        let (insn, entry) = decoded(word);
        assert_eq!(entry.mnemonic, mnemonic, "{word:08x}");
        assert!(programs::program_for(mnemonic).is_none(), "{mnemonic}");
        let mut environment = seeded_environment();
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: profile_of(A64).expect("A64 profile"),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura::arm64::lift(&mut context, &insn, entry)
        };
        assert!(
            matches!(
                &control,
                Err(LiftError::UnsupportedSemantics(unsupported))
                    if unsupported.reason == UnsupportedSemanticsReason::MissingProgram
            ),
            "{mnemonic}: {control:?}"
        );
        let execution = emitter.finish_vm(control);
        assert!(
            execution.trace.is_empty(),
            "{mnemonic}: {:?}",
            execution.trace
        );
        let seeded = seeded_environment();
        assert_eq!(
            environment.register(regmap::gpr(0, 64)),
            seeded.register(regmap::gpr(0, 64)),
            "{mnemonic}"
        );
    }
}

/// `FCSEL Dd, Dn, Dm, cond` / `FCSEL Sd, Sn, Sm, cond` with NZCV = 0b0100
/// (Z set): `EQ` takes `Dn`, `NE` takes `Dm`. The select is a bit copy, so the
/// payloads are arbitrary non-canonical NaN bit patterns. The decoded word's
/// row must resolve to its generated program, which runs on the decoded form
/// (the V-over-Z write extent is covered by `neon_vector_state`'s own tests).
#[test]
fn fcsel_selects_the_condition_chosen_source_bits() {
    // (base word with Rd=0, Rn=1, Rm=2, width)
    for (base, bits) in [
        (0x1e60_0c20_u32 | (2 << 16), 64_u16),
        (0x1e20_0c20 | (2 << 16), 32),
    ] {
        for (cond, takes_n) in [(0b0000_u32, true), (0b0001, false)] {
            let word = base | (cond << 12);
            let (insn, entry) = decoded(word);
            assert_eq!(entry.mnemonic, "FCSEL", "{word:08x}");
            let program = programs::program_for(entry.mnemonic)
                .expect("FCSEL resolves to its generated program");
            let n_value = 0x7ff4_0000_dead_beef_u64 & (u64::MAX >> (64 - bits));
            let m_value = 0xfff8_1234_5678_9abc_u64 & (u64::MAX >> (64 - bits));
            let mut environment = ConcreteEnvironment::new();
            let register = |index: usize| match insn.operand(index) {
                OperandView::Register(register) => register,
                other => panic!("{word:08x} operand {index} is not a register: {other:?}"),
            };
            for (index, value) in [(1, n_value), (2, m_value)] {
                environment
                    .set_register(register(index), BitVector::from_u64(value, bits).unwrap())
                    .unwrap();
            }
            for (i, cid) in FLAG_CIDS.into_iter().enumerate() {
                environment
                    .set_register(
                        regmap::flag(cid),
                        BitVector::from_u64(u64::from((0b0100_u8 >> (3 - i)) & 1), 1).unwrap(),
                    )
                    .unwrap();
            }
            let mut state = NoState;
            let execution = execute_sem_program(
                &mut environment,
                ReferenceEmitterConfig::default(),
                ReferenceProgramInput {
                    program,
                    arch: &ARM64_MANIFEST,
                    mode: A64,
                    profile: profile_of(A64).expect("A64 profile"),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                    insn: &insn,
                    entry,
                },
            );
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                "{word:08x}: {:?}",
                execution.completion
            );
            let expected = if takes_n { n_value } else { m_value };
            assert_eq!(
                environment
                    .register(register(0))
                    .unwrap_or_else(|| panic!("{word:08x} wrote no destination"))
                    .low_u64(),
                expected,
                "{word:08x}"
            );
        }
    }
}
