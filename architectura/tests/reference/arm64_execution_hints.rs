//! AArch64 `YIELD` is a form-preservation boundary authored in
//! `archsem-arm64/semantics/execution_hints.asem` (`@preserve_form`). The decoded word
//! must lift through its generated program, preserving one zero-argument
//! scheduler hint without changing architectural registers or flags. Wait,
//! event and synchronization hints preserve a distinct
//! zero-argument guest service and their original decoded instruction.
//!
//! `FCSEL` left the shared core `CondSelect` template for its generated
//! `fp_scalar_arith.asem` program; decoded `FCSEL` words select the right
//! source bits and define the full 128-bit destination.
#![cfg(feature = "arm64-guest")]

use architectura::arm64::{
    decode::{self, Farm64Decoder, FarmInsn},
    profile_of, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::record::ActionRecorder;
use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
    ReferenceExecution,
};
use architectura_core::{
    BinaryMode, ControlTransfer, DecodeContext, DecodeFeature, DecodeTransitionIntent, Decoder,
    EnabledFeatures, InsnView, IrEmitter, LiftCtx, LiftError, NoDecodeState, NoState,
    OpaqueIntrinsic, RecompilationDisposition, RegisterDesc, ResourceLimits, SemEntry,
    SemanticControl,
};

const YIELD: u32 = 0xd503_203f;

const GUEST_HINTS: &[(u32, &str)] = &[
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
    decoded_in(word, &context())
}

fn decoded_in(word: u32, context: &DecodeContext<NoDecodeState>) -> (FarmInsn, &'static SemEntry) {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, context)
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
fn yield_preserves_the_architectural_effects_of_the_preserved_row() {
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
            lifted.outcome.state_delta, legacy.outcome.state_delta,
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
fn wait_event_and_barrier_hints_keep_their_guest_services() {
    for &(word, mnemonic) in GUEST_HINTS {
        let (insn, entry) = decoded(word);
        assert_eq!(entry.mnemonic, mnemonic, "{word:08x}");
        assert_eq!(entry.recompilation, RecompilationDisposition::PreserveForm);
        let mut emitter = ActionRecorder::new();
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
        assert!(control.is_ok(), "{mnemonic}: {control:?}");
        let [operation] = emitter.actions.as_slice() else {
            panic!("{mnemonic} must preserve exactly one guest service");
        };
        let descriptor = operation
            .intrinsic_descriptor()
            .expect("guest hint descriptor");
        assert_eq!(
            descriptor.identity.name,
            format!("aarch64.hint.{}", mnemonic.to_ascii_lowercase())
        );
        assert!(descriptor.inputs.is_empty() && descriptor.outputs.is_empty());
        assert!(descriptor.volatile);
    }
}

/// The model selected the correct scalar in both seed-zero reproductions. The
/// M5 Pro also cleared the rest of Vd. Distinct Q inputs expose stale upper
/// bits from either the old destination or the selected source.
#[test]
fn fcsel_selects_scalar_bits_and_clears_the_rest_of_vd() {
    let limits = ResourceLimits::STANDARD;
    let fp_features = ARM64_MANIFEST
        .extensions
        .iter()
        .enumerate()
        .filter_map(|(i, feature)| {
            matches!(feature.name, "fp" | "neon").then_some(DecodeFeature(i as u16))
        });
    let context = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(fp_features, &limits).unwrap(),
        NoDecodeState,
        &limits,
    )
    .unwrap();
    let vectors = [
        u128::MAX,
        0x1111_2222_3333_4444_7ff4_0000_7fa1_2345,
        0x5555_6666_7777_8888_fff8_0000_ffc5_abcd,
    ];
    for (base, bits) in [(0x1e22_0c20, 32), (0x1e62_0c20, 64)] {
        // EQ and NE each select both sources as Z changes.
        for (condition, z, source) in [
            (0, 0, vectors[2]),
            (0, 1, vectors[1]),
            (1, 0, vectors[1]),
            (1, 1, vectors[2]),
        ] {
            let word = base | (condition << 12);
            let (insn, entry) = decoded_in(word, &context);
            assert_eq!(entry.mnemonic, "FCSEL");
            let bindings =
                architectura::arm64::guest::Bindings::configured(128, 128, 0, 1 << 2, None)
                    .unwrap();
            let mut environment = ConcreteEnvironment::new().with_arm64_bindings(bindings);
            for (index, value) in vectors.iter().copied().enumerate() {
                for width in [bits, 128, 2048] {
                    let register = RegisterDesc::physical(
                        regmap::VEC_BASE + index as u32,
                        regmap::ARCH,
                        width,
                    );
                    environment
                        .set_register(register, BitVector::from_u128(value, width).unwrap())
                        .unwrap();
                }
            }
            environment
                .set_register(regmap::flag(regmap::Z), BitVector::from_u64(z, 1).unwrap())
                .unwrap();
            let mut emitter =
                ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
            let control = architectura::arm64::lift_checked(
                &mut LiftCtx {
                    emitter: &mut emitter,
                    arch: &ARM64_MANIFEST,
                    mode: A64,
                    profile: profile_of(A64).unwrap(),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut NoState,
                },
                &insn,
                entry,
            );
            let execution = emitter.finish_vm(control);
            assert!(
                matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
                "{word:08x}, Z={z}: {:?}",
                execution.completion
            );
            let expected = BitVector::from_u128(source & ((1_u128 << bits) - 1), 128).unwrap();
            let q0 = RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, 128);
            assert_eq!(
                environment.register(q0),
                Some(&expected),
                "{word:08x}, Z={z}"
            );
            let z0 = environment.register(regmap::scalable_vector(0)).unwrap();
            assert_eq!(&z0.limbs()[..2], expected.limbs(), "{word:08x}, Z={z}");
        }
    }
}
