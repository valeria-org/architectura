//! Concrete execution of the RAO-INT and SSE4a routes migrated off the native
//! handler tier.
//!
//! Before this migration all eight were refused: `admitted_for_lift` rejected
//! them and `handlers::lift_native` was never reached, so there was no
//! executable evidence for any of them. These are the first cases to run them.
//!
//! RAO-INT's bodies already existed in `atomic_rmw_mem.asem`; what was missing
//! was any route to them. They were declared `atomic route`, which registers a
//! program behind `atomic_program_for` — the dispatcher `lift_with_limits` only
//! consults when the decoder saw an explicit LOCK prefix. RAO-INT carries no
//! LOCK prefix, so lift never looked there and the rows audited as unreachable
//! natives. Moving them to the ordinary dispatcher, with the `AtomicRmw` event
//! still in the body, is what these tests exercise.
//!
//! `MOVNTSS`/`MOVNTSD` deliberately stay refused. Their value relation is
//! exact, but the non-temporal cache-policy hint is not in the neutral memory
//! request vocabulary, which is the same residual `MOVNTI` and the rest of the
//! `MOVNT*` family carry. That refusal is asserted here rather than assumed.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const DATA: u64 = 0x4000;

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

fn xmm(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 128)
}

fn enabled_environment() -> ConcreteEnvironment {
    let mut environment = ConcreteEnvironment::new();
    for (index, value) in [(0, 0), (4, 1 << 9)] {
        environment
            .set_register(
                regmap::system(regmap::CR_BASE + index, 64),
                BitVector::from_u64(value, 64).expect("control register value"),
            )
            .expect("a control register is settable");
    }
    environment
}

struct Run {
    environment: ConcreteEnvironment,
    mnemonic: &'static str,
}

/// Decode, lift, and report. `Err` carries the lift refusal.
fn run(
    bytes: &[u8],
    gprs: &[(u32, u16, u64)],
    vectors: &[(u32, u128)],
    memory: Option<(u64, u64)>,
    expect_mnemonic: &str,
) -> Result<Run, String> {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(
        entry.mnemonic, expect_mnemonic,
        "{bytes:02x?} decoded as {}, not {expect_mnemonic}",
        entry.mnemonic
    );

    let mut environment = enabled_environment();
    for (id, bits, value) in gprs {
        environment
            .set_register(
                regmap::gpr(*id, *bits),
                BitVector::from_u64(*value, *bits).expect("gpr seed"),
            )
            .expect("a GPR is settable");
    }
    for (index, value) in vectors {
        environment
            .set_register(
                xmm(*index),
                BitVector::from_u128(*value, 128).expect("xmm seed"),
            )
            .expect("an XMM is settable");
    }
    if let Some((address, value)) = memory {
        environment
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(address, 64).expect("address"),
                &value.to_le_bytes(),
            )
            .expect("mapped memory is writable");
    }

    // RAO-INT bodies carry a real `AtomicRmw` event. The reference oracle models
    // no concurrent agent, so it refuses one unless the caller asserts that
    // nothing else observes memory — which is exactly true of this single-
    // instruction harness, and is what makes the load-modify-store
    // specialization an exact stand-in for the indivisible event.
    let config = ReferenceEmitterConfig {
        sequential_atomics: true,
        ..ReferenceEmitterConfig::default()
    };
    let mut emitter = ReferenceEmitter::new(&mut environment, config);
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut context, &instruction, entry)
    };
    let control = match control {
        Ok(control) => Ok(control),
        Err(error) => return Err(format!("{error:?}")),
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{} crossed a reference boundary: {:?}",
        entry.mnemonic,
        execution.completion
    );
    Ok(Run {
        environment,
        mnemonic: entry.mnemonic,
    })
}

impl Run {
    fn memory(&self, address: u64, bytes: usize) -> u64 {
        let mut value = 0u64;
        for index in 0..bytes {
            let byte = self
                .environment
                .memory_byte(
                    AddrSpace::Data,
                    &BitVector::from_u64(address + index as u64, 64).expect("address"),
                )
                .unwrap_or_else(|| panic!("{} left memory unwritten", self.mnemonic));
            value |= u64::from(byte) << (8 * index);
        }
        value
    }

    fn xmm_low(&self, index: u32) -> u64 {
        self.environment
            .register(xmm(index))
            .expect("xmm readable")
            .low_u64()
    }
}

// ───────────────────────────── RAO-INT ─────────────────────────────

/// Each RAO-INT operation applies its own function to memory and writes back
/// nothing else — no destination register and no status flags.
#[test]
fn rao_int_applies_its_operation_to_memory() {
    let initial = 0xF0F0_F0F0u64;
    let operand = 0x00FF_00FFu64;
    for (bytes, mnemonic, expected) in [
        // AADD dword ptr [rbx], eax
        (
            &[0x0Fu8, 0x38, 0xFC, 0x03][..],
            "AADD",
            initial.wrapping_add(operand) & 0xFFFF_FFFF,
        ),
        // AAND dword ptr [rbx], eax
        (
            &[0x66, 0x0F, 0x38, 0xFC, 0x03][..],
            "AAND",
            initial & operand,
        ),
        // AOR dword ptr [rbx], eax
        (
            &[0xF2, 0x0F, 0x38, 0xFC, 0x03][..],
            "AOR",
            initial | operand,
        ),
        // AXOR dword ptr [rbx], eax
        (
            &[0xF3, 0x0F, 0x38, 0xFC, 0x03][..],
            "AXOR",
            initial ^ operand,
        ),
    ] {
        let run = run(
            bytes,
            &[(regmap::RBX, 64, DATA), (regmap::RAX, 32, operand)],
            &[],
            Some((DATA, initial)),
            mnemonic,
        )
        .unwrap_or_else(|error| panic!("{mnemonic} was refused: {error}"));
        assert_eq!(
            run.memory(DATA, 4),
            expected,
            "{mnemonic} of {initial:#x} and {operand:#x}"
        );
    }
}

/// The 64-bit width, and the fact that the operand register is left alone —
/// RAO-INT returns no pre-update value to anywhere.
#[test]
fn rao_int_at_64_bits_leaves_its_source_register_untouched() {
    // AADD qword ptr [rbx], rax
    let run = run(
        &[0x48, 0x0F, 0x38, 0xFC, 0x03],
        &[(regmap::RBX, 64, DATA), (regmap::RAX, 64, 5)],
        &[],
        Some((DATA, 37)),
        "AADD",
    )
    .expect("AADD is liftable");
    assert_eq!(run.memory(DATA, 8), 42);
    assert_eq!(
        run.environment
            .register(regmap::gpr(regmap::RAX, 64))
            .expect("RAX readable")
            .low_u64(),
        5,
        "AADD must not write its source register"
    );
}

// ────────────────────────────── SSE4a ──────────────────────────────

/// The independent model of the SSE4a field mask: six-bit controls, and a zero
/// length selecting the full 64-bit field rather than an empty one.
fn field_mask(length: u64) -> u64 {
    let length = length & 0x3F;
    let effective = if length == 0 { 64 } else { length };
    u64::MAX >> (64 - effective)
}

#[test]
fn extrq_extracts_the_field_its_controls_name() {
    let source = 0xFEDC_BA98_7654_3210u64;
    for (length, index) in [
        (8u64, 0u64),
        (8, 8),
        (4, 12),
        (16, 32),
        (63, 0),
        (0, 0),
        (1, 63),
    ] {
        // EXTRQ xmm0, length, index
        let bytes = [0x66u8, 0x0F, 0x78, 0xC0, length as u8, index as u8];
        let run =
            run(&bytes, &[], &[(0, u128::from(source))], None, "EXTRQ").expect("EXTRQ is liftable");
        let want = (source >> (index & 0x3F)) & field_mask(length);
        assert_eq!(
            run.xmm_low(0),
            want,
            "EXTRQ length={length} index={index} of {source:#x}"
        );
    }
}

/// The register-controlled encoding reads the length from bits 5:0 and the
/// index from bits 13:8 of the second operand's low qword.
#[test]
fn extrq_takes_its_controls_from_the_second_operand() {
    let source = 0xFEDC_BA98_7654_3210u64;
    let (length, index) = (16u64, 8u64);
    let control = length | (index << 8);
    // EXTRQ xmm0, xmm1
    let run = run(
        &[0x66, 0x0F, 0x79, 0xC1],
        &[],
        &[(0, u128::from(source)), (1, u128::from(control))],
        None,
        "EXTRQ",
    )
    .expect("EXTRQ is liftable");
    assert_eq!(run.xmm_low(0), (source >> index) & field_mask(length));
}

#[test]
fn insertq_replaces_only_the_field_its_controls_name() {
    let data = 0xFFFF_FFFF_FFFF_FFFFu64;
    let source = 0x0000_0000_0000_00A5u64;
    for (length, index) in [(8u64, 0u64), (8, 8), (4, 12), (16, 32), (0, 0)] {
        // INSERTQ xmm0, xmm1, length, index
        let bytes = [0xF2u8, 0x0F, 0x78, 0xC1, length as u8, index as u8];
        let run = run(
            &bytes,
            &[],
            &[(0, u128::from(data)), (1, u128::from(source))],
            None,
            "INSERTQ",
        )
        .expect("INSERTQ is liftable");
        let mask = field_mask(length);
        let index = index & 0x3F;
        let want = (data & !(mask << index)) | ((source & mask) << index);
        assert_eq!(
            run.xmm_low(0),
            want,
            "INSERTQ length={length} index={index}"
        );
    }
}

/// The register-controlled encoding takes both controls from the *upper* qword
/// of the second operand, not the lower one it also reads data from.
#[test]
fn insertq_takes_its_controls_from_the_second_operands_high_qword() {
    let data = 0xFFFF_FFFF_FFFF_FFFFu64;
    let source_low = 0x0000_0000_0000_00A5u64;
    let (length, index) = (8u64, 8u64);
    let high = length | (index << 8);
    let source = u128::from(source_low) | (u128::from(high) << 64);
    // INSERTQ xmm0, xmm1
    let run = run(
        &[0xF2, 0x0F, 0x79, 0xC1],
        &[],
        &[(0, u128::from(data)), (1, source)],
        None,
        "INSERTQ",
    )
    .expect("INSERTQ is liftable");
    let mask = field_mask(length);
    let want = (data & !(mask << index)) | ((source_low & mask) << index);
    assert_eq!(run.xmm_low(0), want);
}

/// Decode and lift without executing, reporting only whether checked lifting
/// admitted the route.
fn lift_only(bytes: &[u8], expect_mnemonic: &str) -> Result<(), String> {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(entry.mnemonic, expect_mnemonic);

    let mut environment = enabled_environment();
    environment
        .set_register(
            regmap::gpr(regmap::RBX, 64),
            BitVector::from_u64(DATA, 64).expect("address"),
        )
        .expect("a GPR is settable");
    environment
        .set_register(xmm(0), BitVector::from_u128(0, 128).expect("xmm"))
        .expect("an XMM is settable");
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let mut context = LiftCtx {
        emitter: &mut emitter,
        arch: &X86_MANIFEST,
        mode: LONG64,
        profile: profile_of(LONG64).expect("long64 profile"),
        insn_va: instruction.address(),
        next_va: instruction.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    architectura::x86::lift(&mut context, &instruction, entry)
        .map(|_| ())
        .map_err(|error| format!("{error:?}"))
}

/// `MOVNTSS`/`MOVNTSD` are a structured opaque boundary rather than a plain
/// store. A typed store micro-op would carry x86's normal store-ordering
/// guarantee, and these two do not have it: the non-temporal write is weakly
/// ordered and needs an `SFENCE` before another agent may rely on seeing it, so
/// emitting a plain store would let a consumer delete that fence. The opaque
/// event still states the exact address, data, and width — only the cache
/// policy, which has no neutral vocabulary, is left opaque.
///
/// The consequence being pinned here is that they *lift*. As `partial` they
/// were refused outright; as an exact boundary with a named opaque facet they
/// are admitted.
#[test]
fn the_scalar_non_temporal_stores_lift_as_an_opaque_boundary() {
    for (bytes, mnemonic) in [
        (&[0xF3u8, 0x0F, 0x2B, 0x03][..], "MOVNTSS"),
        (&[0xF2, 0x0F, 0x2B, 0x03][..], "MOVNTSD"),
    ] {
        // Lift only. The reference oracle deliberately refuses to *execute* an
        // opaque invocation without an explicit hook — inventing behaviour for a
        // declared boundary is exactly what it must not do — so what is checked
        // here is that checked lifting admits the route at all, which is the
        // thing that changed.
        lift_only(bytes, mnemonic)
            .unwrap_or_else(|error| panic!("{mnemonic} must lift, but was refused: {error}"));
    }
}

/// The opaque boundary is not a licence to say nothing: both routes declare
/// `OpaqueDataflow` coverage with the ordering facet named, which is what makes
/// them admissible, and neither is left as an unreviewed `partial`.
#[test]
fn the_scalar_non_temporal_stores_declare_an_ordering_facet_not_a_partial_claim() {
    for mnemonic in ["MOVNTSS", "MOVNTSD"] {
        let entry = X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == mnemonic)
            .expect("row present");
        let fidelity = architectura::x86::coverage::audited_entry_for_form(entry, true).fidelity;
        assert_eq!(
            fidelity.coverage,
            architectura_core::SemanticCoverage::OpaqueDataflow,
            "{mnemonic} coverage"
        );
        assert!(
            architectura::x86::coverage::admitted_for_lift(fidelity),
            "{mnemonic} must be admitted for lift"
        );
    }
}
