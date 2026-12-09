//! The non-temporal and direct-store family as a structured opaque boundary.
//!
//! Every one of these emitted a typed load or store micro-op, which is the one
//! thing they must not do: an ordinary x86 store carries the architecture's
//! store-ordering guarantee and a non-temporal store does not, so a consumer
//! that believed the typed store could delete the `SFENCE` the architecture
//! requires. `MOVNTDQA`/`VMOVNTDQA` are the same hazard in the load direction.
//!
//! The fix is not to weaken the model. Each route now declares a memory event
//! with the exact address, data, width, address space, and endianness, and with
//! the ordering marked `unordered` — only the cache policy, which has no
//! neutral vocabulary, is opaque. That is an exact boundary with a named facet
//! rather than an approximation, which is what makes it admissible.
//!
//! The consequence pinned here: twelve of these were refused by checked lifting
//! and now lift, and `MOVNTQ` — which was previously labelled *exact* and
//! admitted, asserting an ordering guarantee it does not have — is no longer
//! making that claim.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, RegisterDesc, ResourceLimits, SemanticCoverage,
};

/// Every route this file covers, with an encoding that decodes to it.
/// `RBX` holds the address in each; the register operands are seeded.
const ROUTES: &[(&str, &[u8])] = &[
    // MOVNTI dword ptr [rbx], eax
    ("MOVNTI", &[0x0F, 0xC3, 0x03]),
    // MOVDIRI dword ptr [rbx], eax
    ("MOVDIRI", &[0x0F, 0x38, 0xF9, 0x03]),
    // MOVNTPS xmmword ptr [rbx], xmm0
    ("MOVNTPS", &[0x0F, 0x2B, 0x03]),
    // MOVNTPD xmmword ptr [rbx], xmm0
    ("MOVNTPD", &[0x66, 0x0F, 0x2B, 0x03]),
    // MOVNTDQ xmmword ptr [rbx], xmm0
    ("MOVNTDQ", &[0x66, 0x0F, 0xE7, 0x03]),
    // MOVNTQ qword ptr [rbx], mm0
    ("MOVNTQ", &[0x0F, 0xE7, 0x03]),
    // MOVNTDQA xmm0, xmmword ptr [rbx]
    ("MOVNTDQA", &[0x66, 0x0F, 0x38, 0x2A, 0x03]),
    // VMOVNTDQ xmmword ptr [rbx], xmm0
    ("VMOVNTDQ", &[0xC5, 0xF9, 0xE7, 0x03]),
    // VMOVNTPS xmmword ptr [rbx], xmm0
    ("VMOVNTPS", &[0xC5, 0xF8, 0x2B, 0x03]),
    // VMOVNTPD xmmword ptr [rbx], xmm0
    ("VMOVNTPD", &[0xC5, 0xF9, 0x2B, 0x03]),
    // VMOVNTDQA xmm0, xmmword ptr [rbx]
    ("VMOVNTDQA", &[0xC4, 0xE2, 0x79, 0x2A, 0x03]),
    // MOVNTSS dword ptr [rbx], xmm0
    ("MOVNTSS", &[0xF3, 0x0F, 0x2B, 0x03]),
    // MOVNTSD qword ptr [rbx], xmm0
    ("MOVNTSD", &[0xF2, 0x0F, 0x2B, 0x03]),
];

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

/// Decode and lift without executing. The reference oracle deliberately refuses
/// to *execute* an opaque invocation without an explicit hook — inventing
/// behaviour for a declared boundary is exactly what it must not do — so what is
/// checked is that checked lifting admits the route at all.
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
    assert_eq!(
        entry.mnemonic, expect_mnemonic,
        "{bytes:02x?} decoded as {}, not {expect_mnemonic}",
        entry.mnemonic
    );

    let mut environment = ConcreteEnvironment::new();
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 9) | (1 << 18)),
        (regmap::XCR0, 0xe7),
    ] {
        environment
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    environment
        .set_register(
            regmap::gpr(regmap::RBX, 64),
            BitVector::from_u64(0x4000, 64).expect("address"),
        )
        .expect("a GPR is settable");
    environment
        .set_register(
            regmap::gpr(regmap::RAX, 64),
            BitVector::from_u64(0x1234_5678, 64).expect("value"),
        )
        .expect("a GPR is settable");
    for bits in [32u16, 64] {
        let _ = environment.set_register(
            regmap::gpr(regmap::RAX, bits),
            BitVector::from_u64(0x1234_5678, bits).expect("value"),
        );
    }
    for width in [64u16, 128, 256] {
        let _ = environment.set_register(
            RegisterDesc::physical(regmap::VEC_BASE, regmap::ARCH, width),
            BitVector::from_u64(0xDEAD_BEEF, width).expect("vector seed"),
        );
    }
    let _ = environment.set_register(
        RegisterDesc::physical(regmap::MMX_BASE, regmap::ARCH, 64),
        BitVector::from_u64(0xDEAD_BEEF, 64).expect("mmx seed"),
    );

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

#[test]
fn every_non_temporal_route_is_admitted_for_lift() {
    for (mnemonic, bytes) in ROUTES {
        lift_only(bytes, mnemonic)
            .unwrap_or_else(|error| panic!("{mnemonic} must lift, but was refused: {error}"));
    }
}

/// The claim behind the admission: an exact opaque boundary, not a partial
/// approximation and not a silent `exact` that would assert ordering.
#[test]
fn every_non_temporal_route_declares_an_opaque_boundary() {
    for (mnemonic, _) in ROUTES {
        let entry = X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == *mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} row present"));
        let fidelity = architectura::x86::coverage::audited_entry_for_form(entry, true).fidelity;
        assert_eq!(
            fidelity.coverage,
            SemanticCoverage::OpaqueDataflow,
            "{mnemonic} must be a declared opaque boundary, not {:?}",
            fidelity.coverage
        );
        assert!(
            architectura::x86::coverage::admitted_for_lift(fidelity),
            "{mnemonic} must be admitted for lift"
        );
    }
}

/// `MOVNTQ` is the case that was actively wrong rather than merely refused: it
/// shared `plain_moves.asem`'s typed-store template and was labelled *exact*,
/// so it asserted the store ordering it does not have. Nothing else in the
/// family claimed `Exact`, which is why this one is pinned by name.
#[test]
fn movntq_no_longer_claims_exact_store_ordering() {
    let entry = X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == "MOVNTQ")
        .expect("MOVNTQ row");
    let fidelity = architectura::x86::coverage::audited_entry_for_form(entry, true).fidelity;
    assert_ne!(
        fidelity.coverage,
        SemanticCoverage::Exact,
        "MOVNTQ must not claim exact coverage: its store is weakly ordered"
    );
}

/// The ordinary moves that shared the retired template keep their exact typed
/// relation — the boundary is scoped to the non-temporal routes, not to
/// `plain_moves.asem` as a whole.
#[test]
fn the_ordinary_moves_that_shared_the_template_are_still_exact() {
    for mnemonic in ["MOVAPS", "MOVDQA", "MOVDQU", "VMOVDQA", "VMOVDQU", "LDDQU"] {
        let entry = X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} row present"));
        let fidelity = architectura::x86::coverage::audited_entry_for_form(entry, true).fidelity;
        assert_eq!(
            fidelity.coverage,
            SemanticCoverage::Exact,
            "{mnemonic} must stay exact"
        );
    }
}
