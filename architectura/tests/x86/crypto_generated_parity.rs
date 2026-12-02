//! Crypto route dispatch and EVEX-form coverage.
//!
//! Every AES/SHA/CRC32 route is authored in `semantics/x86/crypto.asem`; these
//! tests pin dispatch to the generated streams and the VAES masked writes that
//! EVEX merge/zero semantics require.

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_crypto {
    include!(concat!(env!("OUT_DIR"), "/x86/crypto_programs.rs"));
}

use architectura::x86::programs;
use architectura_core::display_sem_program;

/// The AES/SHA routes dispatch to their compact opaque form unless the crypto
/// expansion is requested; the generated dataflow streams are that expansion.
const CRYPTO: architectura_core::OpaqueExpansion = architectura_core::OpaqueExpansion {
    crypto: true,
    math: false,
};

fn rendered(program: &architectura_core::SemProgram) -> String {
    display_sem_program(program).to_string()
}

#[test]
fn sha_and_crc32_routes_dispatch_to_the_generated_streams() {
    for (mnemonic, generated) in [
        ("CRC32", &generated_crypto::CRC32),
        ("SHA1NEXTE", &generated_crypto::SHA1NEXTE),
        ("SHA1MSG1", &generated_crypto::SHA1MSG1),
        ("SHA1MSG2", &generated_crypto::SHA1MSG2),
        ("SHA1RNDS4", &generated_crypto::SHA1RNDS4),
        ("SHA256MSG1", &generated_crypto::SHA256MSG1),
        ("SHA256MSG2", &generated_crypto::SHA256MSG2),
        ("SHA256RNDS2", &generated_crypto::SHA256RNDS2),
    ] {
        assert!(
            rendered(programs::program_for_with_expansion(mnemonic, CRYPTO).unwrap())
                == rendered(generated),
            "{mnemonic}: dispatch stream differs from the generated route"
        );
    }
}

#[test]
fn aes_routes_are_generated_dataflow_programs() {
    for (mnemonic, generated) in [
        ("AESENC", &generated_crypto::AESENC),
        ("AESENCLAST", &generated_crypto::AESENCLAST),
        ("AESDEC", &generated_crypto::AESDEC),
        ("AESDECLAST", &generated_crypto::AESDECLAST),
        ("AESIMC", &generated_crypto::AESIMC),
        ("AESKEYGENASSIST", &generated_crypto::AESKEYGENASSIST),
    ] {
        assert!(
            rendered(programs::program_for_with_expansion(mnemonic, CRYPTO).unwrap())
                == rendered(generated),
            "{mnemonic}: dispatch stream differs from the generated route"
        );
    }
}

#[test]
fn aes_round_and_keyassist_routes_are_lut_dataflow() {
    for (mnemonic, generated) in [
        ("AESENC", &generated_crypto::AESENC),
        ("AESENCLAST", &generated_crypto::AESENCLAST),
        ("AESDEC", &generated_crypto::AESDEC),
        ("AESDECLAST", &generated_crypto::AESDECLAST),
        ("AESKEYGENASSIST", &generated_crypto::AESKEYGENASSIST),
        ("VAESENC", &generated_crypto::VAESENC),
        ("VAESENCLAST", &generated_crypto::VAESENCLAST),
        ("VAESDEC", &generated_crypto::VAESDEC),
        ("VAESDECLAST", &generated_crypto::VAESDECLAST),
        ("VAESKEYGENASSIST", &generated_crypto::VAESKEYGENASSIST),
    ] {
        let stream = rendered(generated);
        assert!(
            stream.contains("Lut"),
            "{mnemonic}: missing AES table lookup"
        );
        assert!(
            !stream.contains("OpaqueIntrinsic"),
            "{mnemonic}: AES dataflow must not retain an opaque intrinsic"
        );
    }
}

/// Key Locker is the deliberate counterpart to the LUT dataflow above.
///
/// The AES round instructions expand into a table-lookup dataflow with no
/// opaque intrinsic left in the stream, because their key is an ordinary
/// operand. The Key Locker forms cannot: their round keys exist only inside a
/// handle wrapped by IWKey, which software can never read back, so a dataflow
/// model would have to invent the key. They must stay an opaque boundary.
///
/// This used to be asserted as `program_for(..).is_none()` — that is, by keeping
/// them on the native handler tier. They are now authored in
/// `semantics/x86/keylocker.asem`, so the boundary is declared in source and
/// checked rather than implied by the absence of a program. The property worth
/// pinning is unchanged: an opaque intrinsic, and no AES table lookup.
#[test]
fn keylocker_routes_are_opaque_boundaries_not_aes_dataflow() {
    for mnemonic in [
        "LOADIWKEY",
        "ENCODEKEY128",
        "ENCODEKEY256",
        "AESENC128KL",
        "AESDEC128KL",
        "AESENC256KL",
        "AESDEC256KL",
        "AESENCWIDE128KL",
        "AESDECWIDE128KL",
        "AESENCWIDE256KL",
        "AESDECWIDE256KL",
    ] {
        let program = programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic}: must have an authored program"));
        let stream = rendered(program);
        assert!(
            stream.contains("OpaqueIntrinsic"),
            "{mnemonic}: the handle-wrapped key must stay behind an opaque boundary"
        );
        assert!(
            !stream.contains("Lut"),
            "{mnemonic}: must not expand into AES table-lookup dataflow — the round \
             key is not available to model"
        );
    }
}

#[test]
fn vaes_routes_are_generated_and_have_masked_writes() {
    for (mnemonic, generated) in [
        ("VAESENC", &generated_crypto::VAESENC),
        ("VAESENCLAST", &generated_crypto::VAESENCLAST),
        ("VAESDEC", &generated_crypto::VAESDEC),
        ("VAESDECLAST", &generated_crypto::VAESDECLAST),
    ] {
        assert!(
            rendered(generated).contains("WriteMasked"),
            "{mnemonic}: VAES must retain EVEX mask merge/zero behavior"
        );
        assert!(
            rendered(programs::program_for_with_expansion(mnemonic, CRYPTO).unwrap())
                == rendered(generated),
            "{mnemonic}: dispatch stream differs from the generated route"
        );
    }
}

#[test]
fn evex_vaes_decoder_catalog_is_complete() {
    for (decoder, width_feature) in [
        ("EVEX_Vaesenc_xmm_xmm_xmmm128", "avx512vl"),
        ("EVEX_Vaesenc_ymm_ymm_ymmm256", "avx512vl"),
        ("EVEX_Vaesenc_zmm_zmm_zmmm512", "avx512f"),
        ("EVEX_Vaesenclast_xmm_xmm_xmmm128", "avx512vl"),
        ("EVEX_Vaesenclast_ymm_ymm_ymmm256", "avx512vl"),
        ("EVEX_Vaesenclast_zmm_zmm_zmmm512", "avx512f"),
        ("EVEX_Vaesdec_xmm_xmm_xmmm128", "avx512vl"),
        ("EVEX_Vaesdec_ymm_ymm_ymmm256", "avx512vl"),
        ("EVEX_Vaesdec_zmm_zmm_zmmm512", "avx512f"),
        ("EVEX_Vaesdeclast_xmm_xmm_xmmm128", "avx512vl"),
        ("EVEX_Vaesdeclast_ymm_ymm_ymmm256", "avx512vl"),
        ("EVEX_Vaesdeclast_zmm_zmm_zmmm512", "avx512f"),
    ] {
        let form = generated_crypto::form_for_decoder(decoder)
            .unwrap_or_else(|| panic!("missing generated crypto form {decoder}"));
        assert_eq!(form.family, "evex", "{decoder}");
        assert!(form.features.contains(&"vaes"), "{decoder}: VAES feature");
        assert!(
            form.features.contains(&width_feature),
            "{decoder}: missing width-specific AVX-512 feature"
        );
    }
}
