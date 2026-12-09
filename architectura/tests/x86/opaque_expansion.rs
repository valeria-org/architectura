//! AES/SHA and x87 sin/cos stay opaque by default and expand to IR on request.

use architectura::x86::{coverage, programs, X86_SEMANTICS};
use architectura_core::{FpUnOp, OpaqueExpansion, OpaqueIntrinsicTemplateRef};

fn opaque_identity_contains(descriptor: &OpaqueIntrinsicTemplateRef<'_>, needle: &str) -> bool {
    match descriptor {
        OpaqueIntrinsicTemplateRef::Borrowed(spec) => spec.identity.name.contains(needle),
        OpaqueIntrinsicTemplateRef::Owned(spec) => spec.identity.name.contains(needle),
    }
}

#[test]
fn aesenc_stays_opaque_until_crypto_expansion() {
    let compact = programs::program_for("AESENC").expect("AESENC compact");
    let expanded =
        programs::program_for_with_expansion("AESENC", OpaqueExpansion::CRYPTO).expect("AESENC IR");
    assert!(compact.ops.iter().any(|op| matches!(
        op,
        architectura_core::vm::MicroOpRef::OpaqueIntrinsic { .. }
    )));
    assert!(compact.n_slots < expanded.n_slots);
    assert!(expanded
        .ops
        .iter()
        .any(|op| matches!(op, architectura_core::vm::MicroOpRef::Lut { .. })));
}

#[test]
fn sha256rnds2_stays_opaque_until_crypto_expansion() {
    let compact = programs::program_for("SHA256RNDS2").expect("compact");
    let expanded =
        programs::program_for_with_expansion("SHA256RNDS2", OpaqueExpansion::CRYPTO).expect("IR");
    assert!(compact.ops.iter().any(|op| matches!(
        op,
        architectura_core::vm::MicroOpRef::OpaqueIntrinsic { .. }
    )));
    assert!(compact.n_slots < expanded.n_slots);
}

#[test]
fn fsin_stays_opaque_until_math_expansion() {
    let compact = programs::program_for("FSIN").expect("FSIN compact");
    let expanded =
        programs::program_for_with_expansion("FSIN", OpaqueExpansion::MATH).expect("FSIN IR");
    let compact_has_unary_opaque = compact.ops.iter().any(|op| match op {
        architectura_core::vm::MicroOpRef::OpaqueIntrinsic { descriptor, .. } => {
            opaque_identity_contains(descriptor, "transcendental.unary")
        }
        _ => false,
    });
    assert!(compact_has_unary_opaque);
    assert!(expanded.ops.iter().any(|op| matches!(
        op,
        architectura_core::vm::MicroOpRef::FpUnaryEx {
            op: FpUnOp::Sin,
            status: Some(_),
            ..
        }
    )));
}

#[test]
fn default_aes_coverage_is_opaque() {
    let entry = X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == "AESENC")
        .expect("AESENC row");
    assert_eq!(
        coverage::audited_fidelity(entry).coverage,
        architectura_core::SemanticCoverage::OpaqueDataflow
    );
}
