//! Completeness of the AVX / AVX2 / 256-bit VEX surface.
//!
//! Every 64-bit VEX encoding whose CPUID feature is AVX, AVX2, FMA, F16C,
//! FMA4, AVX-VNNI, AVX-VNNI-INT, SHA512, SM3/SM4, or AVX-NE-CONVERT must have
//! an authored program. NT stores and approximate reciprocal forms may be
//! opaque. Crypto and NE-CONVERT VEX forms may be opaque dataflow.

use std::collections::BTreeSet;

use architectura::x86::coverage;
use architectura::x86::programs;
use architectura::x86::X86_SEMANTICS;
use architectura_core::SemanticCoverage;
use iced_x86::{Code, CpuidFeature, EncodingKind};

fn is_classic_avx(code: Code) -> bool {
    if code.encoding() != EncodingKind::VEX || !code.op_code().mode64() {
        return false;
    }
    code.cpuid_features().iter().any(|feature| {
        matches!(
            *feature,
            CpuidFeature::AVX
                | CpuidFeature::AVX2
                | CpuidFeature::FMA
                | CpuidFeature::F16C
                | CpuidFeature::FMA4
                | CpuidFeature::AVX_VNNI
                | CpuidFeature::AVX_VNNI_INT8
                | CpuidFeature::AVX_VNNI_INT16
                | CpuidFeature::AVX_NE_CONVERT
                | CpuidFeature::SHA512
                | CpuidFeature::SM3
                | CpuidFeature::SM4
                | CpuidFeature::VAES
                | CpuidFeature::VPCLMULQDQ
                | CpuidFeature::GFNI
        )
    })
}

fn is_ymm(code: Code) -> bool {
    format!("{code:?}").to_ascii_lowercase().contains("ymm")
}

fn mnemonic_of(code: Code) -> String {
    format!("{:?}", code.mnemonic()).to_uppercase()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Exact,
    Partial,
    Opaque,
    Missing,
}

fn classify(code: Code) -> Class {
    let mnemonic = mnemonic_of(code);
    let Some(entry) = X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
    else {
        return Class::Missing;
    };
    if programs::program_for(entry.mnemonic).is_none() && entry.program.is_none() {
        return Class::Missing;
    }
    match coverage::audited_fidelity(entry).coverage {
        SemanticCoverage::Exact => Class::Exact,
        SemanticCoverage::OpaqueDataflow => Class::Opaque,
        SemanticCoverage::MixedPartial
        | SemanticCoverage::Underapproximation
        | SemanticCoverage::ConservativeOverapproximation => Class::Partial,
        _ => Class::Missing,
    }
}

#[test]
fn classic_avx_avx2_encodings_have_programs() {
    let mut missing = Vec::new();
    let mut ymm_gaps = Vec::new();
    let mut all_gaps = Vec::new();
    let mut exact = 0u32;
    let mut ymm_total = 0u32;
    let mut ymm_exact = 0u32;
    let mut avx2_total = 0u32;
    let mut avx2_present = 0u32;
    let mut encodings = 0u32;
    let mut mnemonics = BTreeSet::new();
    let mut vmaskmovdqu = Class::Missing;

    for code in Code::values() {
        if !is_classic_avx(code) {
            continue;
        }
        encodings += 1;
        let mnemonic = mnemonic_of(code);
        mnemonics.insert(mnemonic.clone());
        let ymm = is_ymm(code);
        let avx2 = code.cpuid_features().contains(&CpuidFeature::AVX2);
        if ymm {
            ymm_total += 1;
        }
        if avx2 {
            avx2_total += 1;
        }
        let class = classify(code);
        if mnemonic == "VMASKMOVDQU" {
            vmaskmovdqu = class;
        }
        match class {
            Class::Exact => {
                exact += 1;
                if ymm {
                    ymm_exact += 1;
                }
                if avx2 {
                    avx2_present += 1;
                }
            }
            Class::Partial | Class::Opaque => {
                all_gaps.push(format!("{class:?} {code:?} {mnemonic}"));
                if ymm {
                    ymm_gaps.push(format!("{class:?} {code:?} {mnemonic}"));
                }
                if avx2 {
                    avx2_present += 1;
                }
            }
            Class::Missing => missing.push(format!("{code:?} {mnemonic}")),
        }
    }

    eprintln!(
        "classic AVX/AVX2/FMA/F16C VEX/64: encodings={encodings} mnemonics={} exact={exact} ymm_exact={ymm_exact}/{ymm_total} avx2_present={avx2_present}/{avx2_total}",
        mnemonics.len()
    );
    eprintln!("missing: {missing:?}");
    eprintln!("ymm remaining: {ymm_gaps:?}");
    eprintln!("all remaining ({}): {all_gaps:?}", all_gaps.len());
    assert!(
        ymm_gaps.iter().all(|row| row.starts_with("Opaque ")),
        "YMM arithmetic must be Exact; only NT/RCP may stay opaque: {ymm_gaps:?}"
    );

    assert_eq!(
        missing,
        Vec::<String>::new(),
        "every classic AVX/AVX2 encoding must have an authored program"
    );
    assert_eq!(
        avx2_present, avx2_total,
        "every AVX2 encoding must have a program"
    );
    assert_eq!(
        vmaskmovdqu,
        Class::Exact,
        "VMASKMOVDQU is the AVX form of MASKMOVDQU and must lift as Exact"
    );
    assert_eq!(
        classify(Code::VEX_Vaddps_ymm_ymm_ymmm256),
        Class::Exact,
        "VADDPS ymm must bind MXCSR status and lift"
    );
    assert_eq!(
        classify(Code::VEX_Vminps_ymm_ymm_ymmm256),
        Class::Exact,
        "VMINPS ymm must bind MXCSR status and lift"
    );
    assert_eq!(
        classify(Code::VEX_Vaddss_xmm_xmm_xmmm32),
        Class::Exact,
        "VADDSS must bind MXCSR status and lift"
    );
    assert_eq!(
        classify(Code::VEX_Vfmadd132ss_xmm_xmm_xmmm32),
        Class::Exact,
        "VFMADD132SS must bind MXCSR status and lift"
    );
    assert!(
        ymm_exact >= 200,
        "AVX-256 integer surface should be Exact, got {ymm_exact}/{ymm_total}"
    );
}

#[test]
fn inventory_all_vex64_avx_family() {
    let mut missing = Vec::new();
    let mut gaps = Vec::new();
    let mut by_feat: BTreeSet<String> = BTreeSet::new();
    let mut total = 0u32;
    let mut exact = 0u32;
    let mut ymm_missing = Vec::new();
    for code in Code::values() {
        if code.encoding() != EncodingKind::VEX || !code.op_code().mode64() {
            continue;
        }
        let features = code.cpuid_features();
        let avx_family = features.iter().any(|f| {
            matches!(
                *f,
                CpuidFeature::AVX
                    | CpuidFeature::AVX2
                    | CpuidFeature::FMA
                    | CpuidFeature::F16C
                    | CpuidFeature::AVX_VNNI
                    | CpuidFeature::AVX_VNNI_INT8
                    | CpuidFeature::AVX_VNNI_INT16
                    | CpuidFeature::VAES
                    | CpuidFeature::VPCLMULQDQ
                    | CpuidFeature::GFNI
                    | CpuidFeature::AVX_NE_CONVERT
                    | CpuidFeature::SHA512
                    | CpuidFeature::SM3
                    | CpuidFeature::SM4
                    | CpuidFeature::FMA4
            )
        });
        if !avx_family {
            continue;
        }
        total += 1;
        let mnemonic = mnemonic_of(code);
        let feats: Vec<_> = features.iter().map(|f| format!("{f:?}")).collect();
        by_feat.insert(format!("{mnemonic} {}", feats.join(",")));
        match classify(code) {
            Class::Exact => exact += 1,
            Class::Missing => {
                let row = format!("{code:?} {mnemonic} {feats:?}");
                if is_ymm(code) {
                    ymm_missing.push(row.clone());
                }
                missing.push(row);
            }
            other => {
                let row = format!("{other:?} {code:?} {mnemonic} {feats:?}");
                gaps.push(row);
            }
        }
    }
    eprintln!(
        "vex64 avx-family: total={total} exact={exact} missing={} gaps={}",
        missing.len(),
        gaps.len()
    );
    eprintln!("missing ({}) {missing:?}", missing.len());
    eprintln!("ymm missing ({}) {ymm_missing:?}", ymm_missing.len());
    eprintln!("gaps ({}) {gaps:?}", gaps.len());
}
