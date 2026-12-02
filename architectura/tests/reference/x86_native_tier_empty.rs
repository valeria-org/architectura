//! The x86 native-handler tier is empty.
//!
//! `Pattern::Native` routed an instruction to a hand-written Rust provider in
//! the since-deleted `archsem-x86/src/handlers.rs`. Every such row now
//! resolves through an authored ASEM program instead, and no decoder contract
//! is derived from an admission descriptor.
//!
//! The last eighteen were the ones whose architectural state genuinely is not
//! modeled — Key Locker's IWKey, the segment descriptor tables, and
//! MOVDIR64B's 64-byte atomicity. They did not become exact; they became
//! *declared*. A structured opaque boundary states the operands, the memory
//! events, and — for the routes that have one — the exact flag contract, and
//! leaves only the unmodeled state opaque. That is admissible where the native
//! tier was not: six of the eighteen previously audited `Absent`, meaning
//! checked lifting had nothing at all to offer.

use architectura::x86::X86_SEMANTICS;
use architectura_core::SemanticCoverage;

/// Every route that left the native tier in this migration.
const MIGRATED: &[&str] = &[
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
    "LAR",
    "LSL",
    "VERR",
    "VERW",
    "LFS",
    "LSS",
    "MOVDIR64B",
];

/// The legacy-MMX rows whose every encoding names an MMX register and that
/// once lifted only through the Rust `mmx.rs` provider; they now route by
/// mnemonic to `archsem-x86/semantics/mmx.asem`.
const MMX_ROWS: &[&str] = &[
    "EMMS",
    "FEMMS",
    "PFADD",
    "PFSUB",
    "PFSUBR",
    "PFMUL",
    "PFMAX",
    "PFMIN",
    "PFCMPEQ",
    "PFCMPGE",
    "PFCMPGT",
    "PFACC",
    "PFNACC",
    "PFPNACC",
    "PF2ID",
    "PF2IW",
    "PADDSIW",
    "PSUBSIW",
    "PMULHRIW",
    "PMULHRW_CYRIX",
    "PAVEB",
    "PMAGW",
    "PDISTIB",
    "PMACHRIW",
    "PMVZB",
    "PMVNZB",
    "PMVLZB",
    "PMVGEZB",
];

/// No row resolves through a native tier: every `Pattern::Native` row has an
/// authored program. The x87/SSE state-image rows resolve to their canonical
/// generated route (`x87_projection::canonical_state_image_route` into
/// `archsem-x86/semantics/x87_state_image.asem`), which `lift_with_limits` refines per
/// decoded form through `x87_projection::state_image_route`. The x87
/// data/control rows and the legacy-MMX rows are programs too.
#[test]
fn no_x86_row_resolves_through_the_native_tier() {
    let unshadowed: Vec<&str> = X86_SEMANTICS
        .iter()
        .filter(|entry| format!("{:?}", entry.pattern) == "Native")
        .filter(|entry| architectura::x86::programs::program_for(entry.mnemonic).is_none())
        .map(|entry| entry.mnemonic)
        .collect();
    assert!(
        unshadowed.is_empty(),
        "these rows have no authored program: {unshadowed:?}"
    );

    for mnemonic in MMX_ROWS {
        let entry = X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == *mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} row present"));
        assert!(
            architectura::x86::programs::program_for(mnemonic).is_some(),
            "{mnemonic} must route to its `mmx.asem` program"
        );
        assert_eq!(
            entry.fidelity.coverage,
            SemanticCoverage::Exact,
            "{mnemonic} must carry a reviewed exact fidelity on its row"
        );
        assert_eq!(
            architectura::x86::coverage::audited_entry_for_form(entry, true).fidelity,
            entry.fidelity,
            "{mnemonic}"
        );
    }

    for mnemonic in architectura::x86::x87_projection::STATE_IMAGE_ROWS {
        assert!(
            X86_SEMANTICS
                .iter()
                .any(|entry| entry.mnemonic == *mnemonic),
            "{mnemonic} row present"
        );
        let route = architectura::x86::x87_projection::canonical_state_image_route(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} has a canonical route"));
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} resolves to a generated program"));
        assert!(
            core::ptr::eq(
                program,
                architectura::x86::x87_projection::state_image_program(route)
                    .expect("canonical route is generated")
            ),
            "{mnemonic} must resolve to its canonical route {route}"
        );
    }
}

/// No x86 row is `Absent` any more — the label that meant checked lifting had
/// nothing to offer. `VERR`, `VERW`, `LFS`, `LSS`, and `MOVDIR64B` were the
/// last of them.
#[test]
fn no_x86_row_is_absent() {
    let absent: Vec<&str> = X86_SEMANTICS
        .iter()
        .filter(|entry| {
            architectura::x86::coverage::audited_entry_for_form(entry, true)
                .fidelity
                .coverage
                == SemanticCoverage::Unsupported
        })
        .map(|entry| entry.mnemonic)
        .collect();
    assert!(
        absent.is_empty(),
        "x86 rows still labelled absent: {absent:?}"
    );
}

#[test]
fn every_migrated_route_is_a_declared_opaque_boundary_and_is_admitted() {
    for mnemonic in MIGRATED {
        let entry = X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == *mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} row present"));
        assert!(
            architectura::x86::programs::program_for(mnemonic).is_some(),
            "{mnemonic} must have an authored program"
        );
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

/// The flag contract is the part of Key Locker that is *not* opaque, and it is
/// the part a clobber list could not state. `AES*KL` and `LOADIWKEY` put their
/// result in ZF and clear the other five; `ENCODEKEY128/256` clear all six. A
/// flag left unwritten would read as architecturally preserved, which is the
/// opposite of what these instructions do, so every program must write all six.
#[test]
fn the_key_locker_routes_write_all_six_arithmetic_flags() {
    use architectura_core::vm::MicroOpRef;

    for mnemonic in MIGRATED.iter().take(11) {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let written: std::collections::BTreeSet<String> = program
            .ops
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::WriteFlag { flag, .. } => Some(format!("{flag:?}")),
                _ => None,
            })
            .collect();
        assert_eq!(
            written.len(),
            6,
            "{mnemonic} writes {written:?}; all six arithmetic flags are architecturally defined"
        );
    }
}
