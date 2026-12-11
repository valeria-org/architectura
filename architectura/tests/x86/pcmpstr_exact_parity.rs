//! Dispatch and shape pinning for the four SSE4.2 packed string compares.
//!
//! **What this proves, precisely.** `generated_pcmpstr` is a *second*
//! instantiation of `src/generated/pcmpstr_programs.rs`, included by `#[path]`,
//! and `programs::PCMPESTRI` is the crate's re-export of the first. Comparing
//! them catches `programs.rs` shadowing the generated module with a divergent
//! hand-written static — it does **not** and cannot detect a change to the
//! semantics, because rewriting `pcmpstr.asem` regenerates both sides
//! identically.
//!
//! This file used to be headed "exact structural parity between the handwritten
//! SSE4.2 string programs and their Asem-generated replacements", with the note
//! that "the integration owner can switch routes after this comparison is green".
//! The routes were switched — `programs.rs` does
//! `pub use generated_pcmpstr_programs::{..}` — so the hand-written stream stopped
//! being a comparand, and that stated purpose has been dead ever since. The
//! hand-written programs still exist in a private `mod legacy_pcmpstr`, which
//! nothing references.
//!
//! Semantic change is caught elsewhere: value equivalence across the
//! `flags`-block rewrite by executing against a frozen pre-rewrite snapshot in
//! `archsem-ref/tests/flag_migration_pcmpstr.rs`, and the phase-machine shape by
//! `archsem-lang/tests/pcmpstr_parity.rs`.

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_pcmpstr {
    include!(concat!(env!("OUT_DIR"), "/x86/pcmpstr_programs.rs"));
}

use architectura::x86::programs;
use architectura_core::display_sem_program;

fn rendered(program: &architectura_core::SemProgram) -> String {
    display_sem_program(program).to_string()
}

#[test]
fn all_four_routes_resolve_to_the_checked_in_generated_streams() {
    // Slot counts are the compiler's allocation now that `pcmpstr.asem` pins
    // none; the STRM forms do not materialize the index-only constant, and the
    // SSE activation check adds six.
    for (mnemonic, routed, generated, slots) in [
        (
            "PCMPESTRI",
            &programs::PCMPESTRI,
            &generated_pcmpstr::PCMPESTRI,
            54,
        ),
        (
            "PCMPESTRM",
            &programs::PCMPESTRM,
            &generated_pcmpstr::PCMPESTRM,
            53,
        ),
        (
            "PCMPISTRI",
            &programs::PCMPISTRI,
            &generated_pcmpstr::PCMPISTRI,
            54,
        ),
        (
            "PCMPISTRM",
            &programs::PCMPISTRM,
            &generated_pcmpstr::PCMPISTRM,
            53,
        ),
    ] {
        // Without this the stream comparison below would be an identity check on
        // one object, and would hold no matter what either side contained.
        assert!(
            !std::ptr::eq(std::ptr::from_ref(routed), std::ptr::from_ref(generated)),
            "{mnemonic}: the two comparands must be distinct statics, or the \
             stream comparison compares something to itself"
        );
        assert_eq!(routed.n_slots, slots, "{mnemonic}: routed slot count");
        assert_eq!(generated.n_slots, slots, "{mnemonic}: generated slot count");
        assert_eq!(
            rendered(routed),
            rendered(generated),
            "{mnemonic}: routed stream differs from generated stream"
        );
        assert!(
            std::ptr::eq(programs::program_for(mnemonic).unwrap(), routed),
            "{mnemonic}: dispatch must use the generated module"
        );
    }
}
