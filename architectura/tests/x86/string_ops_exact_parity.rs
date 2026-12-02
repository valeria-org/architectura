//! Dispatch and shape pinning for the generated REP string programs.
//!
//! **What this proves, precisely.** `generated_string_ops` is a *second*
//! instantiation of `src/generated/string_ops_programs.rs`, included by `#[path]`,
//! and `programs::MOVS` is the crate's re-export of the first. Comparing them
//! catches `programs.rs` shadowing the generated module with a divergent
//! hand-written static — it does **not** and cannot detect a change to the
//! semantics, because rewriting the `.asem` regenerates both sides identically.
//! The test name once said "exact parity", which read as if a hand-written stream
//! were the comparand; it is not, and has not been since dispatch switched to the
//! generated module.
//!
//! Semantic change is caught elsewhere: by `archsem-lang`'s
//! `string_ops_parity.rs` for reproducibility from source, and by the reference
//! emitter for behaviour.

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_string_ops {
    include!(concat!(env!("OUT_DIR"), "/x86/string_ops_programs.rs"));
}

use architectura::x86::programs;
use architectura_core::display_sem_program;

fn rendered(program: &architectura_core::SemProgram) -> String {
    display_sem_program(program).to_string()
}

#[test]
fn all_string_routes_resolve_to_the_checked_in_generated_streams() {
    // Slot counts are the compiler's allocation now that the source pins none:
    // SCAS's non-REP arm no longer reuses the REP head's slots, and CMPS's
    // non-REP arm reuses slots whose values are dead.
    for (mnemonic, routed, generated, slots) in [
        ("MOVS", &programs::MOVS, &generated_string_ops::MOVS, 13),
        ("STOS", &programs::STOS, &generated_string_ops::STOS, 10),
        ("LODS", &programs::LODS, &generated_string_ops::LODS, 11),
        ("SCAS", &programs::SCAS, &generated_string_ops::SCAS, 12),
        ("CMPS", &programs::CMPS, &generated_string_ops::CMPS, 14),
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
