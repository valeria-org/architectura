//! x87 programs in the native-projection shape, looked up by iced [`Code`].
//!
//! The default lift of every x87 data/control row runs the exact
//! `semantics/x86/x87_exact.asem` programs, which model the full x87 state
//! (pointers, stack faults, unmasked responses). A consumer that lifts x87
//! rows only through `run_program_with_limits`, and keeps the register stack
//! as TOP-relative slots, needs programs in the shape
//! of Architectura 3ede149's `x87_arithmetic.asem` rows. This module provides
//! them for the forms listed in [`FORMS`]. They are compiled from
//! `semantics/x86/x87_projection.asem`, which documents the contract and each
//! instruction's semantics.
//!
//! The programs are a projection of the exact route, not a second dispatch
//! route. They read TOP as `X87_TOP` (physical 138) and index the stack only as
//! `(TOP ± i) & 7`. Stack values go through `x86.x87.stack.read`/`write` and
//! tags through the `x86.x87.tag.*` intrinsics and `x86.x87.tags.refresh`.
//! Every numeric step is an FP micro-op rounded by FPCW (physical 136), and the
//! consumer derives its x87 status. The stored environment's pointer fields
//! come from the typed opaque `x86.x87.fnsave.env`. What the projection leaves
//! out (stack faults, unmasked responses, the waiting forms' `#MF`, pointer
//! state) is listed in the `.asem` source. Their audit is `Partial`.
//!
//! `archsem-ref/tests/x86_x87_projection.rs` runs every form against the
//! default lift on randomized states.
//!
//! This module also selects the default lift of the x87/SSE state-image rows
//! ([`STATE_IMAGE_ROWS`]): FNSTENV/FSTENV, FNSAVE/FSAVE, FLDENV/FRSTOR,
//! FXSAVE/FXSAVE64 and FXRSTOR/FXRSTOR64 run the exact programs generated from
//! `semantics/x86/x87_state_image.asem`, through the route
//! [`state_image_route`] picks for the decoded form, mode and segmentation
//! model. `archsem-ref/tests/x86_x87_state_image.rs` pins their behaviour.

use architectura_core::{
    CpuMode, InsnView, IrEmitter, LiftCtx, LiftError, OperandView, ResourceLimits, SemEntry,
    SemProgram, SemanticControl, UnsupportedSemanticsReason,
};
#[cfg(any(feature = "x86", test))]
use iced_x86::Code;

#[cfg(any(feature = "x86", test))]
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/x86/x87_projection_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod state_image {
    include!(concat!(env!("OUT_DIR"), "/x86/x87_state_image_programs.rs"));
}

/// The x87/SSE state-image rows. Each lifts through the generated route
/// [`state_image_route`] selects from `semantics/x86/x87_state_image.asem`;
/// its table program is the canonical route ([`canonical_state_image_route`]).
pub const STATE_IMAGE_ROWS: &[&str] = &[
    "FXSAVE",
    "FXSAVE64",
    "FXRSTOR",
    "FXRSTOR64",
    "FNSTENV",
    "FSTENV",
    "FNSAVE",
    "FSAVE",
    "FLDENV",
    "FRSTOR",
];

/// Whether `mnemonic` is one of the state-image rows ([`STATE_IMAGE_ROWS`]).
#[must_use]
pub fn owns(mnemonic: &str) -> bool {
    STATE_IMAGE_ROWS.contains(&mnemonic)
}

/// The generated route of state-image row `mnemonic` decoded as `insn` in
/// `mode`, or `None` for a form whose image format or address shape is not
/// modelled.
///
/// - The environment rows select their layout route: the 16- or 32-bit image
///   by operand size; under the architectural segmentation model
///   (`segmented`) the `.seg` route, which selects the real-address or
///   protected-mode format at run time; else `.real` in real-address decode
///   mode and `.prot` elsewhere.
/// - 64-bit mode admits both address sizes. The programs require that a
///   32-bit effective offset and its complete image fit below 4 GiB before
///   adding any segment base. 32-bit and real-address mode admit both of
///   their address sizes and only the non-REX FXSAVE/FXRSTOR.
/// - The saves refuse LOCK.
#[must_use]
pub fn state_image_route(
    mnemonic: &str,
    insn: &dyn InsnView,
    mode: CpuMode,
    segmented: bool,
) -> Option<&'static str> {
    if insn.operand_count() != 1 {
        return None;
    }
    let OperandView::Memory(memory) = insn.operand(0) else {
        return None;
    };
    let long = mode == crate::x86::LONG64;
    let legacy = mode == crate::x86::PROT32 || mode == crate::x86::REAL16;
    if !long && !legacy {
        return None;
    }
    let addr32 = long
        && (architectura_core::memory_address_size(&memory, 64) == 32
            || insn.required_address_bits() == Some(32)
            // EIP-relative and displacement-only addressing can lack a base
            // and index in the normalized operand. Inspect only the prefixes.
            || insn.encoding().is_some_and(|encoding| {
                encoding
                    .as_bytes()
                    .iter()
                    .take_while(|&&byte| super::is_x86_prefix(byte, true) || byte == 0x9b)
                    .any(|&byte| byte == 0x67)
            }));
    let saves = matches!(
        mnemonic,
        "FNSTENV" | "FSTENV" | "FNSAVE" | "FSAVE" | "FXSAVE" | "FXSAVE64"
    );
    if saves && insn.has_lock_prefix() {
        return None;
    }
    if matches!(mnemonic, "FXSAVE" | "FXSAVE64" | "FXRSTOR" | "FXRSTOR64") {
        let admitted = memory.size_bits == 4096 && (long || !mnemonic.ends_with("64"));
        return admitted.then_some(match (mnemonic, addr32) {
            ("FXSAVE", false) => "FXSAVE",
            ("FXSAVE64", false) => "FXSAVE64",
            ("FXRSTOR", false) => "FXRSTOR",
            ("FXRSTOR64", false) => "FXRSTOR64",
            ("FXSAVE", true) => "FXSAVE.addr32",
            ("FXSAVE64", true) => "FXSAVE64.addr32",
            ("FXRSTOR", true) => "FXRSTOR.addr32",
            _ => "FXRSTOR64.addr32",
        });
    }
    let (registers, route) = match mnemonic {
        "FNSTENV" => (false, ["FNSTENV.m14", "FNSTENV.m28"]),
        "FSTENV" => (false, ["FSTENV.m14", "FSTENV.m28"]),
        "FLDENV" => (false, ["FLDENV.m14", "FLDENV.m28"]),
        "FNSAVE" => (true, ["FNSAVE.m94", "FNSAVE.m108"]),
        "FSAVE" => (true, ["FSAVE.m94", "FSAVE.m108"]),
        "FRSTOR" => (true, ["FRSTOR.m94", "FRSTOR.m108"]),
        _ => return None,
    };
    let wide = match (registers, memory.size_bits) {
        (false, 112) | (true, 752) => false,
        (false, 224) | (true, 864) => true,
        _ => return None,
    };
    let layout = if addr32 {
        "addr32"
    } else if segmented {
        "seg"
    } else if mode == crate::x86::REAL16 {
        "real"
    } else {
        "prot"
    };
    STATE_IMAGE_ROUTES
        .iter()
        .find(|(stem, suffix, _)| *stem == route[usize::from(wide)] && *suffix == layout)
        .map(|&(_, _, route)| route)
}

/// `(row.size, layout, route)` for every environment route.
const STATE_IMAGE_ROUTES: &[(&str, &str, &str)] = &[
    ("FNSTENV.m14", "prot", "FNSTENV.m14.prot"),
    ("FNSTENV.m14", "real", "FNSTENV.m14.real"),
    ("FNSTENV.m14", "seg", "FNSTENV.m14.seg"),
    ("FNSTENV.m28", "prot", "FNSTENV.m28.prot"),
    ("FNSTENV.m28", "real", "FNSTENV.m28.real"),
    ("FNSTENV.m28", "seg", "FNSTENV.m28.seg"),
    ("FSTENV.m14", "prot", "FSTENV.m14.prot"),
    ("FSTENV.m14", "real", "FSTENV.m14.real"),
    ("FSTENV.m14", "seg", "FSTENV.m14.seg"),
    ("FSTENV.m28", "prot", "FSTENV.m28.prot"),
    ("FSTENV.m28", "real", "FSTENV.m28.real"),
    ("FSTENV.m28", "seg", "FSTENV.m28.seg"),
    ("FNSAVE.m94", "prot", "FNSAVE.m94.prot"),
    ("FNSAVE.m94", "real", "FNSAVE.m94.real"),
    ("FNSAVE.m94", "seg", "FNSAVE.m94.seg"),
    ("FNSAVE.m108", "prot", "FNSAVE.m108.prot"),
    ("FNSAVE.m108", "real", "FNSAVE.m108.real"),
    ("FNSAVE.m108", "seg", "FNSAVE.m108.seg"),
    ("FSAVE.m94", "prot", "FSAVE.m94.prot"),
    ("FSAVE.m94", "real", "FSAVE.m94.real"),
    ("FSAVE.m94", "seg", "FSAVE.m94.seg"),
    ("FSAVE.m108", "prot", "FSAVE.m108.prot"),
    ("FSAVE.m108", "real", "FSAVE.m108.real"),
    ("FSAVE.m108", "seg", "FSAVE.m108.seg"),
    ("FLDENV.m14", "prot", "FLDENV.m14.prot"),
    ("FLDENV.m14", "real", "FLDENV.m14.real"),
    ("FLDENV.m14", "seg", "FLDENV.m14.seg"),
    ("FLDENV.m28", "prot", "FLDENV.m28.prot"),
    ("FLDENV.m28", "real", "FLDENV.m28.real"),
    ("FLDENV.m28", "seg", "FLDENV.m28.seg"),
    ("FRSTOR.m94", "prot", "FRSTOR.m94.prot"),
    ("FRSTOR.m94", "real", "FRSTOR.m94.real"),
    ("FRSTOR.m94", "seg", "FRSTOR.m94.seg"),
    ("FRSTOR.m108", "prot", "FRSTOR.m108.prot"),
    ("FRSTOR.m108", "real", "FRSTOR.m108.real"),
    ("FRSTOR.m108", "seg", "FRSTOR.m108.seg"),
    ("FNSTENV.m14", "addr32", "FNSTENV.m14.addr32"),
    ("FNSTENV.m28", "addr32", "FNSTENV.m28.addr32"),
    ("FSTENV.m14", "addr32", "FSTENV.m14.addr32"),
    ("FSTENV.m28", "addr32", "FSTENV.m28.addr32"),
    ("FNSAVE.m94", "addr32", "FNSAVE.m94.addr32"),
    ("FNSAVE.m108", "addr32", "FNSAVE.m108.addr32"),
    ("FSAVE.m94", "addr32", "FSAVE.m94.addr32"),
    ("FSAVE.m108", "addr32", "FSAVE.m108.addr32"),
    ("FLDENV.m14", "addr32", "FLDENV.m14.addr32"),
    ("FLDENV.m28", "addr32", "FLDENV.m28.addr32"),
    ("FRSTOR.m94", "addr32", "FRSTOR.m94.addr32"),
    ("FRSTOR.m108", "addr32", "FRSTOR.m108.addr32"),
];

/// The canonical route of state-image row `mnemonic`: FXSAVE/FXSAVE64 and
/// FXRSTOR/FXRSTOR64 their own route, the environment rows their 32-bit flat
/// protected-mode image (`FNSTENV.m28.prot`, `FNSAVE.m108.prot`, ...).
/// [`crate::x86::programs::program_for`] resolves the row to this route; the lift
/// refines it per decoded form, mode and segmentation model through
/// [`state_image_route`].
#[must_use]
pub fn canonical_state_image_route(mnemonic: &str) -> Option<&'static str> {
    Some(match mnemonic {
        "FXSAVE" => "FXSAVE",
        "FXSAVE64" => "FXSAVE64",
        "FXRSTOR" => "FXRSTOR",
        "FXRSTOR64" => "FXRSTOR64",
        "FNSTENV" => "FNSTENV.m28.prot",
        "FSTENV" => "FSTENV.m28.prot",
        "FNSAVE" => "FNSAVE.m108.prot",
        "FSAVE" => "FSAVE.m108.prot",
        "FLDENV" => "FLDENV.m28.prot",
        "FRSTOR" => "FRSTOR.m108.prot",
        _ => return None,
    })
}

/// The generated program of state-image `route` ([`state_image_route`]).
#[must_use]
pub fn state_image_program(route: &str) -> Option<&'static SemProgram> {
    state_image::program_for(route)
}

/// Lift state-image row `entry` through its generated route, refusing a form
/// [`state_image_route`] does not admit. Under the architectural segmentation
/// model FXSAVE also requires a backend that preserves modeled-domain
/// requirements, as its route always has.
pub(crate) fn lift_state_image<E: IrEmitter>(
    ctx: &mut LiftCtx<E>,
    insn: &dyn InsnView,
    entry: &SemEntry,
    limits: &ResourceLimits,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let route = state_image_route(entry.mnemonic, insn, ctx.mode, ctx.segmentation_active())
        .ok_or_else(|| {
            LiftError::unsupported(
                entry.mnemonic,
                UnsupportedSemanticsReason::ExplicitlyUnsupported,
            )
        })?;
    if entry.mnemonic.starts_with("FXSAVE")
        && ctx.segmentation_active()
        && !ctx.emitter.preserves_requirements()
    {
        return Err(architectura_core::BackendCapabilityError::new(
            "FXSAVE alignment and segment-base checks",
        )
        .into());
    }
    let program =
        state_image_program(route).expect("every selected state-image route is generated");
    super::run_x86_program_with_limits(program, ctx, insn, entry, limits)
}

#[cfg(any(feature = "x86", test))]
pub use generated::{
    FBLD, FBSTP, FCMOVB, FCMOVBE, FCMOVE, FCMOVNB, FCMOVNBE, FCMOVNE, FCMOVNU, FCMOVU, FFREE,
    FFREEP, FIADD, FIDIV, FIDIVR, FIMUL, FISTTP, FISUB, FISUBR, FLDENV_M14, FLDENV_M28, FNSAVE_M94,
    FNSAVE_REAL_M94, FNSTENV_M14, FNSTENV_M28, FNSTENV_REAL_M14, FNSTENV_REAL_M28, FRSTOR_M94,
    FXTRACT,
};

/// Every iced `Code` with a projection program, in [`program_for_code`] order.
#[cfg(any(feature = "x86", test))]
pub const FORMS: &[Code] = &[
    Code::Fiadd_m16int,
    Code::Fiadd_m32int,
    Code::Fimul_m16int,
    Code::Fimul_m32int,
    Code::Fisub_m16int,
    Code::Fisub_m32int,
    Code::Fisubr_m16int,
    Code::Fisubr_m32int,
    Code::Fidiv_m16int,
    Code::Fidiv_m32int,
    Code::Fidivr_m16int,
    Code::Fidivr_m32int,
    Code::Fcmovb_st0_sti,
    Code::Fcmove_st0_sti,
    Code::Fcmovbe_st0_sti,
    Code::Fcmovu_st0_sti,
    Code::Fcmovnb_st0_sti,
    Code::Fcmovne_st0_sti,
    Code::Fcmovnbe_st0_sti,
    Code::Fcmovnu_st0_sti,
    Code::Fisttp_m16int,
    Code::Fisttp_m32int,
    Code::Fisttp_m64int,
    Code::Fxtract,
    Code::Ffree_sti,
    Code::Ffreep_sti,
    Code::Fbld_m80bcd,
    Code::Fbstp_m80bcd,
    Code::Fnstenv_m14byte,
    Code::Fstenv_m14byte,
    Code::Fnstenv_m28byte,
    Code::Fstenv_m28byte,
    Code::Fldenv_m14byte,
    Code::Fldenv_m28byte,
    Code::Fnsave_m94byte,
    Code::Fsave_m94byte,
    Code::Frstor_m94byte,
];

/// The projection program of iced form `code` decoded in `mode`, or `None`
/// when this module has none (see [`FORMS`]).
///
/// The stored environment's layout depends on the operating mode (SDM Vol. 1
/// §8.1.10): in real-address decode mode ([`crate::x86::REAL16`]) FNSTENV/FSTENV
/// and FNSAVE/FSAVE store the real-address-mode images (Figures 8-10 and
/// 8-12), elsewhere the protected-mode ones. FLDENV/FRSTOR load only fields at
/// offsets the two layouts share, so their program is the same in every mode.
///
/// The waiting `FSTENV`/`FSAVE` share the program of `FNSTENV`/`FNSAVE`; their
/// pending-`#MF` check is not part of the projection.
#[cfg(any(feature = "x86", test))]
#[must_use]
pub fn program_for_code(code: Code, mode: CpuMode) -> Option<&'static SemProgram> {
    use Code as C;
    let real = mode == crate::x86::REAL16;
    Some(match code {
        C::Fiadd_m16int | C::Fiadd_m32int => &FIADD,
        C::Fimul_m16int | C::Fimul_m32int => &FIMUL,
        C::Fisub_m16int | C::Fisub_m32int => &FISUB,
        C::Fisubr_m16int | C::Fisubr_m32int => &FISUBR,
        C::Fidiv_m16int | C::Fidiv_m32int => &FIDIV,
        C::Fidivr_m16int | C::Fidivr_m32int => &FIDIVR,
        C::Fcmovb_st0_sti => &FCMOVB,
        C::Fcmove_st0_sti => &FCMOVE,
        C::Fcmovbe_st0_sti => &FCMOVBE,
        C::Fcmovu_st0_sti => &FCMOVU,
        C::Fcmovnb_st0_sti => &FCMOVNB,
        C::Fcmovne_st0_sti => &FCMOVNE,
        C::Fcmovnbe_st0_sti => &FCMOVNBE,
        C::Fcmovnu_st0_sti => &FCMOVNU,
        C::Fisttp_m16int | C::Fisttp_m32int | C::Fisttp_m64int => &FISTTP,
        C::Fxtract => &FXTRACT,
        C::Ffree_sti => &FFREE,
        C::Ffreep_sti => &FFREEP,
        C::Fbld_m80bcd => &FBLD,
        C::Fbstp_m80bcd => &FBSTP,
        C::Fnstenv_m14byte | C::Fstenv_m14byte if real => &FNSTENV_REAL_M14,
        C::Fnstenv_m14byte | C::Fstenv_m14byte => &FNSTENV_M14,
        C::Fnstenv_m28byte | C::Fstenv_m28byte if real => &FNSTENV_REAL_M28,
        C::Fnstenv_m28byte | C::Fstenv_m28byte => &FNSTENV_M28,
        C::Fldenv_m14byte => &FLDENV_M14,
        C::Fldenv_m28byte => &FLDENV_M28,
        C::Fnsave_m94byte | C::Fsave_m94byte if real => &FNSAVE_REAL_M94,
        C::Fnsave_m94byte | C::Fsave_m94byte => &FNSAVE_M94,
        C::Frstor_m94byte => &FRSTOR_M94,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lookup and [`FORMS`] agree in every mode, and no projection
    /// program becomes a dispatch program: the exact route stays the default
    /// lift.
    #[test]
    fn forms_resolve_and_dispatch_is_unchanged() {
        for mode in [crate::x86::LONG64, crate::x86::PROT32, crate::x86::REAL16] {
            for &code in FORMS {
                let program =
                    program_for_code(code, mode).unwrap_or_else(|| panic!("{code:?} {mode:?}"));
                architectura_core::verify_program(program)
                    .unwrap_or_else(|e| panic!("{code:?} {mode:?}: {e:?}"));
                let mnemonic = format!("{:?}", code.mnemonic()).to_uppercase();
                assert!(
                    !crate::x86::programs::program_for(&mnemonic)
                        .is_some_and(|default| core::ptr::eq(default, program)),
                    "{mnemonic} must stay with the exact route"
                );
            }
            let covered = Code::values()
                .filter(|&code| program_for_code(code, mode).is_some())
                .count();
            assert_eq!(covered, FORMS.len());
        }
    }

    /// Real-address decode mode stores the real-address-mode images; loads
    /// share one program.
    #[test]
    fn stored_images_follow_the_decode_mode() {
        let real = |code| program_for_code(code, crate::x86::REAL16).unwrap();
        let protected = |code| program_for_code(code, crate::x86::PROT32).unwrap();
        assert!(core::ptr::eq(
            real(Code::Fnstenv_m14byte),
            &FNSTENV_REAL_M14
        ));
        assert!(core::ptr::eq(real(Code::Fstenv_m28byte), &FNSTENV_REAL_M28));
        assert!(core::ptr::eq(real(Code::Fnsave_m94byte), &FNSAVE_REAL_M94));
        assert!(core::ptr::eq(
            protected(Code::Fnstenv_m14byte),
            &FNSTENV_M14
        ));
        assert!(core::ptr::eq(protected(Code::Fsave_m94byte), &FNSAVE_M94));
        assert!(core::ptr::eq(
            real(Code::Fldenv_m14byte),
            protected(Code::Fldenv_m14byte)
        ));
        assert!(core::ptr::eq(
            real(Code::Frstor_m94byte),
            protected(Code::Frstor_m94byte)
        ));
    }

    /// Every state-image route is generated, verifies, and declares the
    /// exact claim with the external fault facet; each state-image row's table
    /// program is its canonical route: the same-named FXSAVE/FXRSTOR route or
    /// the wide protected-mode environment image.
    #[test]
    fn state_image_routes_are_generated_exact_programs() {
        let routes = STATE_IMAGE_ROUTES
            .iter()
            .map(|&(_, _, route)| route)
            .chain(["FXSAVE", "FXSAVE64", "FXRSTOR", "FXRSTOR64"]);
        for route in routes {
            let program = state_image_program(route).unwrap_or_else(|| panic!("{route}"));
            architectura_core::verify_program(program).unwrap_or_else(|e| panic!("{route}: {e:?}"));
            let fidelity = program
                .fidelity()
                .unwrap_or_else(|| panic!("{route} fidelity"));
            let claim = fidelity.derive(architectura_core::ChoiceKinds::NONE, true);
            assert_eq!(
                claim.coverage,
                architectura_core::SemanticCoverage::Exact,
                "{route}"
            );
            assert!(
                claim
                    .reasons
                    .contains(architectura_core::FidelityReasons::MISSING_FAULT_DETAIL),
                "{route}"
            );
        }
        for mnemonic in STATE_IMAGE_ROWS {
            let route = canonical_state_image_route(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} canonical route"));
            let canonical = if mnemonic.starts_with("FX") {
                route == *mnemonic
            } else {
                STATE_IMAGE_ROUTES.iter().any(|&(stem, layout, listed)| {
                    listed == route
                        && layout == "prot"
                        && (stem.ends_with(".m28") || stem.ends_with(".m108"))
                        && stem.split('.').next() == Some(*mnemonic)
                })
            };
            assert!(canonical, "{mnemonic}: {route}");
            let program = crate::x86::programs::program_for(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} table program"));
            assert!(
                core::ptr::eq(program, state_image_program(route).expect("generated")),
                "{mnemonic}"
            );
        }
    }
}
