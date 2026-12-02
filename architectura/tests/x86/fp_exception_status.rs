//! MXCSR's sticky exception flags, for the routes that model them.
//!
//! MXCSR splits into three facets. The rounding mode (RC) is modelled
//! everywhere — `fp_rounding_source_audit.rs` enforces that. This file covers
//! the second: the sticky exception flags IE, DE, ZE, OE, UE, and PE, which an
//! operation accumulates into MXCSR rather than replacing.
//!
//! `FpBinOpEx` is the only micro-op with a status slot today, so the scalar
//! SSE/SSE2 arithmetic is the only family that can bind it. Those eight routes
//! do, and their fidelity claim narrows accordingly: from
//! `(missing_architectural_state, missing_flag_detail, missing_fault_detail)`
//! to `missing_fault_detail` alone, which is the third facet — an *unmasked*
//! exception delivers #XM instead of setting the sticky bit, and the mask bits
//! are not read anywhere yet.
//!
//! The bit permutation is the part worth pinning. `FpExceptionFlags` is a
//! neutral layout — INVALID, DIVIDE_BY_ZERO, OVERFLOW, UNDERFLOW, INEXACT,
//! SUBNORMAL_INPUT — and MXCSR orders its bits IE, DE, ZE, OE, UE, PE. Nothing
//! makes those agree, so the program permutes explicitly and this test checks
//! the permutation against an independent model.

use architectura_core::vm::{ImmExprRef, MicroOpRef};
use architectura_core::{FidelityReasons, FpExceptionFlags};

/// The routes that bind and fold the IEEE status: the SSE/SSE2 arithmetic
/// through `FpBinOpEx`/`VecFpBinOpEx`, and the compare-and-select `MIN`/`MAX`
/// family through `FpCompare`/`VecFpCompare`. The packed forms report one
/// status for the whole vector.
///
/// `MIN`/`MAX` are the reason the compare ops needed a status slot at all. They
/// round nothing — they select an operand — so they have no `*Ex` form, and
/// giving them one would assert a rounding dependency they do not have. But an
/// sNaN operand still raises IE, and the comparison is where the operands are
/// observed.
const MODELLED: &[&str] = &[
    "ADDSS", "ADDSD", "SUBSS", "SUBSD", "MULSS", "MULSD", "DIVSS", "DIVSD", "ADDPS", "ADDPD",
    "SUBPS", "SUBPD", "MULPS", "MULPD", "DIVPS", "DIVPD", "MINSS", "MINSD", "MAXSS", "MAXSD",
    "MINPS", "MINPD", "MAXPS", "MAXPD", "VADDPS", "VADDPD", "VSUBPS", "VSUBPD", "VMULPS", "VMULPD",
    "VDIVPS", "VDIVPD", "VMINPS", "VMINPD", "VMAXPS", "VMAXPD",
];

/// The permutation the programs implement, written independently: each neutral
/// flag maps to the MXCSR bit the SDM assigns it.
fn to_mxcsr(flags: FpExceptionFlags) -> u32 {
    let mut out = 0u32;
    for (flag, mxcsr_bit) in [
        (FpExceptionFlags::INVALID, 0),         // IE
        (FpExceptionFlags::SUBNORMAL_INPUT, 1), // DE
        (FpExceptionFlags::DIVIDE_BY_ZERO, 2),  // ZE
        (FpExceptionFlags::OVERFLOW, 3),        // OE
        (FpExceptionFlags::UNDERFLOW, 4),       // UE
        (FpExceptionFlags::INEXACT, 5),         // PE
    ] {
        if flags.contains(flag) {
            out |= 1 << mxcsr_bit;
        }
    }
    out
}

/// The three masked pieces the programs actually emit: INVALID stays at bit 0,
/// DIVIDE_BY_ZERO..INEXACT shift up one, SUBNORMAL_INPUT shifts down four.
fn folded_by_the_program(status: u32) -> u32 {
    (status & 1) | ((status & 30) << 1) | ((status & 32) >> 4)
}

#[test]
fn the_masked_shift_fold_is_the_mxcsr_permutation() {
    for bits in 0..=FpExceptionFlags::ALL.bits() {
        let flags = FpExceptionFlags::from_bits(bits);
        assert_eq!(
            folded_by_the_program(bits),
            to_mxcsr(flags),
            "fold disagrees with the MXCSR bit assignment for {flags:?}"
        );
    }
}

fn walk_ops<'a>(ops: &'a [MicroOpRef<'a>], visit: &mut impl FnMut(&MicroOpRef<'a>)) {
    for op in ops {
        visit(op);
        match op {
            MicroOpRef::StaticIf { then, els, .. } => {
                walk_ops(then, visit);
                walk_ops(els, visit);
            }
            MicroOpRef::Unroll { body, .. } => walk_ops(body, visit),
            _ => {}
        }
    }
}

#[test]
fn the_scalar_arithmetic_routes_bind_their_ieee_status() {
    for mnemonic in MODELLED {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let mut bound = false;
        walk_ops(program.ops, &mut |op| {
            if matches!(
                op,
                MicroOpRef::FpBinOpEx {
                    status: Some(_),
                    ..
                } | MicroOpRef::VecFpBinOpEx {
                    status: Some(_),
                    ..
                } | MicroOpRef::FpCompare {
                    status: Some(_),
                    ..
                } | MicroOpRef::VecFpCompare {
                    status: Some(_),
                    ..
                }
            ) {
                bound = true;
            }
        });
        assert!(
            bound,
            "{mnemonic}: the IEEE status output must be bound, not discarded"
        );
    }
}

/// Sticky, not replaced: the program has to read MXCSR and OR into it. A write
/// without a read would clear whatever a previous instruction had accumulated.
#[test]
fn the_status_is_accumulated_into_mxcsr_rather_than_replacing_it() {
    const MXCSR_CID: u32 = 512;
    for mnemonic in MODELLED {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let mut reads = false;
        let mut writes = false;
        walk_ops(program.ops, &mut |op| {
            if matches!(op, MicroOpRef::ReadReg { reg, .. }
                if format!("{reg:?}").contains(&format!("cid: {MXCSR_CID}")))
            {
                reads = true;
            }
            if matches!(op, MicroOpRef::WriteReg { reg, .. }
                if format!("{reg:?}").contains(&format!("cid: {MXCSR_CID}")))
            {
                writes = true;
            }
        });
        assert!(reads, "{mnemonic}: must read MXCSR to accumulate into it");
        assert!(writes, "{mnemonic}: must write the accumulated MXCSR back");
    }
}

/// The claim narrows to the one facet that really is still missing.
#[test]
fn modelling_the_status_narrows_the_fidelity_claim_to_the_fault_facet() {
    for mnemonic in MODELLED {
        let entry = architectura::x86::X86_SEMANTICS
            .iter()
            .find(|entry| entry.mnemonic == *mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} row"));
        let reasons = architectura::x86::coverage::audited_entry_for_form(entry, true)
            .fidelity
            .reasons;
        assert_eq!(
            reasons,
            FidelityReasons::MISSING_FAULT_DETAIL,
            "{mnemonic}: with RC and the sticky status modelled, #XM delivery is \
             the only residual"
        );
    }
}

/// The contrast that keeps the rule honest: a route whose status is *not* bound
/// keeps naming the state and flag facets.
///
/// Every built-in FP route now binds its status (or is an opaque boundary, or
/// 3DNow!, which raises no exceptions and lifts in `mmx.rs`), so the contrast
/// is a probe row carrying the former status-free PFADD program: a packed
/// rounding-free add with nowhere to put its IEEE status.
#[test]
fn a_route_without_a_bound_status_still_names_the_state_and_flag_facets() {
    use architectura_core::vm::ImmExprRef::Lit;
    use architectura_core::vm::MicroOpRef::{ReadOp, Return, VecFpBinOp, WriteOp};
    static UNBOUND: architectura_core::SemProgram = architectura_core::SemProgram::new(
        3,
        &[
            ReadOp {
                dst: 0,
                op: 0,
                w: Lit(64),
            },
            ReadOp {
                dst: 1,
                op: 1,
                w: Lit(64),
            },
            VecFpBinOp {
                dst: 2,
                op: architectura_core::FpOp::Add,
                a: 0,
                b: 1,
                elem_bits: Lit(32),
                lanes: Lit(2),
            },
            WriteOp { op: 0, src: 2 },
            Return(architectura_core::vm::EffectSpec::FallThrough),
        ],
    );
    let mnemonic = "UNBOUND_STATUS_PROBE";
    let entry = architectura_core::SemEntry::native(mnemonic).program(&UNBOUND);
    let reasons = architectura::x86::coverage::audited_entry_for_form(&entry, true)
        .fidelity
        .reasons;
    assert!(
        reasons.contains(FidelityReasons::MISSING_FLAG_DETAIL)
            && reasons.contains(FidelityReasons::MISSING_ARCHITECTURAL_STATE),
        "{mnemonic}: an unbound status must keep both facets named"
    );
}

/// `MIN`/`MAX` need an explicit unordered term, and this is why.
///
/// `FpCmp` is a *quiet* predicate vocabulary by construction — its own doc says
/// "(IEEE, quiet)" — so `olt` reports INVALID only for an sNaN operand. But
/// minps.pdf lists the exceptions as "Invalid (including QNaN source operand)":
/// x86 `MIN`/`MAX` raise IE for *any* NaN. Binding the compare's status alone
/// therefore under-reports, which in a conservative may-effect summary is the
/// unsound direction — a consumer would conclude IE cannot be set when the
/// architecture sets it.
///
/// Each program carries a second `uno` comparison supplying exactly that half.
/// A future signalling-predicate vocabulary would let the two collapse back
/// into one compare; until then, removing this term silently narrows the claim.
#[test]
fn min_and_max_add_an_unordered_term_for_the_qnan_invalid_the_quiet_predicate_misses() {
    use architectura_core::FpCmp;

    for mnemonic in [
        "MINSS", "MINSD", "MAXSS", "MAXSD", "MINPS", "MINPD", "MAXPS", "MAXPD",
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let unordered = program.ops.iter().any(|op| {
            matches!(
                op,
                MicroOpRef::FpCompare {
                    pred: FpCmp::Uno,
                    ..
                } | MicroOpRef::VecFpCompare {
                    pred: FpCmp::Uno,
                    ..
                }
            )
        });
        assert!(
            unordered,
            "{mnemonic}: needs an `uno` comparison — the quiet `olt`/`ogt` status \
             does not report IE for a QNaN operand, and x86 MIN/MAX do"
        );
    }
}

/// The contrast: the arithmetic routes need no such term. `FpBinOpEx`'s status
/// is complete for what the operation does — INVALID, DIVIDE_BY_ZERO, OVERFLOW,
/// UNDERFLOW, INEXACT and SUBNORMAL_INPUT all come out of the one op — so an
/// extra comparison there would be inventing an effect.
#[test]
fn the_arithmetic_routes_need_no_unordered_term() {
    use architectura_core::FpCmp;

    for mnemonic in ["ADDSS", "DIVSD", "ADDPS", "MULPD"] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let unordered = program.ops.iter().any(|op| {
            matches!(
                op,
                MicroOpRef::FpCompare {
                    pred: FpCmp::Uno,
                    ..
                } | MicroOpRef::VecFpCompare {
                    pred: FpCmp::Uno,
                    ..
                }
            )
        });
        assert!(
            !unordered,
            "{mnemonic}: the FpBinOpEx status is already complete; an extra \
             comparison would invent an effect"
        );
    }
}

/// The structural test above only proves the `uno` comparison *exists*. This
/// one proves it is wired: that both halves of its result — the status slot and
/// the mask that says some lane was unordered — reach the MXCSR write.
///
/// Worth its own test because the wiring is the fragile part. The term can be
/// merged into `raised` before the fold (where bit 0 is neutral INVALID) or
/// into the folded image after it (where bit 0 is MXCSR IE); both are correct
/// because the fold maps bit 0 to bit 0, and moving between them is an edit
/// that changes the emitted program without changing its meaning. What would
/// *not* be correct is the term reaching nothing at all, which is what an
/// unwired slot looks like and what nothing else here would catch.
#[test]
fn the_unordered_term_reaches_the_mxcsr_write() {
    use architectura_core::{vm::RegRef, FpCmp, RegisterId};

    const MXCSR: RegisterId = RegisterId::system(512, 0);

    for mnemonic in [
        "MINSS", "MINSD", "MAXSS", "MAXSD", "MINPS", "MINPD", "MAXPS", "MAXPD",
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));

        let (mask, status) = program
            .ops
            .iter()
            .find_map(|op| match op {
                MicroOpRef::FpCompare {
                    dst,
                    status,
                    pred: FpCmp::Uno,
                    ..
                }
                | MicroOpRef::VecFpCompare {
                    dst,
                    status,
                    pred: FpCmp::Uno,
                    ..
                } => Some((*dst, status.expect("the `uno` compare binds a status"))),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{mnemonic}: no `uno` comparison"));

        // Slots that transitively feed the MXCSR write. Walking backwards from
        // the write means one pass in program order suffices for a straight-line
        // body, since every definition precedes its uses.
        let mut feeds = std::collections::BTreeSet::new();
        for op in program.ops.iter().rev() {
            match op {
                MicroOpRef::WriteReg {
                    reg: RegRef::Named(reg),
                    src,
                    ..
                } if *reg == MXCSR => {
                    feeds.insert(*src);
                }
                MicroOpRef::BinOp { dst, a, b, .. } if feeds.contains(dst) => {
                    feeds.insert(*a);
                    feeds.insert(*b);
                }
                MicroOpRef::Zext { dst, a, .. } if feeds.contains(dst) => {
                    feeds.insert(*a);
                }
                MicroOpRef::Cmp { dst, a, b, .. } if feeds.contains(dst) => {
                    feeds.insert(*a);
                    feeds.insert(*b);
                }
                _ => {}
            }
        }

        assert!(
            feeds.contains(&status),
            "{mnemonic}: the `uno` comparison's status (slot {status}) never reaches MXCSR"
        );
        assert!(
            feeds.contains(&mask),
            "{mnemonic}: the `uno` comparison's mask (slot {mask}) never reaches MXCSR, so a \
             QNaN operand would leave IE clear"
        );
    }
}

/// The SSE3/SSE4.1 lane-special family: `HADD`/`HSUB`, `ADDSUB`, `ROUND`, and
/// the `DP` dot products all fold their IEEE status into MXCSR.
const LANE_SPECIAL: &[&str] = &[
    "HADDPS",
    "HADDPD",
    "HSUBPS",
    "HSUBPD",
    "VHADDPS",
    "VHADDPD",
    "VHSUBPS",
    "VHSUBPD",
    "ADDSUBPS",
    "ADDSUBPD",
    "VADDSUBPS",
    "VADDSUBPD",
    "ROUNDPS",
    "ROUNDPD",
    "VROUNDPS",
    "VROUNDPD",
    "ROUNDSS",
    "ROUNDSD",
    "VROUNDSS",
    "VROUNDSD",
    "DPPS",
    "VDPPS",
    "DPPD",
    "VDPPD",
];

#[test]
fn the_lane_special_routes_bind_and_fold_every_ieee_status() {
    for mnemonic in LANE_SPECIAL {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let mut ops = 0usize;
        let mut unbound = 0usize;
        visit_ops(program.ops, &mut |op| {
            if let Some(status) = fp_status_slot(op) {
                ops += 1;
                if status.is_none() {
                    unbound += 1;
                }
            }
        });
        assert!(
            ops > 0,
            "{mnemonic}: no rounding-bearing FP operation at all"
        );
        assert_eq!(
            unbound, 0,
            "{mnemonic}: {unbound} of {ops} FP operations leave their IEEE status unbound"
        );
    }
}

/// Each FP operation raises its own exceptions and so needs its own fold. A
/// single accumulator that only captured the last one would still pass the
/// "every op binds a status" test above.
///
/// These are counts over the program *text*, not over executed operations: a
/// `static for` lowers to an `Unroll` whose body appears once, so `HADDPS`
/// shows the two adds of one lane pair rather than the four it performs. That
/// is the right thing to count here — the question is whether every authored
/// operation folds, and the loop body is authored once.
#[test]
fn each_operation_in_a_multi_step_route_folds_separately() {
    for (mnemonic, expected) in [
        // One lane pair of the horizontal reduction: one add from each source.
        ("HADDPS", 2),
        ("HADDPD", 2),
        // One lane of the alternating form, in whichever arm the lane selects.
        ("ADDSUBPS", 2),
        // Four products plus the three summing adds, all authored inline.
        ("DPPS", 7),
        // Two products plus one add.
        ("DPPD", 3),
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let mut bound = 0usize;
        visit_ops(program.ops, &mut |op| {
            if matches!(fp_status_slot(op), Some(Some(_))) {
                bound += 1;
            }
        });
        assert_eq!(
            bound, expected,
            "{mnemonic}: expected one bound status per FP operation"
        );
    }
}

/// `ROUND*` imm8[3] is the suppress-precision bit: with it set the instruction
/// does not report `MXCSR.PE` (roundps.pdf, ROUND_TO_INTEGER). The IEEE status
/// the operation returns still carries INEXACT, so the program masks it out —
/// under the same immediate predicate, and only there.
#[test]
fn round_suppresses_the_precision_exception_under_imm8_bit_3() {
    use architectura_core::vm::BuildPred;

    for mnemonic in [
        "ROUNDPS", "ROUNDPD", "ROUNDSS", "ROUNDSD", "VROUNDPS", "VROUNDSS",
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let suppression = program.ops.iter().find_map(|op| match op {
            MicroOpRef::StaticIf {
                pred: BuildPred::OperandImmBit { bit: 3, .. },
                then,
                ..
            } => Some(*then),
            _ => None,
        });
        let Some(then) = suppression else {
            panic!("{mnemonic}: nothing is predicated on imm8[3], so PE is never suppressed");
        };
        // The arm must clear exactly the INEXACT bit of the neutral layout.
        let clears_inexact = then.iter().any(|op| {
            matches!(
                op,
                MicroOpRef::Const {
                    val: ImmExprRef::Lit(v),
                    ..
                } if u32::try_from(*v) == Ok(FpExceptionFlags::INEXACT.bits())
            )
        });
        assert!(
            clears_inexact,
            "{mnemonic}: the imm8[3] arm does not name the INEXACT bit"
        );
        assert!(
            then.iter().any(|op| matches!(
                op,
                MicroOpRef::UnOp {
                    op: architectura_core::UnOp::Not,
                    ..
                }
            )),
            "{mnemonic}: the imm8[3] arm must mask the status, not overwrite it"
        );
    }
}

/// `DPPS`/`DPPD` substitute `+0.0` for a product whose source-select bit is
/// clear rather than computing it, so a disabled element raises nothing. The
/// value model multiplies unconditionally, so each product's *fold* carries the
/// immediate guard instead.
#[test]
fn a_disabled_dot_product_element_folds_nothing() {
    use architectura_core::vm::BuildPred;

    for (mnemonic, imm_operand, bits) in [
        ("DPPS", 2u8, &[4u16, 5, 6, 7][..]),
        ("DPPD", 2, &[4u16, 5][..]),
        ("VDPPS", 3, &[4u16, 5, 6, 7][..]),
        ("VDPPD", 3, &[4u16, 5][..]),
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let mut guarded = std::collections::BTreeSet::new();
        visit_ops(program.ops, &mut |op| {
            if let MicroOpRef::StaticIf {
                pred: BuildPred::OperandImmBit { op: operand, bit },
                ..
            } = op
                && *operand == imm_operand
            {
                guarded.insert(*bit);
            }
        });
        for bit in bits {
            assert!(
                guarded.contains(bit),
                "{mnemonic}: the product selected by imm8[{bit}] folds its status \
                 unconditionally, so a disabled element would raise exceptions"
            );
        }
    }
}

/// Walk a program's micro-ops including the arms of `StaticIf` and the bodies
/// of `Unroll`, which is where the lane-special programs put most of their work.
fn visit_ops(ops: &[MicroOpRef<'_>], visit: &mut impl FnMut(&MicroOpRef<'_>)) {
    for op in ops {
        visit(op);
        match op {
            MicroOpRef::StaticIf { then, els, .. } => {
                visit_ops(then, visit);
                visit_ops(els, visit);
            }
            MicroOpRef::Unroll { body, .. } => visit_ops(body, visit),
            _ => {}
        }
    }
}

/// `Some(status)` for a rounding-bearing FP op, `None` for anything else.
const fn fp_status_slot(op: &MicroOpRef<'_>) -> Option<Option<u16>> {
    match op {
        MicroOpRef::FpBinOpEx { status, .. }
        | MicroOpRef::FpUnaryEx { status, .. }
        | MicroOpRef::FpFmaEx { status, .. }
        | MicroOpRef::FpConvertEx { status, .. }
        | MicroOpRef::FpToIntEx { status, .. }
        | MicroOpRef::IntToFpEx { status, .. }
        | MicroOpRef::VecFpBinOpEx { status, .. }
        | MicroOpRef::VecFpUnaryEx { status, .. }
        | MicroOpRef::VecFpFmaEx { status, .. }
        | MicroOpRef::VecFpConvertEx { status, .. }
        | MicroOpRef::VecFpToIntEx { status, .. }
        | MicroOpRef::VecIntToFpEx { status, .. } => Some(*status),
        _ => None,
    }
}

/// `COMIS` signals on any NaN; `UCOMIS` only on a signalling one.
///
/// That is the entire architectural difference between the two — same result,
/// same flags, different exception — and it is why they are two templates.
/// `FpCmp` is a quiet vocabulary, so the bound status *is* `UCOMIS`; `COMIS`
/// adds the unordered mask as a second INVALID term. A shared template would
/// have to get one of them wrong.
#[test]
fn comis_signals_on_any_nan_and_ucomis_only_on_a_signalling_one() {
    for (signalling, quiet) in [
        ("COMISS", "UCOMISS"),
        ("COMISD", "UCOMISD"),
        ("VCOMISS", "VUCOMISS"),
        ("VCOMISD", "VUCOMISD"),
    ] {
        let extra = |mnemonic: &str| {
            let program = architectura::x86::programs::program_for(mnemonic)
                .unwrap_or_else(|| panic!("{mnemonic} program"));
            // The unordered mask reaching the status is a `Zext` of a compare
            // result; the quiet form has no such term.
            program
                .ops
                .iter()
                .filter(|op| matches!(op, MicroOpRef::Zext { .. }))
                .count()
        };
        assert_eq!(
            extra(signalling),
            1,
            "{signalling} must widen its quiet status to any NaN"
        );
        assert_eq!(
            extra(quiet),
            0,
            "{quiet} is the quiet form: only a signalling NaN is invalid"
        );
    }
}

/// In `CMPPS`'s immediate tree, the relational predicates are the signalling
/// forms and the equality/ordering ones are quiet — imm8 1, 2, 5 and 6 against
/// 0, 3, 4 and 7. The distinction lives per leaf, so it is checked per leaf.
#[test]
fn only_the_relational_compare_leaves_widen_to_any_nan() {
    use architectura_core::FpCmp;

    for mnemonic in ["CMPPS", "CMPPD", "CMPSS", "CMPSD"] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let mut checked = 0usize;
        walk_arms(program.ops, &mut |arm| {
            // A leaf is one arm of the immediate tree: its first op is the
            // predicate compare, and an unordered term follows only when that
            // predicate is relational.
            let Some(MicroOpRef::FpCompare { pred, .. }) = arm.first() else {
                return;
            };
            let relational = matches!(pred, FpCmp::Olt | FpCmp::Ole | FpCmp::Ogt | FpCmp::Oge);
            let widened = arm.iter().any(|op| matches!(op, MicroOpRef::Zext { .. }));
            assert_eq!(
                widened,
                relational,
                "{mnemonic}: the {pred:?} leaf {} an unordered term",
                if widened { "has" } else { "lacks" }
            );
            checked += 1;
        });
        assert!(
            checked >= 8,
            "{mnemonic}: only {checked} compare leaves found; the tree has at least eight"
        );
    }
}

/// VCMPPS/VCMPSS add imm8[4], which flips each of the sixteen low predicates
/// between its signalling and quiet form (vcmpps.pdf, Table 5-4): GT_OS (0x0E)
/// signals on a QNaN and GT_OQ (0x1E) does not; EQ_OQ (0x00) is quiet and
/// EQ_OS (0x10) signals. Each leaf therefore carries its unordered term under
/// a static branch on imm8[4] — in the clear arm for a relational predicate,
/// in the set arm for an equality, ordering or constant one. TRUE and FALSE
/// still compare their operands, so an sNaN or a denormal raises in both forms.
#[test]
fn vex_compare_leaves_signal_on_a_qnan_per_imm8_bit_4() {
    use architectura_core::vm::BuildPred;
    use architectura_core::FpCmp;

    let widens =
        |ops: &[MicroOpRef<'_>]| ops.iter().any(|op| matches!(op, MicroOpRef::Zext { .. }));
    for mnemonic in ["VCMPPS", "VCMPPD", "VCMPSS", "VCMPSD"] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("{mnemonic} program"));
        let mut checked = 0usize;
        walk_arms(program.ops, &mut |arm| {
            let Some((then, els)) = arm.iter().find_map(|op| match op {
                MicroOpRef::StaticIf {
                    pred: BuildPred::OperandImmBit { op: 3, bit: 4 },
                    then,
                    els,
                } => Some((*then, *els)),
                _ => None,
            }) else {
                return;
            };
            let relational = match arm.first() {
                Some(MicroOpRef::FpCompare { pred, .. }) => {
                    matches!(pred, FpCmp::Olt | FpCmp::Ole | FpCmp::Ogt | FpCmp::Oge)
                }
                Some(MicroOpRef::Const { .. }) => {
                    assert!(
                        arm.iter().any(|op| matches!(
                            op,
                            MicroOpRef::FpCompare {
                                status: Some(_),
                                ..
                            }
                        )),
                        "{mnemonic}: a TRUE/FALSE leaf must still compare for sNaN/DE status"
                    );
                    false
                }
                other => panic!("{mnemonic}: unexpected leaf head {other:?}"),
            };
            assert_eq!(
                (widens(els), widens(then)),
                (relational, !relational),
                "{mnemonic}: leaf {:?} signals on a QNaN under the wrong imm8[4] value",
                arm.first()
            );
            checked += 1;
        });
        // The tree is walked once per arm of the VEX/EVEX split.
        assert_eq!(
            checked, 32,
            "{mnemonic}: expected sixteen leaves per encoding arm"
        );
    }
}

/// Visit every `StaticIf` arm and `Unroll` body as its own op sequence.
fn walk_arms(ops: &[MicroOpRef<'_>], visit: &mut impl FnMut(&[MicroOpRef<'_>])) {
    visit(ops);
    for op in ops {
        match op {
            MicroOpRef::StaticIf { then, els, .. } => {
                walk_arms(then, visit);
                walk_arms(els, visit);
            }
            MicroOpRef::Unroll { body, .. } => walk_arms(body, visit),
            _ => {}
        }
    }
}
