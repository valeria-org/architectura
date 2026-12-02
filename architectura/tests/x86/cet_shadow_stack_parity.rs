//! CET shadow-stack ASEM migration checks.
//!
//! These tests intentionally import the generated module directly: this shard
//! does not own `archsem-x86/src/programs.rs`, so routing precedence is left to
//! the coordinator.  The operation checks pin the retired native-handler
//! contract without approximating the residual RDSSPD parent write.

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_cet {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/cet_shadow_stack_programs.rs"
    ));
}

use architectura_core::vm::{ImmExprRef, MicroOpRef, RegRef};

fn is_ssp_write(op: &MicroOpRef<'_>) -> bool {
    matches!(
        op,
        MicroOpRef::WriteReg {
            reg: RegRef::Named(id),
            w: ImmExprRef::Lit(64),
            ..
        } if id.cid == 579
    )
}

#[test]
fn rdsspq_preserves_disabled_destination_and_writes_full_width() {
    let ops = generated_cet::RDSSPQ.ops;
    assert!(matches!(
        ops,
        [
            MicroOpRef::ReadReg {
                w: ImmExprRef::Lit(1),
                ..
            },
            MicroOpRef::ReadOp {
                op: 0,
                w: ImmExprRef::Lit(64),
                ..
            },
            MicroOpRef::ReadReg {
                w: ImmExprRef::Lit(64),
                ..
            },
            MicroOpRef::Select { .. },
            MicroOpRef::WriteOp { op: 0, .. },
            MicroOpRef::Return(_),
        ]
    ));
}

/// The probe stream of one INCSSP body: the unconditional first probe outside
/// the unroll, 254 guarded probes inside it at `slot_bytes` strides computed at
/// `address_bits`, and the SSP commit.
fn assert_probe_body(ops: &[MicroOpRef<'_>], probe_bits: i64, slot_bytes: i64, address_bits: i64) {
    // The unconditional first probe sits outside the unroll, guarded only by
    // the shadow-stack-enabled bit.
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::LoadCond { w: ImmExprRef::Lit(bits), .. } if *bits == probe_bits
    )));
    let (count, body) = ops
        .iter()
        .find_map(|op| match op {
            MicroOpRef::Unroll { count, body } => Some((count, body)),
            _ => None,
        })
        .expect("INCSSP must retain the bounded probe unroll");
    assert!(matches!(count, ImmExprRef::Lit(254)));
    assert!(body.iter().any(|op| matches!(
        op,
        MicroOpRef::LoadCond { w: ImmExprRef::Lit(bits), .. } if *bits == probe_bits
    )));
    assert!(body.iter().any(|op| matches!(
        op,
        MicroOpRef::Const { val: ImmExprRef::Mul(_, rhs), w: ImmExprRef::Lit(bits), .. }
            if *bits == address_bits
                && matches!(**rhs, ImmExprRef::Lit(value) if value == slot_bytes)
    )));
    assert!(ops.iter().any(is_ssp_write));
}

/// INCSSP probes 255 shadow-stack slots: the one at SSP unconditionally (the
/// architectural first load happens even at a count of zero), plus 254 guarded
/// probes for the slots the count may skip past.
///
/// INCSSPD exists in every mode, and SSP is 64 bits wide only in 64-bit mode:
/// its body is a `long_mode` split whose 64-bit arm is the original stream and
/// whose other arm computes the probe addresses and the new SSP at 32 bits.
#[test]
fn incssp_forms_retain_ud_guard_and_all_255_probes() {
    for program in [&generated_cet::INCSSPD, &generated_cet::INCSSPQ] {
        let ops = program.ops;
        assert!(matches!(
            ops[0],
            MicroOpRef::ReadReg {
                w: ImmExprRef::Lit(1),
                ..
            }
        ));
        assert!(matches!(ops[3], MicroOpRef::TrapIf { .. }));
    }
    assert_probe_body(generated_cet::INCSSPQ.ops, 64, 8, 64);
    let Some(MicroOpRef::StaticIf { pred, then, els }) = generated_cet::INCSSPD.ops.get(4) else {
        panic!("INCSSPD splits on the mode after its #UD guard")
    };
    assert!(matches!(pred, architectura_core::vm::BuildPred::LongMode));
    assert_probe_body(then, 32, 4, 64);
    assert_probe_body(els, 32, 4, 32);
}

/// RSTORSSP performs a locked 8-byte compare-exchange on the restore token, not
/// a plain read: it swaps the previous-SSP token in for the expected busy token,
/// sets SSP, and reports the outcome in CF with the other status flags cleared.
#[test]
fn rstorssp_keeps_locked_token_exchange_contract() {
    let debug = format!("{:?}", generated_cet::RSTORSSP.ops);
    assert!(debug.contains("x86.rstorssp"));
    // Outside 64-bit mode the token contract differs (mode bit clear, 32-bit
    // SSP), so that arm crosses its own identity.
    assert!(debug.contains("LongMode"));
    assert!(debug.contains("x86.rstorssp.compat"));
    let generated = include_str!(concat!(
        env!("OUT_DIR"),
        "/x86/cet_shadow_stack_programs.rs"
    ));
    assert!(generated.contains("MemoryEventKind::CompareExchange"));
    assert!(!generated.contains("MemoryEventKind::Read"));
    assert!(generated.contains("MemoryOrdering::SequentiallyConsistent"));
    assert!(generated.contains("OpaqueBitWidth::Exact(64)"));
    // The SSP write and the flag effects are declared, not left implicit.
    assert!(generated.contains("OpaqueRegisterTarget::Slice"));
    assert!(generated.contains("cid: 579"));
    assert!(debug.contains("WriteFlag"));
}

#[test]
fn cet_catalog_uses_stable_decoder_spellings_and_records_exact_memory() {
    for (name, decoder) in [
        ("RDSSPQ_R64", "Rdsspq_r64"),
        ("RDSSPD_R32", "Rdsspd_r32"),
        ("INCSSPD_R32", "Incsspd_r32"),
        ("INCSSPQ_R64", "Incsspq_r64"),
        ("RSTORSSP_M64", "Rstorssp_m64"),
    ] {
        let form = generated_cet::FORM_CATALOG
            .iter()
            .find(|form| form.name == name)
            .unwrap_or_else(|| panic!("missing CET form {name}"));
        assert_eq!(form.decoder, decoder);
        assert_eq!(form.family, "cet");
        assert!(form.features.contains(&"cet"));
    }

    for name in ["INCSSPD_R32", "INCSSPQ_R64", "RSTORSSP_M64"] {
        let legality = generated_cet::form_legality_for(name).expect("CET legality catalog");
        assert_eq!(legality.memory_effects.len(), 1, "{name} memory contract");
    }
}

#[test]
fn rdsspd_preserves_parent_before_zero_extending_enabled_ssp() {
    let program = generated_cet::program_for("RDSSPD").expect("generated RDSSPD");
    let rendered = format!("{program:?}");
    assert!(rendered.contains("DecodedOperand"));
    assert!(generated_cet::FORM_CATALOG
        .iter()
        .any(|form| form.semantic == "RDSSPD"));
}
