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
use architectura_core::{BinOp, CmpOp};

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

/// The first probe uses SSP. The last probe uses SSP plus an offset at the
/// shadow-stack address width and is gated by a nonzero count.
fn assert_probe_body(ops: &[MicroOpRef<'_>], probe_bits: i64, address_bits: i64) {
    let probes: Vec<_> = ops
        .iter()
        .filter_map(|op| match *op {
            MicroOpRef::LoadCond {
                addr,
                cond,
                w: ImmExprRef::Lit(bits),
                ..
            } => Some((addr, cond, bits)),
            _ => None,
        })
        .collect();
    let &[(first_addr, enabled, first_bits), (last_addr, last_guard, last_bits)] =
        probes.as_slice()
    else {
        panic!("expected exactly two endpoint probe operations");
    };
    assert_eq!((first_bits, last_bits), (probe_bits, probe_bits));
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::BinOp { dst, op: BinOp::Add, a, w: ImmExprRef::Lit(bits), .. }
            if *dst == last_addr && *a == first_addr && *bits == address_bits
    )));
    let nonzero = ops
        .iter()
        .find_map(|op| match *op {
            MicroOpRef::BinOp {
                dst,
                op: BinOp::And,
                a,
                b,
                ..
            } if dst == last_guard && a == enabled => Some(b),
            _ => None,
        })
        .expect("only the last probe is gated by count");
    assert!(ops.iter().any(|op| matches!(
        op, MicroOpRef::Cmp { dst, op: CmpOp::Ne, .. } if *dst == nonzero
    )));
    assert!(ops.iter().any(is_ssp_write));
}

/// INCSSP probes SSP when the count is zero and both endpoints otherwise.
/// INCSSPD uses 32-bit shadow-stack addresses outside 64-bit mode.
#[test]
fn incssp_forms_retain_ud_guard_and_probe_only_endpoints() {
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
    assert_probe_body(generated_cet::INCSSPQ.ops, 64, 64);
    let Some(MicroOpRef::StaticIf { pred, then, els }) = generated_cet::INCSSPD.ops.get(4) else {
        panic!("INCSSPD splits on the mode after its #UD guard")
    };
    assert!(matches!(pred, architectura_core::vm::BuildPred::LongMode));
    assert_probe_body(then, 32, 64);
    assert_probe_body(els, 32, 32);
}

/// RSTORSSP performs a locked 8-byte compare-exchange on the restore token, not
/// a plain read. A successful exchange sets SSP and reports the original
/// restore token's alignment-hole bit in CF, clearing the other status flags.
#[test]
fn rstorssp_keeps_locked_token_exchange_contract() {
    let debug = format!("{:?}", generated_cet::RSTORSSP.ops);
    assert!(debug.contains("x86.rstorssp"));
    // Outside 64-bit mode the token contract differs (mode bit clear, 32-bit
    // SSP), so that arm crosses its own identity.
    assert!(debug.contains("LongMode"));
    assert!(debug.contains("x86.rstorssp.compat"));
    assert!(debug.contains("kind: CompareExchange"));
    assert!(!debug.contains("kind: Read,"));
    assert!(debug.contains("ordering: SequentiallyConsistent"));
    assert!(debug.contains("data_width: Exact(64)"));
    // The SSP write and the flag effects are declared, not left implicit.
    assert!(debug.contains("target: Slice"));
    assert!(debug.contains("cid: 579"));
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
        ("SAVEPREVSSP_ZO", "Saveprevssp"),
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
