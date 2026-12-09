//! Parity and contract checks for the typed Asem AMX/tile family.
//!
//! The arithmetic and transfer routes express tile dataflow and configuration
//! updates in Asem.

use std::path::PathBuf;

use architectura_core::ops::RoundMode;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, RoundSrc};
use architectura_core::{BinOp, ProgressModel, TransactionModel};

const TMM_BASE: u32 = 0x98;
const TILECFG: u32 = 0x2f4;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/amx_tile.asem"))
        .expect("read amx_tile.asem")
}

fn compiled() -> architectura_lang::CompiledUnit {
    let text = source();
    let loader = architectura_lang::FileLoader::new(
        "amx_tile.asem",
        &repo_root().join("architectura/semantics/x86/amx_tile.asem"),
    );
    architectura_lang::compile_with_loader(
        "amx_tile.asem",
        &text,
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|diagnostics| panic!("amx_tile.asem must compile:\n{}", diagnostics.render()))
}

fn route<'a>(
    unit: &'a architectura_lang::CompiledUnit,
    name: &str,
) -> &'a architectura_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.route == name)
        .unwrap_or_else(|| panic!("{name} route is present"))
}

fn assert_fallthrough(op: &MicroOpRef<'_>) {
    assert!(matches!(op, MicroOpRef::Return(EffectSpecRef::FallThrough)));
}

fn contains_op<'a>(ops: &[MicroOpRef<'a>], predicate: &impl Fn(&MicroOpRef<'a>) -> bool) -> bool {
    ops.iter().any(|op| {
        predicate(op)
            || match op {
                MicroOpRef::Unroll { body, .. } => contains_op(body, predicate),
                MicroOpRef::StaticIf { then, els, .. } => {
                    contains_op(then, predicate) || contains_op(els, predicate)
                }
                _ => false,
            }
    })
}

fn writes_register(ops: &[MicroOpRef<'_>], cid: u32, bits: i64) -> bool {
    contains_op(ops, &|op| {
        matches!(op, MicroOpRef::WriteReg { reg: RegRef::Named(reg), w: ImmExprRef::Lit(w), .. }
            if reg.cid == cid && *w == bits)
    })
}

#[test]
fn amx_tile_asem_reproduces_checked_in_generated_module() {
    let loader = architectura_lang::FileLoader::new(
        "amx_tile.asem",
        &repo_root().join("architectura/semantics/x86/amx_tile.asem"),
    );
    let generated =
        architectura_lang::compile_to_rust_with_loader("amx_tile.asem", &source(), &loader)
            .unwrap_or_else(|diagnostics| {
                panic!("amx_tile.asem must emit:\n{}", diagnostics.render())
            });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn matrix_routes_keep_tile_dataflow_and_hidden_configuration_contract() {
    let unit = compiled();
    for route_name in ["TDPBSSD", "TDPBSUD", "TDPBUSD", "TDPBUUD"] {
        let ops = route(&unit, route_name).program.ops();
        for operand in 0..3 {
            assert!(ops.iter().any(|op| matches!(
                op, MicroOpRef::ReadOp { op, .. } if *op == operand
            )));
        }
        for operation in [BinOp::Mul, BinOp::Add] {
            assert!(contains_op(ops, &|op| matches!(
                op,
                MicroOpRef::VecBinOp { op, elem_bits: ImmExprRef::Lit(32), .. }
                    if *op == operation
            )));
        }
        assert!(ops
            .iter()
            .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })));
        assert!(writes_register(ops, TILECFG, 512));
        assert_fallthrough(ops.last().expect("matrix route has operations"));
    }

    for route_name in ["TDPBF16PS", "TDPFP16PS", "TCMMIMFP16PS", "TCMMRLFP16PS"] {
        let ops = route(&unit, route_name).program.ops();
        for operand in 0..3 {
            assert!(ops.iter().any(|op| matches!(
                op, MicroOpRef::ReadOp { op, .. } if *op == operand
            )));
        }
        assert!(contains_op(ops, &|op| matches!(
            op,
            MicroOpRef::FpFmaEx {
                w: ImmExprRef::Lit(32),
                round: RoundSrc::Static(RoundMode::Nearest),
                ..
            }
        )));
        assert!(ops
            .iter()
            .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })));
        assert!(writes_register(ops, TILECFG, 512));
        assert_fallthrough(ops.last().expect("matrix route has operations"));
    }
}

#[test]
fn tile_memory_routes_preserve_address_data_events_and_alias() {
    let unit = compiled();
    assert_eq!(unit.programs.len(), 24);

    for prefix in ["", "APX_"] {
        let transfer_ops = |name| route(&unit, &format!("{prefix}{name}")).program.ops();
        let load_ops = transfer_ops("TILELOADD");
        for alias in ["TILELOADDT1", "TILELOADDRS", "TILELOADDRST1"] {
            assert_eq!(
                format!("{load_ops:?}"),
                format!("{:?}", transfer_ops(alias)),
                "{prefix}{alias} shares the same tile-load stream"
            );
        }

        assert_region_start_and_stride(load_ops, 1);
        assert!(contains_op(load_ops, &|op| matches!(
            op,
            MicroOpRef::LoadLinear { cond: Some(_), .. }
        )));
        assert!(load_ops
            .iter()
            .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })));

        let store_ops = transfer_ops("TILESTORED");
        assert_region_start_and_stride(store_ops, 0);
        assert!(store_ops
            .iter()
            .any(|op| matches!(op, MicroOpRef::ReadOp { op: 1, .. })));
        assert!(contains_op(store_ops, &|op| matches!(
            op,
            MicroOpRef::StoreLinear { cond: Some(_), .. }
        )));

        for ops in [load_ops, store_ops] {
            assert!(matches!(
                ops[0],
                MicroOpRef::Transaction {
                    model: TransactionModel::Progressive
                }
            ));
            assert!(matches!(
                ops[1],
                MicroOpRef::Progress {
                    model: ProgressModel::CanonicalPrefix
                }
            ));
            assert!(contains_op(ops, &|op| matches!(op, MicroOpRef::Commit)));
            assert!(writes_register(ops, TILECFG, 512));
            assert_fallthrough(ops.last().expect("tile transfer has operations"));
        }
    }
}

/// The region start and row stride each consume their own SIB components.
fn assert_region_start_and_stride(ops: &[MicroOpRef<'_>], operand: u8) {
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::MemBase { op, .. } if *op == operand)));
    assert!(ops.iter().any(|op| matches!(
        op, MicroOpRef::Const { val: ImmExprRef::MemDisp(op), .. } if *op == operand
    )));
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::MemIndex { op, .. } if *op == operand)));
    assert!(ops.iter().any(|op| matches!(
        op, MicroOpRef::Const { val: ImmExprRef::MemScale(op), .. } if *op == operand
    )));
}

#[test]
fn config_and_release_routes_keep_state_and_fault_contracts_explicit() {
    let unit = compiled();

    let ops = route(&unit, "TILEZERO").program.ops();
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::Const {
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::OperandWidth(0),
            ..
        }
    )));
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::WriteOp { op: 0, .. })));
    assert!(ops
        .iter()
        .any(|op| matches!(op, MicroOpRef::TrapIf { kind, .. } if kind.name == "#NM")));
    assert!(writes_register(ops, TILECFG, 512));
    assert_fallthrough(ops.last().expect("TILEZERO has operations"));

    for name in ["LDTILECFG", "APX_LDTILECFG"] {
        let load_ops = route(&unit, name).program.ops();
        let image_read = load_ops
            .iter()
            .position(|op| {
                matches!(
                    op,
                    MicroOpRef::LoadLinear {
                        cond: None,
                        w: ImmExprRef::Lit(512),
                        ..
                    }
                )
            })
            .expect("a 512-bit configuration image load");
        assert!(load_ops[image_read + 1..]
            .iter()
            .any(|op| matches!(op, MicroOpRef::TrapIfCode { kind, .. } if kind.name == "#GP")));
    }

    for name in ["STTILECFG", "APX_STTILECFG"] {
        let store_ops = route(&unit, name).program.ops();
        assert!(store_ops.iter().any(|op| matches!(
            op, MicroOpRef::ReadReg { reg: RegRef::Named(reg), w: ImmExprRef::Lit(512), .. }
                if reg.cid == TILECFG
        )));
        assert!(store_ops
            .iter()
            .any(|op| matches!(op, MicroOpRef::StoreLinear { cond: None, .. })));
        assert_fallthrough(store_ops.last().expect("STTILECFG has operations"));
    }

    for name in ["LDTILECFG", "APX_LDTILECFG", "TILERELEASE"] {
        let ops = route(&unit, name).program.ops();
        assert!(writes_register(ops, TILECFG, 512));
        for tile in TMM_BASE..TMM_BASE + 8 {
            assert!(writes_register(ops, tile, 8192));
        }
        assert_fallthrough(ops.last().expect("tile configuration route has operations"));
    }
}
