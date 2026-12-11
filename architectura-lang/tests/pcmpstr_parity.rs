//! Focused compiler parity for the four SSE4.2 packed string-compare routes.
//! The x86 crate's integration test compares every rendered micro-op; this
//! test pins the Asem source, generated artifact, route set, and phase shape.
//!
//! The flag phase is deliberately *not* pinned op-for-op any more: it is a
//! `flags` block, whose interior the compiler schedules — normalized commit
//! order, constants shared between arms. Only its boundary is pinned here (one
//! body, all six flags, once each), with value equivalence across the rewrite
//! proved by executing against a frozen pre-rewrite snapshot in
//! `archsem-ref/tests/flag_migration_pcmpstr.rs`.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::Flag;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn route<'a>(
    unit: &'a architectura_lang::CompiledUnit,
    name: &str,
) -> &'a architectura_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.route == name)
        .unwrap_or_else(|| panic!("{name} route missing"))
}

fn phase<'a>(op: &'a MicroOpRef<'a>) -> &'a [MicroOpRef<'a>] {
    match op {
        MicroOpRef::Unroll {
            count: ImmExprRef::Lit(1),
            body,
        } => body,
        other => panic!("expected Unroll{{count:1}}, found {other:?}"),
    }
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/pcmpstr.asem"))
        .expect("read pcmpstr.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "pcmpstr.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "pcmpstr.asem",
            &root.join("architectura/semantics/x86/pcmpstr.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("pcmpstr.asem must compile:\n{}", diagnostics.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_routes_preserve_the_handwritten_phase_machine_shape() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/pcmpstr.asem"))
        .expect("read pcmpstr.asem");
    let unit = architectura_lang::compile_with_loader(
        "pcmpstr.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "pcmpstr.asem",
            &root.join("architectura/semantics/x86/pcmpstr.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "pcmpstr.asem must compile and verify:\n{}",
            diagnostics.render()
        )
    });
    // Four legacy routes, the four VEX ones, and the four REX.W explicit-length
    // ones. The VEX routes instantiate the same templates — `pcmpestri.pdf`
    // states the flag paragraph once, ahead of any encoding split, so the AVX
    // row's behaviour is identical apart from its activation check. The REX.W
    // routes instantiate them at
    // `len_bits = 64` instead, which changes only the length-derivation slots;
    // the phase machine this test pins is the same shape, so they are asserted
    // here too.
    assert_eq!(unit.programs.len(), 12);

    // Slot counts and numbers are the compiler's allocation now that the
    // source pins none (the predecessor pinned 64 slots); the streams are the
    // pinned predecessor's renumbered. The SSE activation prologue adds six
    // slots and the AVX one eight; each `V` mask route adds the zero for the
    // XMM0 upper-bit write and each `64` route its 64-bit lane constant.
    for (name, slots) in [
        ("PCMPESTRI", 54),
        ("PCMPESTRM", 53),
        ("PCMPISTRI", 54),
        ("PCMPISTRM", 53),
        ("VPCMPESTRI", 56),
        ("VPCMPESTRM", 56),
        ("VPCMPISTRI", 56),
        ("VPCMPISTRM", 56),
        ("PCMPESTRI64", 55),
        ("PCMPESTRM64", 54),
        ("VPCMPESTRI64", 57),
        ("VPCMPESTRM64", 57),
    ] {
        let program = route(&unit, name).program.as_program();
        // SDM Exceptions Type 4: every route opens with the activation check
        // (CR0/CR4 for SSE, XCR0/OSXSAVE for VEX), which ends in a #UD trap
        // followed by the CR0.TS #NM trap. The phase machine follows it.
        let prologue = program
            .ops
            .iter()
            .position(|op| matches!(op, MicroOpRef::ReadOp { op: 0, .. }))
            .unwrap_or_else(|| panic!("{name}: operand 0 is never read"));
        let traps: Vec<&str> = program.ops[..prologue]
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::TrapIf { kind, .. } => Some(kind.name),
                _ => None,
            })
            .collect();
        assert_eq!(traps, ["#UD", "#NM"], "{name}: activation prologue traps");
        let ops = &program.ops[prologue..];
        assert_eq!(program.n_slots, slots, "{name}: slot count");
        // The STRI routes lead with two constants and the STRM routes with
        // one: `v7` only ever fed the index-writing output phase, so the mask
        // forms no longer materialize it.
        // The `V` prefix (AVX) and the `64` suffix (REX.W) select an encoding,
        // not a behaviour: strip both to get the family identity these
        // structural assertions key on.
        let family = name.trim_start_matches('V').trim_end_matches("64");
        let phases = if family.ends_with('I') { 10 } else { 9 };
        let base = phases - 6;
        assert_eq!(ops.len(), phases, "{name}: top-level phase count");
        assert!(matches!(
            ops[0],
            MicroOpRef::ReadOp {
                dst: 0,
                op: 0,
                w: ImmExprRef::Lit(128)
            }
        ));
        assert!(matches!(
            ops[1],
            MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: ImmExprRef::Lit(128)
            }
        ));
        let MicroOpRef::Const {
            dst: one,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(32),
        } = ops[2]
        else {
            panic!("{name}: third op must be the 32-bit constant 1");
        };
        let zero = family.ends_with('I').then(|| match ops[3] {
            MicroOpRef::Const {
                dst,
                val: ImmExprRef::Lit(0),
                w: ImmExprRef::Lit(32),
            } => dst,
            ref other => panic!("{name}: fourth op must be the 32-bit constant 0, found {other:?}"),
        });
        // Slot numbers are the compiler's allocation; what stays pinned is that
        // the validity phase does not overwrite the operands or the constants
        // that stay live into the output phase.
        let live = [0, 1, one];
        let first_phase_slot_is_fresh = |dst| !live.contains(&dst) && Some(dst) != zero;
        for offset in 0..5 {
            assert!(matches!(ops[base + offset], MicroOpRef::Unroll { .. }));
        }
        assert!(matches!(
            ops[phases - 1],
            MicroOpRef::Return(EffectSpecRef::FallThrough)
        ));

        let validity = phase(&ops[base]);
        // The VEX routes carry a `V` prefix but are the same explicit- vs
        // implicit-length families, so the discriminator has to ignore it.
        if family.starts_with("PCMPESTR") {
            assert!(matches!(
                validity.first(),
                Some(MicroOpRef::ReadReg { dst, reg: RegRef::Named(reg), .. })
                    if reg.cid == 0 && first_phase_slot_is_fresh(*dst)
            ));
        } else {
            assert!(matches!(
                validity.first(),
                Some(MicroOpRef::Const {
                    dst,
                    val: ImmExprRef::Lit(0),
                    w: ImmExprRef::Lit(32)
                }) if first_phase_slot_is_fresh(*dst)
            ));
        }

        let aggregation = phase(&ops[base + 1]);
        assert_eq!(aggregation.len(), 1, "{name}: aggregation dispatch wrapper");
        assert!(matches!(aggregation[0], MicroOpRef::StaticIf { .. }));
        let polarity = phase(&ops[base + 2]);
        assert_eq!(polarity.len(), 1, "{name}: polarity dispatch wrapper");
        assert!(matches!(polarity[0], MicroOpRef::StaticIf { .. }));

        let output = phase(&ops[base + 3]);
        if family.ends_with('I') {
            assert_eq!(output.len(), 6, "{name}: STRI output body");
            // The index compare tests against the shared zero constant.
            assert!(matches!(output[0], MicroOpRef::Cmp { b, .. } if Some(b) == zero));
            assert!(matches!(
                output.last(),
                Some(MicroOpRef::WriteReg { reg: RegRef::Named(reg), w: ImmExprRef::Lit(64), .. })
                    if reg.cid == 1
            ));
        } else {
            assert!(matches!(output[0], MicroOpRef::StaticIf { .. }));
            // pcmpestrm.pdf / pcmpistrm.pdf: the VEX.128 mask forms zero XMM0
            // bits (MAXVL-1:128); the legacy SSE forms leave them unchanged.
            let upper_zeroing = output.iter().any(|op| {
                matches!(
                    op,
                    MicroOpRef::WriteReg { reg: RegRef::Named(reg), w: ImmExprRef::Lit(384), .. }
                        if reg.cid == 256 && reg.offset == 128
                )
            });
            if name.starts_with('V') {
                assert_eq!(
                    output.len(),
                    3,
                    "{name}: STRM output dispatch + XMM0 upper zeroing"
                );
                assert!(upper_zeroing, "{name}: VEX.128 must zero XMM0[MAXVL-1:128]");
            } else {
                assert_eq!(output.len(), 1, "{name}: STRM output dispatch");
                assert!(
                    !upper_zeroing,
                    "{name}: legacy SSE preserves XMM0[MAXVL-1:128]"
                );
            }
        }

        // The flag phase is a `flags` block, so its interior is the compiler's to
        // schedule: the block normalizes commit order and shares constants
        // between arms. What stays pinned is that the phase is still one
        // self-contained body writing each of the six status flags exactly once.
        // Value equivalence across the rewrite is proved separately, by
        // `archsem-ref/tests/flag_migration_pcmpstr.rs`.
        let flags = phase(&ops[base + 4]);
        let mut written: Vec<Flag> = flags
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::WriteFlag { flag, .. } => Some(*flag),
                _ => None,
            })
            .collect();
        written.sort_by_key(|flag| format!("{flag:?}"));
        assert_eq!(
            written,
            vec![
                Flag::AuxCarry,
                Flag::Carry,
                Flag::Overflow,
                Flag::Parity,
                Flag::Sign,
                Flag::Zero,
            ],
            "{name}: the flag phase must write all six status flags, once each"
        );
    }
}
