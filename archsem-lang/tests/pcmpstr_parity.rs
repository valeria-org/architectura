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

use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use archsem_core::Flag;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    normalized[normalized.find("//! ").expect("generated module header")..].to_string()
}

fn route<'a>(
    unit: &'a archsem_lang::CompiledUnit,
    name: &str,
) -> &'a archsem_lang::CompiledProgram {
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
    let source = std::fs::read_to_string(root.join("semantics/x86/pcmpstr.asem"))
        .expect("read pcmpstr.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/pcmpstr_programs.rs"))
            .expect("read pcmpstr_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "pcmpstr.asem",
        &source,
        &archsem_lang::FileLoader::new("pcmpstr.asem", &root.join("semantics/x86/pcmpstr.asem")),
    )
    .unwrap_or_else(|diagnostics| panic!("pcmpstr.asem must compile:\n{}", diagnostics.render()));
    assert_eq!(module_body(&generated), module_body(&checked_in));
}

#[test]
fn all_routes_preserve_the_handwritten_phase_machine_shape() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/pcmpstr.asem"))
        .expect("read pcmpstr.asem");
    let unit = archsem_lang::compile_with_loader(
        "pcmpstr.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new("pcmpstr.asem", &root.join("semantics/x86/pcmpstr.asem")),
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
    // row's behaviour is identical. The REX.W routes instantiate them at
    // `len_bits = 64` instead, which changes only the length-derivation slots;
    // the phase machine this test pins is the same shape, so they are asserted
    // here too.
    assert_eq!(unit.programs.len(), 12);

    for name in [
        "PCMPESTRI",
        "PCMPESTRM",
        "PCMPISTRI",
        "PCMPISTRM",
        "VPCMPESTRI",
        "VPCMPESTRM",
        "VPCMPISTRI",
        "VPCMPISTRM",
        "PCMPESTRI64",
        "PCMPESTRM64",
        "VPCMPESTRI64",
        "VPCMPESTRM64",
    ] {
        let program = route(&unit, name).program.as_program();
        assert_eq!(program.n_slots, 64, "{name}: slot count");
        // The STRI routes lead with two constants and the STRM routes with
        // one: `v7` only ever fed the index-writing output phase, so the mask
        // forms no longer materialize it.
        // The `V` prefix (AVX) and the `64` suffix (REX.W) select an encoding,
        // not a behaviour: strip both to get the family identity these
        // structural assertions key on.
        let family = name.trim_start_matches('V').trim_end_matches("64");
        let phases = if family.ends_with('I') { 10 } else { 9 };
        let base = phases - 6;
        assert_eq!(program.ops.len(), phases, "{name}: top-level phase count");
        assert!(matches!(
            program.ops[0],
            MicroOpRef::ReadOp {
                dst: 0,
                op: 0,
                w: ImmExprRef::Lit(128)
            }
        ));
        assert!(matches!(
            program.ops[1],
            MicroOpRef::ReadOp {
                dst: 1,
                op: 1,
                w: ImmExprRef::Lit(128)
            }
        ));
        assert!(matches!(
            program.ops[2],
            MicroOpRef::Const {
                dst: 6,
                val: ImmExprRef::Lit(1),
                w: ImmExprRef::Lit(32)
            }
        ));
        if family.ends_with('I') {
            assert!(matches!(
                program.ops[3],
                MicroOpRef::Const {
                    dst: 7,
                    val: ImmExprRef::Lit(0),
                    w: ImmExprRef::Lit(32)
                }
            ));
        }
        for offset in 0..5 {
            assert!(matches!(
                program.ops[base + offset],
                MicroOpRef::Unroll { .. }
            ));
        }
        assert!(matches!(
            program.ops[phases - 1],
            MicroOpRef::Return(EffectSpecRef::FallThrough)
        ));

        let validity = phase(&program.ops[base]);
        // The VEX routes carry a `V` prefix but are the same explicit- vs
        // implicit-length families, so the discriminator has to ignore it.
        if family.starts_with("PCMPESTR") {
            assert!(matches!(
                validity.first(),
                Some(MicroOpRef::ReadReg { dst: 20, reg: RegRef::Named(reg), .. })
                    if reg.cid == 0
            ));
        } else {
            assert!(matches!(
                validity.first(),
                Some(MicroOpRef::Const {
                    dst: 2,
                    val: ImmExprRef::Lit(0),
                    w: ImmExprRef::Lit(32)
                })
            ));
        }

        let aggregation = phase(&program.ops[base + 1]);
        assert_eq!(aggregation.len(), 1, "{name}: aggregation dispatch wrapper");
        assert!(matches!(aggregation[0], MicroOpRef::StaticIf { .. }));
        let polarity = phase(&program.ops[base + 2]);
        assert_eq!(polarity.len(), 1, "{name}: polarity dispatch wrapper");
        assert!(matches!(polarity[0], MicroOpRef::StaticIf { .. }));

        let output = phase(&program.ops[base + 3]);
        if family.ends_with('I') {
            assert_eq!(output.len(), 6, "{name}: STRI output body");
            assert!(matches!(output[0], MicroOpRef::Cmp { dst: 20, .. }));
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
        let flags = phase(&program.ops[base + 4]);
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
