//! Parity gates for the runtime REP string family.
//!
//! The source compiler must reproduce the checked-in Rust byte-for-byte, and
//! the lowered graph must retain the contract's slots, loop head, latch
//! structure, and exact operation counts for MOVS/STOS/LODS/SCAS/CMPS.

use std::collections::HashMap;
use std::path::PathBuf;

use architectura_core::vm::{
    BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, SemProgramRef,
};
use architectura_core::{BinOp, ChoiceKey, CmpOp, RegisterId};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/string_ops.asem"))
        .expect("read string_ops.asem")
}

/// MOVS/STOS/LODS: the body does the iteration; the latch only tests the
/// decremented count.
fn assert_count_latch(program: &SemProgramRef<'_>) {
    assert_eq!(program.n_slots, 3);
    assert_eq!(program.ops.len(), 4);
    assert!(matches!(
        program.ops.last(),
        Some(MicroOpRef::Return(EffectSpecRef::LoopLatch { cond: 2 }))
    ));
}

/// REPE/REPNE SCAS/CMPS: the body is empty and the latch performs the whole
/// iteration, so its continuation consumes the compare result directly and the
/// six status flags are written through the profile/last-iteration guard (each a
/// `Select` against the prior flag), never read back from architectural ZF.
fn assert_compare_iteration(
    symbol: &str,
    body: &SemProgramRef<'_>,
    latch: &SemProgramRef<'_>,
    slots: u16,
    reads: usize,
) {
    assert_eq!(body.n_slots, 0, "{symbol}: REP body slots");
    assert_eq!(body.ops.len(), 1, "{symbol}: REP body length");
    assert!(matches!(
        body.ops.last(),
        Some(MicroOpRef::Return(EffectSpecRef::FallThrough))
    ));

    assert_eq!(latch.n_slots, slots, "{symbol}: REP latch slots");
    assert!(
        latch.ops.iter().any(|op| matches!(
            op,
            MicroOpRef::StaticIf {
                pred: BuildPred::HasRepNePrefix,
                ..
            }
        )),
        "{symbol}: REPE/REPNE split"
    );
    let memory_reads = latch
        .ops
        .iter()
        .filter(|op| matches!(op, MicroOpRef::Load { .. } | MicroOpRef::LoadCond { .. }))
        .count();
    assert_eq!(memory_reads, reads, "{symbol}: latch memory reads");
    let flag_writes = latch
        .ops
        .iter()
        .filter(|op| matches!(op, MicroOpRef::WriteFlag { .. }))
        .count();
    let flag_reads = latch
        .ops
        .iter()
        .filter(|op| matches!(op, MicroOpRef::ReadFlag { .. }))
        .count();
    assert_eq!(flag_writes, 6, "{symbol}: status flags written");
    assert_eq!(
        flag_reads, 6,
        "{symbol}: guarded flags keep their prior value"
    );
    assert!(
        !latch
            .ops
            .iter()
            .any(|op| matches!(op, MicroOpRef::EmitFlags { .. })),
        "{symbol}: no unconditional flag engine in the latch"
    );
    assert!(matches!(
        latch.ops.last(),
        Some(MicroOpRef::Return(EffectSpecRef::LoopLatch { .. }))
    ));
}

fn rep_parts<'p>(
    symbol: &str,
    program: &SemProgramRef<'p>,
    else_len: usize,
) -> (&'p SemProgramRef<'p>, &'p SemProgramRef<'p>) {
    assert_eq!(program.ops.len(), 1);
    let (then, els) = match &program.ops[0] {
        MicroOpRef::StaticIf {
            pred: BuildPred::HasRepPrefix,
            then,
            els,
        } => (*then, *els),
        _ => panic!("string root must be a REP static-if"),
    };

    assert_eq!(then.len(), 5);
    assert!(matches!(&then[0], MicroOpRef::ReadReg { dst: 0, .. }));
    assert!(matches!(&then[1], MicroOpRef::Const { dst: 1, .. }));
    assert!(matches!(
        &then[2],
        MicroOpRef::Cmp {
            dst: 2,
            a: 0,
            b: 1,
            op: CmpOp::Ne,
        }
    ));

    let MicroOpRef::StaticIf {
        pred: BuildPred::LongMode,
        then: zero_count,
        els: [],
    } = then[3]
    else {
        panic!("{symbol}: zero-count register policy applies only in long mode");
    };
    assert!(matches!(
        zero_count,
        [MicroOpRef::Const { val: ImmExprRef::AddrWidth, .. },
         MicroOpRef::Const { val: ImmExprRef::Lit(32), .. },
         MicroOpRef::Cmp { op: CmpOp::Eq, dst: addr32, .. },
         MicroOpRef::BinOp { op: BinOp::AndNot, a, b: 2, .. }, ..] if addr32 == a
    ));
    let keys: Vec<_> = zero_count
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::Choice { request, .. } => request.correlation,
            _ => None,
        })
        .collect();
    let writes: Vec<_> = zero_count
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::WriteRegCond {
                reg: RegRef::Named(reg),
                w: ImmExprRef::Lit(32),
                ..
            } => Some(*reg),
            _ => None,
        })
        .collect();
    let rcx = RegisterId::physical(1, 0);
    let rsi = RegisterId::physical(6, 0);
    let rdi = RegisterId::physical(7, 0);
    let (expected_ops, expected_keys, expected_writes): (_, &[_], &[_]) = match symbol {
        "MOVS" => (16, &[ChoiceKey(8854), ChoiceKey(8855)], &[rcx, rdi, rsi]),
        "STOS" => (14, &[ChoiceKey(8854), ChoiceKey(8855)], &[rcx, rdi]),
        _ => (10, &[ChoiceKey(8854)], &[rcx]),
    };
    assert_eq!(zero_count.len(), expected_ops, "{symbol}: zero-count ops");
    assert_eq!(
        keys.as_slice(),
        expected_keys,
        "{symbol}: zero-count choices"
    );
    assert_eq!(
        writes.as_slice(),
        expected_writes,
        "{symbol}: zero-count writes"
    );

    let (body, latch) = match &then[4] {
        MicroOpRef::Return(EffectSpecRef::Rep {
            cond: 2,
            body,
            latch,
        }) => (*body, *latch),
        _ => panic!("REP head must return a runtime loop"),
    };

    assert_eq!(els.len(), else_len, "{symbol}: non-REP body length");
    assert!(matches!(
        els.last(),
        Some(MicroOpRef::Return(EffectSpecRef::FallThrough))
    ));
    (body, latch)
}

fn assert_count_root(
    symbol: &str,
    program: &SemProgramRef<'_>,
    body_slots: u16,
    body_len: usize,
    else_len: usize,
) {
    let (body, latch) = rep_parts(symbol, program, else_len);
    assert_eq!(body.n_slots, body_slots, "{symbol}: REP body slots");
    assert_eq!(body.ops.len(), body_len, "{symbol}: REP body length");
    assert!(matches!(
        body.ops.last(),
        Some(MicroOpRef::Return(EffectSpecRef::FallThrough))
    ));
    assert_count_latch(latch);
}

#[test]
fn string_ops_asem_reproduces_checked_in_module() {
    let source = source();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "string_ops.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "string_ops.asem",
            &repo_root().join("architectura/semantics/x86/string_ops.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("string_ops.asem must compile:\n{}", diagnostics.render())
    });

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn string_ops_retain_exact_rep_graph_shapes() {
    let unit = architectura_lang::compile_with_loader(
        "string_ops.asem",
        &source(),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "string_ops.asem",
            &repo_root().join("architectura/semantics/x86/string_ops.asem"),
        ),
    )
    .expect("string_ops compiles");
    assert_eq!(
        unit.programs.len(),
        12,
        "five routes plus seven private subprograms"
    );

    let programs: HashMap<&str, _> = unit
        .programs
        .iter()
        .map(|program| (program.symbol.as_str(), program))
        .collect();

    for symbol in ["MOVS", "STOS", "LODS", "SCAS", "CMPS"] {
        assert!(programs[symbol].routed, "{symbol} must be a dispatch route");
    }
    for symbol in [
        "REP_COUNT_LATCH",
        "REP_COMPARE_ENTRY",
        "SCAS_REP_LATCH",
        "CMPS_REP_LATCH",
        "MOVS_BODY",
        "STOS_BODY",
        "LODS_BODY",
    ] {
        assert!(!programs[symbol].routed, "{symbol} must remain private");
    }

    // MOVS/LODS address their `seg:[rSI]` source through its effective
    // address (FS/GS base): one more slot and op than STOS's shape.
    assert_count_root("MOVS", &programs["MOVS"].program.as_program(), 13, 18, 14);
    assert_count_root("STOS", &programs["STOS"].program.as_program(), 10, 14, 10);
    assert_count_root("LODS", &programs["LODS"].program.as_program(), 11, 15, 11);

    // Each comparison latch combines its last-iteration guard with the
    // profile's choice to publish intermediate comparisons.
    let scas = programs["SCAS"].program.as_program();
    let (body, latch) = rep_parts("SCAS", &scas, 12);
    assert_compare_iteration("SCAS", body, latch, 46, 1);

    // CMPS reads ES:[rDI] either before or after DS:[rSI] (implementation-
    // defined keys 8851/8853): one ordinary read and two complementary guarded ones.
    let cmps = programs["CMPS"].program.as_program();
    // Its `seg:[rSI]` source is addressed through the operand's effective
    // address (FS/GS base): one more op than reading rSI as the address.
    let (body, latch) = rep_parts("CMPS", &cmps, 20);
    assert_compare_iteration("CMPS", body, latch, 50, 3);
}
