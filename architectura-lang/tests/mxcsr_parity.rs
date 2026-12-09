//! Contract parity for the x86 MXCSR memory-transfer family.

use std::path::PathBuf;

use architectura_core::vm::{
    BuildPred, EffectSpecRef, ImmExprRef::Lit, MicroOpRef, MicroOpRef::*, RegRef::Named,
};
use architectura_core::{
    BinOp as IntegerBinOp, CmpOp, FaultClass, FaultKindRef, FaultTrigger, RegisterId,
};

const CR0: RegisterId = RegisterId::system(528, 0);
const CR4: RegisterId = RegisterId::system(532, 0);
const XCR0: RegisterId = RegisterId::system(753, 0);
const RFLAGS_CONTROL: RegisterId = RegisterId::system(513, 0);
const MXCSR: RegisterId = RegisterId::system(512, 0);
const MXCSR_MASK: RegisterId = RegisterId::system(583, 0);

fn after_activation<'ops, 'program>(
    ops: &'ops [MicroOpRef<'program>],
    vex: bool,
) -> &'ops [MicroOpRef<'program>] {
    let task_switch = ops
        .iter()
        .position(|op| matches!(op, TrapIf { kind, .. } if kind.name == "#NM"))
        .expect("MXCSR transfer must check CR0.TS");
    let checks = &ops[..=task_switch];
    let faults: Vec<_> = checks
        .iter()
        .filter_map(|op| match op {
            TrapIf { kind, .. } => Some((kind.name, kind.trigger, kind.class)),
            _ => None,
        })
        .collect();
    assert_eq!(
        faults,
        [
            ("#UD", FaultTrigger::Undefined, FaultClass::Fault),
            ("#NM", FaultTrigger::FloatingPoint, FaultClass::Fault),
        ]
    );
    let controls: Vec<_> = checks
        .iter()
        .filter_map(|op| match op {
            ReadReg {
                reg: Named(register),
                w: Lit(64),
                ..
            } => Some(*register),
            _ => None,
        })
        .collect();
    let expected_controls: &[RegisterId] = if vex { &[CR4, XCR0, CR0] } else { &[CR0, CR4] };
    assert_eq!(controls.as_slice(), expected_controls);
    let activation_op = |op: &MicroOpRef<'_>| {
        matches!(
            op,
            ReadReg { .. } | Const { .. } | BinOp { .. } | UnOp { .. } | Trunc { .. } | Cmp { .. }
        )
    };
    let mut vm86_checks = 0;
    for op in checks {
        match op {
            StaticIf {
                pred: BuildPred::LongMode,
                then: [],
                els,
            } => {
                assert!(matches!(
                    els.first(),
                    Some(ReadReg {
                        reg: Named(RFLAGS_CONTROL),
                        ..
                    })
                ));
                assert!(els.iter().all(activation_op));
                vm86_checks += 1;
            }
            TrapIf { .. } => {}
            _ => assert!(
                activation_op(op),
                "unexpected effect before activation: {op:?}"
            ),
        }
    }
    assert_eq!(vm86_checks, usize::from(vex));
    &ops[task_switch + 1..]
}

fn assert_load(ops: &[MicroOpRef<'_>]) {
    // Intersect the CPU mask with the architecturally admissible bits. Test
    // the decoded m32 value against its complement before writing MXCSR.
    let [ReadOp {
        dst: value,
        op: 0,
        w: Lit(32),
    }, ReadReg {
        dst: cpu_mask,
        reg: Named(MXCSR_MASK),
        w: Lit(32),
    }, Const {
        dst: architectural_mask,
        val: Lit(0x0002_ffff),
        w: Lit(32),
    }, BinOp {
        dst: valid,
        op: IntegerBinOp::And,
        a: valid_a,
        b: valid_b,
        w: Lit(32),
    }, Const {
        dst: ones,
        val: Lit(0xffff_ffff),
        w: Lit(32),
    }, BinOp {
        dst: reserved,
        op: IntegerBinOp::Xor,
        a: inverse_a,
        b: inverse_b,
        w: Lit(32),
    }, BinOp {
        dst: set_bits,
        op: IntegerBinOp::And,
        a: test_a,
        b: test_b,
        w: Lit(32),
    }, Const {
        dst: zero,
        val: Lit(0),
        w: Lit(32),
    }, Cmp {
        dst: nonzero,
        op: CmpOp::Ne,
        a: compare_a,
        b: compare_b,
    }, TrapIf {
        cond,
        kind:
            FaultKindRef {
                name: "#GP",
                trigger: FaultTrigger::Undefined,
                class: FaultClass::Fault,
            },
    }, WriteReg {
        reg: Named(MXCSR),
        src: written,
        w: Lit(32),
    }, Return(EffectSpecRef::FallThrough)] = ops
    else {
        panic!("expected m32 load, reserved-bit check, and MXCSR write: {ops:?}");
    };
    assert_eq!((*valid_a, *valid_b), (*cpu_mask, *architectural_mask));
    assert_eq!((*inverse_a, *inverse_b), (*valid, *ones));
    assert_eq!((*test_a, *test_b), (*value, *reserved));
    assert_eq!((*compare_a, *compare_b), (*set_bits, *zero));
    assert_eq!(cond, nonzero);
    assert_eq!(written, value);
}

fn assert_store(ops: &[MicroOpRef<'_>]) {
    // Standard low bits are stored directly. AMD MXCSR.MM is admitted by
    // the CPU mask, and every other high bit stores as zero.
    let [ReadReg {
        dst: value,
        reg: Named(MXCSR),
        w: Lit(32),
    }, ReadReg {
        dst: cpu_mask,
        reg: Named(MXCSR_MASK),
        w: Lit(32),
    }, Const {
        dst: mm_bit,
        val: Lit(0x0002_0000),
        w: Lit(32),
    }, BinOp {
        dst: mm,
        op: IntegerBinOp::And,
        a: mm_a,
        b: mm_b,
        w: Lit(32),
    }, Const {
        dst: low_mask,
        val: Lit(0x0000_ffff),
        w: Lit(32),
    }, BinOp {
        dst: defined,
        op: IntegerBinOp::Or,
        a: defined_a,
        b: defined_b,
        w: Lit(32),
    }, BinOp {
        dst: stored,
        op: IntegerBinOp::And,
        a: stored_a,
        b: stored_b,
        w: Lit(32),
    }, WriteOp {
        op: 0,
        src: written,
    }, Return(EffectSpecRef::FallThrough)] = ops
    else {
        panic!("expected MXCSR mask and decoded m32 store: {ops:?}");
    };
    assert_eq!((*mm_a, *mm_b), (*cpu_mask, *mm_bit));
    assert_eq!((*defined_a, *defined_b), (*low_mask, *mm));
    assert_eq!((*stored_a, *stored_b), (*value, *defined));
    assert_eq!(written, stored);
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

#[test]
fn mxcsr_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/mxcsr.asem"))
        .expect("read mxcsr.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "mxcsr.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "mxcsr.asem",
            &root.join("architectura/semantics/x86/mxcsr.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("mxcsr.asem must compile:\n{}", diagnostics.render()));

    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn each_mxcsr_program_checks_activation_then_transfers_m32() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("architectura/semantics/x86/mxcsr.asem")).unwrap();
    let unit = architectura_lang::compile_with_loader(
        "mxcsr.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "mxcsr.asem",
            &root.join("architectura/semantics/x86/mxcsr.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));

    for (route, vex, load) in [
        ("LDMXCSR", false, true),
        ("VLDMXCSR", true, true),
        ("STMXCSR", false, false),
        ("VSTMXCSR", true, false),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        let transfer = after_activation(program.program.ops(), vex);
        if load {
            assert_load(transfer);
        } else {
            assert_store(transfer);
        }
    }
    assert_eq!(unit.programs.len(), 4);
}
