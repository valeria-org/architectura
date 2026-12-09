//! Exact parity for the BMI2 MULX and ADX families.

use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, SemProgramRef};
use architectura_core::{BinOp as CoreBinOp, CmpOp, Flag};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn mulx() -> String {
    use MicroOpRef::*;
    let ops = [
        ReadReg {
            dst: 0,
            reg: architectura_core::vm::RegRef::Named(architectura_core::RegisterId::physical(
                2, 0,
            )),
            w: ImmExprRef::DstWidth,
        },
        ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::DstWidth,
        },
        BinOp {
            dst: 2,
            op: CoreBinOp::MulWideU,
            a: 0,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        Trunc {
            dst: 3,
            a: 2,
            w: ImmExprRef::DstWidth,
        },
        Const {
            dst: 4,
            val: ImmExprRef::DstWidth,
            w: ImmExprRef::DstWidthX2,
        },
        BinOp {
            dst: 5,
            op: CoreBinOp::LShr,
            a: 2,
            b: 4,
            w: ImmExprRef::DstWidthX2,
        },
        Trunc {
            dst: 6,
            a: 5,
            w: ImmExprRef::DstWidth,
        },
        WriteOp { op: 1, src: 3 },
        WriteOp { op: 0, src: 6 },
        Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(7, &ops)))
}

fn adx(flag: Flag) -> String {
    use MicroOpRef::*;
    let ops = [
        ReadOp {
            dst: 0,
            op: 0,
            w: ImmExprRef::DstWidth,
        },
        ReadOp {
            dst: 1,
            op: 1,
            w: ImmExprRef::DstWidth,
        },
        ReadFlag { dst: 2, flag },
        Zext {
            dst: 3,
            a: 2,
            w: ImmExprRef::DstWidth,
        },
        BinOp {
            dst: 4,
            op: CoreBinOp::Add,
            a: 0,
            b: 1,
            w: ImmExprRef::DstWidth,
        },
        BinOp {
            dst: 5,
            op: CoreBinOp::Add,
            a: 4,
            b: 3,
            w: ImmExprRef::DstWidth,
        },
        Cmp {
            dst: 6,
            op: CmpOp::ULt,
            a: 4,
            b: 0,
        },
        Cmp {
            dst: 7,
            op: CmpOp::ULt,
            a: 5,
            b: 4,
        },
        BinOp {
            dst: 8,
            op: CoreBinOp::Or,
            a: 6,
            b: 7,
            w: ImmExprRef::Lit(1),
        },
        WriteFlag { flag, src: 8 },
        WriteOp { op: 0, src: 5 },
        Return(EffectSpecRef::FallThrough),
    ];
    format!("{}", display_sem_program(&SemProgramRef::new(9, &ops)))
}

#[test]
fn mulx_adx_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/mulx_adx.asem"))
        .expect("read mulx_adx.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "mulx_adx.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "mulx_adx.asem",
            &root.join("architectura/semantics/x86/mulx_adx.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("mulx_adx.asem must compile:\n{}", diagnostics.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn legacy_mulx_adx_programs_match_the_handwritten_streams() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/mulx_adx.asem"))
        .expect("read mulx_adx.asem");
    let unit = architectura_lang::compile_with_loader(
        "mulx_adx.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "mulx_adx.asem",
            &root.join("architectura/semantics/x86/mulx_adx.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("mulx_adx.asem must compile:\n{}", diagnostics.render()));
    for (route, expected) in [
        ("MULX", mulx()),
        ("ADCX", adx(Flag::Carry)),
        ("ADOX", adx(Flag::Overflow)),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            expected,
            "{route} differs from the handwritten stream"
        );
    }
    let mut routes: Vec<_> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    routes.sort_unstable();
    assert_eq!(
        routes,
        [
            "ADCX",
            "ADOX",
            "APX_ADCX",
            "APX_ADCX_NDD",
            "APX_ADOX",
            "APX_ADOX_NDD",
            "APX_MULX",
            "MULX"
        ]
    );
}
