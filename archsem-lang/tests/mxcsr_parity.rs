//! Migration parity for the x86 MXCSR memory-transfer family.
//!
//! LDMXCSR/STMXCSR (and their decoder V-route aliases) are generated from
//! `semantics/x86/mxcsr.asem`. This test checks that the checked-in generated
//! module is reproducible and that each route retains the handwritten slot/op
//! structure and system-register identity. LDMXCSR adds the architectural
//! reserved-bit `#GP(0)` check ahead of the register write, which the retired
//! handwritten stream did not model. STMXCSR likewise masks the reserved bits
//! out of the stored image ("The reserved bits in the MXCSR register are stored
//! as 0s."), which the handwritten stream also did not model — see the note on
//! `STMXCSR_EXPECTED`.

use std::path::PathBuf;

use archsem_core::display_sem_program;
use archsem_core::vm::{EffectSpec, ImmExprRef::Lit, MicroOpRef::*, RegRef::Named};
use archsem_core::{FaultClass, FaultKindRef, FaultTrigger, RegisterId, SemProgram};

const MXCSR: RegisterId = RegisterId::system(512, 0);
const MXCSR_MASK: RegisterId = RegisterId::system(583, 0);

/// LDMXCSR raises `#GP(0)` if the source sets a bit the executing CPU's
/// `MXCSR_MASK` capability input reserves (bits 31:18 and 16 always, DAZ and
/// AMD's MXCSR.MM (bit 17) where unsupported), ahead of the register write.
static LDMXCSR_EXPECTED: SemProgram = SemProgram::new(
    10,
    &[
        EffAddr { dst: 0, op: 0 },
        Load {
            dst: 1,
            addr: 0,
            w: Lit(32),
        },
        ReadReg {
            dst: 2,
            reg: Named(MXCSR_MASK),
            w: Lit(32),
        },
        Const {
            dst: 3,
            val: Lit(0x2_FFFF),
            w: Lit(32),
        },
        BinOp {
            dst: 4,
            op: archsem_core::BinOp::And,
            a: 2,
            b: 3,
            w: Lit(32),
        },
        Const {
            dst: 5,
            val: Lit(0xFFFF_FFFF),
            w: Lit(32),
        },
        BinOp {
            dst: 6,
            op: archsem_core::BinOp::Xor,
            a: 4,
            b: 5,
            w: Lit(32),
        },
        BinOp {
            dst: 7,
            op: archsem_core::BinOp::And,
            a: 1,
            b: 6,
            w: Lit(32),
        },
        Const {
            dst: 8,
            val: Lit(0),
            w: Lit(32),
        },
        Cmp {
            dst: 9,
            op: archsem_core::CmpOp::Ne,
            a: 7,
            b: 8,
        },
        TrapIf {
            cond: 9,
            kind: FaultKindRef {
                name: "#GP",
                trigger: FaultTrigger::Undefined,
                class: FaultClass::Fault,
            },
        },
        WriteReg {
            reg: Named(MXCSR),
            src: 1,
            w: Lit(32),
        },
        Return(EffectSpec::FallThrough),
    ],
);

/// STMXCSR masks the reserved bits out of the stored image.
///
/// This expectation was deliberately advanced away from the retired handwritten
/// stream, which stored the raw register. stmxcsr.pdf: "The reserved bits in the
/// MXCSR register are stored as 0s." Reproducing the old stream exactly would
/// have reproduced a defect — the same call `semantics/x86/opmask_test.asem`
/// records making when a preserved flag kept a stale value where the
/// architecture zeroes it.
///
/// LDMXCSR faults on reserved bits, but it is not MXCSR's only writer — FXRSTOR
/// and XRSTOR load it from a memory image — so the guarantee has to be expressed
/// in the store rather than inferred from what else may have written it. Bit 17
/// (AMD MXCSR.MM) is defined exactly where the `MXCSR_MASK` capability input
/// admits it, so the stored image keeps it under that mask.
static STMXCSR_EXPECTED: SemProgram = SemProgram::new(
    8,
    &[
        EffAddr { dst: 0, op: 0 },
        ReadReg {
            dst: 1,
            reg: Named(MXCSR),
            w: Lit(32),
        },
        ReadReg {
            dst: 2,
            reg: Named(MXCSR_MASK),
            w: Lit(32),
        },
        Const {
            dst: 3,
            val: Lit(0x2_0000),
            w: Lit(32),
        },
        BinOp {
            dst: 4,
            op: archsem_core::BinOp::And,
            a: 2,
            b: 3,
            w: Lit(32),
        },
        Const {
            dst: 5,
            val: Lit(0x0000_FFFF),
            w: Lit(32),
        },
        BinOp {
            dst: 6,
            op: archsem_core::BinOp::Or,
            a: 5,
            b: 4,
            w: Lit(32),
        },
        BinOp {
            dst: 7,
            op: archsem_core::BinOp::And,
            a: 1,
            b: 6,
            w: Lit(32),
        },
        Store { addr: 0, src: 7 },
        Return(EffectSpec::FallThrough),
    ],
);

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

#[test]
fn mxcsr_asem_reproduces_checked_in_module() {
    let root = repo_root();
    let source =
        std::fs::read_to_string(root.join("semantics/x86/mxcsr.asem")).expect("read mxcsr.asem");
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/mxcsr_programs.rs"))
            .expect("read mxcsr_programs.rs");

    let generated = archsem_lang::compile_to_rust_with_loader(
        "mxcsr.asem",
        &source,
        &archsem_lang::FileLoader::new("mxcsr.asem", &root.join("semantics/x86/mxcsr.asem")),
    )
    .unwrap_or_else(|diagnostics| panic!("mxcsr.asem must compile:\n{}", diagnostics.render()));

    let (generated_body, checked_body) = (module_body(&generated), module_body(&checked_in));
    if generated_body != checked_body {
        let first_diff = generated_body
            .lines()
            .zip(checked_body.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b);
        if let Some((line, (got, want))) = first_diff {
            panic!(
                "mxcsr module diverges at body line {}:\n  generated: {got:?}\n  checked-in: {want:?}",
                line + 1
            );
        }
        panic!("mxcsr module length differs; regenerate with archsemc build --emit rust --write");
    }
}

#[test]
fn each_mxcsr_program_matches_the_handwritten_stream() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("semantics/x86/mxcsr.asem")).unwrap();
    let unit = archsem_lang::compile_with_loader(
        "mxcsr.asem",
        &source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new("mxcsr.asem", &root.join("semantics/x86/mxcsr.asem")),
    )
    .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()));

    for (route, expected) in [
        ("LDMXCSR", &LDMXCSR_EXPECTED),
        ("VLDMXCSR", &LDMXCSR_EXPECTED),
        ("STMXCSR", &STMXCSR_EXPECTED),
        ("VSTMXCSR", &STMXCSR_EXPECTED),
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap_or_else(|| panic!("{route} present"));
        assert_eq!(
            format!("{}", display_sem_program(&program.program.as_program())),
            format!("{}", display_sem_program(expected)),
            "{route} differs from the handwritten stream"
        );
    }
    assert_eq!(unit.programs.len(), 4);
}
