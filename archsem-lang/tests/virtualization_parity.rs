//! Asem parity for the typed x86 VMX/SVM virtualization boundary.

use std::path::PathBuf;

use archsem_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use archsem_core::{
    OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueRegisterEffectKind, OpaqueRegisterTarget,
    ResourceLimits,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("semantics/x86/virtualization.asem"))
        .expect("read virtualization.asem")
}

fn module_body(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n");
    let offset = normalized
        .find("//!")
        .expect("generated module must contain a `//!` module doc comment");
    normalized[offset..].to_string()
}

fn route<'a>(
    unit: &'a archsem_lang::CompiledUnit,
    name: &str,
) -> &'a archsem_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.route == name)
        .unwrap_or_else(|| panic!("{name} route is present"))
}

fn assert_width(actual: &ImmExprRef<'_>, expected: ImmExprRef<'_>) {
    assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
}

fn assert_read_operand(op: &MicroOpRef<'_>, dst: u16, operand: u8) {
    let MicroOpRef::ReadOp {
        dst: actual_dst,
        op: actual_operand,
        w,
    } = op
    else {
        panic!("expected operand read, got {op:?}");
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(*actual_operand, operand);
    assert_width(w, ImmExprRef::OperandWidth(operand));
}

fn assert_read_reg(op: &MicroOpRef<'_>, dst: u16, cid: u32, width: u16) {
    let MicroOpRef::ReadReg {
        dst: actual_dst,
        reg,
        w,
    } = op
    else {
        panic!("expected register read, got {op:?}");
    };
    let RegRef::Named(register) = reg else {
        panic!("expected named register, got {reg:?}");
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(register.cid, cid);
    assert_width(w, ImmExprRef::Lit(i64::from(width)));
}

fn assert_write_operand(op: &MicroOpRef<'_>, operand: u8, src: u16) {
    assert!(matches!(
        op,
        MicroOpRef::WriteOp {
            op: actual_operand,
            src: actual_src,
        } if *actual_operand == operand && *actual_src == src
    ));
}

fn assert_fallthrough(op: &MicroOpRef<'_>) {
    assert!(matches!(op, MicroOpRef::Return(EffectSpecRef::FallThrough)));
}

fn assert_opaque(
    op: &MicroOpRef<'_>,
    identity: &str,
    args: &[u16],
    dsts: &[u16],
    expected_control: OpaqueControlBehavior,
    expect_flags: bool,
    expected_faults: &[&str],
) {
    let MicroOpRef::OpaqueIntrinsic {
        dsts: actual_dsts,
        args: actual_args,
        w,
        descriptor,
    } = op
    else {
        panic!("expected typed opaque invocation, got {op:?}");
    };
    assert_eq!(*actual_dsts, dsts);
    assert_eq!(*actual_args, args);
    let width = format!("{w:?}");
    assert!(
        width == "Lit(1)" || width.starts_with("OperandWidth("),
        "unexpected opaque result width: {width}"
    );

    let input_bits = vec![64; args.len()];
    let output_bits = vec![64; dsts.len()];
    let materialized = descriptor
        .materialize_with_limits(&input_bits, &output_bits, &ResourceLimits::STANDARD)
        .expect("virtualization opaque descriptor must validate");
    assert_eq!(materialized.identity.name, identity);
    assert_eq!(materialized.identity.revision, 0);
    assert_eq!(materialized.control, expected_control);
    assert!(materialized.volatile);
    assert_eq!(materialized.registers.len(), usize::from(expect_flags));
    if expect_flags {
        assert!(matches!(
            materialized.registers[0],
            archsem_core::OpaqueRegisterEffect {
                target: OpaqueRegisterTarget::AllFlags,
                effect: OpaqueRegisterEffectKind::ConservativeClobber,
            }
        ));
    }

    match materialized.faults {
        OpaqueFaultBehavior::Unknown => assert!(expected_faults.is_empty()),
        OpaqueFaultBehavior::May(faults) => {
            let actual: Vec<&str> = faults
                .iter()
                .map(|fault| fault.kind.name.as_str())
                .collect();
            assert_eq!(actual, expected_faults);
            assert!(faults.iter().all(|fault| fault.condition.is_none()));
        }
        OpaqueFaultBehavior::None => panic!("expected explicit or unknown fault behavior"),
        _ => panic!("unexpected opaque fault behavior"),
    }
}

#[test]
fn virtualization_asem_reproduces_checked_in_module_and_all_routes() {
    let root = repo_root();
    let text = source();
    let checked_in =
        std::fs::read_to_string(root.join("archsem-x86/src/generated/virtualization_programs.rs"))
            .expect("read virtualization_programs.rs");
    let generated = archsem_lang::compile_to_rust_with_loader(
        "virtualization.asem",
        &text,
        &archsem_lang::FileLoader::new(
            "virtualization.asem",
            &repo_root().join("semantics/x86/virtualization.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("virtualization.asem must emit:\n{}", diagnostics.render())
    });
    assert_eq!(
        module_body(&generated),
        module_body(&checked_in),
        "checked-in virtualization module diverges from Asem output"
    );

    let unit = archsem_lang::compile_with_loader(
        "virtualization.asem",
        &text,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            "virtualization.asem",
            &repo_root().join("semantics/x86/virtualization.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "virtualization.asem must compile:\n{}",
            diagnostics.render()
        )
    });
    assert_eq!(unit.programs.len(), 22);

    let expected = [
        (
            "VMXON",
            "x86.vmxon",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &["#UD", "#GP", "#PF"][..],
        ),
        (
            "VMCLEAR",
            "x86.vmclear",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &["#UD", "#GP", "#PF"][..],
        ),
        (
            "VMPTRLD",
            "x86.vmptrld",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &["#UD", "#GP", "#PF"][..],
        ),
        (
            "VMXOFF",
            "x86.vmxoff",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &[][..],
        ),
        (
            "VMLAUNCH",
            "x86.vmlaunch",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            true,
            &[][..],
        ),
        (
            "VMRESUME",
            "x86.vmresume",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            true,
            &[][..],
        ),
        (
            "VMPTRST",
            "x86.vmptrst",
            1,
            &[][..],
            &[0][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &[][..],
        ),
        (
            "VMREAD",
            "x86.vmread",
            2,
            &[0][..],
            &[1][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &[][..],
        ),
        (
            "VMWRITE",
            "x86.vmwrite",
            2,
            &[0, 1][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &[][..],
        ),
        (
            "INVEPT",
            "x86.invept",
            2,
            &[0, 1][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &["#UD", "#GP", "#PF"][..],
        ),
        (
            "INVVPID",
            "x86.invvpid",
            2,
            &[0, 1][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            true,
            &["#UD", "#GP", "#PF"][..],
        ),
        (
            "VMCALL",
            "x86.vmcall",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            false,
            &[][..],
        ),
        (
            "VMFUNC",
            "x86.vmfunc",
            2,
            &[0, 1][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "VMRUN",
            "x86.vmrun",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            false,
            &[][..],
        ),
        (
            "VMMCALL",
            "x86.vmmcall",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            false,
            &[][..],
        ),
        (
            "VMLOAD",
            "x86.vmload",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "VMSAVE",
            "x86.vmsave",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "CLGI",
            "x86.clgi",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "STGI",
            "x86.stgi",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "SKINIT",
            "x86.skinit",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "INVLPGA",
            "x86.invlpga",
            2,
            &[0, 1][..],
            &[][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "VMGEXIT",
            "x86.vmgexit",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            false,
            &[][..],
        ),
    ];

    for (name, identity, slots, args, dsts, control, flags, faults) in expected {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), slots, "{name} slots");
        let opaque = program
            .program
            .ops()
            .iter()
            .find(|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. }))
            .unwrap_or_else(|| panic!("{name} has an opaque operation"));
        assert_opaque(opaque, identity, args, dsts, control, flags, faults);
        assert_fallthrough(program.program.ops().last().expect("terminal operation"));
    }

    let vmx = route(&unit, "VMXON").program.ops();
    assert_read_operand(&vmx[0], 0, 0);
    let vmptrst = route(&unit, "VMPTRST").program.ops();
    assert_write_operand(&vmptrst[1], 0, 0);
    let vmread = route(&unit, "VMREAD").program.ops();
    assert_read_operand(&vmread[0], 0, 1);
    assert_write_operand(&vmread[2], 0, 1);
    let vmwrite = route(&unit, "VMWRITE").program.ops();
    assert_read_operand(&vmwrite[0], 0, 0);
    assert_read_operand(&vmwrite[1], 1, 1);
    let vmfunc = route(&unit, "VMFUNC").program.ops();
    assert_read_reg(&vmfunc[0], 0, 0, 32);
    assert_read_reg(&vmfunc[1], 1, 1, 32);
    let vmrun = route(&unit, "VMRUN").program.ops();
    assert_read_reg(&vmrun[0], 0, 0, 64);
    let skinit = route(&unit, "SKINIT").program.ops();
    assert_read_reg(&skinit[0], 0, 0, 32);
    let invlpga = route(&unit, "INVLPGA").program.ops();
    assert_read_reg(&invlpga[0], 0, 0, 64);
    assert_read_reg(&invlpga[1], 1, 1, 32);
}
