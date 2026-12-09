//! Asem parity for the typed x86 VMX/SVM virtualization boundary.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, TargetSpecRef};
use architectura_core::{
    ModeSwitch, OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueRegisterEffectKind,
    OpaqueRegisterTarget, ResourceLimits,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/virtualization.asem"))
        .expect("read virtualization.asem")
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

fn assert_read_reg(op: &MicroOpRef<'_>, dst: u16, cid: u32, width: ImmExprRef<'_>) {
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
    assert_width(w, width);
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

/// Identities whose contract changed after their first release.
const REVISED_IDENTITIES: &[&str] = &[
    "x86.vmcall",
    "x86.vmmcall",
    "x86.vmread",
    "x86.vmwrite",
    "x86.vmptrst",
    "x86.vmrun",
    "x86.vmload",
    "x86.vmsave",
    "x86.invlpga",
];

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
    assert_eq!(
        materialized.identity.revision,
        u32::from(REVISED_IDENTITIES.contains(&identity)),
        "{identity} revision"
    );
    assert_eq!(materialized.control, expected_control);
    assert!(materialized.volatile);
    let expected_register_count = match identity {
        "x86.vmrun" => 1,
        "x86.vmload" | "x86.vmsave" => 17,
        _ => usize::from(expect_flags),
    };
    assert_eq!(materialized.registers.len(), expected_register_count);
    if identity == "x86.vmrun" {
        assert!(matches!(
            materialized.registers[0],
            architectura_core::OpaqueRegisterEffect {
                target: OpaqueRegisterTarget::AllArchitecturalState,
                effect: OpaqueRegisterEffectKind::ConservativeClobber,
            }
        ));
    }
    if expect_flags {
        assert!(matches!(
            materialized.registers[0],
            architectura_core::OpaqueRegisterEffect {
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
    let text = source();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "virtualization.asem",
        &text,
        &architectura_lang::FileLoader::new(
            "virtualization.asem",
            &repo_root().join("architectura/semantics/x86/virtualization.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("virtualization.asem must emit:\n{}", diagnostics.render())
    });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );

    let unit = architectura_lang::compile_with_loader(
        "virtualization.asem",
        &text,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "virtualization.asem",
            &repo_root().join("architectura/semantics/x86/virtualization.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "virtualization.asem must compile:\n{}",
            diagnostics.render()
        )
    });
    assert_eq!(unit.programs.len(), 46);
    route(&unit, "APX_INVEPT");
    route(&unit, "APX_INVVPID");
    route(&unit, "VMXON.arch");
    route(&unit, "VMXOFF.arch");
    route(&unit, "VMCALL.arch");
    route(&unit, "VMFUNC.arch");
    route(&unit, "VMLAUNCH.arch");
    route(&unit, "VMRESUME.arch");
    for name in [
        "CLGI.arch",
        "STGI.arch",
        "VMCLEAR.arch",
        "VMPTRLD.arch",
        "VMPTRST.arch",
        "VMREAD.arch",
        "VMWRITE.arch",
        "INVEPT.arch",
        "INVVPID.arch",
    ] {
        assert!(
            matches!(
                route(&unit, name).program.ops().last(),
                Some(MicroOpRef::Return(EffectSpecRef::Branch {
                    taken: TargetSpecRef::IndirectMode(_, ModeSwitch::Dynamic),
                    ..
                }))
            ),
            "{name} branches to the restored host instruction pointer"
        );
    }
    route(&unit, "VMRUN.arch");
    route(&unit, "VMMCALL.arch");
    route(&unit, "VMLOAD.arch");
    route(&unit, "VMSAVE.arch");
    route(&unit, "VMGEXIT.arch");
    route(&unit, "SKINIT.arch");
    route(&unit, "INVLPGA.arch");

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
            2,
            &[][..],
            &[0][..],
            OpaqueControlBehavior::Unknown,
            false,
            &[][..],
        ),
        // VMREAD/VMWRITE return their VMX status as an output and write the
        // six status flags themselves instead of clobbering them. VMREAD
        // writes its destination only on VMsucceed.
        (
            "VMREAD",
            "x86.vmread",
            14,
            &[0][..],
            &[1, 2][..],
            OpaqueControlBehavior::FallThrough,
            false,
            &[][..],
        ),
        (
            "VMWRITE",
            "x86.vmwrite",
            10,
            &[0, 1][..],
            &[2][..],
            OpaqueControlBehavior::FallThrough,
            false,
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
            &["#UD", "#GP"][..],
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
            &["#UD", "#GP"][..],
        ),
        (
            "VMMCALL",
            "x86.vmmcall",
            0,
            &[][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            false,
            &["#UD"][..],
        ),
        (
            "VMLOAD",
            "x86.vmload",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            false,
            &["#UD", "#GP"][..],
        ),
        (
            "VMSAVE",
            "x86.vmsave",
            1,
            &[0][..],
            &[][..],
            OpaqueControlBehavior::Unknown,
            false,
            &["#UD", "#GP"][..],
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
            OpaqueControlBehavior::Unknown,
            false,
            &["#UD", "#GP"][..],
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
    // A VMfail leaves the destination alone: either destination form is
    // committed only under the success predicate.
    assert!(
        !vmread
            .iter()
            .any(|op| matches!(op, MicroOpRef::WriteOp { .. })),
        "VMREAD has no unconditional destination write"
    );
    for program in [vmread, route(&unit, "VMWRITE").program.ops()] {
        let flags = program
            .iter()
            .filter(|op| matches!(op, MicroOpRef::WriteFlag { .. }))
            .count();
        assert_eq!(flags, 6, "CF, ZF and the four cleared status flags");
    }
    let vmwrite = route(&unit, "VMWRITE").program.ops();
    assert_read_operand(&vmwrite[0], 0, 0);
    assert_read_operand(&vmwrite[1], 1, 1);
    let vmfunc = route(&unit, "VMFUNC").program.ops();
    assert_read_reg(&vmfunc[0], 0, 0, ImmExprRef::Lit(32));
    assert_read_reg(&vmfunc[1], 1, 1, ImmExprRef::Lit(32));
    let vmrun = route(&unit, "VMRUN").program.ops();
    assert_read_reg(&vmrun[0], 0, 0, ImmExprRef::AddrWidth);
    let skinit = route(&unit, "SKINIT").program.ops();
    assert_read_reg(&skinit[0], 0, 0, ImmExprRef::Lit(32));
    let invlpga = route(&unit, "INVLPGA").program.ops();
    assert_read_reg(&invlpga[0], 0, 0, ImmExprRef::AddrWidth);
    assert_read_reg(&invlpga[1], 1, 1, ImmExprRef::Lit(32));
}
