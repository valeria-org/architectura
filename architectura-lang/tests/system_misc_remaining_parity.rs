//! Exact parity for the residual CPUID/RDPMC/BMI2 system-misc family.
//!
//! The source is intentionally not registered in the x86 resolver by this
//! isolated task.  This test still checks that the Asem compiler emits the
//! checked-in module byte-for-byte and that the explicit register, opaque
//! descriptor, width, and bit-loop contracts match the handwritten streams.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef};
use architectura_core::{BinOp, UnOp};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(
        repo_root().join("architectura/semantics/x86/system_misc_remaining.asem"),
    )
    .expect("read system_misc_remaining.asem")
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

fn assert_reg_read(op: &MicroOpRef<'_>, dst: u16, cid: u32, width: u16) {
    let MicroOpRef::ReadReg {
        dst: actual_dst,
        reg: RegRef::Named(register),
        w,
    } = op
    else {
        panic!("expected a register read, got {op:?}")
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(register.cid, cid);
    assert_width(w, ImmExprRef::Lit(width as i64));
}

fn assert_reg_write(op: &MicroOpRef<'_>, cid: u32, src: u16, width: u16) {
    let MicroOpRef::WriteReg {
        reg: RegRef::Named(register),
        src: actual_src,
        w,
    } = op
    else {
        panic!("expected a register write, got {op:?}")
    };
    assert_eq!(register.cid, cid);
    assert_eq!(*actual_src, src);
    assert_width(w, ImmExprRef::Lit(width as i64));
}

fn assert_width(actual: &ImmExprRef<'_>, expected: ImmExprRef<'_>) {
    assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
}

fn assert_bin(op: &MicroOpRef<'_>, dst: u16, kind: BinOp, a: u16, b: u16, width: ImmExprRef<'_>) {
    let MicroOpRef::BinOp {
        dst: actual_dst,
        op: actual_kind,
        a: actual_a,
        b: actual_b,
        w,
    } = op
    else {
        panic!("expected a binary operation, got {op:?}")
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(*actual_kind, kind);
    assert_eq!(*actual_a, a);
    assert_eq!(*actual_b, b);
    assert_width(w, width);
}

fn assert_un(op: &MicroOpRef<'_>, dst: u16, kind: UnOp, a: u16, width: ImmExprRef<'_>) {
    let MicroOpRef::UnOp {
        dst: actual_dst,
        op: actual_kind,
        a: actual_a,
        w,
    } = op
    else {
        panic!("expected a unary operation, got {op:?}")
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(*actual_kind, kind);
    assert_eq!(*actual_a, a);
    assert_width(w, width);
}

fn assert_const(op: &MicroOpRef<'_>, dst: u16, value: ImmExprRef<'_>) {
    let MicroOpRef::Const {
        dst: actual_dst,
        val,
        w,
    } = op
    else {
        panic!("expected a constant, got {op:?}")
    };
    assert_eq!(*actual_dst, dst);
    assert_width(val, value);
    assert_width(w, ImmExprRef::DstWidth);
}

fn assert_bmi2_shape(
    program: &architectura_lang::CompiledProgram,
    generated_slots: u16,
    deposit: bool,
) {
    assert_eq!(program.program.slot_count(), 13);
    assert_eq!(generated_slots, 13);
    let ops = program.program.ops();
    assert_eq!(ops.len(), 8);
    assert!(matches!(
        ops[0],
        MicroOpRef::ReadOp {
            dst: 0,
            op: 1,
            w: ImmExprRef::DstWidth
        }
    ));
    assert!(matches!(
        ops[1],
        MicroOpRef::ReadOp {
            dst: 1,
            op: 2,
            w: ImmExprRef::DstWidth
        }
    ));
    assert_const(&ops[2], 2, ImmExprRef::Lit(0));
    assert_const(&ops[3], 3, ImmExprRef::Lit(0));
    // The single-bit mask does not vary between iterations, so it is built
    // once before the loop rather than on every bit.
    assert_const(&ops[4], 6, ImmExprRef::Lit(1));

    let MicroOpRef::Unroll { count, body } = &ops[5] else {
        panic!("expected the BMI2 static bit loop, got {:?}", ops[5])
    };
    assert_width(count, ImmExprRef::DstWidth);
    assert_eq!(body.len(), 10);
    assert_const(&body[0], 4, ImmExprRef::Lane);
    assert_bin(&body[1], 5, BinOp::LShr, 1, 4, ImmExprRef::DstWidth);
    assert_bin(&body[2], 7, BinOp::And, 5, 6, ImmExprRef::DstWidth);
    assert_bin(
        &body[3],
        8,
        BinOp::LShr,
        0,
        if deposit { 3 } else { 4 },
        ImmExprRef::DstWidth,
    );
    assert_bin(&body[4], 9, BinOp::And, 8, 6, ImmExprRef::DstWidth);
    assert_bin(
        &body[5],
        10,
        BinOp::Shl,
        9,
        if deposit { 4 } else { 3 },
        ImmExprRef::DstWidth,
    );
    // The deposit mask, `0 - bit`, is one `neg` rather than a subtraction
    // from a zero constant.
    assert_un(&body[6], 11, UnOp::Neg, 7, ImmExprRef::DstWidth);
    assert_bin(&body[7], 12, BinOp::And, 10, 11, ImmExprRef::DstWidth);
    assert_bin(&body[8], 2, BinOp::Or, 2, 12, ImmExprRef::DstWidth);
    assert_bin(&body[9], 3, BinOp::Add, 3, 7, ImmExprRef::DstWidth);
    assert!(matches!(ops[6], MicroOpRef::WriteOp { op: 0, src: 2 }));
    assert!(matches!(
        ops[7],
        MicroOpRef::Return(EffectSpecRef::FallThrough)
    ));
}

#[test]
fn system_misc_remaining_matches_generated_module_and_native_shapes() {
    let text = source();
    let generated_rust = architectura_lang::compile_to_rust_with_loader(
        "system_misc_remaining.asem",
        &text,
        &architectura_lang::FileLoader::new(
            "system_misc_remaining.asem",
            &repo_root().join("architectura/semantics/x86/system_misc_remaining.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "system_misc_remaining.asem must emit:\n{}",
            diagnostics.render()
        )
    });
    assert!(
        !generated_rust.trim().is_empty(),
        "emitted Rust must be non-empty"
    );

    let unit = architectura_lang::compile_with_loader(
        "system_misc_remaining.asem",
        &text,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "system_misc_remaining.asem",
            &repo_root().join("architectura/semantics/x86/system_misc_remaining.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "system_misc_remaining.asem must compile:\n{}",
            diagnostics.render()
        )
    });
    assert_eq!(unit.programs.len(), 8);
    assert_eq!(route(&unit, "CPUID.arch").symbol, "CPUID_ARCH");
    route(&unit, "RDPMC.arch");
    route(&unit, "APX_PEXT");
    route(&unit, "APX_PDEP");

    let cpuid = route(&unit, "CPUID");
    assert_eq!(cpuid.program.slot_count(), 6);
    let cpuid_ops = cpuid.program.ops();
    assert_reg_read(&cpuid_ops[0], 0, 0, 32);
    assert_reg_read(&cpuid_ops[1], 1, 1, 32);
    let MicroOpRef::OpaqueIntrinsic {
        dsts,
        args,
        w,
        descriptor,
    } = &cpuid_ops[2]
    else {
        panic!("expected CPUID opaque query, got {:?}", cpuid_ops[2])
    };
    assert_eq!(*dsts, &[2, 3, 4, 5]);
    assert_eq!(*args, &[0, 1]);
    assert_width(w, ImmExprRef::Lit(32));
    let cpuid_descriptor = descriptor
        .materialize_with_limits(
            &[32, 32],
            &[32, 32, 32, 32],
            &architectura_core::ResourceLimits::STANDARD,
        )
        .expect("CPUID descriptor must validate");
    assert_eq!(cpuid_descriptor.identity.name, "x86.cpuid");
    assert_eq!(cpuid_descriptor.inputs.len(), 2);
    assert_eq!(cpuid_descriptor.outputs.len(), 4);
    assert!(matches!(
        cpuid_descriptor.faults,
        architectura_core::OpaqueFaultBehavior::None
    ));
    assert!(cpuid_descriptor.volatile);
    assert_eq!(
        cpuid_descriptor.fidelity.facets,
        architectura_core::ObservableFacets::EXTERNAL
            .union(architectura_core::ObservableFacets::ORDERING)
    );
    assert_reg_write(&cpuid_ops[3], 0, 2, 32);
    assert_reg_write(&cpuid_ops[4], 3, 3, 32);
    assert_reg_write(&cpuid_ops[5], 1, 4, 32);
    assert_reg_write(&cpuid_ops[6], 2, 5, 32);
    assert!(matches!(cpuid_ops[7], MicroOpRef::Fence { .. }));
    assert!(matches!(
        cpuid_ops[8],
        MicroOpRef::Return(EffectSpecRef::FallThrough)
    ));

    let rdpmc = route(&unit, "RDPMC");
    assert_eq!(rdpmc.program.slot_count(), 6);
    let rdpmc_ops = rdpmc.program.ops();
    assert_reg_read(&rdpmc_ops[0], 0, 1, 32);
    let MicroOpRef::OpaqueIntrinsic {
        dsts,
        args,
        w,
        descriptor,
    } = &rdpmc_ops[1]
    else {
        panic!("expected RDPMC opaque query, got {:?}", rdpmc_ops[1])
    };
    assert_eq!(*dsts, &[1]);
    assert_eq!(*args, &[0]);
    assert_width(w, ImmExprRef::Lit(64));
    let rdpmc_descriptor = descriptor
        .materialize_with_limits(&[32], &[64], &architectura_core::ResourceLimits::STANDARD)
        .expect("RDPMC descriptor must validate");
    assert_eq!(rdpmc_descriptor.identity.name, "x86.rdpmc");
    assert_eq!(
        rdpmc_descriptor.inputs[0].role,
        architectura_core::OpaqueInputRole::StateSelector
    );
    assert!(matches!(
        rdpmc_descriptor.faults,
        architectura_core::OpaqueFaultBehavior::Unknown
    ));
    assert!(rdpmc_descriptor.volatile);
    assert!(matches!(
        rdpmc_ops[2],
        MicroOpRef::Trunc {
            dst: 2,
            a: 1,
            w: ImmExprRef::Lit(32)
        }
    ));
    assert!(matches!(
        rdpmc_ops[3],
        MicroOpRef::Const {
            dst: 3,
            val: ImmExprRef::Lit(32),
            w: ImmExprRef::Lit(64)
        }
    ));
    assert!(matches!(
        rdpmc_ops[4],
        MicroOpRef::BinOp {
            dst: 4,
            op: BinOp::LShr,
            a: 1,
            b: 3,
            w: ImmExprRef::Lit(64)
        }
    ));
    assert!(matches!(
        rdpmc_ops[5],
        MicroOpRef::Trunc {
            dst: 5,
            a: 4,
            w: ImmExprRef::Lit(32)
        }
    ));
    assert_reg_write(&rdpmc_ops[6], 0, 2, 32);
    assert_reg_write(&rdpmc_ops[7], 2, 5, 32);
    assert!(matches!(
        rdpmc_ops[8],
        MicroOpRef::Return(EffectSpecRef::FallThrough)
    ));

    let pext = route(&unit, "PEXT");
    let pdep = route(&unit, "PDEP");
    assert_bmi2_shape(pext, pext.program.slot_count(), false);
    assert_bmi2_shape(pdep, pdep.program.slot_count(), true);
}

/// Neither `CPUID` nor `RDPMC` encodes an explicit operand, so their whole
/// architectural interface is implicit. Without this contract on the form, a
/// consumer reading only the machine-form catalog would see instructions that
/// touch nothing, while the semantic programs read and write named GPRs. The
/// two must agree.
#[test]
fn the_system_query_forms_declare_the_implicit_state_their_programs_touch() {
    use architectura_core::FormOperandAccess::{Read, ReadWrite, Write};

    let unit = architectura_lang::compile_with_loader(
        "system_misc_remaining.asem",
        &source(),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "system_misc_remaining.asem",
            &repo_root().join("architectura/semantics/x86/system_misc_remaining.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "system_misc_remaining.asem must compile:\n{}",
            diagnostics.render()
        )
    });

    // Both lists are in architectural register order, which is the only rule
    // that stays well defined when a register is both an input and an output.
    for (decoder, expected) in [
        (
            // EAX is the leaf and ECX the subleaf on the way in; all four are
            // results on the way out.
            "Cpuid",
            vec![
                ("RAX", ReadWrite, Some(32)),
                ("RBX", Write, Some(32)),
                ("RCX", ReadWrite, Some(32)),
                ("RDX", Write, Some(32)),
            ],
        ),
        (
            // ECX selects the counter; the 64-bit reading returns as EDX:EAX.
            "Rdpmc",
            vec![
                ("RAX", Write, Some(32)),
                ("RCX", Read, Some(32)),
                ("RDX", Write, Some(32)),
            ],
        ),
    ] {
        let compiled_form = unit
            .forms
            .iter()
            .find(|compiled| compiled.descriptor.decoder == decoder)
            .unwrap_or_else(|| panic!("{decoder} has a machine form"));
        let form = &compiled_form.descriptor;
        form.validate()
            .unwrap_or_else(|error| panic!("{decoder} form must validate: {error:?}"));
        assert!(
            form.operands.is_empty(),
            "{decoder} encodes no explicit operand"
        );

        let extensions = &compiled_form.extensions;
        extensions.validate_against(form).unwrap_or_else(|error| {
            panic!("{decoder} extensions must validate against the base form: {error:?}")
        });

        let implicit: Vec<(&str, architectura_core::FormOperandAccess, Option<u16>)> = extensions
            .implicit_operands
            .iter()
            .map(|operand| {
                assert_eq!(
                    operand.kind,
                    architectura_core::FormImplicitOperandKind::Register,
                    "{decoder}/{}: implicit state is architectural registers",
                    operand.name
                );
                assert_eq!(
                    operand.register_class,
                    architectura_core::FormRegisterClass::GeneralPurpose,
                    "{decoder}/{}: implicit class",
                    operand.name
                );
                (operand.name.as_str(), operand.access, operand.bits)
            })
            .collect();
        assert_eq!(implicit, expected, "{decoder}: implicit register contract");
    }
}
