//! SDM-visible contracts for the system-boundary rows found in real binaries.

use architectura_core::vm::MicroOpRef;
use architectura_core::{
    FormDecoratorAvailability, OpaqueControlBehavior, OpaqueFaultBehavior, OpaqueIntrinsic,
    OpaqueRegisterTarget, RegisterId, ResourceLimits, SemProgram,
};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_port_io {
    include!(concat!(env!("OUT_DIR"), "/x86/port_io_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_system_memory {
    include!(concat!(env!("OUT_DIR"), "/x86/system_memory_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_virtualization {
    include!(concat!(env!("OUT_DIR"), "/x86/virtualization_programs.rs"));
}

fn opaque(program: &SemProgram, input_bits: &[u16]) -> OpaqueIntrinsic {
    let template = program
        .ops
        .iter()
        .find_map(|operation| match operation {
            MicroOpRef::OpaqueIntrinsic { descriptor, .. } => Some(*descriptor),
            _ => None,
        })
        .expect("program has a structured opaque boundary");
    template
        .materialize_with_limits(input_bits, &[], &ResourceLimits::STANDARD)
        .expect("opaque descriptor materializes")
}

fn fault_names(descriptor: &OpaqueIntrinsic) -> Vec<&str> {
    match &descriptor.faults {
        OpaqueFaultBehavior::May(faults) => faults
            .iter()
            .map(|fault| fault.kind.name.as_str())
            .collect(),
        other => panic!("expected a bounded fault set, got {other:?}"),
    }
}

#[test]
fn ignored_repeat_prefixes_reach_the_port_and_sti_models() {
    let out = generated_port_io::form_extensions_for("OUT_IMM8_AL").expect("OUT form");
    assert_eq!(out.prefixes.rep, FormDecoratorAvailability::Optional);
    assert_eq!(out.prefixes.repne, FormDecoratorAvailability::Optional);

    let insb = generated_port_io::form_extensions_for("INS_B_REPNE").expect("REPNE INSB form");
    assert_eq!(insb.prefixes.rep, FormDecoratorAvailability::Forbidden);
    assert_eq!(insb.prefixes.repne, FormDecoratorAvailability::Required);
}

#[test]
fn repeated_port_io_snapshots_loop_state_before_the_external_boundary() {
    let program = generated_port_io::program_for("INSB").expect("INSB route");
    let body = program
        .ops
        .iter()
        .find_map(|operation| match operation {
            MicroOpRef::StaticIf { then, .. } => then.iter().find_map(|nested| match nested {
                MicroOpRef::Return(architectura_core::vm::EffectSpec::Rep { body, .. }) => {
                    Some(*body)
                }
                _ => None,
            }),
            _ => None,
        })
        .expect("INSB repeat body");
    let count_id = RegisterId::physical(
        architectura::x86::regmap::RCX,
        architectura::x86::regmap::ARCH,
    );
    let read_count = body
        .ops
        .iter()
        .position(|operation| {
            matches!(
                operation,
                MicroOpRef::ReadReg {
                    reg: architectura_core::vm::RegRef::Named(id),
                    ..
                } if *id == count_id
            )
        })
        .expect("body reads count");
    let boundary = body
        .ops
        .iter()
        .position(|operation| matches!(operation, MicroOpRef::OpaqueIntrinsic { .. }))
        .expect("body checks I/O permission");
    let write_count = body
        .ops
        .iter()
        .position(|operation| {
            matches!(
                operation,
                MicroOpRef::WriteReg {
                    reg: architectura_core::vm::RegRef::Named(id),
                    ..
                } if *id == count_id
            )
        })
        .expect("body decrements count");
    assert!(read_count < boundary && boundary < write_count);
}

#[test]
fn virtualization_boundaries_name_the_sdm_faults_and_external_control() {
    let vmcall = opaque(
        generated_virtualization::program_for("VMCALL").expect("VMCALL route"),
        &[],
    );
    assert_eq!(fault_names(&vmcall), ["#UD", "#GP"]);
    assert_eq!(vmcall.control, OpaqueControlBehavior::Unknown);

    let vmmcall = opaque(
        generated_virtualization::program_for("VMMCALL").expect("VMMCALL route"),
        &[],
    );
    assert_eq!(fault_names(&vmmcall), ["#UD"]);
    assert_eq!(vmmcall.control, OpaqueControlBehavior::Unknown);
}

/// VMREAD/VMWRITE no longer clobber every flag: the program writes the six
/// status flags itself from the opaque VMX status output
/// (`reference_suite`'s `x86_privileged_exceptions` executes the values).
#[test]
fn vmx_field_accesses_report_status_through_explicit_flags() {
    use architectura_core::Flag;
    for (mnemonic, input_bits, output_bits) in [
        ("VMREAD", &[64][..], &[64, 64][..]),
        ("VMWRITE", &[64, 64][..], &[64][..]),
    ] {
        let program = generated_virtualization::program_for(mnemonic).expect("VMX route");
        let descriptor = program
            .ops
            .iter()
            .find_map(|operation| match operation {
                MicroOpRef::OpaqueIntrinsic { descriptor, .. } => Some(*descriptor),
                _ => None,
            })
            .expect("VMX status boundary")
            .materialize_with_limits(input_bits, output_bits, &ResourceLimits::STANDARD)
            .expect("VMX descriptor materializes");
        assert!(!descriptor.clobbers_all_flags(), "{mnemonic}");
        assert!(descriptor.registers.is_empty(), "{mnemonic}");
        let written: Vec<Flag> = program
            .ops
            .iter()
            .filter_map(|operation| match operation {
                MicroOpRef::WriteFlag { flag, .. } => Some(*flag),
                _ => None,
            })
            .collect();
        assert_eq!(
            written,
            [
                Flag::Carry,
                Flag::Zero,
                Flag::Parity,
                Flag::AuxCarry,
                Flag::Sign,
                Flag::Overflow,
            ],
            "{mnemonic}"
        );
    }
}

#[test]
fn xrstor_clobbers_mode_visible_xstate_without_destroying_general_purpose_state() {
    let program = generated_system_memory::program_for("XRSTOR").expect("XRSTOR route");
    let base = opaque(program, &[64, 32, 32, 2, 64, 64, 1, 1, 1, 32, 64]);
    assert_eq!(fault_names(&base), ["#GP", "#PF", "#SS", "#AC", "#NM"]);
    assert!(base
        .registers
        .iter()
        .all(|effect| matches!(effect.target, OpaqueRegisterTarget::Slice(_))));
    assert!(base.registers.iter().any(|effect| matches!(
        effect.target,
        OpaqueRegisterTarget::Slice(register)
            if register.id == RegisterId::system(
                architectura::x86::regmap::MXCSR,
                architectura::x86::regmap::ARCH
            )
    )));
    assert!(base.registers.iter().any(|effect| matches!(
        effect.target,
        OpaqueRegisterTarget::Slice(register)
            if register.id == RegisterId::physical(
                architectura::x86::regmap::VEC_BASE + 7,
                architectura::x86::regmap::ARCH
            )
    )));
    assert!(!base.registers.iter().any(|effect| matches!(
        effect.target,
        OpaqueRegisterTarget::Slice(register)
            if register.id == RegisterId::physical(
                architectura::x86::regmap::VEC_BASE + 8,
                architectura::x86::regmap::ARCH
            )
    )));

    let extension = program
        .ops
        .iter()
        .find_map(|operation| match operation {
            MicroOpRef::StaticIf { then, .. } => then.iter().find_map(|nested| match nested {
                MicroOpRef::OpaqueIntrinsic { descriptor, .. } => Some(*descriptor),
                _ => None,
            }),
            _ => None,
        })
        .expect("long-mode XRSTOR extension")
        .materialize_with_limits(&[32, 32], &[], &ResourceLimits::STANDARD)
        .expect("long-mode descriptor materializes");
    assert!(extension.registers.iter().any(|effect| matches!(
        effect.target,
        OpaqueRegisterTarget::Slice(register)
            if register.id == RegisterId::physical(
                architectura::x86::regmap::VEC_BASE + 31,
                architectura::x86::regmap::ARCH
            )
    )));
    assert!(base
        .registers
        .iter()
        .chain(&extension.registers)
        .all(|effect| !matches!(
            effect.target,
            OpaqueRegisterTarget::Slice(register)
                if register.id.role == architectura_core::RegisterRole::Physical
                    && register.id.cid < 16
        )));
}
