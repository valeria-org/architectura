//! Focused checks for privileged/system routes migrated into ASEM.
//!
//! These instructions retain their successful-path register/flag dataflow.
//! Hidden machine state remains behind explicit opaque boundaries; CLI's and
//! STI's privilege decisions and IF/VIF updates are executable ASEM.

use architectura_core::opaque::{
    OpaqueFaultBehavior, OpaqueFaultBehaviorRef, OpaqueIntrinsicTemplateRef,
};
use architectura_core::vm::MicroOpRef;
use architectura_core::{FormDecoratorAvailability, RegisterId, SemProgram};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_privileged_misc {
    include!(concat!(env!("OUT_DIR"), "/x86/privileged_misc_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_system_state {
    include!(concat!(env!("OUT_DIR"), "/x86/system_state_programs.rs"));
}

fn opaque_contracts(program: &SemProgram) -> Vec<(String, bool, bool)> {
    program
        .ops
        .iter()
        .filter_map(|operation| {
            let MicroOpRef::OpaqueIntrinsic { descriptor, .. } = operation else {
                return None;
            };
            let (identity, volatile, faults_unknown) = match descriptor {
                OpaqueIntrinsicTemplateRef::Borrowed(specification) => (
                    specification.identity.name.to_owned(),
                    specification.volatile,
                    matches!(
                        specification.faults,
                        OpaqueFaultBehaviorRef::May(_) | OpaqueFaultBehaviorRef::Unknown
                    ),
                ),
                OpaqueIntrinsicTemplateRef::Owned(specification) => (
                    specification.identity.name.clone(),
                    specification.volatile,
                    matches!(
                        specification.faults,
                        OpaqueFaultBehavior::May(_) | OpaqueFaultBehavior::Unknown
                    ),
                ),
            };
            Some((identity, volatile, faults_unknown))
        })
        .collect()
}

#[test]
fn system_state_routes_are_generated_and_opaque() {
    let expected = [
        ("SWAPGS", "x86.swapgs"),
        ("CLTS", "x86.clts"),
        ("CLAC", "x86.clac"),
        ("STAC", "x86.stac"),
        ("RDFSBASE", "x86.rdfsbase"),
        ("RDGSBASE", "x86.rdgsbase"),
        ("WRFSBASE", "x86.wrfsbase"),
        ("WRGSBASE", "x86.wrgsbase"),
    ];

    for (mnemonic, identity) in expected {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("missing generated route for {mnemonic}"));
        let contracts = opaque_contracts(program);
        assert!(!contracts.is_empty(), "{mnemonic} lost its opaque boundary");
        assert!(
            contracts.iter().any(|(name, volatile, faults_unknown)| {
                *name == identity && *volatile && *faults_unknown
            }),
            "{mnemonic} lacks the expected volatile unknown-fault contract: {contracts:?}"
        );
    }
}

/// CLI/STI raise their `#GP` privilege fault and update IF/VIF in RFLAGS
/// control as executable ASEM; the one opaque boundary that remains declares
/// no faults of its own.
fn assert_executable_privilege_and_flag_update(mnemonic: &str, identity: &str, why: &str) {
    let program = architectura::x86::programs::program_for(mnemonic)
        .unwrap_or_else(|| panic!("{mnemonic} route"));
    let contracts = opaque_contracts(program);
    assert_eq!(contracts, vec![(identity.to_owned(), true, false)], "{why}");
    assert!(
        program.ops.iter().any(
            |operation| matches!(operation, MicroOpRef::TrapIf { kind, .. } if kind.name == "#GP")
        ),
        "{mnemonic} privilege fault"
    );
    assert!(
        program.ops.iter().any(|operation| {
            matches!(
                operation,
                MicroOpRef::WriteReg {
                    reg: architectura_core::vm::RegRef::Named(register),
                    ..
                } if *register == RegisterId::system(architectura::x86::regmap::RFLAGS_CONTROL, architectura::x86::regmap::ARCH)
            )
        }),
        "{mnemonic} RFLAGS control write"
    );
}

#[test]
fn cli_models_privilege_and_if_vif_clearing() {
    assert_executable_privilege_and_flag_update(
        "CLI",
        "x86.cli",
        "only the ordering boundary after the IF/VIF update stays opaque",
    );
}

#[test]
fn sti_models_privilege_and_if_vif_before_the_interrupt_shadow() {
    assert_executable_privilege_and_flag_update(
        "STI",
        "x86.sti",
        "only the interrupt-shadow update stays opaque",
    );

    let prefixes = generated_system_state::form_extensions_for("STI")
        .expect("STI extensions")
        .prefixes;
    assert_eq!(prefixes.lock, FormDecoratorAvailability::Forbidden);
    assert_eq!(prefixes.rep, FormDecoratorAvailability::Optional);
    assert_eq!(prefixes.repne, FormDecoratorAvailability::Optional);
}

#[test]
fn system_state_programs_are_statically_valid() {
    for mnemonic in [
        "SWAPGS",
        "CLTS",
        "CLI",
        "STI",
        "CLAC",
        "STAC",
        "RDFSBASE",
        "RDGSBASE",
        "WRFSBASE",
        "WRGSBASE",
        "MOV_FROM_CR",
        "MOV_TO_CR",
        "MOV_FROM_DR",
        "MOV_TO_DR",
    ] {
        architectura::x86::programs::program_for(mnemonic)
            .expect(mnemonic)
            .verify()
            .unwrap_or_else(|errors| panic!("{mnemonic}: {errors:?}"));
    }
}

#[test]
fn system_state_catalog_keeps_exact_decoder_modes_and_features() {
    let expected_system = [
        ("SWAPGS", "Swapgs", &[64][..], &[][..]),
        ("CLTS", "Clts", &[16, 32, 64][..], &[][..]),
        ("CLI", "Cli", &[16, 32, 64][..], &[][..]),
        ("STI", "Sti", &[16, 32, 64][..], &[][..]),
        // CLAC/STAC are gated by CPUID SMAP, not by execution mode — the same
        // convention CLTS/CLI/STI above already follow.
        ("CLAC", "Clac", &[16, 32, 64][..], &["smap"][..]),
        ("STAC", "Stac", &[16, 32, 64][..], &["smap"][..]),
    ];
    for (name, decoder, modes, features) in expected_system {
        let form = generated_system_state::FORM_CATALOG
            .iter()
            .find(|form| form.name == name)
            .unwrap_or_else(|| panic!("missing system-state form {name}"));
        assert_eq!(form.decoder, decoder);
        assert_eq!(form.modes, modes);
        assert_eq!(form.features, features);
    }

    for (name, decoder) in [
        ("RDFSBASE_R32", "Rdfsbase_r32"),
        ("RDFSBASE_R64", "Rdfsbase_r64"),
        ("RDGSBASE_R32", "Rdgsbase_r32"),
        ("RDGSBASE_R64", "Rdgsbase_r64"),
        ("WRFSBASE_R32", "Wrfsbase_r32"),
        ("WRFSBASE_R64", "Wrfsbase_r64"),
        ("WRGSBASE_R32", "Wrgsbase_r32"),
        ("WRGSBASE_R64", "Wrgsbase_r64"),
    ] {
        let form = generated_privileged_misc::FORM_CATALOG
            .iter()
            .find(|form| form.name == name)
            .unwrap_or_else(|| panic!("missing FSGSBASE form {name}"));
        assert_eq!(form.decoder, decoder);
        assert_eq!(form.modes, &[64]);
        assert_eq!(form.features, &["fsgsbase"]);
    }
}

/// SLDT/STR/SMSW are intentionally absent: their value relation is modeled as
/// an ordinary read of LDTR/TR/CR0, so they no longer carry an opaque contract.
/// `descriptor_store_reads_are_exact_dataflow` below is their gate instead.
#[test]
fn related_system_state_routes_remain_explicitly_opaque() {
    for (mnemonic, identity) in [
        ("INVLPG", "x86.invlpg"),
        ("INVPCID", "x86.invpcid"),
        ("LGDT", "x86.lgdt"),
        ("LIDT", "x86.lidt"),
        ("SGDT", "x86.sgdt"),
        ("SIDT", "x86.sidt"),
        ("RDMSR", "x86.rdmsr"),
        ("WRMSR", "x86.wrmsr"),
        ("XGETBV", "x86.xgetbv"),
        ("XSETBV", "x86.xsetbv"),
        ("LLDT", "x86.lldt"),
        ("LTR", "x86.ltr"),
        ("LMSW", "x86.lmsw"),
        ("LKGS", "x86.lkgs"),
        ("RDPKRU", "x86.rdpkru"),
        ("WRPKRU", "x86.wrpkru"),
        ("WRMSRNS", "x86.wrmsrns"),
        ("INVLPGB", "x86.invlpgb"),
        ("TLBSYNC", "x86.tlbsync"),
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("missing related system route {mnemonic}"));
        assert!(
            opaque_contracts(program)
                .iter()
                .any(|(name, _, _)| name == identity),
            "{mnemonic} lost its explicit {identity} contract"
        );
    }
}

/// Whether a `#GP` trap comes before `ops[index]`.
fn privilege_trap_before(program: &SemProgram, index: usize) -> bool {
    program.ops[..index]
        .iter()
        .any(|operation| matches!(operation, MicroOpRef::TrapIf { kind, .. } if kind.name == "#GP"))
}

/// The descriptor/status *store* forms read a named architectural register and
/// write the operand — no opaque environment query, and the widths follow the
/// encoded destination (`operand_width(0)`): a 16-bit selector zero-extended for
/// SLDT/STR, and the low CR0 slice for SMSW. The CR4.UMIP `#GP` check comes
/// first.
#[test]
fn descriptor_store_reads_are_exact_dataflow() {
    for (mnemonic, cid) in [
        ("SLDT", architectura::x86::regmap::LDTR),
        ("STR", architectura::x86::regmap::TR),
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("missing {mnemonic} route"));
        assert!(opaque_contracts(program).is_empty(), "{mnemonic}");
        let tail = program.ops.len() - 4;
        assert!(
            matches!(
                &program.ops[tail..],
                [
                    MicroOpRef::ReadReg {
                        dst: selector,
                        reg: architectura_core::vm::RegRef::Named(id),
                        w: architectura_core::vm::ImmExprRef::Lit(16),
                    },
                    MicroOpRef::Zext {
                        dst: value,
                        a,
                        w: architectura_core::vm::ImmExprRef::OperandWidth(0),
                    },
                    MicroOpRef::WriteOp { op: 0, src },
                    MicroOpRef::Return(_),
                ] if id.cid == cid
                    && id.role == architectura_core::RegisterRole::System
                    && a == selector
                    && src == value
            ),
            "{mnemonic} is not a zero-extended selector read: {:?}",
            program.ops
        );
        assert!(
            privilege_trap_before(program, tail),
            "{mnemonic} UMIP check"
        );
    }

    let smsw = architectura::x86::programs::program_for("SMSW").expect("missing SMSW route");
    assert!(opaque_contracts(smsw).is_empty());
    let tail = smsw.ops.len() - 3;
    assert!(
        matches!(
            &smsw.ops[tail..],
            [
                MicroOpRef::ReadReg {
                    dst: value,
                    reg: architectura_core::vm::RegRef::Named(id),
                    w: architectura_core::vm::ImmExprRef::OperandWidth(0),
                },
                MicroOpRef::WriteOp { op: 0, src },
                MicroOpRef::Return(_),
            ] if id.cid == architectura::x86::regmap::CR_BASE
                && id.role == architectura_core::RegisterRole::System
                && src == value
        ),
        "SMSW is not a destination-width CR0 read: {:?}",
        smsw.ops
    );
    assert!(privilege_trap_before(smsw, tail), "SMSW UMIP check");
}

/// Every privilege-checked route raises its `#GP` before its first
/// architectural write or opaque boundary.
#[test]
fn privilege_checks_precede_every_effect() {
    for mnemonic in [
        "MOV_FROM_CR",
        "MOV_TO_CR",
        "MOV_FROM_DR",
        "MOV_TO_DR",
        "CLTS",
        "LMSW",
        "RDMSR",
        "WRMSR",
        "XSETBV",
        "SGDT",
        "SIDT",
        "SLDT",
        "STR",
        "SMSW",
        "RDTSC",
        "RDTSCP",
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("missing {mnemonic} route"));
        let first_effect = program
            .ops
            .iter()
            .position(|operation| {
                matches!(
                    operation,
                    MicroOpRef::WriteReg { .. }
                        | MicroOpRef::WriteOp { .. }
                        | MicroOpRef::OpaqueIntrinsic { .. }
                        | MicroOpRef::Fence { .. }
                        | MicroOpRef::Choice { .. }
                )
            })
            .unwrap_or_else(|| panic!("{mnemonic} has no effect"));
        assert!(
            privilege_trap_before(program, first_effect),
            "{mnemonic}: {:?}",
            program.ops
        );
    }
}

/// MOV to a control or debug register writes the register only after the
/// volatile unknown-fault boundary for its unmodelled reserved-bit checks and
/// side effects; MOV from one is a plain copy with no boundary.
#[test]
fn system_register_loads_cross_an_opaque_boundary() {
    for (mnemonic, identity) in [
        ("MOV_TO_CR", "x86.mov_to_cr"),
        ("MOV_TO_DR", "x86.mov_to_dr"),
    ] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("missing {mnemonic} route"));
        assert_eq!(
            opaque_contracts(program),
            vec![(identity.to_owned(), true, true)],
            "{mnemonic}"
        );
        let boundary = program
            .ops
            .iter()
            .position(|operation| matches!(operation, MicroOpRef::OpaqueIntrinsic { .. }))
            .expect("boundary");
        let write = program
            .ops
            .iter()
            .position(|operation| matches!(operation, MicroOpRef::WriteOp { op: 0, .. }))
            .expect("register write");
        assert!(boundary < write, "{mnemonic}");
    }
    for mnemonic in ["MOV_FROM_CR", "MOV_FROM_DR"] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("missing {mnemonic} route"));
        assert!(opaque_contracts(program).is_empty(), "{mnemonic}");
    }
    for mnemonic in ["MOV_FROM_DR", "MOV_TO_DR"] {
        let program = architectura::x86::programs::program_for(mnemonic)
            .unwrap_or_else(|| panic!("missing {mnemonic} route"));
        assert!(
            program.ops.iter().any(
                |operation| matches!(operation, MicroOpRef::TrapIf { kind, .. } if kind.name == "#DB")
            ),
            "{mnemonic} DR7.GD check"
        );
    }
}
