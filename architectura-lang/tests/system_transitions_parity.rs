//! Asem parity for the x86 system/control transition family.

use std::path::PathBuf;

use architectura_core::vm::{EffectSpecRef, ImmExprRef, MicroOpRef, RegRef, TargetSpecRef};
use architectura_core::{
    MemoryAccessClass, MemoryEndian, MemoryEventKind, MemoryOrdering, MemoryVolatility,
    OpaqueAddressSpace, OpaqueBitWidth, OpaqueControlBehavior, OpaqueFaultBehavior,
    OpaqueMemoryBehavior, OpaqueRegisterEffectKind, OpaqueRegisterTarget, ResourceLimits,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn transition_source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/system_transitions.asem"))
        .expect("read system_transitions.asem")
}

fn compiled() -> architectura_lang::CompiledUnit {
    let source = transition_source();
    architectura_lang::compile_with_loader(
        "system_transitions.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "system_transitions.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/x86/system_transitions.asem"
            )),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "system_transitions.asem must compile:\n{}",
            diagnostics.render()
        )
    })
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

fn assert_width(width: &ImmExprRef<'_>, expected: ImmExprRef<'_>) {
    assert_eq!(format!("{width:?}"), format!("{expected:?}"));
}

fn assert_named_write(op: &MicroOpRef<'_>, cid: u32, src: u16) {
    assert_named_write_width(op, cid, src, ImmExprRef::AddrWidth);
}

fn assert_named_write_width(op: &MicroOpRef<'_>, cid: u32, src: u16, width: ImmExprRef<'_>) {
    let MicroOpRef::WriteReg {
        reg,
        src: actual,
        w,
    } = op
    else {
        panic!("expected a named register write, got {op:?}")
    };
    let RegRef::Named(register) = reg else {
        panic!("expected a named physical register, got {reg:?}")
    };
    assert_eq!(register.cid, cid);
    assert_eq!(*actual, src);
    assert_width(w, width);
}

fn assert_read(op: &MicroOpRef<'_>, dst: u16, cid: u32) {
    assert_read_width(op, dst, cid, ImmExprRef::AddrWidth);
}

fn assert_read_width(op: &MicroOpRef<'_>, dst: u16, cid: u32, width: ImmExprRef<'_>) {
    let MicroOpRef::ReadReg {
        dst: actual_dst,
        reg,
        w,
    } = op
    else {
        panic!("expected a register read, got {op:?}")
    };
    let RegRef::Named(register) = reg else {
        panic!("expected a named physical register, got {reg:?}")
    };
    assert_eq!(*actual_dst, dst);
    assert_eq!(register.cid, cid);
    assert_width(w, width);
}

fn assert_jump(op: &MicroOpRef<'_>) {
    assert!(matches!(
        op,
        MicroOpRef::Return(EffectSpecRef::Jump(TargetSpecRef::Indirect(0)))
    ));
}

/// A transition to the target in slot `target` whose landing mode follows
/// selector/MSR state.
fn assert_dynamic_jump(op: &MicroOpRef<'_>, target: u16) {
    assert!(
        matches!(
            op,
            MicroOpRef::Return(EffectSpecRef::Jump(TargetSpecRef::IndirectMode(
                slot,
                architectura_core::ModeSwitch::Dynamic
            ))) if *slot == target
        ),
        "expected a mode-dynamic jump to slot {target}, got {op:?}"
    );
}

fn opaque<'a>(
    op: &'a MicroOpRef<'a>,
    dsts: &[u16],
    args: &[u16],
    width: ImmExprRef<'a>,
    input_bits: &[u16],
    output_bits: &[u16],
) -> architectura_core::OpaqueIntrinsic {
    let MicroOpRef::OpaqueIntrinsic {
        dsts: actual_dsts,
        args: actual_args,
        w,
        descriptor,
    } = op
    else {
        panic!("expected an opaque intrinsic, got {op:?}")
    };
    assert_eq!(*actual_dsts, dsts);
    assert_eq!(*actual_args, args);
    assert_width(w, width);
    descriptor
        .materialize_with_limits(input_bits, output_bits, &ResourceLimits::STANDARD)
        .expect("opaque descriptor must validate")
}

/// The 64-bit and legacy-mode arms of a program whose whole body is one
/// `long_mode` split.
fn mode_arms<'a>(ops: &'a [MicroOpRef<'a>]) -> (&'a [MicroOpRef<'a>], &'a [MicroOpRef<'a>]) {
    match ops {
        [MicroOpRef::StaticIf {
            pred: architectura_core::vm::BuildPred::LongMode,
            then,
            els,
        }] => (then, els),
        _ => panic!("expected one long_mode split, got {ops:?}"),
    }
}

fn assert_transition_descriptor(
    descriptor: &architectura_core::OpaqueIntrinsic,
    identity: &str,
    input_roles: &[architectura_core::OpaqueInputRole],
    output_count: usize,
    output_roles: &[architectura_core::OpaqueOutputRole],
    control: OpaqueControlBehavior,
) {
    assert_eq!(descriptor.identity.name, identity);
    assert_eq!(descriptor.identity.revision, 0);
    assert_eq!(
        descriptor
            .inputs
            .iter()
            .map(|input| input.role)
            .collect::<Vec<_>>(),
        input_roles
    );
    assert_eq!(descriptor.outputs.len(), output_count);
    assert_eq!(
        descriptor
            .outputs
            .iter()
            .map(|output| output.role)
            .collect::<Vec<_>>(),
        output_roles
    );
    assert!(descriptor.volatile);
    assert!(matches!(descriptor.faults, OpaqueFaultBehavior::Unknown));
    assert_eq!(descriptor.control, control);
    // Every transition but SYSEXIT clobbers the condition-code flags and
    // rewrites the *non*-condition-code RFLAGS state — SYSCALL masks it by
    // IA32_FMASK, SYSRET reloads it from R11, AMD's legacy SYSRET sets IF,
    // SYSENTER and AMD's legacy SYSCALL clear IF/VM(/RF), IRET restores the
    // stacked image — so those declare a clobber of the RFLAGS_CONTROL system
    // cell. The FMASK mask and the R11 and stacked images also reach DF, a
    // separate flag cell, and IRET reloads CS and SS from the stack. SYSEXIT
    // changes no RFLAGS state at all, so it declares no register effect.
    let targets: Vec<OpaqueRegisterTarget> = descriptor
        .registers
        .iter()
        .inspect(|effect| {
            assert_eq!(effect.effect, OpaqueRegisterEffectKind::ConservativeClobber);
        })
        .map(|effect| effect.target)
        .collect();
    let system = |cid, bits| {
        OpaqueRegisterTarget::Slice(architectura_core::RegisterDesc {
            id: architectura_core::RegisterId::system(cid, 0),
            bits,
        })
    };
    let flags = OpaqueRegisterTarget::AllFlags;
    let df = OpaqueRegisterTarget::Flag(architectura_core::RegisterDesc {
        id: architectura_core::RegisterId::flag(7, 0),
        bits: 1,
    });
    let rflags_control = system(513, 64);
    let expected = match identity {
        "x86.sysexit" => vec![],
        "x86.syscall" | "x86.sysret" => vec![flags, df, rflags_control],
        "x86.iret" => vec![flags, df, rflags_control, system(561, 16), system(562, 16)],
        _ => vec![flags, rflags_control],
    };
    assert_eq!(targets, expected, "{identity} register effects");
}

#[test]
fn system_transitions_reproduce_generated_module_and_exact_stream_shapes() {
    let source = transition_source();
    let generated = architectura_lang::compile_to_rust_with_loader(
        "system_transitions.asem",
        &source,
        &architectura_lang::FileLoader::new(
            "system_transitions.asem",
            &repo_root().join("architectura/semantics/x86/system_transitions.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!(
            "system_transitions.asem must emit:\n{}",
            diagnostics.render()
        )
    });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );

    let unit = compiled();
    assert_eq!(unit.programs.len(), 11);

    // SYSCALL and SYSRET split on the mode: the 64-bit arm is the Intel/AMD
    // 64-bit transition, the other arm is exactly the AMD legacy-mode route.
    let syscall = route(&unit, "SYSCALL");
    // Slots 0-2 are the 64-bit arm's; the legacy arm adds its real-mode check
    // (3-5) and the 32-bit next EIP (6).
    assert_eq!(syscall.program.slot_count(), 7);
    let syscall_all = syscall.program.ops();
    let (syscall_ops, syscall_legacy_arm) = mode_arms(syscall_all);
    let syscall_descriptor = opaque(
        &syscall_ops[0],
        &[0, 1],
        &[],
        ImmExprRef::AddrWidth,
        &[],
        &[64, 64],
    );
    assert_transition_descriptor(
        &syscall_descriptor,
        "x86.syscall",
        &[],
        2,
        &[
            architectura_core::OpaqueOutputRole::ControlTarget,
            architectura_core::OpaqueOutputRole::Value,
        ],
        OpaqueControlBehavior::IndirectJump {
            target: architectura_core::OpaqueValueRef::Output(0),
            mode: architectura_core::ModeSwitch::Dynamic,
        },
    );
    assert!(matches!(
        syscall_ops[1],
        MicroOpRef::Const {
            dst: 2,
            val: ImmExprRef::NextAddr,
            w: ImmExprRef::AddrWidth,
        }
    ));
    assert_named_write(&syscall_ops[2], 1, 2);
    assert_named_write(&syscall_ops[3], 11, 1);
    assert_jump(&syscall_ops[4]);

    let syscall_legacy = route(&unit, "SYSCALL_AMD_LEGACY");
    assert_eq!(syscall_legacy.program.slot_count(), 5);
    let syscall_legacy_ops = syscall_legacy.program.ops();
    // SYSCALL's legacy arm runs the same fragment (its slots are shared with
    // the 64-bit arm, so compare the shape, not the slot numbers).
    assert_eq!(syscall_legacy_arm.len(), syscall_legacy_ops.len());
    assert!(format!("{syscall_legacy_arm:?}").contains("x86.syscall.legacy"));
    assert!(matches!(
        syscall_legacy_arm.last(),
        Some(MicroOpRef::Return(EffectSpecRef::Jump(
            TargetSpecRef::IndirectMode(0, architectura_core::ModeSwitch::Dynamic)
        )))
    ));
    assert!(!syscall_legacy_arm.iter().any(|op| matches!(
        op,
        MicroOpRef::WriteReg { reg: RegRef::Named(register), .. } if register.cid == 11
    )));
    assert_eq!(
        syscall_legacy_ops.len(),
        5,
        "16-bit-mode real-mode check, transition, next, ECX write, jump"
    );
    // Real-address mode (CR0.PE = 0) is #UD on both vendors before the
    // opaque transition runs. Only the 16-bit lift mode can be real mode, so
    // only it reads CR0; the 32-bit arm is empty.
    let MicroOpRef::StaticIf { pred, then, els } = &syscall_legacy_ops[0] else {
        panic!("expected the mode16 split, got {:?}", syscall_legacy_ops[0]);
    };
    assert!(matches!(
        pred,
        architectura_core::vm::BuildPred::LegacyMode16
    ));
    assert!(els.is_empty(), "{els:?}");
    assert_eq!(then.len(), 4, "{then:?}");
    assert_read_width(&then[0], 0, 528, ImmExprRef::Lit(64));
    assert!(matches!(then[1], MicroOpRef::Trunc { dst: 1, a: 0, .. }));
    assert!(matches!(
        then[2],
        MicroOpRef::UnOp {
            dst: 2,
            op: architectura_core::UnOp::Not,
            a: 1,
            ..
        }
    ));
    assert!(matches!(
        &then[3],
        MicroOpRef::TrapIf { cond: 2, kind } if kind.name == "#UD"
    ));
    let syscall_legacy_descriptor = opaque(
        &syscall_legacy_ops[1],
        &[3],
        &[],
        ImmExprRef::Lit(32),
        &[],
        &[32],
    );
    assert_transition_descriptor(
        &syscall_legacy_descriptor,
        "x86.syscall.legacy",
        &[],
        1,
        &[architectura_core::OpaqueOutputRole::ControlTarget],
        OpaqueControlBehavior::IndirectJump {
            target: architectura_core::OpaqueValueRef::Output(0),
            mode: architectura_core::ModeSwitch::Dynamic,
        },
    );
    // AMD legacy SYSCALL saves the 32-bit next EIP into ECX whatever the code
    // size (APM Vol. 3, SYSCALL).
    assert!(matches!(
        syscall_legacy_ops[2],
        MicroOpRef::Const {
            dst: 4,
            val: ImmExprRef::And(&ImmExprRef::NextAddr, &ImmExprRef::Lit(0xffff_ffff)),
            w: ImmExprRef::Lit(32),
        }
    ));
    assert_named_write_width(&syscall_legacy_ops[3], 1, 4, ImmExprRef::Lit(32));
    // The real-mode check occupies slots 0-2, so the transition target is
    // slot 3, the opaque intrinsic's destination above.
    assert!(matches!(
        syscall_legacy_ops[4],
        MicroOpRef::Return(EffectSpecRef::Jump(TargetSpecRef::IndirectMode(
            3,
            architectura_core::ModeSwitch::Dynamic
        )))
    ));
    assert!(
        !syscall_legacy_ops.iter().any(|op| matches!(
            op,
            MicroOpRef::WriteReg { reg: RegRef::Named(register), .. } if register.cid == 11
        )),
        "AMD legacy SYSCALL must not write R11"
    );

    // Without REX.W, 64-bit SYSRET returns to compatibility mode with
    // RIP := ZeroExtend(RCX[31:0]); the REX.W form keeps the whole of RCX.
    let sysret = route(&unit, "SYSRET");
    assert_eq!(sysret.program.slot_count(), 3);
    let sysret_all = sysret.program.ops();
    let (sysret_ops, sysret_legacy_arm) = mode_arms(sysret_all);
    assert_read_width(&sysret_ops[0], 0, 1, ImmExprRef::Lit(32));
    assert!(matches!(
        sysret_ops[1],
        MicroOpRef::Zext {
            dst: 1,
            a: 0,
            w: ImmExprRef::Lit(64)
        }
    ));
    assert_read_width(&sysret_ops[2], 2, 11, ImmExprRef::Lit(64));
    let sysret_descriptor = opaque(
        &sysret_ops[3],
        &[],
        &[1, 2],
        ImmExprRef::Lit(1),
        &[64, 64],
        &[],
    );
    assert_transition_descriptor(
        &sysret_descriptor,
        "x86.sysret",
        &[
            architectura_core::OpaqueInputRole::ControlTarget,
            architectura_core::OpaqueInputRole::Value,
        ],
        0,
        &[],
        OpaqueControlBehavior::IndirectJump {
            target: architectura_core::OpaqueValueRef::Input(0),
            mode: architectura_core::ModeSwitch::Dynamic,
        },
    );
    assert_dynamic_jump(&sysret_ops[4], 1);

    let sysretq = route(&unit, "SYSRETQ");
    assert_eq!(sysretq.program.slot_count(), 2);
    let sysretq_ops = sysretq.program.ops();
    assert_read_width(&sysretq_ops[0], 0, 1, ImmExprRef::Lit(64));
    assert_read_width(&sysretq_ops[1], 1, 11, ImmExprRef::Lit(64));
    let sysretq_descriptor = opaque(
        &sysretq_ops[2],
        &[],
        &[0, 1],
        ImmExprRef::Lit(1),
        &[64, 64],
        &[],
    );
    assert_eq!(sysretq_descriptor.identity.name, "x86.sysret");
    assert_dynamic_jump(&sysretq_ops[3], 0);

    // AMD's legacy-mode SYSRET: the return target and nothing else. The absent
    // R11 read is the point — it is what separates this program from Intel's,
    // and a copy that read R11 anyway would model a register legacy mode does
    // not have. The target is the 32-bit ECX (APM Vol. 3, SYSRET).
    let sysret_legacy = route(&unit, "SYSRET_AMD_LEGACY");
    assert_eq!(sysret_legacy.program.slot_count(), 1);
    let legacy_ops = sysret_legacy.program.ops();
    assert_eq!(legacy_ops.len(), 3, "read, transition, jump");
    assert_read_width(&legacy_ops[0], 0, 1, ImmExprRef::Lit(32));
    let legacy_descriptor = opaque(&legacy_ops[1], &[], &[0], ImmExprRef::Lit(1), &[64], &[]);
    assert_transition_descriptor(
        &legacy_descriptor,
        "x86.sysret.legacy",
        &[architectura_core::OpaqueInputRole::ControlTarget],
        0,
        &[],
        OpaqueControlBehavior::IndirectJump {
            target: architectura_core::OpaqueValueRef::Input(0),
            mode: architectura_core::ModeSwitch::Dynamic,
        },
    );
    assert_dynamic_jump(&legacy_ops[2], 0);
    assert!(
        !legacy_ops.iter().any(|op| matches!(
            op,
            MicroOpRef::ReadReg { reg: RegRef::Named(register), .. } if register.cid == 11
        )),
        "AMD legacy SYSRET must not read R11"
    );
    // SYSRET's legacy arm is the same stream, except that its `target` shares
    // the 64-bit arm's slot 1 (the arms are mutually exclusive) where the
    // standalone route uses slot 0.
    assert_eq!(
        sysret_legacy_arm.len(),
        legacy_ops.len(),
        "SYSRET's legacy arm is the AMD legacy route"
    );
    assert_read_width(&sysret_legacy_arm[0], 1, 1, ImmExprRef::Lit(32));
    let legacy_arm_descriptor = opaque(
        &sysret_legacy_arm[1],
        &[],
        &[1],
        ImmExprRef::Lit(1),
        &[64],
        &[],
    );
    assert_eq!(
        format!("{legacy_arm_descriptor:?}"),
        format!("{legacy_descriptor:?}"),
        "SYSRET's legacy arm runs the AMD legacy transition"
    );
    assert_dynamic_jump(&sysret_legacy_arm[2], 1);

    let sysenter = route(&unit, "SYSENTER");
    assert_eq!(sysenter.program.slot_count(), 2);
    let sysenter_ops = sysenter.program.ops();
    let sysenter_descriptor = opaque(
        &sysenter_ops[0],
        &[0, 1],
        &[],
        ImmExprRef::AddrWidth,
        &[],
        &[64, 64],
    );
    assert_transition_descriptor(
        &sysenter_descriptor,
        "x86.sysenter",
        &[],
        2,
        &[
            architectura_core::OpaqueOutputRole::ControlTarget,
            architectura_core::OpaqueOutputRole::Value,
        ],
        OpaqueControlBehavior::IndirectJump {
            target: architectura_core::OpaqueValueRef::Output(0),
            mode: architectura_core::ModeSwitch::Dynamic,
        },
    );
    assert_named_write(&sysenter_ops[1], 4, 1);
    assert_dynamic_jump(&sysenter_ops[2], 0);

    // SYSEXIT without REX.W: RSP := ECX, RIP := EDX, zero-extended in 64-bit
    // mode; the address-size registers elsewhere. SYSEXITQ keeps RCX/RDX whole.
    // Both arms leave the target in slot 1 and the stack pointer in slot 3.
    let sysexit = route(&unit, "SYSEXIT");
    assert_eq!(sysexit.program.slot_count(), 4);
    let sysexit_all = sysexit.program.ops();
    let (sysexit_long, sysexit_legacy) = mode_arms(&sysexit_all[..1]);
    assert_read_width(&sysexit_long[0], 0, 2, ImmExprRef::Lit(32));
    assert!(matches!(
        sysexit_long[1],
        MicroOpRef::Zext {
            dst: 1,
            a: 0,
            w: ImmExprRef::Lit(64)
        }
    ));
    assert_read_width(&sysexit_long[2], 2, 1, ImmExprRef::Lit(32));
    assert!(matches!(
        sysexit_long[3],
        MicroOpRef::Zext {
            dst: 3,
            a: 2,
            w: ImmExprRef::Lit(64)
        }
    ));
    assert_read(&sysexit_legacy[0], 1, 2);
    assert_read(&sysexit_legacy[1], 3, 1);
    let sysexit_ops = &sysexit_all[1..];
    let sysexit_descriptor = opaque(
        &sysexit_ops[0],
        &[],
        &[1, 3],
        ImmExprRef::Lit(1),
        &[64, 64],
        &[],
    );
    assert_transition_descriptor(
        &sysexit_descriptor,
        "x86.sysexit",
        &[
            architectura_core::OpaqueInputRole::ControlTarget,
            architectura_core::OpaqueInputRole::Value,
        ],
        0,
        &[],
        OpaqueControlBehavior::IndirectJump {
            target: architectura_core::OpaqueValueRef::Input(0),
            mode: architectura_core::ModeSwitch::Dynamic,
        },
    );
    assert_named_write(&sysexit_ops[1], 4, 3);
    assert_dynamic_jump(&sysexit_ops[2], 1);

    let sysexitq = route(&unit, "SYSEXITQ");
    assert_eq!(sysexitq.program.slot_count(), 2);
    let sysexitq_ops = sysexitq.program.ops();
    assert_read_width(&sysexitq_ops[0], 0, 2, ImmExprRef::Lit(64));
    assert_read_width(&sysexitq_ops[1], 1, 1, ImmExprRef::Lit(64));
    let sysexitq_descriptor = opaque(
        &sysexitq_ops[2],
        &[],
        &[0, 1],
        ImmExprRef::Lit(1),
        &[64, 64],
        &[],
    );
    assert_eq!(sysexitq_descriptor.identity.name, "x86.sysexit");
    assert_dynamic_jump(&sysexitq_ops[4], 0);

    let iret = route(&unit, "IRET");
    assert_eq!(iret.program.slot_count(), 3);
    let iret_ops = iret.program.ops();
    assert_read(&iret_ops[0], 0, 4);
    let iret_descriptor = opaque(
        &iret_ops[1],
        &[1, 2],
        &[0],
        ImmExprRef::AddrWidth,
        &[64],
        &[64, 64],
    );
    assert_transition_descriptor(
        &iret_descriptor,
        "x86.iret",
        &[architectura_core::OpaqueInputRole::Address],
        2,
        &[
            architectura_core::OpaqueOutputRole::ControlTarget,
            architectura_core::OpaqueOutputRole::Value,
        ],
        OpaqueControlBehavior::Return {
            target: Some(architectura_core::OpaqueValueRef::Output(0)),
        },
    );
    let OpaqueMemoryBehavior::Events(events) = iret_descriptor.memory else {
        panic!("IRET must retain an explicit stack-read memory event")
    };
    assert_eq!(events.len(), 1);
    let event = &events[0];
    assert_eq!(event.kind, MemoryEventKind::Read);
    assert_eq!(
        event.address,
        Some(architectura_core::OpaqueValueRef::Input(0))
    );
    assert!(event.data.is_empty());
    assert_eq!(event.result, None);
    assert_eq!(
        event.address_space,
        OpaqueAddressSpace::Exact(architectura_core::AddrSpace::Data)
    );
    assert_eq!(event.address_width, OpaqueBitWidth::Unknown);
    assert_eq!(event.data_width, OpaqueBitWidth::Unknown);
    assert_eq!(event.endian, MemoryEndian::Little);
    assert_eq!(event.class, MemoryAccessClass::NormalData);
    assert_eq!(event.volatility, MemoryVolatility::AddressDependent);
    assert_eq!(event.ordering, MemoryOrdering::Unordered);
    assert_eq!(event.atomicity, architectura_core::Atomicity::NonAtomic);
    assert_eq!(event.may_fault, architectura_core::MayFaultPolicy::MayFault);
    assert_named_write(&iret_ops[2], 4, 2);
    assert!(matches!(
        iret_ops[3],
        MicroOpRef::Return(EffectSpecRef::RetMode(
            1,
            architectura_core::ModeSwitch::Dynamic
        ))
    ));

    for alias in ["IRETD", "IRETQ"] {
        let alias_program = route(&unit, alias);
        assert_eq!(alias_program.program.slot_count(), 3, "{alias} slots");
        assert_eq!(
            format!("{:?}", alias_program.program.ops()),
            format!("{:?}", iret.program.ops()),
            "{alias} must share the exact IRET stream"
        );
    }
}

/// SYSRET's vendor divergence is catalogued as two forms over one decoder
/// identity and disjoint mode sets.
///
/// Intel's SYSRET exists only in 64-bit mode and restores RFLAGS from R11;
/// AMD's also executes in legacy protected mode, where there is no R11 and the
/// return state comes from ECX, STAR, and a set IF. The `Sysretd` encoding is
/// the same one, so the two cannot be told apart by decoding — a consumer picks
/// a vendor by which forms it admits. That only works if the split stays
/// exactly this shape: same decoder identity, non-overlapping modes, different
/// semantic programs.
#[test]
fn sysret_forms_split_intel_and_amd_over_one_decoder_identity() {
    let unit = compiled();

    let forms: Vec<_> = unit
        .forms
        .iter()
        .filter(|form| form.descriptor.decoder == "Sysretd")
        .collect();
    assert_eq!(forms.len(), 2, "one Intel form and one AMD form");

    let intel = forms
        .iter()
        .find(|form| form.descriptor.name == "SYSRETD")
        .expect("Intel 64-bit-mode SYSRET form");
    let amd = forms
        .iter()
        .find(|form| form.descriptor.name == "SYSRETD_AMD_LEGACY")
        .expect("AMD legacy-mode SYSRET form");

    assert_eq!(intel.descriptor.modes, vec![64]);
    assert_eq!(amd.descriptor.modes, vec![16, 32]);
    assert!(
        !intel
            .descriptor
            .modes
            .iter()
            .any(|mode| amd.descriptor.modes.contains(mode)),
        "the vendor forms must not both admit one mode"
    );

    assert_eq!(intel.descriptor.semantic, "SYSRET");
    assert_eq!(amd.descriptor.semantic, "SYSRET_AMD_LEGACY");

    // The Intel form accounts for the R11 flags image; the AMD one must not,
    // because legacy mode has no R11 to read.
    let implicit = |form: &architectura_lang::CompiledForm, name: &str| {
        form.extensions
            .implicit_operands
            .iter()
            .any(|operand| operand.name == name)
    };
    assert!(
        implicit(intel, "R11"),
        "Intel SYSRET reloads RFLAGS from R11"
    );
    assert!(!implicit(amd, "R11"), "AMD legacy SYSRET has no R11");
    assert!(implicit(amd, "RCX"), "AMD legacy SYSRET returns to ECX");
}
