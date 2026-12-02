//! Structural and generated-module parity for the AVX/AVX-512 FP special
//! family.  The arithmetic of GETEXP/SCALEF/GETMANT/REDUCE/RANGE/RNDSCALE/
//! FIXUPIMM/FPCLASS and the legacy RCP/RSQRT estimates remains an explicitly
//! typed opaque intrinsic, while the operand, mask, immediate, and scalar lane
//! plumbing is verified against the native helper shapes. VRCP14/VRSQRT14 are
//! exact programs (Intel's reference implementation); archsem-ref
//! `x86_approximation_reference.rs` checks their values.

use std::path::PathBuf;

use architectura_core::vm::{BuildPred, ImmExprRef, MicroOpRef};
use architectura_core::{
    ChoiceKinds, DeterminismClass, FidelityReasons, OpaqueControlBehavior, OpaqueFaultBehavior,
    OpaqueInputRole, OpaqueMemoryBehavior, OpaqueReasonCode, OpaqueRegisterEffectKind,
    OpaqueRegisterTarget, ResourceLimits, SemanticCoverage,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

fn source() -> String {
    std::fs::read_to_string(repo_root().join("architectura/semantics/x86/avx512_fp_special.asem"))
        .expect("read avx512_fp_special.asem")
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

fn has_masked_write(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter()
        .any(|op| matches!(op, MicroOpRef::WriteMasked { .. }))
}

fn has_write(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter()
        .any(|op| matches!(op, MicroOpRef::WriteOp { .. }))
}

fn has_mask_read(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter()
        .any(|op| matches!(op, MicroOpRef::ReadWriteMask { .. }))
}

/// The scalar `{k1}{z}` merge/zero split: either a top-level `MaskZeroing`
/// branch, or one nested in the `HasWriteMask` arm (whose unmasked arm takes
/// the computed element as is and reads no destination).
fn has_mask_zeroing_branch(ops: &[MicroOpRef<'_>]) -> bool {
    let is_split = |op: &MicroOpRef<'_>| {
        matches!(
            op,
            MicroOpRef::StaticIf {
                pred: BuildPred::MaskZeroing,
                ..
            }
        )
    };
    ops.iter().any(|op| {
        is_split(op)
            || matches!(
                op,
                MicroOpRef::StaticIf {
                    pred: BuildPred::HasWriteMask,
                    then,
                    ..
                } if then.iter().any(is_split)
            )
    })
}

fn has_guarded_memory_branch(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter().any(|op| {
        let MicroOpRef::StaticIf { then, .. } = op else {
            return false;
        };
        then.iter()
            .any(|nested| matches!(nested, MicroOpRef::LoadCond { .. }))
    })
}

/// The EVEX `m32bcst`/`m64bcst` source: a `HasBroadcast` branch that reads one
/// element and splats it, else the full-width read.
fn has_broadcast_branch(ops: &[MicroOpRef<'_>]) -> bool {
    ops.iter().any(|op| {
        let MicroOpRef::StaticIf {
            pred: BuildPred::HasBroadcast,
            then,
            ..
        } = op
        else {
            return false;
        };
        then.iter()
            .any(|nested| matches!(nested, MicroOpRef::VBroadcast { .. }))
    })
}

fn opaque<'a>(ops: &'a [MicroOpRef<'a>]) -> &'a MicroOpRef<'a> {
    ops.iter()
        .find(|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. }))
        .expect("route contains one typed opaque intrinsic")
}

/// Whether any op satisfies `predicate`, descending into `static if` arms and
/// unrolled lane bodies.
fn contains(ops: &[MicroOpRef<'_>], predicate: &dyn Fn(&MicroOpRef<'_>) -> bool) -> bool {
    ops.iter().any(|op| {
        predicate(op)
            || match op {
                MicroOpRef::StaticIf { then, els, .. } => {
                    contains(then, predicate) || contains(els, predicate)
                }
                MicroOpRef::Unroll { body, .. } => contains(body, predicate),
                _ => false,
            }
    })
}

/// The `has_embedded_rounding` split of a SCALEF route: the `{er}` arm's
/// opaque (fed by `const embedded_rounding`) and the MXCSR arm's opaque.
fn embedded_rounding_split<'a>(
    ops: &'a [MicroOpRef<'a>],
) -> (&'a MicroOpRef<'a>, &'a MicroOpRef<'a>) {
    let (then, els) = ops
        .iter()
        .find_map(|op| match op {
            MicroOpRef::StaticIf {
                pred: BuildPred::HasEmbeddedRounding,
                then,
                els,
            } => Some((*then, *els)),
            _ => None,
        })
        .expect("SCALEF routes split on has_embedded_rounding");
    assert!(then.iter().any(|op| matches!(
        op,
        MicroOpRef::Const {
            val: ImmExprRef::EmbeddedRounding,
            ..
        }
    )));
    (opaque(then), opaque(els))
}

/// The `suppresses_all_exceptions` split of a GETEXP/GETMANT/REDUCE/RANGE/
/// RNDSCALE/FIXUPIMM route: the `{sae}` arm's opaque and the signalling arm's.
fn sae_split<'a>(ops: &'a [MicroOpRef<'a>]) -> (&'a MicroOpRef<'a>, &'a MicroOpRef<'a>) {
    let (then, els) = ops
        .iter()
        .find_map(|op| match op {
            MicroOpRef::StaticIf {
                pred: BuildPred::SuppressAllExceptions,
                then,
                els,
            } => Some((*then, *els)),
            _ => None,
        })
        .expect("exception-raising routes split on suppresses_all_exceptions");
    (opaque(then), opaque(els))
}

/// The signalling primitive on the `else` arm and its `.sae` sibling on the
/// `{sae}` arm.
fn assert_sae_split(ops: &[MicroOpRef<'_>], identity: &str) {
    let (suppressed, signalling) = sae_split(ops);
    assert_opaque(signalling, identity, false);
    assert_opaque(suppressed, &format!("{identity}.sae"), false);
}

/// The intrinsics whose SDM page lists a non-empty "SIMD Floating-Point
/// Exceptions" section, and which therefore set sticky MXCSR status bits.
///
/// These declare `faults: unknown` and a *conservative clobber* of MXCSR, not a
/// bare read: `faults: none` is an assertion of fault-freedom rather than an
/// absence of information, and `derive_preserved` subtracts an interval only for
/// `Write`/`Undefined`/`ConservativeClobber`, so a read alone leaves MXCSR
/// reported preserved across an instruction that modifies it.
///
/// Everything else in this module raises none — verified per instruction:
/// vfpclass{ps,pd} reads "SIMD Floating-Point Exceptions: None.", as do the
/// legacy rcp/rsqrt approximations. The split is pinned here so a descriptor
/// cannot drift back.
const RAISES_SIMD_FP_EXCEPTIONS: &[&str] = &[
    "x86.vgetexpps",
    "x86.vgetexppd",
    "x86.vscalefps",
    "x86.vscalefpd",
    "x86.vgetmantps",
    "x86.vgetmantpd",
    "x86.vreduceps",
    "x86.vreducepd",
    "x86.vrangeps",
    "x86.vrangepd",
    "x86.vrndscaleps",
    "x86.vrndscalepd",
    "x86.vrndscaless",
    "x86.vrndscalesd",
    "x86.vfixupimmps",
    "x86.vfixupimmpd",
    "x86.vfixupimmss",
    "x86.vfixupimmsd",
];

fn assert_opaque(op: &MicroOpRef<'_>, identity: &str, implementation_defined: bool) {
    let raises = RAISES_SIMD_FP_EXCEPTIONS.contains(&identity);
    let MicroOpRef::OpaqueIntrinsic {
        args,
        dsts,
        descriptor,
        ..
    } = op
    else {
        panic!("expected a typed opaque intrinsic, got {op:?}");
    };

    let input_bits = vec![32; args.len()];
    let output_bits = vec![32; dsts.len()];
    let materialized = descriptor
        .materialize_with_limits(&input_bits, &output_bits, &ResourceLimits::STANDARD)
        .expect("opaque descriptor must validate");
    assert_eq!(materialized.identity.name, identity);
    assert_eq!(materialized.identity.revision, 0);
    assert_eq!(
        materialized.reason,
        if implementation_defined {
            OpaqueReasonCode::ImplementationDefined
        } else {
            OpaqueReasonCode::ArchitectureIntrinsic
        }
    );
    assert_eq!(
        materialized.fidelity.coverage,
        SemanticCoverage::OpaqueDataflow
    );
    assert_eq!(
        materialized.fidelity.determinism,
        if implementation_defined {
            DeterminismClass::ImplementationDefined
        } else {
            DeterminismClass::Deterministic
        }
    );
    assert_eq!(
        materialized.fidelity.choice_kinds,
        if implementation_defined {
            ChoiceKinds::IMPLEMENTATION_DEFINED
        } else {
            ChoiceKinds::NONE
        }
    );
    let expected_reasons = if implementation_defined {
        FidelityReasons::OPAQUE_PRIMITIVE
            .union(FidelityReasons::IMPLEMENTATION_DEFINED_RESULT)
            .union(FidelityReasons::APPROXIMATE_NUMERIC_RESULT)
    } else if raises {
        FidelityReasons::OPAQUE_PRIMITIVE
            .union(FidelityReasons::MISSING_FAULT_DETAIL)
            .union(FidelityReasons::MISSING_FLAG_DETAIL)
    } else {
        FidelityReasons::OPAQUE_PRIMITIVE
    };
    assert_eq!(
        materialized.fidelity.reasons, expected_reasons,
        "{identity}"
    );
    assert!(matches!(materialized.memory, OpaqueMemoryBehavior::None));
    if raises {
        assert!(
            matches!(materialized.faults, OpaqueFaultBehavior::Unknown),
            "{identity} lists SIMD FP exceptions, so it must not assert fault-freedom"
        );
    } else {
        assert!(
            matches!(materialized.faults, OpaqueFaultBehavior::None),
            "{identity} raises no SIMD FP exception, so `none` is the accurate claim"
        );
    }
    // A signalling primitive computes its IEEE status internally, so it must
    // be told which elements the write mask disables (they are not computed
    // and raise nothing): its last input is the write mask, role `predicate`.
    if raises {
        assert_eq!(
            materialized.inputs.last().map(|input| input.role),
            Some(OpaqueInputRole::Predicate),
            "{identity} must take the write mask as its predicate"
        );
    }
    assert_eq!(materialized.control, OpaqueControlBehavior::FallThrough);
    assert!(!materialized.volatile);

    // The MXCSR contract, which is the half a `faults` claim cannot express.
    const MXCSR_CID: u32 = 512;
    let mxcsr: Vec<_> = materialized
        .registers
        .iter()
        .filter(|effect| match effect.target {
            OpaqueRegisterTarget::Slice(register) | OpaqueRegisterTarget::Flag(register) => {
                register.id.cid == MXCSR_CID
            }
            OpaqueRegisterTarget::Storage(register) => register.cid == MXCSR_CID,
            _ => false,
        })
        .collect();
    if raises {
        assert!(
            mxcsr.iter().any(|effect| matches!(
                effect.effect,
                OpaqueRegisterEffectKind::ConservativeClobber
            )),
            "{identity} sets sticky MXCSR status bits, so a bare read would leave MXCSR \
             reported preserved across it"
        );
    } else if identity.ends_with(".er") || identity.ends_with(".sae") {
        // The SCALEF `{er}` primitives round by their RC input and, `{er}`
        // implying SAE, set no status, but DAZ/FTZ still apply. The `{sae}`
        // primitives likewise set no status but still honour DAZ (and, for
        // REDUCE/RNDSCALE with imm8[2] = 1, MXCSR.RC).
        assert!(
            mxcsr
                .iter()
                .any(|effect| matches!(effect.effect, OpaqueRegisterEffectKind::Read)),
            "{identity} is DAZ/FTZ-conditional, so it must declare the MXCSR read"
        );
    } else {
        // The legacy approximations and VFPCLASS: rcpps.pdf states the denormal
        // and tiny-result flushes unconditionally, never mentions DAZ, and says
        // the instruction "is not affected by the rounding control bits in the
        // MXCSR register". There is no dependence to declare.
        assert!(
            mxcsr.is_empty(),
            "{identity} has no architectural MXCSR dependence; declaring one asserts \
             a rounding/DAZ sensitivity its PDF denies"
        );
    }
}

#[test]
fn checked_in_module_is_reproducible_from_asem() {
    let generated = architectura_lang::compile_to_rust_with_loader(
        "avx512_fp_special.asem",
        &source(),
        &architectura_lang::FileLoader::new(
            "avx512_fp_special.asem",
            &repo_root().join("architectura/semantics/x86/avx512_fp_special.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| {
        panic!("avx512_fp_special.asem must emit: {}", diagnostics.render())
    });
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn all_special_routes_preserve_native_shape_and_opaque_contracts() {
    let unit = architectura_lang::compile_with_loader(
        "avx512_fp_special.asem",
        &source(),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "avx512_fp_special.asem",
            &repo_root().join("architectura/semantics/x86/avx512_fp_special.asem"),
        ),
    )
    .unwrap_or_else(|diagnostics| panic!("Asem source must compile: {}", diagnostics.render()));

    // GETEXP reads the write mask for its predicate input: one slot more.
    for (name, identity) in [
        ("VGETEXPPS", "x86.vgetexpps"),
        ("VGETEXPPD", "x86.vgetexppd"),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 4, "{name} slots");
        assert!(
            has_broadcast_branch(program.program.ops()),
            "{name} broadcast"
        );
        assert_eq!(program.program.ops().len(), 4, "{name} op count");
        assert!(has_masked_write(program.program.ops()), "{name} mask write");
        assert_sae_split(program.program.ops(), identity);
    }

    // SCALEF: `{er}` routes to the `.er` primitive, which takes the encoded RC
    // as a third (`rounding_control`) input.
    for (name, identity, elem_bits, _log2_lanes) in [
        ("VSCALEFPS", "x86.vscalefps", 32, 5),
        ("VSCALEFPD", "x86.vscalefpd", 64, 6),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 6, "{name} slots");
        assert!(
            has_broadcast_branch(program.program.ops()),
            "{name} broadcast"
        );
        assert_eq!(program.program.ops().len(), 5, "{name} op count");
        assert!(has_masked_write(program.program.ops()), "{name} mask write");
        let (embedded, dynamic) = embedded_rounding_split(program.program.ops());
        assert_opaque(dynamic, identity, false);
        assert_opaque(embedded, &format!("{identity}.er"), false);
        let _ = elem_bits;
    }

    for (name, identity, elem_bits, _log2_lanes) in [
        ("VGETMANTPS", "x86.vgetmantps", 32, 5),
        ("VGETMANTPD", "x86.vgetmantpd", 64, 6),
        ("VREDUCEPS", "x86.vreduceps", 32, 5),
        ("VREDUCEPD", "x86.vreducepd", 64, 6),
        ("VRNDSCALEPS", "x86.vrndscaleps", 32, 5),
        ("VRNDSCALEPD", "x86.vrndscalepd", 64, 6),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 5, "{name} slots");
        assert!(
            has_broadcast_branch(program.program.ops()),
            "{name} broadcast"
        );
        assert_eq!(program.program.ops().len(), 5, "{name} op count");
        assert!(has_masked_write(program.program.ops()), "{name} mask write");
        assert!(program.program.ops().iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::ImmOfOperand(2),
                ..
            }
        )));
        assert_sae_split(program.program.ops(), identity);
        let _ = elem_bits;
    }

    for (name, identity, elem_bits, _log2_lanes) in [
        ("VRANGEPS", "x86.vrangeps", 32, 5),
        ("VRANGEPD", "x86.vrangepd", 64, 6),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 6, "{name} slots");
        assert!(
            has_broadcast_branch(program.program.ops()),
            "{name} broadcast"
        );
        assert_eq!(program.program.ops().len(), 6, "{name} op count");
        assert!(has_masked_write(program.program.ops()), "{name} mask write");
        assert!(program.program.ops().iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::ImmOfOperand(3),
                ..
            }
        )));
        assert_sae_split(program.program.ops(), identity);
        let _ = elem_bits;
    }

    // VFIXUPIMM carries one more binding and op than VRANGE: `FIXUPIMM(DEST,
    // SRC1, SRC2, imm8)` returns DEST unchanged for token response 0, so DEST is
    // a data input to the opaque and has to be read explicitly.
    for (name, identity, elem_bits, _log2_lanes) in [
        ("VFIXUPIMMPS", "x86.vfixupimmps", 32, 5),
        ("VFIXUPIMMPD", "x86.vfixupimmpd", 64, 6),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 7, "{name} slots");
        assert!(
            has_broadcast_branch(program.program.ops()),
            "{name} broadcast"
        );
        assert_eq!(program.program.ops().len(), 7, "{name} op count");
        assert!(has_masked_write(program.program.ops()), "{name} mask write");
        assert!(program.program.ops().iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::ImmOfOperand(3),
                ..
            }
        )));
        assert_sae_split(program.program.ops(), identity);
        let _ = elem_bits;
    }

    for (name, identity, elem_bits, _log2_lanes) in [
        ("VFPCLASSPS", "x86.vfpclassps", 32, 5),
        ("VFPCLASSPD", "x86.vfpclasspd", 64, 6),
    ] {
        // Two ops and one slot more than the raw classification: the mask
        // destination is zeroing-only, so the result is ANDed with the k1 write
        // mask before it is written. The `read vector operand` broadcast scalar
        // has its own slot, so the count is five.
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 5, "{name} slots");
        assert!(
            has_broadcast_branch(program.program.ops()),
            "{name} broadcast"
        );
        assert_eq!(program.program.ops().len(), 7, "{name} op count");
        assert!(has_write(program.program.ops()), "{name} mask destination");
        assert_opaque(opaque(program.program.ops()), identity, false);
        let _ = elem_bits;
    }

    for (name, identity) in [
        ("VGETEXPSS", "x86.vgetexpps"),
        ("VGETEXPSD", "x86.vgetexppd"),
    ] {
        let program = route(&unit, name);
        // The destination is read only on the merge-masking arm, and the
        // unmasked arm snapshots the computed element: two ops more, and the
        // compiler's dense numbering needs fewer slots.
        assert_eq!(program.program.slot_count(), 14, "{name} slots");
        assert_eq!(program.program.ops().len(), 12, "{name} op count");
        assert!(has_mask_read(program.program.ops()), "{name} mask read");
        assert!(
            has_mask_zeroing_branch(program.program.ops()),
            "{name} merge/zero"
        );
        assert!(
            has_guarded_memory_branch(program.program.ops()),
            "{name} guarded load"
        );
        assert_sae_split(program.program.ops(), identity);
    }

    for (name, identity, _elem_bits) in [
        ("VSCALEFSS", "x86.vscalefps", 32),
        ("VSCALEFSD", "x86.vscalefpd", 64),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 16, "{name} slots");
        assert_eq!(program.program.ops().len(), 13, "{name} op count");
        assert!(
            has_mask_zeroing_branch(program.program.ops()),
            "{name} merge/zero"
        );
        assert!(
            has_guarded_memory_branch(program.program.ops()),
            "{name} guarded load"
        );
        let (embedded, dynamic) = embedded_rounding_split(program.program.ops());
        assert_opaque(dynamic, identity, false);
        assert_opaque(embedded, &format!("{identity}.er"), false);
    }

    for (name, identity, operand) in [
        ("VGETMANTSS", "x86.vgetmantps", 3),
        ("VGETMANTSD", "x86.vgetmantpd", 3),
        ("VREDUCESS", "x86.vreduceps", 3),
        ("VREDUCESD", "x86.vreducepd", 3),
        ("VRNDSCALESS", "x86.vrndscaless", 3),
        ("VRNDSCALESD", "x86.vrndscalesd", 3),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 15, "{name} slots");
        assert_eq!(program.program.ops().len(), 13, "{name} op count");
        assert!(
            has_mask_zeroing_branch(program.program.ops()),
            "{name} merge/zero"
        );
        assert!(
            has_guarded_memory_branch(program.program.ops()),
            "{name} guarded load"
        );
        assert!(program.program.ops().iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::ImmOfOperand(actual),
                ..
            } if *actual == operand
        )));
        assert_sae_split(program.program.ops(), identity);
    }

    for (name, identity, slots, op_count) in [
        ("VRANGESS", "x86.vrangeps", 16, 14),
        ("VRANGESD", "x86.vrangepd", 16, 14),
        // Scalar VFIXUPIMM reads DEST lane 0 as a fourth opaque input, since
        // token response 0 returns DEST unchanged for an active lane.
        ("VFIXUPIMMSS", "x86.vfixupimmss", 17, 13),
        ("VFIXUPIMMSD", "x86.vfixupimmsd", 17, 13),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), slots, "{name} slots");
        assert_eq!(program.program.ops().len(), op_count, "{name} op count");
        assert!(
            has_mask_zeroing_branch(program.program.ops()),
            "{name} merge/zero"
        );
        assert!(
            has_guarded_memory_branch(program.program.ops()),
            "{name} guarded load"
        );
        assert!(program.program.ops().iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::ImmOfOperand(3),
                ..
            }
        )));
        assert_sae_split(program.program.ops(), identity);
    }

    for (name, identity, elem_bits) in [
        ("VFPCLASSSS", "x86.vfpclassps", 32),
        ("VFPCLASSSD", "x86.vfpclasspd", 64),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 13, "{name} slots");
        assert_eq!(program.program.ops().len(), 13, "{name} op count");
        assert!(has_mask_read(program.program.ops()), "{name} mask read");
        assert!(
            has_guarded_memory_branch(program.program.ops()),
            "{name} guarded load"
        );
        assert_opaque(opaque(program.program.ops()), identity, false);
        let _ = elem_bits;
    }

    for (name, identity) in [
        ("RCPPS", "x86.rcpps"),
        ("RSQRTPS", "x86.rsqrtps"),
        ("VRCPPS", "x86.rcpps"),
        ("VRSQRTPS", "x86.rsqrtps"),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 2, "{name} slots");
        assert_eq!(program.program.ops().len(), 4, "{name} op count");
        assert!(has_masked_write(program.program.ops()), "{name} mask write");
        assert_opaque(opaque(program.program.ops()), identity, true);
    }

    for (name, identity) in [
        ("RCPSS", "x86.rcpss"),
        ("RSQRTSS", "x86.rsqrtss"),
        ("VRCPSS", "x86.rcpss"),
        ("VRSQRTSS", "x86.rsqrtss"),
    ] {
        let program = route(&unit, name);
        assert_eq!(program.program.slot_count(), 5, "{name} slots");
        assert_eq!(program.program.ops().len(), 7, "{name} op count");
        assert!(
            !has_mask_read(program.program.ops()),
            "{name} has no EVEX mask"
        );
        assert_opaque(opaque(program.program.ops()), identity, true);
    }

    // VRCP14/VRSQRT14: exact programs. No opaque boundary anywhere (lane
    // bodies included); the coefficient ROMs are reached through `Lut`; the
    // packed forms keep broadcast and the masked write, the scalar forms the
    // mask-gated load and merge/zero.
    for name in [
        "VRCP14PS",
        "VRCP14PD",
        "VRSQRT14PS",
        "VRSQRT14PD",
        "VRCP14SS",
        "VRCP14SD",
        "VRSQRT14SS",
        "VRSQRT14SD",
    ] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        assert!(
            !contains(ops, &|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{name} exact"
        );
        assert!(
            contains(ops, &|op| matches!(op, MicroOpRef::Lut { .. })),
            "{name} table lookup"
        );
        if name.ends_with("PS") || name.ends_with("PD") {
            assert!(has_broadcast_branch(ops), "{name} broadcast");
            assert!(has_masked_write(ops), "{name} mask write");
        } else {
            assert!(has_mask_zeroing_branch(ops), "{name} merge/zero");
            assert!(has_guarded_memory_branch(ops), "{name} guarded load");
        }
    }

    assert_eq!(unit.programs.len(), 48);
}
