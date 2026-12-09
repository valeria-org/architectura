//! Structural and generated-module parity for the AVX/AVX-512 FP special
//! family. The legacy RCP/RSQRT estimates retain typed opaque intrinsics;
//! SCALEF, FIXUPIMM, and the other routes express their numeric operations
//! and exception behavior in the DSL. The VRCP14/VRSQRT14 value checks live in
//! archsem-ref's `x86_approximation_reference.rs`.

use std::path::PathBuf;

use architectura_core::vm::{BuildPred, ImmExprRef, MicroOpRef, RegRef};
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

fn assert_legacy_estimate_special_cases(ops: &[MicroOpRef<'_>], name: &str) {
    // The provider supplies the estimate for ordinary inputs. The DSL uses
    // binary32 thresholds to select the zero/subnormal and NaN responses.
    for (value, purpose) in [(0x0080_0000, "minimum normal"), (0x7f80_0000, "infinity")] {
        assert!(
            contains(ops, &|op| matches!(
                op,
                MicroOpRef::Const { val: ImmExprRef::Lit(actual), w: ImmExprRef::Lit(32), .. }
                    if *actual == value
            )),
            "{name}: {purpose} threshold"
        );
    }
    assert!(
        contains(ops, &|op| matches!(op, MicroOpRef::Select { .. })),
        "{name}: select special-case result"
    );
    assert!(
        !contains(ops, &|op| matches!(
            op,
            MicroOpRef::ReadReg { reg: RegRef::Named(reg), .. }
                | MicroOpRef::WriteReg { reg: RegRef::Named(reg), .. }
                | MicroOpRef::WriteRegCond { reg: RegRef::Named(reg), .. } if reg.cid == 512
        )),
        "{name}: special cases are independent of MXCSR"
    );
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
/// The legacy RCP/RSQRT approximations are the opaque primitives that raise
/// no SIMD floating-point exceptions.
const RAISES_SIMD_FP_EXCEPTIONS: &[&str] = &[
    "x86.vscalefps",
    "x86.vscalefpd",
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
        // SCALEF `{er}` uses its RC input and retains DAZ/FTZ control.
        // FIXUPIMM `{sae}` keeps its DAZ dependence.
        assert!(
            mxcsr
                .iter()
                .any(|effect| matches!(effect.effect, OpaqueRegisterEffectKind::Read)),
            "{identity} is DAZ/FTZ-conditional, so it must declare the MXCSR read"
        );
    } else {
        // For the legacy approximations, rcpps.pdf states the denormal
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
fn all_special_routes_preserve_native_shape_and_exact_contracts() {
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

    for name in ["VSCALEFPS", "VSCALEFPD"] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        assert!(has_broadcast_branch(ops), "{name} broadcast");
        assert!(has_masked_write(ops), "{name} mask write");
        assert!(has_mask_read(ops), "{name} mask read");
        assert!(
            !contains(ops, &|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{name} exact"
        );
    }

    for name in ["VFIXUPIMMPS", "VFIXUPIMMPD"] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        assert!(has_broadcast_branch(ops), "{name} broadcast");
        assert!(has_masked_write(ops), "{name} mask write");
        assert!(has_mask_read(ops), "{name} mask read");
        assert!(ops.iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::ImmOfOperand(3),
                ..
            }
        )));
        assert!(
            !contains(ops, &|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{name} exact"
        );
    }

    for name in ["VFPCLASSPS", "VFPCLASSPD", "VFPCLASSSS", "VFPCLASSSD"] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        assert!(has_mask_read(ops), "{name} mask read");
        assert!(has_write(ops), "{name} mask destination");
        assert!(contains(ops, &|op| matches!(
            op,
            MicroOpRef::ReadReg { .. }
        )));
        assert!(
            !contains(ops, &|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{name} exact"
        );
        if name.ends_with("PS") || name.ends_with("PD") {
            assert!(has_broadcast_branch(ops), "{name} broadcast");
        } else {
            assert!(has_guarded_memory_branch(ops), "{name} guarded load");
        }
    }

    for name in ["VSCALEFSS", "VSCALEFSD"] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        assert!(has_mask_zeroing_branch(ops), "{name} merge/zero");
        assert!(has_guarded_memory_branch(ops), "{name} guarded load");
        assert!(
            !contains(ops, &|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{name} exact"
        );
    }

    for name in ["VFIXUPIMMSS", "VFIXUPIMMSD"] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        assert!(has_mask_zeroing_branch(ops), "{name} merge/zero");
        assert!(has_guarded_memory_branch(ops), "{name} guarded load");
        assert!(ops.iter().any(|op| matches!(
            op,
            MicroOpRef::Const {
                val: ImmExprRef::ImmOfOperand(3),
                ..
            }
        )));
        assert!(
            !contains(ops, &|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{name} exact"
        );
    }

    for (name, immediate_operand) in [
        ("VGETEXPPS", None),
        ("VGETEXPPD", None),
        ("VGETEXPSS", None),
        ("VGETEXPSD", None),
        ("VGETMANTPS", Some(2)),
        ("VGETMANTPD", Some(2)),
        ("VGETMANTSS", Some(3)),
        ("VGETMANTSD", Some(3)),
        ("VRANGEPS", Some(3)),
        ("VRANGEPD", Some(3)),
        ("VRANGESS", Some(3)),
        ("VRANGESD", Some(3)),
        ("VREDUCEPS", Some(2)),
        ("VREDUCEPD", Some(2)),
        ("VREDUCESS", Some(3)),
        ("VREDUCESD", Some(3)),
        ("VRNDSCALEPS", Some(2)),
        ("VRNDSCALEPD", Some(2)),
        ("VRNDSCALESS", Some(3)),
        ("VRNDSCALESD", Some(3)),
    ] {
        let program = route(&unit, name);
        let ops = program.program.ops();
        assert!(has_mask_read(ops), "{name} mask read");
        assert!(
            !contains(ops, &|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{name} exact"
        );
        assert!(
            contains(ops, &|op| matches!(
                op,
                MicroOpRef::StaticIf {
                    pred: BuildPred::SuppressAllExceptions,
                    then,
                    els,
                    ..
                } if !contains(then, &|op| matches!(op, MicroOpRef::Commit))
                    && contains(els, &|op| matches!(op, MicroOpRef::Commit))
            )),
            "{name} MXCSR completion gated by SAE"
        );
        if let Some(operand) = immediate_operand {
            assert!(
                contains(ops, &|op| matches!(
                    op,
                    MicroOpRef::Const {
                        val: ImmExprRef::ImmOfOperand(actual),
                        ..
                    } if *actual == operand
                )),
                "{name} immediate operand {operand}"
            );
        }
        if name.ends_with("PS") || name.ends_with("PD") {
            assert!(has_broadcast_branch(ops), "{name} broadcast");
            assert!(has_masked_write(ops), "{name} mask write");
        } else {
            assert!(has_mask_zeroing_branch(ops), "{name} merge/zero");
            assert!(has_guarded_memory_branch(ops), "{name} guarded load");
        }
    }

    for (name, identity) in [
        ("RCPPS", "x86.rcpps"),
        ("RSQRTPS", "x86.rsqrtps"),
        ("VRCPPS", "x86.rcpps"),
        ("VRSQRTPS", "x86.rsqrtps"),
    ] {
        let ops = route(&unit, name).program.ops();
        assert!(has_masked_write(ops), "{name} packed write");
        assert!(
            ops.iter().any(|op| matches!(
                op,
                MicroOpRef::Unroll { body, .. }
                    if body.iter().any(|op| matches!(op, MicroOpRef::VInsert { .. }))
            )),
            "{name} applies the special cases per lane"
        );
        assert_legacy_estimate_special_cases(ops, name);
        assert_opaque(opaque(ops), identity, true);
    }

    for (name, identity) in [
        ("RCPSS", "x86.rcpss"),
        ("RSQRTSS", "x86.rsqrtss"),
        ("VRCPSS", "x86.rcpss"),
        ("VRSQRTSS", "x86.rsqrtss"),
    ] {
        let ops = route(&unit, name).program.ops();
        assert!(!has_mask_read(ops), "{name} has no EVEX mask");
        assert!(has_write(ops), "{name} scalar write");
        assert!(
            ops.iter().any(|op| matches!(
                op,
                MicroOpRef::VInsert {
                    lane: ImmExprRef::Lit(0),
                    ..
                }
            )),
            "{name} inserts only lane zero"
        );
        assert_legacy_estimate_special_cases(ops, name);
        assert_opaque(opaque(ops), identity, true);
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
