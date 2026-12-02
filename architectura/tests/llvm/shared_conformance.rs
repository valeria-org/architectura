//! Optional LLVM participation in the shared executable conformance corpus.

use architectura::ir::{
    BasicBlock, BlockId, BlockValue, CfgTarget, EventSite, ExceptionPriority, ExceptionalEdge,
    Fragment, Function, Node, RegisterSsaReplayError, RegisterSsaReplaySink, ReplayCapability,
    RtlEmitter, SsaTerminator, Terminator,
};
use architectura::llvm::LlvmEmitter;
use architectura::x86::{LONG64, X86_MANIFEST};
use architectura_core::{ControlGuard, ControlTransferKind, IrEmitter, RegisterDesc};
use archsem_conformance::{
    fixtures,
    hazards::{fixtures as hazard_fixtures, run_hazard, HazardContract, HazardFixture},
    run_fixture, Fixture,
};

fn decode_edge() -> architectura_core::MaterializedDecodeEdge {
    let current = architectura_core::DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        architectura_core::EnabledFeatures::empty(),
        architectura_core::NoDecodeState,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("shared conformance decode context");
    architectura_core::materialize_decode_edge(
        &current,
        &architectura_core::DecodeContextTransition::default(),
        architectura_core::DecodeTransitionIntent::Preserve,
        None,
        None,
        &X86_MANIFEST,
        &architectura_core::ResourceLimits::STANDARD,
    )
    .expect("shared conformance decode edge")
    .0
}

fn internal(block: BlockId) -> CfgTarget {
    CfgTarget::Block {
        block,
        context: decode_edge(),
    }
}

fn function_from_fragment(name: &str, fragment: Fragment) -> Function {
    let fault = fragment
        .nodes_with_ids()
        .find_map(|(event, node)| match node {
            Node::Fault { kind } | Node::TrapIf { kind, .. } => Some((event, *kind)),
            _ => None,
        });
    let branch_condition = if fragment.control.kind() == ControlTransferKind::Branch {
        let [taken, not_taken] = fragment
            .control
            .edges()
            .expect("branch control has edges")
            .successors()
        else {
            panic!("{name} branch must have exactly two successors")
        };
        match (taken.guard(), not_taken.guard()) {
            (ControlGuard::When(taken), ControlGuard::Unless(not_taken)) if taken == not_taken => {
                Some(*taken)
            }
            _ => panic!("{name} has a non-canonical branch guard pair"),
        }
    } else {
        None
    };

    let mut entry = BasicBlock::new(BlockId(0), 0x1000);
    entry.fragments.push(fragment);
    entry.terminator = if let Some(condition) = branch_condition {
        Terminator::Branch {
            condition: Some(BlockValue {
                fragment: 0,
                value: condition,
            }),
            taken: internal(BlockId(1)),
            fallthrough: internal(BlockId(2)),
        }
    } else {
        Terminator::Jump(internal(BlockId(0)))
    };
    if let Some((event, kind)) = fault {
        entry.exceptional_edges.push(ExceptionalEdge::fault(
            EventSite {
                block: BlockId(0),
                fragment: 0,
                event,
            },
            BlockId(3),
            kind,
            ExceptionPriority(0),
        ));
    }

    let mut function = Function::new(BlockId(0));
    assert!(function.insert_block(entry).is_none());
    if branch_condition.is_some() {
        for (id, address) in [(BlockId(1), 0x1020), (BlockId(2), 0x1030)] {
            let mut successor = BasicBlock::new(id, address);
            successor.terminator = Terminator::Jump(internal(id));
            assert!(function.insert_block(successor).is_none());
        }
    }
    if fault.is_some() {
        let mut exceptional = BasicBlock::new(BlockId(3), 0x1010);
        exceptional.terminator = Terminator::Jump(internal(BlockId(3)));
        assert!(function.insert_block(exceptional).is_none());
    }
    function
        .mark_complete()
        .unwrap_or_else(|error| panic!("{name} produced invalid shared CFG: {error}"));
    function
}

fn function_for(fixture: Fixture) -> Function {
    let mut rtl = RtlEmitter::new();
    let control = run_fixture(fixture, &mut rtl)
        .unwrap_or_else(|error| panic!("{} failed shared VM lift: {error}", fixture.name));
    function_from_fragment(fixture.name, rtl.finish(control))
}

fn function_for_hazard(fixture: HazardFixture) -> Function {
    let mut rtl = RtlEmitter::new();
    let control = run_hazard(fixture, &mut rtl)
        .unwrap_or_else(|error| panic!("{} failed hazard VM lift: {error}", fixture.name));
    function_from_fragment(fixture.name, rtl.finish(control))
}

fn unique_ir_line<'a>(ir: &'a str, needle: &str, context: &str) -> &'a str {
    let lines = ir
        .lines()
        .filter(|line| line.contains(needle))
        .collect::<Vec<_>>();
    assert_eq!(
        lines.len(),
        1,
        "{context}: expected one `{needle}` in:\n{ir}"
    );
    lines[0].trim()
}

fn llvm_definition<'a>(line: &'a str, context: &str) -> &'a str {
    line.split_once(" = ")
        .unwrap_or_else(|| panic!("{context} has no SSA definition: {line}"))
        .0
        .trim()
}

fn assert_llvm_hazard_contract(fixture: HazardFixture, ir: &str) {
    match fixture.contract {
        HazardContract::MaskedShift {
            width,
            raw_count,
            mask,
        } => {
            assert_eq!((width, raw_count, mask), (64, 65, 63));
            // LLVM's C builder is allowed to fold the constant mask/shift. Both
            // accepted shapes prove the raw 65 was reduced to one before SHL.
            if ir.contains(" = and i64 65, 63") {
                let masked = unique_ir_line(ir, " = and i64 65, 63", "masked count");
                let masked = llvm_definition(masked, "masked count");
                let shift = unique_ir_line(ir, " = shl i64 1, ", "masked shift");
                assert!(
                    shift.ends_with(masked),
                    "{} must shift by the AND result: {shift}",
                    fixture.name
                );
            } else {
                assert!(
                    ir.contains("store i64 2") || ir.contains("i64 2, ptr"),
                    "{} constant-folded result must be 1 << (65 & 63):\n{ir}",
                    fixture.name
                );
                assert!(!ir.contains("shl i64 1, 65"));
            }
        }
        HazardContract::CorrelatedChoices { observations, .. } => {
            assert_eq!(observations, 2);
            let choice = unique_ir_line(ir, "arch.choice = freeze i64 undef", "choice source");
            let choice = llvm_definition(choice, "choice source");
            assert_eq!(
                ir.matches("arch.choice = freeze i64 undef").count(),
                1,
                "{ir}"
            );
            let comparison = unique_ir_line(ir, " = icmp eq i64 ", "choice comparison");
            assert!(
                comparison.contains(&format!("i64 {choice}, {choice}")),
                "two observations must use the same frozen choice: {comparison}"
            );
        }
        HazardContract::UndefinedFlagChoice { flag } => {
            assert_eq!(flag, architectura_core::Flag::Carry);
            let choice = unique_ir_line(ir, "arch.choice = freeze i1 undef", "undefined carry");
            let choice = llvm_definition(choice, "undefined carry");
            let carry_store = unique_ir_line(
                ir,
                &format!("store i1 {choice}, ptr"),
                "undefined carry write",
            );
            let carry_slot = carry_store
                .split_once(", ptr ")
                .expect("carry store has a pointer operand")
                .1;
            let carry_load = unique_ir_line(
                ir,
                &format!("load i1, ptr {carry_slot}"),
                "undefined carry readback",
            );
            let carry_load = llvm_definition(carry_load, "undefined carry readback");
            let extension = unique_ir_line(ir, " = zext i1 ", "carry readback");
            assert!(
                extension.contains(&format!("zext i1 {carry_load} to i64")),
                "register-SSA readback must consume the produced choice: {extension}"
            );
        }
        HazardContract::SharedChoiceDataAndControl => {
            let choice = unique_ir_line(ir, "arch.choice = freeze i1 undef", "shared choice");
            let choice = llvm_definition(choice, "shared choice");
            let select = unique_ir_line(ir, " = select i1 ", "choice data select");
            assert!(
                select.contains(&format!("select i1 {choice}, i64 16, i64 32")),
                "choice must drive the data select: {select}"
            );
            let control_use = unique_ir_line(
                ir,
                &format!("store i1 {choice}, ptr"),
                "materialized choice control use",
            );
            assert!(
                control_use.starts_with(&format!("store i1 {choice}, ptr")),
                "the returned branch condition must be the same choice: {control_use}"
            );
        }
        HazardContract::FloatingPointStatus {
            value_bits,
            status_bits,
        } => {
            assert_eq!((value_bits, status_bits), (32, 32));
            let call = unique_ir_line(
                ir,
                "call { i32, i32 } @archsem.opaque.66702e6469762e726e65.v0.i32.i32.r32.r32",
                "rounded FP value/status call",
            );
            let packed = llvm_definition(call, "rounded FP value/status call");
            assert!(call.contains("(i32 1065353216, i32 0)"), "{call}");
            assert_eq!(
                ir.lines()
                    .filter(|line| line.contains("extractvalue { i32, i32 }"))
                    .count(),
                2,
                "FP invocation must expose exactly value and status:\n{ir}"
            );
            assert!(
                ir.lines().any(|line| {
                    line.contains("extractvalue { i32, i32 }")
                        && line.contains(packed)
                        && line.trim_end().ends_with(", 0")
                }),
                "FP value output must remain explicit:\n{ir}"
            );
            let status_line = ir
                .lines()
                .find(|line| {
                    line.contains("extractvalue { i32, i32 }")
                        && line.contains(packed)
                        && line.trim_end().ends_with(", 1")
                })
                .unwrap_or_else(|| panic!("FP status output must remain explicit:\n{ir}"));
            let status = llvm_definition(status_line.trim(), "FP status output");
            assert!(
                ir.lines()
                    .any(|line| line.contains(&format!("zext i32 {status} to i64"))),
                "architectural result must consume the explicit FP status:\n{ir}"
            );
        }
        HazardContract::FalseGuardSuppressesMemory => {
            assert_eq!(ir.matches("br i1 false").count(), 2, "{ir}");
            let store_access = ir
                .split("mem.store.cond.access:")
                .nth(1)
                .and_then(|suffix| suffix.split("mem.store.cond.cont:").next())
                .unwrap_or_else(|| panic!("guarded store access block missing:\n{ir}"));
            assert!(
                store_access.contains("store volatile i16 -16657"),
                "LLVM must retain the guarded 0xbeef store in the access block:\n{ir}"
            );
            let load_access = ir
                .split("mem.load.cond.access:")
                .nth(1)
                .and_then(|suffix| suffix.split("mem.load.cond.cont:").next())
                .unwrap_or_else(|| panic!("guarded load access block missing:\n{ir}"));
            assert!(load_access.contains("load volatile i16"), "{ir}");
            let false_value = unique_ir_line(ir, " = phi i16 ", "guarded load false value");
            assert!(
                false_value.contains("[ 0, %mem.store.cond.cont ]")
                    || false_value.contains("[ 0, %mem.load.cond"),
                "false load path must produce zero without memory: {false_value}"
            );
        }
        HazardContract::SequentiallyConsistentAtomic => {
            let atomic = unique_ir_line(ir, "atomicrmw volatile add", "SC atomic RMW");
            assert!(atomic.contains("i64 1 seq_cst"), "{atomic}");
            assert!(
                atomic.contains("i64 16384"),
                "atomic address must remain 0x4000: {atomic}"
            );
        }
        HazardContract::FaultBeforePartialDivision { .. }
        | HazardContract::CanonicalProgressiveFault => panic!(
            "{} requires exceptional replay and must take the capability boundary",
            fixture.name
        ),
        _ => panic!("{} has an unreviewed hazard contract", fixture.name),
    }
}

fn assert_llvm_hazard_rejection(fixture: HazardFixture, missing: &[ReplayCapability]) {
    match fixture.contract {
        HazardContract::FaultBeforePartialDivision { .. } => {
            assert_eq!(missing, [ReplayCapability::ExceptionalControl]);
        }
        HazardContract::CanonicalProgressiveFault => {
            for capability in [
                ReplayCapability::ExceptionalControl,
                ReplayCapability::ProgressiveExceptionalState,
                ReplayCapability::CanonicalPrefixProgress,
            ] {
                assert!(
                    missing.contains(&capability),
                    "{} must reject missing {capability:?}",
                    fixture.name
                );
            }
        }
        _ => panic!(
            "{} unexpectedly crossed an LLVM capability boundary: {missing:?}",
            fixture.name
        ),
    }
}

#[test]
fn shared_corpus_lowers_or_rejects_before_llvm_mutation() {
    let mut lowered = 0;
    let mut capability_boundaries = 0;

    for fixture in fixtures() {
        let function = function_for(fixture);
        let mut emitter = LlvmEmitter::new("archsem_shared", fixture.name)
            .expect("shared fixture names are valid LLVM names");
        let missing = function
            .replay_requirements()
            .unsupported_by(emitter.replay_capabilities());
        let before = emitter.to_string();
        let result = function.replay_register_ssa(&X86_MANIFEST, &mut emitter);

        if missing.is_empty() {
            result.unwrap_or_else(|error| {
                panic!("{} unexpectedly failed LLVM replay: {error}", fixture.name)
            });
            assert_ne!(
                emitter.to_string(),
                before,
                "{} emitted no LLVM",
                fixture.name
            );
            lowered += 1;
        } else {
            assert!(matches!(
                result,
                Err(RegisterSsaReplayError::UnsupportedCapabilities(actual)) if actual == missing
            ));
            assert_eq!(
                emitter.to_string(),
                before,
                "{} partially mutated LLVM before capability rejection",
                fixture.name
            );
            capability_boundaries += 1;
        }
    }

    assert!(
        lowered > 0,
        "shared corpus must exercise native LLVM lowering"
    );
    assert!(
        capability_boundaries > 0,
        "shared corpus must exercise LLVM capability preflight"
    );
}

#[test]
fn supported_semantic_hazards_have_llvm_contract_evidence() {
    let mut lowered = 0;

    for fixture in hazard_fixtures() {
        let function = function_for_hazard(fixture);
        let mut emitter = LlvmEmitter::new("archsem_hazards", fixture.name)
            .expect("hazard fixture names are valid LLVM names");
        let missing = function
            .replay_requirements()
            .unsupported_by(emitter.replay_capabilities());
        if !missing.is_empty() {
            continue;
        }
        let before = emitter.to_string();
        let control = run_hazard(fixture, &mut emitter)
            .unwrap_or_else(|error| panic!("{} failed direct LLVM lift: {error}", fixture.name));
        if matches!(fixture.contract, HazardContract::SharedChoiceDataAndControl) {
            let [taken, not_taken] = control
                .edges()
                .expect("shared choice returns branch edges")
                .successors()
            else {
                panic!("shared choice branch must have two successors")
            };
            let condition = match (taken.guard(), not_taken.guard()) {
                (ControlGuard::When(taken), ControlGuard::Unless(not_taken))
                    if taken == not_taken =>
                {
                    *taken
                }
                _ => panic!("shared choice branch must have one canonical condition"),
            };
            // Control is returned by the neutral API rather than emitted by
            // the backend. Give that returned value a deliberate IR use so the
            // textual structural check can prove data/control identity.
            emitter.write_reg(RegisterDesc::physical(0xffff_fffe, 0xfe, 1), condition);
        }
        emitter
            .emit_ssa_terminator(SsaTerminator::Unreachable)
            .unwrap_or_else(|error| {
                panic!("{} failed direct LLVM termination: {error}", fixture.name)
            });
        emitter
            .finish_function()
            .unwrap_or_else(|error| panic!("{} emitted invalid LLVM: {error}", fixture.name));
        let ir = emitter.to_string();
        assert_ne!(ir, before, "{} emitted no LLVM", fixture.name);
        assert_llvm_hazard_contract(fixture, &ir);
        lowered += 1;
    }

    assert_eq!(lowered, 7, "every supported hazard must be evidenced");
}

#[test]
fn unsupported_semantic_hazards_reject_before_llvm_mutation() {
    let mut capability_boundaries = 0;

    for fixture in hazard_fixtures() {
        let function = function_for_hazard(fixture);
        let mut emitter = LlvmEmitter::new("archsem_hazard_boundaries", fixture.name)
            .expect("hazard fixture names are valid LLVM names");
        let missing = function
            .replay_requirements()
            .unsupported_by(emitter.replay_capabilities());
        if missing.is_empty() {
            continue;
        }
        let before = emitter.to_string();
        let result = function.replay_register_ssa(&X86_MANIFEST, &mut emitter);

        assert_llvm_hazard_rejection(fixture, &missing);
        assert!(matches!(
            result,
            Err(RegisterSsaReplayError::UnsupportedCapabilities(actual)) if actual == missing
        ));
        assert_eq!(
            emitter.to_string(),
            before,
            "{} partially mutated LLVM before capability rejection",
            fixture.name
        );
        capability_boundaries += 1;
    }

    assert_eq!(
        capability_boundaries, 3,
        "every unsupported hazard must take preflight"
    );
}
