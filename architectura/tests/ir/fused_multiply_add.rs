//! FMA capture keeps fusion, all operands, and explicit rounding dependencies.
use architectura::ir::{
    FingerprintLimits, Fragment, Node, OptimizeConfig, RtlEmitter, SliceEdgeKinds, SliceRoot,
};
use architectura_core::{
    vm::RoundSrc, ControlEffect, IrEmitter, RegisterDesc, RegisterId, RoundMode,
};

const CTRL: RegisterId = RegisterId::system(70, 0);

fn capture(source: Option<RoundSrc>, round: RoundMode, addend: u64) -> Fragment {
    let mut e = RtlEmitter::new();
    e.reg(RegisterDesc::new(CTRL, 32));
    let a = e.imm(0x3f80_0001, 32);
    let b = e.imm(0x3f7f_fffe, 32);
    let c = e.imm(addend, 32);
    if let Some(source) = source {
        e.note_rounding_source(source);
    }
    let v = e.fp_fma_ex(a, b, c, 32, round);
    e.write_reg(RegisterDesc::physical(80, 0, 32), v);
    e.finish_legacy(ControlEffect::FallThrough)
}

#[test]
fn capture_and_optimized_replay_retain_fusion_and_named_rounding() {
    let mut f = capture(
        Some(RoundSrc::ControlReg(CTRL)),
        RoundMode::Dynamic,
        0xbf80_0000,
    );
    f.validate().unwrap();
    f.optimize(OptimizeConfig::default()).unwrap();
    let (source, control) = f
        .nodes
        .iter()
        .find_map(|n| match n {
            Node::FpFma {
                round_source,
                control,
                ..
            } => Some((*round_source, *control)),
            _ => None,
        })
        .unwrap();
    assert!(matches!(source, Some(RoundSrc::ControlReg(CTRL))));
    let (control, bits) = control.unwrap();
    assert_eq!(bits, 32);
    assert!(f.nodes.iter().any(
        |n| matches!(n,Node::ReadReg {dst,reg} if *dst==control && reg.id==CTRL && reg.bits==32)
    ));
    let output = f
        .nodes
        .iter()
        .find_map(|n| match n {
            Node::FpFma { dst, .. } => Some(*dst),
            _ => None,
        })
        .unwrap();
    let slice = f
        .backward_slice([SliceRoot::Value(output)], SliceEdgeKinds::VALUE)
        .unwrap();
    assert!(slice.values().contains(&control));
    assert!(!f
        .nodes
        .iter()
        .any(|n| matches!(n, Node::FpBinOp { .. } | Node::Intrinsic { .. })));
    let mut e = RtlEmitter::new();
    let control = f.replay(&mut e).unwrap();
    let replay = e.finish(control);
    replay.validate().unwrap();
    assert!(replay.nodes.iter().any(|n| matches!(
        n,
        Node::FpFma {
            round: RoundMode::Dynamic,
            round_source: Some(RoundSrc::ControlReg(CTRL)),
            control: Some((_, 32)),
            ..
        }
    )));
}

#[test]
fn control_writes_between_fmas_are_retained_and_plain_fma_has_no_stale_source() {
    let mut e = RtlEmitter::new();
    let ctrl = RegisterDesc::new(CTRL, 16);
    e.reg(ctrl);
    let a = e.imm(0x3f80_0001, 32);
    let b = e.imm(0x3f7f_fffe, 32);
    let c = e.imm(0xbf80_0000, 32);
    e.note_rounding_source(RoundSrc::ControlReg(CTRL));
    let first = e.fp_fma_ex(a, b, c, 32, RoundMode::Dynamic);
    e.write_reg(RegisterDesc::physical(80, 0, 32), first);
    let changed = e.imm(2, 16);
    e.write_reg(ctrl, changed);
    e.note_rounding_source(RoundSrc::ControlReg(CTRL));
    let second = e.fp_fma_ex(a, b, c, 32, RoundMode::Dynamic);
    e.write_reg(RegisterDesc::physical(81, 0, 32), second);
    e.note_rounding_source(RoundSrc::ControlReg(CTRL));
    let plain = e.fp_fma(a, b, c, 32);
    e.write_reg(RegisterDesc::physical(82, 0, 32), plain);
    let mut f = e.finish_legacy(ControlEffect::FallThrough);
    f.optimize(OptimizeConfig::default()).unwrap();
    f.validate().unwrap();
    let nodes: Vec<_> = f
        .nodes
        .iter()
        .filter(|n| matches!(n, Node::FpFma { .. }))
        .collect();
    assert_eq!(nodes.len(), 3);
    let controls: Vec<_> = nodes
        .iter()
        .filter_map(|n| match n {
            Node::FpFma { control, .. } => *control,
            _ => None,
        })
        .collect();
    assert_eq!(controls.len(), 2);
    assert_ne!(controls[0].0, controls[1].0);
    assert!(controls.iter().all(|(_, bits)| *bits == 16));
    assert!(matches!(
        nodes[2],
        Node::FpFma {
            round_source: None,
            control: None,
            ..
        }
    ));
}

#[test]
fn fma_operand_and_control_widths_are_checked() {
    let f = capture(
        Some(RoundSrc::ControlReg(CTRL)),
        RoundMode::Dynamic,
        0xbf80_0000,
    );
    let index = f
        .nodes
        .iter()
        .position(|n| matches!(n, Node::FpFma { .. }))
        .unwrap();
    for operand in 0..5 {
        let mut invalid = f.clone();
        let Node::FpFma {
            dst,
            a,
            b,
            c,
            control,
            ..
        } = &invalid.nodes[index]
        else {
            unreachable!()
        };
        let id = [*a, *b, *c, *dst, control.unwrap().0][operand];
        invalid.value_bits[id.0 as usize] = 8;
        assert!(invalid.validate().is_err(), "operand {operand}");
    }
}

#[test]
fn fingerprints_include_addend_rounding_mode_and_source() {
    let hash = |f: Fragment| {
        f.semantic_definition_fingerprint(FingerprintLimits::default())
            .unwrap()
    };
    let baseline = hash(capture(
        Some(RoundSrc::ControlReg(CTRL)),
        RoundMode::Dynamic,
        0xbf80_0000,
    ));
    for f in [
        capture(
            Some(RoundSrc::ControlReg(CTRL)),
            RoundMode::Dynamic,
            0x3f80_0000,
        ),
        capture(
            Some(RoundSrc::ControlReg(CTRL)),
            RoundMode::Down,
            0xbf80_0000,
        ),
        capture(None, RoundMode::Dynamic, 0xbf80_0000),
    ] {
        assert_ne!(baseline, hash(f));
    }
}

fn capture_status(source: Option<RoundSrc>, round: RoundMode, addend: u64) -> Fragment {
    let mut e = RtlEmitter::new();
    e.reg(RegisterDesc::new(CTRL, 32));
    let a = e.imm(0x3f80_0001, 32);
    let b = e.imm(0x3f7f_fffe, 32);
    let c = e.imm(addend, 32);
    if let Some(source) = source {
        e.note_rounding_source(source);
    }
    // Only status is live: dropping the unused float must retain its producer.
    let (_, status) = e.fp_fma_ex_status(a, b, c, 32, round);
    e.write_reg(RegisterDesc::physical(80, 0, 32), status);
    e.finish_legacy(ControlEffect::FallThrough)
}

#[test]
fn live_status_preserves_fusion_operands_control_and_both_replay_outputs() {
    let mut f = capture_status(
        Some(RoundSrc::ControlReg(CTRL)),
        RoundMode::Dynamic,
        0xbf80_0000,
    );
    f.optimize(OptimizeConfig::default()).unwrap();
    f.validate().unwrap();
    let n = f
        .nodes
        .iter()
        .find(|n| matches!(n, Node::FpFmaStatus { .. }))
        .unwrap();
    let Node::FpFmaStatus {
        dst,
        status,
        a,
        b,
        c,
        control,
        ..
    } = n
    else {
        unreachable!()
    };
    assert_ne!(dst, status);
    assert_eq!(n.outputs().as_slice(), &[*dst, *status]);
    let slice = f
        .backward_slice([SliceRoot::Value(*status)], SliceEdgeKinds::VALUE)
        .unwrap();
    for input in [*a, *b, *c, control.unwrap().0] {
        assert!(slice.values().contains(&input));
    }
    assert!(!f
        .nodes
        .iter()
        .any(|n| matches!(n, Node::Intrinsic { .. } | Node::FpBinOp { .. })));
    let mut e = RtlEmitter::new();
    let control = f.replay(&mut e).unwrap();
    let replay = e.finish(control);
    replay.validate().unwrap();
    assert!(replay.nodes.iter().any(|n| matches!(
        n,
        Node::FpFmaStatus {
            round: RoundMode::Dynamic,
            round_source: Some(RoundSrc::ControlReg(CTRL)),
            control: Some((_, 32)),
            ..
        }
    )));
    for index in 0..6 {
        let mut invalid = f.clone();
        let id = [
            *a,
            *b,
            *c,
            *dst,
            *status,
            match n {
                Node::FpFmaStatus { control, .. } => control.unwrap().0,
                _ => unreachable!(),
            },
        ][index];
        invalid.value_bits[id.0 as usize] = 8;
        assert!(invalid.validate().is_err(), "operand {index}");
    }
}

#[test]
fn status_control_versions_and_plain_dynamic_source_survive_optimization() {
    let mut e = RtlEmitter::new();
    let ctrl = RegisterDesc::new(CTRL, 32);
    e.reg(ctrl);
    let a = e.imm(0x3f80_0001, 32);
    let b = e.imm(0x3f80_0001, 32);
    let c = e.imm(0xbf80_0000, 32);
    for index in 0..2 {
        e.note_rounding_source(RoundSrc::ControlReg(CTRL));
        let (_, flags) = e.fp_fma_ex_status(a, b, c, 32, RoundMode::Dynamic);
        e.write_reg(RegisterDesc::physical(80 + index, 0, 32), flags);
        let changed = e.imm(1, 32);
        e.write_reg(ctrl, changed);
    }
    e.note_rounding_source(RoundSrc::ControlReg(CTRL));
    e.fp_fma_status(a, b, c, 32); // unbound dynamic evaluation remains observable
    let mut f = e.finish_legacy(ControlEffect::FallThrough);
    f.optimize(OptimizeConfig::default()).unwrap();
    let nodes: Vec<_> = f
        .nodes
        .iter()
        .filter(|n| matches!(n, Node::FpFmaStatus { .. }))
        .collect();
    assert_eq!(nodes.len(), 3);
    let control_of = |n: &Node| match n {
        Node::FpFmaStatus { control, .. } => *control,
        _ => unreachable!(),
    };
    assert_ne!(
        control_of(nodes[0]).unwrap().0,
        control_of(nodes[1]).unwrap().0
    );
    assert!(matches!(
        nodes[2],
        Node::FpFmaStatus {
            round_source: None,
            control: None,
            ..
        }
    ));
    let mut e = RtlEmitter::new();
    let control = f.replay(&mut e).unwrap();
    assert!(e.finish(control).nodes.iter().any(|n| matches!(
        n,
        Node::FpFmaStatus {
            round_source: None,
            control: None,
            ..
        }
    )));
}

#[test]
fn status_fingerprints_distinguish_addend_rounding_source_and_value_only_fma() {
    let hash = |f: Fragment| {
        f.semantic_definition_fingerprint(FingerprintLimits::default())
            .unwrap()
    };
    let baseline = hash(capture_status(
        Some(RoundSrc::ControlReg(CTRL)),
        RoundMode::Dynamic,
        0xbf80_0000,
    ));
    for f in [
        capture_status(
            Some(RoundSrc::ControlReg(CTRL)),
            RoundMode::Dynamic,
            0x3f80_0000,
        ),
        capture_status(
            Some(RoundSrc::ControlReg(CTRL)),
            RoundMode::Down,
            0xbf80_0000,
        ),
        capture_status(None, RoundMode::Dynamic, 0xbf80_0000),
        capture(
            Some(RoundSrc::ControlReg(CTRL)),
            RoundMode::Dynamic,
            0xbf80_0000,
        ),
    ] {
        assert_ne!(baseline, hash(f));
    }
}
