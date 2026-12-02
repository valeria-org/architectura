use architectura::ir::{
    FingerprintLimits, FpUnaryKind, Node, OptimizeConfig, RtlEmitter, SliceEdgeKinds, SliceRoot,
};
use architectura_core::{
    vm::RoundSrc, ControlEffect, FpCmp, FpUnOp, IrEmitter, RegisterDesc, RegisterId, RoundMode,
};

#[test]
fn unary_conversion_and_compare_roundtrip_keep_widths_rounding_signedness_and_status() {
    let mut e = RtlEmitter::new();
    let a = e.temp(32);
    let b = e.temp(64);
    for round in [
        RoundMode::Dynamic,
        RoundMode::Nearest,
        RoundMode::NearestAway,
        RoundMode::Zero,
        RoundMode::Up,
        RoundMode::Down,
        RoundMode::Odd,
    ] {
        for op in [
            FpUnOp::Sqrt,
            FpUnOp::Neg,
            FpUnOp::Abs,
            FpUnOp::Round(round),
            FpUnOp::Sin,
            FpUnOp::Cos,
            FpUnOp::Tan,
            FpUnOp::Exp2M1,
        ] {
            e.fp_unop(op, a, 32);
            e.fp_unop_ex(op, a, 32, round);
            e.fp_unop_ex_status(op, a, 32, round);
        }
        e.fp_convert(a, 32, 64);
        e.fp_convert_status(a, 32, 64);
        e.fp_convert_ex(a, 32, 64, round);
        e.fp_convert_ex_status(a, 32, 64, round);
        for signed in [false, true] {
            e.int_to_fp(a, 64, signed);
            e.int_to_fp_ex(a, 64, signed, round);
            e.int_to_fp_ex_status(a, 64, signed, round);
            e.fp_to_int(b, 32, signed);
            e.fp_to_int_ex(b, 32, signed, round);
            e.fp_to_int_ex_status(b, 32, signed, round);
        }
    }
    for pred in [
        FpCmp::Oeq,
        FpCmp::One,
        FpCmp::Olt,
        FpCmp::Ole,
        FpCmp::Ogt,
        FpCmp::Oge,
        FpCmp::Ord,
        FpCmp::Uno,
        FpCmp::Ueq,
        FpCmp::Une,
    ] {
        e.fp_compare(pred, b, b, 64);
        e.fp_compare_status(pred, b, b, 64);
    }
    let mut f = e.finish_legacy(ControlEffect::FallThrough);
    f.validate().unwrap();
    let counts = |f: &architectura::ir::Fragment| {
        f.nodes
            .iter()
            .filter(|n| matches!(n, Node::FpUnary { .. } | Node::FpCompare { .. }))
            .count()
    };
    let count = counts(&f);
    assert_eq!(count, 300);
    assert!(f
        .nodes
        .iter()
        .all(|n| !matches!(n, Node::Intrinsic { .. } | Node::IntrinsicMulti { .. })));
    let mut replay = RtlEmitter::new();
    let control = f.replay(&mut replay).unwrap();
    let replay = replay.finish(control);
    replay.validate().unwrap();
    let limits = FingerprintLimits::STANDARD;
    assert_eq!(
        f.canonical_definition_encoding(limits).unwrap(),
        replay.canonical_definition_encoding(limits).unwrap()
    );
    f.optimize(OptimizeConfig::default()).unwrap();
    // Requests are retained even with unused results, so evaluator refusal and
    // the order of status-bearing evaluations cannot disappear under DCE.
    assert_eq!(counts(&f), count);
}

#[test]
fn dynamic_unary_control_is_a_slice_dependency_and_survives_optimization() {
    let mut e = RtlEmitter::new();
    let reg = RegisterDesc::new(RegisterId::system(70, 0), 32);
    e.reg(reg);
    let input = e.temp(64);
    e.note_rounding_source(RoundSrc::ControlReg(reg.id));
    let result = e.int_to_fp_ex(input, 64, true, RoundMode::Dynamic);
    let mut f = e.finish_legacy(ControlEffect::FallThrough);
    f.optimize(OptimizeConfig::default()).unwrap();
    let control = f
        .nodes
        .iter()
        .find_map(|n| match n {
            Node::FpUnary {
                control: Some((value, 32)),
                round_source: Some(RoundSrc::ControlReg(id)),
                ..
            } if *id == reg.id => Some(*value),
            _ => None,
        })
        .unwrap();
    let slice = f
        .backward_slice([SliceRoot::Value(result)], SliceEdgeKinds::VALUE)
        .unwrap();
    assert!(slice.values().contains(&control));
    let mut e = RtlEmitter::new();
    let control = f.replay(&mut e).unwrap();
    let replay = e.finish(control);
    replay.validate().unwrap();
    assert!(replay.nodes.iter().any(|n| matches!(n, Node::FpUnary { round_source: Some(RoundSrc::ControlReg(id)), control: Some((_, 32)), .. } if *id == reg.id)));
}

#[test]
fn malformed_typed_fp_widths_are_rejected() {
    let mut e = RtlEmitter::new();
    let a = e.temp(64);
    e.fp_unop_ex_status(FpUnOp::Sqrt, a, 64, RoundMode::Nearest);
    e.fp_compare_status(FpCmp::Oeq, a, a, 64);
    let f = e.finish_legacy(ControlEffect::FallThrough);
    f.validate().unwrap();
    for field in 0..5 {
        let mut bad = f.clone();
        let unary = bad
            .nodes
            .iter_mut()
            .find(|n| matches!(n, Node::FpUnary { .. }))
            .unwrap();
        if let Node::FpUnary {
            from_bits,
            to_bits,
            status,
            ..
        } = unary
        {
            match field {
                0 => *from_bits = 32,
                1 => *to_bits = 32,
                2 => bad.value_bits[status.unwrap().0 as usize] = 16,
                _ => {}
            }
        }
        let comparison = bad
            .nodes
            .iter_mut()
            .find(|n| matches!(n, Node::FpCompare { .. }))
            .unwrap();
        if let Node::FpCompare { dst, bits, .. } = comparison {
            match field {
                3 => *bits = 32,
                4 => bad.value_bits[dst.0 as usize] = 64,
                _ => {}
            }
        }
        assert!(bad.validate().is_err(), "field {field}");
    }
}

#[test]
fn fingerprints_distinguish_unary_family_signedness_rounding_and_status() {
    let encoding = |kind, signed, round, status| {
        let mut e = RtlEmitter::new();
        let v = e.temp(64);
        match (kind, status) {
            (0, false) => {
                e.int_to_fp_ex(v, 64, signed, round);
            }
            (0, true) => {
                e.int_to_fp_ex_status(v, 64, signed, round);
            }
            (1, false) => {
                e.fp_to_int_ex(v, 64, signed, round);
            }
            (1, true) => {
                e.fp_to_int_ex_status(v, 64, signed, round);
            }
            _ => unreachable!(),
        }
        e.finish_legacy(ControlEffect::FallThrough)
            .canonical_definition_encoding(FingerprintLimits::STANDARD)
            .unwrap()
    };
    let base = encoding(0, true, RoundMode::Nearest, false);
    assert_ne!(base, encoding(1, true, RoundMode::Nearest, false));
    assert_ne!(base, encoding(0, false, RoundMode::Nearest, false));
    assert_ne!(base, encoding(0, true, RoundMode::Down, false));
    assert_ne!(base, encoding(0, true, RoundMode::Nearest, true));
    assert_ne!(
        FpUnaryKind::ToInteger { signed: true },
        FpUnaryKind::FromInteger { signed: true }
    );
}

#[test]
fn plain_status_conversion_retains_its_method_and_authored_rounding_source() {
    let mut e = RtlEmitter::new();
    let a = e.temp(32);
    e.note_rounding_source(RoundSrc::Static(RoundMode::Nearest));
    e.fp_convert_status(a, 32, 64);
    let f = e.finish_legacy(ControlEffect::FallThrough);
    let mut e = RtlEmitter::new();
    let control = f.replay(&mut e).unwrap();
    let replay = e.finish(control);
    replay.validate().unwrap();
    assert_eq!(
        f.canonical_definition_encoding(FingerprintLimits::STANDARD)
            .unwrap(),
        replay
            .canonical_definition_encoding(FingerprintLimits::STANDARD)
            .unwrap()
    );
}
#[test]
fn binary_status_roundtrips_every_operation_and_rounding_mode() {
    use architectura_core::FpOp;
    let mut e = RtlEmitter::new();
    let a = e.temp(32);
    let b = e.temp(32);
    for round in [
        RoundMode::Dynamic,
        RoundMode::Nearest,
        RoundMode::NearestAway,
        RoundMode::Zero,
        RoundMode::Up,
        RoundMode::Down,
        RoundMode::Odd,
    ] {
        for op in [
            FpOp::Add,
            FpOp::Sub,
            FpOp::Mul,
            FpOp::Div,
            FpOp::Min,
            FpOp::Max,
            FpOp::Rem,
            FpOp::MulX,
            FpOp::MinNm,
            FpOp::MaxNm,
        ] {
            e.note_rounding_source(RoundSrc::Static(round));
            e.fp_binop_ex(op, a, b, 32, round);
        }
    }
    let mut f = e.finish_legacy(ControlEffect::FallThrough);
    f.validate().unwrap();
    let mut e = RtlEmitter::new();
    let control = f.replay(&mut e).unwrap();
    let replay = e.finish(control);
    replay.validate().unwrap();
    assert_eq!(
        f.canonical_definition_encoding(FingerprintLimits::STANDARD)
            .unwrap(),
        replay
            .canonical_definition_encoding(FingerprintLimits::STANDARD)
            .unwrap()
    );
    f.optimize(OptimizeConfig::default()).unwrap();
    assert_eq!(
        f.nodes
            .iter()
            .filter(|n| matches!(n, Node::FpBinOpStatus { .. }))
            .count(),
        70
    );
}
#[test]
fn unused_binary_and_fma_requests_remain_ordered_for_refusal_and_status() {
    use architectura_core::FpOp;
    let mut e = RtlEmitter::new();
    let a = e.temp(64);
    e.fp_binop(FpOp::Div, a, a, 64);
    e.fp_binop_ex(FpOp::Add, a, a, 64, RoundMode::Nearest);
    e.fp_fma_ex(a, a, a, 64, RoundMode::Nearest);
    e.fp_fma_ex_status(a, a, a, 64, RoundMode::Nearest);
    let mut f = e.finish_legacy(ControlEffect::FallThrough);
    f.optimize(OptimizeConfig::default()).unwrap();
    let requests: Vec<_> = f
        .nodes
        .iter()
        .filter_map(|n| match n {
            Node::FpBinOp { .. } => Some("binary"),
            Node::FpBinOpStatus { .. } => Some("binary-status"),
            Node::FpFma { .. } => Some("fma"),
            Node::FpFmaStatus { .. } => Some("fma-status"),
            _ => None,
        })
        .collect();
    assert_eq!(requests, ["binary", "binary-status", "fma", "fma-status"]);
}
#[test]
fn binary_status_control_snapshot_is_live_and_width_checked() {
    use architectura_core::FpOp;
    let mut e = RtlEmitter::new();
    let ctrl = RegisterDesc::new(RegisterId::system(71, 0), 16);
    e.reg(ctrl);
    let a = e.temp(64);
    e.note_rounding_source(RoundSrc::ControlReg(ctrl.id));
    e.fp_binop_ex(FpOp::Add, a, a, 64, RoundMode::Dynamic);
    let mut f = e.finish_legacy(ControlEffect::FallThrough);
    f.optimize(OptimizeConfig::default()).unwrap();
    let (result, status, control) = f
        .nodes
        .iter()
        .find_map(|n| match n {
            Node::FpBinOpStatus {
                dst,
                status,
                control: Some((control, 16)),
                ..
            } => Some((*dst, *status, *control)),
            _ => None,
        })
        .unwrap();
    let slice = f
        .backward_slice([SliceRoot::Value(status)], SliceEdgeKinds::VALUE)
        .unwrap();
    assert!(slice.values().contains(&control));
    for (value, width) in [(result, 32), (status, 16), (control, 32)] {
        let mut bad = f.clone();
        bad.value_bits[value.0 as usize] = width;
        assert!(bad.validate().is_err());
    }
    let mut e = RtlEmitter::new();
    let control = f.replay(&mut e).unwrap();
    let replay = e.finish(control);
    replay.validate().unwrap();
    assert!(replay.nodes.iter().any(|n| matches!(n, Node::FpBinOpStatus { round_source: Some(RoundSrc::ControlReg(id)), control: Some((_, 16)), .. } if *id == ctrl.id)));
}
