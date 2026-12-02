//! Request sequences derived independently from the PUC comparison helpers.
//! https://www.lua.org/source/5.3/lvm.c.html (LTnum/LEnum/luaV_tointeger)
//! https://www.lua.org/source/5.4/lvm.c.html (mixed helpers/luaV_flttointeger/EQI/orderI)
use super::scalar_replay_tests::{run, ExecutionPath};
use super::*;
fn bv(n: f64) -> BitVector {
    BitVector::from_u64(n.to_bits(), 64).unwrap()
}
fn compare(out: &mut Vec<FloatingPointRequest>, pred: FpCmp, a: f64, b: f64) {
    out.push(FloatingPointRequest::Compare {
        predicate: pred,
        left: bv(a),
        right: bv(b),
        bits: 64,
    });
}
pub(super) fn expected_requests(
    v: Version,
    code: Code,
    a: u128,
    b: u128,
) -> Vec<FloatingPointRequest> {
    let int_left = a >> 64 == 2;
    let i = if int_left {
        a as u64 as i64
    } else {
        b as u64 as i64
    };
    let f = f64::from_bits(if int_left { b as u64 } else { a as u64 });
    let mut out = vec![];
    let eq = code == Code::Eq;
    let le = code == Code::Le;
    if !eq {
        if v == Version::Lua53 && !int_left {
            compare(&mut out, FpCmp::Oeq, f, f);
            if f.is_nan() {
                return out;
            }
        }
        if (-9007199254740992..=9007199254740992).contains(&i) {
            out.push(FloatingPointRequest::FromInteger {
                value: BitVector::from_u64(i as u64, 64).unwrap(),
                to_bits: 64,
                signed: true,
                round: RoundMode::Dynamic,
            });
            if v == Version::Lua53 {
                compare(
                    &mut out,
                    if le == int_left {
                        FpCmp::Ole
                    } else {
                        FpCmp::Olt
                    },
                    i as f64,
                    f,
                );
            } else {
                let (l, r) = if int_left {
                    (i as f64, f)
                } else {
                    (f, i as f64)
                };
                compare(&mut out, if le { FpCmp::Ole } else { FpCmp::Olt }, l, r);
            }
            return out;
        }
        if v == Version::Lua53 {
            compare(&mut out, FpCmp::Oge, f, 9223372036854775808.0);
            if f >= 9223372036854775808.0 {
                return out;
            }
            let inclusive = le == int_left;
            compare(
                &mut out,
                if inclusive { FpCmp::Oge } else { FpCmp::Ogt },
                f,
                -9223372036854775808.0,
            );
            if !(if inclusive {
                f >= -9223372036854775808.0
            } else {
                f > -9223372036854775808.0
            }) {
                return out;
            }
            out.push(FloatingPointRequest::ToInteger {
                value: bv(f),
                to_bits: 64,
                signed: true,
                round: RoundMode::Zero,
            });
            return out;
        }
    }
    out.push(FloatingPointRequest::Unary {
        op: FpUnOp::Round(RoundMode::Dynamic),
        value: bv(f),
        bits: 64,
        round: RoundMode::Down,
    });
    let mut rounded = f.floor();
    compare(&mut out, FpCmp::Oeq, f, rounded);
    if f != rounded {
        if eq {
            return out;
        }
        if int_left != le {
            out.push(FloatingPointRequest::Binary {
                op: FpOp::Add,
                left: bv(rounded),
                right: bv(1.0),
                bits: 64,
                round: RoundMode::Dynamic,
            });
            rounded += 1.0;
        }
    }
    compare(&mut out, FpCmp::Oge, rounded, -9223372036854775808.0);
    if rounded >= -9223372036854775808.0 {
        compare(&mut out, FpCmp::Olt, rounded, 9223372036854775808.0);
        if rounded < 9223372036854775808.0 {
            out.push(FloatingPointRequest::ToInteger {
                value: bv(rounded),
                to_bits: 64,
                signed: true,
                round: RoundMode::Zero,
            });
            return out;
        }
    }
    if !eq {
        compare(
            &mut out,
            if int_left { FpCmp::Ogt } else { FpCmp::Olt },
            f,
            0.0,
        );
    }
    out
}

fn requests(e: &Environment) -> Vec<FloatingPointRequest> {
    e.events
        .iter()
        .map(|event| match event {
            ScalarEvent::Fp(request) => request.clone(),
            ScalarEvent::Store(_) => panic!("comparison wrote a frame slot"),
        })
        .collect()
}

fn check_paths(f: &LuaFunction, values: &[u128], expected: &[FloatingPointRequest], replay: bool) {
    let paths: &[ExecutionPath] = if replay {
        &[
            ExecutionPath::Direct,
            ExecutionPath::Rtl,
            ExecutionPath::Optimized,
        ]
    } else {
        &[ExecutionPath::Direct]
    };
    for refuse in 1..=expected.len() + 1 {
        let mut direct = None;
        for &path in paths {
            let mut e = Environment::new(values);
            e.reject_fp_at = Some(refuse);
            let result = run(f, &mut e, path);
            assert_eq!(
                result.is_err(),
                refuse <= expected.len(),
                "{path:?}, refusal {refuse}"
            );
            assert_eq!(
                requests(&e),
                expected[..refuse.min(expected.len())],
                "{path:?}, refusal {refuse}"
            );
            for (slot, value) in values.iter().enumerate() {
                assert_eq!(e.get(slot), *value);
            }
            assert!(e.runtime_calls.is_empty());
            let state = (
                result.as_ref().ok().copied(),
                result.as_ref().err().map(|r| format!("{:?}", r.completion)),
                e.state.register(LUA_COMPARE_TEMP).cloned(),
                e.state.register(LUA_COMPARE_ROUND).cloned(),
            );
            if let Some(expected) = &direct {
                assert_eq!(&state, expected, "{path:?}, refusal {refuse}");
            } else {
                direct = Some(state);
            }
        }
    }
}

#[test]
fn versioned_mixed_comparison_requests_short_circuit_and_stop_at_every_refusal() {
    for version in [Version::Lua53, Version::Lua54] {
        for code in [Code::Eq, Code::Lt, Code::Le] {
            let f = compare_function(version, code, true);
            for i in [
                i64::MIN,
                -9007199254740993,
                -9007199254740992,
                0,
                9007199254740992,
                9007199254740993,
                i64::MAX,
            ] {
                for n in [
                    -9223372036854775808.0,
                    -9007199254740992.0,
                    -2.5,
                    -0.0,
                    0.0,
                    f64::from_bits(1),
                    2.5,
                    9007199254740992.0,
                    9223372036854775808.0,
                    f64::NEG_INFINITY,
                    f64::INFINITY,
                    f64::NAN,
                    f64::from_bits(0x7ff0_0000_0000_0001),
                ] {
                    for int_left in [true, false] {
                        let (a, b) = if int_left {
                            (integer(i), float(n))
                        } else {
                            (float(n), integer(i))
                        };
                        let expected = expected_requests(version, code, a, b);
                        check_paths(&f, &[integer(33), a, b], &expected, false);
                    }
                }
            }
        }
    }
}

#[test]
fn mixed_comparison_selected_requests_and_failure_state_survive_rtl_and_optimization() {
    for version in [Version::Lua53, Version::Lua54] {
        for code in [Code::Eq, Code::Lt, Code::Le] {
            let f = compare_function(version, code, false);
            for (i, n) in [
                (0, -0.0),
                (3, 2.5),
                (9007199254740992, 9007199254740992.0),
                (9007199254740993, 2.5),
                (i64::MIN, -9223372036854775808.0),
                (i64::MAX, 9223372036854775808.0),
                (i64::MAX, f64::NEG_INFINITY),
                (i64::MAX, f64::INFINITY),
                (i64::MAX, f64::from_bits(0x7ff0_0000_0000_0001)),
            ] {
                for int_left in [true, false] {
                    let (a, b) = if int_left {
                        (integer(i), float(n))
                    } else {
                        (float(n), integer(i))
                    };
                    check_paths(
                        &f,
                        &[integer(33), a, b],
                        &expected_requests(version, code, a, b),
                        true,
                    );
                }
            }
        }
    }
}

#[test]
fn lua54_immediate_float_comparisons_keep_the_source_predicates_and_operand_order() {
    for code in [Code::Eqi, Code::Lti, Code::Lei, Code::Gti, Code::Gei] {
        let f = decode(
            Version::Lua54,
            &[
                word(Version::Lua54, code, &[1, 125, 0, 1]),
                word(Version::Lua54, Code::Jmp, &[0]),
                ret(Version::Lua54),
            ],
        );
        for n in [-2.5, -2.0, -0.0, 2.5, f64::INFINITY, f64::NAN] {
            let mut expected = vec![FloatingPointRequest::FromInteger {
                value: BitVector::from_u64((-2i64) as u64, 64).unwrap(),
                to_bits: 64,
                signed: true,
                round: RoundMode::Dynamic,
            }];
            let (pred, l, r) = match code {
                Code::Eqi => (FpCmp::Oeq, n, -2.0),
                Code::Lti => (FpCmp::Olt, n, -2.0),
                Code::Lei => (FpCmp::Ole, n, -2.0),
                Code::Gti => (FpCmp::Ogt, n, -2.0),
                _ => (FpCmp::Oge, n, -2.0),
            };
            compare(&mut expected, pred, l, r);
            check_paths(&f, &[integer(33), float(n)], &expected, true);
        }
    }
}

#[test]
fn mixed_comparison_temporaries_and_whole_function_graphs_are_declared() {
    for reg in [LUA_COMPARE_TEMP, LUA_COMPARE_ROUND] {
        let bank = LUA_MANIFEST.register_file.bank_of(reg.id).unwrap();
        assert_eq!(bank.role, RegisterRole::System);
        assert_eq!(bank.widths, &[reg.bits]);
    }
    for version in [Version::Lua53, Version::Lua54] {
        for code in [Code::Eq, Code::Lt, Code::Le] {
            let mut function = lift_decoded_function_cfg(
                compare_function(version, code, true),
                &ResourceLimits::STANDARD,
            )
            .unwrap()
            .outcome
            .function;
            function
                .optimize_function(
                    &LUA_MANIFEST,
                    &architectura::ir::FunctionOptimizeConfig::default(),
                )
                .unwrap();
            function.validate().unwrap();
        }
    }
}
