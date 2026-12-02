use super::*;
const SENTINEL: u64 = 0x7ff8_0123_4567_89ab;
fn sentinel_power(_a: u64, _b: u64) -> Result<u64, EnvironmentError> {
    Ok(SENTINEL)
}

#[test]
fn power_numeric_dispatch_always_boxes_a_float_and_preserves_backend_bits() {
    for &v in Version::ALL {
        let f = operation(
            v,
            if v.is_luajit() {
                Code::LjPow
            } else {
                Code::Pow
            },
        );
        let mut pairs = vec![
            (float(2.0), float(3.0)),
            (float(-0.0), float(3.0)),
            (FLOAT_TAG | u128::from(0xfff0_0000_0000_0001u64), float(0.0)),
        ];
        if matches!(v, Version::Lua53 | Version::Lua54) {
            pairs.extend([
                (integer(2), integer(3)),
                (integer(2), float(3.0)),
                (float(2.0), integer(3)),
            ]);
            pairs.push((integer(i64::MAX), integer(2)));
        }
        for (a, b) in pairs {
            let mut e = Environment::new(&[integer(91), a, b]);
            e.power = Some(sentinel_power);
            run_operation(&f, &mut e);
            let a_bits = if a == integer(i64::MAX) {
                9223372036854775808.0f64.to_bits()
            } else if a >> 64 == 2 {
                2.0f64.to_bits()
            } else {
                a as u64
            };
            let b_bits = if b >> 64 == 2 {
                if b == integer(2) {
                    2.0f64.to_bits()
                } else {
                    3.0f64.to_bits()
                }
            } else {
                b as u64
            };
            if v == Version::Lua54 && b_bits == 2.0f64.to_bits() {
                let base = f64::from_bits(a_bits);
                assert_eq!(e.get(0), float(base * base));
                assert!(e.power_calls.is_empty());
            } else {
                assert_eq!(e.get(0), FLOAT_TAG | u128::from(SENTINEL));
                assert_eq!(e.power_calls, [(a_bits, b_bits)]);
            }
            assert!(e.runtime_calls.is_empty());
            assert_eq!(
                e.integer_fp_calls,
                usize::from(a >> 64 == 2) + usize::from(b >> 64 == 2)
            );
        }
    }
}

#[test]
fn narrow_power_uses_binary32_and_integral_chunks_use_target_binding() {
    for (width, integral) in [(4, 0), (4, 1), (8, 1)] {
        let mut bytes = vec![27, b'L', b'u', b'a', 0x51, 0, 1, 4, 8, 4, width, integral];
        bytes.extend(0u64.to_le_bytes()); // absent source name
        bytes.extend([0u8; 8]); // line range
        bytes.extend([0, 0, 0, 3]); // captures, parameters, vararg flags, frame size
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(word(Version::Lua51, Code::Pow, &[0, 1, 2]).to_le_bytes());
        bytes.extend(word(Version::Lua51, Code::Return, &[0, 1, 0]).to_le_bytes());
        bytes.extend([0u8; 20]); // constants, children, line info, locals, upvalue names
        let m = LuaModule::parse(&bytes).unwrap();
        let f = m.decode_function(m.root_index()).unwrap();
        if integral == 0 {
            assert!(f
                .instructions()
                .iter()
                .any(|i| i.route() == LuaRoute::Float32(scalar::ScalarOp::Pow)));
        } else {
            assert_eq!(f.instructions()[0].route(), LuaRoute::NumericGuard);
            assert!(f
                .instructions()
                .iter()
                .any(|i| i.route() == LuaRoute::ArithmeticCoerce));
        }
        assert!(!f.instructions().iter().any(|i| matches!(
            i.route(),
            LuaRoute::Float(scalar::ScalarOp::Pow) | LuaRoute::Mixed(scalar::ScalarOp::Pow)
        )));
    }
}

#[test]
fn power_nonnumeric_inputs_select_method_or_coercion_fallback_without_writes() {
    for &v in Version::ALL {
        let f = operation(
            v,
            if v.is_luajit() {
                Code::LjPow
            } else {
                Code::Pow
            },
        );
        for value in [0, FALSE_VALUE, TRUE_VALUE, 4u128 << 64 | 7] {
            for reverse in [false, true] {
                let (a, b) = if reverse {
                    (float(3.0), value)
                } else {
                    (value, float(3.0))
                };
                let mut e = Environment::new(&[integer(91), a, b]);
                e.power = Some(sentinel_power);
                let pc = scalar_endpoint(&f, &mut e);
                assert_eq!(
                    f.instruction_at(pc).unwrap().route(),
                    if value >> 64 == 4 && v != Version::Lua54 {
                        LuaRoute::ArithmeticCoerce
                    } else {
                        LuaRoute::ArithmeticMethod
                    }
                );
                assert!(e.power_calls.is_empty());
                assert_eq!(e.get(0), integer(91));
            }
        }
    }
}

#[test]
fn power_constant_forms_resolve_numeric_pools_in_the_original_operand_order() {
    for source in [
        include_bytes!("../fixtures/numbers51.luac").as_slice(),
        include_bytes!("../fixtures/numbers52.luac").as_slice(),
        include_bytes!("../fixtures/numbers53.luac").as_slice(),
        include_bytes!("../fixtures/numbers54.luac").as_slice(),
    ] {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let root = m.root_index();
        let p = &m.prototypes()[root];
        let k = m
            .constants(root)
            .unwrap()
            .values
            .iter()
            .position(|c| {
                *c == LuaConstant::Number {
                    bits: 1.25f64.to_bits(),
                    width: 64,
                }
            })
            .unwrap();
        for constant_left in [false, true] {
            if v == Version::Lua54 && constant_left {
                continue;
            }
            let code = if v == Version::Lua54 {
                Code::Powk
            } else {
                Code::Pow
            };
            let fields = if v == Version::Lua54 {
                vec![0, 1, k as i64, 0]
            } else if constant_left {
                vec![0, k as i64 + 256, 1]
            } else {
                vec![0, 1, k as i64 + 256]
            };
            let mut bytes = source.to_vec();
            let at = p.code_offset() + 4 * usize::from(v == Version::Lua54 && p.is_vararg);
            bytes[at..at + 4].copy_from_slice(&word(v, code, &fields).to_le_bytes());
            if v == Version::Lua54 {
                bytes[at + 4..at + 8]
                    .copy_from_slice(&encoding::companion(code, 1, k as i64).to_le_bytes());
            }
            let m = LuaModule::parse(&bytes).unwrap();
            let f = m.decode_function(root).unwrap();
            let mut e = Environment::new(&[integer(91), float(2.0)]);
            e.power = Some(sentinel_power);
            run_operation(&f, &mut e);
            let expected = if constant_left {
                (1.25f64.to_bits(), 2.0f64.to_bits())
            } else {
                (2.0f64.to_bits(), 1.25f64.to_bits())
            };
            assert_eq!(e.power_calls, [expected]);
            assert_eq!(e.get(0), FLOAT_TAG | u128::from(SENTINEL));
        }
    }
}

#[test]
fn lua54_exponent_two_squares_without_entering_the_power_library() {
    use super::scalar_replay_tests::{run as run_path, ExecutionPath};
    let f = operation(Version::Lua54, Code::Pow);
    for path in [
        ExecutionPath::Direct,
        ExecutionPath::Rtl,
        ExecutionPath::Optimized,
    ] {
        let mut e = Environment::new(&[integer(91), float(-3.5), float(2.0)]);
        e.power = Some(|_, _| {
            Err(EnvironmentError::unsupported(
                "test power",
                "must be bypassed",
            ))
        });
        let result = run_path(&f, &mut e, path);
        assert!(
            result.is_ok(),
            "{path:?}: {:?}",
            result.err().map(|r| r.completion)
        );
        assert_eq!(e.get(0), float(12.25));
        assert!(e.power_calls.is_empty());
    }
}
#[test]
fn lua54_power_selects_exactly_one_path_and_preserves_failure_prefixes_in_replay() {
    use super::scalar_replay_tests::{run as run_path, ExecutionPath};
    let f = operation(Version::Lua54, Code::Pow);
    for (a, b) in [
        (float(-3.5), float(2.0)),
        (integer(7), float(2.0)),
        (float(-3.5), integer(2)),
        (integer(7), integer(2)),
        (float(-3.5), float(3.0)),
        (float(1.0), float(f64::NAN)),
    ] {
        let mut expected = Environment::new(&[integer(91), a, b]);
        expected.power = Some(sentinel_power);
        run_path(&f, &mut expected, ExecutionPath::Direct).unwrap();
        let square = matches!(b, n if n == float(2.0) || n == integer(2));
        let casts = usize::from(a >> 64 == 2) + usize::from(b >> 64 == 2);
        assert_eq!(expected.fp_calls, casts + 1 + usize::from(square));
        assert_eq!(expected.power_calls.len(), usize::from(!square));
        assert!(
            matches!(&expected.events[casts], ScalarEvent::Fp(FloatingPointRequest::Compare { predicate:FpCmp::Oeq, right, .. }) if right.low_u64() == 2.0f64.to_bits())
        );
        if square {
            assert!(
                matches!(&expected.events[casts+1], ScalarEvent::Fp(FloatingPointRequest::Binary { op:FpOp::Mul, left, right, .. }) if left == right)
            );
        }
        for refuse in 1..=expected.fp_calls + 1 {
            for path in [
                ExecutionPath::Direct,
                ExecutionPath::Rtl,
                ExecutionPath::Optimized,
            ] {
                let mut e = Environment::new(&[integer(91), a, b]);
                e.power = Some(sentinel_power);
                e.reject_fp_at = Some(refuse);
                let result = run_path(&f, &mut e, path);
                assert_eq!(
                    result.is_err(),
                    refuse <= expected.fp_calls,
                    "{path:?} refuse {refuse}"
                );
                assert_eq!(e.fp_calls, refuse.min(expected.fp_calls));
                if result.is_err() {
                    assert_eq!(e.get(0), integer(91));
                    assert!(e.power_calls.is_empty());
                } else {
                    assert_eq!(e.get(0), expected.get(0));
                    assert_eq!(e.power_calls, expected.power_calls);
                }
                assert_eq!(
                    e.events,
                    expected.events[..if refuse <= expected.fp_calls {
                        refuse
                    } else {
                        expected.events.len()
                    }]
                );
                assert_eq!(e.get(1), a);
                assert_eq!(e.get(2), b);
            }
        }
        for path in [
            ExecutionPath::Direct,
            ExecutionPath::Rtl,
            ExecutionPath::Optimized,
        ] {
            let mut e = Environment::new(&[integer(91), a, b]);
            e.power = Some(sentinel_power);
            e.reject_store_at = Some(0x2000);
            assert!(run_path(&f, &mut e, path).is_err());
            assert_eq!(e.get(0), integer(91));
            assert_eq!(e.fp_calls, expected.fp_calls);
            assert_eq!(e.power_calls, expected.power_calls);
            assert_eq!(
                e.state.register(LUA_POWER_TEMP),
                expected.state.register(LUA_POWER_TEMP)
            );
        }
    }
}
#[test]
fn earlier_power_dialects_keep_the_library_call_for_exponent_two() {
    for &v in Version::ALL.iter().filter(|&&v| v != Version::Lua54) {
        let f = operation(
            v,
            if v.is_luajit() {
                Code::LjPow
            } else {
                Code::Pow
            },
        );
        let mut e = Environment::new(&[integer(91), float(3.5), float(2.0)]);
        e.power = Some(sentinel_power);
        e.reject_fp_at = Some(1);
        run_operation(&f, &mut e);
        assert_eq!(e.get(0), FLOAT_TAG | u128::from(SENTINEL));
        assert_eq!(e.fp_calls, 0);
        assert_eq!(e.power_calls, [(3.5f64.to_bits(), 2.0f64.to_bits())]);
    }
}
#[test]
fn lua54_constant_exponents_square_with_float_or_integer_constant_tags() {
    let source = include_bytes!("../fixtures/numbers54.luac");
    let m = LuaModule::parse(source).unwrap();
    let root = m.root_index();
    let index = m
        .constants(root)
        .unwrap()
        .values
        .iter()
        .position(|v| {
            *v == LuaConstant::Number {
                bits: 1.25f64.to_bits(),
                width: 64,
            }
        })
        .unwrap();
    let constant = source
        .windows(8)
        .position(|v| v == 1.25f64.to_le_bytes())
        .unwrap();
    for integer_tag in [false, true] {
        let mut bytes = source.to_vec();
        if integer_tag {
            bytes[constant - 1] = 3;
            bytes[constant..constant + 8].copy_from_slice(&2i64.to_le_bytes());
        } else {
            bytes[constant..constant + 8].copy_from_slice(&2.0f64.to_le_bytes());
        }
        let base = m.prototypes()[root].code_offset() + 4;
        bytes[base..base + 4].copy_from_slice(
            &word(Version::Lua54, Code::Powk, &[0, 1, index as i64, 0]).to_le_bytes(),
        );
        bytes[base + 4..base + 8]
            .copy_from_slice(&encoding::companion(Code::Powk, 1, index as i64).to_le_bytes());
        let module = LuaModule::parse(&bytes).unwrap();
        let f = module.decode_function(root).unwrap();
        let mut e = Environment::new(&[integer(91), float(-3.5)]);
        e.power = Some(sentinel_power);
        run_operation(&f, &mut e);
        assert_eq!(e.get(0), float(12.25));
        assert!(e.power_calls.is_empty());
        assert_eq!(e.integer_fp_calls, usize::from(integer_tag));
    }
}
#[test]
fn power_helper_temporary_and_function_graph_are_declared_and_optimizable() {
    let bank = LUA_MANIFEST
        .register_file
        .bank_of(LUA_POWER_TEMP.id)
        .unwrap();
    assert_eq!(bank.name, "scalar-temporary");
    assert_eq!(bank.widths, &[128]);
    assert_eq!(bank.role, RegisterRole::System);
    assert_ne!(LUA_POWER_TEMP.id, LUA_MOD_TEMP.id);
    let f = operation(Version::Lua54, Code::Pow);
    let mut function = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD)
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
#[test]
fn lua54_squares_match_native_bits_across_exponents_and_integer_tags() {
    let f = operation(Version::Lua54, Code::Pow);
    let mut exponents = [false; 2047];
    let mut count = 0;
    for row in include_str!("../fixtures/power-square54.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let fields: Vec<_> = row.split('\t').collect();
        assert_eq!(fields.len(), 3);
        let number = |s: &str| {
            if let Some(value) = s.strip_prefix("i:") {
                integer(value.parse().unwrap())
            } else {
                FLOAT_TAG
                    | u128::from(u64::from_str_radix(s.strip_prefix("f:").unwrap(), 16).unwrap())
            }
        };
        let a = number(fields[0]);
        let b = number(fields[1]);
        assert!(b == integer(2) || b == float(2.0));
        if a >> 64 == 3 {
            let exponent = (a as u64 >> 52 & 0x7ff) as usize;
            if exponent < exponents.len() {
                exponents[exponent] = true;
            }
        }
        let mut e = Environment::new(&[integer(91), a, b]);
        run_operation(&f, &mut e);
        let expected = f64::from_bits(u64::from_str_radix(fields[2], 16).unwrap());
        assert_double(e.get(0), expected);
        assert!(e.power_calls.is_empty(), "{row}");
        assert_eq!(
            e.fp_calls,
            2 + usize::from(a >> 64 == 2) + usize::from(b >> 64 == 2)
        );
        count += 1;
    }
    assert_eq!(count, 8234);
    assert!(exponents.into_iter().all(|seen| seen));
}
#[test]
fn lua54_square_destination_aliases_commit_only_after_the_selected_fp_work() {
    use super::scalar_replay_tests::{run as run_path, ExecutionPath};
    for destination in [1, 2] {
        let f = decode(
            Version::Lua54,
            &[
                word(Version::Lua54, Code::Pow, &[destination, 1, 2, 0]),
                encoding::companion(Code::Pow, 1, 2),
                ret(Version::Lua54),
            ],
        );
        for path in [
            ExecutionPath::Direct,
            ExecutionPath::Rtl,
            ExecutionPath::Optimized,
        ] {
            for deny in [false, true] {
                let mut e = Environment::new(&[integer(91), float(-3.5), float(2.0)]);
                if deny {
                    e.reject_store_at = Some(0x2000 + destination as u64 * 16);
                }
                let result = run_path(&f, &mut e, path);
                assert_eq!(result.is_err(), deny);
                assert_eq!(e.fp_calls, 2);
                assert!(e.power_calls.is_empty());
                assert_eq!(e.get(0), integer(91));
                for slot in [1, 2] {
                    assert_eq!(
                        e.get(slot),
                        if !deny && slot == destination as usize {
                            float(12.25)
                        } else if slot == 1 {
                            float(-3.5)
                        } else {
                            float(2.0)
                        }
                    );
                }
            }
        }
    }
}
#[test]
fn lua54_non_square_library_failures_do_not_evaluate_a_square_or_publish() {
    use super::scalar_replay_tests::{run as run_path, ExecutionPath};
    let f = operation(Version::Lua54, Code::Pow);
    for path in [
        ExecutionPath::Direct,
        ExecutionPath::Rtl,
        ExecutionPath::Optimized,
    ] {
        let mut e = Environment::new(&[integer(91), float(-3.5), float(3.0)]);
        e.power = Some(|_, _| Err(EnvironmentError::failure("test power", "not available")));
        let report = run_path(&f, &mut e, path).unwrap_err();
        assert!(format!("{:?}", report.completion).contains("not available"));
        assert_eq!(e.get(0), integer(91));
        assert_eq!(e.fp_calls, 1);
        assert_eq!(e.power_calls, [((-3.5f64).to_bits(), 3.0f64.to_bits())]);
        assert_eq!(e.events.len(), 1);
        assert!(matches!(
            e.events[0],
            ScalarEvent::Fp(FloatingPointRequest::Compare {
                predicate: FpCmp::Oeq,
                ..
            })
        ));
    }
}
