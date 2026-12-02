use super::*;
use architectura::lua::loops::LoopRoute;

fn loop_function(version: Version) -> LuaFunction {
    let (prep, step, mov) = if version.is_luajit() {
        (
            word(version, Code::LjFori, &[0, 2]),
            word(version, Code::LjForl, &[0, -2]),
            word(version, Code::LjMov, &[4, 3]),
        )
    } else if version == Version::Lua54 {
        (
            word(version, Code::Forprep, &[0, 1]),
            word(version, Code::Forloop, &[0, 2]),
            word(version, Code::Move, &[4, 3, 0]),
        )
    } else {
        (
            word(version, Code::Forprep, &[0, 1]),
            word(version, Code::Forloop, &[0, -2]),
            word(version, Code::Move, &[4, 3, 0]),
        )
    };
    decode(version, &[prep, mov, step, ret(version)])
}

fn binary32_loop_function(version: Version) -> LuaFunction {
    binary32_function_with_frame(
        version,
        &[
            word(version, Code::Forprep, &[0, 1]),
            word(version, Code::Move, &[4, 3, 0]),
            word(version, Code::Forloop, &[0, -2]),
            ret(version),
        ],
        &[],
        5,
    )
}

fn modern_narrow_integer_loop_function(version: Version) -> LuaFunction {
    modern_narrow_integer_function_with_frame(
        version,
        &[
            word(version, Code::Forprep, &[0, 1]),
            word(version, Code::Move, &[4, 3, 0]),
            word(
                version,
                Code::Forloop,
                &[0, if version == Version::Lua54 { 2 } else { -2 }],
            ),
            ret(version),
        ],
        None,
        5,
    )
}

#[test]
fn modern_narrow_integer_loops_prepare_iterate_and_keep_float_loops_direct() {
    for version in [Version::Lua53, Version::Lua54] {
        let function = modern_narrow_integer_loop_function(version);
        let routes: &[LoopRoute] = if version == Version::Lua54 {
            &[
                LoopRoute::IntPrep54Narrow,
                LoopRoute::IntPrep54NarrowCommit,
                LoopRoute::IntStep54Narrow,
                LoopRoute::IntStep54NarrowCommit,
            ]
        } else {
            &[
                LoopRoute::IntPrep53Narrow,
                LoopRoute::IntStep53Narrow,
                LoopRoute::IntStep53NarrowCommit,
            ]
        };
        for &route in routes {
            assert!(function
                .instructions()
                .iter()
                .any(|i| i.route() == LuaRoute::Loop(route)));
        }
        for (init, limit, step, expected) in [
            (1, 4, 1, vec![1, 2, 3, 4]),
            (4, 1, -1, vec![4, 3, 2, 1]),
            (1, 4, 2, vec![1, 3]),
            (5, 4, 1, vec![]),
        ] {
            let mut env =
                Environment::new(&[integer(init), integer(limit), integer(step), integer(99)]);
            assert_eq!(
                walk(&function, &mut env, 10),
                expected.into_iter().map(integer).collect::<Vec<_>>(),
                "{version:?} {init} {limit} {step}"
            );
            assert_eq!(env.fp_calls, 0);
            assert!(env.runtime_calls.is_empty());
        }
        let mut env = Environment::new(&[float(1.0), float(3.0), float(1.0), float(99.0)]);
        assert_eq!(
            walk(&function, &mut env, 10),
            [1.0, 2.0, 3.0].into_iter().map(float).collect::<Vec<_>>()
        );
        assert!(env.runtime_calls.is_empty());

        for (initial, limit, step, expected) in [
            (1, 3.75, 1, vec![1, 2, 3]),
            (3, 0.25, -1, vec![3, 2, 1]),
            (1, f64::NEG_INFINITY, 1, vec![]),
        ] {
            let mut env =
                Environment::new(&[integer(initial), float(limit), integer(step), integer(99)]);
            assert_eq!(
                walk(&function, &mut env, 10),
                expected.into_iter().map(integer).collect::<Vec<_>>(),
                "{version:?} {initial} {limit} {step}"
            );
            assert!(env.runtime_calls.is_empty());
        }
        for (initial, source, step) in [
            (i64::from(i32::MAX), f64::INFINITY, 1),
            (i64::from(i32::MIN), f64::NEG_INFINITY, -1),
        ] {
            let mut env =
                Environment::new(&[integer(initial), float(source), integer(step), integer(99)]);
            let at = transition(&function, function.code_base(), &mut env);
            assert_eq!(
                env.get(1),
                if version == Version::Lua53 {
                    integer(initial)
                } else {
                    integer(0)
                }
            );
            assert_eq!(
                at,
                if version == Version::Lua53 {
                    function.code_base() + 8
                } else {
                    function.code_base() + 4
                }
            );
            assert!(env.runtime_calls.is_empty());
        }
    }
}

#[test]
fn modern_narrow_integer_mixed_float_loops_cover_all_direct_conversion_masks() {
    for version in [Version::Lua53, Version::Lua54] {
        let function = modern_narrow_integer_loop_function(version);
        for (values, expected) in [
            (
                [integer(1), float(3.5), float(0.5)],
                vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            ),
            (
                [float(1.5), integer(3), float(0.5)],
                vec![1.5, 2.0, 2.5, 3.0],
            ),
            (
                [integer(1), integer(3), float(0.5)],
                vec![1.0, 1.5, 2.0, 2.5, 3.0],
            ),
            ([float(1.5), float(3.5), integer(1)], vec![1.5, 2.5, 3.5]),
            ([float(1.5), integer(3), integer(1)], vec![1.5, 2.5]),
        ] {
            let mut env = Environment::new(&values);
            assert_eq!(
                walk(&function, &mut env, 12),
                expected.into_iter().map(float).collect::<Vec<_>>(),
                "{version:?} {values:?}"
            );
            assert!(env.runtime_calls.is_empty());
        }
    }
}

#[test]
fn modern_narrow_integer_loop_overflow_and_unsigned_count_follow_chunk_width() {
    let function = modern_narrow_integer_loop_function(Version::Lua53);
    let base = function.code_base();
    let mut env = Environment::new(&[
        integer(i64::from(i32::MAX)),
        integer(i64::from(i32::MAX)),
        integer(1),
        integer(99),
    ]);
    assert_eq!(transition(&function, base + 8, &mut env), base + 4);
    assert_eq!(env.get(0), integer(i64::from(i32::MIN)));
    assert_eq!(env.get(3), integer(i64::from(i32::MIN)));

    let function = modern_narrow_integer_loop_function(Version::Lua54);
    let base = function.code_base();
    let mut env = Environment::new(&[
        integer(i64::from(i32::MIN)),
        integer(i64::from(i32::MAX)),
        integer(1),
        integer(99),
    ]);
    assert_eq!(transition(&function, base, &mut env), base + 4);
    assert_eq!(env.get(1), integer(-1)); // 0xffff_ffff as lua_Integer
    assert_eq!(env.get(3), integer(i64::from(i32::MIN)));
    assert_eq!(transition(&function, base + 8, &mut env), base + 4);
    assert_eq!(env.get(0), integer(i64::from(i32::MIN) + 1));
    assert_eq!(env.get(1), integer(-2));
    assert!(env.runtime_calls.is_empty());
}

#[test]
fn puc_binary32_numeric_loops_use_narrow_prepare_and_step_rows() {
    for version in [Version::Lua51, Version::Lua52] {
        let function = binary32_loop_function(version);
        assert!(function
            .instructions()
            .iter()
            .any(|i| i.route() == LuaRoute::Loop(LoopRoute::LegacyPrep32)));
        assert!(function
            .instructions()
            .iter()
            .any(|i| i.route() == LuaRoute::Loop(LoopRoute::FloatStep32)));
        let base = function.code_base();
        for (start, limit, step, expected) in [
            (1.0, 4.0, 1.0, vec![1.0, 2.0, 3.0, 4.0]),
            (4.0, 1.0, -1.0, vec![4.0, 3.0, 2.0, 1.0]),
            (5.0, 4.0, 1.0, vec![]),
        ] {
            let mut env = Environment::new(&[float(start), float(limit), float(step), float(99.0)]);
            let mut at = base;
            let mut values = Vec::new();
            for _ in 0..32 {
                if at == base + 12 {
                    break;
                }
                if at == base + 4 {
                    values.push(env.get(3));
                }
                at = transition(&function, at, &mut env);
            }
            assert_eq!(at, base + 12, "{version:?} {start} {limit} {step}");
            assert_eq!(values, expected.into_iter().map(float).collect::<Vec<_>>());
            assert!(env.runtime_calls.is_empty());
        }

        let mut env = Environment::new(&[
            float(16_777_216.0),
            float(16_777_216.0),
            float(1.0),
            float(99.0),
        ]);
        assert_eq!(transition(&function, base, &mut env), base + 8);
        assert_eq!(transition(&function, base + 8, &mut env), base + 4);
        assert_eq!(env.get(0), float(16_777_216.0));
        assert_eq!(transition(&function, base + 4, &mut env), base + 8);
        assert_eq!(transition(&function, base + 8, &mut env), base + 4);
        assert_eq!(env.get(0), float(16_777_216.0));
        assert!(env.runtime_calls.is_empty());

        let mut env = Environment::new(&[4u128 << 64, float(2.0), float(1.0)]);
        let guard = &function.instructions()[0];
        let control = execute(guard, &mut env).unwrap();
        let at = destination(&control, guard.next_address());
        assert_eq!(
            function.instruction_at(at).unwrap().route(),
            LuaRoute::Loop(LoopRoute::CoercePrep)
        );
        assert_eq!(env.fp_calls, 0);

        let mut env = Environment::new(&[float(1.0), float(4.0), float(1.0), float(99.0)]);
        env.reject_fp_at = Some(3);
        let control = execute(guard, &mut env).unwrap();
        let at = destination(&control, guard.next_address());
        let prep = function.instruction_at(at).unwrap();
        assert_eq!(prep.route(), LuaRoute::Loop(LoopRoute::LegacyPrep32));
        assert!(execute_report(prep, &mut env).completion.is_err());
        assert_eq!(env.get(0), float(1.0));
        assert_eq!(env.get(3), float(99.0));
    }
}
fn transition(f: &LuaFunction, address: u64, e: &mut Environment) -> u64 {
    let mut at = address;
    for i in 0..12 {
        let insn = f.instruction_at(at).unwrap();
        if i != 0 && !insn.is_synthetic() {
            return at;
        }
        assert!(
            !matches!(
                insn.route(),
                LuaRoute::RuntimeContinue | LuaRoute::RuntimeBranchContinue
            ),
            "unexpected runtime: {:?}",
            insn.route()
        );
        let c = execute(insn, e).unwrap();
        at = destination(&c, insn.next_address());
    }
    panic!("loop helpers failed to reach source code");
}
fn walk(f: &LuaFunction, e: &mut Environment, max_iterations: usize) -> Vec<u128> {
    let mut at = f.code_base();
    let base = at;
    let mut values = Vec::new();
    for _ in 0..max_iterations * 4 + 8 {
        if at == base + 12 {
            return values;
        }
        if at == base + 4 {
            values.push(e.get(3));
        }
        at = transition(f, at, e);
    }
    panic!("loop did not terminate: {values:?}");
}

#[test]
fn integral_number_loops_prepare_step_and_preserve_exit_slots() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let function = super::integral_number_function_with_frame(
                version,
                width,
                &[
                    word(version, Code::Forprep, &[0, 1]),
                    word(version, Code::Move, &[4, 3, 0]),
                    word(version, Code::Forloop, &[0, -2]),
                    ret(version),
                ],
                &[],
                5,
            );
            let (prep, step) = if width == 4 {
                (LoopRoute::IntegralPrep32, LoopRoute::IntegralStep32)
            } else {
                (LoopRoute::IntegralPrep64, LoopRoute::IntegralStep64)
            };
            assert!(function
                .instructions()
                .iter()
                .any(|i| i.route() == LuaRoute::Loop(prep)));
            assert!(function
                .instructions()
                .iter()
                .any(|i| i.route() == LuaRoute::Loop(step)));
            for (init, limit, stride, expected) in [
                (1, 4, 1, vec![1, 2, 3, 4]),
                (4, 1, -1, vec![4, 3, 2, 1]),
                (1, 4, 2, vec![1, 3]),
                (5, 4, 1, vec![]),
            ] {
                let mut environment = Environment::new(&[
                    integer(init),
                    integer(limit),
                    integer(stride),
                    integer(99),
                    integer(99),
                ]);
                let actual = walk(&function, &mut environment, 8);
                assert_eq!(
                    actual,
                    expected.into_iter().map(integer).collect::<Vec<_>>(),
                    "{version:?} width={width}"
                );
                assert!(environment.runtime_calls.is_empty());
                assert_eq!(environment.fp_calls, 0);
            }

            let maximum = if width == 4 {
                i64::from(i32::MAX)
            } else {
                i64::MAX
            };
            let minimum = if width == 4 {
                i64::from(i32::MIN)
            } else {
                i64::MIN
            };
            let base = function.code_base();
            let mut environment = Environment::new(&[
                integer(minimum),
                integer(minimum),
                integer(1),
                integer(99),
                integer(99),
            ]);
            assert_eq!(transition(&function, base, &mut environment), base + 8);
            assert_eq!(transition(&function, base + 8, &mut environment), base + 4);
            assert_eq!(environment.get(3), integer(minimum));
            assert_eq!(transition(&function, base + 8, &mut environment), base + 12);
            assert_eq!(environment.get(0), integer(minimum));
            assert_eq!(environment.get(3), integer(minimum));
            assert!(environment.runtime_calls.is_empty());
            assert_eq!(environment.fp_calls, 0);

            let mut environment = Environment::new(&[
                integer(maximum),
                integer(maximum),
                integer(-1),
                integer(99),
                integer(99),
            ]);
            assert_eq!(transition(&function, base, &mut environment), base + 8);
            assert_eq!(transition(&function, base + 8, &mut environment), base + 4);
            assert_eq!(environment.get(3), integer(maximum));
            assert_eq!(transition(&function, base + 8, &mut environment), base + 12);
            assert_eq!(environment.get(0), integer(maximum));

            let mut environment = Environment::new(&[
                integer(maximum),
                integer(maximum),
                integer(1),
                integer(99),
                integer(99),
            ]);
            assert_eq!(transition(&function, base, &mut environment), base + 8);
            assert_eq!(transition(&function, base + 8, &mut environment), base + 4);
            assert_eq!(transition(&function, base + 8, &mut environment), base + 4);
            assert_eq!(environment.get(0), integer(minimum));
            assert_eq!(environment.get(3), integer(minimum));

            let mut environment =
                Environment::new(&[integer(3), integer(3), integer(0), integer(99), integer(99)]);
            assert_eq!(transition(&function, base, &mut environment), base + 8);
            assert_eq!(transition(&function, base + 8, &mut environment), base + 4);
            assert_eq!(environment.get(3), integer(3));
        }
    }
}

#[test]
fn all_dialects_execute_numeric_loops_without_runtime_summaries() {
    for &version in Version::ALL {
        for (init, limit, step, expected) in [
            (1, 4, 1, vec![1, 2, 3, 4]),
            (4, 1, -1, vec![4, 3, 2, 1]),
            (1, 4, 2, vec![1, 3]),
            (4, 1, -2, vec![4, 2]),
            (5, 4, 1, vec![]),
            (0, 1, -1, vec![]),
            (3, 3, 1, vec![3]),
        ] {
            for integers in [false, true] {
                if integers && !matches!(version, Version::Lua53 | Version::Lua54) {
                    continue;
                }
                let value = |i: i64| {
                    if integers {
                        integer(i)
                    } else {
                        float(i as f64)
                    }
                };
                let f = loop_function(version);
                assert_eq!(
                    f.instructions()[0].route(),
                    LuaRoute::Loop(LoopRoute::PrepGuard)
                );
                let mut e = Environment::new(&[value(init), value(limit), value(step)]);
                let actual = walk(&f, &mut e, 12);
                assert_eq!(
                    actual,
                    expected.iter().copied().map(value).collect::<Vec<_>>(),
                    "{version:?} integer={integers}"
                );
                assert!(e.runtime_calls.is_empty());
                assert_eq!(e.integer_fp_calls, 0);
                if integers {
                    assert_eq!(e.fp_calls, 0);
                }
            }
        }
        let lifted =
            lift_decoded_function_cfg(loop_function(version), &ResourceLimits::STANDARD).unwrap();
        assert_eq!(
            lifted.outcome.function.completion(),
            architectura::ir::Completion::Complete
        );
    }
}

#[test]
fn loop_exit_writes_follow_each_dialect() {
    for &version in Version::ALL {
        let f = loop_function(version);
        let mut e = Environment::new(&[float(4.0), float(4.0), float(1.0), float(99.0)]);
        assert_eq!(transition(&f, 0x1008, &mut e), 0x100c);
        assert_double(e.get(0), if version.is_luajit() { 5.0 } else { 4.0 });
        assert_double(e.get(3), if version.is_luajit() { 5.0 } else { 99.0 });
        let mut e = Environment::new(&[float(5.0), float(4.0), float(1.0), float(99.0)]);
        let at = transition(&f, 0x1000, &mut e);
        if version.is_luajit() {
            assert_eq!(at, 0x100c);
            assert_double(e.get(3), 5.0);
        } else if version == Version::Lua54 {
            assert_eq!(at, 0x100c);
            assert_double(e.get(3), 99.0);
            assert_double(e.get(0), 5.0);
        } else {
            assert_eq!(at, 0x1008);
            assert_double(e.get(0), 4.0);
            assert_double(e.get(3), 99.0);
        }
    }
    let f = loop_function(Version::Lua54);
    let mut e = Environment::new(&[integer(5), integer(4), integer(1), integer(99)]);
    assert_eq!(transition(&f, 0x1000, &mut e), 0x100c);
    assert_eq!(e.get(3), integer(5));
    assert_eq!(e.get(1), integer(4)); // skipped loop never replaces the limit
}

#[test]
fn modern_loop_preparation_converts_mixed_numbers_and_rounds_integer_limits() {
    for version in [Version::Lua53, Version::Lua54] {
        let f = loop_function(version);
        for (values, expected) in [
            (
                [integer(1), float(3.75), integer(1)],
                vec![integer(1), integer(2), integer(3)],
            ),
            (
                [integer(3), float(0.25), integer(-1)],
                vec![integer(3), integer(2), integer(1)],
            ),
            (
                [float(1.5), integer(3), integer(1)],
                vec![float(1.5), float(2.5)],
            ),
            (
                [integer(1), integer(3), float(0.5)],
                vec![float(1.0), float(1.5), float(2.0), float(2.5), float(3.0)],
            ),
        ] {
            let mut e = Environment::new(&values);
            assert_eq!(walk(&f, &mut e, 12), expected, "{version:?}");
        }
    }
}

#[test]
fn lua54_unsigned_count_handles_full_domain_and_minimum_step() {
    let f = loop_function(Version::Lua54);
    for (init, limit, step, count, next) in [
        (i64::MIN, i64::MAX, 1, u64::MAX, i64::MIN + 1),
        (i64::MAX, i64::MIN, -1, u64::MAX, i64::MAX - 1),
        (i64::MAX, i64::MIN, i64::MIN, 1, -1),
        (0, i64::MIN, i64::MIN, 1, i64::MIN),
        (i64::MIN, i64::MAX, i64::MAX, 2, -1),
    ] {
        let mut e = Environment::new(&[integer(init), integer(limit), integer(step)]);
        assert_eq!(transition(&f, 0x1000, &mut e), 0x1004);
        assert_eq!(e.get(1), INTEGER_TAG | u128::from(count));
        assert_eq!(e.get(3), integer(init));
        assert_eq!(transition(&f, 0x1008, &mut e), 0x1004);
        assert_eq!(e.get(0), integer(next));
        assert_eq!(e.get(1), INTEGER_TAG | u128::from(count - 1));
        assert_eq!(e.fp_calls, 0);
    }
    for (init, limit, step) in [(i64::MAX, i64::MAX, 1), (i64::MIN, i64::MIN, -1)] {
        let mut e = Environment::new(&[integer(init), integer(limit), integer(step)]);
        assert_eq!(walk(&f, &mut e, 3), vec![integer(init)]);
        assert_eq!(e.get(0), integer(init));
    }
}

#[test]
fn lua53_index_update_retains_its_wrapping_arithmetic() {
    let f = loop_function(Version::Lua53);
    for (init, limit, step, next) in [
        (i64::MAX, i64::MAX, 1, i64::MIN),
        (i64::MIN, i64::MIN, -1, i64::MAX),
    ] {
        let mut e = Environment::new(&[integer(init), integer(limit), integer(step)]);
        assert_eq!(transition(&f, 0x1008, &mut e), 0x1004);
        assert_eq!(e.get(0), integer(next));
        assert_eq!(e.get(3), integer(next));
        assert_eq!(e.fp_calls, 0);
    }
}

fn reference_limit(number: f64, step: i64) -> (i64, bool) {
    let rounded = if step < 0 {
        number.ceil()
    } else {
        number.floor()
    };
    if (-9223372036854775808.0..9223372036854775808.0).contains(&rounded) {
        (rounded as i64, false)
    } else if number > 0.0 {
        (i64::MAX, step < 0)
    } else {
        (i64::MIN, step >= 0)
    }
}

#[test]
fn integer_preparation_rounds_clips_and_preserves_skip_state_across_limit_boundaries() {
    for version in [Version::Lua53, Version::Lua54] {
        let f = loop_function(version);
        for source in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.5,
            -0.5,
            3.75,
            -3.75,
            9223372036854775808.0,
            f64::from_bits(0x43df_ffff_ffff_ffff),
            -9223372036854775808.0,
            f64::from_bits(0xc3e0_0000_0000_0001),
        ] {
            for step in [1i64, -1, i64::MIN, i64::MAX, 0] {
                if version == Version::Lua54 && step == 0 {
                    continue;
                }
                for init in [i64::MIN, 0, i64::MAX] {
                    let mut e = Environment::new(&[
                        integer(init),
                        float(source),
                        integer(step),
                        integer(99),
                    ]);
                    let at = transition(&f, 0x1000, &mut e);
                    let (limit, stopnow) = reference_limit(source, step);
                    if version == Version::Lua53 {
                        assert_eq!(at, 0x1008);
                        assert_eq!(
                            e.get(0),
                            integer((if stopnow { 0i64 } else { init }).wrapping_sub(step))
                        );
                        assert_eq!(e.get(1), integer(limit));
                        assert_eq!(e.get(3), integer(99));
                    } else {
                        let skip = stopnow || if step > 0 { init > limit } else { init < limit };
                        assert_eq!(at, if skip { 0x100c } else { 0x1004 });
                        assert_eq!(e.get(0), integer(init));
                        assert_eq!(e.get(3), integer(init));
                        let count = if skip {
                            float(source)
                        } else {
                            let distance = (i128::from(limit) - i128::from(init)).unsigned_abs();
                            let count = distance / i128::from(step).unsigned_abs();
                            INTEGER_TAG | u128::from(count as u64)
                        };
                        assert_eq!(e.get(1), count);
                    }
                    assert_eq!(e.get(2), integer(step));
                }
            }
        }
    }
}

#[test]
fn floating_loop_nan_and_signed_zero_rules_remain_dialect_specific() {
    for &version in Version::ALL {
        let f = loop_function(version);
        for step in [0.0, -0.0] {
            let mut e = Environment::new(&[float(4.0), float(3.0), float(step), float(99.0)]);
            let keep = !version.is_luajit() || step.is_sign_negative();
            assert_eq!(
                transition(&f, 0x1008, &mut e),
                if keep { 0x1004 } else { 0x100c }
            );
            assert_double(e.get(0), 4.0);
            assert_double(
                e.get(3),
                if keep || version.is_luajit() {
                    4.0
                } else {
                    99.0
                },
            );
        }
        let mut e = Environment::new(&[float(1.0), float(3.0), float(f64::NAN), float(99.0)]);
        assert_eq!(transition(&f, 0x1008, &mut e), 0x100c);
        assert_double(e.get(0), if version.is_luajit() { f64::NAN } else { 1.0 });
        assert_double(e.get(3), if version.is_luajit() { f64::NAN } else { 99.0 });
        let mut e = Environment::new(&[float(1.0), float(f64::NAN), float(1.0), float(99.0)]);
        let at = transition(&f, 0x1000, &mut e);
        if version == Version::Lua54 {
            assert_eq!(at, 0x1004);
            assert_double(e.get(3), 1.0);
            assert_eq!(transition(&f, 0x1008, &mut e), 0x100c);
            assert_double(e.get(0), 1.0);
            assert_double(e.get(3), 1.0);
        } else if version.is_luajit() {
            assert_eq!(at, 0x100c);
            assert_double(e.get(3), 1.0);
        } else {
            assert_eq!(at, 0x1008);
            assert_eq!(transition(&f, at, &mut e), 0x100c);
            assert_double(e.get(3), 99.0);
        }
        if version.is_luajit() {
            for (bits, enter) in [
                (0x7ff8_0000_0000_0001, false),
                (0xfff8_0000_0000_0001, true),
            ] {
                let mut e =
                    Environment::new(&[float(1.0), float(0.0), FLOAT_TAG | bits, float(99.0)]);
                assert_eq!(
                    transition(&f, 0x1000, &mut e),
                    if enter { 0x1004 } else { 0x100c }
                );
                assert_double(e.get(3), 1.0);
            }
        }
    }
}

#[test]
fn lua54_zero_step_faults_before_any_loop_slot_write() {
    let f = loop_function(Version::Lua54);
    for values in [
        [integer(1), integer(4), integer(0), integer(99)],
        [integer(1), float(4.0), integer(0), integer(99)],
        [float(1.0), integer(4), integer(0), integer(99)],
        [float(1.0), float(4.0), float(0.0), integer(99)],
        [integer(1), float(4.0), float(-0.0), integer(99)],
    ] {
        let mut e = Environment::new(&values);
        let guard = &f.instructions()[0];
        let c = execute(guard, &mut e).unwrap();
        let mut helper = f
            .instruction_at(destination(&c, guard.next_address()))
            .unwrap();
        if helper.route() == LuaRoute::Loop(LoopRoute::MixedPrepGuard) {
            let c = execute(helper, &mut e).unwrap();
            helper = f
                .instruction_at(destination(&c, helper.next_address()))
                .unwrap();
        }
        let mut emitter = ReferenceEmitter::new(&mut e, ReferenceEmitterConfig::default());
        let mut state = NoState;
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &LUA_MANIFEST,
            mode: LUA54,
            profile: ModeProfile::flat(64),
            insn_va: helper.address(),
            next_va: helper.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        let result = lift(&mut ctx, helper);
        match emitter.finish_vm(result).completion {
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) => {
                assert_eq!(exit.kind.name, "LUA_FOR_STEP_ZERO")
            }
            other => panic!("{other:?}"),
        }
        for (i, expected) in values.into_iter().enumerate() {
            assert_eq!(e.get(i), expected);
        }
    }
}

#[test]
fn iterator_result_tests_copy_false_and_skip_nil_without_reading_old_control() {
    for &version in Version::ALL {
        if version == Version::Lua51 {
            continue;
        } // call and result test are combined in 5.1
        let codes = if version.is_luajit() {
            vec![Code::LjIterl, Code::LjIiterl]
        } else {
            vec![Code::Tforloop]
        };
        for code in codes {
            let (fields, control, source, target, call) = if version.is_luajit() {
                (
                    vec![3, 1],
                    2,
                    3,
                    0x1008,
                    word(version, Code::LjIterc, &[3, 2, 3]),
                )
            } else if version == Version::Lua54 {
                (
                    vec![0, 1],
                    2,
                    4,
                    0x1000,
                    word(version, Code::Tforcall, &[0, 0, 1]),
                )
            } else {
                (
                    vec![2, 1],
                    2,
                    3,
                    0x1008,
                    word(version, Code::Tforcall, &[0, 0, 1]),
                )
            };
            let words = [
                call,
                word(version, code, &fields),
                ret(version),
                ret(version),
            ];
            let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let f = LuaFunction::decode_at(version, Endianness::Little, 0xffc, &bytes).unwrap();
            for value in [
                0,
                FALSE_VALUE,
                TRUE_VALUE,
                integer(0),
                float(f64::NAN),
                4u128 << 64 | 99,
            ] {
                let mut e = Environment::new(&[]);
                e.set(source, value);
                assert_eq!(
                    transition(&f, 0x1000, &mut e),
                    if value == 0 { 0x1004 } else { target }
                );
                if value != 0 {
                    assert_eq!(e.get(control), value);
                } else {
                    assert!(e
                        .state
                        .memory_byte(
                            LUA_STATE_SPACE,
                            &BitVector::from_u64(0x2000 + control as u64 * 16, 64).unwrap()
                        )
                        .is_none());
                }
                assert_eq!(e.fp_calls, 0);
            }
            let lifted = lift_decoded_function_cfg(f, &ResourceLimits::STANDARD).unwrap();
            assert_eq!(
                lifted.outcome.function.completion(),
                architectura::ir::Completion::Complete
            );
        }
    }
}

#[test]
fn numeric_fallback_preserves_original_context_and_continuations() {
    for &version in Version::ALL {
        let f = loop_function(version);
        for source in [0x1000, 0x1008] {
            for predicate in [false, true] {
                let values = [float(1.0), 12u128 << 64 | 9, float(1.0), float(99.0)];
                let mut e = Environment::new(&values);
                let c = execute(f.instruction_at(source).unwrap(), &mut e).unwrap();
                let helper = f.instruction_at(destination(&c, source + 4)).unwrap();
                assert!(matches!(
                    helper.route(),
                    LuaRoute::RuntimeContinue | LuaRoute::RuntimeBranchContinue
                ));
                for (i, &value) in values.iter().enumerate() {
                    assert_eq!(e.get(i), value);
                }
                e.runtime_predicate = Some(predicate);
                let c = execute(helper, &mut e).unwrap();
                let target = if source == 0x1000 {
                    if version == Version::Lua54 || version.is_luajit() {
                        if predicate {
                            0x100c
                        } else {
                            0x1004
                        }
                    } else {
                        0x1008
                    }
                } else if predicate {
                    0x1004
                } else {
                    0x100c
                };
                assert_eq!(destination(&c, helper.next_address()), target);
                let args = &e.runtime_calls[0];
                assert_eq!(args[3].low_u64(), source);
                assert_eq!(
                    args[4].low_u64(),
                    u64::from(f.instruction_at(source).unwrap().instruction().word())
                );
            }
        }
    }
}

#[test]
fn loop_windows_and_expanded_resource_budgets_are_checked() {
    for &version in Version::ALL {
        let f = loop_function(version);
        for source in [0, 2] {
            let mut words: Vec<u32> = f
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect();
            let mut instruction = flua::decode_word(version, words[source], 0);
            instruction.set_a(253);
            words[source] = instruction.encode().unwrap();
            let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert!(matches!(
                LuaFunction::decode_at(version, Endianness::Little, 0x1000, &bytes),
                Err(LuaDecodeError::Invalid { .. })
            ));
        }
    }
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let bytes: Vec<_> = [word(version, Code::LjIterl, &[0, 0]), ret(version)]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert!(matches!(
            LuaFunction::decode_at(version, Endianness::Little, 0, &bytes),
            Err(LuaDecodeError::Invalid { .. })
        ));
    }
    let f = loop_function(Version::Lua54);
    for limits in [
        ResourceLimits {
            decode_rows: 4,
            ..ResourceLimits::STANDARD
        },
        ResourceLimits {
            instruction_operands: 14,
            ..ResourceLimits::STANDARD
        },
    ] {
        assert!(matches!(
            LuaFunction::decode_at_with_limits(
                Version::Lua54,
                Endianness::Little,
                0x1000,
                f.bytes(),
                &limits
            ),
            Err(LuaDecodeError::Limit(_))
        ));
    }
    let mut bytes = include_bytes!("../fixtures/numbers54.luac").to_vec();
    let m = LuaModule::parse(&bytes).unwrap();
    let root = m.root_index();
    let base = m.prototypes()[root].code_offset() + 4;
    let a = i64::from(m.prototypes()[root].max_stack_size) - 3;
    bytes[base..base + 4]
        .copy_from_slice(&word(Version::Lua54, Code::Forprep, &[a, 0]).to_le_bytes());
    let m = LuaModule::parse(&bytes).unwrap();
    assert!(matches!(
        m.decode_function(root),
        Err(LuaDecodeError::Invalid {
            detail: "loop register window exceeds the frame",
            ..
        })
    ));
}

#[test]
fn lua54_integer_iterations_match_an_independent_wide_arithmetic_model() {
    let f = loop_function(Version::Lua54);
    let mut seed = 0x8fe5_dc19_01b2_fa76u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as i64
    };
    for _ in 0..512 {
        let init = next();
        let limit = next();
        let step = next();
        let step = if step == 0 { 1 } else { step };
        let mut e = Environment::new(&[integer(init), integer(limit), integer(step), integer(99)]);
        let empty = if step > 0 { init > limit } else { init < limit };
        let mut at = transition(&f, 0x1000, &mut e);
        if empty {
            assert_eq!(at, 0x100c);
            assert_eq!(e.get(1), integer(limit));
            continue;
        }
        let mut remaining =
            (i128::from(limit) - i128::from(init)).unsigned_abs() / i128::from(step).unsigned_abs();
        assert_eq!(e.get(1), INTEGER_TAG | remaining);
        let mut idx = i128::from(init);
        for _ in 0..remaining.min(32) + 1 {
            assert_eq!(at, 0x1004);
            assert_eq!(e.get(3), integer(i64::try_from(idx).unwrap()));
            at = transition(&f, 0x1008, &mut e);
            if remaining == 0 {
                assert_eq!(at, 0x100c);
                assert_eq!(e.get(0), integer(i64::try_from(idx).unwrap()));
                break;
            }
            remaining -= 1;
            idx += i128::from(step);
            assert_eq!(e.get(1), INTEGER_TAG | remaining);
        }
        assert_eq!(e.fp_calls, 0);
    }
}

#[test]
fn real_compiler_numeric_loop_bodies_accumulate_the_expected_sum() {
    for fixture in [
        include_bytes!("../fixtures/common51.luac").as_slice(),
        include_bytes!("../fixtures/common52.luac").as_slice(),
        include_bytes!("../fixtures/common53.luac").as_slice(),
        include_bytes!("../fixtures/common54.luac").as_slice(),
        include_bytes!("../fixtures/common-luajit.luac").as_slice(),
    ] {
        let m = LuaModule::parse(fixture).unwrap();
        let version = m.header().version;
        let index = m
            .prototypes()
            .iter()
            .position(|p| {
                p.instructions()
                    .iter()
                    .any(|i| matches!(i.code(), Code::Forprep | Code::LjFori | Code::LjJfori))
            })
            .unwrap();
        let f = m.decode_function(index).unwrap();
        let prep = f
            .original_instructions()
            .find(|i| matches!(i.opcode(), Code::Forprep | Code::LjFori | Code::LjJfori))
            .unwrap();
        let step = f
            .original_instructions()
            .find(|i| {
                i.address() > prep.address()
                    && matches!(i.opcode(), Code::Forloop | Code::LjForl | Code::LjIforl)
            })
            .unwrap();
        let add = f
            .original_instructions()
            .find(|i| {
                i.address() > prep.address()
                    && i.address() < step.address()
                    && matches!(i.opcode(), Code::Add | Code::LjAddvv)
            })
            .unwrap();
        let a = prep.instruction().a().unwrap() as usize;
        let accumulator = add.instruction().a().unwrap() as usize;
        assert!(accumulator < a);
        let value = |i: i64| {
            if matches!(version, Version::Lua53 | Version::Lua54) {
                integer(i)
            } else {
                float(i as f64)
            }
        };
        let mut e = Environment::new(&[]);
        e.set(accumulator, value(0));
        e.set(a, value(1));
        e.set(a + 1, value(4));
        e.set(a + 2, value(1));
        let mut at = prep.address();
        let mut completed = false;
        for _ in 0..32 {
            if at == step.next_address() {
                completed = true;
                break;
            }
            at = transition(&f, at, &mut e);
        }
        assert!(completed, "{version:?}");
        assert_eq!(e.get(accumulator), value(10), "{version:?}");
        assert_eq!(e.get(a + 3), value(if version.is_luajit() { 5 } else { 4 }));
        assert!(e.runtime_calls.is_empty());
    }
}

#[path = "loop_fp.rs"]
mod fp_order;
