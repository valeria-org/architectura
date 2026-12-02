use super::coercion::Environment;
use super::*;
use architectura::reference::FloatingPointRequest;

fn modern_narrow_integer_chunk_with_frame(version: Version, words: &[u32], frame: u8) -> Vec<u8> {
    fn count(bytes: &mut Vec<u8>, version: Version, value: u32) {
        if version == Version::Lua54 {
            assert!(value < 128);
            bytes.push(value as u8 | 0x80);
        } else {
            bytes.extend(value.to_le_bytes());
        }
    }
    let mut bytes = vec![
        27,
        b'L',
        b'u',
        b'a',
        if version == Version::Lua53 {
            0x53
        } else {
            0x54
        },
        0,
    ];
    bytes.extend(b"\x19\x93\r\n\x1a\n");
    if version == Version::Lua53 {
        bytes.extend([4, 8]);
    }
    bytes.extend([4, 4, 8]);
    bytes.extend(0x5678u32.to_le_bytes());
    bytes.extend(370.5f64.to_bits().to_le_bytes());
    bytes.push(0);
    bytes.push(if version == Version::Lua54 { 0x80 } else { 0 });
    count(&mut bytes, version, 0);
    count(&mut bytes, version, 0);
    bytes.extend([5, 0, frame]);
    count(&mut bytes, version, words.len() as u32);
    for &word in words {
        bytes.extend(word.to_le_bytes());
    }
    count(&mut bytes, version, 0);
    count(&mut bytes, version, 0);
    count(&mut bytes, version, 0);
    count(&mut bytes, version, 0);
    if version == Version::Lua54 {
        count(&mut bytes, version, 0);
    }
    count(&mut bytes, version, 0);
    count(&mut bytes, version, 0);
    bytes
}
fn program(v: Version) -> Vec<u32> {
    program_at(v, 0)
}
fn program_at(v: Version, base: i64) -> Vec<u32> {
    let fields = if v == Version::Lua54 {
        [base, 0, 6]
    } else {
        [base, 6, 0]
    };
    let vararg = word(
        v,
        if v.is_luajit() {
            Code::LjVarg
        } else {
            Code::Vararg
        },
        &fields,
    );
    let (prep, step) = if v.is_luajit() {
        (
            word(v, Code::LjFori, &[base, 2]),
            word(v, Code::LjForl, &[base, -2]),
        )
    } else if v == Version::Lua54 {
        (
            word(v, Code::Forprep, &[base, 1]),
            word(v, Code::Forloop, &[base, 2]),
        )
    } else {
        (
            word(v, Code::Forprep, &[base, 1]),
            word(v, Code::Forloop, &[base, -2]),
        )
    };
    let ret = |a| {
        word(
            v,
            if v.is_luajit() {
                Code::LjRet1
            } else {
                Code::Return
            },
            &[a, 2, i64::from(v == Version::Lua54)][..if v.is_luajit() { 2 } else { 3 }],
        )
    };
    vec![vararg, prep, ret(base + 3), step, ret(base + 4)]
}

#[test]
fn narrow_integer_loop_coercion_rounds_and_clips_limits() {
    for version in [Version::Lua53, Version::Lua54] {
        let mut words = program(version);
        words[0] = word(version, Code::Move, &[0, 0, 0]);
        if version == Version::Lua54 {
            words[2] = word(version, Code::Return, &[3, 2, 0]);
            words[4] = word(version, Code::Return, &[4, 2, 0]);
        }
        let bytes = modern_narrow_integer_chunk_with_frame(version, &words, 6);
        let module = LuaModule::parse(&bytes).unwrap();
        for (initial, limit, step, expected) in [
            (1, 3.75, 1, int(1)),
            (3, 0.25, -1, int(3)),
            (1, f64::NEG_INFINITY, 1, FALSE_VALUE),
            (
                i64::from(i32::MAX),
                f64::INFINITY,
                1,
                int(i64::from(i32::MAX)),
            ),
        ] {
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            let result = environment
                .run(
                    entry,
                    &[int(initial), float(limit), int(step), int(99), FALSE_VALUE],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(
                result,
                vec![expected],
                "{version:?} {initial} {limit} {step}"
            );
        }
        for (source, expected) in [
            (b"3.75".as_slice(), int(1)),
            (b"1e9999", int(1)),
            (b"-1e9999", FALSE_VALUE),
        ] {
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let limit = runtime.heap.intern(source).unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            let result = environment
                .run(
                    entry,
                    &[int(1), limit, int(1), int(99), FALSE_VALUE],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(result, vec![expected], "{version:?} {source:?}");
        }
        for (initial, source, step, expected) in [
            (
                i64::from(i32::MAX),
                b"2147483648".as_slice(),
                -1,
                FALSE_VALUE,
            ),
            (i64::from(i32::MIN), b"-2147483649", 1, FALSE_VALUE),
            (
                i64::from(i32::MIN),
                b"0x80000000",
                1,
                int(i64::from(i32::MIN)),
            ),
            (-1, b"0xffffffff", 1, int(-1)),
        ] {
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let limit = runtime.heap.intern(source).unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            let result = environment
                .run(
                    entry,
                    &[int(initial), limit, int(step), int(99), FALSE_VALUE],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(result, vec![expected], "{version:?} {source:?}");
        }
        for (source, limit, step, expected) in [
            (
                b"0x80000000".as_slice(),
                int(i64::from(i32::MIN) + 1),
                int(1),
                float(f64::from(i32::MIN)),
            ),
            (
                b"2147483648",
                int(i64::from(i32::MAX)),
                int(-1),
                float(2147483648.0),
            ),
        ] {
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let initial = runtime.heap.intern(source).unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            let result = environment
                .run(
                    entry,
                    &[initial, limit, step, int(99), FALSE_VALUE],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(result, vec![expected], "{version:?} initial={source:?}");
        }
        if version == Version::Lua54 {
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            let error = environment
                .run(
                    entry,
                    &[int(1), float(3.5), int(0), int(99), FALSE_VALUE],
                    RunConfig::default(),
                )
                .unwrap_err();
            assert!(error.to_string().contains("LUA_FOR_STEP_ZERO"));
        }
    }
}

fn jit_complete_loop(v: Version, specialized: bool) -> Vec<u32> {
    vec![
        word(v, Code::LjVarg, &[0, 6, 0]),
        word(v, Code::LjFori, &[0, 2]),
        word(v, Code::LjMov, &[4, 3]),
        word(
            v,
            if specialized {
                Code::LjIforl
            } else {
                Code::LjForl
            },
            &[0, -2],
        ),
        word(v, Code::LjRet1, &[3, 2]),
    ]
}

#[test]
fn luajit_dualnum_numeric_loops_narrow_widen_and_stop_at_integer_overflow() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let version = LuaModule::parse(&source).unwrap().header().version;
            let first_bytes = patched_root(&source, |_| program(version));
            let full_bytes = patched_root(&source, |_| jit_complete_loop(version, false));
            let specialized_bytes = patched_root(&source, |_| jit_complete_loop(version, true));
            for (bytes, initial, limit, step, expected) in [
                (&first_bytes, int(1), int(3), int(1), int(1)),
                (&full_bytes, int(1), int(3), int(1), int(4)),
                (&specialized_bytes, int(1), int(3), int(1), int(4)),
                (&full_bytes, int(3), int(1), int(-1), int(0)),
                (
                    &full_bytes,
                    int(i64::from(i32::MAX)),
                    int(i64::from(i32::MAX)),
                    int(1),
                    int(i64::from(i32::MAX)),
                ),
                (
                    &full_bytes,
                    int(i64::from(i32::MIN)),
                    int(i64::from(i32::MIN)),
                    int(-1),
                    int(i64::from(i32::MIN)),
                ),
                (&first_bytes, int(1), float(3.0), int(1), int(1)),
                (&full_bytes, int(1), float(3.0), int(1), int(4)),
                (&first_bytes, float(-0.0), int(0), int(1), int(0)),
                (&first_bytes, int(1), float(3.5), int(1), float(1.0)),
                (&full_bytes, int(1), float(3.5), int(1), float(4.0)),
                (&first_bytes, float(1.5), int(3), int(1), float(1.5)),
                (
                    &first_bytes,
                    int(1),
                    float(2147483648.0),
                    int(1),
                    float(1.0),
                ),
                (&first_bytes, float(1.0), float(3.0), float(1.0), float(1.0)),
                (
                    &full_bytes,
                    float(1.25),
                    float(2.5),
                    float(0.5),
                    float(2.75),
                ),
            ] {
                let module = LuaModule::parse(bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
                environment.luajit_dualnum = true;
                assert_eq!(
                    environment
                        .run(
                            entry,
                            &[initial, limit, step, int(99), FALSE_VALUE],
                            RunConfig::default(),
                        )
                        .unwrap_or_else(|error| {
                            panic!(
                                "{version:?} fr2={fr2} initial={initial:#x} limit={limit:#x} step={step:#x}: {error:?}"
                            )
                        }),
                    vec![expected],
                    "{version:?} fr2={fr2} initial={initial:#x} limit={limit:#x} step={step:#x}"
                );
                if initial == int(1) && limit == float(3.5) && step == int(1) {
                    assert!(environment.inner.fp_requests.iter().any(|request| matches!(
                        request,
                        FloatingPointRequest::FromInteger {
                            signed: true,
                            to_bits: 64,
                            ..
                        }
                    )));
                }
                if initial == int(i64::from(i32::MAX)) && step == int(1)
                    || initial == int(i64::from(i32::MIN)) && step == int(-1)
                {
                    let base = RunConfig::default().frame_base;
                    let marker = environment
                        .inner
                        .stores
                        .iter()
                        .rposition(|&address| address == base + 32)
                        .unwrap();
                    let loop_stores: Vec<_> = environment.inner.stores[marker + 1..]
                        .iter()
                        .filter_map(|&address| {
                            (base..base + 64)
                                .contains(&address)
                                .then_some((address - base) / 16)
                        })
                        .collect();
                    assert_eq!(
                        loop_stores,
                        vec![3, 3],
                        "overflow must leave index untouched"
                    );
                }
            }
            let module = LuaModule::parse(&first_bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let initial = runtime.heap.intern(b"1").unwrap();
            let limit = runtime.heap.intern(b"3").unwrap();
            let step = runtime.heap.intern(b"1").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.luajit_dualnum = true;
            assert_eq!(
                environment
                    .run(
                        entry,
                        &[initial, limit, step, int(99), FALSE_VALUE],
                        RunConfig::default(),
                    )
                    .unwrap(),
                vec![int(1)]
            );
        }
    }
}

#[test]
fn luajit_dualnum_loop_narrowing_requests_target_fp_before_slot_writes() {
    use architectura_core::RoundMode;

    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let version = LuaModule::parse(&source).unwrap().header().version;
            let bytes = patched_root(&source, |_| program(version));
            let module = LuaModule::parse(&bytes).unwrap();
            for (controls, expected, requested) in [
                (
                    [int(1), float(3.0), int(1)],
                    int(1),
                    &[3.0f64.to_bits()][..],
                ),
                (
                    [float(1.0), float(3.0), int(1)],
                    int(1),
                    &[1.0f64.to_bits(), 3.0f64.to_bits()],
                ),
                ([int(1), float(3.5), int(1)], float(1.0), &[]),
                ([int(1), float(2147483648.0), int(1)], float(1.0), &[]),
                (
                    [float(-0.0), int(0), int(1)],
                    int(0),
                    &[(-0.0f64).to_bits()],
                ),
                ([float(1.0), float(3.0), float(1.0)], float(1.0), &[]),
            ] {
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
                environment.luajit_dualnum = true;
                assert_eq!(
                    environment
                        .run(
                            entry,
                            &[controls[0], controls[1], controls[2], int(99), FALSE_VALUE],
                            RunConfig::default(),
                        )
                        .unwrap(),
                    vec![expected],
                    "{version:?} fr2={fr2} controls={controls:?}"
                );
                let narrowed: Vec<_> = environment
                    .inner
                    .fp_requests
                    .iter()
                    .filter_map(|request| match request {
                        FloatingPointRequest::ToInteger {
                            value,
                            to_bits: 32,
                            signed: true,
                            round: RoundMode::Zero,
                        } => Some(value.low_u64()),
                        _ => None,
                    })
                    .collect();
                assert_eq!(narrowed.as_slice(), requested, "{version:?} fr2={fr2}");
            }

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.luajit_dualnum = true;
            environment.inner.reject_fp_at = Some(2);
            let controls = [float(1.0), float(3.0), int(1)];
            assert!(matches!(
                environment.run(
                    entry,
                    &[controls[0], controls[1], controls[2], int(99), FALSE_VALUE],
                    RunConfig::default(),
                ),
                Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
            ));
            assert_eq!(environment.inner.fp_requests.len(), 2);
            for (index, control) in controls.into_iter().enumerate() {
                assert_eq!(
                    arithmetic::slot(&environment.inner.state, index as u64),
                    control,
                    "{version:?} fr2={fr2} slot={index}"
                );
            }
        }
    }
}

#[test]
fn luajit_x64_for_integer_check_observes_all_fp_steps_and_failed_probes() {
    use architectura_core::{FpCmp, FpExceptionFlags, RoundMode};

    for (number, expected, first_status) in [
        (1.0, Some(1), FpExceptionFlags::NONE),
        (-0.0, Some(0), FpExceptionFlags::NONE),
        (f64::from(i32::MIN), Some(i32::MIN), FpExceptionFlags::NONE),
        (f64::from(i32::MAX), Some(i32::MAX), FpExceptionFlags::NONE),
        (1.5, None, FpExceptionFlags::INEXACT),
        (-2147483649.0, None, FpExceptionFlags::INVALID),
        (2147483648.0, None, FpExceptionFlags::INVALID),
        (f64::NAN, None, FpExceptionFlags::INVALID),
    ] {
        let mut fp = super::power_environment::Environment::default();
        assert_eq!(
            x64_jit_for_integer_check_with_fp(&mut fp, number).unwrap(),
            expected,
            "number={number:?}"
        );
        assert!(matches!(
            fp.requests.as_slice(),
            [
                FloatingPointRequest::ToInteger {
                    to_bits: 32,
                    signed: true,
                    round: RoundMode::Zero,
                    ..
                },
                FloatingPointRequest::FromInteger {
                    to_bits: 64,
                    signed: true,
                    round: RoundMode::Nearest,
                    ..
                },
                FloatingPointRequest::Compare {
                    predicate: FpCmp::Oeq,
                    bits: 64,
                    ..
                }
            ]
        ));
        assert_eq!(fp.statuses, [first_status.bits(), 0, 0]);
    }
    for rejected in 1..=3 {
        let mut fp = super::power_environment::Environment {
            reject_at: Some(rejected),
            ..Default::default()
        };
        assert!(matches!(
            x64_jit_for_integer_check_with_fp(&mut fp, 1.5),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
        assert_eq!(fp.requests.len(), rejected);
        assert_eq!(fp.statuses.len(), rejected - 1);
    }
}

#[test]
fn luajit_for_integer_check_binding_precedes_loop_slot_narrowing() {
    fn wrong(
        _: &mut dyn architectura::reference::FloatingPointEnvironment,
        _: f64,
    ) -> Result<Option<i32>, EnvironmentError> {
        Ok(Some(42))
    }

    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let version = LuaModule::parse(&source).unwrap().header().version;
            let bytes = patched_root(&source, |_| program(version));
            let module = LuaModule::parse(&bytes).unwrap();
            let controls = [int(1), float(3.0), int(1)];
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment =
                RuntimeEnvironment::new(super::power_environment::Environment::default(), runtime);
            environment.luajit_dualnum = true;
            environment.luajit_for_integer_check_with_fp = Some(x64_jit_for_integer_check_with_fp);
            assert_eq!(
                environment
                    .run(
                        entry,
                        &[controls[0], controls[1], controls[2], int(99), FALSE_VALUE],
                        RunConfig::default(),
                    )
                    .unwrap(),
                vec![int(1)]
            );
            assert_eq!(environment.inner.requests.len(), 3);
            assert_eq!(environment.inner.statuses, [0, 0, 0]);

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(
                super::power_environment::Environment {
                    reject_at: Some(2),
                    ..Default::default()
                },
                runtime,
            );
            environment.luajit_dualnum = true;
            environment.luajit_for_integer_check_with_fp = Some(x64_jit_for_integer_check_with_fp);
            assert!(matches!(
                environment.run(
                    entry,
                    &[controls[0], controls[1], controls[2], int(99), FALSE_VALUE],
                    RunConfig::default(),
                ),
                Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
            ));
            assert_eq!(environment.inner.requests.len(), 2);
            assert_eq!(environment.inner.statuses, [0]);
            for (index, control) in controls.into_iter().enumerate() {
                assert_eq!(
                    arithmetic::slot(&environment.inner.state, index as u64),
                    control,
                    "{version:?} fr2={fr2} slot={index}"
                );
            }

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            environment.luajit_dualnum = true;
            environment.luajit_for_integer_check_with_fp = Some(wrong);
            assert!(matches!(
                environment.run(
                    entry,
                    &[controls[0], controls[1], controls[2], int(99), FALSE_VALUE],
                    RunConfig::default(),
                ),
                Err(EnvironmentError::Failure { surface, .. }) if surface == "LuaJIT numeric for loop"
            ));
        }
    }
}

#[test]
fn luajit_dualnum_for_coercion_preserves_parsed_prefix_on_error() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let version = LuaModule::parse(&source).unwrap().header().version;
            let bytes = patched_root(&source, |_| program(version));
            let module = LuaModule::parse(&bytes).unwrap();
            for bad in 0..3 {
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut arguments = [
                    runtime.heap.intern(b"1").unwrap(),
                    runtime.heap.intern(b"3").unwrap(),
                    runtime.heap.intern(b"1").unwrap(),
                    int(99),
                    FALSE_VALUE,
                ];
                arguments[bad] = runtime.heap.intern(b"bad").unwrap();
                let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
                environment.luajit_dualnum = true;
                assert!(environment
                    .run(entry, &arguments, RunConfig::default())
                    .is_err());
                assert_eq!(
                    environment.runtime.last_error,
                    Some(
                        [
                            RuntimeError::ForInitialError,
                            RuntimeError::ForLimitError,
                            RuntimeError::ForStepError,
                        ][bad]
                            .clone()
                    )
                );
                for (index, &original) in arguments.iter().enumerate().take(3) {
                    assert_eq!(
                        arithmetic::slot(&environment.inner.state, index as u64),
                        if index < bad {
                            int(if index == 1 { 3 } else { 1 })
                        } else {
                            original
                        },
                        "{version:?} fr2={fr2} bad={bad} slot={index}"
                    );
                }
                assert_eq!(arithmetic::slot(&environment.inner.state, 3), int(99));
            }
        }
    }
}
#[test]
fn all_dialects_prepare_numeric_strings_without_arithmetic_methods() {
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        let bytes = patched_root(&source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.intern(b"1").unwrap();
        let b = r.heap.intern(b"4").unwrap();
        let c = r.heap.intern(b"1").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        let method = e
            .register_native(|_, _| panic!("loops do not invoke arithmetic methods"))
            .unwrap();
        metatables::attach(&mut e.runtime.heap, a, b"__add", method);
        assert_eq!(
            e.run(
                entry,
                &[a, b, c, int(99), FALSE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            vec![float(1.0)],
            "{v:?}"
        );
        let marker = RunConfig::default().frame_base + 64;
        let last = e.inner.stores.iter().rposition(|&a| a == marker).unwrap();
        let stores: Vec<_> = e.inner.stores[last + 1..]
            .iter()
            .map(|&a| (a - RunConfig::default().frame_base) / 16)
            .collect();
        assert_eq!(
            stores,
            if v == Version::Lua54 {
                vec![1, 2, 0, 3]
            } else if v == Version::Lua53 {
                vec![1, 2, 0, 0, 3]
            } else if v.is_luajit() {
                vec![0, 1, 2, 3]
            } else {
                vec![0, 1, 2, 0, 0, 3]
            },
            "{v:?}"
        );
    }
}
#[test]
fn modern_raw_integer_index_and_step_keep_integer_limits_and_visible_values() {
    for &source in &NUMBERS[2..4] {
        let v = LuaModule::parse(source).unwrap().header().version;
        let bytes = patched_root(source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        for text in [b"4".as_slice(), b"4.5", b"1e9999", b"0xffffffffffffffff"] {
            let limit = e.runtime.heap.intern(text).unwrap();
            let result = e
                .run(
                    entry,
                    &[int(1), limit, int(1), int(99), FALSE_VALUE],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(
                result,
                vec![if text == b"0xffffffffffffffff" {
                    FALSE_VALUE
                } else {
                    int(1)
                }],
                "{v:?} {text:?}"
            );
        }
    }
}
#[test]
fn conversion_errors_retain_the_versioned_write_prefix() {
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        let bytes = patched_root(&source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        for bad in 0..3 {
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut args = [
                r.heap.intern(b"1").unwrap(),
                r.heap.intern(b"4").unwrap(),
                r.heap.intern(b"1").unwrap(),
                int(99),
                FALSE_VALUE,
            ];
            args[bad] = r.heap.intern(b"bad").unwrap();
            let mut e = RuntimeEnvironment::new(Environment::default(), r);
            assert!(matches!(
                e.run(entry, &args, RunConfig::default()),
                Err(EnvironmentError::ArchitecturalFault { .. })
            ));
            assert_eq!(
                e.runtime.last_error,
                Some(
                    [
                        RuntimeError::ForInitialError,
                        RuntimeError::ForLimitError,
                        RuntimeError::ForStepError
                    ][bad]
                        .clone()
                )
            );
            for (index, &original) in args.iter().enumerate().take(3) {
                let converted = if v == Version::Lua54 {
                    false
                } else if v == Version::Lua53 {
                    index == 1 && bad != 1 || index == 2 && bad == 0
                } else {
                    index < bad
                };
                assert_eq!(
                    arithmetic::slot(&e.inner.state, index as u64),
                    if converted {
                        float(if index == 1 { 4.0 } else { 1.0 })
                    } else {
                        original
                    },
                    "{v:?} bad{bad} slot{index}"
                );
            }
            assert_eq!(arithmetic::slot(&e.inner.state, 3), int(99));
        }
    }
}

fn reference_value(
    e: &mut RuntimeEnvironment<'_, '_, Environment>,
    v: Version,
    text: &str,
) -> u128 {
    if let Some(hex) = text.strip_prefix("s:") {
        let bytes: Vec<_> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        return e.runtime.heap.intern(&bytes).unwrap();
    }
    if let Some(integer) = text.strip_prefix("i:") {
        let n: i64 = integer.parse().unwrap();
        return if matches!(v, Version::Lua53 | Version::Lua54) {
            int(n)
        } else {
            float(n as f64)
        };
    }
    if let Some(hex) = text.strip_prefix("f:") {
        return FLOAT_TAG | u128::from(u64::from_str_radix(hex, 16).unwrap());
    }
    match text {
        "false" => FALSE_VALUE,
        "nil" => 0,
        "table" => e.runtime.heap.new_table().unwrap(),
        _ => panic!("unknown {text}"),
    }
}
#[test]
fn loop_coercion_matches_native_first_iteration_and_error_precedence() {
    let rows: Vec<_> = include_str!("../fixtures/loop-coercion.tsv")
        .lines()
        .filter(|r| !r.starts_with('#'))
        .map(|r| r.split('\t').collect::<Vec<_>>())
        .collect();
    let mut count = 0;
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        let dialect = match v {
            Version::Lua51 => "lua51",
            Version::Lua52 => "lua52",
            Version::Lua53 => "lua53",
            Version::Lua54 => "lua54",
            _ => "luajit21",
        };
        let bytes = patched_root(&source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        for cells in rows.iter().filter(|c| c[0] == dialect) {
            let mut args = vec![];
            for text in &cells[1..4] {
                args.push(reference_value(&mut e, v, text));
            }
            args.extend([int(99), FALSE_VALUE]);
            e.inner.stores.clear();
            let result = e.run(entry, &args, RunConfig::default());
            if let Some(kind) = cells[4].strip_prefix("error:") {
                let error = result.unwrap_err();
                assert!(
                    matches!(error, EnvironmentError::ArchitecturalFault { .. }),
                    "{v:?} {cells:?}: {error:?}"
                );
                if kind == "zero" {
                    assert!(error.to_string().contains("LUA_FOR_STEP_ZERO"));
                } else {
                    assert_eq!(
                        e.runtime.last_error,
                        Some(match kind {
                            "initial" => RuntimeError::ForInitialError,
                            "limit" => RuntimeError::ForLimitError,
                            "step" => RuntimeError::ForStepError,
                            _ => panic!(),
                        }),
                        "{v:?} {cells:?}"
                    );
                }
            } else {
                let actual = result.unwrap_or_else(|err| panic!("{v:?} {cells:?}: {err:?}"));
                let want = if cells[4] == "skip" {
                    FALSE_VALUE
                } else {
                    let (kind, hex) = cells[4].split_once(':').unwrap();
                    (if kind == "i" { INTEGER_TAG } else { FLOAT_TAG })
                        | u128::from(u64::from_str_radix(hex, 16).unwrap())
                };
                assert_eq!(actual, vec![want], "{v:?} {cells:?}");
            }
            count += 1;
        }
    }
    assert!(count > 8000);
}

#[test]
fn parser_order_integer_limit_retries_and_visible_error_prefix_follow_each_vm() {
    use std::sync::Mutex;
    static CALLS: Mutex<Vec<Vec<u8>>> = Mutex::new(vec![]);
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        let bytes = patched_root(&source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.intern(b"1").unwrap();
        let b = r.heap.intern(b"4").unwrap();
        let c = r.heap.intern(b"2").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        e.string_number = |v, s| {
            CALLS.lock().unwrap().push(s.to_vec());
            c_locale_string_number(v, s)
        };
        CALLS.lock().unwrap().clear();
        e.run(
            entry,
            &[a, b, c, int(99), FALSE_VALUE],
            RunConfig::default(),
        )
        .unwrap();
        let expected = if matches!(v, Version::Lua53 | Version::Lua54) {
            [b"4", b"2", b"1"]
        } else {
            [b"1", b"4", b"2"]
        };
        assert_eq!(*CALLS.lock().unwrap(), expected.map(|s| s.to_vec()));
        if !matches!(v, Version::Lua53 | Version::Lua54) {
            continue;
        }
        for (text, count) in [
            (b"4.5".as_slice(), 1),
            (b"1e9999", 2),
            (b"bad", if v == Version::Lua53 { 3 } else { 2 }),
        ] {
            let limit = e.runtime.heap.intern(text).unwrap();
            CALLS.lock().unwrap().clear();
            let result = e.run(
                entry,
                &[int(1), limit, int(1), int(99), FALSE_VALUE],
                RunConfig::default(),
            );
            assert_eq!(CALLS.lock().unwrap().len(), count, "{v:?} {text:?}");
            if text == b"bad" {
                result.unwrap_err();
                assert_eq!(
                    arithmetic::slot(&e.inner.state, 3),
                    if v == Version::Lua54 { int(1) } else { int(99) }
                );
            } else {
                result.unwrap();
            }
        }
        if v == Version::Lua54 {
            CALLS.lock().unwrap().clear();
            let limit = e.runtime.heap.intern(b"bad").unwrap();
            let error = e
                .run(
                    entry,
                    &[int(1), limit, int(0), int(99), FALSE_VALUE],
                    RunConfig::default(),
                )
                .unwrap_err();
            assert!(error.to_string().contains("LUA_FOR_STEP_ZERO"));
            assert!(CALLS.lock().unwrap().is_empty());
            assert_eq!(arithmetic::slot(&e.inner.state, 3), int(99));
        }
    }
}
#[test]
fn modern_nocvts2n_rejects_loop_strings_without_calling_the_parser() {
    for &source in &NUMBERS[2..4] {
        let v = LuaModule::parse(source).unwrap().header().version;
        let bytes = patched_root(source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let limit = r.heap.intern(b"4").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        e.puc_string_to_number = false;
        e.string_number = |_, _| panic!("conversion disabled");
        e.run(
            entry,
            &[int(1), limit, int(1), int(99), FALSE_VALUE],
            RunConfig::default(),
        )
        .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::ForLimitError));
        assert_eq!(
            arithmetic::slot(&e.inner.state, 3),
            if v == Version::Lua54 { int(1) } else { int(99) }
        );
    }
}
#[test]
fn preparation_memory_failures_keep_preceding_conversions_and_restore_registers() {
    use architectura::reference::{BitVector, RegisterEnvironment};
    for &source in &NUMBERS[..4] {
        let v = LuaModule::parse(source).unwrap().header().version;
        let bytes = patched_root(source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let initial = r.heap.intern(b"1").unwrap();
        let limit = r.heap.intern(b"4").unwrap();
        let step = r.heap.intern(b"2").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        e.inner.deny_result_store_after_fp = true;
        let error = e
            .run(
                entry,
                &[initial, limit, step, int(99), FALSE_VALUE],
                RunConfig::default(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("destination denied after FP"));
        assert_eq!(
            arithmetic::slot(&e.inner.state, 0),
            if matches!(v, Version::Lua51 | Version::Lua52) {
                float(1.0)
            } else {
                initial
            }
        );
        assert_eq!(arithmetic::slot(&e.inner.state, 1), float(4.0));
        assert_eq!(arithmetic::slot(&e.inner.state, 2), float(2.0));
        assert_eq!(arithmetic::slot(&e.inner.state, 3), int(99));
        assert_eq!(
            e.read_register(LUA_FRAME).unwrap(),
            BitVector::from_u64(0, 64).unwrap()
        );
        assert_eq!(
            e.read_register(LUA_LINK).unwrap(),
            BitVector::from_u64(0, 64).unwrap()
        );
    }
}

#[test]
fn skipped_preparations_preserve_the_dialects_staged_and_committed_values() {
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        let bytes = patched_root(&source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let initial = r.heap.intern(b"5").unwrap();
        let limit = r.heap.intern(b"4").unwrap();
        let step = r.heap.intern(b"1").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        assert_eq!(
            e.run(
                entry,
                &[initial, limit, step, int(99), FALSE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            vec![FALSE_VALUE]
        );
        let expected = if v == Version::Lua54 {
            [initial, limit, step, int(99)]
        } else if v.is_luajit() {
            [float(5.0), float(4.0), float(1.0), float(5.0)]
        } else {
            [float(4.0), float(4.0), float(1.0), int(99)]
        };
        for (index, want) in expected.into_iter().enumerate() {
            assert_eq!(
                arithmetic::slot(&e.inner.state, index as u64),
                want,
                "{v:?}"
            );
        }
        if matches!(v, Version::Lua53 | Version::Lua54) {
            assert_eq!(
                e.run(
                    entry,
                    &[int(5), limit, int(1), int(99), FALSE_VALUE],
                    RunConfig::default()
                )
                .unwrap(),
                vec![FALSE_VALUE]
            );
            assert_eq!(
                arithmetic::slot(&e.inner.state, 3),
                if v == Version::Lua54 { int(5) } else { int(99) }
            );
            assert_eq!(
                arithmetic::slot(&e.inner.state, 1),
                if v == Version::Lua54 { limit } else { int(4) }
            );
        }
    }
}

#[test]
fn library_and_fp_refusals_preserve_the_integer_preparation_prefix() {
    for &source in &NUMBERS[2..4] {
        let v = LuaModule::parse(source).unwrap().header().version;
        let bytes = patched_root(source, |_| program(v));
        let m = LuaModule::parse(&bytes).unwrap();
        for reject_parser in [false, true] {
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let limit = r.heap.intern(b"4.5").unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            if reject_parser {
                e.string_number =
                    |_, _| Err(EnvironmentError::unsupported("test parser", "refused"));
            }
            assert!(matches!(
                e.run(
                    entry,
                    &[int(1), limit, int(1), int(99), FALSE_VALUE],
                    RunConfig::default()
                ),
                Err(EnvironmentError::Unsupported { .. })
            ));
            assert_eq!(arithmetic::slot(&e.inner, 0), int(1));
            assert_eq!(arithmetic::slot(&e.inner, 1), limit);
            assert_eq!(arithmetic::slot(&e.inner, 2), int(1));
            assert_eq!(
                arithmetic::slot(&e.inner, 3),
                if v == Version::Lua54 { int(1) } else { int(99) }
            );
        }
    }
}

#[test]
fn converted_loop_ports_map_nonzero_windows_and_custom_frame_bases() {
    for source in arithmetic::sources() {
        let v = LuaModule::parse(&source).unwrap().header().version;
        let bytes = patched_root(&source, |_| program_at(v, 1));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let initial = r.heap.intern(b"1").unwrap();
        let limit = r.heap.intern(b"4").unwrap();
        let step = r.heap.intern(b"1").unwrap();
        let mut e = RuntimeEnvironment::new(Environment::default(), r);
        assert_eq!(
            e.run(
                entry,
                &[initial, limit, step, int(99), FALSE_VALUE],
                RunConfig {
                    frame_base: 0x200_0000,
                    ..RunConfig::default()
                }
            )
            .unwrap(),
            vec![float(1.0)],
            "{v:?}"
        );
    }
}
