use super::*;

fn count(bytes: &mut Vec<u8>, version: Version, value: usize) {
    if version == Version::Lua54 {
        assert!(value < 128);
        bytes.push(value as u8 | 0x80);
    } else {
        bytes.extend((value as u32).to_le_bytes());
    }
}

pub(super) fn chunk(version: Version, integer_size: u8, words: &[u32]) -> Vec<u8> {
    assert!(matches!(version, Version::Lua53 | Version::Lua54));
    assert!(matches!(integer_size, 4 | 8));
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
    bytes.extend([4, integer_size, 4]);
    if integer_size == 4 {
        bytes.extend(0x5678i32.to_le_bytes());
    } else {
        bytes.extend(0x5678i64.to_le_bytes());
    }
    bytes.extend(370.5f32.to_bits().to_le_bytes());
    bytes.push(0);
    bytes.push(if version == Version::Lua54 { 0x80 } else { 0 });
    count(&mut bytes, version, 0);
    count(&mut bytes, version, 0);
    bytes.extend([0, 1, 5]);
    let prep = (version == Version::Lua54).then(|| word(version, Code::Varargprep, &[0]));
    count(
        &mut bytes,
        version,
        words.len() + usize::from(prep.is_some()),
    );
    if let Some(prep) = prep {
        bytes.extend(prep.to_le_bytes());
    }
    for &word in words {
        bytes.extend(word.to_le_bytes());
    }
    for _ in 0..4 {
        count(&mut bytes, version, 0);
    }
    if version == Version::Lua54 {
        count(&mut bytes, version, 0);
    }
    count(&mut bytes, version, 0);
    count(&mut bytes, version, 0);
    bytes
}

fn run(version: Version, integer_size: u8, words: &[u32], args: &[u128]) -> Vec<u128> {
    let bytes = chunk(version, integer_size, words);
    let module = LuaModule::parse(&bytes).unwrap();
    assert_eq!(module.header().number_size, 4);
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut environment = RuntimeEnvironment::new(coercion::Environment::default(), runtime);
    environment.run(entry, args, RunConfig::default()).unwrap()
}

fn comparison_program(version: Version, code: Code) -> Vec<u32> {
    let boolean = |slot, value| {
        if version == Version::Lua54 {
            word(
                version,
                if value {
                    Code::Loadtrue
                } else {
                    Code::Loadfalse
                },
                &[slot],
            )
        } else {
            word(version, Code::Loadbool, &[slot, i64::from(value), 0])
        }
    };
    vec![
        word(
            version,
            Code::Vararg,
            if version == Version::Lua54 {
                &[0, 0, 3]
            } else {
                &[0, 3, 0]
            },
        ),
        boolean(2, false),
        boolean(3, true),
        word(
            version,
            code,
            if version == Version::Lua54 {
                &[0, 1, 0, 1]
            } else {
                &[1, 0, 1]
            },
        ),
        word(
            version,
            Code::Jmp,
            if version == Version::Lua54 {
                &[1]
            } else {
                &[0, 1]
            },
        ),
        word(
            version,
            Code::Return,
            &[2, 2, i64::from(version == Version::Lua54)],
        ),
        word(
            version,
            Code::Return,
            &[3, 2, i64::from(version == Version::Lua54)],
        ),
    ]
}

#[test]
fn modern_binary32_arithmetic_uses_integer_and_float_widths() {
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            for (event, a, b, expected) in [
                (6, float(16_777_216.0), float(1.0), float(16_777_216.0)),
                (7, float(1.5), float(0.25), float(1.25)),
                (8, float(1.5), float(0.5), float(0.75)),
                (11, float(1.0), float(3.0), float((1.0f32 / 3.0) as f64)),
                (6, int(7), int(8), int(15)),
                (7, int(7), int(8), int(-1)),
                (8, int(7), int(8), int(56)),
                (6, int(7), float(0.5), float(7.5)),
                (7, float(0.5), int(7), float(-6.5)),
                (8, int(7), float(0.5), float(3.5)),
                (11, int(7), float(2.0), float(3.5)),
            ] {
                let words = arithmetic::program(version, event);
                let actual = run(version, integer_size, &words, &[FALSE_VALUE, a, b]);
                assert_eq!(
                    actual,
                    vec![expected],
                    "{version:?} {integer_size} {event} {a:x} {b:x}"
                );
            }
            if integer_size == 8 {
                let large = (1i64 << 53) + (1i64 << 29) + 1;
                let expected = float((large as f32) as f64);
                let actual = run(
                    version,
                    integer_size,
                    &arithmetic::program(version, 6),
                    &[FALSE_VALUE, int(large), float(0.0)],
                );
                assert_eq!(
                    actual,
                    vec![expected],
                    "{version:?} direct i64 to f32 conversion"
                );
            }
            for (event, a, b, expected) in [
                (9, -7, 3, 2),
                (12, -7, 3, -3),
                (13, -1, 255, 255),
                (16, 1, 3, 8),
            ] {
                let actual = run(
                    version,
                    integer_size,
                    &arithmetic::program(version, event),
                    &[FALSE_VALUE, int(a), int(b)],
                );
                assert_eq!(
                    actual,
                    vec![int(expected)],
                    "{version:?} {integer_size} integer event {event}"
                );
            }
            if integer_size == 4 {
                let actual = run(
                    version,
                    integer_size,
                    &arithmetic::program(version, 6),
                    &[FALSE_VALUE, int(i32::MAX.into()), int(1)],
                );
                assert_eq!(actual, vec![int(i32::MIN.into())]);
            }
        }
    }
}

#[test]
fn modern_binary32_routes_select_static_width_aware_programs() {
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            for (event, route) in [
                (6, LuaRoute::Float32(scalar::ScalarOp::Add)),
                (11, LuaRoute::Float32(scalar::ScalarOp::Div)),
            ] {
                let bytes = chunk(version, integer_size, &arithmetic::program(version, event));
                let module = LuaModule::parse(&bytes).unwrap();
                let function = module.decode_function(module.root_index()).unwrap();
                assert!(function.instructions().iter().any(|i| i.route() == route));
                assert!(function.instructions().iter().any(|i| i.route()
                    == LuaRoute::MixedFloat32(if event == 6 {
                        scalar::ScalarOp::Add
                    } else {
                        scalar::ScalarOp::Div
                    })));
                if event == 6 {
                    assert!(function.instructions().iter().any(|i| i.route()
                        == if integer_size == 4 {
                            LuaRoute::Integer32(scalar::ScalarOp::Add)
                        } else {
                            LuaRoute::Integer(scalar::ScalarOp::Add)
                        }));
                }
            }
        }
    }
}

#[test]
fn modern_binary32_comparisons_preserve_mixed_numeric_order() {
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            for (code, a, b, expected) in [
                (Code::Eq, float(1.25), float(1.25), true),
                (Code::Lt, float(1.25), float(1.5), true),
                (Code::Le, float(1.5), float(1.25), false),
                (Code::Eq, int(16_777_217), float(16_777_216.0), false),
                (Code::Lt, float(16_777_216.0), int(16_777_217), true),
                (Code::Le, int(16_777_217), float(16_777_216.0), false),
            ] {
                let words = comparison_program(version, code);
                let actual = run(version, integer_size, &words, &[a, b]);
                assert_eq!(
                    actual,
                    vec![if expected { TRUE_VALUE } else { FALSE_VALUE }],
                    "{version:?} {integer_size} {code:?}"
                );
            }
        }
    }
}

#[test]
fn lua54_binary32_immediate_greater_comparisons_use_binary32() {
    for integer_size in [4, 8] {
        for (code, value, expected) in [
            (Code::Gti, -1.5, true),
            (Code::Gti, -2.0, false),
            (Code::Gei, -2.0, true),
            (Code::Gei, -2.5, false),
            (Code::Gti, f64::NAN, false),
        ] {
            let mut words = comparison_program(Version::Lua54, Code::Eq);
            words[3] = word(Version::Lua54, code, &[0, 125, 0, 1]);
            let actual = run(Version::Lua54, integer_size, &words, &[float(value)]);
            assert_eq!(
                actual,
                vec![if expected { TRUE_VALUE } else { FALSE_VALUE }],
                "{integer_size} {code:?} {value}"
            );
        }
    }
}

#[test]
fn modern_binary32_modulo_and_floor_division_keep_lua_number_width() {
    let tiny = f32::from_bits(1) as f64;
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            for (event, a, b, expected) in [
                (9, float(-7.0), float(3.0), float(2.0)),
                (9, float(7.0), float(-3.0), float(-2.0)),
                (12, float(-7.0), float(3.0), float(-3.0)),
                (12, float(1.0), float(0.1f32 as f64), float(10.0)),
                (9, int(-7), float(3.0), float(2.0)),
                (12, float(-7.0), int(3), float(-3.0)),
                (
                    9,
                    float(tiny),
                    float(-2.0 * tiny),
                    float(if version == Version::Lua54 {
                        -tiny
                    } else {
                        tiny
                    }),
                ),
            ] {
                let words = arithmetic::program(version, event);
                let actual = run(version, integer_size, &words, &[FALSE_VALUE, a, b]);
                assert_eq!(
                    actual,
                    vec![expected],
                    "{version:?} {integer_size} event {event} {a:x} {b:x}"
                );
            }
        }
    }
}

fn loop_program(version: Version) -> Vec<u32> {
    let vararg = word(
        version,
        Code::Vararg,
        if version == Version::Lua54 {
            &[0, 0, 4]
        } else {
            &[0, 4, 0]
        },
    );
    let prep = word(version, Code::Forprep, &[0, 1]);
    let body = word(version, Code::Move, &[4, 3, 0]);
    let step = word(
        version,
        Code::Forloop,
        if version == Version::Lua54 {
            &[0, 2]
        } else {
            &[0, -2]
        },
    );
    let ret = word(
        version,
        Code::Return,
        &[4, 2, i64::from(version == Version::Lua54)],
    );
    vec![vararg, prep, body, step, ret]
}

#[test]
fn modern_binary32_numeric_loops_use_narrow_float_and_integer_routes() {
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            let words = loop_program(version);
            let bytes = chunk(version, integer_size, &words);
            let module = LuaModule::parse(&bytes).unwrap();
            let function = module.decode_function(module.root_index()).unwrap();
            assert!(function.instructions().iter().any(|i| i.route()
                == LuaRoute::Loop(if version == Version::Lua54 {
                    loops::LoopRoute::FloatPrep54Narrow
                } else {
                    loops::LoopRoute::FloatPrep53Narrow
                })));
            assert!(function
                .instructions()
                .iter()
                .any(|i| i.route() == LuaRoute::Loop(loops::LoopRoute::FloatStep32)));
            assert!(function.instructions().iter().any(|i| i.route()
                == LuaRoute::Loop(if version == Version::Lua54 {
                    loops::LoopRoute::MixedPrep54Narrow
                } else {
                    loops::LoopRoute::MixedPrep53Narrow
                })));
            for (initial, limit, step, expected) in [
                (float(1.0), float(3.0), float(1.0), float(3.0)),
                (float(3.0), float(1.0), float(-1.0), float(1.0)),
                (int(1), float(3.0), float(1.0), float(3.0)),
                (float(1.0), int(3), float(1.0), float(3.0)),
                (int(1), int(3), int(1), int(3)),
            ] {
                let actual = run(version, integer_size, &words, &[initial, limit, step]);
                assert_eq!(
                    actual,
                    vec![expected],
                    "{version:?} {integer_size} {initial:x} {limit:x} {step:x}"
                );
            }
        }
    }
}

fn sentinel_power32(_: u32, _: u32) -> Result<u32, EnvironmentError> {
    Ok(9.25f32.to_bits())
}

#[test]
fn modern_binary32_power_uses_target_powf_and_lua54_square_fast_path() {
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            for (left, exponent, expected) in [
                (
                    float(3.5),
                    float(2.0),
                    if version == Version::Lua54 {
                        float(12.25)
                    } else {
                        float(9.25)
                    },
                ),
                (float(3.5), float(3.0), float(9.25)),
                (int(3), float(3.0), float(9.25)),
            ] {
                let bytes = chunk(version, integer_size, &arithmetic::program(version, 10));
                let module = LuaModule::parse(&bytes).unwrap();
                let function = module.decode_function(module.root_index()).unwrap();
                assert!(function
                    .instructions()
                    .iter()
                    .any(|i| i.route() == LuaRoute::Float32ModernPow));
                assert!(function
                    .instructions()
                    .iter()
                    .any(|i| i.route() == LuaRoute::MixedFloat32ModernPow));
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut environment =
                    RuntimeEnvironment::new(coercion::Environment::default(), runtime);
                environment.power32 = sentinel_power32;
                let actual = environment
                    .run(entry, &[FALSE_VALUE, left, exponent], RunConfig::default())
                    .unwrap();
                assert_eq!(
                    actual,
                    vec![expected],
                    "{version:?} {integer_size} {left:x} {exponent:x}"
                );
            }
        }
    }
}

#[test]
fn modern_binary32_string_arithmetic_replays_narrow_numeric_routes() {
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            let mut cases: Vec<(u64, &[u8], u128, u128)> = vec![
                (6, b"7.0".as_slice(), float(0.5), float(7.5)),
                (9, b"7.0", float(3.0), float(1.0)),
                (12, b"7.0", float(3.0), float(2.0)),
                (10, b"3.5", float(2.0), float(12.25)),
            ];
            if integer_size == 4 {
                cases.extend([
                    (6, b"2147483648".as_slice(), int(0), float(2147483648.0)),
                    (
                        6,
                        b"0xffffffff".as_slice(),
                        int(1),
                        if version == Version::Lua53 {
                            float(0.0)
                        } else {
                            int(0)
                        },
                    ),
                ]);
            }
            if version == Version::Lua53 {
                cases.push((13, b"7.0", int(3), int(3)));
            }
            let large_text = format!("{}", (1i64 << 53) + (1i64 << 29) + 1);
            if integer_size == 8 {
                let rounded = (((1i64 << 53) + (1i64 << 29) + 1) as f32) as f64;
                cases.push((6, large_text.as_bytes(), float(0.0), float(rounded)));
            }
            for (event, source, right, expected) in cases {
                let bytes = chunk(version, integer_size, &arithmetic::program(version, event));
                let module = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let value = runtime.heap.intern(source).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut environment =
                    RuntimeEnvironment::new(coercion::Environment::default(), runtime);
                if version == Version::Lua54 {
                    environment.install_lua54_string_arithmetic().unwrap();
                }
                let actual = environment
                    .run(entry, &[FALSE_VALUE, value, right], RunConfig::default())
                    .unwrap_or_else(|e| panic!("{version:?} {integer_size} event {event}: {e:?}"));
                assert_eq!(
                    actual,
                    vec![expected],
                    "{version:?} {integer_size} event {event}"
                );
            }
        }
    }
}

#[test]
fn modern_binary32_loop_coercion_narrows_string_controls() {
    for version in [Version::Lua53, Version::Lua54] {
        for integer_size in [4, 8] {
            let words = loop_program(version);
            let bytes = chunk(version, integer_size, &words);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let initial = runtime.heap.intern(b"1.5").unwrap();
            let limit = runtime.heap.intern(b"3.5").unwrap();
            let step = runtime.heap.intern(b"1").unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment =
                RuntimeEnvironment::new(coercion::Environment::default(), runtime);
            let actual = environment
                .run(entry, &[initial, limit, step], RunConfig::default())
                .unwrap();
            assert_eq!(actual, vec![float(3.5)], "{version:?} {integer_size}");
            let rounded_limit = environment.runtime.heap.intern(b"1.99999999").unwrap();
            let actual = environment
                .run(
                    entry,
                    &[int(2), rounded_limit, int(1)],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(
                actual,
                vec![int(2)],
                "{version:?} {integer_size} rounded limit"
            );
        }
    }
}

#[test]
fn modern_binary32_loop_coercion_converts_large_integers_directly() {
    let large = (1i64 << 53) + (1i64 << 29) + 1;
    let rounded = (large as f32) as f64;
    let limit_text = format!("{rounded:.0}");
    for version in [Version::Lua53, Version::Lua54] {
        let mut words = loop_program(version);
        words[2] = word(
            version,
            Code::Return,
            &[3, 2, i64::from(version == Version::Lua54)],
        );
        let bytes = chunk(version, 8, &words);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let limit = runtime.heap.intern(limit_text.as_bytes()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut environment = RuntimeEnvironment::new(coercion::Environment::default(), runtime);
        let actual = environment
            .run(
                entry,
                &[int(large), limit, float(1.0)],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(actual, vec![float(rounded)], "{version:?}");
    }
}
