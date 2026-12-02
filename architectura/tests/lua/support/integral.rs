use super::coercion::Environment;
use super::*;

pub(super) fn chunk(version: Version, width: u8, code: Code) -> Vec<u8> {
    let mut bytes = vec![
        27,
        b'L',
        b'u',
        b'a',
        if version == Version::Lua51 {
            0x51
        } else {
            0x52
        },
        0,
        1,
        4,
        8,
        4,
        width,
        1,
    ];
    if version == Version::Lua52 {
        bytes.extend(b"\x19\x93\r\n\x1a\n");
    } else {
        bytes.extend([0u8; 8]);
    }
    bytes.extend([0u8; 8]);
    if version == Version::Lua51 {
        bytes.push(0);
    }
    bytes.extend([2, 0, 3]);
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(word(version, code, &[0, 0, 1]).to_le_bytes());
    bytes.extend(word(version, Code::Return, &[0, 2]).to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    if version == Version::Lua52 {
        bytes.extend([0u8; 12]);
    }
    bytes.extend([0u8; 12]);
    bytes
}

pub(super) fn loop_chunk(version: Version, width: u8, words: &[u32]) -> Vec<u8> {
    assert!(matches!(version, Version::Lua51 | Version::Lua52));
    assert!(matches!(width, 4 | 8));
    let mut bytes = vec![
        27,
        b'L',
        b'u',
        b'a',
        if version == Version::Lua51 {
            0x51
        } else {
            0x52
        },
        0,
        1,
        4,
        8,
        4,
        width,
        1,
    ];
    if version == Version::Lua52 {
        bytes.extend(b"\x19\x93\r\n\x1a\n");
    } else {
        bytes.extend([0u8; 8]);
    }
    bytes.extend([0u8; 8]);
    if version == Version::Lua51 {
        bytes.push(0);
    }
    bytes.extend([5, 0, 6]);
    bytes.extend((words.len() as u32).to_le_bytes());
    for &word in words {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend(0u32.to_le_bytes()); // constants
    bytes.extend(0u32.to_le_bytes()); // children
    if version == Version::Lua52 {
        bytes.extend([0u8; 12]);
    }
    bytes.extend([0u8; 12]);
    bytes
}

fn number(value: i64) -> u128 {
    INTEGER_TAG | u128::from(value as u64)
}

fn target_number(
    _version: Version,
    _width: u8,
    source: &[u8],
) -> Result<Option<i64>, EnvironmentError> {
    Ok(std::str::from_utf8(source)
        .ok()
        .and_then(|source| source.parse::<i64>().ok()))
}

#[test]
fn integral_string_library_uses_integral_scanner_and_width() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let source = chunk(version, width, Code::Move);
            let module = LuaModule::parse(&source).unwrap();
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(Environment::default(), runtime);
            e.integral_string_number = Some(target_number);
            e.string_number = |_, _| panic!("floating parser must be bypassed");
            e.string_number_with_fp = Some(|_, _| panic!("FP scanner must be bypassed"));
            let sub = e.register_string_sub().unwrap();
            let format = e.register_string_format().unwrap();
            let text = e.runtime.heap.intern(b"abcd").unwrap();
            let index = e.runtime.heap.intern(b"2").unwrap();
            let result = e.run(sub, &[text, index], RunConfig::default()).unwrap();
            assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"bcd");
            let spec = e.runtime.heap.intern(b"%d").unwrap();
            let decimal = e.runtime.heap.intern(b"42").unwrap();
            let result = e
                .run(format, &[spec, decimal], RunConfig::default())
                .unwrap();
            assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"42");
            let invalid = e.runtime.heap.intern(b"invalid").unwrap();
            assert!(e.run(sub, &[text, invalid], RunConfig::default()).is_err());
            if width == 4 {
                let overflow = e.runtime.heap.intern(b"2147483648").unwrap();
                assert!(matches!(
                    e.run(format, &[spec, overflow], RunConfig::default()),
                    Err(EnvironmentError::Failure { .. })
                ));
            }
        }
    }
}

fn target_format(_version: Version, width: u8, number: i64) -> Result<Vec<u8>, EnvironmentError> {
    Ok(format!("{width}:{number}").into_bytes())
}

fn refusing_format(
    _version: Version,
    _width: u8,
    _number: i64,
) -> Result<Vec<u8>, EnvironmentError> {
    Err(EnvironmentError::failure(
        "test integral formatter",
        "conversion refused",
    ))
}

fn target_arithmetic(
    _version: Version,
    width: u8,
    event: u64,
    left: i64,
    right: i64,
) -> Result<i64, EnvironmentError> {
    let result = match event {
        6 => left.wrapping_add(right),
        7 => left.wrapping_sub(right),
        8 => left.wrapping_mul(right),
        9 => left
            .checked_rem(right)
            .ok_or_else(|| EnvironmentError::failure("test integral", "invalid remainder"))?,
        10 if (0..=32).contains(&right) => left.wrapping_pow(right as u32),
        11 => left
            .checked_div(right)
            .ok_or_else(|| EnvironmentError::failure("test integral", "invalid division"))?,
        18 => left.wrapping_neg(),
        _ => {
            return Err(EnvironmentError::failure(
                "test integral",
                "unsupported event",
            ))
        }
    };
    Ok(if width == 4 {
        i64::from(result as i32)
    } else {
        result
    })
}

fn out_of_width_number(
    _version: Version,
    _width: u8,
    _source: &[u8],
) -> Result<Option<i64>, EnvironmentError> {
    Ok(Some(i64::MAX))
}

fn out_of_width_result(
    _version: Version,
    _width: u8,
    _event: u64,
    _left: i64,
    _right: i64,
) -> Result<i64, EnvironmentError> {
    Ok(i64::MAX)
}

#[test]
fn integral_number_runtime_executes_core_arithmetic_and_preserves_method_fallback() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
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
            let bytes = chunk(version, width, Code::Add);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            assert_eq!(
                environment
                    .run(entry, &[number(maximum), number(1)], RunConfig::default())
                    .unwrap(),
                vec![number(minimum)],
                "{version:?} width={width}"
            );

            let method = environment
                .register_native(|_, _| Ok(vec![TRUE_VALUE]))
                .unwrap();
            let table = environment.runtime.heap.new_table().unwrap();
            metatables::attach(&mut environment.runtime.heap, table, b"__add", method);
            assert_eq!(
                environment
                    .run(entry, &[number(1), table], RunConfig::default())
                    .unwrap(),
                vec![TRUE_VALUE],
                "{version:?} width={width} metamethod"
            );
            let text = environment.runtime.heap.intern(b"4").unwrap();
            assert!(environment
                .run(entry, &[number(1), text], RunConfig::default())
                .is_err());
            assert_eq!(
                environment
                    .run(entry, &[text, table], RunConfig::default())
                    .unwrap(),
                vec![TRUE_VALUE]
            );

            let bytes = chunk(version, width, Code::Div);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            assert!(environment
                .run(entry, &[number(4), number(2)], RunConfig::default())
                .is_err());
        }
    }
}

#[test]
fn integral_target_bindings_supply_macros_and_numeric_text() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            for (code, left, right, expected, text_on_left, text_on_right) in [
                (Code::Div, -7, 3, -2, false, false),
                (Code::Mod, -7, 3, -1, false, true),
                (Code::Pow, 2, 5, 32, false, false),
                (Code::Add, 4, 2, 6, true, false),
            ] {
                let bytes = chunk(version, width, code);
                let module = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let left = if text_on_left {
                    runtime.heap.intern(left.to_string().as_bytes()).unwrap()
                } else {
                    number(left)
                };
                let right = if text_on_right {
                    runtime.heap.intern(right.to_string().as_bytes()).unwrap()
                } else {
                    number(right)
                };
                let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
                environment.integral_string_number = Some(target_number);
                environment.integral_arithmetic = Some(target_arithmetic);
                assert_eq!(
                    environment
                        .run(entry, &[left, right], RunConfig::default())
                        .unwrap(),
                    vec![number(expected)],
                    "{version:?} width={width} {code:?}"
                );
            }
            let bytes = chunk(version, width, Code::Add);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let text = runtime.heap.intern(b"notnum").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.integral_string_number = Some(target_number);
            environment.integral_arithmetic = Some(target_arithmetic);
            let method = environment
                .register_native(|_, _| Ok(vec![TRUE_VALUE]))
                .unwrap();
            metatables::attach(&mut environment.runtime.heap, text, b"__add", method);
            assert_eq!(
                environment
                    .run(entry, &[text, number(2)], RunConfig::default())
                    .unwrap(),
                vec![TRUE_VALUE],
                "{version:?} width={width} scanner refusal"
            );
        }
    }
}

#[test]
fn integral_target_bindings_reject_noncanonical_32_bit_results() {
    for version in [Version::Lua51, Version::Lua52] {
        let bytes = chunk(version, 4, Code::Div);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
        environment.integral_arithmetic = Some(out_of_width_result);
        assert!(environment
            .run(entry, &[number(4), number(2)], RunConfig::default())
            .is_err());
        assert_eq!(arithmetic::slot(&environment.inner.state, 0), number(4));

        let bytes = chunk(version, 4, Code::Add);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let text = runtime.heap.intern(b"4").unwrap();
        let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
        environment.integral_string_number = Some(out_of_width_number);
        environment.integral_arithmetic = Some(target_arithmetic);
        assert!(environment
            .run(entry, &[text, number(2)], RunConfig::default())
            .is_err());
        assert_eq!(arithmetic::slot(&environment.inner.state, 0), text);
    }
}

#[test]
fn integral_number_runtime_loops_use_target_numeric_text_and_ordered_commits() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let bytes = loop_chunk(
                version,
                width,
                &[
                    word(version, Code::Forprep, &[0, 1]),
                    word(version, Code::Return, &[3, 2]),
                    word(version, Code::Forloop, &[0, -2]),
                    word(version, Code::Return, &[4, 2]),
                ],
            );
            let module = LuaModule::parse(&bytes).unwrap();
            for (init, limit, step, expected) in [
                (1, 3, 1, number(1)),
                (3, 1, -1, number(3)),
                (4, 3, 1, FALSE_VALUE),
            ] {
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let initial = runtime.heap.intern(init.to_string().as_bytes()).unwrap();
                let bound = runtime.heap.intern(limit.to_string().as_bytes()).unwrap();
                let stride = runtime.heap.intern(step.to_string().as_bytes()).unwrap();
                let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
                environment.integral_string_number = Some(target_number);
                let result = environment
                    .run(
                        entry,
                        &[initial, bound, stride, number(0), FALSE_VALUE],
                        RunConfig::default(),
                    )
                    .unwrap();
                assert_eq!(result, vec![expected], "{version:?} width={width}");
            }

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let initial = runtime.heap.intern(b"1").unwrap();
            let invalid = runtime.heap.intern(b"bad").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.integral_string_number = Some(target_number);
            assert!(environment
                .run(
                    entry,
                    &[initial, invalid, number(1), number(0), FALSE_VALUE],
                    RunConfig::default(),
                )
                .is_err());
            assert_eq!(arithmetic::slot(&environment.inner.state, 0), number(1));
            assert_eq!(arithmetic::slot(&environment.inner.state, 1), invalid);

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let initial = runtime.heap.intern(b"1").unwrap();
            let bound = runtime.heap.intern(b"3").unwrap();
            let invalid = runtime.heap.intern(b"bad").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.integral_string_number = Some(target_number);
            assert!(environment
                .run(
                    entry,
                    &[initial, bound, invalid, number(0), FALSE_VALUE],
                    RunConfig::default(),
                )
                .is_err());
            assert_eq!(arithmetic::slot(&environment.inner.state, 0), number(1));
            assert_eq!(arithmetic::slot(&environment.inner.state, 1), number(3));
            assert_eq!(arithmetic::slot(&environment.inner.state, 2), invalid);

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.integral_string_number = Some(target_number);
            assert!(environment
                .run(
                    entry,
                    &[
                        FLOAT_TAG | u128::from(1.0f64.to_bits()),
                        number(3),
                        number(1),
                        number(0),
                        FALSE_VALUE,
                    ],
                    RunConfig::default(),
                )
                .is_err());

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let initial = runtime.heap.intern(b"1").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            assert!(environment
                .run(
                    entry,
                    &[initial, number(3), number(1), number(0), FALSE_VALUE],
                    RunConfig::default(),
                )
                .is_err());
        }
    }
}

#[test]
fn integral_number_concat_uses_target_format_without_speculative_writes() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let bytes = loop_chunk(
                version,
                width,
                &[
                    word(version, Code::Concat, &[0, 0, 1]),
                    word(version, Code::Return, &[0, 2]),
                ],
            );
            let module = LuaModule::parse(&bytes).unwrap();

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let left = runtime.heap.intern(b"a").unwrap();
            let right = runtime.heap.intern(b"b").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            let result = environment
                .run(entry, &[left, right], RunConfig::default())
                .unwrap();
            assert_eq!(environment.runtime.heap.string(result[0]).unwrap(), b"ab");

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let suffix = runtime.heap.intern(b"x").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            assert!(environment
                .run(entry, &[number(-7), suffix], RunConfig::default())
                .is_err());
            assert_eq!(arithmetic::slot(&environment.inner.state, 0), number(-7));

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let suffix = runtime.heap.intern(b"x").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.integral_number_string = Some(refusing_format);
            assert!(environment
                .run(entry, &[number(-7), suffix], RunConfig::default())
                .is_err());
            assert_eq!(arithmetic::slot(&environment.inner.state, 0), number(-7));

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let suffix = runtime.heap.intern(b"x").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.integral_number_string = Some(target_format);
            let result = environment
                .run(entry, &[number(-7), suffix], RunConfig::default())
                .unwrap();
            assert_eq!(
                environment.runtime.heap.string(result[0]).unwrap(),
                format!("{width}:-7x").as_bytes()
            );

            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let prefix = runtime.heap.intern(b"x").unwrap();
            let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
            environment.integral_number_string = Some(target_format);
            let result = environment
                .run(entry, &[prefix, number(12)], RunConfig::default())
                .unwrap();
            assert_eq!(
                environment.runtime.heap.string(result[0]).unwrap(),
                format!("x{width}:12").as_bytes()
            );

            if width == 4 {
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let suffix = runtime.heap.intern(b"x").unwrap();
                let mut environment = RuntimeEnvironment::new(Environment::default(), runtime);
                environment.integral_number_string = Some(target_format);
                assert!(environment
                    .run(entry, &[number(i64::MAX), suffix], RunConfig::default())
                    .is_err());
                assert_eq!(
                    arithmetic::slot(&environment.inner.state, 0),
                    number(i64::MAX)
                );
            }
        }
    }
}
