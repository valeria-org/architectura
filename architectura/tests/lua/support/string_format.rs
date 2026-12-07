use super::*;
use architectura::reference::{BitVector, FloatingPointEnvironment, FloatingPointRequest};
use architectura_core::{FpExceptionFlags, RoundMode};

fn legacy_format_profile(
    fp: &mut dyn FloatingPointEnvironment,
    version: Version,
    source: BitVector,
    integer_bits: u16,
    unsigned: bool,
) -> Result<Option<u64>, EnvironmentError> {
    let n = if source.bits() == 32 {
        f64::from(f32::from_bits(source.low_u64() as u32))
    } else {
        f64::from_bits(source.low_u64())
    };
    let signed = !unsigned || n < 0.0;
    let (result, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::ToInteger {
        value: source,
        to_bits: integer_bits,
        signed,
        round: RoundMode::Zero,
    })?;
    let high = if integer_bits == 32 {
        4294967296.0
    } else {
        18446744073709551616.0
    };
    let signed_low = if integer_bits == 32 {
        f64::from(i32::MIN)
    } else {
        -9223372036854775808.0
    };
    let signed_high = if integer_bits == 32 {
        2147483648.0
    } else {
        9223372036854775808.0
    };
    let truncated = n.trunc();
    if version == Version::Lua52
        && (!n.is_finite()
            || if unsigned {
                truncated < 0.0 || truncated >= high
            } else {
                truncated < signed_low || truncated >= signed_high
            })
    {
        return Ok(None);
    }
    Ok(Some(result.low_u64()))
}

fn wrong_legacy_lua_integer(
    _fp: &mut dyn FloatingPointEnvironment,
    _version: Version,
    _source: BitVector,
    _integer_bits: u16,
) -> Result<i64, EnvironmentError> {
    Err(EnvironmentError::unsupported(
        "wrong legacy callback",
        "called",
    ))
}

fn malformed_legacy_format(
    _fp: &mut dyn FloatingPointEnvironment,
    _version: Version,
    _source: BitVector,
    _integer_bits: u16,
    _unsigned: bool,
) -> Result<Option<u64>, EnvironmentError> {
    Ok(Some(u64::MAX))
}

fn checked_output<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    callable: u128,
    format: &[u8],
    values: &[u128],
) -> Vec<u8> {
    let fmt = e.runtime.heap.intern(format).unwrap();
    let mut args = vec![fmt];
    args.extend_from_slice(values);
    let returned = e.run(callable, &args, RunConfig::default()).unwrap();
    e.runtime.heap.string(returned[0]).unwrap().to_vec()
}

fn hex(text: &str) -> Vec<u8> {
    text.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u8::from_str_radix(std::str::from_utf8(bytes).unwrap(), 16).unwrap())
        .collect()
}

fn fixture_argument<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    argument: &serde_json::Value,
) -> u128 {
    let payload = argument[1].as_str().unwrap();
    match argument[0].as_str().unwrap() {
        "i" => int(payload.parse().unwrap()),
        "f" => float(payload.parse().unwrap()),
        "s" => e.runtime.heap.intern(&hex(payload)).unwrap(),
        "n" => 0,
        "b" => {
            if payload == "true" {
                TRUE_VALUE
            } else {
                FALSE_VALUE
            }
        }
        _ => unreachable!(),
    }
}

#[test]
fn puc_string_format_text_integer_quotes_and_binary_bytes_match_native() {
    for (index, source) in NUMBERS[..4].iter().enumerate() {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        // The Lua 5.1/5.2 oracle binaries were built with a 32-bit C long.
        e.string_pack_profile.long_size = 4;
        let format = e.register_string_format().unwrap();
        let a = e.runtime.heap.intern(b"A").unwrap();
        let binary = e.runtime.heap.intern(b"a\0b").unwrap();
        let quote = e.runtime.heap.intern(b"A\0B\n\r\\\"\x7f9").unwrap();
        let abc = e.runtime.heap.intern(b"abcdef").unwrap();
        let abcde = e.runtime.heap.intern(b"abcde").unwrap();
        let ab = e.runtime.heap.intern(b"ab").unwrap();
        let cases: Vec<(&[u8], Vec<u128>, Vec<u8>)> = vec![
            (b"[%5d]", vec![int(42)], b"[   42]".to_vec()),
            (b"[%-8s]", vec![a], b"[A       ]".to_vec()),
            (
                b"%q",
                vec![quote],
                if index == 0 {
                    hex("22415c303030425c0a5c725c5c5c227f3922")
                } else {
                    hex("22415c30425c0a5c31335c5c5c225c3132373922")
                },
            ),
            (b"%.2s", vec![abc], b"ab".to_vec()),
            (b"%#x", vec![int(255)], b"0xff".to_vec()),
            (b"%08d", vec![int(-42)], b"-0000042".to_vec()),
            (b"%+.4d", vec![int(42)], b"+0042".to_vec()),
            (b"%#o", vec![int(8)], b"010".to_vec()),
            (b"%#.3o", vec![int(8)], b"010".to_vec()),
            (b"%#.0o", vec![int(0)], b"0".to_vec()),
            (
                b"%c",
                vec![int(0)],
                if index == 0 { vec![] } else { vec![0] },
            ),
            (b"%5c", vec![int(65)], b"    A".to_vec()),
            (b"a%%b", vec![], b"a%b".to_vec()),
            (b"hi\0%s", vec![ab], b"hi\0ab".to_vec()),
            (b"%-5.3s", vec![abcde], b"abc  ".to_vec()),
            (
                b"%s",
                vec![binary],
                if index < 2 {
                    b"a".to_vec()
                } else {
                    b"a\0b".to_vec()
                },
            ),
            (
                b"%q",
                vec![int(0)],
                if index < 2 {
                    b"\"0\"".to_vec()
                } else {
                    b"0".to_vec()
                },
            ),
        ];
        for (spec, values, expected) in cases {
            assert_eq!(
                checked_output(&mut e, format, spec, &values),
                expected,
                "{index} {spec:?}"
            );
        }
        if index > 0 {
            assert_eq!(checked_output(&mut e, format, b"%s", &[0]), b"nil");
        }
        if index == 0 {
            assert_eq!(
                checked_output(&mut e, format, b"%u", &[int(-1)]),
                b"4294967295"
            );
        } else if index >= 2 {
            assert_eq!(
                checked_output(&mut e, format, b"%u", &[int(-1)]),
                b"18446744073709551615"
            );
        }
    }
}

#[test]
fn legacy_format_uses_direct_c_casts_separate_from_lua_integer() {
    for (version, source) in [(Version::Lua51, NUMBERS[0]), (Version::Lua52, NUMBERS[1])] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        e.legacy_lua_integer_bits = Some(64);
        e.legacy_lua_integer_conversion_with_fp = Some(wrong_legacy_lua_integer);
        e.string_pack_profile.long_size = 4;
        let format = e.register_string_format().unwrap();

        assert_eq!(
            checked_output(&mut e, format, b"%d", &[float(42.75)]),
            b"42"
        );
        assert!(matches!(
            e.inner.requests.last(),
            Some(FloatingPointRequest::ToInteger {
                to_bits: 32,
                signed: true,
                ..
            })
        ));
        assert_eq!(checked_output(&mut e, format, b"%u", &[float(3.75)]), b"3");
        assert!(matches!(
            e.inner.requests.last(),
            Some(FloatingPointRequest::ToInteger {
                to_bits: 32,
                signed: false,
                ..
            })
        ));
        if version == Version::Lua51 {
            assert_eq!(
                checked_output(&mut e, format, b"%u", &[float(-1.75)]),
                b"4294967295"
            );
            assert_eq!(checked_output(&mut e, format, b"%c", &[float(65.75)]), b"A");
            assert!(matches!(
                e.inner.requests.last(),
                Some(FloatingPointRequest::ToInteger {
                    to_bits: 32,
                    signed: true,
                    ..
                })
            ));
        } else {
            assert_eq!(checked_output(&mut e, format, b"%u", &[float(-0.75)]), b"0");
            assert_eq!(
                checked_output(&mut e, format, b"%d", &[float(-2147483648.75)]),
                b"-2147483648"
            );
            assert_eq!(
                checked_output(&mut e, format, b"%d", &[float(2147483647.75)]),
                b"2147483647"
            );
            assert_eq!(
                checked_output(&mut e, format, b"%u", &[float(4294967295.75)]),
                b"4294967295"
            );
            let fmt = e.runtime.heap.intern(b"%u").unwrap();
            let error = e
                .run(format, &[fmt, float(-1.75)], RunConfig::default())
                .unwrap_err();
            let raised = e.raised_value(&error).unwrap().unwrap();
            assert_eq!(
                e.runtime.heap.string(raised).unwrap(),
                b"bad argument #2 to 'string.format' (not a non-negative number in proper range)"
            );
            e.legacy_lua_integer_conversion_with_fp = None;
            assert_eq!(checked_output(&mut e, format, b"%c", &[float(65.75)]), b"A");
            assert!(matches!(
                e.inner.requests.last(),
                Some(FloatingPointRequest::ToInteger {
                    to_bits: 64,
                    signed: true,
                    ..
                })
            ));
        }
        let fmt = e.runtime.heap.intern(b"%d").unwrap();
        let over = e.run(format, &[fmt, float(2147483648.0)], RunConfig::default());
        if version == Version::Lua51 {
            assert!(
                matches!(over, Err(EnvironmentError::Unsupported { surface, .. }) if surface == "Lua string.format integer")
            );
        } else {
            assert!(e.raised_value(&over.unwrap_err()).unwrap().is_some());
        }

        e.legacy_format_integer_conversion_with_fp = Some(legacy_format_profile);
        e.inner.requests.clear();
        e.inner.statuses.clear();
        if version == Version::Lua52 {
            assert_eq!(checked_output(&mut e, format, b"%u", &[float(-0.75)]), b"0");
            e.inner.requests.clear();
            e.inner.statuses.clear();
        }
        let nan = e.run(format, &[fmt, float(f64::NAN)], RunConfig::default());
        if version == Version::Lua51 {
            let value = nan.unwrap();
            assert_eq!(e.runtime.heap.string(value[0]).unwrap(), b"-2147483648");
        } else {
            assert!(e.raised_value(&nan.unwrap_err()).unwrap().is_some());
        }
        assert_eq!(e.inner.statuses, [FpExceptionFlags::INVALID.bits()]);
        assert!(matches!(
            e.inner.requests.last(),
            Some(FloatingPointRequest::ToInteger {
                to_bits: 32,
                signed: true,
                ..
            })
        ));

        e.inner.requests.clear();
        e.inner.statuses.clear();
        assert_eq!(checked_output(&mut e, format, b"%u", &[float(3.75)]), b"3");
        assert_eq!(e.inner.statuses, [FpExceptionFlags::INEXACT.bits()]);
        e.inner.requests.clear();
        e.inner.statuses.clear();
        e.inner.reject_at = Some(1);
        assert!(matches!(
            e.run(format, &[fmt, float(2.75)], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
        ));
        e.inner.reject_at = None;
        e.legacy_format_integer_conversion_with_fp = Some(malformed_legacy_format);
        assert!(matches!(
            e.run(format, &[fmt, float(2.0)], RunConfig::default()),
            Err(EnvironmentError::Failure { surface, .. }) if surface == "Lua string.format integer"
        ));
    }

    let source = super::integral::chunk(Version::Lua51, 8, Code::Move);
    let module = LuaModule::parse(&source).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    e.string_pack_profile.long_size = 4;
    let format = e.register_string_format().unwrap();
    assert_eq!(
        checked_output(&mut e, format, b"%d", &[int(2147483648)]),
        b"-2147483648"
    );
    assert_eq!(
        checked_output(&mut e, format, b"%u", &[int(-1)]),
        b"4294967295"
    );
    assert!(e.inner.requests.is_empty());
    e.legacy_format_integer_size = Some(8);
    assert_eq!(
        checked_output(&mut e, format, b"%d", &[int(2147483648)]),
        b"2147483648"
    );

    let module = LuaModule::parse(NUMBERS[0]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
    e.string_pack_profile.long_size = 4;
    e.legacy_format_integer_size = Some(8);
    let format = e.register_string_format().unwrap();
    assert_eq!(
        checked_output(&mut e, format, b"%d", &[float(2147483648.75)]),
        b"2147483648"
    );
    assert!(matches!(
        e.inner.requests.last(),
        Some(FloatingPointRequest::ToInteger { to_bits: 64, .. })
    ));
}

fn test_float(_version: Version, spec: &[u8], value: f64) -> Result<Vec<u8>, EnvironmentError> {
    if spec == b"%0.2f" {
        Ok(format!("{value:.2}").into_bytes())
    } else if spec == b"%a" {
        Ok(b"0x1.4p+0".to_vec())
    } else {
        Err(EnvironmentError::unsupported(
            "test formatter",
            "unexpected specification",
        ))
    }
}

#[test]
fn floating_format_uses_explicit_target_binding_and_quoted_numbers() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let format = e.register_string_format().unwrap();
    let fmt = e.runtime.heap.intern(b"%0.2f").unwrap();
    let error = e
        .run(format, &[fmt, float(1.25)], RunConfig::default())
        .unwrap_err();
    assert!(matches!(error, EnvironmentError::Unsupported { .. }));
    e.string_format_float = Some(test_float);
    assert_eq!(
        checked_output(&mut e, format, b"%0.2f", &[float(1.25)]),
        b"1.25"
    );
    assert_eq!(
        checked_output(&mut e, format, b"%q", &[float(1.25)]),
        b"0x1.4p+0"
    );
    assert_eq!(
        checked_output(&mut e, format, b"%q", &[float(f64::INFINITY)]),
        b"1e9999"
    );
    assert_eq!(
        checked_output(&mut e, format, b"%q", &[float(f64::NAN)]),
        b"(0/0)"
    );
}

fn test_pointer<E: architectura::reference::ReferenceEnvironment>(
    _: &mut RuntimeEnvironment<'_, '_, E>,
    value: u128,
) -> Result<Vec<u8>, EnvironmentError> {
    assert_eq!(value >> 64, 5);
    Ok(b"0x1234".to_vec())
}

#[test]
fn lua54_pointer_format_uses_the_target_binding_and_nil_literal() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let format = e.register_string_format().unwrap();
    assert_eq!(checked_output(&mut e, format, b"%10p", &[0]), b"    (null)");
    let table = e.runtime.heap.new_table().unwrap();
    let fmt = e.runtime.heap.intern(b"%p").unwrap();
    let error = e
        .run(format, &[fmt, table], RunConfig::default())
        .unwrap_err();
    assert!(matches!(error, EnvironmentError::Unsupported { .. }));
    e.string_format_pointer = Some(test_pointer);
    assert_eq!(
        checked_output(&mut e, format, b"%-8p", &[table]),
        b"0x1234  "
    );
}

#[test]
fn modern_string_format_calls_tostring_metamethod_and_preserves_binary_output() {
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let format = e.register_string_format().unwrap();
        let table = e.runtime.heap.new_table().unwrap();
        let metatable = e.runtime.heap.new_table().unwrap();
        let method = e
            .register_native(|e, _| Ok(vec![e.runtime.heap.intern(b"meta\0x").unwrap()]))
            .unwrap();
        let key = e.runtime.heap.intern(b"__tostring").unwrap();
        e.runtime.heap.raw_set(metatable, key, method).unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        let expected = if module.header().version == Version::Lua52 {
            b"meta".as_slice()
        } else {
            b"meta\0x".as_slice()
        };
        assert_eq!(checked_output(&mut e, format, b"%s", &[table]), expected);
        if module.header().version != Version::Lua52 {
            let fmt = e.runtime.heap.intern(b"%5s").unwrap();
            let error = e
                .run(format, &[fmt, table], RunConfig::default())
                .unwrap_err();
            assert!(e.raised_value(&error).unwrap().is_some());
        }
    }
}

fn target_control(class: u8, byte: u8) -> bool {
    assert_eq!(class, b'c');
    byte == 0x80 || byte < 32 || byte == 127
}

#[test]
fn quoted_string_uses_bound_target_control_class() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.string_pattern_class = Some(target_control);
    let format = e.register_string_format().unwrap();
    let input = e.runtime.heap.intern(b"\x80a").unwrap();
    assert_eq!(
        checked_output(&mut e, format, b"%q", &[input]),
        b"\"\\128a\""
    );
}

fn narrow_float(_: Version, spec: &[u8], value: f64) -> Result<Vec<u8>, EnvironmentError> {
    assert!(matches!(spec, b"%f" | b"%a"));
    assert_eq!(value, 1.0);
    Ok(b"narrow".to_vec())
}

fn narrow_number_string(_: Version, value: u128) -> Result<Vec<u8>, EnvironmentError> {
    assert_eq!(value >> 64, 3);
    assert_eq!(f64::from_bits(value as u64), 1.0);
    Ok(b"narrow-string".to_vec())
}

fn narrowed_integer_float(
    _: Version,
    spec: &[u8],
    value: f64,
) -> Result<Vec<u8>, EnvironmentError> {
    assert_eq!(spec, b"%f");
    assert_eq!(value, 16_777_216.0);
    Ok(b"target-int".to_vec())
}

fn wide_integer_float(
    version: Version,
    spec: &[u8],
    value: f64,
) -> Result<Vec<u8>, EnvironmentError> {
    assert_eq!(spec, b"%f");
    assert_eq!(
        value,
        if version.is_luajit() {
            -1.0
        } else {
            i64::MAX as f64
        }
    );
    Ok(b"target-wide-int".to_vec())
}

#[test]
fn binary64_printf_uses_target_integer_conversion_and_luajit_int32_width() {
    for (version, chunk) in [
        (Version::Lua53, NUMBERS[2].to_vec()),
        (Version::Lua54, NUMBERS[3].to_vec()),
        (Version::LuaJit21, jit_numbers(false, false)),
    ] {
        let module = LuaModule::parse(&chunk).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_format_float = Some(wide_integer_float);
        let format = e.register_string_format().unwrap();
        assert_eq!(
            checked_output(&mut e, format, b"%f", &[int(i64::MAX)]),
            b"target-wide-int"
        );
        assert!(
            matches!(
                e.inner.fp_requests.as_slice(),
                [FloatingPointRequest::FromInteger {
                    to_bits: 64,
                    signed: true,
                    ..
                }]
            ),
            "{version:?}: {:?}",
            e.inner.fp_requests
        );
    }
}

#[test]
fn binary32_printf_converts_integer_directly_in_target_fp() {
    for version in [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        let chunk = if matches!(version, Version::Lua51 | Version::Lua52) {
            let mut chunk = super::integral::chunk(version, 4, Code::Move);
            chunk[11] = 0;
            chunk
        } else {
            super::modern_binary32::chunk(version, 4, &[])
        };
        let module = LuaModule::parse(&chunk).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_format_float = Some(narrowed_integer_float);
        let format = e.register_string_format().unwrap();
        assert_eq!(
            checked_output(&mut e, format, b"%f", &[int(16_777_217)]),
            b"target-int"
        );
        assert!(
            matches!(
                e.inner.fp_requests.as_slice(),
                [
                    FloatingPointRequest::FromInteger {
                        to_bits: 32,
                        signed: true,
                        ..
                    },
                    FloatingPointRequest::Convert {
                        from_bits: 32,
                        to_bits: 64,
                        ..
                    }
                ]
            ),
            "{version:?}: {:?}",
            e.inner.fp_requests
        );
    }
}

#[test]
fn binary32_quoted_and_regular_float_formats_narrow_the_lua_number() {
    for version in [Version::Lua53, Version::Lua54] {
        let chunk = super::modern_binary32::chunk(version, 4, &[]);
        let module = LuaModule::parse(&chunk).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_format_float = Some(narrow_float);
        e.number_string = narrow_number_string;
        let format = e.register_string_format().unwrap();
        assert_eq!(
            checked_output(&mut e, format, b"%f", &[float(1.0000000001)]),
            b"narrow"
        );
        assert_eq!(
            checked_output(&mut e, format, b"%q", &[float(1.0000000001)]),
            b"narrow"
        );
        assert_eq!(
            checked_output(&mut e, format, b"%s", &[float(1.0000000001)]),
            b"narrow-string"
        );
        let tostring = e.register_tostring().unwrap();
        let result = e
            .run(tostring, &[float(1.0000000001)], RunConfig::default())
            .unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"narrow-string");
        assert_eq!(
            checked_output(&mut e, format, b"%q", &[int(i32::MIN as i64)]),
            b"0x80000000"
        );
    }
}

#[test]
fn legacy_binary32_stringification_narrows_callback_input() {
    for version in [Version::Lua51, Version::Lua52] {
        let mut chunk = super::integral::chunk(version, 4, Code::Move);
        chunk[11] = 0; // binary32 Lua_Number rather than integral Lua_Number.
        let module = LuaModule::parse(&chunk).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.number_string = narrow_number_string;
        let tostring = e.register_tostring().unwrap();
        let result = e
            .run(tostring, &[float(1.0000000001)], RunConfig::default())
            .unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"narrow-string");
    }
}

#[test]
fn binary32_stringification_and_printf_use_target_fp_conversions() {
    for version in [
        Version::Lua51,
        Version::Lua52,
        Version::Lua53,
        Version::Lua54,
    ] {
        let chunk = if matches!(version, Version::Lua51 | Version::Lua52) {
            let mut chunk = super::integral::chunk(version, 4, Code::Move);
            chunk[11] = 0;
            chunk
        } else {
            super::modern_binary32::chunk(version, 4, &[])
        };
        let module = LuaModule::parse(&chunk).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.number_string = narrow_number_string;
        e.string_format_float = Some(narrow_float);

        let tostring = e.register_tostring().unwrap();
        let result = e
            .run(tostring, &[float(1.0000000001)], RunConfig::default())
            .unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"narrow-string");
        assert_eq!(e.inner.fp_calls, 2, "{version:?} tostring");

        let format = e.register_string_format().unwrap();
        let spec = e.runtime.heap.intern(b"%f").unwrap();
        let result = e
            .run(format, &[spec, float(1.0000000001)], RunConfig::default())
            .unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"narrow");
        assert_eq!(e.inner.fp_calls, 4, "{version:?} %f");

        if matches!(version, Version::Lua53 | Version::Lua54) {
            let spec = e.runtime.heap.intern(b"%q").unwrap();
            let result = e
                .run(format, &[spec, float(1.0000000001)], RunConfig::default())
                .unwrap();
            assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"narrow");
            assert_eq!(e.inner.fp_calls, 6, "{version:?} %q");
        }
    }
}

#[test]
fn luajit_format_preserves_binary_strings_and_uses_64_bit_integer_conversions() {
    let source = jit_numbers(false, false);
    let module = LuaModule::parse(&source).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    let format = e.register_string_format().unwrap();
    let binary = e.runtime.heap.intern(b"a\0b").unwrap();
    assert_eq!(
        checked_output(&mut e, format, b"[%5s]", &[binary]),
        b"[  a\0b]"
    );
    assert_eq!(checked_output(&mut e, format, b"%.2s", &[binary]), b"a\0");
    assert_eq!(
        checked_output(&mut e, format, b"%5q", &[binary]),
        b"\"a\\0b\""
    );
    assert_eq!(
        checked_output(&mut e, format, b"%u", &[int(-1)]),
        b"18446744073709551615"
    );
    assert_eq!(checked_output(&mut e, format, b"%#.3o", &[int(8)]), b"010");
    assert_eq!(checked_output(&mut e, format, b"%#.0o", &[int(0)]), b"0");
    assert_eq!(
        checked_output(&mut e, format, b"%d", &[float(4294967295.0)]),
        b"4294967295"
    );
    assert_eq!(checked_output(&mut e, format, b"%10p", &[0]), b"NULL");
    let signed = e
        .runtime
        .heap
        .new_cdata(CdataValue::Int64(i64::MIN))
        .unwrap();
    let unsigned = e
        .runtime
        .heap
        .new_cdata(CdataValue::Uint64(u64::MAX))
        .unwrap();
    assert_eq!(
        checked_output(&mut e, format, b"%d", &[signed]),
        b"-9223372036854775808"
    );
    assert_eq!(
        checked_output(&mut e, format, b"%u", &[unsigned]),
        b"18446744073709551615"
    );
    let table = e.runtime.heap.new_table().unwrap();
    let fmt = e.runtime.heap.intern(b"%p").unwrap();
    let error = e
        .run(format, &[fmt, table], RunConfig::default())
        .unwrap_err();
    assert!(matches!(error, EnvironmentError::Unsupported { .. }));
    e.string_format_pointer = Some(test_pointer);
    assert_eq!(checked_output(&mut e, format, b"%10p", &[table]), b"0x1234");
    let metatable = e.runtime.heap.new_table().unwrap();
    let method = e
        .register_native(|e, _| Ok(vec![e.runtime.heap.intern(b"meta\0x").unwrap()]))
        .unwrap();
    let key = e.runtime.heap.intern(b"__tostring").unwrap();
    e.runtime.heap.raw_set(metatable, key, method).unwrap();
    e.runtime.heap.set_metatable(table, metatable).unwrap();
    assert_eq!(checked_output(&mut e, format, b"%s", &[table]), b"meta\0x");
    assert_eq!(
        checked_output(&mut e, format, b"%q", &[table]),
        b"\"meta\\0x\""
    );
}

#[test]
fn luajit_format_integer_floats_use_target_signed_and_unsigned_conversion() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            for dualnum in [false, true] {
                let source = jit_numbers(bitops, fr2);
                let module = LuaModule::parse(&source).unwrap();
                let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let mut e =
                    RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
                e.luajit_dualnum = dualnum;
                let format = e.register_string_format().unwrap();
                for (spec, input, output, signed) in [
                    (b"%d".as_slice(), 2.75, b"2".as_slice(), true),
                    (b"%u".as_slice(), -1.75, b"18446744073709551615", true),
                    (
                        b"%u".as_slice(),
                        9223372036854775808.0,
                        b"9223372036854775808",
                        false,
                    ),
                    (b"%x".as_slice(), -1.0, b"ffffffffffffffff", true),
                ] {
                    e.inner.fp_requests.clear();
                    assert_eq!(
                        checked_output(&mut e, format, spec, &[float(input)]),
                        output
                    );
                    assert!(matches!(
                        e.inner.fp_requests.as_slice(),
                        [FloatingPointRequest::ToInteger {
                            value,
                            to_bits: 64,
                            signed: actual_signed,
                            round: RoundMode::Zero,
                        }] if value.bits() == 64
                            && value.low_u64() == input.to_bits()
                            && *actual_signed == signed
                    ));
                }
                e.inner.reject_fp_at = Some(e.inner.fp_calls + 1);
                let spec = e.runtime.heap.intern(b"%d").unwrap();
                assert!(e
                    .run(format, &[spec, float(2.75)], RunConfig::default())
                    .is_err());
            }
        }
    }
}

#[test]
fn luajit_format_integer_uses_shared_exceptional_conversion_profiles() {
    use architectura_core::FpExceptionFlags;

    for bitops in [false, true] {
        for fr2 in [false, true] {
            for dualnum in [false, true] {
                let source = jit_numbers(bitops, fr2);
                let module = LuaModule::parse(&source).unwrap();
                let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let mut e =
                    RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
                e.luajit_dualnum = dualnum;
                let format = e.register_string_format().unwrap();
                let spec = e.runtime.heap.intern(b"%d").unwrap();
                assert!(matches!(
                    e.run(format, &[spec, float(f64::NAN)], RunConfig::default()),
                    Err(EnvironmentError::Unsupported { surface, .. })
                        if surface == "LuaJIT string.format integer"
                ));

                e.cdata_number_conversion = Some(x64_cdata_number_conversion);
                assert_eq!(
                    checked_output(&mut e, format, b"%d", &[float(f64::NAN)]),
                    b"-9223372036854775808"
                );
                assert_eq!(
                    checked_output(&mut e, format, b"%u", &[float(18446744073709551616.0)]),
                    b"0"
                );
                assert!(e.inner.requests.is_empty());

                e.cdata_number_conversion_with_fp = Some(x64_cdata_number_conversion_with_fp);
                e.luajit_iterator_index_conversion_with_fp = Some(x64_jit_int32_from_float_with_fp);
                for (spec, value, expected, count) in [
                    (
                        b"%d".as_slice(),
                        f64::NAN,
                        b"-9223372036854775808".as_slice(),
                        1,
                    ),
                    (
                        b"%u".as_slice(),
                        f64::NAN,
                        b"9223372036854775808".as_slice(),
                        3,
                    ),
                    (b"%u".as_slice(), 18446744073709551616.0, b"0".as_slice(), 3),
                    (b"%d".as_slice(), 2.75, b"2".as_slice(), 1),
                    (b"%c".as_slice(), f64::NAN, b"\0".as_slice(), 1),
                ] {
                    e.inner.requests.clear();
                    e.inner.statuses.clear();
                    assert_eq!(
                        checked_output(&mut e, format, spec, &[float(value)]),
                        expected
                    );
                    assert_eq!(e.inner.requests.len(), count);
                    assert_eq!(e.inner.statuses.len(), count);
                    assert_eq!(
                        e.inner.statuses[0],
                        if value.is_finite() && value < 9223372036854775808.0 {
                            FpExceptionFlags::INEXACT.bits()
                        } else {
                            FpExceptionFlags::INVALID.bits()
                        }
                    );
                }

                e.inner.requests.clear();
                e.inner.statuses.clear();
                e.inner.reject_at = Some(2);
                let spec = e.runtime.heap.intern(b"%u").unwrap();
                assert!(matches!(
                    e.run(format, &[spec, float(f64::NAN)], RunConfig::default()),
                    Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
                ));
                assert_eq!(e.inner.requests.len(), 2);
                assert_eq!(e.inner.statuses.len(), 1);
            }
        }
    }
}

#[test]
fn luajit_format_matches_native_integer_and_string_matrix() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/string-format-native.json")).unwrap();
    let source = jit_numbers(false, false);
    let module = LuaModule::parse(&source).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    let formatter = e.register_string_format().unwrap();
    let cases = oracle["luajit21"].as_array().unwrap();
    assert_eq!(cases.len(), 521);
    for case in cases {
        let format = case["format"].as_str().unwrap();
        let input = fixture_argument(&mut e, &case["argument"]);
        assert_eq!(
            checked_output(&mut e, formatter, format.as_bytes(), &[input]),
            hex(case["result"].as_str().unwrap()),
            "LuaJIT {format} {:?}",
            case["argument"]
        );
    }
}

#[test]
fn luajit_format_reports_native_invalid_options() {
    let source = jit_numbers(false, false);
    let module = LuaModule::parse(&source).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let format = e.register_string_format().unwrap();
    for (spec, expected) in [
        (b"%Q".as_slice(), "invalid option '%Q' to 'format'"),
        (b"%123d".as_slice(), "invalid option '%123' to 'format'"),
        (b"%".as_slice(), "invalid option '%' to 'format'"),
    ] {
        let fmt = e.runtime.heap.intern(spec).unwrap();
        let error = e
            .run(format, &[fmt, int(1)], RunConfig::default())
            .unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(e.runtime.heap.string(raised).unwrap(), expected.as_bytes());
    }
}

#[test]
fn puc_string_format_matches_native_integer_and_string_matrix() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/string-format-native.json")).unwrap();
    for (name, source, count) in [
        ("lua51", NUMBERS[0], 509),
        ("lua52", NUMBERS[1], 474),
        ("lua53", NUMBERS[2], 488),
        ("lua54", NUMBERS[3], 414),
    ] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_pack_profile.long_size = 4; // Native oracle: Windows x64 C long.
        let formatter = e.register_string_format().unwrap();
        let cases = oracle[name].as_array().unwrap();
        assert_eq!(cases.len(), count);
        for case in cases {
            let format = case["format"].as_str().unwrap();
            let input = fixture_argument(&mut e, &case["argument"]);
            let actual = checked_output(&mut e, formatter, format.as_bytes(), &[input]);
            assert_eq!(
                actual,
                hex(case["result"].as_str().unwrap()),
                "{name} {format} {:?}",
                case["argument"]
            );
        }
    }
}

#[test]
fn lua53_and_lua54_format_errors_keep_versioned_native_messages() {
    for (index, source) in [NUMBERS[2], NUMBERS[3]].iter().enumerate() {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let format = e.register_string_format().unwrap();
        let nul = e.runtime.heap.intern(b"a\0b").unwrap();
        let no = e.runtime.heap.intern(b"no").unwrap();
        let x = e.runtime.heap.intern(b"x").unwrap();
        let mut cases: Vec<(&[u8], Vec<u128>, &str)> = vec![
            (
                b"%",
                vec![],
                "bad argument #2 to 'string.format' (no value)",
            ),
            (
                b"%5s",
                vec![nul],
                "bad argument #2 to 'string.format' (string contains zeros)",
            ),
            (
                b"%d",
                vec![no],
                "bad argument #2 to 'string.format' (number expected, got string)",
            ),
        ];
        if index == 0 {
            cases.extend([
                (
                    b"%Q".as_slice(),
                    vec![int(1)],
                    "invalid option '%Q' to 'format'",
                ),
                (
                    b"%123d".as_slice(),
                    vec![int(1)],
                    "invalid format (width or precision too long)",
                ),
            ]);
        } else {
            cases.extend([
                (
                    b"%Q".as_slice(),
                    vec![int(1)],
                    "invalid conversion '%Q' to 'format'",
                ),
                (
                    b"%123d".as_slice(),
                    vec![int(1)],
                    "invalid conversion specification: '%123d'",
                ),
                (
                    b"%5q".as_slice(),
                    vec![x],
                    "specifier '%q' cannot have modifiers",
                ),
                (
                    b"%#d".as_slice(),
                    vec![int(1)],
                    "invalid conversion specification: '%#d'",
                ),
                (
                    b"%+u".as_slice(),
                    vec![int(1)],
                    "invalid conversion specification: '%+u'",
                ),
                (
                    b"%2.3c".as_slice(),
                    vec![int(65)],
                    "invalid conversion specification: '%2.3c'",
                ),
            ]);
        }
        for (spec, values, expected) in cases {
            let fmt = e.runtime.heap.intern(spec).unwrap();
            let mut args = vec![fmt];
            args.extend(values);
            let error = e.run(format, &args, RunConfig::default()).unwrap_err();
            let raised = e.raised_value(&error).unwrap().unwrap();
            assert_eq!(
                e.runtime.heap.string(raised).unwrap(),
                expected.as_bytes(),
                "{index} {spec:?}"
            );
        }
    }
}

#[test]
fn lua52_format_rejects_values_outside_target_long_range() {
    let module = LuaModule::parse(NUMBERS[1]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.string_pack_profile.long_size = 4;
    let format = e.register_string_format().unwrap();
    for (spec, value, expected) in [
        (
            b"%d".as_slice(),
            2_147_483_648,
            "not a number in proper range",
        ),
        (
            b"%d".as_slice(),
            -2_147_483_649,
            "not a number in proper range",
        ),
        (
            b"%u".as_slice(),
            4_294_967_296,
            "not a non-negative number in proper range",
        ),
        (
            b"%x".as_slice(),
            -1,
            "not a non-negative number in proper range",
        ),
    ] {
        let fmt = e.runtime.heap.intern(spec).unwrap();
        let error = e
            .run(format, &[fmt, int(value)], RunConfig::default())
            .unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(
            e.runtime.heap.string(raised).unwrap(),
            format!("bad argument #2 to 'string.format' ({expected})").as_bytes(),
        );
    }
}
