use super::*;
use architectura_core::{FpExceptionFlags, RoundMode};

fn legacy_target_integer(
    fp: &mut dyn architectura::reference::FloatingPointEnvironment,
    version: Version,
    source: architectura::reference::BitVector,
    integer_bits: u16,
) -> Result<i64, EnvironmentError> {
    assert!(matches!(version, Version::Lua51 | Version::Lua52));
    let (result, _) = fp.evaluate_fp_with_status(&FloatingPointRequest::ToInteger {
        value: source,
        to_bits: integer_bits,
        signed: true,
        round: RoundMode::Zero,
    })?;
    Ok(if integer_bits == 32 {
        i64::from(result.low_u64() as u32 as i32)
    } else {
        result.low_u64() as i64
    })
}

fn invalid_legacy_integer(
    _fp: &mut dyn architectura::reference::FloatingPointEnvironment,
    _version: Version,
    _source: architectura::reference::BitVector,
    _integer_bits: u16,
) -> Result<i64, EnvironmentError> {
    Ok(i64::MAX)
}

fn legacy_bytes(
    e: &mut RuntimeEnvironment<'_, '_, power_environment::Environment>,
    callable: u128,
    args: &[u128],
) -> Vec<u8> {
    let values = e.run(callable, args, RunConfig::default()).unwrap();
    e.runtime.heap.string(values[0]).unwrap().to_vec()
}

fn numeric(value: u128) -> i64 {
    match value >> 64 {
        2 => value as u64 as i64,
        3 => f64::from_bits(value as u64) as i64,
        _ => panic!("not a numeric result"),
    }
}

fn bytes(e: &RuntimeEnvironment<'_, '_, super::coercion::Environment>, values: &[u128]) -> Vec<u8> {
    assert_eq!(values.len(), 1);
    e.runtime.heap.string(values[0]).unwrap().to_vec()
}
fn run_bytes(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    callable: u128,
    args: &[u128],
) -> Vec<u8> {
    let values = e.run(callable, args, RunConfig::default()).unwrap();
    bytes(e, &values)
}

#[test]
fn registered_string_primitives_handle_binary_bytes_and_versioned_results() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let len = e.register_string_len().unwrap();
        let sub = e.register_string_sub().unwrap();
        let byte = e.register_string_byte().unwrap();
        let chr = e.register_string_char().unwrap();
        let rep = e.register_string_rep().unwrap();
        let reverse = e.register_string_reverse().unwrap();
        let lower = e.register_string_lower().unwrap();
        let upper = e.register_string_upper().unwrap();
        let source = e.runtime.heap.intern(b"A\0z\xff").unwrap();
        let separator = e.runtime.heap.intern(b":").unwrap();
        let pattern = e.runtime.heap.intern(b"ab").unwrap();
        let upper_source = e.runtime.heap.intern(b"Az\xc0").unwrap();
        let returned = e.run(len, &[source], RunConfig::default()).unwrap();
        assert_eq!(numeric(returned[0]), 4, "{version:?}");
        assert_eq!(
            run_bytes(&mut e, sub, &[source, int(-3), int(-1)]),
            b"\0z\xff",
            "{version:?}"
        );
        assert_eq!(
            run_bytes(&mut e, sub, &[source, int(5), int(2)]),
            b"",
            "{version:?}"
        );
        let values = e
            .run(byte, &[source, int(2), int(4)], RunConfig::default())
            .unwrap();
        assert_eq!(
            values.into_iter().map(numeric).collect::<Vec<_>>(),
            vec![0, 122, 255],
            "{version:?}"
        );
        assert!(
            e.run(byte, &[source, int(0)], RunConfig::default())
                .unwrap()
                .is_empty(),
            "{version:?}"
        );
        assert_eq!(
            run_bytes(&mut e, chr, &[int(65), int(0), int(255)]),
            b"A\0\xff",
            "{version:?}"
        );
        assert_eq!(run_bytes(&mut e, chr, &[]), b"", "{version:?}");
        let repeated = e
            .run(rep, &[pattern, int(3), separator], RunConfig::default())
            .unwrap();
        assert_eq!(
            bytes(&e, &repeated),
            if version == Version::Lua51 {
                b"ababab".as_slice()
            } else {
                b"ab:ab:ab".as_slice()
            },
            "{version:?}"
        );
        assert_eq!(
            run_bytes(&mut e, rep, &[pattern, int(0)]),
            b"",
            "{version:?}"
        );
        let empty = e.runtime.heap.intern(b"").unwrap();
        assert_eq!(
            run_bytes(&mut e, rep, &[empty, int(1_000_000_000)]),
            b"",
            "{version:?}"
        );
        assert_eq!(
            run_bytes(&mut e, reverse, &[source]),
            b"\xffz\0A",
            "{version:?}"
        );
        assert_eq!(
            run_bytes(&mut e, lower, &[upper_source]),
            b"az\xc0",
            "{version:?}"
        );
        assert_eq!(
            run_bytes(&mut e, upper, &[upper_source]),
            b"AZ\xc0",
            "{version:?}"
        );
        let number = if matches!(version, Version::Lua53 | Version::Lua54) {
            int(12)
        } else {
            float(12.0)
        };
        assert_eq!(
            numeric(e.run(len, &[number], RunConfig::default()).unwrap()[0]),
            2,
            "{version:?}"
        );
    }
}

#[test]
fn puc_string_integer_arguments_use_target_fp_across_library_calls() {
    let mut sources: Vec<Vec<u8>> = NUMBERS[..4].iter().map(|bytes| bytes.to_vec()).collect();
    for version in [Version::Lua51, Version::Lua52] {
        let mut source = super::integral::chunk(version, 4, Code::Move);
        source[11] = 0; // binary32 lua_Number
        sources.push(source);
    }
    for version in [Version::Lua53, Version::Lua54] {
        sources.push(super::modern_binary32::chunk(version, 4, &[]));
    }
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let header = module.header();
        let version = header.version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let sub = e.register_string_sub().unwrap();
        let byte = e.register_string_byte().unwrap();
        let chr = e.register_string_char().unwrap();
        let rep = e.register_string_rep().unwrap();
        let format = e.register_string_format().unwrap();
        let text = e.runtime.heap.intern(b"abcd").unwrap();
        let pattern = e.runtime.heap.intern(b"%d").unwrap();
        let fractional = matches!(version, Version::Lua51 | Version::Lua52);
        let index = float(if fractional { 2.75 } else { 2.0 });
        let character = float(if fractional { 66.75 } else { 66.0 });
        let formatted = float(if fractional { 42.75 } else { 42.0 });
        let lua_integer_bits = if fractional {
            64
        } else {
            u16::from(header.integer_size) * 8
        };
        for (callable, args, expected, integer_bits) in [
            (sub, vec![text, index], b"bcd".as_slice(), lua_integer_bits),
            (chr, vec![character], b"B".as_slice(), lua_integer_bits),
            (
                rep,
                vec![text, index],
                b"abcdabcd".as_slice(),
                lua_integer_bits,
            ),
            (
                format,
                vec![pattern, formatted],
                b"42".as_slice(),
                if fractional {
                    u16::from(e.string_pack_profile.long_size) * 8
                } else {
                    lua_integer_bits
                },
            ),
        ] {
            e.inner.fp_requests.clear();
            assert_eq!(run_bytes(&mut e, callable, &args), expected, "{version:?}");
            assert!(
                matches!(
                    e.inner.fp_requests.last(),
                    Some(FloatingPointRequest::ToInteger {
                        value,
                        to_bits,
                        signed: true,
                        round: RoundMode::Zero,
                }) if value.bits() == u16::from(header.number_size) * 8
                    && *to_bits == integer_bits
                ),
                "{version:?}: {:?}",
                e.inner.fp_requests
            );
            if header.number_size == 4 {
                assert!(matches!(
                    e.inner.fp_requests.as_slice(),
                    [
                        FloatingPointRequest::Convert {
                            from_bits: 64,
                            to_bits: 32,
                            ..
                        },
                        FloatingPointRequest::Convert {
                            from_bits: 32,
                            to_bits: 64,
                            ..
                        },
                        FloatingPointRequest::ToInteger { .. }
                    ]
                ));
            } else {
                assert_eq!(e.inner.fp_requests.len(), 1);
            }
        }
        e.inner.fp_requests.clear();
        assert_eq!(
            e.run(byte, &[text, index], RunConfig::default()).unwrap(),
            vec![if fractional { float(98.0) } else { int(98) }],
            "{version:?}"
        );
        assert!(
            matches!(
                e.inner
                    .fp_requests
                    .iter()
                    .find(|request| matches!(request, FloatingPointRequest::ToInteger { .. })),
                Some(FloatingPointRequest::ToInteger { .. })
            ),
            "{version:?}: {:?}",
            e.inner.fp_requests
        );
        if !fractional {
            e.inner.fp_requests.clear();
            assert!(e
                .run(sub, &[text, float(2.75)], RunConfig::default())
                .is_err());
            assert_eq!(
                e.inner.fp_requests.len(),
                if header.number_size == 4 { 2 } else { 0 },
                "{version:?}"
            );
        }
        e.inner.reject_fp_at = Some(e.inner.fp_calls + 1);
        assert!(
            e.run(sub, &[text, index], RunConfig::default()).is_err(),
            "{version:?}"
        );
    }
}

#[test]
fn legacy_lua_integer_abi_and_invalid_cast_binding_cover_library_calls() {
    let mut sources = vec![
        (Version::Lua51, NUMBERS[0].to_vec()),
        (Version::Lua52, NUMBERS[1].to_vec()),
    ];
    for version in [Version::Lua51, Version::Lua52] {
        let mut binary32 = super::integral::chunk(version, 4, Code::Move);
        binary32[11] = 0;
        sources.push((version, binary32));
    }
    for (version, source) in sources {
        let module = LuaModule::parse(&source).unwrap();
        assert_eq!(module.header().version, version);
        let float_bits = u16::from(module.header().number_size) * 8;
        for integer_bits in [32, 64] {
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
            e.legacy_lua_integer_bits = Some(integer_bits);
            e.string_pack_profile.long_size = 8;
            let chr = e.register_string_char().unwrap();
            let sub = e.register_string_sub().unwrap();
            let rep = e.register_string_rep().unwrap();
            let text = e.runtime.heap.intern(b"abcd").unwrap();
            assert_eq!(legacy_bytes(&mut e, chr, &[float(65.75)]), b"A");
            assert_eq!(legacy_bytes(&mut e, sub, &[text, float(2.75)]), b"bcd");
            assert_eq!(legacy_bytes(&mut e, rep, &[text, float(2.75)]), b"abcdabcd");
            assert!(e.inner.requests.iter().any(|request| matches!(
                request,
                FloatingPointRequest::ToInteger { value, to_bits, signed: true, round: RoundMode::Zero }
                    if value.bits() == float_bits && *to_bits == integer_bits
            )));

            let invalid = if integer_bits == 32 {
                2147483648.0
            } else {
                9223372036854775808.0
            };
            assert!(matches!(
                e.run(sub, &[text, float(invalid)], RunConfig::default()),
                Err(EnvironmentError::Unsupported { surface, .. })
                    if surface == "Lua legacy string integer"
            ));
            e.legacy_lua_integer_conversion_with_fp = Some(legacy_target_integer);
            e.inner.requests.clear();
            e.inner.statuses.clear();
            assert_eq!(legacy_bytes(&mut e, sub, &[text, float(invalid)]), b"abcd");
            assert_eq!(e.inner.statuses, [FpExceptionFlags::INVALID.bits()]);
            assert!(matches!(
                e.inner.requests.last(),
                Some(FloatingPointRequest::ToInteger { value, to_bits, signed: true, round: RoundMode::Zero })
                    if value.bits() == float_bits && *to_bits == integer_bits
            ));

            e.inner.requests.clear();
            e.inner.statuses.clear();
            assert_eq!(legacy_bytes(&mut e, chr, &[float(66.75)]), b"B");
            assert_eq!(e.inner.statuses, [FpExceptionFlags::INEXACT.bits()]);

            e.inner.requests.clear();
            e.inner.statuses.clear();
            e.inner.reject_at = Some(if float_bits == 32 { 3 } else { 1 });
            assert!(matches!(
                e.run(sub, &[text, float(invalid)], RunConfig::default()),
                Err(EnvironmentError::Unsupported { surface, .. }) if surface == "test FP"
            ));
            e.inner.reject_at = None;
            if integer_bits == 32 {
                e.legacy_lua_integer_conversion_with_fp = Some(invalid_legacy_integer);
                assert!(matches!(
                    e.run(sub, &[text, float(1.0)], RunConfig::default()),
                    Err(EnvironmentError::Failure { .. })
                ));
            }
            e.legacy_lua_integer_bits = Some(16);
            assert!(matches!(
                e.run(sub, &[text, float(1.0)], RunConfig::default()),
                Err(EnvironmentError::Unsupported { surface, .. })
                    if surface == "Lua legacy string integer"
            ));
        }
    }
}

#[test]
fn legacy_lua_integer_width_defaults_to_chunk_pointer_width() {
    for version in [Version::Lua51, Version::Lua52] {
        let mut source = super::integral::chunk(version, 4, Code::Move);
        source[8] = 4; // sizeof(size_t), and default sizeof(lua_Integer)
        source[11] = 0; // binary32 numbers
                        // Lua 5.2 writes the source name after the upvalue inventory.
        let source_name = if version == Version::Lua51 { 12 } else { 53 };
        source.drain(source_name..source_name + 4);
        let module = LuaModule::parse(&source).unwrap();
        assert_eq!(module.header().size_t_size, 4);
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(power_environment::Environment::default(), runtime);
        assert_eq!(e.legacy_lua_integer_bits, None);
        let sub = e.register_string_sub().unwrap();
        let text = e.runtime.heap.intern(b"abcd").unwrap();
        assert_eq!(legacy_bytes(&mut e, sub, &[text, float(1.75)]), b"abcd");
        assert!(e.inner.requests.iter().any(|request| matches!(
            request,
            FloatingPointRequest::ToInteger { value, to_bits: 32, .. } if value.bits() == 32
        )));
        assert!(matches!(
            e.run(sub, &[text, float(2147483648.0)], RunConfig::default()),
            Err(EnvironmentError::Unsupported { surface, .. })
                if surface == "Lua legacy string integer"
        ));
    }
}

#[test]
fn binary32_string_integer_checks_use_target_narrowed_values() {
    let mut sources = Vec::new();
    for version in [Version::Lua51, Version::Lua52] {
        let mut source = super::integral::chunk(version, 4, Code::Move);
        source[11] = 0;
        sources.push(source);
    }
    for version in [Version::Lua53, Version::Lua54] {
        for width in [4, 8] {
            sources.push(super::modern_binary32::chunk(version, width, &[]));
        }
    }
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let header = module.header();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_pack_profile.long_size = 8;
        let format = e.register_string_format().unwrap();
        let spec = e.runtime.heap.intern(b"%d").unwrap();
        assert_eq!(
            run_bytes(&mut e, format, &[spec, float(16_777_217.0)]),
            b"16777216",
            "{:?}",
            header.version
        );
        assert!(matches!(
            e.inner.fp_requests.as_slice(),
            [
                FloatingPointRequest::Convert {
                    from_bits: 64,
                    to_bits: 32,
                    ..
                },
                FloatingPointRequest::Convert {
                    from_bits: 32,
                    to_bits: 64,
                    ..
                },
                FloatingPointRequest::ToInteger { .. }
            ]
        ));
        if matches!(header.version, Version::Lua53 | Version::Lua54) {
            e.inner.fp_requests.clear();
            let result = e.run(
                format,
                &[spec, float(2_147_483_647.0)],
                RunConfig::default(),
            );
            if header.integer_size == 4 {
                let error = result.unwrap_err();
                assert!(e.raised_value(&error).unwrap().is_some());
                assert_eq!(e.inner.fp_requests.len(), 2);
            } else {
                let values = result.unwrap();
                assert_eq!(bytes(&e, &values), b"2147483648");
                assert_eq!(e.inner.fp_requests.len(), 3);
            }
        }
    }
}

fn accented_lower(byte: u8, upper: bool) -> u8 {
    if !upper && byte == 0xc0 {
        0xe0
    } else {
        byte
    }
}

#[test]
fn puc_string_case_uses_bound_locale_and_luajit_keeps_ascii_rules() {
    for source in [NUMBERS[3].to_vec(), jit_numbers(false, false)] {
        let module = LuaModule::parse(&source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_case = Some(accented_lower);
        let lower = e.register_string_lower().unwrap();
        let input = e.runtime.heap.intern(b"A\xc0").unwrap();
        let result = e.run(lower, &[input], RunConfig::default()).unwrap();
        assert_eq!(
            bytes(&e, &result),
            if module.header().version.is_luajit() {
                b"a\xc0".as_slice()
            } else {
                b"A\xe0".as_slice()
            }
        );
    }
}

#[test]
fn string_primitives_raise_guest_errors_and_bound_slice_results() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    let sub = e.register_string_sub().unwrap();
    let chr = e.register_string_char().unwrap();
    let rep = e.register_string_rep().unwrap();
    let byte = e.register_string_byte().unwrap();
    let input = e.runtime.heap.intern(b"x").unwrap();
    for error in [
        e.run(sub, &[input], RunConfig::default()).unwrap_err(),
        e.run(chr, &[int(256)], RunConfig::default()).unwrap_err(),
        e.run(rep, &[input, int(i64::MAX)], RunConfig::default())
            .unwrap_err(),
    ] {
        assert!(e.raised_value(&error).unwrap().is_some());
    }
    let long = e.runtime.heap.intern(&vec![b'x'; 5000]).unwrap();
    let error = e
        .run(byte, &[long, int(1), int(5000)], RunConfig::default())
        .unwrap_err();
    assert!(e.raised_value(&error).unwrap().is_some());
}

fn string_value(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    bytes: &[u8],
) -> u128 {
    e.runtime.heap.intern(bytes).unwrap()
}

#[test]
fn string_find_and_match_cover_plain_search_captures_and_pattern_classes() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|source| source.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let find = e.register_string_find().unwrap();
        let mat = e.register_string_match().unwrap();
        let text = string_value(&mut e, b"ab\0cd ab");
        let binary = string_value(&mut e, b"\0c");
        let values = e.run(find, &[text, binary], RunConfig::default()).unwrap();
        assert_eq!(
            values.into_iter().map(numeric).collect::<Vec<_>>(),
            [3, 4],
            "{version:?}"
        );
        let literal = string_value(&mut e, b"a.");
        let values = e
            .run(
                find,
                &[text, literal, int(1), TRUE_VALUE],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(values, vec![0], "{version:?}");
        let empty = string_value(&mut e, b"");
        let values = e
            .run(find, &[text, empty, int(100)], RunConfig::default())
            .unwrap();
        if version == Version::Lua51 || version.is_luajit() {
            assert_eq!(
                values.into_iter().map(numeric).collect::<Vec<_>>(),
                [9, 8],
                "{version:?}"
            );
        } else {
            assert_eq!(values, vec![0], "{version:?}");
        }
        let text = string_value(&mut e, b"abc12 xyz34");
        let pattern = string_value(&mut e, b"(%a+)(%d+)");
        let values = e.run(find, &[text, pattern], RunConfig::default()).unwrap();
        assert_eq!(numeric(values[0]), 1, "{version:?}");
        assert_eq!(numeric(values[1]), 5, "{version:?}");
        assert_eq!(
            e.runtime.heap.string(values[2]).unwrap(),
            b"abc",
            "{version:?}"
        );
        assert_eq!(
            e.runtime.heap.string(values[3]).unwrap(),
            b"12",
            "{version:?}"
        );
        let values = e
            .run(mat, &[text, pattern, int(6)], RunConfig::default())
            .unwrap();
        assert_eq!(
            e.runtime.heap.string(values[0]).unwrap(),
            b"xyz",
            "{version:?}"
        );
        assert_eq!(
            e.runtime.heap.string(values[1]).unwrap(),
            b"34",
            "{version:?}"
        );
        let digits = string_value(&mut e, b"[%d]+$");
        assert_eq!(
            run_bytes(&mut e, mat, &[text, digits]),
            b"34",
            "{version:?}"
        );
        let balanced = string_value(&mut e, b"%b()");
        let nested = string_value(&mut e, b"a(x(y)z)");
        assert_eq!(
            run_bytes(&mut e, mat, &[nested, balanced]),
            b"(x(y)z)",
            "{version:?}"
        );
        let frontier = string_value(&mut e, b"%f[%a]%a+");
        assert_eq!(
            run_bytes(&mut e, mat, &[text, frontier, int(6)]),
            b"xyz",
            "{version:?}"
        );
        let repeated = string_value(&mut e, b"go go");
        let backref = string_value(&mut e, b"(%a+)%s+%1");
        assert_eq!(
            run_bytes(&mut e, mat, &[repeated, backref]),
            b"go",
            "{version:?}"
        );
        let positions = string_value(&mut e, b"()g()");
        let values = e
            .run(mat, &[repeated, positions], RunConfig::default())
            .unwrap();
        assert_eq!(
            values.into_iter().map(numeric).collect::<Vec<_>>(),
            [1, 2],
            "{version:?}"
        );
        let minimal = string_value(&mut e, b"a.-c");
        let value = string_value(&mut e, b"abcbc");
        assert_eq!(
            run_bytes(&mut e, mat, &[value, minimal]),
            b"abc",
            "{version:?}"
        );
    }
}

#[test]
fn string_pattern_errors_and_binary_pattern_version_boundaries() {
    for source in [
        NUMBERS[0].to_vec(),
        NUMBERS[3].to_vec(),
        jit_numbers(false, false),
    ] {
        let module = LuaModule::parse(&source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let find = e.register_string_find().unwrap();
        let mat = e.register_string_match().unwrap();
        let text = string_value(&mut e, b"a\0b");
        let binary = string_value(&mut e, b"\0b");
        let values = e
            .run(
                find,
                &[text, binary, int(1), TRUE_VALUE],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(values.into_iter().map(numeric).collect::<Vec<_>>(), [2, 3]);
        let values = e.run(mat, &[text, binary], RunConfig::default()).unwrap();
        assert_eq!(
            e.runtime.heap.string(values[0]).unwrap(),
            if version == Version::Lua51 || version.is_luajit() {
                b"".as_slice()
            } else {
                b"\0b".as_slice()
            }
        );
        for invalid in [b"%".as_slice(), b"[ab", b"%fabc", b"(%a+", b"%0", b")"] {
            let pattern = string_value(&mut e, invalid);
            let error = e
                .run(mat, &[text, pattern], RunConfig::default())
                .unwrap_err();
            assert!(
                e.raised_value(&error).unwrap().is_some(),
                "{version:?} {invalid:?}"
            );
        }
    }
}

fn accented_alpha(byte: u8, class: u8) -> bool {
    if class == b'a' {
        byte.is_ascii_alphabetic() || byte == 0xc0
    } else {
        false
    }
}

#[test]
fn puc_pattern_classes_can_use_target_locale_while_luajit_uses_ascii() {
    for source in [NUMBERS[3].to_vec(), jit_numbers(false, false)] {
        let module = LuaModule::parse(&source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.string_pattern_class = Some(accented_alpha);
        let mat = e.register_string_match().unwrap();
        let text = string_value(&mut e, b"\xc0");
        let pattern = string_value(&mut e, b"%a+");
        let values = e.run(mat, &[text, pattern], RunConfig::default()).unwrap();
        if module.header().version.is_luajit() {
            assert_eq!(values, vec![0]);
        } else {
            assert_eq!(e.runtime.heap.string(values[0]).unwrap(), b"\xc0");
        }
    }
}

fn hex_bytes(value: &str) -> Vec<u8> {
    value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn string_find_and_match_agree_with_saved_native_vm_cases() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/string-patterns-native.json")).unwrap();
    for (name, source) in [
        ("lua51", NUMBERS[0].to_vec()),
        ("lua52", NUMBERS[1].to_vec()),
        ("lua53", NUMBERS[2].to_vec()),
        ("lua54", NUMBERS[3].to_vec()),
        ("luajit21", jit_numbers(false, false)),
    ] {
        let module = LuaModule::parse(&source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let find = e.register_string_find().unwrap();
        let mat = e.register_string_match().unwrap();
        for (index, row) in reference[name].as_array().unwrap().iter().enumerate() {
            let text = string_value(&mut e, &hex_bytes(row["source"].as_str().unwrap()));
            let pattern = string_value(&mut e, &hex_bytes(row["pattern"].as_str().unwrap()));
            let start = int(row["start"].as_i64().unwrap());
            let is_find = row["find"].as_bool().unwrap();
            let args = if is_find {
                vec![
                    text,
                    pattern,
                    start,
                    if row["plain"].as_bool().unwrap() {
                        TRUE_VALUE
                    } else {
                        FALSE_VALUE
                    },
                ]
            } else {
                vec![text, pattern, start]
            };
            let result = e.run(
                if is_find { find } else { mat },
                &args,
                RunConfig::default(),
            );
            if row.get("error").is_some() {
                let error = result.unwrap_err();
                assert!(
                    e.raised_value(&error).unwrap().is_some(),
                    "{name} case {index}"
                );
            } else {
                let actual: Vec<serde_json::Value> = result
                    .unwrap_or_else(|error| panic!("{name} case {index}: {error:?}"))
                    .into_iter()
                    .map(|value| match value >> 64 {
                        0 => serde_json::json!({"nil": true}),
                        2 | 3 => serde_json::json!({"integer": numeric(value)}),
                        4 => serde_json::json!({"string": e.runtime.heap.string(value).unwrap().iter().map(|byte| format!("{byte:02x}")).collect::<String>()}),
                        _ => panic!("unexpected result tag"),
                    })
                    .collect();
                assert_eq!(
                    serde_json::json!(actual),
                    row["values"],
                    "{name} case {index}"
                );
            }
        }
    }
}

fn gsub_result(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    callback: u128,
    args: &[u128],
) -> (Vec<u8>, i64) {
    let result = e.run(callback, args, RunConfig::default()).unwrap();
    (
        e.runtime.heap.string(result[0]).unwrap().to_vec(),
        numeric(result[1]),
    )
}

fn uppercase_replacement(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let bytes = e.runtime.heap.string(args[0]).unwrap().to_ascii_uppercase();
    Ok(vec![e.runtime.heap.intern(&bytes).unwrap()])
}

fn false_replacement(
    _e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(vec![FALSE_VALUE])
}

fn collecting_replacement(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    Ok(vec![e.runtime.heap.intern(b"R").unwrap()])
}

#[test]
fn string_gsub_covers_replacement_kinds_and_versioned_empty_matches() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|source| source.to_vec()).collect();
    sources.push(jit_numbers(false, false));
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let gsub = e.register_string_gsub().unwrap();
        let text = string_value(&mut e, b"ab cd");
        let words = string_value(&mut e, b"(%a+)");
        let template = string_value(&mut e, b"[%1:%0]");
        assert_eq!(
            gsub_result(&mut e, gsub, &[text, words, template]),
            (b"[ab:ab] [cd:cd]".to_vec(), 2),
            "{version:?}"
        );
        let number = string_value(&mut e, b"%d");
        let mixed = string_value(&mut e, b"a1b2");
        assert_eq!(
            gsub_result(&mut e, gsub, &[mixed, number, int(42)]),
            (b"a42b42".to_vec(), 2),
            "{version:?}"
        );
        let table = e.runtime.heap.new_table().unwrap();
        let ab = string_value(&mut e, b"ab");
        let mapped = string_value(&mut e, b"mapped");
        e.runtime.heap.raw_set(table, ab, mapped).unwrap();
        assert_eq!(
            gsub_result(&mut e, gsub, &[text, words, table]),
            (b"mapped cd".to_vec(), 2),
            "{version:?}"
        );
        let upper = e.register_native(uppercase_replacement).unwrap();
        assert_eq!(
            gsub_result(&mut e, gsub, &[text, words, upper]),
            (b"AB CD".to_vec(), 2),
            "{version:?}"
        );
        let false_fn = e.register_native(false_replacement).unwrap();
        assert_eq!(
            gsub_result(&mut e, gsub, &[text, words, false_fn]),
            (b"ab cd".to_vec(), 2),
            "{version:?}"
        );
        let single = string_value(&mut e, b"a");
        let star = string_value(&mut e, b"a*");
        let x = string_value(&mut e, b"X");
        assert_eq!(
            gsub_result(&mut e, gsub, &[single, star, x]),
            if matches!(version, Version::Lua53 | Version::Lua54) {
                (b"X".to_vec(), 1)
            } else {
                (b"XX".to_vec(), 2)
            },
            "{version:?}"
        );
        let empty = string_value(&mut e, b"");
        let abc = string_value(&mut e, b"abc");
        assert_eq!(
            gsub_result(&mut e, gsub, &[abc, empty, x]),
            (b"XaXbXcX".to_vec(), 4),
            "{version:?}"
        );
        let invalid = string_value(&mut e, b"%q");
        if version == Version::Lua51 || version.is_luajit() {
            assert_eq!(
                gsub_result(&mut e, gsub, &[single, single, invalid]),
                (b"q".to_vec(), 1)
            );
        } else {
            let error = e
                .run(gsub, &[single, single, invalid], RunConfig::default())
                .unwrap_err();
            assert!(e.raised_value(&error).unwrap().is_some());
        }
        let error = e
            .run(gsub, &[single, single, TRUE_VALUE], RunConfig::default())
            .unwrap_err();
        assert!(e.raised_value(&error).unwrap().is_some());
        let collecting = e.register_native(collecting_replacement).unwrap();
        let gc_subject = string_value(&mut e, b"ab");
        let gc_pattern = string_value(&mut e, b".");
        assert_eq!(
            gsub_result(&mut e, gsub, &[gc_subject, gc_pattern, collecting]),
            (b"RR".to_vec(), 2)
        );
    }
}

#[test]
fn string_gmatch_iterators_preserve_progress_and_gc_reachability() {
    for source in [
        NUMBERS[0].to_vec(),
        NUMBERS[2].to_vec(),
        NUMBERS[3].to_vec(),
        jit_numbers(false, false),
    ] {
        let module = LuaModule::parse(&source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let gmatch = e.register_string_gmatch().unwrap();
        let a = string_value(&mut e, b"a");
        let star = string_value(&mut e, b"a*");
        let iterator = e.run(gmatch, &[a, star], RunConfig::default()).unwrap()[0];
        e.collect_garbage(&[gmatch, iterator]).unwrap();
        assert_eq!(run_bytes(&mut e, iterator, &[]), b"a", "{version:?}");
        let next = e.run(iterator, &[], RunConfig::default()).unwrap();
        if matches!(version, Version::Lua53 | Version::Lua54) {
            assert!(next.is_empty(), "{version:?}");
        } else {
            assert_eq!(bytes(&e, &next), b"", "{version:?}");
            assert!(e
                .run(iterator, &[], RunConfig::default())
                .unwrap()
                .is_empty());
        }
        let words = string_value(&mut e, b"a b c");
        let pattern = string_value(&mut e, b"%a+");
        let iterator = e
            .run(gmatch, &[words, pattern, int(4)], RunConfig::default())
            .unwrap()[0];
        let expected = if version == Version::Lua54 {
            vec![b"c".as_slice()]
        } else {
            vec![b"a".as_slice(), b"b", b"c"]
        };
        for item in expected {
            assert_eq!(run_bytes(&mut e, iterator, &[]), item, "{version:?}");
        }
        assert!(e
            .run(iterator, &[], RunConfig::default())
            .unwrap()
            .is_empty());
        e.collect_garbage(&[]).unwrap();
        assert!(e.runtime.heap.validate(iterator).is_err());
        assert!(e.runtime.heap.validate(words).is_err());
        assert!(e.runtime.heap.validate(pattern).is_err());
    }
}

fn encoded_values(
    e: &RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    values: Vec<u128>,
) -> serde_json::Value {
    serde_json::json!(values
        .into_iter()
        .map(|value| match value >> 64 {
            0 => serde_json::json!({"nil": true}),
            2 | 3 => serde_json::json!({"integer": numeric(value)}),
            4 => serde_json::json!({"string": e.runtime.heap.string(value).unwrap().iter().map(|byte| format!("{byte:02x}")).collect::<String>()}),
            _ => panic!("unexpected result tag"),
        })
        .collect::<Vec<_>>())
}

#[test]
fn string_gsub_and_gmatch_agree_with_saved_native_vm_cases() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/string-iteration-native.json")).unwrap();
    for (name, source) in [
        ("lua51", NUMBERS[0].to_vec()),
        ("lua52", NUMBERS[1].to_vec()),
        ("lua53", NUMBERS[2].to_vec()),
        ("lua54", NUMBERS[3].to_vec()),
        ("luajit21", jit_numbers(false, false)),
    ] {
        let module = LuaModule::parse(&source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let gsub = e.register_string_gsub().unwrap();
        let gmatch = e.register_string_gmatch().unwrap();
        for (index, row) in reference[name]["gsub"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let text = string_value(&mut e, &hex_bytes(row["source"].as_str().unwrap()));
            let pattern = string_value(&mut e, &hex_bytes(row["pattern"].as_str().unwrap()));
            let replacement = if let Some(number) = row["replacement"].as_i64() {
                int(number)
            } else {
                string_value(&mut e, &hex_bytes(row["replacement"].as_str().unwrap()))
            };
            let args = [
                text,
                pattern,
                replacement,
                int(row["max"].as_i64().unwrap()),
            ];
            let result = e.run(gsub, &args, RunConfig::default());
            if row.get("error").is_some() {
                let error = result.unwrap_err();
                assert!(
                    e.raised_value(&error).unwrap().is_some(),
                    "{name} gsub {index}"
                );
            } else {
                let values =
                    result.unwrap_or_else(|error| panic!("{name} gsub {index}: {error:?}"));
                assert_eq!(
                    encoded_values(&e, values),
                    row["values"],
                    "{name} gsub {index}"
                );
            }
        }
        for (index, row) in reference[name]["gmatch"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let text = string_value(&mut e, &hex_bytes(row["source"].as_str().unwrap()));
            let pattern = string_value(&mut e, &hex_bytes(row["pattern"].as_str().unwrap()));
            let mut args = vec![text, pattern];
            if let Some(start) = row["start"].as_i64() {
                args.push(int(start));
            }
            let iterator = e.run(gmatch, &args, RunConfig::default()).unwrap()[0];
            if row.get("error").is_some() {
                let error = e.run(iterator, &[], RunConfig::default()).unwrap_err();
                assert!(
                    e.raised_value(&error).unwrap().is_some(),
                    "{name} gmatch {index}"
                );
            } else {
                for expected in row["values"].as_array().unwrap() {
                    let values = e
                        .run(iterator, &[], RunConfig::default())
                        .unwrap_or_else(|error| panic!("{name} gmatch {index}: {error:?}"));
                    assert_eq!(
                        encoded_values(&e, values),
                        *expected,
                        "{name} gmatch {index}"
                    );
                }
                assert!(
                    e.run(iterator, &[], RunConfig::default())
                        .unwrap()
                        .is_empty(),
                    "{name} gmatch {index}"
                );
            }
        }
    }
}
