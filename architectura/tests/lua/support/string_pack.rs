use super::*;
use architectura::reference::FloatingPointRequest;
use architectura_core::RoundMode;

fn setup(
    source: &'static [u8],
) -> RuntimeEnvironment<'static, 'static, super::coercion::Environment> {
    // These test modules are static byte arrays; the leaked module keeps the
    // runtime's bytecode borrow alive for the duration of each case.
    let module = Box::leak(Box::new(LuaModule::parse(source).unwrap()));
    let runtime = LuaRuntime::new(module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.string_pack_profile = StringPackProfile {
        little_endian: true,
        short_size: 2,
        int_size: 4,
        long_size: 4,
        size_t_size: 8,
        max_align: 8,
        pad_byte: 0,
    };
    e
}

fn binary<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    bytes: &[u8],
) -> u128 {
    e.runtime.heap.intern(bytes).unwrap()
}

fn from_hex(value: &str) -> Vec<u8> {
    value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn to_hex(value: &[u8]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn call<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    f: u128,
    args: &[u128],
) -> Vec<u128> {
    e.run(f, args, RunConfig::default()).unwrap()
}

fn unpack_values<E: architectura::reference::ReferenceEnvironment>(
    e: &RuntimeEnvironment<'_, '_, E>,
    values: &[u128],
) -> Vec<String> {
    values
        .iter()
        .map(|&value| match value >> 64 {
            2 => format!("i:{}", value as u64 as i64),
            3 => format!("f:{}", f64::from_bits(value as u64)),
            4 => format!(
                "s:{}",
                e.runtime
                    .heap
                    .string(value)
                    .unwrap()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            ),
            _ => panic!("unexpected result tag"),
        })
        .collect()
}

#[test]
fn pack_unpack_and_packsize_match_native_lua53_and_lua54() {
    // Bytes, sizes and decoded values captured from Lupa 2.6's native
    // lua53/lua54 libraries on Windows x64.
    for source in [NUMBERS[2], NUMBERS[3]] {
        let mut e = setup(source);
        let pack = e.register_string_pack().unwrap();
        let unpack = e.register_string_unpack().unwrap();
        let packsize = e.register_string_packsize().unwrap();
        for (format, arguments, hex, size, expected) in [
            (
                b"<bBhHi4I4".as_slice(),
                vec![
                    int(-12),
                    int(250),
                    int(-1234),
                    int(60000),
                    int(-1234567),
                    int(4000000000),
                ],
                "f4fa2efb60ea7929edff00286bee",
                Some(14),
                vec![
                    "i:-12",
                    "i:250",
                    "i:-1234",
                    "i:60000",
                    "i:-1234567",
                    "i:4000000000",
                    "i:15",
                ],
            ),
            (
                b">jJfnd".as_slice(),
                vec![
                    int(-123456789),
                    int(123456789),
                    float(1.5),
                    float(-2.25),
                    float(3.5),
                ],
                "fffffffff8a432eb00000000075bcd153fc00000c002000000000000400c000000000000",
                Some(36),
                vec![
                    "i:-123456789",
                    "i:123456789",
                    "f:1.5",
                    "f:-2.25",
                    "f:3.5",
                    "i:37",
                ],
            ),
            (
                b"!4Bc3s1z".as_slice(),
                vec![
                    int(7),
                    binary(&mut e, b"xy"),
                    binary(&mut e, b"hi"),
                    binary(&mut e, b"ok"),
                ],
                "077879000268696f6b00",
                None,
                vec!["i:7", "s:787900", "s:6869", "s:6f6b", "i:11"],
            ),
            (
                b"!8bXi4i4".as_slice(),
                vec![int(-2), int(123)],
                "fe0000007b000000",
                Some(8),
                vec!["i:-2", "i:123", "i:9"],
            ),
            (
                b"<i16I16".as_slice(),
                vec![int(-1), int(0x12345678)],
                "ffffffffffffffffffffffffffffffff78563412000000000000000000000000",
                Some(32),
                vec!["i:-1", "i:305419896", "i:33"],
            ),
            (
                b"c0c3".as_slice(),
                vec![binary(&mut e, b""), binary(&mut e, b"xy")],
                "787900",
                Some(3),
                vec!["s:", "s:787900", "i:4"],
            ),
            (
                b"!4Bf".as_slice(),
                vec![int(1), float(1.25)],
                "010000000000a03f",
                Some(8),
                vec!["i:1", "f:1.25", "i:9"],
            ),
        ] {
            let fmt = binary(&mut e, format);
            let mut args = vec![fmt];
            args.extend(arguments);
            let packed = call(&mut e, pack, &args);
            let expected_bytes = from_hex(hex);
            assert_eq!(
                e.runtime.heap.string(packed[0]).unwrap(),
                expected_bytes,
                "{}",
                String::from_utf8_lossy(format)
            );
            if let Some(size) = size {
                assert_eq!(call(&mut e, packsize, &[fmt]), vec![int(size)]);
            }
            let unpacked = call(&mut e, unpack, &[fmt, packed[0]]);
            assert_eq!(
                unpack_values(&e, &unpacked),
                expected,
                "{}",
                String::from_utf8_lossy(format)
            );
        }
    }
}

#[test]
fn unpack_initial_position_uses_versioned_zero_and_far_negative_rules() {
    for source in [NUMBERS[2], NUMBERS[3]] {
        let mut e = setup(source);
        let version = e.runtime.module().header().version;
        let unpack = e.register_string_unpack().unwrap();
        let byte = binary(&mut e, b"B");
        let empty = binary(&mut e, b"");
        let data = binary(&mut e, b"\x12\x34");
        for position in [0, -2, -3, -100, i64::MIN] {
            if version == Version::Lua53 && position != -2 {
                let error = e
                    .run(unpack, &[byte, data, int(position)], RunConfig::default())
                    .unwrap_err();
                let raised = e.raised_value(&error).unwrap().unwrap();
                assert_eq!(
                    e.runtime.heap.string(raised).unwrap(),
                    b"bad argument #3 to 'string.unpack' (initial position out of string)"
                );
            } else {
                let values = call(&mut e, unpack, &[byte, data, int(position)]);
                assert_eq!(unpack_values(&e, &values), ["i:18", "i:2"]);
            }
        }
        let values = call(&mut e, unpack, &[byte, data, int(-1)]);
        assert_eq!(unpack_values(&e, &values), ["i:52", "i:3"]);
        let values = call(&mut e, unpack, &[empty, data, int(3)]);
        assert_eq!(unpack_values(&e, &values), ["i:3"]);
        let error = e
            .run(unpack, &[byte, data, int(3)], RunConfig::default())
            .unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(
            e.runtime.heap.string(raised).unwrap(),
            b"bad argument #2 to 'string.unpack' (data string too short)"
        );
        let error = e
            .run(unpack, &[empty, data, int(4)], RunConfig::default())
            .unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(
            e.runtime.heap.string(raised).unwrap(),
            b"bad argument #3 to 'string.unpack' (initial position out of string)"
        );
    }
}

#[test]
fn pack_float_integer_argument_uses_target_conversion() {
    for source in [NUMBERS[2], NUMBERS[3]] {
        let mut e = setup(source);
        let pack = e.register_string_pack().unwrap();
        let format = binary(&mut e, b"<b");
        let result = call(&mut e, pack, &[format, float(65.0)]);
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"A");
        assert!(matches!(
            e.inner.fp_requests.as_slice(),
            [FloatingPointRequest::ToInteger {
                to_bits: 64,
                signed: true,
                round: RoundMode::Zero,
                ..
            }]
        ));
        e.inner.reject_fp_at = Some(e.inner.fp_calls + 1);
        assert!(e
            .run(pack, &[format, float(65.0)], RunConfig::default())
            .is_err());
    }
}

#[test]
fn pack_unpacks_positions_endian_and_error_edges() {
    let mut e = setup(NUMBERS[3]);
    let pack = e.register_string_pack().unwrap();
    let unpack = e.register_string_unpack().unwrap();
    let packsize = e.register_string_packsize().unwrap();
    let fmt = binary(&mut e, b">H<HB");
    let packed = call(&mut e, pack, &[fmt, int(0x1234), int(0x5678), int(0xff)]);
    assert_eq!(
        e.runtime.heap.string(packed[0]).unwrap(),
        b"\x12\x34\x78\x56\xff"
    );
    let data = binary(&mut e, b"--\x12\x34\x78\x56\xff");
    let values = call(&mut e, unpack, &[fmt, data, int(3)]);
    assert_eq!(
        unpack_values(&e, &values),
        ["i:4660", "i:22136", "i:255", "i:8"]
    );
    let tail = binary(&mut e, b"\x00\x12\x34");
    let one = binary(&mut e, b">H");
    let values = call(&mut e, unpack, &[one, tail, int(-2)]);
    assert_eq!(unpack_values(&e, &values), ["i:4660", "i:4"]);

    for (format, args, callback) in [
        (b"i0".as_slice(), vec![], packsize),
        (b"i17".as_slice(), vec![], packsize),
        (b"c".as_slice(), vec![], packsize),
        (b"X".as_slice(), vec![], packsize),
        (b"Xc2".as_slice(), vec![], packsize),
        (b"!3i4".as_slice(), vec![], packsize),
        (b"s1".as_slice(), vec![], packsize),
        (b"z".as_slice(), vec![], packsize),
        (b"b".as_slice(), vec![int(128)], pack),
        (b"B".as_slice(), vec![int(-1)], pack),
        (b"c1".as_slice(), vec![binary(&mut e, b"ab")], pack),
        (b"z".as_slice(), vec![binary(&mut e, b"a\0b")], pack),
        (
            b"s1".as_slice(),
            vec![binary(&mut e, &vec![b'x'; 256])],
            pack,
        ),
        (b"c2147483647".as_slice(), vec![binary(&mut e, b"")], pack),
    ] {
        let fmt = binary(&mut e, format);
        let mut input = vec![fmt];
        input.extend(args);
        let error = e.run(callback, &input, RunConfig::default()).unwrap_err();
        assert!(e.raised_value(&error).unwrap().is_some(), "{format:?}");
    }
    for (format, bytes) in [
        (
            b"I9".as_slice(),
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x01".as_slice(),
        ),
        (b"z".as_slice(), b"abc".as_slice()),
        (b"c4".as_slice(), b"abc".as_slice()),
    ] {
        let fmt = binary(&mut e, format);
        let data = binary(&mut e, bytes);
        let error = e
            .run(unpack, &[fmt, data], RunConfig::default())
            .unwrap_err();
        assert!(e.raised_value(&error).unwrap().is_some(), "{format:?}");
    }
}

#[test]
fn packsize_uses_target_c_maxsize_and_stops_overlong_format_numerals() {
    for source in [NUMBERS[2], NUMBERS[3]] {
        let mut e = setup(source);
        let packsize = e.register_string_packsize().unwrap();
        let two = binary(&mut e, b"c1000000000c1000000000");
        assert_eq!(call(&mut e, packsize, &[two]), vec![int(2_000_000_000)]);
        let three = binary(&mut e, b"c1000000000c1000000000c1000000000");
        let error = e.run(packsize, &[three], RunConfig::default()).unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        let message = e.runtime.heap.string(raised).unwrap();
        assert_eq!(
            message,
            b"bad argument #1 to 'string.packsize' (format result too large)"
        );

        let long = binary(&mut e, b"c2147483647");
        let error = e.run(packsize, &[long], RunConfig::default()).unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        assert!(e
            .runtime
            .heap
            .string(raised)
            .unwrap()
            .ends_with(b"invalid format option '7'"));

        e.string_pack_profile.int_size = 2;
        let variable_after_limit = binary(&mut e, b"c30000c2767s1");
        let error = e
            .run(packsize, &[variable_after_limit], RunConfig::default())
            .unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        let expected = if e.runtime.module().header().version == Version::Lua53 {
            b"bad argument #1 to 'string.packsize' (format result too large)".as_slice()
        } else {
            b"bad argument #1 to 'string.packsize' (variable-length format)".as_slice()
        };
        assert_eq!(e.runtime.heap.string(raised).unwrap(), expected);
        let within = binary(&mut e, b"c10000c10000c10000");
        assert_eq!(call(&mut e, packsize, &[within]), vec![int(30_000)]);
        let over = binary(&mut e, b"c10000c10000c10000c10000");
        assert!(e.run(packsize, &[over], RunConfig::default()).is_err());
        let long = binary(&mut e, b"c100000");
        let error = e.run(packsize, &[long], RunConfig::default()).unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        assert!(e
            .runtime
            .heap
            .string(raised)
            .unwrap()
            .ends_with(b"invalid format option '0'"));

        // Native lstrlib assumes lua_Integer is at least as wide as C int.
        e.string_pack_profile.int_size = 16;
        let format = binary(&mut e, b"c1");
        assert!(e.run(packsize, &[format], RunConfig::default()).is_err());
    }
}

#[test]
fn binary_pack_callbacks_are_only_available_in_lua53_and_lua54() {
    for source in [NUMBERS[0], NUMBERS[1], NUMBERS[4]] {
        let mut e = setup(source);
        assert!(matches!(
            e.register_string_pack(),
            Err(RuntimeError::UnsupportedLibrary)
        ));
        assert!(matches!(
            e.register_string_unpack(),
            Err(RuntimeError::UnsupportedLibrary)
        ));
        assert!(matches!(
            e.register_string_packsize(),
            Err(RuntimeError::UnsupportedLibrary)
        ));
    }
}

#[test]
fn pack_profile_controls_native_byte_order_alignment_and_padding() {
    let mut e = setup(NUMBERS[3]);
    e.string_pack_profile.little_endian = false;
    e.string_pack_profile.long_size = 8;
    e.string_pack_profile.pad_byte = 0xaa;
    let pack = e.register_string_pack().unwrap();
    let unpack = e.register_string_unpack().unwrap();
    let packsize = e.register_string_packsize().unwrap();
    let format = binary(&mut e, b"!4=BxL");
    assert_eq!(call(&mut e, packsize, &[format]), [int(12)]);
    let packed = call(&mut e, pack, &[format, int(1), int(0x0102030405060708)]);
    assert_eq!(
        e.runtime.heap.string(packed[0]).unwrap(),
        b"\x01\xaa\xaa\xaa\x01\x02\x03\x04\x05\x06\x07\x08"
    );
    let values = call(&mut e, unpack, &[format, packed[0]]);
    assert_eq!(values, [int(1), int(0x0102030405060708), int(13)]);
}

#[test]
fn binary32_lua_numbers_and_four_byte_integers_follow_chunk_widths() {
    for version in [Version::Lua53, Version::Lua54] {
        let chunk = super::modern_binary32::chunk(version, 4, &[]);
        let module = LuaModule::parse(&chunk).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let pack = e.register_string_pack().unwrap();
        let unpack = e.register_string_unpack().unwrap();
        let packsize = e.register_string_packsize().unwrap();
        let fmt = binary(&mut e, b"<n d I8 i8");
        assert_eq!(call(&mut e, packsize, &[fmt]), [int(28)]);
        let packed = call(
            &mut e,
            pack,
            &[
                fmt,
                float(1.0000000001),
                float(1.0000000001),
                int(-1),
                int(-1),
            ],
        );
        assert_eq!(
            e.runtime.heap.string(packed[0]).unwrap(),
            from_hex("0000803f000000000000f03fffffffff00000000ffffffffffffffff")
        );
        assert_eq!(e.inner.fp_calls, 4);
        let values = call(&mut e, unpack, &[fmt, packed[0]]);
        assert_eq!(
            unpack_values(&e, &values),
            ["f:1", "f:1", "i:-1", "i:-1", "i:29"]
        );
        assert_eq!(e.inner.fp_calls, 7);
        let double = binary(&mut e, &1.0000000001f64.to_le_bytes());
        let format = binary(&mut e, b"<d");
        let values = call(&mut e, unpack, &[format, double]);
        assert_eq!(unpack_values(&e, &values), ["f:1", "i:9"]);
        assert_eq!(e.inner.fp_calls, 9);
    }
}

#[test]
fn binary64_chunk_float_pack_and_unpack_use_target_fp_conversion() {
    let mut e = setup(NUMBERS[3]);
    let pack = e.register_string_pack().unwrap();
    let unpack = e.register_string_unpack().unwrap();
    let format = binary(&mut e, b"<fd");
    let packed = call(&mut e, pack, &[format, float(1.0000000001), float(1.5)]);
    assert_eq!(
        e.runtime.heap.string(packed[0]).unwrap(),
        from_hex("0000803f000000000000f83f")
    );
    assert_eq!(e.inner.fp_calls, 1);
    let values = call(&mut e, unpack, &[format, packed[0]]);
    assert_eq!(unpack_values(&e, &values), ["f:1", "f:1.5", "i:13"]);
    assert_eq!(e.inner.fp_calls, 2);
}

#[test]
fn binary32_chunk_packs_integer_via_direct_target_conversion() {
    for version in [Version::Lua53, Version::Lua54] {
        let chunk = super::modern_binary32::chunk(version, 4, &[]);
        let module = LuaModule::parse(&chunk).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let pack = e.register_string_pack().unwrap();
        let format = binary(&mut e, b"<nd");
        let result = call(&mut e, pack, &[format, int(16_777_217), int(16_777_217)]);
        assert_eq!(
            e.runtime.heap.string(result[0]).unwrap(),
            from_hex("0000804b0000000000007041")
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
                    },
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
fn binary64_chunk_packs_integer_before_binary32_field_conversion() {
    let mut e = setup(NUMBERS[3]);
    let pack = e.register_string_pack().unwrap();
    let format = binary(&mut e, b"<fd");
    let result = call(&mut e, pack, &[format, int(16_777_217), int(i64::MAX)]);
    assert_eq!(
        e.runtime.heap.string(result[0]).unwrap(),
        from_hex("0000804b000000000000e043")
    );
    assert!(
        matches!(
            e.inner.fp_requests.as_slice(),
            [
                FloatingPointRequest::FromInteger {
                    to_bits: 64,
                    signed: true,
                    ..
                },
                FloatingPointRequest::Convert {
                    from_bits: 64,
                    to_bits: 32,
                    ..
                },
                FloatingPointRequest::FromInteger {
                    to_bits: 64,
                    signed: true,
                    ..
                }
            ]
        ),
        "{:?}",
        e.inner.fp_requests
    );
}

#[test]
fn binary_packing_matches_the_native_format_matrix() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/string-pack-native.json")).unwrap();
    for (name, source) in [("lua53", NUMBERS[2]), ("lua54", NUMBERS[3])] {
        let mut e = setup(source);
        let pack = e.register_string_pack().unwrap();
        let unpack = e.register_string_unpack().unwrap();
        let packsize = e.register_string_packsize().unwrap();
        let cases = oracle[name].as_array().unwrap();
        assert_eq!(cases.len(), 301);
        for case in cases {
            let format = case["format"].as_str().unwrap();
            let fmt = binary(&mut e, format.as_bytes());
            let mut arguments = vec![fmt];
            for argument in case["arguments"].as_array().unwrap() {
                let payload = argument[1].as_str().unwrap();
                arguments.push(match argument[0].as_str().unwrap() {
                    "i" => int(payload.parse().unwrap()),
                    "f" => float(f64::from_le_bytes(from_hex(payload).try_into().unwrap())),
                    "s" => binary(&mut e, &from_hex(payload)),
                    _ => unreachable!(),
                });
            }
            let packed = call(&mut e, pack, &arguments);
            assert_eq!(
                to_hex(e.runtime.heap.string(packed[0]).unwrap()),
                case["packed"].as_str().unwrap(),
                "{name} {format}"
            );
            if let Some(size) = case["size"].as_i64() {
                assert_eq!(
                    call(&mut e, packsize, &[fmt]),
                    [int(size)],
                    "{name} {format}"
                );
            }
            let decoded = call(&mut e, unpack, &[fmt, packed[0]]);
            let actual = decoded
                .iter()
                .map(|&value| match value >> 64 {
                    2 => serde_json::json!(["i", (value as u64 as i64).to_string()]),
                    3 => serde_json::json!([
                        "f",
                        to_hex(&f64::from_bits(value as u64).to_le_bytes())
                    ]),
                    4 => serde_json::json!(["s", to_hex(e.runtime.heap.string(value).unwrap())]),
                    _ => unreachable!(),
                })
                .collect::<Vec<_>>();
            assert_eq!(
                actual,
                *case["decoded"].as_array().unwrap(),
                "{name} {format}"
            );
        }
    }
}

#[test]
fn binary_pack_errors_match_native_lua53_and_lua54() {
    for source in [NUMBERS[2], NUMBERS[3]] {
        let mut e = setup(source);
        let pack = e.register_string_pack().unwrap();
        let packsize = e.register_string_packsize().unwrap();
        let unpack = e.register_string_unpack().unwrap();
        let long = binary(&mut e, &vec![b'x'; 256]);
        let too_long = binary(&mut e, b"ab");
        let contains_zero = binary(&mut e, b"a\0b");
        let oversized_integer = binary(&mut e, b"\0\0\0\0\0\0\0\0\x01");
        let short_data = binary(&mut e, b"abc");
        let empty = binary(&mut e, b"");
        let cases: Vec<(u128, &[u8], Vec<u128>, &str)> = vec![
            (
                pack,
                b"i0",
                vec![int(0)],
                "integral size (0) out of limits [1,16]",
            ),
            (
                pack,
                b"I17",
                vec![int(0)],
                "integral size (17) out of limits [1,16]",
            ),
            (pack, b"c", vec![], "missing size for format option 'c'"),
            (
                pack,
                b"X",
                vec![],
                "bad argument #1 to 'string.pack' (invalid next option for option 'X')",
            ),
            (
                pack,
                b"!3i4",
                vec![int(1)],
                "bad argument #1 to 'string.pack' (format asks for alignment not power of 2)",
            ),
            (
                pack,
                b"b",
                vec![int(128)],
                "bad argument #2 to 'string.pack' (integer overflow)",
            ),
            (
                pack,
                b"B",
                vec![int(-1)],
                "bad argument #2 to 'string.pack' (unsigned overflow)",
            ),
            (
                pack,
                b"c1",
                vec![too_long],
                "bad argument #2 to 'string.pack' (string longer than given size)",
            ),
            (
                pack,
                b"z",
                vec![contains_zero],
                "bad argument #2 to 'string.pack' (string contains zeros)",
            ),
            (
                pack,
                b"s1",
                vec![long],
                "bad argument #2 to 'string.pack' (string length does not fit in given size)",
            ),
            (
                packsize,
                b"s1",
                vec![],
                "bad argument #1 to 'string.packsize' (variable-length format)",
            ),
            (
                packsize,
                b"z",
                vec![],
                "bad argument #1 to 'string.packsize' (variable-length format)",
            ),
            (
                unpack,
                b"I9",
                vec![oversized_integer],
                "9-byte integer does not fit into Lua Integer",
            ),
            (
                unpack,
                b"c4",
                vec![short_data],
                "bad argument #2 to 'string.unpack' (data string too short)",
            ),
            (
                unpack,
                b"B",
                vec![empty, int(2)],
                "bad argument #3 to 'string.unpack' (initial position out of string)",
            ),
        ];
        for (callback, format, values, expected) in cases {
            let fmt = binary(&mut e, format);
            let mut args = vec![fmt];
            args.extend(values);
            let error = e.run(callback, &args, RunConfig::default()).unwrap_err();
            let raised = e.raised_value(&error).unwrap().unwrap();
            assert_eq!(
                e.runtime.heap.string(raised).unwrap(),
                expected.as_bytes(),
                "{format:?}"
            );
        }
    }
}
