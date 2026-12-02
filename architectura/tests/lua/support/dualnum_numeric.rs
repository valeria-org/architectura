use super::metatables::attach;
use super::*;
use architectura::reference::FloatingPointRequest;
use flua::Endianness;

fn uleb(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = value as u8 & 127;
        value >>= 7;
        out.push(byte | if value == 0 { 0 } else { 128 });
        if value == 0 {
            return;
        }
    }
}

fn chunk(
    v: Version,
    order: Endianness,
    fr2: bool,
    words: &[u32],
    number: Option<(u64, bool)>,
) -> Vec<u8> {
    let mut proto = vec![0, 2, 8, 0, 0, u8::from(number.is_some())];
    uleb(words.len() as u64, &mut proto);
    for &instruction in words {
        proto.extend(if order == Endianness::Little {
            instruction.to_le_bytes()
        } else {
            instruction.to_be_bytes()
        });
    }
    if let Some((bits, integer)) = number {
        uleb(
            (u64::from(bits as u32) << 1) | u64::from(!integer),
            &mut proto,
        );
        if !integer {
            uleb(bits >> 32, &mut proto);
        }
    }
    let flags = 2
        | u8::from(order == Endianness::Big)
        | if fr2 { 8 } else { 0 }
        | if v == Version::LuaJit21BitOps { 16 } else { 0 };
    let mut bytes = vec![0x1b, b'L', b'J', 2, flags];
    uleb(proto.len() as u64, &mut bytes);
    bytes.extend(proto);
    bytes.push(0);
    bytes
}

fn arithmetic(
    v: Version,
    order: Endianness,
    fr2: bool,
    code: Code,
    left: u128,
    right: u128,
    number: Option<(u64, bool)>,
) -> u128 {
    let unary = matches!(code, Code::LjUnm | Code::LjBnot);
    let words = [
        word(
            v,
            code,
            &[2, 0, if number.is_some() { 0 } else { 1 }][..if unary { 2 } else { 3 }],
        ),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = chunk(v, order, fr2, &words, number);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut environment = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    environment.luajit_dualnum = true;
    environment
        .run(entry, &[left, right], RunConfig::default())
        .unwrap()[0]
}

#[test]
fn dualnum_arithmetic_preserves_integer_results_and_float_fallbacks() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for (code, left, right, expected) in [
                    (Code::LjAddvv, int(2), int(3), int(5)),
                    (
                        Code::LjAddvv,
                        int(i32::MAX.into()),
                        int(1),
                        float(2147483648.0),
                    ),
                    (Code::LjSubvv, int(2), int(7), int(-5)),
                    (
                        Code::LjSubvv,
                        int(i32::MIN.into()),
                        int(1),
                        float(-2147483649.0),
                    ),
                    (Code::LjMulvv, int(-7), int(3), int(-21)),
                    (
                        Code::LjMulvv,
                        int(i32::MAX.into()),
                        int(2),
                        float(4294967294.0),
                    ),
                    (Code::LjMulvv, int(0), int(-2), int(0)),
                    (Code::LjUnm, int(-7), 0, int(7)),
                    (Code::LjUnm, int(0), 0, float(-0.0)),
                    (Code::LjUnm, int(i32::MIN.into()), 0, float(2147483648.0)),
                    (Code::LjAddvv, int(2), float(3.0), float(5.0)),
                    (Code::LjAddvv, float(2.0), int(3), float(5.0)),
                    (Code::LjAddvv, int(2), float(0.5), float(2.5)),
                    (Code::LjDivvv, int(3), int(2), float(1.5)),
                    (Code::LjModvv, int(7), int(2), float(1.0)),
                    (Code::LjPow, int(2), int(3), float(8.0)),
                ] {
                    assert_eq!(arithmetic(v, order, fr2, code, left, right, None), expected);
                }
                for (code, expected) in [
                    (Code::LjAddvn, int(9)),
                    (Code::LjAddnv, int(9)),
                    (Code::LjSubvn, int(-5)),
                    (Code::LjSubnv, int(5)),
                    (Code::LjMulvn, int(14)),
                    (Code::LjMulnv, int(14)),
                    (Code::LjDivvn, float(2.0 / 7.0)),
                    (Code::LjDivnv, float(3.5)),
                    (Code::LjModvn, float(2.0)),
                    (Code::LjModnv, float(1.0)),
                ] {
                    assert_eq!(
                        arithmetic(v, order, fr2, code, int(2), 0, Some((7, true))),
                        expected
                    );
                }
                assert_eq!(
                    arithmetic(
                        v,
                        order,
                        fr2,
                        Code::LjAddvn,
                        int(2),
                        0,
                        Some((7.0f64.to_bits(), false)),
                    ),
                    float(9.0)
                );
            }
        }
    }
}

#[test]
fn dualnum_float_fallback_converts_integer_through_target_fp() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let words = [
            word(version, Code::LjAddvv, &[2, 0, 1]),
            word(version, Code::LjRet1, &[2, 2]),
        ];
        let bytes = chunk(version, Endianness::Little, false, &words, None);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut environment =
            RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        environment.luajit_dualnum = true;
        assert_eq!(
            environment
                .run(entry, &[int(-2), float(3.0)], RunConfig::default())
                .unwrap(),
            [float(1.0)]
        );
        assert!(matches!(
            environment.inner.fp_requests.first(),
            Some(FloatingPointRequest::FromInteger {
                value,
                to_bits: 64,
                signed: true,
                ..
            }) if value.low_u64() as i64 == -2
        ));
    }
}

#[test]
fn dualnum_bitwise_results_are_integer_tagged() {
    let v = Version::LuaJit21BitOps;
    for order in [Endianness::Little, Endianness::Big] {
        for fr2 in [false, true] {
            for (code, left, right, expected) in [
                (Code::LjBnot, int(0), 0, int(-1)),
                (Code::LjBand, int(-1), int(6), int(6)),
                (
                    Code::LjBor,
                    int(i32::MIN.into()),
                    int(1),
                    int(i64::from(i32::MIN) + 1),
                ),
                (Code::LjBxor, int(-1), int(1), int(-2)),
                (Code::LjBshl, int(1), int(31), int(i32::MIN.into())),
                (Code::LjBshr, int(-1), int(1), int(i32::MAX.into())),
                (Code::LjBsar, int(-2), int(1), int(-1)),
                (Code::LjBand, float(1.5), float(3.0), int(2)),
            ] {
                assert_eq!(arithmetic(v, order, fr2, code, left, right, None), expected);
            }
        }
    }
}

#[test]
fn dualnum_integer_fast_paths_do_not_require_an_fp_binding() {
    for (code, left, right, expected) in [
        (Code::LjAddvv, int(2), int(3), int(5)),
        (Code::LjSubvv, int(2), int(3), int(-1)),
        (Code::LjMulvv, int(2), int(3), int(6)),
        (Code::LjUnm, int(0), 0, float(-0.0)),
        (Code::LjUnm, int(i32::MIN.into()), 0, float(2147483648.0)),
        (Code::LjBnot, int(2), 0, int(-3)),
        (Code::LjBand, int(3), int(2), int(2)),
        (Code::LjBshr, int(-1), int(1), int(i32::MAX.into())),
        (Code::LjBsar, int(-2), int(1), int(-1)),
    ] {
        let v = Version::LuaJit21BitOps;
        let unary = matches!(code, Code::LjUnm | Code::LjBnot);
        let words = [
            word(v, code, &[2, 0, 1][..if unary { 2 } else { 3 }]),
            word(v, Code::LjRet1, &[2, 2]),
        ];
        let bytes = chunk(v, Endianness::Little, true, &words, None);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        environment.luajit_dualnum = true;
        assert_eq!(
            environment
                .run(entry, &[left, right], RunConfig::default())
                .unwrap(),
            [expected],
            "{code:?}"
        );
    }
}

fn compare(
    v: Version,
    order: Endianness,
    fr2: bool,
    code: Code,
    left: u128,
    right: u128,
    number: Option<(u64, bool)>,
) -> bool {
    let fields: &[i64] = if matches!(code, Code::LjIseqn | Code::LjIsnen) {
        &[0, 0]
    } else {
        &[0, 1]
    };
    let words = [
        word(v, Code::LjKpri, &[2, 1]),
        word(v, Code::LjKpri, &[3, 2]),
        word(v, code, fields),
        word(v, Code::LjJmp, &[0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
        word(v, Code::LjRet1, &[3, 2]),
    ];
    let bytes = chunk(v, order, fr2, &words, number);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut environment = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    environment.luajit_dualnum = true;
    environment
        .run(entry, &[left, right], RunConfig::default())
        .unwrap()[0]
        == TRUE_VALUE
}

#[test]
fn dualnum_comparisons_cover_integer_float_and_nan_pairs() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for (code, left, right, expected) in [
                    (Code::LjIseqv, int(7), int(7), true),
                    (Code::LjIsnev, int(7), int(8), true),
                    (Code::LjIseqv, int(7), float(7.0), true),
                    (Code::LjIseqv, int(0), float(-0.0), true),
                    (Code::LjIseqv, float(7.0), float(7.0), true),
                    (Code::LjIseqv, int(7), float(f64::NAN), false),
                    (
                        Code::LjIslt,
                        int(i32::MIN.into()),
                        float(-2147483647.0),
                        true,
                    ),
                    (Code::LjIsle, int(7), float(7.0), true),
                    (Code::LjIsge, int(7), float(f64::NAN), true),
                    (Code::LjIsgt, int(7), float(8.0), false),
                    (Code::LjIslt, float(1.0), float(2.0), true),
                ] {
                    assert_eq!(compare(v, order, fr2, code, left, right, None), expected);
                }
                assert!(compare(
                    v,
                    order,
                    fr2,
                    Code::LjIseqn,
                    int(7),
                    0,
                    Some((7, true))
                ));
                assert!(compare(
                    v,
                    order,
                    fr2,
                    Code::LjIsnen,
                    int(8),
                    0,
                    Some((7, true))
                ));
                assert!(compare(
                    v,
                    order,
                    fr2,
                    Code::LjIseqn,
                    int(7),
                    0,
                    Some((7.0f64.to_bits(), false))
                ));
            }
        }
    }
}

#[test]
fn dualnum_numeric_fallback_preserves_string_coercion_and_arithmetic_methods() {
    let v = Version::LuaJit21;
    let words = [
        word(v, Code::LjAddvv, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = chunk(v, Endianness::Little, true, &words, None);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let text = runtime.heap.intern(b"3").unwrap();
    let table = runtime.heap.new_table().unwrap();
    let mut environment = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    environment.luajit_dualnum = true;
    assert_eq!(
        environment
            .run(entry, &[int(2), text], RunConfig::default())
            .unwrap(),
        [int(5)]
    );
    let overflow = environment.runtime.heap.intern(b"2147483647").unwrap();
    assert_eq!(
        environment
            .run(entry, &[int(1), overflow], RunConfig::default())
            .unwrap(),
        [float(2147483648.0)]
    );
    let fraction = environment.runtime.heap.intern(b"3.5").unwrap();
    assert_eq!(
        environment
            .run(entry, &[int(2), fraction], RunConfig::default())
            .unwrap(),
        [float(5.5)]
    );
    environment.luajit_dualnum_string_number = None;
    environment.string_number = |_, _| Ok(Some(float(10.0)));
    assert_eq!(
        environment
            .run(entry, &[int(2), text], RunConfig::default())
            .unwrap(),
        [float(12.0)]
    );
    let method = environment
        .register_native(|_, _| Ok(vec![float(12.5)]))
        .unwrap();
    attach(&mut environment.runtime.heap, table, b"__add", method);
    assert_eq!(
        environment
            .run(entry, &[table, int(2)], RunConfig::default())
            .unwrap(),
        [float(12.5)]
    );
}

#[test]
fn dualnum_target_text_scanner_serves_vm_and_tonumber() {
    for version in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let words = [
            word(version, Code::LjAddvv, &[2, 0, 1]),
            word(version, Code::LjRet1, &[2, 2]),
        ];
        let bytes = chunk(version, Endianness::Little, true, &words, None);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let text = runtime.heap.intern(b"3.0").unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.luajit_dualnum = true;
        e.string_number = |_, _| panic!("value-only parser must be bypassed");
        e.luajit_dualnum_string_number = None;
        e.string_number_with_fp = Some(super::numeric_text_fp::target_text);
        assert_eq!(
            e.run(entry, &[int(2), text], RunConfig::default()).unwrap(),
            [int(5)]
        );
        let tonumber = e.register_tonumber().unwrap();
        assert_eq!(
            e.run(tonumber, &[text], RunConfig::default()).unwrap(),
            [int(3)]
        );
        assert_eq!(
            e.inner
                .fp_requests
                .iter()
                .filter(|request| matches!(
                    request,
                    FloatingPointRequest::FromInteger { to_bits: 64, .. }
                ))
                .count(),
            2
        );
        e.string_number_with_fp = None;
        e.string_number = c_locale_string_number;
        e.luajit_dualnum_string_number = Some(c_locale_luajit_dualnum_string_number);
        assert_eq!(
            e.run(tonumber, &[text], RunConfig::default()).unwrap(),
            [int(3)]
        );
        let negative_zero = e.runtime.heap.intern(b"-0").unwrap();
        assert_eq!(
            e.run(tonumber, &[negative_zero], RunConfig::default())
                .unwrap(),
            [float(-0.0)]
        );
        let large = e.runtime.heap.intern(b"2147483648").unwrap();
        assert_eq!(
            e.run(tonumber, &[large], RunConfig::default()).unwrap(),
            [float(2147483648.0)]
        );
        e.luajit_dualnum = false;
        assert_eq!(
            e.run(tonumber, &[text], RunConfig::default()).unwrap(),
            [float(3.0)]
        );
        e.string_number_with_fp = Some(super::numeric_text_fp::wrong_integer_text);
        assert!(matches!(
            e.run(tonumber, &[text], RunConfig::default()),
            Err(EnvironmentError::Failure { .. })
        ));
        e.luajit_dualnum = true;
        e.string_number_with_fp = Some(super::numeric_text_fp::wide_integer_text);
        assert!(matches!(
            e.run(tonumber, &[text], RunConfig::default()),
            Err(EnvironmentError::Failure { .. })
        ));
    }
}

#[test]
fn dualnum_ffi_shift_without_a_cdata_left_operand_returns_an_integer() {
    let v = Version::LuaJit21BitOps;
    let words = [
        word(v, Code::LjBshl, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = chunk(v, Endianness::Little, true, &words, None);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let shift = runtime.heap.new_cdata(CdataValue::Int64(1)).unwrap();
    let mut environment = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    for dualnum in [false, true] {
        environment.luajit_dualnum = dualnum;
        assert_eq!(
            environment
                .run(entry, &[int(1), shift], RunConfig::default())
                .unwrap(),
            [if dualnum { int(2) } else { float(2.0) }]
        );
        assert_eq!(environment.inner.fp_requests.len(), 1);
    }
    assert!(matches!(
        environment.inner.fp_requests.as_slice(),
        [FloatingPointRequest::FromInteger {
            to_bits: 64,
            signed: true,
            ..
        }]
    ));
}

#[test]
fn luajit_ffi_bitwise_float_inputs_request_num2bit_before_wide_conversion() {
    let v = Version::LuaJit21BitOps;
    for order in [Endianness::Little, Endianness::Big] {
        for fr2 in [false, true] {
            for dualnum in [false, true] {
                for (code, number, cdata, cdata_left, expected_cdata, expected_number) in [
                    (
                        Code::LjBand,
                        3.5,
                        CdataValue::Uint64(u64::MAX),
                        false,
                        Some(CdataValue::Uint64(3)),
                        None,
                    ),
                    (
                        Code::LjBshl,
                        1.9,
                        CdataValue::Int64(1),
                        true,
                        Some(CdataValue::Int64(2)),
                        None,
                    ),
                    (
                        Code::LjBshl,
                        1.5,
                        CdataValue::Int64(1),
                        false,
                        None,
                        Some(if dualnum { int(4) } else { float(4.0) }),
                    ),
                ] {
                    let words = [word(v, code, &[2, 0, 1]), word(v, Code::LjRet1, &[2, 2])];
                    let bytes = chunk(v, order, fr2, &words, None);
                    let module = LuaModule::parse(&bytes).unwrap();
                    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                    let entry = runtime.load_root().unwrap();
                    let object = runtime.heap.new_cdata(cdata).unwrap();
                    let (left, right) = if cdata_left {
                        (object, float(number))
                    } else {
                        (float(number), object)
                    };
                    let mut environment =
                        RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
                    environment.luajit_dualnum = dualnum;
                    let result = environment
                        .run(entry, &[left, right], RunConfig::default())
                        .unwrap()[0];
                    assert_eq!(
                        environment.inner.fp_calls,
                        if expected_cdata.is_some() || (expected_number.is_some() && !dualnum) {
                            2
                        } else {
                            1
                        },
                        "{code:?} {number}"
                    );
                    if let Some(expected) = expected_cdata {
                        assert_eq!(environment.runtime.heap.cdata(result).unwrap(), expected);
                    } else {
                        assert_eq!(Some(result), expected_number);
                    }
                }
            }
        }
    }
}

#[test]
fn luajit_ffi_bitwise_refuses_a_missing_fp_status_binding_before_allocation() {
    let v = Version::LuaJit21BitOps;
    let words = [
        word(v, Code::LjBand, &[2, 0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
    ];
    let bytes = chunk(v, Endianness::Little, true, &words, None);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let cdata = runtime
        .heap
        .new_cdata(CdataValue::Uint64(u64::MAX))
        .unwrap();
    let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let before = environment.runtime.heap.object_count();
    assert!(matches!(
        environment.run(entry, &[float(3.5), cdata], RunConfig::default()),
        Err(EnvironmentError::Unsupported {
            surface: "floating point",
            ..
        })
    ));
    assert_eq!(environment.runtime.heap.object_count(), before);
}

#[test]
fn dualnum_object_comparison_keeps_matching_equality_methods() {
    let v = Version::LuaJit21;
    let words = [
        word(v, Code::LjKpri, &[2, 1]),
        word(v, Code::LjKpri, &[3, 2]),
        word(v, Code::LjIseqv, &[0, 1]),
        word(v, Code::LjJmp, &[0, 1]),
        word(v, Code::LjRet1, &[2, 2]),
        word(v, Code::LjRet1, &[3, 2]),
    ];
    let bytes = chunk(v, Endianness::Little, true, &words, None);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let left = runtime.heap.new_table().unwrap();
    let right = runtime.heap.new_table().unwrap();
    let mut environment = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    environment.luajit_dualnum = true;
    let method = environment
        .register_native(|_, _| Ok(vec![TRUE_VALUE]))
        .unwrap();
    attach(&mut environment.runtime.heap, left, b"__eq", method);
    attach(&mut environment.runtime.heap, right, b"__eq", method);
    assert_eq!(
        environment
            .run(entry, &[left, right], RunConfig::default())
            .unwrap(),
        [TRUE_VALUE]
    );
}

fn assertion(
    v: Version,
    order: Endianness,
    fr2: bool,
    code: Code,
    expected_type: i64,
    input: u128,
) -> u128 {
    let words = [
        word(v, code, &[0, expected_type]),
        word(v, Code::LjRet1, &[0, 2]),
    ];
    let bytes = chunk(v, order, fr2, &words, None);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut environment = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    environment.luajit_dualnum = true;
    environment
        .run(entry, &[input], RunConfig::default())
        .unwrap()[0]
}

#[test]
fn luajit_type_assertions_preserve_or_convert_argument_slots() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for (code, d, input, result) in [
                    (Code::LjIstype, 1, 0, 0),
                    (Code::LjIstype, 2, FALSE_VALUE, FALSE_VALUE),
                    (Code::LjIstype, 3, TRUE_VALUE, TRUE_VALUE),
                    (Code::LjIstype, 14, int(-3), int(-3)),
                    (Code::LjIstype, 14, float(-3.75), int(-3)),
                    (Code::LjIstype, 14, float(-0.0), int(0)),
                    (
                        Code::LjIstype,
                        14,
                        float(2147483648.0),
                        int(i32::MIN.into()),
                    ),
                    (Code::LjIstype, 14, float(f64::NAN), int(i32::MIN.into())),
                    (
                        Code::LjIstype,
                        14,
                        float(f64::INFINITY),
                        int(i32::MIN.into()),
                    ),
                    (Code::LjIstype, 15, int(-3), float(-3.0)),
                    (Code::LjIsnum, 15, int(7), float(7.0)),
                    (Code::LjIsnum, 15, float(7.5), float(7.5)),
                ] {
                    assert_eq!(assertion(v, order, fr2, code, d, input), result);
                }
                for (code, d, source, expected) in [
                    (Code::LjIsnum, 15, b"7.5".as_slice(), float(7.5)),
                    (Code::LjIsnum, 15, b"7".as_slice(), float(7.0)),
                    (Code::LjIstype, 14, b"-12".as_slice(), int(-12)),
                    (Code::LjIstype, 14, b"-0".as_slice(), int(0)),
                    (Code::LjIstype, 15, b"7".as_slice(), float(7.0)),
                ] {
                    let words = [word(v, code, &[0, d]), word(v, Code::LjRet1, &[0, 2])];
                    let bytes = chunk(v, order, fr2, &words, None);
                    let module = LuaModule::parse(&bytes).unwrap();
                    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                    let entry = runtime.load_root().unwrap();
                    let input = runtime.heap.intern(source).unwrap();
                    let mut environment =
                        RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
                    environment.luajit_dualnum = true;
                    assert_eq!(
                        environment
                            .run(entry, &[input], RunConfig::default())
                            .unwrap(),
                        [expected]
                    );
                }
            }
        }
    }
}

#[test]
fn luajit_numeric_assertion_uses_target_integer_conversion() {
    let version = Version::LuaJit21;
    let words = [
        word(version, Code::LjIstype, &[0, 15]),
        word(version, Code::LjRet1, &[0, 2]),
    ];
    let bytes = chunk(version, Endianness::Little, false, &words, None);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.luajit_dualnum = true;
    assert_eq!(
        e.run(entry, &[int(-7)], RunConfig::default()).unwrap(),
        [float(-7.0)]
    );
    assert!(matches!(
        e.inner.fp_requests.as_slice(),
        [FloatingPointRequest::FromInteger {
            signed: true,
            to_bits: 64,
            ..
        }]
    ));
}

#[test]
fn luajit_integer_assertion_uses_the_selected_target_conversion() {
    fn target(value: f64) -> Result<i32, EnvironmentError> {
        if value.is_nan() {
            Err(EnvironmentError::unsupported(
                "LuaJIT integer assertion",
                "target refused NaN",
            ))
        } else {
            Ok(42)
        }
    }
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        let words = [
            word(v, Code::LjIstype, &[0, 14]),
            word(v, Code::LjRet1, &[0, 2]),
        ];
        let bytes = chunk(v, Endianness::Little, true, &words, None);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let text = runtime.heap.intern(b"0.5").unwrap();
        let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        environment.luajit_dualnum = true;
        environment.luajit_iterator_index_conversion = Some(target);
        assert_eq!(
            environment
                .run(entry, &[text], RunConfig::default())
                .unwrap(),
            [int(42)]
        );
        assert!(matches!(
            environment.run(entry, &[float(f64::NAN)], RunConfig::default()),
            Err(EnvironmentError::Unsupported { .. })
        ));
    }
}

#[test]
fn luajit_type_assertions_cover_heap_types_and_errors() {
    let v = Version::LuaJit21;
    for d in [5, 7, 9, 11, 12] {
        let words = [
            word(v, Code::LjIstype, &[0, d]),
            word(v, Code::LjRet1, &[0, 2]),
        ];
        let bytes = chunk(v, Endianness::Little, true, &words, None);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        environment.luajit_dualnum = true;
        let input = match d {
            5 => environment.runtime.heap.intern(b"hello").unwrap(),
            7 => {
                let create = environment.register_coroutine_create().unwrap();
                environment
                    .run(create, &[entry], RunConfig::default())
                    .unwrap()[0]
            }
            9 => environment.register_native(|_, _| Ok(vec![])).unwrap(),
            11 => environment
                .runtime
                .heap
                .new_cdata(CdataValue::Int64(3))
                .unwrap(),
            12 => environment.runtime.heap.new_table().unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(
            environment
                .run(entry, &[input], RunConfig::default())
                .unwrap(),
            [input]
        );
    }

    let words = [
        word(v, Code::LjIstype, &[0, 5]),
        word(v, Code::LjRet1, &[0, 2]),
    ];
    let bytes = chunk(v, Endianness::Little, true, &words, None);
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    environment.luajit_dualnum = true;
    let result = environment
        .run(entry, &[int(42)], RunConfig::default())
        .unwrap();
    assert_eq!(environment.runtime.heap.string(result[0]).unwrap(), b"42");
    assert!(environment
        .run(entry, &[TRUE_VALUE], RunConfig::default())
        .is_err());
    assert_eq!(
        environment.runtime.last_error,
        Some(RuntimeError::TypeError)
    );
}
