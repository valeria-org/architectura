use super::*;
use architectura::reference::FloatingPointRequest;
use architectura_core::RoundMode;

fn single_number_iterator_chunk(version: Version, width: u8, integral: bool) -> Vec<u8> {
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
        u8::from(integral),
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
    bytes.extend([0, 0, 2]);
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(word(version, Code::Return, &[0, 1, 0]).to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    if version == Version::Lua52 {
        bytes.extend([0u8; 12]);
    }
    bytes.extend([0u8; 12]);
    bytes
}

#[test]
fn puc_ipairs_controls_use_target_float_conversion_and_chunk_width() {
    let mut sources = Vec::new();
    for version in [Version::Lua51, Version::Lua52] {
        sources.push(single_number_iterator_chunk(version, 4, false));
    }
    for version in [Version::Lua53, Version::Lua54] {
        for width in [4, 8] {
            sources.push(super::modern_binary32::chunk(version, width, &[]));
        }
    }
    sources.extend(NUMBERS[..4].iter().map(|source| source.to_vec()));
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let header = module.header();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let table = e.runtime.heap.new_table().unwrap();
        e.runtime.heap.raw_set(table, int(2), TRUE_VALUE).unwrap();
        let ipairs = e.register_ipairs().unwrap();
        let aux = e.run(ipairs, &[table], RunConfig::default()).unwrap()[0];
        e.inner.fp_requests.clear();
        assert_eq!(
            e.run(aux, &[table, float(1.0)], RunConfig::default())
                .unwrap(),
            vec![
                if matches!(header.version, Version::Lua51 | Version::Lua52) {
                    float(2.0)
                } else {
                    int(2)
                },
                TRUE_VALUE
            ],
            "{:?}",
            header.version
        );
        assert!(matches!(
            e.inner.fp_requests.iter().find(|request| matches!(request, FloatingPointRequest::ToInteger { .. })),
            Some(FloatingPointRequest::ToInteger {
                value,
                to_bits,
                signed: true,
                round: RoundMode::Zero,
            }) if value.bits() == u16::from(header.number_size) * 8
                && *to_bits == if matches!(header.version, Version::Lua51 | Version::Lua52) {
                    64
                } else {
                    u16::from(header.integer_size) * 8
                }
        ));
        let expected_prefix = if header.number_size == 4 { 2 } else { 0 };
        assert!(matches!(
            &e.inner.fp_requests[..expected_prefix],
            [] | [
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
            ]
        ));
        e.inner.fp_requests.clear();
        let fraction = e.run(aux, &[table, float(1.75)], RunConfig::default());
        if matches!(header.version, Version::Lua51 | Version::Lua52) {
            assert_eq!(fraction.unwrap(), vec![float(2.0), TRUE_VALUE]);
            assert!(matches!(
                e.inner
                    .fp_requests
                    .iter()
                    .find(|request| matches!(request, FloatingPointRequest::ToInteger { .. })),
                Some(FloatingPointRequest::ToInteger { .. })
            ));
        } else {
            assert!(fraction.is_err());
            assert_eq!(e.inner.fp_requests.len(), expected_prefix);
        }
        if header.number_size == 4 {
            e.runtime
                .heap
                .raw_set(table, int(16_777_217), TRUE_VALUE)
                .unwrap();
            assert_eq!(
                e.run(aux, &[table, float(16_777_217.0)], RunConfig::default())
                    .unwrap(),
                vec![
                    if matches!(header.version, Version::Lua51 | Version::Lua52) {
                        float(16_777_216.0)
                    } else {
                        int(16_777_217)
                    },
                    TRUE_VALUE
                ]
            );
        }
        e.inner.reject_fp_at = Some(e.inner.fp_calls + expected_prefix + 1);
        assert!(e
            .run(aux, &[table, float(1.0)], RunConfig::default())
            .is_err());
        e.inner.reject_fp_at = Some(e.inner.fp_calls + 1);
        assert!(e
            .run(aux, &[table, float(1.0)], RunConfig::default())
            .is_err());
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), TRUE_VALUE);
    }
}

#[test]
fn logical_next_preserves_key_types_numeric_aliases_and_invalid_key_errors() {
    let mut heap = LuaHeap::new(HeapLimits::default()).unwrap();
    let table = heap.new_table().unwrap();
    let string = heap.intern(b"key").unwrap();
    heap.raw_set(table, FALSE_VALUE, int(11)).unwrap();
    heap.raw_set(table, int(1), FALSE_VALUE).unwrap();
    heap.raw_set(table, string, TRUE_VALUE).unwrap();
    assert_eq!(
        heap.raw_next(table, 0, Some(8), 8, false).unwrap(),
        Some((FALSE_VALUE, int(11)))
    );
    assert_eq!(
        heap.raw_next(table, FALSE_VALUE, Some(8), 8, false)
            .unwrap(),
        Some((int(1), FALSE_VALUE))
    );
    assert_eq!(
        heap.raw_next(table, float(1.0), Some(8), 8, false).unwrap(),
        Some((string, TRUE_VALUE))
    );
    assert_eq!(
        heap.raw_next(table, string, Some(8), 8, false).unwrap(),
        None
    );
    assert_eq!(
        heap.raw_next(table, FALSE_VALUE, None, 8, false).unwrap(),
        Some((float(1.0), FALSE_VALUE))
    );
    assert_eq!(
        heap.raw_next(table, int(2), Some(8), 8, false),
        Err(RuntimeError::InvalidNextKey)
    );
    assert_eq!(
        heap.raw_next(table, float(f64::NAN), Some(8), 8, false),
        Err(RuntimeError::InvalidNextKey)
    );
    assert_eq!(
        heap.raw_next(FALSE_VALUE, 0, Some(8), 8, false),
        Err(RuntimeError::TypeError)
    );
    let wide = heap.new_table().unwrap();
    heap.raw_set(wide, int(i64::MAX), TRUE_VALUE).unwrap();
    assert_eq!(
        heap.raw_next(wide, 0, None, 8, false),
        Err(RuntimeError::IntegerRepresentationError)
    );
    assert_eq!(
        heap.raw_next(wide, 0, Some(4), 8, false),
        Err(RuntimeError::IntegerRepresentationError)
    );
    let narrow = heap.new_table().unwrap();
    heap.raw_set(narrow, int(16_777_217), TRUE_VALUE).unwrap();
    assert_eq!(
        heap.raw_next(narrow, 0, None, 4, false),
        Err(RuntimeError::IntegerRepresentationError)
    );
    heap.raw_set(narrow, int(16_777_217), 0).unwrap();
    heap.raw_set(narrow, int(16_777_218), TRUE_VALUE).unwrap();
    assert_eq!(
        heap.raw_next(narrow, 0, None, 4, false).unwrap(),
        Some((float(16_777_218.0), TRUE_VALUE))
    );
    let fractional = heap.new_table().unwrap();
    heap.raw_set(fractional, float(0.1), TRUE_VALUE).unwrap();
    assert_eq!(
        heap.raw_next(fractional, 0, None, 4, false),
        Err(RuntimeError::IntegerRepresentationError)
    );
    heap.raw_set(fractional, float(0.1), 0).unwrap();
    heap.raw_set(fractional, float(0.5), TRUE_VALUE).unwrap();
    assert_eq!(
        heap.raw_next(fractional, 0, None, 4, false).unwrap(),
        Some((float(0.5), TRUE_VALUE))
    );
    assert_eq!(
        heap.raw_next(fractional, 0, Some(4), 4, true),
        Err(RuntimeError::IntegerRepresentationError)
    );
}

#[test]
fn next_boxes_legacy_integer_keys_through_target_fp() {
    for source in [
        single_number_iterator_chunk(Version::Lua51, 4, false),
        single_number_iterator_chunk(Version::Lua52, 8, false),
        jit_numbers(false, false),
        super::modern_binary32::chunk(Version::Lua54, 8, &[]),
    ] {
        let module = LuaModule::parse(&source).unwrap();
        let header = module.header();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(7), TRUE_VALUE).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let next = e.register_next().unwrap();
        let floating_key = matches!(
            header.version,
            Version::Lua51 | Version::Lua52 | Version::LuaJit21 | Version::LuaJit21BitOps
        );
        let key = if floating_key { float(7.0) } else { int(7) };
        assert_eq!(
            e.run(next, &[table, 0], RunConfig::default()).unwrap(),
            vec![key, TRUE_VALUE]
        );
        assert_eq!(
            e.inner.fp_requests.iter().any(|request| matches!(
                request,
                FloatingPointRequest::FromInteger {
                    to_bits,
                    signed: true,
                    ..
                } if *to_bits == u16::from(header.number_size) * 8
            )),
            floating_key
        );
        e.inner.fp_requests.clear();
        assert_eq!(
            e.run(next, &[table, key], RunConfig::default()).unwrap(),
            vec![0]
        );
        assert!(e.inner.fp_requests.is_empty());
    }

    let source = jit_numbers(false, false);
    let module = LuaModule::parse(&source).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let table = runtime.heap.new_table().unwrap();
    runtime
        .heap
        .raw_set(table, int(1i64 << 31), TRUE_VALUE)
        .unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.luajit_dualnum = true;
    let next = e.register_next().unwrap();
    assert_eq!(
        e.run(next, &[table, 0], RunConfig::default()).unwrap(),
        vec![float((1i64 << 31) as f64), TRUE_VALUE]
    );
    assert!(e.inner.fp_requests.iter().any(|request| matches!(
        request,
        FloatingPointRequest::FromInteger {
            to_bits: 64,
            signed: true,
            ..
        }
    )));
}

#[test]
fn logical_next_dualnum_boxes_signed_32_keys_and_wide_double_keys() {
    let mut heap = LuaHeap::new(HeapLimits::default()).unwrap();
    let table = heap.new_table().unwrap();
    let keys = [
        i64::from(i32::MIN) - 1,
        i64::from(i32::MIN),
        0,
        i64::from(i32::MAX),
        i64::from(i32::MAX) + 1,
    ];
    for key in keys {
        heap.raw_set(table, int(key), TRUE_VALUE).unwrap();
    }
    let expected = [
        float((i64::from(i32::MIN) - 1) as f64),
        int(i64::from(i32::MIN)),
        int(0),
        int(i64::from(i32::MAX)),
        float((i64::from(i32::MAX) + 1) as f64),
    ];
    let mut previous = 0;
    for key in expected {
        assert_eq!(
            heap.raw_next_dualnum(table, previous).unwrap(),
            Some((key, TRUE_VALUE))
        );
        previous = key;
    }
    assert_eq!(heap.raw_next_dualnum(table, previous).unwrap(), None);
    assert_eq!(
        heap.raw_next_dualnum(table, int(99)),
        Err(RuntimeError::InvalidNextKey)
    );
    let too_wide = heap.new_table().unwrap();
    heap.raw_set(too_wide, int(i64::MAX), TRUE_VALUE).unwrap();
    assert_eq!(
        heap.raw_next_dualnum(too_wide, 0),
        Err(RuntimeError::IntegerRepresentationError)
    );
}

#[test]
fn logical_next_retains_deleted_controls_until_a_slot_is_reused() {
    let mut heap = LuaHeap::new(HeapLimits::default()).unwrap();
    let table = heap.new_table().unwrap();
    let string = heap.intern(b"later").unwrap();
    heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
    heap.raw_set(table, int(2), FALSE_VALUE).unwrap();
    heap.raw_set(table, string, TRUE_VALUE).unwrap();
    assert_eq!(heap.table_entry_count(), 3);
    assert_eq!(heap.table_slot_count(), 3);
    heap.raw_set(table, int(1), 0).unwrap();
    assert_eq!(heap.raw_get(table, int(1)).unwrap(), 0);
    assert_eq!(
        heap.raw_next(table, float(1.0), Some(8), 8, false).unwrap(),
        Some((int(2), FALSE_VALUE))
    );
    heap.raw_set(table, int(2), 0).unwrap();
    assert_eq!(
        heap.raw_next(table, int(2), Some(8), 8, false).unwrap(),
        Some((string, TRUE_VALUE))
    );
    heap.raw_set(table, string, 0).unwrap();
    assert_eq!(
        heap.raw_next(table, string, Some(8), 8, false).unwrap(),
        None
    );
    assert_eq!(heap.table_entry_count(), 0);
    assert_eq!(heap.table_slot_count(), 3);
    assert_eq!(
        heap.raw_next(table, int(99), Some(8), 8, false),
        Err(RuntimeError::InvalidNextKey)
    );
    heap.raw_set(table, int(5), TRUE_VALUE).unwrap();
    assert_eq!(heap.table_slot_count(), 3);
    assert_eq!(
        heap.raw_next(table, int(1), Some(8), 8, false),
        Err(RuntimeError::InvalidNextKey)
    );
}

#[test]
fn deleted_key_slots_are_bounded_and_collection_reclaims_them() {
    let module = LuaModule::parse(NUMBERS[0]).unwrap();
    let mut runtime = LuaRuntime::new(
        &module,
        HeapLimits {
            table_entries: 1,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let first = runtime.heap.new_table().unwrap();
    let second = runtime.heap.new_table().unwrap();
    let third = runtime.heap.new_table().unwrap();
    runtime.heap.raw_set(first, int(1), TRUE_VALUE).unwrap();
    runtime.heap.raw_set(first, int(1), 0).unwrap();
    runtime.heap.raw_set(second, int(2), TRUE_VALUE).unwrap();
    runtime.heap.raw_set(second, int(2), 0).unwrap();
    assert_eq!(runtime.heap.table_entry_count(), 0);
    assert_eq!(runtime.heap.table_slot_count(), 2);
    assert_eq!(
        runtime.heap.raw_set(third, int(3), TRUE_VALUE),
        Err(RuntimeError::TableSlotLimit)
    );
    runtime.heap.raw_set(first, int(4), TRUE_VALUE).unwrap();
    assert_eq!(runtime.heap.table_slot_count(), 2);
    runtime.heap.raw_set(first, int(4), 0).unwrap();
    let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    environment.collect_garbage(&[second, third]).unwrap();
    assert_eq!(environment.runtime.heap.table_slot_count(), 1);
    environment
        .runtime
        .heap
        .raw_set(third, int(3), TRUE_VALUE)
        .unwrap();
    assert_eq!(environment.runtime.heap.table_slot_count(), 2);
    environment.runtime.heap.raw_set(third, int(3), 0).unwrap();
    let object_key = environment.runtime.heap.new_table().unwrap();
    environment
        .runtime
        .heap
        .raw_set(third, object_key, TRUE_VALUE)
        .unwrap();
    environment
        .runtime
        .heap
        .raw_set(third, object_key, 0)
        .unwrap();
    environment.collect_garbage(&[second, third]).unwrap();
    assert_eq!(
        environment.runtime.heap.validate(object_key),
        Err(RuntimeError::InvalidHandle)
    );
    assert_eq!(environment.runtime.heap.table_slot_count(), 2);
}

#[test]
fn registered_next_runs_generic_iterators_and_target_table_order() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let bytes = patched_root(source, iterator_program);
        let module = LuaModule::parse(&bytes).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(3), FALSE_VALUE).unwrap();
        let global_key = runtime
            .constant(module.root_index(), key_index(&module) as usize)
            .unwrap();
        let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let next = environment.register_next().unwrap();
        environment
            .runtime
            .heap
            .raw_set(environment.runtime.globals(), global_key, next)
            .unwrap();
        let boxed = |n| {
            if matches!(version, Version::Lua53 | Version::Lua54) {
                int(n)
            } else {
                float(n as f64)
            }
        };
        assert_eq!(
            environment
                .run(next, &[table], RunConfig::default())
                .unwrap(),
            vec![boxed(1), TRUE_VALUE]
        );
        assert_eq!(
            environment
                .run(next, &[table, boxed(3)], RunConfig::default())
                .unwrap(),
            vec![0]
        );
        assert_eq!(
            environment
                .run(entry, &[table, 0], RunConfig::default())
                .unwrap(),
            vec![table, boxed(3)]
        );
        environment.runtime.heap.raw_set(table, int(1), 0).unwrap();
        assert_eq!(
            environment
                .run(next, &[table, boxed(1)], RunConfig::default())
                .unwrap(),
            vec![boxed(3), FALSE_VALUE]
        );
        environment
            .runtime
            .heap
            .raw_set(table, int(1), TRUE_VALUE)
            .unwrap();
        assert!(environment
            .run(next, &[table, boxed(2)], RunConfig::default())
            .is_err());
        assert_eq!(
            environment.runtime.last_error,
            Some(RuntimeError::InvalidNextKey)
        );
        let one = boxed(1);
        let three = boxed(3);
        environment.table_next = Some(Box::new(move |heap, table, previous| match previous {
            0 => Ok(Some((three, heap.raw_get(table, three).unwrap()))),
            key if key == three => Ok(Some((one, heap.raw_get(table, one).unwrap()))),
            key if key == one => Ok(None),
            _ => Err(EnvironmentError::failure(
                "Lua next binding",
                "unexpected control key",
            )),
        }));
        assert_eq!(
            environment
                .run(entry, &[table, 0], RunConfig::default())
                .unwrap(),
            vec![table, one]
        );
    }
}

#[test]
fn target_next_binding_must_report_a_live_table_entry() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let next = e.register_next().unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
    for (key, value, valid) in [
        (int(2), TRUE_VALUE, false),
        (int(1), FALSE_VALUE, false),
        (int(1), TRUE_VALUE, true),
    ] {
        e.table_next = Some(Box::new(move |_, _, _| Ok(Some((key, value)))));
        let result = e.run(next, &[table, 0], RunConfig::default());
        if valid {
            assert_eq!(result.unwrap(), vec![key, value]);
        } else {
            assert!(matches!(
                result,
                Err(EnvironmentError::Failure {
                    surface: "Lua next binding",
                    ..
                })
            ));
        }
    }
}

#[test]
fn registered_next_runs_despecialized_luajit_iterator() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            for dualnum in [false, true] {
                let source = jit_numbers(bitops, fr2);
                let bytes = patched_root(&source, |module| {
                    let version = module.header().version;
                    vec![
                        get_function(module),
                        word(version, Code::LjVarg, &[1, 3, 0]),
                        word(version, Code::LjIsnext, &[3, 0]),
                        word(version, Code::LjItern, &[3, 3, 3]),
                        word(version, Code::LjIterl, &[3, -2]),
                        word(version, Code::LjRet, &[1, 3]),
                    ]
                });
                let module = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let table = runtime.heap.new_table().unwrap();
                runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
                runtime.heap.raw_set(table, int(3), FALSE_VALUE).unwrap();
                let global_key = runtime
                    .constant(module.root_index(), key_index(&module) as usize)
                    .unwrap();
                let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                environment.luajit_dualnum = dualnum;
                let next = environment.register_next().unwrap();
                environment
                    .runtime
                    .heap
                    .raw_set(environment.runtime.globals(), global_key, next)
                    .unwrap();
                assert_eq!(
                    environment
                        .run(entry, &[table, 0], RunConfig::default())
                        .unwrap(),
                    vec![table, if dualnum { int(3) } else { float(3.0) }]
                );
            }
        }
    }
}

#[test]
fn luajit_isnext_uses_native_cursor_then_persistently_despecializes() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    for bitops in [false, true] {
        for fr2 in [false, true] {
            for dualnum in [false, true] {
                let source = jit_numbers(bitops, fr2);
                let bytes = patched_root(&source, |module| {
                    let version = module.header().version;
                    vec![
                        get_function(module),
                        word(version, Code::LjVarg, &[1, 3, 0]),
                        word(version, Code::LjIsnext, &[3, 0]),
                        word(version, Code::LjItern, &[3, 3, 3]),
                        word(version, Code::LjIterl, &[3, -2]),
                        word(version, Code::LjRet, &[3, 3]),
                    ]
                });
                let module = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let table = runtime.heap.new_table().unwrap();
                runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
                runtime.heap.raw_set(table, int(3), FALSE_VALUE).unwrap();
                let global_key = runtime
                    .constant(module.root_index(), key_index(&module) as usize)
                    .unwrap();
                let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                environment.luajit_dualnum = dualnum;
                let next = environment.register_next().unwrap();
                environment
                    .runtime
                    .heap
                    .raw_set(environment.runtime.globals(), global_key, next)
                    .unwrap();
                let first = if dualnum { int(1) } else { float(1.0) };
                let third = if dualnum { int(3) } else { float(3.0) };
                let calls = Arc::new(AtomicUsize::new(0));
                let visited = Arc::clone(&calls);
                environment.luajit_table_cursor = Some(Box::new(move |heap, actual, cursor| {
                    assert_eq!(actual, table);
                    visited.fetch_add(1, Ordering::SeqCst);
                    match cursor {
                        0 => Ok(Some((2, third, heap.raw_get(table, third).unwrap()))),
                        2 => Ok(Some((6, first, heap.raw_get(table, first).unwrap()))),
                        6 => Ok(None),
                        _ => panic!("unexpected cursor {cursor}"),
                    }
                }));
                assert_eq!(
                    environment
                        .run(entry, &[table, 0], RunConfig::default())
                        .unwrap(),
                    vec![first, TRUE_VALUE]
                );
                assert_eq!(calls.load(Ordering::SeqCst), 3);
                assert_eq!(
                    environment
                        .run(entry, &[table, first], RunConfig::default())
                        .unwrap(),
                    vec![0, 0]
                );
                assert_eq!(
                    environment
                        .run(entry, &[table, 0], RunConfig::default())
                        .unwrap(),
                    vec![0, 0]
                );
                assert_eq!(calls.load(Ordering::SeqCst), 3);
            }
        }
    }
}

#[test]
fn luajit_native_cursor_binding_must_report_a_live_table_entry() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let bytes = patched_root(&source, |module| {
                let version = module.header().version;
                vec![
                    get_function(module),
                    word(version, Code::LjVarg, &[1, 3, 0]),
                    word(version, Code::LjIsnext, &[3, 0]),
                    word(version, Code::LjItern, &[3, 3, 3]),
                    word(version, Code::LjIterl, &[3, -2]),
                    word(version, Code::LjRet, &[3, 3]),
                ]
            });
            let module = LuaModule::parse(&bytes).unwrap();
            for (key, value, valid) in [
                (float(2.0), TRUE_VALUE, false),
                (float(1.0), FALSE_VALUE, false),
                (float(1.0), TRUE_VALUE, true),
            ] {
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let table = runtime.heap.new_table().unwrap();
                runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
                let global_key = runtime
                    .constant(module.root_index(), key_index(&module) as usize)
                    .unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                let next = e.register_next().unwrap();
                e.runtime
                    .heap
                    .raw_set(e.runtime.globals(), global_key, next)
                    .unwrap();
                e.luajit_table_cursor = Some(Box::new(move |_, _, cursor| {
                    Ok((cursor == 0).then_some((1, key, value)))
                }));
                let result = e.run(entry, &[table, 0], RunConfig::default());
                if valid {
                    assert_eq!(result.unwrap(), vec![key, value]);
                } else {
                    assert!(matches!(
                        result,
                        Err(EnvironmentError::Failure {
                            surface: "LuaJIT ITERN cursor",
                            ..
                        })
                    ));
                }
            }
        }
    }
}

#[test]
fn luajit_isnext_non_next_generator_patches_future_entries() {
    fn empty_generator(
        _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
        _: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        Ok(vec![0])
    }
    let source = jit_numbers(false, false);
    let bytes = patched_root(&source, |module| {
        let version = module.header().version;
        vec![
            get_function(module),
            word(version, Code::LjVarg, &[1, 3, 0]),
            word(version, Code::LjIsnext, &[3, 0]),
            word(version, Code::LjItern, &[3, 3, 3]),
            word(version, Code::LjIterl, &[3, -2]),
            word(version, Code::LjRet, &[3, 3]),
        ]
    });
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let table = runtime.heap.new_table().unwrap();
    runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
    let global_key = runtime
        .constant(module.root_index(), key_index(&module) as usize)
        .unwrap();
    let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let next = environment.register_next().unwrap();
    let other = environment.register_native(empty_generator).unwrap();
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let visited = std::sync::Arc::clone(&calls);
    environment.luajit_table_cursor = Some(Box::new(move |_, _, _| {
        visited.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(None)
    }));
    environment
        .runtime
        .heap
        .raw_set(environment.runtime.globals(), global_key, other)
        .unwrap();
    assert_eq!(
        environment
            .run(entry, &[table, 0], RunConfig::default())
            .unwrap(),
        vec![0, 0]
    );
    environment
        .runtime
        .heap
        .raw_set(environment.runtime.globals(), global_key, next)
        .unwrap();
    assert_eq!(
        environment
            .run(entry, &[table, 0], RunConfig::default())
            .unwrap(),
        vec![0, 0]
    );
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn luajit_native_cursor_remains_collectable_while_run_is_paused() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    let source = jit_numbers(false, false);
    let bytes = patched_root(&source, |module| {
        let version = module.header().version;
        vec![
            get_function(module),
            word(version, Code::LjVarg, &[1, 3, 0]),
            word(version, Code::LjIsnext, &[3, 0]),
            word(version, Code::LjItern, &[3, 3, 3]),
            word(version, Code::LjIterl, &[3, -2]),
            word(version, Code::LjRet, &[3, 3]),
        ]
    });
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let table = runtime.heap.new_table().unwrap();
    runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
    let global_key = runtime
        .constant(module.root_index(), key_index(&module) as usize)
        .unwrap();
    let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let next = environment.register_next().unwrap();
    environment
        .runtime
        .heap
        .raw_set(environment.runtime.globals(), global_key, next)
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let visited = Arc::clone(&calls);
    environment.luajit_table_cursor = Some(Box::new(move |_, state, cursor| {
        assert_eq!(state, table);
        visited.fetch_add(1, Ordering::SeqCst);
        Ok(if cursor == 0 {
            Some((1, float(1.0), TRUE_VALUE))
        } else {
            None
        })
    }));
    let mut progress = environment
        .start_run(entry, &[table, 0], RunConfig::default(), 1)
        .unwrap();
    for _ in 0..100 {
        if calls.load(Ordering::SeqCst) != 0 {
            break;
        }
        assert_eq!(progress, RunProgress::Pending);
        progress = environment.resume_run(1).unwrap();
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(progress, RunProgress::Pending);
    environment.collect_garbage(&[]).unwrap();
    for _ in 0..100 {
        if progress != RunProgress::Pending {
            break;
        }
        progress = environment.resume_run(1).unwrap();
    }
    assert_eq!(
        progress,
        RunProgress::Returned(vec![float(1.0), TRUE_VALUE])
    );
}

#[test]
fn luajit_dualnum_next_pairs_and_ipairs_preserve_iterator_number_tags() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let bytes = patched_root(&source, iterator_program);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let next_table = runtime.heap.new_table().unwrap();
            runtime
                .heap
                .raw_set(next_table, int(1), TRUE_VALUE)
                .unwrap();
            runtime
                .heap
                .raw_set(next_table, int(i64::from(i32::MAX) + 1), FALSE_VALUE)
                .unwrap();
            let ipairs_table = runtime.heap.new_table().unwrap();
            runtime
                .heap
                .raw_set(ipairs_table, int(1), TRUE_VALUE)
                .unwrap();
            runtime
                .heap
                .raw_set(ipairs_table, int(2), FALSE_VALUE)
                .unwrap();
            runtime
                .heap
                .raw_set(ipairs_table, int(i64::from(i32::MIN)), TRUE_VALUE)
                .unwrap();
            let numeric_text = runtime.heap.intern(b"1").unwrap();
            let global_key = runtime
                .constant(module.root_index(), key_index(&module) as usize)
                .unwrap();
            let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            environment.luajit_dualnum = true;
            let next = environment.register_next().unwrap();
            assert_eq!(
                environment
                    .run(next, &[next_table, 0], RunConfig::default())
                    .unwrap(),
                vec![int(1), TRUE_VALUE]
            );
            assert_eq!(
                environment
                    .run(next, &[next_table, float(1.0)], RunConfig::default())
                    .unwrap(),
                vec![float(2147483648.0), FALSE_VALUE]
            );
            let pairs = environment.register_pairs().unwrap();
            let triple = environment
                .run(pairs, &[next_table], RunConfig::default())
                .unwrap();
            assert_eq!(&triple[1..], &[next_table, 0]);
            assert_eq!(
                environment
                    .run(triple[0], &[next_table, 0], RunConfig::default())
                    .unwrap(),
                vec![int(1), TRUE_VALUE]
            );
            environment
                .runtime
                .heap
                .raw_set(environment.runtime.globals(), global_key, next)
                .unwrap();
            assert_eq!(
                environment
                    .run(entry, &[next_table, 0], RunConfig::default())
                    .unwrap(),
                vec![next_table, float(2147483648.0)]
            );
            let ipairs = environment.register_ipairs().unwrap();
            let triple = environment
                .run(ipairs, &[ipairs_table], RunConfig::default())
                .unwrap();
            assert_eq!(&triple[1..], &[ipairs_table, int(0)]);
            let aux = triple[0];
            assert_eq!(
                environment
                    .run(aux, &[ipairs_table, int(0)], RunConfig::default())
                    .unwrap(),
                vec![int(1), TRUE_VALUE]
            );
            assert_eq!(
                environment
                    .run(aux, &[ipairs_table, float(1.0)], RunConfig::default())
                    .unwrap(),
                vec![int(2), FALSE_VALUE]
            );
            assert_eq!(
                environment
                    .run(aux, &[ipairs_table, numeric_text], RunConfig::default())
                    .unwrap(),
                vec![int(2), FALSE_VALUE]
            );
            assert_eq!(
                environment
                    .run(
                        aux,
                        &[ipairs_table, int(i64::from(i32::MAX))],
                        RunConfig::default()
                    )
                    .unwrap(),
                vec![int(i64::from(i32::MIN)), TRUE_VALUE]
            );
            assert_eq!(
                environment
                    .run(aux, &[ipairs_table, int(2)], RunConfig::default())
                    .unwrap(),
                vec![]
            );
            environment
                .runtime
                .heap
                .raw_set(environment.runtime.globals(), global_key, aux)
                .unwrap();
            assert_eq!(
                environment
                    .run(entry, &[ipairs_table, int(0)], RunConfig::default())
                    .unwrap(),
                vec![ipairs_table, int(2)]
            );
        }
    }
}

#[test]
fn luajit_cdata_iterator_keys_use_identity_and_ipairs_rejects_cdata_controls() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let bytes = patched_root(&source, iterator_program);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let table = runtime.heap.new_table().unwrap();
            let first = runtime.heap.new_cdata(CdataValue::Int64(7)).unwrap();
            let second = runtime.heap.new_cdata(CdataValue::Int64(7)).unwrap();
            let other = runtime.heap.new_cdata(CdataValue::Int64(7)).unwrap();
            runtime.heap.raw_set(table, first, TRUE_VALUE).unwrap();
            runtime.heap.raw_set(table, second, FALSE_VALUE).unwrap();
            assert_eq!(runtime.heap.raw_get(table, other).unwrap(), 0);
            let global_key = runtime
                .constant(module.root_index(), key_index(&module) as usize)
                .unwrap();
            let mut environment =
                RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
            let next = environment.register_next().unwrap();
            assert_eq!(
                environment
                    .run(next, &[table, 0], RunConfig::default())
                    .unwrap(),
                vec![first, TRUE_VALUE]
            );
            assert_eq!(
                environment
                    .run(next, &[table, first], RunConfig::default())
                    .unwrap(),
                vec![second, FALSE_VALUE]
            );
            assert!(environment
                .run(next, &[table, other], RunConfig::default())
                .is_err());
            assert_eq!(
                environment.runtime.last_error,
                Some(RuntimeError::InvalidNextKey)
            );
            let pairs = environment.register_pairs().unwrap();
            let triple = environment
                .run(pairs, &[table], RunConfig::default())
                .unwrap();
            assert_eq!(&triple[1..], &[table, 0]);
            assert_eq!(
                environment
                    .run(triple[0], &[table, 0], RunConfig::default())
                    .unwrap(),
                vec![first, TRUE_VALUE]
            );
            environment
                .runtime
                .heap
                .raw_set(environment.runtime.globals(), global_key, next)
                .unwrap();
            assert_eq!(
                environment
                    .run(entry, &[table, 0], RunConfig::default())
                    .unwrap(),
                vec![table, second]
            );
            environment.runtime.heap.raw_set(table, first, 0).unwrap();
            assert_eq!(
                environment
                    .run(next, &[table, first], RunConfig::default())
                    .unwrap(),
                vec![second, FALSE_VALUE]
            );
            let ipairs = environment.register_ipairs().unwrap();
            let aux = environment
                .run(ipairs, &[table], RunConfig::default())
                .unwrap()[0];
            assert!(environment
                .run(aux, &[table, first], RunConfig::default())
                .is_err());
            assert_eq!(
                environment.runtime.last_error,
                Some(RuntimeError::TypeError)
            );
        }
    }
}

#[test]
fn luajit_ipairs_accepts_target_float_to_index_conversion() {
    fn target_index(value: f64) -> Result<i32, EnvironmentError> {
        if value.is_nan() {
            Err(EnvironmentError::failure(
                "LuaJIT iterator index",
                "target conversion refused NaN",
            ))
        } else if value == 0.5 {
            Ok(1)
        } else {
            Ok(value.trunc() as i32)
        }
    }
    for bitops in [false, true] {
        for fr2 in [false, true] {
            for dualnum in [false, true] {
                let source = jit_numbers(bitops, fr2);
                let module = LuaModule::parse(&source).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let table = runtime.heap.new_table().unwrap();
                runtime.heap.raw_set(table, int(2), TRUE_VALUE).unwrap();
                let numeric_text = runtime.heap.intern(b"0.5").unwrap();
                let mut environment =
                    RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
                environment.luajit_dualnum = dualnum;
                environment.luajit_iterator_index_conversion = Some(target_index);
                let ipairs = environment.register_ipairs().unwrap();
                let aux = environment
                    .run(ipairs, &[table], RunConfig::default())
                    .unwrap()[0];
                let boxed_two = if dualnum { int(2) } else { float(2.0) };
                assert_eq!(
                    environment
                        .run(aux, &[table, float(0.5)], RunConfig::default())
                        .unwrap(),
                    vec![boxed_two, TRUE_VALUE]
                );
                assert_eq!(
                    environment
                        .run(aux, &[table, numeric_text], RunConfig::default())
                        .unwrap(),
                    vec![boxed_two, TRUE_VALUE]
                );
                assert_eq!(
                    environment
                        .run(aux, &[table, int(1)], RunConfig::default())
                        .unwrap(),
                    vec![boxed_two, TRUE_VALUE]
                );
                assert!(environment
                    .run(aux, &[table, float(f64::NAN)], RunConfig::default())
                    .is_err());
                assert_eq!(
                    environment.runtime.heap.raw_get(table, int(2)).unwrap(),
                    TRUE_VALUE
                );
            }
        }
    }
}

#[test]
fn registered_pairs_returns_a_next_triple_and_honors_versioned_metamethods() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let bytes = patched_root(source, iterator_program);
        let module = LuaModule::parse(&bytes).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(3), FALSE_VALUE).unwrap();
        let global_key = runtime
            .constant(module.root_index(), key_index(&module) as usize)
            .unwrap();
        let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let pairs = environment.register_pairs().unwrap();
        let triple = environment
            .run(pairs, &[table], RunConfig::default())
            .unwrap();
        assert_eq!(&triple[1..], &[table, 0]);
        let generator = triple[0];
        assert_eq!(
            environment
                .run(generator, &[table, 0], RunConfig::default())
                .unwrap(),
            vec![
                if matches!(version, Version::Lua53 | Version::Lua54) {
                    int(1)
                } else {
                    float(1.0)
                },
                TRUE_VALUE,
            ]
        );
        environment
            .runtime
            .heap
            .raw_set(environment.runtime.globals(), global_key, generator)
            .unwrap();
        assert_eq!(
            environment
                .run(entry, &[table, 0], RunConfig::default())
                .unwrap()[0],
            table
        );
        let metatable = environment.runtime.heap.new_table().unwrap();
        let method_key = environment.runtime.heap.intern(b"__pairs").unwrap();
        let method = environment
            .register_native(|_, arguments| Ok(vec![FALSE_VALUE, arguments[0]]))
            .unwrap();
        environment
            .runtime
            .heap
            .raw_set(metatable, method_key, method)
            .unwrap();
        environment
            .runtime
            .heap
            .set_metatable(table, metatable)
            .unwrap();
        let has_method = matches!(version, Version::Lua52 | Version::Lua53 | Version::Lua54);
        let result = environment
            .run(pairs, &[table], RunConfig::default())
            .unwrap();
        if has_method {
            assert_eq!(result, vec![FALSE_VALUE, table, 0]);
        } else {
            assert_eq!(&result[1..], &[table, 0]);
            assert_ne!(result[0], FALSE_VALUE);
        }
        if matches!(version, Version::LuaJit21 | Version::LuaJit21BitOps) {
            environment.luajit_pairs_metamethod = true;
            assert_eq!(
                environment
                    .run(pairs, &[table], RunConfig::default())
                    .unwrap(),
                vec![FALSE_VALUE, table]
            );
        }
        environment
            .runtime
            .heap
            .set_metatable(FALSE_VALUE, metatable)
            .unwrap();
        if has_method || environment.luajit_pairs_metamethod {
            assert_eq!(
                environment
                    .run(pairs, &[FALSE_VALUE], RunConfig::default())
                    .unwrap(),
                if version.is_luajit() {
                    vec![FALSE_VALUE, FALSE_VALUE]
                } else {
                    vec![FALSE_VALUE, FALSE_VALUE, 0]
                }
            );
        } else {
            assert!(environment
                .run(pairs, &[FALSE_VALUE], RunConfig::default())
                .is_err());
            assert_eq!(
                environment.runtime.last_error,
                Some(RuntimeError::TypeError)
            );
        }
        assert!(environment.run(pairs, &[], RunConfig::default()).is_err());
        assert_eq!(
            environment.runtime.last_error,
            Some(RuntimeError::TypeError)
        );
    }
}

#[test]
fn registered_ipairs_walks_sequential_keys_and_stops_at_the_first_hole() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let bytes = patched_root(source, iterator_program);
        let module = LuaModule::parse(&bytes).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(2), FALSE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(4), TRUE_VALUE).unwrap();
        let global_key = runtime
            .constant(module.root_index(), key_index(&module) as usize)
            .unwrap();
        let mut environment =
            RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let ipairs = environment.register_ipairs().unwrap();
        let triple = environment
            .run(ipairs, &[table], RunConfig::default())
            .unwrap();
        let boxed = |n| {
            if matches!(version, Version::Lua53 | Version::Lua54) {
                int(n)
            } else {
                float(n as f64)
            }
        };
        assert_eq!(triple[1..], [table, boxed(0)]);
        let aux = triple[0];
        assert_eq!(
            environment
                .run(aux, &[table, boxed(0)], RunConfig::default())
                .unwrap(),
            vec![boxed(1), TRUE_VALUE]
        );
        assert_eq!(
            environment
                .run(aux, &[table, boxed(1)], RunConfig::default())
                .unwrap(),
            vec![boxed(2), FALSE_VALUE]
        );
        assert_eq!(
            environment
                .run(aux, &[table, boxed(2)], RunConfig::default())
                .unwrap(),
            if version == Version::Lua51 || version.is_luajit() {
                vec![]
            } else {
                vec![0]
            }
        );
        environment
            .runtime
            .heap
            .raw_set(environment.runtime.globals(), global_key, aux)
            .unwrap();
        assert_eq!(
            environment
                .run(entry, &[table, boxed(0)], RunConfig::default())
                .unwrap(),
            vec![table, boxed(2)]
        );
        if matches!(version, Version::Lua53 | Version::Lua54) {
            assert!(environment
                .run(aux, &[table, float(0.5)], RunConfig::default())
                .is_err());
            assert_eq!(
                environment.runtime.last_error,
                Some(RuntimeError::IntegerRepresentationError)
            );
        } else {
            assert_eq!(
                environment
                    .run(aux, &[table, float(0.5)], RunConfig::default())
                    .unwrap(),
                vec![boxed(1), TRUE_VALUE]
            );
        }
        assert!(environment.run(ipairs, &[], RunConfig::default()).is_err());
    }
}

#[test]
fn registered_ipairs_selects_metamethod_and_indexed_get_by_version() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mt = runtime.heap.new_table().unwrap();
        let ipairs_key = runtime.heap.intern(b"__ipairs").unwrap();
        let index_key = runtime.heap.intern(b"__index").unwrap();
        let mut environment =
            RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let method = environment
            .register_native(|_, arguments| Ok(vec![FALSE_VALUE, arguments[0], int(7), TRUE_VALUE]))
            .unwrap();
        let index = environment
            .register_native(|_, _| Ok(vec![TRUE_VALUE]))
            .unwrap();
        environment
            .runtime
            .heap
            .raw_set(mt, ipairs_key, method)
            .unwrap();
        environment
            .runtime
            .heap
            .raw_set(mt, index_key, index)
            .unwrap();
        environment.runtime.heap.set_metatable(table, mt).unwrap();
        let ipairs = environment.register_ipairs().unwrap();
        let calls_method = version == Version::Lua52;
        let triple = environment
            .run(ipairs, &[table], RunConfig::default())
            .unwrap();
        if calls_method {
            assert_eq!(triple, vec![FALSE_VALUE, table, int(7)]);
        } else {
            assert_eq!(triple[1], table);
            let result = environment
                .run(triple[0], &[table, triple[2]], RunConfig::default())
                .unwrap();
            if matches!(version, Version::Lua53 | Version::Lua54) {
                assert_eq!(result, vec![int(1), TRUE_VALUE]);
            } else {
                assert!(result.is_empty());
            }
        }
        environment
            .runtime
            .heap
            .set_metatable(FALSE_VALUE, mt)
            .unwrap();
        if matches!(version, Version::Lua53 | Version::Lua54) {
            let triple = environment
                .run(ipairs, &[FALSE_VALUE], RunConfig::default())
                .unwrap();
            assert_eq!(triple[1], FALSE_VALUE);
            assert_eq!(
                environment
                    .run(triple[0], &[FALSE_VALUE, triple[2]], RunConfig::default())
                    .unwrap(),
                vec![int(1), TRUE_VALUE]
            );
        } else if calls_method {
            assert_eq!(
                environment
                    .run(ipairs, &[FALSE_VALUE], RunConfig::default())
                    .unwrap(),
                vec![FALSE_VALUE, FALSE_VALUE, int(7)]
            );
        } else {
            assert!(environment
                .run(ipairs, &[FALSE_VALUE], RunConfig::default())
                .is_err());
        }
        if version == Version::Lua53 {
            environment.lua53_ipairs_metamethod = true;
            assert_eq!(
                environment
                    .run(ipairs, &[table], RunConfig::default())
                    .unwrap(),
                vec![FALSE_VALUE, table, int(7)]
            );
            environment.runtime.heap.raw_set(mt, ipairs_key, 0).unwrap();
            assert!(environment
                .run(ipairs, &[FALSE_VALUE], RunConfig::default())
                .is_err());
            assert_eq!(
                environment.runtime.last_error,
                Some(RuntimeError::TypeError)
            );
        }
        if version == Version::Lua52 {
            environment.runtime.heap.raw_set(mt, ipairs_key, 0).unwrap();
            let plain = environment
                .run(ipairs, &[table], RunConfig::default())
                .unwrap();
            assert_eq!(
                environment
                    .run(plain[0], &[table, plain[2]], RunConfig::default())
                    .unwrap(),
                vec![0]
            );
        }
        if version.is_luajit() {
            environment.luajit_ipairs_metamethod = true;
            assert_eq!(
                environment
                    .run(ipairs, &[table], RunConfig::default())
                    .unwrap(),
                vec![FALSE_VALUE, table, int(7), TRUE_VALUE]
            );
        }
    }
}

#[test]
fn registered_ipairs_wraps_index_width_and_coerces_numeric_text() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let edge = if matches!(version, Version::Lua53 | Version::Lua54) {
            i64::MIN
        } else {
            i64::from(i32::MIN)
        };
        runtime.heap.raw_set(table, int(edge), TRUE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(2), FALSE_VALUE).unwrap();
        let text = runtime.heap.intern(b"1").unwrap();
        let mut environment =
            RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let ipairs = environment.register_ipairs().unwrap();
        let aux = environment
            .run(ipairs, &[table], RunConfig::default())
            .unwrap()[0];
        let maximum = if matches!(version, Version::Lua53 | Version::Lua54) {
            int(i64::MAX)
        } else {
            float(f64::from(i32::MAX))
        };
        let boxed_edge = if matches!(version, Version::Lua53 | Version::Lua54) {
            int(edge)
        } else {
            float(edge as f64)
        };
        assert_eq!(
            environment
                .run(aux, &[table, maximum], RunConfig::default())
                .unwrap(),
            vec![boxed_edge, TRUE_VALUE]
        );
        let two = if matches!(version, Version::Lua53 | Version::Lua54) {
            int(2)
        } else {
            float(2.0)
        };
        assert_eq!(
            environment
                .run(aux, &[table, text], RunConfig::default())
                .unwrap(),
            vec![two, FALSE_VALUE]
        );
        if matches!(version, Version::Lua53 | Version::Lua54) {
            assert!(environment
                .run(aux, &[table, float(f64::NAN)], RunConfig::default())
                .is_err());
        } else if version.is_luajit() {
            environment
                .runtime
                .heap
                .raw_set(table, int(i64::from(i32::MIN) + 1), TRUE_VALUE)
                .unwrap();
            assert_eq!(
                environment
                    .run(aux, &[table, float(f64::NAN)], RunConfig::default())
                    .unwrap(),
                vec![float(f64::from(i32::MIN) + 1.0), TRUE_VALUE]
            );
        } else {
            assert!(environment
                .run(aux, &[table, float(f64::NAN)], RunConfig::default())
                .is_err());
        }
    }
}

#[test]
fn registered_ipairs_boxes_single_precision_and_integral_layout_indices() {
    for version in [Version::Lua51, Version::Lua52] {
        for (width, integral) in [(4, false), (4, true), (8, false), (8, true)] {
            let bytes = single_number_iterator_chunk(version, width, integral);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let table = runtime.heap.new_table().unwrap();
            runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
            let mut environment =
                RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
            let ipairs = environment.register_ipairs().unwrap();
            let triple = environment
                .run(ipairs, &[table], RunConfig::default())
                .unwrap();
            let zero = if integral { int(0) } else { float(0.0) };
            let one = if integral { int(1) } else { float(1.0) };
            assert_eq!(triple[1..], [table, zero]);
            let conversions = if integral {
                0
            } else if width == 4 {
                2
            } else {
                1
            };
            let control_conversions = if integral {
                0
            } else if width == 4 {
                3
            } else {
                1
            };
            assert_eq!(environment.inner.fp_calls, conversions);
            assert_eq!(
                environment
                    .run(triple[0], &[table, zero], RunConfig::default())
                    .unwrap(),
                vec![one, TRUE_VALUE]
            );
            assert_eq!(
                environment.inner.fp_calls,
                conversions * 2 + control_conversions
            );
            if !integral {
                let precision_edge = 16_777_217;
                environment
                    .runtime
                    .heap
                    .raw_set(table, int(precision_edge), FALSE_VALUE)
                    .unwrap();
                assert_eq!(
                    environment
                        .run(
                            triple[0],
                            &[table, float(16_777_216.0)],
                            RunConfig::default()
                        )
                        .unwrap(),
                    vec![
                        float(if width == 4 {
                            16_777_216.0
                        } else {
                            16_777_217.0
                        }),
                        FALSE_VALUE,
                    ]
                );
                assert_eq!(
                    environment.inner.fp_calls,
                    conversions * 3 + control_conversions * 2
                );
            }
        }
    }
}
