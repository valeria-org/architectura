use super::metatables::attach;
use super::*;
use architectura::reference::{BitVector, FloatingPointRequest, RegisterEnvironment};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

fn program(m: &LuaModule<'_>, alias: bool) -> Vec<u32> {
    let v = m.header().version;
    let dst = i64::from(!alias);
    vec![
        word(
            v,
            if v.is_luajit() {
                Code::LjVarg
            } else {
                Code::Vararg
            },
            if v == Version::Lua54 {
                &[0, 0, 2]
            } else {
                &[0, 2, 0]
            },
        ),
        word(
            v,
            if v.is_luajit() {
                Code::LjLen
            } else {
                Code::Len
            },
            &[dst, 0],
        ),
        word(
            v,
            if v.is_luajit() {
                Code::LjRet1
            } else {
                Code::Return
            },
            &[dst, 2, i64::from(v == Version::Lua54)][..if v.is_luajit() { 2 } else { 3 }],
        ),
    ]
}

#[test]
fn guest_length_metamethod_resumes_after_yield() {
    for &source in &NUMBERS[1..] {
        let bytes = patched_root(source, |m| program(m, false));
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        if module.header().version.is_luajit() {
            e.luajit_len52 = true;
        }
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let table = e.runtime.heap.new_table().unwrap();
        let result = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, table, b"__len", yield_function);
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        let yielded = e
            .run(resume, &[thread, table], RunConfig::default())
            .unwrap();
        assert_eq!(yielded[0], TRUE_VALUE, "{:?}", module.header().version);
        assert_eq!(yielded[1], table, "{:?}", module.header().version);
        e.runtime.heap.set_metatable(table, 0).unwrap();
        e.collect_garbage(&[thread, entry, create, resume, table, result])
            .unwrap();
        assert_eq!(
            e.run(resume, &[thread, result], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, result],
            "{:?}",
            module.header().version
        );
    }
}

fn yield_length_to_host(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(e.yield_current(args))
}

#[test]
fn host_cooperative_run_resumes_guest_length_metamethod() {
    let bytes = patched_root(NUMBERS[3], |m| program(m, false));
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    let callback = e.register_native(yield_length_to_host).unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    let resumed = e.runtime.heap.new_table().unwrap();
    attach(&mut e.runtime.heap, table, b"__len", callback);
    assert_eq!(
        e.start_run(entry, &[table], RunConfig::default(), 100_000)
            .unwrap(),
        RunProgress::Yielded(vec![table, table])
    );
    e.collect_garbage(&[entry, callback, table, resumed])
        .unwrap();
    assert_eq!(
        e.resume_yielded(&[resumed], 100_000).unwrap(),
        RunProgress::Returned(vec![resumed])
    );
}
fn number(v: Version, n: i64) -> u128 {
    if matches!(v, Version::Lua53 | Version::Lua54) {
        int(n)
    } else {
        float(n as f64)
    }
}
fn sources() -> Vec<Vec<u8>> {
    let mut all: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            all.push(jit_numbers(bitops, fr2));
        }
    }
    all
}
fn method(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let g = e.runtime.globals();
    e.runtime
        .heap
        .raw_set(g, int(203), int(args.len() as i64))
        .unwrap();
    for (i, &value) in args.iter().enumerate() {
        e.runtime
            .heap
            .raw_set(g, int(210 + i as i64), value)
            .unwrap();
    }
    let count = e.runtime.heap.raw_get(g, int(201)).unwrap() as u64 as usize;
    let value = e.runtime.heap.raw_get(g, int(202)).unwrap();
    Ok(vec![value; count])
}
fn configure(
    e: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
    count: usize,
    value: u128,
) {
    let g = e.runtime.globals();
    e.runtime
        .heap
        .raw_set(g, int(201), int(count as i64))
        .unwrap();
    e.runtime.heap.raw_set(g, int(202), value).unwrap();
    e.runtime.heap.raw_set(g, int(203), 0).unwrap();
}
fn observed(e: &RuntimeEnvironment<'_, '_, super::coercion::Environment>) -> Vec<u128> {
    let g = e.runtime.globals();
    let n = e.runtime.heap.raw_get(g, int(203)).unwrap() as u64;
    (0..n)
        .map(|i| e.runtime.heap.raw_get(g, int(210 + i as i64)).unwrap())
        .collect()
}
fn slot(e: &super::coercion::Environment, index: u64) -> u128 {
    let mut bytes = [0; 16];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = e
            .state
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(RunConfig::default().frame_base + 16 * index + i as u64, 64)
                    .unwrap(),
            )
            .unwrap();
    }
    u128::from_le_bytes(bytes)
}

#[test]
fn binary_string_lengths_count_bytes_bypass_methods_and_support_aliased_destinations() {
    for source in sources() {
        for alias in [false, true] {
            let bytes = patched_root(&source, |m| program(m, alias));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
            let callback = e.register_native(method).unwrap();
            for data in [
                vec![],
                vec![0, b'a', 0, 255],
                "žluť".as_bytes().to_vec(),
                vec![b'x'; 1025],
            ] {
                let value = e.runtime.heap.intern(&data).unwrap();
                attach(&mut e.runtime.heap, value, b"__len", callback);
                configure(&mut e, 2, FALSE_VALUE);
                e.luajit_len52 = true;
                let before = e.runtime.heap.object_count();
                assert_eq!(
                    e.run(entry, &[value], RunConfig::default()).unwrap(),
                    [number(m.header().version, data.len() as i64)]
                );
                assert!(observed(&e).is_empty());
                assert_eq!(e.runtime.heap.object_count(), before);
            }
        }
    }
}

#[test]
fn floating_binary64_length_uses_target_unsigned_integer_conversion() {
    for source in NUMBERS {
        let bytes = patched_root(source, |m| program(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let value = runtime.heap.intern(b"1234567").unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        assert_eq!(
            e.run(entry, &[value], RunConfig::default()).unwrap(),
            [number(m.header().version, 7)]
        );
        if matches!(m.header().version, Version::Lua53 | Version::Lua54) {
            assert!(e.inner.fp_requests.is_empty());
        } else {
            assert!(matches!(
                e.inner.fp_requests.as_slice(),
                [FloatingPointRequest::FromInteger {
                    signed: false,
                    to_bits: 64,
                    ..
                }]
            ));
        }
    }
}

#[test]
fn luajit_dualnum_raw_lengths_use_signed_32_integer_tags() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            for alias in [false, true] {
                let bytes = patched_root(&source, |m| program(m, alias));
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let entry = r.load_root().unwrap();
                let empty_string = r.heap.intern(b"").unwrap();
                let string = r.heap.intern(b"a\0bc").unwrap();
                let empty_table = r.heap.new_table().unwrap();
                let table = r.heap.new_table().unwrap();
                r.heap.raw_set(table, int(1), FALSE_VALUE).unwrap();
                r.heap.raw_set(table, int(3), TRUE_VALUE).unwrap();
                let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);

                for dualnum in [false, true] {
                    e.luajit_dualnum = dualnum;
                    for (value, length) in
                        [(empty_string, 0), (string, 4), (empty_table, 0), (table, 1)]
                    {
                        assert_eq!(
                            e.run(entry, &[value], RunConfig::default()).unwrap(),
                            [if dualnum {
                                int(length)
                            } else {
                                float(length as f64)
                            }]
                        );
                    }
                }

                // Target array/hash history may select any valid border.
                e.table_border = Some(Box::new(|_, _| Ok(3)));
                assert_eq!(
                    e.run(entry, &[table], RunConfig::default()).unwrap(),
                    [int(3)]
                );

                // The largest positive signed-32 border is representable;
                // the next valid border must be refused before storing it.
                let large = i64::from(i32::MAX);
                e.runtime
                    .heap
                    .raw_set(table, int(large), TRUE_VALUE)
                    .unwrap();
                e.table_border = Some(Box::new(move |_, _| Ok(large as u64)));
                assert_eq!(
                    e.run(entry, &[table], RunConfig::default()).unwrap(),
                    [int(large)]
                );
                e.runtime
                    .heap
                    .raw_set(table, int(large + 1), TRUE_VALUE)
                    .unwrap();
                e.table_border = Some(Box::new(move |_, _| Ok((large + 1) as u64)));
                assert!(matches!(
                    e.run(entry, &[table], RunConfig::default()),
                    Err(EnvironmentError::Unsupported { surface, .. }) if surface == "Lua length"
                ));
                assert_eq!(
                    slot(&e.inner, u64::from(!alias)),
                    if alias { table } else { 0 }
                );

                // The compatibility option calls __len; its result is not
                // coerced to an integer by the dual-number profile.
                let method = e.register_native(|_, _| Ok(vec![float(2.5)])).unwrap();
                attach(&mut e.runtime.heap, table, b"__len", method);
                attach(&mut e.runtime.heap, string, b"__len", method);
                e.luajit_len52 = true;
                assert_eq!(
                    e.run(entry, &[table], RunConfig::default()).unwrap(),
                    [float(2.5)]
                );
                assert_eq!(
                    e.run(entry, &[string], RunConfig::default()).unwrap(),
                    [int(4)]
                );
            }
        }
    }
}

#[test]
fn raw_table_lengths_use_numeric_keys_false_values_and_the_first_border() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let table = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
        for (key, value, expected) in [
            (int(-1), TRUE_VALUE, 0),
            (int(0), TRUE_VALUE, 0),
            (int(i64::MAX), TRUE_VALUE, 0),
            (float(1.5), TRUE_VALUE, 0),
            (float(1.0), FALSE_VALUE, 1),
            (int(3), TRUE_VALUE, 1),
            (int(2), TRUE_VALUE, 3),
            (float(2.0), 0, 1),
            (int(1), 0, 0),
        ] {
            e.runtime.heap.raw_set(table, key, value).unwrap();
            assert_eq!(e.runtime.heap.raw_len(table).unwrap(), expected);
            assert_eq!(
                e.run(entry, &[table], RunConfig::default()).unwrap(),
                [number(m.header().version, expected as i64)]
            );
        }
        assert_eq!(e.runtime.heap.raw_len(entry), Err(RuntimeError::TypeError));
        let mut other = LuaHeap::new(HeapLimits::default()).unwrap();
        assert_eq!(
            e.runtime.heap.raw_len(other.new_table().unwrap()),
            Err(RuntimeError::InvalidHandle)
        );
    }
}

fn refused_table_border(_: &LuaHeap, _: u128) -> Result<u64, EnvironmentError> {
    Err(EnvironmentError::failure(
        "Lua table border",
        "target table state is unavailable",
    ))
}

#[test]
fn target_table_border_binding_selects_another_valid_border_and_preserves_failures() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, true));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let table = r.heap.new_table().unwrap();
        r.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        r.heap.raw_set(table, int(3), FALSE_VALUE).unwrap();
        assert_eq!(r.heap.raw_len(table).unwrap(), 1);
        assert_eq!(r.heap.raw_get(table, int(4)).unwrap(), 0);
        let string = r.heap.intern(b"a\0b").unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
        assert_eq!(
            e.run(entry, &[table], RunConfig::default()).unwrap(),
            [number(v, 1)]
        );
        let selected = Arc::new(AtomicU64::new(3));
        let target_state = selected.clone();
        e.table_border = Some(Box::new(
            move |_, _| Ok(target_state.load(Ordering::SeqCst)),
        ));
        assert_eq!(
            e.run(entry, &[table], RunConfig::default()).unwrap(),
            [number(v, 3)]
        );
        selected.store(1, Ordering::SeqCst);
        assert_eq!(
            e.run(entry, &[table], RunConfig::default()).unwrap(),
            [number(v, 1)]
        );
        e.table_border = Some(Box::new(refused_table_border));
        assert!(e.run(entry, &[table], RunConfig::default()).is_err());
        assert_eq!(slot(&e.inner, 0), table);
        assert_eq!(
            e.run(entry, &[string], RunConfig::default()).unwrap(),
            [number(v, 3)]
        );
        if v == Version::Lua54 {
            let method = e.register_native(|_, _| Ok(vec![int(9)])).unwrap();
            attach(&mut e.runtime.heap, table, b"__len", method);
            assert_eq!(
                e.run(entry, &[table], RunConfig::default()).unwrap(),
                [int(9)]
            );
        }
    }
}

#[test]
fn table_length_methods_follow_puc_versions_and_the_explicit_jit_compatibility_option() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, true));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
        let table = e.runtime.heap.new_table().unwrap();
        e.runtime.heap.raw_set(table, int(1), FALSE_VALUE).unwrap();
        let callback = e.register_native(method).unwrap();
        attach(&mut e.runtime.heap, table, b"__len", callback);
        for compat in [false, true] {
            e.luajit_len52 = compat;
            let uses = v != Version::Lua51 && (!v.is_luajit() || compat);
            for (n, value) in [(0, TRUE_VALUE), (1, FALSE_VALUE), (3, table)] {
                configure(&mut e, n, value);
                let result = e.run(entry, &[table], RunConfig::default()).unwrap();
                assert_eq!(
                    result,
                    [if uses {
                        if n == 0 {
                            0
                        } else {
                            value
                        }
                    } else {
                        number(v, 1)
                    }]
                );
                assert_eq!(observed(&e), if uses { vec![table, table] } else { vec![] });
            }
        }
    }
}

#[test]
fn non_table_length_methods_receive_dialect_arguments_and_may_return_any_value() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
        let callback = e.register_native(method).unwrap();
        let result = e.runtime.heap.intern(b"not a numeric length").unwrap();
        for value in [
            0,
            FALSE_VALUE,
            TRUE_VALUE,
            int(3),
            float(2.5),
            entry,
            callback,
        ] {
            attach(&mut e.runtime.heap, 0, b"__len", 0);
            attach(&mut e.runtime.heap, value, b"__len", 0);
            e.run(entry, &[value], RunConfig::default()).unwrap_err();
            assert_eq!(e.runtime.last_error, Some(RuntimeError::LengthError));
            attach(&mut e.runtime.heap, value, b"__len", callback);
            for compat in [false, true] {
                e.luajit_len52 = compat;
                configure(&mut e, 2, result);
                assert_eq!(
                    e.run(entry, &[value], RunConfig::default()).unwrap(),
                    [result]
                );
                assert_eq!(
                    observed(&e),
                    [
                        value,
                        if v == Version::Lua51 || (v.is_luajit() && !compat) {
                            0
                        } else {
                            value
                        }
                    ]
                );
            }
        }
    }
}

#[test]
fn non_function_length_methods_resolve_call_and_false_is_a_present_method() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
        let callback = e.register_native(method).unwrap();
        let value = int(123);
        attach(&mut e.runtime.heap, value, b"__len", FALSE_VALUE);
        e.run(entry, &[value], RunConfig::default()).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        attach(&mut e.runtime.heap, FALSE_VALUE, b"__call", callback);
        configure(&mut e, 1, FALSE_VALUE);
        assert_eq!(
            e.run(entry, &[value], RunConfig::default()).unwrap(),
            [FALSE_VALUE]
        );
        assert_eq!(
            observed(&e),
            [
                FALSE_VALUE,
                value,
                if v == Version::Lua51 || v.is_luajit() {
                    0
                } else {
                    value
                }
            ]
        );
    }
}

#[test]
fn lua_length_methods_execute_lifted_varargs_and_share_the_depth_budget() {
    for &source in COMMON {
        let initial = LuaModule::parse(source).unwrap();
        let v = initial.header().version;
        let (new, child) = first_child(&initial);
        let mut root = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[0])]
        } else {
            vec![]
        };
        root.extend(program(&initial, false));
        let site =
            initial.prototypes()[initial.root_index()].code_offset() as u64 + root.len() as u64 * 4;
        root.push(new.instruction().encode().unwrap());
        root.extend(new.payload().iter().map(|i| i.encode().unwrap()));
        let mut body = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[1])]
        } else {
            vec![]
        };
        body.push(word(
            v,
            if v.is_luajit() {
                Code::LjVarg
            } else {
                Code::Vararg
            },
            if v == Version::Lua54 {
                &[1, 0, 2]
            } else {
                &[1, 2, 1]
            },
        ));
        body.push(word(
            v,
            if v.is_luajit() {
                Code::LjRet1
            } else {
                Code::Return
            },
            &[1, 2, if v == Version::Lua54 { 2 } else { 0 }][..if v.is_luajit() { 2 } else { 3 }],
        ));
        let bytes = patch_functions(source, &[(initial.root_index(), root), (child, body)]);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        r.bind_activation(0x2000, entry).unwrap();
        let method = r
            .create_closure(0x2000, m.root_index(), child, site)
            .unwrap();
        let mut inner = super::coercion::Environment::default();
        inner
            .state
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(0x2000, 64).unwrap(),
                &vec![0; usize::from(m.prototypes()[m.root_index()].max_stack_size) * 16],
            )
            .unwrap();
        let mut e = RuntimeEnvironment::new(inner, r);
        e.close_upvalues(0x2000, m.root_index(), 0).unwrap();
        e.runtime.unbind_activation(0x2000).unwrap();
        let value = FALSE_VALUE;
        attach(&mut e.runtime.heap, value, b"__len", method);
        assert_eq!(
            e.run(entry, &[value], RunConfig::default()).unwrap(),
            [if v == Version::Lua51 || v.is_luajit() {
                0
            } else {
                value
            }]
        );
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
        e.run(
            entry,
            &[value],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn length_failure_preserves_destination_and_retains_original_and_helper_sites() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, true));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
        let callback = e
            .register_native(|_, _| {
                Err(EnvironmentError::architectural_fault(
                    architectura_core::FaultKind::software("LUA_TEST_LENGTH"),
                ))
            })
            .unwrap();
        attach(&mut e.runtime.heap, FALSE_VALUE, b"__len", callback);
        e.run(entry, &[FALSE_VALUE], RunConfig::default())
            .unwrap_err();
        assert_eq!(slot(&e.inner, 0), FALSE_VALUE);
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.frames.len(), 2);
        let f = report.frames.last().unwrap();
        assert_ne!(f.instruction, f.origin);
        assert!(f.execution.is_some());
        assert_eq!(e.inner.read_register(LUA_FRAME).unwrap().low_u64(), 0);
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn luajit_length_rows_preserve_serialized_byte_order_in_both_frame_layouts() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [flua::Endianness::Little, flua::Endianness::Big] {
            for fr2 in [false, true] {
                let words = [
                    word(v, Code::LjLen, &[1, 0]),
                    word(v, Code::LjRet1, &[1, 2]),
                ];
                let bytes = list_chunk::chunk(v, order, fr2, &words, 1);
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let entry = r.load_root().unwrap();
                let s = r.heap.intern(b"a\0b").unwrap();
                let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
                assert_eq!(
                    e.run(entry, &[s], RunConfig::default()).unwrap(),
                    [float(3.0)]
                );
            }
        }
    }
}

#[test]
fn luajit_length_metamethods_publish_actual_counts_for_following_retm() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let bytes = patched_root(&source, |m| {
                let v = m.header().version;
                vec![
                    word(v, Code::LjVarg, &[0, 0, 0]),
                    word(v, Code::LjLen, &[7, 0]),
                    word(v, Code::LjRetm, &[0, 0]),
                ]
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
            let callback = e.register_native(method).unwrap();
            attach(&mut e.runtime.heap, FALSE_VALUE, b"__len", callback);
            let args = [FALSE_VALUE, TRUE_VALUE, float(9.0), int(3)];
            for n in [0, 1, 2, 4] {
                configure(&mut e, n, TRUE_VALUE);
                assert_eq!(
                    e.run(entry, &args, RunConfig::default()).unwrap(),
                    args[..n]
                );
            }
        }
    }
}

#[test]
fn only_lua51_falls_back_to_the_nil_types_length_method() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), r);
        let callback = e.register_native(method).unwrap();
        attach(&mut e.runtime.heap, 0, b"__len", callback);
        configure(&mut e, 1, TRUE_VALUE);
        let value = FALSE_VALUE;
        let result = e.run(entry, &[value], RunConfig::default());
        if v == Version::Lua51 {
            assert_eq!(result.unwrap(), [TRUE_VALUE]);
            assert_eq!(observed(&e), [value, 0]);
        } else {
            result.unwrap_err();
            assert_eq!(e.runtime.last_error, Some(RuntimeError::LengthError));
            assert!(observed(&e).is_empty());
        }
        // A present method on the operand wins over nil's field, even false.
        attach(&mut e.runtime.heap, value, b"__len", FALSE_VALUE);
        e.run(entry, &[value], RunConfig::default()).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        // Raw string/table paths in 5.1 bypass the binary-method helper.
        let string = e.runtime.heap.intern(b"abc").unwrap();
        let table = e.runtime.heap.new_table().unwrap();
        for (value, n) in [(string, 3), (table, 0)] {
            assert_eq!(
                e.run(entry, &[value], RunConfig::default()).unwrap(),
                [number(v, n)]
            );
        }
    }
}
