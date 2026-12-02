use super::*;
use architectura::reference::FloatingPointRequest;

fn target_object_string(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    value: u128,
) -> Result<Vec<u8>, EnvironmentError> {
    assert_eq!(value >> 64, 5);
    Ok(b"table: target-address".to_vec())
}

fn target_cdata_number(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    value: u128,
) -> Result<Option<u128>, EnvironmentError> {
    let CdataValue::External { ctype, payload } = e.runtime.heap.cdata(value).unwrap() else {
        panic!("target conversion only receives external cdata");
    };
    Ok(match ctype {
        1 => Some(float(f64::from_bits(payload))),
        2 => Some(int(payload as i64)),
        3 => None,
        4 => Some(TRUE_VALUE),
        5 => Some(int(i64::from(i32::MAX) + 1)),
        _ => {
            return Err(EnvironmentError::unsupported(
                "LuaJIT tonumber",
                "target refused ctype",
            ))
        }
    })
}

#[test]
fn luajit_tonumber_converts_complex_and_target_cdata_with_typed_results() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let module = LuaModule::parse(&source).unwrap();
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let tonumber = e.register_tonumber().unwrap();
            let complex = e
                .runtime
                .heap
                .new_cdata(CdataValue::Complex64 {
                    real: (-0.0f64).to_bits(),
                    imag: 9.0f64.to_bits(),
                })
                .unwrap();
            assert_eq!(
                e.run(tonumber, &[complex], RunConfig::default()).unwrap(),
                vec![float(-0.0)]
            );
            e.luajit_dualnum = true;
            assert_eq!(
                e.run(tonumber, &[complex], RunConfig::default()).unwrap(),
                vec![float(-0.0)]
            );
            let external =
                |e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, ctype, payload| {
                    e.runtime
                        .heap
                        .new_cdata(CdataValue::External { ctype, payload })
                        .unwrap()
                };
            let numeric = external(&mut e, 1, 12.5f64.to_bits());
            let small = external(&mut e, 2, 7);
            let other = external(&mut e, 3, 0);
            let wrong_tag = external(&mut e, 4, 0);
            let wide_int = external(&mut e, 5, 0);
            let refused = external(&mut e, 6, 0);
            assert!(e.run(tonumber, &[numeric], RunConfig::default()).is_err());
            e.cdata_to_number = Some(target_cdata_number);
            assert_eq!(
                e.run(tonumber, &[numeric], RunConfig::default()).unwrap(),
                vec![float(12.5)]
            );
            assert_eq!(
                e.run(tonumber, &[small], RunConfig::default()).unwrap(),
                vec![int(7)]
            );
            assert_eq!(
                e.run(tonumber, &[other], RunConfig::default()).unwrap(),
                vec![0]
            );
            assert!(e.run(tonumber, &[wrong_tag], RunConfig::default()).is_err());
            assert!(e.run(tonumber, &[wide_int], RunConfig::default()).is_err());
            assert!(e.run(tonumber, &[refused], RunConfig::default()).is_err());
            e.luajit_dualnum = false;
            assert!(e.run(tonumber, &[small], RunConfig::default()).is_err());
            assert_eq!(
                e.run(tonumber, &[numeric, int(10)], RunConfig::default())
                    .unwrap(),
                vec![float(12.5)]
            );
            assert!(e
                .run(tonumber, &[numeric, int(16)], RunConfig::default())
                .is_err());
        }
    }
}

#[test]
fn registered_print_uses_dialect_conversion_and_ordered_binary_output() {
    use std::sync::{Arc, Mutex};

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
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let print = e.register_print().unwrap();
        let tostring = e.register_tostring().unwrap();
        let key = e.runtime.heap.intern(b"tostring").unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, tostring)
            .unwrap();
        let captured = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let writes = Arc::clone(&captured);
        e.print_output = Some(Box::new(move |bytes| {
            writes.lock().unwrap().push(bytes.to_vec());
            Ok(())
        }));
        let binary = e.runtime.heap.intern(b"a\0b").unwrap();
        assert_eq!(
            e.run(print, &[binary, int(7)], RunConfig::default())
                .unwrap(),
            vec![]
        );
        let expected = if version == Version::Lua51 {
            b"a\t7\n".as_slice()
        } else {
            b"a\0b\t7\n"
        };
        assert_eq!(captured.lock().unwrap().concat(), expected, "{version:?}");
        captured.lock().unwrap().clear();

        let replacement = e
            .register_native(|e, _| Ok(vec![e.runtime.heap.intern(b"replacement").unwrap()]))
            .unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, replacement)
            .unwrap();
        e.run(print, &[int(8)], RunConfig::default()).unwrap();
        let expected = if version == Version::Lua54 {
            b"8\n".as_slice()
        } else {
            b"replacement\n"
        };
        assert_eq!(captured.lock().unwrap().concat(), expected, "{version:?}");
        captured.lock().unwrap().clear();

        if version != Version::Lua54 {
            let invalid = e.register_native(|_, _| Ok(vec![FALSE_VALUE])).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), key, invalid)
                .unwrap();
            assert!(e.run(print, &[int(1)], RunConfig::default()).is_err());
            assert!(captured.lock().unwrap().is_empty());
        }
        e.run(print, &[], RunConfig::default()).unwrap();
        assert_eq!(captured.lock().unwrap().concat(), b"\n", "{version:?}");
    }
}

#[test]
fn registered_warn_validates_all_fragments_before_target_dispatch() {
    use std::sync::{Arc, Mutex};

    for &source in NUMBERS {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        if version != Version::Lua54 {
            assert!(e.register_warn().is_err());
            continue;
        }
        let warn = e.register_warn().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<(Vec<u8>, bool)>::new()));
        let writes = Arc::clone(&captured);
        e.warning = Some(Box::new(move |bytes, continued| {
            writes.lock().unwrap().push((bytes.to_vec(), continued));
            Ok(())
        }));
        let binary = e.runtime.heap.intern(b"ab\0cd").unwrap();
        assert!(e.run(warn, &[], RunConfig::default()).is_err());
        assert!(e
            .run(warn, &[binary, FALSE_VALUE], RunConfig::default())
            .is_err());
        assert!(captured.lock().unwrap().is_empty());
        assert_eq!(
            e.run(warn, &[binary, int(7)], RunConfig::default())
                .unwrap(),
            vec![]
        );
        assert_eq!(
            *captured.lock().unwrap(),
            vec![(b"ab".to_vec(), true), (b"7".to_vec(), false)]
        );
    }
}

#[test]
fn print_preserves_prior_writes_when_later_conversion_fails() {
    use std::sync::{Arc, Mutex};

    let module = LuaModule::parse(NUMBERS[2]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let print = e.register_print().unwrap();
    let conversion = e
        .register_native(|e, args| {
            if args[0] == int(2) {
                Ok(vec![FALSE_VALUE])
            } else {
                Ok(vec![e.runtime.heap.intern(b"first").unwrap()])
            }
        })
        .unwrap();
    let key = e.runtime.heap.intern(b"tostring").unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, conversion)
        .unwrap();
    let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writes = Arc::clone(&captured);
    e.print_output = Some(Box::new(move |bytes| {
        writes.lock().unwrap().extend_from_slice(bytes);
        Ok(())
    }));
    assert!(e
        .run(print, &[int(1), int(2)], RunConfig::default())
        .is_err());
    assert_eq!(*captured.lock().unwrap(), b"first".to_vec());
}

#[test]
fn lua54_print_uses_object_tostring_metamethod_without_global_tostring() {
    use std::sync::{Arc, Mutex};

    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let table = runtime.heap.new_table().unwrap();
    let metatable = runtime.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let method = e
        .register_native(|e, _| Ok(vec![e.runtime.heap.intern(b"metamethod").unwrap()]))
        .unwrap();
    let key = e.runtime.heap.intern(b"__tostring").unwrap();
    e.runtime.heap.raw_set(metatable, key, method).unwrap();
    e.runtime.heap.set_metatable(table, metatable).unwrap();
    let print = e.register_print().unwrap();
    let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
    let writes = Arc::clone(&captured);
    e.print_output = Some(Box::new(move |bytes| {
        writes.lock().unwrap().extend_from_slice(bytes);
        Ok(())
    }));
    e.run(print, &[table], RunConfig::default()).unwrap();
    assert_eq!(*captured.lock().unwrap(), b"metamethod\n".to_vec());
}

fn target_gc_control<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    operation: GcOperation,
    arguments: [i32; 3],
) -> Result<GcOutcome, EnvironmentError> {
    let result = match operation {
        GcOperation::Count => GcOutcome {
            result: 10,
            bytes: 512,
            total_bytes: Some(10 * 1024 + 512),
        },
        GcOperation::SetPause => {
            assert_eq!(arguments, [17, 0, 0]);
            GcOutcome {
                result: 200,
                bytes: 0,
                total_bytes: None,
            }
        }
        GcOperation::Step => GcOutcome {
            result: if arguments[0] == -1 { -1 } else { 1 },
            bytes: 0,
            total_bytes: None,
        },
        GcOperation::Generational => {
            let expected = if e.runtime.module().header().version == Version::Lua52 {
                [3, 0, 0]
            } else {
                [3, 4, 0]
            };
            assert_eq!(arguments, expected);
            GcOutcome {
                result: 11,
                bytes: 0,
                total_bytes: None,
            }
        }
        GcOperation::Incremental => {
            assert_eq!(arguments, [3, 4, 5]);
            GcOutcome {
                result: 10,
                bytes: 0,
                total_bytes: None,
            }
        }
        _ => GcOutcome {
            result: 0,
            bytes: 0,
            total_bytes: None,
        },
    };
    Ok(result)
}

#[test]
fn collectgarbage_has_versioned_options_arguments_and_results() {
    for &source in NUMBERS {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let gc = e.register_collectgarbage().unwrap();
        let count = e.runtime.heap.intern(b"count").unwrap();
        assert!(e.run(gc, &[count], RunConfig::default()).is_err());
        e.gc_control = Some(target_gc_control);
        let result = e.run(gc, &[count], RunConfig::default()).unwrap();
        if version == Version::Lua52 {
            assert_eq!(result, vec![float(10.5), int(512)]);
        } else {
            assert_eq!(result, vec![float(10.5)]);
        }
        if version.is_luajit() {
            assert!(matches!(
                e.inner.fp_requests.as_slice(),
                [
                    FloatingPointRequest::FromInteger {
                        signed: false,
                        to_bits: 64,
                        ..
                    },
                    FloatingPointRequest::Binary {
                        op: architectura_core::FpOp::Div,
                        bits: 64,
                        ..
                    }
                ]
            ));
        } else {
            assert!(
                matches!(
                    e.inner.fp_requests.as_slice(),
                    [
                        FloatingPointRequest::FromInteger {
                            signed: true,
                            to_bits: 64,
                            ..
                        },
                        FloatingPointRequest::FromInteger {
                            signed: true,
                            to_bits: 64,
                            ..
                        },
                        FloatingPointRequest::Binary {
                            op: architectura_core::FpOp::Div,
                            bits: 64,
                            ..
                        },
                        FloatingPointRequest::Binary {
                            op: architectura_core::FpOp::Add,
                            bits: 64,
                            ..
                        }
                    ]
                ),
                "{version:?}: {:?}",
                e.inner.fp_requests
            );
        }
        let setpause = e.runtime.heap.intern(b"setpause").unwrap();
        let result = e
            .run(gc, &[setpause, int(17)], RunConfig::default())
            .unwrap();
        if version == Version::Lua51 {
            assert_eq!(result, vec![float(200.0)]);
        } else {
            assert_eq!(result, vec![int(200)]);
        }
        let step = e.runtime.heap.intern(b"step").unwrap();
        assert_eq!(
            e.run(gc, &[step, int(1)], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE]
        );
        let unknown = e.runtime.heap.intern(b"unknown").unwrap();
        assert!(e.run(gc, &[unknown], RunConfig::default()).is_err());
        let major = e.runtime.heap.intern(b"setmajorinc").unwrap();
        assert_eq!(
            e.run(gc, &[major], RunConfig::default()).is_ok(),
            version == Version::Lua52
        );
        let generational = e.runtime.heap.intern(b"generational").unwrap();
        if matches!(version, Version::Lua52 | Version::Lua54) {
            let result = e
                .run(gc, &[generational, int(3), int(4)], RunConfig::default())
                .unwrap();
            if version == Version::Lua54 {
                assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"incremental");
                let incremental = e.runtime.heap.intern(b"incremental").unwrap();
                let result = e
                    .run(
                        gc,
                        &[incremental, int(3), int(4), int(5)],
                        RunConfig::default(),
                    )
                    .unwrap();
                assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"generational");
                assert_eq!(
                    e.run(gc, &[step, int(-1)], RunConfig::default()).unwrap(),
                    vec![0]
                );
            } else {
                assert_eq!(result, vec![int(11)]);
            }
        } else {
            assert!(e
                .run(gc, &[generational, int(3), int(4)], RunConfig::default())
                .is_err());
        }
    }
}

#[test]
fn binary32_gc_count_uses_target_width_for_each_arithmetic_step() {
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
        e.gc_control = Some(target_gc_control);
        let gc = e.register_collectgarbage().unwrap();
        let count = e.runtime.heap.intern(b"count").unwrap();
        let result = e.run(gc, &[count], RunConfig::default()).unwrap();
        assert_eq!(
            result,
            if version == Version::Lua52 {
                vec![float(10.5), int(512)]
            } else {
                vec![float(10.5)]
            }
        );
        assert!(
            matches!(
                e.inner.fp_requests.as_slice(),
                [
                    FloatingPointRequest::FromInteger {
                        signed: true,
                        to_bits: 32,
                        ..
                    },
                    FloatingPointRequest::FromInteger {
                        signed: true,
                        to_bits: 32,
                        ..
                    },
                    FloatingPointRequest::Binary {
                        op: architectura_core::FpOp::Div,
                        bits: 32,
                        ..
                    },
                    FloatingPointRequest::Binary {
                        op: architectura_core::FpOp::Add,
                        bits: 32,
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
        e.inner.fp_calls = 0;
        e.inner.fp_requests.clear();
        e.inner.reject_fp_at = Some(3);
        assert!(matches!(
            e.run(gc, &[count], RunConfig::default()),
            Err(EnvironmentError::Unsupported {
                surface: "test FP",
                ..
            })
        ));
        assert_eq!(e.inner.fp_requests.len(), 3);
        e.inner.reject_fp_at = None;
        if version == Version::Lua51 {
            e.inner.fp_requests.clear();
            let setpause = e.runtime.heap.intern(b"setpause").unwrap();
            assert_eq!(
                e.run(gc, &[setpause, int(17)], RunConfig::default())
                    .unwrap(),
                vec![float(200.0)]
            );
            assert!(matches!(
                e.inner.fp_requests.as_slice(),
                [
                    FloatingPointRequest::FromInteger {
                        signed: true,
                        to_bits: 32,
                        ..
                    },
                    FloatingPointRequest::Convert {
                        from_bits: 32,
                        to_bits: 64,
                        ..
                    }
                ]
            ));
        }
    }
}

#[test]
fn gcinfo_only_exists_in_lua51_and_luajit() {
    for &source in NUMBERS {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        if version == Version::Lua51 || version.is_luajit() {
            let gcinfo = e.register_gcinfo().unwrap();
            e.gc_control = Some(target_gc_control);
            let expected = if version == Version::Lua51 {
                float(10.0)
            } else {
                int(10)
            };
            assert_eq!(
                e.run(gcinfo, &[], RunConfig::default()).unwrap(),
                vec![expected]
            );
            if version == Version::Lua51 {
                assert!(matches!(
                    e.inner.fp_requests.as_slice(),
                    [FloatingPointRequest::FromInteger {
                        signed: true,
                        to_bits: 64,
                        ..
                    }]
                ));
            } else {
                assert!(e.inner.fp_requests.is_empty());
            }
        } else {
            assert!(e.register_gcinfo().is_err());
        }
    }
}

#[test]
fn integral_lua_numbers_keep_gc_results_integral() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let bytes = super::integral::chunk(version, width, Code::Move);
            let module = LuaModule::parse(&bytes).unwrap();
            assert!(module.header().integral_numbers);
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            e.gc_control = Some(target_gc_control);
            let gc = e.register_collectgarbage().unwrap();
            let count = e.runtime.heap.intern(b"count").unwrap();
            let result = e.run(gc, &[count], RunConfig::default()).unwrap();
            let expected = if version == Version::Lua52 {
                vec![int(10), int(512)]
            } else {
                vec![int(10)]
            };
            assert_eq!(result, expected);
            if version == Version::Lua51 {
                let gcinfo = e.register_gcinfo().unwrap();
                assert_eq!(
                    e.run(gcinfo, &[], RunConfig::default()).unwrap(),
                    vec![int(10)]
                );
            }
        }
    }
}

#[test]
fn luajit_gc_count_uses_full_allocation_counter() {
    fn large_gc(
        _: &mut RuntimeEnvironment<'_, '_, super::coercion::Environment>,
        operation: GcOperation,
        _: [i32; 3],
    ) -> Result<GcOutcome, EnvironmentError> {
        assert_eq!(operation, GcOperation::Count);
        Ok(GcOutcome {
            result: 0,
            bytes: 0,
            total_bytes: Some((1_u64 << 33) + 512),
        })
    }
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.gc_control = Some(large_gc);
    let gc = e.register_collectgarbage().unwrap();
    let count = e.runtime.heap.intern(b"count").unwrap();
    assert_eq!(
        e.run(gc, &[count], RunConfig::default()).unwrap(),
        vec![float(8_388_608.5)]
    );
    assert!(matches!(
        e.inner.fp_requests.as_slice(),
        [
            FloatingPointRequest::FromInteger {
                signed: false,
                to_bits: 64,
                ..
            },
            FloatingPointRequest::Binary {
                op: architectura_core::FpOp::Div,
                bits: 64,
                ..
            }
        ]
    ));
    let gcinfo = e.register_gcinfo().unwrap();
    assert_eq!(
        e.run(gcinfo, &[], RunConfig::default()).unwrap(),
        vec![int(8_388_608)]
    );
}

#[test]
fn legacy_function_environments_bind_closures_threads_and_print() {
    use std::sync::{Arc, Mutex};

    for &source in NUMBERS {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let closure = runtime.load_root().unwrap();
        let function_env = runtime.heap.new_table().unwrap();
        let thread_env = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        if version != Version::Lua51 && !version.is_luajit() {
            assert!(e.register_getfenv().is_err());
            assert!(e.register_setfenv().is_err());
            assert!(e.runtime.set_thread_environment(thread_env).is_err());
            assert!(e
                .runtime
                .set_closure_environment(closure, function_env)
                .is_err());
            continue;
        }
        let getfenv = e.register_getfenv().unwrap();
        let setfenv = e.register_setfenv().unwrap();
        let original = e.runtime.globals();
        assert_eq!(
            e.run(getfenv, &[closure], RunConfig::default()).unwrap(),
            vec![original]
        );
        assert!(e
            .run(setfenv, &[closure, FALSE_VALUE], RunConfig::default())
            .is_err());
        assert_eq!(
            e.run(getfenv, &[closure], RunConfig::default()).unwrap(),
            vec![original]
        );
        assert_eq!(
            e.run(setfenv, &[closure, function_env], RunConfig::default())
                .unwrap(),
            vec![closure]
        );
        assert_eq!(
            e.run(getfenv, &[closure], RunConfig::default()).unwrap(),
            vec![function_env]
        );
        assert_eq!(
            e.run(getfenv, &[int(0)], RunConfig::default()).unwrap(),
            vec![original]
        );
        assert_eq!(
            e.run(setfenv, &[int(0), thread_env], RunConfig::default())
                .unwrap(),
            Vec::<u128>::new()
        );
        assert_eq!(
            e.run(getfenv, &[int(0)], RunConfig::default()).unwrap(),
            vec![thread_env]
        );
        let inherited = e.runtime.load_root().unwrap();
        assert_eq!(
            e.run(getfenv, &[inherited], RunConfig::default()).unwrap(),
            vec![thread_env]
        );
        assert_eq!(
            e.run(getfenv, &[getfenv], RunConfig::default()).unwrap(),
            vec![thread_env]
        );
        assert!(e
            .run(setfenv, &[getfenv, function_env], RunConfig::default())
            .is_err());
        assert!(e.run(getfenv, &[], RunConfig::default()).is_err());
        assert!(e.run(getfenv, &[int(-1)], RunConfig::default()).is_err());
        assert!(e
            .run(setfenv, &[int(1), function_env], RunConfig::default())
            .is_err());

        let conversion = e
            .register_native(|e, _| Ok(vec![e.runtime.heap.intern(b"thread tostring").unwrap()]))
            .unwrap();
        let key = e.runtime.heap.intern(b"tostring").unwrap();
        e.runtime.heap.raw_set(thread_env, key, conversion).unwrap();
        let print = e.register_print().unwrap();
        let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writes = Arc::clone(&captured);
        e.print_output = Some(Box::new(move |bytes| {
            writes.lock().unwrap().extend_from_slice(bytes);
            Ok(())
        }));
        e.run(print, &[int(7)], RunConfig::default()).unwrap();
        assert_eq!(*captured.lock().unwrap(), b"thread tostring\n".to_vec());

        e.collect_garbage(&[closure]).unwrap();
        assert!(e.runtime.heap.validate(thread_env).is_ok());
        assert!(e.runtime.heap.validate(function_env).is_ok());
    }
}

#[test]
fn legacy_getfenv_resolves_the_active_lua_caller() {
    for &source in [NUMBERS[0], NUMBERS[4]].iter() {
        let bytes = patched_root(source, |module| {
            let version = module.header().version;
            let call = if version.is_luajit() {
                word(version, Code::LjCall, &[0, 2, 1])
            } else {
                word(version, Code::Call, &[0, 1, 2])
            };
            let ret = if version.is_luajit() {
                word(version, Code::LjRet1, &[0, 2])
            } else {
                word(version, Code::Return, &[0, 2, 0])
            };
            vec![get_function(module), call, ret]
        });
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let root = runtime.load_root().unwrap();
        let key = runtime
            .constant(module.root_index(), key_index(&module) as usize)
            .unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let getfenv = e.register_getfenv().unwrap();
        let setfenv = e.register_setfenv().unwrap();
        let original = e.runtime.globals();
        e.runtime.heap.raw_set(original, key, getfenv).unwrap();
        assert_eq!(
            e.run(root, &[], RunConfig::default()).unwrap(),
            vec![original]
        );
        let new_env = e.runtime.heap.new_table().unwrap();
        e.runtime.heap.raw_set(new_env, key, getfenv).unwrap();
        e.run(setfenv, &[root, new_env], RunConfig::default())
            .unwrap();
        assert_eq!(
            e.run(root, &[], RunConfig::default()).unwrap(),
            vec![new_env]
        );
    }
}

#[test]
fn legacy_setfenv_updates_the_active_lua_caller() {
    for &source in [NUMBERS[0], NUMBERS[4]].iter() {
        let bytes = patched_root(source, |module| {
            let version = module.header().version;
            let offset = if version.is_luajit() {
                1 + i64::from(module.header().flags & 8 != 0)
            } else {
                1
            };
            let vararg = if version.is_luajit() {
                word(version, Code::LjVarg, &[offset, 3, 0])
            } else {
                word(version, Code::Vararg, &[offset, 3, 0])
            };
            let call = if version.is_luajit() {
                word(version, Code::LjCall, &[0, 2, 3])
            } else {
                word(version, Code::Call, &[0, 3, 2])
            };
            let ret = if version.is_luajit() {
                word(version, Code::LjRet1, &[0, 2])
            } else {
                word(version, Code::Return, &[0, 2, 0])
            };
            vec![get_function(module), vararg, call, ret]
        });
        let module = LuaModule::parse(&bytes).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let root = runtime.load_root().unwrap();
        let key = runtime
            .constant(module.root_index(), key_index(&module) as usize)
            .unwrap();
        let new_env = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let getfenv = e.register_getfenv().unwrap();
        let setfenv = e.register_setfenv().unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, setfenv)
            .unwrap();
        assert_eq!(
            e.run(root, &[int(1), new_env], RunConfig::default())
                .unwrap_or_else(|error| panic!("{version:?}: {error:?}")),
            vec![root]
        );
        assert_eq!(
            e.run(getfenv, &[root], RunConfig::default()).unwrap(),
            vec![new_env]
        );
    }
}

#[test]
fn registered_base_value_functions_cover_dialects_and_metamethod_results() {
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
        let other = runtime.heap.new_table().unwrap();
        let binary = runtime.heap.intern(b"a\0b").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let type_fn = e.register_type().unwrap();
        let equal_fn = e.register_rawequal().unwrap();
        let tostring = e.register_tostring().unwrap();
        for (value, name) in [
            (0, b"nil".as_slice()),
            (FALSE_VALUE, b"boolean"),
            (float(2.5), b"number"),
            (binary, b"string"),
            (table, b"table"),
            (tostring, b"function"),
        ] {
            let result = e.run(type_fn, &[value], RunConfig::default()).unwrap();
            assert_eq!(
                e.runtime.heap.string(result[0]).unwrap(),
                name,
                "{version:?}"
            );
        }
        for (left, right, expected) in [
            (table, table, TRUE_VALUE),
            (table, other, FALSE_VALUE),
            (float(f64::NAN), float(f64::NAN), FALSE_VALUE),
            (binary, binary, TRUE_VALUE),
        ] {
            assert_eq!(
                e.run(equal_fn, &[left, right], RunConfig::default())
                    .unwrap(),
                vec![expected],
                "{version:?}"
            );
        }
        for (value, expected) in [
            (0, b"nil".as_slice()),
            (FALSE_VALUE, b"false"),
            (TRUE_VALUE, b"true"),
            (float(2.5), b"2.5"),
            (binary, b"a\0b"),
        ] {
            let result = e.run(tostring, &[value], RunConfig::default()).unwrap();
            assert_eq!(
                e.runtime.heap.string(result[0]).unwrap(),
                expected,
                "{version:?}"
            );
        }
        assert!(e.run(tostring, &[table], RunConfig::default()).is_err());
        e.object_string = Some(target_object_string);
        let result = e.run(tostring, &[table], RunConfig::default()).unwrap();
        assert_eq!(
            e.runtime.heap.string(result[0]).unwrap(),
            b"table: target-address"
        );

        let metatable = e.runtime.heap.new_table().unwrap();
        let key = e.runtime.heap.intern(b"__tostring").unwrap();
        let method = e
            .register_native(|_, args| Ok(vec![FALSE_VALUE, args[0]]))
            .unwrap();
        e.runtime.heap.raw_set(metatable, key, method).unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        e.runtime.heap.set_metatable(other, metatable).unwrap();
        let eq_key = e.runtime.heap.intern(b"__eq").unwrap();
        let eq_method = e.register_native(|_, _| Ok(vec![TRUE_VALUE])).unwrap();
        e.runtime
            .heap
            .raw_set(metatable, eq_key, eq_method)
            .unwrap();
        assert_eq!(
            e.run(equal_fn, &[table, other], RunConfig::default())
                .unwrap(),
            vec![FALSE_VALUE],
            "{version:?} raw equality must bypass __eq"
        );
        let result = e.run(tostring, &[table], RunConfig::default());
        if version.is_luajit() {
            assert_eq!(result.unwrap(), vec![FALSE_VALUE, table]);
        } else if matches!(version, Version::Lua53 | Version::Lua54) {
            assert!(result.is_err(), "{version:?}");
        } else {
            assert_eq!(result.unwrap(), vec![FALSE_VALUE]);
        }
        let method = e
            .register_native(|_, args| Ok(vec![float(2.5), args[0]]))
            .unwrap();
        e.runtime.heap.raw_set(metatable, key, method).unwrap();
        let result = e.run(tostring, &[table], RunConfig::default()).unwrap();
        if version.is_luajit() {
            assert_eq!(result, vec![float(2.5), table]);
        } else if matches!(version, Version::Lua52 | Version::Lua53 | Version::Lua54) {
            assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"2.5");
        } else {
            assert_eq!(result, vec![float(2.5)]);
        }
        let literal = e.runtime.heap.intern(b"method-string").unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(102), literal)
            .unwrap();
        let method = e
            .register_native(|e, _| {
                Ok(vec![e
                    .runtime
                    .heap
                    .raw_get(e.runtime.globals(), int(102))
                    .unwrap()])
            })
            .unwrap();
        e.runtime.heap.raw_set(metatable, key, method).unwrap();
        assert_eq!(
            e.run(tostring, &[table], RunConfig::default()).unwrap(),
            vec![literal],
            "{version:?}"
        );
        let method = e.register_native(|_, _| Ok(Vec::new())).unwrap();
        e.runtime.heap.raw_set(metatable, key, method).unwrap();
        let result = e.run(tostring, &[table], RunConfig::default());
        if version.is_luajit() {
            assert!(result.unwrap().is_empty(), "{version:?}");
        } else if matches!(version, Version::Lua53 | Version::Lua54) {
            assert!(result.is_err(), "{version:?}");
        } else {
            assert_eq!(result.unwrap(), vec![0], "{version:?}");
        }
    }
}

#[test]
fn registered_raw_table_and_metatable_functions_obey_guest_protection() {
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
        let metatable = runtime.heap.new_table().unwrap();
        let replacement = runtime.heap.new_table().unwrap();
        let key = runtime.heap.intern(b"field").unwrap();
        let protection_key = runtime.heap.intern(b"__metatable").unwrap();
        let index_key = runtime.heap.intern(b"__index").unwrap();
        let newindex_key = runtime.heap.intern(b"__newindex").unwrap();
        runtime
            .heap
            .raw_set(metatable, index_key, FALSE_VALUE)
            .unwrap();
        runtime
            .heap
            .raw_set(metatable, newindex_key, FALSE_VALUE)
            .unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let rawget = e.register_rawget().unwrap();
        let rawset = e.register_rawset().unwrap();
        let getmetatable = e.register_getmetatable().unwrap();
        let setmetatable = e.register_setmetatable().unwrap();
        assert_eq!(
            e.run(getmetatable, &[table], RunConfig::default()).unwrap(),
            vec![0],
            "{version:?}"
        );
        assert_eq!(
            e.run(setmetatable, &[table, metatable], RunConfig::default())
                .unwrap(),
            vec![table],
            "{version:?}"
        );
        assert_eq!(
            e.run(getmetatable, &[table], RunConfig::default()).unwrap(),
            vec![metatable],
            "{version:?}"
        );
        assert_eq!(
            e.run(rawget, &[table, key], RunConfig::default()).unwrap(),
            vec![0],
            "{version:?} rawget bypasses __index"
        );
        assert_eq!(
            e.run(rawset, &[table, key, TRUE_VALUE], RunConfig::default())
                .unwrap(),
            vec![table],
            "{version:?} rawset bypasses __newindex"
        );
        assert_eq!(
            e.run(rawget, &[table, key], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE],
            "{version:?}"
        );
        assert_eq!(
            e.run(rawget, &[table, 0], RunConfig::default()).unwrap(),
            vec![0],
            "{version:?}"
        );
        assert!(e
            .run(rawset, &[table, 0, TRUE_VALUE], RunConfig::default())
            .is_err());
        assert!(e
            .run(
                rawset,
                &[table, float(f64::NAN), TRUE_VALUE],
                RunConfig::default()
            )
            .is_err());
        assert!(e
            .run(rawget, &[FALSE_VALUE, key], RunConfig::default())
            .is_err());
        assert!(e
            .run(setmetatable, &[table, TRUE_VALUE], RunConfig::default())
            .is_err());
        e.runtime
            .heap
            .raw_set(metatable, protection_key, FALSE_VALUE)
            .unwrap();
        assert_eq!(
            e.run(getmetatable, &[table], RunConfig::default()).unwrap(),
            vec![FALSE_VALUE],
            "{version:?} false still protects the metatable"
        );
        assert!(e
            .run(setmetatable, &[table, replacement], RunConfig::default())
            .is_err());
        assert_eq!(e.runtime.heap.metatable(table).unwrap(), metatable);
        e.runtime
            .heap
            .raw_set(metatable, protection_key, 0)
            .unwrap();
        assert_eq!(
            e.run(setmetatable, &[table, 0], RunConfig::default())
                .unwrap(),
            vec![table],
            "{version:?}"
        );
        assert_eq!(e.runtime.heap.metatable(table).unwrap(), 0);
    }
}

#[test]
fn registered_select_assert_and_rawlen_preserve_results_and_bypass_methods() {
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
        let metatable = runtime.heap.new_table().unwrap();
        let len_key = runtime.heap.intern(b"__len").unwrap();
        let hash = runtime.heap.intern(b"#suffix").unwrap();
        let string = runtime.heap.intern(b"a\0b").unwrap();
        runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(2), FALSE_VALUE).unwrap();
        runtime
            .heap
            .raw_set(metatable, len_key, FALSE_VALUE)
            .unwrap();
        runtime.heap.set_metatable(table, metatable).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let select = e.register_select().unwrap();
        let assertion = e.register_assert().unwrap();
        let values = [TRUE_VALUE, table, 0, string];
        let mut args = vec![hash];
        args.extend(values);
        let count = e.run(select, &args, RunConfig::default()).unwrap();
        let numeric = |value: u128| match value >> 64 {
            2 => value as u64 as i64,
            3 => f64::from_bits(value as u64) as i64,
            _ => panic!("{version:?}: nonnumeric count"),
        };
        assert_eq!(count.len(), 1, "{version:?}");
        assert_eq!(numeric(count[0]), 4, "{version:?}");
        assert_eq!(
            e.run(
                select,
                &[int(2), values[0], values[1], values[2], values[3]],
                RunConfig::default()
            )
            .unwrap(),
            values[1..].to_vec(),
            "{version:?}"
        );
        assert_eq!(
            e.run(
                select,
                &[int(-1), values[0], values[1], values[2], values[3]],
                RunConfig::default()
            )
            .unwrap(),
            values[3..].to_vec(),
            "{version:?}"
        );
        assert!(e
            .run(select, &[int(0), table], RunConfig::default())
            .is_err());
        assert!(e
            .run(select, &[int(-5), table], RunConfig::default())
            .is_err());
        assert!(e
            .run(select, &[int(99), table], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(
            e.run(assertion, &[table, 0, string], RunConfig::default())
                .unwrap(),
            vec![table, 0, string],
            "{version:?}"
        );
        assert!(e
            .run(assertion, &[FALSE_VALUE], RunConfig::default())
            .is_err());
        let error = e
            .run(assertion, &[FALSE_VALUE, table], RunConfig::default())
            .unwrap_err();
        if matches!(version, Version::Lua53 | Version::Lua54) || version.is_luajit() {
            assert_eq!(e.raised_value(&error).unwrap(), Some(table), "{version:?}");
            let error = e
                .run(assertion, &[FALSE_VALUE, 0], RunConfig::default())
                .unwrap_err();
            assert_eq!(e.raised_value(&error).unwrap(), Some(0), "{version:?}");
            if version.is_luajit() {
                let error = e
                    .run(
                        assertion,
                        &[FALSE_VALUE, table, string],
                        RunConfig::default(),
                    )
                    .unwrap_err();
                assert_eq!(e.raised_value(&error).unwrap(), Some(string), "{version:?}");
            }
        }
        if version == Version::Lua51 {
            assert!(e.register_rawlen().is_err());
        } else {
            let rawlen = e.register_rawlen().unwrap();
            if version.is_luajit() {
                assert!(e.run(rawlen, &[table], RunConfig::default()).is_err());
                e.luajit_len52 = true;
            }
            let table_len = e.run(rawlen, &[table], RunConfig::default()).unwrap();
            let string_len = e.run(rawlen, &[string], RunConfig::default()).unwrap();
            assert_eq!(numeric(table_len[0]), 2, "{version:?}");
            assert_eq!(numeric(string_len[0]), 3, "{version:?}");
            e.table_border = Some(Box::new(|_, _| Ok(7)));
            let target_len = e.run(rawlen, &[table], RunConfig::default()).unwrap();
            assert_eq!(numeric(target_len[0]), 7, "{version:?}");
            assert!(e.run(rawlen, &[FALSE_VALUE], RunConfig::default()).is_err());
        }
    }
}

fn protected_echo(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(args.to_vec())
}

#[test]
fn registered_error_and_assert_raise_catchable_dialect_values() {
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
        let object = runtime.heap.new_table().unwrap();
        let binary = runtime.heap.intern(b"a\0b").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let error = e.register_error().unwrap();
        let assertion = e.register_assert().unwrap();
        let pcall = e.register_pcall().unwrap();
        let xpcall = e.register_xpcall().unwrap();
        let echo = e.register_native(protected_echo).unwrap();
        for (args, expected) in [
            (vec![error], 0),
            (vec![error, object], object),
            (vec![error, 0], 0),
            (vec![error, object, int(0)], object),
            (vec![error, binary, int(0)], binary),
        ] {
            assert_eq!(
                e.run(pcall, &args, RunConfig::default()).unwrap(),
                vec![FALSE_VALUE, expected],
                "{version:?} {args:?}"
            );
        }
        let caught = e
            .run(pcall, &[error, binary], RunConfig::default())
            .unwrap();
        assert_eq!(caught, vec![FALSE_VALUE, binary], "{version:?}");
        let caught = e
            .run(pcall, &[error, float(2.5)], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE, "{version:?}");
        if matches!(version, Version::Lua51 | Version::Lua52) || version.is_luajit() {
            assert_eq!(e.runtime.heap.string(caught[1]).unwrap(), b"2.5");
        } else {
            assert_eq!(caught[1], float(2.5), "{version:?}");
        }
        let caught = e
            .run(pcall, &[error, float(2.5), int(0)], RunConfig::default())
            .unwrap();
        assert_eq!(caught, vec![FALSE_VALUE, float(2.5)], "{version:?}");
        let caught = e
            .run(pcall, &[assertion, FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE, "{version:?}");
        assert_eq!(
            e.runtime.heap.string(caught[1]).unwrap(),
            b"assertion failed!",
            "{version:?}"
        );
        let caught = e
            .run(
                pcall,
                &[assertion, FALSE_VALUE, binary],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE, "{version:?}");
        let expected = if matches!(version, Version::Lua51 | Version::Lua52) || version.is_luajit()
        {
            b"a".as_slice()
        } else {
            b"a\0b"
        };
        assert_eq!(e.runtime.heap.string(caught[1]).unwrap(), expected);
        let caught = e
            .run(pcall, &[assertion, FALSE_VALUE, 0], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE, "{version:?}");
        if matches!(version, Version::Lua51 | Version::Lua52) {
            assert_eq!(
                e.runtime.heap.string(caught[1]).unwrap(),
                b"assertion failed!"
            );
        } else {
            assert_eq!(caught[1], 0, "{version:?}");
        }
        let caught = e
            .run(xpcall, &[error, echo, object], RunConfig::default())
            .unwrap();
        assert_eq!(
            caught,
            vec![
                FALSE_VALUE,
                if version == Version::Lua51 { 0 } else { object }
            ],
            "{version:?}"
        );
    }
}

#[test]
fn registered_tonumber_observes_dialect_base_and_numeric_tags() {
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
        let decimal = runtime.heap.intern(b" 12 ").unwrap();
        let fraction = runtime.heap.intern(b"1.5").unwrap();
        let hex = runtime.heap.intern(b"ff").unwrap();
        let signed = runtime.heap.intern(b"-ff").unwrap();
        let prefixed = runtime.heap.intern(b"0x10").unwrap();
        let binary = runtime.heap.intern(b"10\0extra").unwrap();
        let wide = runtime.heap.intern(b"ffffffffffffffff").unwrap();
        let negative_wide = runtime.heap.intern(b"-fffffffffffffffff").unwrap();
        let negative_zero = runtime.heap.intern(b"-0").unwrap();
        let invalid = runtime.heap.intern(b"not a number").unwrap();
        let cdata = if version.is_luajit() {
            Some(runtime.heap.new_cdata(CdataValue::Int64(42)).unwrap())
        } else {
            None
        };
        let unsigned_cdata = if version.is_luajit() {
            Some(
                runtime
                    .heap
                    .new_cdata(CdataValue::Uint64(u64::MAX))
                    .unwrap(),
            )
        } else {
            None
        };
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let tonumber = e.register_tonumber().unwrap();
        let pcall = e.register_pcall().unwrap();
        let number = e.run(tonumber, &[decimal], RunConfig::default()).unwrap();
        assert_eq!(
            number,
            vec![if matches!(version, Version::Lua53 | Version::Lua54) {
                int(12)
            } else {
                float(12.0)
            }],
            "{version:?}"
        );
        assert_eq!(
            e.run(tonumber, &[float(1.5)], RunConfig::default())
                .unwrap(),
            vec![float(1.5)],
            "{version:?}"
        );
        for value in [0, FALSE_VALUE, invalid] {
            assert_eq!(
                e.run(tonumber, &[value], RunConfig::default()).unwrap(),
                vec![0],
                "{version:?}"
            );
        }
        assert_eq!(
            e.run(tonumber, &[fraction, 0], RunConfig::default())
                .unwrap(),
            vec![float(1.5)],
            "{version:?}"
        );
        assert_eq!(
            e.run(tonumber, &[fraction, int(10)], RunConfig::default())
                .unwrap(),
            vec![if version == Version::Lua51 || version.is_luajit() {
                float(1.5)
            } else {
                0
            }],
            "{version:?}"
        );
        let expected = if matches!(version, Version::Lua53 | Version::Lua54) {
            int(255)
        } else {
            float(255.0)
        };
        e.inner.fp_requests.clear();
        assert_eq!(
            e.run(tonumber, &[hex, int(16)], RunConfig::default())
                .unwrap(),
            vec![expected],
            "{version:?}"
        );
        let requests = e.inner.fp_requests.as_slice();
        if matches!(
            version,
            Version::Lua51 | Version::LuaJit21 | Version::LuaJit21BitOps
        ) {
            assert!(matches!(
                requests,
                [FloatingPointRequest::FromInteger {
                    to_bits: 64,
                    signed: false,
                    ..
                }]
            ));
        } else if version == Version::Lua52 {
            assert!(matches!(
                requests,
                [
                    FloatingPointRequest::FromInteger { to_bits: 64, .. },
                    FloatingPointRequest::Binary {
                        op: architectura_core::FpOp::Mul,
                        bits: 64,
                        ..
                    },
                    FloatingPointRequest::FromInteger { to_bits: 64, .. },
                    FloatingPointRequest::Binary {
                        op: architectura_core::FpOp::Add,
                        bits: 64,
                        ..
                    },
                    FloatingPointRequest::FromInteger { to_bits: 64, .. },
                    FloatingPointRequest::Binary {
                        op: architectura_core::FpOp::Mul,
                        bits: 64,
                        ..
                    },
                    FloatingPointRequest::FromInteger { to_bits: 64, .. },
                    FloatingPointRequest::Binary {
                        op: architectura_core::FpOp::Add,
                        bits: 64,
                        ..
                    }
                ]
            ));
        } else {
            assert!(requests.is_empty());
        }
        assert_eq!(
            e.run(tonumber, &[negative_zero, int(16)], RunConfig::default())
                .unwrap(),
            vec![match version {
                Version::Lua51 => float(0.0),
                Version::Lua52 | Version::LuaJit21 | Version::LuaJit21BitOps => float(-0.0),
                Version::Lua53 | Version::Lua54 => int(0),
            }],
            "{version:?} negative zero"
        );
        let expected_signed = if version == Version::Lua51 {
            float(u64::MAX.wrapping_sub(254) as f64)
        } else if matches!(version, Version::Lua53 | Version::Lua54) {
            int(-255)
        } else {
            float(-255.0)
        };
        assert_eq!(
            e.run(tonumber, &[signed, int(16)], RunConfig::default())
                .unwrap(),
            vec![expected_signed],
            "{version:?}"
        );
        assert_eq!(
            e.run(tonumber, &[prefixed, int(16)], RunConfig::default())
                .unwrap(),
            vec![if version == Version::Lua51 || version.is_luajit() {
                float(16.0)
            } else {
                0
            }],
            "{version:?}"
        );
        assert_eq!(
            e.run(tonumber, &[binary, int(2)], RunConfig::default())
                .unwrap(),
            vec![if version == Version::Lua51 || version.is_luajit() {
                float(2.0)
            } else {
                0
            }],
            "{version:?}"
        );
        assert_eq!(
            e.run(tonumber, &[wide, int(16)], RunConfig::default())
                .unwrap(),
            vec![if matches!(version, Version::Lua53 | Version::Lua54) {
                int(-1)
            } else {
                float(u64::MAX as f64)
            }],
            "{version:?} base overflow"
        );
        assert_eq!(
            e.run(tonumber, &[negative_wide, int(16)], RunConfig::default())
                .unwrap(),
            vec![match version {
                Version::Lua51 => float(u64::MAX as f64),
                Version::Lua52 => float(-(u64::MAX as f64 * 16.0)),
                Version::Lua53 | Version::Lua54 => int(1),
                Version::LuaJit21 | Version::LuaJit21BitOps => float(-(u64::MAX as f64)),
            }],
            "{version:?} negative base overflow"
        );
        let caught = e
            .run(pcall, &[tonumber, hex, int(1)], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE, "{version:?}");
        assert!(e
            .runtime
            .heap
            .string(caught[1])
            .unwrap()
            .ends_with(b"(base out of range)"));
        if matches!(version, Version::Lua53 | Version::Lua54) {
            let caught = e
                .run(
                    pcall,
                    &[tonumber, float(255.0), int(16)],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(caught[0], FALSE_VALUE);
            assert!(e
                .runtime
                .heap
                .string(caught[1])
                .unwrap()
                .ends_with(b"(string expected)"));
        }
        if let Some(cdata) = cdata {
            e.inner.fp_requests.clear();
            assert_eq!(
                e.run(tonumber, &[cdata], RunConfig::default()).unwrap(),
                vec![float(42.0)],
                "{version:?}"
            );
            assert!(matches!(
                e.inner.fp_requests.as_slice(),
                [FloatingPointRequest::FromInteger {
                    to_bits: 64,
                    signed: true,
                    ..
                }]
            ));
            let unsigned = unsigned_cdata.unwrap();
            assert_eq!(
                e.run(tonumber, &[unsigned], RunConfig::default()).unwrap(),
                vec![float(u64::MAX as f64)],
                "{version:?} unsigned cdata"
            );
            assert!(matches!(
                e.inner.fp_requests.last(),
                Some(FloatingPointRequest::FromInteger {
                    to_bits: 64,
                    signed: false,
                    ..
                })
            ));
            e.luajit_dualnum = true;
            assert_eq!(
                e.run(tonumber, &[cdata], RunConfig::default()).unwrap(),
                vec![float(42.0)],
                "{version:?} dual-number cdata remains binary64"
            );
            e.inner.fp_requests.clear();
            assert_eq!(
                e.run(tonumber, &[hex, int(16)], RunConfig::default())
                    .unwrap(),
                vec![int(255)],
                "{version:?} dual-number base result"
            );
            assert!(e.inner.fp_requests.is_empty());
            for (text, expected, uses_fp) in [
                (b"7fffffff".as_slice(), int(i32::MAX.into()), false),
                (b"80000000".as_slice(), float(2147483648.0), true),
                (b"-80000000".as_slice(), int(i32::MIN.into()), false),
                (b"-80000001".as_slice(), float(-2147483649.0), true),
                (b"-0".as_slice(), int(0), false),
            ] {
                let value = e.runtime.heap.intern(text).unwrap();
                e.inner.fp_requests.clear();
                assert_eq!(
                    e.run(tonumber, &[value, int(16)], RunConfig::default())
                        .unwrap(),
                    vec![expected],
                    "{version:?} {text:?}"
                );
                assert_eq!(e.inner.fp_requests.len(), usize::from(uses_fp));
            }
        }
    }
}

#[test]
fn legacy_binary32_tonumber_rounds_default_and_base_results_through_target_fp() {
    for version in [Version::Lua51, Version::Lua52] {
        let mut bytes = super::integral::chunk(version, 4, Code::Move);
        bytes[11] = 0; // binary32 Lua_Number rather than integral Lua_Number
        let module = LuaModule::parse(&bytes).unwrap();
        assert_eq!(module.header().number_size, 4);
        assert!(!module.header().integral_numbers);
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let decimal = runtime.heap.intern(b"16777217").unwrap();
        let hex = runtime.heap.intern(b"1000001").unwrap();
        let long_decimal = runtime.heap.intern(b"103761641487").unwrap();
        let wide = runtime.heap.intern(b"ffffffffffffffff").unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let tonumber = e.register_tonumber().unwrap();
        assert_eq!(
            e.run(tonumber, &[int(16_777_217)], RunConfig::default())
                .unwrap(),
            vec![float(16_777_216.0)]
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
        for args in [vec![decimal], vec![hex, int(16)]] {
            assert_eq!(
                e.run(tonumber, &args, RunConfig::default()).unwrap(),
                vec![float(16777216.0)],
                "{version:?} {args:?}"
            );
        }
        assert_eq!(
            e.run(tonumber, &[float(1.00000005)], RunConfig::default())
                .unwrap(),
            vec![float(1.0)],
            "{version:?} direct number"
        );
        assert_eq!(
            e.run(tonumber, &[long_decimal, int(10)], RunConfig::default())
                .unwrap(),
            vec![if version == Version::Lua52 {
                float(103_761_633_280.0)
            } else {
                float(103_761_641_472.0)
            }],
            "{version:?} per-digit binary32 rounding"
        );
        if version == Version::Lua51 {
            e.inner.fp_requests.clear();
            assert_eq!(
                e.run(tonumber, &[wide, int(16)], RunConfig::default())
                    .unwrap(),
                vec![float(18_446_744_073_709_551_616.0)]
            );
            assert!(matches!(
                e.inner.fp_requests.as_slice(),
                [
                    FloatingPointRequest::FromInteger {
                        to_bits: 32,
                        signed: false,
                        ..
                    },
                    FloatingPointRequest::Convert {
                        from_bits: 32,
                        to_bits: 64,
                        ..
                    }
                ]
            ));
        }
    }
}

#[test]
fn explicit_base_tonumber_propagates_target_fp_refusal() {
    for source in [NUMBERS[0], NUMBERS[1], NUMBERS[4]] {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let tonumber = e.register_tonumber().unwrap();
        let value = e.runtime.heap.intern(b"ff").unwrap();
        e.inner.reject_fp_at = Some(1);
        assert!(
            matches!(
                e.run(tonumber, &[value, int(16)], RunConfig::default()),
                Err(EnvironmentError::Unsupported {
                    surface: "test FP",
                    ..
                })
            ),
            "{version:?}"
        );
        assert_eq!(e.inner.fp_requests.len(), 1, "{version:?}");
    }
}

#[test]
fn lua52_explicit_base_converts_each_radix_and_digit_through_target_fp() {
    for bits in [32, 64] {
        let source = if bits == 32 {
            let mut source = super::integral::chunk(Version::Lua52, 4, Code::Move);
            source[11] = 0;
            source
        } else {
            NUMBERS[1].to_vec()
        };
        let module = LuaModule::parse(&source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let value = runtime.heap.intern(b"1f").unwrap();
        let invalid = runtime.heap.intern(b"g").unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let tonumber = e.register_tonumber().unwrap();
        assert_eq!(
            e.run(tonumber, &[value, int(16)], RunConfig::default())
                .unwrap(),
            vec![float(31.0)]
        );
        let requests = &e.inner.fp_requests;
        assert_eq!(requests.len(), 8 + usize::from(bits == 32));
        for (offset, digit) in [(0, 1), (4, 15)] {
            assert!(matches!(
                &requests[offset],
                FloatingPointRequest::FromInteger {
                    value,
                    to_bits,
                    signed: true,
                    ..
                } if value.low_u64() == 16 && *to_bits == bits
            ));
            assert!(
                matches!(&requests[offset + 1], FloatingPointRequest::Binary { op: architectura_core::FpOp::Mul, bits: width, .. } if *width == bits)
            );
            assert!(matches!(
                &requests[offset + 2],
                FloatingPointRequest::FromInteger {
                    value,
                    to_bits,
                    signed: true,
                    ..
                } if value.low_u64() == digit && *to_bits == bits
            ));
            assert!(
                matches!(&requests[offset + 3], FloatingPointRequest::Binary { op: architectura_core::FpOp::Add, bits: width, .. } if *width == bits)
            );
        }
        e.inner.fp_requests.clear();
        assert_eq!(
            e.run(tonumber, &[invalid, int(16)], RunConfig::default())
                .unwrap(),
            vec![0]
        );
        assert!(e.inner.fp_requests.is_empty());

        for stage in 1..=4 {
            e.inner.fp_requests.clear();
            e.inner.reject_fp_at = Some(e.inner.fp_calls + stage);
            let single = e.runtime.heap.intern(b"f").unwrap();
            assert!(matches!(
                e.run(tonumber, &[single, int(16)], RunConfig::default()),
                Err(EnvironmentError::Unsupported {
                    surface: "test FP",
                    ..
                })
            ));
            assert_eq!(e.inner.fp_requests.len(), stage);
            e.inner.reject_fp_at = None;
        }
    }
}

fn target_explicit_base(input: BaseNumberInput<'_>) -> Result<Option<u128>, EnvironmentError> {
    assert_eq!(input.text, b"override");
    assert_eq!(input.base, 16);
    assert!(matches!(input.integer_size, 4 | 8));
    let n = i64::from(input.number_size);
    Ok(Some(
        if matches!(input.version, Version::Lua53 | Version::Lua54)
            || input.version.is_luajit() && input.luajit_dualnum
        {
            int(n)
        } else {
            float(n as f64)
        },
    ))
}

fn invalid_explicit_base(_: BaseNumberInput<'_>) -> Result<Option<u128>, EnvironmentError> {
    Ok(Some(TRUE_VALUE))
}

fn integral_explicit_base(_: BaseNumberInput<'_>) -> Result<Option<u128>, EnvironmentError> {
    panic!("integral Lua numbers use their separate explicit-base binding")
}

#[test]
fn target_explicit_base_parser_receives_layout_and_owns_numeric_result() {
    let mut sources: Vec<Vec<u8>> = NUMBERS.iter().map(|source| source.to_vec()).collect();
    for version in [Version::Lua51, Version::Lua52] {
        let mut source = super::integral::chunk(version, 4, Code::Move);
        source[11] = 0;
        sources.push(source);
    }
    for version in [Version::Lua53, Version::Lua54] {
        sources.push(super::modern_binary32::chunk(version, 4, &[]));
    }
    for source in &sources {
        let module = LuaModule::parse(source).unwrap();
        let header = module.header();
        let version = header.version;
        let number_size = header.number_size;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let tonumber = e.register_tonumber().unwrap();
        let text = e.runtime.heap.intern(b"override").unwrap();
        e.base_number = Some(target_explicit_base);
        assert_eq!(
            e.run(tonumber, &[text, int(16)], RunConfig::default())
                .unwrap(),
            vec![if matches!(version, Version::Lua53 | Version::Lua54) {
                int(i64::from(number_size))
            } else {
                float(f64::from(number_size))
            }],
            "{version:?} {number_size}"
        );
        assert!(e.inner.fp_requests.is_empty());
        e.base_number = Some(invalid_explicit_base);
        assert!(matches!(
            e.run(tonumber, &[text, int(16)], RunConfig::default()),
            Err(EnvironmentError::Failure {
                surface: "Lua tonumber",
                ..
            })
        ));
        e.base_number = Some(|_| Ok(None));
        assert_eq!(
            e.run(tonumber, &[text, int(16)], RunConfig::default())
                .unwrap(),
            vec![0]
        );
        e.base_number = Some(|_| Err(EnvironmentError::unsupported("target base", "refused")));
        assert!(matches!(
            e.run(tonumber, &[text, int(16)], RunConfig::default()),
            Err(EnvironmentError::Unsupported {
                surface: "target base",
                ..
            })
        ));
        if version.is_luajit() {
            e.base_number = Some(|_| Ok(Some(int(7))));
            assert!(e
                .run(tonumber, &[text, int(16)], RunConfig::default())
                .is_err());
            e.luajit_dualnum = true;
            e.base_number = Some(|_| Ok(Some(int(i64::MAX))));
            assert!(e
                .run(tonumber, &[text, int(16)], RunConfig::default())
                .is_err());
            e.base_number = Some(target_explicit_base);
            assert_eq!(
                e.run(tonumber, &[text, int(16)], RunConfig::default())
                    .unwrap(),
                vec![int(i64::from(number_size))]
            );
        }
        if matches!(version, Version::Lua53 | Version::Lua54) {
            e.base_number = Some(|_| Ok(Some(float(7.0))));
            assert!(e
                .run(tonumber, &[text, int(16)], RunConfig::default())
                .is_err());
            if e.runtime.module().header().integer_size == 4 {
                e.base_number = Some(|_| Ok(Some(int(i64::MAX))));
                assert!(e
                    .run(tonumber, &[text, int(16)], RunConfig::default())
                    .is_err());
            }
        } else if matches!(version, Version::Lua51 | Version::Lua52) {
            e.base_number = Some(|_| Ok(Some(int(7))));
            assert!(e
                .run(tonumber, &[text, int(16)], RunConfig::default())
                .is_err());
        }
    }
    let source = super::integral::chunk(Version::Lua51, 4, Code::Move);
    let module = LuaModule::parse(&source).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let tonumber = e.register_tonumber().unwrap();
    let text = e.runtime.heap.intern(b"7").unwrap();
    e.base_number = Some(integral_explicit_base);
    assert_eq!(
        e.run(tonumber, &[text, int(16)], RunConfig::default())
            .unwrap(),
        vec![int(7)]
    );
}

fn integral_tonumber_text(
    _version: Version,
    _width: u8,
    source: &[u8],
) -> Result<Option<i64>, EnvironmentError> {
    Ok(std::str::from_utf8(source)
        .ok()
        .and_then(|source| source.trim().parse().ok()))
}

fn integral_tonumber_base(
    version: Version,
    width: u8,
    source: &[u8],
    base: u32,
) -> Result<Option<i64>, EnvironmentError> {
    assert_eq!(base, 16);
    match (version, width, source) {
        (Version::Lua51, _, b"-ff") => Ok(Some(-255)),
        (_, 4, b"80000000") => Ok(Some(i32::MIN.into())),
        (_, 8, b"8000000000000000") => Ok(Some(i64::MIN)),
        _ => Err(EnvironmentError::failure(
            "test integral tonumber",
            "unexpected target conversion",
        )),
    }
}

fn integral_tonumber_bad_base(
    _version: Version,
    _width: u8,
    _source: &[u8],
    _base: u32,
) -> Result<Option<i64>, EnvironmentError> {
    Ok(Some(i64::MAX))
}

fn integral_tonumber_format(
    _version: Version,
    _width: u8,
    number: i64,
) -> Result<Vec<u8>, EnvironmentError> {
    Ok(number.to_string().into_bytes())
}

#[test]
fn integral_tonumber_uses_width_scanner_and_target_base_policy() {
    for version in [Version::Lua51, Version::Lua52] {
        for width in [4, 8] {
            let bytes = super::integral::chunk(version, width, Code::Move);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let decimal = runtime.heap.intern(b" 42 ").unwrap();
            let hex = runtime.heap.intern(b"ff").unwrap();
            let signed = runtime.heap.intern(b"-ff").unwrap();
            let invalid = runtime.heap.intern(b"ffz").unwrap();
            let nul = runtime.heap.intern(b"ff\0tail").unwrap();
            let overflow = runtime
                .heap
                .intern(if width == 4 {
                    b"80000000".as_slice()
                } else {
                    b"8000000000000000".as_slice()
                })
                .unwrap();
            let base_text = runtime.heap.intern(b"16").unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let tonumber = e.register_tonumber().unwrap();
            let pcall = e.register_pcall().unwrap();
            let run = |e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, args: &[u128]| {
                e.run(tonumber, args, RunConfig::default()).unwrap()
            };
            assert_eq!(run(&mut e, &[int(42)]), vec![int(42)]);
            assert_eq!(run(&mut e, &[0]), vec![0]);
            assert_eq!(run(&mut e, &[invalid, int(16)]), vec![0]);
            assert_eq!(run(&mut e, &[hex, int(16)]), vec![int(255)]);
            assert_eq!(
                run(&mut e, &[nul, int(16)]),
                vec![if version == Version::Lua51 {
                    int(255)
                } else {
                    0
                }]
            );
            assert!(e
                .run(tonumber, &[int(255), int(16)], RunConfig::default())
                .is_err());
            assert!(e
                .run(tonumber, &[hex, base_text], RunConfig::default())
                .is_err());
            assert!(e.run(tonumber, &[decimal], RunConfig::default()).is_err());
            e.integral_string_number = Some(integral_tonumber_text);
            assert_eq!(run(&mut e, &[decimal]), vec![int(42)]);
            assert_eq!(run(&mut e, &[invalid]), vec![0]);
            assert_eq!(run(&mut e, &[decimal, 0]), vec![int(42)]);
            assert_eq!(run(&mut e, &[decimal, int(10)]), vec![int(42)]);
            assert_eq!(run(&mut e, &[hex, base_text]), vec![int(255)]);
            assert!(e
                .run(tonumber, &[overflow, int(16)], RunConfig::default())
                .is_err());
            if version == Version::Lua51 {
                assert!(e
                    .run(tonumber, &[signed, int(16)], RunConfig::default())
                    .is_err());
            } else {
                assert_eq!(run(&mut e, &[signed, int(16)]), vec![int(-255)]);
            }
            e.integral_base_number = Some(integral_tonumber_base);
            assert_eq!(
                run(&mut e, &[overflow, int(16)]),
                vec![int(if width == 4 {
                    i64::from(i32::MIN)
                } else {
                    i64::MIN
                })]
            );
            assert_eq!(run(&mut e, &[signed, int(16)]), vec![int(-255)]);
            e.integral_number_string = Some(integral_tonumber_format);
            assert_eq!(run(&mut e, &[int(255), int(16)]), vec![int(597)]);
            if width == 4 {
                assert!(e
                    .run(tonumber, &[int(i64::MAX)], RunConfig::default())
                    .is_err());
            }
            let caught = e
                .run(pcall, &[tonumber, hex, int(1)], RunConfig::default())
                .unwrap();
            assert_eq!(caught[0], FALSE_VALUE);
            e.integral_base_number = Some(integral_tonumber_bad_base);
            if width == 4 {
                assert!(e
                    .run(tonumber, &[overflow, int(16)], RunConfig::default())
                    .is_err());
            }
        }
    }
}

#[test]
fn registered_legacy_unpack_preserves_raw_holes_ranges_and_result_limits() {
    let mut sources = vec![NUMBERS[0].to_vec()];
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
        let metatable = runtime.heap.new_table().unwrap();
        let index = runtime.heap.intern(b"__index").unwrap();
        runtime.heap.raw_set(table, float(1.0), TRUE_VALUE).unwrap();
        runtime
            .heap
            .raw_set(table, float(3.0), FALSE_VALUE)
            .unwrap();
        runtime.heap.raw_set(metatable, index, TRUE_VALUE).unwrap();
        runtime.heap.set_metatable(table, metatable).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let unpack = e.register_unpack().unwrap();
        let pcall = e.register_pcall().unwrap();
        assert_eq!(
            e.run(unpack, &[table, int(1), int(3)], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, 0, FALSE_VALUE],
            "{version:?}"
        );
        assert_eq!(
            e.run(unpack, &[table, int(2), int(1)], RunConfig::default())
                .unwrap(),
            Vec::<u128>::new(),
            "{version:?}"
        );
        e.table_border = Some(Box::new(|_, _| Ok(3)));
        assert_eq!(
            e.run(unpack, &[table], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE, 0, FALSE_VALUE],
            "{version:?}"
        );
        let caught = e
            .run(
                pcall,
                &[unpack, table, int(1), int(5000)],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE, "{version:?}");
        assert!(e
            .runtime
            .heap
            .string(caught[1])
            .unwrap()
            .ends_with(b"too many results to unpack"));
    }
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e.register_unpack().is_err());
    }
}

fn table_unpack_index<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    let marker = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(108))
        .unwrap();
    Ok(vec![marker])
}

fn table_unpack_length<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args, &[args[0], args[0]]);
    Ok(vec![
        if e.runtime.module().header().version == Version::Lua52 {
            float(3.0)
        } else {
            int(3)
        },
    ])
}

#[test]
fn luajit_52_table_pack_unpack_share_base_alias_and_preserve_holes() {
    for source in [
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let b = runtime.heap.intern(b"b").unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        assert!(e.register_table_pack().is_err());
        assert!(e.register_table_unpack().is_err());
        e.luajit_table52 = true;
        let base_unpack = e.register_unpack().unwrap();
        let table_unpack = e.register_table_unpack().unwrap();
        assert_eq!(base_unpack, table_unpack);
        assert_eq!(e.register_unpack().unwrap(), base_unpack);
        let pack = e.register_table_pack().unwrap();
        let slots_before = e.runtime.heap.table_slot_count();
        let table = e.run(pack, &[a, 0, b], RunConfig::default()).unwrap()[0];
        assert_eq!(e.runtime.heap.table_slot_count(), slots_before + 6);
        let name = e.runtime.heap.intern(b"n").unwrap();
        let count = e.runtime.heap.raw_get(table, name).unwrap();
        assert!(count == int(3) || count == float(3.0));
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), a);
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), 0);
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), b);
        assert_eq!(
            e.run(table_unpack, &[table, int(1), int(3)], RunConfig::default())
                .unwrap(),
            vec![a, 0, b]
        );
        assert_eq!(e.register_table_unpack().unwrap(), base_unpack);
        e.collect_garbage(&[]).unwrap();
        let refreshed = e.register_table_unpack().unwrap();
        assert_eq!(e.register_unpack().unwrap(), refreshed);
        assert!(e.runtime.heap.validate(refreshed).is_ok());
    }
}

#[test]
fn luajit_table_new_clear_preserve_capacity_and_metatable() {
    for source in [
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let new = e.register_table_new().unwrap();
        let clear = e.register_table_clear().unwrap();
        let before_slots = e.runtime.heap.table_slot_count();
        let before_entries = e.runtime.heap.table_entry_count();
        let table = e.run(new, &[int(3), int(3)], RunConfig::default()).unwrap()[0];
        assert_eq!(e.runtime.heap.table_slot_count(), before_slots + 8);
        assert_eq!(e.runtime.heap.table_entry_count(), before_entries);
        let metatable = e.runtime.heap.new_table().unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        let a = e.runtime.heap.intern(b"a").unwrap();
        let b = e.runtime.heap.intern(b"b").unwrap();
        let name = e.runtime.heap.intern(b"name").unwrap();
        for (key, value) in [(int(1), a), (int(2), b), (name, a)] {
            e.runtime.heap.raw_set(table, key, value).unwrap();
        }
        assert_eq!(e.runtime.heap.table_slot_count(), before_slots + 8);
        assert_eq!(e.runtime.heap.table_entry_count(), before_entries + 3);
        assert!(e
            .run(clear, &[table], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(e.runtime.heap.table_slot_count(), before_slots + 8);
        assert_eq!(e.runtime.heap.table_entry_count(), before_entries);
        assert_eq!(e.runtime.heap.metatable(table).unwrap(), metatable);
        for key in [int(1), int(2), name] {
            assert_eq!(e.runtime.heap.raw_get(table, key).unwrap(), 0);
        }
        e.runtime.heap.raw_set(table, int(7), a).unwrap();
        assert_eq!(e.runtime.heap.table_slot_count(), before_slots + 8);
        assert_eq!(e.runtime.heap.raw_get(table, int(7)).unwrap(), a);
        e.runtime.heap.raw_set(table, int(7), 0).unwrap();
        assert!(e
            .run(clear, &[table], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(e.runtime.heap.raw_get(table, int(7)).unwrap(), 0);
        assert_eq!(
            e.runtime.heap.raw_next(table, int(7), None, 8, false),
            Err(RuntimeError::InvalidNextKey)
        );
        let pcall = e.register_pcall().unwrap();
        let caught = e
            .run(pcall, &[clear, FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        assert!(e
            .run(new, &[int(-2), int(0)], RunConfig::default())
            .is_err());
        let root = e.runtime.heap.root(table).unwrap();
        e.collect_garbage(&[]).unwrap();
        assert_eq!(e.runtime.heap.table_slot_count(), before_slots + 8);
        e.runtime.heap.release_root(root).unwrap();
        e.collect_garbage(&[]).unwrap();
        assert_eq!(e.runtime.heap.table_slot_count(), before_slots);
    }
    for source in &NUMBERS[..4] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e.register_table_new().is_err());
        assert!(e.register_table_clear().is_err());
    }
}

#[test]
fn modern_table_pack_and_unpack_observe_holes_length_and_index_methods() {
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let marker = runtime.heap.intern(b"from __index").unwrap();
        runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        runtime.heap.raw_set(table, int(3), FALSE_VALUE).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let pack = e.register_table_pack().unwrap();
        let unpack = e.register_table_unpack().unwrap();
        let pcall = e.register_pcall().unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(108), marker)
            .unwrap();
        let index = e.runtime.heap.intern(b"__index").unwrap();
        let length = e.runtime.heap.intern(b"__len").unwrap();
        let index_method = e.register_native(table_unpack_index).unwrap();
        let length_method = e.register_native(table_unpack_length).unwrap();
        e.runtime
            .heap
            .raw_set(metatable, index, index_method)
            .unwrap();
        e.runtime
            .heap
            .raw_set(metatable, length, length_method)
            .unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        e.table_border = Some(Box::new(|_, _| Ok(1)));
        let expected = vec![
            TRUE_VALUE,
            if version == Version::Lua52 { 0 } else { marker },
            FALSE_VALUE,
        ];
        assert_eq!(
            e.run(unpack, &[table], RunConfig::default()).unwrap(),
            expected,
            "{version:?} default end follows __len"
        );
        if version == Version::Lua52 {
            assert!(e.run(unpack, &[FALSE_VALUE], RunConfig::default()).is_err());
        } else {
            e.runtime
                .heap
                .set_metatable(FALSE_VALUE, metatable)
                .unwrap();
            assert_eq!(
                e.run(unpack, &[FALSE_VALUE], RunConfig::default()).unwrap(),
                vec![marker, marker, marker],
                "{version:?} indexable non-table"
            );
            e.runtime.heap.set_metatable(FALSE_VALUE, 0).unwrap();
        }
        assert_eq!(
            e.run(unpack, &[table, int(2), int(3)], RunConfig::default())
                .unwrap(),
            expected[1..].to_vec(),
            "{version:?} explicit range"
        );
        assert!(e
            .run(unpack, &[table, int(3), int(2)], RunConfig::default())
            .unwrap()
            .is_empty());
        let packed = e
            .run(pack, &[TRUE_VALUE, 0, FALSE_VALUE], RunConfig::default())
            .unwrap()[0];
        let count = if version == Version::Lua52 {
            float(3.0)
        } else {
            int(3)
        };
        let n = e.runtime.heap.intern(b"n").unwrap();
        assert_eq!(e.runtime.heap.raw_get(packed, n).unwrap(), count);
        assert_eq!(e.runtime.heap.raw_get(packed, int(1)).unwrap(), TRUE_VALUE);
        assert_eq!(e.runtime.heap.raw_get(packed, int(2)).unwrap(), 0);
        assert_eq!(e.runtime.heap.raw_get(packed, int(3)).unwrap(), FALSE_VALUE);
        assert_eq!(
            e.run(unpack, &[packed, int(1), int(3)], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, 0, FALSE_VALUE]
        );
        let empty = e.run(pack, &[], RunConfig::default()).unwrap()[0];
        let zero = if version == Version::Lua52 {
            float(0.0)
        } else {
            int(0)
        };
        assert_eq!(e.runtime.heap.raw_get(empty, n).unwrap(), zero);
        let caught = e
            .run(
                pcall,
                &[unpack, table, int(1), int(5000)],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        assert!(e
            .runtime
            .heap
            .string(caught[1])
            .unwrap()
            .ends_with(b"too many results to unpack"));
    }
    for source in [NUMBERS[0], &jit_numbers(false, false)[..]] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e.register_table_pack().is_err());
        assert!(e.register_table_unpack().is_err());
    }
}

#[test]
fn modern_table_insert_remove_concat_preserve_order_and_errors() {
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let b = runtime.heap.intern(b"b").unwrap();
        let c = runtime.heap.intern(b"c").unwrap();
        let d = runtime.heap.intern(b"d").unwrap();
        let x = runtime.heap.intern(b"x").unwrap();
        let separator = runtime.heap.intern(b":").unwrap();
        let binary_separator = runtime.heap.intern(b"\0:").unwrap();
        runtime.heap.raw_set(table, int(1), a).unwrap();
        runtime.heap.raw_set(table, int(2), b).unwrap();
        runtime.heap.raw_set(table, int(3), c).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let insert = e.register_table_insert().unwrap();
        let remove = e.register_table_remove().unwrap();
        let concat = e.register_table_concat().unwrap();
        let pcall = e.register_pcall().unwrap();
        assert!(e
            .run(insert, &[table, d], RunConfig::default())
            .unwrap()
            .is_empty());
        assert!(e
            .run(insert, &[table, int(2), x], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), a);
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), x);
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), b);
        assert_eq!(e.runtime.heap.raw_get(table, int(4)).unwrap(), c);
        assert_eq!(e.runtime.heap.raw_get(table, int(5)).unwrap(), d);
        assert_eq!(
            e.run(remove, &[table, int(3)], RunConfig::default())
                .unwrap(),
            vec![b]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), c);
        assert_eq!(e.runtime.heap.raw_get(table, int(4)).unwrap(), d);
        assert_eq!(e.runtime.heap.raw_get(table, int(5)).unwrap(), 0);
        assert_eq!(
            e.run(remove, &[table, int(5)], RunConfig::default())
                .unwrap(),
            vec![0]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(4)).unwrap(), d);
        let joined = e
            .run(concat, &[table, separator], RunConfig::default())
            .unwrap()[0];
        assert_eq!(e.runtime.heap.string(joined).unwrap(), b"a:x:c:d");
        e.runtime
            .heap
            .raw_set(
                table,
                int(2),
                if version == Version::Lua52 {
                    float(42.0)
                } else {
                    int(42)
                },
            )
            .unwrap();
        let joined = e
            .run(
                concat,
                &[table, binary_separator, int(1), int(3)],
                RunConfig::default(),
            )
            .unwrap()[0];
        assert_eq!(e.runtime.heap.string(joined).unwrap(), b"a\0:42\0:c");
        e.runtime.heap.raw_set(table, int(2), x).unwrap();
        let joined = e
            .run(
                concat,
                &[table, separator, int(3), int(2)],
                RunConfig::default(),
            )
            .unwrap()[0];
        assert_eq!(e.runtime.heap.string(joined).unwrap(), b"");
        let caught = e
            .run(pcall, &[insert, table, int(0), a], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        let caught = e
            .run(pcall, &[remove, table, int(99)], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        e.runtime.heap.raw_set(table, int(2), FALSE_VALUE).unwrap();
        let caught = e
            .run(pcall, &[concat, table, separator], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        assert!(e
            .runtime
            .heap
            .string(caught[1])
            .unwrap()
            .windows(b"invalid value (boolean) at index 2".len())
            .any(|window| window == b"invalid value (boolean) at index 2"));
        e.runtime.heap.raw_set(table, int(2), x).unwrap();
        assert_eq!(
            e.run(remove, &[table], RunConfig::default()).unwrap(),
            vec![d]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(4)).unwrap(), 0);
    }
}

#[test]
fn legacy_table_insert_remove_concat_use_raw_cells_and_legacy_bounds() {
    for source in [
        NUMBERS[0],
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let b = runtime.heap.intern(b"b").unwrap();
        let c = runtime.heap.intern(b"c").unwrap();
        let sep = runtime.heap.intern(b":").unwrap();
        runtime.heap.raw_set(table, int(1), a).unwrap();
        runtime.heap.raw_set(table, int(2), b).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let index = e.register_native(table_library_index).unwrap();
        let index_key = e.runtime.heap.intern(b"__index").unwrap();
        e.runtime.heap.raw_set(metatable, index_key, index).unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        let insert = e.register_table_insert().unwrap();
        let remove = e.register_table_remove().unwrap();
        let concat = e.register_table_concat().unwrap();
        let pcall = e.register_pcall().unwrap();

        assert!(e
            .run(insert, &[table, int(1), c], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), c);
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), a);
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), b);
        let joined = e.run(concat, &[table, sep], RunConfig::default()).unwrap()[0];
        assert_eq!(e.runtime.heap.string(joined).unwrap(), b"c:a:b");
        assert_eq!(
            e.run(remove, &[table, int(2)], RunConfig::default())
                .unwrap(),
            vec![a]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), b);
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), 0);

        assert!(e
            .run(remove, &[table, int(99)], RunConfig::default())
            .unwrap()
            .is_empty());
        assert!(e
            .run(remove, &[table, int(0)], RunConfig::default())
            .unwrap()
            .is_empty());
        assert!(e
            .run(insert, &[table, int(5), a], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(e.runtime.heap.raw_get(table, int(5)).unwrap(), a);
        assert!(e
            .run(insert, &[table, int(0), a], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(e.runtime.heap.raw_get(table, int(0)).unwrap(), a);
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), 0);
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), c);

        let caught = e
            .run(
                pcall,
                &[concat, table, sep, int(1), int(5)],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        let caught = e
            .run(pcall, &[insert, FALSE_VALUE, a], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
    }
}

fn table_library_index<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(vec![e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(910))
        .unwrap()])
}

fn table_library_newindex<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), int(911), args[1])
        .unwrap();
    Ok(Vec::new())
}

#[test]
fn luajit_table_remove_uses_indexed_reads_and_writes() {
    for source in [
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let c = runtime.heap.intern(b"c").unwrap();
        let marker = runtime.heap.intern(b"missing").unwrap();
        runtime.heap.raw_set(table, int(1), a).unwrap();
        runtime.heap.raw_set(table, int(3), c).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let index = e.register_native(table_library_index).unwrap();
        let newindex = e.register_native(table_library_newindex).unwrap();
        for (name, method) in [(b"__index".as_slice(), index), (b"__newindex", newindex)] {
            let key = e.runtime.heap.intern(name).unwrap();
            e.runtime.heap.raw_set(metatable, key, method).unwrap();
        }
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(910), marker)
            .unwrap();
        e.table_border = Some(Box::new(|_, _| Ok(3)));
        let foreachi = e.register_table_foreachi().unwrap();
        let visit = e.register_native(table_legacy_visit_until_second).unwrap();
        assert_eq!(
            e.run(foreachi, &[table, visit], RunConfig::default())
                .unwrap(),
            vec![FALSE_VALUE]
        );
        let remove = e.register_table_remove().unwrap();
        assert_eq!(
            e.run(remove, &[table, int(1)], RunConfig::default())
                .unwrap(),
            vec![a]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), marker);
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), 0);
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), 0);
        let key = e
            .runtime
            .heap
            .raw_get(e.runtime.globals(), int(911))
            .unwrap();
        assert!(key == int(2) || key == float(2.0));
    }
}

fn table_library_len<E: architectura::reference::ReferenceEnvironment>(
    _e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(vec![int(2)])
}

fn table_boundary_len<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let length = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(990))
        .unwrap();
    Ok(vec![length])
}

#[test]
fn lua54_table_insert_remove_follow_integer_width_and_unsigned_bounds() {
    let wide = NUMBERS[3].to_vec();
    let narrow = super::modern_binary32::chunk(
        Version::Lua54,
        4,
        &super::arithmetic::program(Version::Lua54, 6),
    );
    for source in [wide, narrow] {
        let module = LuaModule::parse(&source).unwrap();
        let maximum = if module.header().integer_size == 4 {
            i64::from(i32::MAX)
        } else {
            i64::MAX
        };
        let minimum = -maximum - 1;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let len_key = runtime.heap.intern(b"__len").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let len = e.register_native(table_boundary_len).unwrap();
        e.runtime.heap.raw_set(metatable, len_key, len).unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        let insert = e.register_table_insert().unwrap();
        let remove = e.register_table_remove().unwrap();
        let set_length = |e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, length| {
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), int(990), int(length))
                .unwrap();
        };

        set_length(&mut e, maximum);
        e.run(insert, &[table, TRUE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(
            e.runtime.heap.raw_get(table, int(minimum)).unwrap(),
            TRUE_VALUE
        );
        e.run(insert, &[table, int(1), FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), FALSE_VALUE);
        assert!(e
            .run(insert, &[table, int(0), TRUE_VALUE], RunConfig::default())
            .is_err());

        set_length(&mut e, -3);
        e.runtime.heap.raw_set(table, int(-3), TRUE_VALUE).unwrap();
        e.run(insert, &[table, int(-3), FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, int(-3)).unwrap(), FALSE_VALUE);
        assert_eq!(e.runtime.heap.raw_get(table, int(-2)).unwrap(), TRUE_VALUE);
        assert!(e
            .run(insert, &[table, int(-1), TRUE_VALUE], RunConfig::default())
            .is_err());

        set_length(&mut e, -1);
        e.runtime.heap.raw_set(table, int(0), TRUE_VALUE).unwrap();
        assert_eq!(
            e.run(remove, &[table, int(0)], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(0)).unwrap(), 0);
        e.runtime.heap.raw_set(table, int(1), TRUE_VALUE).unwrap();
        assert_eq!(
            e.run(remove, &[table, int(1)], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), 0);
    }
}

#[test]
fn luajit_52_table_length_functions_honor_table_len_method() {
    for source in [
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let b = runtime.heap.intern(b"b").unwrap();
        let c = runtime.heap.intern(b"c").unwrap();
        for (index, value) in [(1, a), (2, b), (3, c)] {
            runtime.heap.raw_set(table, int(index), value).unwrap();
        }
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let length = e.register_native(table_library_len).unwrap();
        let key = e.runtime.heap.intern(b"__len").unwrap();
        e.runtime.heap.raw_set(metatable, key, length).unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        e.luajit_len52 = true;
        let getn = e.register_table_getn().unwrap();
        let foreachi = e.register_table_foreachi().unwrap();
        let remove = e.register_table_remove().unwrap();
        let visit = e.register_native(table_legacy_visit_until_second).unwrap();
        assert_eq!(
            e.run(getn, &[table], RunConfig::default()).unwrap(),
            vec![int(2)]
        );
        assert_eq!(
            e.run(foreachi, &[table, visit], RunConfig::default())
                .unwrap(),
            vec![FALSE_VALUE]
        );
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(914))
                .unwrap(),
            int(2)
        );
        assert_eq!(
            e.run(remove, &[table], RunConfig::default()).unwrap(),
            vec![b]
        );
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), 0);
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), c);
    }
}

#[test]
fn modern_table_methods_accept_indexable_non_tables() {
    for source in &NUMBERS[2..4] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let marker = runtime.heap.intern(b"m").unwrap();
        let separator = runtime.heap.intern(b":").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let index = e.register_native(table_library_index).unwrap();
        let newindex = e.register_native(table_library_newindex).unwrap();
        let length = e.register_native(table_library_len).unwrap();
        for (name, method) in [
            (b"__index".as_slice(), index),
            (b"__newindex", newindex),
            (b"__len", length),
        ] {
            let key = e.runtime.heap.intern(name).unwrap();
            e.runtime.heap.raw_set(metatable, key, method).unwrap();
        }
        e.runtime
            .heap
            .set_metatable(FALSE_VALUE, metatable)
            .unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(910), marker)
            .unwrap();
        let insert = e.register_table_insert().unwrap();
        let remove = e.register_table_remove().unwrap();
        let concat = e.register_table_concat().unwrap();
        let joined = e
            .run(concat, &[FALSE_VALUE, separator], RunConfig::default())
            .unwrap()[0];
        assert_eq!(e.runtime.heap.string(joined).unwrap(), b"m:m");
        e.run(insert, &[FALSE_VALUE, marker], RunConfig::default())
            .unwrap();
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(911))
                .unwrap(),
            int(3)
        );
        assert_eq!(
            e.run(remove, &[FALSE_VALUE], RunConfig::default()).unwrap(),
            vec![marker]
        );
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(911))
                .unwrap(),
            int(2)
        );
    }
}

fn table_move_refusing_newindex(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    if args[1] == int(2) {
        return Err(EnvironmentError::failure(
            "test table.move",
            "write refused",
        ));
    }
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), int(911), args[1])
        .unwrap();
    Ok(Vec::new())
}

#[test]
fn modern_table_move_handles_overlap_targets_methods_and_guards() {
    for source in &NUMBERS[2..4] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let other = runtime.heap.new_table().unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let b = runtime.heap.intern(b"b").unwrap();
        let c = runtime.heap.intern(b"c").unwrap();
        let d = runtime.heap.intern(b"d").unwrap();
        for (index, value) in [(1, a), (2, b), (3, c), (4, d)] {
            runtime.heap.raw_set(table, int(index), value).unwrap();
        }
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let mov = e.register_table_move().unwrap();
        let pcall = e.register_pcall().unwrap();
        assert_eq!(
            e.run(mov, &[table, int(1), int(3), int(2)], RunConfig::default())
                .unwrap(),
            vec![table]
        );
        for (index, value) in [(1, a), (2, a), (3, b), (4, c)] {
            assert_eq!(e.runtime.heap.raw_get(table, int(index)).unwrap(), value);
        }
        assert_eq!(
            e.run(mov, &[table, int(2), int(4), int(1)], RunConfig::default())
                .unwrap(),
            vec![table]
        );
        for (index, value) in [(1, a), (2, b), (3, c), (4, c)] {
            assert_eq!(e.runtime.heap.raw_get(table, int(index)).unwrap(), value);
        }
        assert_eq!(
            e.run(
                mov,
                &[table, int(1), int(3), int(4), other],
                RunConfig::default(),
            )
            .unwrap(),
            vec![other]
        );
        for (index, value) in [(4, a), (5, b), (6, c)] {
            assert_eq!(e.runtime.heap.raw_get(other, int(index)).unwrap(), value);
        }
        e.runtime.heap.raw_set(table, int(2), 0).unwrap();
        e.runtime.heap.raw_set(other, int(11), b).unwrap();
        assert_eq!(
            e.run(
                mov,
                &[table, int(1), int(3), int(10), other],
                RunConfig::default(),
            )
            .unwrap(),
            vec![other]
        );
        assert_eq!(e.runtime.heap.raw_get(other, int(10)).unwrap(), a);
        assert_eq!(e.runtime.heap.raw_get(other, int(11)).unwrap(), 0);
        assert_eq!(e.runtime.heap.raw_get(other, int(12)).unwrap(), c);
        e.runtime.heap.raw_set(table, int(2), b).unwrap();
        assert_eq!(
            e.run(
                mov,
                &[table, int(3), int(2), int(1), other],
                RunConfig::default(),
            )
            .unwrap(),
            vec![other]
        );
        assert_eq!(e.runtime.heap.raw_get(other, int(1)).unwrap(), 0);
        for (first, last, target) in [(i64::MIN, 0, 1), (1, 2, i64::MAX)] {
            let caught = e
                .run(
                    pcall,
                    &[mov, table, int(first), int(last), int(target)],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(caught[0], FALSE_VALUE);
        }
        let index = e.register_native(table_library_index).unwrap();
        let newindex = e.register_native(table_move_refusing_newindex).unwrap();
        for (name, method) in [(b"__index".as_slice(), index), (b"__newindex", newindex)] {
            let key = e.runtime.heap.intern(name).unwrap();
            e.runtime.heap.raw_set(metatable, key, method).unwrap();
        }
        e.runtime
            .heap
            .set_metatable(FALSE_VALUE, metatable)
            .unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(910), a)
            .unwrap();
        assert_eq!(
            e.run(
                mov,
                &[FALSE_VALUE, int(1), int(2), int(7), other],
                RunConfig::default(),
            )
            .unwrap(),
            vec![other]
        );
        assert_eq!(e.runtime.heap.raw_get(other, int(7)).unwrap(), a);
        assert_eq!(e.runtime.heap.raw_get(other, int(8)).unwrap(), a);
        let refused = e.run(
            mov,
            &[table, int(1), int(3), int(1), FALSE_VALUE],
            RunConfig::default(),
        );
        assert!(refused.is_err());
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(911))
                .unwrap(),
            int(1),
            "first target write remains committed"
        );
    }
    for source in [NUMBERS[0], NUMBERS[1]] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e.register_table_move().is_err());
    }
}

#[test]
fn luajit_table_move_handles_overlap_methods_and_wide_destination_keys() {
    for source in [
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        for dualnum in [false, true] {
            let module = LuaModule::parse(source).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let table = runtime.heap.new_table().unwrap();
            let other = runtime.heap.new_table().unwrap();
            let sparse = runtime.heap.new_table().unwrap();
            let metatable = runtime.heap.new_table().unwrap();
            let sink = runtime.heap.new_table().unwrap();
            let sink_metatable = runtime.heap.new_table().unwrap();
            let a = runtime.heap.intern(b"a").unwrap();
            let b = runtime.heap.intern(b"b").unwrap();
            let c = runtime.heap.intern(b"c").unwrap();
            let marker = runtime.heap.intern(b"missing").unwrap();
            for (index, value) in [(1, a), (2, b), (3, c)] {
                runtime.heap.raw_set(table, int(index), value).unwrap();
            }
            runtime.heap.raw_set(sparse, int(1), a).unwrap();
            runtime.heap.raw_set(sparse, int(3), c).unwrap();
            let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
            e.luajit_dualnum = dualnum;
            let mov = e.register_table_move().unwrap();
            let pcall = e.register_pcall().unwrap();
            assert_eq!(
                e.run(mov, &[table, int(1), int(3), int(2)], RunConfig::default())
                    .unwrap(),
                vec![table]
            );
            for (index, value) in [(1, a), (2, a), (3, b), (4, c)] {
                assert_eq!(e.runtime.heap.raw_get(table, int(index)).unwrap(), value);
            }
            assert_eq!(
                e.run(
                    mov,
                    &[table, int(2), int(4), int(1), other],
                    RunConfig::default()
                )
                .unwrap(),
                vec![other]
            );
            for (index, value) in [(1, a), (2, b), (3, c)] {
                assert_eq!(e.runtime.heap.raw_get(other, int(index)).unwrap(), value);
            }
            let index = e.register_native(table_library_index).unwrap();
            let key = e.runtime.heap.intern(b"__index").unwrap();
            e.runtime.heap.raw_set(metatable, key, index).unwrap();
            e.runtime.heap.set_metatable(sparse, metatable).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), int(910), marker)
                .unwrap();
            assert_eq!(
                e.run(
                    mov,
                    &[sparse, int(1), int(3), int(5), other],
                    RunConfig::default()
                )
                .unwrap(),
                vec![other]
            );
            assert_eq!(e.runtime.heap.raw_get(other, int(6)).unwrap(), marker);
            let newindex = e.register_native(table_library_newindex).unwrap();
            let key = e.runtime.heap.intern(b"__newindex").unwrap();
            e.runtime
                .heap
                .raw_set(sink_metatable, key, newindex)
                .unwrap();
            e.runtime.heap.set_metatable(sink, sink_metatable).unwrap();
            assert_eq!(
                e.run(
                    mov,
                    &[table, int(1), int(3), int(1), sink],
                    RunConfig::default()
                )
                .unwrap(),
                vec![sink]
            );
            assert_eq!(e.runtime.heap.raw_get(sink, int(1)).unwrap(), 0);
            let last_key = e
                .runtime
                .heap
                .raw_get(e.runtime.globals(), int(911))
                .unwrap();
            assert!(last_key == int(3) || last_key == float(3.0));
            let caught = e
                .run(
                    pcall,
                    &[mov, FALSE_VALUE, int(1), int(2), int(1)],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(caught[0], FALSE_VALUE);

            let edge = i64::from(i32::MAX);
            e.runtime.heap.raw_set(table, int(edge - 1), a).unwrap();
            e.runtime.heap.raw_set(table, int(edge), b).unwrap();
            assert_eq!(
                e.run(
                    mov,
                    &[table, int(edge - 1), int(edge), int(edge)],
                    RunConfig::default()
                )
                .unwrap(),
                vec![table]
            );
            assert_eq!(e.runtime.heap.raw_get(table, int(edge)).unwrap(), a);
            assert_eq!(
                e.runtime
                    .heap
                    .raw_get(table, float((edge + 1) as f64))
                    .unwrap(),
                b
            );
        }
    }
    for source in &NUMBERS[0..2] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e.register_table_move().is_err());
    }
}

#[test]
fn modern_narrow_table_move_checks_chunk_integer_width() {
    for version in [Version::Lua53, Version::Lua54] {
        let words = super::arithmetic::program(version, 6);
        let bytes = super::modern_binary32::chunk(version, 4, &words);
        let module = LuaModule::parse(&bytes).unwrap();
        assert_eq!(module.header().integer_size, 4);
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let mov = e.register_table_move().unwrap();
        let pcall = e.register_pcall().unwrap();
        for (first, last, target) in [(i64::from(i32::MIN), 0, 1), (1, 2, i64::from(i32::MAX))] {
            let caught = e
                .run(
                    pcall,
                    &[mov, table, int(first), int(last), int(target)],
                    RunConfig::default(),
                )
                .unwrap();
            assert_eq!(caught[0], FALSE_VALUE);
        }
        assert_eq!(
            e.run(mov, &[table, int(1), int(1), int(2)], RunConfig::default())
                .unwrap(),
            vec![table]
        );
    }
}

fn table_sort_reverse<E: architectura::reference::ReferenceEnvironment>(
    _e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let number = |value: u128| {
        if value >> 64 == 2 {
            value as u64 as i64 as f64
        } else {
            f64::from_bits(value as u64)
        }
    };
    Ok(vec![if number(args[0]) > number(args[1]) {
        TRUE_VALUE
    } else {
        FALSE_VALUE
    }])
}

fn table_sort_always_true<E: architectura::reference::ReferenceEnvironment>(
    _e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(vec![TRUE_VALUE])
}

fn table_sort_refuse_after_first<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let key = int(912);
    let count = e.runtime.heap.raw_get(e.runtime.globals(), key).unwrap();
    if count != 0 {
        return Err(EnvironmentError::failure(
            "test table.sort",
            "comparator refused",
        ));
    }
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, int(1))
        .unwrap();
    Ok(vec![if (args[0] as u64 as i64) < (args[1] as u64 as i64) {
        TRUE_VALUE
    } else {
        FALSE_VALUE
    }])
}

fn table_legacy_visit_until_second<E: architectura::reference::ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    assert_ne!(args[0], 0);
    assert_ne!(args[1], 0);
    let globals = e.runtime.globals();
    let count = e.runtime.heap.raw_get(globals, int(914)).unwrap();
    let count = if count == 0 {
        1
    } else {
        count as u64 as i64 + 1
    };
    e.runtime
        .heap
        .raw_set(globals, int(914), int(count))
        .unwrap();
    Ok(if count == 2 {
        vec![FALSE_VALUE]
    } else {
        Vec::new()
    })
}

#[test]
fn legacy_table_iteration_maxn_and_setn_follow_dialect_rules() {
    for source in [
        NUMBERS[0],
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let b = runtime.heap.intern(b"b").unwrap();
        let c = runtime.heap.intern(b"c").unwrap();
        let name = runtime.heap.intern(b"name").unwrap();
        for (key, value) in [
            (int(1), a),
            (int(2), b),
            (int(3), c),
            (name, a),
            (float(9.5), b),
        ] {
            runtime.heap.raw_set(table, key, value).unwrap();
        }
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let foreach = e.register_table_foreach().unwrap();
        let foreachi = e.register_table_foreachi().unwrap();
        let maxn = e.register_table_maxn().unwrap();
        let visit = e.register_native(table_legacy_visit_until_second).unwrap();
        let pcall = e.register_pcall().unwrap();

        assert_eq!(
            e.run(maxn, &[table], RunConfig::default()).unwrap(),
            vec![float(9.5)]
        );
        assert_eq!(
            e.run(foreachi, &[table, visit], RunConfig::default())
                .unwrap(),
            vec![FALSE_VALUE]
        );
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(914))
                .unwrap(),
            int(2)
        );
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(914), 0)
            .unwrap();
        assert_eq!(
            e.run(foreach, &[table, visit], RunConfig::default())
                .unwrap(),
            vec![FALSE_VALUE]
        );
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(914))
                .unwrap(),
            int(2)
        );
        for method in [foreach, foreachi, maxn] {
            let caught = e
                .run(pcall, &[method, FALSE_VALUE, visit], RunConfig::default())
                .unwrap();
            assert_eq!(caught[0], FALSE_VALUE);
        }
        if version == Version::Lua51 {
            let setn = e.register_table_setn().unwrap();
            let caught = e
                .run(pcall, &[setn, table, int(8)], RunConfig::default())
                .unwrap();
            assert_eq!(caught[0], FALSE_VALUE);
            assert!(e
                .runtime
                .heap
                .string(caught[1])
                .unwrap()
                .ends_with(b"'setn' is obsolete"));
        } else {
            assert!(e.register_table_setn().is_err());
        }
    }
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e.register_table_foreach().is_err());
        assert!(e.register_table_foreachi().is_err());
        assert!(e.register_table_maxn().is_err());
        assert!(e.register_table_setn().is_err());
    }
}

#[test]
fn integral_lua51_table_maxn_preserves_wide_numeric_keys() {
    for (width, maximum) in [(4, i64::from(i32::MAX)), (8, (1i64 << 53) + 1)] {
        let bytes = super::integral::chunk(Version::Lua51, width, Code::Move);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime
            .heap
            .raw_set(table, int(maximum), TRUE_VALUE)
            .unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let maxn = e.register_table_maxn().unwrap();
        assert_eq!(
            e.run(maxn, &[table], RunConfig::default()).unwrap(),
            vec![int(maximum)]
        );
    }
}

#[test]
fn legacy_table_maxn_uses_target_fp_for_keys_and_comparisons() {
    let mut narrow = super::integral::chunk(Version::Lua51, 4, Code::Move);
    narrow[11] = 0; // floating binary32 lua_Number
    for source in [NUMBERS[0].to_vec(), narrow, jit_numbers(false, false)] {
        let module = LuaModule::parse(&source).unwrap();
        let bits = u16::from(module.header().number_size) * 8;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let integer = int(7);
        let fractional = float(9.5);
        let name = runtime.heap.intern(b"name").unwrap();
        for key in [integer, fractional, name, float(-3.0)] {
            runtime.heap.raw_set(table, key, TRUE_VALUE).unwrap();
        }
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let maxn = e.register_table_maxn().unwrap();
        assert_eq!(
            e.run(maxn, &[table], RunConfig::default()).unwrap(),
            vec![fractional]
        );
        assert!(e.inner.fp_requests.iter().any(|request| matches!(
            request,
            FloatingPointRequest::FromInteger {
                to_bits: width,
                signed: true,
                ..
            } if *width == bits
        )));
        assert!(e.inner.fp_requests.iter().any(|request| matches!(
            request,
            FloatingPointRequest::Compare {
                predicate: architectura_core::FpCmp::Ogt,
                bits: width,
                ..
            } if *width == bits
        )));
        e.inner.reject_fp_at = Some(e.inner.fp_calls + 1);
        assert!(e.run(maxn, &[table], RunConfig::default()).is_err());
        e.inner.reject_fp_at = None;
        assert_eq!(
            e.runtime.heap.raw_get(table, fractional).unwrap(),
            TRUE_VALUE
        );
    }

    let mut source = super::integral::chunk(Version::Lua51, 4, Code::Move);
    source[11] = 0;
    let module = LuaModule::parse(&source).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let table = runtime.heap.new_table().unwrap();
    runtime
        .heap
        .raw_set(table, float(16_777_216.0), TRUE_VALUE)
        .unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    let maxn = e.register_table_maxn().unwrap();
    assert_eq!(
        e.run(maxn, &[table], RunConfig::default()).unwrap(),
        vec![float(16_777_216.0)]
    );
    assert!(e.inner.fp_requests.iter().any(|request| matches!(
        request,
        FloatingPointRequest::Compare {
            predicate: architectura_core::FpCmp::Ogt,
            bits: 32,
            ..
        }
    )));

    let integer_table = e.runtime.heap.new_table().unwrap();
    e.runtime
        .heap
        .raw_set(integer_table, int(16_777_216), TRUE_VALUE)
        .unwrap();
    e.inner.fp_requests.clear();
    assert_eq!(
        e.run(maxn, &[integer_table], RunConfig::default()).unwrap(),
        vec![float(16_777_216.0)]
    );
    assert!(e.inner.fp_requests.iter().any(|request| matches!(
        request,
        FloatingPointRequest::FromInteger {
            to_bits: 32,
            signed: true,
            ..
        }
    )));

    // A host-inserted integer that cannot be a binary32 Lua key must not be
    // rounded into a different key during traversal.
    let inexact = e.runtime.heap.new_table().unwrap();
    e.runtime
        .heap
        .raw_set(inexact, int(16_777_217), TRUE_VALUE)
        .unwrap();
    assert!(e.run(maxn, &[inexact], RunConfig::default()).is_err());

    let no_numeric_keys = e.runtime.heap.new_table().unwrap();
    let string_key = e.runtime.heap.intern(b"non-numeric").unwrap();
    e.runtime
        .heap
        .raw_set(no_numeric_keys, string_key, TRUE_VALUE)
        .unwrap();
    e.inner.fp_requests.clear();
    assert_eq!(
        e.run(maxn, &[no_numeric_keys], RunConfig::default())
            .unwrap(),
        vec![float(0.0)]
    );
    assert!(e.inner.fp_requests.is_empty());

    let source = jit_numbers(false, false);
    let module = LuaModule::parse(&source).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let table = runtime.heap.new_table().unwrap();
    runtime.heap.raw_set(table, int(7), TRUE_VALUE).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.luajit_dualnum = true;
    let maxn = e.register_table_maxn().unwrap();
    assert_eq!(
        e.run(maxn, &[table], RunConfig::default()).unwrap(),
        vec![float(7.0)]
    );
}

#[test]
fn modern_table_sort_orders_numbers_strings_and_custom_comparators() {
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let text_table = runtime.heap.new_table().unwrap();
        let empty = runtime.heap.new_table().unwrap();
        let invalid = runtime.heap.new_table().unwrap();
        let a = runtime.heap.intern(b"a").unwrap();
        let b = runtime.heap.intern(b"b").unwrap();
        let c = runtime.heap.intern(b"c").unwrap();
        for (index, value) in [(1, 4), (2, 1), (3, 3), (4, 2)] {
            let number = if version == Version::Lua52 {
                float(value as f64)
            } else {
                int(value)
            };
            runtime.heap.raw_set(table, int(index), number).unwrap();
            runtime.heap.raw_set(invalid, int(index), number).unwrap();
        }
        for (index, value) in [(1, c), (2, a), (3, b)] {
            runtime.heap.raw_set(text_table, int(index), value).unwrap();
        }
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let sort = e.register_table_sort().unwrap();
        let reverse = e.register_native(table_sort_reverse).unwrap();
        let always_true = e.register_native(table_sort_always_true).unwrap();
        let pcall = e.register_pcall().unwrap();
        assert!(e
            .run(sort, &[table], RunConfig::default())
            .unwrap()
            .is_empty());
        for index in 1..=4 {
            let expected = if version == Version::Lua52 {
                float(index as f64)
            } else {
                int(index)
            };
            assert_eq!(e.runtime.heap.raw_get(table, int(index)).unwrap(), expected);
        }
        assert!(e
            .run(sort, &[table, reverse], RunConfig::default())
            .unwrap()
            .is_empty());
        for index in 1..=4 {
            let expected = if version == Version::Lua52 {
                float((5 - index) as f64)
            } else {
                int(5 - index)
            };
            assert_eq!(e.runtime.heap.raw_get(table, int(index)).unwrap(), expected);
        }
        e.run(sort, &[text_table], RunConfig::default()).unwrap();
        for (index, value) in [(1, a), (2, b), (3, c)] {
            assert_eq!(
                e.runtime.heap.raw_get(text_table, int(index)).unwrap(),
                value
            );
        }
        let caught = e
            .run(pcall, &[sort, invalid, always_true], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        assert!(e
            .runtime
            .heap
            .string(caught[1])
            .unwrap()
            .ends_with(b"invalid order function for sorting"));
        let caught = e
            .run(pcall, &[sort, table, FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        let result = e.run(sort, &[empty, FALSE_VALUE], RunConfig::default());
        if version == Version::Lua52 {
            assert!(result.is_err());
        } else {
            assert!(result.unwrap().is_empty());
        }
    }
}

#[test]
fn legacy_table_sort_and_getn_follow_raw_array_length() {
    for source in [
        NUMBERS[0],
        &jit_numbers(false, false)[..],
        &jit_numbers(true, false)[..],
    ] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let empty = runtime.heap.new_table().unwrap();
        for (index, value) in [(1, 4), (2, 1), (3, 3), (4, 2)] {
            runtime
                .heap
                .raw_set(table, int(index), float(value as f64))
                .unwrap();
        }
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let sort = e.register_table_sort().unwrap();
        let getn = e.register_table_getn().unwrap();
        let reverse = e.register_native(table_sort_reverse).unwrap();
        let pcall = e.register_pcall().unwrap();
        let length = e.run(getn, &[table], RunConfig::default()).unwrap()[0];
        assert!(length == float(4.0) || length == int(4));
        assert!(e
            .run(sort, &[table], RunConfig::default())
            .unwrap()
            .is_empty());
        for index in 1..=4 {
            assert_eq!(
                e.runtime.heap.raw_get(table, int(index)).unwrap(),
                float(index as f64)
            );
        }
        assert!(e
            .run(sort, &[table, reverse], RunConfig::default())
            .unwrap()
            .is_empty());
        for index in 1..=4 {
            assert_eq!(
                e.runtime.heap.raw_get(table, int(index)).unwrap(),
                float((5 - index) as f64)
            );
        }
        let caught = e
            .run(pcall, &[sort, empty, FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        let caught = e
            .run(pcall, &[sort, FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
        let caught = e
            .run(pcall, &[getn, FALSE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(caught[0], FALSE_VALUE);
    }
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e.register_table_getn().is_err());
    }
}

#[test]
fn lua51_compat_getn_tracks_raw_n_and_weak_registry_sizes() {
    let module = LuaModule::parse(NUMBERS[0]).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let with_n = runtime.heap.new_table().unwrap();
    let hidden = runtime.heap.new_table().unwrap();
    let a = runtime.heap.intern(b"a").unwrap();
    let b = runtime.heap.intern(b"b").unwrap();
    let c = runtime.heap.intern(b"c").unwrap();
    let n_key = runtime.heap.intern(b"n").unwrap();
    let separator = runtime.heap.intern(b":").unwrap();
    for table in [with_n, hidden] {
        runtime.heap.raw_set(table, int(1), a).unwrap();
        runtime.heap.raw_set(table, int(2), b).unwrap();
    }
    runtime.heap.raw_set(with_n, n_key, float(2.0)).unwrap();
    runtime.heap.raw_set(hidden, n_key, c).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.lua51_compat_getn = true;
    e.lua51_array_sizes.insert(with_n, 5);
    let getn = e.register_table_getn().unwrap();
    let setn = e.register_table_setn().unwrap();
    let insert = e.register_table_insert().unwrap();
    let remove = e.register_table_remove().unwrap();
    let concat = e.register_table_concat().unwrap();
    let sort = e.register_table_sort().unwrap();
    let foreachi = e.register_table_foreachi().unwrap();
    let visit = e.register_native(table_legacy_visit_until_second).unwrap();
    let unpack = e.register_unpack().unwrap();

    assert_eq!(
        e.run(getn, &[with_n], RunConfig::default()).unwrap(),
        vec![float(2.0)]
    );
    e.run(insert, &[with_n, c], RunConfig::default()).unwrap();
    assert_eq!(e.runtime.heap.raw_get(with_n, n_key).unwrap(), float(3.0));
    assert_eq!(
        e.run(remove, &[with_n, int(2)], RunConfig::default())
            .unwrap(),
        vec![b]
    );
    assert_eq!(e.runtime.heap.raw_get(with_n, n_key).unwrap(), float(2.0));
    let joined = e
        .run(concat, &[with_n, separator], RunConfig::default())
        .unwrap()[0];
    assert_eq!(e.runtime.heap.string(joined).unwrap(), b"a:c");
    assert_eq!(
        e.run(unpack, &[with_n], RunConfig::default()).unwrap(),
        vec![a, c]
    );
    assert_eq!(
        e.run(foreachi, &[with_n, visit], RunConfig::default())
            .unwrap(),
        vec![FALSE_VALUE]
    );
    e.runtime.heap.raw_set(with_n, int(1), c).unwrap();
    e.runtime.heap.raw_set(with_n, int(2), a).unwrap();
    e.run(sort, &[with_n], RunConfig::default()).unwrap();
    assert_eq!(e.runtime.heap.raw_get(with_n, int(1)).unwrap(), a);
    assert_eq!(e.runtime.heap.raw_get(with_n, int(2)).unwrap(), c);

    assert_eq!(
        e.run(setn, &[hidden, int(5)], RunConfig::default())
            .unwrap(),
        vec![hidden]
    );
    assert_eq!(e.lua51_array_sizes.get(&hidden), Some(&5));
    assert_eq!(e.runtime.heap.raw_get(hidden, n_key).unwrap(), c);
    assert_eq!(
        e.run(getn, &[hidden], RunConfig::default()).unwrap(),
        vec![float(5.0)]
    );
    assert_eq!(
        e.run(unpack, &[hidden], RunConfig::default()).unwrap(),
        vec![a, b, 0, 0, 0]
    );
    e.run(insert, &[hidden, int(7), c], RunConfig::default())
        .unwrap();
    assert_eq!(e.lua51_array_sizes.get(&hidden), Some(&7));
    assert_eq!(e.runtime.heap.raw_get(hidden, int(7)).unwrap(), c);
    assert_eq!(
        e.run(remove, &[hidden, int(7)], RunConfig::default())
            .unwrap(),
        vec![c]
    );
    assert_eq!(e.lua51_array_sizes.get(&hidden), Some(&6));

    e.runtime.heap.raw_set(with_n, n_key, float(-1.0)).unwrap();
    assert_eq!(
        e.run(getn, &[with_n], RunConfig::default()).unwrap(),
        vec![float(5.0)]
    );

    e.lua51_compat_getn = false;
    e.runtime.heap.raw_set(with_n, n_key, float(9.0)).unwrap();
    assert_eq!(
        e.run(getn, &[with_n], RunConfig::default()).unwrap(),
        vec![float(2.0)]
    );
}

#[test]
fn modern_table_sort_uses_indexed_methods_on_non_tables() {
    for source in &NUMBERS[2..4] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let metatable = runtime.heap.new_table().unwrap();
        let marker = runtime.heap.intern(b"same").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let index = e.register_native(table_library_index).unwrap();
        let newindex = e.register_native(table_library_newindex).unwrap();
        let length = e.register_native(table_library_len).unwrap();
        for (name, method) in [
            (b"__index".as_slice(), index),
            (b"__newindex", newindex),
            (b"__len", length),
        ] {
            let key = e.runtime.heap.intern(name).unwrap();
            e.runtime.heap.raw_set(metatable, key, method).unwrap();
        }
        e.runtime
            .heap
            .set_metatable(FALSE_VALUE, metatable)
            .unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(910), marker)
            .unwrap();
        let sort = e.register_table_sort().unwrap();
        let always_true = e.register_native(table_sort_always_true).unwrap();
        assert!(e
            .run(sort, &[FALSE_VALUE, always_true], RunConfig::default())
            .unwrap()
            .is_empty());
        assert_eq!(
            e.runtime
                .heap
                .raw_get(e.runtime.globals(), int(911))
                .unwrap(),
            int(2)
        );
    }
}

#[test]
fn modern_table_sort_keeps_large_integer_float_order_exact() {
    for source in &NUMBERS[2..4] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        let low = int(i64::MAX);
        let high = float(9_223_372_036_854_775_808.0);
        runtime.heap.raw_set(table, int(1), high).unwrap();
        runtime.heap.raw_set(table, int(2), low).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let sort = e.register_table_sort().unwrap();
        e.run(sort, &[table], RunConfig::default()).unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), low);
        assert_eq!(e.runtime.heap.raw_get(table, int(2)).unwrap(), high);
        e.runtime
            .heap
            .raw_set(table, int(1), int(i64::MIN + 1))
            .unwrap();
        e.runtime
            .heap
            .raw_set(table, int(2), float(-9_223_372_036_854_775_808.0))
            .unwrap();
        e.run(sort, &[table], RunConfig::default()).unwrap();
        assert_eq!(
            e.runtime.heap.raw_get(table, int(1)).unwrap(),
            float(-9_223_372_036_854_775_808.0)
        );
    }
}

#[test]
fn table_sort_numeric_default_uses_target_fp_and_chunk_width() {
    for version in [Version::Lua52, Version::Lua53, Version::Lua54] {
        let bytes = if version == Version::Lua52 {
            NUMBERS[1].to_vec()
        } else {
            super::modern_binary32::chunk(version, 4, &[])
        };
        let module = LuaModule::parse(&bytes).unwrap();
        let bits = u16::from(module.header().number_size) * 8;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        runtime.heap.raw_set(table, int(1), float(3.0)).unwrap();
        runtime.heap.raw_set(table, int(2), float(1.0)).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let sort = e.register_table_sort().unwrap();
        e.run(sort, &[table], RunConfig::default()).unwrap();
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), float(1.0));
        assert!(e.inner.fp_requests.iter().any(|request| matches!(
            request,
            FloatingPointRequest::Compare {
                predicate: architectura_core::FpCmp::Olt,
                bits: width,
                ..
            } if *width == bits
        )));
        assert_eq!(
            e.inner
                .fp_requests
                .iter()
                .filter(|request| matches!(
                    request,
                    FloatingPointRequest::Convert {
                        from_bits: 64,
                        to_bits: 32,
                        ..
                    }
                ))
                .count(),
            if bits == 32 { 2 } else { 0 }
        );

        let refusal = e.runtime.heap.new_table().unwrap();
        e.runtime.heap.raw_set(refusal, int(1), float(2.0)).unwrap();
        e.runtime.heap.raw_set(refusal, int(2), float(1.0)).unwrap();
        e.inner.reject_fp_at = Some(e.inner.fp_calls + 1);
        assert!(e.run(sort, &[refusal], RunConfig::default()).is_err());
        e.inner.reject_fp_at = None;
        assert_eq!(e.runtime.heap.raw_get(refusal, int(1)).unwrap(), float(2.0));

        if bits == 32 {
            let mixed = e.runtime.heap.new_table().unwrap();
            let wide = float(16_777_216.75);
            e.runtime.heap.raw_set(mixed, int(1), wide).unwrap();
            e.runtime
                .heap
                .raw_set(mixed, int(2), int(16_777_216))
                .unwrap();
            e.inner.fp_requests.clear();
            e.run(sort, &[mixed], RunConfig::default()).unwrap();
            assert_eq!(e.runtime.heap.raw_get(mixed, int(1)).unwrap(), wide);
            assert!(e.inner.fp_requests.iter().any(|request| matches!(
                request,
                FloatingPointRequest::Convert {
                    from_bits: 32,
                    to_bits: 64,
                    ..
                }
            )));
        }
    }
}

#[test]
fn modern_table_sort_keeps_prior_writes_when_comparator_refuses() {
    for source in &NUMBERS[2..4] {
        let module = LuaModule::parse(source).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        for (index, value) in [(1, 3), (2, 1), (3, 2)] {
            runtime.heap.raw_set(table, int(index), int(value)).unwrap();
        }
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let sort = e.register_table_sort().unwrap();
        let comparator = e.register_native(table_sort_refuse_after_first).unwrap();
        assert!(e
            .run(sort, &[table, comparator], RunConfig::default())
            .is_err());
        assert_eq!(e.runtime.heap.raw_get(table, int(1)).unwrap(), int(2));
        assert_eq!(e.runtime.heap.raw_get(table, int(3)).unwrap(), int(3));
    }
}

fn table_sort_test_pivot() -> Result<u32, EnvironmentError> {
    Ok(42)
}

fn table_sort_target_reverse<E: architectura::reference::ReferenceEnvironment>(
    _e: &mut RuntimeEnvironment<'_, '_, E>,
    left: u128,
    right: u128,
) -> Result<bool, EnvironmentError> {
    let number = |value: u128| {
        if value >> 64 == 2 {
            value as u64 as i64 as f64
        } else {
            f64::from_bits(value as u64)
        }
    };
    Ok(number(left) > number(right))
}

#[test]
fn modern_table_sort_uses_target_numeric_comparison_binding() {
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let table = runtime.heap.new_table().unwrap();
        for (index, value) in [(1, 1), (2, 3), (3, 2)] {
            let number = if version == Version::Lua52 {
                float(value as f64)
            } else {
                int(value)
            };
            runtime.heap.raw_set(table, int(index), number).unwrap();
        }
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.sort_number_less = Some(table_sort_target_reverse);
        let sort = e.register_table_sort().unwrap();
        e.run(sort, &[table], RunConfig::default()).unwrap();
        assert!(!e
            .inner
            .fp_requests
            .iter()
            .any(|request| matches!(request, FloatingPointRequest::Compare { .. })));
        for (index, value) in [(1, 3), (2, 2), (3, 1)] {
            let number = if version == Version::Lua52 {
                float(value as f64)
            } else {
                int(value)
            };
            assert_eq!(e.runtime.heap.raw_get(table, int(index)).unwrap(), number);
        }
    }
}

#[test]
fn modern_table_sort_orders_many_duplicate_and_distinct_cells() {
    for source in &NUMBERS[1..4] {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        e.sort_pivot_random = Some(table_sort_test_pivot);
        let sort = e.register_table_sort().unwrap();
        for size in [5usize, 7, 16, 31, 64, 128] {
            let table = e.runtime.heap.new_table().unwrap();
            let mut expected = Vec::new();
            for index in 1..=size {
                let value = ((index * 37 + size * 19) % 29) as i64;
                expected.push(value);
                let boxed = if version == Version::Lua52 {
                    float(value as f64)
                } else {
                    int(value)
                };
                e.runtime
                    .heap
                    .raw_set(table, int(index as i64), boxed)
                    .unwrap();
            }
            expected.sort_unstable();
            e.run(sort, &[table], RunConfig::default()).unwrap();
            for (offset, value) in expected.into_iter().enumerate() {
                let boxed = if version == Version::Lua52 {
                    float(value as f64)
                } else {
                    int(value)
                };
                assert_eq!(
                    e.runtime
                        .heap
                        .raw_get(table, int(offset as i64 + 1))
                        .unwrap(),
                    boxed,
                    "{version:?} size {size} offset {offset}"
                );
            }
        }
    }
}

#[test]
fn modern_table_sort_requests_target_pivot_after_imbalanced_partition() {
    for source in &NUMBERS[2..4] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let sort = e.register_table_sort().unwrap();
        let populate = |e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>| {
            let table = e.runtime.heap.new_table().unwrap();
            for index in 1..=300i64 {
                let value = match index {
                    1 => 0,
                    150 => 1,
                    300 => 299,
                    2..=149 => index,
                    _ => index - 1,
                };
                e.runtime
                    .heap
                    .raw_set(table, int(index), int(value))
                    .unwrap();
            }
            table
        };
        let without_binding = populate(&mut e);
        assert!(e
            .run(sort, &[without_binding], RunConfig::default())
            .is_err());
        e.sort_pivot_random = Some(table_sort_test_pivot);
        let with_binding = populate(&mut e);
        e.run(sort, &[with_binding], RunConfig::default()).unwrap();
        for index in 1..=300i64 {
            assert_eq!(
                e.runtime.heap.raw_get(with_binding, int(index)).unwrap(),
                int(index - 1),
                "{:?} index {index}",
                module.header().version
            );
        }
    }
}

fn forward_base_error(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let globals = e.runtime.globals();
    let error = e.runtime.heap.raw_get(globals, int(105)).unwrap();
    let message = e.runtime.heap.raw_get(globals, int(106)).unwrap();
    let level = e.runtime.heap.raw_get(globals, int(107)).unwrap();
    e.call_function(error, &[message, level])
}

fn forward_base_assert(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let globals = e.runtime.globals();
    let assertion = e.runtime.heap.raw_get(globals, int(105)).unwrap();
    let message = e.runtime.heap.raw_get(globals, int(106)).unwrap();
    e.call_function(assertion, &[FALSE_VALUE, message])
}

#[test]
fn base_errors_prefix_active_lua_callers_at_requested_levels() {
    let module = LuaModule::parse(include_bytes!("../fixtures/vm-errors54.luac")).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let root = runtime.load_root().unwrap();
    let which = runtime.heap.intern(b"for_iterator").unwrap();
    let message = runtime.heap.intern(b"from base").unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let error = e.register_error().unwrap();
    let assertion = e.register_assert().unwrap();
    let error_forwarder = e.register_native(forward_base_error).unwrap();
    let assert_forwarder = e.register_native(forward_base_assert).unwrap();
    let globals = e.runtime.globals();
    e.runtime.heap.raw_set(globals, int(106), message).unwrap();
    e.runtime.heap.raw_set(globals, int(105), error).unwrap();
    for (level, expected) in [
        (int(0), b"from base".as_slice()),
        (int(1), b"from base"),
        (int(2), b"vm-errors54.lua:43: from base"),
        (int(3), b"from base"),
    ] {
        e.runtime.heap.raw_set(globals, int(107), level).unwrap();
        let result = e
            .run(root, &[which, error_forwarder], RunConfig::default())
            .unwrap_err();
        let value = e.raised_value(&result).unwrap().unwrap();
        let actual = e.runtime.heap.string(value).unwrap();
        assert!(actual.ends_with(expected), "{level:?}: {actual:?}");
        if level == int(2) {
            assert_ne!(actual, b"from base");
        } else {
            assert_eq!(actual, expected);
        }
    }
    e.runtime
        .heap
        .raw_set(globals, int(105), assertion)
        .unwrap();
    let result = e
        .run(root, &[which, assert_forwarder], RunConfig::default())
        .unwrap_err();
    let value = e.raised_value(&result).unwrap().unwrap();
    let actual = e.runtime.heap.string(value).unwrap();
    assert_eq!(actual, b"from base");
}

fn protected_raise_marker(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let marker = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(103))
        .unwrap();
    Err(e.raise(marker))
}

fn protected_handler(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let marker = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(103))
        .unwrap();
    assert_eq!(args, &[marker]);
    let replacement = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(104))
        .unwrap();
    Ok(vec![replacement, marker])
}

fn protected_host_refusal(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::unsupported(
        "test protected call",
        "target service is unavailable",
    ))
}

fn protected_table_handler(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let marker = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(103))
        .unwrap();
    assert_eq!(args.len(), 2);
    assert_eq!(args[0] >> 64, 5);
    assert_eq!(args[1], marker);
    let replacement = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(104))
        .unwrap();
    Ok(vec![replacement])
}

#[test]
fn registered_protected_calls_preserve_results_errors_and_dialect_arguments() {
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
        let marker = runtime.heap.new_table().unwrap();
        let replacement = runtime.heap.intern(b"handled").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(103), marker)
            .unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), int(104), replacement)
            .unwrap();
        let pcall = e.register_pcall().unwrap();
        let xpcall = e.register_xpcall().unwrap();
        let echo = e.register_native(protected_echo).unwrap();
        let raise = e.register_native(protected_raise_marker).unwrap();
        let handler = e.register_native(protected_handler).unwrap();
        let refusal = e.register_native(protected_host_refusal).unwrap();
        let empty = e.register_native(|_, _| Ok(Vec::new())).unwrap();
        assert_eq!(
            e.run(pcall, &[echo, marker, 0], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, marker, 0],
            "{version:?}"
        );
        assert_eq!(
            e.run(pcall, &[empty], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE],
            "{version:?}"
        );
        assert_eq!(
            e.run(pcall, &[raise], RunConfig::default()).unwrap(),
            vec![FALSE_VALUE, marker],
            "{version:?}"
        );
        assert_eq!(
            e.run(xpcall, &[raise, handler], RunConfig::default())
                .unwrap(),
            vec![FALSE_VALUE, replacement],
            "{version:?}"
        );
        let echoed = e
            .run(xpcall, &[echo, handler, marker, 0], RunConfig::default())
            .unwrap();
        assert_eq!(
            echoed,
            if version == Version::Lua51 {
                vec![TRUE_VALUE]
            } else {
                vec![TRUE_VALUE, marker, 0]
            },
            "{version:?}"
        );
        assert!(e
            .run(xpcall, &[echo, marker], RunConfig::default())
            .is_err());
        let handler_table = e.runtime.heap.new_table().unwrap();
        let handler_meta = e.runtime.heap.new_table().unwrap();
        let call_key = e.runtime.heap.intern(b"__call").unwrap();
        let handler_method = e.register_native(protected_table_handler).unwrap();
        e.runtime
            .heap
            .raw_set(handler_meta, call_key, handler_method)
            .unwrap();
        e.runtime
            .heap
            .set_metatable(handler_table, handler_meta)
            .unwrap();
        let table_handler_result = e.run(xpcall, &[raise, handler_table], RunConfig::default());
        if matches!(version, Version::Lua51 | Version::Lua52) {
            assert_eq!(
                table_handler_result.unwrap(),
                vec![FALSE_VALUE, replacement]
            );
        } else {
            assert!(table_handler_result.is_err(), "{version:?}");
        }
        assert!(e.run(pcall, &[], RunConfig::default()).is_err());
        assert!(e.run(pcall, &[refusal], RunConfig::default()).is_err());
        e.vm_errors = match version {
            Version::Lua51 => VmErrorPolicy::Lua51,
            Version::Lua52 => VmErrorPolicy::Lua52,
            Version::Lua53 => VmErrorPolicy::Lua53,
            Version::Lua54 => VmErrorPolicy::Lua54,
            Version::LuaJit21 | Version::LuaJit21BitOps => VmErrorPolicy::LuaJit21,
        };
        let failed_call = e.run(pcall, &[FALSE_VALUE], RunConfig::default()).unwrap();
        assert_eq!(failed_call[0], FALSE_VALUE, "{version:?}");
        assert_eq!(failed_call[1] >> 64, 4, "{version:?}");
    }
}

fn cdata_tostring_lookup(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: u128,
    name: &[u8],
) -> Result<u128, EnvironmentError> {
    assert_eq!(name, b"__tostring");
    Ok(e.runtime
        .heap
        .raw_get(e.runtime.globals(), int(100))
        .unwrap())
}

fn cdata_tostring_method(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let text = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(101))
        .unwrap();
    Ok(vec![text, args[0]])
}

#[test]
fn luajit_cdata_tostring_tailcalls_the_target_metatype() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let bytes = jit_numbers(bitops, fr2);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let cdata = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 17,
                    payload: 3,
                })
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let type_fn = e.register_type().unwrap();
            let tostring = e.register_tostring().unwrap();
            let type_result = e.run(type_fn, &[cdata], RunConfig::default()).unwrap();
            assert_eq!(e.runtime.heap.string(type_result[0]).unwrap(), b"cdata");
            assert!(e.run(tostring, &[cdata], RunConfig::default()).is_err());
            let text = e.runtime.heap.intern(b"ctype-method").unwrap();
            let method = e.register_native(cdata_tostring_method).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), int(100), method)
                .unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), int(101), text)
                .unwrap();
            e.cdata_metamethod = Some(cdata_tostring_lookup);
            assert_eq!(
                e.run(tostring, &[cdata], RunConfig::default()).unwrap(),
                vec![text, cdata]
            );
        }
    }
}
