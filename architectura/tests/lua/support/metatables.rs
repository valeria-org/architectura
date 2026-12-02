use super::*;
use architectura::reference::{ExecutionEvent, ReferenceCompletion, ReferenceExitSource};

fn indexed_body(m: &LuaModule<'_>, set: bool) -> Vec<u32> {
    let v = m.header().version;
    vec![
        word(
            v,
            if v.is_luajit() {
                Code::LjVarg
            } else {
                Code::Vararg
            },
            if v == Version::Lua54 {
                &[0, 0, 4]
            } else {
                &[0, 4, 0]
            },
        ),
        if v.is_luajit() {
            word(
                v,
                if set { Code::LjTsetv } else { Code::LjTgetv },
                if set { &[2, 0, 1] } else { &[3, 0, 1] },
            )
        } else {
            word(
                v,
                if set { Code::Settable } else { Code::Gettable },
                if set { &[0, 1, 2] } else { &[3, 0, 1] },
            )
        },
        one_return(v, if set { 0 } else { 3 }, 0),
    ]
}

#[test]
fn guest_index_methods_resume_after_direct_and_redirected_yields() {
    for &source in &NUMBERS[1..] {
        for set in [false, true] {
            for redirect in [false, true] {
                let bytes = patched_root(source, |m| indexed_body(m, set));
                let module = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                let create = e.register_coroutine_create().unwrap();
                let resume = e.register_coroutine_resume().unwrap();
                let yield_function = e.register_coroutine_yield().unwrap();
                let original = e.runtime.heap.new_table().unwrap();
                let receiver = if redirect {
                    e.runtime.heap.new_table().unwrap()
                } else {
                    original
                };
                let key = e.runtime.heap.intern(b"missing").unwrap();
                let value = e.runtime.heap.new_table().unwrap();
                let returned = e.runtime.heap.new_table().unwrap();
                let event = if set {
                    b"__newindex".as_slice()
                } else {
                    b"__index"
                };
                if redirect {
                    attach(&mut e.runtime.heap, original, event, receiver);
                }
                attach(&mut e.runtime.heap, receiver, event, yield_function);
                let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
                let yielded = e
                    .run(
                        resume,
                        &[thread, original, key, value],
                        RunConfig::default(),
                    )
                    .unwrap();
                assert_eq!(
                    yielded,
                    if set {
                        vec![TRUE_VALUE, receiver, key, value]
                    } else {
                        vec![TRUE_VALUE, receiver, key]
                    },
                    "{:?} set={set} redirect={redirect}",
                    module.header().version
                );
                e.runtime.heap.set_metatable(receiver, 0).unwrap();
                e.collect_garbage(&[
                    thread, entry, create, resume, original, receiver, key, value, returned,
                ])
                .unwrap();
                assert_eq!(
                    e.run(resume, &[thread, returned], RunConfig::default())
                        .unwrap(),
                    if set {
                        vec![TRUE_VALUE, original]
                    } else {
                        vec![TRUE_VALUE, returned]
                    },
                    "{:?} set={set} redirect={redirect}",
                    module.header().version
                );
                assert_eq!(e.runtime.heap.raw_get(original, key).unwrap(), 0);
                assert_eq!(e.runtime.heap.raw_get(receiver, key).unwrap(), 0);
            }
        }
    }
}

#[test]
fn lua51_index_methods_retain_nonyieldable_boundary() {
    for set in [false, true] {
        let bytes = patched_root(NUMBERS[0], |m| indexed_body(m, set));
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        e.vm_errors = VmErrorPolicy::Lua51;
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let table = e.runtime.heap.new_table().unwrap();
        let key = e.runtime.heap.intern(b"missing").unwrap();
        attach(
            &mut e.runtime.heap,
            table,
            if set { b"__newindex" } else { b"__index" },
            yield_function,
        );
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        let result = e
            .run(
                resume,
                &[thread, table, key, TRUE_VALUE],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(result[0], FALSE_VALUE);
        assert_eq!(
            e.runtime.heap.string(result[1]).unwrap(),
            b"attempt to yield across a C-call boundary"
        );
    }
}
fn one_return(v: Version, slot: i64, params: i64) -> u32 {
    word(
        v,
        if v.is_luajit() {
            Code::LjRet1
        } else {
            Code::Return
        },
        &[slot, 2, if v == Version::Lua54 { params + 1 } else { 0 }]
            [..if v.is_luajit() { 2 } else { 3 }],
    )
}
pub(super) fn attach(heap: &mut LuaHeap, value: u128, name: &[u8], method: u128) -> u128 {
    let mt = heap.new_table().unwrap();
    let name = heap.intern(name).unwrap();
    heap.raw_set(mt, name, method).unwrap();
    heap.set_metatable(value, mt).unwrap();
    mt
}
fn getter(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    // One result is requested even though the native function returns two.
    Ok(vec![args[1], args[0]])
}
fn setter(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 3);
    e.runtime.heap.raw_set(args[0], args[1], args[2]).unwrap();
    Ok(vec![TRUE_VALUE, FALSE_VALUE])
}
fn fail(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::architectural_fault(
        architectura_core::FaultKind::software("LUA_TEST_INDEX"),
    ))
}

#[test]
fn metatable_handles_are_per_table_and_other_types_share_their_base_type() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let native = e.register_native(echo).unwrap();
    let heap = &mut e.runtime.heap;
    let a = heap.new_table().unwrap();
    let b = heap.new_table().unwrap();
    let mt = heap.new_table().unwrap();
    let s1 = heap.intern(b"a").unwrap();
    let s2 = heap.intern(b"b").unwrap();
    let count = heap.object_count();
    for (a, b) in [
        (0, 0),
        (TRUE_VALUE, FALSE_VALUE),
        (int(3), float(-0.0)),
        (s1, s2),
        (root, native),
    ] {
        heap.set_metatable(a, mt).unwrap();
        assert_eq!(heap.metatable(b).unwrap(), mt);
        heap.set_metatable(b, 0).unwrap();
        assert_eq!(heap.metatable(a).unwrap(), 0);
    }
    heap.set_metatable(a, mt).unwrap();
    assert_eq!(heap.metatable(a).unwrap(), mt);
    assert_eq!(heap.metatable(b).unwrap(), 0);
    assert_eq!(heap.object_count(), count);
    let mut foreign = LuaHeap::new(HeapLimits::default()).unwrap();
    let other = foreign.new_table().unwrap();
    for bad in [TRUE_VALUE, int(1), other, TABLE_TAG | 1] {
        assert!(heap.set_metatable(a, bad).is_err());
        assert_eq!(heap.metatable(a).unwrap(), mt);
    }
    assert!(heap.set_metatable(other, 0).is_err());
    assert_eq!(heap.set_metatable(1, mt), Err(RuntimeError::InvalidValue));
    heap.set_metatable(a, 0).unwrap();
    assert_eq!(heap.metatable(a).unwrap(), 0);
}

#[test]
fn table_redirects_keep_false_existing_entries_and_raw_access_bypasses_methods() {
    for &source in NUMBERS {
        for set in [false, true] {
            let bytes = patched_root(source, |m| indexed_body(m, set));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let h = &mut r.heap;
            let a = h.new_table().unwrap();
            let b = h.new_table().unwrap();
            let k = h.intern(b"key\0bytes").unwrap();
            attach(h, a, if set { b"__newindex" } else { b"__index" }, b);
            h.raw_set(b, k, FALSE_VALUE).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let result = e
                .run(root, &[a, k, TRUE_VALUE], RunConfig::default())
                .unwrap();
            assert_eq!(result, [if set { a } else { FALSE_VALUE }]);
            assert_eq!(e.runtime.heap.raw_get(a, k).unwrap(), 0);
            if set {
                assert_eq!(e.runtime.heap.raw_get(b, k).unwrap(), TRUE_VALUE);
            }
            // A present false value prevents either metamethod from running.
            e.runtime.heap.raw_set(a, k, FALSE_VALUE).unwrap();
            let result = e.run(root, &[a, k, 0], RunConfig::default()).unwrap();
            assert_eq!(result, [if set { a } else { FALSE_VALUE }]);
            assert_eq!(
                e.runtime.heap.raw_get(a, k).unwrap(),
                if set { 0 } else { FALSE_VALUE }
            );
        }
    }
}

#[test]
fn native_index_methods_receive_the_current_receiver_and_key_and_commit_one_result() {
    for &source in NUMBERS {
        for set in [false, true] {
            let bytes = patched_root(source, |m| indexed_body(m, set));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let native = e
                .register_native(if set { setter } else { getter })
                .unwrap();
            let a = e.runtime.heap.new_table().unwrap();
            let b = e.runtime.heap.new_table().unwrap();
            let method = if set {
                b"__newindex".as_slice()
            } else {
                b"__index".as_slice()
            };
            attach(&mut e.runtime.heap, a, method, b);
            attach(&mut e.runtime.heap, b, method, native);
            assert_eq!(
                e.run(root, &[a, FALSE_VALUE, TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                [if set { a } else { FALSE_VALUE }]
            );
            if set {
                assert_eq!(e.runtime.heap.raw_get(b, FALSE_VALUE).unwrap(), TRUE_VALUE);
                assert_eq!(e.runtime.heap.raw_get(a, FALSE_VALUE).unwrap(), 0);
            }
            assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
        }
    }
}

#[test]
fn non_table_base_metatables_index_nil_boolean_numbers_strings_and_functions() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| indexed_body(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(getter).unwrap();
        let string = e.runtime.heap.intern(b"s").unwrap();
        for value in [0, FALSE_VALUE, int(7), float(1.5), string, root, native] {
            attach(&mut e.runtime.heap, value, b"__index", native);
            assert_eq!(
                e.run(root, &[value, TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                [TRUE_VALUE]
            );
        }
    }
}

#[test]
fn false_redirects_are_values_and_missing_or_cyclic_index_chains_fault() {
    for &source in NUMBERS {
        for set in [false, true] {
            let bytes = patched_root(source, |m| indexed_body(m, set));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let method = if set {
                b"__newindex".as_slice()
            } else {
                b"__index".as_slice()
            };
            let a = r.heap.new_table().unwrap();
            let target = r.heap.new_table().unwrap();
            attach(&mut r.heap, a, method, FALSE_VALUE);
            attach(&mut r.heap, TRUE_VALUE, method, target);
            r.heap.raw_set(target, TRUE_VALUE, TRUE_VALUE).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            e.run(root, &[a, TRUE_VALUE, FALSE_VALUE], RunConfig::default())
                .unwrap();
            if set {
                assert_eq!(
                    e.runtime.heap.raw_get(target, TRUE_VALUE).unwrap(),
                    FALSE_VALUE
                );
            }
            e.runtime.heap.set_metatable(FALSE_VALUE, 0).unwrap();
            assert!(e
                .run(root, &[a, TRUE_VALUE, TRUE_VALUE], RunConfig::default())
                .is_err());
            assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
            attach(&mut e.runtime.heap, a, method, a);
            e.run(root, &[a, TRUE_VALUE, TRUE_VALUE], RunConfig::default())
                .unwrap_err();
            assert_eq!(
                e.runtime.last_error,
                Some(if set {
                    RuntimeError::NewIndexChainLoop
                } else {
                    RuntimeError::IndexChainLoop
                })
            );
            assert_eq!(e.runtime.active_frames().count(), 0);
        }
    }
}

fn accept_any_key(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 3);
    assert_eq!(args[2], TRUE_VALUE);
    Ok(vec![])
}
#[test]
fn nil_and_nan_assignment_keys_follow_each_dialects_metamethod_order() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| indexed_body(m, true));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(accept_any_key).unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, a, b"__newindex", native);
        for key in [0, float(f64::NAN)] {
            let result = e.run(root, &[a, key, TRUE_VALUE], RunConfig::default());
            if m.header().version == Version::Lua51 {
                result.unwrap_err();
                assert_eq!(e.runtime.last_error, Some(RuntimeError::InvalidKey));
                assert_eq!(e.runtime.last_run.unwrap().peak_depth, 1);
            } else {
                assert_eq!(result.unwrap(), [a]);
            }
            // On a non-table, even 5.1 resolves the method before table-key checks.
            attach(&mut e.runtime.heap, FALSE_VALUE, b"__newindex", native);
            assert_eq!(
                e.run(root, &[FALSE_VALUE, key, TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                [FALSE_VALUE]
            );
        }
    }
}

#[test]
fn index_callback_failures_keep_the_destination_and_both_call_boundaries() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| indexed_body(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(fail).unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, a, b"__index", native);
        e.run(root, &[a, FALSE_VALUE], RunConfig::default())
            .unwrap_err();
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.frames.len(), 2);
        assert_eq!(report.frames[0].callable, native);
        let execution = report.frames[1].execution.as_ref().unwrap();
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
            if exit.source == ReferenceExitSource::GuestServiceFault)
        );
        assert!(execution.outcome.events.iter().any(|event| matches!(event,
            ExecutionEvent::Opaque { descriptor, fault: Some(_), .. }
            if descriptor.identity.name.as_str() == "lua.runtime.table.get")));
        let at = RunConfig::default().frame_base + 3 * 16;
        for i in 0..16 {
            assert_eq!(
                e.inner.memory_byte(
                    LUA_STATE_SPACE,
                    &architectura::reference::BitVector::from_u64(at + i, 64).unwrap()
                ),
                Some(0)
            );
        }
    }
}

#[test]
fn lua_index_methods_run_lifted_functions_with_the_receiver_and_key_as_parameters() {
    for &source in COMMON {
        for set in [false, true] {
            let m = LuaModule::parse(source).unwrap();
            let v = m.header().version;
            let (new, child) = first_child(&m);
            let mut root = if v == Version::Lua54 {
                vec![word(v, Code::Varargprep, &[0])]
            } else {
                vec![]
            };
            root.extend(indexed_body(&m, set));
            // Retain an unreachable admitted closure site for the 5.1 descriptors.
            let site_index = root.len();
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
            body.push(one_return(v, 1, 1));
            let bytes = patch_functions(source, &[(m.root_index(), root), (child, body)]);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            r.bind_activation(0x2000, entry).unwrap();
            let site = m.prototypes()[m.root_index()].code_offset() as u64 + site_index as u64 * 4;
            let closure = r
                .create_closure(0x2000, m.root_index(), child, site)
                .unwrap();
            let mut inner = ConcreteEnvironment::new();
            inner
                .initialize_memory_bytes(
                    LUA_STATE_SPACE,
                    &architectura::reference::BitVector::from_u64(0x2000, 64).unwrap(),
                    &vec![0; usize::from(m.prototypes()[m.root_index()].max_stack_size) * 16],
                )
                .unwrap();
            let mut e = RuntimeEnvironment::new(inner, r);
            e.close_upvalues(0x2000, m.root_index(), 0).unwrap();
            e.runtime.unbind_activation(0x2000).unwrap();
            let a = e.runtime.heap.new_table().unwrap();
            attach(
                &mut e.runtime.heap,
                a,
                if set { b"__newindex" } else { b"__index" },
                closure,
            );
            assert_eq!(
                e.run(entry, &[a, TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                [if set { a } else { TRUE_VALUE }]
            );
            assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
            assert!(e.runtime.last_failure.is_none());
        }
    }
}

fn chain(heap: &mut LuaHeap, length: usize, method: &[u8]) -> (u128, u128) {
    let first = heap.new_table().unwrap();
    let mut last = first;
    for _ in 0..length {
        let next = heap.new_table().unwrap();
        attach(heap, last, method, next);
        last = next;
    }
    (first, last)
}
#[test]
fn redirect_limits_match_the_legacy_loop_and_modern_final_fast_hit() {
    for &source in NUMBERS {
        for set in [false, true] {
            let bytes = patched_root(source, |m| indexed_body(m, set));
            let m = LuaModule::parse(&bytes).unwrap();
            let modern = matches!(m.header().version, Version::Lua53 | Version::Lua54);
            let limit = if modern { 2000 } else { 100 };
            for length in [limit - 1, limit, limit + 1] {
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let root = r.load_root().unwrap();
                let (first, last) = chain(
                    &mut r.heap,
                    length,
                    if set { b"__newindex" } else { b"__index" },
                );
                r.heap.raw_set(last, TRUE_VALUE, FALSE_VALUE).unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let result = e.run(root, &[first, TRUE_VALUE, TRUE_VALUE], RunConfig::default());
                let succeeds = length < limit || modern && length == limit;
                assert_eq!(
                    result.is_ok(),
                    succeeds,
                    "{:?} set={set} len={length}",
                    m.header().version
                );
                if succeeds {
                    assert_eq!(result.unwrap(), [if set { first } else { FALSE_VALUE }]);
                    assert_eq!(
                        e.runtime.heap.raw_get(last, TRUE_VALUE).unwrap(),
                        if set { TRUE_VALUE } else { FALSE_VALUE }
                    );
                }
                // The final fast hit does not authorize one more method lookup.
                if modern && length == limit {
                    let native = e
                        .register_native(if set { setter } else { getter })
                        .unwrap();
                    attach(
                        &mut e.runtime.heap,
                        last,
                        if set { b"__newindex" } else { b"__index" },
                        native,
                    );
                    e.runtime.heap.raw_set(last, TRUE_VALUE, 0).unwrap();
                    e.run(root, &[first, TRUE_VALUE, TRUE_VALUE], RunConfig::default())
                        .unwrap_err();
                    assert_eq!(
                        e.runtime.last_error,
                        Some(if set {
                            RuntimeError::NewIndexChainLoop
                        } else {
                            RuntimeError::IndexChainLoop
                        })
                    );
                }
            }
        }
    }
}

#[test]
fn luajit_raw_instructions_bypass_metatable_callbacks_in_both_opcode_dialects() {
    for &source in &[
        NUMBERS[4],
        include_bytes!("../fixtures/bitops-luajit.luac").as_slice(),
    ] {
        for set in [false, true] {
            let bytes = patched_root(source, |m| {
                let mut body = indexed_body(m, set);
                body[1] = word(
                    m.header().version,
                    if set { Code::LjTsetr } else { Code::LjTgetr },
                    if set { &[2, 0, 1] } else { &[3, 0, 1] },
                );
                body
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let native = e.register_native(fail).unwrap();
            let a = e.runtime.heap.new_table().unwrap();
            attach(
                &mut e.runtime.heap,
                a,
                if set { b"__newindex" } else { b"__index" },
                native,
            );
            assert_eq!(
                e.run(root, &[a, float(7.75), TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                [if set { a } else { 0 }]
            );
            assert_eq!(
                e.runtime.heap.raw_get(a, int(7)).unwrap(),
                if set { TRUE_VALUE } else { 0 }
            );
            assert_eq!(e.runtime.last_run.unwrap().peak_depth, 1);
        }
    }
}

fn global_index_body(m: &LuaModule<'_>, set: bool) -> Vec<u32> {
    let v = m.header().version;
    let k = key_index(m);
    if !set {
        return vec![get_function(m), one_return(v, 0, 0)];
    }
    let load = word(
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
    );
    let store = if v.is_luajit() {
        word(v, Code::LjGset, &[0, k])
    } else if v == Version::Lua51 {
        word(v, Code::Setglobal, &[0, k])
    } else {
        word(
            v,
            Code::Settabup,
            &[0, if v == Version::Lua54 { k } else { k + 256 }, 0],
        )
    };
    vec![load, store, one_return(v, 0, 0)]
}

#[test]
fn guest_global_index_methods_resume_after_yield() {
    for &source in &NUMBERS[1..] {
        for set in [false, true] {
            let bytes = patched_root(source, |m| global_index_body(m, set));
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let key = runtime
                .constant(module.root_index(), key_index(&module) as usize)
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let create = e.register_coroutine_create().unwrap();
            let resume = e.register_coroutine_resume().unwrap();
            let yield_function = e.register_coroutine_yield().unwrap();
            let globals = e.runtime.globals();
            let value = e.runtime.heap.new_table().unwrap();
            let returned = e.runtime.heap.new_table().unwrap();
            attach(
                &mut e.runtime.heap,
                globals,
                if set { b"__newindex" } else { b"__index" },
                yield_function,
            );
            let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
            assert_eq!(
                e.run(resume, &[thread, value], RunConfig::default())
                    .unwrap(),
                if set {
                    vec![TRUE_VALUE, globals, key, value]
                } else {
                    vec![TRUE_VALUE, globals, key]
                },
                "{:?} set={set}",
                module.header().version
            );
            e.runtime.heap.set_metatable(globals, 0).unwrap();
            assert_eq!(
                e.run(resume, &[thread, returned], RunConfig::default())
                    .unwrap(),
                if set {
                    vec![TRUE_VALUE, value]
                } else {
                    vec![TRUE_VALUE, returned]
                },
                "{:?} set={set}",
                module.header().version
            );
            assert_eq!(e.runtime.heap.raw_get(globals, key).unwrap(), 0);
        }
    }
}

#[test]
fn global_environment_access_uses_the_same_indexing_metatables() {
    for &source in NUMBERS {
        for set in [false, true] {
            let bytes = patched_root(source, |m| global_index_body(m, set));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let native = e
                .register_native(if set { setter } else { getter })
                .unwrap();
            let globals = e.runtime.globals();
            attach(
                &mut e.runtime.heap,
                globals,
                if set { b"__newindex" } else { b"__index" },
                native,
            );
            assert_eq!(
                e.run(root, &[TRUE_VALUE], RunConfig::default()).unwrap(),
                [if set { TRUE_VALUE } else { key }]
            );
            assert_eq!(
                e.runtime.heap.raw_get(globals, key).unwrap(),
                if set { TRUE_VALUE } else { 0 }
            );
        }
    }
}

fn recursive_getter(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let query = e.runtime.heap.raw_get(args[0], TRUE_VALUE).unwrap();
    e.call_function(query, args)
}
#[test]
fn recursive_index_callbacks_share_the_run_depth_limit_and_failure_reports() {
    let bytes = patched_root(NUMBERS[3], |m| indexed_body(m, false));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let native = e.register_native(recursive_getter).unwrap();
    let a = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.raw_set(a, TRUE_VALUE, root).unwrap();
    attach(&mut e.runtime.heap, a, b"__index", native);
    let config = RunConfig {
        call_depth: 5,
        ..RunConfig::default()
    };
    e.run(root, &[a, FALSE_VALUE], config).unwrap_err();
    assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
    assert_eq!(e.runtime.last_run.unwrap().peak_depth, 5);
    assert_eq!(e.runtime.last_failure.as_ref().unwrap().frames.len(), 5);
    assert_eq!(e.runtime.active_frames().count(), 0);
}

fn observe_self_copy(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    use architectura::reference::{MemoryEnvironment, RegisterEnvironment};
    let frame = e.inner.read_register(LUA_FRAME)?.low_u64();
    let request = architectura_core::MemoryAccessRequest::new(
        LUA_STATE_SPACE,
        64,
        128,
        8,
        architectura_core::MemoryEndian::Little,
    );
    let saved = e.inner.load_memory(
        &architectura::reference::BitVector::from_u64(frame + 4 * 16, 64).unwrap(),
        &request,
    )?;
    assert_eq!(
        saved,
        architectura::reference::BitVector::from_u128(args[0], 128).unwrap()
    );
    Ok(vec![FALSE_VALUE])
}
#[test]
fn self_receiver_copy_is_visible_inside_the_index_metamethod() {
    for &source in &NUMBERS[..4] {
        let bytes = patched_root(source, |m| {
            let mut body = indexed_body(m, false);
            body[1] = word(m.header().version, Code::SelfOp, &[3, 0, 1]);
            body
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(observe_self_copy).unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, a, b"__index", native);
        assert_eq!(
            e.run(root, &[a, TRUE_VALUE], RunConfig::default()).unwrap(),
            [FALSE_VALUE]
        );
    }
}

#[test]
fn metamethod_updates_are_observed_without_stale_missing_method_caches() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| indexed_body(m, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let mt = r.heap.new_table().unwrap();
        r.heap.set_metatable(a, mt).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        assert_eq!(
            e.run(root, &[a, TRUE_VALUE], RunConfig::default()).unwrap(),
            [0]
        );
        let native = e.register_native(getter).unwrap();
        let name = e.runtime.heap.intern(b"__index").unwrap();
        e.runtime.heap.raw_set(mt, name, native).unwrap();
        assert_eq!(
            e.run(root, &[a, TRUE_VALUE], RunConfig::default()).unwrap(),
            [TRUE_VALUE]
        );
        e.runtime.heap.raw_set(mt, name, 0).unwrap();
        assert_eq!(
            e.run(root, &[a, TRUE_VALUE], RunConfig::default()).unwrap(),
            [0]
        );
    }
}
