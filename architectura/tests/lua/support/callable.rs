use super::metatables::attach;
use super::*;
use architectura::reference::{
    BitVector, FaultInjectingEnvironment, MemoryEnvironment, NthMemoryFault, RegisterEnvironment,
};
use architectura_core::{FaultKind, MemoryAccessRequest, MemoryEndian};
use std::num::NonZeroUsize;

fn body(m: &LuaModule<'_>, tail: bool, open: bool, wanted: Option<usize>) -> Vec<u32> {
    body_with_load(m, tail, open, wanted, get_function(m))
}
fn body_with_load(
    m: &LuaModule<'_>,
    tail: bool,
    open: bool,
    wanted: Option<usize>,
    load: u32,
) -> Vec<u32> {
    let v = m.header().version;
    let offset = if v.is_luajit() && m.header().flags & 8 != 0 {
        2
    } else {
        1
    };
    let vararg_fields = if v == Version::Lua54 {
        [offset, 0, if open { 0 } else { 3 }]
    } else {
        [offset, if open { 0 } else { 3 }, 0]
    };
    let vararg = word(
        v,
        if v.is_luajit() {
            Code::LjVarg
        } else {
            Code::Vararg
        },
        &vararg_fields,
    );
    let wanted = wanted.map_or(0, |n| n as i64 + 1);
    let call = if v.is_luajit() {
        if tail {
            word(
                v,
                if open { Code::LjCallmt } else { Code::LjCallt },
                &[0, if open { 0 } else { 3 }],
            )
        } else {
            word(
                v,
                if open { Code::LjCallm } else { Code::LjCall },
                &[0, wanted, if open { 0 } else { 3 }],
            )
        }
    } else {
        word(
            v,
            if tail { Code::Tailcall } else { Code::Call },
            &[
                0,
                if open { 0 } else { 3 },
                if tail {
                    i64::from(v == Version::Lua54)
                } else {
                    wanted
                },
            ],
        )
    };
    let ret = if v.is_luajit() {
        word(
            v,
            if tail || wanted == 0 {
                Code::LjRetm
            } else {
                Code::LjRet
            },
            &[0, if tail { 0 } else { wanted }],
        )
    } else {
        word(
            v,
            Code::Return,
            &[
                0,
                if tail { 0 } else { wanted },
                i64::from(v == Version::Lua54),
            ],
        )
    };
    vec![load, vararg, call, ret]
}
fn slot(e: &ConcreteEnvironment, frame: u64, n: usize) -> u128 {
    let mut bytes = [0; 16];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = e
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame + (n * 16 + i) as u64, 64).unwrap(),
            )
            .unwrap();
    }
    u128::from_le_bytes(bytes)
}
fn observe_arguments(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let frame = e.inner.read_register(LUA_FRAME)?.low_u64();
    if frame != 0 {
        let offset = if e.runtime.module().header().version.is_luajit()
            && e.runtime.module().header().flags & 8 != 0
        {
            2
        } else {
            1
        };
        for (i, &arg) in args.iter().enumerate() {
            assert_eq!(slot(&e.inner, frame, offset + i), arg);
        }
        let mt = e.runtime.heap.metatable(args[0]).unwrap();
        let name = e.runtime.heap.intern(b"__call").unwrap();
        let method = e.runtime.heap.raw_get(mt, name).unwrap();
        assert_eq!(slot(&e.inner, frame, 0), method);
        if offset == 2 {
            assert_eq!(slot(&e.inner, frame, 1), 0);
        }
    }
    Ok(args.to_vec())
}

#[test]
fn callable_objects_insert_the_receiver_for_fixed_open_and_tail_calls() {
    for &source in NUMBERS {
        for tail in [false, true] {
            for open in [false, true] {
                let bytes = patched_root(source, |m| body(m, tail, open, None));
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let root = r.load_root().unwrap();
                let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let native = e.register_native(observe_arguments).unwrap();
                let object = e.runtime.heap.new_table().unwrap();
                attach(&mut e.runtime.heap, object, b"__call", native);
                e.runtime
                    .heap
                    .raw_set(e.runtime.globals(), key, object)
                    .unwrap();
                assert_eq!(
                    e.run(root, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
                        .unwrap(),
                    [object, FALSE_VALUE, TRUE_VALUE],
                    "{:?} tail={tail} open={open}",
                    m.header().version
                );
                assert_eq!(e.runtime.last_run.unwrap().tail_calls, u64::from(tail));
                assert_eq!(
                    e.runtime.last_run.unwrap().peak_depth,
                    if tail
                        && !matches!(
                            m.header().version,
                            Version::Lua51 | Version::Lua52 | Version::Lua53
                        )
                    {
                        1
                    } else {
                        2
                    }
                );
            }
        }
    }
}

#[test]
fn callable_objects_preserve_fixed_result_padding_and_truncation() {
    for &source in NUMBERS {
        for wanted in [0, 1, 2, 5] {
            let bytes = patched_root(source, |m| body(m, false, true, Some(wanted)));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let native = e.register_native(echo).unwrap();
            let object = e.runtime.heap.new_table().unwrap();
            attach(&mut e.runtime.heap, object, b"__call", native);
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), key, object)
                .unwrap();
            let expected: Vec<_> = [object, FALSE_VALUE, TRUE_VALUE]
                .into_iter()
                .chain(std::iter::repeat(0))
                .take(wanted)
                .collect();
            assert_eq!(
                e.run(root, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                expected
            );
            if wanted == 0 && !m.header().version.is_luajit() {
                let frame = RunConfig::default().frame_base;
                assert_eq!(slot(&e.inner, frame, 0), native);
                assert_eq!(slot(&e.inner, frame, 1), object);
            }
        }
    }
}

#[test]
fn host_entry_and_reentry_resolve_base_type_metatables_and_ignore_function_metatables() {
    for &source in NUMBERS {
        let m = LuaModule::parse(source).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(echo).unwrap();
        let string = e.runtime.heap.intern(b"call me").unwrap();
        for value in [0, FALSE_VALUE, int(5), float(1.5), string] {
            attach(&mut e.runtime.heap, value, b"__call", native);
            assert_eq!(
                e.run(value, &[TRUE_VALUE], RunConfig::default()).unwrap(),
                [value, TRUE_VALUE]
            );
        }
        attach(&mut e.runtime.heap, native, b"__call", FALSE_VALUE);
        assert_eq!(
            e.run(native, &[TRUE_VALUE], RunConfig::default()).unwrap(),
            [TRUE_VALUE]
        );
        let reentry = e
            .register_native(|e, args| e.call_function(args[0], &args[1..]))
            .unwrap();
        assert_eq!(
            e.run(reentry, &[string, FALSE_VALUE], RunConfig::default())
                .unwrap(),
            [string, FALSE_VALUE]
        );
    }
}

#[test]
fn only_lua54_retries_non_function_call_methods_and_keeps_their_argument_order() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| body(m, false, true, None));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(observe_arguments).unwrap();
        let first = e.runtime.heap.new_table().unwrap();
        let second = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, first, b"__call", second);
        attach(&mut e.runtime.heap, second, b"__call", native);
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, first)
            .unwrap();
        let result = e.run(root, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default());
        if m.header().version == Version::Lua54 {
            assert_eq!(result.unwrap(), [second, first, FALSE_VALUE, TRUE_VALUE]);
        } else {
            result.unwrap_err();
            assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
            let frame = RunConfig::default().frame_base;
            let offset = if m.header().version.is_luajit() && m.header().flags & 8 != 0 {
                2
            } else {
                1
            };
            assert_eq!(
                [slot(&e.inner, frame, 0), slot(&e.inner, frame, offset)],
                [first, FALSE_VALUE]
            );
        }
    }
}

#[test]
fn lua54_failed_retry_retains_the_completed_argument_insertion() {
    let bytes = patched_root(NUMBERS[3], |m| body(m, false, true, None));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
    let first = r.heap.new_table().unwrap();
    let second = r.heap.new_table().unwrap();
    attach(&mut r.heap, first, b"__call", second);
    r.heap.raw_set(r.globals(), key, first).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    e.run(root, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
        .unwrap_err();
    assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
    let frame = RunConfig::default().frame_base;
    assert_eq!(
        (0..4).map(|i| slot(&e.inner, frame, i)).collect::<Vec<_>>(),
        [second, first, FALSE_VALUE, TRUE_VALUE]
    );
}

#[test]
fn luajit_callable_objects_keep_fr1_fr2_and_serialized_byte_order() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [flua::Endianness::Little, flua::Endianness::Big] {
            for fr2 in [false, true] {
                let offset = if fr2 { 2 } else { 1 };
                let bytes = list_chunk::chunk(
                    v,
                    order,
                    fr2,
                    &[
                        word(v, Code::LjVarg, &[offset, 0, 1]),
                        word(v, Code::LjCallm, &[0, 0, 0]),
                        word(v, Code::LjRetm, &[0, 0]),
                    ],
                    0,
                );
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let root = r.load_root().unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let native = e.register_native(observe_arguments).unwrap();
                let object = e.runtime.heap.new_table().unwrap();
                attach(&mut e.runtime.heap, object, b"__call", native);
                assert_eq!(
                    e.run(
                        root,
                        &[object, FALSE_VALUE, TRUE_VALUE],
                        RunConfig::default()
                    )
                    .unwrap(),
                    [object, FALSE_VALUE, TRUE_VALUE]
                );
            }
        }
    }
}

#[test]
fn argument_insertion_memory_faults_preserve_the_descending_write_prefix() {
    let bytes = patched_root(NUMBERS[2], |m| body(m, false, false, None));
    let m = LuaModule::parse(&bytes).unwrap();
    let before_shift = usize::from(m.prototypes()[m.root_index()].max_stack_size) + 3;
    for n in 1..=4 {
        let fault = FaultKind::software("LUA_TEST_CALL_INSERT");
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(NonZeroUsize::new(before_shift + n).unwrap(), fault),
        );
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
        let mut e = RuntimeEnvironment::new(inner, r);
        let native = e
            .register_native(|_, _| panic!("insertion fault must precede entry"))
            .unwrap();
        let object = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, object, b"__call", native);
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, object)
            .unwrap();
        let error = e
            .run(root, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
            .unwrap_err();
        assert_eq!(
            error,
            EnvironmentError::architectural_memory_fault(
                fault,
                architectura::reference::MemoryAccessKind::Store,
                before_shift + n
            )
        );
        let frame = RunConfig::default().frame_base;
        assert_eq!(slot(e.inner.inner(), frame, 0), object);
        assert_eq!(
            slot(e.inner.inner(), frame, 1),
            if n > 3 { object } else { FALSE_VALUE }
        );
        assert_eq!(
            slot(e.inner.inner(), frame, 2),
            if n > 2 { FALSE_VALUE } else { TRUE_VALUE }
        );
        assert_eq!(
            slot(e.inner.inner(), frame, 3),
            if n > 1 { TRUE_VALUE } else { 0 }
        );
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
    for n in [2, 3] {
        let fault = FaultKind::software("LUA_TEST_CALL_INSERT_READ");
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::loads(NonZeroUsize::new(n).unwrap(), fault),
        );
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
        let mut e = RuntimeEnvironment::new(inner, r);
        let native = e
            .register_native(|_, _| panic!("insertion fault must precede entry"))
            .unwrap();
        let object = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, object, b"__call", native);
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, object)
            .unwrap();
        e.run(root, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
            .unwrap_err();
        let frame = RunConfig::default().frame_base;
        assert_eq!(
            slot(e.inner.inner(), frame, 3),
            if n == 3 { TRUE_VALUE } else { 0 }
        );
        assert_eq!(slot(e.inner.inner(), frame, 2), TRUE_VALUE);
        assert_eq!(slot(e.inner.inner(), frame, 1), FALSE_VALUE);
    }
}

#[test]
fn invalid_call_methods_fault_before_collecting_or_moving_any_argument() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| body(m, false, true, None));
        let m = LuaModule::parse(&bytes).unwrap();
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::loads(
                NonZeroUsize::new(2).unwrap(),
                FaultKind::software("UNEXPECTED_ARGUMENT_READ"),
            ),
        );
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
        let object = r.heap.new_table().unwrap();
        r.heap.raw_set(r.globals(), key, object).unwrap();
        let mut e = RuntimeEnvironment::new(inner, r);
        e.run(root, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
            .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        assert!(!e.inner.injected());
        assert_eq!(e.inner.selected_accesses(), 1);
    }
}

#[test]
fn lua54_call_chains_exceed_index_limits_and_cycles_stop_at_the_value_budget() {
    let bytes = patched_root(NUMBERS[3], |m| body(m, false, true, None));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let native = e.register_native(observe_arguments).unwrap();
    let objects: Vec<_> = (0..128)
        .map(|_| e.runtime.heap.new_table().unwrap())
        .collect();
    for (i, &object) in objects.iter().enumerate() {
        attach(
            &mut e.runtime.heap,
            object,
            b"__call",
            objects.get(i + 1).copied().unwrap_or(native),
        );
    }
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, objects[0])
        .unwrap();
    let config = RunConfig {
        values_per_frame: 256,
        ..RunConfig::default()
    };
    let expected: Vec<_> = objects
        .iter()
        .copied()
        .rev()
        .chain([FALSE_VALUE, TRUE_VALUE])
        .collect();
    assert_eq!(
        e.run(root, &[FALSE_VALUE, TRUE_VALUE], config).unwrap(),
        expected
    );
    attach(&mut e.runtime.heap, objects[0], b"__call", objects[0]);
    for entry in [root, objects[0]] {
        e.run(entry, &[], config).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::ValueLimit));
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 1);
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
    attach(&mut e.runtime.heap, objects[0], b"__call", native);
    // An insertion that cannot fit checks the whole expanded range first.
    e.run(root, &vec![FALSE_VALUE; 255], config).unwrap_err();
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ValueLimit));
    assert_eq!(slot(&e.inner, config.frame_base, 0), objects[0]);
    assert_eq!(slot(&e.inner, config.frame_base, 1), FALSE_VALUE);
}

fn global_key(m: &LuaModule<'_>) -> usize {
    m.constants(m.root_index())
        .unwrap()
        .values
        .iter()
        .position(|c| matches!(c, LuaConstant::String(s) if s.len() < 40))
        .unwrap()
}
fn load_global(m: &LuaModule<'_>, key: usize) -> u32 {
    let v = m.header().version;
    if v.is_luajit() {
        word(v, Code::LjGget, &[0, key as i64])
    } else if v == Version::Lua51 {
        word(v, Code::Getglobal, &[0, key as i64])
    } else {
        word(
            v,
            Code::Gettabup,
            &[0, 0, key as i64 + if v == Version::Lua54 { 0 } else { 256 }],
        )
    }
}
fn create_words(m: &LuaModule<'_>, new: &LuaInsn, slot: i64) -> Vec<u32> {
    let v = m.header().version;
    let mut words = vec![word(
        v,
        new.opcode(),
        &[
            slot,
            if v.is_luajit() {
                i64::from(new.instruction().d().unwrap())
            } else {
                i64::from(new.instruction().bx().unwrap())
            },
        ],
    )];
    words.extend(new.payload().iter().map(|i| i.encode().unwrap()));
    words
}
#[test]
fn lua_closure_call_methods_receive_the_object_as_fixed_parameter_and_all_varargs() {
    for &source in COMMON {
        for tail in [false, true] {
            let m = LuaModule::parse(source).unwrap();
            let v = m.header().version;
            let (new, child) = first_child(&m);
            let k = global_key(&m);
            let mut root = if v == Version::Lua54 {
                vec![word(v, Code::Varargprep, &[0])]
            } else {
                vec![]
            };
            root.extend(body_with_load(&m, tail, true, None, load_global(&m, k)));
            let site = m.prototypes()[m.root_index()].code_offset() as u64 + root.len() as u64 * 4;
            root.extend(create_words(&m, &new, 3));
            let mut child_body = if v == Version::Lua54 {
                vec![word(v, Code::Varargprep, &[1])]
            } else {
                vec![]
            };
            child_body.push(word(
                v,
                if v.is_luajit() {
                    Code::LjVarg
                } else {
                    Code::Vararg
                },
                &[1, 0, i64::from(v.is_luajit())],
            ));
            child_body.push(word(
                v,
                if v.is_luajit() {
                    Code::LjRetm
                } else {
                    Code::Return
                },
                &[
                    0,
                    if v.is_luajit() { 1 } else { 0 },
                    if v == Version::Lua54 { 2 } else { 0 },
                ][..if v.is_luajit() { 2 } else { 3 }],
            ));
            let bytes = patch_functions(source, &[(m.root_index(), root), (child, child_body)]);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            r.bind_activation(0x2000, entry).unwrap();
            let method = r
                .create_closure(0x2000, m.root_index(), child, site)
                .unwrap();
            let mut inner = ConcreteEnvironment::new();
            inner
                .initialize_memory_bytes(
                    LUA_STATE_SPACE,
                    &BitVector::from_u64(0x2000, 64).unwrap(),
                    &vec![0; usize::from(m.prototypes()[m.root_index()].max_stack_size) * 16],
                )
                .unwrap();
            let mut e = RuntimeEnvironment::new(inner, r);
            e.close_upvalues(0x2000, m.root_index(), 0).unwrap();
            e.runtime.unbind_activation(0x2000).unwrap();
            let key = e.runtime.constant(m.root_index(), k).unwrap();
            let object = e.runtime.heap.new_table().unwrap();
            attach(&mut e.runtime.heap, object, b"__call", method);
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), key, object)
                .unwrap();
            assert_eq!(
                e.run(entry, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                [object, FALSE_VALUE, TRUE_VALUE],
                "{v:?} tail={tail}"
            );
            assert_eq!(
                e.runtime.last_run.unwrap().peak_depth,
                if tail { 1 } else { 2 }
            );
        }
    }
}

fn captured_tail(source: &[u8]) -> (Vec<u8>, usize) {
    let m = LuaModule::parse(source).unwrap();
    let v = m.header().version;
    let (new, child) = first_child(&m);
    let seed = if v == Version::Lua51 {
        new.payload()
            .iter()
            .position(|i| i.code() == Code::Move && i.b() == Some(0))
            .unwrap()
    } else {
        m.captures(child)
            .unwrap()
            .iter()
            .position(|c| c.source == CaptureSource::Local(0))
            .unwrap()
    };
    let mut root = if v == Version::Lua54 {
        vec![word(v, Code::Varargprep, &[0])]
    } else {
        vec![]
    };
    root.extend(create_words(&m, &new, 3));
    root.push(load_global(&m, global_key(&m)));
    root.push(word(
        v,
        if v.is_luajit() {
            Code::LjMov
        } else {
            Code::Move
        },
        &[if v.is_luajit() { 2 } else { 1 }, 3],
    ));
    if v.is_luajit() {
        root.push(word(v, Code::LjUclo, &[0, 0]));
    }
    root.push(word(
        v,
        if v.is_luajit() {
            Code::LjCallt
        } else {
            Code::Tailcall
        },
        &[
            0,
            2,
            i64::from(v == Version::Lua54),
            i64::from(v == Version::Lua54),
        ][..if v.is_luajit() {
            2
        } else if v == Version::Lua54 {
            4
        } else {
            3
        }],
    ));
    root.push(word(
        v,
        if v.is_luajit() {
            Code::LjRetm
        } else {
            Code::Return
        },
        &[0, 0, i64::from(v == Version::Lua54)][..if v.is_luajit() { 2 } else { 3 }],
    ));
    let mut body = if v == Version::Lua54 {
        vec![word(v, Code::Varargprep, &[1])]
    } else {
        vec![]
    };
    body.push(word(
        v,
        if v.is_luajit() {
            Code::LjUget
        } else {
            Code::Getupval
        },
        &[0, seed as i64, 0][..if v.is_luajit() { 2 } else { 3 }],
    ));
    body.push(word(
        v,
        if v.is_luajit() {
            Code::LjRet1
        } else {
            Code::Return
        },
        &[0, 2, if v == Version::Lua54 { 2 } else { 0 }][..if v.is_luajit() { 2 } else { 3 }],
    ));
    (
        patch_functions(source, &[(m.root_index(), root), (child, body)]),
        child,
    )
}
fn observe_capture_during_tail(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    let frame = e.inner.read_register(LUA_FRAME)?.low_u64();
    assert_ne!(
        frame, 0,
        "the caller activation must remain bound during native code"
    );
    let request = MemoryAccessRequest::new(LUA_STATE_SPACE, 64, 128, 8, MemoryEndian::Little);
    e.inner.store_memory(
        &BitVector::from_u64(frame, 64).unwrap(),
        &BitVector::from_u128(TRUE_VALUE, 128).unwrap(),
        &request,
    )?;
    let seen = e.call_function(args[1], &[])?;
    Ok(vec![FALSE_VALUE, seen[0], args[1]])
}
#[test]
fn native_tail_calls_keep_captures_open_only_in_legacy_puc_and_run_the_return_bytecode() {
    for &source in COMMON {
        let (bytes, _) = captured_tail(source);
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let k = global_key(&m);
        let key = r.constant(m.root_index(), k).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(observe_capture_during_tail).unwrap();
        let object = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, object, b"__call", native);
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, object)
            .unwrap();
        let values = e.run(entry, &[], RunConfig::default()).unwrap();
        let legacy = matches!(v, Version::Lua51 | Version::Lua52 | Version::Lua53);
        assert_eq!(
            &values[..2],
            &[FALSE_VALUE, if legacy { TRUE_VALUE } else { object }],
            "{v:?}"
        );
        assert_eq!(
            e.runtime.last_run.unwrap().peak_depth,
            if legacy { 3 } else { 2 }
        );
        assert_eq!(e.runtime.last_run.unwrap().tail_calls, 1);
        // Result movement occurs before the legacy RETURN closes its captures.
        assert_eq!(
            e.run(values[2], &[], RunConfig::default()).unwrap(),
            [if legacy { FALSE_VALUE } else { object }]
        );
    }
}

#[test]
fn lua54_tail_close_precedes_the_target_load_even_if_that_load_faults() {
    let (bytes, child) = captured_tail(COMMON[3]);
    let m = LuaModule::parse(&bytes).unwrap();
    let local_count = m
        .captures(child)
        .unwrap()
        .iter()
        .filter_map(|c| {
            if let CaptureSource::Local(i) = c.source {
                Some(i)
            } else {
                None
            }
        })
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    // MOVE reads the child, then CLOSE snapshots every distinct local, then
    // ASEM attempts the tail target load. The last access alone is faulted.
    let fault = FaultKind::software("LUA_TEST_TAIL_TARGET");
    let inner = FaultInjectingEnvironment::new(
        ConcreteEnvironment::new(),
        NthMemoryFault::loads(NonZeroUsize::new(local_count + 2).unwrap(), fault),
    );
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let key = r.constant(m.root_index(), global_key(&m)).unwrap();
    let object = r.heap.new_table().unwrap();
    r.heap.raw_set(r.globals(), key, object).unwrap();
    let mut e = RuntimeEnvironment::new(inner, r);
    e.run(entry, &[], RunConfig::default()).unwrap_err();
    let report = e.runtime.last_failure.as_ref().unwrap();
    let execution = report.frames.last().unwrap().execution.as_ref().unwrap();
    assert!(
        matches!(execution.completion, Ok(architectura::reference::ReferenceCompletion::ArchitecturalExit(exit)) if exit.source == architectura::reference::ReferenceExitSource::MemoryAccessFault && exit.kind == fault)
    );
    // The successful close is the only service committed by this instruction.
    // In particular the failing target load must not start the tail service.
    let calls: Vec<_> = execution
        .outcome
        .events
        .iter()
        .filter_map(|event| match event {
            architectura::reference::ExecutionEvent::Opaque {
                descriptor, fault, ..
            } => Some((descriptor.identity.name.as_str(), fault.is_some())),
            _ => None,
        })
        .collect();
    assert_eq!(calls, [("lua.runtime.upvalue.close", false)]);
    let closure = slot(e.inner.inner(), RunConfig::default().frame_base, 3);
    assert_eq!(e.run(closure, &[], RunConfig::default()).unwrap(), [object]);
}

#[test]
fn only_legacy_puc_native_tail_calls_execute_the_following_bytecode() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| {
            let v = m.header().version;
            let mut words = body(m, true, false, None);
            words.insert(
                3,
                if v.is_luajit() {
                    word(v, Code::LjKpri, &[0, 1])
                } else if v == Version::Lua54 {
                    word(v, Code::Loadfalse, &[0])
                } else {
                    word(v, Code::Loadbool, &[0, 0, 0])
                },
            );
            words[4] = word(
                v,
                if v.is_luajit() {
                    Code::LjRet1
                } else {
                    Code::Return
                },
                &[0, 2, i64::from(v == Version::Lua54)][..if v.is_luajit() { 2 } else { 3 }],
            );
            words
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(echo).unwrap();
        let object = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, object, b"__call", native);
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, object)
            .unwrap();
        let actual = e
            .run(entry, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(
            actual,
            if matches!(
                m.header().version,
                Version::Lua51 | Version::Lua52 | Version::Lua53
            ) {
                vec![FALSE_VALUE]
            } else {
                vec![object, FALSE_VALUE, TRUE_VALUE]
            }
        );
    }
}

fn callable_iterator(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 3);
    assert_eq!(args[0] >> 64, 5);
    boolean_iterator(e, &args[1..])
}
#[test]
fn generic_iterator_calls_resolve_callable_generators_before_passing_state_and_control() {
    let mut sources: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            sources.push(jit_numbers(bitops, fr2));
        }
    }
    for source in sources {
        let bytes = patched_root(&source, iterator_program);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
        let state = r.heap.new_table().unwrap();
        let object = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let native = e.register_native(callable_iterator).unwrap();
        attach(&mut e.runtime.heap, object, b"__call", native);
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, object)
            .unwrap();
        assert_eq!(
            e.run(entry, &[state, 0], RunConfig::default()).unwrap(),
            [state, TRUE_VALUE]
        );
        assert_eq!(e.runtime.heap.raw_get(state, int(1)).unwrap(), int(3));
    }
}
