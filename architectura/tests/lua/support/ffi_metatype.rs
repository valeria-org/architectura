//! LuaJIT ctype operator lookup retains the ordinary callable's effects.
use super::*;
use flua::Endianness;

fn lookup(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    value: u128,
    name: &[u8],
) -> Result<u128, EnvironmentError> {
    let CdataValue::External { ctype, .. } = e.runtime.heap.cdata(value).unwrap() else {
        unreachable!()
    };
    if ctype != 17 {
        return Ok(0);
    }
    let key = match name {
        b"__len" => int(101),
        b"__concat" => int(102),
        b"__add" => int(103),
        b"__sub" => int(104),
        b"__mul" => int(105),
        b"__mod" => int(106),
        b"__pow" => int(107),
        b"__div" => int(108),
        b"__unm" => int(109),
        b"__eq" => int(110),
        b"__lt" => int(111),
        b"__le" => int(112),
        b"__call" => int(113),
        b"__index" => int(114),
        b"__newindex" => int(115),
        b"__pairs" => int(116),
        b"__ipairs" => int(117),
        _ => unreachable!(),
    };
    Ok(e.runtime.heap.raw_get(e.runtime.globals(), key).unwrap())
}

fn refusing_lookup(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: u128,
    _: &[u8],
) -> Result<u128, EnvironmentError> {
    Err(EnvironmentError::failure(
        "LuaJIT FFI metatype",
        "target lookup refused",
    ))
}

fn invalid_lookup(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: u128,
    _: &[u8],
) -> Result<u128, EnvironmentError> {
    Ok(u128::MAX)
}

fn method(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    Ok(vec![FALSE_VALUE, TRUE_VALUE])
}

fn operator_method(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 2);
    let globals = e.runtime.globals();
    e.runtime.heap.raw_set(globals, int(120), args[0]).unwrap();
    e.runtime.heap.raw_set(globals, int(121), args[1]).unwrap();
    Ok(vec![TRUE_VALUE, FALSE_VALUE])
}

fn write_method(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 3);
    let globals = e.runtime.globals();
    for (i, &arg) in args.iter().enumerate() {
        e.runtime
            .heap
            .raw_set(globals, int(120 + i as i64), arg)
            .unwrap();
    }
    Ok(vec![TRUE_VALUE, FALSE_VALUE])
}

fn indexed_program(v: Version, write: bool) -> Vec<u32> {
    vec![
        word(v, Code::LjVarg, &[1, if write { 3 } else { 2 }, 1]),
        if write {
            word(v, Code::LjTsetv, &[2, 0, 1])
        } else {
            word(v, Code::LjTgetv, &[2, 0, 1])
        },
        word(v, Code::LjRet1, &[2, 2]),
    ]
}

fn call_program(v: Version, fr2: bool) -> Vec<u32> {
    vec![
        word(v, Code::LjVarg, &[if fr2 { 2 } else { 1 }, 2, 1]),
        word(v, Code::LjCall, &[0, 0, 2]),
        word(v, Code::LjRetm, &[0, 0]),
    ]
}

#[test]
fn cdata_iterator_factories_use_ctype_methods_without_lua52_compatibility() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let bytes = jit_numbers(bitops, fr2);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let cdata = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 17,
                    payload: 5,
                })
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let pairs = e.register_pairs().unwrap();
            let ipairs = e.register_ipairs().unwrap();
            let pairs_method = e
                .register_native(|_, args| Ok(vec![FALSE_VALUE, args[0], int(3), TRUE_VALUE]))
                .unwrap();
            let ipairs_method = e
                .register_native(|_, args| Ok(vec![TRUE_VALUE, args[0], int(4), FALSE_VALUE]))
                .unwrap();
            let globals = e.runtime.globals();
            e.runtime
                .heap
                .raw_set(globals, int(116), pairs_method)
                .unwrap();
            e.runtime
                .heap
                .raw_set(globals, int(117), ipairs_method)
                .unwrap();
            e.cdata_metamethod = Some(lookup);
            assert!(!e.luajit_pairs_metamethod && !e.luajit_ipairs_metamethod);
            assert_eq!(
                e.run(pairs, &[cdata], RunConfig::default()).unwrap(),
                vec![FALSE_VALUE, cdata, int(3), TRUE_VALUE]
            );
            assert_eq!(
                e.run(ipairs, &[cdata], RunConfig::default()).unwrap(),
                vec![TRUE_VALUE, cdata, int(4), FALSE_VALUE]
            );
            e.runtime.heap.raw_set(globals, int(116), 0).unwrap();
            e.runtime.heap.raw_set(globals, int(117), 0).unwrap();
            assert!(e.run(pairs, &[cdata], RunConfig::default()).is_err());
            assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
            assert!(e.run(ipairs, &[cdata], RunConfig::default()).is_err());
            assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
            e.cdata_metamethod = None;
            assert!(e.run(pairs, &[cdata], RunConfig::default()).is_err());
        }
    }
}

fn complex_lookup(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    value: u128,
    name: &[u8],
) -> Result<u128, EnvironmentError> {
    assert!(matches!(
        e.runtime.heap.cdata(value).unwrap(),
        CdataValue::Complex64 { .. }
    ));
    let key = match name {
        b"__add" => int(103),
        b"__eq" => int(110),
        _ => return Ok(0),
    };
    Ok(e.runtime.heap.raw_get(e.runtime.globals(), key).unwrap())
}

fn binary_program(v: Version, code: Code, compare: bool) -> Vec<u32> {
    let mut words = vec![word(v, Code::LjVarg, &[1, 2, 1])];
    if compare {
        words.extend([
            word(v, Code::LjKpri, &[2, 1]),
            word(v, Code::LjKpri, &[3, 2]),
            word(v, code, &[0, 1]),
            word(v, Code::LjJmp, &[0, 1]),
            word(v, Code::LjRet1, &[2, 2]),
            word(v, Code::LjRet1, &[3, 2]),
        ]);
    } else {
        words.push(if code == Code::LjUnm {
            word(v, code, &[2, 0])
        } else {
            word(v, code, &[2, 0, 1])
        });
        words.push(word(v, Code::LjRet1, &[2, 2]));
    }
    words
}

#[test]
fn cdata_arithmetic_metatypes_use_ordinary_calls_and_right_operand_fallback() {
    let operators = [
        (Code::LjAddvv, 103),
        (Code::LjSubvv, 104),
        (Code::LjMulvv, 105),
        (Code::LjModvv, 106),
        (Code::LjPow, 107),
        (Code::LjDivvv, 108),
        (Code::LjUnm, 109),
    ];
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for (code, key) in operators {
                    for right_only in [false, true] {
                        if code == Code::LjUnm && right_only {
                            continue;
                        }
                        let bytes =
                            list_chunk::chunk(v, order, fr2, &binary_program(v, code, false), 1);
                        let module = LuaModule::parse(&bytes).unwrap();
                        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                        let entry = runtime.load_root().unwrap();
                        let with_method = runtime
                            .heap
                            .new_cdata(CdataValue::External {
                                ctype: 17,
                                payload: 1,
                            })
                            .unwrap();
                        let without_method = runtime
                            .heap
                            .new_cdata(CdataValue::External {
                                ctype: 18,
                                payload: 2,
                            })
                            .unwrap();
                        let (left, right) = if right_only {
                            (without_method, with_method)
                        } else {
                            (with_method, without_method)
                        };
                        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                        let callable = e.register_native(operator_method).unwrap();
                        e.runtime
                            .heap
                            .raw_set(e.runtime.globals(), int(key), callable)
                            .unwrap();
                        e.cdata_metamethod = Some(lookup);
                        let result = e.run(entry, &[left, right], RunConfig::default());
                        assert_eq!(
                            result.unwrap(),
                            vec![TRUE_VALUE],
                            "{v:?} {order:?} FR2={fr2} {code:?} right={right_only}"
                        );
                        let globals = e.runtime.globals();
                        assert_eq!(e.runtime.heap.raw_get(globals, int(120)).unwrap(), left);
                        assert_eq!(
                            e.runtime.heap.raw_get(globals, int(121)).unwrap(),
                            if code == Code::LjUnm { left } else { right }
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cdata_comparison_metatypes_choose_first_cdata_and_preserve_truthiness() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for (code, key, expected) in [
                    (Code::LjIseqv, 110, TRUE_VALUE),
                    (Code::LjIsnev, 110, FALSE_VALUE),
                    (Code::LjIslt, 111, TRUE_VALUE),
                    (Code::LjIsge, 111, FALSE_VALUE),
                    (Code::LjIsle, 112, TRUE_VALUE),
                    (Code::LjIsgt, 112, FALSE_VALUE),
                ] {
                    let bytes = list_chunk::chunk(v, order, fr2, &binary_program(v, code, true), 1);
                    let module = LuaModule::parse(&bytes).unwrap();
                    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                    let entry = runtime.load_root().unwrap();
                    let left = runtime
                        .heap
                        .new_cdata(CdataValue::External {
                            ctype: 17,
                            payload: 1,
                        })
                        .unwrap();
                    let right = runtime
                        .heap
                        .new_cdata(CdataValue::External {
                            ctype: 18,
                            payload: 2,
                        })
                        .unwrap();
                    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                    let callable = e.register_native(operator_method).unwrap();
                    e.runtime
                        .heap
                        .raw_set(e.runtime.globals(), int(key), callable)
                        .unwrap();
                    e.cdata_metamethod = Some(lookup);
                    assert_eq!(
                        e.run(entry, &[left, right], RunConfig::default()).unwrap(),
                        vec![expected],
                        "{v:?} {order:?} FR2={fr2} {code:?}"
                    );
                    let globals = e.runtime.globals();
                    assert_eq!(e.runtime.heap.raw_get(globals, int(120)).unwrap(), left);
                    assert_eq!(e.runtime.heap.raw_get(globals, int(121)).unwrap(), right);
                    if code == Code::LjIseqv || code == Code::LjIslt || code == Code::LjIsle {
                        let absent = e.run(entry, &[right, left], RunConfig::default());
                        if code == Code::LjIseqv {
                            assert_eq!(absent.unwrap(), vec![FALSE_VALUE]);
                        } else {
                            assert!(absent.is_err());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn complex_metatypes_and_missing_operator_methods_keep_their_distinct_paths() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for (code, compare, key) in [(Code::LjAddvv, false, 103), (Code::LjIseqv, true, 110)] {
            let bytes = list_chunk::chunk(
                v,
                Endianness::Little,
                false,
                &binary_program(v, code, compare),
                1,
            );
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let a = runtime
                .heap
                .new_cdata(CdataValue::Complex64 { real: 1, imag: 2 })
                .unwrap();
            let b = runtime
                .heap
                .new_cdata(CdataValue::Complex64 { real: 3, imag: 4 })
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callable = e.register_native(operator_method).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), int(key), callable)
                .unwrap();
            e.cdata_metamethod = Some(complex_lookup);
            assert_eq!(
                e.run(entry, &[a, b], RunConfig::default()).unwrap(),
                vec![TRUE_VALUE]
            );
        }

        for (code, compare, existing_key) in
            [(Code::LjSubvv, false, 103), (Code::LjIsle, true, 111)]
        {
            let bytes = list_chunk::chunk(
                v,
                Endianness::Little,
                false,
                &binary_program(v, code, compare),
                1,
            );
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let a = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 17,
                    payload: 1,
                })
                .unwrap();
            let b = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 18,
                    payload: 2,
                })
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callable = e.register_native(operator_method).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), int(existing_key), callable)
                .unwrap();
            e.cdata_metamethod = Some(lookup);
            assert!(e.run(entry, &[a, b], RunConfig::default()).is_err());
            assert_eq!(
                e.runtime
                    .heap
                    .raw_get(e.runtime.globals(), int(120))
                    .unwrap(),
                0
            );
        }
    }
}

#[test]
fn cdata_call_metatype_inserts_self_and_keeps_open_results() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                let words = call_program(v, fr2);
                let bytes = list_chunk::chunk(v, order, fr2, &words, 1);
                let module = LuaModule::parse(&bytes).unwrap();
                let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                let entry = runtime.load_root().unwrap();
                let cdata = runtime
                    .heap
                    .new_cdata(CdataValue::External {
                        ctype: 17,
                        payload: 4,
                    })
                    .unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                let callable = e.register_native(operator_method).unwrap();
                e.runtime
                    .heap
                    .raw_set(e.runtime.globals(), int(113), callable)
                    .unwrap();
                e.cdata_metamethod = Some(lookup);
                assert_eq!(
                    e.run(entry, &[cdata, int(7)], RunConfig::default())
                        .unwrap(),
                    vec![TRUE_VALUE, FALSE_VALUE],
                    "{v:?} {order:?} FR2={fr2}"
                );
                let globals = e.runtime.globals();
                assert_eq!(e.runtime.heap.raw_get(globals, int(120)).unwrap(), cdata);
                assert_eq!(e.runtime.heap.raw_get(globals, int(121)).unwrap(), int(7));
            }
        }
    }
}

#[test]
fn cdata_index_metatypes_accept_functions_and_redirect_tables() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for write in [false, true] {
                    for table_method in [false, true] {
                        let bytes = list_chunk::chunk(v, order, fr2, &indexed_program(v, write), 1);
                        let module = LuaModule::parse(&bytes).unwrap();
                        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                        let entry = runtime.load_root().unwrap();
                        let cdata = runtime
                            .heap
                            .new_cdata(CdataValue::External {
                                ctype: 17,
                                payload: 4,
                            })
                            .unwrap();
                        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                        let key = int(7);
                        let value = int(9);
                        let method = if table_method {
                            let table = e.runtime.heap.new_table().unwrap();
                            if !write {
                                e.runtime.heap.raw_set(table, key, value).unwrap();
                            }
                            table
                        } else {
                            e.register_native(if write { write_method } else { operator_method })
                                .unwrap()
                        };
                        e.runtime
                            .heap
                            .raw_set(
                                e.runtime.globals(),
                                int(if write { 115 } else { 114 }),
                                method,
                            )
                            .unwrap();
                        e.cdata_metamethod = Some(lookup);
                        let args = if write {
                            vec![cdata, key, value]
                        } else {
                            vec![cdata, key]
                        };
                        let expected = if write || table_method {
                            value
                        } else {
                            TRUE_VALUE
                        };
                        assert_eq!(
                            e.run(entry, &args, RunConfig::default()).unwrap(),
                            vec![expected],
                            "{v:?} {order:?} FR2={fr2} write={write} table={table_method}"
                        );
                        if table_method {
                            if write {
                                assert_eq!(e.runtime.heap.raw_get(method, key).unwrap(), value);
                            }
                        } else {
                            let globals = e.runtime.globals();
                            assert_eq!(e.runtime.heap.raw_get(globals, int(120)).unwrap(), cdata);
                            assert_eq!(e.runtime.heap.raw_get(globals, int(121)).unwrap(), key);
                            if write {
                                assert_eq!(
                                    e.runtime.heap.raw_get(globals, int(122)).unwrap(),
                                    value
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cdata_predefined_bindings_take_priority_and_absent_methods_keep_ffi_boundary() {
    fn direct_index(
        _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
        _: u128,
        _: u128,
        write: Option<u128>,
    ) -> Result<Option<u128>, EnvironmentError> {
        assert!(write.is_none());
        Ok(Some(int(77)))
    }
    fn direct_call(
        _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
        _: u128,
        _: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        Ok(vec![int(78)])
    }
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for (words, call) in [
            (indexed_program(v, false), false),
            (call_program(v, false), true),
        ] {
            let bytes = list_chunk::chunk(v, Endianness::Little, false, &words, 1);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let cdata = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 17,
                    payload: 4,
                })
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            e.cdata_metamethod = Some(lookup);
            assert!(matches!(
                e.run(entry, &[cdata, int(7)], RunConfig::default()),
                Err(EnvironmentError::Unsupported { .. })
            ));
            let method = e.register_native(operator_method).unwrap();
            e.runtime
                .heap
                .raw_set(
                    e.runtime.globals(),
                    int(if call { 113 } else { 114 }),
                    method,
                )
                .unwrap();
            if call {
                e.cdata_call = Some(direct_call);
            } else {
                e.cdata_index = Some(direct_index);
            }
            assert_eq!(
                e.run(entry, &[cdata, int(7)], RunConfig::default())
                    .unwrap(),
                vec![int(if call { 78 } else { 77 })]
            );
            assert_eq!(
                e.runtime
                    .heap
                    .raw_get(e.runtime.globals(), int(120))
                    .unwrap(),
                0
            );
        }
    }
}

#[test]
fn cdata_index_metatype_cycles_report_the_vm_chain_limit() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for write in [false, true] {
            let bytes =
                list_chunk::chunk(v, Endianness::Little, false, &indexed_program(v, write), 1);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let cdata = runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 17,
                    payload: 4,
                })
                .unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            e.runtime
                .heap
                .raw_set(
                    e.runtime.globals(),
                    int(if write { 115 } else { 114 }),
                    cdata,
                )
                .unwrap();
            e.cdata_metamethod = Some(lookup);
            let args = if write {
                vec![cdata, int(7), int(9)]
            } else {
                vec![cdata, int(7)]
            };
            assert!(e.run(entry, &args, RunConfig::default()).is_err());
            assert_eq!(
                e.runtime.last_error,
                Some(if write {
                    RuntimeError::NewIndexChainLoop
                } else {
                    RuntimeError::IndexChainLoop
                })
            );
        }
    }
}

fn program(v: Version, concat: bool, open: bool) -> Vec<u32> {
    let mut words = if open {
        vec![word(v, Code::LjVarg, &[0, 0, 1])]
    } else {
        vec![word(v, Code::LjVarg, &[1, 2, 1])]
    };
    words.push(if concat {
        word(v, Code::LjCat, &[if open { 5 } else { 2 }, 0, 1])
    } else {
        word(v, Code::LjLen, &[if open { 5 } else { 2 }, 0])
    });
    words.push(if open {
        word(v, Code::LjRetm, &[0, 0])
    } else {
        word(v, Code::LjRet1, &[2, 2])
    });
    words
}

#[test]
fn cdata_length_and_concat_use_target_metatype_callables_and_actual_counts() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                for concat in [false, true] {
                    for open in [false, true] {
                        let words = program(v, concat, open);
                        let bytes = list_chunk::chunk(v, order, fr2, &words, 1);
                        let module = LuaModule::parse(&bytes).unwrap();
                        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
                        let entry = runtime.load_root().unwrap();
                        let cdata = runtime
                            .heap
                            .new_cdata(CdataValue::External {
                                ctype: 17,
                                payload: 5,
                            })
                            .unwrap();
                        let string = runtime.heap.intern(b"x").unwrap();
                        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
                        let callable = e.register_native(method).unwrap();
                        e.runtime
                            .heap
                            .raw_set(e.runtime.globals(), int(101), callable)
                            .unwrap();
                        e.runtime
                            .heap
                            .raw_set(e.runtime.globals(), int(102), callable)
                            .unwrap();
                        e.cdata_metamethod = Some(lookup);
                        let args = if open {
                            vec![0, cdata, string, int(9)]
                        } else {
                            vec![cdata, string]
                        };
                        let expected = if open {
                            vec![if concat { FALSE_VALUE } else { cdata }, string]
                        } else {
                            vec![FALSE_VALUE]
                        };
                        let result = e.run(entry, &args, RunConfig::default());
                        assert!(
                            result.is_ok(),
                            "{v:?} {order:?} FR2={fr2} concat={concat} open={open}: {result:?}"
                        );
                        assert_eq!(
                            result.unwrap(),
                            expected,
                            "{v:?} {order:?} FR2={fr2} concat={concat} open={open}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cdata_concat_checks_the_right_metatype_and_absent_methods_fail() {
    let v = Version::LuaJit21;
    for concat in [false, true] {
        let words = program(v, concat, false);
        let bytes = list_chunk::chunk(v, Endianness::Little, false, &words, 1);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let cdata = runtime
            .heap
            .new_cdata(CdataValue::External {
                ctype: 18,
                payload: 0,
            })
            .unwrap();
        let string = runtime.heap.intern(b"x").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert!(e
            .run(entry, &[cdata, string], RunConfig::default())
            .is_err());
        e.cdata_metamethod = Some(lookup);
        assert!(e
            .run(entry, &[cdata, string], RunConfig::default())
            .is_err());
        for resolver in [
            refusing_lookup as CdataMetamethodFunction<ConcreteEnvironment>,
            invalid_lookup,
        ] {
            e.cdata_metamethod = Some(resolver);
            assert!(e
                .run(entry, &[cdata, string], RunConfig::default())
                .is_err());
        }
        if concat {
            let cdata = e
                .runtime
                .heap
                .new_cdata(CdataValue::External {
                    ctype: 17,
                    payload: 1,
                })
                .unwrap();
            let callable = e.register_native(method).unwrap();
            e.runtime
                .heap
                .raw_set(e.runtime.globals(), int(102), callable)
                .unwrap();
            e.cdata_metamethod = Some(lookup);
            let result = e.run(entry, &[string, cdata], RunConfig::default());
            assert!(result.is_ok(), "right-side cdata: {result:?}");
            assert_eq!(result.unwrap(), vec![FALSE_VALUE]);
        }
    }
}
