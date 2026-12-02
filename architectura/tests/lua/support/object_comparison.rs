use super::metatables::attach;
use super::*;
use std::cmp::Ordering;

fn boolean(v: Version, slot: i64, value: bool) -> u32 {
    if v.is_luajit() {
        word(v, Code::LjKpri, &[slot, if value { 2 } else { 1 }])
    } else if v == Version::Lua54 {
        word(
            v,
            if value {
                Code::Loadtrue
            } else {
                Code::Loadfalse
            },
            &[slot],
        )
    } else {
        word(v, Code::Loadbool, &[slot, i64::from(value), 0])
    }
}
fn return_one(v: Version, slot: i64) -> u32 {
    word(
        v,
        if v.is_luajit() {
            Code::LjRet1
        } else {
            Code::Return
        },
        &[slot, 2, i64::from(v == Version::Lua54)][..if v.is_luajit() { 2 } else { 3 }],
    )
}
fn comparison_program(m: &LuaModule<'_>, code: Code) -> Vec<u32> {
    let v = m.header().version;
    let fields = if v.is_luajit() {
        vec![0, 1]
    } else if v == Version::Lua54 {
        vec![0, 1, 0, 1]
    } else {
        vec![1, 0, 1]
    };
    let vararg = word(
        v,
        if v.is_luajit() {
            Code::LjVarg
        } else {
            Code::Vararg
        },
        if v == Version::Lua54 {
            &[0, 0, 3]
        } else {
            &[0, 3, 0]
        },
    );
    vec![
        vararg,
        boolean(v, 2, false),
        boolean(v, 3, true),
        word(v, code, &fields),
        word(
            v,
            if v.is_luajit() {
                Code::LjJmp
            } else {
                Code::Jmp
            },
            if v == Version::Lua54 { &[1] } else { &[0, 1] },
        ),
        return_one(v, 2),
        return_one(v, 3),
    ]
}
fn code(v: Version, kind: u8) -> Code {
    if v.is_luajit() {
        [Code::LjIseqv, Code::LjIslt, Code::LjIsle][kind as usize]
    } else {
        [Code::Eq, Code::Lt, Code::Le][kind as usize]
    }
}
fn source_program(source: &[u8], kind: u8) -> Vec<u8> {
    patched_root(source, |m| {
        comparison_program(m, code(m.header().version, kind))
    })
}

#[test]
fn guest_comparison_metamethod_resumes_and_inverts_le_fallback() {
    for &source in &NUMBERS[1..] {
        let version = LuaModule::parse(source).unwrap().header().version;
        for (kind, expected) in [(1, FALSE_VALUE), (2, TRUE_VALUE)] {
            if kind == 2 && version == Version::Lua54 {
                continue;
            }
            let bytes = source_program(source, kind);
            let module = LuaModule::parse(&bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let entry = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let create = e.register_coroutine_create().unwrap();
            let resume = e.register_coroutine_resume().unwrap();
            let yield_function = e.register_coroutine_yield().unwrap();
            let left = e.runtime.heap.new_table().unwrap();
            let right = e.runtime.heap.new_table().unwrap();
            attach(&mut e.runtime.heap, left, b"__lt", yield_function);
            attach(&mut e.runtime.heap, right, b"__lt", yield_function);
            let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
            let yielded = e
                .run(resume, &[thread, left, right], RunConfig::default())
                .unwrap();
            assert_eq!(yielded[0], TRUE_VALUE, "{version:?} {kind}");
            assert_eq!(yielded.len(), 3, "{version:?} {kind}");
            assert_eq!(
                e.run(resume, &[thread, FALSE_VALUE], RunConfig::default())
                    .unwrap(),
                vec![TRUE_VALUE, expected],
                "{version:?} {kind}"
            );
        }
    }
}
fn eval(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    entry: u128,
    a: u128,
    b: u128,
) -> Result<bool, EnvironmentError> {
    e.run(entry, &[a, b], RunConfig::default()).map(|v| {
        assert_eq!(v.len(), 1);
        assert!(matches!(v[0], FALSE_VALUE | TRUE_VALUE));
        v[0] == TRUE_VALUE
    })
}
// Heap-backed callback observation avoids shared mutable test state.
fn spy(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let globals = e.runtime.globals();
    let calls = e.runtime.heap.raw_get(globals, int(20)).unwrap();
    e.runtime
        .heap
        .raw_set(
            globals,
            int(20),
            int(if calls == 0 {
                1
            } else {
                calls as u64 as i64 + 1
            }),
        )
        .unwrap();
    e.runtime
        .heap
        .raw_set(globals, int(21), int(args.len() as i64))
        .unwrap();
    for (i, &arg) in args.iter().enumerate() {
        e.runtime
            .heap
            .raw_set(globals, int(30 + i as i64), arg)
            .unwrap();
    }
    let value = e.runtime.heap.raw_get(globals, int(22)).unwrap();
    Ok(vec![
        value,
        if value == FALSE_VALUE || value == 0 {
            TRUE_VALUE
        } else {
            FALSE_VALUE
        },
    ])
}
fn configured(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, value: u128) {
    let g = e.runtime.globals();
    e.runtime.heap.raw_set(g, int(22), value).unwrap();
    e.runtime.heap.raw_set(g, int(20), 0).unwrap();
}
fn observed(e: &RuntimeEnvironment<'_, '_, ConcreteEnvironment>) -> Vec<u128> {
    let g = e.runtime.globals();
    let count = e.runtime.heap.raw_get(g, int(21)).unwrap() as u64;
    (0..count)
        .map(|i| e.runtime.heap.raw_get(g, int(30 + i as i64)).unwrap())
        .collect()
}
fn calls(e: &RuntimeEnvironment<'_, '_, ConcreteEnvironment>) -> u128 {
    e.runtime
        .heap
        .raw_get(e.runtime.globals(), int(20))
        .unwrap()
}

#[test]
fn binary_string_comparisons_execute_with_nuls_prefixes_high_bytes_and_long_strings() {
    for &source in NUMBERS {
        for kind in 0..=2 {
            let bytes = source_program(source, kind);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            for (a, b, order) in [
                (b"".as_slice(), b"".as_slice(), Ordering::Equal),
                (b"a\0b", b"a\0c", Ordering::Less),
                (b"a", b"a\0", Ordering::Less),
                (b"\xff", b"\x80", Ordering::Greater),
                (b"x\0a", b"x", Ordering::Greater),
            ] {
                let a = e.runtime.heap.intern(a).unwrap();
                let b = e.runtime.heap.intern(b).unwrap();
                assert_eq!(
                    eval(&mut e, root, a, b).unwrap(),
                    match kind {
                        0 => order.is_eq(),
                        1 => order.is_lt(),
                        _ => order.is_le(),
                    }
                );
            }
            let a = e.runtime.heap.intern(&vec![b'a'; 300]).unwrap();
            let b = e.runtime.heap.intern(&vec![b'b'; 300]).unwrap();
            assert_eq!(eval(&mut e, root, a, b).unwrap(), kind != 0);
        }
    }
}

#[test]
fn different_tables_use_matching_equality_methods_only_in_legacy_puc_and_luajit() {
    for &source in NUMBERS {
        for (has_left, has_right, same) in [
            (true, false, false),
            (false, true, false),
            (true, true, true),
            (true, true, false),
            (false, false, false),
        ] {
            let bytes = source_program(source, 0);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let first = e.register_native(spy).unwrap();
            let second = e.register_native(|_, _| Ok(vec![FALSE_VALUE])).unwrap();
            let a = e.runtime.heap.new_table().unwrap();
            let b = e.runtime.heap.new_table().unwrap();
            if has_left {
                attach(&mut e.runtime.heap, a, b"__eq", first);
            }
            if has_right {
                attach(
                    &mut e.runtime.heap,
                    b,
                    b"__eq",
                    if same || !has_left { first } else { second },
                );
            }
            configured(&mut e, TRUE_VALUE);
            let matching = matches!(m.header().version, Version::Lua51 | Version::Lua52)
                || m.header().version.is_luajit();
            let invoked = if matching {
                has_left && has_right && same
            } else {
                has_left || has_right
            };
            assert_eq!(
                eval(&mut e, root, a, b).unwrap(),
                invoked,
                "{:?}",
                m.header().version
            );
            assert_eq!(calls(&e), if invoked { int(1) } else { 0 });
            if invoked {
                assert_eq!(observed(&e), [a, b]);
            }
            configured(&mut e, TRUE_VALUE);
            assert!(eval(&mut e, root, a, a).unwrap());
            assert_eq!(calls(&e), 0);
        }
    }
}

#[test]
fn ordered_method_selection_is_matching_in_lua51_and_luajit_and_left_then_right_elsewhere() {
    for &source in NUMBERS {
        for kind in [1, 2] {
            for (left, right, same) in [
                (true, false, false),
                (false, true, false),
                (true, true, true),
                (true, true, false),
            ] {
                let bytes = source_program(source, kind);
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let root = r.load_root().unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let first = e.register_native(spy).unwrap();
                let second = e.register_native(|_, _| Ok(vec![FALSE_VALUE])).unwrap();
                let a = e.runtime.heap.new_table().unwrap();
                let b = e.runtime.heap.new_table().unwrap();
                let name = if kind == 1 {
                    b"__lt".as_slice()
                } else {
                    b"__le".as_slice()
                };
                if left {
                    attach(&mut e.runtime.heap, a, name, first);
                }
                if right {
                    attach(
                        &mut e.runtime.heap,
                        b,
                        name,
                        if same || !left { first } else { second },
                    );
                }
                configured(&mut e, TRUE_VALUE);
                let matching =
                    m.header().version == Version::Lua51 || m.header().version.is_luajit();
                let result = eval(&mut e, root, a, b);
                if matching && !(left && right && same) {
                    result.unwrap_err();
                    assert_eq!(e.runtime.last_error, Some(RuntimeError::OrderError));
                    assert_eq!(calls(&e), 0);
                } else {
                    assert!(result.unwrap());
                    assert_eq!(calls(&e), int(1));
                    assert_eq!(observed(&e), [a, b]);
                }
            }
        }
    }
}

#[test]
fn le_fallback_reverses_operands_and_negates_truth_and_lua54_uses_its_build_option() {
    for &source in NUMBERS {
        let bytes = source_program(source, 2);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let method = e.register_native(spy).unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, a, b"__lt", method);
        attach(&mut e.runtime.heap, b, b"__lt", method);
        configured(&mut e, FALSE_VALUE);
        if m.header().version == Version::Lua54 {
            eval(&mut e, root, a, b).unwrap_err();
            assert_eq!(calls(&e), 0);
            e.lua54_lt_le = true;
        }
        assert!(eval(&mut e, root, a, b).unwrap());
        assert_eq!(observed(&e), [b, a]);
        configured(&mut e, TRUE_VALUE);
        assert!(!eval(&mut e, root, a, b).unwrap());
        assert_eq!(observed(&e), [b, a]);
        // An existing __le never falls back, even when it returns false.
        attach(&mut e.runtime.heap, a, b"__le", method);
        attach(&mut e.runtime.heap, b, b"__le", method);
        configured(&mut e, FALSE_VALUE);
        assert!(!eval(&mut e, root, a, b).unwrap());
        assert_eq!(observed(&e), [a, b]);
        assert_eq!(calls(&e), int(1));
        // False is a present method, so a call error must suppress LT fallback.
        let le = e.runtime.heap.intern(b"__le").unwrap();
        let lt = e.runtime.heap.intern(b"__lt").unwrap();
        for object in [a, b] {
            let mt = e.runtime.heap.metatable(object).unwrap();
            e.runtime.heap.raw_set(mt, le, FALSE_VALUE).unwrap();
            e.runtime.heap.raw_set(mt, lt, method).unwrap();
        }
        configured(&mut e, TRUE_VALUE);
        eval(&mut e, root, a, b).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        assert_eq!(calls(&e), 0);
    }
}

#[test]
fn cross_type_order_is_rejected_by_legacy_vms_and_accepted_by_modern_method_lookup() {
    for &source in NUMBERS {
        for kind in [0, 1] {
            let bytes = source_program(source, kind);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let method = e.register_native(spy).unwrap();
            let a = e.runtime.heap.new_table().unwrap();
            attach(
                &mut e.runtime.heap,
                a,
                if kind == 0 { b"__eq" } else { b"__lt" },
                method,
            );
            for b in [
                0,
                FALSE_VALUE,
                float(2.0),
                e.runtime.heap.intern(b"s").unwrap(),
            ] {
                configured(&mut e, TRUE_VALUE);
                let result = eval(&mut e, root, a, b);
                if kind == 0 {
                    assert!(!result.unwrap());
                    assert_eq!(calls(&e), 0);
                } else if m.header().version == Version::Lua51 || m.header().version.is_luajit() {
                    result.unwrap_err();
                    assert_eq!(calls(&e), 0);
                } else {
                    assert!(result.unwrap());
                    assert_eq!(observed(&e), [a, b]);
                }
            }
        }
    }
}

#[test]
fn comparison_methods_keep_first_result_truthiness_and_ignore_further_results() {
    for &source in NUMBERS {
        for kind in 0..=2 {
            let bytes = source_program(source, kind);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let method = e.register_native(spy).unwrap();
            let a = e.runtime.heap.new_table().unwrap();
            let b = e.runtime.heap.new_table().unwrap();
            let name = [b"__eq".as_slice(), b"__lt", b"__le"][kind as usize];
            let mt = attach(&mut e.runtime.heap, a, name, method);
            e.runtime.heap.set_metatable(b, mt).unwrap();
            for value in [
                0,
                FALSE_VALUE,
                TRUE_VALUE,
                int(0),
                e.runtime.heap.intern(b"").unwrap(),
            ] {
                configured(&mut e, value);
                assert_eq!(
                    eval(&mut e, root, a, b).unwrap(),
                    value != 0 && value != FALSE_VALUE
                );
                assert_eq!(calls(&e), int(1));
            }
            let empty = e.register_native(|_, _| Ok(vec![])).unwrap();
            let key = e.runtime.heap.intern(name).unwrap();
            e.runtime.heap.raw_set(mt, key, empty).unwrap();
            assert!(!eval(&mut e, root, a, b).unwrap());
        }
    }
}

#[test]
fn non_function_comparison_methods_use_their_call_metamethod() {
    for &source in NUMBERS {
        let bytes = source_program(source, 0);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let method = e.register_native(spy).unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, FALSE_VALUE, b"__call", method);
        let mt = attach(&mut e.runtime.heap, a, b"__eq", FALSE_VALUE);
        e.runtime.heap.set_metatable(b, mt).unwrap();
        configured(&mut e, TRUE_VALUE);
        assert!(eval(&mut e, root, a, b).unwrap());
        assert_eq!(observed(&e), [FALSE_VALUE, a, b]);
    }
}

#[test]
fn string_constant_comparison_forms_resolve_both_rk_sides_and_luajit_negation() {
    for &source in NUMBERS {
        let original = LuaModule::parse(source).unwrap();
        let v = original.header().version;
        let k = key_index(&original);
        let variants = if v.is_luajit() {
            vec![(0, false, Code::LjIseqs), (0, false, Code::LjIsnes)]
        } else if v == Version::Lua54 {
            vec![(0, false, Code::Eqk)]
        } else {
            (0..=2)
                .flat_map(|kind| [false, true].map(move |left| (kind, left, code(v, kind))))
                .collect()
        };
        for (kind, left_constant, cmp) in variants {
            let bytes = patched_root(source, |m| {
                let mut words = comparison_program(m, code(v, kind));
                let fields = if v.is_luajit() {
                    vec![0, k]
                } else if v == Version::Lua54 {
                    vec![0, k, 0, 1]
                } else if left_constant {
                    vec![1, k + 256, 1]
                } else {
                    vec![1, 0, k + 256]
                };
                words[3] = word(v, cmp, &fields);
                words
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            for other in [b"short".as_slice(), b"short\0", b"a", b"z"] {
                let value = e.runtime.heap.intern(other).unwrap();
                let order = if left_constant {
                    b"short".as_slice().cmp(other)
                } else {
                    other.cmp(b"short")
                };
                let mut expected = match kind {
                    0 => order.is_eq(),
                    1 => order.is_lt(),
                    _ => order.is_le(),
                };
                if cmp == Code::LjIsnes {
                    expected = !expected;
                }
                assert_eq!(
                    eval(&mut e, root, value, value).unwrap(),
                    expected,
                    "{v:?} {cmp:?} left={left_constant}"
                );
            }
        }
    }
}

#[test]
fn lua54_immediate_order_methods_receive_the_encoded_integer_or_float_type_and_flip() {
    let source = NUMBERS[3];
    for cmp in [Code::Lti, Code::Lei, Code::Gti, Code::Gei] {
        for is_float in [false, true] {
            let bytes = patched_root(source, |m| {
                let mut words = comparison_program(m, Code::Lt);
                words[3] = word(Version::Lua54, cmp, &[0, 132, i64::from(is_float), 1]);
                words
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let method = e.register_native(spy).unwrap();
            let a = e.runtime.heap.new_table().unwrap();
            attach(
                &mut e.runtime.heap,
                a,
                if matches!(cmp, Code::Lei | Code::Gei) {
                    b"__le"
                } else {
                    b"__lt"
                },
                method,
            );
            configured(&mut e, TRUE_VALUE);
            assert!(eval(&mut e, root, a, 0).unwrap());
            let immediate = if is_float { float(5.0) } else { int(5) };
            assert_eq!(
                observed(&e),
                if matches!(cmp, Code::Gti | Code::Gei) {
                    [immediate, a]
                } else {
                    [a, immediate]
                }
            );
        }
    }
}

#[test]
fn lua_jit_negated_object_comparisons_invert_the_completed_predicate() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            for (kind, negated) in [(0, Code::LjIsnev), (1, Code::LjIsge), (2, Code::LjIsgt)] {
                let bytes = patched_root(&source, |m| comparison_program(m, negated));
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let root = r.load_root().unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let method = e.register_native(spy).unwrap();
                let a = e.runtime.heap.new_table().unwrap();
                let b = e.runtime.heap.new_table().unwrap();
                let name = [b"__eq".as_slice(), b"__lt", b"__le"][kind];
                let mt = attach(&mut e.runtime.heap, a, name, method);
                e.runtime.heap.set_metatable(b, mt).unwrap();
                for value in [FALSE_VALUE, TRUE_VALUE] {
                    configured(&mut e, value);
                    assert_eq!(eval(&mut e, root, a, b).unwrap(), value == FALSE_VALUE);
                    assert_eq!(observed(&e), [a, b]);
                }
            }
        }
    }
}

#[test]
fn shared_metatable_equality_and_order_keep_their_distinct_nan_method_rules() {
    for &source in NUMBERS {
        for kind in [0, 1] {
            for shared in [false, true] {
                let bytes = source_program(source, kind);
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let root = r.load_root().unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let callback = e.register_native(spy).unwrap();
                let nan = float(f64::NAN);
                attach(&mut e.runtime.heap, nan, b"__call", callback);
                let a = e.runtime.heap.new_table().unwrap();
                let b = e.runtime.heap.new_table().unwrap();
                let name = if kind == 0 {
                    b"__eq".as_slice()
                } else {
                    b"__lt".as_slice()
                };
                let mt = attach(&mut e.runtime.heap, a, name, nan);
                if shared {
                    e.runtime.heap.set_metatable(b, mt).unwrap();
                } else {
                    attach(&mut e.runtime.heap, b, name, nan);
                }
                configured(&mut e, TRUE_VALUE);
                let matching = if kind == 0 {
                    matches!(m.header().version, Version::Lua51 | Version::Lua52)
                        || m.header().version.is_luajit()
                } else {
                    m.header().version == Version::Lua51 || m.header().version.is_luajit()
                };
                let invoked = !matching || kind == 0 && shared;
                let result = eval(&mut e, root, a, b);
                if invoked {
                    assert!(result.unwrap());
                    assert_eq!(observed(&e), [nan, a, b]);
                } else if kind == 0 {
                    assert!(!result.unwrap());
                } else {
                    result.unwrap_err();
                }
                assert_eq!(calls(&e), if invoked { int(1) } else { 0 });
            }
        }
    }
}

static COLLATION_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn reverse_collation(v: Version, a: &[u8], b: &[u8]) -> Result<Ordering, EnvironmentError> {
    assert!(!v.is_luajit());
    assert_eq!(a, b"a\0x");
    assert_eq!(b, b"a\0y");
    COLLATION_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(b.cmp(a))
}
#[test]
fn puc_collation_is_an_explicit_single_invocation_binding_and_luajit_and_equality_bypass_it() {
    COLLATION_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
    for &source in NUMBERS {
        for kind in 0..=2 {
            let bytes = source_program(source, kind);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let a = r.heap.intern(b"a\0x").unwrap();
            let b = r.heap.intern(b"a\0y").unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            e.string_order = reverse_collation;
            assert_eq!(
                eval(&mut e, root, a, b).unwrap(),
                kind != 0 && m.header().version.is_luajit()
            );
        }
    }
    assert_eq!(
        COLLATION_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        8
    );
}

fn refused_collation(_v: Version, _a: &[u8], _b: &[u8]) -> Result<Ordering, EnvironmentError> {
    Err(EnvironmentError::failure(
        "test collation",
        "target library refused",
    ))
}
#[test]
fn comparison_failures_preserve_operands_control_slots_and_structured_reports() {
    for guest in [false, true] {
        let bytes = source_program(NUMBERS[3], 1);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let (a, b) = if guest {
            let a = e.runtime.heap.new_table().unwrap();
            let b = e.runtime.heap.new_table().unwrap();
            let callback = e
                .register_native(|_, _| {
                    Err(EnvironmentError::architectural_fault(
                        architectura_core::FaultKind::software("LUA_TEST_COMPARISON"),
                    ))
                })
                .unwrap();
            attach(&mut e.runtime.heap, a, b"__lt", callback);
            (a, b)
        } else {
            e.string_order = refused_collation;
            (
                e.runtime.heap.intern(b"a").unwrap(),
                e.runtime.heap.intern(b"b").unwrap(),
            )
        };
        let error = eval(&mut e, root, a, b).unwrap_err();
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.error, error);
        assert_eq!(report.frames.len(), if guest { 2 } else { 1 });
        let execution = report.frames.last().unwrap().execution.as_ref().unwrap();
        assert_eq!(execution.completion.is_ok(), guest);
        let frame = RunConfig::default().frame_base;
        let slot = |index: u64| {
            let mut data = [0; 16];
            for (i, b) in data.iter_mut().enumerate() {
                *b = e
                    .inner
                    .memory_byte(
                        LUA_STATE_SPACE,
                        &architectura::reference::BitVector::from_u64(
                            frame + index * 16 + i as u64,
                            64,
                        )
                        .unwrap(),
                    )
                    .unwrap();
            }
            u128::from_le_bytes(data)
        };
        assert_eq!(
            [slot(0), slot(1), slot(2), slot(3)],
            [a, b, FALSE_VALUE, TRUE_VALUE]
        );
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn equality_ignores_function_and_boolean_eq_fields_but_order_uses_their_shared_type_methods() {
    for &source in NUMBERS {
        for kind in [0, 1] {
            let bytes = source_program(source, kind);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let native = e.register_native(spy).unwrap();
            let sa = e.runtime.heap.intern(b"a").unwrap();
            let sb = e.runtime.heap.intern(b"b").unwrap();
            for (a, b) in [(root, native), (FALSE_VALUE, TRUE_VALUE), (sa, sb)] {
                attach(
                    &mut e.runtime.heap,
                    a,
                    if kind == 0 { b"__eq" } else { b"__lt" },
                    native,
                );
                configured(
                    &mut e,
                    if kind == 1 && a == sa {
                        FALSE_VALUE
                    } else {
                        TRUE_VALUE
                    },
                );
                assert_eq!(eval(&mut e, root, a, b).unwrap(), kind == 1);
                assert_eq!(calls(&e), if kind == 1 && a != sa { int(1) } else { 0 });
                if kind == 1 && a != sa {
                    assert_eq!(observed(&e), [a, b]);
                }
            }
        }
    }
}

#[test]
fn lua_comparison_methods_execute_lifted_closures_under_the_shared_depth_budget() {
    use architectura::reference::BitVector;
    for &source in COMMON {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let (new, child) = first_child(&m);
        let mut root = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[0])]
        } else {
            vec![]
        };
        root.extend(comparison_program(&m, code(v, 0)));
        let site = m.prototypes()[m.root_index()].code_offset() as u64 + root.len() as u64 * 4;
        root.push(new.instruction().encode().unwrap());
        root.extend(new.payload().iter().map(|i| i.encode().unwrap()));
        let mut body = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[1])]
        } else {
            vec![]
        };
        // The second comparison operand is the method's first vararg. It is a
        // table, so its first returned result has Lua's true truth value.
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
        let bytes = patch_functions(source, &[(m.root_index(), root), (child, body)]);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        r.bind_activation(0x2000, root).unwrap();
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
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        let mt = attach(&mut e.runtime.heap, a, b"__eq", method);
        e.runtime.heap.set_metatable(b, mt).unwrap();
        assert!(eval(&mut e, root, a, b).unwrap());
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
        assert_eq!(e.runtime.active_frames().count(), 0);
        e.run(
            root,
            &[a, b],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
    }
}

#[test]
fn two_rk_string_operands_resolve_independently_without_numeric_fallback() {
    for &source in &NUMBERS[..3] {
        for kind in 0..=2 {
            let original = LuaModule::parse(source).unwrap();
            let v = original.header().version;
            let k = key_index(&original) + 256;
            let bytes = patched_root(source, |m| {
                let mut words = comparison_program(m, code(v, kind));
                words[3] = word(v, code(v, kind), &[1, k, k]);
                words
            });
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            assert_eq!(eval(&mut e, root, 0, 0).unwrap(), kind != 1);
            assert_eq!(e.runtime.last_run.unwrap().peak_depth, 1);
        }
    }
}
