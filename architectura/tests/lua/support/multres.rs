//! Cross-activation LuaJIT MULTRES tests, through lifted bytecode throughout.
use super::metatables::attach;
use super::*;
use flua::Endianness;

fn layouts(mut test: impl FnMut(Version, Endianness, bool)) {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [Endianness::Little, Endianness::Big] {
            for fr2 in [false, true] {
                test(v, order, fr2);
            }
        }
    }
}
fn uleb(mut n: usize, out: &mut Vec<u8>) {
    loop {
        let b = n as u8 & 127;
        n >>= 7;
        out.push(b | if n == 0 { 0 } else { 128 });
        if n == 0 {
            return;
        }
    }
}
// Stripped vararg prototypes, no captures, 16 slots. The root optionally owns
// one child; both pools include TSETM's encoded numeric start index (one).
fn chunk(v: Version, order: Endianness, fr2: bool, root: &[u32], child: &[u32]) -> Vec<u8> {
    let mut bytes = vec![
        0x1b,
        b'L',
        b'J',
        2,
        2 | u8::from(order == Endianness::Big)
            | if fr2 { 8 } else { 0 }
            | if v == Version::LuaJit21BitOps { 16 } else { 0 },
    ];
    for (words, has_child) in [(child, false), (root, !child.is_empty())] {
        if words.is_empty() {
            continue;
        }
        let mut p = vec![2 | u8::from(has_child), 0, 16, 0, u8::from(has_child), 1];
        uleb(words.len(), &mut p);
        for w in words {
            p.extend(if order == Endianness::Little {
                w.to_le_bytes()
            } else {
                w.to_be_bytes()
            });
        }
        if has_child {
            p.push(0); // KGC_CHILD, referring to the preceding prototype.
        }
        uleb(3, &mut p);
        uleb(0x43300000, &mut p);
        uleb(p.len(), &mut bytes);
        bytes.extend(p);
    }
    bytes.push(0);
    bytes
}
fn constants(v: Version) -> Vec<u32> {
    vec![
        word(v, Code::LjKshort, &[0, 11]),
        word(v, Code::LjKshort, &[1, 22]),
        word(v, Code::LjKshort, &[2, 33]),
    ]
}
fn rets(v: Version, first: i64) -> u32 {
    word(v, Code::LjRetm, &[first, 0])
}
fn vargs(v: Version, first: i64) -> u32 {
    word(v, Code::LjVarg, &[first, 0, 0])
}

#[test]
fn ordinary_lua_callees_inherit_multres_and_fixed_varargs_leave_it_unchanged() {
    layouts(|v, order, fr2| {
        let mut child = constants(v);
        child.push(word(v, Code::LjVarg, &[8, 2, 0])); // fixed, nil-padded
        child.push(rets(v, 0));
        let root = [
            vargs(v, 8),
            word(v, Code::LjFnew, &[0, 0]),
            word(v, Code::LjCall, &[0, 0, 1]),
            rets(v, 0),
        ];
        let bytes = chunk(v, order, fr2, &root, &child);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        for n in [0, 1, 3] {
            assert_eq!(
                e.run(entry, &vec![TRUE_VALUE; n], RunConfig::default())
                    .unwrap(),
                [float(11.0), float(22.0), float(33.0)][..n]
            );
        }
    });
}

#[test]
fn lua_tail_callees_inherit_the_relocated_argument_count() {
    layouts(|v, order, fr2| {
        let offset = if fr2 { 2 } else { 1 };
        let mut child = constants(v);
        child.push(rets(v, 0));
        for multiple in [false, true] {
            let root = [
                vargs(v, offset + i64::from(multiple)),
                word(v, Code::LjKpri, &[offset, 1]),
                word(v, Code::LjFnew, &[0, 0]),
                word(
                    v,
                    if multiple {
                        Code::LjCallmt
                    } else {
                        Code::LjCallt
                    },
                    &[0, if multiple { 1 } else { 3 }],
                ),
            ];
            let bytes = chunk(v, order, fr2, &root, &child);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let expected = if multiple { 3 } else { 2 };
            assert_eq!(
                e.run(entry, &[TRUE_VALUE; 2], RunConfig::default())
                    .unwrap(),
                [float(11.0), float(22.0), float(33.0)][..expected]
            );
            assert_eq!(e.runtime.last_run.unwrap().peak_depth, 1);
            assert_eq!(e.runtime.last_run.unwrap().tail_calls, 1);
        }
    });
}

fn counted(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let count = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), int(100))
        .unwrap() as u64;
    Ok(vec![TRUE_VALUE; count as usize])
}
fn configure(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, count: usize) {
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), int(100), int(count as i64))
        .unwrap();
}
fn operation(v: Version, kind: usize) -> Vec<u32> {
    match kind {
        0 => vec![word(v, Code::LjTgetv, &[7, 0, 1])],
        1 => vec![word(v, Code::LjTsetv, &[2, 0, 1])],
        _ => vec![
            word(
                v,
                [
                    Code::LjIseqv,
                    Code::LjIsnev,
                    Code::LjIslt,
                    Code::LjIsge,
                    Code::LjIsle,
                    Code::LjIsgt,
                ][kind - 2],
                &[0, 1],
            ),
            word(v, Code::LjJmp, &[0, 0]),
        ],
    }
}
fn method_name(kind: usize) -> &'static [u8] {
    match kind {
        0 => b"__index",
        1 => b"__newindex",
        2 | 3 => b"__eq",
        4 | 5 => b"__lt",
        _ => b"__le",
    }
}

#[test]
fn native_metamethod_returns_publish_actual_counts_even_when_results_are_discarded() {
    layouts(|v, order, fr2| {
        for kind in 0..8 {
            let mut root = vec![vargs(v, 0)];
            root.extend(operation(v, kind));
            root.push(rets(v, 0));
            let bytes = chunk(v, order, fr2, &root, &[]);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let a = e.runtime.heap.new_table().unwrap();
            let b = e.runtime.heap.new_table().unwrap();
            let native = e.register_native(counted).unwrap();
            let mt = attach(&mut e.runtime.heap, a, method_name(kind), native);
            e.runtime.heap.set_metatable(b, mt).unwrap();
            let args = [a, b, FALSE_VALUE, TRUE_VALUE, float(9.0)];
            for count in [0, 1, 4] {
                configure(&mut e, count);
                assert_eq!(
                    e.run(entry, &args, RunConfig::default()).unwrap(),
                    args[..count],
                    "{v:?} {order:?} FR2={fr2} kind={kind} count={count}"
                );
            }
        }
    });
}

#[test]
fn absent_methods_and_raw_hits_preserve_the_previous_result_count() {
    layouts(|v, order, fr2| {
        for assignment in [false, true] {
            let mut root = vec![vargs(v, 0)];
            root.extend(operation(v, usize::from(assignment)));
            root.push(rets(v, 0));
            let bytes = chunk(v, order, fr2, &root, &[]);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let a = r.heap.new_table().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let native = e.register_native(counted).unwrap();
            configure(&mut e, 0);
            for attached in [false, true] {
                if attached {
                    attach(
                        &mut e.runtime.heap,
                        a,
                        method_name(usize::from(assignment)),
                        native,
                    );
                    e.runtime.heap.raw_set(a, int(1), FALSE_VALUE).unwrap();
                }
                let args = [a, int(1), TRUE_VALUE];
                assert_eq!(e.run(entry, &args, RunConfig::default()).unwrap(), args);
            }
        }
    });
}

#[test]
fn method_counts_feed_callm_and_tsetm_and_tsetm_keeps_the_count() {
    layouts(|v, order, fr2| {
        for call in [false, true] {
            let mut root = vec![vargs(v, 0), word(v, Code::LjTgetv, &[7, 0, 1])];
            let source = if call {
                if fr2 {
                    4
                } else {
                    3
                }
            } else {
                2
            };
            root.push(if call {
                word(v, Code::LjCallm, &[2, 0, 0])
            } else {
                word(v, Code::LjTsetm, &[2, 0])
            });
            root.push(rets(v, 2));
            let bytes = chunk(v, order, fr2, &root, &[]);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let a = e.runtime.heap.new_table().unwrap();
            let b = e.runtime.heap.new_table().unwrap();
            let native = e.register_native(counted).unwrap();
            attach(&mut e.runtime.heap, a, b"__index", native);
            configure(&mut e, 2);
            let mut args = vec![a, b, FALSE_VALUE, TRUE_VALUE];
            if call {
                let echo = e.register_native(echo).unwrap();
                args.resize(source as usize + 2, 0);
                args[2] = echo;
                args[source as usize] = FALSE_VALUE;
                args[source as usize + 1] = TRUE_VALUE;
            }
            assert_eq!(
                e.run(entry, &args, RunConfig::default()).unwrap(),
                [FALSE_VALUE, TRUE_VALUE]
            );
            if !call {
                assert_eq!(e.runtime.heap.raw_get(b, int(1)).unwrap(), FALSE_VALUE);
                assert_eq!(e.runtime.heap.raw_get(b, int(2)).unwrap(), TRUE_VALUE);
                assert_eq!(e.runtime.heap.raw_get(b, int(3)).unwrap(), 0);
            }
        }
    });
}

#[test]
fn native_reentry_has_a_separate_result_count_context() {
    layouts(|v, order, fr2| {
        let offset = if fr2 { 2 } else { 1 };
        let mut child = constants(v);
        child.push(rets(v, 0));
        let root = [
            vargs(v, 8),
            word(v, Code::LjVarg, &[0, 2, 0]),
            word(v, Code::LjFnew, &[offset, 0]),
            word(v, Code::LjCall, &[0, 0, 2]),
            rets(v, 0),
        ];
        let bytes = chunk(v, order, fr2, &root, &child);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        for caught in [false, true] {
            let native = if caught {
                e.register_native(|e, args| {
                    e.call_function(FALSE_VALUE, &[]).unwrap_err();
                    e.call_function(args[0], &[])
                })
                .unwrap()
            } else {
                e.register_native(trampoline).unwrap()
            };
            // The caller publishes three results; the reentered child's fresh
            // abstract C frame starts at zero, rather than inheriting three.
            assert!(e
                .run(
                    entry,
                    &[native, FALSE_VALUE, TRUE_VALUE],
                    RunConfig::default()
                )
                .unwrap()
                .is_empty());
            assert!(e.runtime.last_failure.is_none());
            assert_eq!(e.runtime.active_frames().count(), 0);
        }
    });
}

#[test]
fn lua_metamethods_share_incoming_counts_and_publish_their_own_final_return() {
    layouts(|v, order, fr2| {
        for case in 0..4 {
            let mut body = if case == 0 {
                constants(v)
            } else {
                vec![vargs(v, 0)]
            };
            if case != 0 {
                body.push(word(v, Code::LjTgetv, &[4, 1, 0]));
            }
            body.push(match case {
                0 => word(v, Code::LjRetm, &[0, 1]),
                1 => word(v, Code::LjRet0, &[0, 1]),
                2 => word(v, Code::LjRet1, &[0, 2]),
                _ => word(v, Code::LjCallt, &[4, 1]),
            });
            let root = [
                vargs(v, 0),
                word(v, Code::LjTgetv, &[7, 0, 1]),
                rets(v, 0),
                word(v, Code::LjFnew, &[0, 0]),
                word(v, Code::LjRet0, &[0, 1]),
            ];
            let bytes = chunk(v, order, fr2, &root, &body);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let child = m.prototypes()[m.root_index()].children()[0];
            r.bind_activation(0x2000, entry).unwrap();
            let method = r
                .create_closure(
                    0x2000,
                    m.root_index(),
                    child,
                    m.prototypes()[m.root_index()].code_offset() as u64 + 12,
                )
                .unwrap();
            r.unbind_activation(0x2000).unwrap(); // these prototypes capture nothing
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let a = e.runtime.heap.new_table().unwrap();
            let b = e.runtime.heap.new_table().unwrap();
            let native = e.register_native(counted).unwrap();
            configure(&mut e, 4);
            attach(&mut e.runtime.heap, a, b"__index", method);
            if case == 3 {
                e.runtime.heap.raw_set(b, a, native).unwrap();
            } else {
                attach(&mut e.runtime.heap, b, b"__index", native);
            }
            let args = [a, b, FALSE_VALUE, TRUE_VALUE, float(9.0)];
            let n = [6, 0, 1, 4][case];
            let expected: Vec<_> = args.into_iter().chain([0]).take(n).collect();
            assert_eq!(
                e.run(entry, &args, RunConfig::default()).unwrap(),
                expected,
                "{v:?} {order:?} FR2={fr2} case={case}"
            );
            assert_eq!(e.runtime.last_run.unwrap().tail_calls, u64::from(case == 3));
        }
    });
}

#[test]
fn fixed_result_padding_and_truncation_do_not_replace_the_actual_count() {
    layouts(|v, order, fr2| {
        for wanted in [0, 1, 5] {
            let root = [
                vargs(v, 0),
                word(v, Code::LjCall, &[0, wanted + 1, 1]),
                rets(v, 0),
            ];
            let bytes = chunk(v, order, fr2, &root, &[]);
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let native = e.register_native(counted).unwrap();
            for count in [0, 2, 4] {
                configure(&mut e, count);
                assert_eq!(
                    e.run(entry, &[native, FALSE_VALUE], RunConfig::default())
                        .unwrap(),
                    vec![TRUE_VALUE; count]
                );
            }
        }
    });
}

#[test]
fn le_fallback_uses_the_reversed_lt_methods_actual_result_count() {
    layouts(|v, order, fr2| {
        let root = [
            vargs(v, 0),
            word(v, Code::LjIsle, &[0, 1]),
            word(v, Code::LjJmp, &[0, 0]),
            rets(v, 0),
        ];
        let bytes = chunk(v, order, fr2, &root, &[]);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        let method = e.register_native(counted).unwrap();
        let mt = attach(&mut e.runtime.heap, a, b"__lt", method);
        e.runtime.heap.set_metatable(b, mt).unwrap();
        let args = [a, b, TRUE_VALUE, FALSE_VALUE];
        for count in [0, 1, 3] {
            configure(&mut e, count);
            assert_eq!(
                e.run(entry, &args, RunConfig::default()).unwrap(),
                args[..count]
            );
        }
    });
}
