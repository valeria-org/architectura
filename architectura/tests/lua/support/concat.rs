use super::metatables::attach;
use super::*;
use architectura::reference::BitVector;

fn sources() -> Vec<Vec<u8>> {
    let mut all: Vec<_> = NUMBERS[..4].iter().map(|s| s.to_vec()).collect();
    for bitops in [false, true] {
        for fr2 in [false, true] {
            all.push(jit_numbers(bitops, fr2));
        }
    }
    all
}
fn operation(v: Version, dst: i64, first: i64, count: i64) -> u32 {
    if v == Version::Lua54 {
        assert_eq!(dst, first);
        word(v, Code::Concat, &[first, count])
    } else {
        word(
            v,
            if v.is_luajit() {
                Code::LjCat
            } else {
                Code::Concat
            },
            &[dst, first, first + count - 1],
        )
    }
}
fn program(m: &LuaModule<'_>, count: i64, alias: bool, open_return: bool) -> Vec<u32> {
    let v = m.header().version;
    let dst = if alias || v == Version::Lua54 {
        0
    } else {
        count
    };
    vec![
        word(
            v,
            if v.is_luajit() {
                Code::LjVarg
            } else {
                Code::Vararg
            },
            &[0, 0, 0],
        ),
        operation(v, dst, 0, count),
        word(
            v,
            if v.is_luajit() {
                if open_return {
                    Code::LjRetm
                } else {
                    Code::LjRet1
                }
            } else {
                Code::Return
            },
            &[
                dst,
                if open_return { 0 } else { 2 },
                i64::from(v == Version::Lua54),
            ][..if v.is_luajit() { 2 } else { 3 }],
        ),
    ]
}

#[test]
fn guest_concat_resumes_multiple_metamethods_without_repeating_pairs() {
    for source in sources().into_iter().skip(1) {
        let bytes = patched_root(&source, |m| program(m, 3, true, false));
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        let c = e.runtime.heap.new_table().unwrap();
        let first = e.runtime.heap.new_table().unwrap();
        let second = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, a, b"__concat", yield_function);
        attach(&mut e.runtime.heap, b, b"__concat", yield_function);
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        assert_eq!(
            e.run(resume, &[thread, a, b, c], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, b, c],
            "{:?}",
            module.header().version
        );
        e.runtime.heap.set_metatable(b, 0).unwrap();
        e.collect_garbage(&[thread, entry, create, resume, b, c, first, second])
            .unwrap();
        assert_eq!(
            e.run(resume, &[thread, first], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, a, first],
            "{:?}",
            module.header().version
        );
        e.runtime.heap.set_metatable(a, 0).unwrap();
        assert_eq!(
            e.run(resume, &[thread, second], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, second],
            "{:?}",
            module.header().version
        );
    }
}

#[test]
fn guest_concat_resumes_after_intermediate_primitive_join() {
    for source in sources().into_iter().skip(1) {
        let bytes = patched_root(&source, |m| program(m, 4, true, false));
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        let x = e.runtime.heap.intern(b"x").unwrap();
        let y = e.runtime.heap.intern(b"y").unwrap();
        let z = e.runtime.heap.intern(b"z").unwrap();
        let final_value = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, a, b"__concat", yield_function);
        attach(&mut e.runtime.heap, b, b"__concat", yield_function);
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        assert_eq!(
            e.run(resume, &[thread, a, x, y, b], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, y, b],
            "{:?}",
            module.header().version
        );
        let second_yield = e.run(resume, &[thread, z], RunConfig::default()).unwrap();
        assert_eq!(second_yield[0], TRUE_VALUE, "{:?}", module.header().version);
        assert_eq!(second_yield[1], a, "{:?}", module.header().version);
        assert_eq!(
            e.runtime.heap.string(second_yield[2]).unwrap(),
            b"xz",
            "{:?}",
            module.header().version
        );
        assert_eq!(
            e.run(resume, &[thread, final_value], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, final_value],
            "{:?}",
            module.header().version
        );
    }
}

#[test]
fn lua51_concat_metamethod_remains_nonyieldable() {
    let bytes = patched_root(NUMBERS[0], |m| program(m, 2, true, false));
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.vm_errors = VmErrorPolicy::Lua51;
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let a = e.runtime.heap.new_table().unwrap();
    let b = e.runtime.heap.new_table().unwrap();
    attach(&mut e.runtime.heap, a, b"__concat", yield_function);
    let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    let result = e
        .run(resume, &[thread, a, b], RunConfig::default())
        .unwrap();
    assert_eq!(result[0], FALSE_VALUE);
    assert_eq!(
        e.runtime.heap.string(result[1]).unwrap(),
        b"attempt to yield across a C-call boundary"
    );
}

#[test]
fn guest_concat_reports_an_error_after_resuming_a_prior_method() {
    for (source, policy) in [
        (NUMBERS[2], VmErrorPolicy::Lua53),
        (NUMBERS[4], VmErrorPolicy::LuaJit21),
    ] {
        let bytes = patched_root(source, |m| program(m, 3, true, false));
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        e.vm_errors = policy;
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        let c = e.runtime.heap.new_table().unwrap();
        let first = e.runtime.heap.new_table().unwrap();
        attach(&mut e.runtime.heap, b, b"__concat", yield_function);
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        assert_eq!(
            e.run(resume, &[thread, a, b, c], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, b, c]
        );
        let result = e
            .run(resume, &[thread, first], RunConfig::default())
            .unwrap();
        assert_eq!(result[0], FALSE_VALUE, "{:?}", module.header().version);
        assert!(
            e.runtime
                .heap
                .string(result[1])
                .unwrap()
                .windows(b"concatenate".len())
                .any(|part| part == b"concatenate"),
            "{:?}",
            module.header().version
        );
    }
}

#[test]
fn jit_yielded_concat_preserves_open_return_count() {
    let source = jit_numbers(false, false);
    let bytes = patched_root(&source, |m| program(m, 2, true, true));
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let a = e.runtime.heap.new_table().unwrap();
    let b = e.runtime.heap.new_table().unwrap();
    attach(&mut e.runtime.heap, a, b"__concat", yield_function);
    for n in [0, 1, 3] {
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        assert_eq!(
            e.run(
                resume,
                &[thread, a, b, FALSE_VALUE, TRUE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            vec![TRUE_VALUE, a, b]
        );
        let mut args = vec![thread];
        args.extend([TRUE_VALUE; 3].into_iter().take(n));
        let result = e.run(resume, &args, RunConfig::default()).unwrap();
        let mut expected = vec![TRUE_VALUE];
        expected.extend_from_slice(&[TRUE_VALUE, b, FALSE_VALUE][..n]);
        assert_eq!(result, expected);
    }
}
fn slot(e: &ConcreteEnvironment, frame: u64, index: u64) -> u128 {
    let mut bytes = [0; 16];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = e
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame + index * 16 + i as u64, 64).unwrap(),
            )
            .unwrap();
    }
    u128::from_le_bytes(bytes)
}
fn observation(e: &RuntimeEnvironment<'_, '_, ConcreteEnvironment>, index: i64) -> u128 {
    e.runtime
        .heap
        .raw_get(e.runtime.globals(), int(index))
        .unwrap()
}
fn record(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, index: i64, value: u128) {
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), int(index), value)
        .unwrap();
}
fn spy(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let n = observation(e, 100) as u64;
    record(e, 100, int(n as i64 + 1));
    assert_eq!(args.len(), 2);
    record(e, 110 + n as i64 * 2, args[0]);
    record(e, 111 + n as i64 * 2, args[1]);
    let frame = RunConfig::default().frame_base;
    for i in 0..4 {
        record(e, 130 + n as i64 * 4 + i, slot(&e.inner, frame, i as u64));
    }
    Ok(vec![observation(e, 101), FALSE_VALUE])
}

#[test]
fn binary_strings_concatenate_in_all_dialects_and_aliasing_layouts() {
    for source in sources() {
        for alias in [false, true] {
            let bytes = patched_root(&source, |m| program(m, 4, alias, false));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let parts = [b"a\0".as_slice(), b"", b"\xff", &[b'x'; 512]];
            let args: Vec<_> = parts.iter().map(|s| r.heap.intern(s).unwrap()).collect();
            let expected = parts.concat();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let result = e.run(entry, &args, RunConfig::default()).unwrap();
            assert_eq!(e.runtime.heap.string(result[0]).unwrap(), expected);
            assert_eq!(
                slot(&e.inner, RunConfig::default().frame_base, 0),
                result[0]
            );
            assert_eq!(e.runtime.active_frames().count(), 0);
        }
    }
}

#[test]
fn numbers_use_dialect_text_and_only_puc_converts_operand_slots_in_place() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 3, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let modern = matches!(v, Version::Lua53 | Version::Lua54);
        let bypass = e
            .register_native(|_, _| panic!("primitive concatenation bypasses number methods"))
            .unwrap();
        attach(&mut e.runtime.heap, float(1.0), b"__tostring", bypass);
        let mt = e.runtime.heap.metatable(float(1.0)).unwrap();
        let field = e.runtime.heap.intern(b"__concat").unwrap();
        e.runtime.heap.raw_set(mt, field, bypass).unwrap();
        let args = [
            if modern { int(i64::MAX) } else { float(12.0) },
            float(-0.0),
            float(1.25),
        ];
        let expected = if modern {
            b"9223372036854775807-0.01.25".as_slice()
        } else {
            b"12-01.25"
        };
        let result = e.run(entry, &args, RunConfig::default()).unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), expected);
        for i in [1u64, 2] {
            let value = slot(&e.inner, RunConfig::default().frame_base, i);
            if v.is_luajit() {
                assert_eq!(value, args[i as usize]);
            } else {
                assert_eq!(value >> 64, 4);
            }
        }
    }
}

#[test]
fn method_chains_are_right_associative_and_use_left_then_right_selection() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 3, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let a = e.runtime.heap.new_table().unwrap();
        let b = e.runtime.heap.new_table().unwrap();
        let c = e.runtime.heap.new_table().unwrap();
        let result = e.runtime.heap.intern(b"method result").unwrap();
        let method = e.register_native(spy).unwrap();
        attach(&mut e.runtime.heap, a, b"__concat", method);
        attach(&mut e.runtime.heap, c, b"__concat", method);
        record(&mut e, 100, 0);
        record(&mut e, 101, result);
        assert_eq!(
            e.run(entry, &[a, b, c], RunConfig::default()).unwrap(),
            [result]
        );
        assert_eq!(observation(&e, 100), int(2));
        assert_eq!([observation(&e, 110), observation(&e, 111)], [b, c]);
        assert_eq!([observation(&e, 112), observation(&e, 113)], [a, result]);
        // The first result is committed before the second callback runs.
        assert_eq!(observation(&e, 135), result);
        let own = e.register_native(|_, _| Ok(vec![FALSE_VALUE])).unwrap();
        attach(&mut e.runtime.heap, b, b"__concat", own);
        record(&mut e, 100, 0);
        assert_eq!(
            e.run(entry, &[a, b, c], RunConfig::default()).unwrap(),
            [result]
        );
        assert_eq!(observation(&e, 100), int(1));
        assert_eq!(
            [observation(&e, 110), observation(&e, 111)],
            [a, FALSE_VALUE]
        );
    }
}

#[test]
fn primitive_string_groups_bypass_methods_and_run_before_left_method_calls() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 4, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let text = r.heap.intern(b"x").unwrap();
        let result = r.heap.intern(b"final").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let method = e.register_native(spy).unwrap();
        attach(&mut e.runtime.heap, a, b"__concat", method);
        attach(&mut e.runtime.heap, text, b"__concat", method);
        record(&mut e, 100, 0);
        record(&mut e, 101, result);
        let args = [a, text, float(2.0), float(3.0)];
        assert_eq!(e.run(entry, &args, RunConfig::default()).unwrap(), [result]);
        assert_eq!(observation(&e, 100), int(1));
        let grouped = observation(&e, 111);
        assert_eq!(
            e.runtime.heap.string(grouped).unwrap(),
            if matches!(v, Version::Lua53 | Version::Lua54) {
                b"x2.03.0".as_slice()
            } else {
                b"x23"
            }
        );
        assert_eq!(observation(&e, 131), grouped);
        assert_eq!(
            observation(&e, 132) >> 64,
            if v.is_luajit() { 3 } else { 4 }
        );
    }
}

#[test]
fn empty_method_results_pad_nil_and_present_false_methods_use_call_resolution() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 2, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let b = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let empty = e.register_native(|_, _| Ok(vec![])).unwrap();
        attach(&mut e.runtime.heap, a, b"__concat", empty);
        assert_eq!(e.run(entry, &[a, b], RunConfig::default()).unwrap(), [0]);
        attach(&mut e.runtime.heap, a, b"__concat", FALSE_VALUE);
        e.run(entry, &[a, b], RunConfig::default()).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::TypeError));
        let callback = e
            .register_native(|_, args| {
                assert_eq!(args.len(), 3);
                assert_eq!(args[0], FALSE_VALUE);
                Ok(vec![TRUE_VALUE])
            })
            .unwrap();
        attach(&mut e.runtime.heap, FALSE_VALUE, b"__call", callback);
        assert_eq!(
            e.run(entry, &[a, b], RunConfig::default()).unwrap(),
            [TRUE_VALUE]
        );
    }
}

#[test]
fn concatenation_top_transitions_are_visible_to_following_open_returns() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 2, true, true));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.intern(b"a").unwrap();
        let b = r.heap.intern(b"b").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let result = e
            .run(entry, &[a, b, TRUE_VALUE], RunConfig::default())
            .unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"ab");
        let expected = match v {
            Version::Lua54 => 1,
            Version::Lua51 => 3,
            Version::Lua52 | Version::Lua53 => {
                usize::from(m.prototypes()[m.root_index()].max_stack_size)
            }
            _ => 3,
        };
        assert_eq!(result.len(), expected);
    }
}

fn refused(_: Version, _: u128) -> Result<Vec<u8>, EnvironmentError> {
    Err(EnvironmentError::unsupported(
        "test number formatter",
        "refused",
    ))
}
#[test]
fn library_refusal_keeps_the_destination_and_missing_methods_fault() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 2, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        e.number_string = refused;
        e.run(entry, &[float(1.0), float(2.0)], RunConfig::default())
            .unwrap_err();
        assert_eq!(
            slot(&e.inner, RunConfig::default().frame_base, 0),
            float(1.0)
        );
        assert!(matches!(
            e.runtime.last_failure.as_ref().unwrap().error,
            EnvironmentError::Unsupported { .. }
        ));
        e.run(entry, &[FALSE_VALUE, TRUE_VALUE], RunConfig::default())
            .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::ConcatError));
    }
}

#[test]
fn lua53_and_lua54_can_disable_numeric_string_coercion_without_disabling_methods() {
    for &source in &NUMBERS[2..4] {
        let bytes = patched_root(source, |m| program(m, 2, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        e.puc_number_to_string = false;
        e.number_string = refused;
        let a = int(12);
        let b = float(3.5);
        e.run(entry, &[a, b], RunConfig::default()).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::ConcatError));
        let callback = e
            .register_native(|_, args| {
                assert_eq!(args, [int(12), float(3.5)]);
                Ok(vec![TRUE_VALUE])
            })
            .unwrap();
        attach(&mut e.runtime.heap, a, b"__concat", callback);
        assert_eq!(
            e.run(entry, &[a, b], RunConfig::default()).unwrap(),
            [TRUE_VALUE]
        );
    }
}

#[test]
fn number_formatter_matches_the_independent_g14_fixture_and_dialect_suffixes() {
    for line in include_str!("../fixtures/concat-g14.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let (bits, expected) = line.split_once('\t').unwrap();
        let value = FLOAT_TAG | u128::from(u64::from_str_radix(bits, 16).unwrap());
        for &v in Version::ALL {
            let mut expected = expected.to_owned();
            if matches!(v, Version::Lua53 | Version::Lua54)
                && expected.bytes().all(|b| b == b'-' || b.is_ascii_digit())
            {
                expected.push_str(".0");
            }
            assert_eq!(
                c_locale_number_string(v, value).unwrap(),
                expected.as_bytes(),
                "{v:?} {bits}"
            );
        }
    }
    for n in [i64::MIN, i64::MAX, 0, 9007199254740993] {
        assert_eq!(
            c_locale_number_string(Version::Lua54, int(n)).unwrap(),
            n.to_string().as_bytes()
        );
    }
    assert_eq!(
        c_locale_number_string(Version::LuaJit21, float(-f64::NAN)).unwrap(),
        b"nan"
    );
    assert_eq!(
        c_locale_number_string(Version::Lua54, float(-f64::NAN)).unwrap(),
        b"-nan"
    );
    assert_eq!(
        c_locale_number_string(Version::Lua54, float(f64::INFINITY)).unwrap(),
        b"inf"
    );
    assert!(c_locale_number_string(Version::Lua54, TRUE_VALUE).is_err());
}

#[test]
fn luajit_cat_preserves_both_opcode_dialects_byte_orders_and_frame_layouts() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for order in [flua::Endianness::Little, flua::Endianness::Big] {
            for fr2 in [false, true] {
                let words = [
                    word(v, Code::LjVarg, &[1, 2, 1]),
                    operation(v, 2, 0, 2),
                    word(v, Code::LjRet1, &[2, 2]),
                ];
                let bytes = list_chunk::chunk(v, order, fr2, &words, 1);
                let m = LuaModule::parse(&bytes).unwrap();
                let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
                let entry = r.load_root().unwrap();
                let a = r.heap.intern(b"a\0").unwrap();
                let b = r.heap.intern(b"\xffb").unwrap();
                let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
                let result = e.run(entry, &[a, b], RunConfig::default()).unwrap();
                assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"a\0\xffb");
            }
        }
    }
}

#[test]
fn lua_concat_methods_run_their_vararg_body_and_share_the_call_depth_limit() {
    for &source in COMMON {
        let initial = LuaModule::parse(source).unwrap();
        let v = initial.header().version;
        let (new, child) = first_child(&initial);
        let mut root = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[0])]
        } else {
            vec![]
        };
        root.extend(program(&initial, 2, true, false));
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
        attach(&mut e.runtime.heap, a, b"__concat", method);
        assert_eq!(e.run(entry, &[a, b], RunConfig::default()).unwrap(), [b]);
        assert_eq!(e.runtime.last_run.unwrap().peak_depth, 2);
        e.run(
            entry,
            &[a, b],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
        assert_eq!(slot(&e.inner, RunConfig::default().frame_base, 0), a);
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn later_method_failures_preserve_completed_groups_and_prior_method_results() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 4, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.new_table().unwrap();
        let b = r.heap.new_table().unwrap();
        let x = r.heap.intern(b"x").unwrap();
        let y = r.heap.intern(b"y").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let first = e
            .register_native(|_, args| {
                assert_eq!(args.len(), 2);
                Ok(vec![FALSE_VALUE])
            })
            .unwrap();
        let last = e
            .register_native(|_, _| {
                Err(EnvironmentError::architectural_fault(
                    architectura_core::FaultKind::software("LUA_TEST_CONCAT"),
                ))
            })
            .unwrap();
        attach(&mut e.runtime.heap, b, b"__concat", first);
        attach(&mut e.runtime.heap, a, b"__concat", last);
        e.run(entry, &[a, b, x, y], RunConfig::default())
            .unwrap_err();
        let frame = RunConfig::default().frame_base;
        assert_eq!(slot(&e.inner, frame, 0), a);
        assert_eq!(slot(&e.inner, frame, 1), FALSE_VALUE);
        assert_eq!(
            e.runtime.heap.string(slot(&e.inner, frame, 2)).unwrap(),
            b"xy"
        );
        assert_eq!(slot(&e.inner, frame, 3), y);
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.frames.len(), 2);
        let f = report.frames.last().unwrap();
        assert_eq!(f.instruction, f.origin);
        assert!(f.execution.is_some());
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn admission_failures_keep_puc_numeric_conversions_but_jit_keeps_original_numeric_slots() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 3, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let limit = if v.is_luajit() {
            2
        } else if matches!(v, Version::Lua53 | Version::Lua54) {
            9
        } else {
            3
        };
        let mut r = LuaRuntime::new(
            &m,
            HeapLimits {
                string_bytes: limit,
                ..HeapLimits::default()
            },
        )
        .unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let args = [float(1.0), float(2.0), float(3.0)];
        e.run(entry, &args, RunConfig::default()).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::StringLimit));
        assert!(matches!(
            e.runtime.last_failure.as_ref().unwrap().error,
            EnvironmentError::Failure { .. }
        ));
        for (i, &arg) in args.iter().enumerate() {
            let value = slot(&e.inner, RunConfig::default().frame_base, i as u64);
            if v.is_luajit() {
                assert_eq!(value, arg);
            } else {
                assert_eq!(
                    e.runtime.heap.string(value).unwrap(),
                    c_locale_number_string(v, arg).unwrap()
                );
            }
        }
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn empty_string_fast_paths_preserve_the_dialect_intermediate_slots() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 3, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let a = r.heap.intern(b"a").unwrap();
        let empty = r.heap.intern(b"").unwrap();
        let b = r.heap.intern(b"b").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let result = e.run(entry, &[a, empty, b], RunConfig::default()).unwrap();
        assert_eq!(e.runtime.heap.string(result[0]).unwrap(), b"ab");
        assert_eq!(
            slot(&e.inner, RunConfig::default().frame_base, 1),
            if v == Version::Lua51 || v.is_luajit() {
                empty
            } else {
                b
            }
        );
        let before = e.runtime.heap.object_count();
        assert_eq!(
            e.run(entry, &[empty, a, empty], RunConfig::default())
                .unwrap(),
            [a]
        );
        assert_eq!(e.runtime.heap.object_count(), before);
    }
}

static FORMAT_ORDER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn binary_formatter(_: Version, value: u128) -> Result<Vec<u8>, EnvironmentError> {
    let n = f64::from_bits(value as u64) as u64;
    #[allow(deprecated)]
    FORMAT_ORDER
        .fetch_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |old| Some(old * 10 + n),
        )
        .unwrap();
    Ok(vec![n as u8, 0])
}
#[test]
fn number_library_binding_runs_once_per_conversion_in_dialect_order_and_preserves_binary_bytes() {
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 3, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let entry = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        e.number_string = binary_formatter;
        FORMAT_ORDER.store(0, std::sync::atomic::Ordering::SeqCst);
        let result = e
            .run(
                entry,
                &[float(1.0), float(2.0), float(3.0)],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(
            e.runtime.heap.string(result[0]).unwrap(),
            &[1, 0, 2, 0, 3, 0]
        );
        assert_eq!(
            FORMAT_ORDER.load(std::sync::atomic::Ordering::SeqCst),
            if v.is_luajit() { 123 } else { 321 }
        );
    }
}

#[test]
fn store_faults_retain_only_completed_conversions_and_group_writes() {
    use architectura::reference::{FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault};
    use std::num::NonZeroUsize;
    for source in sources() {
        let bytes = patched_root(&source, |m| program(m, 3, true, false));
        let m = LuaModule::parse(&bytes).unwrap();
        let v = m.header().version;
        let size = usize::from(m.prototypes()[m.root_index()].max_stack_size);
        let args = [float(1.0), float(2.0), float(3.0)];
        for failed in 1..=if v.is_luajit() { 2 } else { 5 } {
            let ordinal = size + 3 + failed;
            let fault = architectura_core::FaultKind::software("LUA_TEST_CONCAT_STORE");
            let inner = FaultInjectingEnvironment::new(
                ConcreteEnvironment::new(),
                NthMemoryFault::stores(NonZeroUsize::new(ordinal).unwrap(), fault),
            );
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(inner, r);
            let error = e.run(entry, &args, RunConfig::default()).unwrap_err();
            assert_eq!(
                error,
                EnvironmentError::architectural_memory_fault(
                    fault,
                    MemoryAccessKind::Store,
                    ordinal
                )
            );
            let frame = RunConfig::default().frame_base;
            for (i, &arg) in args.iter().enumerate() {
                let value = slot(e.inner.inner(), frame, i as u64);
                if i == 0 && failed == if v.is_luajit() { 2 } else { 5 } {
                    assert_eq!(
                        e.runtime.heap.string(value).unwrap(),
                        if matches!(v, Version::Lua53 | Version::Lua54) {
                            b"1.02.03.0".as_slice()
                        } else {
                            b"123"
                        }
                    );
                } else if !v.is_luajit() && 3 - i < failed {
                    assert_eq!(
                        e.runtime.heap.string(value).unwrap(),
                        c_locale_number_string(v, arg).unwrap()
                    );
                } else {
                    assert_eq!(value, arg);
                }
            }
            assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
            assert!(e.runtime.last_failure.as_ref().unwrap().frames[0]
                .execution
                .is_some());
            assert_eq!(e.runtime.active_frames().count(), 0);
        }
    }
}

#[test]
fn jit_concat_metamethods_publish_actual_counts_to_following_retm() {
    for bitops in [false, true] {
        for fr2 in [false, true] {
            let source = jit_numbers(bitops, fr2);
            let bytes = patched_root(&source, |m| program(m, 2, true, true));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let a = r.heap.new_table().unwrap();
            let b = r.heap.new_table().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            let callback = e
                .register_native(|e, _| {
                    let n = observation(e, 102) as u64;
                    Ok(vec![TRUE_VALUE; n as usize])
                })
                .unwrap();
            attach(&mut e.runtime.heap, a, b"__concat", callback);
            for n in [0, 1, 3] {
                record(&mut e, 102, int(n));
                let result = e
                    .run(
                        entry,
                        &[a, b, FALSE_VALUE, TRUE_VALUE],
                        RunConfig::default(),
                    )
                    .unwrap();
                assert_eq!(result, [TRUE_VALUE, b, FALSE_VALUE][..n as usize]);
            }
        }
    }
}
