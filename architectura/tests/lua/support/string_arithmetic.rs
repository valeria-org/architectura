use super::coercion::Environment;
use super::*;
const NAMES: [&[u8]; 8] = [
    b"__add", b"__sub", b"__mul", b"__mod", b"__pow", b"__div", b"__idiv", b"__unm",
];
fn method<E>(e: &mut RuntimeEnvironment<'_, '_, E>, mt: u128, index: usize) -> u128 {
    let key = e.runtime.heap.intern(NAMES[index]).unwrap();
    e.runtime.heap.raw_get(mt, key).unwrap()
}
#[test]
fn installed_methods_execute_all_eight_numeric_operations_with_natural_tags() {
    for (event, integer, floating) in [
        (6, int(15), 15.0),
        (7, int(9), 9.0),
        (8, int(36), 36.0),
        (9, int(0), 0.0),
        (10, float(1728.0), 1728.0),
        (11, float(4.0), 4.0),
        (12, int(4), 4.0),
        (18, int(-12), -12.0),
    ] {
        for floats in [false, true] {
            let bytes = patched_root(NUMBERS[3], |_| arithmetic::program(Version::Lua54, event));
            let m = LuaModule::parse(&bytes).unwrap();
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let entry = r.load_root().unwrap();
            let a = r.heap.intern(if floats { b"12.0" } else { b"12" }).unwrap();
            let b = r.heap.intern(b"3").unwrap();
            let mut e = RuntimeEnvironment::new(Environment::default(), r);
            e.install_lua54_string_arithmetic().unwrap();
            assert_eq!(
                e.run(entry, &[FALSE_VALUE, a, b], RunConfig::default())
                    .unwrap(),
                vec![if floats { float(floating) } else { integer }],
                "event {event}"
            );
            assert_eq!(arithmetic::slot(&e.inner.state, 1), a);
            assert_eq!(arithmetic::slot(&e.inner.state, 2), b);
        }
    }
}
#[test]
fn string_library_preserves_integer_wrapping_and_float_rounding_boundaries() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    let mt = e.install_lua54_string_arithmetic().unwrap();
    for (index, a, b, want) in [
        (0, "9223372036854775807", "1", int(i64::MIN)),
        (0, "0xffffffffffffffff", "1", int(0)),
        (0, "9223372036854775808", "0", float(9223372036854775808.0)),
        (3, "-7", "3", int(2)),
        (6, "-7", "3", int(-3)),
        (7, "-0.0", "-0.0", float(0.0)),
    ] {
        let a = e.runtime.heap.intern(a.as_bytes()).unwrap();
        let b = e.runtime.heap.intern(b.as_bytes()).unwrap();
        let callback = method(&mut e, mt, index);
        assert_eq!(
            e.run(callback, &[a, b], RunConfig::default()).unwrap(),
            vec![want]
        );
    }
}
#[test]
fn fallback_tries_only_the_original_second_operands_method() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let s = r.heap.intern(b"bad numeric syntax").unwrap();
    let table = r.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let mt = e.install_lua54_string_arithmetic().unwrap();
    let builtin = method(&mut e, mt, 0);
    let callback = e
        .register_native(|_, args| {
            assert_eq!(args.len(), 2);
            Ok(args.to_vec())
        })
        .unwrap();
    metatables::attach(&mut e.runtime.heap, table, b"__add", callback);
    assert_eq!(
        e.run(builtin, &[s, table], RunConfig::default()).unwrap(),
        vec![s]
    );
    assert!(matches!(
        e.run(builtin, &[table, s], RunConfig::default()),
        Err(EnvironmentError::ArchitecturalFault { .. })
    ));
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ArithmeticError));
    assert!(matches!(
        e.run(builtin, &[s, s], RunConfig::default()),
        Err(EnvironmentError::ArchitecturalFault { .. })
    ));
}
#[test]
fn fallback_calls_callable_fields_and_pads_empty_results_to_nil() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let s = r.heap.intern(b"bad").unwrap();
    let table = r.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let mt = e.install_lua54_string_arithmetic().unwrap();
    let builtin = method(&mut e, mt, 0);
    metatables::attach(&mut e.runtime.heap, table, b"__add", FALSE_VALUE);
    let callback = e
        .register_native(|_, args| {
            assert_eq!(args.len(), 3);
            assert_eq!(args[0], FALSE_VALUE);
            Ok(vec![])
        })
        .unwrap();
    metatables::attach(&mut e.runtime.heap, FALSE_VALUE, b"__call", callback);
    assert_eq!(
        e.run(builtin, &[s, table], RunConfig::default()).unwrap(),
        vec![0]
    );
    let error = e
        .run(
            builtin,
            &[s, table],
            RunConfig {
                call_depth: 1,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
    assert!(matches!(error, EnvironmentError::Failure { .. }));
    assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
}
#[test]
fn explicit_calls_follow_c_stack_pushes_and_unary_uses_the_last_number() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let s = r.heap.intern(b"12").unwrap();
    let nul = r.heap.intern(b"12\0tail").unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let mt = e.install_lua54_string_arithmetic().unwrap();
    let add = method(&mut e, mt, 0);
    let unm = method(&mut e, mt, 7);
    for (args, want) in [
        (vec![int(3)], int(6)),
        (vec![s], int(24)),
        (vec![int(1), int(2), TRUE_VALUE], int(3)),
    ] {
        assert_eq!(e.run(add, &args, RunConfig::default()).unwrap(), vec![want]);
    }
    assert_eq!(
        e.run(unm, &[int(1), int(2)], RunConfig::default()).unwrap(),
        vec![int(-2)]
    );
    let cb = e
        .register_native(|_, args| {
            assert_eq!(args[1], int(12));
            Ok(vec![TRUE_VALUE])
        })
        .unwrap();
    metatables::attach(&mut e.runtime.heap, int(12), b"__add", cb);
    // A parsed NUL prefix is pushed even though lstrlib rejects its length.
    assert_eq!(
        e.run(add, &[nul], RunConfig::default()).unwrap(),
        vec![TRUE_VALUE]
    );
    let cb = e
        .register_native(|_, args| {
            assert_eq!(args, &[0, 0]);
            Ok(vec![FALSE_VALUE])
        })
        .unwrap();
    metatables::attach(&mut e.runtime.heap, 0, b"__add", cb);
    assert_eq!(
        e.run(add, &[], RunConfig::default()).unwrap(),
        vec![FALSE_VALUE]
    );
}
#[test]
fn installer_preserves_fields_reuses_callbacks_and_restores_arithmetic_entries() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let s = r.heap.intern(b"test").unwrap();
    let mt = r.heap.new_table().unwrap();
    let index = r.heap.intern(b"__index").unwrap();
    let band = r.heap.intern(b"__band").unwrap();
    r.heap.raw_set(mt, index, TRUE_VALUE).unwrap();
    r.heap.raw_set(mt, band, FALSE_VALUE).unwrap();
    r.heap.set_metatable(s, mt).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    assert_eq!(e.install_lua54_string_arithmetic().unwrap(), mt);
    let old = method(&mut e, mt, 0);
    let count = e.runtime.heap.object_count();
    let add = e.runtime.heap.intern(b"__add").unwrap();
    e.runtime.heap.raw_set(mt, add, 0).unwrap();
    assert_eq!(e.install_lua54_string_arithmetic().unwrap(), mt);
    assert_eq!(e.runtime.heap.object_count(), count);
    assert_eq!(method(&mut e, mt, 0), old);
    assert_eq!(e.runtime.heap.raw_get(mt, index).unwrap(), TRUE_VALUE);
    assert_eq!(e.runtime.heap.raw_get(mt, band).unwrap(), FALSE_VALUE);
}
#[test]
fn installation_preflights_each_quota_without_publishing_partial_state() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    for (limits, error) in [
        (
            HeapLimits {
                objects: 17,
                ..HeapLimits::default()
            },
            RuntimeError::ObjectLimit,
        ),
        (
            HeapLimits {
                string_bytes: 40,
                ..HeapLimits::default()
            },
            RuntimeError::StringLimit,
        ),
        (
            HeapLimits {
                table_entries: 7,
                ..HeapLimits::default()
            },
            RuntimeError::TableEntryLimit,
        ),
    ] {
        let r = LuaRuntime::new(&m, limits).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        assert_eq!(e.install_lua54_string_arithmetic(), Err(error));
        assert_eq!(e.runtime.heap.object_count(), 1);
        assert_eq!(e.runtime.heap.table_entry_count(), 0);
    }
    let r = LuaRuntime::new(
        &m,
        HeapLimits {
            objects: 18,
            string_bytes: 41,
            table_entries: 8,
        },
    )
    .unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let mt = e.install_lua54_string_arithmetic().unwrap();
    assert_eq!(e.runtime.heap.object_count(), 18);
    assert_eq!(e.runtime.heap.table_entry_count(), 8);
    assert_eq!(e.install_lua54_string_arithmetic().unwrap(), mt);
    assert_eq!(e.runtime.heap.object_count(), 18);
}
#[test]
fn nocvts2n_skips_installation_and_other_dialects_are_rejected() {
    for &source in NUMBERS {
        let m = LuaModule::parse(source).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        if m.header().version == Version::Lua54 {
            e.puc_string_to_number = false;
            assert_eq!(e.install_lua54_string_arithmetic().unwrap(), 0);
            assert_eq!(e.runtime.heap.object_count(), 1);
            e.puc_string_to_number = true;
            let mt = e.install_lua54_string_arithmetic().unwrap();
            e.puc_string_to_number = false;
            let add = method(&mut e, mt, 0);
            let s = e.runtime.heap.intern(b"12").unwrap();
            assert_eq!(
                e.run(add, &[s, int(3)], RunConfig::default()).unwrap(),
                vec![int(15)]
            );
        } else {
            assert_eq!(
                e.install_lua54_string_arithmetic(),
                Err(RuntimeError::UnsupportedLibrary)
            );
            assert_eq!(e.runtime.heap.object_count(), 1);
        }
    }
}
#[test]
fn configured_parser_and_power_bindings_are_used_and_errors_do_not_publish_results() {
    let bytes = patched_root(NUMBERS[3], |_| arithmetic::program(Version::Lua54, 10));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let s = r.heap.intern(b"12").unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    e.install_lua54_string_arithmetic().unwrap();
    e.string_number = |v, s| {
        assert_eq!(v, Version::Lua54);
        assert_eq!(s, b"12");
        Ok(Some(int(2)))
    };
    e.power = |a, b| {
        assert_eq!(a, 2.0f64.to_bits());
        assert_eq!(b, 3.0f64.to_bits());
        Ok(99.0f64.to_bits())
    };
    assert_eq!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default())
            .unwrap(),
        vec![float(99.0)]
    );
    e.string_number = |_, _| Err(EnvironmentError::unsupported("test parser", "refused"));
    assert!(matches!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default()),
        Err(EnvironmentError::Unsupported { .. })
    ));
    assert_eq!(arithmetic::slot(&e.inner.state, 0), FALSE_VALUE);
    e.string_number = |_, _| Ok(Some(TRUE_VALUE));
    assert!(matches!(
        e.run(entry, &[FALSE_VALUE, s, int(3)], RunConfig::default()),
        Err(EnvironmentError::Failure { .. })
    ));
    assert_eq!(arithmetic::slot(&e.inner.state, 0), FALSE_VALUE);
}

#[test]
fn installed_methods_match_native_lua54_reference_cases() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    let mt = e.install_lua54_string_arithmetic().unwrap();
    let methods: Vec<_> = (0..8).map(|index| method(&mut e, mt, index)).collect();
    let mut count = 0;
    for row in include_str!("../fixtures/string-arithmetic54.tsv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let cells: Vec<_> = row.split('\t').collect();
        let index: usize = cells[0].parse().unwrap();
        let argc: usize = cells[1].parse().unwrap();
        let mut args = vec![];
        for text in &cells[2..2 + argc] {
            let bytes: Vec<_> = (0..text.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
                .collect();
            args.push(e.runtime.heap.intern(&bytes).unwrap());
        }
        let result = e.run(methods[index], &args, RunConfig::default());
        if cells[4] == "error" {
            assert!(
                matches!(result, Err(EnvironmentError::ArchitecturalFault { .. })),
                "{row}: {result:?}"
            );
        } else {
            let (kind, bits) = cells[4].split_once(':').unwrap();
            let bits = u64::from_str_radix(bits, 16).unwrap();
            let expected = if kind == "integer" {
                INTEGER_TAG | u128::from(bits)
            } else {
                FLOAT_TAG | u128::from(bits)
            };
            let actual = result.unwrap();
            assert_eq!(actual.len(), 1);
            if kind == "float" && f64::from_bits(bits).is_nan() {
                assert_eq!(actual[0] >> 64, 3);
                assert!(f64::from_bits(actual[0] as u64).is_nan());
            } else {
                assert_eq!(actual[0], expected, "{row}");
            }
        }
        count += 1;
    }
    assert!(count > 2500);
}

#[test]
fn library_fallback_executes_lifted_lua_and_shares_run_budgets() {
    use architectura::reference::BitVector;
    let source = COMMON[3];
    let initial = LuaModule::parse(source).unwrap();
    let v = Version::Lua54;
    let (new, child) = first_child(&initial);
    let mut root = vec![word(v, Code::Varargprep, &[0])];
    root.extend(arithmetic::program(v, 6));
    let site =
        initial.prototypes()[initial.root_index()].code_offset() as u64 + root.len() as u64 * 4;
    root.push(new.instruction().encode().unwrap());
    let body = vec![
        word(v, Code::Varargprep, &[1]),
        word(v, Code::Vararg, &[1, 0, 2]),
        word(v, Code::Return, &[1, 2, 2]),
    ];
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
    let s = e.runtime.heap.intern(b"bad syntax").unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    metatables::attach(&mut e.runtime.heap, table, b"__add", method);
    e.install_lua54_string_arithmetic().unwrap();
    assert_eq!(
        e.run(entry, &[FALSE_VALUE, s, table], RunConfig::default())
            .unwrap(),
        vec![table]
    );
    let stats = e.runtime.last_run.unwrap();
    assert_eq!(stats.peak_depth, 3);
    e.run(
        entry,
        &[FALSE_VALUE, s, table],
        RunConfig {
            call_depth: 2,
            ..RunConfig::default()
        },
    )
    .unwrap_err();
    assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
    e.run(
        entry,
        &[FALSE_VALUE, s, table],
        RunConfig {
            instructions: stats.instructions - 1,
            ..RunConfig::default()
        },
    )
    .unwrap_err();
    assert_eq!(e.runtime.last_error, Some(RuntimeError::InstructionLimit));
    assert_eq!(e.runtime.active_frames().count(), 0);
}
#[test]
fn numeric_library_results_obey_the_outer_destination_memory_policy() {
    let bytes = patched_root(NUMBERS[3], |_| arithmetic::program(Version::Lua54, 6));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let entry = r.load_root().unwrap();
    let a = r.heap.intern(b"1.25").unwrap();
    let b = r.heap.intern(b"2.5").unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    e.inner.deny_result_store_after_fp = true;
    e.install_lua54_string_arithmetic().unwrap();
    let error = e
        .run(entry, &[FALSE_VALUE, a, b], RunConfig::default())
        .unwrap_err();
    assert!(error.to_string().contains("destination denied after FP"));
    assert_eq!(arithmetic::slot(&e.inner.state, 0), FALSE_VALUE);
    assert_eq!(arithmetic::slot(&e.inner.state, 1), a);
    assert_eq!(arithmetic::slot(&e.inner.state, 2), b);
    assert_eq!(e.runtime.active_frames().count(), 0);
}
#[test]
fn failed_installation_preserves_an_existing_arithmetic_override() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(
        &m,
        HeapLimits {
            objects: 15,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let s = r.heap.intern(b"test").unwrap();
    let mt = r.heap.new_table().unwrap();
    let add = r.heap.intern(b"__add").unwrap();
    r.heap.raw_set(mt, add, FALSE_VALUE).unwrap();
    r.heap.set_metatable(s, mt).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let objects = e.runtime.heap.object_count();
    let entries = e.runtime.heap.table_entry_count();
    assert_eq!(
        e.install_lua54_string_arithmetic(),
        Err(RuntimeError::ObjectLimit)
    );
    assert_eq!(e.runtime.heap.object_count(), objects);
    assert_eq!(e.runtime.heap.table_entry_count(), entries);
    assert_eq!(e.runtime.heap.metatable(s).unwrap(), mt);
    assert_eq!(e.runtime.heap.raw_get(mt, add).unwrap(), FALSE_VALUE);
}
#[test]
fn standard_string_power_squares_without_library_calls_or_leaking_private_temporary() {
    use architectura::reference::{BitVector, RegisterEnvironment};
    use architectura_core::RegisterWritePolicy;
    let bytes = patched_root(NUMBERS[3], |_| arithmetic::program(Version::Lua54, 10));
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(Environment::default(), r);
    e.install_lua54_string_arithmetic().unwrap();
    e.power = |_, _| {
        Err(EnvironmentError::unsupported(
            "test power",
            "square must bypass library",
        ))
    };
    let marker = BitVector::from_u128(0x1234_5678_9abc_def0u128, 128).unwrap();
    e.inner
        .write_register(LUA_POWER_TEMP, &marker, RegisterWritePolicy::Default)
        .unwrap();
    for (a, b, want) in [
        ("-7", "2", 49.0),
        ("-3.5", "2.0", 12.25),
        ("-0.0", "2", 0.0),
    ] {
        let a = e.runtime.heap.intern(a.as_bytes()).unwrap();
        let b = e.runtime.heap.intern(b.as_bytes()).unwrap();
        assert_eq!(
            e.run(root, &[FALSE_VALUE, a, b], RunConfig::default())
                .unwrap(),
            vec![float(want)]
        );
        assert_eq!(e.inner.state.register(LUA_POWER_TEMP), Some(&marker));
    }
}
