use super::*;

fn observe_parent_status(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.call_function(args[1], &[args[0]])
}

fn coroutine_entry() -> Vec<u8> {
    let version = Version::Lua53;
    let mut bytes = debug_chunk::chunk(
        version,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: 2,
            frame: 3,
            lines: vec![1, 1],
            locals: vec![],
            ..Default::default()
        },
    );
    let initial = LuaModule::parse(&bytes).unwrap();
    let offset = initial.prototypes()[initial.root_index()].code_offset();
    assert_eq!(&bytes[offset - 7..offset - 4], &[0, 0, 3]);
    bytes[offset - 7] = 2;
    bytes[offset..offset + 4].copy_from_slice(&word(version, Code::Call, &[0, 2, 2]).to_le_bytes());
    bytes[offset + 4..offset + 8]
        .copy_from_slice(&word(version, Code::Return, &[0, 2]).to_le_bytes());
    bytes
}

fn protected_error_after_yield() -> Vec<u8> {
    let version = Version::Lua53;
    let program = [
        word(version, Code::Call, &[0, 2, 1]),
        word(version, Code::Move, &[0, 1]),
        word(version, Code::Move, &[1, 2]),
        word(version, Code::Call, &[0, 2, 1]),
        word(version, Code::Return, &[0, 1]),
    ];
    let mut bytes = debug_chunk::chunk(
        version,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: program.len(),
            frame: 3,
            lines: vec![1; program.len()],
            locals: vec![],
            ..Default::default()
        },
    );
    let original = LuaModule::parse(&bytes).unwrap();
    let offset = original.prototypes()[original.root_index()].code_offset();
    bytes[offset - 7] = 3;
    for (i, word) in program.iter().enumerate() {
        bytes[offset + 4 * i..offset + 4 * (i + 1)].copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn protected_bytecode_entry(parameters: u8) -> Vec<u8> {
    let version = Version::Lua53;
    let mut bytes = debug_chunk::chunk(
        version,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: 2,
            frame: parameters + 1,
            lines: vec![1; 2],
            locals: vec![],
            ..Default::default()
        },
    );
    let original = LuaModule::parse(&bytes).unwrap();
    let offset = original.prototypes()[original.root_index()].code_offset();
    bytes[offset - 7] = parameters;
    bytes[offset..offset + 4]
        .copy_from_slice(&word(version, Code::Call, &[0, i64::from(parameters), 0]).to_le_bytes());
    bytes[offset + 4..offset + 8]
        .copy_from_slice(&word(version, Code::Return, &[0, 0]).to_le_bytes());
    bytes
}

fn lua54_callable_pairs_method() -> Vec<u8> {
    let version = Version::Lua54;
    let program = [
        word(version, Code::Call, &[0, 1, 0]),
        word(version, Code::Return, &[0, 0, 0, 1]),
    ];
    let mut bytes = debug_chunk::chunk(
        version,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: program.len(),
            frame: 3,
            lines: vec![1; program.len()],
            locals: vec![],
            ..Default::default()
        },
    );
    let original = LuaModule::parse(&bytes).unwrap();
    let offset = original.prototypes()[original.root_index()].code_offset();
    bytes[offset - 4] = 1;
    for (i, word) in program.iter().enumerate() {
        bytes[offset + 4 * i..offset + 4 * (i + 1)].copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn echo_protected_handler(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(vec![args[0]])
}

fn yield_to_host(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(e.yield_current(args))
}

#[test]
fn host_cooperative_run_resumes_protected_and_pairs_callbacks() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let callback = e.register_native(yield_to_host).unwrap();
    let pcall = e.register_pcall().unwrap();
    let xpcall = e.register_xpcall().unwrap();
    let handler = e.register_native(echo_protected_handler).unwrap();
    let pairs = e.register_pairs().unwrap();
    let marker = e.runtime.heap.new_table().unwrap();
    let resumed = e.runtime.heap.new_table().unwrap();
    assert_eq!(
        e.start_run(pcall, &[callback, marker], RunConfig::default(), 100_000)
            .unwrap(),
        RunProgress::Yielded(vec![marker])
    );
    e.collect_garbage(&[callback, pcall, xpcall, handler, pairs, marker, resumed])
        .unwrap();
    assert_eq!(
        e.resume_yielded(&[resumed], 100_000).unwrap(),
        RunProgress::Returned(vec![TRUE_VALUE, resumed])
    );
    assert_eq!(
        e.start_run(
            xpcall,
            &[callback, handler, marker],
            RunConfig::default(),
            100_000,
        )
        .unwrap(),
        RunProgress::Yielded(vec![marker])
    );
    assert_eq!(
        e.resume_yielded(&[resumed], 100_000).unwrap(),
        RunProgress::Returned(vec![TRUE_VALUE, resumed])
    );

    let key = e.runtime.heap.intern(b"__pairs").unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    let metatable = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.raw_set(metatable, key, callback).unwrap();
    e.runtime.heap.set_metatable(table, metatable).unwrap();
    let values: Vec<_> = (0..4)
        .map(|_| e.runtime.heap.new_table().unwrap())
        .collect();
    assert_eq!(
        e.start_run(pairs, &[table], RunConfig::default(), 100_000)
            .unwrap(),
        RunProgress::Yielded(vec![table])
    );
    let returned = e.resume_yielded(&values, 100_000).unwrap();
    assert_eq!(returned, RunProgress::Returned(values[..3].to_vec()));
}

#[test]
fn c_library_callbacks_keep_their_nonyieldable_boundaries() {
    for &source in NUMBERS {
        let module = LuaModule::parse(source).unwrap();
        let version = module.header().version;
        let cases = if version == Version::Lua54 {
            &["gsub", "sort", "string_arithmetic"][..]
        } else {
            &["gsub", "sort"][..]
        };
        for &case in cases {
            let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
            e.vm_errors = match version {
                Version::Lua51 => VmErrorPolicy::Lua51,
                Version::Lua52 => VmErrorPolicy::Lua52,
                Version::Lua53 => VmErrorPolicy::Lua53,
                Version::Lua54 => VmErrorPolicy::Lua54,
                _ => VmErrorPolicy::LuaJit21,
            };
            let create = e.register_coroutine_create().unwrap();
            let resume = e.register_coroutine_resume().unwrap();
            let yield_function = e.register_coroutine_yield().unwrap();
            let (callable, arguments) = match case {
                "gsub" => {
                    let gsub = e.register_string_gsub().unwrap();
                    let subject = e.runtime.heap.intern(b"a").unwrap();
                    let pattern = e.runtime.heap.intern(b"a").unwrap();
                    (gsub, vec![subject, pattern, yield_function])
                }
                "sort" => {
                    let sort = e.register_table_sort().unwrap();
                    let table = e.runtime.heap.new_table().unwrap();
                    let number = |n| {
                        if matches!(version, Version::Lua53 | Version::Lua54) {
                            int(n)
                        } else {
                            float(n as f64)
                        }
                    };
                    e.runtime.heap.raw_set(table, number(1), number(2)).unwrap();
                    e.runtime.heap.raw_set(table, number(2), number(1)).unwrap();
                    (sort, vec![table, yield_function])
                }
                _ => {
                    let metatable = e.install_lua54_string_arithmetic().unwrap();
                    let key = e.runtime.heap.intern(b"__add").unwrap();
                    let method = e.runtime.heap.raw_get(metatable, key).unwrap();
                    let table = e.runtime.heap.new_table().unwrap();
                    let table_metatable = e.runtime.heap.new_table().unwrap();
                    e.runtime
                        .heap
                        .raw_set(table_metatable, key, yield_function)
                        .unwrap();
                    e.runtime
                        .heap
                        .set_metatable(table, table_metatable)
                        .unwrap();
                    let string = e.runtime.heap.intern(b"not a number").unwrap();
                    (method, vec![string, table])
                }
            };
            let thread = e.run(create, &[callable], RunConfig::default()).unwrap()[0];
            let mut resume_args = vec![thread];
            resume_args.extend(arguments);
            let result = e
                .run(resume, &resume_args, RunConfig::default())
                .unwrap_or_else(|error| panic!("{version:?} {case}: {error:?}"));
            assert_eq!(result[0], FALSE_VALUE, "{case}");
            assert_eq!(
                e.runtime.heap.string(result[1]).unwrap(),
                b"attempt to yield across a C-call boundary",
                "{version:?} {case}"
            );
        }
    }
}

#[test]
fn protected_base_calls_resume_after_guest_yields() {
    for &bytes in &NUMBERS[1..] {
        let module = LuaModule::parse(bytes).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let pcall = e.register_pcall().unwrap();
        let xpcall = e.register_xpcall().unwrap();
        let handler = e.register_native(echo_protected_handler).unwrap();
        let marker = e.runtime.heap.new_table().unwrap();
        let resumed = e.runtime.heap.new_table().unwrap();
        for (protected, args) in [
            (pcall, vec![yield_function, marker]),
            (xpcall, vec![yield_function, handler, marker]),
        ] {
            let thread = e.run(create, &[protected], RunConfig::default()).unwrap()[0];
            let first: Vec<_> = std::iter::once(thread).chain(args).collect();
            assert_eq!(
                e.run(resume, &first, RunConfig::default()).unwrap(),
                vec![TRUE_VALUE, marker]
            );
            e.collect_garbage(&[
                thread,
                resume,
                resumed,
                create,
                pcall,
                xpcall,
                handler,
                marker,
                yield_function,
            ])
            .unwrap();
            assert_eq!(
                e.run(resume, &[thread, resumed], RunConfig::default())
                    .unwrap(),
                vec![TRUE_VALUE, TRUE_VALUE, resumed]
            );
        }
    }
}

#[test]
fn pcall_catches_an_error_after_resuming_a_yielded_guest() {
    let bytes = protected_error_after_yield();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let error_function = e.register_error().unwrap();
    let pcall = e.register_pcall().unwrap();
    let xpcall = e.register_xpcall().unwrap();
    let handler = e.register_native(echo_protected_handler).unwrap();
    let payload = e.runtime.heap.new_table().unwrap();
    for (protected, args) in [
        (pcall, vec![entry, yield_function, error_function, payload]),
        (
            xpcall,
            vec![entry, handler, yield_function, error_function, payload],
        ),
    ] {
        let thread = e.run(create, &[protected], RunConfig::default()).unwrap()[0];
        let first: Vec<_> = std::iter::once(thread).chain(args).collect();
        assert_eq!(
            e.run(resume, &first, RunConfig::default()).unwrap(),
            vec![TRUE_VALUE, error_function]
        );
        assert_eq!(
            e.run(resume, &[thread], RunConfig::default()).unwrap(),
            vec![TRUE_VALUE, FALSE_VALUE, payload]
        );
    }
}

#[test]
fn bytecode_call_to_protected_base_preserves_open_results_across_yield() {
    for (parameters, protected_kind) in [(3, false), (4, true)] {
        let bytes = protected_bytecode_entry(parameters);
        let module = LuaModule::parse(&bytes).unwrap();
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let entry = runtime.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let protected = if protected_kind {
            e.register_xpcall().unwrap()
        } else {
            e.register_pcall().unwrap()
        };
        let handler = e.register_native(echo_protected_handler).unwrap();
        let marker = e.runtime.heap.new_table().unwrap();
        let resumed = e.runtime.heap.new_table().unwrap();
        let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
        let mut args = vec![thread, protected, yield_function];
        if protected_kind {
            args.push(handler);
        }
        args.push(marker);
        assert_eq!(
            e.run(resume, &args, RunConfig::default()).unwrap(),
            vec![TRUE_VALUE, marker]
        );
        assert_eq!(
            e.run(resume, &[thread, resumed], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, TRUE_VALUE, resumed]
        );
    }
}

#[test]
fn lua51_pcall_remains_nonyieldable() {
    let module = LuaModule::parse(NUMBERS[0]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.vm_errors = VmErrorPolicy::Lua51;
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let pcall = e.register_pcall().unwrap();
    let thread = e.run(create, &[pcall], RunConfig::default()).unwrap()[0];
    let result = e
        .run(resume, &[thread, yield_function], RunConfig::default())
        .unwrap();
    assert_eq!(result[0..2], [TRUE_VALUE, FALSE_VALUE]);
    assert_eq!(
        e.runtime.heap.string(result[2]).unwrap(),
        b"attempt to yield across a C-call boundary"
    );
}

#[test]
fn lua54_pairs_metamethod_resumes_and_limits_results_to_three() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let pairs = e.register_pairs().unwrap();
    let key = e.runtime.heap.intern(b"__pairs").unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    let metatable = e.runtime.heap.new_table().unwrap();
    e.runtime
        .heap
        .raw_set(metatable, key, yield_function)
        .unwrap();
    e.runtime.heap.set_metatable(table, metatable).unwrap();
    let values: Vec<_> = (0..4)
        .map(|_| e.runtime.heap.new_table().unwrap())
        .collect();

    for resumed in [&values[..0], &values[..2], &values[..4]] {
        let thread = e.run(create, &[pairs], RunConfig::default()).unwrap()[0];
        assert_eq!(
            e.run(resume, &[thread, table], RunConfig::default())
                .unwrap(),
            vec![TRUE_VALUE, table]
        );
        e.collect_garbage(&[
            thread,
            create,
            resume,
            pairs,
            yield_function,
            key,
            table,
            metatable,
            values[0],
            values[1],
            values[2],
            values[3],
        ])
        .unwrap();
        let mut args = vec![thread];
        args.extend_from_slice(resumed);
        let mut expected = vec![TRUE_VALUE];
        expected.extend_from_slice(resumed);
        expected.resize(4, 0);
        expected.truncate(4);
        assert_eq!(
            e.run(resume, &args, RunConfig::default()).unwrap(),
            expected
        );
    }
}

#[test]
fn lua54_pairs_resumes_a_guest_metamethod_after_nested_call() {
    let bytes = lua54_callable_pairs_method();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let method = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let pairs = e.register_pairs().unwrap();
    let pairs_key = e.runtime.heap.intern(b"__pairs").unwrap();
    let call_key = e.runtime.heap.intern(b"__call").unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    let metatable = e.runtime.heap.new_table().unwrap();
    e.runtime
        .heap
        .raw_set(metatable, pairs_key, method)
        .unwrap();
    e.runtime
        .heap
        .raw_set(metatable, call_key, yield_function)
        .unwrap();
    e.runtime.heap.set_metatable(table, metatable).unwrap();
    let first = e.runtime.heap.new_table().unwrap();
    let second = e.runtime.heap.new_table().unwrap();
    let thread = e.run(create, &[pairs], RunConfig::default()).unwrap()[0];
    assert_eq!(
        e.run(resume, &[thread, table], RunConfig::default())
            .unwrap(),
        vec![TRUE_VALUE, table]
    );
    assert_eq!(
        e.run(resume, &[thread, first, second], RunConfig::default())
            .unwrap(),
        vec![TRUE_VALUE, first, second, 0]
    );
}

#[test]
fn earlier_iterator_metamethods_keep_their_nonyieldable_boundary() {
    for &bytes in &[NUMBERS[1], NUMBERS[2], NUMBERS[4]] {
        let module = LuaModule::parse(bytes).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        e.vm_errors = match module.header().version {
            Version::Lua52 => VmErrorPolicy::Lua52,
            Version::Lua53 => VmErrorPolicy::Lua53,
            _ => VmErrorPolicy::LuaJit21,
        };
        if module.header().version.is_luajit() {
            e.luajit_pairs_metamethod = true;
            e.luajit_ipairs_metamethod = true;
        }
        if module.header().version == Version::Lua53 {
            e.lua53_ipairs_metamethod = true;
        }
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        let pairs = e.register_pairs().unwrap();
        let ipairs = e.register_ipairs().unwrap();
        let pairs_key = e.runtime.heap.intern(b"__pairs").unwrap();
        let ipairs_key = e.runtime.heap.intern(b"__ipairs").unwrap();
        let table = e.runtime.heap.new_table().unwrap();
        let metatable = e.runtime.heap.new_table().unwrap();
        e.runtime
            .heap
            .raw_set(metatable, pairs_key, yield_function)
            .unwrap();
        e.runtime
            .heap
            .raw_set(metatable, ipairs_key, yield_function)
            .unwrap();
        e.runtime.heap.set_metatable(table, metatable).unwrap();
        for (name, factory) in [("pairs", pairs), ("ipairs", ipairs)] {
            let thread = e.run(create, &[factory], RunConfig::default()).unwrap()[0];
            let result = e
                .run(resume, &[thread, table], RunConfig::default())
                .unwrap_or_else(|error| panic!("{:?} {name}: {error:?}", module.header().version));
            assert_eq!(result[0], FALSE_VALUE, "{:?}", module.header().version);
            assert_eq!(
                e.runtime.heap.string(result[1]).unwrap(),
                b"attempt to yield across a C-call boundary",
                "{:?}",
                module.header().version
            );
        }
    }
}

fn exercise_coroutine(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let [entry, create, resume, yield_function, status, running, type_function, wrap, isyieldable, normal_probe] =
        args
    else {
        panic!("coroutine test received wrong arguments")
    };
    let main = e.call_function(*running, &[])?;
    assert_eq!(main.len(), 2);
    assert_eq!(main[1], TRUE_VALUE);
    assert_eq!(e.call_function(*isyieldable, &[])?, vec![FALSE_VALUE]);
    let yieldable_thread = e.call_function(*create, &[*isyieldable])?[0];
    assert_eq!(
        e.call_function(*resume, &[yieldable_thread])?,
        vec![TRUE_VALUE, TRUE_VALUE]
    );
    let running_thread = e.call_function(*create, &[*running])?[0];
    assert_eq!(
        e.call_function(*resume, &[running_thread])?,
        vec![TRUE_VALUE, running_thread, FALSE_VALUE]
    );
    let normal_thread = e.call_function(*create, &[*normal_probe])?[0];
    let normal = e.call_function(*resume, &[normal_thread, main[0], *status])?;
    assert_eq!(normal[0], TRUE_VALUE);
    assert_eq!(e.runtime.heap.string(normal[1]).unwrap(), b"normal");
    let thread = e.call_function(*create, &[*entry])?[0];
    let kind = e.call_function(*type_function, &[thread])?[0];
    assert_eq!(e.runtime.heap.string(kind).unwrap(), b"thread");
    let before = e.call_function(*status, &[thread])?[0];
    assert_eq!(e.runtime.heap.string(before).unwrap(), b"suspended");

    let first = e.runtime.heap.new_table().unwrap();
    let yielded = e.call_function(*resume, &[thread, *yield_function, first])?;
    assert_eq!(yielded, vec![TRUE_VALUE, first]);
    let suspended = e.call_function(*status, &[thread])?[0];
    assert_eq!(e.runtime.heap.string(suspended).unwrap(), b"suspended");
    e.collect_garbage(&[thread, first, *yield_function])?;
    e.runtime.heap.validate(first).unwrap();

    let second = e.runtime.heap.new_table().unwrap();
    let returned = e.call_function(*resume, &[thread, second])?;
    assert_eq!(returned, vec![TRUE_VALUE, second]);
    let after = e.call_function(*status, &[thread])?[0];
    assert_eq!(e.runtime.heap.string(after).unwrap(), b"dead");
    let dead = e.call_function(*resume, &[thread])?;
    assert_eq!(dead[0], FALSE_VALUE);
    assert_eq!(
        e.runtime.heap.string(dead[1]).unwrap(),
        b"cannot resume dead coroutine"
    );
    let wrapped = e.call_function(*wrap, &[*entry])?[0];
    assert_eq!(
        e.call_function(wrapped, &[*yield_function, first])?,
        vec![first]
    );
    e.collect_garbage(&[thread, wrapped, first, second])?;
    assert_eq!(e.call_function(wrapped, &[second])?, vec![second]);
    Ok(vec![thread, first, second, wrapped])
}

#[test]
fn guest_coroutine_yields_resumes_and_retains_parked_stack() {
    let bytes = coroutine_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let status = e.register_coroutine_status().unwrap();
    let running = e.register_coroutine_running().unwrap();
    let type_function = e.register_type().unwrap();
    let wrap = e.register_coroutine_wrap().unwrap();
    let isyieldable = e.register_coroutine_isyieldable().unwrap();
    let normal_probe = e.register_native(observe_parent_status).unwrap();
    let parent = e.register_native(exercise_coroutine).unwrap();
    let values = e
        .run(
            parent,
            &[
                entry,
                create,
                resume,
                yield_function,
                status,
                running,
                type_function,
                wrap,
                isyieldable,
                normal_probe,
            ],
            RunConfig::default(),
        )
        .unwrap();
    assert_eq!(values.len(), 4);
    e.runtime.heap.validate(values[0]).unwrap();
    e.runtime.heap.validate(values[1]).unwrap();
    e.runtime.heap.validate(values[2]).unwrap();
    e.runtime.heap.validate(values[3]).unwrap();
}

fn exercise_coroutine_error(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let [entry, create, resume, status, error_function] = args else {
        panic!("coroutine error test received wrong arguments")
    };
    let thread = e.call_function(*create, &[*entry])?[0];
    let error_value = e.runtime.heap.new_table().unwrap();
    let failed = e.call_function(*resume, &[thread, *error_function, error_value])?;
    assert_eq!(failed, vec![FALSE_VALUE, error_value]);
    let state = e.call_function(*status, &[thread])?[0];
    assert_eq!(e.runtime.heap.string(state).unwrap(), b"dead");
    Ok(vec![thread, error_value])
}

#[test]
fn guest_coroutine_error_returns_value_and_marks_thread_dead() {
    let bytes = coroutine_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let status = e.register_coroutine_status().unwrap();
    let error_function = e.register_error().unwrap();
    let parent = e.register_native(exercise_coroutine_error).unwrap();
    let values = e
        .run(
            parent,
            &[entry, create, resume, status, error_function],
            RunConfig::default(),
        )
        .unwrap();
    assert_eq!(values.len(), 2);
    e.runtime.heap.validate(values[0]).unwrap();
    e.runtime.heap.validate(values[1]).unwrap();
}

#[test]
fn coroutine_running_and_isyieldable_follow_dialect_profiles() {
    for (index, &bytes) in NUMBERS.iter().enumerate() {
        let module = LuaModule::parse(bytes).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        assert_eq!(
            e.register_coroutine_close().is_ok(),
            index == 3,
            "Lua 5.4 alone exposes coroutine.close"
        );
        let running = e.register_coroutine_running().unwrap();
        let result = e.run(running, &[], RunConfig::default()).unwrap();
        if index == 0 || index == 4 {
            assert_eq!(result, vec![0]);
        } else {
            assert_eq!(result.len(), 2);
            assert_eq!(result[0] >> 64, 10);
            assert_eq!(result[1], TRUE_VALUE);
        }
        if index == 4 {
            e.luajit_coroutine52 = true;
            let compatible = e.run(running, &[], RunConfig::default()).unwrap();
            assert_eq!(compatible.len(), 2);
            assert_eq!(compatible[0] >> 64, 10);
            assert_eq!(compatible[1], TRUE_VALUE);
        }
        if index == 0 || index == 1 {
            assert_eq!(
                e.register_coroutine_isyieldable(),
                Err(RuntimeError::UnsupportedLibrary)
            );
        } else {
            let isyieldable = e.register_coroutine_isyieldable().unwrap();
            assert_eq!(
                e.run(isyieldable, &[], RunConfig::default()).unwrap(),
                vec![FALSE_VALUE]
            );
            if index == 3 {
                let entry = e.runtime.load_root().unwrap();
                let create = e.register_coroutine_create().unwrap();
                let fresh = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
                assert_eq!(
                    e.run(isyieldable, &[fresh], RunConfig::default()).unwrap(),
                    vec![TRUE_VALUE]
                );
                assert_eq!(
                    e.run(isyieldable, &[result[0]], RunConfig::default())
                        .unwrap(),
                    vec![FALSE_VALUE]
                );
            }
        }
    }
}

#[test]
fn lua_bytecode_calls_coroutine_create_and_resume() {
    let version = Version::Lua53;
    let child = debug_chunk::Prototype {
        words: 2,
        frame: 3,
        upvalues: 0,
        lines: vec![1, 1],
        locals: vec![],
        names: vec![],
        ..Default::default()
    };
    let source = debug_chunk::chunk(
        version,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: 8,
            frame: 6,
            lines: vec![1; 8],
            locals: vec![],
            children: vec![child],
            ..Default::default()
        },
    );
    let original = LuaModule::parse(&source).unwrap();
    let root = original.root_index();
    let child = original.prototypes()[root].children()[0];
    let mut bytes = patch_functions(
        &source,
        &[
            (
                root,
                vec![
                    word(version, Code::Move, &[4, 0]),
                    word(version, Code::Closure, &[5, 0]),
                    word(version, Code::Call, &[4, 2, 2]),
                    word(version, Code::Move, &[0, 1]),
                    word(version, Code::Move, &[1, 4]),
                    word(version, Code::Call, &[0, 4, 3]),
                    word(version, Code::Move, &[2, 4]),
                    word(version, Code::Return, &[0, 4]),
                ],
            ),
            (
                child,
                vec![
                    word(version, Code::Call, &[0, 2, 2]),
                    word(version, Code::Return, &[0, 2]),
                ],
            ),
        ],
    );
    for (prototype, params) in [(root, 4), (child, 2)] {
        let offset = original.prototypes()[prototype].code_offset();
        bytes[offset - 7] = params;
    }
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let first = e.runtime.heap.new_table().unwrap();
    let values = e
        .run(
            entry,
            &[create, resume, yield_function, first],
            RunConfig::default(),
        )
        .unwrap();
    assert_eq!(values.len(), 3);
    assert_eq!(values[0], TRUE_VALUE);
    assert_eq!(values[1], first);
    assert_eq!(values[2] >> 64, 10);
    let second = e.runtime.heap.new_table().unwrap();
    assert_eq!(
        e.run(resume, &[values[2], second], RunConfig::default())
            .unwrap(),
        vec![TRUE_VALUE, second]
    );
}

#[test]
fn unreachable_suspended_guest_threads_release_their_stacks() {
    let bytes = coroutine_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    let table = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.raw_set(table, int(1), thread).unwrap();
    assert_eq!(
        e.run(
            resume,
            &[thread, yield_function, table],
            RunConfig::default()
        )
        .unwrap(),
        vec![TRUE_VALUE, table]
    );
    assert_eq!(e.runtime.active_frames().count(), 1);
    e.collect_garbage(&[entry, create, resume, yield_function])
        .unwrap();
    assert!(e.runtime.heap.validate(thread).is_err());
    assert!(e.runtime.heap.validate(table).is_err());
    assert_eq!(e.runtime.active_frames().count(), 0);
    let another = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    assert_eq!(
        e.run(resume, &[another, yield_function, 0], RunConfig::default())
            .unwrap(),
        vec![TRUE_VALUE, 0]
    );
}

#[test]
fn guest_collection_does_not_claim_later_host_bindings_in_its_arena() {
    let bytes = coroutine_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    assert_eq!(
        e.run(resume, &[thread, yield_function, 0], RunConfig::default())
            .unwrap(),
        vec![TRUE_VALUE, 0]
    );
    let host_frame = 0x1_0000_1000;
    e.runtime.bind_activation(host_frame, entry).unwrap();
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &architectura::reference::BitVector::from_u64(host_frame, 64).unwrap(),
            &vec![0; usize::from(module.prototypes()[module.root_index()].max_stack_size) * 16],
        )
        .unwrap();
    e.collect_garbage(&[]).unwrap();
    assert!(e.runtime.heap.validate(thread).is_err());
    assert_eq!(e.runtime.active_frames().count(), 1);
    e.runtime.heap.validate(entry).unwrap();
    e.runtime.unbind_activation(host_frame).unwrap();
}

#[test]
fn weak_values_do_not_keep_suspended_guest_threads_alive() {
    let bytes = coroutine_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    assert_eq!(
        e.run(resume, &[thread, yield_function, 0], RunConfig::default())
            .unwrap(),
        vec![TRUE_VALUE, 0]
    );
    let weak = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let mode = e.runtime.heap.intern(b"__mode").unwrap();
    let values = e.runtime.heap.intern(b"v").unwrap();
    e.runtime.heap.raw_set(mt, mode, values).unwrap();
    e.runtime.heap.set_metatable(weak, mt).unwrap();
    e.runtime.heap.raw_set(weak, int(1), thread).unwrap();
    e.collect_garbage(&[weak, entry, create, resume, yield_function])
        .unwrap();
    assert!(e.runtime.heap.validate(thread).is_err());
    assert_eq!(e.runtime.heap.raw_get(weak, int(1)).unwrap(), 0);
}

#[test]
fn reachable_suspended_stacks_trace_other_suspended_threads() {
    let bytes = coroutine_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let inner = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    let marker = e.runtime.heap.new_table().unwrap();
    assert_eq!(
        e.run(
            resume,
            &[inner, yield_function, marker],
            RunConfig::default()
        )
        .unwrap(),
        vec![TRUE_VALUE, marker]
    );
    let outer = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    assert_eq!(
        e.run(
            resume,
            &[outer, yield_function, inner],
            RunConfig::default()
        )
        .unwrap(),
        vec![TRUE_VALUE, inner]
    );
    e.collect_garbage(&[outer, resume, yield_function]).unwrap();
    e.runtime.heap.validate(inner).unwrap();
    e.runtime.heap.validate(marker).unwrap();
    let returned = e
        .run(resume, &[inner, marker], RunConfig::default())
        .unwrap();
    assert_eq!(returned, vec![TRUE_VALUE, marker]);
}

fn gc_finalizer_probe(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let key = e.runtime.heap.intern(b"guest_gc_finalized").unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, TRUE_VALUE)
        .unwrap();
    Ok(vec![])
}

#[test]
fn guest_stack_reachability_controls_table_finalization() {
    let bytes = coroutine_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let finalizer = e.register_native(gc_finalizer_probe).unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let gc = e.runtime.heap.intern(b"__gc").unwrap();
    e.runtime.heap.raw_set(mt, gc, finalizer).unwrap();
    let item = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.set_metatable(item, mt).unwrap();
    let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    assert_eq!(
        e.run(
            resume,
            &[thread, yield_function, item],
            RunConfig::default()
        )
        .unwrap(),
        vec![TRUE_VALUE, item]
    );
    let live = e
        .collect_with_finalizers(&[thread], RunConfig::default())
        .unwrap();
    assert_eq!(live.finalizers, 0);
    e.runtime.heap.validate(item).unwrap();
    let dead = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(dead.finalizers, 1);
    assert!(e.runtime.heap.validate(thread).is_err());
    let flag = e.runtime.heap.intern(b"guest_gc_finalized").unwrap();
    assert_eq!(
        e.runtime.heap.raw_get(e.runtime.globals(), flag).unwrap(),
        TRUE_VALUE
    );
}

fn close_entry() -> Vec<u8> {
    let version = Version::Lua54;
    let program = [
        word(version, Code::Move, &[3, 1]),
        word(version, Code::Tbc, &[3]),
        word(version, Code::Move, &[4, 2]),
        word(version, Code::Tbc, &[4]),
        word(version, Code::Call, &[0, 2, 1]),
        word(version, Code::Return, &[0, 1, 0, 1]),
    ];
    let mut bytes = debug_chunk::chunk(
        version,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: program.len(),
            frame: 5,
            lines: vec![1; program.len()],
            locals: vec![],
            ..Default::default()
        },
    );
    let original = LuaModule::parse(&bytes).unwrap();
    let offset = original.prototypes()[original.root_index()].code_offset();
    bytes[offset - 4] = 3; // numparams before Lua 5.4's one-byte code count
    for (i, word) in program.iter().enumerate() {
        bytes[offset + 4 * i..offset + 4 * (i + 1)].copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn captured_close_entry() -> Vec<u8> {
    let version = Version::Lua54;
    let source = debug_chunk::chunk(
        version,
        flua::Endianness::Little,
        &debug_chunk::Prototype {
            words: 3,
            frame: 2,
            lines: vec![1; 3],
            locals: vec![],
            children: vec![debug_chunk::Prototype {
                words: 2,
                frame: 1,
                upvalues: 1,
                lines: vec![1; 2],
                locals: vec![],
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    let original = LuaModule::parse(&source).unwrap();
    let root = original.root_index();
    let child = original.prototypes()[root].children()[0];
    let mut bytes = patch_functions(
        &source,
        &[
            (
                root,
                vec![
                    word(version, Code::Closure, &[1, 0]),
                    word(version, Code::Call, &[0, 2, 1]),
                    word(version, Code::Return, &[0, 1, 0, 1]),
                ],
            ),
            (
                child,
                vec![
                    word(version, Code::Getupval, &[0, 0]),
                    word(version, Code::Return1, &[0]),
                ],
            ),
        ],
    );
    bytes[original.prototypes()[root].code_offset() - 4] = 1;
    bytes
}

fn exercise_captured_close(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let [entry, create, resume, yield_function, close] = args else {
        panic!("capture close test arguments");
    };
    let thread = e.call_function(*create, &[*entry])?[0];
    let yielded = e.call_function(*resume, &[thread, *yield_function])?;
    assert_eq!(yielded.len(), 2);
    assert_eq!(yielded[0], TRUE_VALUE);
    let closure = yielded[1];
    assert_eq!(e.call_function(*close, &[thread])?, vec![TRUE_VALUE]);
    assert_eq!(e.call_function(closure, &[])?, vec![*yield_function]);
    Ok(vec![thread, closure])
}

#[test]
fn lua54_coroutine_close_seals_captured_locals() {
    let bytes = captured_close_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let close = e.register_coroutine_close().unwrap();
    let parent = e.register_native(exercise_captured_close).unwrap();
    let values = e
        .run(
            parent,
            &[entry, create, resume, yield_function, close],
            RunConfig::default(),
        )
        .unwrap();
    e.collect_garbage(&values).unwrap();
    assert_eq!(
        e.run(values[1], &[], RunConfig::default()).unwrap(),
        vec![yield_function]
    );
}

#[test]
fn collecting_a_suspended_thread_seals_external_captures() {
    let bytes = captured_close_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    let yielded = e
        .run(resume, &[thread, yield_function], RunConfig::default())
        .unwrap();
    assert_eq!(yielded[0], TRUE_VALUE);
    let closure = yielded[1];
    e.collect_garbage(&[closure, yield_function]).unwrap();
    assert!(e.runtime.heap.validate(thread).is_err());
    assert_eq!(e.runtime.active_frames().count(), 0);
    assert_eq!(
        e.run(closure, &[], RunConfig::default()).unwrap(),
        vec![yield_function]
    );
}

fn gc_close_probe(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let key = e.runtime.heap.intern(b"gc_close_called").unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, TRUE_VALUE)
        .unwrap();
    Ok(vec![])
}

#[test]
fn collecting_a_suspended_thread_does_not_run_tbc_methods() {
    let bytes = close_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let closer = e.register_native(gc_close_probe).unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let close_key = e.runtime.heap.intern(b"__close").unwrap();
    e.runtime.heap.raw_set(mt, close_key, closer).unwrap();
    let item = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.set_metatable(item, mt).unwrap();
    let thread = e.run(create, &[entry], RunConfig::default()).unwrap()[0];
    assert_eq!(
        e.run(
            resume,
            &[thread, yield_function, item, item],
            RunConfig::default()
        )
        .unwrap(),
        vec![TRUE_VALUE, item]
    );
    e.collect_garbage(&[]).unwrap();
    assert!(e.runtime.heap.validate(thread).is_err());
    let flag = e.runtime.heap.intern(b"gc_close_called").unwrap();
    assert_eq!(
        e.runtime.heap.raw_get(e.runtime.globals(), flag).unwrap(),
        0
    );
    assert_eq!(e.runtime.active_frames().count(), 0);
}

fn coroutine_closer(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let id_key = e.runtime.heap.intern(b"id").unwrap();
    let id = e.runtime.heap.raw_get(args[0], id_key).unwrap();
    let log_key = e.runtime.heap.intern(b"close_log").unwrap();
    let log = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), log_key)
        .unwrap();
    let length_key = e.runtime.heap.intern(b"close_count").unwrap();
    let length = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), length_key)
        .unwrap() as u64
        + 1;
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), length_key, int(length as i64))
        .unwrap();
    e.runtime.heap.raw_set(log, int(length as i64), id).unwrap();
    e.runtime
        .heap
        .raw_set(log, int((length + 10) as i64), args[1])
        .unwrap();
    let mode_key = e.runtime.heap.intern(b"close_mode").unwrap();
    let mode = e
        .runtime
        .heap
        .raw_get(e.runtime.globals(), mode_key)
        .unwrap();
    if mode == id {
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), mode_key, 0)
            .unwrap();
        let guest_key = e.runtime.heap.intern(b"guest_error").unwrap();
        let guest = e
            .runtime
            .heap
            .raw_get(e.runtime.globals(), guest_key)
            .unwrap();
        if guest != 0 {
            return Err(e.raise(guest));
        }
        return Err(EnvironmentError::failure(
            "coroutine close test",
            "host refused",
        ));
    }
    let refuse_key = e.runtime.heap.intern(b"close_refuse").unwrap();
    if e.runtime
        .heap
        .raw_get(e.runtime.globals(), refuse_key)
        .unwrap()
        == id
    {
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), refuse_key, 0)
            .unwrap();
        return Err(EnvironmentError::failure(
            "coroutine close test",
            "host refused",
        ));
    }
    Ok(vec![])
}

fn exercise_coroutine_close(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let [entry, create, resume, yield_function, close, status, error_function] = args else {
        panic!("coroutine close test arguments");
    };
    let a = e.runtime.heap.new_table().unwrap();
    let b = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let id_key = e.runtime.heap.intern(b"id").unwrap();
    let close_key = e.runtime.heap.intern(b"__close").unwrap();
    let callback = e.register_native(coroutine_closer).unwrap();
    e.runtime.heap.raw_set(mt, close_key, callback).unwrap();
    e.runtime.heap.set_metatable(a, mt).unwrap();
    e.runtime.heap.set_metatable(b, mt).unwrap();
    let a_id = e.runtime.heap.intern(b"A").unwrap();
    let b_id = e.runtime.heap.intern(b"B").unwrap();
    e.runtime.heap.raw_set(a, id_key, a_id).unwrap();
    e.runtime.heap.raw_set(b, id_key, b_id).unwrap();
    let log = e.runtime.heap.new_table().unwrap();
    for (key, value) in [
        (b"close_log".as_slice(), log),
        (b"close_count", 0),
        (b"close_mode", 0),
        (b"close_refuse", 0),
        (b"guest_error", 0),
    ] {
        let key = e.runtime.heap.intern(key).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, value)
            .unwrap();
    }
    let fresh = e.call_function(*create, &[*entry])?[0];
    let running = e.register_coroutine_running().unwrap();
    let main = e.call_function(running, &[])?[0];
    assert!(e.call_function(*close, &[main]).is_err());
    assert_eq!(e.call_function(*close, &[fresh])?, vec![TRUE_VALUE]);
    assert_eq!(
        e.call_function(*status, &[fresh]).map(|v| e
            .runtime
            .heap
            .string(v[0])
            .unwrap()
            .to_vec())?,
        b"dead"
    );
    assert_eq!(e.call_function(*close, &[fresh])?, vec![TRUE_VALUE]);

    let suspended = e.call_function(*create, &[*entry])?[0];
    assert_eq!(
        e.call_function(*resume, &[suspended, *yield_function, a, b])?,
        vec![TRUE_VALUE, a]
    );
    assert_eq!(e.call_function(*close, &[suspended])?, vec![TRUE_VALUE]);
    assert_eq!(e.runtime.heap.raw_get(log, int(1)).unwrap(), b_id);
    assert_eq!(e.runtime.heap.raw_get(log, int(2)).unwrap(), a_id);
    assert_eq!(e.runtime.heap.raw_get(log, int(11)).unwrap(), 0);
    assert_eq!(e.runtime.heap.raw_get(log, int(12)).unwrap(), 0);
    assert_eq!(e.call_function(*close, &[suspended])?, vec![TRUE_VALUE]);

    let error = e.runtime.heap.new_table().unwrap();
    let guest_key = e.runtime.heap.intern(b"guest_error").unwrap();
    let mode_key = e.runtime.heap.intern(b"close_mode").unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), guest_key, error)
        .unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), mode_key, b_id)
        .unwrap();
    let throwing = e.call_function(*create, &[*entry])?[0];
    assert_eq!(
        e.call_function(*resume, &[throwing, *yield_function, a, b])?,
        vec![TRUE_VALUE, a]
    );
    assert_eq!(
        e.call_function(*close, &[throwing])?,
        vec![FALSE_VALUE, error]
    );
    assert_eq!(e.runtime.heap.raw_get(log, int(14)).unwrap(), error);
    assert_eq!(
        e.call_function(*close, &[throwing])?,
        vec![FALSE_VALUE, error]
    );
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), guest_key, 0)
        .unwrap();

    e.runtime
        .heap
        .raw_set(e.runtime.globals(), mode_key, b_id)
        .unwrap();
    let retry = e.call_function(*create, &[*entry])?[0];
    assert_eq!(
        e.call_function(*resume, &[retry, *yield_function, a, b])?,
        vec![TRUE_VALUE, a]
    );
    assert!(e.call_function(*close, &[retry]).is_err());
    assert_eq!(e.call_function(*close, &[retry])?, vec![TRUE_VALUE]);
    assert_eq!(e.runtime.heap.raw_get(log, int(5)).unwrap(), b_id);
    assert_eq!(e.runtime.heap.raw_get(log, int(6)).unwrap(), a_id);
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), guest_key, error)
        .unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), mode_key, b_id)
        .unwrap();
    let refuse_key = e.runtime.heap.intern(b"close_refuse").unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), refuse_key, a_id)
        .unwrap();
    let interrupted = e.call_function(*create, &[*entry])?[0];
    assert_eq!(
        e.call_function(*resume, &[interrupted, *yield_function, a, b])?,
        vec![TRUE_VALUE, a]
    );
    assert!(e.call_function(*close, &[interrupted]).is_err());
    assert_eq!(e.runtime.heap.raw_get(log, int(18)).unwrap(), error);
    assert_eq!(
        e.call_function(*close, &[interrupted])?,
        vec![FALSE_VALUE, error]
    );
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), guest_key, 0)
        .unwrap();
    let dead_error = e.runtime.heap.new_table().unwrap();
    let dead = e.call_function(*create, &[*error_function])?[0];
    assert_eq!(
        e.call_function(*resume, &[dead, dead_error])?,
        vec![FALSE_VALUE, dead_error]
    );
    assert_eq!(
        e.call_function(*close, &[dead])?,
        vec![FALSE_VALUE, dead_error]
    );
    Ok(vec![fresh, suspended, throwing, retry, dead, interrupted])
}

#[test]
fn lua54_coroutine_close_runs_scopes_and_retains_errors() {
    let bytes = close_entry();
    let module = LuaModule::parse(&bytes).unwrap();
    let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let entry = runtime.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let create = e.register_coroutine_create().unwrap();
    let resume = e.register_coroutine_resume().unwrap();
    let yield_function = e.register_coroutine_yield().unwrap();
    let close = e.register_coroutine_close().unwrap();
    let status = e.register_coroutine_status().unwrap();
    let error_function = e.register_error().unwrap();
    let parent = e.register_native(exercise_coroutine_close).unwrap();
    let values = e
        .run(
            parent,
            &[
                entry,
                create,
                resume,
                yield_function,
                close,
                status,
                error_function,
            ],
            RunConfig::default(),
        )
        .unwrap();
    assert_eq!(values.len(), 6);
    e.collect_garbage(&[close, values[4]]).unwrap();
    let dead_error = e.run(close, &[values[4]], RunConfig::default()).unwrap();
    assert_eq!(dead_error[0], FALSE_VALUE);
    e.runtime.heap.validate(dead_error[1]).unwrap();
}
