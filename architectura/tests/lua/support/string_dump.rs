use super::*;

fn output(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    dump: u128,
    function: u128,
    mode: Option<u128>,
) -> Vec<u8> {
    let mut args = vec![function];
    args.extend(mode);
    let result = e.run(dump, &args, RunConfig::default()).unwrap();
    e.runtime.heap.string(result[0]).unwrap().to_vec()
}

fn module_writer(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    prototype: usize,
    options: StringDumpOptions,
) -> Result<Vec<u8>, EnvironmentError> {
    assert_eq!(prototype, e.runtime.module().root_index());
    assert_eq!(options, StringDumpOptions::default());
    Ok(e.runtime.module().bytes().to_vec())
}

fn options_writer(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    prototype: usize,
    options: StringDumpOptions,
) -> Result<Vec<u8>, EnvironmentError> {
    Ok(vec![
        prototype as u8,
        options.strip as u8,
        options.deterministic as u8,
    ])
}

fn large_writer(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: usize,
    _: StringDumpOptions,
) -> Result<Vec<u8>, EnvironmentError> {
    Ok(vec![b'x'; 1024])
}

fn failing_writer(
    _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _: usize,
    _: StringDumpOptions,
) -> Result<Vec<u8>, EnvironmentError> {
    Err(EnvironmentError::failure(
        "test dump writer",
        "writer failed",
    ))
}

#[test]
fn string_dump_passes_admitted_prototype_to_target_writer() {
    let jit = jit_numbers(false, false);
    for source in [NUMBERS[0], NUMBERS[1], NUMBERS[2], NUMBERS[3], &jit] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let function = e.runtime.load_root().unwrap();
        let dump = e.register_string_dump().unwrap();
        let error = e.run(dump, &[function], RunConfig::default()).unwrap_err();
        assert!(matches!(error, EnvironmentError::Unsupported { .. }));
        e.string_dump = Some(module_writer);
        let bytes = output(&mut e, dump, function, None);
        let parsed = LuaModule::parse(&bytes).unwrap();
        assert_eq!(parsed.header().version, module.header().version);
        assert_eq!(bytes, module.bytes());
    }
}

#[test]
fn string_dump_requires_writer_for_stripped_and_deterministic_modes() {
    for source in [NUMBERS[3], NUMBERS[4]] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let function = e.runtime.load_root().unwrap();
        let dump = e.register_string_dump().unwrap();
        let error = e
            .run(dump, &[function, TRUE_VALUE], RunConfig::default())
            .unwrap_err();
        assert!(matches!(error, EnvironmentError::Unsupported { .. }));
        if module.header().version.is_luajit() {
            let deterministic = e.runtime.heap.intern(b"d").unwrap();
            let error = e
                .run(dump, &[function, deterministic], RunConfig::default())
                .unwrap_err();
            assert!(matches!(error, EnvironmentError::Unsupported { .. }));
        }
    }
}

#[test]
fn string_dump_uses_versioned_strip_and_luajit_mode_flags() {
    let jit = jit_numbers(false, false);
    for (source, modern, is_jit) in [
        (NUMBERS[0], false, false),
        (NUMBERS[1], false, false),
        (NUMBERS[2], true, false),
        (NUMBERS[3], true, false),
        (jit.as_slice(), false, true),
    ] {
        let module = LuaModule::parse(source).unwrap();
        let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
        let function = e.runtime.load_root().unwrap();
        let dump = e.register_string_dump().unwrap();
        e.string_dump = Some(options_writer);
        let root = module.root_index() as u8;
        assert_eq!(
            output(&mut e, dump, function, Some(TRUE_VALUE)),
            [root, u8::from(modern || is_jit), 0]
        );
        assert_eq!(
            output(&mut e, dump, function, Some(FALSE_VALUE)),
            [root, 0, 0]
        );
        assert_eq!(
            output(&mut e, dump, function, Some(int(0))),
            [root, u8::from(modern || is_jit), 0]
        );
        let mode = e.runtime.heap.intern(b"d\0s").unwrap();
        assert_eq!(
            output(&mut e, dump, function, Some(mode)),
            [root, u8::from(modern), u8::from(is_jit)]
        );
        let mode = e.runtime.heap.intern(b"sd").unwrap();
        assert_eq!(
            output(&mut e, dump, function, Some(mode)),
            [root, u8::from(modern || is_jit), u8::from(is_jit)]
        );
    }
}

#[test]
fn string_dump_rejects_nonfunctions_and_native_functions_before_writer() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.string_dump = Some(options_writer);
    let dump = e.register_string_dump().unwrap();
    let native = e.register_native(|_, _| Ok(vec![])).unwrap();
    for (value, expected) in [
        (
            0,
            "bad argument #1 to 'string.dump' (function expected, got nil)",
        ),
        (
            int(2),
            "bad argument #1 to 'string.dump' (function expected, got number)",
        ),
        (native, "unable to dump given function"),
    ] {
        let error = e.run(dump, &[value], RunConfig::default()).unwrap_err();
        let raised = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(e.runtime.heap.string(raised).unwrap(), expected.as_bytes());
    }
}

#[test]
fn string_dump_propagates_writer_failures_and_bounds_output() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(
        &module,
        HeapLimits {
            string_bytes: 16,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let function = e.runtime.load_root().unwrap();
    let dump = e.register_string_dump().unwrap();
    e.string_dump = Some(failing_writer);
    let error = e.run(dump, &[function], RunConfig::default()).unwrap_err();
    assert!(matches!(
        error,
        EnvironmentError::Failure {
            surface: "test dump writer",
            ..
        }
    ));
    e.string_dump = Some(large_writer);
    let error = e.run(dump, &[function], RunConfig::default()).unwrap_err();
    assert!(matches!(error, EnvironmentError::Failure { .. }));
    assert!(e.raised_value(&error).unwrap().is_none());
}
