use super::finalizers::{global, put, save, text};
use super::*;
type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, super::coercion::Environment>;
const NORMAL: &[u8] = include_bytes!("../fixtures/vm-errors54.luac");
const STRIPPED: &[u8] = include_bytes!("../fixtures/vm-errors54-stripped.luac");
fn policy(version: Version) -> VmErrorPolicy {
    match version {
        Version::Lua51 => VmErrorPolicy::Lua51,
        Version::Lua52 => VmErrorPolicy::Lua52,
        Version::Lua53 => VmErrorPolicy::Lua53,
        Version::Lua54 => VmErrorPolicy::Lua54,
        Version::LuaJit21 | Version::LuaJit21BitOps => VmErrorPolicy::LuaJit21,
    }
}
fn attach(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.runtime.heap.set_metatable(args[0], args[1]).unwrap();
    Ok(vec![args[0]])
}
fn observe(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    let log = global(e, b"seen");
    let count = global(e, b"count") as u64 + 1;
    e.runtime
        .heap
        .raw_set(log, int(count as i64), args[0])
        .unwrap();
    save(e, b"count", int(count as i64));
    Ok(vec![])
}
fn setup<'m, 'data>(m: &'m LuaModule<'data>) -> Env<'m, 'data> {
    let runtime = LuaRuntime::new(m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
    e.vm_errors = policy(m.header().version);
    if m.header().version == Version::Lua54 {
        e.install_lua54_string_arithmetic().unwrap();
    }
    let log = e.runtime.heap.new_table().unwrap();
    save(&mut e, b"seen", log);
    save(&mut e, b"count", int(0));
    for (name, cb) in [
        (
            b"attach".as_slice(),
            attach as NativeCallback<super::coercion::Environment>,
        ),
        (b"observe", observe),
    ] {
        let callback = e.register_native(cb).unwrap();
        save(&mut e, name, callback);
    }
    e
}
fn argument(e: &mut Env<'_, '_>, descriptor: &str) -> u128 {
    match descriptor {
        "nil" => 0,
        "false" => FALSE_VALUE,
        "true" => TRUE_VALUE,
        "table" => e.runtime.heap.new_table().unwrap(),
        "nan" => float(f64::NAN),
        _ => {
            let (kind, value) = descriptor.split_once(':').unwrap();
            match kind {
                "int" => {
                    if matches!(
                        e.runtime.module().header().version,
                        Version::Lua51
                            | Version::Lua52
                            | Version::LuaJit21
                            | Version::LuaJit21BitOps
                    ) {
                        float(value.parse().unwrap())
                    } else {
                        int(value.parse().unwrap())
                    }
                }
                "float" => float(value.parse().unwrap()),
                "string" => e.runtime.heap.intern(value.as_bytes()).unwrap(),
                "named" => {
                    let table = e.runtime.heap.new_table().unwrap();
                    let mt = e.runtime.heap.new_table().unwrap();
                    let value = e.runtime.heap.intern(value.as_bytes()).unwrap();
                    put(e, mt, b"__name", value);
                    e.runtime.heap.set_metatable(table, mt).unwrap();
                    table
                }
                _ => panic!("invalid oracle descriptor"),
            }
        }
    }
}

fn legacy_fixture(version: &str, stripped: bool) -> &'static [u8] {
    match (version, stripped) {
        ("51", false) => include_bytes!("../fixtures/vm-errors-puc51.luac"),
        ("51", true) => include_bytes!("../fixtures/vm-errors-puc51-stripped.luac"),
        ("52", false) => include_bytes!("../fixtures/vm-errors-puc52.luac"),
        ("52", true) => include_bytes!("../fixtures/vm-errors-puc52-stripped.luac"),
        ("53", false) => include_bytes!("../fixtures/vm-errors-puc53.luac"),
        ("53", true) => include_bytes!("../fixtures/vm-errors-puc53-stripped.luac"),
        _ => panic!("bad oracle version"),
    }
}
#[test]
fn legacy_puc_vm_errors_match_native_messages_names_and_handlers() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors-puc-native.json")).unwrap();
    for case in oracle.as_array().unwrap() {
        let bytes = legacy_fixture(
            case["version"].as_str().unwrap(),
            case["stripped"].as_bool().unwrap(),
        );
        let m = LuaModule::parse(bytes).unwrap();
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let name = e
            .runtime
            .heap
            .intern(case["case"].as_str().unwrap().as_bytes())
            .unwrap();
        let left = argument(&mut e, case["args"][0].as_str().unwrap());
        let right = argument(&mut e, case["args"][1].as_str().unwrap());
        let handlers = e.runtime.heap.new_table().unwrap();
        save(&mut e, b"handlers", handlers);
        save(&mut e, b"handler_count", int(0));
        let value = if case["protected"].as_bool().unwrap() {
            let handler = e.register_native(handler).unwrap();
            let entry = e.register_native(protect).unwrap();
            let result = e
                .run(
                    entry,
                    &[root, handler, name, left, right],
                    RunConfig::default(),
                )
                .unwrap_or_else(|err| panic!("{case}: {err:?}"));
            assert_eq!(result[0], FALSE_VALUE);
            assert!(e.runtime.last_failure.is_none());
            result[1]
        } else {
            let error = e
                .run(root, &[name, left, right], RunConfig::default())
                .unwrap_err();
            e.raised_value(&error)
                .unwrap()
                .unwrap_or_else(|| panic!("{case}: {error:?}"))
        };
        assert_eq!(text(&e, value), case["message"].as_str().unwrap(), "{case}");
        let count = global(&mut e, b"handler_count") as u64;
        let actual: Vec<_> = (1..=count)
            .map(|i| text(&e, e.runtime.heap.raw_get(handlers, int(i as i64)).unwrap()))
            .collect();
        let expected: Vec<_> = case["handlers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(actual, expected, "{case}");
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}
#[test]
fn jit_vm_errors_match_native_messages_names_and_handlers() {
    assert_eq!(
        include_bytes!("../fixtures/vm-errors-jit-bit.luac")[4] & 0x18,
        0x18
    );
    assert_eq!(
        include_bytes!("../fixtures/vm-errors-jit-bit-fr1.luac")[4] & 0x18,
        0x10
    );
    check_jit_errors(
        include_str!("../fixtures/vm-errors-jit-native.json"),
        include_bytes!("../fixtures/vm-errors-jit.luac"),
        include_bytes!("../fixtures/vm-errors-jit-stripped.luac"),
    );
    check_jit_errors(
        include_str!("../fixtures/vm-errors-jit-bit-native.json"),
        include_bytes!("../fixtures/vm-errors-jit-bit.luac"),
        include_bytes!("../fixtures/vm-errors-jit-bit-stripped.luac"),
    );
    check_jit_errors(
        include_str!("../fixtures/vm-errors-jit-bit-fr1-native.json"),
        include_bytes!("../fixtures/vm-errors-jit-bit-fr1.luac"),
        include_bytes!("../fixtures/vm-errors-jit-bit-fr1-stripped.luac"),
    );
}
fn check_jit_errors(oracle: &str, normal: &[u8], stripped: &[u8]) {
    let oracle: serde_json::Value = serde_json::from_str(oracle).unwrap();
    let mut mismatches = vec![];
    for case in oracle.as_array().unwrap() {
        let bytes = if case["stripped"].as_bool().unwrap() {
            stripped
        } else {
            normal
        };
        let m = LuaModule::parse(bytes).unwrap();
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        save(&mut e, b"failure_root", root);
        let name = e
            .runtime
            .heap
            .intern(case["case"].as_str().unwrap().as_bytes())
            .unwrap();
        let left = argument(&mut e, case["args"][0].as_str().unwrap());
        let right = argument(&mut e, case["args"][1].as_str().unwrap());
        let handlers = e.runtime.heap.new_table().unwrap();
        save(&mut e, b"handlers", handlers);
        save(&mut e, b"handler_count", int(0));
        let value = if case["protected"].as_bool().unwrap() {
            let handler = e
                .register_native(if case["handler_error"] == true {
                    jit_error_handler
                } else {
                    handler
                })
                .unwrap();
            let entry = e.register_native(protect).unwrap();
            let result = e
                .run(
                    entry,
                    &[root, handler, name, left, right],
                    RunConfig::default(),
                )
                .unwrap_or_else(|err| panic!("{case}: {err:?}"));
            assert_eq!(result[0], FALSE_VALUE);
            assert!(e.runtime.last_failure.is_none());
            result[1]
        } else {
            let error = e
                .run(root, &[name, left, right], RunConfig::default())
                .unwrap_err();
            e.raised_value(&error)
                .unwrap()
                .unwrap_or_else(|| panic!("{case}: {error:?}"))
        };
        if text(&e, value) != case["message"].as_str().unwrap() {
            mismatches.push(format!("{case}: got {}", text(&e, value)));
            continue;
        }
        let count = global(&mut e, b"handler_count") as u64;
        let actual: Vec<_> = (1..=count)
            .map(|i| text(&e, e.runtime.heap.raw_get(handlers, int(i as i64)).unwrap()))
            .collect();
        let expected: Vec<_> = case["handlers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(actual, expected, "{case}");
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}
fn jit_error_handler(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let log = global(e, b"handlers");
    let count = global(e, b"handler_count") as u64 + 1;
    e.runtime
        .heap
        .raw_set(log, int(count as i64), args[0])
        .unwrap();
    save(e, b"handler_count", int(count as i64));
    let root = global(e, b"failure_root");
    let which = e.runtime.heap.intern(b"len").unwrap();
    e.call_function(root, &[which, FALSE_VALUE])
}
#[test]
fn jit_source_identifiers_match_native_loader_names_and_control_bytes() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors-jit-prefix.json")).unwrap();
    for (index, case) in oracle.as_array().unwrap().iter().enumerate() {
        let bytes: Vec<u8> = case["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let m = LuaModule::parse(&bytes).unwrap();
        let mut e = setup(&m);
        e.luajit_chunk_name = Some(
            case["loader_name"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect(),
        );
        let root = e.runtime.load_root().unwrap();
        let error = e.run(root, &[], RunConfig::default()).unwrap_err();
        let value = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(
            text(&e, value),
            case["message"].as_str().unwrap(),
            "case {index}"
        );
    }
}
#[test]
fn legacy_puc_source_identifiers_match_native_rendering() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors-puc-prefix.json")).unwrap();
    for case in oracle.as_array().unwrap() {
        let bytes: Vec<u8> = case["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let m = LuaModule::parse(&bytes).unwrap();
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let arguments = if case.get("loader_name").is_some() {
            vec![e.runtime.heap.intern(b"len").unwrap(), FALSE_VALUE]
        } else {
            vec![]
        };
        let error = e.run(root, &arguments, RunConfig::default()).unwrap_err();
        let value = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(
            text(&e, value),
            case["message"].as_str().unwrap(),
            "version {} loader {:?}",
            case["version"],
            case.get("loader_name")
        );
    }
}
#[test]
fn modeled_vm_errors_match_native_strings_names_sources_and_scope_arguments() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors54-native.json")).unwrap();
    for case in oracle.as_array().unwrap() {
        if case["protected"].as_bool().unwrap() {
            continue;
        }
        let bytes = if case["stripped"].as_bool().unwrap() {
            STRIPPED
        } else {
            NORMAL
        };
        let m = LuaModule::parse(bytes).unwrap();
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let which = case["case"].as_str().unwrap();
        let name = e.runtime.heap.intern(which.as_bytes()).unwrap();
        let args = case["args"].as_array().unwrap();
        let left = argument(&mut e, args[0].as_str().unwrap());
        let right = argument(&mut e, args[1].as_str().unwrap());
        let error = e
            .run(root, &[name, left, right], RunConfig::default())
            .unwrap_err();
        let value = e
            .raised_value(&error)
            .unwrap()
            .unwrap_or_else(|| panic!("{case}: {error:?} {:?}", e.runtime.last_error));
        assert_eq!(text(&e, value), case["message"].as_str().unwrap(), "{case}");
        let seen = global(&mut e, b"seen");
        let count = global(&mut e, b"count") as u64;
        let values: Vec<_> = (1..=count)
            .map(|i| text(&e, e.runtime.heap.raw_get(seen, int(i as i64)).unwrap()))
            .collect();
        let expected: Vec<_> = case["observed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(values, expected, "{case}");
        assert_eq!(e.runtime.active_frames().count(), 0, "{case}");
        assert_eq!(e.runtime.pending_close_slots().count(), 0, "{case}");
    }
}

fn handler(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    let handlers = global(e, b"handlers");
    let count = global(e, b"handler_count") as u64 + 1;
    e.runtime
        .heap
        .raw_set(handlers, int(count as i64), args[0])
        .unwrap();
    save(e, b"handler_count", int(count as i64));
    let mut message = b"handled:".to_vec();
    message.extend_from_slice(e.runtime.heap.string(args[0]).unwrap());
    Ok(vec![e.runtime.heap.intern(&message).unwrap()])
}
fn protect(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    match e.protected_call(args[0], &args[2..], Some(args[1]))? {
        ProtectedCall::Returned(_) => panic!("expected native error"),
        ProtectedCall::Raised(value) => Ok(vec![FALSE_VALUE, value]),
    }
}
#[test]
fn native_vm_error_objects_run_handlers_before_close_and_preserve_caught_results() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors54-native.json")).unwrap();
    for case in oracle
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["protected"].as_bool().unwrap())
    {
        let bytes = if case["stripped"].as_bool().unwrap() {
            STRIPPED
        } else {
            NORMAL
        };
        let m = LuaModule::parse(bytes).unwrap();
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let which = e
            .runtime
            .heap
            .intern(case["case"].as_str().unwrap().as_bytes())
            .unwrap();
        let args = case["args"].as_array().unwrap();
        let left = argument(&mut e, args[0].as_str().unwrap());
        let right = argument(&mut e, args[1].as_str().unwrap());
        let handlers = e.runtime.heap.new_table().unwrap();
        save(&mut e, b"handlers", handlers);
        save(&mut e, b"handler_count", int(0));
        let handler = e.register_native(handler).unwrap();
        let entry = e.register_native(protect).unwrap();
        let result = e
            .run(
                entry,
                &[root, handler, which, left, right],
                RunConfig::default(),
            )
            .unwrap();
        assert_eq!(result[0], FALSE_VALUE);
        assert_eq!(
            text(&e, result[1]),
            case["message"].as_str().unwrap(),
            "{case}"
        );
        for (table_name, count_name, expected_name) in [
            (b"seen".as_slice(), b"count".as_slice(), "observed"),
            (b"handlers", b"handler_count", "handlers"),
        ] {
            let table = global(&mut e, table_name);
            let count = global(&mut e, count_name) as u64;
            let actual: Vec<_> = (1..=count)
                .map(|i| text(&e, e.runtime.heap.raw_get(table, int(i as i64)).unwrap()))
                .collect();
            let expected: Vec<_> = case[expected_name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_owned())
                .collect();
            assert_eq!(actual, expected, "{case}");
        }
        assert!(e.runtime.last_failure.is_none());
    }
}
#[test]
fn native_source_rendering_handles_truncation_nuls_and_string_chunks() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors54-prefix.json")).unwrap();
    for case in oracle.as_array().unwrap() {
        let bytes: Vec<u8> = case["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let m = LuaModule::parse(&bytes).unwrap();
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let error = e.run(root, &[], RunConfig::default()).unwrap_err();
        let value = e.raised_value(&error).unwrap().unwrap();
        assert_eq!(text(&e, value), case["message"].as_str().unwrap());
    }
}

fn unhandled(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    match e.protected_call(args[0], &args[1..], None)? {
        ProtectedCall::Raised(_) => panic!("host/model refusal was caught"),
        ProtectedCall::Returned(values) => Ok(values),
    }
}
fn same_named_host_fault(_: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::architectural_fault(
        architectura_core::FaultKind::software("LUA_INTEGER_DIVIDE_BY_ZERO"),
    ))
}
fn host_refusal(_: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::failure("VM error test", "host refused"))
}
#[test]
fn vm_error_mapping_never_catches_host_fault_names_or_admission_limits() {
    for bytes in [
        NORMAL,
        legacy_fixture("51", false),
        legacy_fixture("52", false),
        legacy_fixture("53", false),
        include_bytes!("../fixtures/vm-errors-jit.luac"),
        include_bytes!("../fixtures/vm-errors-jit-bit.luac"),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        for (callback, expected) in [
            (
                same_named_host_fault as NativeCallback<super::coercion::Environment>,
                EnvironmentError::architectural_fault(architectura_core::FaultKind::software(
                    "LUA_INTEGER_DIVIDE_BY_ZERO",
                )),
            ),
            (
                host_refusal,
                EnvironmentError::failure("VM error test", "host refused"),
            ),
        ] {
            let mut e = setup(&m);
            let root = e.runtime.load_root().unwrap();
            let which = e.runtime.heap.intern(b"call_global").unwrap();
            let target = e.register_native(callback).unwrap();
            save(&mut e, b"absent_global", target);
            let entry = e.register_native(unhandled).unwrap();
            let error = e
                .run(entry, &[root, which], RunConfig::default())
                .unwrap_err();
            assert_eq!(error, expected);
            assert_eq!(e.raised_value(&error).unwrap(), None);
        }
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let error = e
            .run(
                root,
                &[],
                RunConfig {
                    instructions: 0,
                    ..RunConfig::default()
                },
            )
            .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::InstructionLimit));
        assert_eq!(e.raised_value(&error).unwrap(), None);
    }
}

#[test]
fn error_object_budget_failures_and_default_model_policy_remain_distinct() {
    let prefix: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors54-prefix.json")).unwrap();
    let legacy: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors-puc-prefix.json")).unwrap();
    let jit: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors-jit-prefix.json")).unwrap();
    for case in [
        &prefix[0],
        &jit[0],
        legacy
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["version"] == "51")
            .unwrap(),
        legacy
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["version"] == "52")
            .unwrap(),
        legacy
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["version"] == "53")
            .unwrap(),
    ] {
        let bytes: Vec<u8> = case["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let m = LuaModule::parse(&bytes).unwrap();
        let runtime = LuaRuntime::new(
            &m,
            HeapLimits {
                string_bytes: 32,
                ..HeapLimits::default()
            },
        )
        .unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        let root = e.runtime.load_root().unwrap();
        let entry = e.register_native(unhandled).unwrap();
        e.vm_errors = policy(m.header().version);
        let error = e.run(entry, &[root], RunConfig::default()).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::StringLimit));
        assert_eq!(e.raised_value(&error).unwrap(), None);
        let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(super::coercion::Environment::default(), runtime);
        assert_eq!(e.vm_errors, VmErrorPolicy::ModelFaults);
        let root = e.runtime.load_root().unwrap();
        let entry = e.register_native(unhandled).unwrap();
        let error = e.run(entry, &[root], RunConfig::default()).unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::LengthError));
        assert_eq!(e.raised_value(&error).unwrap(), None);
    }
}

fn native_invalid_call(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.call_function(0, &[])
}
#[test]
fn native_callback_errors_do_not_borrow_older_lua_source_locations() {
    let m = LuaModule::parse(NORMAL).unwrap();
    let mut e = setup(&m);
    let root = e.runtime.load_root().unwrap();
    let which = e.runtime.heap.intern(b"call_global").unwrap();
    let callback = e.register_native(native_invalid_call).unwrap();
    save(&mut e, b"absent_global", callback);
    let error = e.run(root, &[which], RunConfig::default()).unwrap_err();
    let value = e.raised_value(&error).unwrap().unwrap();
    assert_eq!(text(&e, value), "attempt to call a nil value");
}

#[test]
fn vm_errors_become_finalizer_warnings_during_collection_and_shutdown() {
    let prefix: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors54-prefix.json")).unwrap();
    let bytes: Vec<u8> = prefix[0]["bytes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect();
    let m = LuaModule::parse(&bytes).unwrap();
    for shutdown in [false, true] {
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let mt = e.runtime.heap.new_table().unwrap();
        put(&mut e, mt, b"__gc", root);
        for _ in 0..2 {
            let owner = e.runtime.heap.new_table().unwrap();
            e.runtime.heap.set_metatable(owner, mt).unwrap();
        }
        let bad_method = argument(&mut e, "named:NamedGc\0ignored");
        let bad_mt = e.runtime.heap.new_table().unwrap();
        put(&mut e, bad_mt, b"__gc", bad_method);
        let owner = e.runtime.heap.new_table().unwrap();
        e.runtime.heap.set_metatable(owner, bad_mt).unwrap();
        let report = if shutdown {
            e.shutdown(RunConfig::default()).unwrap().1.finalization
        } else {
            e.collect_with_finalizers(&[], RunConfig::default())
                .unwrap()
        };
        assert_eq!(report.finalizers, 3);
        assert_eq!(report.warnings.len(), 3);
        assert_eq!(
            report.warnings[0],
            b"error in __gc (attempt to call a NamedGc value (metamethod '__gc'))"
        );
        let expected =
            format!("error in __gc ({})", prefix[0]["message"].as_str().unwrap()).into_bytes();
        assert_eq!(report.warnings[1], expected);
        assert_eq!(report.warnings[2], expected);
    }
}

const FINALIZER_CALLS: architectura_core::RegisterDesc =
    architectura_core::RegisterDesc::new(architectura_core::RegisterId::system(104, 0), 64);
fn record_finalizer(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    use architectura::reference::RegisterEnvironment;
    let count = e.inner.read_register(FINALIZER_CALLS)?.low_u64();
    e.inner
        .state
        .set_register(
            FINALIZER_CALLS,
            architectura::reference::BitVector::from_u64(count + 1, 64).unwrap(),
        )
        .unwrap();
    Ok(vec![])
}
#[test]
fn legacy_vm_errors_follow_native_finalizer_status_and_retry_behavior() {
    use architectura::reference::RegisterEnvironment;
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/vm-errors-puc-finalizers.json")).unwrap();
    for case in oracle.as_array().unwrap() {
        let bytes: Vec<u8> = case["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u8)
            .collect();
        let m = LuaModule::parse(&bytes).unwrap();
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        e.inner
            .state
            .set_register(
                FINALIZER_CALLS,
                architectura::reference::BitVector::from_u64(0, 64).unwrap(),
            )
            .unwrap();
        let record = e.register_native(record_finalizer).unwrap();
        save(&mut e, b"record", record);
        let mt = e.runtime.heap.new_table().unwrap();
        put(&mut e, mt, b"__gc", root);
        for _ in 0..2 {
            let owner = e.runtime.heap.new_table().unwrap();
            e.runtime.heap.set_metatable(owner, mt).unwrap();
        }
        for run in case["runs"].as_array().unwrap() {
            let result = e.collect_with_finalizers(&[], RunConfig::default());
            if run["ok"].as_bool().unwrap() {
                assert!(result.is_ok(), "{case}: {result:?}");
            } else {
                let error = result.unwrap_err();
                assert!(
                    matches!(&error,EnvironmentError::ArchitecturalValueFault{kind,..} if *kind==LUA_FINALIZER_ERROR)
                );
                let value = e.raised_value(&error).unwrap().unwrap();
                assert_eq!(text(&e, value), run["message"].as_str().unwrap());
            }
            assert_eq!(
                e.inner.read_register(FINALIZER_CALLS).unwrap().low_u64(),
                run["calls"].as_u64().unwrap()
            );
        }
        let (mut inner, report) = e.shutdown(RunConfig::default()).unwrap();
        assert_eq!(report.finalization.finalizers, 0);
        assert!(report.finalization.warnings.is_empty());
        assert_eq!(
            inner.read_register(FINALIZER_CALLS).unwrap().low_u64(),
            if case["version"] == "51" { 0 } else { 2 }
        );
    }
}
