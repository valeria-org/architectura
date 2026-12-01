use super::*;

type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
pub(super) fn put<E>(e: &mut RuntimeEnvironment<'_, '_, E>, table: u128, name: &[u8], value: u128) {
    let key = e.runtime.heap.intern(name).unwrap();
    e.runtime.heap.raw_set(table, key, value).unwrap();
}
pub(super) fn field<E>(e: &mut RuntimeEnvironment<'_, '_, E>, table: u128, name: &[u8]) -> u128 {
    let key = e.runtime.heap.intern(name).unwrap();
    e.runtime.heap.raw_get(table, key).unwrap()
}
pub(super) fn global<E>(e: &mut RuntimeEnvironment<'_, '_, E>, name: &[u8]) -> u128 {
    field(e, e.runtime.globals(), name)
}
pub(super) fn save<E>(e: &mut RuntimeEnvironment<'_, '_, E>, name: &[u8], value: u128) {
    put(e, e.runtime.globals(), name, value);
}
pub(super) fn text<E>(e: &RuntimeEnvironment<'_, '_, E>, value: u128) -> String {
    String::from_utf8(e.runtime.heap.string(value).unwrap().to_vec()).unwrap()
}
fn log(e: &mut Env<'_, '_>, text: &str) {
    let table = global(e, b"log");
    let index = e.runtime.heap.table_entry_count(); // only an upper bound
    let next = (1..=index + 1)
        .find(|&i| e.runtime.heap.raw_get(table, int(i as i64)).unwrap() == 0)
        .unwrap();
    let text = e.runtime.heap.intern(text.as_bytes()).unwrap();
    e.runtime
        .heap
        .raw_set(table, int(next as i64), text)
        .unwrap();
}
fn table(e: &mut Env<'_, '_>, id: &str) -> u128 {
    let table = e.runtime.heap.new_table().unwrap();
    let id = e.runtime.heap.intern(id.as_bytes()).unwrap();
    put(e, table, b"id", id);
    table
}
pub(super) fn make(e: &mut Env<'_, '_>, id: &str, mt: u128) -> u128 {
    let table = table(e, id);
    e.runtime.heap.set_metatable(table, mt).unwrap();
    let weakv = global(e, b"weakv");
    let weakk = global(e, b"weakk");
    e.runtime.heap.raw_set(weakv, int(1), table).unwrap();
    e.runtime.heap.raw_set(weakk, table, TRUE_VALUE).unwrap();
    // Remember identities as non-root scalar bits so the harness can inspect
    // a surviving weak key without providing a non-native liveness edge.
    let count = global(e, b"watch_count") as u64 + 1;
    save(e, b"watch_count", int(count as i64));
    save(
        e,
        format!("watch{count}").as_bytes(),
        int(table as u64 as i64),
    );
    table
}
pub(super) fn weak(e: &mut Env<'_, '_>, mode: &[u8]) -> u128 {
    let table = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let mode = e.runtime.heap.intern(mode).unwrap();
    put(e, mt, b"__mode", mode);
    e.runtime.heap.set_metatable(table, mt).unwrap();
    table
}
fn other(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let id = field(e, args[0], b"id");
    log(e, &format!("other:{}", text(e, id)));
    Ok(vec![])
}
fn called(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let id = field(e, args[1], b"id");
    log(e, &format!("called:{}", text(e, id)));
    Ok(vec![])
}
fn fin(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let extra = global(e, b"extra_bits") as u64;
    if extra != 0 {
        e.runtime
            .heap
            .validate(TABLE_TAG | u128::from(extra))
            .unwrap();
    }
    let t = args[0];
    let id = field(e, t, b"id");
    let id = text(e, id);
    let which = global(e, b"case");
    let which = text(e, which);
    let calls = global(e, b"calls") as u64 + 1;
    save(e, b"calls", int(calls as i64));
    log(e, &format!("fin:{id}"));
    let weakv = global(e, b"weakv");
    let weakk = global(e, b"weakk");
    let v = e.runtime.heap.raw_get(weakv, int(1)).unwrap() != 0;
    let k = e.runtime.heap.raw_get(weakk, t).unwrap() != 0;
    log(e, &format!("weak:{v}:{k}"));
    match which.as_str() {
        "host_failure" if id == "B" => {
            return Err(EnvironmentError::failure("finalizer test", "host refused"))
        }
        "resurrect" => save(e, b"held", t),
        "rearm" if calls == 1 => {
            let mt = global(e, b"mt");
            e.runtime.heap.set_metatable(t, mt).unwrap();
        }
        "recursive" => {
            let report = e.collect_with_finalizers(&[], RunConfig::default())?;
            log(
                e,
                if report.collection.is_some() {
                    "inner:true:number"
                } else {
                    "inner:true:nil"
                },
            );
        }
        "recursive_error" => {
            if id == "B" {
                e.collect_with_finalizers(&[], RunConfig::default())?;
            } else {
                let message = e.runtime.heap.intern(b"nested payload").unwrap();
                return Err(e.raise(message));
            }
        }
        "new" if id == "B" => {
            let added = table(e, "C");
            let mt = global(e, b"mt");
            e.runtime.heap.set_metatable(added, mt).unwrap();
        }
        case if id == "B" && case.starts_with("error_") => {
            let value = match case {
                "error_string" => e.runtime.heap.intern(b"gc payload").unwrap(),
                "error_nul" => e.runtime.heap.intern(b"gc\0payload").unwrap(),
                "error_nil" => 0,
                "error_number" => int(23),
                "error_table" => e.runtime.heap.new_table().unwrap(),
                _ => unreachable!(),
            };
            return Err(e.raise(value));
        }
        _ => (),
    }
    Ok(vec![])
}

fn setup(e: &mut Env<'_, '_>, case: &str) {
    let log = e.runtime.heap.new_table().unwrap();
    save(e, b"log", log);
    let weakv = weak(e, b"v");
    save(e, b"weakv", weakv);
    let weakk = weak(e, b"k");
    save(e, b"weakk", weakk);
    let which = e.runtime.heap.intern(case.as_bytes()).unwrap();
    save(e, b"case", which);
    save(e, b"calls", int(0));
    let mt = e.runtime.heap.new_table().unwrap();
    save(e, b"mt", mt);
    let method = e.register_native(fin).unwrap();
    put(e, mt, b"__gc", method);
    match case {
        "order" => {
            let a = table(e, "A");
            let b = table(e, "B");
            let c = table(e, "C");
            for t in [c, a, b] {
                e.runtime.heap.set_metatable(t, mt).unwrap();
            }
        }
        "reattach_order" => {
            let a = make(e, "A", mt);
            make(e, "B", mt);
            e.runtime.heap.set_metatable(a, mt).unwrap();
        }
        "late" | "reattach" => {
            let meta = e.runtime.heap.new_table().unwrap();
            let t = make(e, "A", meta);
            put(e, meta, b"__gc", method);
            if case == "reattach" {
                e.runtime.heap.set_metatable(t, meta).unwrap();
            }
        }
        "remove" => {
            make(e, "A", mt);
            put(e, mt, b"__gc", 0);
        }
        "switch" => {
            let t = make(e, "A", mt);
            let meta = e.runtime.heap.new_table().unwrap();
            let other = e.register_native(other).unwrap();
            put(e, meta, b"__gc", other);
            e.runtime.heap.set_metatable(t, meta).unwrap();
        }
        "nil_mt" => {
            let t = make(e, "A", mt);
            e.runtime.heap.set_metatable(t, 0).unwrap();
        }
        "false" | "number" | "callable" | "callable_bad" => {
            let method = match case {
                "false" => FALSE_VALUE,
                "number" => int(23),
                _ => {
                    let method = e.runtime.heap.new_table().unwrap();
                    let meta = e.runtime.heap.new_table().unwrap();
                    let called = if case == "callable_bad" {
                        FALSE_VALUE
                    } else {
                        e.register_native(called).unwrap()
                    };
                    put(e, meta, b"__call", called);
                    e.runtime.heap.set_metatable(method, meta).unwrap();
                    method
                }
            };
            let meta = e.runtime.heap.new_table().unwrap();
            put(e, meta, b"__gc", method);
            make(e, "A", meta);
        }
        "recursive" | "recursive_error" | "new" | "host_failure" | "error_string" | "error_nul"
        | "error_nil" | "error_number" | "error_table" => {
            make(e, "A", mt);
            make(e, "B", mt);
        }
        _ => {
            make(e, "A", mt);
        }
    }
}

fn attach(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.runtime.heap.set_metatable(args[0], args[1]).unwrap();
    Ok(vec![args[0]])
}
fn collect(e: &mut Env<'_, '_>, _args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_with_finalizers(&[], RunConfig::default())?;
    Ok(vec![])
}
fn checkpoint(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    assert!(e.active_lua_frames().len() >= 2);
    let before = e.runtime.module().header().version;
    let report = e.collect_with_finalizers(&[], RunConfig::default())?;
    assert_eq!(report.collection.is_none(), before == Version::Lua54);
    e.runtime.heap.validate(args[0]).unwrap();
    let n = field(e, args[0], b"n");
    assert!(
        matches!(n as u64, 1 | 10) || [1.0f64.to_bits(), 10.0f64.to_bits()].contains(&(n as u64))
    );
    let checks = global(e, b"checks") as u64 + 1;
    save(e, b"checks", int(checks as i64));
    Ok(vec![])
}

#[test]
fn compiled_finalizers_share_open_cells_and_nested_collections() {
    for bytes in [
        include_bytes!("../fixtures/finalizers51.luac").as_slice(),
        include_bytes!("../fixtures/finalizers52.luac"),
        include_bytes!("../fixtures/finalizers53.luac"),
        include_bytes!("../fixtures/finalizers54.luac"),
        include_bytes!("../fixtures/finalizers-luajit.luac"),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        save(&mut e, b"checks", int(0));
        for (name, callback) in [
            (
                b"attach".as_slice(),
                attach as NativeCallback<ConcreteEnvironment>,
            ),
            (b"collect", collect),
            (b"checkpoint", checkpoint),
        ] {
            let value = e.register_native(callback).unwrap();
            save(&mut e, name, value);
        }
        let modern = matches!(
            m.header().version,
            Version::Lua52 | Version::Lua53 | Version::Lua54
        );
        let result = e.run(root, &[], RunConfig::default()).unwrap();
        assert_eq!(
            result,
            [if !modern {
                FALSE_VALUE
            } else if matches!(m.header().version, Version::Lua53 | Version::Lua54) {
                int(1)
            } else {
                float(1.0)
            }]
        );
        assert_eq!(global(&mut e, b"checks"), int(if modern { 2 } else { 0 }));
    }
}

fn unexpected_handler(_e: &mut Env<'_, '_>, _args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    panic!("a finalizer error must bypass the outer message handler")
}
fn protect_collection(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    match e.protected_call(args[0], &[], Some(args[1]))? {
        ProtectedCall::Raised(value) => Ok(vec![value]),
        ProtectedCall::Returned(values) => Ok(values),
    }
}

#[test]
fn finalizer_errors_are_protected_without_outer_handler_or_sticky_diagnostics() {
    for &bytes in &NUMBERS[1..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        setup(&mut e, "error_string");
        let collector = e.register_native(collect).unwrap();
        let handler = e.register_native(unexpected_handler).unwrap();
        let protect = e.register_native(protect_collection).unwrap();
        let result = e
            .run(protect, &[collector, handler], RunConfig::default())
            .unwrap();
        if m.header().version == Version::Lua54 {
            assert!(result.is_empty());
        } else {
            assert_eq!(text(&e, result[0]), "error in __gc metamethod (gc payload)");
        }
        assert!(e.runtime.last_failure.is_none());
        assert!(e.runtime.last_error.is_none());
        e.collect_with_finalizers(&[], RunConfig::default())
            .unwrap();
    }
}

#[test]
fn host_failure_does_not_repeat_a_finalizer_or_lose_unattempted_entries() {
    for &bytes in &NUMBERS[1..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        setup(&mut e, "host_failure");
        let error = e
            .collect_with_finalizers(&[], RunConfig::default())
            .unwrap_err();
        assert_eq!(
            error,
            EnvironmentError::failure("finalizer test", "host refused")
        );
        let report = e.runtime.last_failure.take().unwrap();
        assert_eq!(report.error, error);
        assert_eq!(report.frames.len(), 1);
        let result = e
            .collect_with_finalizers(&[], RunConfig::default())
            .unwrap();
        assert_eq!(result.finalizers, 1);
        assert_eq!(global(&mut e, b"calls"), int(2));
        assert_eq!(
            e.collect_with_finalizers(&[], RunConfig::default())
                .unwrap()
                .finalizers,
            0
        );
    }
}

#[test]
fn extra_roots_survive_the_entire_nested_finalizer_batch() {
    for &bytes in &NUMBERS[1..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        setup(&mut e, "recursive");
        let extra = e.runtime.heap.new_table().unwrap();
        save(&mut e, b"extra_bits", int(extra as u64 as i64));
        e.collect_with_finalizers(&[extra], RunConfig::default())
            .unwrap();
        e.runtime.heap.validate(extra).unwrap();
        e.collect_garbage(&[]).unwrap();
        assert!(e.runtime.heap.validate(extra).is_err());
    }
}

#[test]
fn instruction_admission_leaves_unattempted_finalizers_queued_and_rooted() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    setup(&mut e, "new");
    assert!(e
        .collect_with_finalizers(
            &[],
            RunConfig {
                instructions: 0,
                ..RunConfig::default()
            }
        )
        .is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::InstructionLimit));
    assert_eq!(global(&mut e, b"calls"), int(0));
    // One dispatch and callback each for B and A; B registers C, which is
    // found in the subsequent fresh cycle and consumes two more steps.
    let report = e
        .collect_with_finalizers(
            &[],
            RunConfig {
                instructions: 6,
                ..RunConfig::default()
            },
        )
        .unwrap();
    assert_eq!(report.finalizers, 3);
    assert_eq!(global(&mut e, b"calls"), int(3));
    assert_eq!(e.runtime.last_run.unwrap().instructions, 6);
}

#[test]
fn retained_finalizer_error_messages_are_collection_roots() {
    for &bytes in &NUMBERS[1..3] {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        setup(&mut e, "error_string");
        let error = e
            .collect_with_finalizers(&[], RunConfig::default())
            .unwrap_err();
        let value = e.raised_value(&error).unwrap().unwrap();
        e.collect_with_finalizers(&[], RunConfig::default())
            .unwrap();
        assert_eq!(text(&e, value), "error in __gc metamethod (gc payload)");
        e.runtime.last_failure = None;
        e.collect_garbage(&[]).unwrap();
        assert!(e.runtime.heap.validate(value).is_err());
    }
}

#[test]
fn failed_gc_error_message_allocation_retains_the_original_failure() {
    for &bytes in &NUMBERS[1..3] {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(
            &m,
            HeapLimits {
                string_bytes: 1024,
                ..HeapLimits::default()
            },
        )
        .unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        setup(&mut e, "error_string");
        let filler = e.runtime.heap.new_table().unwrap();
        save(&mut e, b"filler", filler);
        for (i, text) in [
            b"extra_bits".as_slice(),
            b"gc payload",
            b"fin:B",
            b"weak:false:true",
        ]
        .iter()
        .enumerate()
        {
            let text = e.runtime.heap.intern(text).unwrap();
            e.runtime.heap.raw_set(filler, int(i as i64), text).unwrap();
        }
        for i in 0..u16::MAX {
            match e.runtime.heap.intern(&i.to_le_bytes()) {
                Ok(value) => e
                    .runtime
                    .heap
                    .raw_set(filler, int(i64::from(i) + 10), value)
                    .unwrap(),
                Err(error) => {
                    assert_eq!(error, RuntimeError::StringLimit);
                    break;
                }
            }
        }
        let error = e
            .collect_with_finalizers(&[], RunConfig::default())
            .unwrap_err();
        assert_eq!(e.runtime.last_error, Some(RuntimeError::StringLimit));
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.error, error);
        assert_eq!(report.frames.len(), 1);
        let original = e.raised_value(&report.frames[0].error).unwrap().unwrap();
        assert_eq!(text(&e, original), "gc payload");
    }
}

fn raise_nil(e: &mut Env<'_, '_>, _args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    Err(e.raise(0))
}

fn raise_warning_text(e: &mut Env<'_, '_>, _args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let value = e.runtime.heap.intern(b"gc payload\0hidden").unwrap();
    Err(e.raise(value))
}

#[test]
fn lua54_finalizer_warning_reaches_target_hook_in_native_chunks() {
    let module = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let chunks = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = chunks.clone();
    e.warning = Some(Box::new(move |text, continued| {
        captured.lock().unwrap().push((text.to_vec(), continued));
        Ok(())
    }));
    let object = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let method = e.register_native(raise_warning_text).unwrap();
    put(&mut e, mt, b"__gc", method);
    e.runtime.heap.set_metatable(object, mt).unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(report.warnings, [b"error in __gc (gc payload)".to_vec()]);
    assert_eq!(
        *chunks.lock().unwrap(),
        [
            (b"error in ".to_vec(), true),
            (b"__gc".to_vec(), true),
            (b" (".to_vec(), true),
            (b"gc payload".to_vec(), true),
            (b")".to_vec(), false),
        ]
    );
    chunks.lock().unwrap().clear();
    let object = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    put(&mut e, mt, b"__gc", int(7));
    e.runtime.heap.set_metatable(object, mt).unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(
        report.warnings,
        [b"error in __gc (attempt to call a number value (metamethod '__gc'))".to_vec()]
    );
    let chunks = chunks.lock().unwrap();
    assert_eq!(chunks.len(), 5);
    assert_eq!(
        chunks[3].0,
        b"attempt to call a number value (metamethod '__gc')"
    );
    assert!(!chunks[4].1);
    drop(chunks);
    e.warning = Some(Box::new(|_, _| {
        Err(EnvironmentError::failure("Lua warning", "target refused"))
    }));
    let object = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    put(&mut e, mt, b"__gc", int(7));
    e.runtime.heap.set_metatable(object, mt).unwrap();
    assert!(matches!(
        e.collect_with_finalizers(&[], RunConfig::default()),
        Err(EnvironmentError::Failure { surface, .. }) if surface == "Lua warning"
    ));
    assert_eq!(e.runtime.last_error, None);
}

#[test]
fn bounded_warning_capture_keeps_the_original_failure_on_admission_error() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(
        &m,
        HeapLimits {
            string_bytes: 20,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let object = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let method = e.register_native(raise_nil).unwrap();
    put(&mut e, mt, b"__gc", method);
    e.runtime.heap.set_metatable(object, mt).unwrap();
    let error = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap_err();
    assert_eq!(e.runtime.last_error, Some(RuntimeError::StringLimit));
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.error, error);
    assert_eq!(report.frames.len(), 1);
    assert_eq!(e.raised_value(&report.frames[0].error), Ok(Some(0)));
    e.runtime.last_failure = None;
    assert_eq!(
        e.collect_with_finalizers(&[], RunConfig::default())
            .unwrap()
            .finalizers,
        0
    );
}

#[test]
fn finalizer_lifecycle_matches_native_dialect_oracles() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/finalizers-native.json")).unwrap();
    let mut checked = 0;
    for (suffix, bytes) in [
        ("51", NUMBERS[0]),
        ("52", NUMBERS[1]),
        ("53", NUMBERS[2]),
        ("54", NUMBERS[3]),
        ("-luajit", NUMBERS[4]),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        for (case, expected) in oracle[suffix].as_object().unwrap() {
            let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            setup(&mut e, case);
            let mut outcomes = vec![];
            let mut warnings = vec![];
            for round in 1..=3 {
                let result = e.collect_with_finalizers(&[], RunConfig::default());
                let (ok, message, errtype) = match result {
                    Ok(report) => {
                        warnings.extend(
                            report
                                .warnings
                                .into_iter()
                                .map(|text| String::from_utf8(text).unwrap()),
                        );
                        (true, String::new(), "")
                    }
                    Err(error) => {
                        let value = e
                            .raised_value(&error)
                            .unwrap()
                            .unwrap_or_else(|| panic!("{suffix} {case}: {error}"));
                        assert!(
                            matches!(error, EnvironmentError::ArchitecturalValueFault { kind, .. } if kind == LUA_FINALIZER_ERROR)
                        );
                        (false, text(&e, value), "string")
                    }
                };
                outcomes.push(serde_json::json!({"ok":ok,"message":message,"errtype":errtype}));
                // The host has caught the protected GC error. Detached retained
                // diagnostics are not native Lua roots after pcall returns.
                e.runtime.last_failure = None;
                let weakv = global(&mut e, b"weakv");
                let weakk = global(&mut e, b"weakk");
                let v = e.runtime.heap.raw_get(weakv, int(1)).unwrap() != 0;
                let count = global(&mut e, b"watch_count") as u64;
                let k = (1..=count).any(|i| {
                    let bits = global(&mut e, format!("watch{i}").as_bytes()) as u64;
                    let key = TABLE_TAG | u128::from(bits);
                    e.runtime.heap.validate(key).is_ok()
                        && e.runtime.heap.raw_get(weakk, key).unwrap() != 0
                });
                log(&mut e, &format!("round:{round}:{v}:{k}"));
                if round == 1 {
                    save(&mut e, b"held", 0);
                }
            }
            let table = global(&mut e, b"log");
            let mut logs = vec![];
            for i in 1.. {
                let value = e.runtime.heap.raw_get(table, int(i)).unwrap();
                if value == 0 {
                    break;
                }
                logs.push(text(&e, value));
            }
            let mut actual = serde_json::json!({"log":logs,"outcomes":outcomes});
            if suffix == "54" {
                actual["warnings"] = serde_json::json!(warnings);
            }
            assert_eq!(actual, *expected, "{suffix} {case}");
            checked += 1;
        }
    }
    assert_eq!(checked, 110);
}
