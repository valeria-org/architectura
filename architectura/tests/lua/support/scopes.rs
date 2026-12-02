use super::finalizers::{field, global, put, save, text};
use super::*;
type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
const FIXTURE: &[u8] = include_bytes!("../fixtures/scopes54.luac");
fn describe(e: &mut Env<'_, '_>, value: u128) -> String {
    match value >> 64 {
        0 => "nil:nil".into(),
        1 => format!("boolean:{}", value == TRUE_VALUE),
        2 => format!("number:{}", value as u64 as i64),
        3 => format!("number:{}", f64::from_bits(value as u64)),
        4 => format!("string:{}", text(e, value)),
        5 => {
            let id = field(e, value, b"id");
            let closed = field(e, value, b"closed");
            format!(
                "table:{}:{}",
                text(e, id),
                closed != 0 && closed != FALSE_VALUE
            )
        }
        _ => panic!("unexpected oracle value"),
    }
}
fn event(e: &mut Env<'_, '_>, value: &str) {
    let count = global(e, b"event_count") as u64 + 1;
    let log = global(e, b"events");
    let value = e.runtime.heap.intern(value.as_bytes()).unwrap();
    e.runtime
        .heap
        .raw_set(log, int(count as i64), value)
        .unwrap();
    save(e, b"event_count", int(count as i64));
}
fn observe(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_with_finalizers(&[], RunConfig::default())?;
    let id = field(e, args[0], b"id");
    let id = text(e, id);
    let cause = describe(e, args[1]);
    let stage = args
        .get(2)
        .map(|&v| text(e, v))
        .unwrap_or_else(|| "close".into());
    event(e, &format!("{stage}:{id}:{cause}"));
    if id == "A" && global(e, b"refuse_A") == TRUE_VALUE {
        return Err(EnvironmentError::failure(
            "scope test",
            "outer host refused",
        ));
    }
    Ok(vec![])
}
fn observe_finalized(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let id = field(e, args[0], b"id");
    event(e, &format!("finalize:{}", text(e, id)));
    Ok(vec![])
}
fn observe_item(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    event(e, &format!("item:{}", text(e, args[0])));
    Ok(vec![])
}
fn observe_handler(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    let value = describe(e, args[0]);
    event(e, &format!("handler:{value}"));
    if global(e, b"handler_fail_once") == TRUE_VALUE {
        save(e, b"handler_fail_once", FALSE_VALUE);
        let failure = e.runtime.heap.new_table().unwrap();
        let id = e.runtime.heap.intern(b"handler_failure").unwrap();
        put(e, failure, b"id", id);
        return Err(e.raise(failure));
    }
    Ok(vec![])
}
fn attach(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.runtime.heap.set_metatable(args[0], args[1]).unwrap();
    Ok(vec![args[0]])
}
fn throw(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    Err(e.raise(args[0]))
}
fn protect(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    match e.protected_call(args[0], &[], Some(args[1]))? {
        ProtectedCall::Returned(values) => Ok(std::iter::once(TRUE_VALUE).chain(values).collect()),
        ProtectedCall::Raised(value) => Ok(vec![FALSE_VALUE, value]),
    }
}
fn produce(e: &mut Env<'_, '_>, _args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let id = e.runtime.heap.intern(b"R").unwrap();
    let mut values = vec![];
    for _ in 0..300 {
        let t = e.runtime.heap.new_table().unwrap();
        put(e, t, b"id", id);
        values.push(t);
    }
    Ok(values)
}
fn setup<'m, 'data>(m: &'m LuaModule<'data>) -> Env<'m, 'data> {
    let r = LuaRuntime::new(m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let log = e.runtime.heap.new_table().unwrap();
    save(&mut e, b"events", log);
    save(&mut e, b"event_count", int(0));
    for (name, callback) in [
        (
            b"attach".as_slice(),
            attach as NativeCallback<ConcreteEnvironment>,
        ),
        (b"throw", throw),
        (b"observe", observe),
        (b"observe_finalized", observe_finalized),
        (b"observe_item", observe_item),
        (b"observe_handler", observe_handler),
        (b"protect", protect),
        (b"produce", produce),
    ] {
        let value = e.register_native(callback).unwrap();
        save(&mut e, name, value);
    }
    e
}

#[test]
fn compiled_close_scopes_match_native_order_error_values_handlers_and_gc() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/scopes54-native.json")).unwrap();
    let m = LuaModule::parse(FIXTURE).unwrap();
    for (case, expected) in oracle.as_object().unwrap() {
        let mut e = setup(&m);
        if case == "handler_chain" {
            save(&mut e, b"handler_fail_once", TRUE_VALUE);
        }
        let root = e.runtime.load_root().unwrap();
        let which = e.runtime.heap.intern(case.as_bytes()).unwrap();
        let result = e.run(root, &[which], RunConfig::default());
        let (ok, values) = match result {
            Ok(values) => (true, values),
            Err(error) => {
                let value = e.raised_value(&error).unwrap().unwrap_or_else(|| {
                    panic!(
                        "{case}: {error:?}; runtime {:?}; report {:?}",
                        e.runtime.last_error, e.runtime.last_failure
                    )
                });
                (false, vec![value])
            }
        };
        let values: Vec<_> = values.iter().map(|&v| describe(&mut e, v)).collect();
        let log = global(&mut e, b"events");
        let count = global(&mut e, b"event_count") as u64;
        let events: Vec<_> = (1..=count)
            .map(|i| {
                let v = e.runtime.heap.raw_get(log, int(i as i64)).unwrap();
                text(&e, v)
            })
            .collect();
        assert_eq!(
            serde_json::json!({"ok":ok,"events":events,"values":values}),
            *expected,
            "{case}"
        );
        assert_eq!(e.runtime.pending_close_slots().count(), 0, "{case}");
        assert_eq!(e.runtime.active_frames().count(), 0, "{case}");
        if case == "both_errors" {
            let report = e.runtime.last_failure.as_ref().unwrap();
            assert_eq!(report.close_failures.len(), 2);
            assert!(report.close_failures[0].cause.is_none());
            assert!(report.close_failures[1].cause.is_some());
        }
    }
}

#[test]
fn compiled_lua54_scope_closers_resume_across_block_and_return_exits() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/scopes54-native.json")).unwrap();
    let module = LuaModule::parse(FIXTURE).unwrap();
    for (case, closing) in [
        ("normal", ["B", "A"]),
        ("block", ["B", "A"]),
        ("goto", ["B", "A"]),
        ("break", ["B", "A"]),
        ("iterator", ["I", "A"]),
        ("replace_next", ["B", "A"]),
        ("return_closed", ["B", "A"]),
        ("return_open", ["B", "A"]),
    ] {
        let mut e = setup(&module);
        let root = e.runtime.load_root().unwrap();
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let yield_function = e.register_coroutine_yield().unwrap();
        save(&mut e, b"resume_for_test", resume);
        save(&mut e, b"create_for_test", create);
        save(&mut e, b"observe", yield_function);
        let thread = e.run(create, &[root], RunConfig::default()).unwrap()[0];
        let which = e.runtime.heap.intern(case.as_bytes()).unwrap();
        let mut result = e
            .run(resume, &[thread, which], RunConfig::default())
            .unwrap();
        for expected in closing {
            assert_eq!(result[0], TRUE_VALUE, "{case}");
            let id = field(&mut e, result[1], b"id");
            assert_eq!(text(&e, id), expected, "{case}");
            if case == "replace_next" && expected == "A" {
                assert_eq!(text(&e, result[3]), "alternate");
            }
            e.collect_garbage(&[thread, root, create, resume, yield_function, which])
                .unwrap();
            result = e.run(resume, &[thread], RunConfig::default()).unwrap();
        }
        assert_eq!(result[0], TRUE_VALUE, "{case}");
        let values: Vec<_> = result[1..]
            .iter()
            .map(|&value| describe(&mut e, value))
            .collect();
        assert_eq!(
            values,
            oracle[case]["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect::<Vec<_>>(),
            "{case}"
        );
        assert_eq!(e.runtime.pending_close_slots().count(), 0, "{case}");
        assert_eq!(e.runtime.active_frames().count(), 0, "{case}");
    }
}

fn yield_only_b(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let id = field(e, args[0], b"id");
    if text(e, id) == "B" {
        Err(e.yield_current(&[args[0]]))
    } else {
        Ok(vec![])
    }
}

#[test]
fn compiled_lua54_scope_close_errors_after_a_yield_continue_unwinding() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/scopes54-native.json")).unwrap();
    let module = LuaModule::parse(FIXTURE).unwrap();
    for case in ["b_error", "both_errors"] {
        let mut e = setup(&module);
        let root = e.runtime.load_root().unwrap();
        let create = e.register_coroutine_create().unwrap();
        let resume = e.register_coroutine_resume().unwrap();
        let observer = e.register_native(yield_only_b).unwrap();
        save(&mut e, b"observe", observer);
        let thread = e.run(create, &[root], RunConfig::default()).unwrap()[0];
        let which = e.runtime.heap.intern(case.as_bytes()).unwrap();
        let yielded = e
            .run(resume, &[thread, which], RunConfig::default())
            .unwrap();
        assert_eq!(yielded[0], TRUE_VALUE, "{case}");
        let id = field(&mut e, yielded[1], b"id");
        assert_eq!(text(&e, id), "B", "{case}");
        let finished = e.run(resume, &[thread], RunConfig::default()).unwrap();
        assert_eq!(finished[0], FALSE_VALUE, "{case}");
        assert_eq!(
            describe(&mut e, finished[1]),
            oracle[case]["values"][0].as_str().unwrap(),
            "{case}"
        );
        assert_eq!(e.runtime.pending_close_slots().count(), 0, "{case}");
        assert_eq!(e.runtime.active_frames().count(), 0, "{case}");
    }
}

#[test]
fn host_cooperative_run_resumes_lua54_scope_close() {
    let module = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&module);
    let root = e.runtime.load_root().unwrap();
    let observer = e.register_native(yield_only_b).unwrap();
    save(&mut e, b"observe", observer);
    let which = e.runtime.heap.intern(b"normal").unwrap();
    let yielded = e
        .start_run(root, &[which], RunConfig::default(), 100_000)
        .unwrap();
    let RunProgress::Yielded(values) = yielded else {
        panic!("expected a yield from the inner closer: {yielded:?}");
    };
    let id = field(&mut e, values[0], b"id");
    assert_eq!(text(&e, id), "B");
    e.collect_garbage(&[root, observer, which]).unwrap();
    let RunProgress::Returned(values) = e.resume_yielded(&[], 100_000).unwrap() else {
        panic!("expected the return after the closer resumes");
    };
    assert_eq!(values.len(), 3);
    assert_eq!(describe(&mut e, values[0]), "table:R:false");
    assert_eq!(e.runtime.pending_close_slots().count(), 0);
}

fn refuse_once(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    observe(e, args)?;
    if global(e, b"refuse") == TRUE_VALUE {
        save(e, b"refuse", FALSE_VALUE);
        return Err(EnvironmentError::failure("scope test", "host refused"));
    }
    Ok(vec![])
}
fn recover(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let frame = args[0] as u64;
    let prototype = args[1] as usize;
    if let Some(&value) = args.get(2) {
        let cause = e.raise(value);
        let result = e.unwind_scope(frame, prototype, cause)?;
        assert_eq!(e.raised_value(&result).unwrap(), Some(value));
    } else {
        e.close_scope(frame, prototype, 0)?;
    }
    e.runtime.unbind_activation(frame).unwrap();
    Ok(vec![])
}
#[test]
fn host_close_refusals_retain_slots_and_support_explicit_bounded_recovery() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    for with_cause in [false, true] {
        let mut e = setup(&m);
        let root = e.runtime.load_root().unwrap();
        let callback = e.register_native(refuse_once).unwrap();
        save(&mut e, b"observe", callback);
        save(&mut e, b"refuse", TRUE_VALUE);
        let which = e.runtime.heap.intern(b"normal").unwrap();
        let error = e.run(root, &[which], RunConfig::default()).unwrap_err();
        assert_eq!(
            error,
            EnvironmentError::failure("scope test", "host refused")
        );
        let slots: Vec<_> = e.runtime.pending_close_slots().collect();
        assert_eq!(slots.len(), 1);
        let frame = slots[0].0;
        let closure = e
            .runtime
            .active_frames()
            .find(|&(f, _)| f == frame)
            .unwrap()
            .1;
        let prototype = e.runtime.closure_prototype(closure).unwrap();
        let callback = e.register_native(recover).unwrap();
        let mut arguments = vec![int(frame as i64), int(prototype as i64)];
        if with_cause {
            let value = e.runtime.heap.new_table().unwrap();
            let id = e.runtime.heap.intern(b"recovered").unwrap();
            put(&mut e, value, b"id", id);
            arguments.push(value);
        }
        e.run(
            callback,
            &arguments,
            RunConfig {
                frame_base: 0x8000_0000,
                ..RunConfig::default()
            },
        )
        .unwrap();
        assert_eq!(e.runtime.pending_close_slots().count(), 0);
        assert_eq!(e.runtime.active_frames().count(), 0);
        assert_eq!(global(&mut e, b"event_count"), int(2));
        let log = global(&mut e, b"events");
        let last = e.runtime.heap.raw_get(log, int(2)).unwrap();
        assert_eq!(
            text(&e, last),
            if with_cause {
                "close:A:table:recovered:false"
            } else {
                "close:A:nil:nil"
            }
        );
        e.shutdown(RunConfig::default()).unwrap();
    }
}

fn observe_capture(e: &mut Env<'_, '_>, _args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let (frame, closure) = e
        .runtime
        .active_frames()
        .min_by_key(|&(frame, _)| frame)
        .unwrap();
    let mut bytes = [0; 16];
    for (offset, byte) in bytes.iter_mut().enumerate() {
        *byte = e
            .inner
            .memory_byte(
                LUA_STATE_SPACE,
                &architectura::reference::BitVector::from_u64(frame + offset as u64, 64).unwrap(),
            )
            .unwrap();
    }
    assert_eq!(u128::from_le_bytes(bytes), int(1));
    e.runtime
        .unbind_activation(frame)
        .expect("all captures were closed before __close ran");
    e.runtime.bind_activation(frame, closure).unwrap();
    Ok(vec![])
}
#[test]
fn return_closes_captures_before_methods_and_preserves_preclose_results() {
    let m = LuaModule::parse(include_bytes!("../fixtures/scope-capture54.luac")).unwrap();
    let mut e = setup(&m);
    let callback = e.register_native(observe_capture).unwrap();
    save(&mut e, b"observe_capture", callback);
    let root = e.runtime.load_root().unwrap();
    let values = e.run(root, &[], RunConfig::default()).unwrap();
    assert_eq!(values.len(), 2);
    assert_eq!(values[0], int(1));
    assert_eq!(
        e.run(values[1], &[], RunConfig::default()).unwrap(),
        [int(9)]
    );
}

#[test]
fn replaced_close_errors_and_original_frames_remain_rooted_until_report_release() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&m);
    let root = e.runtime.load_root().unwrap();
    let which = e.runtime.heap.intern(b"both_errors").unwrap();
    let error = e.run(root, &[which], RunConfig::default()).unwrap_err();
    let final_value = e.raised_value(&error).unwrap().unwrap();
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert!(!report.close_failures[1].cause_frames.is_empty());
    let replaced = e
        .raised_value(report.close_failures[1].cause.as_ref().unwrap())
        .unwrap()
        .unwrap();
    e.collect_garbage(&[]).unwrap();
    assert_eq!(describe(&mut e, final_value), "table:A:false");
    assert_eq!(describe(&mut e, replaced), "table:B:false");
    e.runtime.last_failure = None;
    e.collect_garbage(&[]).unwrap();
    assert!(e.runtime.heap.validate(final_value).is_err());
    assert!(e.runtime.heap.validate(replaced).is_err());
}

#[test]
fn handler_original_causes_survive_close_replacement_and_a_later_host_refusal() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&m);
    let root = e.runtime.load_root().unwrap();
    save(&mut e, b"handler_fail_once", TRUE_VALUE);
    save(&mut e, b"refuse_A", TRUE_VALUE);
    let which = e.runtime.heap.intern(b"handler_chain").unwrap();
    assert_eq!(
        e.run(root, &[which], RunConfig::default()).unwrap_err(),
        EnvironmentError::failure("scope test", "outer host refused")
    );
    let report = e.runtime.last_failure.as_ref().unwrap();
    let cause = report
        .close_failures
        .iter()
        .find(|f| !f.cause_handler_failures.is_empty())
        .unwrap();
    assert_eq!(cause.cause_handler_failures.len(), 1);
    let original = cause.cause_handler_failures[0].original;
    let failed = e
        .raised_value(&cause.cause_handler_failures[0].error)
        .unwrap()
        .unwrap();
    e.collect_garbage(&[]).unwrap();
    assert_eq!(describe(&mut e, original), "table:body:false");
    // ErrorHandlerFailure.error is the handled error returned by the failed
    // handler invocation, rather than a history of its caught intermediate errors.
    assert_eq!(describe(&mut e, failed), "table:handled:false");
}

#[test]
fn registration_ignores_only_falsy_values_and_bounds_order_and_live_slot_count() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let p = m.root_index();
    assert!(m.prototypes()[p].max_stack_size >= 7);
    let mut r = LuaRuntime::new(
        &m,
        HeapLimits {
            objects: 6,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let root = r.load_root().unwrap();
    r.bind_activation(0x2000, root).unwrap();
    let owner = r.heap.new_table().unwrap();
    let mt = r.heap.new_table().unwrap();
    let key = r.heap.intern(b"__close").unwrap();
    r.heap.raw_set(mt, key, FALSE_VALUE).unwrap();
    r.heap.set_metatable(owner, mt).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let count = usize::from(m.prototypes()[p].max_stack_size);
    let initialize = |e: &mut Env<'_, '_>, slot: usize, value: u128| {
        e.inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &architectura::reference::BitVector::from_u64(0x2000 + slot as u64 * 16, 64)
                    .unwrap(),
                &value.to_le_bytes(),
            )
            .unwrap();
    };
    initialize(&mut e, 0, 0);
    e.mark_to_close(0x2000, p, 0).unwrap();
    initialize(&mut e, 0, FALSE_VALUE);
    e.mark_to_close(0x2000, p, 0).unwrap();
    initialize(&mut e, 0, int(0));
    assert!(e.mark_to_close(0x2000, p, 0).is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::NonClosableValue));
    assert_eq!(e.runtime.pending_close_slots().count(), 0);
    for slot in 0..count.min(7) {
        initialize(&mut e, slot, owner);
        if slot < 6 {
            e.mark_to_close(0x2000, p, slot).unwrap();
        } else {
            assert!(e.mark_to_close(0x2000, p, slot).is_err());
            assert_eq!(e.runtime.last_error, Some(RuntimeError::ValueLimit));
        }
    }
    assert!(e.mark_to_close(0x2000, p, 0).is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::InvalidCapture));
    assert_eq!(
        e.runtime.unbind_activation(0x2000),
        Err(RuntimeError::InvalidActivation)
    );
}

#[test]
fn refused_close_error_slot_store_preserves_the_pending_prefix_without_repeating_a_consumed_slot() {
    use architectura::reference::{
        BitVector, FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault,
        ReferenceEnvironment, RegisterEnvironment,
    };
    use architectura_core::{FaultKind, RegisterDesc, RegisterId, RegisterWritePolicy};
    use std::num::NonZeroUsize;
    const COUNT: RegisterDesc = RegisterDesc::new(RegisterId::system(101, 1), 64);
    fn counted<E: ReferenceEnvironment>(
        e: &mut RuntimeEnvironment<'_, '_, E>,
        _args: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        let count = e.inner.read_register(COUNT)?.low_u64();
        e.inner.write_register(
            COUNT,
            &BitVector::from_u64(count + 1, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        Ok(vec![])
    }
    fn close<E: ReferenceEnvironment>(
        e: &mut RuntimeEnvironment<'_, '_, E>,
        _args: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        let p = e.runtime.module().root_index();
        e.close_scope(0x2000, p, 0)?;
        e.runtime.unbind_activation(0x2000).unwrap();
        Ok(vec![])
    }
    let m = LuaModule::parse(FIXTURE).unwrap();
    let p = m.root_index();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = runtime.load_root().unwrap();
    runtime.bind_activation(0x2000, root).unwrap();
    let owner = runtime.heap.new_table().unwrap();
    let mt = runtime.heap.new_table().unwrap();
    let mut inner = ConcreteEnvironment::new();
    inner
        .set_register(COUNT, BitVector::from_u64(0, 64).unwrap())
        .unwrap();
    for slot in 0..2 {
        inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(0x2000 + slot * 16, 64).unwrap(),
                &owner.to_le_bytes(),
            )
            .unwrap();
    }
    let kind = FaultKind::software("SCOPE_ERROR_SLOT_STORE");
    let inner = FaultInjectingEnvironment::new(
        inner,
        NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), kind),
    );
    let mut e = RuntimeEnvironment::new(inner, runtime);
    let method = e.register_native(counted).unwrap();
    let key = e.runtime.heap.intern(b"__close").unwrap();
    e.runtime.heap.raw_set(mt, key, method).unwrap();
    e.runtime.heap.set_metatable(owner, mt).unwrap();
    e.mark_to_close(0x2000, p, 0).unwrap();
    e.mark_to_close(0x2000, p, 1).unwrap();
    let callback = e.register_native(close).unwrap();
    assert_eq!(
        e.run(callback, &[], RunConfig::default()).unwrap_err(),
        EnvironmentError::architectural_memory_fault(kind, MemoryAccessKind::Store, 1)
    );
    assert_eq!(
        e.runtime.pending_close_slots().collect::<Vec<_>>(),
        [(0x2000, 0)]
    );
    assert_eq!(
        e.inner.inner_mut().read_register(COUNT).unwrap().low_u64(),
        0
    );
    e.run(callback, &[], RunConfig::default()).unwrap();
    assert_eq!(
        e.inner.inner_mut().read_register(COUNT).unwrap().low_u64(),
        1
    );
    assert_eq!(e.runtime.pending_close_slots().count(), 0);
    assert_eq!(e.runtime.active_frames().count(), 0);
}
