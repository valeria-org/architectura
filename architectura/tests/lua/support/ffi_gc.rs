use super::finalizers::{global, save};
use super::*;

type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;

fn cdata(e: &mut Env<'_, '_>, payload: u64) -> u128 {
    e.runtime
        .heap
        .new_cdata(CdataValue::External { ctype: 7, payload })
        .unwrap()
}

fn record(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let CdataValue::External { payload, .. } = e.runtime.heap.cdata(args[0]).unwrap() else {
        panic!("expected external cdata")
    };
    let calls = global(e, b"ffi_calls") as u64 + 1;
    save(e, b"ffi_calls", int(calls as i64));
    save(e, b"ffi_last", int(payload as i64));
    Ok(vec![])
}

fn refuse(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    record(e, args)?;
    Err(EnvironmentError::failure("ffi.gc test", "host refused"))
}

fn raise(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    record(e, args)?;
    let message = e.runtime.heap.intern(b"ffi finalizer error").unwrap();
    Err(e.raise(message))
}

fn observe_errfin(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(args.len(), 1);
    assert_eq!(
        e.runtime.heap.string(args[0]).unwrap(),
        b"ffi finalizer error"
    );
    let calls = global(e, b"event_calls") as u64 + 1;
    save(e, b"event_calls", int(calls as i64));
    assert!(matches!(
        e.yield_current(&[]),
        EnvironmentError::Failure { surface, .. } if surface == "Lua object runtime"
    ));
    Ok(vec![])
}

fn failing_errfin(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    observe_errfin(e, args)?;
    let message = e.runtime.heap.intern(b"handler failed\0ignored").unwrap();
    Err(e.raise(message))
}

fn nonstring_errfin(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    observe_errfin(e, args)?;
    Err(e.raise(int(17)))
}

fn nested_errfin(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    observe_errfin(e, args)?;
    let nested = cdata(e, 92);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(nested, Some(callback))
        .unwrap();
    assert_eq!(
        e.collect_with_finalizers(&[], RunConfig::default())?
            .finalizers,
        1
    );
    Ok(vec![])
}

fn ffi_function(
    e: &mut Env<'_, '_>,
    callable: u128,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(
        e.runtime.heap.cdata(callable).unwrap(),
        CdataValue::External {
            ctype: 8,
            payload: 90
        }
    );
    record(e, args)
}

fn env<'m, 'data>(module: &'m LuaModule<'data>) -> Env<'m, 'data> {
    // This fixture has no FFI library dependency; the host owns the external
    // ctype and models ffi.gc registration through the heap API.
    let runtime = LuaRuntime::new(module, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    save(&mut e, b"ffi_calls", int(0));
    e
}

#[test]
fn ffi_gc_keeps_callable_alive_and_finalizes_once_after_last_reference() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    let object = cdata(&mut e, 41);
    let callback = e.register_native(record).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    assert_eq!(e.collect_garbage(&[object]).unwrap().objects_collected, 0);
    e.runtime.heap.validate(callback).unwrap();
    assert!(e.collect_garbage(&[]).is_err());
    e.runtime.heap.validate(object).unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(report.finalizers, 1);
    assert_eq!(global(&mut e, b"ffi_calls"), int(1));
    assert_eq!(global(&mut e, b"ffi_last"), int(41));
    e.collect_garbage(&[]).unwrap();
    assert_eq!(
        e.runtime.heap.validate(object),
        Err(RuntimeError::InvalidHandle)
    );
    assert_eq!(
        e.runtime.heap.validate(callback),
        Err(RuntimeError::InvalidHandle)
    );
}

#[test]
fn ffi_gc_replacement_cancellation_and_argument_validation() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    let object = cdata(&mut e, 52);
    let old = e.register_native(refuse).unwrap();
    let new = e.register_native(record).unwrap();
    let numeric = e.runtime.heap.new_cdata(CdataValue::Int64(9)).unwrap();
    assert_eq!(
        e.runtime.heap.set_cdata_finalizer(numeric, Some(new)),
        Err(RuntimeError::TypeError)
    );
    assert_eq!(
        e.runtime.heap.set_cdata_finalizer(object, Some(int(3))),
        Err(RuntimeError::TypeError)
    );
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(old))
        .unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(new))
        .unwrap();
    e.collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(global(&mut e, b"ffi_calls"), int(1));
    let cancelled = cdata(&mut e, 53);
    e.runtime
        .heap
        .set_cdata_finalizer(cancelled, Some(new))
        .unwrap();
    e.runtime.heap.set_cdata_finalizer(cancelled, None).unwrap();
    e.collect_garbage(&[]).unwrap();
    assert_eq!(
        e.runtime.heap.validate(cancelled),
        Err(RuntimeError::InvalidHandle)
    );
    assert_eq!(global(&mut e, b"ffi_calls"), int(1));
}

#[test]
fn ffi_gc_host_failure_retains_unattempted_work_and_shutdown_dispatches_live_objects() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    let callback = e.register_native(refuse).unwrap();
    let first = cdata(&mut e, 61);
    let second = cdata(&mut e, 62);
    e.runtime
        .heap
        .set_cdata_finalizer(first, Some(callback))
        .unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(second, Some(callback))
        .unwrap();
    assert!(matches!(
        e.collect_with_finalizers(&[], RunConfig::default()),
        Err(EnvironmentError::Failure { surface, .. }) if surface == "ffi.gc test"
    ));
    assert_eq!(global(&mut e, b"ffi_calls"), int(1));
    e.runtime.heap.validate(first).unwrap();
    e.runtime.heap.validate(second).unwrap();
    let repaired = e.register_native(record).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(first, Some(repaired))
        .unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(report.finalizers, 1);
    assert_eq!(global(&mut e, b"ffi_calls"), int(2));
    let live = cdata(&mut e, 63);
    let repaired = e.register_native(record).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(live, Some(repaired))
        .unwrap();
    let (_, report) = e.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.finalization.finalizers, 1);
}

#[test]
fn ffi_gc_accepts_cdata_function_pointers_and_rejects_foreign_handles() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    let object = cdata(&mut e, 71);
    let function = e
        .runtime
        .heap
        .new_cdata(CdataValue::External {
            ctype: 8,
            payload: 90,
        })
        .unwrap();
    let foreign = LuaHeap::new(HeapLimits::default())
        .unwrap()
        .new_cdata(CdataValue::External {
            ctype: 8,
            payload: 90,
        })
        .unwrap();
    assert_eq!(
        e.runtime.heap.set_cdata_finalizer(object, Some(foreign)),
        Err(RuntimeError::InvalidHandle)
    );
    assert_eq!(
        e.runtime.heap.set_errfin_handler(foreign),
        Err(RuntimeError::InvalidHandle)
    );
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(function))
        .unwrap();
    e.cdata_call = Some(ffi_function);
    assert_eq!(
        e.collect_with_finalizers(&[], RunConfig::default())
            .unwrap()
            .finalizers,
        1
    );
    assert_eq!(global(&mut e, b"ffi_last"), int(71));

    let puc = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut regular = env(&puc);
    let value = cdata(&mut regular, 1);
    assert_eq!(
        regular.runtime.heap.set_cdata_finalizer(value, None),
        Err(RuntimeError::UnsupportedCollection)
    );
    assert_eq!(
        regular.runtime.heap.set_errfin_handler(0),
        Err(RuntimeError::UnsupportedCollection)
    );
}

#[test]
fn ffi_gc_guest_error_is_caught_and_does_not_repeat() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    let object = cdata(&mut e, 81);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    let result = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(result.finalizers, 1);
    assert_eq!(global(&mut e, b"ffi_calls"), int(1));
    assert!(e.runtime.last_failure.is_none());
    assert_eq!(
        e.collect_with_finalizers(&[], RunConfig::default())
            .unwrap()
            .finalizers,
        0
    );
}

#[test]
fn luajit_errfin_handler_receives_guest_error_and_is_rooted() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    save(&mut e, b"event_calls", int(0));
    let handler = e.register_native(observe_errfin).unwrap();
    assert_eq!(
        e.runtime.heap.set_errfin_handler(int(1)),
        Err(RuntimeError::TypeError)
    );
    e.runtime.heap.set_errfin_handler(handler).unwrap();
    let object = cdata(&mut e, 91);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    e.collect_garbage(&[object]).unwrap();
    e.runtime.heap.validate(handler).unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(report.finalizers, 1);
    assert!(report.event_failures.is_empty());
    assert_eq!(global(&mut e, b"event_calls"), int(1));
    e.runtime.heap.set_errfin_handler(0).unwrap();
    e.collect_garbage(&[]).unwrap();
    assert_eq!(
        e.runtime.heap.validate(handler),
        Err(RuntimeError::InvalidHandle)
    );
}

#[test]
fn luajit_errfin_handler_failure_is_owned_and_nested_events_are_disabled() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    let chunks = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = chunks.clone();
    e.vm_event_output = Some(Box::new(move |text| {
        captured.lock().unwrap().push(text.to_vec());
        Ok(())
    }));
    save(&mut e, b"event_calls", int(0));
    let handler = e.register_native(failing_errfin).unwrap();
    e.runtime.heap.set_errfin_handler(handler).unwrap();
    let object = cdata(&mut e, 93);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(report.event_failures, [b"handler failed".to_vec()]);
    assert_eq!(
        *chunks.lock().unwrap(),
        [
            b"VM handler failed: ".to_vec(),
            b"handler failed".to_vec(),
            b"\n".to_vec(),
        ]
    );
    assert_eq!(global(&mut e, b"event_calls"), int(1));

    let nonstring = e.register_native(nonstring_errfin).unwrap();
    e.runtime.heap.set_errfin_handler(nonstring).unwrap();
    let object = cdata(&mut e, 96);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(report.event_failures, [b"?".to_vec()]);
    assert_eq!(
        chunks.lock().unwrap()[3..],
        [
            b"VM handler failed: ".to_vec(),
            b"?".to_vec(),
            b"\n".to_vec()
        ]
    );
    assert_eq!(global(&mut e, b"event_calls"), int(2));

    let nested = e.register_native(nested_errfin).unwrap();
    e.runtime.heap.set_errfin_handler(nested).unwrap();
    let object = cdata(&mut e, 94);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    let report = e
        .collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    assert_eq!(report.finalizers, 1);
    assert_eq!(global(&mut e, b"event_calls"), int(3));
}

#[test]
fn luajit_errfin_handler_runs_during_shutdown() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    save(&mut e, b"event_calls", int(0));
    let handler = e.register_native(observe_errfin).unwrap();
    e.runtime.heap.set_errfin_handler(handler).unwrap();
    let object = cdata(&mut e, 95);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    let (_, report) = e.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.finalization.finalizers, 1);
    assert!(report.finalization.event_failures.is_empty());
}

#[test]
fn luajit_vm_event_output_refusal_propagates_after_consuming_finalizer() {
    let module = LuaModule::parse(NUMBERS[4]).unwrap();
    let mut e = env(&module);
    e.vm_event_output = Some(Box::new(|_| {
        Err(EnvironmentError::failure("LuaJIT stderr", "target refused"))
    }));
    let handler = e.register_native(failing_errfin).unwrap();
    e.runtime.heap.set_errfin_handler(handler).unwrap();
    let object = cdata(&mut e, 97);
    let callback = e.register_native(raise).unwrap();
    e.runtime
        .heap
        .set_cdata_finalizer(object, Some(callback))
        .unwrap();
    assert!(matches!(
        e.collect_with_finalizers(&[], RunConfig::default()),
        Err(EnvironmentError::Failure { surface, .. }) if surface == "LuaJIT stderr"
    ));
    assert_eq!(
        e.collect_with_finalizers(&[], RunConfig::default())
            .unwrap()
            .finalizers,
        0
    );
}
