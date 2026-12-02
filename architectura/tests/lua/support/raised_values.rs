use super::*;
use architectura::reference::{
    BitVector, ExecutionEvent, ReferenceCompletion, ReferenceEnvironment, ReferenceExitSource,
    ReferenceTraceEvent,
};
use architectura_core::FaultKind;

fn raising<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let objects = e.runtime.heap.object_count();
    let error = e.raise(args.first().copied().unwrap_or(0));
    assert_eq!(e.runtime.heap.object_count(), objects);
    Err(error)
}
fn caught(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    match e.call_function(args[0], &args[1..]) {
        Ok(values) => Ok(values),
        Err(error) => match e.raised_value(&error).unwrap() {
            Some(value) => Ok(vec![FALSE_VALUE, value]),
            None => Err(error),
        },
    }
}
fn rethrow(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.call_function(args[0], &args[1..])
}
fn replace(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let error = e.call_function(args[0], &args[1..]).unwrap_err();
    assert!(e.raised_value(&error).unwrap().is_some());
    Err(e.raise(TRUE_VALUE))
}
fn call_root(source: &[u8]) -> Vec<u8> {
    patched_root(source, |m| {
        let v = m.header().version;
        let (vararg, call) = if v.is_luajit() {
            (
                word(v, Code::LjVarg, &[2, 2, 0]),
                word(v, Code::LjCall, &[0, 1, 2]),
            )
        } else {
            (
                word(
                    v,
                    Code::Vararg,
                    if v == Version::Lua54 {
                        &[1, 0, 2]
                    } else {
                        &[1, 2, 0]
                    },
                ),
                word(v, Code::Call, &[0, 2, 1]),
            )
        };
        vec![get_function(m), vararg, call]
    })
}
#[test]
fn raised_values_keep_nil_numeric_bits_and_object_identity_through_lifted_calls() {
    for &source in NUMBERS {
        let bytes = call_root(source);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let text = r.heap.intern(b"binary\0error").unwrap();
        let table = r.heap.new_table().unwrap();
        let key = r.heap.intern(b"short").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let raise = e.register_native(raising).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, raise)
            .unwrap();
        let mut values = vec![
            0,
            FALSE_VALUE,
            TRUE_VALUE,
            float(-0.0),
            FLOAT_TAG | 0x7ff0000000000001,
            text,
            table,
            root,
            raise,
        ];
        if matches!(m.header().version, Version::Lua53 | Version::Lua54) {
            values.push(int(i64::MIN));
        }
        for value in values {
            let error = e.run(root, &[value], RunConfig::default()).unwrap_err();
            assert_eq!(e.raised_value(&error).unwrap(), Some(value));
            let report = e.runtime.last_failure.as_ref().unwrap();
            assert_eq!(report.error, error);
            assert_eq!(report.frames.len(), 2);
            for frame in &report.frames {
                assert_eq!(e.raised_value(&frame.error).unwrap(), Some(value));
                assert!(frame.cleanup_errors.is_empty());
            }
            let execution = report.frames[1].execution.as_ref().unwrap();
            assert!(
                matches!(execution.completion,Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.source==ReferenceExitSource::GuestServiceFault && exit.kind==LUA_RAISED_ERROR && exit.error_code.is_none())
            );
            assert!(execution.trace.iter().any(|event|matches!(event,ReferenceTraceEvent::FaultWithValue {kind,..} if *kind==LUA_RAISED_ERROR)));
            assert!(execution.outcome.events.iter().any(|event|matches!(event,ExecutionEvent::Opaque {fault:Some(fault),..} if *fault==error)));
            assert_eq!(e.runtime.active_frames().count(), 0);
            let catcher = e.register_native(caught).unwrap();
            assert_eq!(
                e.run(catcher, &[root, value], RunConfig::default())
                    .unwrap(),
                [FALSE_VALUE, value]
            );
            assert!(e.runtime.last_failure.is_none());
        }
    }
}
#[test]
fn reentry_propagates_the_full_value_and_replacement_discards_the_caught_report() {
    let bytes = call_root(NUMBERS[3]);
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let key = r.heap.intern(b"short").unwrap();
    let value = r.heap.new_table().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let raise = e.register_native(raising).unwrap();
    let relay = e.register_native(rethrow).unwrap();
    let replacer = e.register_native(replace).unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, raise)
        .unwrap();
    let error = e
        .run(relay, &[root, value], RunConfig::default())
        .unwrap_err();
    assert_eq!(e.raised_value(&error).unwrap(), Some(value));
    assert_eq!(e.runtime.last_failure.as_ref().unwrap().frames.len(), 3);
    let error = e
        .run(replacer, &[root, value], RunConfig::default())
        .unwrap_err();
    assert_eq!(e.raised_value(&error).unwrap(), Some(TRUE_VALUE));
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.frames.len(), 1);
    assert_eq!(report.frames[0].callable, replacer);
}
#[test]
fn error_value_validation_rejects_foreign_and_malformed_payloads() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    let mut other = LuaHeap::new(HeapLimits::default()).unwrap();
    let foreign = other.new_table().unwrap();
    assert!(matches!(e.raise(foreign), EnvironmentError::Failure { .. }));
    assert!(e
        .raised_value(&EnvironmentError::architectural_fault_with_value(
            LUA_RAISED_ERROR,
            BitVector::from_u128(foreign, 128).unwrap()
        ))
        .is_err());
    assert!(e
        .raised_value(&EnvironmentError::architectural_fault_with_value(
            LUA_RAISED_ERROR,
            BitVector::from_u64(0, 64).unwrap()
        ))
        .is_err());
    assert_eq!(
        e.raised_value(&EnvironmentError::architectural_fault(FaultKind::software(
            "LUA_TYPE_ERROR"
        )))
        .unwrap(),
        None
    );
    assert_eq!(
        e.raised_value(&EnvironmentError::failure("host", "refused"))
            .unwrap(),
        None
    );
}
#[test]
fn cleanup_memory_failures_preserve_the_raised_value_in_the_original_frames() {
    use architectura::reference::{FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault};
    use std::num::NonZeroUsize;
    let source = COMMON[3];
    let m = LuaModule::parse(source).unwrap();
    let (new, child) = first_child(&m);
    let bytes = patch_functions(
        source,
        &[
            (m.root_index(), relay_root(&m, &new, false)),
            (
                child,
                vec![
                    word(Version::Lua54, Code::Varargprep, &[1]),
                    word(Version::Lua54, Code::Call, &[0, 1, 1]),
                ],
            ),
        ],
    );
    let m = LuaModule::parse(&bytes).unwrap();
    let fault = FaultKind::software("LUA_RAISE_CLOSE_LOAD");
    let mut last = 1000;
    for inject in [false, true] {
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::loads(NonZeroUsize::new(last).unwrap(), fault),
        );
        let mut e = RuntimeEnvironment::new(inner, r);
        let raise = e.register_native(raising).unwrap();
        let error = e.run(root, &[raise], RunConfig::default()).unwrap_err();
        if !inject {
            assert_eq!(e.raised_value(&error).unwrap(), Some(0));
            last = e.inner.selected_accesses();
            assert!(last > 2);
            continue;
        }
        assert_eq!(
            error,
            EnvironmentError::architectural_memory_fault(fault, MemoryAccessKind::Load, last)
        );
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.frames.len(), 3);
        assert!(report
            .frames
            .iter()
            .all(|f| e.raised_value(&f.error).unwrap() == Some(0)));
        assert_eq!(report.frames.last().unwrap().cleanup_errors, [error]);
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn metamethod_service_exits_retain_the_raised_object_without_a_result_write() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| {
            let v = m.header().version;
            let mut words = vec![
                word(
                    v,
                    if v.is_luajit() {
                        Code::LjVarg
                    } else {
                        Code::Vararg
                    },
                    if v == Version::Lua54 {
                        &[1, 0, 3]
                    } else {
                        &[1, 3, 0]
                    },
                ),
                word(
                    v,
                    if v.is_luajit() {
                        Code::LjAddvv
                    } else {
                        Code::Add
                    },
                    &[0, 1, 2],
                ),
            ];
            if v == Version::Lua54 {
                words.push(word(v, Code::Mmbin, &[1, 2, 6, 0]));
            }
            words
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let left = r.heap.new_table().unwrap();
        let right = r.heap.new_table().unwrap();
        let mt = r.heap.new_table().unwrap();
        let key = r.heap.intern(b"__add").unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let callback = e.register_native(raising).unwrap();
        e.runtime.heap.raw_set(mt, key, callback).unwrap();
        e.runtime.heap.set_metatable(left, mt).unwrap();
        let error = e
            .run(root, &[left, right], RunConfig::default())
            .unwrap_err();
        assert_eq!(e.raised_value(&error).unwrap(), Some(left));
        let report = e.runtime.last_failure.as_ref().unwrap();
        let execution = report.frames.last().unwrap().execution.as_ref().unwrap();
        assert!(execution.outcome.events.iter().any(|event|matches!(event,ExecutionEvent::Opaque {descriptor,fault:Some(fault),..} if descriptor.identity.name.as_str()=="lua.runtime.arithmetic.method" && *fault==error)));
        assert!(execution.outcome.state_delta.memory.is_empty());
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn native_compiler_error_zero_calls_preserve_values_and_preceding_table_mutations() {
    for bytes in [
        include_bytes!("../fixtures/raised51.luac").as_slice(),
        include_bytes!("../fixtures/raised52.luac").as_slice(),
        include_bytes!("../fixtures/raised53.luac").as_slice(),
        include_bytes!("../fixtures/raised54.luac").as_slice(),
        include_bytes!("../fixtures/raised-luajit.luac").as_slice(),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let key = r.heap.intern(b"error").unwrap();
        let saved = r.heap.intern(b"saved").unwrap();
        let text = r.heap.intern(b"binary\0error").unwrap();
        let target = r.heap.new_table().unwrap();
        let thrown = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let callback = e.register_native(raising).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, callback)
            .unwrap();
        // The native compiler fixtures call error(value, 0). This explicit
        // callback is the low-level raise binding; no source prefix is added.
        for value in [
            0,
            FALSE_VALUE,
            TRUE_VALUE,
            float(2.5),
            float(-0.0),
            FLOAT_TAG | 0x7ff0000000000001,
            text,
            thrown,
            root,
            callback,
        ] {
            e.runtime.heap.raw_set(target, saved, 0).unwrap();
            let error = e
                .run(root, &[target, TRUE_VALUE, value], RunConfig::default())
                .unwrap_err();
            assert_eq!(e.raised_value(&error).unwrap(), Some(value));
            assert_eq!(e.runtime.heap.raw_get(target, saved).unwrap(), TRUE_VALUE);
            assert_eq!(e.runtime.active_frames().count(), 0);
            assert!(e.runtime.last_run.unwrap().tail_calls > 0);
        }
    }
}

#[test]
fn native_callbacks_cannot_publish_malformed_explicit_error_objects() {
    fn bad_width(
        _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
        _: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        Err(EnvironmentError::architectural_fault_with_value(
            LUA_RAISED_ERROR,
            BitVector::from_u64(0, 64).unwrap(),
        ))
    }
    fn bad_handle(
        _: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
        _: &[u128],
    ) -> Result<Vec<u128>, EnvironmentError> {
        // Heap namespace zero is never allocated.
        Err(EnvironmentError::architectural_fault_with_value(
            LUA_RAISED_ERROR,
            BitVector::from_u128(TABLE_TAG | 1, 128).unwrap(),
        ))
    }
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    for (callback, reason) in [
        (
            bad_width as NativeCallback<ConcreteEnvironment>,
            RuntimeError::InvalidValue,
        ),
        (
            bad_handle as NativeCallback<ConcreteEnvironment>,
            RuntimeError::InvalidHandle,
        ),
    ] {
        let native = e.register_native(callback).unwrap();
        let error = e.run(native, &[], RunConfig::default()).unwrap_err();
        assert!(matches!(error, EnvironmentError::Failure { .. }));
        assert_eq!(e.runtime.last_error, Some(reason));
        assert_eq!(e.raised_value(&error).unwrap(), None);
    }
}
