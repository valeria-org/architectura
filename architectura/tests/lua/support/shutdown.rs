use super::finalizers::{field, global, make, put, save, text, weak};
use super::*;
use architectura::reference::{BitVector, RegisterEnvironment};
use architectura_core::{RegisterDesc, RegisterId};

type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
const COMPILED: &[&[u8]] = &[
    include_bytes!("../fixtures/shutdown51.luac"),
    include_bytes!("../fixtures/shutdown52.luac"),
    include_bytes!("../fixtures/shutdown53.luac"),
    include_bytes!("../fixtures/shutdown54.luac"),
    include_bytes!("../fixtures/shutdown-luajit.luac"),
];
const EVENTS: RegisterDesc = RegisterDesc::new(RegisterId::system(101, 0), 64);
pub(super) fn record(e: &mut Env<'_, '_>, text: &str) {
    assert!(text.len() < 255);
    let index = e.inner.read_register(EVENTS).unwrap().low_u64();
    let mut bytes = vec![text.len() as u8];
    bytes.extend_from_slice(text.as_bytes());
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(0x4000 + index * 256, 64).unwrap(),
            &bytes,
        )
        .unwrap();
    e.inner
        .set_register(EVENTS, BitVector::from_u64(index + 1, 64).unwrap())
        .unwrap();
}
pub(super) fn events(inner: &mut ConcreteEnvironment) -> Vec<String> {
    let count = inner.read_register(EVENTS).unwrap().low_u64();
    (0..count)
        .map(|i| {
            let address = 0x4000 + i * 256;
            let length = inner
                .memory_byte(LUA_STATE_SPACE, &BitVector::from_u64(address, 64).unwrap())
                .unwrap();
            let bytes = (1..=length)
                .map(|offset| {
                    inner
                        .memory_byte(
                            LUA_STATE_SPACE,
                            &BitVector::from_u64(address + u64::from(offset), 64).unwrap(),
                        )
                        .unwrap()
                })
                .collect();
            String::from_utf8(bytes).unwrap()
        })
        .collect()
}
fn other(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let id = field(e, args[0], b"id");
    record(e, &format!("other:{}", text(e, id)));
    Ok(vec![])
}
fn called(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let id = field(e, args[1], b"id");
    record(e, &format!("called:{}", text(e, id)));
    Ok(vec![])
}
fn fin(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let object = args[0];
    let id = field(e, object, b"id");
    let id = text(e, id);
    let case = global(e, b"case");
    let case = text(e, case);
    record(e, &format!("fin:{id}"));
    let v = global(e, b"weakv");
    let k = global(e, b"weakk");
    let v = e.runtime.heap.raw_get(v, int(1)).unwrap() != 0;
    let k = e.runtime.heap.raw_get(k, object).unwrap() != 0;
    record(e, &format!("weak:{v}:{k}"));
    if id == "B" {
        match case.as_str() {
            "rearm" => {
                let mt = global(e, b"mt");
                e.runtime.heap.set_metatable(object, mt).unwrap();
            }
            "new" | "new_collect" => {
                let mt = global(e, b"mt");
                make(e, "C", mt);
                if case == "new_collect" {
                    e.collect_with_finalizers(&[], RunConfig::default())?;
                }
            }
            "error_string" | "pending" => {
                let message = e.runtime.heap.intern(b"close payload").unwrap();
                return Err(e.raise(message));
            }
            "error_nil" => return Err(e.raise(0)),
            "error_table" => {
                let value = e.runtime.heap.new_table().unwrap();
                return Err(e.raise(value));
            }
            "host_failure" => {
                return Err(EnvironmentError::failure("shutdown test", "host refused"))
            }
            _ => (),
        }
    }
    if case == "recursive" || case == "recursive_error" {
        if case == "recursive_error" && id == "A" {
            let message = e.runtime.heap.intern(b"inner payload").unwrap();
            return Err(e.raise(message));
        }
        match e.collect_with_finalizers(&[], RunConfig::default()) {
            Ok(report) => record(
                e,
                if report.collection.is_some() {
                    "inner:true:number"
                } else {
                    "inner:true:nil"
                },
            ),
            Err(error) => {
                if e.raised_value(&error).unwrap().is_none() {
                    return Err(error);
                }
                record(e, "inner:false:string");
                e.runtime.last_failure = None;
                e.runtime.last_error = None;
            }
        }
    }
    Ok(vec![])
}
fn setup<'m, 'data>(m: &'m LuaModule<'data>, case: &str) -> Env<'m, 'data> {
    let r = LuaRuntime::new(m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    e.inner
        .set_register(EVENTS, BitVector::from_u64(0, 64).unwrap())
        .unwrap();
    let v = weak(&mut e, b"v");
    save(&mut e, b"weakv", v);
    let k = weak(&mut e, b"k");
    save(&mut e, b"weakk", k);
    let value = e.runtime.heap.intern(case.as_bytes()).unwrap();
    save(&mut e, b"case", value);
    let mt = e.runtime.heap.new_table().unwrap();
    save(&mut e, b"mt", mt);
    let method = e.register_native(fin).unwrap();
    if case != "late" && case != "reattach" {
        put(&mut e, mt, b"__gc", method);
    }
    let a = make(&mut e, "A", mt);
    let b = make(&mut e, "B", mt);
    let keep = e.runtime.heap.new_table().unwrap();
    save(&mut e, b"keep", keep);
    e.runtime.heap.raw_set(keep, int(1), a).unwrap();
    e.runtime.heap.raw_set(keep, int(2), b).unwrap();
    match case {
        "late" | "reattach" => {
            put(&mut e, mt, b"__gc", method);
            if case == "reattach" {
                e.runtime.heap.set_metatable(a, mt).unwrap();
                e.runtime.heap.set_metatable(b, mt).unwrap();
            }
        }
        "remove" => put(&mut e, mt, b"__gc", 0),
        "replace" => {
            let other = e.register_native(other).unwrap();
            put(&mut e, mt, b"__gc", other);
        }
        "false" => put(&mut e, mt, b"__gc", FALSE_VALUE),
        "number" => put(&mut e, mt, b"__gc", int(23)),
        "callable" => {
            let method = e.runtime.heap.new_table().unwrap();
            let meta = e.runtime.heap.new_table().unwrap();
            let called = e.register_native(called).unwrap();
            put(&mut e, meta, b"__call", called);
            e.runtime.heap.set_metatable(method, meta).unwrap();
            put(&mut e, mt, b"__gc", method);
        }
        "pending" => {
            save(&mut e, b"keep", 0);
            let result = e.collect_with_finalizers(&[], RunConfig::default());
            record(
                &mut e,
                if result.is_ok() {
                    "prepared:true"
                } else {
                    "prepared:false"
                },
            );
            e.runtime.last_failure = None;
            e.runtime.last_error = None;
            let c = make(&mut e, "C", mt);
            let keep = e.runtime.heap.new_table().unwrap();
            save(&mut e, b"keep", keep);
            e.runtime.heap.raw_set(keep, int(1), c).unwrap();
        }
        _ => (),
    }
    e
}

fn attach(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.runtime.heap.set_metatable(args[0], args[1]).unwrap();
    Ok(vec![args[0]])
}
fn checkpoint(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(e.active_lua_frames().len(), 1);
    record(
        e,
        &format!("compiled:{}:{}", text(e, args[0]), text(e, args[1])),
    );
    Ok(vec![])
}
fn compiled_setup<'m, 'data>(m: &'m LuaModule<'data>) -> Env<'m, 'data> {
    let mut r = LuaRuntime::new(m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    e.inner
        .set_register(EVENTS, BitVector::from_u64(0, 64).unwrap())
        .unwrap();
    for (name, callback) in [
        (
            b"attach".as_slice(),
            attach as NativeCallback<ConcreteEnvironment>,
        ),
        (b"checkpoint", checkpoint),
    ] {
        let value = e.register_native(callback).unwrap();
        save(&mut e, name, value);
    }
    assert_eq!(
        e.run(root, &[], RunConfig::default()).unwrap(),
        [TRUE_VALUE]
    );
    e
}

#[test]
fn shutdown_finalizers_match_actual_native_close_oracles() {
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/shutdown-native.json")).unwrap();
    let mut checked = 0;
    for (index, (suffix, bytes)) in [
        ("51", NUMBERS[0]),
        ("52", NUMBERS[1]),
        ("53", NUMBERS[2]),
        ("54", NUMBERS[3]),
        ("-luajit", NUMBERS[4]),
    ]
    .into_iter()
    .enumerate()
    {
        for (case, expected) in oracle[suffix].as_object().unwrap() {
            let m = LuaModule::parse(if case == "compiled" {
                COMPILED[index]
            } else {
                bytes
            })
            .unwrap();
            let e = if case == "compiled" {
                compiled_setup(&m)
            } else {
                setup(&m, case)
            };
            match e.shutdown(RunConfig::default()) {
                Ok((mut inner, report)) => {
                    assert_eq!(expected["status"], "closed", "{suffix} {case}");
                    let warnings: Vec<_> = report
                        .finalization
                        .warnings
                        .iter()
                        .map(|b| String::from_utf8(b.clone()).unwrap())
                        .collect();
                    // Pending-case 5.4 warning was returned by the explicit
                    // pre-shutdown collection, not the close report.
                    let mut expected_warnings = expected["warnings"].as_array().unwrap().clone();
                    if suffix == "54" && case == "pending" {
                        expected_warnings.clear();
                    }
                    assert_eq!(
                        serde_json::json!(warnings),
                        serde_json::json!(expected_warnings),
                        "{suffix} {case}"
                    );
                    assert_eq!(
                        serde_json::json!(events(&mut inner)),
                        expected["events"],
                        "{suffix} {case}"
                    );
                    assert!(report.released.objects_collected > 0);
                    assert_eq!(report.released.objects_remaining, 0);
                }
                Err(mut failure) => {
                    assert_eq!(suffix, "53");
                    assert_eq!(expected["status"], "timeout", "{suffix} {case}: {failure}");
                    assert_eq!(
                        failure.environment.runtime.last_error,
                        Some(RuntimeError::UnsupportedCollection)
                    );
                    assert_eq!(
                        serde_json::json!(events(&mut failure.environment.inner)),
                        expected["events"]
                    );
                    // The missing native phase is an embedding boundary. A
                    // repaired pending method can finish without replaying B.
                    let method = failure.environment.register_native(other).unwrap();
                    let mt = global(&mut failure.environment, b"mt");
                    put(&mut failure.environment, mt, b"__gc", method);
                    let (mut inner, report) =
                        failure.environment.shutdown(RunConfig::default()).unwrap();
                    assert_eq!(report.finalization.finalizers, 1);
                    assert_eq!(events(&mut inner).last().unwrap(), "other:A");
                }
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 90);
}

#[test]
fn failed_shutdown_preserves_queue_without_repeating_or_resnapshotting_new_objects() {
    for &bytes in &NUMBERS[1..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let e = setup(&m, "new");
        let mut failure = e
            .shutdown(RunConfig {
                instructions: 2,
                ..RunConfig::default()
            })
            .unwrap_err();
        assert_eq!(
            failure.environment.runtime.last_error,
            Some(RuntimeError::InstructionLimit)
        );
        assert_eq!(failure.finalization.finalizers, 1);
        assert_eq!(
            events(&mut failure.environment.inner),
            ["fin:B", "weak:true:true"]
        );
        assert!(failure.environment.collect_garbage(&[]).is_err());
        assert!(failure
            .environment
            .collect_with_finalizers(&[], RunConfig::default())
            .is_err());
        let root = failure.environment.runtime.load_root().unwrap();
        assert!(failure
            .environment
            .run(root, &[], RunConfig::default())
            .is_err());
        let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
        assert_eq!(report.finalization.finalizers, 1);
        assert_eq!(
            events(&mut inner),
            ["fin:B", "weak:true:true", "fin:A", "weak:true:true"]
        );
    }
}

#[test]
fn host_refusals_during_shutdown_keep_unattempted_entries_and_diagnostics() {
    for &bytes in &NUMBERS[1..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let e = setup(&m, "host_failure");
        let failure = e.shutdown(RunConfig::default()).unwrap_err();
        assert_eq!(
            failure.error,
            EnvironmentError::failure("shutdown test", "host refused")
        );
        assert_eq!(
            failure
                .environment
                .runtime
                .last_failure
                .as_ref()
                .unwrap()
                .error,
            failure.error
        );
        let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
        assert_eq!(report.finalization.finalizers, 1);
        assert_eq!(
            events(&mut inner),
            ["fin:B", "weak:true:true", "fin:A", "weak:true:true"]
        );
    }
}

const CAPTURED: &[&[u8]] = &[
    include_bytes!("../fixtures/gc-capture52.luac"),
    include_bytes!("../fixtures/gc-capture53.luac"),
    include_bytes!("../fixtures/gc-capture54.luac"),
];
pub(super) fn open_getter(runtime: &mut LuaRuntime<'_, '_>, frame: u64) -> u128 {
    let m = runtime.module();
    let parent = m.root_index();
    let child = m.prototypes()[parent].children()[0];
    let index = m.prototypes()[parent]
        .instructions()
        .iter()
        .position(|i| i.code() == Code::Closure)
        .unwrap();
    let site = m.prototypes()[parent].code_offset() as u64 + index as u64 * 4;
    let root = runtime.load_root().unwrap();
    runtime.bind_activation(frame, root).unwrap();
    runtime.create_closure(frame, parent, child, site).unwrap()
}
fn inspect_capture(e: &mut Env<'_, '_>, _args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(e.runtime.active_frames().count(), 0);
    // Reusing the old arena must not change a cell closed during shutdown.
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(RunConfig::default().frame_base, 64).unwrap(),
            &0u128.to_le_bytes(),
        )
        .unwrap();
    let getter = global(e, b"getter");
    let values = e.call_function(getter, &[])?;
    assert_eq!(values.len(), 1);
    record(e, &format!("captured:{}", text(e, values[0])));
    Ok(vec![])
}

#[test]
fn shutdown_retries_close_new_recovery_captures_before_reusing_the_arena() {
    for &bytes in CAPTURED {
        let m = LuaModule::parse(bytes).unwrap();
        let e = setup(&m, "host_failure");
        let mut failure = e.shutdown(RunConfig::default()).unwrap_err();
        let frame = RunConfig::default().frame_base;
        let getter = open_getter(&mut failure.environment.runtime, frame);
        let held = failure
            .environment
            .runtime
            .heap
            .intern(b"retained")
            .unwrap();
        failure
            .environment
            .inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame, 64).unwrap(),
                &held.to_le_bytes(),
            )
            .unwrap();
        save(&mut failure.environment, b"getter", getter);
        let method = failure
            .environment
            .register_native(inspect_capture)
            .unwrap();
        let mt = global(&mut failure.environment, b"mt");
        put(&mut failure.environment, mt, b"__gc", method);
        let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
        assert_eq!(report.finalization.finalizers, 1);
        assert_eq!(
            events(&mut inner),
            ["fin:B", "weak:true:true", "captured:retained"]
        );
    }
}

#[test]
fn shutdown_open_cell_read_refusal_is_atomic_and_retryable() {
    use architectura::reference::{FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault};
    use architectura_core::FaultKind;
    use std::num::NonZeroUsize;
    let m = LuaModule::parse(CAPTURED[1]).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let frame = RunConfig::default().frame_base;
    let mut inner = ConcreteEnvironment::new();
    for base in [frame, frame + 4096] {
        let getter = open_getter(&mut runtime, base);
        runtime.heap.root(getter).unwrap();
        inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(base, 64).unwrap(),
                &TRUE_VALUE.to_le_bytes(),
            )
            .unwrap();
    }
    let before = runtime.heap.object_count();
    let fault = FaultKind::software("SHUTDOWN_CELL_READ");
    let inner = FaultInjectingEnvironment::new(
        inner,
        NthMemoryFault::loads(NonZeroUsize::new(2).unwrap(), fault),
    );
    let e = RuntimeEnvironment::new(inner, runtime);
    let mut failure = e.shutdown(RunConfig::default()).unwrap_err();
    assert_eq!(
        failure.error,
        EnvironmentError::architectural_memory_fault(fault, MemoryAccessKind::Load, 2)
    );
    assert_eq!(failure.finalization.finalizers, 0);
    assert_eq!(failure.environment.runtime.heap.object_count(), before);
    for base in [frame, frame + 4096] {
        assert_eq!(
            failure.environment.runtime.unbind_activation(base),
            Err(RuntimeError::InvalidActivation)
        );
    }
    let (inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
    assert!(inner.injected());
    assert_eq!(report.run.instructions, 0);
    assert_eq!(report.released.objects_collected, before);
}

#[test]
fn shutdown_warning_progress_and_host_rooted_finalizers_survive_retry() {
    for &bytes in &NUMBERS[1..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let mut e = setup(&m, "error_string");
        let keep = global(&mut e, b"keep");
        let a = e.runtime.heap.raw_get(keep, int(1)).unwrap();
        e.runtime.heap.root(a).unwrap();
        let failure = e
            .shutdown(RunConfig {
                instructions: 2,
                ..RunConfig::default()
            })
            .unwrap_err();
        assert_eq!(failure.finalization.finalizers, 1);
        let warnings = failure.finalization.warnings.clone();
        if m.header().version == Version::Lua54 {
            assert_eq!(warnings, [b"error in __gc (close payload)".to_vec()]);
        } else {
            assert!(warnings.is_empty());
        }
        let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
        assert_eq!(report.finalization.finalizers, 1);
        assert!(report.finalization.warnings.is_empty());
        assert_eq!(
            events(&mut inner),
            ["fin:B", "weak:true:true", "fin:A", "weak:true:true"]
        );
        // Owned warning bytes remain usable after the Lua heap is released.
        if !warnings.is_empty() {
            assert_eq!(warnings[0], b"error in __gc (close payload)");
        }
    }
}
