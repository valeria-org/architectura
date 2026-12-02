use super::*;
use architectura::reference::{BitVector, ReferenceEnvironment, RegisterEnvironment};
use architectura_core::FaultKind;

fn key<E: ReferenceEnvironment>(e: &mut RuntimeEnvironment<'_, '_, E>, name: &[u8]) -> u128 {
    e.runtime.heap.intern(name).unwrap()
}
fn bind<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    name: &[u8],
    callback: NativeCallback<E>,
) -> u128 {
    let key = key(e, name);
    let function = e.register_native(callback).unwrap();
    e.runtime
        .heap
        .raw_set(e.runtime.globals(), key, function)
        .unwrap();
    function
}

#[test]
fn collection_reclaims_cycles_and_all_budgets_without_reusing_handles() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let a = e.runtime.heap.new_table().unwrap();
    let b = e.runtime.heap.new_table().unwrap();
    let name = e.runtime.heap.intern(b"edge").unwrap();
    e.runtime.heap.raw_set(a, name, b).unwrap();
    e.runtime.heap.raw_set(b, TRUE_VALUE, a).unwrap();
    let root = e.runtime.heap.root(a).unwrap();
    let held = e.collect_garbage(&[]).unwrap();
    assert_eq!(held.objects_collected, 0);
    assert_eq!(e.runtime.heap.root_value(root).unwrap(), a);
    assert_eq!(e.runtime.heap.raw_get(a, name).unwrap(), b);
    assert_eq!(e.runtime.heap.release_root(root).unwrap(), a);
    assert!(e.runtime.heap.release_root(root).is_err());
    let freed = e.collect_garbage(&[]).unwrap();
    assert_eq!(
        freed,
        CollectionStats {
            objects_collected: 3,
            objects_remaining: 1,
            string_bytes_collected: 4,
            table_entries_collected: 2
        }
    );
    assert_eq!(e.runtime.heap.object_count(), 1);
    assert_eq!(e.runtime.heap.table_entry_count(), 0);
    for dead in [a, b, name] {
        assert_eq!(
            e.runtime.heap.validate(dead),
            Err(RuntimeError::InvalidHandle)
        );
    }
    let fresh = e.runtime.heap.new_table().unwrap();
    let new_name = e.runtime.heap.intern(b"edge").unwrap();
    assert!(fresh as u64 > name as u64);
    assert!(new_name as u64 > fresh as u64);
    assert_ne!(new_name, name);
}

#[test]
fn object_keys_metatables_and_base_metatables_are_traced() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let table = e.runtime.heap.new_table().unwrap();
    let object_key = e.runtime.heap.new_table().unwrap();
    let value = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    e.runtime.heap.raw_set(table, object_key, value).unwrap();
    e.runtime.heap.set_metatable(table, mt).unwrap();
    assert_eq!(e.collect_garbage(&[table]).unwrap().objects_collected, 0);
    assert_eq!(e.runtime.heap.raw_get(table, object_key).unwrap(), value);
    assert_eq!(e.runtime.heap.metatable(table).unwrap(), mt);
    e.runtime.heap.set_metatable(FALSE_VALUE, mt).unwrap();
    assert_eq!(e.collect_garbage(&[]).unwrap().objects_collected, 3);
    e.runtime.heap.validate(mt).unwrap();
    e.runtime.heap.set_metatable(FALSE_VALUE, 0).unwrap();
    assert_eq!(e.collect_garbage(&[]).unwrap().objects_collected, 1);
}

#[test]
fn root_tokens_are_heap_scoped_bounded_and_independently_released() {
    let mut heap = LuaHeap::new(HeapLimits {
        objects: 2,
        ..HeapLimits::default()
    })
    .unwrap();
    let value = heap.new_table().unwrap();
    let first = heap.root(value).unwrap();
    let second = heap.root(value).unwrap();
    assert_eq!(heap.root(0), Err(RuntimeError::ObjectLimit));
    let mut other = LuaHeap::new(HeapLimits::default()).unwrap();
    assert_eq!(other.root_value(first), Err(RuntimeError::InvalidHandle));
    assert_eq!(other.release_root(first), Err(RuntimeError::InvalidHandle));
    heap.release_root(first).unwrap();
    let third = heap.root(0).unwrap();
    assert_ne!(third, first);
    assert_eq!(heap.root_value(second).unwrap(), value);
    assert_eq!(heap.root_value(third).unwrap(), 0);
    let foreign = other.new_table().unwrap();
    assert_eq!(heap.root(foreign), Err(RuntimeError::InvalidHandle));
}

#[test]
fn foreign_extra_roots_and_pending_finalizers_leave_heap_intact() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let table = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let mode = key(&mut e, b"__mode");
    let weak = key(&mut e, b"kv");
    e.runtime.heap.raw_set(mt, mode, weak).unwrap();
    e.runtime.heap.set_metatable(table, mt).unwrap();
    let before = e.runtime.heap.object_count();
    assert_eq!(e.collect_garbage(&[table]).unwrap().objects_collected, 0);
    assert_eq!(e.runtime.heap.object_count(), before);
    assert_eq!(e.runtime.heap.raw_get(mt, mode).unwrap(), weak);
    e.runtime.heap.raw_set(mt, mode, 0).unwrap();
    let finalizer = e.register_native(echo).unwrap();
    let gc = key(&mut e, b"__gc");
    e.runtime.heap.raw_set(mt, gc, finalizer).unwrap();
    e.runtime.heap.set_metatable(table, mt).unwrap();
    e.collect_garbage(&[table]).unwrap();
    let before = e.runtime.heap.object_count();
    assert!(e.collect_garbage(&[]).is_err());
    assert_eq!(
        e.runtime.last_error,
        Some(RuntimeError::UnsupportedCollection)
    );
    assert_eq!(e.runtime.heap.object_count(), before);
    let mut other = LuaHeap::new(HeapLimits::default()).unwrap();
    let foreign = other.new_table().unwrap();
    assert!(e.collect_garbage(&[foreign]).is_err());
    assert_eq!(e.runtime.heap.object_count(), before);
    e.runtime.heap.raw_set(mt, gc, 0).unwrap();
    e.collect_with_finalizers(&[], RunConfig::default())
        .unwrap();
    e.collect_garbage(&[]).unwrap();
    assert_eq!(e.runtime.heap.object_count(), 1);
}

fn collecting_echo(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let garbage = e.runtime.heap.new_table().unwrap();
    e.collect_garbage(&[])?;
    assert!(e.runtime.heap.validate(garbage).is_err());
    for &value in args {
        e.runtime.heap.validate(value).unwrap();
    }
    Ok(args.to_vec())
}
fn collect(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    Ok(vec![])
}
fn produce(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    (0..300)
        .map(|_| {
            e.runtime
                .heap
                .new_table()
                .map_err(|e| EnvironmentError::failure("test producer", e.to_string()))
        })
        .collect()
}

#[test]
fn native_arguments_are_automatic_roots_and_registrations_are_weak() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let callback = e.register_native(collecting_echo).unwrap();
    let table = e.runtime.heap.new_table().unwrap();
    let string = e.runtime.heap.intern(b"native argument").unwrap();
    assert_eq!(
        e.run(callback, &[table, string], RunConfig::default())
            .unwrap(),
        [table, string]
    );
    e.runtime.heap.validate(callback).unwrap();
    e.collect_garbage(&[table, string]).unwrap();
    assert!(e.runtime.heap.validate(callback).is_err());
    assert!(e.run(callback, &[], RunConfig::default()).is_err());
    // Invalid attempted callables in a failure report are diagnostics, not roots.
    e.collect_garbage(&[]).unwrap();
    assert!(e.runtime.heap.validate(table).is_err());
    assert!(e.runtime.heap.validate(string).is_err());
}

#[test]
fn compiled_guest_frames_varargs_and_large_result_ranges_survive_collection() {
    for bytes in [
        include_bytes!("../fixtures/gc51.luac").as_slice(),
        include_bytes!("../fixtures/gc52.luac"),
        include_bytes!("../fixtures/gc53.luac"),
        include_bytes!("../fixtures/gc54.luac"),
        include_bytes!("../fixtures/gc-luajit.luac"),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        for produce_many in [false, true] {
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            bind(&mut e, b"collect", collect);
            bind(&mut e, b"produce", produce);
            let arguments: Vec<_> = if produce_many {
                vec![]
            } else {
                (0..3)
                    .map(|_| e.runtime.heap.new_table().unwrap())
                    .collect()
            };
            let values = e.run(root, &arguments, RunConfig::default()).unwrap();
            if produce_many {
                assert_eq!(values.len(), 300);
            } else {
                assert_eq!(values, arguments);
            }
            e.collect_garbage(&values).unwrap();
            for &value in &values {
                e.runtime.heap.validate(value).unwrap();
            }
        }
    }
}

#[test]
fn closed_cells_are_traced_and_prototype_closure_caches_do_not_keep_dead_closures() {
    for bytes in [
        include_bytes!("../fixtures/gc-capture51.luac").as_slice(),
        include_bytes!("../fixtures/gc-capture52.luac"),
        include_bytes!("../fixtures/gc-capture53.luac"),
        include_bytes!("../fixtures/gc-capture54.luac"),
        include_bytes!("../fixtures/gc-capture-luajit.luac"),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let root_token = r.heap.root(root).unwrap();
        let table = r.heap.new_table().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let closure = e.run(root, &[table], RunConfig::default()).unwrap()[0];
        e.collect_garbage(&[closure]).unwrap();
        assert_eq!(e.run(closure, &[], RunConfig::default()).unwrap(), [table]);
        e.collect_garbage(&[]).unwrap();
        assert!(e.runtime.heap.validate(closure).is_err());
        assert!(e.runtime.heap.validate(table).is_err());
        let replacement = e.runtime.heap.new_table().unwrap();
        let next = e.run(root, &[replacement], RunConfig::default()).unwrap()[0];
        assert_ne!(next, closure);
        assert_eq!(
            e.run(next, &[], RunConfig::default()).unwrap(),
            [replacement]
        );
        e.runtime.heap.release_root(root_token).unwrap();
    }
}

#[test]
fn failed_root_loads_do_not_sweep_or_change_caches() {
    use architectura::reference::{
        FaultInjectingEnvironment, MemoryAccessKind, MemoryEnvironment, NthMemoryFault,
    };
    use std::num::NonZeroUsize;
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    r.bind_activation(0x1000, root).unwrap();
    let fault = FaultKind::software("GC_ROOT_LOAD");
    let inner = FaultInjectingEnvironment::new(
        ConcreteEnvironment::new(),
        NthMemoryFault::loads(NonZeroUsize::new(1).unwrap(), fault),
    );
    let mut e = RuntimeEnvironment::new(inner, r);
    let request = architectura_core::MemoryAccessRequest::new(
        LUA_STATE_SPACE,
        64,
        128,
        8,
        architectura_core::MemoryEndian::Little,
    );
    for slot in 0..m.prototypes()[m.root_index()].max_stack_size {
        e.inner
            .store_memory(
                &BitVector::from_u64(0x1000 + u64::from(slot) * 16, 64).unwrap(),
                &BitVector::from_u128(0, 128).unwrap(),
                &request,
            )
            .unwrap();
    }
    let garbage = e.runtime.heap.new_table().unwrap();
    let before = e.runtime.heap.object_count();
    assert_eq!(
        e.collect_garbage(&[]).unwrap_err(),
        EnvironmentError::architectural_memory_fault(fault, MemoryAccessKind::Load, 1)
    );
    assert_eq!(e.runtime.heap.object_count(), before);
    e.runtime.heap.validate(garbage).unwrap();
    e.collect_garbage(&[]).unwrap();
    assert!(e.runtime.heap.validate(garbage).is_err());
}

#[test]
fn iterative_marking_handles_large_cycles_without_native_recursion() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let nodes: Vec<_> = (0..4096)
        .map(|_| e.runtime.heap.new_table().unwrap())
        .collect();
    for (i, &node) in nodes.iter().enumerate() {
        e.runtime
            .heap
            .raw_set(node, TRUE_VALUE, nodes[(i + 1) % nodes.len()])
            .unwrap();
    }
    assert_eq!(e.collect_garbage(&nodes[..1]).unwrap().objects_collected, 0);
    let stats = e.collect_garbage(&[]).unwrap();
    assert_eq!(
        (stats.objects_collected, stats.table_entries_collected),
        (4096, 4096)
    );
    assert_eq!(e.runtime.heap.object_count(), 1);
}

const SAVED_ERROR: architectura_core::RegisterDesc =
    architectura_core::RegisterDesc::new(architectura_core::RegisterId::system(99, 7), 128);
fn remember(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>, value: u128) {
    e.inner
        .write_register(
            SAVED_ERROR,
            &BitVector::from_u128(value, 128).unwrap(),
            architectura_core::RegisterWritePolicy::Default,
        )
        .unwrap();
}
fn remembered(e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>) -> u128 {
    let bits = e.inner.read_register(SAVED_ERROR).unwrap();
    u128::from(bits.low_u64()) | u128::from(bits.limbs()[1]) << 64
}
fn throw_new(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let table = e.runtime.heap.new_table().unwrap();
    let replacement = key(e, b"replacement");
    e.runtime
        .heap
        .raw_set(table, replacement, FALSE_VALUE)
        .unwrap();
    remember(e, table); // test observation only; registers do not root host values.
    Err(e.raise(table))
}
fn collecting_handler(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    let original = remembered(e);
    e.runtime.heap.validate(original).unwrap();
    Ok(vec![])
}
fn xpcall_adapter(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(match e.protected_call(args[0], &[], Some(args[1]))? {
        ProtectedCall::Returned(mut values) => {
            values.insert(0, TRUE_VALUE);
            values
        }
        ProtectedCall::Raised(value) => vec![FALSE_VALUE, value],
    })
}

#[test]
fn active_handler_causes_remain_rooted_after_lua_overwrites_its_error_argument() {
    for bytes in [
        include_bytes!("../fixtures/gc-handler51.luac").as_slice(),
        include_bytes!("../fixtures/gc-handler52.luac"),
        include_bytes!("../fixtures/gc-handler53.luac"),
        include_bytes!("../fixtures/gc-handler54.luac"),
        include_bytes!("../fixtures/gc-handler-luajit.luac"),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        bind(&mut e, b"throw_new", throw_new);
        bind(&mut e, b"collect", collecting_handler);
        bind(&mut e, b"xpcall", xpcall_adapter);
        assert_eq!(
            e.run(root, &[], RunConfig::default()).unwrap(),
            [FALSE_VALUE, FALSE_VALUE]
        );
        let original = remembered(&mut e);
        e.runtime.heap.validate(original).unwrap();
        assert!(e.runtime.last_failure.is_none());
        e.collect_garbage(&[]).unwrap();
        assert!(e.runtime.heap.validate(original).is_err());
    }
}

fn saved_report_probe(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let error = e.call_function(args[0], &[]).unwrap_err();
    let original = e.raised_value(&error).unwrap().unwrap();
    assert_eq!(original, remembered(e));
    // invoke temporarily removes last_failure while the callee runs. The old
    // report remains a runtime root until it is restored or discarded.
    e.call_function(args[1], &[])?;
    e.runtime.heap.validate(original).unwrap();
    assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
    assert_eq!(
        e.protected_call(args[1], &[], None)?,
        ProtectedCall::Returned(vec![])
    );
    e.runtime.heap.validate(original).unwrap();
    assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
    Ok(vec![original])
}
#[test]
fn caught_and_temporarily_stashed_failure_reports_preserve_error_object_lifetimes() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let throw = e.register_native(throw_new).unwrap();
    let collector = e.register_native(collecting_handler).unwrap();
    let probe = e.register_native(saved_report_probe).unwrap();
    let result = e
        .run(probe, &[throw, collector], RunConfig::default())
        .unwrap();
    assert_eq!(result.len(), 1);
    assert!(e.runtime.last_failure.is_none());
    let err = e.run(throw, &[], RunConfig::default()).unwrap_err();
    let retained = e.raised_value(&err).unwrap().unwrap();
    e.collect_garbage(&[]).unwrap();
    e.runtime.heap.validate(retained).unwrap();
    assert!(e.runtime.heap.validate(result[0]).is_err());
    e.runtime.last_failure = None;
    e.collect_garbage(&[]).unwrap();
    assert!(e.runtime.heap.validate(retained).is_err());
}

#[test]
fn template_handle_predictions_and_library_reinstallation_survive_collected_id_gaps() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    for _ in 0..10 {
        e.runtime.heap.new_table().unwrap();
    }
    e.collect_garbage(&[]).unwrap();
    let template = LuaTableTemplate {
        bytes: &[],
        array: vec![LuaConstant::String(b"value")],
        hash: vec![(LuaConstant::String(b"key"), LuaConstant::String(b"value"))],
    };
    let table = e.runtime.heap.duplicate_template(&template).unwrap();
    let k = key(&mut e, b"key");
    let v = e.runtime.heap.raw_get(table, k).unwrap();
    assert_eq!(e.runtime.heap.string(v).unwrap(), b"value");
    assert_eq!(e.runtime.heap.raw_get(table, int(0)).unwrap(), v);
    e.collect_garbage(&[]).unwrap();
    let mt = e.install_lua54_string_arithmetic().unwrap();
    let mut old = vec![];
    for name in [
        b"__add".as_slice(),
        b"__sub",
        b"__mul",
        b"__mod",
        b"__pow",
        b"__div",
        b"__idiv",
        b"__unm",
    ] {
        let key = key(&mut e, name);
        old.push(e.runtime.heap.raw_get(mt, key).unwrap());
        e.runtime.heap.raw_set(mt, key, 0).unwrap();
    }
    e.collect_garbage(&[]).unwrap();
    assert!(old
        .iter()
        .all(|&value| e.runtime.heap.validate(value).is_err()));
    assert_eq!(e.install_lua54_string_arithmetic().unwrap(), mt);
    let add = key(&mut e, b"__add");
    let new = e.runtime.heap.raw_get(mt, add).unwrap();
    e.runtime.heap.validate(new).unwrap();
    assert!(old.iter().all(|&old| old != new));
}

#[test]
fn collected_objects_replenish_live_object_string_and_entry_quotas() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(
        &m,
        HeapLimits {
            objects: 4,
            string_bytes: 4,
            table_entries: 1,
        },
    )
    .unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let table = e.runtime.heap.new_table().unwrap();
    let name = key(&mut e, b"edge");
    e.runtime.heap.raw_set(table, name, FALSE_VALUE).unwrap();
    let spare = e.runtime.heap.new_table().unwrap();
    assert_eq!(e.runtime.heap.new_table(), Err(RuntimeError::ObjectLimit));
    assert_eq!(e.runtime.heap.intern(b"x"), Err(RuntimeError::StringLimit));
    assert_eq!(
        e.runtime.heap.raw_set(spare, TRUE_VALUE, TRUE_VALUE),
        Err(RuntimeError::TableEntryLimit)
    );
    let before = e.runtime.heap.object_count();
    assert!(e.collect_garbage(&[0; 5]).is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ValueLimit));
    assert_eq!(e.runtime.heap.object_count(), before);
    assert_eq!(e.collect_garbage(&[]).unwrap().objects_collected, 3);
    let next = e.runtime.heap.new_table().unwrap();
    let new_name = key(&mut e, b"edge");
    e.runtime.heap.raw_set(next, new_name, FALSE_VALUE).unwrap();
    assert_ne!(next, table);
    assert_ne!(new_name, name);
    assert_eq!(e.runtime.heap.raw_get(next, new_name).unwrap(), FALSE_VALUE);
}

fn local_protected_callee(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let target = e.register_native(throw_new).unwrap();
    let handler = e.register_native(collecting_handler).unwrap();
    assert_eq!(
        e.protected_call(target, &[], Some(handler))?,
        ProtectedCall::Raised(0)
    );
    // The target has already returned Err when the handler collects. Its
    // invocation owns the callable until handling and unwind have finished.
    e.runtime.heap.validate(target).unwrap();
    Ok(vec![target])
}
#[test]
fn native_callees_stay_rooted_through_post_callback_error_handling() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let probe = e.register_native(local_protected_callee).unwrap();
    let target = e.run(probe, &[], RunConfig::default()).unwrap()[0];
    e.runtime.heap.validate(target).unwrap();
    e.collect_garbage(&[]).unwrap();
    assert!(e.runtime.heap.validate(target).is_err());
}

#[test]
fn lua51_and_default_jit_ignore_gc_fields_on_plain_tables() {
    for bytes in [NUMBERS[0], NUMBERS[4]] {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let table = e.runtime.heap.new_table().unwrap();
        let mt = e.runtime.heap.new_table().unwrap();
        let gc = key(&mut e, b"__gc");
        let function = e
            .register_native(|_, _| panic!("a plain table has no finalizer in this profile"))
            .unwrap();
        e.runtime.heap.raw_set(mt, gc, function).unwrap();
        e.runtime.heap.set_metatable(table, mt).unwrap();
        e.collect_garbage(&[]).unwrap();
        assert_eq!(e.runtime.heap.object_count(), 1);
        assert!(e.runtime.heap.validate(table).is_err());
    }
}
