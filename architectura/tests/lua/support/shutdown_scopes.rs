use super::finalizers::{field, global, put, save, text};
use super::shutdown::{events, record};
use super::*;
use architectura::reference::{BitVector, ReferenceEnvironment, RegisterEnvironment};
use architectura_core::{RegisterDesc, RegisterId, RegisterWritePolicy};

type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
const FIXTURE: &[u8] = include_bytes!("../fixtures/shutdown-scopes54.luac");
fn describe(e: &mut Env<'_, '_>, value: u128) -> String {
    match value >> 64 {
        0 => "nil".into(),
        1 => (value == TRUE_VALUE).to_string(),
        4 => text(e, value),
        5 => {
            let id = field(e, value, b"id");
            format!("table:{}", text(e, id))
        }
        _ => panic!("unexpected native oracle argument"),
    }
}
fn observe(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let values: Vec<_> = args.iter().map(|&v| describe(e, v)).collect();
    record(e, &values.join(":"));
    Ok(vec![])
}
fn collect(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let report = e.collect_with_finalizers(&[], RunConfig::default())?;
    for warning in report.warnings {
        record(
            e,
            &format!("warning:{}", String::from_utf8(warning).unwrap()),
        );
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
fn setup<'m, 'data>(m: &'m LuaModule<'data>, case: &str) -> Env<'m, 'data> {
    let runtime = LuaRuntime::new(m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.inner
        .set_register(
            RegisterDesc::new(RegisterId::system(101, 0), 64),
            BitVector::from_u64(0, 64).unwrap(),
        )
        .unwrap();
    for (name, callback) in [
        (
            b"record".as_slice(),
            observe as NativeCallback<ConcreteEnvironment>,
        ),
        (b"collect", collect),
        (b"attach", attach),
        (b"throw", throw),
    ] {
        let value = e.register_native(callback).unwrap();
        save(&mut e, name, value);
    }
    let root = e.runtime.load_root().unwrap();
    let which = e.runtime.heap.intern(case.as_bytes()).unwrap();
    let values = e
        .run(root, &[which], RunConfig::default())
        .unwrap_or_else(|error| {
            let p = &m.prototypes()[m.root_index()];
            let origin = e.runtime.last_failure.as_ref().unwrap().frames[0]
                .origin
                .unwrap();
            panic!(
                "{case}: {error:?}: {:?}",
                p.instructions()[(origin - p.code_offset() as u64) as usize / 4]
            );
        });
    assert_eq!(values.len(), 3);
    let frame = RunConfig::default().frame_base;
    let prototype = m.root_index();
    let count = usize::from(m.prototypes()[prototype].max_stack_size);
    e.runtime.bind_activation(frame, root).unwrap();
    let mut bytes = vec![0; count * 16];
    for (slot, value) in values.into_iter().enumerate() {
        bytes[slot * 16..slot * 16 + 16].copy_from_slice(&value.to_le_bytes());
    }
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(frame, 64).unwrap(),
            &bytes,
        )
        .unwrap();
    e.mark_to_close(frame, prototype, 0).unwrap();
    e.mark_to_close(frame, prototype, 2).unwrap();
    e
}

#[test]
fn detached_shutdown_scopes_match_native_main_thread_tbc_oracles() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/shutdown-scopes54-native.json")).unwrap();
    for (case, expected) in oracle.as_object().unwrap() {
        let e = setup(&m, case);
        let (mut inner, report) = e
            .shutdown(RunConfig::default())
            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let all = events(&mut inner);
        let actual: Vec<_> = all
            .iter()
            .filter(|v| !v.starts_with("warning:"))
            .cloned()
            .collect();
        let wanted: Vec<_> = expected["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(actual, wanted, "{case}");
        let mut warnings: Vec<_> = all
            .iter()
            .filter_map(|v| v.strip_prefix("warning:").map(str::to_owned))
            .collect();
        warnings.extend(
            report
                .finalization
                .warnings
                .iter()
                .map(|v| String::from_utf8(v.clone()).unwrap()),
        );
        let wanted: Vec<_> = expected["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(warnings, wanted, "{case}");
        assert_eq!(report.close_scopes, 2, "{case}");
    }
}

fn refuse_b(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    observe(e, args)?;
    if describe(e, args[0]) == "close" && describe(e, args[1]) == "B" {
        return Err(EnvironmentError::failure(
            "shutdown scope test",
            "host refused B",
        ));
    }
    Ok(vec![])
}

#[test]
fn interrupted_shutdown_keeps_detached_entries_and_refuses_independent_execution() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&m, "normal");
    let method = e.register_native(refuse_b).unwrap();
    save(&mut e, b"record", method);
    let mut failure = e.shutdown(RunConfig::default()).unwrap_err();
    assert_eq!(failure.close_scopes, 1);
    assert_eq!(failure.finalization.finalizers, 0);
    assert_eq!(failure.environment.runtime.pending_shutdown_scopes(), 1);
    assert_eq!(failure.environment.runtime.pending_close_slots().count(), 0);
    assert_eq!(failure.environment.runtime.active_frames().count(), 0);
    let e = &mut failure.environment;
    assert!(e.run(method, &[], RunConfig::default()).is_err());
    assert_eq!(e.runtime.last_error, Some(RuntimeError::InvalidFrameState));
    assert!(e.collect_garbage(&[]).is_err());
    assert!(e
        .collect_with_finalizers(&[], RunConfig::default())
        .is_err());
    // Callback execution has reused the old frame. Further arbitrary writes to
    // it cannot change the owned pending value or its lower-prefix roots.
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(RunConfig::default().frame_base, 64).unwrap(),
            &[0; 64],
        )
        .unwrap();
    let failure = failure
        .environment
        .shutdown(RunConfig {
            instructions: 0,
            ..RunConfig::default()
        })
        .unwrap_err();
    assert_eq!(failure.close_scopes, 0);
    assert_eq!(failure.environment.runtime.pending_shutdown_scopes(), 1);
    let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.close_scopes, 1);
    let actual = events(&mut inner);
    assert_eq!(actual.len(), 2);
    assert!(actual[0].starts_with("close:B:nil:"));
    assert!(actual[1].starts_with("close:A:nil:"));
}

const COUNT: RegisterDesc = RegisterDesc::new(RegisterId::system(102, 0), 64);
fn counted<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let n = e.inner.read_register(COUNT)?.low_u64();
    e.inner.write_register(
        COUNT,
        &BitVector::from_u64(n + 1, 64).unwrap(),
        RegisterWritePolicy::Default,
    )?;
    Ok(vec![])
}

#[test]
fn shutdown_scope_snapshot_refusal_preserves_captures_bindings_and_registration_atomically() {
    use architectura::reference::{FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault};
    use architectura_core::FaultKind;
    use std::num::NonZeroUsize;
    let m = LuaModule::parse(include_bytes!("../fixtures/scope-capture54.luac")).unwrap();
    let mut runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let frame = RunConfig::default().frame_base;
    let getter = super::shutdown::open_getter(&mut runtime, frame);
    runtime.heap.root(getter).unwrap();
    let owner = runtime.heap.new_table().unwrap();
    let mt = runtime.heap.new_table().unwrap();
    let mut inner = ConcreteEnvironment::new();
    inner
        .set_register(COUNT, BitVector::from_u64(0, 64).unwrap())
        .unwrap();
    let mut bytes = vec![0; usize::from(m.prototypes()[m.root_index()].max_stack_size) * 16];
    bytes[..16].copy_from_slice(&TRUE_VALUE.to_le_bytes());
    bytes[32..48].copy_from_slice(&owner.to_le_bytes());
    inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(frame, 64).unwrap(),
            &bytes,
        )
        .unwrap();
    // mark_to_close reads once, open-cell snapshot once, then fail on a live
    // prefix read. Neither the earlier cell nor TBC metadata may be committed.
    let kind = FaultKind::software("SHUTDOWN_SCOPE_SNAPSHOT");
    let inner = FaultInjectingEnvironment::new(
        inner,
        NthMemoryFault::loads(NonZeroUsize::new(4).unwrap(), kind),
    );
    let mut e = RuntimeEnvironment::new(inner, runtime);
    let method = e.register_native(counted).unwrap();
    let key = e.runtime.heap.intern(b"__close").unwrap();
    e.runtime.heap.raw_set(mt, key, method).unwrap();
    e.runtime.heap.set_metatable(owner, mt).unwrap();
    e.mark_to_close(frame, m.root_index(), 2).unwrap();
    let mut failure = e.shutdown(RunConfig::default()).unwrap_err();
    assert_eq!(
        failure.error,
        EnvironmentError::architectural_memory_fault(kind, MemoryAccessKind::Load, 4)
    );
    assert_eq!(failure.close_scopes, 0);
    assert_eq!(failure.environment.runtime.pending_shutdown_scopes(), 0);
    assert_eq!(failure.environment.runtime.pending_close_slots().count(), 1);
    assert_eq!(
        failure.environment.runtime.unbind_activation(frame),
        Err(RuntimeError::InvalidActivation)
    );
    let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.close_scopes, 1);
    assert_eq!(inner.inner_mut().read_register(COUNT).unwrap().low_u64(), 1);
}

fn inspect_capture(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    assert_eq!(e.runtime.active_frames().count(), 0);
    let frame = RunConfig::default().frame_base;
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(frame, 64).unwrap(),
            &int(99).to_le_bytes(),
        )
        .unwrap();
    let getter = global(e, b"getter");
    let values = e.call_function(getter, &[])?;
    assert_eq!(values, [int(7)]);
    e.collect_garbage(&[])?;
    record(e, "captured:7");
    Ok(vec![])
}

#[test]
fn shutdown_closes_captures_before_detached_scope_callbacks_reuse_the_arena() {
    let m = LuaModule::parse(include_bytes!("../fixtures/scope-capture54.luac")).unwrap();
    let runtime = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
    e.inner
        .set_register(
            RegisterDesc::new(RegisterId::system(101, 0), 64),
            BitVector::from_u64(0, 64).unwrap(),
        )
        .unwrap();
    let frame = RunConfig::default().frame_base;
    let getter = super::shutdown::open_getter(&mut e.runtime, frame);
    save(&mut e, b"getter", getter);
    let owner = e.runtime.heap.new_table().unwrap();
    let mt = e.runtime.heap.new_table().unwrap();
    let method = e.register_native(inspect_capture).unwrap();
    put(&mut e, mt, b"__close", method);
    e.runtime.heap.set_metatable(owner, mt).unwrap();
    let mut bytes = vec![0; usize::from(m.prototypes()[m.root_index()].max_stack_size) * 16];
    bytes[..16].copy_from_slice(&int(7).to_le_bytes());
    bytes[32..48].copy_from_slice(&owner.to_le_bytes());
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(frame, 64).unwrap(),
            &bytes,
        )
        .unwrap();
    e.mark_to_close(frame, m.root_index(), 2).unwrap();
    let (mut inner, report) = e.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.close_scopes, 1);
    assert_eq!(events(&mut inner), ["captured:7"]);
}

fn retain_new_scope(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    e.collect_garbage(&[])?;
    let id = field(e, args[0], b"id");
    let id = text(e, id);
    record(e, &format!("direct:{id}"));
    if id == "B" {
        let root = e.runtime.load_root().unwrap();
        let frame = 0x400_0000;
        e.runtime.bind_activation(frame, root).unwrap();
        let owner = e.runtime.heap.new_table().unwrap();
        let label = e.runtime.heap.intern(b"R").unwrap();
        put(e, owner, b"id", label);
        let mt = e.runtime.heap.metatable(args[0]).unwrap();
        e.runtime.heap.set_metatable(owner, mt).unwrap();
        let p = e.runtime.module().root_index();
        let mut bytes =
            vec![0; usize::from(e.runtime.module().prototypes()[p].max_stack_size) * 16];
        bytes[..16].copy_from_slice(&owner.to_le_bytes());
        e.inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame, 64).unwrap(),
                &bytes,
            )
            .unwrap();
        e.mark_to_close(frame, p, 0).unwrap();
        return Err(EnvironmentError::failure(
            "shutdown scope test",
            "retained recovery binding",
        ));
    }
    Ok(vec![])
}

#[test]
fn retry_detaches_new_callback_scopes_before_continuing_older_shutdown_scopes() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&m, "normal");
    let frame = RunConfig::default().frame_base;
    let mut bytes = [0; 16];
    for (offset, byte) in bytes.iter_mut().enumerate() {
        *byte = e
            .inner
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame + offset as u64, 64).unwrap(),
            )
            .unwrap();
    }
    let owner = u128::from_le_bytes(bytes);
    let mt = e.runtime.heap.metatable(owner).unwrap();
    let method = e.register_native(retain_new_scope).unwrap();
    put(&mut e, mt, b"__close", method);
    let failure = e.shutdown(RunConfig::default()).unwrap_err();
    assert_eq!(failure.close_scopes, 1);
    assert_eq!(failure.environment.runtime.pending_shutdown_scopes(), 1);
    assert_eq!(failure.environment.runtime.pending_close_slots().count(), 1);
    let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.close_scopes, 2);
    assert_eq!(events(&mut inner), ["direct:B", "direct:R", "direct:A"]);
}

fn refuse_a(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    observe(e, args)?;
    if describe(e, args[0]) == "close" && describe(e, args[1]) == "A" {
        return Err(EnvironmentError::failure(
            "shutdown scope test",
            "host refused A",
        ));
    }
    Ok(vec![])
}

#[test]
fn shutdown_error_replacement_survives_host_refusal_and_retry() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&m, "both");
    let mut bytes = [0; 16];
    let frame = RunConfig::default().frame_base;
    for (offset, byte) in bytes.iter_mut().enumerate() {
        *byte = e
            .inner
            .memory_byte(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame + offset as u64, 64).unwrap(),
            )
            .unwrap();
    }
    let mt = e
        .runtime
        .heap
        .metatable(u128::from_le_bytes(bytes))
        .unwrap();
    let owner = e.runtime.heap.new_table().unwrap();
    let id = e.runtime.heap.intern(b"C").unwrap();
    put(&mut e, owner, b"id", id);
    e.runtime.heap.set_metatable(owner, mt).unwrap();
    let outer = frame - 4096;
    let root = e.runtime.load_root().unwrap();
    e.runtime.bind_activation(outer, root).unwrap();
    let mut bytes = vec![0; usize::from(m.prototypes()[m.root_index()].max_stack_size) * 16];
    bytes[..16].copy_from_slice(&owner.to_le_bytes());
    e.inner
        .initialize_memory_bytes(
            LUA_STATE_SPACE,
            &BitVector::from_u64(outer, 64).unwrap(),
            &bytes,
        )
        .unwrap();
    e.mark_to_close(outer, m.root_index(), 0).unwrap();
    let callback = e.register_native(refuse_a).unwrap();
    save(&mut e, b"record", callback);
    let mut failure = e.shutdown(RunConfig::default()).unwrap_err();
    assert_eq!(failure.close_scopes, 2);
    assert_eq!(failure.environment.runtime.pending_shutdown_scopes(), 1);
    let report = failure.environment.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.close_failures.len(), 2);
    let cause = report.close_failures[1].cause.as_ref().unwrap();
    let cause = failure.environment.raised_value(cause).unwrap().unwrap();
    assert_eq!(describe(&mut failure.environment, cause), "table:error_B");
    failure.environment.runtime.last_failure = None;
    let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.close_scopes, 1);
    assert!(report.finalization.warnings.is_empty());
    let actual = events(&mut inner);
    assert_eq!(actual.len(), 3);
    assert!(actual[2].starts_with("close:C:table:error_B:"));
}

#[test]
fn shutdown_snapshot_budget_refusal_is_retryable_with_a_larger_arena() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&m, "normal");
    let root = e.runtime.load_root().unwrap();
    let start = RunConfig::default().frame_base;
    // Lower logical activations are roots until the higher TBCs are closed.
    let count = usize::from(m.prototypes()[m.root_index()].max_stack_size);
    for index in 1..=256 / count + 1 {
        let frame = start - index as u64 * 4096;
        e.runtime.bind_activation(frame, root).unwrap();
        e.inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame, 64).unwrap(),
                &vec![0; count * 16],
            )
            .unwrap();
    }
    let failure = e
        .shutdown(RunConfig {
            values_per_frame: 256,
            call_depth: 1,
            ..RunConfig::default()
        })
        .unwrap_err();
    assert_eq!(
        failure.environment.runtime.last_error,
        Some(RuntimeError::ValueLimit)
    );
    assert_eq!(failure.close_scopes, 0);
    assert_eq!(failure.environment.runtime.pending_shutdown_scopes(), 0);
    assert_eq!(failure.environment.runtime.pending_close_slots().count(), 2);
    let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.close_scopes, 2);
    assert_eq!(events(&mut inner).len(), 2);
}

fn recovery_gc_disabled(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
    let report = e.collect_with_finalizers(&[], RunConfig::default())?;
    assert!(report.collection.is_none());
    assert!(e.collect_garbage(&[]).is_err());
    assert_eq!(
        e.runtime.last_error,
        Some(RuntimeError::UnsupportedCollection)
    );
    record(e, "recovery_gc:disabled");
    Ok(vec![])
}

fn finalizer_retains_scope(
    e: &mut Env<'_, '_>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    observe(e, args)?;
    if describe(e, args[0]) == "fin" && describe(e, args[1]) == "A" {
        let frame = 0x400_0000;
        let root = e.runtime.load_root().unwrap();
        e.runtime.bind_activation(frame, root).unwrap();
        let owner = e.runtime.heap.new_table().unwrap();
        let mt = e.runtime.heap.new_table().unwrap();
        let method = e.register_native(recovery_gc_disabled).unwrap();
        put(e, mt, b"__close", method);
        e.runtime.heap.set_metatable(owner, mt).unwrap();
        let p = e.runtime.module().root_index();
        let mut bytes =
            vec![0; usize::from(e.runtime.module().prototypes()[p].max_stack_size) * 16];
        bytes[..16].copy_from_slice(&owner.to_le_bytes());
        e.inner
            .initialize_memory_bytes(
                LUA_STATE_SPACE,
                &BitVector::from_u64(frame, 64).unwrap(),
                &bytes,
            )
            .unwrap();
        e.mark_to_close(frame, p, 0).unwrap();
        return Err(EnvironmentError::failure(
            "shutdown scope test",
            "retained finalizer scope",
        ));
    }
    Ok(vec![])
}

#[test]
fn scope_recovery_after_shutdown_finalization_preserves_the_gc_phase() {
    let m = LuaModule::parse(FIXTURE).unwrap();
    let mut e = setup(&m, "gc");
    let method = e.register_native(finalizer_retains_scope).unwrap();
    save(&mut e, b"record", method);
    let failure = e.shutdown(RunConfig::default()).unwrap_err();
    assert_eq!(failure.close_scopes, 2);
    assert_eq!(failure.finalization.finalizers, 1);
    assert_eq!(failure.environment.runtime.pending_close_slots().count(), 1);
    let (mut inner, report) = failure.environment.shutdown(RunConfig::default()).unwrap();
    assert_eq!(report.close_scopes, 1);
    assert_eq!(report.finalization.finalizers, 0);
    let actual = events(&mut inner);
    assert_eq!(actual.last().unwrap(), "recovery_gc:disabled");
}
