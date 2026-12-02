use super::*;
use architectura::reference::{BitVector, ReferenceEnvironment};
use architectura_core::FaultKind;

fn capture<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    pack(e.protected_call(args[0], &args[1..], None)?)
}
fn capture_handler<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    pack(e.protected_call(args[0], &args[2..], Some(args[1]))?)
}
fn pack(result: ProtectedCall) -> Result<Vec<u128>, EnvironmentError> {
    Ok(match result {
        ProtectedCall::Returned(mut values) => {
            values.insert(0, TRUE_VALUE);
            values
        }
        ProtectedCall::Raised(value) => vec![FALSE_VALUE, value],
    })
}
fn raising<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(e.raise(args.first().copied().unwrap_or(0)))
}
fn xpcall_adapter(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    // This test adapter binds the value-only primitive; it is not an installed
    // standard library or a formatter for modeled type/arithmetic VM faults.
    pack(e.protected_call(args[0], &[], Some(args[1]))?)
}
fn get<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    name: &[u8],
) -> u128 {
    let key = e.runtime.heap.intern(name).unwrap();
    e.runtime.heap.raw_get(table, key).unwrap()
}
fn set<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    table: u128,
    name: &[u8],
    value: u128,
) {
    let key = e.runtime.heap.intern(name).unwrap();
    e.runtime.heap.raw_set(table, key, value).unwrap();
}
fn bind(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    name: &[u8],
    callback: NativeCallback<ConcreteEnvironment>,
) {
    let native = e.register_native(callback).unwrap();
    set(e, e.runtime.globals(), name, native);
}

fn probe(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let state = args[0];
    let suffix = match e.runtime.module().header().version {
        Version::Lua51 => "51",
        Version::Lua52 => "52",
        Version::Lua53 => "53",
        Version::Lua54 => "54",
        _ => "-luajit",
    };
    let retry = get(e, state, b"retry") == TRUE_VALUE;
    let second = get(e, state, b"retried") == TRUE_VALUE;
    let oracle: serde_json::Value =
        serde_json::from_str(include_str!("../fixtures/protected-native.json")).unwrap();
    let lines: Vec<_> = e
        .active_lua_frames()
        .iter()
        .map(|f| {
            let location = f.location.unwrap();
            assert_eq!(location.source, Some(b"@protected.lua".as_slice()));
            location.line
        })
        .collect();
    assert_eq!(
        serde_json::json!(lines),
        oracle[suffix][if retry { "retry" } else { "once" }]["lines"][usize::from(second)]
    );
    assert_eq!(
        get(
            e,
            state,
            if second {
                b"second_seen"
            } else {
                b"first_seen"
            }
        ),
        0,
        "a propagating error must not invoke its handler twice"
    );
    set(
        e,
        state,
        if second {
            b"second_seen"
        } else {
            b"first_seen"
        },
        TRUE_VALUE,
    );
    Ok(vec![])
}

#[test]
fn handlers_run_before_unwind_and_follow_native_puc_and_jit_reentry_policy() {
    for (suffix, bytes) in [
        (
            "51",
            include_bytes!("../fixtures/protected51.luac").as_slice(),
        ),
        ("52", include_bytes!("../fixtures/protected52.luac")),
        ("53", include_bytes!("../fixtures/protected53.luac")),
        ("54", include_bytes!("../fixtures/protected54.luac")),
        (
            "-luajit",
            include_bytes!("../fixtures/protected-luajit.luac"),
        ),
    ] {
        let m = LuaModule::parse(bytes).unwrap();
        let oracle: serde_json::Value =
            serde_json::from_str(include_str!("../fixtures/protected-native.json")).unwrap();
        for retry in [false, true] {
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let state = r.heap.new_table().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
            bind(&mut e, b"error", raising);
            bind(&mut e, b"probe", probe);
            bind(&mut e, b"xpcall", xpcall_adapter);
            set(&mut e, state, b"initial", TRUE_VALUE);
            set(
                &mut e,
                state,
                b"retry",
                if retry { TRUE_VALUE } else { FALSE_VALUE },
            );
            set(&mut e, state, b"replacement", FALSE_VALUE);
            let result = e.run(root, &[state], RunConfig::default()).unwrap();
            let expected = &oracle[suffix][if retry { "retry" } else { "once" }];
            assert_eq!(result.len(), 2);
            assert_eq!(result[0], FALSE_VALUE);
            if let Some(message) = expected["result"].as_str() {
                assert_eq!(
                    e.runtime.heap.string(result[1]).unwrap(),
                    message.as_bytes()
                );
            } else {
                assert_eq!(result[1], FALSE_VALUE);
            }
            assert_eq!(
                get(&mut e, state, b"observed"),
                if expected["observed"].as_bool().unwrap() {
                    TRUE_VALUE
                } else {
                    FALSE_VALUE
                }
            );
            assert!(e.runtime.last_failure.is_none());
            assert_eq!(get(&mut e, state, b"first_seen"), TRUE_VALUE);
            let saved = get(&mut e, state, b"saved");
            assert_eq!(
                e.run(saved, &[], RunConfig::default()).unwrap(),
                [FALSE_VALUE],
                "capture changed in the handler must be closed afterward"
            );
            assert_eq!(e.runtime.active_frames().count(), 0);
            assert!(e.active_lua_frames().is_empty());
        }
    }
}

#[test]
fn protected_outcomes_preserve_empty_multi_results_nil_and_error_value_bits() {
    for &bytes in NUMBERS {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let catcher = e.register_native(capture).unwrap();
        let handler_catcher = e.register_native(capture_handler).unwrap();
        let raise = e.register_native(raising).unwrap();
        let echo = e.register_native(echo).unwrap();
        let table = e.runtime.heap.new_table().unwrap();
        let text = e.runtime.heap.intern(b"binary\0error").unwrap();
        for value in [
            0,
            FALSE_VALUE,
            TRUE_VALUE,
            float(-0.0),
            FLOAT_TAG | 0x7ff8123456789abc,
            table,
            text,
            raise,
        ] {
            assert_eq!(
                e.run(catcher, &[raise, value], RunConfig::default())
                    .unwrap(),
                [FALSE_VALUE, value]
            );
            assert!(e.runtime.last_failure.is_none());
            assert_eq!(
                e.run(handler_catcher, &[raise, echo, value], RunConfig::default())
                    .unwrap(),
                [FALSE_VALUE, value]
            );
            assert!(e.runtime.last_failure.is_none());
        }
        assert_eq!(
            e.run(catcher, &[echo], RunConfig::default()).unwrap(),
            [TRUE_VALUE]
        );
        assert_eq!(
            e.run(
                catcher,
                &[echo, 0, table, FALSE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            [TRUE_VALUE, 0, table, FALSE_VALUE]
        );
    }
}

fn no_results(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(vec![])
}
fn many_results(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Ok(vec![TRUE_VALUE, FALSE_VALUE])
}
fn nested_handler(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let raise = e.register_native(raising).unwrap();
    assert_eq!(
        e.protected_call(raise, &[TRUE_VALUE], None)?,
        ProtectedCall::Raised(TRUE_VALUE)
    );
    assert!(e.runtime.last_failure.is_none());
    Ok(args.to_vec())
}
#[test]
fn handler_results_pad_truncate_and_nested_protection_keeps_its_own_boundary() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let capture = e.register_native(capture_handler).unwrap();
    let raise = e.register_native(raising).unwrap();
    for (callback, expected) in [
        (no_results as NativeCallback<_>, 0),
        (many_results, TRUE_VALUE),
        (nested_handler, FALSE_VALUE),
    ] {
        let handler = e.register_native(callback).unwrap();
        assert_eq!(
            e.run(
                capture,
                &[raise, handler, FALSE_VALUE],
                RunConfig::default()
            )
            .unwrap(),
            [FALSE_VALUE, expected]
        );
        assert!(e.runtime.last_failure.is_none());
    }
}

fn host_failure(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::failure("host probe", "refused"))
}
fn unsupported(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::unsupported("host probe", "unbound"))
}
fn malformed(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::architectural_fault_with_value(
        LUA_RAISED_ERROR,
        BitVector::from_u64(0, 64).unwrap(),
    ))
}

#[test]
fn protected_calls_preserve_host_binding_admission_and_modeled_fault_failures() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let capture = e.register_native(capture).unwrap();
    for callback in [host_failure as NativeCallback<_>, unsupported, malformed] {
        let target = e.register_native(callback).unwrap();
        let error = e.run(capture, &[target], RunConfig::default()).unwrap_err();
        assert!(e.raised_value(&error).unwrap().is_none());
        assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
    }
    let error = e.run(capture, &[0], RunConfig::default()).unwrap_err();
    assert_eq!(
        error,
        EnvironmentError::architectural_fault(FaultKind::software("LUA_TYPE_ERROR"))
    );
    let echo = e.register_native(echo).unwrap();
    let error = e
        .run(
            capture,
            &[echo],
            RunConfig {
                instructions: 1,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
    assert!(matches!(error, EnvironmentError::Failure { .. }));
    assert_eq!(e.runtime.last_error, Some(RuntimeError::InstructionLimit));
}

#[test]
fn failed_handlers_retain_the_original_value_and_host_error_in_diagnostics() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let capture = e.register_native(capture_handler).unwrap();
    let raise = e.register_native(raising).unwrap();
    let handler = e.register_native(host_failure).unwrap();
    let error = e
        .run(
            capture,
            &[raise, handler, FALSE_VALUE],
            RunConfig::default(),
        )
        .unwrap_err();
    assert_eq!(error, EnvironmentError::failure("host probe", "refused"));
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.error, error);
    assert_eq!(
        report.handler_failures,
        [ErrorHandlerFailure {
            original: FALSE_VALUE,
            error
        }]
    );
    assert!(
        e.protected_call(raise, &[], None).is_err(),
        "inactive calls cannot establish a protection"
    );
}

#[test]
fn repeated_puc_handler_errors_stop_at_host_limits_without_becoming_caught_values() {
    for &bytes in &NUMBERS[..4] {
        let m = LuaModule::parse(bytes).unwrap();
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let capture = e.register_native(capture_handler).unwrap();
        let raise = e.register_native(raising).unwrap();
        let error = e
            .run(
                capture,
                &[raise, raise, 0],
                RunConfig {
                    call_depth: 8,
                    ..RunConfig::default()
                },
            )
            .unwrap_err();
        assert!(matches!(error, EnvironmentError::Failure { .. }));
        assert_eq!(e.runtime.last_error, Some(RuntimeError::CallDepthLimit));
        let failures = &e.runtime.last_failure.as_ref().unwrap().handler_failures;
        assert!(!failures.is_empty() && failures.len() < 8);
        assert!(failures.iter().all(|f| f.original == 0 && f.error == error));
    }
}

#[test]
fn protected_capture_cleanup_memory_errors_override_caught_values() {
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
    let fault = FaultKind::software("LUA_PROTECTED_CLOSE_LOAD");
    let mut ordinal = 1000;
    for inject in [false, true] {
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::loads(NonZeroUsize::new(ordinal).unwrap(), fault),
        );
        let mut e = RuntimeEnvironment::new(inner, r);
        let capture = e.register_native(capture).unwrap();
        let raise = e.register_native(raising).unwrap();
        let result = e.run(capture, &[root, raise], RunConfig::default());
        if !inject {
            assert_eq!(result.unwrap(), [FALSE_VALUE, 0]);
            ordinal = e.inner.selected_accesses();
            assert!(ordinal > 2);
        } else {
            let error = result.unwrap_err();
            assert_eq!(
                error,
                EnvironmentError::architectural_memory_fault(
                    fault,
                    MemoryAccessKind::Load,
                    ordinal
                )
            );
            assert_eq!(e.runtime.last_failure.as_ref().unwrap().error, error);
            assert!(e
                .runtime
                .last_failure
                .as_ref()
                .unwrap()
                .frames
                .iter()
                .any(|f| !f.cleanup_errors.is_empty()));
        }
    }
}

#[test]
fn handler_allocation_and_instruction_failures_are_not_lua_error_results() {
    let m = LuaModule::parse(NUMBERS[4]).unwrap();
    let r = LuaRuntime::new(
        &m,
        HeapLimits {
            objects: 3,
            ..HeapLimits::default()
        },
    )
    .unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let catcher = e.register_native(capture_handler).unwrap();
    let raise = e.register_native(raising).unwrap();
    let error = e
        .run(catcher, &[raise, raise, 0], RunConfig::default())
        .unwrap_err();
    assert!(matches!(error, EnvironmentError::Failure { .. }));
    assert_eq!(e.runtime.last_error, Some(RuntimeError::ObjectLimit));
    assert_eq!(
        e.runtime.last_failure.as_ref().unwrap().handler_failures[0].original,
        0
    );

    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let catcher = e.register_native(capture_handler).unwrap();
    let raise = e.register_native(raising).unwrap();
    let handler = e.register_native(echo).unwrap();
    let error = e
        .run(
            catcher,
            &[raise, handler, TRUE_VALUE],
            RunConfig {
                instructions: 2,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
    assert!(matches!(error, EnvironmentError::Failure { .. }));
    assert_eq!(e.runtime.last_error, Some(RuntimeError::InstructionLimit));
    assert_eq!(
        e.runtime.last_failure.as_ref().unwrap().handler_failures,
        [ErrorHandlerFailure {
            original: TRUE_VALUE,
            error
        }]
    );
    let error = e
        .run(catcher, &[raise, 0, TRUE_VALUE], RunConfig::default())
        .unwrap_err();
    assert_eq!(
        error,
        EnvironmentError::architectural_fault(FaultKind::software("LUA_TYPE_ERROR"))
    );
}

fn direct_raise(
    _e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    Err(EnvironmentError::architectural_fault_with_value(
        LUA_RAISED_ERROR,
        BitVector::from_u128(args[0], 128).unwrap(),
    ))
}
fn counting_handler(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let globals = e.runtime.globals();
    let count = get(e, globals, b"handler_count");
    assert!(
        count == 0 || count == TRUE_VALUE,
        "a propagated error was handled more than once"
    );
    set(
        e,
        globals,
        b"handler_count",
        if count == 0 { TRUE_VALUE } else { FALSE_VALUE },
    );
    Ok(vec![TRUE_VALUE])
}
fn two_fresh_errors(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let first = e.call_function(args[0], &[FALSE_VALUE]).unwrap_err();
    assert_eq!(e.raised_value(&first).unwrap(), Some(TRUE_VALUE));
    // A new native call may construct the same exact value as the already
    // handled first error. It still needs its own handler invocation.
    e.call_function(args[0], &[TRUE_VALUE])
}
fn fresh_after_catch(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let first = e.call_function(args[0], &[FALSE_VALUE]).unwrap_err();
    assert_eq!(e.raised_value(&first).unwrap(), Some(TRUE_VALUE));
    Err(e.raise(TRUE_VALUE))
}

#[test]
fn fresh_errors_equal_to_a_propagated_value_still_invoke_the_handler() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let catcher = e.register_native(capture_handler).unwrap();
    let handler = e.register_native(counting_handler).unwrap();
    let raise = e.register_native(direct_raise).unwrap();
    for callback in [two_fresh_errors as NativeCallback<_>, fresh_after_catch] {
        let globals = e.runtime.globals();
        set(&mut e, globals, b"handler_count", 0);
        let target = e.register_native(callback).unwrap();
        assert_eq!(
            e.run(catcher, &[target, handler, raise], RunConfig::default())
                .unwrap(),
            [FALSE_VALUE, TRUE_VALUE]
        );
        assert_eq!(
            get(&mut e, globals, b"handler_count"),
            FALSE_VALUE,
            "both fresh errors must be handled exactly once"
        );
    }
}
