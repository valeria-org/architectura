use super::*;
use architectura::reference::{
    ExecutionEvent, FaultInjectingEnvironment, MemoryAccessKind, NthMemoryFault,
    ReferenceCompletion, ReferenceExitSource, ReferenceTraceEvent,
};
use architectura_core::{FaultKind, InsnView};
use std::num::NonZeroUsize;

fn invalid_call(m: &LuaModule<'_>) -> u32 {
    let v = m.header().version;
    word(
        v,
        if v.is_luajit() {
            Code::LjCall
        } else {
            Code::Call
        },
        &[0, 1, 1],
    )
}
fn move_slot(m: &LuaModule<'_>) -> u32 {
    let v = m.header().version;
    word(
        v,
        if v.is_luajit() {
            Code::LjMov
        } else {
            Code::Move
        },
        &[1, 0],
    )
}
#[test]
fn guest_failures_retain_service_context_and_are_cleared_by_success() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| vec![invalid_call(m)]);
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let error = e.run(root, &[], RunConfig::default()).unwrap_err();
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.error, error);
        assert_eq!(report.frames.len(), 1);
        let f = &report.frames[0];
        assert_eq!(f.prototype, Some(m.root_index()));
        assert_eq!(f.callable, root);
        assert_eq!(f.phase, RunFailurePhase::Instruction);
        assert_eq!(f.instruction, f.origin);
        let execution = f.execution.as_ref().unwrap();
        assert!(matches!(execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
            if exit.source == ReferenceExitSource::GuestServiceFault
                && exit.kind.name == "LUA_TYPE_ERROR" && exit.error_code.is_none()));
        assert!(execution.outcome.events.iter().any(|event| matches!(event,
            ExecutionEvent::Opaque { descriptor, fault: Some(fault), .. }
            if descriptor.identity.name.as_str() == "lua.runtime.call" && *fault == error)));
        assert!(f.cleanup_errors.is_empty());
        assert_eq!(e.runtime.active_frames().count(), 0);
        let native = e.register_native(echo).unwrap();
        assert!(e.run(native, &[], RunConfig::default()).unwrap().is_empty());
        assert!(e.runtime.last_failure.is_none());
    }
}

#[test]
fn direct_memory_faults_preserve_access_ordinal_address_and_emitter_visibility() {
    for &source in NUMBERS {
        for access in [MemoryAccessKind::Load, MemoryAccessKind::Store] {
            let bytes = patched_root(source, |m| vec![move_slot(m)]);
            let m = LuaModule::parse(&bytes).unwrap();
            let ordinal = if access == MemoryAccessKind::Load {
                1
            } else {
                usize::from(m.prototypes()[m.root_index()].max_stack_size) + 1
            };
            let fault = FaultKind::software("LUA_TEST_MEMORY");
            let n = NonZeroUsize::new(ordinal).unwrap();
            let policy = if access == MemoryAccessKind::Load {
                NthMemoryFault::loads(n, fault)
            } else {
                NthMemoryFault::stores(n, fault)
            };
            let inner = FaultInjectingEnvironment::new(ConcreteEnvironment::new(), policy);
            let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
            let root = r.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(inner, r);
            let config = RunConfig::default();
            assert_eq!(
                e.run(root, &[], config).unwrap_err(),
                EnvironmentError::architectural_memory_fault(fault, access, ordinal)
            );
            let f = &e.runtime.last_failure.as_ref().unwrap().frames[0];
            let execution = f.execution.as_ref().unwrap();
            assert!(matches!(execution.completion,
                Ok(ReferenceCompletion::ArchitecturalExit(exit))
                if exit.source == ReferenceExitSource::MemoryAccessFault && exit.kind == fault));
            let address = config.frame_base
                + if access == MemoryAccessKind::Store {
                    16
                } else {
                    0
                };
            assert!(execution.trace.iter().any(|event| matches!(event,
                ReferenceTraceEvent::MemoryFault { kind, access: a, ordinal: n, address: at, request, .. }
                if *kind == fault && *a == access && *n == ordinal
                    && at.low_u64() == address && request.data_width_bits == 128)));
            assert!(execution.outcome.state_delta.memory.is_empty());
            assert_eq!(e.runtime.active_frames().count(), 0);
            assert!(e.inner.injected());
        }
    }
}

#[test]
fn memory_faults_inside_frame_services_keep_the_original_memory_error() {
    for &source in NUMBERS {
        let bytes = patched_root(source, |m| {
            let v = m.header().version;
            vec![
                get_function(m),
                word(
                    v,
                    if v.is_luajit() {
                        Code::LjCall
                    } else {
                        Code::Call
                    },
                    if v.is_luajit() {
                        &[0, 1, 2]
                    } else {
                        &[0, 2, 1]
                    },
                ),
            ]
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let fault = FaultKind::software("LUA_TEST_SERVICE_LOAD");
        // CALL reads its callable in ASEM, then the argument inside its service.
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::loads(NonZeroUsize::new(2).unwrap(), fault),
        );
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let key = r.constant(m.root_index(), key_index(&m) as usize).unwrap();
        let mut e = RuntimeEnvironment::new(inner, r);
        let native = e.register_native(|_, args| Ok(args.to_vec())).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, native)
            .unwrap();
        // PUC encodes argument count in B; LuaJIT encodes it in C.
        let error = e.run(root, &[], RunConfig::default()).unwrap_err();
        assert_eq!(
            error,
            EnvironmentError::architectural_memory_fault(fault, MemoryAccessKind::Load, 2)
        );
        let execution = e.runtime.last_failure.as_ref().unwrap().frames[0]
            .execution
            .as_ref()
            .unwrap();
        assert!(matches!(execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit))
            if exit.source == ReferenceExitSource::GuestServiceFault));
        assert!(execution.outcome.events.iter().any(|event| matches!(event,
            ExecutionEvent::Opaque { fault: Some(original), .. } if *original == error)));
    }
}

#[test]
fn setup_and_preflight_failures_have_reports_without_fabricated_instruction_execution() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let fault = FaultKind::software("LUA_TEST_SETUP");
    let inner = FaultInjectingEnvironment::new(
        ConcreteEnvironment::new(),
        NthMemoryFault::stores(NonZeroUsize::new(1).unwrap(), fault),
    );
    let mut e = RuntimeEnvironment::new(inner, r);
    let error = e.run(root, &[], RunConfig::default()).unwrap_err();
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.error, error);
    assert_eq!(report.frames.len(), 1);
    let f = &report.frames[0];
    assert_eq!(f.phase, RunFailurePhase::Setup);
    assert!(f.instruction.is_none() && f.origin.is_none() && f.execution.is_none());
    assert_eq!(e.runtime.active_frames().count(), 0);
    let error = e
        .run(
            root,
            &[],
            RunConfig {
                call_depth: 0,
                ..RunConfig::default()
            },
        )
        .unwrap_err();
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.error, error);
    assert!(report.frames.is_empty());
    assert!(e.runtime.last_run.is_none());
}

#[test]
fn unsupported_host_services_keep_the_typed_environment_error() {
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
                        &[0, 0, 3]
                    } else {
                        &[0, 3, 0]
                    },
                ),
                word(
                    v,
                    if v.is_luajit() {
                        Code::LjPow
                    } else {
                        Code::Pow
                    },
                    &[0, 0, 1],
                ),
            ];
            if v == Version::Lua54 {
                words.push(word(v, Code::Mmbin, &[0, 1, 10, 0]));
            }
            words
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(coercion::Environment::default(), r);
        e.power = |_, _| {
            Err(EnvironmentError::unsupported(
                "test power binding",
                "unavailable",
            ))
        };
        let error = e
            .run(root, &[float(2.0), float(3.0)], RunConfig::default())
            .unwrap_err();
        assert!(
            matches!(&error, EnvironmentError::Unsupported { surface, .. } if *surface == "test power binding"),
            "{error:?}"
        );
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.error, error);
        assert!(report.frames[0]
            .execution
            .as_ref()
            .unwrap()
            .completion
            .is_err());
    }
}

fn reenter(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.call_function(args[0], &[])
}
fn catch(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert!(e.call_function(args[0], &[]).is_err());
    Ok(vec![TRUE_VALUE])
}
fn replace(
    e: &mut RuntimeEnvironment<'_, '_, ConcreteEnvironment>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    assert!(e.call_function(args[0], &[]).is_err());
    Err(EnvironmentError::failure(
        "test callback",
        "replacement error",
    ))
}

#[test]
fn callback_reentry_retains_propagated_reports_and_discards_caught_failures() {
    let bytes = patched_root(NUMBERS[3], |m| vec![invalid_call(m)]);
    let m = LuaModule::parse(&bytes).unwrap();
    let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
    let root = r.load_root().unwrap();
    let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
    let propagate = e.register_native(reenter).unwrap();
    let catcher = e.register_native(catch).unwrap();
    let replacer = e.register_native(replace).unwrap();
    let error = e.run(propagate, &[root], RunConfig::default()).unwrap_err();
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.error, error);
    assert_eq!(report.frames.len(), 2);
    assert_eq!(report.frames[0].callable, root);
    assert_eq!(report.frames[1].callable, propagate);
    assert_eq!(report.frames[1].phase, RunFailurePhase::Native);
    assert!(report.frames[1].execution.is_none());
    assert_eq!(
        e.run(catcher, &[root], RunConfig::default()).unwrap(),
        vec![TRUE_VALUE]
    );
    assert!(e.runtime.last_failure.is_none());
    let error = e.run(replacer, &[root], RunConfig::default()).unwrap_err();
    let report = e.runtime.last_failure.as_ref().unwrap();
    assert_eq!(report.error, error);
    assert_eq!(report.frames.len(), 1);
    assert_eq!(report.frames[0].callable, replacer);
}

#[test]
fn nested_lua_failures_retain_both_the_original_exit_and_the_caller_boundary() {
    for &source in COMMON {
        let m = LuaModule::parse(source).unwrap();
        let v = m.header().version;
        let (new, child) = first_child(&m);
        let mut body = if v == Version::Lua54 {
            vec![word(v, Code::Varargprep, &[1])]
        } else {
            vec![]
        };
        // The fixed argument is nil, so the child attempts to call nil.
        body.push(invalid_call(&m));
        let bytes = patch_functions(
            source,
            &[(m.root_index(), relay_root(&m, &new, false)), (child, body)],
        );
        let m = LuaModule::parse(&bytes).unwrap();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        e.run(root, &[], RunConfig::default()).unwrap_err();
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.frames.len(), 2, "{v:?}: {report:?}");
        assert_eq!(report.frames[0].prototype, Some(child));
        assert_eq!(report.frames[1].prototype, Some(m.root_index()));
        assert!(report.frames.iter().all(|f| f.execution.is_some()));
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn failing_capture_cleanup_keeps_the_original_callee_report_and_recovery_error() {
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
                    invalid_call(&m),
                ],
            ),
        ],
    );
    let m = LuaModule::parse(&bytes).unwrap();
    let fault = FaultKind::software("LUA_TEST_CLOSE_LOAD");
    let mut last = 1000;
    for inject in [false, true] {
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::loads(NonZeroUsize::new(last).unwrap(), fault),
        );
        let mut e = RuntimeEnvironment::new(inner, r);
        let error = e.run(root, &[], RunConfig::default()).unwrap_err();
        if !inject {
            last = e.inner.selected_accesses();
            assert!(last > 2);
            continue;
        }
        assert_eq!(
            error,
            EnvironmentError::architectural_memory_fault(fault, MemoryAccessKind::Load, last)
        );
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.error, error);
        assert_eq!(report.frames.len(), 2);
        let caller = &report.frames[1];
        assert_eq!(caller.cleanup_errors, [error]);
        assert!(
            matches!(caller.error, EnvironmentError::ArchitecturalFault { kind } if kind.name == "LUA_TYPE_ERROR")
        );
        assert_eq!(caller.error, report.frames[0].error);
        assert!(caller.execution.is_some());
        // The injector fires once, so the bounded retry can close and unbind.
        assert_eq!(e.runtime.active_frames().count(), 0);
    }
}

#[test]
fn guarded_scalar_faults_keep_the_synthetic_site_and_original_bytecode_address() {
    for &source in &NUMBERS[2..=3] {
        let bytes = patched_root(source, |m| {
            let v = m.header().version;
            let mut words = vec![
                word(
                    v,
                    Code::Vararg,
                    if v == Version::Lua54 {
                        &[0, 0, 3]
                    } else {
                        &[0, 3, 0]
                    },
                ),
                word(v, Code::Idiv, &[2, 0, 1]),
            ];
            if v == Version::Lua54 {
                words.push(word(v, Code::Mmbin, &[0, 1, 12, 0]));
            }
            words
        });
        let m = LuaModule::parse(&bytes).unwrap();
        let f = m.decode_function(m.root_index()).unwrap();
        let origin = f
            .original_instructions()
            .find(|i| i.opcode() == Code::Idiv)
            .unwrap()
            .address();
        let mut r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let root = r.load_root().unwrap();
        let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), r);
        let error = e
            .run(root, &[int(7), int(0)], RunConfig::default())
            .unwrap_err();
        assert!(
            matches!(error, EnvironmentError::ArchitecturalFault { kind } if kind.name == "LUA_INTEGER_DIVIDE_BY_ZERO")
        );
        let frame = &e.runtime.last_failure.as_ref().unwrap().frames[0];
        assert_eq!(frame.origin, Some(origin));
        assert_ne!(frame.instruction, frame.origin);
        assert!(f
            .instruction_at(frame.instruction.unwrap())
            .unwrap()
            .is_synthetic());
        let execution = frame.execution.as_ref().unwrap();
        assert!(matches!(execution.completion,
            Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.source == ReferenceExitSource::GuardedFault));
        assert!(execution.outcome.state_delta.memory.is_empty());
    }
}

struct RefuseRestore {
    inner: ConcreteEnvironment,
    armed: bool,
}
impl architectura::reference::RegisterEnvironment for RefuseRestore {
    fn read_register(
        &mut self,
        r: architectura_core::RegisterDesc,
    ) -> Result<architectura::reference::BitVector, EnvironmentError> {
        self.inner.read_register(r)
    }
    fn write_register(
        &mut self,
        r: architectura_core::RegisterDesc,
        v: &architectura::reference::BitVector,
        p: architectura_core::RegisterWritePolicy,
    ) -> Result<Option<architectura::reference::BitVector>, EnvironmentError> {
        if self.armed && v.is_zero() {
            return Err(EnvironmentError::failure(
                "test restore",
                if r == LUA_FRAME { "frame" } else { "link" },
            ));
        }
        self.inner.write_register(r, v, p)
    }
}
impl architectura::reference::MemoryEnvironment for RefuseRestore {
    fn load_memory(
        &mut self,
        a: &architectura::reference::BitVector,
        r: &architectura_core::MemoryAccessRequest,
    ) -> Result<architectura::reference::BitVector, EnvironmentError> {
        self.inner.load_memory(a, r)
    }
    fn store_memory(
        &mut self,
        a: &architectura::reference::BitVector,
        v: &architectura::reference::BitVector,
        r: &architectura_core::MemoryAccessRequest,
    ) -> Result<Option<architectura::reference::BitVector>, EnvironmentError> {
        self.inner.store_memory(a, v, r)
    }
}
impl architectura::reference::ChoiceEnvironment for RefuseRestore {
    fn choose(
        &mut self,
        s: architectura_core::ChoiceSpec,
        c: architectura_core::ChoiceContext,
    ) -> Result<architectura::reference::BitVector, EnvironmentError> {
        self.inner.choose(s, c)
    }
}
impl architectura::reference::OpaqueEnvironment for RefuseRestore {
    fn invoke_opaque(
        &mut self,
        i: architectura::reference::OpaqueInvocation<'_>,
    ) -> Result<Vec<architectura::reference::BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(i)
    }
}
impl architectura::reference::FloatingPointEnvironment for RefuseRestore {
    fn evaluate_fp(
        &mut self,
        r: &architectura::reference::FloatingPointRequest,
    ) -> Result<architectura::reference::BitVector, EnvironmentError> {
        self.inner.evaluate_fp(r)
    }
}
fn refuse_register_restore(
    e: &mut RuntimeEnvironment<'_, '_, RefuseRestore>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    e.inner.armed = true;
    if args.is_empty() {
        Ok(vec![])
    } else {
        Err(EnvironmentError::architectural_fault(FaultKind::software(
            "LUA_TEST_CALLBACK",
        )))
    }
}

#[test]
fn register_recovery_keeps_both_refusals_and_the_original_callback_failure() {
    let m = LuaModule::parse(NUMBERS[3]).unwrap();
    for failed in [false, true] {
        let r = LuaRuntime::new(&m, HeapLimits::default()).unwrap();
        let mut e = RuntimeEnvironment::new(
            RefuseRestore {
                inner: ConcreteEnvironment::new(),
                armed: false,
            },
            r,
        );
        let native = e.register_native(refuse_register_restore).unwrap();
        let error = e
            .run(
                native,
                if failed { &[TRUE_VALUE] } else { &[] },
                RunConfig::default(),
            )
            .unwrap_err();
        assert_eq!(error, EnvironmentError::failure("test restore", "frame"));
        let report = e.runtime.last_failure.as_ref().unwrap();
        assert_eq!(report.error, error);
        assert_eq!(report.frames.len(), if failed { 2 } else { 1 });
        let frame = report.frames.last().unwrap();
        assert_eq!(frame.phase, RunFailurePhase::RegisterRestore);
        assert_eq!(
            frame.cleanup_errors,
            [error, EnvironmentError::failure("test restore", "link")]
        );
        if failed {
            assert_eq!(report.frames[0].error, frame.error);
            assert!(
                matches!(frame.error, EnvironmentError::ArchitecturalFault { kind } if kind.name == "LUA_TEST_CALLBACK")
            );
        }
    }
}
