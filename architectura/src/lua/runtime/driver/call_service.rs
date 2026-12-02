//! Call-service prefix and result delivery with owned waiting/completion state.
use super::*;
use architectura_core::OpaqueExecutionId;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallPhase {
    Waiting,
    Running,
    Returned,
}

enum Delivery {
    Normal { address: u64, wanted: u64 },
    NativeTail { function: u64, complete: bool },
}
pub(super) struct CallContinuation {
    prototype: usize,
    execution: OpaqueExecutionId,
    callable: u128,
    arguments: Vec<u128>,
    link: u64,
    reuse_native: bool,
    delivery: Delivery,
    phase: CallPhase,
    dispatched: bool,
    result: Option<Result<Vec<u128>, EnvironmentError>>,
}
impl CallContinuation {
    pub(super) fn gc_roots(&self, roots: &mut Vec<u128>) {
        if !self.dispatched {
            roots.push(self.callable);
            roots.extend(self.arguments.iter().copied());
        }
        if let Some(result) = &self.result {
            match result {
                Ok(values) => roots.extend(values.iter().copied()),
                Err(error) => super::super::gc::error_roots(error, roots),
            }
        }
    }
}

/// Non-cloneable completion identity; callee inputs and result policy belong to
/// the activation while the invocation scheduler runs the callee.
pub(super) struct CallRequest {
    frame: u64,
    prototype: usize,
    execution: OpaqueExecutionId,
}
impl CallRequest {
    pub(super) fn frame(&self) -> u64 {
        self.frame
    }
}
pub(super) struct CallInputs {
    pub(super) callable: u128,
    pub(super) arguments: Vec<u128>,
    pub(super) link: u64,
    pub(super) reuse_native: bool,
}
pub(super) enum CallPreparation {
    Complete(Vec<BitVector>),
    Invoke(CallRequest),
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn prepare_frame_call(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<CallPreparation, EnvironmentError> {
        let tail = match (
            i.descriptor.identity.name.as_str(),
            i.descriptor.identity.revision,
        ) {
            ("lua.runtime.call", 0) => false,
            ("lua.runtime.tailcall", 1) => true,
            _ => return Err(self.object_error(RuntimeError::InvalidFrameState)),
        };
        let widths: &[u16] = if tail {
            &[64, 64, 128, 64, 64, 64, 64, 64]
        } else {
            &[64, 64, 128, 64, 64, 64, 64, 64, 64]
        };
        if i.arguments.len() != widths.len()
            || i.arguments
                .iter()
                .zip(widths)
                .any(|(a, &bits)| a.bits() != bits)
        {
            return Err(EnvironmentError::failure(
                "Lua frame service",
                "invalid argument shape",
            ));
        }
        let get = |n: usize| i.arguments[n].low_u64();
        let frame = get(0);
        let prototype = usize::try_from(get(1))
            .map_err(|_| self.object_error(RuntimeError::InvalidActivation))?;
        if self.frame(frame, prototype)?.call_execution.is_some()
            || tail && self.runtime.has_close_slots(frame)
        {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        let mut callable = u128::from(get(2)) | u128::from(i.arguments[2].limbs()[1]) << 64;
        let (first, count) =
            self.range(frame, get(3), get(4), get(if tail { 5 } else { 7 }) != 0)?;
        let jit = self.runtime.module.header().version.is_luajit();
        let offset = if jit && self.runtime.module.header().flags & 8 != 0 {
            32
        } else {
            16
        };
        let function = get(3)
            .checked_sub(offset)
            .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
        if !jit {
            self.frame(frame, prototype)?.top = first + count;
        }
        let count = self.resolve_call_stack(frame, function, get(3), count, &mut callable)?;
        let arguments = self.collect(frame, get(3), count as u64, false)?;
        self.frame(frame, prototype)?.gc_top = if callable >> 64 == 6 {
            first
        } else {
            first + count
        };
        let (link, reuse_native, delivery) = if tail {
            self.set_multres(count);
            if callable >> 64 != 7 {
                if get(6) != 0 {
                    self.close_upvalues(frame, prototype, 0)?;
                }
                self.frame(frame, prototype)?.completion = Some(Completion::Tail {
                    callable,
                    arguments,
                });
                return Ok(CallPreparation::Complete(vec![
                    BitVector::from_u64(1, 1).unwrap()
                ]));
            }
            let legacy = matches!(
                self.runtime.module.header().version,
                flua::Version::Lua51 | flua::Version::Lua52 | flua::Version::Lua53
            );
            self.runtime.driver.as_mut().unwrap().stats.tail_calls += 1;
            if jit {
                self.frame(frame, prototype)?.visible = false;
            }
            (
                get(7),
                !legacy,
                Delivery::NativeTail {
                    function,
                    complete: !legacy,
                },
            )
        } else {
            if jit && self.runtime.module.header().flags & 8 != 0 {
                let address = get(5)
                    .checked_add(16)
                    .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
                self.write_slot(address, 0)?;
            }
            (
                get(8),
                false,
                Delivery::Normal {
                    address: get(5),
                    wanted: get(6),
                },
            )
        };
        self.frame(frame, prototype)?.call_execution = Some(Box::new(CallContinuation {
            prototype,
            execution: i.execution,
            callable,
            arguments,
            link,
            reuse_native,
            delivery,
            phase: CallPhase::Waiting,
            dispatched: false,
            result: None,
        }));
        Ok(CallPreparation::Invoke(CallRequest {
            frame,
            prototype,
            execution: i.execution,
        }))
    }

    fn pending_call(
        &mut self,
        request: &CallRequest,
    ) -> Result<&mut CallContinuation, EnvironmentError> {
        let valid = self
            .runtime
            .driver
            .as_ref()
            .and_then(|d| d.frames.get(&request.frame))
            .and_then(|f| f.call_execution.as_ref())
            .is_some_and(|c| c.prototype == request.prototype && c.execution == request.execution);
        if !valid {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        Ok(self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&request.frame)
            .unwrap()
            .call_execution
            .as_deref_mut()
            .unwrap())
    }

    pub(super) fn begin_frame_call(
        &mut self,
        request: &CallRequest,
    ) -> Result<(), EnvironmentError> {
        let pending = self.pending_call(request)?;
        if pending.phase != CallPhase::Waiting {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        pending.phase = CallPhase::Running;
        Ok(())
    }

    pub(super) fn invoke_frame_call(
        &mut self,
        request: &CallRequest,
    ) -> Result<Vec<u128>, EnvironmentError> {
        let inputs = self.take_frame_call_inputs(request)?;
        self.invoke_at_depth(
            inputs.callable,
            &inputs.arguments,
            inputs.link,
            inputs.reuse_native,
            true,
        )
    }

    pub(super) fn take_frame_call_inputs(
        &mut self,
        request: &CallRequest,
    ) -> Result<CallInputs, EnvironmentError> {
        let pending = self.pending_call(request)?;
        if pending.phase != CallPhase::Running || pending.dispatched {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        pending.dispatched = true;
        // From this point the admitted invocation owns inputs. Clearing the
        // immutable caller copy preserves weak guest-parameter collection.
        let arguments = std::mem::take(&mut pending.arguments);
        Ok(CallInputs {
            callable: pending.callable,
            arguments,
            link: pending.link,
            reuse_native: pending.reuse_native,
        })
    }

    pub(super) fn store_frame_call_result(
        &mut self,
        request: CallRequest,
        result: Result<Vec<u128>, EnvironmentError>,
    ) -> Result<(), EnvironmentError> {
        let pending = self.pending_call(&request)?;
        if pending.phase != CallPhase::Running || !pending.dispatched {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        let result = result.and_then(|values| {
            self.values(&values)?;
            Ok(values)
        });
        let pending = self.pending_call(&request)?;
        pending.result = Some(result);
        pending.phase = CallPhase::Returned;
        Ok(())
    }

    pub(super) fn finish_frame_call(
        &mut self,
        frame: u64,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let pending = self
            .runtime
            .driver
            .as_ref()
            .and_then(|d| d.frames.get(&frame))
            .and_then(|f| f.call_execution.as_ref());
        if pending.is_none_or(|c| c.phase != CallPhase::Returned) {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        let call = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap()
            .call_execution
            .take()
            .unwrap();
        let values = call.result.expect("returned call owns its result")?;
        match call.delivery {
            Delivery::Normal { address, wanted } => {
                self.deliver(frame, call.prototype, address, wanted, &values)?;
                Ok(vec![])
            }
            Delivery::NativeTail { function, complete } => {
                self.deliver(
                    frame,
                    call.prototype,
                    function,
                    crate::lua::calls::OPEN,
                    &values,
                )?;
                if complete {
                    self.frame(frame, call.prototype)?.completion =
                        Some(Completion::Returned(values));
                }
                Ok(vec![BitVector::from_u64(u64::from(complete), 1).unwrap()])
            }
        }
    }

    pub(super) fn run_frame_call(
        &mut self,
        i: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        match self.prepare_frame_call(i)? {
            CallPreparation::Complete(outputs) => Ok(outputs),
            CallPreparation::Invoke(request) => {
                self.begin_frame_call(&request)?;
                let result = self.invoke_frame_call(&request);
                let frame = request.frame;
                self.store_frame_call_result(request, result)?;
                self.finish_frame_call(frame)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::activation::ActivationStep;
    use super::*;
    use crate::reference::{
        ConcreteEnvironment, OpaqueEnvironment, OpaqueResult, RegisterEnvironment,
    };
    use architectura_core::RegisterDesc;

    type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
    const KEY: RegisterDesc = RegisterDesc::physical(102, 255, 128);
    const COUNTER: RegisterDesc = RegisterDesc::physical(103, 255, 64);
    const GUESTS: &[&[u8]] = &[
        include_bytes!("../../../../tests/lua/fixtures/weak-argument51.luac"),
        include_bytes!("../../../../tests/lua/fixtures/weak-argument52.luac"),
        include_bytes!("../../../../tests/lua/fixtures/weak-argument53.luac"),
        include_bytes!("../../../../tests/lua/fixtures/weak-argument54.luac"),
        include_bytes!("../../../../tests/lua/fixtures/weak-argument-luajit.luac"),
    ];
    fn weak(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let table = e.runtime.heap.new_table().unwrap();
        let mt = e.runtime.heap.new_table().unwrap();
        let key = e.runtime.heap.intern(b"__mode").unwrap();
        let value = e.runtime.heap.intern(b"k").unwrap();
        e.runtime.heap.raw_set(mt, key, value).unwrap();
        e.runtime.heap.set_metatable(table, mt).unwrap();
        Ok(vec![table])
    }
    fn install(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let key = e.runtime.heap.new_table().unwrap();
        e.runtime
            .heap
            .raw_set(args[0], key, crate::lua::TRUE_VALUE)
            .unwrap();
        e.inner
            .set_register(KEY, BitVector::from_u128(key, 128).unwrap())
            .unwrap();
        Ok(vec![key])
    }
    fn watch_key(e: &mut Env<'_, '_>) -> u128 {
        let v = e.inner.read_register(KEY).unwrap();
        u128::from(v.low_u64()) | u128::from(v.limbs()[1]) << 64
    }
    fn collect(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        // The guest has overwritten discard(key)'s parameter. Running caller
        // call records must not keep their old immutable input copy alive.
        let key = watch_key(e);
        e.collect_garbage(&[])?;
        assert!(e.runtime.heap.validate(key).is_err());
        let before = e.inner.read_register(COUNTER)?.low_u64();
        e.inner
            .set_register(COUNTER, BitVector::from_u64(before + 1, 64).unwrap())
            .unwrap();
        Ok(vec![])
    }
    fn fail(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let value = e.runtime.heap.new_table().unwrap();
        Err(e.raise(value))
    }
    fn report(
        result: Result<Vec<BitVector>, EnvironmentError>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        match result {
            Ok(outputs) => Ok(OpaqueResult {
                outputs,
                effects: None,
                fault: None,
            }),
            Err(
                fault @ (EnvironmentError::ArchitecturalFault { .. }
                | EnvironmentError::ArchitecturalValueFault { .. }
                | EnvironmentError::ArchitecturalMemoryFault { .. }),
            ) => Ok(OpaqueResult {
                outputs: vec![],
                effects: None,
                fault: Some(fault),
            }),
            Err(error) => Err(error),
        }
    }
    fn stepped(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let frame = e.runtime.driver.as_ref().unwrap().config.frame_base;
        let prototype = e.runtime.closure_prototype(args[0]).unwrap();
        e.start_activation(frame, args[0], prototype, &[], 0)?;
        loop {
            match e.advance_activation(frame)? {
                ActivationStep::Continue => {}
                ActivationStep::Complete => break,
                ActivationStep::Service(service) => {
                    e.begin_instruction_service(&service)?;
                    let result = if matches!(
                        service.invocation().descriptor.identity.name.as_str(),
                        "lua.runtime.call" | "lua.runtime.tailcall"
                    ) {
                        match e.prepare_frame_call(service.invocation())? {
                            CallPreparation::Complete(outputs) => Ok(outputs),
                            CallPreparation::Invoke(call) => {
                                let active = e.runtime.driver.as_ref().unwrap().frames[&frame]
                                    .call_execution
                                    .as_ref()
                                    .unwrap();
                                assert!(active.phase == CallPhase::Waiting);
                                let callee = active.callable;
                                let inputs = active.arguments.clone();
                                assert!(e.prepare_frame_call(service.invocation()).is_err());
                                assert!(e.finish_frame_call(frame).is_err());
                                e.collect_garbage(&[])?;
                                for &value in &inputs {
                                    e.runtime.heap.validate(value).unwrap();
                                }
                                e.runtime.heap.validate(callee).unwrap();
                                e.begin_frame_call(&call)?;
                                assert!(e.begin_frame_call(&call).is_err());
                                e.collect_garbage(&[])?;
                                let result = e.invoke_frame_call(&call);
                                assert!(e.invoke_frame_call(&call).is_err());
                                let failed = result.is_err();
                                e.store_frame_call_result(call, result)?;
                                let active = e.runtime.driver.as_ref().unwrap().frames[&frame]
                                    .call_execution
                                    .as_ref()
                                    .unwrap();
                                assert!(active.phase == CallPhase::Returned);
                                assert!(active.arguments.is_empty());
                                let mut roots = vec![];
                                active.gc_roots(&mut roots);
                                assert!(failed || roots.len() <= 1);
                                e.collect_garbage(&[])?;
                                for value in roots {
                                    e.runtime.heap.validate(value).unwrap();
                                }
                                let delivered = e.finish_frame_call(frame);
                                assert!(e.runtime.driver.as_ref().unwrap().frames[&frame]
                                    .call_execution
                                    .is_none());
                                assert!(e.finish_frame_call(frame).is_err());
                                e.collect_garbage(&[])?;
                                delivered
                            }
                        }
                    } else {
                        e.invoke_opaque_with_effects(service.invocation())
                            .and_then(|r| {
                                if let Some(fault) = r.fault {
                                    Err(fault)
                                } else {
                                    Ok(r.outputs)
                                }
                            })
                    };
                    e.complete_instruction_service(*service, report(result))?;
                }
            }
        }
        match e.finish_activation(frame)? {
            Completion::Returned(values) => Ok(values),
            Completion::Tail {
                callable,
                arguments,
            } => e.invoke(callable, &arguments, 0),
        }
    }

    fn bind(e: &mut Env<'_, '_>, name: &[u8], f: NativeCallback<ConcreteEnvironment>) {
        let function = e.register_native(f).unwrap();
        let key = e.runtime.heap.intern(name).unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, function)
            .unwrap();
    }
    #[test]
    fn calls_retain_waiting_inputs_and_results_but_release_running_guest_copies() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            bind(&mut e, b"weak_table", weak);
            bind(&mut e, b"install", install);
            bind(&mut e, b"collect", collect);
            e.inner
                .set_register(COUNTER, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            let driver = e.register_native(stepped).unwrap();
            let returned = e.run(driver, &[root], RunConfig::default()).unwrap();
            assert_eq!(returned.len(), 1);
            assert_eq!(returned[0] >> 64, 5);
            assert_eq!(e.inner.read_register(COUNTER).unwrap().low_u64(), 2);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
        }
    }
    #[test]
    fn call_errors_survive_deferred_delivery_and_consume_pending_call_state() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            bind(&mut e, b"weak_table", weak);
            bind(&mut e, b"install", fail);
            let driver = e.register_native(stepped).unwrap();
            let error = e.run(driver, &[root], RunConfig::default()).unwrap_err();
            let value = e.raised_value(&error).unwrap().unwrap();
            assert_eq!(value >> 64, 5);
            e.runtime.heap.validate(value).unwrap();
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
            assert!(e
                .runtime
                .last_failure
                .as_ref()
                .unwrap()
                .frames
                .iter()
                .any(|f| f.execution.is_some()));
        }
    }

    #[test]
    fn refusing_result_store_keeps_the_committed_prefix_visible_to_collection() {
        use crate::reference::{FaultInjectingEnvironment, NthMemoryFault};
        type FaultEnv<'a, 'b> =
            RuntimeEnvironment<'a, 'b, FaultInjectingEnvironment<ConcreteEnvironment>>;
        fn partial(e: &mut FaultEnv<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
            let frame = e.runtime.driver.as_ref().unwrap().config.frame_base;
            let prototype = e.runtime.closure_prototype(args[0]).unwrap();
            e.start_activation(frame, args[0], prototype, &[], 0)?;
            e.runtime
                .driver
                .as_mut()
                .unwrap()
                .frames
                .get_mut(&frame)
                .unwrap()
                .gc_top = 0;
            let first = e.runtime.heap.new_table().unwrap();
            let second = e.runtime.heap.new_table().unwrap();
            assert!(matches!(
                e.deliver(frame, prototype, frame, 2, &[first, second]),
                Err(EnvironmentError::ArchitecturalMemoryFault { .. })
            ));
            assert!(e.inner.injected());
            assert_eq!(e.runtime.driver.as_ref().unwrap().frames[&frame].gc_top, 1);
            e.collect_garbage(&[])?;
            e.runtime.heap.validate(first).unwrap();
            assert!(e.runtime.heap.validate(second).is_err());
            assert_eq!(e.read_slot(frame)?, first);
            assert_eq!(e.read_slot(frame + 16)?, 0);
            // This host callback handled the memory refusal and explicitly
            // releases the test activation, retaining its committed result.
            e.runtime.unbind_activation(frame).unwrap();
            e.runtime
                .driver
                .as_mut()
                .unwrap()
                .frames
                .remove(&frame)
                .unwrap();
            Ok(vec![first])
        }
        let module = crate::lua::LuaModule::parse(include_bytes!(
            "../../../../tests/lua/fixtures/numbers54.luac"
        ))
        .unwrap();
        let writes = usize::from(module.prototypes()[module.root_index()].max_stack_size);
        let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
        let root = runtime.load_root().unwrap();
        let inner = FaultInjectingEnvironment::new(
            ConcreteEnvironment::new(),
            NthMemoryFault::stores(
                std::num::NonZeroUsize::new(writes + 2).unwrap(),
                architectura_core::FaultKind::software("CALL_RESULT_STORE"),
            ),
        );
        let mut e = RuntimeEnvironment::new(inner, runtime);
        let callback = e.register_native(partial).unwrap();
        let results = e.run(callback, &[root], RunConfig::default()).unwrap();
        assert_eq!(results.len(), 1);
        e.runtime.heap.validate(results[0]).unwrap();
        assert!(e.runtime.activations.is_empty());
    }
}
