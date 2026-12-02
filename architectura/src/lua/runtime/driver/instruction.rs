//! Owned ASEM execution state at the driver's service handoff boundary.
use super::*;
use crate::reference::{
    OpaqueResult, ReferenceEmitter, ReferenceEmitterConfig, ReferenceEmitterState,
    ReferenceExecution, ReferenceValue,
};
use architectura_core::{
    vm::{CursorStep, ProgramCursor},
    BinaryMode, InsnView, IrEmitter, LiftCtx, ModeProfile, NoState, OpaqueExecutionId,
    OpaqueIntrinsic, ResourceLimits,
};

/// Unique owned handoff for an admitted invocation. It is consumed on
/// completion; starting it and completing it never re-admit the instruction.
pub(super) struct ServiceRequest {
    frame: u64,
    execution: OpaqueExecutionId,
    descriptor: OpaqueIntrinsic,
    arguments: Vec<BitVector>,
}
impl ServiceRequest {
    pub(super) fn invocation(&self) -> OpaqueInvocation<'_> {
        OpaqueInvocation {
            execution: self.execution,
            descriptor: &self.descriptor,
            arguments: &self.arguments,
        }
    }
}

pub(super) enum InstructionStep {
    Service(Box<ServiceRequest>),
    Complete(Box<ReferenceExecution>),
}

pub(super) struct InstructionContinuation {
    cursor: ProgramCursor<ReferenceValue>,
    emitter: ReferenceEmitterState,
    service_started: bool,
    service_error_roots: Vec<u128>,
}
impl InstructionContinuation {
    pub(super) fn awaiting_service(&self) -> bool {
        self.emitter.pending_opaque().is_some()
    }

    pub(super) fn gc_roots(&self, heap: &LuaHeap, roots: &mut Vec<u128>) {
        let mut add = |v: &BitVector| {
            if v.bits() == 128 {
                let raw = u128::from(v.low_u64()) | u128::from(v.limbs()[1]) << 64;
                if heap.validate(raw).is_ok() {
                    roots.push(raw);
                }
            }
        };
        for value in self
            .cursor
            .live_values()
            .filter_map(ReferenceValue::as_bitvector)
        {
            add(value);
        }
        // Once dispatch starts, invocation/service continuations own their
        // input lifetimes. Retaining immutable call inputs for the whole callee
        // would defeat weak collection when guest parameters are overwritten.
        if !self.service_started
            && let Some(request) = self.emitter.pending_opaque()
        {
            for value in request.arguments {
                add(value);
            }
        }
        roots.extend(
            self.service_error_roots
                .iter()
                .copied()
                .filter(|&v| heap.validate(v).is_ok()),
        );
    }
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub(super) fn advance_instruction(
        &mut self,
        frame: u64,
        version: flua::Version,
        insn: &crate::lua::LuaInsn,
    ) -> InstructionStep {
        let pending = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap()
            .instruction_execution
            .take();
        let (mut cursor, mut emitter, service_error_roots) = if let Some(pending) = pending {
            let InstructionContinuation {
                cursor,
                emitter,
                service_started,
                service_error_roots,
            } = *pending;
            debug_assert!(!service_started && emitter.pending_opaque().is_none());
            (cursor, emitter.resume(self), service_error_roots)
        } else {
            let profile_insn = if self.luajit_dualnum && version.is_luajit() {
                let prototype = self.runtime.driver.as_ref().unwrap().frames[&frame].prototype;
                crate::lua::scalar::dualnum_runtime_insn(insn, self.runtime.module, prototype)
            } else {
                None
            };
            let special_insn = if insn.opcode() == flua::Code::LjItern
                && self.runtime.driver.as_ref().unwrap().frames[&frame]
                    .jit_iter_cursors
                    .contains_key(&insn.address())
            {
                let active = &self.runtime.driver.as_ref().unwrap().frames[&frame];
                let loop_insn = active
                    .activation
                    .function
                    .instruction_at(insn.next_address());
                let loop_insn = loop_insn.expect("verified ITERN has an ITERL pair");
                let base = insn.instruction().a().unwrap();
                let mut specialized = insn.clone();
                specialized.set_route(
                    crate::lua::LuaRoute::Frame(crate::lua::calls::CallRoute::IteratorJitSpecial),
                    crate::lua::calls::SpecialIterator {
                        prototype: active.prototype,
                        pc: insn.address(),
                        state: base - 2,
                        key: base,
                        value: base + 1,
                        body: loop_insn.branch_target().unwrap(),
                        exit: loop_insn.next_address(),
                    }
                    .operands(),
                );
                Some(specialized)
            } else {
                None
            };
            let insn = special_insn
                .as_ref()
                .or(profile_insn.as_ref())
                .unwrap_or(insn);
            let mut emitter = ReferenceEmitter::new(self, ReferenceEmitterConfig::default());
            let cursor = crate::lua::lift_cursor(
                &mut LiftCtx {
                    emitter: &mut emitter,
                    arch: &crate::lua::LUA_MANIFEST,
                    mode: crate::lua::mode_for_version(version),
                    profile: ModeProfile::flat(64),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut NoState,
                },
                insn,
                &ResourceLimits::STANDARD,
            );
            let cursor = match cursor {
                Ok(cursor) => cursor,
                Err(error) => {
                    return InstructionStep::Complete(Box::new(emitter.finish_vm(Err(error))))
                }
            };
            (cursor, emitter, vec![])
        };
        loop {
            match cursor.advance(&mut emitter, None, &mut NoState) {
                Ok(CursorStep::Complete(control)) => {
                    return InstructionStep::Complete(Box::new(emitter.finish_vm(Ok(control))))
                }
                Err(error) => {
                    return InstructionStep::Complete(Box::new(emitter.finish_vm(Err(error))))
                }
                Ok(CursorStep::Opaque(request)) => {
                    if !emitter.prepare_opaque(&request.descriptor, &request.arguments) {
                        let outputs =
                            emitter.opaque_intrinsic(request.descriptor, &request.arguments);
                        if let Err(error) = cursor.supply_opaque(outputs.into_vec()) {
                            return InstructionStep::Complete(Box::new(
                                emitter.finish_vm(Err(error)),
                            ));
                        }
                        continue;
                    }
                    let state = emitter.suspend();
                    let invocation = state.pending_opaque().expect("service was admitted");
                    let request = ServiceRequest {
                        frame,
                        execution: invocation.execution,
                        descriptor: invocation.descriptor.clone(),
                        arguments: invocation.arguments.to_vec(),
                    };
                    self.runtime
                        .driver
                        .as_mut()
                        .unwrap()
                        .frames
                        .get_mut(&frame)
                        .unwrap()
                        .instruction_execution = Some(Box::new(InstructionContinuation {
                        cursor,
                        emitter: state,
                        service_started: false,
                        service_error_roots,
                    }));
                    return InstructionStep::Service(Box::new(request));
                }
            }
        }
    }

    /// Transfer input ownership from the waiting request to service dispatch.
    /// Call immediately before executing any service body, including reentry.
    pub(super) fn begin_instruction_service(
        &mut self,
        request: &ServiceRequest,
    ) -> Result<(), EnvironmentError> {
        let pending = self
            .runtime
            .driver
            .as_mut()
            .and_then(|d| d.frames.get_mut(&request.frame))
            .and_then(|f| f.instruction_execution.as_mut());
        let Some(pending) = pending else {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        };
        if pending.service_started
            || pending
                .emitter
                .pending_opaque()
                .is_none_or(|p| p.execution != request.execution)
        {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        pending.service_started = true;
        Ok(())
    }

    pub(super) fn complete_instruction_service(
        &mut self,
        request: ServiceRequest,
        report: Result<OpaqueResult, EnvironmentError>,
    ) -> Result<(), EnvironmentError> {
        let pending = self
            .runtime
            .driver
            .as_ref()
            .and_then(|d| d.frames.get(&request.frame))
            .and_then(|f| f.instruction_execution.as_ref());
        if pending.is_none_or(|p| {
            !p.service_started
                || p.emitter
                    .pending_opaque()
                    .is_none_or(|i| i.execution != request.execution)
        }) {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        let pending = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&request.frame)
            .unwrap()
            .instruction_execution
            .take()
            .unwrap();
        let InstructionContinuation {
            mut cursor,
            emitter,
            mut service_error_roots,
            ..
        } = *pending;
        let fault = match &report {
            Ok(report) => report.fault.as_ref(),
            Err(error) => Some(error),
        };
        if let Some(error) = fault {
            super::super::gc::error_roots(error, &mut service_error_roots);
        }
        let mut emitter = emitter.resume(self);
        let outputs = emitter.complete_opaque(request.execution, report);
        cursor
            .supply_opaque(outputs.into_vec())
            .expect("admitted descriptor outputs match verified cursor destinations");
        let state = emitter.suspend();
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&request.frame)
            .unwrap()
            .instruction_execution = Some(Box::new(InstructionContinuation {
            cursor,
            emitter: state,
            service_started: false,
            service_error_roots,
        }));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{ConcreteEnvironment, ExecutionEvent, RegisterEnvironment};
    use architectura_core::RegisterDesc;

    const GUESTS: &[&[u8]] = &[
        include_bytes!("../../../../tests/lua/fixtures/gc51.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc52.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc53.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc54.luac"),
        include_bytes!("../../../../tests/lua/fixtures/gc-luajit.luac"),
    ];
    const CHECKS: RegisterDesc = RegisterDesc::physical(100, 255, 64);
    type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;

    fn pending(e: &Env<'_, '_>) -> Vec<(u64, architectura_core::OpaqueExecutionId)> {
        let frames = &e.runtime.driver.as_ref().unwrap().frames;
        assert!(!frames.is_empty());
        frames
            .iter()
            .map(|(&address, frame)| {
                let instruction = frame
                    .instruction_execution
                    .as_ref()
                    .expect("a reentered caller owns its unfinished instruction");
                let request = instruction
                    .emitter
                    .pending_opaque()
                    .expect("the service was admitted");
                assert!(
                    frame.call_execution.is_some(),
                    "the caller owns result-delivery state during reentry"
                );
                assert!(matches!(
                    request.descriptor.identity.name.as_str(),
                    "lua.runtime.call" | "lua.runtime.tailcall"
                ));
                assert!(frame.instruction.is_some());
                assert!(frame.origin.is_some());
                (address, request.execution)
            })
            .collect()
    }
    fn echo(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        pending(e);
        Ok(args.to_vec())
    }
    fn observe(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let before = pending(e);
        let callback = e.register_native(echo).unwrap();
        let values = e.call_function(callback, args)?;
        assert_eq!(values, args);
        assert_eq!(pending(e), before);
        e.collect_garbage(&values)?;
        assert_eq!(pending(e), before);
        let count = e.inner.read_register(CHECKS)?.low_u64();
        e.inner.write_register(
            CHECKS,
            &BitVector::from_u64(count + 1, 64).unwrap(),
            RegisterWritePolicy::Default,
        )?;
        Ok(vec![])
    }
    fn fail(e: &mut Env<'_, '_>, _: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        pending(e);
        Err(e.raise(crate::lua::TRUE_VALUE))
    }
    fn bind(e: &mut Env<'_, '_>, callback: NativeCallback<ConcreteEnvironment>) {
        let function = e.register_native(callback).unwrap();
        let key = e.runtime.heap.intern(b"collect").unwrap();
        e.runtime
            .heap
            .raw_set(e.runtime.globals(), key, function)
            .unwrap();
    }

    #[test]
    fn runtime_parks_instruction_state_across_callback_reentry_and_collection() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            bind(&mut e, observe);
            let values = [
                crate::lua::TRUE_VALUE,
                crate::lua::INTEGER_TAG | 19,
                crate::lua::FALSE_VALUE,
            ];
            assert_eq!(e.run(root, &values, RunConfig::default()).unwrap(), values);
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 2);
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
        }
    }

    #[test]
    fn failed_services_retain_the_instruction_trace_and_release_the_continuation() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let root = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            bind(&mut e, fail);
            let error = e
                .run(root, &[crate::lua::TRUE_VALUE], RunConfig::default())
                .unwrap_err();
            assert_eq!(
                e.raised_value(&error).unwrap(),
                Some(crate::lua::TRUE_VALUE)
            );
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
            let failure = e.runtime.last_failure.as_ref().unwrap();
            let execution = failure
                .frames
                .iter()
                .find_map(|frame| frame.execution.as_ref())
                .unwrap();
            assert_eq!(execution.outcome.events.iter().filter(|event| matches!(event,
                ExecutionEvent::Opaque { descriptor, fault: Some(EnvironmentError::ArchitecturalValueFault { .. }), .. }
                if descriptor.identity.name == "lua.runtime.call" || descriptor.identity.name == "lua.runtime.tailcall"
            )).count(), 1);
            assert_eq!(execution.outcome.stats.opaque_invocations, 1);
            // A fresh run must not inherit a pending service or consume the old
            // report a second time.
            e.inner
                .set_register(CHECKS, BitVector::from_u64(0, 64).unwrap())
                .unwrap();
            bind(&mut e, observe);
            assert_eq!(
                e.run(root, &[crate::lua::TRUE_VALUE], RunConfig::default())
                    .unwrap(),
                [crate::lua::TRUE_VALUE, 0, 0]
            );
            assert_eq!(e.inner.read_register(CHECKS).unwrap().low_u64(), 2);
        }
    }
}
