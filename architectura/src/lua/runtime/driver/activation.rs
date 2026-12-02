//! Explicit activation steps and owned terminal/error state.
use super::instruction::{InstructionStep, ServiceRequest};
use super::*;
use crate::reference::{ReferenceCompletion, ReferenceExecution};
use architectura_core::{ControlDestination, ControlGuard, ControlTarget, InsnView};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActivationPhase {
    Preparing,
    Ready,
    Executing,
    Complete,
    Finishing,
}

pub(super) enum ActivationStep {
    Continue,
    Service(Box<ServiceRequest>),
    Complete,
}

enum ActivationWork {
    Continue,
    Service(Box<ServiceRequest>),
    Complete(Completion),
}

/// A function's control cursor and terminal state. It lives on the activation,
/// not in the Rust loop that drives instruction-boundary stepping.
/// Non-call service and protected/cleanup control remain synchronous.
pub(super) struct ActivationContinuation {
    pub(super) function: Arc<LuaFunction>,
    pc: u64,
    phase: ActivationPhase,
    saved_site: Option<ErrorSite>,
    failed_execution: Option<Box<ReferenceExecution>>,
    result: Option<Result<Completion, EnvironmentError>>,
}

impl ActivationContinuation {
    fn new(function: Arc<LuaFunction>, saved_site: Option<ErrorSite>) -> Self {
        Self {
            pc: function.code_base(),
            function,
            phase: ActivationPhase::Preparing,
            saved_site,
            failed_execution: None,
            result: None,
        }
    }

    pub(super) fn gc_roots(&self, roots: &mut Vec<u128>) {
        if let Some(result) = &self.result {
            match result {
                Ok(completion) => completion.gc_roots(roots),
                Err(error) => super::super::gc::error_roots(error, roots),
            }
        }
        if let Some(execution) = &self.failed_execution {
            super::super::gc::execution_error_roots(execution, roots);
        }
    }
}

impl Completion {
    pub(super) fn gc_roots(&self, roots: &mut Vec<u128>) {
        match self {
            Self::Returned(values) => roots.extend(values.iter().copied()),
            Self::Tail {
                callable,
                arguments,
            } => {
                roots.push(*callable);
                roots.extend(arguments.iter().copied());
            }
        }
    }
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    /// Admit and initialize a frame once. Setup failures become its owned
    /// terminal result so finish_activation follows the same cleanup path.
    pub(super) fn start_activation(
        &mut self,
        frame: u64,
        closure: u128,
        prototype: usize,
        arguments: &[u128],
        link: u64,
    ) -> Result<(), EnvironmentError> {
        let f = self.function(prototype)?;
        let p = &self.runtime.module.prototypes()[prototype];
        let fixed = usize::from(p.num_params);
        let size = usize::from(p.max_stack_size);
        let vararg = p.is_vararg;
        let version = self.runtime.module.header().version;
        let initial_top = if version == flua::Version::Lua54 {
            arguments.len().max(fixed)
        } else {
            size
        };
        self.runtime
            .bind_activation(frame, closure)
            .map_err(|e| self.object_error(e))?;
        let saved_site = self.runtime.driver.as_ref().unwrap().error_site;
        self.runtime.driver.as_mut().unwrap().frames.insert(
            frame,
            Frame {
                prototype,
                callable: closure,
                instruction: None,
                origin: None,
                visible: true,
                initialized: std::collections::BTreeSet::new(),
                gc_top: if version == flua::Version::Lua54 && !vararg {
                    size.max(initial_top)
                } else {
                    size
                },
                top: initial_top,
                varargs: if vararg {
                    arguments.get(fixed..).unwrap_or(&[]).to_vec()
                } else {
                    vec![]
                },
                prepared: version != flua::Version::Lua54 || !vararg,
                completion: None,
                instruction_execution: None,
                activation: ActivationContinuation::new(f, saved_site),
                call_execution: None,
                jit_iter_cursors: BTreeMap::new(),
            },
        );
        let setup = (|| {
            if version == flua::Version::Lua54
                && !vararg
                && arguments.len()
                    > self
                        .runtime
                        .driver
                        .as_ref()
                        .unwrap()
                        .config
                        .values_per_frame
            {
                return Err(self.object_error(RuntimeError::ValueLimit));
            }
            self.register(LUA_FRAME, frame)?;
            self.register(LUA_LINK, link)?;
            let initial_slots = if version == flua::Version::Lua54 && !vararg {
                size.max(arguments.len())
            } else {
                size
            };
            for i in 0..initial_slots {
                self.write_slot(
                    frame + i as u64 * 16,
                    if i < fixed || version == flua::Version::Lua54 && !vararg {
                        arguments.get(i).copied().unwrap_or(0)
                    } else {
                        0
                    },
                )?;
            }
            if version == flua::Version::Lua51 {
                let flags = self.runtime.module.bytes()[self.runtime.module.prototypes()
                    [prototype]
                    .code_offset()
                    - self.runtime.module.header().int_size as usize
                    - 2];
                if flags & 4 != 0 {
                    if flags & 1 == 0 || fixed >= size {
                        return Err(self.object_error(RuntimeError::InvalidFrameState));
                    }
                    let table = self
                        .runtime
                        .heap
                        .new_table()
                        .map_err(|e| self.object_error(e))?;
                    let extras = arguments.get(fixed..).unwrap_or(&[]);
                    let number_bits = u16::from(self.runtime.module.header().number_size) * 8;
                    for (i, &v) in extras.iter().enumerate() {
                        let index = i64::try_from(i + 1).map_err(|_| {
                            EnvironmentError::unsupported(
                                "Lua 5.1 varargs",
                                "argument index exceeds target numeric range",
                            )
                        })?;
                        let key = self.integer_to_float(index, number_bits, "Lua 5.1 varargs")?;
                        self.runtime
                            .heap
                            .raw_set(table, crate::lua::FLOAT_TAG | u128::from(key.to_bits()), v)
                            .map_err(|e| self.object_error(e))?;
                    }
                    let key = self
                        .runtime
                        .heap
                        .intern(b"n")
                        .map_err(|e| self.object_error(e))?;
                    let count = i64::try_from(extras.len()).map_err(|_| {
                        EnvironmentError::unsupported(
                            "Lua 5.1 varargs",
                            "argument count exceeds target numeric range",
                        )
                    })?;
                    let count = self.integer_to_float(count, number_bits, "Lua 5.1 varargs")?;
                    self.runtime
                        .heap
                        .raw_set(
                            table,
                            key,
                            crate::lua::FLOAT_TAG | u128::from(count.to_bits()),
                        )
                        .map_err(|e| self.object_error(e))?;
                    self.write_slot(frame + fixed as u64 * 16, table)?;
                }
            }
            // Guest Lua callees own their initialized parameter/vararg slots.
            // Keeping an extra immutable argument copy would defeat weak GC
            // when the callee overwrites a parameter. Host inputs stay rooted.
            let invocation = self
                .runtime
                .driver
                .as_mut()
                .unwrap()
                .invocations
                .last_mut()
                .unwrap();
            if invocation.roots.guest {
                invocation.roots.current.clear();
                invocation.roots.current.push(closure);
            }
            // Parameter/vararg setup is finished. This invocation no longer
            // needs its input copy; host ownership remains in roots.host.
            invocation.arguments.clear();
            Ok(())
        })();
        let active = &mut self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap()
            .activation;
        match setup {
            Ok(()) => active.phase = ActivationPhase::Ready,
            Err(error) => {
                active.phase = ActivationPhase::Complete;
                active.result = Some(Err(error));
            }
        }
        Ok(())
    }

    /// Advance one instruction to a service handoff or its completed control.
    /// Resumption keeps the same PC, instruction charge and emitter until its
    /// admitted services have completed and its suffix selects the next PC.
    pub(super) fn advance_activation(
        &mut self,
        frame: u64,
    ) -> Result<ActivationStep, EnvironmentError> {
        let Some(active) = self
            .runtime
            .driver
            .as_ref()
            .and_then(|d| d.frames.get(&frame))
        else {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        };
        match active.activation.phase {
            ActivationPhase::Complete => return Ok(ActivationStep::Complete),
            ActivationPhase::Ready => {}
            ActivationPhase::Executing
                if active
                    .instruction_execution
                    .as_ref()
                    .is_some_and(|i| !i.awaiting_service()) => {}
            _ => return Err(self.object_error(RuntimeError::InvalidFrameState)),
        }
        let fresh = active.activation.phase == ActivationPhase::Ready;
        let (prototype, pc, f) = (
            active.prototype,
            active.activation.pc,
            Arc::clone(&active.activation.function),
        );
        let size = usize::from(self.runtime.module.prototypes()[prototype].max_stack_size);
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap()
            .activation
            .phase = ActivationPhase::Executing;
        let result = (|| {
            let i = f.instruction_at(pc).ok_or_else(|| {
                EnvironmentError::failure("Lua control", "target is outside the active function")
            })?;
            if fresh {
                let active = self
                    .runtime
                    .driver
                    .as_mut()
                    .unwrap()
                    .frames
                    .get_mut(&frame)
                    .unwrap();
                active.instruction = Some(i.address());
                active.origin = Some(i.origin_address());
                active.gc_top = size.max(active.top);
                self.runtime.driver.as_mut().unwrap().error_site = Some(ErrorSite {
                    frame,
                    prototype,
                    origin: i.origin_address(),
                });
                if !self.runtime.driver.as_ref().unwrap().frames[&frame].prepared
                    && i.opcode() != flua::Code::Varargprep
                {
                    return Err(self.object_error(RuntimeError::InvalidFrameState));
                }
                self.step()?;
            }
            let execution = match self.advance_instruction(frame, f.version(), i) {
                InstructionStep::Complete(execution) => *execution,
                InstructionStep::Service(request) => return Ok(ActivationWork::Service(request)),
            };
            let control = match &execution.completion {
                Ok(ReferenceCompletion::Control(control)) => control,
                _ => {
                    let error = self.vm_instruction_error(&execution);
                    self.runtime
                        .driver
                        .as_mut()
                        .unwrap()
                        .frames
                        .get_mut(&frame)
                        .unwrap()
                        .activation
                        .failed_execution = Some(Box::new(execution));
                    return Err(error);
                }
            };
            if let Some(done) = self
                .runtime
                .driver
                .as_mut()
                .unwrap()
                .frames
                .get_mut(&frame)
                .unwrap()
                .completion
                .take()
            {
                return Ok(ActivationWork::Complete(done));
            }
            let next = (|| {
                let edges = control.edges().ok_or_else(|| {
                    EnvironmentError::unsupported("Lua control", "unresolved non-edge transfer")
                })?;
                let mut next = None;
                for edge in edges.successors() {
                    let taken = match edge.guard() {
                        ControlGuard::Always => true,
                        ControlGuard::When(v) => !v.is_zero(), ControlGuard::Unless(v) => v.is_zero(),
                        ControlGuard::SelectorEquals { selector, value } => selector.limbs() == value.limbs(),
                        ControlGuard::SelectorDefault { selector } => !edges.successors().iter().any(|s| matches!(s.guard(), ControlGuard::SelectorEquals { value, .. } if value.limbs() == selector.limbs())),
                        _ => return Err(EnvironmentError::unsupported("Lua control guard", "unsupported guard")),
                    };
                    if taken {
                        next = Some(match edge.destination() {
                            ControlDestination::Target(ControlTarget::Direct(pc)) => *pc,
                            ControlDestination::Target(ControlTarget::NextInstruction) => {
                                i.next_address()
                            }
                            _ => {
                                return Err(EnvironmentError::unsupported(
                                    "Lua control",
                                    "unresolved destination",
                                ))
                            }
                        });
                        break;
                    }
                }
                next.ok_or_else(|| {
                    EnvironmentError::failure("Lua control", "no successor selected")
                })
            })();
            match next {
                Ok(next) => {
                    self.runtime
                        .driver
                        .as_mut()
                        .unwrap()
                        .frames
                        .get_mut(&frame)
                        .unwrap()
                        .activation
                        .pc = next;
                    Ok(ActivationWork::Continue)
                }
                Err(error) => {
                    self.runtime
                        .driver
                        .as_mut()
                        .unwrap()
                        .frames
                        .get_mut(&frame)
                        .unwrap()
                        .activation
                        .failed_execution = Some(Box::new(execution));
                    Err(error)
                }
            }
        })();
        let active = &mut self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap()
            .activation;
        Ok(match result {
            Ok(ActivationWork::Continue) => {
                active.phase = ActivationPhase::Ready;
                ActivationStep::Continue
            }
            Ok(ActivationWork::Service(request)) => ActivationStep::Service(request),
            Ok(ActivationWork::Complete(completion)) => {
                active.phase = ActivationPhase::Complete;
                active.result = Some(Ok(completion));
                ActivationStep::Complete
            }
            Err(error) => {
                active.phase = ActivationPhase::Complete;
                active.result = Some(Err(error));
                ActivationStep::Complete
            }
        })
    }

    fn activation_error(&self, frame: u64) -> Option<EnvironmentError> {
        self.runtime.driver.as_ref().unwrap().frames[&frame]
            .activation
            .result
            .as_ref()
            .expect("terminal activation has a result")
            .as_ref()
            .err()
            .cloned()
    }

    fn replace_activation_error(&mut self, frame: u64, error: EnvironmentError) {
        self.runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap()
            .activation
            .result = Some(Err(error));
    }

    /// Consume a terminal activation exactly once. Its result and failing trace
    /// stay owned/visible to GC while handlers and scope closers reenter Lua.
    pub(super) fn finish_activation(&mut self, frame: u64) -> Result<Completion, EnvironmentError> {
        let active = self
            .runtime
            .driver
            .as_mut()
            .and_then(|d| d.frames.get_mut(&frame));
        let Some(active) = active else {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        };
        if active.activation.phase != ActivationPhase::Complete {
            return Err(self.object_error(RuntimeError::InvalidFrameState));
        }
        active.activation.phase = ActivationPhase::Finishing;
        let prototype = active.prototype;
        if let Some(error) = self.activation_error(frame) {
            let error = self.intercept_raised(error);
            self.replace_activation_error(frame, error);
        }
        let mut scope_cleanup = None;
        if self.runtime.has_close_slots(frame)
            && let Some(error) = self.activation_error(frame)
            && self.raised_value(&error).is_ok_and(|v| v.is_some())
            && !self.protected_cleanup_failed(&error)
        {
            let site = self.runtime.driver.as_mut().unwrap().error_site.take();
            let unwound = self.unwind_scope(frame, prototype, error);
            self.runtime.driver.as_mut().unwrap().error_site = site;
            match unwound {
                Ok(error) => self.replace_activation_error(frame, error),
                Err(error) => scope_cleanup = Some(error),
            }
        }
        let failed = self.activation_error(frame).is_some();
        let cleanup = if let Some(error) = scope_cleanup {
            Err(error)
        } else if failed {
            self.close_upvalues(frame, prototype, 0)
        } else {
            Ok(())
        };
        let unbind = if cleanup.is_ok() && failed && self.runtime.has_close_slots(frame) {
            // Preserve a refused TBC binding for explicit bounded recovery.
            Ok(())
        } else if cleanup.is_ok() {
            self.runtime
                .unbind_activation(frame)
                .map_err(|e| self.object_error(e))
        } else {
            cleanup
        };
        let mut active = self
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .remove(&frame)
            .unwrap();
        let result = active
            .activation
            .result
            .take()
            .expect("terminal activation has a result");
        let mut cleanup_errors: Vec<_> = unbind.as_ref().err().cloned().into_iter().collect();
        if unbind.is_err() {
            match self.close_upvalues(frame, prototype, 0) {
                Ok(()) => {
                    if let Err(error) = self.runtime.unbind_activation(frame) {
                        cleanup_errors.push(self.object_error(error));
                    }
                }
                Err(error) => cleanup_errors.push(error),
            }
        }
        if result.is_err() || unbind.is_err() {
            self.record_failure(RunFailureFrame {
                frame,
                callable: active.callable,
                prototype: Some(prototype),
                phase: if active.instruction.is_some() {
                    RunFailurePhase::Instruction
                } else {
                    RunFailurePhase::Setup
                },
                instruction: active.instruction,
                origin: active.origin,
                error: result
                    .as_ref()
                    .err()
                    .or_else(|| unbind.as_ref().err())
                    .unwrap()
                    .clone(),
                cleanup_errors,
                execution: active.activation.failed_execution,
            });
        }
        self.runtime.driver.as_mut().unwrap().error_site = active.activation.saved_site;
        unbind?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::ConcreteEnvironment;
    use crate::reference::OpaqueEnvironment;

    type Env<'a, 'b> = RuntimeEnvironment<'a, 'b, ConcreteEnvironment>;
    const GUESTS: &[&[u8]] = &[
        include_bytes!("../../../../tests/lua/fixtures/numbers51.luac"),
        include_bytes!("../../../../tests/lua/fixtures/numbers52.luac"),
        include_bytes!("../../../../tests/lua/fixtures/numbers53.luac"),
        include_bytes!("../../../../tests/lua/fixtures/numbers54.luac"),
        include_bytes!("../../../../tests/lua/fixtures/numbers-luajit.luac"),
    ];

    fn start(e: &mut Env<'_, '_>, closure: u128) -> Result<u64, EnvironmentError> {
        let frame = e.runtime.driver.as_ref().unwrap().config.frame_base;
        let prototype = e.runtime.closure_prototype(closure).unwrap();
        e.start_activation(frame, closure, prototype, &[], 77)?;
        assert_eq!(
            e.runtime.driver.as_ref().unwrap().frames[&frame]
                .activation
                .pc,
            e.runtime.driver.as_ref().unwrap().frames[&frame]
                .activation
                .function
                .code_base()
        );
        Ok(frame)
    }
    fn instruction_step(
        e: &mut Env<'_, '_>,
        frame: u64,
    ) -> Result<ActivationStep, EnvironmentError> {
        loop {
            match e.advance_activation(frame)? {
                ActivationStep::Service(request) => {
                    let charged = e.runtime.driver.as_ref().unwrap().stats.instructions;
                    assert!(e.advance_activation(frame).is_err());
                    e.collect_garbage(&[])?;
                    e.begin_instruction_service(&request)?;
                    assert!(e.begin_instruction_service(&request).is_err());
                    let report = e.invoke_opaque_with_effects(request.invocation());
                    e.complete_instruction_service(*request, report)?;
                    e.collect_garbage(&[])?;
                    assert_eq!(
                        e.runtime.driver.as_ref().unwrap().stats.instructions,
                        charged
                    );
                }
                step => return Ok(step),
            }
        }
    }
    fn stepped(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let frame = start(e, args[0])?;
        let mut count = 0;
        loop {
            let before = e.runtime.driver.as_ref().unwrap().stats.instructions;
            let step = instruction_step(e, frame)?;
            count += 1;
            assert!(
                count < 100,
                "each instruction advances the owned control cursor"
            );
            assert_eq!(
                e.runtime.driver.as_ref().unwrap().stats.instructions,
                before + 1
            );
            let active = &e.runtime.driver.as_ref().unwrap().frames[&frame];
            assert!(active.instruction.is_some());
            assert!(active.origin.is_some());
            assert!(active.instruction_execution.is_none());
            match step {
                ActivationStep::Continue => {
                    assert!(active.activation.phase == ActivationPhase::Ready);
                    assert!(active.activation.result.is_none());
                    assert!(active
                        .activation
                        .function
                        .instruction_at(active.activation.pc)
                        .is_some());
                    // The Rust invocation of advance_activation has ended.
                    // Collect and reenter it using only the owned frame state.
                    e.collect_garbage(&[])?;
                }
                ActivationStep::Complete => break,
                ActivationStep::Service(_) => {
                    unreachable!("instruction_step completes service handoffs")
                }
            }
        }
        let active = e
            .runtime
            .driver
            .as_mut()
            .unwrap()
            .frames
            .get_mut(&frame)
            .unwrap();
        let Some(Ok(Completion::Returned(values))) = &active.activation.result else {
            panic!("return values are retained in the completed activation")
        };
        let expected = values.clone();
        assert_eq!(expected.len(), 9);
        assert!(active.completion.is_none());
        // Remove ordinary stack ownership so only the terminal result keeps its
        // object values alive before the finalizer consumes the activation.
        active.gc_top = 0;
        e.collect_garbage(&[])?;
        assert_eq!(e.runtime.heap.string(expected[7]).unwrap(), b"short");
        assert!(e.runtime.heap.string(expected[8]).unwrap().len() > 255);
        let instructions = e.runtime.driver.as_ref().unwrap().stats.instructions;
        assert!(matches!(
            e.advance_activation(frame)?,
            ActivationStep::Complete
        ));
        assert_eq!(
            e.runtime.driver.as_ref().unwrap().stats.instructions,
            instructions
        );
        let Completion::Returned(values) = e.finish_activation(frame)? else {
            panic!("expected return")
        };
        assert_eq!(values, expected);
        assert!(!e
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .frames
            .contains_key(&frame));
        assert!(!e.runtime.activations.contains_key(&frame));
        assert!(e.finish_activation(frame).is_err());
        Ok(values)
    }

    #[test]
    fn activation_steps_retain_pc_and_return_roots_between_driver_calls() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let closure = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callable = e.register_native(stepped).unwrap();
            let values = e.run(callable, &[closure], RunConfig::default()).unwrap();
            assert_eq!(
                &values[..3],
                &[0, crate::lua::FALSE_VALUE, crate::lua::TRUE_VALUE]
            );
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
        }
    }

    fn limited(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let frame = start(e, args[0])?;
        while let ActivationStep::Continue = instruction_step(e, frame)? {
            e.collect_garbage(&[])?;
        }
        let active = &e.runtime.driver.as_ref().unwrap().frames[&frame];
        assert!(matches!(active.activation.result, Some(Err(_))));
        assert!(active.activation.failed_execution.is_none());
        assert!(active.instruction.is_some());
        assert_eq!(e.runtime.driver.as_ref().unwrap().stats.instructions, 3);
        e.finish_activation(frame)
            .map(|_| unreachable!("the instruction limit must terminate the activation"))
    }

    #[test]
    fn activation_steps_share_the_instruction_budget_and_finalize_failures_once() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let closure = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callable = e.register_native(limited).unwrap();
            assert!(e
                .run(
                    callable,
                    &[closure],
                    RunConfig {
                        instructions: 3,
                        ..RunConfig::default()
                    }
                )
                .is_err());
            assert_eq!(e.runtime.last_error, Some(RuntimeError::InstructionLimit));
            let failed = e
                .runtime
                .last_failure
                .as_ref()
                .unwrap()
                .frames
                .iter()
                .find(|f| f.prototype == Some(module.root_index()))
                .unwrap();
            assert_eq!(failed.phase, RunFailurePhase::Instruction);
            assert!(failed.origin.is_some());
            assert!(failed.execution.is_none());
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
        }
    }

    fn failed_service(e: &mut Env<'_, '_>, args: &[u128]) -> Result<Vec<u128>, EnvironmentError> {
        let frame = start(e, args[0])?;
        let request = loop {
            match e.advance_activation(frame)? {
                ActivationStep::Continue => {}
                ActivationStep::Service(request) => break request,
                ActivationStep::Complete => panic!("numeric fixture must load string constants"),
            }
        };
        e.collect_garbage(&[])?;
        e.begin_instruction_service(&request)?;
        let value = e.runtime.heap.new_table().unwrap();
        let fault = e.raise(value);
        e.complete_instruction_service(
            *request,
            Ok(crate::reference::OpaqueResult {
                outputs: vec![],
                effects: None,
                fault: Some(fault),
            }),
        )?;
        // Only the completed service's retained error payload owns this fresh
        // table: no guest/native slot or handler has received it yet.
        e.collect_garbage(&[])?;
        e.runtime.heap.validate(value).unwrap();
        assert!(matches!(
            e.advance_activation(frame)?,
            ActivationStep::Complete
        ));
        let error = match e.finish_activation(frame) {
            Err(error) => error,
            Ok(_) => panic!("expected guest fault"),
        };
        assert_eq!(e.raised_value(&error).unwrap(), Some(value));
        Err(error)
    }

    #[test]
    fn completed_service_errors_remain_rooted_before_instruction_resumption() {
        for &bytes in GUESTS {
            let module = crate::lua::LuaModule::parse(bytes).unwrap();
            let mut runtime = LuaRuntime::new(&module, HeapLimits::default()).unwrap();
            let closure = runtime.load_root().unwrap();
            let mut e = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
            let callable = e.register_native(failed_service).unwrap();
            let error = e
                .run(callable, &[closure], RunConfig::default())
                .unwrap_err();
            let value = e.raised_value(&error).unwrap().unwrap();
            assert_eq!(value >> 64, 5);
            e.runtime.heap.validate(value).unwrap();
            assert!(e.runtime.driver.is_none());
            assert!(e.runtime.activations.is_empty());
        }
    }
}
