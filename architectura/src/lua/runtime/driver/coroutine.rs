//! Guest coroutine scheduling over owned, disjoint lifted run drivers.
use super::*;

const COROUTINE_QUANTUM: u64 = 1024;

fn thread_argument<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<u128, EnvironmentError> {
    let value = args.first().copied().unwrap_or(0);
    e.runtime
        .heap
        .thread(value)
        .map_err(|_| e.vm_fail(RuntimeError::TypeError, b"thread expected"))?;
    Ok(value)
}

fn create<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let entry = args.first().copied().unwrap_or(0);
    e.runtime
        .heap
        .validate(entry)
        .map_err(|error| e.object_error(error))?;
    if !matches!(entry >> 64, 6 | 7) {
        return Err(e.vm_fail(RuntimeError::TypeError, b"function expected"));
    }
    let mut config = e
        .runtime
        .driver
        .as_ref()
        .map(|driver| driver.config)
        .unwrap_or_default();
    let span = u64::try_from(config.values_per_frame)
        .ok()
        .and_then(|slots| slots.checked_mul(16))
        .and_then(|stride| stride.checked_mul(config.call_depth as u64))
        .ok_or_else(|| e.object_error(RuntimeError::AddressOverflow))?;
    let mut base = e.runtime.next_thread_frame;
    for driver in e
        .runtime
        .driver
        .iter()
        .chain(e.runtime.parked_runs.values().map(|parked| &parked.driver))
    {
        let occupied = driver.config;
        let end = occupied.frame_base.saturating_add(
            (occupied.values_per_frame as u64)
                .saturating_mul(16)
                .saturating_mul(occupied.call_depth as u64),
        );
        base = base.max(end);
    }
    let next = base
        .checked_add(span)
        .ok_or_else(|| e.object_error(RuntimeError::AddressOverflow))?;
    config.frame_base = base;
    let thread = e
        .runtime
        .heap
        .new_thread(entry, config)
        .map_err(|error| e.object_error(error))?;
    e.runtime.next_thread_frame = next;
    Ok(vec![thread])
}

fn resume<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let handle = thread_argument(e, args)?;
    let thread = e
        .runtime
        .heap
        .thread(handle)
        .map_err(|error| e.object_error(error))?;
    if matches!(
        thread.state,
        ThreadState::Running | ThreadState::Closing(_) | ThreadState::Dead
    ) {
        let message = if thread.state == ThreadState::Dead {
            b"cannot resume dead coroutine".as_slice()
        } else {
            b"cannot resume non-suspended coroutine".as_slice()
        };
        let message = e
            .runtime
            .heap
            .intern(message)
            .map_err(|error| e.object_error(error))?;
        return Ok(vec![FALSE_VALUE, message]);
    }
    // A second parked slot is needed if the child yields. Check the bounded
    // store before detaching the caller, leaving its native stack intact.
    if e.runtime.parked_runs.len().saturating_add(2) > e.runtime.heap.limits.objects {
        return Err(e.object_error(RuntimeError::ObjectLimit));
    }
    if e.runtime.coroutine_depth >= thread.config.call_depth {
        return Err(e.object_error(RuntimeError::CallDepthLimit));
    }
    if args.len() - 1 > thread.config.values_per_frame {
        return Err(e.object_error(RuntimeError::ValueLimit));
    }
    for &value in &args[1..] {
        e.runtime
            .heap
            .validate(value)
            .map_err(|error| e.object_error(error))?;
    }
    let parent = e.park_driver(true, None)?;
    e.runtime.coroutine_depth += 1;
    let result = (|| {
        e.runtime.current_thread = Some(handle);
        e.runtime
            .heap
            .set_thread_state(handle, ThreadState::Running)
            .map_err(|error| e.object_error(error))?;
        let mut progress = match thread.state {
            ThreadState::New => {
                e.start_run(thread.entry, &args[1..], thread.config, COROUTINE_QUANTUM)
            }
            ThreadState::Suspended(id) => e
                .select_run(id)
                .and_then(|()| e.resume_yielded(&args[1..], COROUTINE_QUANTUM)),
            _ => unreachable!(),
        };
        while matches!(progress, Ok(RunProgress::Pending)) {
            progress = e.resume_run(COROUTINE_QUANTUM);
        }
        match progress {
            Ok(RunProgress::Yielded(values)) => {
                let parked = e.park_guest_thread(handle)?;
                e.runtime
                    .heap
                    .set_thread_state(handle, ThreadState::Suspended(parked))
                    .map_err(|error| e.object_error(error))?;
                Ok(std::iter::once(TRUE_VALUE).chain(values).collect())
            }
            Ok(RunProgress::Returned(values)) => {
                e.runtime
                    .heap
                    .set_thread_state(handle, ThreadState::Dead)
                    .map_err(|error| e.object_error(error))?;
                e.runtime
                    .heap
                    .set_thread_error(handle, None)
                    .map_err(|error| e.object_error(error))?;
                Ok(std::iter::once(TRUE_VALUE).chain(values).collect())
            }
            Ok(RunProgress::Pending) => unreachable!(),
            Err(error) => {
                if e.runtime.driver.is_some() {
                    let parked = e.park_guest_thread(handle)?;
                    e.runtime
                        .heap
                        .set_thread_state(handle, ThreadState::Suspended(parked))
                        .map_err(|invalid| e.object_error(invalid))?;
                    return Err(error);
                }
                let retryable = match thread.state {
                    ThreadState::New => e.runtime.last_run.is_none(),
                    ThreadState::Suspended(id) => e.runtime.parked_runs.contains_key(&id.serial),
                    _ => false,
                };
                if retryable {
                    e.runtime
                        .heap
                        .set_thread_state(handle, thread.state)
                        .map_err(|invalid| e.object_error(invalid))?;
                    return Err(error);
                }
                match e.raised_value(&error) {
                    Ok(Some(value)) => {
                        e.runtime
                            .heap
                            .set_thread_error(handle, Some(value))
                            .map_err(|invalid| e.object_error(invalid))?;
                        e.runtime
                            .heap
                            .set_thread_state(handle, ThreadState::Dead)
                            .map_err(|invalid| e.object_error(invalid))?;
                        Ok(vec![FALSE_VALUE, value])
                    }
                    Ok(None) => {
                        e.runtime
                            .heap
                            .set_thread_state(handle, ThreadState::Dead)
                            .map_err(|invalid| e.object_error(invalid))?;
                        Err(error)
                    }
                    Err(invalid) => Err(e.object_error(invalid)),
                }
            }
        }
    })();
    let restore = e.select_run(parent);
    e.runtime.coroutine_depth -= 1;
    restore?;
    result
}

fn yield_values<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    if e.runtime.current_thread.is_none() {
        return Err(e.vm_fail(
            RuntimeError::InvalidFrameState,
            b"attempt to yield from outside a coroutine",
        ));
    }
    if e.runtime.driver.as_ref().is_none_or(|driver| {
        !driver.cooperative || !driver.running || driver.nonyieldable_depth != 0
    }) {
        return Err(e.vm_fail(
            RuntimeError::InvalidFrameState,
            b"attempt to yield across a C-call boundary",
        ));
    }
    Err(e.yield_current(args))
}

/// Reset a Lua 5.4 coroutine. Closing starts at the youngest suspended frame,
/// runs all pending __close methods with nil (then the latest Lua error), and
/// seals open upvalues before releasing the parked driver. A host refusal
/// leaves a retryable closing thread; it must not be resumed as bytecode.
fn close<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let handle = thread_argument(e, args)?;
    let thread = e
        .runtime
        .heap
        .thread(handle)
        .map_err(|error| e.object_error(error))?;
    if e.runtime.current_thread == Some(handle)
        || e.runtime.current_thread.is_none() && e.runtime.main_thread == Some(handle)
        || thread.state == ThreadState::Running
    {
        return Err(e.vm_fail(
            RuntimeError::InvalidFrameState,
            b"cannot close a running coroutine",
        ));
    }
    if e.runtime.main_thread == Some(handle) {
        return Err(e.vm_fail(
            RuntimeError::InvalidFrameState,
            b"cannot close a normal coroutine",
        ));
    }
    match thread.state {
        ThreadState::New => {
            e.runtime
                .heap
                .set_thread_state(handle, ThreadState::Dead)
                .map_err(|error| e.object_error(error))?;
            return Ok(vec![TRUE_VALUE]);
        }
        ThreadState::Dead => {
            return Ok(thread
                .error
                .map_or_else(|| vec![TRUE_VALUE], |error| vec![FALSE_VALUE, error]));
        }
        ThreadState::Suspended(_) | ThreadState::Closing(_) => {}
        ThreadState::Running => unreachable!(),
    }
    let parent = e.park_driver(true, None)?;
    let result = (|| {
        let id = match thread.state {
            ThreadState::Suspended(id) | ThreadState::Closing(id) => id,
            _ => unreachable!(),
        };
        e.select_run(id)?;
        e.runtime
            .heap
            .set_thread_state(handle, ThreadState::Running)
            .map_err(|error| e.object_error(error))?;
        {
            let driver = e.runtime.driver.as_mut().unwrap();
            driver.running = true;
            driver.nonyieldable_depth += 1;
        }
        let frames: Vec<_> = e
            .runtime
            .driver
            .as_ref()
            .unwrap()
            .frames
            .iter()
            .rev()
            .map(|(&frame, active)| (frame, active.prototype))
            .collect();
        let mut cause: Option<EnvironmentError> = thread.error.map(|value| e.raise(value));
        let mut refusal = None;
        for (frame, prototype) in frames {
            if !e.runtime.activations.contains_key(&frame) {
                continue;
            }
            let closed = if let Some(error) = cause.clone() {
                e.unwind_scope(frame, prototype, error).map(Some)
            } else {
                e.close_scope(frame, prototype, 0).map(|()| None)
            };
            match closed {
                Ok(error) => cause = error,
                Err(error) => {
                    if e.raised_value(&error)
                        .map_err(|invalid| e.object_error(invalid))?
                        .is_some()
                        && !e.protected_cleanup_failed(&error)
                    {
                        cause = Some(error.clone());
                        match e.unwind_scope(frame, prototype, error) {
                            Ok(error) => cause = Some(error),
                            Err(error) => {
                                refusal = Some(error);
                                break;
                            }
                        }
                    } else {
                        refusal = Some(error);
                        break;
                    }
                }
            }
        }
        if refusal.is_none() {
            for (frame, _) in e
                .runtime
                .driver
                .as_ref()
                .unwrap()
                .frames
                .iter()
                .rev()
                .map(|(&frame, active)| (frame, active.prototype))
                .collect::<Vec<_>>()
            {
                if e.runtime.activations.contains_key(&frame)
                    && let Err(error) = e.runtime.unbind_activation(frame)
                {
                    refusal = Some(e.object_error(error));
                    break;
                }
            }
        }
        if let Some(error) = refusal {
            // An unwinding closer can replace the Lua error before a later
            // closer refuses. Retain the newest raised value for the retry.
            if cause.is_some() {
                let failures: Vec<_> = e
                    .runtime
                    .last_failure
                    .as_ref()
                    .map(|report| {
                        report
                            .close_failures
                            .iter()
                            .rev()
                            .map(|failure| failure.error.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                for candidate in failures {
                    if e.raised_value(&candidate)
                        .map_err(|invalid| e.object_error(invalid))?
                        .is_some()
                        && !e.protected_cleanup_failed(&candidate)
                    {
                        cause = Some(candidate);
                        break;
                    }
                }
            }
            if let Some(cause) = cause.as_ref() {
                let value = e
                    .raised_value(cause)
                    .map_err(|invalid| e.object_error(invalid))?;
                e.runtime
                    .heap
                    .set_thread_error(handle, value)
                    .map_err(|invalid| e.object_error(invalid))?;
            }
            let driver = e.runtime.driver.as_mut().unwrap();
            driver.running = false;
            driver.nonyieldable_depth -= 1;
            let parked = e.park_guest_thread(handle)?;
            e.runtime
                .heap
                .set_thread_state(handle, ThreadState::Closing(parked))
                .map_err(|invalid| e.object_error(invalid))?;
            return Err(error);
        }
        let error_value = cause
            .as_ref()
            .map(|error| e.raised_value(error))
            .transpose()
            .map_err(|invalid| e.object_error(invalid))?
            .flatten();
        e.runtime
            .heap
            .set_thread_error(handle, error_value)
            .map_err(|invalid| e.object_error(invalid))?;
        e.runtime
            .heap
            .set_thread_state(handle, ThreadState::Dead)
            .map_err(|invalid| e.object_error(invalid))?;
        e.end_driver::<()>(&Ok(()));
        Ok(error_value.map_or_else(|| vec![TRUE_VALUE], |value| vec![FALSE_VALUE, value]))
    })();
    e.select_run(parent)?;
    result
}

fn status<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let handle = thread_argument(e, args)?;
    let thread = e
        .runtime
        .heap
        .thread(handle)
        .map_err(|error| e.object_error(error))?;
    let label = if e.runtime.current_thread == Some(handle)
        || e.runtime.current_thread.is_none() && e.runtime.main_thread == Some(handle)
    {
        b"running".as_slice()
    } else if e.runtime.main_thread == Some(handle) || thread.state == ThreadState::Running {
        b"normal".as_slice()
    } else if thread.state == ThreadState::Dead {
        b"dead".as_slice()
    } else {
        b"suspended".as_slice()
    };
    e.runtime
        .heap
        .intern(label)
        .map(|value| vec![value])
        .map_err(|error| e.object_error(error))
}

fn running<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    _args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let main = if let Some(handle) = e.runtime.main_thread {
        handle
    } else {
        let handle = e
            .runtime
            .heap
            .new_thread(0, RunConfig::default())
            .map_err(|error| e.object_error(error))?;
        e.runtime
            .heap
            .set_thread_state(handle, ThreadState::Running)
            .map_err(|error| e.object_error(error))?;
        e.runtime.main_thread = Some(handle);
        handle
    };
    let version = e.runtime.module.header().version;
    let current = e.runtime.current_thread.unwrap_or(main);
    if version == flua::Version::Lua51 || version.is_luajit() && !e.luajit_coroutine52 {
        return Ok(vec![if current == main { 0 } else { current }]);
    }
    Ok(vec![
        current,
        if current == main {
            TRUE_VALUE
        } else {
            FALSE_VALUE
        },
    ])
}

fn isyieldable<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let version = e.runtime.module.header().version;
    if matches!(version, flua::Version::Lua51 | flua::Version::Lua52) {
        return Err(e.object_error(RuntimeError::UnsupportedLibrary));
    }
    let handle = if version == flua::Version::Lua54 && !args.is_empty() {
        Some(thread_argument(e, args)?)
    } else {
        e.runtime.current_thread
    };
    let yieldable = handle.is_some_and(|handle| {
        if e.runtime.main_thread == Some(handle) {
            return false;
        }
        if e.runtime.current_thread == Some(handle) {
            return e
                .runtime
                .driver
                .as_ref()
                .is_some_and(|driver| driver.nonyieldable_depth == 0 && driver.cooperative);
        }
        let Ok(thread) = e.runtime.heap.thread(handle) else {
            return false;
        };
        match thread.state {
            ThreadState::Suspended(id) => e
                .runtime
                .parked_runs
                .get(&id.serial)
                .is_some_and(|parked| parked.driver.nonyieldable_depth == 0),
            ThreadState::Closing(_) => false,
            _ => true,
        }
    });
    Ok(vec![if yieldable { TRUE_VALUE } else { FALSE_VALUE }])
}

fn wrapped_resume<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let native = e
        .current_native_callable()
        .ok_or_else(|| e.object_error(RuntimeError::InvalidFrameState))?;
    let thread = e
        .runtime
        .heap
        .native_roots(native)
        .and_then(|roots| {
            roots
                .first()
                .copied()
                .ok_or(RuntimeError::InvalidFrameState)
        })
        .map_err(|error| e.object_error(error))?;
    let inputs: Vec<_> = std::iter::once(thread)
        .chain(args.iter().copied())
        .collect();
    let mut values = resume(e, &inputs)?;
    let success = values.remove(0);
    if success == TRUE_VALUE {
        Ok(values)
    } else {
        Err(e.raise(values.first().copied().unwrap_or(0)))
    }
}

fn wrap<E: ReferenceEnvironment>(
    e: &mut RuntimeEnvironment<'_, '_, E>,
    args: &[u128],
) -> Result<Vec<u128>, EnvironmentError> {
    let thread = create(e, args)?[0];
    let native = e
        .register_native(wrapped_resume::<E>)
        .map_err(|error| e.object_error(error))?;
    e.runtime
        .heap
        .set_native_roots(native, &[thread])
        .map_err(|error| e.object_error(error))?;
    Ok(vec![native])
}

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    pub fn register_coroutine_create(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(create::<E>)
    }
    pub fn register_coroutine_resume(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(resume::<E>)
    }
    pub fn register_coroutine_yield(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(yield_values::<E>)
    }
    pub fn register_coroutine_status(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(status::<E>)
    }
    pub fn register_coroutine_running(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(running::<E>)
    }
    pub fn register_coroutine_isyieldable(&mut self) -> Result<u128, RuntimeError> {
        let version = self.runtime.module.header().version;
        if matches!(version, flua::Version::Lua51 | flua::Version::Lua52) {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(isyieldable::<E>)
    }
    pub fn register_coroutine_wrap(&mut self) -> Result<u128, RuntimeError> {
        self.register_native(wrap::<E>)
    }
    pub fn register_coroutine_close(&mut self) -> Result<u128, RuntimeError> {
        if self.runtime.module.header().version != flua::Version::Lua54 {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.register_native(close::<E>)
    }
}
