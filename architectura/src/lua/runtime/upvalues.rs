use super::*;
use crate::lua::{CaptureSource, LuaCapture};
use flua::{Code, Version};

impl LuaRuntime<'_, '_> {
    fn room(&self, count: usize) -> Result<(), RuntimeError> {
        if count
            > self
                .heap
                .limits
                .objects
                .saturating_sub(self.heap.objects.len())
            || count > (u32::MAX - self.heap.next_object) as usize
        {
            Err(RuntimeError::ObjectLimit)
        } else {
            Ok(())
        }
    }
    pub(super) fn closure(&self, value: u128) -> Result<(usize, &[UpvalueId], u128), RuntimeError> {
        self.heap.validate(value)?;
        if value >> 64 != 6 {
            return Err(RuntimeError::TypeError);
        }
        match &self.heap.objects[&self.heap.index(value)?] {
            Object::Closure {
                prototype,
                upvalues,
                environment,
            } => Ok((*prototype, upvalues, *environment)),
            _ => Err(RuntimeError::TypeError),
        }
    }
    pub fn closure_prototype(&self, closure: u128) -> Result<usize, RuntimeError> {
        Ok(self.closure(closure)?.0)
    }
    /// Change a Lua closure's legacy function environment. Active calls and
    /// future child closures observe the new table through this shared object.
    pub fn set_closure_environment(
        &mut self,
        closure: u128,
        table: u128,
    ) -> Result<(), RuntimeError> {
        let version = self.module.header().version;
        if version != Version::Lua51 && !version.is_luajit() {
            return Err(RuntimeError::UnsupportedLibrary);
        }
        self.heap.validate(table)?;
        if table >> 64 != 5 {
            return Err(RuntimeError::TypeError);
        }
        self.closure(closure)?;
        let index = self.heap.index(closure)?;
        match self.heap.objects.get_mut(&index) {
            Some(Object::Closure { environment, .. }) => {
                *environment = table;
                Ok(())
            }
            _ => Err(RuntimeError::TypeError),
        }
    }
    /// Inspect bindings retained after a refusing host-memory cleanup, so the
    /// host can retry closing/unbinding them before reusing the frame arena.
    pub fn active_frames(&self) -> impl Iterator<Item = (u64, u128)> + '_ {
        self.activations
            .iter()
            .map(|(&frame, &closure)| (frame, closure))
    }
    pub fn upvalue_id(&self, closure: u128, index: usize) -> Result<UpvalueId, RuntimeError> {
        self.closure(closure)?
            .1
            .get(index)
            .copied()
            .ok_or(RuntimeError::InvalidCapture)
    }
    pub fn bind_activation(&mut self, frame: u64, closure: u128) -> Result<(), RuntimeError> {
        let (prototype, _, _) = self.closure(closure)?;
        let size = u64::from(self.module.prototypes()[prototype].max_stack_size) * 16;
        frame
            .checked_add(size)
            .ok_or(RuntimeError::AddressOverflow)?;
        if self.activations.contains_key(&frame) {
            return Err(RuntimeError::InvalidActivation);
        }
        if self.activations.len() >= self.heap.limits.objects {
            return Err(RuntimeError::ObjectLimit);
        }
        // Live logical frames must be disjoint. This also separates coroutine
        // stacks when a host binds them to this runtime's abstract address space.
        if let Some((&base, &c)) = self.activations.range(..frame).next_back() {
            let end =
                base + u64::from(self.module.prototypes()[self.closure(c)?.0].max_stack_size) * 16;
            if frame < end && base < frame + size {
                return Err(RuntimeError::InvalidActivation);
            }
        }
        if self
            .activations
            .range(frame..)
            .next()
            .is_some_and(|(&base, _)| base < frame + size)
        {
            return Err(RuntimeError::InvalidActivation);
        }
        self.activations.insert(frame, closure);
        Ok(())
    }
    pub fn unbind_activation(&mut self, frame: u64) -> Result<(), RuntimeError> {
        if self
            .close_slots
            .range((frame, 0)..=(frame, u32::MAX))
            .next()
            .is_some()
        {
            return Err(RuntimeError::InvalidActivation);
        }
        if self
            .open
            .range((frame, 0)..=(frame, u32::MAX))
            .next()
            .is_some()
        {
            return Err(RuntimeError::InvalidActivation);
        }
        self.activations
            .remove(&frame)
            .ok_or(RuntimeError::InvalidActivation)?;
        self.environments.remove(&frame);
        Ok(())
    }
    pub(super) fn active(&self, frame: u64, prototype: usize) -> Result<u128, RuntimeError> {
        let c = self
            .activations
            .get(&frame)
            .copied()
            .ok_or(RuntimeError::InvalidActivation)?;
        if self.closure(c)?.0 != prototype {
            return Err(RuntimeError::InvalidActivation);
        }
        Ok(c)
    }
    /// Match the standard chunk loader: closed nil cells, with the first
    /// upvalue initialized to globals in Lua 5.3/5.4, or in Lua 5.2 when
    /// there is exactly one upvalue (the Lua 5.2 loader's distinct rule).
    pub fn load_root(&mut self) -> Result<u128, RuntimeError> {
        let prototype = self.module.root_index();
        let count = self.module.prototypes()[prototype].upvalue_count as usize;
        if count > 255 {
            return Err(RuntimeError::InvalidCapture);
        }
        self.room(count + 1)?;
        let modern = matches!(
            self.module.header().version,
            Version::Lua53 | Version::Lua54
        ) || self.module.header().version == Version::Lua52 && count == 1;
        let mut upvalues = Vec::with_capacity(count);
        for i in 0..count {
            let value = if modern && i == 0 { self.globals } else { 0 };
            upvalues.push(UpvalueId(
                self.heap
                    .insert(Object::Upvalue(UpvalueState::Closed(value)), UPVALUE_TAG)?,
            ));
        }
        self.heap.insert(
            Object::Closure {
                prototype,
                upvalues,
                environment: self.thread_environment,
            },
            CLOSURE_TAG,
        )
    }
    /// Construct one child closure using its admitted prototype descriptors or
    /// Lua 5.1 inline capture words at the supplied absolute instruction site.
    pub fn create_closure(
        &mut self,
        frame: u64,
        parent: usize,
        child: usize,
        site: u64,
    ) -> Result<u128, RuntimeError> {
        let parent_closure = self.active(frame, parent)?;
        let p = self
            .module
            .prototypes()
            .get(parent)
            .ok_or(RuntimeError::InvalidCapture)?;
        if !p.children().contains(&child) {
            return Err(RuntimeError::InvalidCapture);
        }
        if self.module.prototypes()[child].upvalue_count > 255 {
            return Err(RuntimeError::InvalidCapture);
        }
        let version = self.module.header().version;
        let captures: Vec<LuaCapture> = if version == Version::Lua51 {
            let offset = site
                .checked_sub(p.code_offset() as u64)
                .filter(|n| n % 4 == 0)
                .ok_or(RuntimeError::InvalidCapture)?
                / 4;
            let at = usize::try_from(offset).map_err(|_| RuntimeError::InvalidCapture)?;
            let raw = p
                .instructions()
                .get(at)
                .ok_or(RuntimeError::InvalidCapture)?;
            if raw.code() != Code::Closure
                || p.children().get(raw.bx().unwrap() as usize) != Some(&child)
            {
                return Err(RuntimeError::InvalidCapture);
            }
            let count = self.module.prototypes()[child].upvalue_count as usize;
            p.instructions()
                .get(at + 1..at + 1 + count)
                .ok_or(RuntimeError::InvalidCapture)?
                .iter()
                .map(|i| {
                    let source = match i.code() {
                        Code::Move => CaptureSource::Local(i.b().unwrap()),
                        Code::Getupval => CaptureSource::Parent(i.b().unwrap()),
                        _ => return Err(RuntimeError::InvalidCapture),
                    };
                    Ok(LuaCapture {
                        source,
                        kind: 0,
                        immutable: false,
                        offset: i.ip() as usize,
                    })
                })
                .collect::<Result<_, _>>()?
        } else {
            self.module
                .captures(child)
                .ok_or(RuntimeError::InvalidCapture)?
                .to_vec()
        };
        // Resolve and budget every source before allocating any cell/closure.
        let mut needed = BTreeMap::new();
        for capture in &captures {
            match capture.source {
                CaptureSource::Local(slot) => {
                    if slot >= u32::from(p.max_stack_size) {
                        return Err(RuntimeError::InvalidCapture);
                    }
                    frame
                        .checked_add(u64::from(slot) * 16)
                        .ok_or(RuntimeError::AddressOverflow)?;
                    if !self.open.contains_key(&(frame, slot)) {
                        needed.insert(slot, ());
                    }
                }
                CaptureSource::Parent(index) => {
                    self.upvalue_id(parent_closure, index as usize)?;
                }
            }
        }
        let mut upvalues = Vec::with_capacity(captures.len());
        // Lua 5.2/5.3 reuse cached closures only when every captured cell matches.
        if matches!(version, Version::Lua52 | Version::Lua53) && needed.is_empty() {
            for c in &captures {
                upvalues.push(match c.source {
                    CaptureSource::Local(s) => self.open[&(frame, s)],
                    CaptureSource::Parent(i) => self.upvalue_id(parent_closure, i as usize)?,
                });
            }
            if let Some(&cached) = self.closure_cache.get(&child)
                && self.closure(cached)?.1 == upvalues
            {
                return Ok(cached);
            }
            upvalues.clear();
        }
        self.room(needed.len() + 1)?;
        for slot in needed.into_keys() {
            let id = UpvalueId(self.heap.insert(
                Object::Upvalue(UpvalueState::Open {
                    frame,
                    slot,
                    address: frame + u64::from(slot) * 16,
                }),
                UPVALUE_TAG,
            )?);
            self.open.insert((frame, slot), id);
        }
        for capture in captures {
            upvalues.push(match capture.source {
                CaptureSource::Local(s) => self.open[&(frame, s)],
                CaptureSource::Parent(i) => self.upvalue_id(parent_closure, i as usize)?,
            });
        }
        let environment = self.environment(frame);
        let closure = self.heap.insert(
            Object::Closure {
                prototype: child,
                upvalues,
                environment,
            },
            CLOSURE_TAG,
        )?;
        if matches!(version, Version::Lua52 | Version::Lua53) {
            self.closure_cache.insert(child, closure);
        }
        Ok(closure)
    }
    pub(super) fn cell(&self, id: UpvalueId) -> Result<UpvalueState, RuntimeError> {
        match self.heap.objects[&self.heap.index(id.0)?] {
            Object::Upvalue(state) => Ok(state),
            _ => Err(RuntimeError::InvalidCapture),
        }
    }
    pub(super) fn set_cell(
        &mut self,
        id: UpvalueId,
        state: UpvalueState,
    ) -> Result<(), RuntimeError> {
        let index = self.heap.index(id.0)?;
        *self.heap.objects.get_mut(&index).unwrap() = Object::Upvalue(state);
        Ok(())
    }
}
