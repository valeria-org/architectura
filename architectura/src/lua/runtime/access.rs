use super::{RuntimeEnvironment, RuntimeError, UpvalueState};
use crate::reference::{BitVector, EnvironmentError, MemoryEnvironment};
use architectura_core::{MemoryAccessRequest, MemoryEndian};

fn request() -> MemoryAccessRequest {
    MemoryAccessRequest::new(
        crate::lua::LUA_STATE_SPACE,
        64,
        128,
        8,
        MemoryEndian::Little,
    )
}
impl<E: MemoryEnvironment> RuntimeEnvironment<'_, '_, E> {
    fn upvalue(
        &mut self,
        frame: u64,
        prototype: usize,
        index: usize,
    ) -> Result<super::UpvalueId, EnvironmentError> {
        self.runtime
            .active(frame, prototype)
            .and_then(|closure| self.runtime.upvalue_id(closure, index))
            .map_err(|e| self.object_error(e))
    }
    pub(super) fn read_slot(&mut self, address: u64) -> Result<u128, EnvironmentError> {
        let value = self.read_internal_slot(address)?;
        self.runtime
            .heap
            .validate(value)
            .map_err(|e| self.object_error(e))?;
        Ok(value)
    }
    pub(super) fn read_internal_slot(&mut self, address: u64) -> Result<u128, EnvironmentError> {
        let v = self
            .inner
            .load_memory(&BitVector::from_u64(address, 64).unwrap(), &request())?;
        if v.bits() != 128 {
            return Err(EnvironmentError::failure(
                "Lua captured slot",
                "memory binding returned the wrong width",
            ));
        }
        let value = u128::from(v.low_u64()) | (u128::from(v.limbs()[1]) << 64);
        Ok(value)
    }
    pub fn read_upvalue(
        &mut self,
        frame: u64,
        prototype: usize,
        index: usize,
    ) -> Result<u128, EnvironmentError> {
        let id = self.upvalue(frame, prototype, index)?;
        match self.runtime.cell(id).map_err(|e| self.object_error(e))? {
            UpvalueState::Closed(value) => Ok(value),
            UpvalueState::Open { address, .. } => self.read_slot(address),
        }
    }
    pub fn write_upvalue(
        &mut self,
        frame: u64,
        prototype: usize,
        index: usize,
        value: u128,
    ) -> Result<(), EnvironmentError> {
        self.runtime
            .heap
            .validate(value)
            .map_err(|e| self.object_error(e))?;
        let id = self.upvalue(frame, prototype, index)?;
        match self.runtime.cell(id).map_err(|e| self.object_error(e))? {
            UpvalueState::Closed(_) => self
                .runtime
                .set_cell(id, UpvalueState::Closed(value))
                .map_err(|e| self.object_error(e)),
            UpvalueState::Open { address, .. } => self
                .inner
                .store_memory(
                    &BitVector::from_u64(address, 64).unwrap(),
                    &BitVector::from_u128(value, 128).unwrap(),
                    &request(),
                )
                .map(|_| ()),
        }
    }
    /// Close captured local cells, preserving sharing and the current values.
    /// This never consumes Lua 5.4 TBC slots; use close_scope/unwind_scope for
    /// their methods and error continuations.
    pub fn close_upvalues(
        &mut self,
        frame: u64,
        prototype: usize,
        first: usize,
    ) -> Result<(), EnvironmentError> {
        self.runtime
            .active(frame, prototype)
            .map_err(|e| self.object_error(e))?;
        if first > usize::from(self.runtime.module.prototypes()[prototype].max_stack_size) {
            return Err(self.object_error(RuntimeError::InvalidCapture));
        }
        let cells: Vec<_> = self
            .runtime
            .open
            .range((frame, first as u32)..=(frame, u32::MAX))
            .rev()
            .map(|(&key, &id)| (key, id))
            .collect();
        let mut snapshots = Vec::with_capacity(cells.len());
        for (key, id) in cells {
            let UpvalueState::Open {
                address,
                frame: owner,
                slot,
            } = self.runtime.cell(id).map_err(|e| self.object_error(e))?
            else {
                return Err(self.object_error(RuntimeError::InvalidCapture));
            };
            if (owner, slot) != key {
                return Err(self.object_error(RuntimeError::InvalidCapture));
            }
            let value = self.read_slot(address)?;
            snapshots.push((key, id, value));
        }
        // Validate/read every cell before publishing the close. A refusing or
        // faulting host memory binding cannot leave an unreported partial heap
        // mutation behind an unsuccessful opaque invocation.
        for (key, id, value) in snapshots {
            self.runtime
                .set_cell(id, UpvalueState::Closed(value))
                .map_err(|e| self.object_error(e))?;
            self.runtime.open.remove(&key);
        }
        Ok(())
    }
}
