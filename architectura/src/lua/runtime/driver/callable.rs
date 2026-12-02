//! Resolves callable values and performs the VM's argument-hole insertion.
use super::*;

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    fn call_method(&mut self, value: u128) -> Result<Option<u128>, EnvironmentError> {
        self.runtime
            .heap
            .validate(value)
            .map_err(|e| self.object_error(e))?;
        if matches!(value >> 64, 6 | 7) {
            return Ok(None);
        }
        if value >> 64 == 8 {
            if !self.runtime.module.header().version.is_luajit() {
                return Err(self.vm_call_error(value));
            }
            let external = matches!(
                self.runtime
                    .heap
                    .cdata(value)
                    .map_err(|error| self.object_error(error))?,
                CdataValue::External { .. }
            );
            if external && self.cdata_call.is_some() {
                return Ok(None);
            }
            if self.cdata_metamethod.is_some() {
                let method = self.metamethod_for(value, b"__call")?;
                if matches!(method >> 64, 6 | 7) {
                    return Ok(Some(method));
                }
                if method != 0 || !external {
                    return Err(self.vm_call_error(value));
                }
            } else if !external {
                return Err(self.vm_call_error(value));
            }
            return Err(EnvironmentError::unsupported(
                "LuaJIT FFI call",
                "cdata call requires a target FFI binding",
            ));
        }
        let method = self
            .runtime
            .heap
            .metamethod(value, b"__call")
            .map_err(|e| self.object_error(e))?;
        // Only 5.4 retries a non-function __call value. Earlier PUC VMs and
        // LuaJIT require the first method itself to be an actual function.
        if method == 0
            || self.runtime.module.header().version != flua::Version::Lua54
                && !matches!(method >> 64, 6 | 7)
        {
            return Err(self.vm_call_error(value));
        }
        Ok(Some(method))
    }
    pub(super) fn resolve_call_values(
        &mut self,
        callable: &mut u128,
        arguments: &mut Vec<u128>,
    ) -> Result<(), EnvironmentError> {
        while let Some(method) = self.call_method(*callable)? {
            if arguments.len()
                >= self
                    .runtime
                    .driver
                    .as_ref()
                    .unwrap()
                    .config
                    .values_per_frame
            {
                return Err(self.object_error(RuntimeError::ValueLimit));
            }
            arguments.insert(0, *callable);
            *callable = method;
        }
        Ok(())
    }
    pub(super) fn resolve_call_stack(
        &mut self,
        frame: u64,
        function: u64,
        arguments: u64,
        mut count: usize,
        callable: &mut u128,
    ) -> Result<usize, EnvironmentError> {
        while let Some(method) = self.call_method(*callable)? {
            self.range(frame, arguments, count as u64 + 1, false)?;
            self.range(frame, function, 1, false)?;
            // The original function becomes the first argument. Shift from the
            // high end so overlap is safe; each load precedes its own store.
            // A host fault leaves the already completed prefix visible.
            for i in (0..count).rev() {
                let source = arguments + i as u64 * 16;
                let value = self.read_slot(source)?;
                self.write_slot(source + 16, value)?;
            }
            self.write_slot(arguments, *callable)?;
            count += 1;
            if !self.runtime.module.header().version.is_luajit() {
                let first = ((arguments - frame) / 16) as usize;
                self.runtime
                    .driver
                    .as_mut()
                    .unwrap()
                    .frames
                    .get_mut(&frame)
                    .unwrap()
                    .top = first + count;
            }
            self.write_slot(function, method)?;
            *callable = method;
        }
        Ok(count)
    }
}
