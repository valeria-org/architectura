//! Logical concatenation, including in-place conversions and method chains.
use super::*;
use crate::reference::{EnvironmentError, ReferenceEnvironment};
use flua::Version;

impl<E: ReferenceEnvironment> RuntimeEnvironment<'_, '_, E> {
    fn can_concat(&self, value: u128) -> bool {
        value >> 64 == 4
            || (matches!(value >> 64, 2 | 3)
                && (self.puc_number_to_string
                    || !matches!(
                        self.runtime.module.header().version,
                        Version::Lua53 | Version::Lua54
                    )))
    }
    fn coerce_concat(
        &mut self,
        address: u64,
        value: u128,
    ) -> Result<Option<u128>, EnvironmentError> {
        if value >> 64 == 4 {
            return Ok(Some(value));
        }
        if !self.can_concat(value) {
            return Ok(None);
        }
        let bytes = self.format_number(value)?;
        let string = self
            .runtime
            .heap
            .intern(&bytes)
            .map_err(|e| self.object_error(e))?;
        self.write_slot(address, string)?;
        Ok(Some(string))
    }
    fn concat_method(
        &mut self,
        left: u128,
        right: u128,
        slots: (u32, u32),
        continuation: (u64, usize, u64, usize),
    ) -> Result<u128, EnvironmentError> {
        let mut method = self.metamethod_for(left, b"__concat")?;
        if method == 0 {
            method = self.metamethod_for(right, b"__concat")?;
        }
        if method == 0 {
            let left_bad = !self.can_concat(left);
            return Err(self.vm_type_error(
                RuntimeError::ConcatError,
                if left_bad { left } else { right },
                b"concatenate",
                super::vm_errors::ValueOrigin::Register(if left_bad { slots.0 } else { slots.1 }),
            ));
        }
        if self.metamethod_capture.is_some() {
            let (frame, prototype, source, remaining) = continuation;
            self.metamethod_capture = Some(super::environment::MetamethodResult::Concat {
                frame,
                prototype,
                source,
                remaining,
            });
        }
        self.call_metamethod(method, &[left, right])
            .map(|values| values.first().copied().unwrap_or(0))
    }
    fn join_concat(&mut self, values: &[u128], jit: bool) -> Result<u128, EnvironmentError> {
        let mut bytes = Vec::new();
        for &value in values {
            let formatted;
            let part = if value >> 64 == 4 {
                self.runtime.heap.string(value).unwrap()
            } else {
                debug_assert!(jit);
                formatted = self.format_number(value)?;
                &formatted
            };
            // Bound the temporary buffer too, before allocating or publishing it.
            let total = bytes
                .len()
                .checked_add(part.len())
                .filter(|&n| n <= self.runtime.heap.limits.string_bytes);
            if total.is_none() {
                return Err(self.object_error(RuntimeError::StringLimit));
            }
            if bytes.try_reserve(part.len()).is_err() {
                return Err(self.object_error(RuntimeError::StringLimit));
            }
            bytes.extend_from_slice(part);
        }
        self.runtime
            .heap
            .intern(&bytes)
            .map_err(|e| self.object_error(e))
    }
    pub(super) fn concat(
        &mut self,
        frame: u64,
        prototype: usize,
        source: u64,
        count: u64,
    ) -> Result<u128, EnvironmentError> {
        let size = self
            .runtime
            .module
            .prototypes()
            .get(prototype)
            .ok_or_else(|| self.object_error(RuntimeError::InvalidActivation))?
            .max_stack_size;
        let first = source
            .checked_sub(frame)
            .filter(|n| n % 16 == 0)
            .map(|n| n / 16);
        let (first, mut remaining) = first
            .zip(usize::try_from(count).ok())
            .filter(|&(first, count)| {
                count >= 2 && count <= usize::from(size) && first <= u64::from(size) - count as u64
            })
            .ok_or_else(|| self.object_error(RuntimeError::InvalidFrameState))?;
        source
            .checked_add(count * 16)
            .ok_or_else(|| self.object_error(RuntimeError::AddressOverflow))?;
        let first = first as usize;
        let v = self.runtime.module.header().version;
        let jit = v.is_luajit();
        self.concat_top(frame, prototype, first + remaining)?;
        while remaining > 1 {
            let right_address = source + (remaining as u64 - 1) * 16;
            let left_address = right_address - 16;
            let (left, right) = if jit {
                let right = self.read_slot(right_address)?;
                (self.read_slot(left_address)?, right)
            } else {
                let left = self.read_slot(left_address)?;
                (left, self.read_slot(right_address)?)
            };
            let both = self.can_concat(left) && self.can_concat(right);
            let (result, consumed, write) = if !both {
                (
                    self.concat_method(
                        left,
                        right,
                        (
                            ((left_address - frame) / 16) as u32,
                            ((right_address - frame) / 16) as u32,
                        ),
                        (frame, prototype, source, remaining),
                    )?,
                    2,
                    true,
                )
            } else if jit {
                let mut values = vec![right, left];
                while values.len() < remaining {
                    let value = self.read_slot(right_address - values.len() as u64 * 16)?;
                    if !self.can_concat(value) {
                        break;
                    }
                    values.push(value);
                }
                values.reverse();
                (self.join_concat(&values, true)?, values.len(), true)
            } else {
                let right = self.coerce_concat(right_address, right)?.unwrap();
                if self.runtime.heap.string(right).unwrap().is_empty() {
                    (self.coerce_concat(left_address, left)?.unwrap(), 2, false)
                } else if v != Version::Lua51
                    && left >> 64 == 4
                    && self.runtime.heap.string(left).unwrap().is_empty()
                {
                    (right, 2, true)
                } else {
                    let mut values = vec![right, self.coerce_concat(left_address, left)?.unwrap()];
                    while values.len() < remaining {
                        let address = right_address - values.len() as u64 * 16;
                        let value = self.read_slot(address)?;
                        let Some(value) = self.coerce_concat(address, value)? else {
                            break;
                        };
                        values.push(value);
                    }
                    values.reverse();
                    (self.join_concat(&values, false)?, values.len(), true)
                }
            };
            let address = right_address - (consumed as u64 - 1) * 16;
            if write {
                self.write_slot(address, result)?;
            }
            remaining -= consumed - 1;
            self.concat_top(frame, prototype, first + remaining)?;
        }
        self.read_slot(source)
    }
}
