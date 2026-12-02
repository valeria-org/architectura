//! Fresh table construction with resource preflight before heap publication.
use super::*;
use crate::lua::LuaTableTemplate;

impl LuaHeap {
    pub fn duplicate_template(
        &mut self,
        template: &LuaTableTemplate<'_>,
    ) -> Result<u128, RuntimeError> {
        self.duplicate_template_luajit(template, false)
    }
    /// Duplicate a LuaJIT template under the selected numeric build profile.
    pub fn duplicate_template_luajit(
        &mut self,
        template: &LuaTableTemplate<'_>,
        dualnum: bool,
    ) -> Result<u128, RuntimeError> {
        let constants = || {
            template
                .array
                .iter()
                .chain(template.hash.iter().flat_map(|(k, v)| [k, v]))
        };
        let mut strings = BTreeMap::new();
        let mut missing = Vec::new();
        let mut string_bytes = self.string_bytes;
        for c in constants() {
            if let LuaConstant::String(s) = c {
                if strings.contains_key(s) {
                    continue;
                }
                let value = if let Some(&value) = self.strings.get(*s) {
                    value
                } else {
                    let index = (self.next_object as usize)
                        .checked_add(missing.len())
                        .filter(|&n| n < u32::MAX as usize)
                        .ok_or(RuntimeError::ObjectLimit)?;
                    string_bytes = string_bytes
                        .checked_add(s.len())
                        .filter(|&n| n <= self.limits.string_bytes)
                        .ok_or(RuntimeError::StringLimit)?;
                    missing.push(*s);
                    STRING_TAG | u128::from(u64::from(self.namespace) << 32 | (index as u64 + 1))
                };
                strings.insert(*s, value);
            } else if c.boxed_bits_luajit(dualnum).is_none() {
                return Err(RuntimeError::UnsupportedConstant);
            }
        }
        let count = missing
            .len()
            .checked_add(1)
            .ok_or(RuntimeError::ObjectLimit)?;
        if count > self.limits.objects.saturating_sub(self.objects.len())
            || count > (u32::MAX - self.next_object) as usize
        {
            return Err(RuntimeError::ObjectLimit);
        }
        let value = |c: &LuaConstant<'_>| -> u128 {
            match c {
                LuaConstant::String(s) => strings[s],
                c => c.boxed_bits_luajit(dualnum).unwrap(),
            }
        };
        let mut entries = BTreeMap::new();
        let mut array_markers = std::collections::BTreeSet::new();
        for (i, c) in template.array.iter().enumerate() {
            let v = value(c);
            if v != 0 {
                entries.insert(Key::Integer(i as i64), v);
            }
        }
        for (k, v) in &template.hash {
            let k = if let LuaConstant::String(_) = k {
                Key::Object(4, value(k) as u64)
            } else {
                self.key(value(k))?.ok_or(RuntimeError::InvalidKey)?
            };
            let v = value(v);
            if v == 0 {
                if matches!(k, Key::Integer(i) if i >= 0 && (i as u64) < template.array.len() as u64)
                {
                    array_markers.insert(k);
                }
                entries.remove(&k);
            } else {
                array_markers.remove(&k);
                entries.insert(k, v);
            }
        }
        // A crafted dump can place the loader's self-table nil marker in an
        // array slot. TDUP retains that original template identity there, unlike
        // hash-slot markers. This needs a rooted template with physical layout;
        // do not silently turn the exposed self reference into nil.
        if !array_markers.is_empty() {
            return Err(RuntimeError::UnsupportedConstant);
        }
        if entries.len() > self.limits.table_entries.saturating_sub(self.table_entries) {
            return Err(RuntimeError::TableEntryLimit);
        }
        // bcread_ktab allocates the serialized array length and rounds the
        // serialized hash count to at least two power-of-two nodes. TDUP
        // copies that physical capacity even when values are nil or keys
        // collide, so account for empty slots as well as logical entries.
        let hash_slots = if template.hash.is_empty() {
            0
        } else {
            template
                .hash
                .len()
                .max(2)
                .checked_next_power_of_two()
                .ok_or(RuntimeError::TableSlotLimit)?
        };
        let capacity = template
            .array
            .len()
            .checked_add(hash_slots)
            .ok_or(RuntimeError::TableSlotLimit)?;
        if capacity
            > self
                .limits
                .table_entries
                .saturating_mul(2)
                .saturating_sub(self.table_slots)
        {
            return Err(RuntimeError::TableSlotLimit);
        }
        // Every fallible admission check is complete. Handles were predicted in
        // this same insertion order, so staged strings and table entries agree.
        for s in missing {
            self.intern(s)?;
        }
        let count = entries.len();
        let table = self.insert(
            Object::Table(TableData {
                entries,
                dead: BTreeSet::new(),
                reserved_slots: capacity - count,
                array_capacity: template.array.len(),
            }),
            TABLE_TAG,
        )?;
        self.table_entries += count;
        self.table_slots += capacity;
        Ok(table)
    }
}
impl LuaRuntime<'_, '_> {
    pub fn duplicate_table(
        &mut self,
        prototype: usize,
        index: usize,
    ) -> Result<u128, RuntimeError> {
        self.duplicate_table_luajit(prototype, index, false)
    }
    pub fn duplicate_table_luajit(
        &mut self,
        prototype: usize,
        index: usize,
        dualnum: bool,
    ) -> Result<u128, RuntimeError> {
        let constant = self
            .module
            .constants(prototype)
            .and_then(|p| p.values.get(index))
            .ok_or(RuntimeError::InvalidConstant)?;
        let LuaConstant::Table(template) = constant else {
            return Err(RuntimeError::TypeError);
        };
        self.heap.duplicate_template_luajit(template, dualnum)
    }
}
