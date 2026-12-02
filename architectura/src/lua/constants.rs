//! Typed views over constants in a structurally validated fLUA chunk.
use crate::lua::{LuaDecodeError, FALSE_VALUE, FLOAT_TAG, INTEGER_TAG, TRUE_VALUE};
use flua::{Chunk, ChunkHeader, Version};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LuaConstant<'a> {
    Nil,
    Boolean(bool),
    Integer(i64),
    /// LuaJIT's serialized signed-32 integer form. Its runtime tag depends on
    /// LJ_DUALNUM, which is absent from the bytecode header.
    JitInteger(i32),
    /// Serialized IEEE bits and width (32 or 64), without host conversion.
    Number {
        bits: u64,
        width: u8,
    },
    String(&'a [u8]),
    /// Resolved LuaJIT child prototype inventory index.
    Prototype(usize),
    /// LuaJIT template table, duplicated by TDUP rather than loaded by identity.
    Table(LuaTableTemplate<'a>),
    /// LuaJIT GC constants whose contents require the VM object model.
    Object {
        kind: u32,
        bytes: &'a [u8],
    },
}
/// Serialized LuaJIT array entries start at key zero. Hash nil values are
/// loader markers that become nil again when the template is duplicated.
/// Entries contain primitives, signed-32/double numbers and binary strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LuaTableTemplate<'a> {
    pub array: Vec<LuaConstant<'a>>,
    pub hash: Vec<(LuaConstant<'a>, LuaConstant<'a>)>,
    pub bytes: &'a [u8],
}
impl LuaConstant<'_> {
    pub(crate) fn inventory_string_bytes(&self) -> u64 {
        match self {
            Self::String(s) => s.len() as u64,
            Self::Table(t) => t
                .array
                .iter()
                .chain(t.hash.iter().flat_map(|(k, v)| [k, v]))
                .map(Self::inventory_string_bytes)
                .sum(),
            _ => 0,
        }
    }
    pub(crate) fn inventory_rows(&self) -> u64 {
        1 + if let Self::Table(t) = self {
            t.array.len() as u64 + t.hash.len() as u64 * 2
        } else {
            0
        }
    }
    pub fn boxed_bits(&self) -> Option<u128> {
        self.boxed_bits_luajit(false)
    }
    /// Box a serialized value for the selected LuaJIT numeric build profile.
    pub fn boxed_bits_luajit(&self, dualnum: bool) -> Option<u128> {
        match self {
            Self::Nil => Some(0),
            Self::Boolean(false) => Some(FALSE_VALUE),
            Self::Boolean(true) => Some(TRUE_VALUE),
            Self::Integer(i) => Some(INTEGER_TAG | u128::from(*i as u64)),
            Self::JitInteger(i) if dualnum => Some(INTEGER_TAG | u128::from(i64::from(*i) as u64)),
            Self::JitInteger(i) => Some(FLOAT_TAG | u128::from((f64::from(*i)).to_bits())),
            Self::Number { bits, width: 32 } => {
                Some(FLOAT_TAG | u128::from(((f32::from_bits(*bits as u32)) as f64).to_bits()))
            }
            Self::Number { bits, width: 64 } => Some(FLOAT_TAG | u128::from(*bits)),
            _ => None,
        }
    }
}

/// PUC constants use `values`; LuaJIT splits GC constants and numeric constants.
/// Both LuaJIT vectors are in bytecode operand index order, including the
/// reversal of serialized GC constants specified by lj_bcread/lua-rs.
#[derive(Clone, Debug, Default)]
pub struct LuaConstantPool<'a> {
    pub values: Vec<LuaConstant<'a>>,
    pub numbers: Vec<LuaConstant<'a>>,
}

pub(crate) fn inventory<'a>(
    chunk: &Chunk<'a>,
    limits: &architectura_core::ResourceLimits,
) -> Result<(Vec<LuaConstantPool<'a>>, Vec<usize>), LuaDecodeError> {
    if chunk.header().version.is_luajit() {
        return jit_inventory(chunk, limits);
    }
    let mut entry_rows = 0;
    let mut strings = 0;
    let entries = chunk
        .prototypes()
        .iter()
        .map(|p| {
            let mut r = Reader {
                bytes: chunk.original_bytes(),
                at: p.code_offset() + p.instructions().len() * 4,
                header: *chunk.header(),
            };
            let count = r.count()?;
            if count != p.constant_count as usize {
                return Err(r.invalid());
            }
            budget(
                &mut entry_rows,
                count,
                architectura_core::ResourceKind::DecodeRows,
                limits,
            )?;
            let mut values = Vec::with_capacity(count);
            for _ in 0..count {
                let tag = r.byte()?;
                let value = match (r.header.version, tag) {
                    (_, 0) => LuaConstant::Nil,
                    (Version::Lua54, 1) => LuaConstant::Boolean(false),
                    (Version::Lua54, 17) => LuaConstant::Boolean(true),
                    (_, 1) => LuaConstant::Boolean(r.byte()? != 0),
                    (Version::Lua53, 19) | (Version::Lua54, 3) => {
                        LuaConstant::Integer(r.signed(r.header.integer_size)?)
                    }
                    (Version::Lua54, 19) | (_, 3) => {
                        let size = r.header.number_size;
                        if r.header.integral_numbers {
                            LuaConstant::Integer(r.signed(size)?)
                        } else {
                            LuaConstant::Number {
                                bits: r.fixed(size)?,
                                width: size * 8,
                            }
                        }
                    }
                    (_, 4 | 20) => LuaConstant::String(r.string()?),
                    _ => return Err(r.invalid()),
                };
                if let LuaConstant::String(s) = &value {
                    budget(
                        &mut strings,
                        s.len(),
                        architectura_core::ResourceKind::StringBytes,
                        limits,
                    )?;
                }
                values.push(value);
            }
            Ok((
                LuaConstantPool {
                    values,
                    numbers: Vec::new(),
                },
                r.at,
            ))
        })
        .collect::<Result<Vec<_>, LuaDecodeError>>()?;
    Ok(entries.into_iter().unzip())
}

fn jit_inventory<'a>(
    chunk: &Chunk<'a>,
    limits: &architectura_core::ResourceLimits,
) -> Result<(Vec<LuaConstantPool<'a>>, Vec<usize>), LuaDecodeError> {
    let mut entry_rows = 0;
    let mut strings = 0;
    let mut r = Reader {
        bytes: chunk.original_bytes(),
        at: 4,
        header: *chunk.header(),
    };
    r.uleb()?; // flags
    if r.header.flags & 2 == 0 {
        let n = r.uleb()? as usize;
        r.take(n)?;
    }
    let mut pools = Vec::new();
    let mut ends = Vec::new();
    for p in chunk.prototypes() {
        let size = r.uleb()? as usize;
        let end = r.at.checked_add(size).ok_or_else(|| r.invalid())?;
        r.take(4)?; // prototype flags, parameters, frame size, upvalues
        let ngc = r.uleb()? as usize;
        let nnum = r.uleb()? as usize;
        budget(
            &mut entry_rows,
            ngc + nnum,
            architectura_core::ResourceKind::DecodeRows,
            limits,
        )?;
        r.uleb()?; // code word count
        let debug = if r.header.flags & 2 == 0 {
            let debug = r.uleb()? as usize;
            if debug != 0 {
                r.uleb()?;
                r.uleb()?;
            }
            debug
        } else {
            0
        };
        if r.at != p.code_offset() {
            return Err(r.invalid());
        }
        r.take(p.instructions().len() * 4 + p.upvalue_count as usize * 2)?;
        let mut values = Vec::with_capacity(ngc);
        let mut child = 0;
        for _ in 0..ngc {
            let start = r.at;
            let tag = r.uleb()? as u32;
            let value = match tag {
                0 => {
                    let index = *p.children().get(child).ok_or_else(|| r.invalid())?;
                    child += 1;
                    LuaConstant::Prototype(index)
                }
                1 => {
                    let array = r.uleb()? as usize;
                    let hash = r.uleb()? as usize;
                    if array > (1 << 27) + 1 || hash > 1 << 26 {
                        return Err(r.invalid());
                    }
                    let rows = array
                        .checked_add(hash.checked_mul(2).ok_or_else(|| r.invalid())?)
                        .ok_or_else(|| r.invalid())?;
                    budget(
                        &mut entry_rows,
                        rows,
                        architectura_core::ResourceKind::DecodeRows,
                        limits,
                    )?;
                    let mut array_values = Vec::with_capacity(array);
                    for _ in 0..array {
                        array_values.push(r.table_value(&mut strings, limits)?);
                    }
                    let mut hash_values = Vec::with_capacity(hash);
                    for _ in 0..hash {
                        let key = r.table_value(&mut strings, limits)?;
                        if matches!(key, LuaConstant::Nil)
                            || matches!(key, LuaConstant::Number {bits, ..} if f64::from_bits(bits).is_nan())
                        {
                            return Err(r.invalid());
                        }
                        let value = r.table_value(&mut strings, limits)?;
                        hash_values.push((key, value));
                    }
                    LuaConstant::Table(LuaTableTemplate {
                        array: array_values,
                        hash: hash_values,
                        bytes: &r.bytes[start..r.at],
                    })
                }
                2..=4 => {
                    for _ in 0..if tag == 4 { 4 } else { 2 } {
                        r.uleb()?;
                    }
                    LuaConstant::Object {
                        kind: tag,
                        bytes: &r.bytes[start..r.at],
                    }
                }
                _ => LuaConstant::String(r.take((tag - 5) as usize)?),
            };
            if let LuaConstant::String(s) = &value {
                budget(
                    &mut strings,
                    s.len(),
                    architectura_core::ResourceKind::StringBytes,
                    limits,
                )?;
            }
            values.push(value);
        }
        values.reverse();
        let mut numbers = Vec::with_capacity(nnum);
        for _ in 0..nnum {
            let lo = r.uleb()?;
            let value = if lo & 1 == 0 {
                LuaConstant::JitInteger((lo >> 1) as u32 as i32)
            } else {
                LuaConstant::Number {
                    bits: (lo >> 1) | (r.uleb()? << 32),
                    width: 64,
                }
            };
            numbers.push(value);
        }
        pools.push(LuaConstantPool { values, numbers });
        if end > r.bytes.len() || r.at.checked_add(debug) != Some(end) {
            return Err(r.invalid());
        }
        ends.push(r.at);
        r.at = end; // Debug consistency is checked with captures and shared budgets.
    }
    Ok((pools, ends))
}

pub(crate) struct Reader<'a> {
    pub bytes: &'a [u8],
    pub at: usize,
    pub header: ChunkHeader,
}
fn budget(
    total: &mut u64,
    count: usize,
    resource: architectura_core::ResourceKind,
    limits: &architectura_core::ResourceLimits,
) -> Result<(), LuaDecodeError> {
    *total = total.saturating_add(count as u64);
    limits
        .check(resource, *total)
        .map_err(LuaDecodeError::Limit)
}
impl<'a> Reader<'a> {
    pub(crate) fn invalid(&self) -> LuaDecodeError {
        LuaDecodeError::invalid(self.at as u64, "malformed Lua inventory")
    }
    pub(crate) fn take(&mut self, count: usize) -> Result<&'a [u8], LuaDecodeError> {
        let end = self.at.checked_add(count).ok_or_else(|| self.invalid())?;
        let bytes = self.bytes.get(self.at..end).ok_or_else(|| self.invalid())?;
        self.at = end;
        Ok(bytes)
    }
    pub(crate) fn byte(&mut self) -> Result<u8, LuaDecodeError> {
        Ok(self.take(1)?[0])
    }
    pub(crate) fn fixed(&mut self, count: u8) -> Result<u64, LuaDecodeError> {
        let order = self.header.endianness;
        let bytes = self.take(count as usize)?;
        if bytes.len() > 8 {
            return Err(self.invalid());
        }
        let mut word = [0; 8];
        if order == flua::Endianness::Little {
            word[..bytes.len()].copy_from_slice(bytes);
            Ok(u64::from_le_bytes(word))
        } else {
            word[8 - bytes.len()..].copy_from_slice(bytes);
            Ok(u64::from_be_bytes(word))
        }
    }
    fn signed(&mut self, size: u8) -> Result<i64, LuaDecodeError> {
        let word = self.fixed(size)?;
        Ok(if size == 4 {
            word as u32 as i32 as i64
        } else {
            word as i64
        })
    }
    fn uleb(&mut self) -> Result<u64, LuaDecodeError> {
        let mut n = 0;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            if shift == 63 && b > 1 {
                return Err(self.invalid());
            }
            n |= u64::from(b & 127) << shift;
            if b & 128 == 0 {
                return Ok(n);
            }
        }
        Err(self.invalid())
    }
    pub(crate) fn uleb32(&mut self) -> Result<u32, LuaDecodeError> {
        let mut value = 0;
        for shift in (0..=28).step_by(7) {
            let byte = self.byte()?;
            if shift == 28 && byte & 0xf0 != 0 {
                return Err(self.invalid());
            }
            value |= u32::from(byte & 127) << shift;
            if byte & 128 == 0 {
                return Ok(value);
            }
        }
        Err(self.invalid())
    }
    fn lua54_int(&mut self) -> Result<u64, LuaDecodeError> {
        let mut n: u64 = 0;
        for _ in 0..10 {
            let b = self.byte()?;
            n = n
                .checked_mul(128)
                .and_then(|n| n.checked_add(u64::from(b & 127)))
                .ok_or_else(|| self.invalid())?;
            if b & 128 != 0 {
                return Ok(n);
            }
        }
        Err(self.invalid())
    }
    pub(crate) fn count(&mut self) -> Result<usize, LuaDecodeError> {
        let n = if self.header.version == Version::Lua54 {
            self.lua54_int()?
        } else {
            self.fixed(self.header.int_size)?
        };
        usize::try_from(n).map_err(|_| self.invalid())
    }
    fn string(&mut self) -> Result<&'a [u8], LuaDecodeError> {
        self.string_opt()?.ok_or_else(|| self.invalid())
    }
    pub(crate) fn string_opt(&mut self) -> Result<Option<&'a [u8]>, LuaDecodeError> {
        let size = match self.header.version {
            Version::Lua54 => self.lua54_int()?,
            Version::Lua53 => {
                let b = self.byte()?;
                if b == 255 {
                    self.fixed(self.header.size_t_size)?
                } else {
                    u64::from(b)
                }
            }
            _ => self.fixed(self.header.size_t_size)?,
        };
        if size == 0 {
            return Ok(None);
        }
        let len = usize::try_from(size.checked_sub(1).ok_or_else(|| self.invalid())?)
            .map_err(|_| self.invalid())?;
        let value = self.take(len)?;
        if matches!(self.header.version, Version::Lua51 | Version::Lua52) && self.byte()? != 0 {
            return Err(self.invalid());
        }
        Ok(Some(value))
    }
    fn table_value(
        &mut self,
        strings: &mut u64,
        limits: &architectura_core::ResourceLimits,
    ) -> Result<LuaConstant<'a>, LuaDecodeError> {
        Ok(match self.uleb()? {
            0 => LuaConstant::Nil,
            1 => LuaConstant::Boolean(false),
            2 => LuaConstant::Boolean(true),
            3 => LuaConstant::JitInteger(self.uleb()? as u32 as i32),
            4 => {
                let lo = self.uleb()?;
                LuaConstant::Number {
                    bits: lo | self.uleb()? << 32,
                    width: 64,
                }
            }
            tag => {
                let bytes = self.take((tag - 5) as usize)?;
                budget(
                    strings,
                    bytes.len(),
                    architectura_core::ResourceKind::StringBytes,
                    limits,
                )?;
                LuaConstant::String(bytes)
            }
        })
    }
}
