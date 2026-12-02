//! Capture metadata retained independently of debug upvalue names.
use crate::lua::{constants::Reader, LuaDecodeError};
use flua::{Chunk, Version};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureSource {
    Local(u32),
    Parent(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LuaCapture {
    pub source: CaptureSource,
    /// Lua 5.4 variable-kind byte; zero in other dialects.
    pub kind: u8,
    /// LuaJIT's immutable-local optimization hint. It does not prohibit USET.
    pub immutable: bool,
    /// Absolute serialized descriptor offset for diagnostics and auditing.
    pub offset: usize,
}

pub(crate) struct Inventory {
    pub captures: Vec<Vec<LuaCapture>>,
    pub debug: Vec<crate::lua::debug::LuaDebugInfo>,
}

pub(crate) fn inventory(
    chunk: &Chunk<'_>,
    ends: &[usize],
    initial_rows: u64,
    initial_strings: u64,
    limits: &architectura_core::ResourceLimits,
) -> Result<Inventory, LuaDecodeError> {
    let mut out = Inventory {
        captures: vec![Vec::new(); chunk.prototypes().len()],
        debug: vec![crate::lua::debug::LuaDebugInfo::default(); chunk.prototypes().len()],
    };
    let mut rows = initial_rows;
    for p in chunk.prototypes() {
        rows = rows.saturating_add(u64::from(p.upvalue_count));
        limits
            .check(architectura_core::ResourceKind::DecodeRows, rows)
            .map_err(LuaDecodeError::Limit)?;
    }
    if chunk.header().version.is_luajit() {
        for (i, p) in chunk.prototypes().iter().enumerate() {
            let mut r = Reader {
                bytes: chunk.original_bytes(),
                at: p.code_offset() + p.instructions().len() * 4,
                header: *chunk.header(),
            };
            for _ in 0..p.upvalue_count {
                let offset = r.at;
                let bits = r.fixed(2)? as u16;
                let local = bits & 0x8000 != 0;
                if bits & 0x3f00 != 0 || !local && bits & 0x4000 != 0 {
                    return Err(LuaDecodeError::invalid(
                        offset as u64,
                        "invalid LuaJIT capture descriptor",
                    ));
                }
                let index = u32::from(bits & 255);
                out.captures[i].push(LuaCapture {
                    source: if local {
                        CaptureSource::Local(index)
                    } else {
                        CaptureSource::Parent(index)
                    },
                    kind: 0,
                    immutable: bits & 0x4000 != 0,
                    offset,
                });
            }
        }
        let mut budget = crate::lua::debug::Budget {
            rows,
            strings: initial_strings,
            limits,
        };
        out.debug = crate::lua::debug::jit(chunk, ends, &mut budget)?;
    } else {
        let mut budget = crate::lua::debug::Budget {
            rows,
            strings: initial_strings,
            limits,
        };
        let end = tail(
            chunk,
            ends,
            chunk.root_index(),
            crate::lua::debug::root_start(chunk),
            1,
            &mut out,
            &mut budget,
        )?;
        if end != chunk.original_bytes().len() {
            return Err(LuaDecodeError::invalid(
                end as u64,
                "prototype tail does not end at the container boundary",
            ));
        }
    }
    Ok(out)
}

// fLUA already validated the recursive container. Constant end offsets let us
// walk the tails without decoding a second copy of constants or instructions.
fn tail(
    chunk: &Chunk<'_>,
    ends: &[usize],
    i: usize,
    start: usize,
    depth: u64,
    out: &mut Inventory,
    budget: &mut crate::lua::debug::Budget<'_>,
) -> Result<usize, LuaDecodeError> {
    budget
        .limits
        .check(architectura_core::ResourceKind::NestingDepth, depth)
        .map_err(LuaDecodeError::Limit)?;
    out.debug[i] = crate::lua::debug::header(chunk, i, start, budget)?;
    let p = &chunk.prototypes()[i];
    let v = chunk.header().version;
    let mut r = Reader {
        bytes: chunk.original_bytes(),
        at: ends[i],
        header: *chunk.header(),
    };
    if matches!(v, Version::Lua53 | Version::Lua54) {
        read_puc(&mut r, p.upvalue_count, &mut out.captures[i])?;
    }
    if r.count()? != p.children().len() {
        return Err(r.invalid());
    }
    for &child in p.children() {
        r.at = tail(chunk, ends, child, r.at, depth + 1, out, budget)?;
    }
    if v == Version::Lua52 {
        read_puc(&mut r, p.upvalue_count, &mut out.captures[i])?;
        budget.string(r.string_opt()?)?;
    }
    out.debug[i].lines = crate::lua::debug::puc(
        &mut r,
        p,
        out.debug[i].first_line as usize,
        budget,
        &mut out.debug[i],
    )?;
    Ok(r.at)
}
fn read_puc(
    r: &mut Reader<'_>,
    count: u32,
    captures: &mut Vec<LuaCapture>,
) -> Result<(), LuaDecodeError> {
    if r.count()? != count as usize {
        return Err(r.invalid());
    }
    for _ in 0..count {
        let offset = r.at;
        let local = r.byte()?;
        let index = u32::from(r.byte()?);
        let kind = if r.header.version == Version::Lua54 {
            r.byte()?
        } else {
            0
        };
        if local > 1 || kind > 3 {
            return Err(LuaDecodeError::invalid(
                offset as u64,
                "invalid PUC capture descriptor",
            ));
        }
        captures.push(LuaCapture {
            source: if local == 1 {
                CaptureSource::Local(index)
            } else {
                CaptureSource::Parent(index)
            },
            kind,
            immutable: false,
            offset,
        });
    }
    Ok(())
}
