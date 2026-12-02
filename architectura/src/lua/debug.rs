//! Debug/container consistency, in addition to fLUA's structural parsing.
//! Layouts: <https://www.lua.org/source/5.4/lundump.c.html> and older versions.
//! Line reconstruction: <https://www.lua.org/source/5.4/ldebug.c.html>.
//! LuaJIT local kinds and PC convention: upstream lj_debug.c / lj_debug.h.
use crate::lua::{constants::Reader, LuaDecodeError};
use architectura_core::{ResourceKind, ResourceLimits};
use flua::{Chunk, Prototype, Version};
use std::{cmp::Reverse, collections::BinaryHeap};

/// Validated source and variable metadata for one serialized prototype. Empty lines
/// mean the chunk omitted line information; line zero remains a real entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LuaDebugInfo {
    pub first_line: u32,
    pub last_line: u32,
    pub(crate) lines: Vec<u32>,
    pub(crate) locals: Vec<Local>,
    pub(crate) upvalue_names: Vec<Option<Vec<u8>>>,
    local_pc_offset: u32,
}
/// LuaJIT's compact internal loop-variable identifiers. These are distinct
/// from user names that happen to contain the same bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LuaJitLocalName {
    ForIndex,
    ForLimit,
    ForStep,
    ForGenerator,
    ForState,
    ForControl,
}
impl LuaJitLocalName {
    pub fn as_bytes(self) -> &'static [u8] {
        match self {
            Self::ForIndex => b"(for index)",
            Self::ForLimit => b"(for limit)",
            Self::ForStep => b"(for step)",
            Self::ForGenerator => b"(for generator)",
            Self::ForState => b"(for state)",
            Self::ForControl => b"(for control)",
        }
    }
}
/// A retained local name, preserving LuaJIT's internal-name encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LuaLocalName<'a> {
    Named(&'a [u8]),
    LuaJitInternal(LuaJitLocalName),
}
impl<'a> LuaLocalName<'a> {
    pub fn as_bytes(self) -> &'a [u8] {
        match self {
            Self::Named(name) => name,
            Self::LuaJitInternal(name) => name.as_bytes(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
enum LocalName {
    Named(Vec<u8>),
    LuaJitInternal(LuaJitLocalName),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Local {
    name: Option<LocalName>,
    start: u32,
    end: u32,
}
impl LuaDebugInfo {
    /// One line per serialized instruction word, in bytecode order.
    pub fn lines(&self) -> &[u32] {
        &self.lines
    }
    /// Local name at a zero-based register/serialized instruction-word PC.
    /// LuaJIT's implicit function header is excluded from this PC convention.
    /// Missing or stripped names return None; internal names use native bytes.
    pub fn local_name(&self, register: u32, pc: u32) -> Option<&[u8]> {
        self.local_name_kind(register, pc)
            .map(LuaLocalName::as_bytes)
    }
    /// Like `local_name`, distinguishing user names from LuaJIT's compact
    /// internal loop-variable names, even when their displayed bytes match.
    pub fn local_name_kind(&self, register: u32, pc: u32) -> Option<LuaLocalName<'_>> {
        let pc = pc.checked_add(self.local_pc_offset)?;
        match self
            .locals
            .iter()
            .filter(|l| l.start <= pc && pc < l.end)
            .nth(register as usize)?
            .name
            .as_ref()?
        {
            LocalName::Named(name) => Some(LuaLocalName::Named(name)),
            LocalName::LuaJitInternal(name) => Some(LuaLocalName::LuaJitInternal(*name)),
        }
    }
    /// Upvalue debug name, preserving binary bytes. Missing/stripped names
    /// return None; an explicitly empty LuaJIT name returns Some(empty).
    pub fn upvalue_name(&self, index: u32) -> Option<&[u8]> {
        self.upvalue_names.get(index as usize)?.as_deref()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LuaSourceLocation<'a> {
    /// Binary chunk source name, without lossy UTF-8 conversion.
    pub source: Option<&'a [u8]>,
    pub line: u32,
}

pub(crate) struct Budget<'a> {
    pub rows: u64,
    pub strings: u64,
    pub limits: &'a ResourceLimits,
}
impl Budget<'_> {
    pub fn rows(&mut self, count: usize) -> Result<(), LuaDecodeError> {
        self.rows = self.rows.saturating_add(count as u64);
        self.limits
            .check(ResourceKind::DecodeRows, self.rows)
            .map_err(LuaDecodeError::Limit)
    }
    pub fn string(&mut self, value: Option<&[u8]>) -> Result<(), LuaDecodeError> {
        self.strings = self
            .strings
            .saturating_add(value.map_or(0, |s| s.len() as u64));
        self.limits
            .check(ResourceKind::StringBytes, self.strings)
            .map_err(LuaDecodeError::Limit)
    }
}
fn invalid(at: usize, detail: &'static str) -> LuaDecodeError {
    LuaDecodeError::invalid(at as u64, detail)
}
fn int(r: &mut Reader<'_>) -> Result<usize, LuaDecodeError> {
    let at = r.at;
    let value = r.count()?;
    if value > i32::MAX as usize {
        return Err(invalid(
            at,
            "debug/container integer exceeds the signed VM domain",
        ));
    }
    Ok(value)
}
pub(crate) fn root_start(chunk: &Chunk<'_>) -> usize {
    let h = chunk.header();
    match h.version {
        Version::Lua51 => 12,
        Version::Lua52 => 18,
        Version::Lua53 => 18 + usize::from(h.integer_size) + usize::from(h.number_size),
        Version::Lua54 => 16 + usize::from(h.integer_size) + usize::from(h.number_size),
        _ => unreachable!(),
    }
}
pub(crate) fn header(
    chunk: &Chunk<'_>,
    index: usize,
    start: usize,
    budget: &mut Budget<'_>,
) -> Result<LuaDebugInfo, LuaDecodeError> {
    let p = &chunk.prototypes()[index];
    let mut r = Reader {
        bytes: chunk.original_bytes(),
        at: start,
        header: *chunk.header(),
    };
    if r.header.version != Version::Lua52 {
        budget.string(r.string_opt()?)?;
    }
    let at = r.at;
    let first = int(&mut r)?;
    let last = int(&mut r)?;
    if first > last {
        return Err(invalid(at, "prototype source-line interval is reversed"));
    }
    r.take(if r.header.version == Version::Lua51 {
        4
    } else {
        3
    })?;
    if int(&mut r)? != p.instructions().len() || r.at != p.code_offset() {
        return Err(invalid(r.at, "prototype header/code inventory disagrees"));
    }
    Ok(LuaDebugInfo {
        first_line: first as u32,
        last_line: last as u32,
        lines: vec![],
        locals: vec![],
        upvalue_names: vec![],
        local_pc_offset: 0,
    })
}

pub(crate) fn puc(
    r: &mut Reader<'_>,
    p: &Prototype<'_>,
    first: usize,
    budget: &mut Budget<'_>,
    info: &mut LuaDebugInfo,
) -> Result<Vec<u32>, LuaDecodeError> {
    let at = r.at;
    let count = int(r)?;
    if count != 0 && count != p.instructions().len() {
        return Err(invalid(
            at,
            "debug line count must be zero or match the code word count",
        ));
    }
    budget.rows(count)?;
    let lines = if r.header.version == Version::Lua54 {
        lines54(r, count, first, budget)?
    } else {
        let mut lines = Vec::with_capacity(count);
        for _ in 0..count {
            let at = r.at;
            let line = r.fixed(4)?;
            if line > i32::MAX as u64 {
                return Err(invalid(at, "debug source line is negative"));
            }
            lines.push(line as u32);
        }
        lines
    };
    let locals = int(r)?;
    budget.rows(locals)?;
    let mut active = BinaryHeap::new();
    let mut previous_start = 0;
    for _ in 0..locals {
        let name = r.string_opt()?;
        budget.string(name)?;
        let at = r.at;
        let start = int(r)?;
        let end = int(r)?;
        if start < previous_start || start > end || end > p.instructions().len() {
            return Err(invalid(
                at,
                "debug local lifetime is unordered or outside the code",
            ));
        }
        previous_start = start;
        while active.peek().is_some_and(|&Reverse(end)| end <= start) {
            active.pop();
        }
        if start != end {
            active.push(Reverse(end));
        }
        if active.len() > usize::from(p.max_stack_size) {
            return Err(invalid(
                at,
                "debug local lifetimes exceed the prototype frame",
            ));
        }
        info.locals.push(Local {
            name: name.map(|name| LocalName::Named(name.to_vec())),
            start: start as u32,
            end: end as u32,
        });
    }
    let at = r.at;
    let names = int(r)?;
    if names != 0 && names != p.upvalue_count as usize {
        return Err(invalid(
            at,
            "debug upvalue-name count disagrees with the capture inventory",
        ));
    }
    budget.rows(names)?;
    for _ in 0..names {
        let name = r.string_opt()?;
        budget.string(name)?;
        info.upvalue_names.push(name.map(<[u8]>::to_vec));
    }
    Ok(lines)
}

fn add_line(line: &mut i64, delta: u8, at: usize) -> Result<(), LuaDecodeError> {
    *line += i64::from(delta as i8);
    if !(0..=i64::from(i32::MAX)).contains(line) {
        return Err(invalid(
            at,
            "debug line deltas overflow the nonnegative signed line domain",
        ));
    }
    Ok(())
}
fn lines54(
    r: &mut Reader<'_>,
    count: usize,
    first: usize,
    budget: &mut Budget<'_>,
) -> Result<Vec<u32>, LuaDecodeError> {
    let start = r.at;
    let deltas = r.take(count)?;
    let at = r.at;
    let absolute = int(r)?;
    if absolute > count {
        return Err(invalid(at, "absolute-line records exceed the line table"));
    }
    budget.rows(absolute)?;
    let mut markers = deltas.iter().enumerate().filter(|(_, d)| **d == 0x80);
    let mut next = 0;
    let mut line = first as i64;
    let mut lines = Vec::with_capacity(count);
    for ordinal in 0..absolute {
        let at = r.at;
        let pc = int(r)?;
        let source = int(r)?;
        if markers.next().map(|(pc, _)| pc) != Some(pc) {
            return Err(invalid(
                at,
                "absolute-line PC must match its ordered line-table marker",
            ));
        }
        // getbaseline's pc/128-1 estimate must never select an absent or
        // future anchor. Smaller compiler intervals are also admissible.
        if ordinal == 0 && pc >= 256
            || ordinal > 0 && (ordinal + 1) * 128 < count && pc > (ordinal + 1) * 128
        {
            return Err(invalid(
                at,
                "absolute-line anchors do not support the standard VM lookup interval",
            ));
        }
        for (offset, &delta) in deltas[next..pc].iter().enumerate() {
            add_line(&mut line, delta, start + next + offset)?;
            lines.push(line as u32);
        }
        line = source as i64;
        lines.push(source as u32);
        next = pc + 1;
    }
    if markers.next().is_some() || absolute != 0 && absolute < count.saturating_sub(1) / 128 {
        return Err(invalid(
            at,
            "absolute-line records are missing for the line table",
        ));
    }
    for (offset, &delta) in deltas[next..].iter().enumerate() {
        add_line(&mut line, delta, start + next + offset)?;
        lines.push(line as u32);
    }
    Ok(lines)
}

// LuaJIT layouts and consumers: pinned lj_bcread.c, lj_debug.c and
// lua-rs/src/bcdump/read.rs. PCs include the implicit FUNCF/FUNCV at zero.
pub(crate) fn jit(
    chunk: &Chunk<'_>,
    ends: &[usize],
    budget: &mut Budget<'_>,
) -> Result<Vec<LuaDebugInfo>, LuaDecodeError> {
    let mut r = Reader {
        bytes: chunk.original_bytes(),
        at: 4,
        header: *chunk.header(),
    };
    let flags = r.uleb32()?;
    if flags & 2 == 0 {
        let len = r.uleb32()? as usize;
        budget.string(Some(r.take(len)?))?;
    }
    let mut heights = Vec::with_capacity(chunk.prototypes().len());
    let mut info = Vec::with_capacity(chunk.prototypes().len());
    for (index, p) in chunk.prototypes().iter().enumerate() {
        let height = p
            .children()
            .iter()
            .map(|&child| heights[child])
            .max()
            .unwrap_or(0)
            + 1;
        budget
            .limits
            .check(ResourceKind::NestingDepth, height)
            .map_err(LuaDecodeError::Limit)?;
        heights.push(height);
        let len = r.uleb32()? as usize;
        let end = r.at.checked_add(len).ok_or_else(|| r.invalid())?;
        r.take(4)?;
        r.uleb32()?;
        r.uleb32()?; // GC and numeric constants
        let words = r.uleb32()? as usize;
        let debug = if flags & 2 == 0 {
            r.uleb32()? as usize
        } else {
            0
        };
        let (first, span) = if debug != 0 {
            (r.uleb32()?, r.uleb32()?)
        } else {
            (0, 0)
        };
        if r.at != p.code_offset()
            || words != p.instructions().len()
            || ends[index].checked_add(debug) != Some(end)
        {
            return Err(invalid(r.at, "LuaJIT debug/container inventory disagrees"));
        }
        let mut debug_info = LuaDebugInfo {
            first_line: first,
            local_pc_offset: 1,
            ..LuaDebugInfo::default()
        };
        if debug != 0 {
            let mut blob = Reader {
                bytes: r.bytes.get(..end).ok_or_else(|| r.invalid())?,
                at: ends[index],
                header: r.header,
            };
            jit_blob(&mut blob, p, first, span, budget, &mut debug_info)?;
            if blob.at != end {
                return Err(invalid(blob.at, "data follows the LuaJIT debug terminator"));
            }
        }
        info.push(debug_info);
        r.at = end;
    }
    if r.uleb32()? != 0 || r.at != r.bytes.len() {
        return Err(invalid(
            r.at,
            "LuaJIT prototype inventory does not end at the container boundary",
        ));
    }
    Ok(info)
}
fn cstring<'a>(r: &mut Reader<'a>) -> Result<&'a [u8], LuaDecodeError> {
    let at = r.at;
    let len = r
        .bytes
        .get(at..)
        .and_then(|s| s.iter().position(|&b| b == 0))
        .ok_or_else(|| invalid(at, "unterminated LuaJIT debug name"))?;
    let value = r.take(len)?;
    r.byte()?;
    Ok(value)
}
fn jit_blob(
    r: &mut Reader<'_>,
    p: &Prototype<'_>,
    first: u32,
    span: u32,
    budget: &mut Budget<'_>,
    info: &mut LuaDebugInfo,
) -> Result<(), LuaDecodeError> {
    if first
        .checked_add(span)
        .is_none_or(|last| last > i32::MAX as u32)
    {
        return Err(invalid(
            r.at,
            "LuaJIT debug source interval exceeds the nonnegative signed line domain",
        ));
    }
    info.last_line = first + span;
    let width = if span < 256 {
        1
    } else if span < 65536 {
        2
    } else {
        4
    };
    budget.rows(p.instructions().len())?;
    let mut lines = Vec::with_capacity(p.instructions().len());
    for _ in p.instructions() {
        let at = r.at;
        let delta = r.fixed(width)?;
        if delta > u64::from(span) {
            return Err(invalid(
                at,
                "LuaJIT debug line offset exceeds the source interval",
            ));
        }
        lines.push(first + delta as u32);
    }
    budget.rows(p.upvalue_count as usize)?;
    for _ in 0..p.upvalue_count {
        let name = cstring(r)?;
        budget.string(Some(name))?;
        info.upvalue_names.push(Some(name.to_vec()));
    }
    let mut last = 0u32;
    let mut active = BinaryHeap::new();
    loop {
        let at = r.at;
        let name = r.byte()?;
        if name == 0 {
            break;
        }
        budget.rows(1)?;
        let name = if name >= 7 {
            r.at = at;
            let name = cstring(r)?;
            budget.string(Some(name))?;
            LocalName::Named(name.to_vec())
        } else {
            LocalName::LuaJitInternal(match name {
                1 => LuaJitLocalName::ForIndex,
                2 => LuaJitLocalName::ForLimit,
                3 => LuaJitLocalName::ForStep,
                4 => LuaJitLocalName::ForGenerator,
                5 => LuaJitLocalName::ForState,
                6 => LuaJitLocalName::ForControl,
                _ => unreachable!(),
            })
        };
        let delta = r.uleb32()?;
        let len = r.uleb32()?;
        let start = last
            .checked_add(delta)
            .ok_or_else(|| invalid(at, "LuaJIT debug local start PC overflows"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| invalid(at, "LuaJIT debug local end PC overflows"))?;
        if end as u64 > p.instructions().len() as u64 + 1 {
            return Err(invalid(
                at,
                "LuaJIT debug local lifetime exceeds the code including its function header",
            ));
        }
        last = start;
        while active.peek().is_some_and(|&Reverse(end)| end <= start) {
            active.pop();
        }
        if start != end {
            active.push(Reverse(end));
        }
        if active.len() > usize::from(p.max_stack_size) {
            return Err(invalid(
                at,
                "LuaJIT debug local lifetimes exceed the prototype frame",
            ));
        }
        info.locals.push(Local {
            name: Some(name),
            start,
            end,
        });
    }
    info.lines = lines;
    Ok(())
}
