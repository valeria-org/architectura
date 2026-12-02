//! Table-list operand selection; dynamic ranges and writes have ASEM contracts.
use crate::lua::{
    normalize::{immediate, slot},
    LuaInsn, LuaModule, LUA_FRAME,
};
use architectura_core::{InsnView, OperandView};
use flua::{Code, Version};

pub(crate) fn block(i: &LuaInsn) -> u64 {
    let raw = i.instruction();
    if raw.c() != Some(0) {
        u64::from(raw.c().unwrap())
    } else if raw.version() == Version::Lua51 {
        u64::from(i.payload()[0].word())
    } else {
        u64::from(i.payload()[0].ax().unwrap())
    }
}
pub(crate) fn normalize(
    i: &LuaInsn,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
) -> Option<Vec<OperandView>> {
    let raw = i.instruction();
    let v = raw.version();
    let a = raw.a()?;
    let (table, source, first, count, options, top, multiple) = if raw.code() == Code::LjTsetm {
        let constant = module?
            .constants(prototype)?
            .numbers
            .get(raw.d()? as usize)?;
        let start = match constant {
            crate::lua::LuaConstant::Number { bits, width: 64 } => *bits as u32,
            crate::lua::LuaConstant::JitInteger(value) => *value as u32,
            _ => return None,
        };
        (a.checked_sub(1)?, a, u64::from(start), 0, 1 | 2 | 8, 0, 1)
    } else if raw.code() == Code::Setlist {
        let b = raw.b()?;
        let first = if v == Version::Lua54 {
            u64::from(raw.c()?)
                + i.payload()
                    .first()
                    .map_or(0, |p| u64::from(p.ax().unwrap()) * 256)
                + 1
        } else {
            (block(i) - 1) * 50 + 1
        };
        let top = match v {
            Version::Lua51 => u64::from(b == 0),
            Version::Lua52 | Version::Lua53 => 2,
            Version::Lua54 => u64::from(b != 0),
            _ => unreachable!(),
        };
        (
            a,
            a + 1,
            first,
            if b == 0 {
                crate::lua::calls::WindowSize::ThroughTop
            } else {
                crate::lua::calls::WindowSize::Fixed(b)
            }
            .abi_count(),
            if v == Version::Lua54 { 0 } else { 4 },
            top,
            0,
        )
    } else {
        return None;
    };
    Some(vec![
        OperandView::Register(LUA_FRAME),
        immediate(prototype as u64),
        slot(table),
        slot(source),
        immediate(first),
        immediate(count),
        immediate(options),
        immediate(top),
        immediate(multiple),
        immediate(i.next_address()),
    ])
}
