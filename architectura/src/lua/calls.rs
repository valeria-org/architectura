//! Call-frame operands; the instruction's dataflow and control live in ASEM.
use crate::lua::{
    normalize::{immediate, slot},
    LuaInsn, LuaModule, LUA_FRAME,
};
use architectura_core::InsnView;
use architectura_core::OperandView;
use flua::{Code, Version};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallRoute {
    Call,
    TailCall,
    Return,
    Vararg,
    VarargPrep,
    IteratorLegacy,
    Iterator,
    Iterator54,
    IteratorJit,
    IteratorJitFr2,
    IteratorJitSpecial,
}
impl CallRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Call => "FRAME_CALL",
            Self::TailCall => "FRAME_TAIL_CALL",
            Self::Return => "FRAME_RETURN",
            Self::Vararg => "FRAME_VARARG",
            Self::VarargPrep => "FRAME_VARARG_PREP",
            Self::IteratorLegacy => "FRAME_ITERATOR_LEGACY",
            Self::Iterator => "FRAME_ITERATOR",
            Self::Iterator54 => "FRAME_ITERATOR54",
            Self::IteratorJit => "FRAME_ITERATOR_JIT",
            Self::IteratorJitFr2 => "FRAME_ITERATOR_JIT_FR2",
            Self::IteratorJitSpecial => "FRAME_ITERATOR_JIT_SPECIAL",
        }
    }
}
/// Wire value used by existing opaque frame services for an unbounded count.
pub(crate) const OPEN: u64 = u64::MAX;

/// A zero encoded count is open, not an empty fixed window. Open sources
/// read through the active top; open destinations accept every produced value.
#[derive(Clone, Copy)]
pub(crate) enum WindowSize {
    Fixed(u32),
    ThroughTop,
}

impl WindowSize {
    fn from_count_plus_one(encoded: u32) -> Self {
        encoded.checked_sub(1).map_or(Self::ThroughTop, Self::Fixed)
    }

    pub(crate) fn abi_count(self) -> u64 {
        match self {
            Self::Fixed(count) => u64::from(count),
            Self::ThroughTop => OPEN,
        }
    }
}

#[derive(Clone, Copy)]
enum InputCount {
    Span(WindowSize),
    /// CALLM/CALLMT/RETM append the previous actual result count to a
    /// fixed prefix. MULTRES is not the frame top (including on FR2).
    PlusMultres(u32),
}

impl InputCount {
    fn abi_count(self) -> u64 {
        match self {
            Self::Span(size) => size.abi_count(),
            Self::PlusMultres(prefix) => u64::from(prefix),
        }
    }

    fn uses_multres(self) -> bool {
        matches!(self, Self::PlusMultres(_))
    }
}

pub(crate) struct InputWindow {
    base: u32,
    count: InputCount,
}

pub(crate) struct OutputWindow {
    base: u32,
    count: WindowSize,
}

include!(concat!(env!("OUT_DIR"), "/lua/call_operands.rs"));

pub(crate) fn normalize(
    i: &LuaInsn,
    m: Option<&LuaModule<'_>>,
    prototype: usize,
    legacy_iterator_continuation: impl FnOnce() -> u64,
) -> Option<(CallRoute, Vec<OperandView>)> {
    let r = i.instruction();
    let v = r.version();
    let a = r.a().unwrap_or(0);
    match r.code() {
        Code::Tforcall | Code::LjIterc | Code::LjItern | Code::Tforloop
            if r.code() != Code::Tforloop || v == Version::Lua51 =>
        {
            let jit = v.is_luajit();
            let fr2 = jit && m?.header().flags & 8 != 0;
            let source = if jit { a.checked_sub(3)? } else { a };
            let scratch = if jit {
                a
            } else {
                a + if v == Version::Lua54 { 4 } else { 3 }
            };
            let offset = 1 + u32::from(fr2);
            let wanted = if jit { r.b()?.checked_sub(1)? } else { r.c()? };
            let route = if jit {
                if fr2 {
                    CallRoute::IteratorJitFr2
                } else {
                    CallRoute::IteratorJit
                }
            } else if v == Version::Lua51 {
                CallRoute::IteratorLegacy
            } else if v == Version::Lua54 {
                CallRoute::Iterator54
            } else {
                CallRoute::Iterator
            };
            let return_to = i.next_address();
            let iterator = IteratorCall {
                prototype,
                generator: source,
                state: source + 1,
                control: source + 2,
                output: OutputWindow {
                    base: scratch,
                    count: WindowSize::Fixed(wanted),
                },
                arg1: scratch + offset,
                arg2: scratch + offset + 1,
                gap: scratch + 1,
                return_to,
                continuation: if route == CallRoute::IteratorLegacy {
                    legacy_iterator_continuation()
                } else {
                    return_to
                },
            };
            Some((route, iterator.operands()))
        }
        Code::Call
        | Code::Tailcall
        | Code::LjCall
        | Code::LjCallm
        | Code::LjCallt
        | Code::LjCallmt => {
            let jit = v.is_luajit();
            let tail = matches!(r.code(), Code::Tailcall | Code::LjCallt | Code::LjCallmt);
            let multiple = matches!(r.code(), Code::LjCallm | Code::LjCallmt);
            let argument_offset = if jit {
                1 + u32::from(m?.header().flags & 8 != 0)
            } else {
                1
            };
            let encoded = if jit {
                if tail {
                    r.d()?
                } else {
                    r.c()?
                }
            } else {
                r.b()?
            };
            let input = InputWindow {
                base: a + argument_offset,
                count: if multiple {
                    InputCount::PlusMultres(encoded)
                } else {
                    InputCount::Span(WindowSize::from_count_plus_one(encoded))
                },
            };
            let return_to = i.next_address();
            if tail {
                let operands = Tail {
                    prototype,
                    callable: a,
                    input,
                    close: v != Version::Lua54 && !jit,
                    return_to,
                    early_close: v == Version::Lua54 && r.k() == Some(true),
                    legacy_continuation: matches!(
                        v,
                        Version::Lua51 | Version::Lua52 | Version::Lua53
                    ),
                };
                Some((CallRoute::TailCall, operands.operands()))
            } else {
                let operands = Call {
                    prototype,
                    callable: a,
                    input,
                    output: OutputWindow {
                        base: a,
                        count: WindowSize::from_count_plus_one(if jit { r.b()? } else { r.c()? }),
                    },
                    return_to,
                };
                Some((CallRoute::Call, operands.operands()))
            }
        }
        Code::Return
        | Code::Return0
        | Code::Return1
        | Code::LjRet
        | Code::LjRet0
        | Code::LjRet1
        | Code::LjRetm => {
            let count = match r.code() {
                Code::Return0 | Code::LjRet0 => InputCount::Span(WindowSize::Fixed(0)),
                Code::Return1 | Code::LjRet1 => InputCount::Span(WindowSize::Fixed(1)),
                Code::LjRetm => InputCount::PlusMultres(r.d()?),
                _ => InputCount::Span(WindowSize::from_count_plus_one(if v.is_luajit() {
                    r.d()?
                } else {
                    r.b()?
                })),
            };
            let operands = Returning {
                prototype,
                input: InputWindow { base: a, count },
                close: if v == Version::Lua54 {
                    r.code() == Code::Return && r.k() == Some(true)
                } else {
                    !v.is_luajit()
                },
            };
            Some((CallRoute::Return, operands.operands()))
        }
        Code::Vararg | Code::LjVarg => {
            let encoded = if v == Version::Lua54 { r.c()? } else { r.b()? };
            let operands = Varargs {
                prototype,
                output: OutputWindow {
                    base: a,
                    count: WindowSize::from_count_plus_one(encoded),
                },
            };
            Some((CallRoute::Vararg, operands.operands()))
        }
        Code::Varargprep => Some((CallRoute::VarargPrep, Prepare { prototype }.operands())),
        _ => None,
    }
}
