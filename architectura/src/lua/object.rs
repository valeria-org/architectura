//! Object-service route selection. ASEM defines each instruction's dataflow;
//! the optional concrete runtime owns stable handles, strings and tables.
use architectura_core::OperandView;
use flua::{Code, Operand, Version};

use crate::lua::{
    normalize::{boxed, immediate, semantic_operand, slot},
    LuaInsn, LuaModule, FLOAT_TAG, INTEGER_TAG,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjectRoute {
    Constant,
    Length,
    LengthGuard,
    Concat,
    NewTable,
    DuplicateTable,
    StoreList,
    GetTable,
    SetTable,
    RawGetTable,
    RawSetTable,
    RawTableGuard,
    SelfOp,
    GetGlobal,
    SetGlobal,
    GetUpvalue,
    SetUpvalue,
    GetUpTable,
    SetUpTable,
    Closure,
    CloseUpvalues,
    CloseJump,
    MarkClose,
    CloseScope,
    IteratorPrep54,
}
impl ObjectRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "OBJECT_CONSTANT",
            Self::Length => "OBJECT_LENGTH",
            Self::LengthGuard => "OBJECT_LENGTH_GUARD",
            Self::Concat => "OBJECT_CONCAT",
            Self::NewTable => "OBJECT_NEW_TABLE",
            Self::DuplicateTable => "OBJECT_DUPLICATE_TABLE",
            Self::StoreList => "OBJECT_STORE_LIST",
            Self::GetTable => "OBJECT_GET_TABLE",
            Self::SetTable => "OBJECT_SET_TABLE",
            Self::RawGetTable => "OBJECT_RAW_GET_TABLE",
            Self::RawSetTable => "OBJECT_RAW_SET_TABLE",
            Self::RawTableGuard => "OBJECT_RAW_TABLE_GUARD",
            Self::SelfOp => "OBJECT_SELF",
            Self::GetGlobal => "OBJECT_GET_GLOBAL",
            Self::SetGlobal => "OBJECT_SET_GLOBAL",
            Self::GetUpvalue => "OBJECT_GET_UPVALUE",
            Self::SetUpvalue => "OBJECT_SET_UPVALUE",
            Self::GetUpTable => "OBJECT_GET_UP_TABLE",
            Self::SetUpTable => "OBJECT_SET_UP_TABLE",
            Self::Closure => "OBJECT_CLOSURE",
            Self::CloseUpvalues => "OBJECT_CLOSE_UPVALUES",
            Self::CloseJump => "OBJECT_CLOSE_JUMP",
            Self::MarkClose => "OBJECT_MARK_CLOSE",
            Self::CloseScope => "OBJECT_CLOSE_SCOPE",
            Self::IteratorPrep54 => "OBJECT_ITERATOR_PREP54",
        }
    }
}

fn new_table_capacity(original: &LuaInsn) -> Option<(u64, u64)> {
    let raw = original.instruction();
    if raw.version().is_luajit() {
        // TNEW's low 11 bits are the non-inclusive array size. 0x7ff is
        // remapped by the VM to 0x801; the upper five bits are hash bits.
        let d = raw.d().unwrap_or(0);
        let array = match d & 0x7ff {
            0x7ff => 0x801,
            size => size,
        };
        let hash_bits = d >> 11;
        return Some((
            u64::from(array),
            if hash_bits == 0 { 0 } else { 1u64 << hash_bits },
        ));
    }
    if raw.version() == Version::Lua54 {
        let b = raw.b().unwrap_or(0);
        let c = u64::from(raw.c().unwrap_or(0));
        let extra = if raw.k() == Some(true) {
            u64::from(original.payload().first()?.ax()?) << 8
        } else {
            0
        };
        let hash = if b == 0 {
            0
        } else {
            1u64.checked_shl(b - 1).unwrap_or(u64::MAX)
        };
        return Some((c + extra, hash));
    }
    let array = crate::lua::verify::floating_byte_size(raw.b().unwrap_or(0));
    let hash_hint = crate::lua::verify::floating_byte_size(raw.c().unwrap_or(0));
    let hash = if hash_hint == 0 {
        0
    } else {
        hash_hint.next_power_of_two()
    };
    Some((array, hash))
}

pub(crate) fn normalize(
    original: &LuaInsn,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
) -> Option<(ObjectRoute, Vec<OperandView>)> {
    let raw = original.instruction();
    let v = raw.version();
    let a = raw.a().unwrap_or(0);
    let proto = immediate(prototype as u64);
    if let Some(operands) = crate::lua::lists::normalize(original, module, prototype) {
        return Some((ObjectRoute::StoreList, operands));
    }
    // A constant with no scalar box is resolved through the retained module.
    // `kind=1` lets the ASEM row resolve the pool reference before its service.
    let value = |operand| match operand {
        Operand::Register(r) => Some((slot(r), immediate(0))),
        Operand::Constant(k) | Operand::StringConstant(k) => {
            let scalar = module
                .and_then(|m| m.constants(prototype))
                .and_then(|p| p.values.get(k as usize))
                .and_then(|k| k.boxed_bits());
            Some(scalar.map_or_else(
                || (boxed(u128::from(k)), immediate(1)),
                |k| (boxed(k), immediate(0)),
            ))
        }
        Operand::NumberConstant(k) => module
            .and_then(|m| m.constants(prototype))
            .and_then(|p| p.numbers.get(k as usize))
            .and_then(|c| c.boxed_bits())
            .map(|v| (boxed(v), immediate(0))),
        Operand::Primitive(k) => match k {
            0 => Some(0),
            1 => Some(crate::lua::FALSE_VALUE),
            2 => Some(crate::lua::TRUE_VALUE),
            _ => None,
        }
        .map(|v| (boxed(v), immediate(0))),
        _ => None,
    };
    let frame = OperandView::Register(crate::lua::LUA_FRAME);
    if v == Version::Lua54 && matches!(raw.code(), Code::Tbc | Code::Close | Code::Tforprep) {
        let (route, first) = match raw.code() {
            Code::Tbc => (ObjectRoute::MarkClose, a),
            Code::Close => (ObjectRoute::CloseScope, a),
            _ => (ObjectRoute::IteratorPrep54, a + 3),
        };
        let mut operands = vec![frame, proto, immediate(u64::from(first))];
        if raw.code() == Code::Tforprep {
            operands.push(immediate(original.branch_target()?));
        }
        return Some((route, operands));
    }
    if matches!(raw.code(), Code::Concat | Code::LjCat) {
        let (first, count) = if v == Version::Lua54 {
            (a, raw.b()?)
        } else {
            (raw.b()?, raw.c()?.checked_sub(raw.b()?)? + 1)
        };
        return Some((
            ObjectRoute::Concat,
            vec![
                slot(a),
                frame,
                proto,
                slot(first),
                immediate(u64::from(count)),
            ],
        ));
    }
    if matches!(raw.code(), Code::Len | Code::LjLen) {
        let source = if v.is_luajit() { raw.d()? } else { raw.b()? };
        return Some((ObjectRoute::Length, vec![slot(a), slot(source)]));
    }
    if raw.code() == Code::LjTdup {
        return Some((
            ObjectRoute::DuplicateTable,
            vec![slot(a), proto, immediate(u64::from(raw.d().unwrap()))],
        ));
    }
    if matches!(raw.code(), Code::Getupval | Code::LjUget) {
        let index = if v.is_luajit() {
            raw.d().unwrap()
        } else {
            raw.b().unwrap()
        };
        return Some((
            ObjectRoute::GetUpvalue,
            vec![slot(a), frame, proto, immediate(u64::from(index))],
        ));
    }
    if matches!(
        raw.code(),
        Code::Setupval | Code::LjUsetv | Code::LjUsets | Code::LjUsetn | Code::LjUsetp
    ) {
        let (index, source) = if v.is_luajit() {
            (a, semantic_operand(raw, 1))
        } else {
            (raw.b().unwrap(), semantic_operand(raw, 0))
        };
        let (source, constant) = value(source)?;
        return Some((
            ObjectRoute::SetUpvalue,
            vec![frame, proto, immediate(u64::from(index)), source, constant],
        ));
    }
    if matches!(raw.code(), Code::Closure | Code::LjFnew) {
        let module = module?;
        let child = if v.is_luajit() {
            let crate::lua::LuaConstant::Prototype(child) = module
                .constants(prototype)?
                .values
                .get(raw.d().unwrap() as usize)?
            else {
                return None;
            };
            *child
        } else {
            *module.prototypes()[prototype]
                .children()
                .get(raw.bx().unwrap() as usize)?
        };
        return Some((
            ObjectRoute::Closure,
            vec![
                slot(a),
                frame,
                proto,
                immediate(child as u64),
                immediate(raw.ip()),
            ],
        ));
    }
    if raw.code() == Code::Close && v == Version::Lua51 {
        return Some((
            ObjectRoute::CloseUpvalues,
            vec![frame, proto, immediate(u64::from(a))],
        ));
    }
    if raw.code() == Code::LjUclo
        || raw.code() == Code::Jmp && matches!(v, Version::Lua52 | Version::Lua53) && a > 0
    {
        let level = if v.is_luajit() { a } else { a - 1 };
        return Some((
            ObjectRoute::CloseJump,
            vec![
                frame,
                proto,
                immediate(u64::from(level)),
                immediate(original.branch_target()?),
            ],
        ));
    }
    let constant = match raw.code() {
        Code::Loadk => raw.bx(),
        Code::Loadkx => original.payload()[0].ax(),
        Code::LjKstr | Code::LjKcdata => raw.d(),
        _ => None,
    };
    if let Some(index) = constant {
        return Some((
            ObjectRoute::Constant,
            vec![slot(a), proto, immediate(u64::from(index))],
        ));
    }
    let (route, object, key, data) = match raw.code() {
        Code::Gettabup => (
            ObjectRoute::GetUpTable,
            immediate(u64::from(raw.b().unwrap())),
            semantic_operand(raw, 2),
            None,
        ),
        Code::Settabup => (
            ObjectRoute::SetUpTable,
            immediate(u64::from(a)),
            semantic_operand(raw, 1),
            Some(semantic_operand(raw, 2)),
        ),
        Code::Newtable | Code::LjTnew => {
            let (array, hash) = new_table_capacity(original)?;
            return Some((
                ObjectRoute::NewTable,
                vec![slot(a), immediate(array), immediate(hash)],
            ));
        }
        Code::Gettable | Code::Getfield | Code::LjTgetv | Code::LjTgets => (
            ObjectRoute::GetTable,
            slot(raw.b().unwrap()),
            semantic_operand(raw, 2),
            None,
        ),
        Code::Geti => (
            ObjectRoute::GetTable,
            slot(raw.b().unwrap()),
            Operand::None,
            None,
        ),
        Code::Seti => (
            ObjectRoute::SetTable,
            slot(a),
            Operand::None,
            Some(semantic_operand(raw, 2)),
        ),
        Code::LjTgetr => (
            ObjectRoute::RawGetTable,
            slot(raw.b().unwrap()),
            semantic_operand(raw, 2),
            None,
        ),
        Code::LjTgetb => (
            ObjectRoute::GetTable,
            slot(raw.b().unwrap()),
            Operand::None,
            None,
        ),
        Code::Settable | Code::Setfield | Code::LjTsetv | Code::LjTsets => {
            if v.is_luajit() {
                (
                    ObjectRoute::SetTable,
                    slot(raw.b().unwrap()),
                    semantic_operand(raw, 2),
                    Some(semantic_operand(raw, 0)),
                )
            } else {
                (
                    ObjectRoute::SetTable,
                    slot(a),
                    semantic_operand(raw, 1),
                    Some(semantic_operand(raw, 2)),
                )
            }
        }
        Code::LjTsetr => (
            ObjectRoute::RawSetTable,
            slot(raw.b().unwrap()),
            semantic_operand(raw, 2),
            Some(semantic_operand(raw, 0)),
        ),
        Code::LjTsetb => (
            ObjectRoute::SetTable,
            slot(raw.b().unwrap()),
            Operand::None,
            Some(semantic_operand(raw, 0)),
        ),
        Code::SelfOp => (
            ObjectRoute::SelfOp,
            slot(raw.b().unwrap()),
            semantic_operand(raw, 2),
            None,
        ),
        Code::Getglobal | Code::LjGget => (
            ObjectRoute::GetGlobal,
            boxed(0),
            semantic_operand(raw, 1),
            None,
        ),
        Code::Setglobal | Code::LjGset => (
            ObjectRoute::SetGlobal,
            boxed(0),
            semantic_operand(raw, 1),
            Some(semantic_operand(raw, 0)),
        ),
        _ => return None,
    };
    let (key, key_constant) = if matches!(raw.code(), Code::Geti | Code::Seti) {
        let index = if raw.code() == Code::Geti {
            raw.c().unwrap()
        } else {
            raw.b().unwrap()
        };
        (boxed(INTEGER_TAG | u128::from(index)), immediate(0))
    } else if matches!(raw.code(), Code::LjTgetb | Code::LjTsetb) {
        (
            boxed(FLOAT_TAG | u128::from((raw.c().unwrap() as f64).to_bits())),
            immediate(0),
        )
    } else {
        value(key)?
    };
    let (data, data_constant) = data
        .and_then(value)
        .unwrap_or((boxed(INTEGER_TAG), immediate(0)));
    // Uniform operands: destination, receiver, key, value, prototype,
    // key/value pool-reference flags, and SELF's second destination.
    Some((
        route,
        vec![
            slot(a),
            object,
            key,
            data,
            proto,
            key_constant,
            data_constant,
            slot(if route == ObjectRoute::SelfOp {
                a + 1
            } else {
                a
            }),
            OperandView::Register(crate::lua::LUA_FRAME),
        ],
    ))
}
