//! Scalar route selection. The transformations themselves live in ASEM.
use crate::lua::normalize::{boxed, immediate, semantic_operand, slot};
use crate::lua::{
    LuaDecodeError, LuaFunction, LuaInsn, LuaModule, LuaRoute, FALSE_VALUE, FLOAT_TAG, INTEGER_TAG,
    TRUE_VALUE,
};
use architectura_core::{FlowClass, InsnView, OperandView, ResourceKind, ResourceLimits};
use flua::{Code, Operand, Version};
use std::{collections::BTreeMap, ops::Range};

/// Stages of the versioned mixed comparison helper graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareStage {
    Prepare,
    Fast,
    Nan53,
    Upper53,
    Lower53,
    Cast53,
    Round,
    Adjust,
    Lower,
    Upper,
    Cast,
    Fallback,
    True,
    False,
}
impl CompareStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prepare => "COMPARE_PREPARE",
            Self::Fast => "COMPARE_FAST",
            Self::Nan53 => "COMPARE_NAN53",
            Self::Upper53 => "COMPARE_UPPER53",
            Self::Lower53 => "COMPARE_LOWER53",
            Self::Cast53 => "COMPARE_CAST53",
            Self::Round => "COMPARE_ROUND",
            Self::Adjust => "COMPARE_ADJUST",
            Self::Lower => "COMPARE_LOWER",
            Self::Upper => "COMPARE_UPPER",
            Self::Cast => "COMPARE_CAST",
            Self::Fallback => "COMPARE_FALLBACK",
            Self::True => "COMPARE_TRUE",
            Self::False => "COMPARE_FALSE",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
    LegacyMod,
    FloorDiv,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Neg,
    BitNot,
}
impl ScalarOp {
    /// Stable method selector, using Lua 5.4's event order across dialects.
    /// The caller still decides which methods exist for its opcode/version.
    pub const fn method_event(self) -> Option<u64> {
        Some(match self {
            Self::Add => 6,
            Self::Sub => 7,
            Self::Mul => 8,
            Self::Mod | Self::LegacyMod => 9,
            Self::Pow => 10,
            Self::Div => 11,
            Self::FloorDiv => 12,
            Self::And => 13,
            Self::Or => 14,
            Self::Xor => 15,
            Self::Shl => 16,
            Self::Shr => 17,
            Self::Neg => 18,
            Self::BitNot => 19,
            Self::Sar => return None,
        })
    }
    pub const fn integer_route(self) -> &'static str {
        match self {
            Self::Add => "INT_ADD",
            Self::Sub => "INT_SUB",
            Self::Mul => "INT_MUL",
            Self::Div => "INT_DIV_UNUSED",
            Self::Pow => "INT_POW_UNUSED",
            Self::Mod => "INT_MOD",
            Self::LegacyMod => "INT_LEGACY_MOD_UNUSED",
            Self::FloorDiv => "INT_FLOOR_DIV",
            Self::And => "INT_AND",
            Self::Or => "INT_OR",
            Self::Xor => "INT_XOR",
            Self::Shl => "INT_SHL",
            Self::Shr => "INT_SHR",
            Self::Sar => "INT_SAR_UNUSED",
            Self::Neg => "INT_NEG",
            Self::BitNot => "INT_NOT",
        }
    }
    pub const fn integer32_route(self) -> &'static str {
        match self {
            Self::Add => "INT32_ADD",
            Self::Sub => "INT32_SUB",
            Self::Mul => "INT32_MUL",
            Self::Mod => "INT32_MOD",
            Self::FloorDiv => "INT32_FLOOR_DIV",
            Self::And => "INT32_AND",
            Self::Or => "INT32_OR",
            Self::Xor => "INT32_XOR",
            Self::Shl => "INT32_SHL",
            Self::Shr => "INT32_SHR",
            Self::Neg => "INT32_NEG",
            Self::BitNot => "INT32_NOT",
            _ => "INT32_UNUSED",
        }
    }
    pub const fn float_route(self) -> &'static str {
        match self {
            Self::Add => "FLOAT_ADD",
            Self::Sub => "FLOAT_SUB",
            Self::Mul => "FLOAT_MUL",
            Self::Div => "FLOAT_DIV",
            Self::Pow => "FLOAT_POW",
            Self::Neg => "FLOAT_NEG",
            Self::Mod => "FLOAT_MOD",
            Self::LegacyMod => "FLOAT_LEGACY_MOD",
            Self::FloorDiv => "FLOAT_FLOOR_DIV",
            _ => "FLOAT_UNUSED",
        }
    }
    pub const fn integral_route(self) -> &'static str {
        match self {
            Self::Add => "INTEGRAL_ADD",
            Self::Sub => "INTEGRAL_SUB",
            Self::Mul => "INTEGRAL_MUL",
            Self::Neg => "INTEGRAL_NEG",
            _ => "INTEGRAL_UNUSED",
        }
    }
    pub const fn mixed_route(self) -> &'static str {
        match self {
            Self::Add => "MIXED_ADD",
            Self::Sub => "MIXED_SUB",
            Self::Mul => "MIXED_MUL",
            Self::Div => "MIXED_DIV",
            Self::Pow => "MIXED_POW",
            Self::Mod => "MIXED_MOD",
            Self::FloorDiv => "MIXED_FLOOR_DIV",
            _ => "MIXED_UNUSED",
        }
    }
    pub const fn mixed32_route(self) -> &'static str {
        match self {
            Self::Add => "MIXED32_ADD",
            Self::Sub => "MIXED32_SUB",
            Self::Mul => "MIXED32_MUL",
            Self::Div => "MIXED32_DIV",
            Self::Mod => "MIXED32_MOD",
            Self::FloorDiv => "MIXED32_FLOOR_DIV",
            _ => "MIXED32_UNUSED",
        }
    }
    fn integer(self) -> bool {
        !matches!(self, Self::Div | Self::Pow | Self::LegacyMod | Self::Sar)
    }
    fn bitwise(self) -> bool {
        matches!(
            self,
            Self::And | Self::Or | Self::Xor | Self::Shl | Self::Shr | Self::BitNot
        )
    }
    pub const fn coerced_route(self) -> &'static str {
        match self {
            Self::And => "COERCED_AND",
            Self::Or => "COERCED_OR",
            Self::Xor => "COERCED_XOR",
            Self::Shl => "COERCED_SHL",
            Self::Shr => "COERCED_SHR",
            Self::BitNot => "COERCED_NOT",
            _ => "COERCED_UNUSED",
        }
    }
    pub const fn coerced32_route(self) -> &'static str {
        match self {
            Self::And => "COERCED32_AND",
            Self::Or => "COERCED32_OR",
            Self::Xor => "COERCED32_XOR",
            Self::Shl => "COERCED32_SHL",
            Self::Shr => "COERCED32_SHR",
            Self::BitNot => "COERCED32_NOT",
            _ => "COERCED32_UNUSED",
        }
    }
    pub const fn jit_route(self) -> &'static str {
        match self {
            Self::And => "JIT_AND",
            Self::Or => "JIT_OR",
            Self::Xor => "JIT_XOR",
            Self::Shl => "JIT_SHL",
            Self::Shr => "JIT_SHR",
            Self::Sar => "JIT_SAR",
            Self::BitNot => "JIT_NOT",
            _ => "JIT_BIT_UNUSED",
        }
    }
    fn floating(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Sub
                | Self::Mul
                | Self::Div
                | Self::Pow
                | Self::Neg
                | Self::Mod
                | Self::LegacyMod
                | Self::FloorDiv
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
}
impl CompareOp {
    pub const fn object_route(self) -> &'static str {
        match self {
            Self::Eq => "OBJECT_EQ",
            Self::Lt => "OBJECT_LT",
            Self::Le => "OBJECT_LE",
            Self::Gt => "OBJECT_GT",
            Self::Ge => "OBJECT_GE",
        }
    }
    pub const fn integer_route(self) -> &'static str {
        match self {
            Self::Eq => "INT_EQ",
            Self::Lt => "INT_LT",
            Self::Le => "INT_LE",
            Self::Gt => "INT_GT",
            Self::Ge => "INT_GE",
        }
    }
    pub const fn float_route(self) -> &'static str {
        match self {
            Self::Eq => "FLOAT_EQ",
            Self::Lt => "FLOAT_LT",
            Self::Le => "FLOAT_LE",
            Self::Gt => "FLOAT_GT",
            Self::Ge => "FLOAT_GE",
        }
    }
    pub const fn mixed_route(self) -> &'static str {
        match self {
            Self::Eq => "MIXED_EQ",
            Self::Lt => "MIXED_LT",
            Self::Le => "MIXED_LE",
            Self::Gt => "MIXED_GT",
            Self::Ge => "MIXED_GE",
        }
    }
}

pub(crate) fn wide_numbers(module: Option<&LuaModule<'_>>, version: Version) -> bool {
    module.is_none_or(|m| {
        m.header().number_size == 8
            && !m.header().integral_numbers
            && (!matches!(version, Version::Lua53 | Version::Lua54) || m.header().integer_size == 8)
    })
}

fn comparison(
    insn: &LuaInsn,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
    dualnum: bool,
) -> Option<(CompareOp, OperandView, OperandView, bool, u64)> {
    use Code::*;
    let raw = insn.instruction();
    let op = match raw.code() {
        Eq | Eqk | Eqi | LjIseqv | LjIsnev | LjIseqn | LjIsnen | LjIseqp | LjIsnep | LjIseqs
        | LjIsnes => CompareOp::Eq,
        Lt | Lti | LjIslt | LjIsge => CompareOp::Lt,
        Le | Lei | LjIsle | LjIsgt => CompareOp::Le,
        Gti => CompareOp::Gt,
        Gei => CompareOp::Ge,
        _ => return None,
    };
    let modern = raw.version() == Version::Lua54 || raw.version().is_luajit();
    let source = |operand| {
        if let Operand::Constant(k) | Operand::StringConstant(k) = operand
            && matches!(
                module?.constants(prototype)?.values.get(k as usize)?,
                crate::lua::LuaConstant::String(_)
            )
        {
            return Some((boxed(u128::from(k)), true));
        }
        value(operand, module, prototype, dualnum).map(|v| (v, false))
    };
    let (left, left_constant) = source(raw.operand(if modern { 0 } else { 1 }))?;
    let (right, right_constant) = source(raw.operand(if modern { 1 } else { 2 }))?;
    let expected = if raw.version().is_luajit() {
        // ISGE/ISGT negate ordered LT/LE, including for NaN.
        !matches!(
            raw.code(),
            LjIsge | LjIsgt | LjIsnev | LjIsnen | LjIsnep | LjIsnes
        )
    } else if raw.version() == Version::Lua54 {
        raw.k().unwrap()
    } else {
        raw.a() != Some(0)
    };
    Some((
        op,
        left,
        right,
        expected,
        u64::from(left_constant) | u64::from(right_constant) << 1,
    ))
}

fn value(
    operand: Operand,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
    dualnum: bool,
) -> Option<OperandView> {
    match operand {
        Operand::Register(r) => Some(slot(r)),
        Operand::Constant(i) => module?
            .constants(prototype)?
            .values
            .get(i as usize)?
            .boxed_bits_luajit(dualnum)
            .map(boxed),
        Operand::NumberConstant(i) => module?
            .constants(prototype)?
            .numbers
            .get(i as usize)?
            .boxed_bits_luajit(dualnum)
            .map(boxed),
        Operand::Immediate(i) => Some(boxed(INTEGER_TAG | u128::from(i as u64))),
        Operand::Primitive(0) => Some(boxed(0)),
        Operand::Primitive(1) => Some(boxed(FALSE_VALUE)),
        Operand::Primitive(2) => Some(boxed(TRUE_VALUE)),
        _ => None,
    }
}

fn arithmetic(
    insn: &LuaInsn,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
    dualnum: bool,
) -> Option<(ScalarOp, OperandView, OperandView, u64)> {
    use Code::*;
    let raw = insn.instruction();
    let op = match raw.code() {
        Add | Addk | Addi | LjAddvv | LjAddvn | LjAddnv => ScalarOp::Add,
        Sub | Subk | LjSubvv | LjSubvn | LjSubnv => ScalarOp::Sub,
        Mul | Mulk | LjMulvv | LjMulvn | LjMulnv => ScalarOp::Mul,
        Div | Divk | LjDivvv | LjDivvn | LjDivnv => ScalarOp::Div,
        Pow | Powk | LjPow => ScalarOp::Pow,
        Mod if matches!(raw.version(), Version::Lua51 | Version::Lua52) => ScalarOp::LegacyMod,
        Mod | Modk => ScalarOp::Mod,
        LjModvv | LjModvn | LjModnv => ScalarOp::LegacyMod,
        Idiv | Idivk => ScalarOp::FloorDiv,
        Band | Bandk | LjBand => ScalarOp::And,
        Bor | Bork | LjBor => ScalarOp::Or,
        Bxor | Bxork | LjBxor => ScalarOp::Xor,
        Shl | Shli | LjBshl => ScalarOp::Shl,
        Shr | Shri | LjBshr => ScalarOp::Shr,
        LjBsar => ScalarOp::Sar,
        Unm | LjUnm => ScalarOp::Neg,
        Bnot | LjBnot => ScalarOp::BitNot,
        _ => return None,
    };
    let operand = |o| match o {
        Operand::Constant(k) | Operand::StringConstant(k)
            if matches!(
                module?.constants(prototype)?.values.get(k as usize)?,
                crate::lua::LuaConstant::String(_)
            ) =>
        {
            Some((boxed(u128::from(k)), true))
        }
        _ => value(o, module, prototype, dualnum).map(|v| (v, false)),
    };
    let (mut left, mut left_constant) = operand(semantic_operand(raw, 1))?;
    let (mut right, mut right_constant) = if matches!(op, ScalarOp::Neg | ScalarOp::BitNot) {
        (left.clone(), left_constant)
    } else {
        operand(raw.operand(2))?
    };
    if matches!(
        raw.code(),
        LjAddnv | LjSubnv | LjMulnv | LjDivnv | LjModnv | Shli
    ) {
        std::mem::swap(&mut left, &mut right);
        std::mem::swap(&mut left_constant, &mut right_constant);
    }
    Some((
        op,
        left,
        right,
        u64::from(left_constant) | u64::from(right_constant) << 1,
    ))
}

fn arithmetic_method_operands(
    original: &LuaInsn,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
    arithmetic: (ScalarOp, OperandView, OperandView, u64),
    next: u64,
) -> Option<Vec<OperandView>> {
    let (op, mut left, mut right, constants) = arithmetic;
    let mut event = op
        .method_event()
        .or_else(|| (op == ScalarOp::Sar).then_some(20))?;
    if let Some(mm) = original
        .payload()
        .first()
        .filter(|_| original.instruction().version() == Version::Lua54)
    {
        event = u64::from(mm.c()?);
        left = slot(mm.a()?);
        right = match mm.code() {
            Code::Mmbin => slot(mm.b()?),
            Code::Mmbini => boxed(INTEGER_TAG | u128::from((i64::from(mm.b()?) - 127) as u64)),
            Code::Mmbink => value(Operand::Constant(mm.b()?), module, prototype, false)?,
            _ => return None,
        };
        if mm.code() != Code::Mmbin && mm.k() == Some(true) {
            std::mem::swap(&mut left, &mut right);
        }
    }
    Some(vec![
        slot(original.instruction().a()?),
        left,
        right,
        immediate(event),
        immediate(next),
        immediate(prototype as u64),
        immediate(constants),
    ])
}

/// The LuaJIT dump does not identify LJ_DUALNUM. Keep the ordinary static
/// double route, but let the concrete runtime select integer-tagged loads and
/// upvalue assignments.
#[cfg(feature = "lua-runtime")]
pub(crate) fn dualnum_constant(
    insn: &LuaInsn,
    module: &LuaModule<'_>,
    prototype: usize,
) -> Option<LuaInsn> {
    let raw = insn.instruction();
    let value = match raw.code() {
        Code::LjKshort => raw.d()? as u16 as i16 as i32,
        Code::LjKnum | Code::LjUsetn => {
            match module
                .constants(prototype)?
                .numbers
                .get(raw.d()? as usize)?
            {
                crate::lua::LuaConstant::JitInteger(value) => *value,
                _ => return None,
            }
        }
        _ => return None,
    };
    let mut selected = insn.clone();
    let boxed_value = boxed(INTEGER_TAG | u128::from(i64::from(value) as u64));
    if raw.code() == Code::LjUsetn {
        let mut operands = insn.operands().to_vec();
        operands[3] = boxed_value;
        selected.set_route(insn.route(), operands);
    } else {
        selected.set_route(LuaRoute::Constant, vec![slot(raw.a()?), boxed_value]);
    }
    Some(selected)
}

#[cfg(feature = "lua-runtime")]
pub(crate) fn dualnum_runtime_insn(
    insn: &LuaInsn,
    module: &LuaModule<'_>,
    prototype: usize,
) -> Option<LuaInsn> {
    if let Some(selected) = dualnum_constant(insn, module, prototype) {
        return Some(selected);
    }
    if let Some(operation) = arithmetic(insn, Some(module), prototype, true) {
        let operands = arithmetic_method_operands(
            insn,
            Some(module),
            prototype,
            operation,
            insn.next_address(),
        )?;
        let mut selected = insn.clone();
        selected.set_route(LuaRoute::ArithmeticCoerce, operands);
        selected.set_flow(FlowClass::UnconditionalBranch);
        return Some(selected);
    }
    if let Some((operation, left, right, expected, constants)) =
        comparison(insn, Some(module), prototype, true)
    {
        let mut selected = insn.clone();
        selected.set_route(
            LuaRoute::CompareObject(operation),
            vec![
                immediate(0),
                left,
                right,
                immediate(u64::from(expected)),
                immediate(insn.origin_address() + 8),
                immediate(insn.next_address()),
                immediate(prototype as u64),
                immediate(constants),
            ],
        );
        selected.set_flow(FlowClass::ConditionalBranch);
        return Some(selected);
    }
    None
}

pub(crate) fn expand(
    instructions: &mut Vec<LuaInsn>,
    addresses: &mut BTreeMap<u64, usize>,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
    code: Range<u64>,
    limits: &ResourceLimits,
) -> Result<Range<u64>, LuaDecodeError> {
    // A separate logical range never overlaps this function's serialized code.
    let base = if code.end <= 1u64 << 63 {
        1u64 << 63
    } else {
        0
    };
    let mut at = base;
    let count = instructions.len();
    for i in 0..count {
        let original = instructions[i].clone();
        let raw = original.instruction();
        let version = raw.version();
        let next = original.next_address();
        let mut extra = Vec::new();
        let allocate = |extra: &mut Vec<LuaInsn>, route, operands| {
            let address = at + extra.len() as u64 * 4;
            extra.push(original.synthesize(address, route, operands));
            address
        };
        let constant = match raw.code() {
            Code::Loadk => module
                .and_then(|m| m.constants(prototype))
                .and_then(|p| p.values.get(raw.bx().unwrap() as usize))
                .and_then(|c| c.boxed_bits()),
            Code::Loadkx => module
                .and_then(|m| m.constants(prototype))
                .and_then(|p| p.values.get(original.payload()[0].ax().unwrap() as usize))
                .and_then(|c| c.boxed_bits()),
            Code::LjKnum => module
                .and_then(|m| m.constants(prototype))
                .and_then(|p| p.numbers.get(raw.d().unwrap() as usize))
                .and_then(|c| c.boxed_bits()),
            Code::LjKshort => {
                Some(FLOAT_TAG | u128::from((raw.d().unwrap() as u16 as i16 as f64).to_bits()))
            }
            _ => None,
        };
        if let Some(value) = constant {
            instructions[i].set_route(
                LuaRoute::Constant,
                vec![slot(raw.a().unwrap()), boxed(value)],
            );
        } else if let Some((route, operands)) =
            crate::lua::calls::normalize(&original, module, prototype, || {
                use crate::lua::loops::LoopRoute;
                let a = raw.a().unwrap();
                let mut test = vec![
                    slot(a + 2),
                    slot(a + 3),
                    immediate(0),
                    immediate(0),
                    immediate(next),
                    immediate(original.branch_target().unwrap()),
                    immediate(0),
                ];
                let commit = allocate(
                    &mut extra,
                    LuaRoute::Loop(LoopRoute::IteratorCommit),
                    test.clone(),
                );
                test[6] = immediate(commit);
                let check = allocate(&mut extra, LuaRoute::Loop(LoopRoute::IteratorCheck), test);
                extra
                    .last_mut()
                    .unwrap()
                    .set_flow(FlowClass::ConditionalBranch);
                check
            })
        {
            instructions[i].set_route(LuaRoute::Frame(route), operands);
        } else if let Some((route, operands)) =
            crate::lua::object::normalize(&original, module, prototype)
        {
            use crate::lua::object::ObjectRoute;
            if route == ObjectRoute::Length {
                let source = operands[1].clone();
                let mut typed = operands;
                typed.push(immediate(next));
                let typed = allocate(&mut extra, LuaRoute::Object(route), typed);
                let mut fallback = original.operands().to_vec();
                fallback.push(immediate(next));
                let fallback = allocate(&mut extra, LuaRoute::RuntimeContinue, fallback);
                instructions[i].set_route(
                    LuaRoute::Object(ObjectRoute::LengthGuard),
                    vec![source, immediate(typed), immediate(fallback)],
                );
                instructions[i].set_flow(FlowClass::ConditionalBranch);
            } else if matches!(route, ObjectRoute::RawGetTable | ObjectRoute::RawSetTable)
                || raw.code() == Code::LjTsetm
            {
                let list = raw.code() == Code::LjTsetm;
                let receiver = operands[if list { 2 } else { 1 }].clone();
                let destination = operands[0].clone();
                let mut operation = operands;
                if !list {
                    operation.push(immediate(next));
                }
                let table = allocate(&mut extra, LuaRoute::Object(route), operation);
                let other = if route == ObjectRoute::RawGetTable {
                    allocate(
                        &mut extra,
                        LuaRoute::MoveContinue,
                        vec![destination, boxed(0), immediate(next)],
                    )
                } else {
                    next
                };
                instructions[i].set_route(
                    LuaRoute::Object(ObjectRoute::RawTableGuard),
                    vec![receiver, immediate(table), immediate(other)],
                );
                instructions[i].set_flow(FlowClass::ConditionalBranch);
            } else {
                instructions[i].set_route(LuaRoute::Object(route), operands);
            }
        } else if matches!(raw.code(), Code::Loadnil | Code::LjKnil) {
            let first = raw.a().unwrap();
            let last = if version == Version::Lua51 {
                raw.b().unwrap()
            } else if version.is_luajit() {
                raw.d().unwrap()
            } else {
                first + raw.b().unwrap()
            };
            if last < first || last > 255 {
                return Err(LuaDecodeError::invalid(
                    raw.ip(),
                    "nil range is outside the bytecode frame domain",
                ));
            }
            if let Some(m) = module
                && last >= u32::from(m.prototypes()[prototype].max_stack_size)
            {
                return Err(LuaDecodeError::invalid(
                    raw.ip(),
                    "nil range exceeds the prototype frame",
                ));
            }
            instructions[i].set_route(
                LuaRoute::NilRange,
                vec![slot(first), immediate(u64::from(last - first + 1))],
            );
        } else if let Some(expansion) =
            crate::lua::loops::normalize(&original, module, prototype, at)?
        {
            instructions[i].set_route(LuaRoute::Loop(expansion.route), expansion.operands);
            instructions[i].set_flow(FlowClass::ConditionalBranch);
            extra = expansion.helpers;
        } else if matches!(raw.code(), Code::Testset | Code::LjIstc | Code::LjIsfc) {
            let source = if version.is_luajit() {
                raw.d().unwrap()
            } else {
                raw.b().unwrap()
            };
            let expected = if version.is_luajit() {
                raw.code() == Code::LjIstc
            } else if version == Version::Lua54 {
                raw.k().unwrap()
            } else {
                raw.c() != Some(0)
            };
            let copy = allocate(
                &mut extra,
                LuaRoute::MoveContinue,
                vec![slot(raw.a().unwrap()), slot(source), immediate(next)],
            );
            instructions[i].set_route(
                LuaRoute::TestCopyGuard,
                vec![
                    slot(raw.a().unwrap()),
                    slot(source),
                    immediate(u64::from(expected)),
                    immediate(copy),
                    immediate(raw.ip() + 8),
                ],
            );
        } else if let Some((op, left, right, expected, constants)) =
            comparison(&original, module, prototype, false)
        {
            // Numeric comparison only needs the floating width. A modern
            // 32-bit lua_Integer is sign-extended in our boxed values, so it
            // can use the signed i64 and mixed comparison programs too.
            let wide =
                module.is_none_or(|m| m.header().number_size == 8 && !m.header().integral_numbers);
            let narrow_float = module.is_some_and(|m| {
                m.header().number_size == 4
                    && !m.header().integral_numbers
                    && matches!(
                        version,
                        Version::Lua51 | Version::Lua52 | Version::Lua53 | Version::Lua54
                    )
            });
            // Lua 5.4's float flag only changes the argument passed to a method;
            // its numeric immediate fast path still compares integral i8 values
            // directly and must not introduce FP conversions for integer slots.
            let object_right = if version == Version::Lua54
                && matches!(raw.code(), Code::Lti | Code::Lei | Code::Gti | Code::Gei)
                && raw.c() != Some(0)
            {
                let Operand::Immediate(value) = raw.operand(1) else {
                    unreachable!()
                };
                boxed(FLOAT_TAG | u128::from((value as f64).to_bits()))
            } else {
                right.clone()
            };
            let object_operands = vec![
                immediate(0),
                left.clone(),
                object_right,
                immediate(u64::from(expected)),
                immediate(raw.ip() + 8),
                immediate(next),
                immediate(prototype as u64),
                immediate(constants),
            ];
            if constants != 0 {
                instructions[i].set_route(LuaRoute::CompareObject(op), object_operands);
                instructions[i].set_flow(FlowClass::ConditionalBranch);
                continue;
            }
            let modern_integer =
                (wide || narrow_float) && matches!(version, Version::Lua53 | Version::Lua54);
            // Lua 5.1/5.2 integral-number chunks have a single signed numeric
            // type. Their constants are sign-extended and boxed as integers.
            let integral_number = module.is_some_and(|m| {
                matches!(version, Version::Lua51 | Version::Lua52)
                    && m.header().integral_numbers
                    && matches!(m.header().number_size, 4 | 8)
            });
            let integer = modern_integer || integral_number;
            let mut operands = original.operands().to_vec();
            operands.push(immediate(next));
            let fallback = allocate(&mut extra, LuaRoute::RuntimeBranchContinue, operands);
            let object = allocate(&mut extra, LuaRoute::CompareObject(op), object_operands);
            let object_guard = allocate(
                &mut extra,
                LuaRoute::ObjectCompareGuard,
                vec![
                    immediate(0),
                    left.clone(),
                    right.clone(),
                    immediate(object),
                    immediate(fallback),
                ],
            );
            let operands = vec![
                immediate(0),
                left.clone(),
                right.clone(),
                immediate(u64::from(expected)),
                immediate(raw.ip() + 8),
                immediate(next),
            ];
            let int = if integer {
                allocate(&mut extra, LuaRoute::CompareInteger(op), operands.clone())
            } else {
                fallback
            };
            let float = if narrow_float {
                allocate(&mut extra, LuaRoute::CompareFloat32(op), operands.clone())
            } else if wide {
                allocate(&mut extra, LuaRoute::CompareFloat(op), operands.clone())
            } else {
                fallback
            };
            let mixed = if modern_integer {
                use CompareStage as S;
                let yes = allocate(
                    &mut extra,
                    LuaRoute::CompareStage(S::True),
                    operands.clone(),
                );
                let no = allocate(
                    &mut extra,
                    LuaRoute::CompareStage(S::False),
                    operands.clone(),
                );
                let mut dispatch = operands.clone();
                for original_int_left in [true, false] {
                    let reversed = matches!(op, CompareOp::Gt | CompareOp::Ge);
                    let int_left = original_int_left != reversed;
                    let le = matches!(op, CompareOp::Le | CompareOp::Ge);
                    // Static helper profile: equality, canonical <=, integer on
                    // canonical left, Lua 5.3, ceil conversion, original >/>=,
                    // Lua 5.3 base <=, and the direct-float EQI special case.
                    let flags = u64::from(op == CompareOp::Eq)
                        | (u64::from(le) << 1)
                        | (u64::from(int_left) << 2)
                        | (u64::from(version == Version::Lua53) << 3)
                        | (u64::from(int_left != le) << 4)
                        | (u64::from(reversed) << 5)
                        | (u64::from(le == int_left) << 6)
                        | (u64::from(raw.code() == Code::Eqi) << 7);
                    let start = at + extra.len() as u64 * 4;
                    let mut stages = operands.clone();
                    stages.push(immediate(flags));
                    stages.extend((0..11).map(|n| immediate(start + n * 4)));
                    stages.extend([immediate(yes), immediate(no)]);
                    for stage in [
                        S::Fast,
                        S::Nan53,
                        S::Upper53,
                        S::Lower53,
                        S::Cast53,
                        S::Round,
                        S::Adjust,
                        S::Lower,
                        S::Upper,
                        S::Cast,
                        S::Fallback,
                    ] {
                        allocate(&mut extra, LuaRoute::CompareStage(stage), stages.clone());
                    }
                    let prepare = allocate(&mut extra, LuaRoute::CompareStage(S::Prepare), stages);
                    dispatch.push(immediate(prepare));
                }
                allocate(&mut extra, LuaRoute::CompareMixed(op), dispatch)
            } else {
                fallback
            };
            let raw_eq = if op == CompareOp::Eq {
                Some(allocate(&mut extra, LuaRoute::CompareRaw, operands))
            } else {
                None
            };
            for insn in &mut extra {
                insn.set_flow(FlowClass::ConditionalBranch);
            }
            let mut guard_operands = vec![
                immediate(0),
                left,
                right,
                immediate(int),
                immediate(float),
                immediate(object_guard),
                immediate(u64::from(integer)),
                immediate(u64::from(wide || narrow_float)),
                immediate(mixed),
                immediate(u64::from(modern_integer)),
            ];
            let guard = if let Some(raw_eq) = raw_eq {
                guard_operands.extend([
                    immediate(raw_eq),
                    immediate(u64::from(!version.is_luajit())),
                ]);
                LuaRoute::EqualityGuard
            } else {
                LuaRoute::CompareGuard
            };
            instructions[i].set_route(guard, guard_operands);
            instructions[i].set_flow(FlowClass::ConditionalBranch);
        } else if let Some((op, left, right, constants)) =
            arithmetic(&original, module, prototype, false)
        {
            let wide = wide_numbers(module, version);
            let modern_binary32 = module.is_some_and(|m| {
                matches!(version, Version::Lua53 | Version::Lua54)
                    && m.header().number_size == 4
                    && matches!(m.header().integer_size, 4 | 8)
                    && !m.header().integral_numbers
            });
            let narrow_integer = module.is_some_and(|m| {
                matches!(version, Version::Lua53 | Version::Lua54)
                    && m.header().integer_size == 4
                    && matches!(m.header().number_size, 4 | 8)
                    && !m.header().integral_numbers
            });
            let wide_float = wide || (narrow_integer && !modern_binary32);
            let narrow_float = module.is_some_and(|m| {
                m.header().number_size == 4
                    && !m.header().integral_numbers
                    && match version {
                        Version::Lua51 | Version::Lua52 => matches!(
                            op,
                            ScalarOp::Add
                                | ScalarOp::Sub
                                | ScalarOp::Mul
                                | ScalarOp::Div
                                | ScalarOp::LegacyMod
                                | ScalarOp::Pow
                                | ScalarOp::Neg
                        ),
                        Version::Lua53 | Version::Lua54 => matches!(
                            op,
                            ScalarOp::Add
                                | ScalarOp::Sub
                                | ScalarOp::Mul
                                | ScalarOp::Div
                                | ScalarOp::Mod
                                | ScalarOp::FloorDiv
                                | ScalarOp::Pow
                                | ScalarOp::Neg
                        ),
                        _ => false,
                    }
            });
            let integral_layout = module.is_some_and(|m| {
                matches!(version, Version::Lua51 | Version::Lua52)
                    && m.header().integral_numbers
                    && matches!(m.header().number_size, 4 | 8)
            });
            let integral_number = integral_layout
                && matches!(
                    op,
                    ScalarOp::Add | ScalarOp::Sub | ScalarOp::Mul | ScalarOp::Neg
                );
            let integral_fallback = integral_layout
                && matches!(op, ScalarOp::Div | ScalarOp::LegacyMod | ScalarOp::Pow);
            let integer = ((wide_float || modern_binary32)
                && matches!(version, Version::Lua53 | Version::Lua54)
                && op.integer())
                || integral_number;
            let convert = integer && op.bitwise();
            let jit_bit = version.is_luajit() && (op.bitwise() || op == ScalarOp::Sar);
            let floating = wide_float && (op.floating() || convert || jit_bit)
                || narrow_float
                || modern_binary32 && convert;
            let mixed = convert
                || (floating
                    && matches!(version, Version::Lua53 | Version::Lua54)
                    && matches!(
                        op,
                        ScalarOp::Add
                            | ScalarOp::Sub
                            | ScalarOp::Mul
                            | ScalarOp::Div
                            | ScalarOp::Pow
                            | ScalarOp::Mod
                            | ScalarOp::FloorDiv
                    ));
            if !integer && !floating && !integral_fallback {
                continue;
            }
            let mut fallback = original.operands().to_vec();
            fallback.push(immediate(next));
            let fallback = allocate(&mut extra, LuaRoute::RuntimeContinue, fallback);
            let method_operands = arithmetic_method_operands(
                &original,
                module,
                prototype,
                (op, left.clone(), right.clone(), constants),
                next,
            );
            let fallback = if let Some(method_operands) = method_operands {
                let method = if jit_bit {
                    fallback
                } else {
                    allocate(
                        &mut extra,
                        LuaRoute::ArithmeticMethod,
                        method_operands.clone(),
                    )
                };
                let coerce = if version == Version::Lua54 {
                    fallback
                } else {
                    allocate(&mut extra, LuaRoute::ArithmeticCoerce, method_operands)
                };
                let guard = allocate(
                    &mut extra,
                    LuaRoute::ArithmeticMethodGuard,
                    vec![
                        immediate(0),
                        left.clone(),
                        right.clone(),
                        immediate(method),
                        immediate(fallback),
                        // 5.4 calls methods directly. 5.3 bitwise can retry
                        // failed integer conversion; older arithmetic must
                        // retain its preceding string/numeric coercion path.
                        immediate(if version == Version::Lua54 {
                            0
                        } else if jit_bit {
                            3
                        } else if convert {
                            1
                        } else if integral_layout {
                            4
                        } else {
                            2
                        }),
                        immediate(prototype as u64),
                        immediate(constants),
                        immediate(coerce),
                    ],
                );
                extra
                    .last_mut()
                    .unwrap()
                    .set_flow(FlowClass::ConditionalBranch);
                guard
            } else {
                fallback
            };
            if constants != 0 {
                instructions[i].set_route(
                    extra.last().unwrap().route(),
                    extra.last().unwrap().operands().to_vec(),
                );
                instructions[i].set_flow(FlowClass::ConditionalBranch);
                extra.pop(); // The original row now owns this guard.
            } else {
                let mut operands = vec![
                    slot(raw.a().unwrap()),
                    left.clone(),
                    right.clone(),
                    immediate(next),
                    immediate(0),
                ];
                if op == ScalarOp::Mod {
                    let start = at + extra.len() as u64 * 4;
                    operands.extend((0..5).map(|n| immediate(start + n * 4)));
                    operands.push(immediate(u64::from(version == Version::Lua54)));
                    for route in if modern_binary32 {
                        [
                            LuaRoute::ModNegative32,
                            LuaRoute::ModDivisorNegative32,
                            LuaRoute::ModDivisorPositive32,
                            LuaRoute::ModAdjust32,
                            LuaRoute::ModFinish32,
                        ]
                    } else {
                        [
                            LuaRoute::ModNegative,
                            LuaRoute::ModDivisorNegative,
                            LuaRoute::ModDivisorPositive,
                            LuaRoute::ModAdjust,
                            LuaRoute::ModFinish,
                        ]
                    } {
                        allocate(&mut extra, route, operands.clone());
                        if !matches!(
                            route,
                            LuaRoute::ModAdjust
                                | LuaRoute::ModFinish
                                | LuaRoute::ModAdjust32
                                | LuaRoute::ModFinish32
                        ) {
                            extra
                                .last_mut()
                                .unwrap()
                                .set_flow(FlowClass::ConditionalBranch);
                        }
                    }
                }
                if op == ScalarOp::Pow {
                    if version == Version::Lua54 {
                        let start = at + extra.len() as u64 * 4;
                        operands.extend([immediate(start), immediate(start + 4), immediate(1)]);
                        for route in if modern_binary32 {
                            [LuaRoute::PowerSquare32, LuaRoute::PowerLibrary32]
                        } else {
                            [LuaRoute::PowerSquare, LuaRoute::PowerLibrary]
                        } {
                            allocate(&mut extra, route, operands.clone());
                        }
                    } else {
                        operands.extend([immediate(0), immediate(0), immediate(0)]);
                    }
                }
                let int = if integer {
                    if integral_number {
                        let mut integral_operands = operands.clone();
                        integral_operands.push(immediate(u64::from(
                            module.unwrap().header().number_size == 4,
                        )));
                        allocate(&mut extra, LuaRoute::Integral(op), integral_operands)
                    } else {
                        allocate(
                            &mut extra,
                            if narrow_integer {
                                LuaRoute::Integer32(op)
                            } else {
                                LuaRoute::Integer(op)
                            },
                            operands.clone(),
                        )
                    }
                } else {
                    fallback
                };
                let converted = if convert {
                    let operation = allocate(
                        &mut extra,
                        if narrow_integer {
                            LuaRoute::CoercedInteger32(op)
                        } else {
                            LuaRoute::CoercedInteger(op)
                        },
                        operands.clone(),
                    );
                    let guard = allocate(
                        &mut extra,
                        if narrow_integer {
                            LuaRoute::IntegerCoerceGuard32
                        } else {
                            LuaRoute::IntegerCoerceGuard
                        },
                        vec![
                            slot(raw.a().unwrap()),
                            left.clone(),
                            right.clone(),
                            immediate(operation),
                            immediate(fallback),
                        ],
                    );
                    extra
                        .last_mut()
                        .unwrap()
                        .set_flow(FlowClass::ConditionalBranch);
                    Some(guard)
                } else {
                    None
                };
                let float = if let Some(converted) = converted {
                    converted
                } else if floating && jit_bit {
                    allocate(&mut extra, LuaRoute::JitBit(op), operands.clone())
                } else if narrow_float {
                    allocate(
                        &mut extra,
                        if modern_binary32 && op == ScalarOp::Pow {
                            LuaRoute::Float32ModernPow
                        } else {
                            LuaRoute::Float32(op)
                        },
                        operands.clone(),
                    )
                } else if floating {
                    let address = allocate(&mut extra, LuaRoute::Float(op), operands.clone());
                    if op == ScalarOp::Mod || op == ScalarOp::Pow && version == Version::Lua54 {
                        extra
                            .last_mut()
                            .unwrap()
                            .set_flow(FlowClass::ConditionalBranch);
                    }
                    address
                } else {
                    fallback
                };
                let mixed_target = if let Some(converted) = converted {
                    converted
                } else if mixed {
                    let mut guard = vec![
                        slot(raw.a().unwrap()),
                        left.clone(),
                        right.clone(),
                        immediate(fallback),
                    ];
                    for mask in [1, 2, 3] {
                        let mut masked = operands.clone();
                        masked[4] = immediate(mask);
                        let address = allocate(
                            &mut extra,
                            if modern_binary32 && op == ScalarOp::Pow {
                                LuaRoute::MixedFloat32ModernPow
                            } else if narrow_float {
                                LuaRoute::MixedFloat32(op)
                            } else {
                                LuaRoute::Mixed(op)
                            },
                            masked,
                        );
                        if op == ScalarOp::Mod || op == ScalarOp::Pow && version == Version::Lua54 {
                            extra
                                .last_mut()
                                .unwrap()
                                .set_flow(FlowClass::ConditionalBranch);
                        }
                        guard.push(immediate(address));
                    }
                    let address = allocate(&mut extra, LuaRoute::MixedNumericGuard, guard);
                    extra
                        .last_mut()
                        .unwrap()
                        .set_flow(FlowClass::ConditionalBranch);
                    address
                } else {
                    fallback
                };
                instructions[i].set_route(
                    LuaRoute::NumericGuard,
                    vec![
                        slot(raw.a().unwrap()),
                        left,
                        right,
                        immediate(int),
                        immediate(float),
                        immediate(fallback),
                        immediate(u64::from(integer)),
                        immediate(u64::from(floating)),
                        immediate(mixed_target),
                        immediate(u64::from(mixed)),
                    ],
                );
                instructions[i].set_flow(FlowClass::ConditionalBranch);
            }
        }
        let end = at.checked_add(extra.len() as u64 * 4).ok_or_else(|| {
            LuaDecodeError::invalid(raw.ip(), "synthetic address range overflows")
        })?;
        limits
            .check(
                ResourceKind::DecodeRows,
                (instructions.len() + extra.len()) as u64,
            )
            .map_err(LuaDecodeError::Limit)?;
        for insn in extra {
            limits
                .check(
                    ResourceKind::InstructionOperands,
                    insn.operand_count() as u64,
                )
                .map_err(LuaDecodeError::Limit)?;
            addresses.insert(insn.address(), instructions.len());
            instructions.push(insn);
        }
        at = end;
    }
    Ok(base..at)
}

// Keep the function-local logical range discoverable without treating it as
// serialized bytes in the original chunk.
impl LuaFunction {
    pub fn original_instructions(&self) -> impl Iterator<Item = &LuaInsn> {
        self.instructions().iter().filter(|i| !i.is_synthetic())
    }
}
