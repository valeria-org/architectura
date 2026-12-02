//! Instruction admission before normalization or helper expansion.
//!
//! A raw stream has the encoded 256-slot domain. A chunk additionally supplies
//! the actual frame and constant pools. Open input/result ranges need VM top
//! state and are deliberately not mistaken for fixed, empty ranges here.
use flua::{Code, Instruction, Operand, Prototype, Version};

use crate::lua::{normalize::semantic_operand, LuaConstant, LuaDecodeError, LuaInsn, LuaModule};

/// Expand the PUC 5.1–5.3 table-capacity byte without signed C arithmetic.
pub(crate) fn floating_byte_size(value: u32) -> u64 {
    let exponent = (value >> 3) & 31;
    if exponent == 0 {
        u64::from(value)
    } else {
        u64::from((value & 7) + 8) << (exponent - 1)
    }
}

pub(crate) fn instruction(
    raw: &Instruction,
    payload: &[Instruction],
    context: Option<(&LuaModule<'_>, usize, &Prototype<'_>)>,
) -> Result<(), LuaDecodeError> {
    let fail = |detail| LuaDecodeError::invalid(raw.ip(), detail);
    let frame = context.map_or(256, |(_, _, p)| u32::from(p.max_stack_size));
    let window = |first: u32, count: u32| {
        // Empty ranges can point one past the last slot (RETURN A 1, etc.).
        if first > frame || count > frame - first {
            Err(fail("instruction register window exceeds the frame"))
        } else {
            Ok(())
        }
    };
    let a = raw.a().unwrap_or(0);
    let b = raw.b().unwrap_or(0);
    let c = raw.c().unwrap_or(0);
    let version = raw.version();
    let code = raw.code();

    // These A operands denote positions, not necessarily existing values.
    let position_a = matches!(
        code,
        Code::Return
            | Code::Vararg
            | Code::LjRet
            | Code::LjRet0
            | Code::LjRetm
            | Code::LjVarg
            | Code::LjTsetm
            | Code::LjLoop
            | Code::LjIloop
            | Code::LjJmp
            | Code::Close
            | Code::LjUclo
    );
    for word in std::iter::once(raw).chain(payload) {
        if matches!(word.code(), Code::Data | Code::Extraarg) {
            continue;
        }
        for i in 0..word.op_count() {
            if i == 0
                && (word.ip() == raw.ip() && position_a
                    || version == Version::Lua51 && code == Code::Closure && word.ip() != raw.ip())
            {
                continue;
            }
            match semantic_operand(word, i) {
                Operand::Register(r) if r >= frame => {
                    return Err(LuaDecodeError::invalid(
                        word.ip(),
                        "register index exceeds the prototype frame",
                    ));
                }
                Operand::Primitive(p) if p > 2 => {
                    return Err(fail("invalid LuaJIT primitive value"))
                }
                _ => {}
            }
        }
    }

    match code {
        Code::Loadnil | Code::LjKnil => {
            let last = if version == Version::Lua51 {
                b
            } else if version.is_luajit() {
                raw.d().unwrap()
            } else {
                a + b
            };
            if last < a || last >= frame {
                return Err(fail("nil range exceeds the prototype frame"));
            }
        }
        Code::LjIstype if !(1..=15).contains(&raw.d().unwrap()) => {
            return Err(fail("invalid LuaJIT type assertion literal"));
        }
        Code::LjIsnum if raw.d() != Some(15) => {
            return Err(fail("invalid LuaJIT numeric assertion literal"));
        }
        Code::Forprep | Code::Forloop | Code::LjFori | Code::LjForl | Code::LjIforl => {
            if a > frame || 4 > frame - a {
                return Err(fail("loop register window exceeds the frame"));
            }
        }
        Code::Tbc => window(a, 1)?,
        Code::Tforprep if version == Version::Lua54 => window(a, 4)?,
        Code::SelfOp => window(a, 2)?,
        Code::Concat if version == Version::Lua54 => {
            if b < 2 {
                return Err(fail("CONCAT requires at least two values"));
            }
            window(a, b)?;
        }
        Code::Concat | Code::LjCat => {
            if c <= b {
                return Err(fail("CONCAT requires an increasing register range"));
            }
            window(b, c - b + 1)?;
        }
        Code::Call | Code::Tailcall => {
            window(a, b.max(1))?; // B=0 consumes an open range, including the callable.
            if code == Code::Call && c > 0 {
                window(a, c - 1)?;
            }
        }
        Code::LjCall | Code::LjCallm | Code::LjCallt | Code::LjCallmt => {
            let tail = matches!(code, Code::LjCallt | Code::LjCallmt);
            let multiple = matches!(code, Code::LjCallm | Code::LjCallmt);
            let encoded = if tail { raw.d().unwrap() } else { c };
            if !multiple && encoded == 0 {
                return Err(fail("invalid LuaJIT fixed argument count"));
            }
            let offset = 1 + context.map_or(1, |(m, _, _)| u32::from(m.header().flags & 8 != 0));
            window(a, offset + if multiple { encoded } else { encoded - 1 })?;
            if !tail && b > 0 {
                window(a, b - 1)?;
            }
        }
        Code::Return => {
            window(a, b.saturating_sub(1))?;
        }
        Code::Vararg => {
            let count = if version == Version::Lua54 { c } else { b };
            window(a, count.saturating_sub(1))?;
        }
        Code::LjVarg => window(a, b.saturating_sub(1))?,
        Code::LjIsnext => {
            let source = a
                .checked_sub(3)
                .ok_or_else(|| fail("iterator source slots underflow"))?;
            window(source, 3)?;
        }
        Code::LjIterc | Code::LjItern => {
            let source = a
                .checked_sub(3)
                .ok_or_else(|| fail("iterator source slots underflow"))?;
            if b < 2 {
                return Err(fail("iterator call requires a result"));
            }
            let offset = 1 + context.map_or(1, |(m, _, _)| u32::from(m.header().flags & 8 != 0));
            window(source, 3)?;
            window(a, (offset + 2).max(b - 1))?;
        }
        Code::LjRet => {
            let count = raw.d().unwrap();
            if count == 0 {
                return Err(fail("invalid LuaJIT fixed return count"));
            }
            window(a, count - 1)?;
        }
        Code::LjRetm => window(a, raw.d().unwrap())?,
        Code::LjRet0 => {
            if raw.d() != Some(1) {
                return Err(fail("invalid LuaJIT RET0 result count"));
            }
            window(a, 0)?;
        }
        Code::LjRet1 if raw.d() != Some(2) => return Err(fail("invalid LuaJIT RET1 result count")),
        Code::LjLoop | Code::LjIloop | Code::LjJmp => window(a, 0)?,
        Code::Close | Code::LjUclo => window(a, 0)?,
        Code::Jmp if matches!(version, Version::Lua52 | Version::Lua53) && a > 0 => {
            window(a - 1, 0)?
        }
        Code::Newtable if version == Version::Lua54 => {
            let extra = payload
                .first()
                .and_then(Instruction::ax)
                .ok_or_else(|| fail("Lua 5.4 NEWTABLE requires EXTRAARG"))?;
            if (raw.k() == Some(true)) != (extra != 0) {
                return Err(fail("Lua 5.4 NEWTABLE k flag disagrees with EXTRAARG"));
            }
            // B is log2(hash slots)+1. The VM shifts a signed 32-bit int,
            // so B above 31 cannot describe a valid allocation.
            if b > 31 {
                return Err(fail("Lua 5.4 NEWTABLE hash hint exceeds the VM domain"));
            }
            let array = u64::from(c) + u64::from(extra) * 256;
            if array > i32::MAX as u64 {
                return Err(fail("Lua 5.4 NEWTABLE array hint exceeds the VM domain"));
            }
        }
        Code::Newtable => {
            if floating_byte_size(b) > i32::MAX as u64 {
                return Err(fail("NEWTABLE array hint exceeds the signed VM domain"));
            }
            if floating_byte_size(c) > i32::MAX as u64 {
                return Err(fail("NEWTABLE hash hint exceeds the signed VM domain"));
            }
        }
        Code::Setlist => {
            window(a, b + 1)?;
            let base = if version == Version::Lua54 {
                u64::from(c)
                    + payload
                        .first()
                        .map_or(0, |p| u64::from(p.ax().unwrap()) * 256)
            } else {
                let block = if c != 0 {
                    u64::from(c)
                } else if version == Version::Lua51 {
                    u64::from(payload[0].word())
                } else {
                    u64::from(payload[0].ax().unwrap())
                };
                if block == 0 {
                    return Err(fail("table-list block index must be positive"));
                }
                (block - 1) * 50
            };
            let limit = if version == Version::Lua54 {
                u64::from(u32::MAX)
            } else {
                i32::MAX as u64
            };
            if base > limit || u64::from(b) > limit - base {
                return Err(fail("table-list index arithmetic overflows its VM domain"));
            }
        }
        Code::LjTsetm => {
            let table = a
                .checked_sub(1)
                .ok_or_else(|| fail("table-list receiver slot underflows"))?;
            window(table, 1)?;
            window(a, 0)?;
        }
        Code::Tforcall | Code::Tforloop if code == Code::Tforcall || version == Version::Lua51 => {
            if c == 0 {
                return Err(fail("iterator call requires a result"));
            }
            let offset = if version == Version::Lua54 { 4 } else { 3 };
            // All versions copy the callable and its two arguments to scratch
            // slots, even when the iterator has fewer than three results.
            window(a, offset + c.max(3))?;
        }
        Code::Tforprep => window(a, 4)?,
        Code::Loadbool if b > 1 || c > 1 => return Err(fail("invalid LOADBOOL selector")),
        Code::Test | Code::Testset if version != Version::Lua54 && c > 1 => {
            return Err(fail("invalid truth-test selector"));
        }
        Code::Eq | Code::Lt | Code::Le if version != Version::Lua54 && a > 1 => {
            return Err(fail("invalid comparison selector"));
        }
        Code::Lti | Code::Lei | Code::Gti | Code::Gei if c > 1 => {
            return Err(fail("invalid immediate-comparison type selector"));
        }
        _ => {}
    }
    if version == Version::Lua54 {
        metamethod(raw, payload)?;
    }
    if let Some((module, index, prototype)) = context {
        constants(raw, payload, module, index, prototype)?;
        if matches!(code, Code::Vararg | Code::Varargprep | Code::LjVarg) && !prototype.is_vararg {
            return Err(fail("vararg instruction in a fixed-argument prototype"));
        }
        if code == Code::Varargprep && a != u32::from(prototype.num_params)
            || code == Code::LjVarg && c != u32::from(prototype.num_params)
        {
            return Err(fail("vararg parameter count disagrees with the prototype"));
        }
        if version == Version::Lua54
            && matches!(code, Code::Return | Code::Tailcall)
            && c != if prototype.is_vararg {
                u32::from(prototype.num_params) + 1
            } else {
                0
            }
        {
            return Err(fail("return parameter count disagrees with the prototype"));
        }
        if version == Version::Lua54
            && prototype.is_vararg
            && matches!(code, Code::Return0 | Code::Return1)
        {
            return Err(fail("vararg return must restore the adjusted frame"));
        }
    }
    Ok(())
}

pub(crate) fn structure(
    insns: &[LuaInsn],
    context: Option<(&LuaModule<'_>, usize, &Prototype<'_>)>,
) -> Result<(), LuaDecodeError> {
    use architectura_core::InsnView;
    let prototype = context.map(|(_, _, prototype)| prototype);
    if let (Some(first), Some(prototype)) = (insns.first(), prototype)
        && first.instruction().version() == Version::Lua54
        && prototype.is_vararg
        && first.opcode() != Code::Varargprep
    {
        return Err(LuaDecodeError::invalid(
            first.address(),
            "Lua 5.4 vararg prototype must begin with VARARGPREP",
        ));
    }
    let entry_prep = insns
        .first()
        .filter(|first| first.opcode() == Code::Varargprep)
        .map(InsnView::address);
    for (i, insn) in insns.iter().enumerate() {
        let raw = insn.instruction();
        if entry_prep.is_some_and(|entry| insn.branch_target() == Some(entry)) {
            return Err(LuaDecodeError::invalid(
                raw.ip(),
                "branch reenters VARARGPREP",
            ));
        }
        if raw.code() == Code::Varargprep && i != 0 {
            return Err(LuaDecodeError::invalid(
                raw.ip(),
                "VARARGPREP is only valid at function entry",
            ));
        }
        let required = match raw.code() {
            Code::Forprep | Code::LjFori => {
                let skip = insn.branch_target().unwrap();
                let step = if raw.version() == Version::Lua54 || raw.version().is_luajit() {
                    skip.checked_sub(4)
                } else {
                    Some(skip)
                };
                let paired = step
                    .and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
                    .is_some_and(|j| {
                        matches!(
                            (raw.code(), insns[j].opcode()),
                            (Code::Forprep, Code::Forloop)
                                | (Code::LjFori, Code::LjForl | Code::LjIforl)
                        ) && insns[j].instruction().a() == raw.a()
                            && insns[j].branch_target() == Some(insn.next_address())
                    });
                if !paired {
                    return Err(LuaDecodeError::invalid(
                        raw.ip(),
                        "numeric loop has an incompatible step",
                    ));
                }
                None
            }
            Code::Forloop | Code::LjForl | Code::LjIforl => {
                let body = insn.branch_target().unwrap();
                let prep = body.checked_sub(4);
                let paired = prep
                    .and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
                    .is_some_and(|j| {
                        let candidate = &insns[j];
                        matches!(
                            (candidate.opcode(), raw.code()),
                            (Code::Forprep, Code::Forloop)
                                | (Code::LjFori, Code::LjForl | Code::LjIforl)
                        ) && candidate.instruction().a() == raw.a()
                            && candidate.branch_target()
                                == Some(
                                    if raw.version() == Version::Lua54 || raw.version().is_luajit()
                                    {
                                        insn.next_address()
                                    } else {
                                        insn.address()
                                    },
                                )
                    });
                if !paired {
                    return Err(LuaDecodeError::invalid(
                        raw.ip(),
                        "numeric loop has an incompatible preparation",
                    ));
                }
                None
            }
            Code::Tforcall => Some((
                insn.next_address(),
                Code::Tforloop,
                raw.a().unwrap()
                    + if raw.version() == Version::Lua54 {
                        0
                    } else {
                        2
                    },
            )),
            Code::Tforprep => Some((
                insn.branch_target().unwrap(),
                Code::Tforcall,
                raw.a().unwrap(),
            )),
            Code::LjIsnext => Some((
                insn.branch_target().unwrap(),
                Code::LjItern,
                raw.a().unwrap(),
            )),
            Code::LjItern => {
                let prep = insns
                    .binary_search_by_key(&insn.next_address(), InsnView::address)
                    .ok()
                    .and_then(|j| insns[j].branch_target())
                    .and_then(|body| body.checked_sub(4));
                let paired = prep
                    .and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
                    .is_some_and(|j| {
                        insns[j].opcode() == Code::LjIsnext
                            && insns[j].instruction().a() == raw.a()
                            && insns[j].branch_target() == Some(insn.address())
                    });
                if !paired {
                    return Err(LuaDecodeError::invalid(
                        raw.ip(),
                        "specialized iterator has an incompatible preparation",
                    ));
                }
                None
            }
            Code::Tforloop if raw.version() != Version::Lua51 => {
                let producer = insn.address().checked_sub(4);
                let offset = if raw.version() == Version::Lua54 {
                    0
                } else {
                    2
                };
                let paired = producer
                    .and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
                    .is_some_and(|j| {
                        insns[j].opcode() == Code::Tforcall
                            && insns[j].instruction().a() == raw.a().unwrap().checked_sub(offset)
                    });
                if !paired {
                    return Err(LuaDecodeError::invalid(
                        raw.ip(),
                        "iterator step has an incompatible call",
                    ));
                }
                None
            }
            Code::LjIterl | Code::LjIiterl => {
                let producer = insn.address().checked_sub(4);
                let paired = producer
                    .and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
                    .is_some_and(|j| {
                        matches!(insns[j].opcode(), Code::LjIterc | Code::LjItern)
                            && insns[j].instruction().a() == raw.a()
                    });
                if !paired {
                    return Err(LuaDecodeError::invalid(
                        raw.ip(),
                        "iterator step has an incompatible call",
                    ));
                }
                None
            }
            _ => None,
        };
        if let Some((at, code, a)) = required
            && !insns
                .binary_search_by_key(&at, InsnView::address)
                .ok()
                .is_some_and(|j| insns[j].opcode() == code && insns[j].instruction().a() == Some(a))
        {
            return Err(LuaDecodeError::invalid(
                raw.ip(),
                "iterator instruction has an incompatible continuation",
            ));
        }
        if raw.code() == Code::Tforprep {
            let call = insn.branch_target().unwrap();
            let paired = call
                .checked_add(4)
                .and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
                .is_some_and(|j| {
                    insns[j].opcode() == Code::Tforloop
                        && insns[j].instruction().a() == raw.a()
                        && insns[j].branch_target() == Some(insn.next_address())
                });
            if !paired {
                return Err(LuaDecodeError::invalid(
                    raw.ip(),
                    "iterator preparation has an incompatible step backedge",
                ));
            }
        }
        if raw.code() == Code::LjIsnext {
            let call = insn.branch_target().unwrap();
            let paired = call
                .checked_add(4)
                .and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
                .is_some_and(|j| {
                    matches!(insns[j].opcode(), Code::LjIterl | Code::LjIiterl)
                        && insns[j].instruction().a() == raw.a()
                        && insns[j].branch_target() == Some(insn.next_address())
                });
            if !paired {
                return Err(LuaDecodeError::invalid(
                    raw.ip(),
                    "specialized iterator has an incompatible step",
                ));
            }
        }
    }
    verify_loop_producer_paths(insns)?;
    verify_puc_top(insns, prototype)?;
    verify_lua54_close_paths(insns, context)?;
    verify_luajit_close_paths(insns, context)
}

/// LuaJIT only closes local upvalues at UCLO. Its RET* and CALLT* handlers
/// reuse the frame without calling lj_func_closeuv, so every reachable exit
/// must have closed captures made by FNEW on that path.
fn verify_luajit_close_paths(
    insns: &[LuaInsn],
    context: Option<(&LuaModule<'_>, usize, &Prototype<'_>)>,
) -> Result<(), LuaDecodeError> {
    use architectura_core::{FlowClass, InsnView};
    use std::collections::VecDeque;

    let Some((module, parent, _)) = context else {
        return Ok(());
    };
    if insns
        .first()
        .is_none_or(|insn| !insn.instruction().version().is_luajit())
    {
        return Ok(());
    }
    // Outer None means unreachable; inner None means no possibly open slot.
    let mut incoming: Vec<Option<Option<u32>>> = vec![None; insns.len()];
    incoming[0] = Some(None);
    let mut pending = VecDeque::from([0]);
    while let Some(index) = pending.pop_front() {
        let insn = &insns[index];
        let raw = insn.instruction();
        let before = incoming[index].unwrap();
        let a = raw.a().unwrap_or(0);
        let captured = if raw.code() == Code::LjFnew {
            let LuaConstant::Prototype(child) =
                module.constants(parent).unwrap().values[raw.d().unwrap() as usize]
            else {
                unreachable!("FNEW prototype constant was validated before path analysis")
            };
            module
                .captures(child)
                .unwrap()
                .iter()
                .filter_map(|capture| {
                    if let crate::lua::CaptureSource::Local(slot) = capture.source {
                        Some(slot)
                    } else {
                        None
                    }
                })
                .min()
        } else {
            None
        };
        if before.is_some()
            && matches!(
                raw.code(),
                Code::LjRet
                    | Code::LjRet0
                    | Code::LjRet1
                    | Code::LjRetm
                    | Code::LjCallt
                    | Code::LjCallmt
            )
        {
            return Err(LuaDecodeError::invalid(
                insn.address(),
                "LuaJIT return or tail call can leave a local upvalue open",
            ));
        }
        let after = if raw.code() == Code::LjUclo {
            before.filter(|&slot| slot < a)
        } else {
            before.into_iter().chain(captured).min()
        };
        let mut propagate = |address: u64| {
            let next = insns
                .binary_search_by_key(&address, InsnView::address)
                .unwrap();
            let joined = match incoming[next] {
                None => Some(after),
                Some(old) => Some(old.into_iter().chain(after).min()),
            };
            if incoming[next] != joined {
                incoming[next] = joined;
                pending.push_back(next);
            }
        };
        match insn.flow_control() {
            FlowClass::Sequential | FlowClass::Call => propagate(insn.next_address()),
            FlowClass::ConditionalBranch => {
                propagate(insn.next_address());
                propagate(insn.branch_target().unwrap());
            }
            FlowClass::UnconditionalBranch => propagate(insn.branch_target().unwrap()),
            _ => {}
        }
    }
    Ok(())
}

/// A Lua 5.4 fast return may skip luaF_close only when no local upvalue or
/// to-be-closed slot can be open on any incoming path. Tail calls cannot have
/// pending to-be-closed slots even when K closes ordinary upvalues. The lowest
/// possibly open slot of each kind is sufficient: CLOSE A removes all at A+.
fn verify_lua54_close_paths(
    insns: &[LuaInsn],
    context: Option<(&LuaModule<'_>, usize, &Prototype<'_>)>,
) -> Result<(), LuaDecodeError> {
    use architectura_core::{FlowClass, InsnView};
    use std::collections::VecDeque;

    let Some((module, _, prototype)) = context else {
        return Ok(());
    };
    if insns
        .first()
        .is_none_or(|insn| insn.instruction().version() != Version::Lua54)
    {
        return Ok(());
    }
    // Outer None is unreachable; the pair tracks local captures and TBC slots.
    let mut incoming: Vec<Option<(Option<u32>, Option<u32>)>> = vec![None; insns.len()];
    incoming[0] = Some((None, None));
    let mut pending = VecDeque::from([0]);
    while let Some(index) = pending.pop_front() {
        let insn = &insns[index];
        let raw = insn.instruction();
        let before = incoming[index].unwrap();
        let a = raw.a().unwrap_or(0);
        let captured = match raw.code() {
            Code::Closure => {
                let child = prototype.children()[raw.bx().unwrap() as usize];
                module
                    .captures(child)
                    .unwrap()
                    .iter()
                    .filter_map(|capture| {
                        if let crate::lua::CaptureSource::Local(slot) = capture.source {
                            Some(slot)
                        } else {
                            None
                        }
                    })
                    .min()
            }
            _ => None,
        };
        let closing = match raw.code() {
            Code::Tbc => Some(a),
            Code::Tforprep => Some(a + 3),
            _ => None,
        };
        let after = if raw.code() == Code::Close {
            (
                before.0.filter(|&slot| slot < a),
                before.1.filter(|&slot| slot < a),
            )
        } else {
            (
                before.0.into_iter().chain(captured).min(),
                before.1.into_iter().chain(closing).min(),
            )
        };
        if (before.0.is_some() || before.1.is_some())
            && (matches!(raw.code(), Code::Return | Code::Tailcall) && raw.k() != Some(true)
                || matches!(raw.code(), Code::Return0 | Code::Return1))
        {
            return Err(LuaDecodeError::invalid(
                insn.address(),
                "Lua 5.4 return can leave a captured or to-be-closed slot open",
            ));
        }
        if raw.code() == Code::Tailcall && before.1.is_some() {
            return Err(LuaDecodeError::invalid(
                insn.address(),
                "Lua 5.4 tail call has a pending to-be-closed slot",
            ));
        }
        let mut propagate = |address: u64| {
            let next = insns
                .binary_search_by_key(&address, InsnView::address)
                .unwrap();
            let joined = match (incoming[next], after) {
                (None, _) => Some(after),
                (Some(old), new) => Some((
                    old.0.into_iter().chain(new.0).min(),
                    old.1.into_iter().chain(new.1).min(),
                )),
            };
            if incoming[next] != joined {
                incoming[next] = joined;
                pending.push_back(next);
            }
        };
        match insn.flow_control() {
            FlowClass::Sequential | FlowClass::Call => propagate(insn.next_address()),
            FlowClass::ConditionalBranch => {
                propagate(insn.next_address());
                propagate(insn.branch_target().unwrap());
            }
            FlowClass::UnconditionalBranch => propagate(insn.branch_target().unwrap()),
            _ => {}
        }
    }
    Ok(())
}

/// A step can only use loop-control slots after its producer has run.
/// Structural pairing alone does not rule out a separate jump into the step.
fn verify_loop_producer_paths(insns: &[LuaInsn]) -> Result<(), LuaDecodeError> {
    use architectura_core::{FlowClass, InsnView};
    if !insns.iter().any(|i| {
        matches!(
            i.opcode(),
            Code::Forprep
                | Code::LjFori
                | Code::Tforprep
                | Code::Tforcall
                | Code::LjIterc
                | Code::LjItern
                | Code::LjIsnext
        )
    }) {
        return Ok(());
    }
    let len = insns.len();
    let mut successors = vec![Vec::new(); len];
    let mut predecessors = vec![Vec::new(); len];
    for (index, insn) in insns.iter().enumerate() {
        let next = matches!(
            insn.flow_control(),
            FlowClass::Sequential | FlowClass::Call | FlowClass::ConditionalBranch
        );
        let branch = matches!(
            insn.flow_control(),
            FlowClass::ConditionalBranch | FlowClass::UnconditionalBranch
        );
        for address in [
            next.then(|| insn.next_address()),
            branch.then(|| insn.branch_target().unwrap()),
        ]
        .into_iter()
        .flatten()
        {
            let target = insns
                .binary_search_by_key(&address, InsnView::address)
                .unwrap();
            if !successors[index].contains(&target) {
                successors[index].push(target);
                predecessors[target].push(index);
            }
        }
    }
    let mut seen = vec![false; len];
    let mut postorder = Vec::new();
    seen[0] = true;
    let mut stack = vec![(0, 0)];
    while let Some((index, edge)) = stack.last_mut() {
        if let Some(&target) = successors[*index].get(*edge) {
            *edge += 1;
            if !seen[target] {
                seen[target] = true;
                stack.push((target, 0));
            }
        } else {
            postorder.push(*index);
            stack.pop();
        }
    }
    postorder.reverse();
    let mut rank = vec![usize::MAX; len];
    for (order, &index) in postorder.iter().enumerate() {
        rank[index] = order;
    }
    let mut idom = vec![None; len];
    idom[0] = Some(0);
    let intersect = |mut left: usize, mut right: usize, idom: &[Option<usize>]| {
        while left != right {
            while rank[left] > rank[right] {
                left = idom[left].unwrap();
            }
            while rank[right] > rank[left] {
                right = idom[right].unwrap();
            }
        }
        left
    };
    loop {
        let mut changed = false;
        for &index in postorder.iter().skip(1) {
            let mut incoming = predecessors[index]
                .iter()
                .copied()
                .filter(|&p| idom[p].is_some());
            let Some(first) = incoming.next() else {
                continue;
            };
            let parent = incoming.fold(first, |dom, p| intersect(dom, p, &idom));
            if idom[index] != Some(parent) {
                idom[index] = Some(parent);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut children = vec![Vec::new(); len];
    for &index in postorder.iter().skip(1) {
        children[idom[index].unwrap()].push(index);
    }
    let mut begin = vec![0; len];
    let mut end = vec![0; len];
    let mut clock = 0;
    let mut stack = vec![(0, false)];
    while let Some((index, closing)) = stack.pop() {
        clock += 1;
        if closing {
            end[index] = clock;
        } else {
            begin[index] = clock;
            stack.push((index, true));
            stack.extend(children[index].iter().rev().map(|&child| (child, false)));
        }
    }
    for (index, insn) in insns.iter().enumerate() {
        let step_address = match insn.opcode() {
            Code::Forprep if insn.instruction().version() != Version::Lua54 => insn.branch_target(),
            Code::Forprep | Code::LjFori => insn.branch_target().and_then(|at| at.checked_sub(4)),
            Code::Tforprep => insn.branch_target().and_then(|at| at.checked_add(4)),
            Code::LjIsnext => insn.branch_target(),
            Code::Tforcall | Code::LjIterc | Code::LjItern => Some(insn.next_address()),
            _ => None,
        };
        let Some(step) =
            step_address.and_then(|at| insns.binary_search_by_key(&at, InsnView::address).ok())
        else {
            continue;
        };
        if matches!(insn.opcode(), Code::LjIterc | Code::LjItern)
            && (!matches!(insns[step].opcode(), Code::LjIterl | Code::LjIiterl)
                || insns[step].instruction().a() != insn.instruction().a())
        {
            continue;
        }
        if seen[step] && (!seen[index] || begin[index] > begin[step] || end[step] > end[index]) {
            let detail = if insn.opcode() == Code::LjIsnext {
                "specialized iterator can be entered without its preparation"
            } else if matches!(
                insn.opcode(),
                Code::Tforcall | Code::LjIterc | Code::LjItern
            ) {
                "iterator step can be entered without its call"
            } else {
                "loop step can be entered without its preparation"
            };
            return Err(LuaDecodeError::invalid(insns[step].address(), detail));
        }
    }
    Ok(())
}

/// Track known exact PUC stack tops through calls, varargs and dialect-specific
/// restore points. Lua 5.4 enters with an unknown caller top; earlier VMs enter
/// at the prototype frame end. Open producers leave the top unknown because
/// their result count depends on runtime inputs. Ordinary instructions preserve
/// the physical top in release builds. One reachable known short path suffices
/// to reject an open input at a branch join.
fn verify_puc_top(
    insns: &[LuaInsn],
    prototype: Option<&Prototype<'_>>,
) -> Result<(), LuaDecodeError> {
    use architectura_core::{FlowClass, InsnView};
    use std::collections::VecDeque;

    let Some(first) = insns.first() else {
        return Ok(());
    };
    let version = first.instruction().version();
    if version.is_luajit() {
        return Ok(());
    }
    let frame = prototype.map_or(256, |p| u32::from(p.max_stack_size));
    // Outer None means unreachable; inner None means no known exact top.
    let mut incoming: Vec<Option<Option<u32>>> = vec![None; insns.len()];
    // The shortest known path catches missing open inputs; the longest known
    // path catches SETLIST's index overflow. Unknown tops do not
    // erase either concrete witness at a branch join.
    let mut incoming_high: Vec<Option<u32>> = vec![None; insns.len()];
    incoming[0] = Some((version != Version::Lua54).then_some(frame));
    incoming_high[0] = (version != Version::Lua54).then_some(frame);
    let mut pending = VecDeque::from([0]);
    while let Some(index) = pending.pop_front() {
        let insn = &insns[index];
        let raw = insn.instruction();
        let before = incoming[index].unwrap();
        let a = raw.a().unwrap_or(0);
        let transition = |before: Option<u32>| match raw.code() {
            Code::Call => match raw.c().unwrap() {
                0 => None,
                c if version == Version::Lua54 => Some(a + c - 1),
                _ => Some(frame),
            },
            Code::Varargprep => Some(a),
            Code::Vararg
                if (version == Version::Lua54 && raw.c() == Some(0))
                    || (version != Version::Lua54 && raw.b() == Some(0)) =>
            {
                None
            }
            Code::Setlist if version == Version::Lua51 && raw.b() == Some(0) => Some(frame),
            Code::Setlist if matches!(version, Version::Lua52 | Version::Lua53) => Some(frame),
            Code::Setlist if version == Version::Lua54 && raw.b() != Some(0) => Some(frame),
            Code::Concat if version == Version::Lua54 => Some(a + 1),
            Code::Concat if matches!(version, Version::Lua52 | Version::Lua53) => Some(frame),
            Code::Tforcall if version == Version::Lua54 => Some(a + 4 + raw.c().unwrap()),
            Code::Tforcall if version != Version::Lua54 => Some(frame),
            Code::Tforloop if version == Version::Lua51 => Some(frame),
            // Close callbacks may change the top in ways this pass cannot
            // prove statically. Open SETLIST preserves the incoming top.
            Code::Close if version == Version::Lua54 => None,
            _ => before,
        };
        let after = transition(before);
        let after_high = transition(incoming_high[index]);
        let mut propagate = |address: u64| {
            let next = insns
                .binary_search_by_key(&address, InsnView::address)
                .unwrap();
            let joined = match (incoming[next], after) {
                (None, _) => Some(after),
                (Some(None), Some(top)) => Some(Some(top)),
                (Some(Some(old)), Some(top)) => Some(Some(old.min(top))),
                (old, None) => old,
            };
            if incoming[next] != joined {
                incoming[next] = joined;
                pending.push_back(next);
            }
            let joined_high = incoming_high[next].into_iter().chain(after_high).max();
            if incoming_high[next] != joined_high {
                incoming_high[next] = joined_high;
                pending.push_back(next);
            }
        };
        match insn.flow_control() {
            FlowClass::Sequential | FlowClass::Call => propagate(insn.next_address()),
            FlowClass::ConditionalBranch => {
                propagate(insn.next_address());
                propagate(insn.branch_target().unwrap());
            }
            FlowClass::UnconditionalBranch => propagate(insn.branch_target().unwrap()),
            _ => {}
        }
    }
    for ((insn, state), high) in insns.iter().zip(incoming).zip(incoming_high) {
        let Some(Some(top)) = state else { continue };
        let raw = insn.instruction();
        let a = raw.a().unwrap_or(0);
        let open_start = match raw.code() {
            Code::Call | Code::Tailcall if raw.b() == Some(0) => Some(a + 1),
            Code::Return if raw.b() == Some(0) => Some(a),
            Code::Setlist if raw.b() == Some(0) => Some(a + 1),
            _ => None,
        };
        if open_start.is_some_and(|start| top < start) {
            return Err(LuaDecodeError::invalid(
                insn.address(),
                if version == Version::Lua54 {
                    "open register range starts beyond the known Lua 5.4 stack top"
                } else {
                    "open register range starts beyond the known Lua stack top"
                },
            ));
        }
        if raw.code() == Code::Setlist
            && raw.b() == Some(0)
            && let Some(high) = high
        {
            let first = a + 1;
            let count = high.saturating_sub(first);
            let (base, limit) = if version == Version::Lua54 {
                (
                    u64::from(raw.c().unwrap())
                        + insn
                            .payload()
                            .first()
                            .map_or(0, |p| u64::from(p.ax().unwrap()) * 256),
                    u64::from(u32::MAX),
                )
            } else {
                ((crate::lua::lists::block(insn) - 1) * 50, i32::MAX as u64)
            };
            if base + u64::from(count) > limit {
                return Err(LuaDecodeError::invalid(
                    insn.address(),
                    "open SETLIST index arithmetic overflows its VM domain",
                ));
            }
        }
    }
    Ok(())
}

// Admit compiler pairings, including ADDI used for subtraction and SHRI used
// for left shifts. A mismatched pair would give the fast and fallback routes
// different operations or different operands.
fn metamethod(raw: &Instruction, payload: &[Instruction]) -> Result<(), LuaDecodeError> {
    let Some(mm) = payload
        .first()
        .filter(|p| matches!(p.code(), Code::Mmbin | Code::Mmbini | Code::Mmbink))
    else {
        return Ok(());
    };
    let event = match raw.code() {
        Code::Add | Code::Addk | Code::Addi => 6,
        Code::Sub | Code::Subk => 7,
        Code::Mul | Code::Mulk => 8,
        Code::Mod | Code::Modk => 9,
        Code::Pow | Code::Powk => 10,
        Code::Div | Code::Divk => 11,
        Code::Idiv | Code::Idivk => 12,
        Code::Band | Code::Bandk => 13,
        Code::Bor | Code::Bork => 14,
        Code::Bxor | Code::Bxork => 15,
        Code::Shl | Code::Shli => 16,
        Code::Shr | Code::Shri => 17,
        _ => unreachable!(),
    };
    let same = raw.c() == mm.b();
    let flip = mm.k() == Some(true);
    let valid = raw.b() == mm.a()
        && match mm.code() {
            Code::Mmbin => same && mm.c() == Some(event),
            Code::Mmbink => {
                same && mm.c() == Some(event) && (!flip || matches!(event, 6 | 8 | 13..=15))
            }
            Code::Mmbini => match raw.code() {
                Code::Addi => {
                    same && mm.c() == Some(6)
                        || !flip && mm.c() == Some(7) && raw.c().unwrap() + mm.b().unwrap() == 254
                }
                Code::Shri => {
                    !flip
                        && (same && mm.c() == Some(17)
                            || mm.c() == Some(16) && raw.c().unwrap() + mm.b().unwrap() == 254)
                }
                Code::Shli => flip && same && mm.c() == Some(16),
                _ => false,
            },
            _ => false,
        };
    if valid {
        Ok(())
    } else {
        Err(LuaDecodeError::invalid(
            mm.ip(),
            "arithmetic metamethod payload disagrees with its instruction",
        ))
    }
}

fn constants(
    raw: &Instruction,
    payload: &[Instruction],
    module: &LuaModule<'_>,
    index: usize,
    prototype: &Prototype<'_>,
) -> Result<(), LuaDecodeError> {
    let pool = module.constants(index).unwrap();
    let jit = raw.version().is_luajit();
    let fail = |detail| LuaDecodeError::invalid(raw.ip(), detail);
    if raw.code() == Code::Loadkx && payload[0].ax().unwrap() >= prototype.constant_count {
        return Err(fail("extended constant index is out of range"));
    }
    for word in std::iter::once(raw).chain(payload) {
        if matches!(word.code(), Code::Data | Code::Extraarg) {
            continue;
        }
        for i in 0..word.op_count() {
            match semantic_operand(word, i) {
                Operand::Upvalue(u) if u >= prototype.upvalue_count => {
                    return Err(fail("upvalue index is out of range"))
                }
                Operand::Constant(k) if !jit && k >= prototype.constant_count => {
                    return Err(fail("constant index is out of range"))
                }
                Operand::Function(k) if !jit && k as usize >= prototype.children().len() => {
                    return Err(fail("closure child prototype is out of range"))
                }
                Operand::NumberConstant(k) if jit && k as usize >= pool.numbers.len() => {
                    return Err(fail("LuaJIT numeric constant index is out of range"))
                }
                Operand::StringConstant(k)
                | Operand::TableConstant(k)
                | Operand::Cdata(k)
                | Operand::Function(k)
                    if jit =>
                {
                    let value = pool
                        .values
                        .get(k as usize)
                        .ok_or_else(|| fail("LuaJIT GC constant index is out of range"))?;
                    let valid = match semantic_operand(word, i) {
                        Operand::StringConstant(_) => matches!(value, LuaConstant::String(_)),
                        Operand::TableConstant(_) => {
                            matches!(value, LuaConstant::Table(_))
                        }
                        Operand::Cdata(_) => {
                            matches!(value, LuaConstant::Object { kind: 2..=4, .. })
                        }
                        Operand::Function(_) => matches!(value, LuaConstant::Prototype(_)),
                        _ => unreachable!(),
                    };
                    if !valid {
                        return Err(fail("LuaJIT GC constant has the wrong type"));
                    }
                }
                _ => {}
            }
        }
    }
    let string_index = match raw.code() {
        Code::Getglobal | Code::Setglobal => raw.bx(),
        Code::Gettabup | Code::Getfield if raw.version() == Version::Lua54 => raw.c(),
        Code::Settabup | Code::Setfield if raw.version() == Version::Lua54 => raw.b(),
        Code::SelfOp if raw.version() == Version::Lua54 && raw.k() == Some(true) => raw.c(),
        _ => None,
    };
    if let Some(k) = string_index
        && !matches!(pool.values.get(k as usize), Some(LuaConstant::String(_)))
    {
        return Err(fail("field/global key constant must be a string"));
    }
    if raw.version() == Version::Lua54 {
        let k = raw.c().unwrap_or(0) as usize;
        match raw.code() {
            Code::Bandk | Code::Bork | Code::Bxork
                if !matches!(pool.values.get(k), Some(LuaConstant::Integer(_))) =>
            {
                return Err(fail("Lua 5.4 bitwise constant must be an integer"));
            }
            Code::Addk
            | Code::Subk
            | Code::Mulk
            | Code::Modk
            | Code::Powk
            | Code::Divk
            | Code::Idivk
                if !matches!(
                    pool.values.get(k),
                    Some(LuaConstant::Integer(_) | LuaConstant::Number { .. })
                ) =>
            {
                return Err(fail("Lua 5.4 arithmetic constant must be numeric"));
            }
            _ => {}
        }
    }
    Ok(())
}
