//! Loop route selection and frame-window admission; transformations are ASEM.
use crate::lua::normalize::{immediate, slot};
use crate::lua::{LuaDecodeError, LuaInsn, LuaModule, LuaRoute};
use architectura_core::{FlowClass, InsnView, OperandView};
use flua::{Code, Version};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LoopRoute {
    PrepGuard,
    CoercePrep,
    NarrowCoerceValue,
    NarrowIntegerCoerceValue,
    LimitRange,
    LimitRangeNarrow,
    LimitAdjust,
    LimitLower,
    LimitUpper,
    LimitConvert,
    LimitFallback,
    LimitClip,
    IntCoercePrep53,
    IntCoercePrep53Narrow,
    IntCoerceStart54,
    IntCoercePrep54,
    IntCoercePrep54Narrow,
    StepGuard,
    LegacyPrep,
    LegacyPrep32,
    IntegralPrep32,
    IntegralPrep64,
    FloatPrep53,
    FloatPrep54,
    FloatPrep53Narrow,
    FloatPrep54Narrow,
    MixedPrepGuard,
    MixedPrep53,
    MixedPrep54,
    MixedPrep53Narrow,
    MixedPrep54Narrow,
    IntPrep53,
    IntPrep53Narrow,
    IntLimitPrep53,
    IntLimitPrep53Narrow,
    IntPrep54,
    IntPrep54Narrow,
    IntLimitPrep54,
    IntLimitPrep54Narrow,
    IntPrep54Commit,
    IntPrep54NarrowCommit,
    IntStep53,
    IntStep53Narrow,
    IntStep54,
    IntStep54Narrow,
    IntStep53Commit,
    IntStep53NarrowCommit,
    IntStep54Commit,
    IntStep54NarrowCommit,
    FloatStep,
    FloatStep32,
    IntegralStep32,
    IntegralStep64,
    JitPrep,
    JitStep,
    JitIntPrep,
    JitIntStep,
    IteratorCheck,
    IteratorCommit,
}
impl LoopRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrepGuard => "LOOP_PREP_GUARD",
            Self::CoercePrep => "LOOP_COERCE_PREP",
            Self::NarrowCoerceValue => "LOOP_NARROW_COERCE_VALUE",
            Self::NarrowIntegerCoerceValue => "LOOP_NARROW_INTEGER_COERCE_VALUE",
            Self::LimitRange => "LOOP_LIMIT_RANGE",
            Self::LimitRangeNarrow => "LOOP_LIMIT_RANGE_NARROW",
            Self::LimitAdjust => "LOOP_LIMIT_ADJUST",
            Self::LimitLower => "LOOP_LIMIT_LOWER",
            Self::LimitUpper => "LOOP_LIMIT_UPPER",
            Self::LimitConvert => "LOOP_LIMIT_CONVERT",
            Self::LimitFallback => "LOOP_LIMIT_FALLBACK",
            Self::LimitClip => "LOOP_LIMIT_CLIP",
            Self::IntCoercePrep53 => "LOOP_INT_COERCE_PREP53",
            Self::IntCoercePrep53Narrow => "LOOP_INT_COERCE_PREP53_NARROW",
            Self::IntCoerceStart54 => "LOOP_INT_COERCE_START54",
            Self::IntCoercePrep54 => "LOOP_INT_COERCE_PREP54",
            Self::IntCoercePrep54Narrow => "LOOP_INT_COERCE_PREP54_NARROW",
            Self::StepGuard => "LOOP_STEP_GUARD",
            Self::LegacyPrep => "LOOP_LEGACY_PREP",
            Self::LegacyPrep32 => "LOOP_LEGACY_PREP32",
            Self::IntegralPrep32 => "LOOP_INTEGRAL_PREP32",
            Self::IntegralPrep64 => "LOOP_INTEGRAL_PREP64",
            Self::FloatPrep53 => "LOOP_FLOAT_PREP53",
            Self::FloatPrep54 => "LOOP_FLOAT_PREP54",
            Self::FloatPrep53Narrow => "LOOP_FLOAT_PREP53_NARROW",
            Self::FloatPrep54Narrow => "LOOP_FLOAT_PREP54_NARROW",
            Self::MixedPrepGuard => "LOOP_MIXED_PREP_GUARD",
            Self::MixedPrep53 => "LOOP_MIXED_PREP53",
            Self::MixedPrep54 => "LOOP_MIXED_PREP54",
            Self::MixedPrep53Narrow => "LOOP_MIXED_PREP53_NARROW",
            Self::MixedPrep54Narrow => "LOOP_MIXED_PREP54_NARROW",
            Self::IntPrep53 => "LOOP_INT_PREP53",
            Self::IntPrep53Narrow => "LOOP_INT_PREP53_NARROW",
            Self::IntLimitPrep53 => "LOOP_INT_LIMIT_PREP53",
            Self::IntLimitPrep53Narrow => "LOOP_INT_LIMIT_PREP53_NARROW",
            Self::IntPrep54 => "LOOP_INT_PREP54",
            Self::IntPrep54Narrow => "LOOP_INT_PREP54_NARROW",
            Self::IntLimitPrep54 => "LOOP_INT_LIMIT_PREP54",
            Self::IntLimitPrep54Narrow => "LOOP_INT_LIMIT_PREP54_NARROW",
            Self::IntPrep54Commit => "LOOP_INT_PREP54_COMMIT",
            Self::IntPrep54NarrowCommit => "LOOP_INT_PREP54_NARROW_COMMIT",
            Self::IntStep53 => "LOOP_INT_STEP53",
            Self::IntStep53Narrow => "LOOP_INT_STEP53_NARROW",
            Self::IntStep54 => "LOOP_INT_STEP54",
            Self::IntStep54Narrow => "LOOP_INT_STEP54_NARROW",
            Self::IntStep53Commit => "LOOP_INT_STEP53_COMMIT",
            Self::IntStep53NarrowCommit => "LOOP_INT_STEP53_NARROW_COMMIT",
            Self::IntStep54Commit => "LOOP_INT_STEP54_COMMIT",
            Self::IntStep54NarrowCommit => "LOOP_INT_STEP54_NARROW_COMMIT",
            Self::FloatStep => "LOOP_FLOAT_STEP",
            Self::FloatStep32 => "LOOP_FLOAT_STEP32",
            Self::IntegralStep32 => "LOOP_INTEGRAL_STEP32",
            Self::IntegralStep64 => "LOOP_INTEGRAL_STEP64",
            Self::JitPrep => "LOOP_JIT_PREP",
            Self::JitStep => "LOOP_JIT_STEP",
            Self::JitIntPrep => "LOOP_JIT_INT_PREP",
            Self::JitIntStep => "LOOP_JIT_INT_STEP",
            Self::IteratorCheck => "LOOP_ITERATOR_CHECK",
            Self::IteratorCommit => "LOOP_ITERATOR_COMMIT",
        }
    }
}
pub(crate) struct Expansion {
    pub route: LoopRoute,
    pub operands: Vec<OperandView>,
    pub helpers: Vec<LuaInsn>,
}
fn window(
    first: u32,
    last: u32,
    original: &LuaInsn,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
) -> Result<(), LuaDecodeError> {
    if last > 255
        || first > last
        || module.is_some_and(|m| last >= u32::from(m.prototypes()[prototype].max_stack_size))
    {
        return Err(LuaDecodeError::invalid(
            original.address(),
            "loop register window exceeds the frame",
        ));
    }
    Ok(())
}

pub(crate) fn normalize(
    original: &LuaInsn,
    module: Option<&LuaModule<'_>>,
    prototype: usize,
    at: u64,
) -> Result<Option<Expansion>, LuaDecodeError> {
    use LoopRoute::*;
    let raw = original.instruction();
    let version = raw.version();
    let a = raw.a().unwrap_or(0);
    let prepare = matches!(raw.code(), Code::Forprep | Code::LjFori);
    let numeric = prepare || matches!(raw.code(), Code::Forloop | Code::LjForl | Code::LjIforl);
    let iterator = (raw.code() == Code::Tforloop && version != Version::Lua51)
        || matches!(raw.code(), Code::LjIterl | Code::LjIiterl);
    if !numeric && !iterator {
        return Ok(None);
    }
    let mut helpers = Vec::new();
    let mut pipeline_patches = Vec::new();
    let mut allocate = |route, operands, conditional| {
        let address = at + helpers.len() as u64 * 4;
        let mut insn = original.synthesize(address, route, operands);
        if conditional {
            insn.set_flow(FlowClass::ConditionalBranch);
        }
        helpers.push(insn);
        address
    };
    let target = original
        .branch_target()
        .expect("normalized loop has a branch");
    let next = original.next_address();
    if iterator {
        let (control, result) = if version.is_luajit() {
            (
                a.checked_sub(1).ok_or_else(|| {
                    LuaDecodeError::invalid(raw.ip(), "iterator control slot underflows")
                })?,
                a,
            )
        } else if version == Version::Lua54 {
            (a + 2, a + 4)
        } else {
            (a, a + 1)
        };
        window(control, result, original, module, prototype)?;
        let mut operands = vec![
            slot(control),
            slot(result),
            immediate(0),
            immediate(0),
            immediate(target),
            immediate(next),
            immediate(0),
        ];
        let commit = allocate(LuaRoute::Loop(IteratorCommit), operands.clone(), false);
        operands[6] = immediate(commit);
        return Ok(Some(Expansion {
            route: IteratorCheck,
            operands,
            helpers,
        }));
    }
    window(a, a + 3, original, module, prototype)?;
    let narrow_float = module.is_some_and(|m| {
        m.header().number_size == 4
            && !m.header().integral_numbers
            && matches!(
                version,
                Version::Lua51 | Version::Lua52 | Version::Lua53 | Version::Lua54
            )
    });
    let narrow_integer = module.is_some_and(|m| {
        matches!(version, Version::Lua53 | Version::Lua54)
            && m.header().integer_size == 4
            && matches!(m.header().number_size, 4 | 8)
            && !m.header().integral_numbers
    });
    let integral_width = module.and_then(|m| {
        (m.header().integral_numbers && matches!(version, Version::Lua51 | Version::Lua52))
            .then_some(m.header().number_size)
    });
    if !crate::lua::scalar::wide_numbers(module, version)
        && !narrow_float
        && !narrow_integer
        && integral_width.is_none()
    {
        return Ok(None);
    }
    let modern = matches!(version, Version::Lua53 | Version::Lua54);
    let mut fallback = original.operands()[..6].to_vec();
    fallback.push(immediate(target));
    let unconditional = prepare && !version.is_luajit() && version != Version::Lua54;
    if !unconditional {
        fallback.push(immediate(next));
    }
    let fallback = allocate(
        if unconditional {
            LuaRoute::RuntimeContinue
        } else {
            LuaRoute::RuntimeBranchContinue
        },
        fallback,
        !unconditional,
    );
    let common = vec![
        slot(a),
        slot(a + 1),
        slot(a + 2),
        slot(a + 3),
        immediate(target),
        immediate(next),
        immediate(fallback),
    ];
    let mut make = |route, commit: Option<LoopRoute>, conditional| {
        let mut operands = common.clone();
        operands.push(immediate(0));
        if let Some(commit) = commit {
            let address = allocate(LuaRoute::Loop(commit), operands.clone(), false);
            operands[6] = immediate(address);
        }
        allocate(LuaRoute::Loop(route), operands, conditional)
    };
    let float = if integral_width.is_some() {
        fallback
    } else if version.is_luajit() {
        make(if prepare { JitPrep } else { JitStep }, None, true)
    } else if narrow_float {
        make(
            if prepare {
                match version {
                    Version::Lua53 => FloatPrep53Narrow,
                    Version::Lua54 => FloatPrep54Narrow,
                    _ => LegacyPrep32,
                }
            } else {
                FloatStep32
            },
            None,
            !prepare || version == Version::Lua54,
        )
    } else if !prepare {
        make(FloatStep, None, true)
    } else if version == Version::Lua54 {
        make(FloatPrep54, None, true)
    } else {
        make(if modern { FloatPrep53 } else { LegacyPrep }, None, false)
    };
    let integer = if let Some(width) = integral_width {
        make(
            match (prepare, width) {
                (true, 4) => IntegralPrep32,
                (true, _) => IntegralPrep64,
                (false, 4) => IntegralStep32,
                (false, _) => IntegralStep64,
            },
            None,
            !prepare,
        )
    } else if version.is_luajit() {
        make(if prepare { JitIntPrep } else { JitIntStep }, None, true)
    } else if !modern {
        fallback
    } else if prepare && version == Version::Lua54 && narrow_integer {
        make(IntPrep54Narrow, Some(IntPrep54NarrowCommit), true)
    } else if prepare && version == Version::Lua54 {
        make(IntPrep54, Some(IntPrep54Commit), true)
    } else if prepare && narrow_integer {
        make(IntPrep53Narrow, None, false)
    } else if prepare {
        make(IntPrep53, None, false)
    } else if version == Version::Lua54 && narrow_integer {
        make(IntStep54Narrow, Some(IntStep54NarrowCommit), true)
    } else if version == Version::Lua54 {
        make(IntStep54, Some(IntStep54Commit), true)
    } else if narrow_integer {
        make(IntStep53Narrow, Some(IntStep53NarrowCommit), true)
    } else {
        make(IntStep53, Some(IntStep53Commit), true)
    };
    let integer_float_limit = if modern && prepare {
        let mut provisional = common.clone();
        provisional.extend((0..6).map(|_| immediate(0)));
        let mut addresses = Vec::new();
        for route in [
            LimitAdjust,
            LimitLower,
            LimitUpper,
            LimitConvert,
            LimitFallback,
        ] {
            addresses.push(allocate(LuaRoute::Loop(route), provisional.clone(), true));
        }
        let mut operands = common.clone();
        operands.extend(addresses.iter().copied().map(immediate));
        operands.push(immediate(
            u64::from(version == Version::Lua54) | (u64::from(narrow_integer) << 2),
        ));
        for address in addresses {
            pipeline_patches.push((address, operands.clone()));
        }
        allocate(
            LuaRoute::Loop(match (version, narrow_integer) {
                (Version::Lua54, true) => IntLimitPrep54Narrow,
                (Version::Lua54, false) => IntLimitPrep54,
                (_, true) => IntLimitPrep53Narrow,
                (_, false) => IntLimitPrep53,
            }),
            operands,
            true,
        )
    } else {
        fallback
    };
    let coerce = if prepare {
        let mut operands = common.clone();
        operands.push(immediate(u64::from(unconditional)));
        allocate(LuaRoute::Loop(CoercePrep), operands, !unconditional)
    } else {
        fallback
    };
    let mixed_float = if modern && prepare {
        let mut choices = common.clone();
        for mask in [1, 2, 3, 4, 6] {
            let mut operands = common.clone();
            operands.push(immediate(mask));
            let address = allocate(
                LuaRoute::Loop(match (version, narrow_float) {
                    (Version::Lua54, true) => MixedPrep54Narrow,
                    (Version::Lua54, false) => MixedPrep54,
                    (_, true) => MixedPrep53Narrow,
                    (_, false) => MixedPrep53,
                }),
                operands,
                version == Version::Lua54,
            );
            choices.push(immediate(address));
        }
        choices.push(immediate(coerce)); // integer initial/step, float limit
        allocate(LuaRoute::Loop(MixedPrepGuard), choices, true)
    } else {
        fallback
    };
    let mut operands = common;
    operands.extend([
        immediate(0),
        immediate(integer),
        immediate(float),
        immediate(fallback),
        immediate(u64::from(
            modern || version.is_luajit() || integral_width.is_some(),
        )),
        immediate(u64::from(modern)),
        immediate(u64::from(prepare)),
        immediate(integer_float_limit),
        immediate(mixed_float),
        immediate(coerce),
        immediate(u64::from(modern)),
    ]);
    for (address, operands) in pipeline_patches {
        let helper = helpers.iter_mut().find(|i| i.address() == address).unwrap();
        helper.set_route(helper.route(), operands);
    }
    Ok(Some(Expansion {
        route: if prepare { PrepGuard } else { StepGuard },
        operands,
        helpers,
    }))
}
