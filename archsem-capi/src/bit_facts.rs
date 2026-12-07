//! Register-level bit-fact and demanded-bits analysis C ABI.
//!
//! Exposes [`RegisterBitAnalysis`] and [`RepeatBitAnalysis`] through flat,
//! pointer-stable records (`archsem_bit_effects`) and reusable analysis handles
//! (`archsem_bit_analysis`).

use std::ptr;

use architectura::ir::{Fragment, Node};
use architectura::simplify::{
    AnalysisError, OutputDemand, RegisterBitAnalysis, RegisterBitEffects, RepeatBitAnalysis,
};
use architectura_core::{
    OpaqueRegisterEffect, OpaqueRegisterEffectKind, OpaqueRegisterTarget, RegisterDesc, RegisterId,
    RegisterRole, RegisterWritePolicy,
};

use crate::abi::{self, NO_VALUE};
use crate::lift::Failure;
use crate::names::Namer;
use crate::optimize::register_desc;
use crate::platform::Platform;
use crate::view::{register, Strings};
use crate::{
    array, bytes, guarded, invalid, sized, write_count, Error, FragmentView, LifterHandle,
};

enum InnerAnalysis {
    Fragment(Box<RegisterBitAnalysis>),
    Repeat(Box<RepeatBitAnalysis>),
}

/// Reusable forward known-bits analysis for one fragment or repeat group.
pub struct BitAnalysis {
    inner: InnerAnalysis,
    namer: Namer,
    platform: Option<Platform>,
    written_flags: Vec<RegisterId>,
}

/// Flat register bit demands and write facts computed for one [`OutputDemand`].
pub struct BitEffects {
    reads: Box<[abi::RegisterReadDemand]>,
    writes: Box<[abi::RegisterWriteFacts]>,
    opaque_registers: Box<[abi::IntrinsicRegisterEffect]>,
    indexed_access: bool,
    _limbs: Vec<Box<[u64]>>,
    _strings: Strings,
}

fn collect_written_flags<'a>(fragments: impl IntoIterator<Item = &'a Fragment>) -> Vec<RegisterId> {
    let mut flags = Vec::new();
    for fragment in fragments {
        for node in &fragment.nodes {
            if let Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } = node
                && reg.id.role == RegisterRole::Flag
            {
                flags.push(reg.id);
            }
        }
    }
    flags
}

fn analysis_failure(error: AnalysisError) -> Failure {
    let status = match error {
        AnalysisError::UnsupportedDemand { .. } => abi::STATUS_UNSUPPORTED,
        _ => abi::STATUS_LIFT_FAILED,
    };
    Failure::new(status, error.to_string())
}

/// Parse an optional `archsem_bit_demand` into an [`OutputDemand`].
///
/// # Safety
///
/// `demand` must be null or point at a valid `archsem_bit_demand` whose
/// `registers` array holds `register_count` valid records (each with a valid
/// limb slice and NUL-terminated name when present).
unsafe fn parse_demand(
    demand: *const abi::BitDemand,
    platform: Option<Platform>,
    written_flags: &[RegisterId],
) -> Result<OutputDemand, Failure> {
    // SAFETY: guaranteed by caller.
    let Some(record) = (unsafe { sized(demand, "bit_demand") })? else {
        return Ok(OutputDemand::all());
    };
    if record.flags & !abi::BIT_DEMAND_KNOWN_FLAGS != 0 {
        return Err(invalid(&format!(
            "unknown bit_demand flags {:#x}",
            record.flags & !abi::BIT_DEMAND_KNOWN_FLAGS
        )));
    }
    let mut out = OutputDemand::all();
    if record.flags & abi::BIT_DEMAND_DROP_FLAGS != 0 {
        for &flag in written_flags {
            out.drop_register(flag);
        }
    }
    // SAFETY: guaranteed by caller.
    let entries = unsafe {
        array(
            record.registers,
            record.register_count,
            "bit_demand.registers",
        )
    }?;
    for entry in entries {
        // SAFETY: guaranteed by caller.
        let desc = unsafe { register_desc(&entry.reg, platform) }?;
        // SAFETY: guaranteed by caller.
        let limbs = unsafe {
            array(
                entry.limbs,
                entry.limb_count as usize,
                "register_demand.limbs",
            )
        }?;
        out.set_register(desc.id, limbs);
    }
    Ok(out)
}

fn flatten_opaque_effect(
    namer: Namer,
    effect: OpaqueRegisterEffect,
    strings: &mut Strings,
) -> abi::IntrinsicRegisterEffect {
    let (target, reg) = match effect.target {
        OpaqueRegisterTarget::Slice(reg) => {
            (abi::OPAQUE_TARGET_SLICE, register(namer, reg, strings))
        }
        OpaqueRegisterTarget::Flag(reg) => (abi::OPAQUE_TARGET_FLAG, register(namer, reg, strings)),
        OpaqueRegisterTarget::Storage(id) => {
            let mut reg = register(namer, RegisterDesc::new(id, 0), strings);
            reg.bits = 0;
            (abi::OPAQUE_TARGET_STORAGE, reg)
        }
        OpaqueRegisterTarget::AllRegisters => {
            (abi::OPAQUE_TARGET_ALL_REGISTERS, abi::Register::NONE)
        }
        OpaqueRegisterTarget::AllFlags => (abi::OPAQUE_TARGET_ALL_FLAGS, abi::Register::NONE),
        OpaqueRegisterTarget::AllArchitecturalState => {
            (abi::OPAQUE_TARGET_ALL_STATE, abi::Register::NONE)
        }
        #[allow(unreachable_patterns)]
        _ => (abi::OPAQUE_TARGET_OTHER, abi::Register::NONE),
    };
    let (effect_kind, write_policy) = match effect.effect {
        OpaqueRegisterEffectKind::Read => (abi::OPAQUE_EFFECT_READ, 0),
        OpaqueRegisterEffectKind::Write { policy, .. } => (
            abi::OPAQUE_EFFECT_WRITE,
            match policy {
                RegisterWritePolicy::Default => abi::WRITE_POLICY_DEFAULT,
                RegisterWritePolicy::Merge => abi::WRITE_POLICY_MERGE,
                RegisterWritePolicy::ZeroUpper => abi::WRITE_POLICY_ZERO_UPPER,
            },
        ),
        OpaqueRegisterEffectKind::Preserved => (abi::OPAQUE_EFFECT_PRESERVED, 0),
        OpaqueRegisterEffectKind::Undefined => (abi::OPAQUE_EFFECT_UNDEFINED, 0),
        OpaqueRegisterEffectKind::ConservativeClobber => (abi::OPAQUE_EFFECT_CLOBBER, 0),
        #[allow(unreachable_patterns)]
        _ => (abi::OPAQUE_EFFECT_OTHER, 0),
    };
    abi::IntrinsicRegisterEffect {
        target,
        effect: effect_kind,
        reg,
        value: NO_VALUE,
        write_policy,
    }
}

fn build_effects(namer: Namer, effects: RegisterBitEffects) -> BitEffects {
    let mut strings = Strings::default();
    let mut limb_storage: Vec<Box<[u64]>> = Vec::new();

    let mut store_limbs = |values: &[u64]| -> (*const u64, u32) {
        let boxed: Box<[u64]> = values.to_vec().into_boxed_slice();
        let ptr = if boxed.is_empty() {
            ptr::null()
        } else {
            boxed.as_ptr()
        };
        let len = boxed.len() as u32;
        limb_storage.push(boxed);
        (ptr, len)
    };

    let reads: Box<[abi::RegisterReadDemand]> = effects
        .reads
        .iter()
        .map(|read| {
            let (demanded, limb_count) = store_limbs(read.demanded.limbs());
            abi::RegisterReadDemand {
                reg: register(namer, read.register, &mut strings),
                demanded,
                limb_count,
                demanded_bit_count: u32::from(read.demanded.count()),
            }
        })
        .collect();

    let writes: Box<[abi::RegisterWriteFacts]> = effects
        .writes
        .iter()
        .map(|write| {
            let limb_count = usize::from(write.register.bits).div_ceil(64);
            let zeros: Vec<u64> = (0..limb_count)
                .map(|i| write.facts.known.known_zero_limb(i).unwrap_or(0))
                .collect();
            let ones: Vec<u64> = (0..limb_count)
                .map(|i| write.facts.known.known_one_limb(i).unwrap_or(0))
                .collect();
            let (known_zero, stored_limbs) = store_limbs(&zeros);
            let (known_one, _) = store_limbs(&ones);
            let (has_unsigned_range, range_min, range_max) =
                if let Some(range) = write.facts.unsigned_range {
                    let (min, _) = store_limbs(range.minimum_limbs());
                    let (max, _) = store_limbs(range.maximum_limbs());
                    (1u8, min, max)
                } else {
                    (0u8, ptr::null(), ptr::null())
                };
            abi::RegisterWriteFacts {
                reg: register(namer, write.register, &mut strings),
                write_policy: match write.policy {
                    RegisterWritePolicy::Default => abi::WRITE_POLICY_DEFAULT,
                    RegisterWritePolicy::Merge => abi::WRITE_POLICY_MERGE,
                    RegisterWritePolicy::ZeroUpper => abi::WRITE_POLICY_ZERO_UPPER,
                },
                conditional: u8::from(write.conditional),
                may_be_invalid: u8::from(write.facts.may_be_invalid),
                choice_dependent: u8::from(write.facts.choice_dependent),
                has_unsigned_range,
                known_zero,
                known_one,
                range_min,
                range_max,
                limb_count: stored_limbs,
                reserved: 0,
            }
        })
        .collect();

    let opaque_registers: Box<[abi::IntrinsicRegisterEffect]> = effects
        .opaque_register_effects
        .into_iter()
        .map(|effect| flatten_opaque_effect(namer, effect, &mut strings))
        .collect();

    BitEffects {
        reads,
        writes,
        opaque_registers,
        indexed_access: effects.indexed_access,
        _limbs: limb_storage,
        _strings: strings,
    }
}

/// Build a reusable bit-fact analysis for a standalone fragment.
///
/// # Safety
///
/// `fragment` must be live, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_bit_analysis(
    fragment: *const FragmentView,
    out: *mut *mut BitAnalysis,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: guaranteed by caller.
        let view = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        let raw = view.fragment();
        let written_flags = collect_written_flags([raw]);
        let analysis = RegisterBitAnalysis::new(raw.clone()).map_err(analysis_failure)?;
        let handle = BitAnalysis {
            inner: InnerAnalysis::Fragment(Box::new(analysis)),
            namer: view.namer,
            platform: view.platform,
            written_flags,
        };
        // SAFETY: checked non-null; writable per contract.
        unsafe { *out = Box::into_raw(Box::new(handle)) };
        Ok(())
    })
}

/// Build a reusable bit-fact analysis for a `REP` instruction's `(root, body,
/// latch)` fragments.
///
/// # Safety
///
/// `root`, `body`, and `latch` must be live, `out` writable, and `error` null
/// or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_repeat_bit_analysis(
    root: *const FragmentView,
    body: *const FragmentView,
    latch: *const FragmentView,
    out: *mut *mut BitAnalysis,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: guaranteed by caller.
        let root_view = unsafe { root.as_ref() }.ok_or_else(|| invalid("null root fragment"))?;
        // SAFETY: guaranteed by caller.
        let body_view = unsafe { body.as_ref() }.ok_or_else(|| invalid("null body fragment"))?;
        // SAFETY: guaranteed by caller.
        let latch_view = unsafe { latch.as_ref() }.ok_or_else(|| invalid("null latch fragment"))?;
        let written_flags = collect_written_flags([
            root_view.fragment(),
            body_view.fragment(),
            latch_view.fragment(),
        ]);
        let analysis = RepeatBitAnalysis::new(
            root_view.fragment().clone(),
            body_view.fragment().clone(),
            latch_view.fragment().clone(),
        )
        .map_err(analysis_failure)?;
        let handle = BitAnalysis {
            inner: InnerAnalysis::Repeat(Box::new(analysis)),
            namer: root_view.namer,
            platform: root_view.platform,
            written_flags,
        };
        // SAFETY: checked non-null; writable per contract.
        unsafe { *out = Box::into_raw(Box::new(handle)) };
        Ok(())
    })
}

/// Decode and lift a `REP` instruction at `address` and build its reusable
/// [`RepeatBitAnalysis`]. Fails with `ARCHSEM_STATUS_INVALID_ARGUMENT` if the
/// instruction is not a repeat instruction.
///
/// # Safety
///
/// `lifter` must be live, `data` readable for `len` bytes, `out` writable, and
/// `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_lifter_repeat_bit_analysis(
    lifter: *const LifterHandle,
    data: *const u8,
    len: usize,
    address: u64,
    out: *mut *mut BitAnalysis,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: guaranteed by caller.
        let lifter = unsafe { lifter.as_ref() }.ok_or_else(|| invalid("null lifter"))?;
        // SAFETY: guaranteed by caller.
        let input = unsafe { bytes(data, len) }?;
        let (root, body, latch) = lifter.0.lift_repeat_group(input, address)?;
        let written_flags = collect_written_flags([&root, &body, &latch]);
        let analysis = RepeatBitAnalysis::new(root, body, latch).map_err(analysis_failure)?;
        let handle = BitAnalysis {
            inner: InnerAnalysis::Repeat(Box::new(analysis)),
            namer: lifter.0.namer(),
            platform: Some(lifter.0.platform()),
            written_flags,
        };
        // SAFETY: checked non-null; writable per contract.
        unsafe { *out = Box::into_raw(Box::new(handle)) };
        Ok(())
    })
}

/// Compute register bit demands and write facts for `analysis` under `demand`
/// (`NULL` demands every bit of every register).
///
/// # Safety
///
/// `analysis` must be live, `demand` null or a valid `archsem_bit_demand`,
/// `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_bit_analysis_effects(
    analysis: *const BitAnalysis,
    demand: *const abi::BitDemand,
    out: *mut *mut BitEffects,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: guaranteed by caller.
        let analysis = unsafe { analysis.as_ref() }.ok_or_else(|| invalid("null bit analysis"))?;
        // SAFETY: guaranteed by caller.
        let demand = unsafe { parse_demand(demand, analysis.platform, &analysis.written_flags) }?;
        let effects = match &analysis.inner {
            InnerAnalysis::Fragment(inner) => inner.effects(&demand),
            InnerAnalysis::Repeat(inner) => inner.effects(&demand),
        };
        let built = build_effects(analysis.namer, effects);
        // SAFETY: checked non-null; writable per contract.
        unsafe { *out = Box::into_raw(Box::new(built)) };
        Ok(())
    })
}

/// Free a bit analysis created by `archsem_*_bit_analysis`. `NULL` is a no-op.
///
/// # Safety
///
/// `analysis` must be null or a live pointer returned by `archsem_*_bit_analysis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_bit_analysis_free(analysis: *mut BitAnalysis) {
    if !analysis.is_null() {
        // SAFETY: owned pointer returned by Box::into_raw.
        drop(unsafe { Box::from_raw(analysis) });
    }
}

/// One-shot convenience wrapper around `archsem_fragment_bit_analysis` +
/// `archsem_bit_analysis_effects`.
///
/// # Safety
///
/// `fragment` must be live, `demand` null or a valid `archsem_bit_demand`,
/// `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_fragment_bit_effects(
    fragment: *const FragmentView,
    demand: *const abi::BitDemand,
    out: *mut *mut BitEffects,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: guaranteed by caller.
        let view = unsafe { fragment.as_ref() }.ok_or_else(|| invalid("null fragment"))?;
        let raw = view.fragment();
        let written_flags = collect_written_flags([raw]);
        // SAFETY: guaranteed by caller.
        let demand = unsafe { parse_demand(demand, view.platform, &written_flags) }?;
        let effects =
            architectura::simplify::register_bit_effects(raw, &demand).map_err(analysis_failure)?;
        let built = build_effects(view.namer, effects);
        // SAFETY: checked non-null; writable per contract.
        unsafe { *out = Box::into_raw(Box::new(built)) };
        Ok(())
    })
}

/// One-shot convenience wrapper around `archsem_repeat_bit_analysis` +
/// `archsem_bit_analysis_effects`.
///
/// # Safety
///
/// `root`, `body`, and `latch` must be live, `demand` null or a valid
/// `archsem_bit_demand`, `out` writable, and `error` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_repeat_bit_effects(
    root: *const FragmentView,
    body: *const FragmentView,
    latch: *const FragmentView,
    demand: *const abi::BitDemand,
    out: *mut *mut BitEffects,
    error: *mut *mut Error,
) -> i32 {
    guarded(error, || {
        if out.is_null() {
            return Err(invalid("null output pointer"));
        }
        // SAFETY: guaranteed by caller.
        let root_view = unsafe { root.as_ref() }.ok_or_else(|| invalid("null root fragment"))?;
        // SAFETY: guaranteed by caller.
        let body_view = unsafe { body.as_ref() }.ok_or_else(|| invalid("null body fragment"))?;
        // SAFETY: guaranteed by caller.
        let latch_view = unsafe { latch.as_ref() }.ok_or_else(|| invalid("null latch fragment"))?;
        let written_flags = collect_written_flags([
            root_view.fragment(),
            body_view.fragment(),
            latch_view.fragment(),
        ]);
        // SAFETY: guaranteed by caller.
        let demand = unsafe { parse_demand(demand, root_view.platform, &written_flags) }?;
        let effects = architectura::simplify::repeat_register_bit_effects(
            root_view.fragment(),
            body_view.fragment(),
            latch_view.fragment(),
            &demand,
        )
        .map_err(analysis_failure)?;
        let built = build_effects(root_view.namer, effects);
        // SAFETY: checked non-null; writable per contract.
        unsafe { *out = Box::into_raw(Box::new(built)) };
        Ok(())
    })
}

/// Register read demands of `effects`.
///
/// # Safety
///
/// `effects` must be null or live; `count` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_bit_effects_reads(
    effects: *const BitEffects,
    count: *mut usize,
) -> *const abi::RegisterReadDemand {
    // SAFETY: guaranteed by caller.
    let Some(effects) = (unsafe { effects.as_ref() }) else {
        write_count(count, 0);
        return ptr::null();
    };
    write_count(count, effects.reads.len());
    if effects.reads.is_empty() {
        ptr::null()
    } else {
        effects.reads.as_ptr()
    }
}

/// Register write facts of `effects`, in program order.
///
/// # Safety
///
/// `effects` must be null or live; `count` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_bit_effects_writes(
    effects: *const BitEffects,
    count: *mut usize,
) -> *const abi::RegisterWriteFacts {
    // SAFETY: guaranteed by caller.
    let Some(effects) = (unsafe { effects.as_ref() }) else {
        write_count(count, 0);
        return ptr::null();
    };
    write_count(count, effects.writes.len());
    if effects.writes.is_empty() {
        ptr::null()
    } else {
        effects.writes.as_ptr()
    }
}

/// Opaque register effects of `effects`, in program order.
///
/// # Safety
///
/// `effects` must be null or live; `count` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_bit_effects_opaque_registers(
    effects: *const BitEffects,
    count: *mut usize,
) -> *const abi::IntrinsicRegisterEffect {
    // SAFETY: guaranteed by caller.
    let Some(effects) = (unsafe { effects.as_ref() }) else {
        write_count(count, 0);
        return ptr::null();
    };
    write_count(count, effects.opaque_registers.len());
    if effects.opaque_registers.is_empty() {
        ptr::null()
    } else {
        effects.opaque_registers.as_ptr()
    }
}

/// Non-zero when the analyzed instruction performs an indexed register bank
/// access not enumerated in `reads`/`writes`.
///
/// # Safety
///
/// `effects` must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_bit_effects_indexed_access(effects: *const BitEffects) -> u8 {
    // SAFETY: guaranteed by caller.
    unsafe { effects.as_ref() }.map_or(0, |effects| u8::from(effects.indexed_access))
}

/// Free a bit-effects result. `NULL` is a no-op.
///
/// # Safety
///
/// `effects` must be null or a live pointer returned by `archsem_*_bit_effects`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn archsem_bit_effects_free(effects: *mut BitEffects) {
    if !effects.is_null() {
        // SAFETY: owned pointer returned by Box::into_raw.
        drop(unsafe { Box::from_raw(effects) });
    }
}
