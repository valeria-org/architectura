//! Adapter from reference FP requests to the architecture-owned integer
//! value/status implementation. It has no host FPU or architectural writes.
use crate::arm64::fp_exception::TrappedExceptions;
use crate::reference::{
    BitVector, EnvironmentError, FloatingPointRequest, ReferenceCompletion, ReferenceExecution,
    ReferenceExitSource, ReferenceTraceEvent,
};
use architectura_core::{FaultClass, FaultKind, FaultTrigger};

const FP_TRAP: FaultKind = FaultKind::new(
    "aarch64.floating_point",
    FaultTrigger::FloatingPoint,
    FaultClass::Fault,
);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FpEffect {
    pub mask: u32,
    pub enabled: Option<u8>,
    pub commit_status: bool,
}

impl FpEffect {
    /// The reference policy reports the first enabled exception in trace order.
    pub fn trap_fault(&self) -> Option<EnvironmentError> {
        self.enabled.map(|flag| {
            EnvironmentError::architectural_fault_with_value(
                FP_TRAP,
                BitVector::from_u64(u64::from(flag), 8).expect("8-bit FP trap cause"),
            )
        })
    }
}

/// Get the A64 IEEE trap cause bits attached to a completed A64 instruction.
pub fn trapped_fp_exceptions(execution: &ReferenceExecution) -> Option<TrappedExceptions> {
    let ReferenceCompletion::ArchitecturalExit(exit) = execution.completion.as_ref().ok()? else {
        return None;
    };
    if exit.kind != FP_TRAP || exit.source != ReferenceExitSource::GuestServiceFault {
        return None;
    }
    execution.trace.iter().rev().find_map(|event| match event {
        ReferenceTraceEvent::FaultWithValue { kind, value }
            if *kind == FP_TRAP && value.bits() == 8 =>
        {
            TrappedExceptions::from_bits(value.low_u64() as u8)
        }
        _ => None,
    })
}

fn packed(value: &BitVector) -> u128 {
    u128::from(value.limbs()[0]) | u128::from(value.limbs().get(1).copied().unwrap_or(0)) << 64
}
/// Reciprocal revision-1 traces carry 32 bits per lane: one scalar lane, a
/// 64-bit or 128-bit arrangement, or eight FP16 lanes. Split them into the
/// validated groups of at most four lanes, in increasing lane order.
fn reciprocal_lane_groups(trace: &BitVector) -> Option<Vec<(u128, u8)>> {
    let bits = trace.bits();
    if !matches!(bits, 32 | 64 | 128 | 256) {
        return None;
    }
    let lanes = (bits.min(128) / 32) as u8;
    Some(
        trace
            .limbs()
            .chunks(2)
            .map(|pair| {
                let high = pair.get(1).copied().unwrap_or(0);
                (u128::from(pair[0]) | u128::from(high) << 64, lanes)
            })
            .collect(),
    )
}
fn flags(mut value: u32, unconditional: bool, fpcr: u32, mask: &mut u32) -> Option<u8> {
    if value & !0x9f != 0 {
        return None;
    }
    for flag in [128u8, 1, 2, 4, 8, 16] {
        if value & u32::from(flag) == 0 {
            continue;
        }
        value &= !u32::from(flag);
        if !(flag == 8 && unconditional) && fpcr & (u32::from(flag) << 8) != 0 {
            return Some(flag);
        }
        *mask |= u32::from(flag);
    }
    None
}
/// Resolve published trace layouts in architectural event order. No state is
/// written here. Legacy numeric effects consume the evaluator's per-call
/// status queue; unknown identities/revisions fail closed.
pub fn fp_effects(
    invocation: crate::reference::OpaqueInvocation<'_>,
    fpcr: u32,
    suppressed: bool,
    pending: &[(FloatingPointRequest, u32)],
) -> Result<Option<FpEffect>, EnvironmentError> {
    let d = invocation.descriptor;
    let name = d.identity.name.as_str();
    let args = invocation.arguments;
    if !name.starts_with("aarch64.") || !name.ends_with(".effects") {
        return Ok(None);
    }
    let invalid = || {
        EnvironmentError::unsupported(
            "AArch64 FP effects",
            format!(
                "unbound trace contract {name} revision {}",
                d.identity.revision
            ),
        )
    };
    if !matches!(
        d.outputs.as_slice(),
        [] | [architectura_core::OpaqueOutput { bits: 32, .. }]
    ) {
        return Err(invalid());
    }
    let mut events: Vec<(u32, bool)> = Vec::new();
    let mut commit = false;
    if d.identity.revision == 1 {
        let trace = args.last().ok_or_else(invalid)?;
        if name.contains("frecpe") || name.contains("frsqrte") || name.contains("frecpx") {
            for (group, lanes) in reciprocal_lane_groups(trace).ok_or_else(invalid)? {
                let trace = crate::arm64::fp_exception::ExceptionTrace::from_packed(group, lanes)
                    .map_err(|_| invalid())?;
                events.extend(trace.events().map(|e| {
                    (
                        u32::from(e.flag),
                        e.stage
                            == crate::arm64::fp_exception::ExceptionStage::UnconditionalUnderflow,
                    )
                }));
            }
        } else if name.contains("frecps") || name.contains("frsqrts") {
            for (group, lanes) in reciprocal_lane_groups(trace).ok_or_else(invalid)? {
                let trace = crate::arm64::fp_exception::RefinementTrace::from_packed(group, lanes)
                    .map_err(|_| invalid())?;
                events.extend(
                    trace
                        .events()
                        .map(|e| (u32::from(e.flag), e.is_unconditional(fpcr))),
                );
            }
        } else if name.starts_with("aarch64.frint") || name == "aarch64.fjcvtzs.effects" {
            if trace.bits() != 128 {
                return Err(invalid());
            }
            let trace = crate::arm64::fp_round::RoundTrace::from_packed(packed(trace), 8)
                .map_err(|_| invalid())?;
            events.extend(trace.events().map(|e| (u32::from(e.flag), false)));
        } else if matches!(
            name,
            "aarch64.scvtf.fixed.effects" | "aarch64.ucvtf.fixed.effects"
        ) {
            if !matches!(trace.bits(), 32 | 128 | 256) {
                return Err(invalid());
            }
            commit = true;
            let lanes = usize::from(trace.bits()) / 32;
            for lane in 0..lanes {
                let word = (trace.limbs()[lane / 2] >> (32 * (lane % 2))) as u32;
                if word & !0x2000_009f != 0 {
                    return Err(invalid());
                }
                events.push((word & 0x9f, word & (1 << 29) != 0));
            }
        } else if [
            "fmin", "fmax", "fminnm", "fmaxnm", "fminp", "fmaxp", "fminnmp", "fmaxnmp", "fminv",
            "fmaxv", "fminnmv", "fmaxnmv",
        ]
        .iter()
        .any(|stem| name.starts_with(&format!("aarch64.{stem}.")))
        {
            if !matches!(trace.bits(), 128 | 512) {
                return Err(invalid());
            }
            let mut words = [0; 8];
            words[..trace.limbs().len()].copy_from_slice(trace.limbs());
            let trace = crate::arm64::fp_minmax::MinMaxTrace::from_words(words, 8)
                .map_err(|_| invalid())?;
            events.extend(trace.events().map(|e| (u32::from(e.flag), e.unconditional)));
        } else if [
            "fcmp", "fcmpe", "fccmp", "fccmpe", "fcmeq", "fcmgt", "fcmge", "fcmlt", "fcmle",
            "facge", "facgt",
        ]
        .iter()
        .any(|stem| name.starts_with(&format!("aarch64.{stem}.")))
        {
            if trace.bits() == 128 {
                let trace = crate::arm64::fp_compare::CompareTrace::from_packed(packed(trace))
                    .map_err(|_| invalid())?;
                events.extend(trace.events().map(|e| (u32::from(e.flag), false)));
            } else if trace.bits() == 256 {
                let mut words = [0u32; 8];
                for (n, word) in words.iter_mut().enumerate() {
                    *word = (trace.limbs()[n / 2] >> (32 * (n % 2))) as u32;
                }
                let trace = crate::arm64::fp_compare::VectorCompareTrace::from_words(words, 8)
                    .map_err(|_| invalid())?;
                events.extend(trace.events().map(|e| (u32::from(e.event.flag), false)));
            } else {
                return Err(invalid());
            }
        } else {
            return Ok(None);
        }
    } else if d.identity.revision == 0 {
        let layout = match name {
            "aarch64.sve.fp.effects" => (vec![7], false),
            "aarch64.sve.fp.compare.effects"
            | "aarch64.sve.fp.scalar.effects"
            | "aarch64.sve.fp.trig.effects" => (vec![6], false),
            "aarch64.fp.complex.effects" => (vec![8], false),
            "aarch64.fp.matrix.effects"
            | "aarch64.fp.half.dot.effects"
            | "aarch64.bfloat.matrix.effects" => (vec![7, 8, 9, 10], false),
            "aarch64.fp.bfloat.vector.effects" | "aarch64.fp.half.widening.effects" => {
                (vec![18, 19, 20, 21], true)
            }
            "aarch64.fp.scale.effects" => (vec![18, 19, 20, 21], false),
            "aarch64.fp8.convert.effects" => (vec![16, 17, 18, 19], true),
            "aarch64.sme.fp.convert.effects" | "aarch64.sve.v23.fp.convert.effects" => {
                (vec![14, 15, 16, 17], true)
            }
            "aarch64.sve.fp.reduction.effects" => (vec![6], false),
            "aarch64.sve.fp.quad.reduction.effects" => (vec![7], false),
            "aarch64.fp.absolute.fixed.effects" => (vec![3], false),
            "aarch64.fp.bfloat.effects" => (vec![5], false),
            "aarch64.sme.fp.group.effects" => (vec![16, 17, 18, 19], true),
            _ => (Vec::new(), false),
        };
        if !layout.0.is_empty() {
            let traces = layout
                .0
                .iter()
                .map(|&i| args.get(i).ok_or_else(invalid))
                .collect::<Result<Vec<_>, _>>()?;
            let lanes = traces[0].bits() as usize / if layout.1 { 64 } else { 32 };
            if traces.iter().any(|t| t.bits() != traces[0].bits()) {
                return Err(invalid());
            }
            let trace_major = matches!(
                name,
                "aarch64.sme.fp.group.effects"
                    | "aarch64.fp.bfloat.vector.effects"
                    | "aarch64.fp.half.widening.effects"
                    | "aarch64.fp.scale.effects"
                    | "aarch64.sme.fp.convert.effects"
                    | "aarch64.sve.v23.fp.convert.effects"
            );
            let pair_major = name == "aarch64.fp8.convert.effects";
            let mut order = Vec::new();
            if trace_major {
                for t in 0..traces.len() {
                    for lane in 0..lanes {
                        order.push((t, lane));
                    }
                }
            } else if pair_major {
                for first in (0..traces.len()).step_by(2) {
                    for lane in 0..lanes {
                        for t in first..(first + 2).min(traces.len()) {
                            order.push((t, lane));
                        }
                    }
                }
            } else {
                for lane in 0..lanes {
                    for t in 0..traces.len() {
                        order.push((t, lane));
                    }
                }
            }
            for (t, lane) in order {
                let trace = traces[t];
                for stage in 0..if layout.1 { 2 } else { 1 } {
                    let index = lane * if layout.1 { 2 } else { 1 } + stage;
                    let word = (trace.limbs()[index / 2] >> (32 * (index % 2))) as u32;
                    if word & !0x2000009f != 0 {
                        return Err(invalid());
                    }
                    let numeric_round = matches!(
                        name,
                        "aarch64.sve.fp.effects"
                            | "aarch64.sve.fp.scalar.effects"
                            | "aarch64.sve.fp.trig.effects"
                            | "aarch64.fp.complex.effects"
                            | "aarch64.fp.matrix.effects"
                            | "aarch64.fp.half.dot.effects"
                            | "aarch64.fp.half.widening.effects"
                            | "aarch64.sme.fp.group.effects"
                    );
                    let output_bits = if name == "aarch64.fp.half.widening.effects" {
                        32
                    } else {
                        args.get(2).map_or(32, |v| v.low_u64() as u16)
                    };
                    let flushed = numeric_round
                        && fpcr & (1 << if output_bits == 16 { 19 } else { 24 }) != 0
                        && word & 8 != 0;
                    events.push((word & 0x9f, word & (1 << 29) != 0 || flushed));
                }
            }
        } else {
            let stem = name
                .strip_prefix("aarch64.")
                .unwrap()
                .split('.')
                .next()
                .unwrap();
            if ![
                "fadd", "fsub", "fmul", "fmulx", "fdiv", "fsqrt", "fmadd", "fmsub", "fnmadd",
                "fnmsub", "fnmul", "fcvt", "fcvtl", "fcvtl2", "fcvtn", "fcvtn2", "fcvtxn",
                "fcvtxn2", "scvtf", "ucvtf", "fcvtzs", "fcvtzu", "fcvtas", "fcvtau", "fcvtns",
                "fcvtnu", "fcvtms", "fcvtmu", "fcvtps", "fcvtpu", "fmla", "fmls", "fabd", "faddp",
            ]
            .contains(&stem)
            {
                return Ok(None);
            }
            if pending.is_empty() {
                return Err(EnvironmentError::unsupported(
                    "AArch64 FP effects",
                    "numeric evaluator supplied no ordered status",
                ));
            }
            return Ok(Some(legacy_numeric_effects(fpcr, suppressed, pending)));
        }
    } else {
        return Err(invalid());
    }
    Ok(Some(resolve_fp_events(fpcr, suppressed, commit, events)))
}

pub(super) fn legacy_numeric_effects(
    fpcr: u32,
    suppressed: bool,
    pending: &[(FloatingPointRequest, u32)],
) -> FpEffect {
    let events = pending.iter().map(|(request, status)| {
        let status = (status & 31) | ((status & 32) << 2);
        let fz = !matches!(request, FloatingPointRequest::Convert { to_bits: 16, .. })
            && fpcr & (1 << if request.output_bits() == 16 { 19 } else { 24 }) != 0;
        (status, fz && status & 8 != 0)
    });
    resolve_fp_events(fpcr, suppressed, true, events)
}

fn resolve_fp_events(
    fpcr: u32,
    suppressed: bool,
    commit_status: bool,
    events: impl IntoIterator<Item = (u32, bool)>,
) -> FpEffect {
    let fpcr = if suppressed {
        fpcr & !crate::arm64::fp_exception::TRAP_ENABLE_MASK
    } else {
        fpcr
    };
    let mut mask = 0;
    for (status, unconditional) in events {
        if let Some(flag) = flags(status, unconditional, fpcr, &mut mask) {
            return FpEffect {
                mask,
                enabled: Some(flag),
                commit_status,
            };
        }
    }
    FpEffect {
        mask,
        enabled: None,
        commit_status,
    }
}
pub fn evaluate_fp(
    request: &FloatingPointRequest,
    fpcr: u32,
) -> Result<(BitVector, u32), EnvironmentError> {
    use crate::arm64::fp_values as V;
    let scalar = |v: &BitVector| {
        if v.bits() <= 64 {
            Ok(v.low_u64())
        } else {
            Err(EnvironmentError::unsupported(
                "AArch64 FP value",
                "input wider than 64 bits",
            ))
        }
    };
    let answer = match request {
        FloatingPointRequest::Binary {
            op,
            left,
            right,
            bits,
            round,
        } => V::ieee_binary(*op, *bits, fpcr, *round, scalar(left)?, scalar(right)?),
        FloatingPointRequest::FusedMultiplyAdd {
            left,
            right,
            addend,
            bits,
            round,
        } => V::ieee_fma(
            *bits,
            fpcr,
            *round,
            scalar(left)?,
            scalar(right)?,
            scalar(addend)?,
        ),
        FloatingPointRequest::Unary {
            op,
            value,
            bits,
            round,
        } => match op {
            architectura_core::FpUnOp::Sqrt => V::ieee_sqrt(*bits, fpcr, *round, scalar(value)?),
            architectura_core::FpUnOp::Neg => V::ieee_sign(*bits, fpcr, true, scalar(value)?),
            architectura_core::FpUnOp::Abs => V::ieee_sign(*bits, fpcr, false, scalar(value)?),
            architectura_core::FpUnOp::Round(mode) => {
                V::ieee_integral(*bits, fpcr, *mode, scalar(value)?)
            }
            _ => None,
        },
        FloatingPointRequest::Compare {
            predicate,
            left,
            right,
            bits,
        } => V::ieee_compare(*predicate, *bits, fpcr, scalar(left)?, scalar(right)?),
        FloatingPointRequest::Convert {
            value,
            from_bits,
            to_bits,
            round,
        } => V::ieee_convert(*from_bits, *to_bits, fpcr, *round, scalar(value)?),
        FloatingPointRequest::ToInteger {
            value,
            to_bits,
            signed,
            round,
        } => V::ieee_to_integer(
            value.bits(),
            *to_bits,
            *signed,
            fpcr,
            *round,
            scalar(value)?,
        ),
        FloatingPointRequest::FromInteger {
            value,
            to_bits,
            signed,
            round,
        } => V::ieee_from_integer(
            value.bits(),
            *to_bits,
            *signed,
            fpcr,
            *round,
            scalar(value)?,
        ),
    }
    .ok_or_else(|| {
        EnvironmentError::unsupported(
            "AArch64 FP value",
            format!("unsupported request {request:?}"),
        )
    })?;
    let value = BitVector::from_u64(answer.0, request.output_bits())
        .map_err(|error| EnvironmentError::failure("AArch64 FP value", error.to_string()))?;
    Ok((value, (answer.1 & 31) | ((answer.1 >> 2) & 32)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura_core::{FpOp, OpaqueExecutionId, OpaqueIntrinsic, RoundMode};
    fn value(n: u64, bits: u16) -> BitVector {
        BitVector::from_u64(n, bits).unwrap()
    }
    fn effect(
        name: &str,
        revision: u32,
        args: &[BitVector],
        fpcr: u32,
        suppressed: bool,
        pending: &[(FloatingPointRequest, u32)],
    ) -> FpEffect {
        let mut d = OpaqueIntrinsic::legacy_multi(name, args.len(), &[], &[], true);
        d.identity.revision = revision;
        fp_effects(
            crate::reference::OpaqueInvocation {
                execution: OpaqueExecutionId(0),
                descriptor: &d,
                arguments: args,
            },
            fpcr,
            suppressed,
            pending,
        )
        .unwrap()
        .unwrap()
    }
    #[test]
    fn scalar_pairwise_minmax_and_js_traces_use_their_exact_layouts() {
        let trace = BitVector::from_limbs(128, &[128 | (1u64 << 32), 0]).unwrap();
        let result = effect(
            "aarch64.fminp.scalar.effects",
            1,
            &[value(0, 128), trace],
            (1 << 15) | (1 << 8),
            false,
            &[],
        );
        assert_eq!(result.enabled, Some(128));
        assert_eq!(result.mask, 0);
        let result = effect(
            "aarch64.fjcvtzs.effects",
            1,
            &[value(0, 64), value(128 | (16 << 8), 128)],
            1 << 12,
            false,
            &[],
        );
        assert_eq!(result.enabled, Some(16));
        assert_eq!(result.mask, 128);
        let result = effect(
            "aarch64.frecpx.effects",
            1,
            &[value(0, 32), value(8 << 24, 128)],
            1 << 11,
            false,
            &[],
        );
        assert_eq!(result.enabled, None);
        assert_eq!(result.mask, 8);
    }
    #[test]
    fn reciprocal_traces_bind_every_lane_count_and_fz16_flush_underflow_never_traps() {
        // Scalar S/H refinement and FRECPX traces are one 32-bit lane.
        let result = effect(
            "aarch64.frecps.effects",
            1,
            &[value(0, 32), value(0, 32), value(16 << 24, 32)],
            0,
            false,
            &[],
        );
        assert_eq!((result.enabled, result.mask), (None, 16));
        let result = effect(
            "aarch64.frecpx.effects",
            1,
            &[value(0, 32), value(128, 32)],
            0,
            false,
            &[],
        );
        assert_eq!(result.mask, 128);
        // Eight FP16 lanes: lane 7's IXC lives in the second four-lane group.
        let eight = BitVector::from_limbs(256, &[0, 0, 0, 16 << 56]).unwrap();
        let result = effect(
            "aarch64.frsqrts.effects",
            1,
            &[value(0, 128), value(0, 128), eight],
            0,
            false,
            &[],
        );
        assert_eq!(result.mask, 16);
        // A primary-stage FP16 UFC under FZ16 is the output flush: sticky
        // even with UFE enabled. Without FZ16 it is a trappable underflow.
        let underflow = [value(0, 64), value(0, 64), value(8 << 16, 64)];
        let result = effect(
            "aarch64.frecps.effects",
            1,
            &underflow,
            (1 << 19) | (1 << 11),
            false,
            &[],
        );
        assert_eq!((result.enabled, result.mask), (None, 8));
        let result = effect("aarch64.frecps.effects", 1, &underflow, 1 << 11, false, &[]);
        assert_eq!(result.enabled, Some(8));
    }
    #[test]
    fn streaming_without_fa64_accumulates_enabled_exceptions() {
        let request = FloatingPointRequest::Binary {
            op: FpOp::Mul,
            left: value(0, 32),
            right: value(0, 32),
            bits: 32,
            round: RoundMode::Nearest,
        };
        for flag in [1u8, 2, 4, 8, 16, 128] {
            let status = if flag == 128 { 32 } else { u32::from(flag) };
            let pending = [(request.clone(), status)];
            let enabled = u32::from(flag) << 8;
            let suppressed = effect("aarch64.fmul.effects", 0, &[], enabled, true, &pending);
            assert_eq!(suppressed.enabled, None);
            assert_eq!(suppressed.mask, u32::from(flag));
            let active = effect("aarch64.fmul.effects", 0, &[], enabled, false, &pending);
            assert_eq!(active.enabled, Some(flag));
            assert_eq!(active.mask, 0);
        }
    }
    #[test]
    fn sme_group_trace_orders_complete_registers_before_the_next_register() {
        let mut args = vec![value(0, 8), value(128, 16), value(32, 16), value(2, 8)];
        args.extend((0..12).map(|_| value(0, 2048)));
        let mut first = [0; 128];
        first[1] = 1; // register0 lane1, stage0 -> IOC
        let mut second = [0; 128];
        second[0] = 2; // register1 lane0, stage0 -> DZC
        args.extend([
            BitVector::from_limbs(8192, &first).unwrap(),
            BitVector::from_limbs(8192, &second).unwrap(),
            value(0, 8192),
            value(0, 8192),
        ]);
        let result = effect(
            "aarch64.sme.fp.group.effects",
            0,
            &args,
            (1 << 8) | (1 << 9),
            false,
            &[],
        );
        assert_eq!(result.enabled, Some(1));
    }
}
