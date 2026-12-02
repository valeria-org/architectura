//! Typed per-node records beyond `archsem_node`: what the flat node carries
//! only as a name or as rendered text.
//!
//! Records are computed for a whole fragment on first use and owned by it.

use architectura::ir::{Fragment, Node};
use architectura_core::FpOp;

use crate::abi::{self, NO_VALUE};

/// The typed records of one fragment, indexed by node.
pub(crate) struct NodeDetails {
    fp: Vec<Option<abi::FpInfo>>,
}

// SAFETY: the records hold no pointers into mutable state; they are read-only
// once built.
unsafe impl Send for NodeDetails {}
// SAFETY: as above.
unsafe impl Sync for NodeDetails {}

impl NodeDetails {
    pub(crate) fn build(fragment: &Fragment) -> Self {
        let bits = |value: architectura::ir::ValueId| {
            fragment
                .value_bits
                .get(value.0 as usize)
                .copied()
                .unwrap_or(0)
        };
        let fp = fragment
            .nodes
            .iter()
            .map(|node| fp_info(node, &bits))
            .collect();
        Self { fp }
    }

    pub(crate) fn fp(&self, node: usize) -> Option<&abi::FpInfo> {
        self.fp.get(node).and_then(Option::as_ref)
    }
}

/// `FP_FORMAT_*` of an IEEE value `bits` wide. Sixteen bits are binary16:
/// archsem names no bfloat16 operation `fp.*`.
pub(crate) fn fp_format(bits: u16) -> u8 {
    match bits {
        16 => abi::FP_FORMAT_F16,
        32 => abi::FP_FORMAT_F32,
        64 => abi::FP_FORMAT_F64,
        80 => abi::FP_FORMAT_F80,
        128 => abi::FP_FORMAT_F128,
        _ => abi::FP_FORMAT_OTHER,
    }
}

fn round_code(round: architectura_core::RoundMode) -> Option<u32> {
    use architectura_core::RoundMode;
    Some(match round {
        RoundMode::Dynamic => abi::ROUND_DYNAMIC,
        RoundMode::Nearest => abi::ROUND_NEAREST_EVEN,
        RoundMode::NearestAway => abi::ROUND_NEAREST_AWAY,
        RoundMode::Zero => abi::ROUND_ZERO,
        RoundMode::Up => abi::ROUND_UP,
        RoundMode::Down => abi::ROUND_DOWN,
        RoundMode::Odd => abi::ROUND_ODD,
        _ => return None,
    })
}

fn round_suffix(suffix: Option<&str>) -> Option<u32> {
    Some(match suffix {
        None => abi::ROUND_DYNAMIC,
        Some("rne") => abi::ROUND_NEAREST_EVEN,
        Some("rna") => abi::ROUND_NEAREST_AWAY,
        Some("rtz") => abi::ROUND_ZERO,
        Some("rtp") => abi::ROUND_UP,
        Some("rtn") => abi::ROUND_DOWN,
        Some("rto") => abi::ROUND_ODD,
        Some(_) => return None,
    })
}

/// What an FP operation is, from its intrinsic name: `(kind, op, round,
/// signed)`. The names are the ones `architectura_core::IrEmitter`'s floating-point
/// defaults emit: `fp.<op>[.<round>]`, `fp.cmp.<predicate>`, `fp.convert`,
/// `fp.to_sint`/`fp.to_uint`, `sint.to_fp`/`uint.to_fp`, `fp.round`, and
/// `fp.trunc`.
pub(crate) fn parse_fp_name(name: &str) -> Option<(u32, u32, u32, bool)> {
    let mut parts = name.split('.');
    let family = parts.next()?;
    let op = parts.next()?;
    let rest = parts.next();
    if parts.next().is_some() {
        return None;
    }
    match (family, op) {
        ("fp", "cmp") => {
            let predicate = match rest? {
                "oeq" => abi::FPCMP_OEQ,
                "one" => abi::FPCMP_ONE,
                "olt" => abi::FPCMP_OLT,
                "ole" => abi::FPCMP_OLE,
                "ogt" => abi::FPCMP_OGT,
                "oge" => abi::FPCMP_OGE,
                "ord" => abi::FPCMP_ORD,
                "uno" => abi::FPCMP_UNO,
                "ueq" => abi::FPCMP_UEQ,
                "une" => abi::FPCMP_UNE,
                _ => return None,
            };
            Some((abi::FP_COMPARE, predicate, abi::ROUND_DYNAMIC, false))
        }
        ("sint" | "uint", "to_fp") => Some((
            abi::FP_FROM_INTEGER,
            abi::OP_NONE,
            round_suffix(rest)?,
            family == "sint",
        )),
        ("fp", "to_sint" | "to_uint") => Some((
            abi::FP_TO_INTEGER,
            abi::OP_NONE,
            round_suffix(rest)?,
            op == "to_sint",
        )),
        ("fp", "convert") => Some((abi::FP_CONVERT, abi::OP_NONE, round_suffix(rest)?, false)),
        ("fp", "trunc") if rest.is_none() => {
            Some((abi::FP_UNARY, abi::FPUNOP_ROUND, abi::ROUND_ZERO, false))
        }
        ("fp", "fma") => Some((abi::FP_FMA, abi::OP_NONE, round_suffix(rest)?, false)),
        ("fp", op) => {
            let round = round_suffix(rest)?;
            let unary = match op {
                "sqrt" => Some(abi::FPUNOP_SQRT),
                "neg" => Some(abi::FPUNOP_NEG),
                "abs" => Some(abi::FPUNOP_ABS),
                "round" => Some(abi::FPUNOP_ROUND),
                "sin" => Some(abi::FPUNOP_SIN),
                "cos" => Some(abi::FPUNOP_COS),
                "tan" => Some(abi::FPUNOP_TAN),
                "exp2m1" => Some(abi::FPUNOP_EXP2M1),
                _ => None,
            };
            if let Some(unary) = unary {
                return Some((abi::FP_UNARY, unary, round, false));
            }
            let binary = match op {
                "add" => FpOp::Add,
                "sub" => FpOp::Sub,
                "mul" => FpOp::Mul,
                "div" => FpOp::Div,
                "rem" => FpOp::Rem,
                "mulx" => FpOp::MulX,
                "min" => FpOp::Min,
                "max" => FpOp::Max,
                "minnm" => FpOp::MinNm,
                "maxnm" => FpOp::MaxNm,
                _ => return None,
            };
            Some((abi::FP_BINARY, crate::view::fpop_code(binary), round, false))
        }
        _ => None,
    }
}

fn fp_info(node: &Node, bits: &dyn Fn(architectura::ir::ValueId) -> u16) -> Option<abi::FpInfo> {
    let (kind, op, round, signed, inputs, outputs) = match node {
        Node::FpUnary { kind, round, .. } => {
            use architectura::ir::FpUnaryKind;
            use architectura_core::{FpUnOp, RoundMode};
            let default = match kind {
                FpUnaryKind::Unary(FpUnOp::Round(mode)) => *mode,
                _ => RoundMode::Dynamic,
            };
            let round = round_code(round.unwrap_or(default))?;
            let (kind, op, signed) = match kind {
                FpUnaryKind::Unary(op) => (
                    abi::FP_UNARY,
                    match op {
                        FpUnOp::Sqrt => abi::FPUNOP_SQRT,
                        FpUnOp::Neg => abi::FPUNOP_NEG,
                        FpUnOp::Abs => abi::FPUNOP_ABS,
                        FpUnOp::Round(_) => abi::FPUNOP_ROUND,
                        FpUnOp::Sin => abi::FPUNOP_SIN,
                        FpUnOp::Cos => abi::FPUNOP_COS,
                        FpUnOp::Tan => abi::FPUNOP_TAN,
                        FpUnOp::Exp2M1 => abi::FPUNOP_EXP2M1,
                        _ => return None,
                    },
                    false,
                ),
                FpUnaryKind::Convert => (abi::FP_CONVERT, abi::OP_NONE, false),
                FpUnaryKind::ToInteger { signed } => (abi::FP_TO_INTEGER, abi::OP_NONE, *signed),
                FpUnaryKind::FromInteger { signed } => {
                    (abi::FP_FROM_INTEGER, abi::OP_NONE, *signed)
                }
            };
            (kind, op, round, signed, node.inputs(), node.outputs())
        }
        Node::FpCompare { pred, .. } => {
            use architectura_core::FpCmp;
            let op = match pred {
                FpCmp::Oeq => abi::FPCMP_OEQ,
                FpCmp::One => abi::FPCMP_ONE,
                FpCmp::Olt => abi::FPCMP_OLT,
                FpCmp::Ole => abi::FPCMP_OLE,
                FpCmp::Ogt => abi::FPCMP_OGT,
                FpCmp::Oge => abi::FPCMP_OGE,
                FpCmp::Ord => abi::FPCMP_ORD,
                FpCmp::Uno => abi::FPCMP_UNO,
                FpCmp::Ueq => abi::FPCMP_UEQ,
                FpCmp::Une => abi::FPCMP_UNE,
                _ => return None,
            };
            (
                abi::FP_COMPARE,
                op,
                abi::ROUND_DYNAMIC,
                false,
                node.inputs(),
                node.outputs(),
            )
        }
        Node::FpBinOpStatus { op, round, .. } => (
            abi::FP_BINARY,
            crate::view::fpop_code(*op),
            round_code(*round)?,
            false,
            node.inputs(),
            node.outputs(),
        ),
        Node::FpBinOp { op, .. } => {
            let (kind, code) = if *op == FpOp::Fma {
                (abi::FP_FMA, abi::OP_NONE)
            } else {
                (abi::FP_BINARY, crate::view::fpop_code(*op))
            };
            (
                kind,
                code,
                abi::ROUND_DYNAMIC,
                false,
                node.inputs(),
                node.outputs(),
            )
        }
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            let (kind, op, round, signed) = parse_fp_name(&descriptor.identity.name)?;
            (kind, op, round, signed, node.inputs(), node.outputs())
        }
        _ => return None,
    };
    let value = *outputs.first()?;
    let operand = inputs.first().map_or(0, |&input| bits(input));
    let result = bits(value);
    // A second, 32-bit output is the operation's IEEE exception status.
    let status = match outputs.get(1) {
        Some(&status) if outputs.len() == 2 && bits(status) == 32 => status.0,
        _ => NO_VALUE,
    };
    let (format, result_format) = match kind {
        abi::FP_COMPARE | abi::FP_TO_INTEGER => (fp_format(operand), abi::FP_FORMAT_NONE),
        abi::FP_FROM_INTEGER => (abi::FP_FORMAT_NONE, fp_format(result)),
        _ => (fp_format(operand), fp_format(result)),
    };
    Some(abi::FpInfo {
        struct_size: std::mem::size_of::<abi::FpInfo>() as u32,
        kind,
        op,
        round,
        bits: operand,
        result_bits: result,
        format,
        result_format,
        is_signed: u8::from(signed),
        reserved: 0,
        status,
        reserved2: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_fp_metadata_retains_conversion_widths_rounding_and_status() {
        use architectura_core::{ControlEffect, FpCmp, FpUnOp, IrEmitter, RoundMode};
        let mut e = architectura::ir::RtlEmitter::new();
        let a = e.temp(32);
        let b = e.temp(64);
        e.int_to_fp_ex(a, 64, false, RoundMode::Odd);
        e.fp_to_int_ex_status(b, 32, true, RoundMode::Zero);
        e.fp_unop(FpUnOp::Round(RoundMode::Down), a, 32);
        e.fp_unop_ex_status(FpUnOp::Round(RoundMode::Up), a, 32, RoundMode::Up);
        e.fp_convert_status(a, 32, 64);
        e.fp_compare_status(FpCmp::Uno, b, b, 64);
        e.fp_binop_ex(architectura_core::FpOp::Add, b, b, 64, RoundMode::Nearest);
        let f = e.finish_legacy(ControlEffect::FallThrough);
        f.validate().unwrap();
        let details = NodeDetails::build(&f);
        let infos: Vec<_> = (0..f.nodes.len()).filter_map(|n| details.fp(n)).collect();
        assert_eq!(infos.len(), 7);
        for (info, (kind, input, result, signed, round, status)) in infos.into_iter().zip([
            (abi::FP_FROM_INTEGER, 32, 64, 0, abi::ROUND_ODD, false),
            (abi::FP_TO_INTEGER, 64, 32, 1, abi::ROUND_ZERO, true),
            (abi::FP_UNARY, 32, 32, 0, abi::ROUND_DOWN, false),
            (abi::FP_UNARY, 32, 32, 0, abi::ROUND_UP, true),
            (abi::FP_CONVERT, 32, 64, 0, abi::ROUND_DYNAMIC, true),
            (abi::FP_COMPARE, 64, 1, 0, abi::ROUND_DYNAMIC, true),
            (abi::FP_BINARY, 64, 64, 0, abi::ROUND_NEAREST_EVEN, true),
        ]) {
            assert_eq!(info.kind, kind);
            assert_eq!(info.bits, input);
            assert_eq!(info.result_bits, result);
            assert_eq!(info.is_signed, signed);
            assert_eq!(info.round, round);
            assert_eq!(info.status != NO_VALUE, status);
            if status {
                assert_eq!(f.value_bits[info.status as usize], 32);
            }
        }
    }

    #[test]
    fn every_emitted_fp_name_parses() {
        let cases = [
            (
                "fp.add",
                (abi::FP_BINARY, abi::FPOP_ADD, abi::ROUND_DYNAMIC),
            ),
            (
                "fp.sub.rtz",
                (abi::FP_BINARY, abi::FPOP_SUB, abi::ROUND_ZERO),
            ),
            (
                "fp.maxnm",
                (abi::FP_BINARY, abi::FPOP_MAX_NM, abi::ROUND_DYNAMIC),
            ),
            ("fp.fma.rtp", (abi::FP_FMA, abi::OP_NONE, abi::ROUND_UP)),
            (
                "fp.sqrt.rne",
                (abi::FP_UNARY, abi::FPUNOP_SQRT, abi::ROUND_NEAREST_EVEN),
            ),
            (
                "fp.round",
                (abi::FP_UNARY, abi::FPUNOP_ROUND, abi::ROUND_DYNAMIC),
            ),
            (
                "fp.round.rna",
                (abi::FP_UNARY, abi::FPUNOP_ROUND, abi::ROUND_NEAREST_AWAY),
            ),
            (
                "fp.trunc",
                (abi::FP_UNARY, abi::FPUNOP_ROUND, abi::ROUND_ZERO),
            ),
            (
                "fp.cmp.une",
                (abi::FP_COMPARE, abi::FPCMP_UNE, abi::ROUND_DYNAMIC),
            ),
            (
                "fp.convert.rto",
                (abi::FP_CONVERT, abi::OP_NONE, abi::ROUND_ODD),
            ),
            (
                "fp.to_uint.rtn",
                (abi::FP_TO_INTEGER, abi::OP_NONE, abi::ROUND_DOWN),
            ),
            (
                "sint.to_fp",
                (abi::FP_FROM_INTEGER, abi::OP_NONE, abi::ROUND_DYNAMIC),
            ),
        ];
        for (name, (kind, op, round)) in cases {
            let parsed = parse_fp_name(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!((parsed.0, parsed.1, parsed.2), (kind, op, round), "{name}");
        }
        assert!(parse_fp_name("fp.to_sint").unwrap().3);
        assert!(!parse_fp_name("uint.to_fp.rtz").unwrap().3);
        for name in [
            "fp",
            "fp.cmp",
            "fp.add.rzz",
            "fp.cmp.olt.x",
            "x86.cpuid",
            "vec.extract",
        ] {
            assert!(parse_fp_name(name).is_none(), "{name}");
        }
    }
}
