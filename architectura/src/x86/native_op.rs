//! Native operation identities for decoded x86/x86-64 instructions.
//!
//! Exposes exact `MXCSR` control-bit masks for SSE/AVX/AVX-512 floating-point
//! min/max, square root, rounding, FMA3, and compare instructions, plus
//! zero-control identities for bit-manipulation and saturating SIMD integer
//! instructions. The lifted RTL program remains the executable reference.

use architectura_core::{InsnView, OperandView};

use crate::native_op::{NativeControlDependency, NativeOpFamily, NativeOpIdentity};
use crate::x86::{decode, regmap, X86_SEMANTICS};

/// MXCSR bit 6: Denormals Are Zeros.
pub const MXCSR_DAZ: u32 = 1 << 6;
/// MXCSR bit 7: Invalid Operation exception mask.
pub const MXCSR_IM: u32 = 1 << 7;
/// MXCSR bit 8: Denormal exception mask.
pub const MXCSR_DM: u32 = 1 << 8;
/// MXCSR bit 9: Divide-by-Zero exception mask.
pub const MXCSR_ZM: u32 = 1 << 9;
/// MXCSR bit 10: Overflow exception mask.
pub const MXCSR_OM: u32 = 1 << 10;
/// MXCSR bit 11: Underflow exception mask.
pub const MXCSR_UM: u32 = 1 << 11;
/// MXCSR bit 12: Precision (Inexact) exception mask.
pub const MXCSR_PM: u32 = 1 << 12;
/// MXCSR bits 14:13: Rounding Control.
pub const MXCSR_RC: u32 = 3 << 13;
/// MXCSR bit 15: Flush To Zero.
pub const MXCSR_FTZ: u32 = 1 << 15;

fn mxcsr_dependency(mask: u32) -> NativeControlDependency {
    NativeControlDependency {
        register: regmap::system(regmap::MXCSR, 32).id,
        mask,
    }
}

/// Resolve the [`NativeOpIdentity`] of a decoded x86 instruction, if it maps
/// cleanly to a native floating-point, bit-manipulation, or saturating integer
/// primitive.
pub fn for_instruction(insn: &decode::IcedInsn) -> Option<NativeOpIdentity> {
    let native = insn.instruction();
    let index = decode::sem_index(native)?;
    let entry = X86_SEMANTICS.get(usize::from(index.get()))?;
    let mnemonic = entry.mnemonic;

    // Exclude legacy MMX register forms (they alias x87 state and tag words)
    // and EVEX write-masked forms (lane predication/zeroing cannot be lowered
    // as an unmasked native op without losing mask semantics).
    if native.has_op_mask()
        || (0..insn.operand_count())
            .any(|i| matches!(insn.operand(i), OperandView::Register(reg) if regmap::is_mmx(reg)))
    {
        return None;
    }

    let operand_bits = |index: usize| -> Option<u16> {
        let bits = match insn.operand(index) {
            OperandView::Register(reg) => reg.bits,
            OperandView::Memory(mem) => mem.size_bits,
            _ => insn.operand_width(),
        };
        (bits != 0).then_some(bits)
    };
    let op0_bits = operand_bits(0)?;

    // ── Bit manipulation ──
    if matches!(mnemonic, "LZCNT" | "TZCNT" | "POPCNT" | "BSWAP" | "RORX") {
        return Some(NativeOpIdentity {
            family: NativeOpFamily::BitManip,
            operation: mnemonic,
            element_bits: op0_bits,
            lanes: 1,
            control: None,
            updates_fp_status: false,
        });
    }

    // ── Packed saturating integer arithmetic ──
    let sat_elem_bits = match mnemonic {
        "PADDSB" | "VPADDSB" | "PADDUSB" | "VPADDUSB" | "PSUBSB" | "VPSUBSB" | "PSUBUSB"
        | "VPSUBUSB" => Some(8u16),
        "PADDSW" | "VPADDSW" | "PADDUSW" | "VPADDUSW" | "PSUBSW" | "VPSUBSW" | "PSUBUSW"
        | "VPSUBUSW" => Some(16u16),
        _ => None,
    };
    if let Some(element_bits) = sat_elem_bits
        && op0_bits.is_multiple_of(element_bits)
    {
        return Some(NativeOpIdentity {
            family: NativeOpFamily::SaturatingArith,
            operation: mnemonic,
            element_bits,
            lanes: op0_bits / element_bits,
            control: None,
            updates_fp_status: false,
        });
    }

    // ── Floating-point min/max, sqrt, round, FMA3, and compares ──
    let sae = insn.suppresses_all_exceptions() || insn.embedded_rounding().is_some();
    let dynamic_rc = insn.embedded_rounding().is_none();

    let (fp_kind, element_bits, scalar) = classify_fp_mnemonic(mnemonic)?;
    let vector_bits = if matches!(fp_kind, FpNativeKind::Compare)
        && matches!(
            insn.operand(0),
            OperandView::Register(reg)
                if (regmap::K_BASE..regmap::K_BASE + 8).contains(&reg.id.cid)
        ) {
        operand_bits(1)?
    } else {
        op0_bits
    };
    let lanes = if scalar {
        1
    } else {
        if !vector_bits.is_multiple_of(element_bits) {
            return None;
        }
        vector_bits / element_bits
    };

    let mask = match fp_kind {
        FpNativeKind::Arith | FpNativeKind::Fma => {
            MXCSR_DAZ
                | MXCSR_FTZ
                | if dynamic_rc { MXCSR_RC } else { 0 }
                | if sae {
                    0
                } else {
                    MXCSR_IM | MXCSR_DM | MXCSR_OM | MXCSR_UM | MXCSR_PM
                }
        }
        FpNativeKind::Div => {
            MXCSR_DAZ
                | MXCSR_FTZ
                | if dynamic_rc { MXCSR_RC } else { 0 }
                | if sae {
                    0
                } else {
                    MXCSR_IM | MXCSR_DM | MXCSR_ZM | MXCSR_OM | MXCSR_UM | MXCSR_PM
                }
        }
        FpNativeKind::MinMax | FpNativeKind::Compare => {
            MXCSR_DAZ | if sae { 0 } else { MXCSR_IM | MXCSR_DM }
        }
        FpNativeKind::Sqrt => {
            MXCSR_DAZ
                | MXCSR_FTZ
                | if dynamic_rc { MXCSR_RC } else { 0 }
                | if sae {
                    0
                } else {
                    MXCSR_IM | MXCSR_DM | MXCSR_PM
                }
        }
        FpNativeKind::Round => {
            let imm8 = last_immediate(insn)?;
            let uses_rc = (imm8 & 0x04) != 0;
            let suppress_pe = sae || (imm8 & 0x08) != 0;
            let scales_fraction = mnemonic.contains("RNDSCALE") && (imm8 & 0xf0) != 0;
            MXCSR_DAZ
                | if uses_rc { MXCSR_RC } else { 0 }
                | if scales_fraction { MXCSR_FTZ } else { 0 }
                | if sae {
                    0
                } else {
                    MXCSR_IM
                        | MXCSR_DM
                        | if suppress_pe { 0 } else { MXCSR_PM }
                        | if scales_fraction {
                            MXCSR_OM | MXCSR_UM
                        } else {
                            0
                        }
                }
        }
    };

    Some(NativeOpIdentity {
        family: NativeOpFamily::FloatingPoint,
        operation: mnemonic,
        element_bits,
        lanes,
        control: Some(mxcsr_dependency(mask)),
        updates_fp_status: !sae,
    })
}

#[derive(Clone, Copy)]
enum FpNativeKind {
    Arith,
    Div,
    MinMax,
    Sqrt,
    Round,
    Fma,
    Compare,
}

fn classify_fp_mnemonic(mnemonic: &str) -> Option<(FpNativeKind, u16, bool)> {
    let base = mnemonic.strip_prefix('V').unwrap_or(mnemonic);
    let (prefix, kind) = if let Some(rest) = base.strip_prefix("ADDSUB") {
        (rest, FpNativeKind::Arith)
    } else if let Some(rest) = base.strip_prefix("ADD") {
        (rest, FpNativeKind::Arith)
    } else if let Some(rest) = base.strip_prefix("SUB") {
        (rest, FpNativeKind::Arith)
    } else if let Some(rest) = base.strip_prefix("MUL") {
        (rest, FpNativeKind::Arith)
    } else if let Some(rest) = base.strip_prefix("DIV") {
        (rest, FpNativeKind::Div)
    } else if let Some(rest) = base.strip_prefix("MIN") {
        (rest, FpNativeKind::MinMax)
    } else if let Some(rest) = base.strip_prefix("MAX") {
        (rest, FpNativeKind::MinMax)
    } else if let Some(rest) = base.strip_prefix("SQRT") {
        (rest, FpNativeKind::Sqrt)
    } else if let Some(rest) = base.strip_prefix("ROUND") {
        (rest, FpNativeKind::Round)
    } else if let Some(rest) = base.strip_prefix("RNDSCALE") {
        (rest, FpNativeKind::Round)
    } else if let Some(rest) = base.strip_prefix("UCOMI") {
        (rest, FpNativeKind::Compare)
    } else if let Some(rest) = base.strip_prefix("COMI") {
        (rest, FpNativeKind::Compare)
    } else if let Some(rest) = base.strip_prefix("CMP") {
        (rest, FpNativeKind::Compare)
    } else {
        let rest = strip_fma_prefix(base)?;
        (rest, FpNativeKind::Fma)
    };

    let (element_bits, scalar) = match prefix {
        "SS" => (32, true),
        "SD" => (64, true),
        "SH" => (16, true),
        "PS" => (32, false),
        "PD" => (64, false),
        "PH" => (16, false),
        _ => return None,
    };
    Some((kind, element_bits, scalar))
}

fn strip_fma_prefix(base: &str) -> Option<&str> {
    let rest = base
        .strip_prefix("FMADDSUB")
        .or_else(|| base.strip_prefix("FMSUBADD"))
        .or_else(|| base.strip_prefix("FMADD"))
        .or_else(|| base.strip_prefix("FMSUB"))
        .or_else(|| base.strip_prefix("FNMADD"))
        .or_else(|| base.strip_prefix("FNMSUB"))?;
    rest.strip_prefix("132")
        .or_else(|| rest.strip_prefix("213"))
        .or_else(|| rest.strip_prefix("231"))
}

fn last_immediate(insn: &decode::IcedInsn) -> Option<u64> {
    for idx in (0..insn.operand_count()).rev() {
        if let OperandView::Immediate(imm) = insn.operand(idx) {
            return imm.try_u64().ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x86::decode::IcedX86Decoder;
    use crate::x86::{LONG64, X86_MANIFEST};
    use architectura_core::{
        DecodeContext, DecodeFeature, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
    };

    fn decode(bytes: &[u8]) -> decode::IcedInsn {
        let features = EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        let ctx = DecodeContext::for_manifest(
            &X86_MANIFEST,
            LONG64,
            features,
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap();
        IcedX86Decoder
            .decode(bytes, 0x1000, &ctx)
            .unwrap()
            .instruction
    }

    #[test]
    fn classifies_x86_fp_bitmanip_and_saturating_identities() {
        // minps xmm0, xmm1 (0f 5d c1)
        let minps = for_instruction(&decode(&[0x0f, 0x5d, 0xc1])).unwrap();
        assert_eq!(minps.family, NativeOpFamily::FloatingPoint);
        assert_eq!(minps.operation, "MINPS");
        assert_eq!(minps.element_bits, 32);
        assert_eq!(minps.lanes, 4);
        assert!(minps.updates_fp_status);
        assert_eq!(minps.control.unwrap().mask, MXCSR_DAZ | MXCSR_IM | MXCSR_DM);

        // roundps xmm0, xmm1, 0x00 (static nearest-even, precision enabled)
        let round_static = for_instruction(&decode(&[0x66, 0x0f, 0x3a, 0x08, 0xc1, 0x00])).unwrap();
        assert_eq!(round_static.operation, "ROUNDPS");
        assert_eq!(round_static.control.unwrap().mask & MXCSR_RC, 0);
        assert_ne!(round_static.control.unwrap().mask & MXCSR_PM, 0);

        // roundps xmm0, xmm1, 0x0c (MXCSR.RC dynamic + suppress precision)
        let round_dyn = for_instruction(&decode(&[0x66, 0x0f, 0x3a, 0x08, 0xc1, 0x0c])).unwrap();
        assert_ne!(round_dyn.control.unwrap().mask & MXCSR_RC, 0);
        assert_eq!(round_dyn.control.unwrap().mask & MXCSR_PM, 0);

        // vfmadd132ps ymm0, ymm1, ymm2 (c4 e2 75 98 c2)
        let fma = for_instruction(&decode(&[0xc4, 0xe2, 0x75, 0x98, 0xc2])).unwrap();
        assert_eq!(fma.family, NativeOpFamily::FloatingPoint);
        assert_eq!(fma.operation, "VFMADD132PS");
        assert_eq!(fma.element_bits, 32);
        assert_eq!(fma.lanes, 8);
        assert_ne!(fma.control.unwrap().mask & MXCSR_RC, 0);

        // lzcnt rax, rbx (f3 48 0f bd c3)
        let lzcnt = for_instruction(&decode(&[0xf3, 0x48, 0x0f, 0xbd, 0xc3])).unwrap();
        assert_eq!(lzcnt.family, NativeOpFamily::BitManip);
        assert_eq!(lzcnt.operation, "LZCNT");
        assert_eq!(lzcnt.element_bits, 64);
        assert_eq!(lzcnt.lanes, 1);
        assert!(lzcnt.control.is_none());
        assert!(!lzcnt.updates_fp_status);

        // paddsw xmm0, xmm1 (66 0f ed c1)
        let paddsw = for_instruction(&decode(&[0x66, 0x0f, 0xed, 0xc1])).unwrap();
        assert_eq!(paddsw.family, NativeOpFamily::SaturatingArith);
        assert_eq!(paddsw.operation, "PADDSW");
        assert_eq!(paddsw.element_bits, 16);
        assert_eq!(paddsw.lanes, 8);
        assert!(paddsw.control.is_none());

        // Legacy MMX paddsw mm0, mm1 (0f ed c1) must be excluded.
        assert!(for_instruction(&decode(&[0x0f, 0xed, 0xc1])).is_none());

        // Ordinary integer add rax, rbx has no specialized native-op identity.
        assert!(for_instruction(&decode(&[0x48, 0x01, 0xd8])).is_none());

        // addss xmm0, xmm1 (f3 0f 58 c1) -> FP scalar Arith, no ZM
        let addss = for_instruction(&decode(&[0xf3, 0x0f, 0x58, 0xc1])).unwrap();
        assert_eq!(addss.family, NativeOpFamily::FloatingPoint);
        assert_eq!(addss.operation, "ADDSS");
        assert_eq!(addss.element_bits, 32);
        assert_eq!(addss.lanes, 1);
        assert!(addss.updates_fp_status);
        assert_ne!(addss.control.unwrap().mask & MXCSR_RC, 0);
        assert_eq!(addss.control.unwrap().mask & MXCSR_ZM, 0);

        // vdivpd ymm0, ymm1, ymm2 (c5 f5 5e c2) -> FP packed Div, includes ZM
        let vdivpd = for_instruction(&decode(&[0xc5, 0xf5, 0x5e, 0xc2])).unwrap();
        assert_eq!(vdivpd.operation, "VDIVPD");
        assert_eq!(vdivpd.element_bits, 64);
        assert_eq!(vdivpd.lanes, 4);
        assert_ne!(vdivpd.control.unwrap().mask & MXCSR_ZM, 0);

        // vaddps zmm0, zmm1, zmm2, {rn-sae} (62 f1 74 18 58 c2) -> no RC, no FP status update
        let evex_er = for_instruction(&decode(&[0x62, 0xf1, 0x74, 0x18, 0x58, 0xc2])).unwrap();
        assert_eq!(evex_er.operation, "VADDPS");
        assert_eq!(evex_er.lanes, 16);
        assert!(!evex_er.updates_fp_status);
        assert_eq!(evex_er.control.unwrap().mask, MXCSR_DAZ | MXCSR_FTZ);

        // EVEX write-masked vaddps zmm0{k1}, zmm1, zmm2 (62 f1 74 49 58 c2) -> excluded.
        assert!(for_instruction(&decode(&[0x62, 0xf1, 0x74, 0x49, 0x58, 0xc2])).is_none());

        // EVEX vcmpps k1, zmm0, zmm1, 0 (62 f1 7c 48 c2 c9 00) -> 16 lanes from zmm0, not k1!
        let vcmpps = for_instruction(&decode(&[0x62, 0xf1, 0x7c, 0x48, 0xc2, 0xc9, 0x00])).unwrap();
        assert_eq!(vcmpps.operation, "VCMPPS");
        assert_eq!(vcmpps.element_bits, 32);
        assert_eq!(vcmpps.lanes, 16);
    }
}
