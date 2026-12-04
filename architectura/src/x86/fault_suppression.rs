//! AVX-512 memory fault suppression: which write-masked memory sources are
//! accessed element by element.
//!
//! SDM Vol. 1 §15.6.1: "For some instructions with a memory operand, memory
//! faults are suppressed for elements with a mask bit of 0." Which ones is fixed
//! by the EVEX exception class (SDM Vol. 2A §2.8, Tables 2-44/2-45 and each
//! instruction's "Other Exceptions"): the `E##` classes support memory fault
//! suppression, the `E##NF` classes ("no fault suppression") access the whole
//! operand whatever the mask. A suppressing instruction reads element `e` of its
//! memory source only when a lane that uses it is active, so a masked-off
//! element is never read and cannot fault (#PF, #GP/#SS for a non-canonical or
//! out-of-limit address are all qualified "If fault suppression not set").
//!
//! This module describes that element-to-lane map for a write-masked EVEX
//! memory *source*; the core VM then splits the operand's read into per-element
//! `load_cond`s. Memory destinations (masked stores, `VPMOV*`/`VCVTPS2PH`
//! narrowing stores, compress), VSIB gathers/scatters and the Knights Corner
//! MVEX forms author their per-element accesses in their own programs. MVEX
//! load-ops are not suppressing: every KNC load-op loads the whole up-converted
//! operand (`tmpSrc = SwizzUpConvLoad(mt)`) before its lane loop and lists `#PF`
//! without a mask qualification (KNC ISA 327364, chapter 6 Operation sections).

use architectura_core::MemoryFaultSuppression;
use iced_x86::{EncodingKind, Instruction, Mnemonic, OpKind, Register, TupleType};

/// The element-to-lane map of explicit operand `operand` (an iced operand
/// index) of `insn`, or `None` when the operand is not a write-masked EVEX
/// memory source of a suppressing class.
pub(crate) fn memory_fault_suppression(
    insn: &Instruction,
    operand: u32,
) -> Option<MemoryFaultSuppression> {
    // Operand 0 is the destination; a memory destination is written by its
    // program's own per-element stores.
    if operand == 0
        || insn.encoding() != EncodingKind::EVEX
        || matches!(insn.op_mask(), Register::None | Register::K0)
        || operand >= insn.op_count()
        || insn.op_kind(operand) != OpKind::Memory
        || insn.is_vsib()
    {
        return None;
    }
    let mnemonic = insn.mnemonic();
    if no_fault_suppression(insn, mnemonic) || is_explicit_vector_broadcast(mnemonic) {
        return None;
    }
    let size_bits = u16::try_from(insn.memory_size().size() * 8).ok()?;
    if let Some(lanes) = whole_if_active(mnemonic) {
        return Some(MemoryFaultSuppression {
            element_bits: size_bits,
            lanes,
        });
    }
    if is_integer_scalar_broadcast(mnemonic) {
        // The scalar feeds every destination lane.
        let element_bits = u16::try_from(insn.memory_size().element_size() * 8).ok()?;
        let destination_bits = u16::try_from(insn.op0_register().size() * 8).ok()?;
        return Some(MemoryFaultSuppression {
            element_bits,
            lanes: destination_bits.checked_div(element_bits)?,
        });
    }
    let lanes = mask_lanes(insn)?;
    Some(MemoryFaultSuppression {
        element_bits: if insn.is_broadcast() {
            // The one embedded-broadcast element is shared by every lane.
            size_bits
        } else {
            size_bits.checked_div(lanes)?
        },
        lanes,
    })
}

/// Mask lanes of a full/half/quarter-tuple instruction: the broadcast tuple's
/// `N / element` (the vector's element count, the same for the broadcast and
/// full forms), else the memory operand's element count.
fn mask_lanes(insn: &Instruction) -> Option<u16> {
    let (full, element) = match insn.op_code().tuple_type() {
        TupleType::N8b4 => (8, 4),
        TupleType::N16b4 => (16, 4),
        TupleType::N32b4 => (32, 4),
        TupleType::N64b4 => (64, 4),
        TupleType::N16b8 => (16, 8),
        TupleType::N32b8 => (32, 8),
        TupleType::N64b8 => (64, 8),
        TupleType::N4b2 => (4, 2),
        TupleType::N8b2 => (8, 2),
        TupleType::N16b2 => (16, 2),
        TupleType::N32b2 => (32, 2),
        TupleType::N64b2 => (64, 2),
        _ => return u16::try_from(insn.memory_size().element_count()).ok(),
    };
    Some(full / element)
}

/// EVEX classes without memory fault suppression (SDM Vol. 2A Table 2-45 and
/// the instructions' "Other Exceptions", order 325383-092): E4NF/E4NF.nb,
/// E5NF (`VMOVDDUP`), E6NF (`VEXTRACT*`/`VINSERT*`), and the shift forms whose
/// `xmm/m128` count applies to every lane (Table 2-45 note 3, "Mem128").
fn no_fault_suppression(insn: &Instruction, mnemonic: Mnemonic) -> bool {
    use Mnemonic::*;
    let shift_count_from_memory = matches!(
        mnemonic,
        Vpsllw | Vpslld | Vpsllq | Vpsraw | Vpsrad | Vpsraq | Vpsrlw | Vpsrld | Vpsrlq
    ) && insn.op_kind(insn.op_count() - 1) == OpKind::Memory;
    shift_count_from_memory
        || matches!(
            mnemonic,
            // E4NF
            Valignd
                | Valignq
                | Vcvtne2ps2bf16
                | Vgf2p8affineinvqb
                | Vgf2p8affineqb
                | Vpackssdw
                | Vpackusdw
                | Vpconflictd
                | Vpconflictq
                | Vpermd
                | Vpermi2d
                | Vpermi2pd
                | Vpermi2ps
                | Vpermi2q
                | Vpermilpd
                | Vpermilps
                | Vpermpd
                | Vpermps
                | Vpermq
                | Vpermt2d
                | Vpermt2pd
                | Vpermt2ps
                | Vpermt2q
                | Vpmultishiftqb
                | Vpshufd
                | Vpunpckhdq
                | Vpunpckhqdq
                | Vpunpckldq
                | Vpunpcklqdq
                | Vshuff32x4
                | Vshuff64x2
                | Vshufi32x4
                | Vshufi64x2
                | Vshufpd
                | Vshufps
                | Vunpckhpd
                | Vunpckhps
                | Vunpcklpd
                | Vunpcklps
                // E4NF.nb
                | Vdbpsadbw
                | Vmovshdup
                | Vmovsldup
                | Vpacksswb
                | Vpackuswb
                | Vpalignr
                | Vpermb
                | Vpermi2b
                | Vpermi2w
                | Vpermt2b
                | Vpermt2w
                | Vpermw
                | Vpmaddubsw
                | Vpmaddwd
                | Vpsadbw
                | Vpshufb
                | Vpshufhw
                | Vpshuflw
                | Vpslldq
                | Vpsrldq
                | Vpunpckhbw
                | Vpunpckhwd
                | Vpunpcklbw
                | Vpunpcklwd
                // E5NF
                | Vmovddup
                // E6NF
                | Vextractf32x4
                | Vextractf32x8
                | Vextractf64x2
                | Vextractf64x4
                | Vextracti32x4
                | Vextracti32x8
                | Vextracti64x2
                | Vextracti64x4
                | Vinsertf32x4
                | Vinsertf32x8
                | Vinsertf64x2
                | Vinsertf64x4
                | Vinserti32x4
                | Vinserti32x8
                | Vinserti64x2
                | Vinserti64x4
        )
}

/// Tuple1_4X families: "This instruction supports memory fault suppression.
/// The entire memory operand is loaded if any of the 16 lowest significant mask
/// bits is set" / "if the least significant mask bit is set" (SDM Vol. 2D,
/// V4FMADDPS, V4FMADDSS, VP4DPWSSD, VP4DPWSSDS).
fn whole_if_active(mnemonic: Mnemonic) -> Option<u16> {
    use Mnemonic::*;
    match mnemonic {
        V4fmaddps | V4fnmaddps | Vp4dpwssd | Vp4dpwssds => Some(16),
        V4fmaddss | V4fnmaddss => Some(1),
        _ => None,
    }
}

/// The Asem programs author the accesses for selectable explicit broadcasts.
fn is_explicit_vector_broadcast(mnemonic: Mnemonic) -> bool {
    use Mnemonic::*;
    matches!(
        mnemonic,
        Vbroadcastss
            | Vbroadcastsd
            | Vbroadcastf32x2
            | Vbroadcastf32x4
            | Vbroadcastf32x8
            | Vbroadcastf64x2
            | Vbroadcastf64x4
            | Vbroadcasti32x2
            | Vbroadcasti32x4
            | Vbroadcasti32x8
            | Vbroadcasti64x2
            | Vbroadcasti64x4
    )
}

fn is_integer_scalar_broadcast(mnemonic: Mnemonic) -> bool {
    use Mnemonic::*;
    matches!(
        mnemonic,
        Vpbroadcastb | Vpbroadcastw | Vpbroadcastd | Vpbroadcastq
    )
}
