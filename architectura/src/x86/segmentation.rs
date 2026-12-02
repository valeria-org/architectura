//! Route selection for exact x86 segmentation under the opt-in architectural
//! model.
//!
//! When the consumer selects [`SegmentationModel::Architectural`], address
//! formation in the segmented modes (`PROT32`, `REAL16`) is checked and
//! translated through the hidden descriptor caches by `archsem-core`, and the
//! instructions that read or load descriptors, transfer control between code
//! segments or privilege levels, or deliver interrupts take the generated
//! `<MNEMONIC>.arch` routes of `semantics/x86/segmentation_arch.asem` instead
//! of their flat-model programs, in every mode including 64-bit mode: `MOV
//! Sreg`, `POP Sreg`, 8086 `POP CS`, `LDS/LES/LFS/LGS/LSS`, `LAR/LSL/VERR/VERW`,
//! `LGDT/LIDT/SGDT/SIDT/LLDT/LTR/SLDT/STR`, far `JMP`/`CALL`/`RET`,
//! `IRET/IRETD/IRETQ`, `INT n/INT3/INTO/INT1`, `BOUND`, and
//! `SYSENTER/SYSEXIT/SYSCALL/SYSRET` (including AMD's legacy-mode pair). This
//! module only chooses the route; the semantics are the generated programs.

use crate::x86::{regmap, LONG64};
use architectura_core::{InsnView, IrEmitter, LiftCtx, OperandView, SegmentationModel};

/// The mnemonics with an architectural route.
fn owned(entry: &str) -> bool {
    matches!(
        entry,
        "POP_SREG"
            | "POP_CS"
            | "LDS"
            | "LES"
            | "LFS"
            | "LGS"
            | "LSS"
            | "LAR"
            | "LSL"
            | "VERR"
            | "VERW"
            | "LGDT"
            | "LIDT"
            | "SGDT"
            | "SIDT"
            | "LLDT"
            | "LTR"
            | "SLDT"
            | "STR"
            | "JMPF"
            | "CALLF"
            | "RETF"
            | "IRET"
            | "IRETD"
            | "IRETQ"
            | "INT"
            | "INT3"
            | "INTO"
            | "INT1"
            | "BOUND"
            | "SYSENTER"
            | "SYSEXIT"
            | "SYSEXITQ"
            | "SYSCALL"
            | "SYSRET"
            | "SYSRETQ"
            | "SYSCALL_AMD_LEGACY"
            | "SYSRET_AMD_LEGACY"
    )
}

/// Whether `insn` is lifted by the architectural segmentation routes: under
/// the architectural model, in a segmented mode or in 64-bit mode.
pub(crate) fn applies<E: IrEmitter>(ctx: &LiftCtx<E>, insn: &dyn InsnView, mnemonic: &str) -> bool {
    if ctx.emitter.segmentation_model() != SegmentationModel::Architectural
        || !(ctx.mode == LONG64 || ctx.segmentation_active())
    {
        return false;
    }
    owned(mnemonic) || (mnemonic == "MOV" && segment_operand(insn, 0).is_some())
}

/// The segment-register index named by register operand `i`, if any.
pub(crate) fn segment_operand(insn: &dyn InsnView, i: usize) -> Option<usize> {
    match insn.operand(i) {
        OperandView::Register(desc)
            if desc.id.role == architectura_core::RegisterRole::System
                && (regmap::SEG_BASE..regmap::SEG_BASE + 6).contains(&desc.id.cid) =>
        {
            Some((desc.id.cid - regmap::SEG_BASE) as usize)
        }
        _ => None,
    }
}

/// The generated `segmentation_arch.asem` route of an instruction for which
/// [`applies`] holds: `MOV` with a segment-register destination is
/// `MOV.sreg.arch`, and a 16-bit operand size selects the `.o16` LGDT/LIDT
/// routes (24-bit base).
pub(crate) fn architectural_route<E: IrEmitter>(
    ctx: &LiftCtx<E>,
    insn: &dyn InsnView,
    mnemonic: &str,
) -> &'static str {
    let o16 = insn
        .operand_size_attribute()
        .unwrap_or(ctx.profile.default_operand_bits)
        == 16;
    match mnemonic {
        "MOV" => "MOV.sreg.arch",
        "POP_SREG" => "POP_SREG.arch",
        "POP_CS" => "POP_CS.arch",
        "LDS" => "LDS.arch",
        "LES" => "LES.arch",
        "LFS" => "LFS.arch",
        "LGS" => "LGS.arch",
        "LSS" => "LSS.arch",
        "LGDT" if o16 => "LGDT.arch.o16",
        "LGDT" => "LGDT.arch",
        "LIDT" if o16 => "LIDT.arch.o16",
        "LIDT" => "LIDT.arch",
        "SGDT" => "SGDT.arch",
        "SIDT" => "SIDT.arch",
        "SLDT" => "SLDT.arch",
        "STR" => "STR.arch",
        "LLDT" => "LLDT.arch",
        "LTR" => "LTR.arch",
        "LAR" => "LAR.arch",
        "LSL" => "LSL.arch",
        "VERR" => "VERR.arch",
        "VERW" => "VERW.arch",
        "JMPF" => "JMPF.arch",
        "CALLF" => "CALLF.arch",
        "RETF" => "RETF.arch",
        "IRET" => "IRET.arch",
        "IRETD" => "IRETD.arch",
        "IRETQ" => "IRETQ.arch",
        "INT" => "INT.arch",
        "INT3" => "INT3.arch",
        "INT1" => "INT1.arch",
        "INTO" => "INTO.arch",
        "BOUND" => "BOUND.arch",
        "SYSENTER" => "SYSENTER.arch",
        "SYSEXIT" => "SYSEXIT.arch",
        "SYSEXITQ" => "SYSEXITQ.arch",
        "SYSCALL" => "SYSCALL.arch",
        "SYSCALL_AMD_LEGACY" => "SYSCALL_AMD_LEGACY.arch",
        "SYSRET" => "SYSRET.arch",
        "SYSRETQ" => "SYSRETQ.arch",
        _ => "SYSRET_AMD_LEGACY.arch",
    }
}
