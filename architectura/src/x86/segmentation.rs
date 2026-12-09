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
//! `IRET/IRETD/IRETQ`, FRED's `ERETS/ERETU`, `INT n/INT3/INTO/INT1`, `BOUND`, and
//! `SYSENTER/SYSEXIT/SYSCALL/SYSRET` (including AMD's legacy-mode pair).
//! AMD SVM's `VMRUN/VMLOAD/VMSAVE/CLGI/STGI/INVLPGA` and AMD's
//! `INVLPGB/TLBSYNC` also select routes that read protected-mode and
//! privilege state explicitly.
//! `INVLPG/INVPCID/INVLPGA` distinguish invalidation from guest interception.
//! `SKINIT` checks secure-launch availability and guest interception.
//! `INVD/WBINVD/WBNOINVD` check privilege and virtualization exits.
//! `CLFLUSH/CLFLUSHOPT/CLWB` check the addressed byte before cache maintenance.
//! `VMMCALL/VMGEXIT` select the SVM exit and SEV-ES exception routes.
//! Intel's `VMXON`, `VMCLEAR/VMPTRLD/VMPTRST`, and `VMREAD/VMWRITE` select routes that
//! also guard the memory operand on the VMX execution and exit state.
//! `INVEPT/INVVPID` validate the invalidation type before reading a descriptor.
//! `VMLAUNCH/VMRESUME` check VM-entry eligibility and the current VMCS.
//! `VMXOFF` checks whether VMX operation can end and models its VMX status.
//! `VMCALL` distinguishes guest VM exits from root SMM entry or VM failure.
//! `VMFUNC` checks guest eligibility and selects EPTP switching or VM exit.
//! `RDPMC` orders privilege and selector checks against VMX and SVM exits.
//! `CPUID` distinguishes local queries, user faults, and guest exits.
//! `RDTSC/RDTSCP/RDPID` apply the relevant guest controls to TSC and TSC_AUX.
//! Opt-in descriptor-table intercepts use the `.guest` routes.
//! `XSETBV` checks guest intercepts, privilege, and the supported XCR0 mask.
//! `XSAVES/XRSTORS` check VMX's enable bit and XSS-exiting bitmap.
//! `LMSW/SMSW` apply VMX CR0 masks and order SVM exits ahead of memory access.
//! Monitor and wait instructions model their execution gates and guest exits.
//! `RSM` validates SMM state and selects the corresponding virtualization exit.
//! `WAIT` also uses this policy for platform x87 exception delivery.

use crate::x86::{regmap, ShadowStackPolicy, X86State, LONG64};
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
            | "LKGS"
            | "LMSW"
            | "SMSW"
            | "SLDT"
            | "STR"
            | "JMPF"
            | "CALLF"
            | "RETF"
            | "IRET"
            | "IRETD"
            | "IRETQ"
            | "ERETS"
            | "ERETU"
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
            | "VMRUN"
            | "VMMCALL"
            | "VMGEXIT"
            | "VMLOAD"
            | "VMSAVE"
            | "CLGI"
            | "STGI"
            | "SKINIT"
            | "INVLPG"
            | "INVPCID"
            | "INVLPGA"
            | "INVLPGB"
            | "TLBSYNC"
            | "INVD"
            | "WBINVD"
            | "WBNOINVD"
            | "CLFLUSH"
            | "CLFLUSHOPT"
            | "CLWB"
            | "VMXON"
            | "VMXOFF"
            | "VMCALL"
            | "VMFUNC"
            | "VMLAUNCH"
            | "VMRESUME"
            | "VMCLEAR"
            | "VMPTRLD"
            | "VMPTRST"
            | "VMREAD"
            | "VMWRITE"
            | "INVEPT"
            | "INVVPID"
            | "RDPMC"
            | "CPUID"
            | "RDTSC"
            | "RDTSCP"
            | "RDPID"
            | "XSETBV"
            | "XSAVES"
            | "XSAVES64"
            | "XRSTORS"
            | "XRSTORS64"
            | "RSM"
            | "WAIT"
            | "MONITOR"
            | "MWAIT"
            | "MONITORX"
            | "MWAITX"
            | "UMONITOR"
            | "UMWAIT"
            | "TPAUSE"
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

/// The generated architectural route for an instruction for which
/// [`applies`] holds. `MOV` with a segment-register destination is
/// `MOV.sreg.arch`, and a 16-bit operand size selects the `.o16` LGDT/LIDT
/// routes (24-bit base). The `.ibt` variants apply the destination tracker
/// rules for entries and returns.
pub(crate) fn architectural_route<E: IrEmitter>(
    ctx: &LiftCtx<E>,
    insn: &dyn InsnView,
    mnemonic: &str,
    state: X86State,
    descriptor_exits: bool,
) -> &'static str {
    let cet_ibt = state.cet_ibt;
    if let Some(policy) = state.shadow_stack
        && let Some(route) = shadow_stack_route(mnemonic, policy, cet_ibt)
    {
        return route;
    }
    let o16 = insn
        .operand_size_attribute()
        .unwrap_or(ctx.profile.default_operand_bits)
        == 16;
    if descriptor_exits {
        match mnemonic {
            "LGDT" if o16 => return "LGDT.arch.o16.guest",
            "LGDT" => return "LGDT.arch.guest",
            "LIDT" if o16 => return "LIDT.arch.o16.guest",
            "LIDT" => return "LIDT.arch.guest",
            "SGDT" => return "SGDT.arch.guest",
            "SIDT" => return "SIDT.arch.guest",
            "LLDT" => return "LLDT.arch.guest",
            "LTR" => return "LTR.arch.guest",
            "SLDT" => return "SLDT.arch.guest",
            "STR" => return "STR.arch.guest",
            _ => {}
        }
    }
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
        "LKGS" => "LKGS.arch",
        "LMSW" => "LMSW.arch",
        "SMSW" => "SMSW.arch",
        "LAR" => "LAR.arch",
        "LSL" => "LSL.arch",
        "VERR" => "VERR.arch",
        "VERW" => "VERW.arch",
        "JMPF" if cet_ibt => "JMPF.arch.ibt",
        "JMPF" => "JMPF.arch",
        "CALLF" if cet_ibt => "CALLF.arch.ibt",
        "CALLF" => "CALLF.arch",
        "RETF" if cet_ibt => "RETF.arch.ibt",
        "RETF" => "RETF.arch",
        "IRET" if cet_ibt => "IRET.arch.ibt",
        "IRET" => "IRET.arch",
        "IRETD" if cet_ibt => "IRETD.arch.ibt",
        "IRETD" => "IRETD.arch",
        "IRETQ" if cet_ibt => "IRETQ.arch.ibt",
        "IRETQ" => "IRETQ.arch",
        "ERETS" => "ERETS.fred.arch",
        "ERETU" => "ERETU.fred.arch",
        "INT" if cet_ibt => "INT.arch.ibt",
        "INT" => "INT.arch",
        "INT3" if cet_ibt => "INT3.arch.ibt",
        "INT3" => "INT3.arch",
        "INT1" if cet_ibt => "INT1.arch.ibt",
        "INT1" => "INT1.arch",
        "INTO" if cet_ibt => "INTO.arch.ibt",
        "INTO" => "INTO.arch",
        "BOUND" if cet_ibt => "BOUND.arch.ibt",
        "BOUND" => "BOUND.arch",
        "SYSENTER" if cet_ibt => "SYSENTER.arch.ibt",
        "SYSENTER" => "SYSENTER.arch",
        "SYSEXIT" if cet_ibt => "SYSEXIT.arch.ibt",
        "SYSEXIT" => "SYSEXIT.arch",
        "SYSEXITQ" if cet_ibt => "SYSEXITQ.arch.ibt",
        "SYSEXITQ" => "SYSEXITQ.arch",
        "SYSCALL" if cet_ibt => "SYSCALL.arch.ibt",
        "SYSCALL" => "SYSCALL.arch",
        "SYSCALL_AMD_LEGACY" => "SYSCALL_AMD_LEGACY.arch",
        "SYSRET" if cet_ibt => "SYSRET.arch.ibt",
        "SYSRET" => "SYSRET.arch",
        "SYSRETQ" if cet_ibt => "SYSRETQ.arch.ibt",
        "SYSRETQ" => "SYSRETQ.arch",
        "VMRUN" => "VMRUN.arch",
        "VMMCALL" => "VMMCALL.arch",
        "VMGEXIT" => "VMGEXIT.arch",
        "VMLOAD" => "VMLOAD.arch",
        "VMSAVE" => "VMSAVE.arch",
        "CLGI" => "CLGI.arch",
        "STGI" => "STGI.arch",
        "SKINIT" => "SKINIT.arch",
        "INVLPG" => "INVLPG.arch",
        "INVPCID" => "INVPCID.arch",
        "INVLPGA" => "INVLPGA.arch",
        "INVLPGB" => "INVLPGB.arch",
        "TLBSYNC" => "TLBSYNC.arch",
        "INVD" => "INVD.arch",
        "WBINVD" => "WBINVD.arch",
        "WBNOINVD" => "WBNOINVD.arch",
        "CLFLUSH" => "CLFLUSH.arch",
        "CLFLUSHOPT" => "CLFLUSHOPT.arch",
        "CLWB" => "CLWB.arch",
        "VMXON" => "VMXON.arch",
        "VMXOFF" => "VMXOFF.arch",
        "VMCALL" => "VMCALL.arch",
        "VMFUNC" => "VMFUNC.arch",
        "VMLAUNCH" => "VMLAUNCH.arch",
        "VMRESUME" => "VMRESUME.arch",
        "VMCLEAR" => "VMCLEAR.arch",
        "VMPTRLD" => "VMPTRLD.arch",
        "VMPTRST" => "VMPTRST.arch",
        "VMREAD" => "VMREAD.arch",
        "VMWRITE" => "VMWRITE.arch",
        "INVEPT" => "INVEPT.arch",
        "INVVPID" => "INVVPID.arch",
        "RDPMC" => "RDPMC.arch",
        "CPUID" => "CPUID.arch",
        "RDTSC" => "RDTSC.arch",
        "RDTSCP" => "RDTSCP.arch",
        "RDPID" => "RDPID.arch",
        "XSETBV" if state.mpx => "XSETBV.arch.mpx",
        "XSETBV" => "XSETBV.arch",
        "XSAVES" => "XSAVES.arch",
        "XSAVES64" => "XSAVES64.arch",
        "XRSTORS" => "XRSTORS.arch",
        "XRSTORS64" => "XRSTORS64.arch",
        "RSM" => "RSM.arch",
        "WAIT" => "WAIT.arch",
        "MONITOR" => "MONITOR.arch",
        "MWAIT" => "MWAIT.arch",
        "MONITORX" => "MONITORX.arch",
        "MWAITX" => "MWAITX.arch",
        "UMONITOR" => "UMONITOR.arch",
        "UMWAIT" => "UMWAIT.arch",
        "TPAUSE" => "TPAUSE.arch",
        _ => "SYSRET_AMD_LEGACY.arch",
    }
}

fn shadow_stack_route(
    mnemonic: &str,
    policy: ShadowStackPolicy,
    ibt: bool,
) -> Option<&'static str> {
    use ShadowStackPolicy::{Amd, Intel};

    let routes = match (mnemonic, policy) {
        ("JMPF", Intel) => ["JMPF.arch.shadow", "JMPF.arch.shadow.ibt"],
        ("CALLF", Intel) => ["CALLF.arch.shadow", "CALLF.arch.shadow.ibt"],
        ("RETF", Intel) => ["RETF.arch.shadow", "RETF.arch.shadow.ibt"],
        ("IRET", Intel) => ["IRET.arch.shadow", "IRET.arch.shadow.ibt"],
        ("IRETD", Intel) => ["IRETD.arch.shadow", "IRETD.arch.shadow.ibt"],
        ("IRETQ", Intel) => ["IRETQ.arch.shadow", "IRETQ.arch.shadow.ibt"],
        ("INT", Intel) => ["INT.arch.shadow", "INT.arch.shadow.ibt"],
        ("INT3", Intel) => ["INT3.arch.shadow", "INT3.arch.shadow.ibt"],
        ("INT1", Intel) => ["INT1.arch.shadow", "INT1.arch.shadow.ibt"],
        ("INTO", Intel) => ["INTO.arch.shadow", "INTO.arch.shadow.ibt"],
        ("BOUND", Intel) => ["BOUND.arch.shadow", "BOUND.arch.shadow.ibt"],
        ("SYSENTER", Intel) => ["SYSENTER.arch.shadow", "SYSENTER.arch.shadow.ibt"],
        ("SYSENTER", Amd) => ["SYSENTER.arch.shadow.amd", "SYSENTER.arch.shadow.amd.ibt"],
        ("SYSEXIT", Intel) => ["SYSEXIT.arch.shadow", "SYSEXIT.arch.shadow.ibt"],
        ("SYSEXIT", Amd) => ["SYSEXIT.arch.shadow.amd", "SYSEXIT.arch.shadow.amd.ibt"],
        ("SYSEXITQ", Intel) => ["SYSEXITQ.arch.shadow", "SYSEXITQ.arch.shadow.ibt"],
        ("SYSEXITQ", Amd) => ["SYSEXITQ.arch.shadow.amd", "SYSEXITQ.arch.shadow.amd.ibt"],
        ("SYSCALL", Intel) => ["SYSCALL.arch.shadow", "SYSCALL.arch.shadow.ibt"],
        ("SYSCALL", Amd) => ["SYSCALL.arch.shadow.amd", "SYSCALL.arch.shadow.amd.ibt"],
        ("SYSRET", _) => ["SYSRET.arch.shadow", "SYSRET.arch.shadow.ibt"],
        ("SYSRETQ", _) => ["SYSRETQ.arch.shadow", "SYSRETQ.arch.shadow.ibt"],
        ("SYSCALL_AMD_LEGACY", Amd) => [
            "SYSCALL_AMD_LEGACY.arch.shadow",
            "SYSCALL_AMD_LEGACY.arch.shadow.ibt",
        ],
        ("SYSRET_AMD_LEGACY", Amd) => [
            "SYSRET_AMD_LEGACY.arch.shadow",
            "SYSRET_AMD_LEGACY.arch.shadow.ibt",
        ],
        _ => return None,
    };
    Some(routes[usize::from(ibt)])
}
