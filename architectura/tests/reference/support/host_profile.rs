use architectura::x86::x87_policy::{
    intel_core_policy, FDP_RESTORE_CANONICAL_KEY, FXSAVE_ZERO_IDLE_POINTERS_KEY,
};
use architectura_core::{FpOp, RoundMode};
use std::sync::LazyLock;

#[repr(align(16))]
struct Image([u8; 512]);

impl Image {
    fn pointer(&self, offset: usize) -> u64 {
        u64::from_le_bytes(self.0[offset..offset + 8].try_into().unwrap())
    }
}

pub struct FxProfile {
    pub fip_bits: u64,
    pub zero_idle_pointers: bool,
    pub xsave_zero_idle_pointers: bool,
    canonical_fdp: bool,
}

pub static FX: LazyLock<FxProfile> = LazyLock::new(|| {
    // Alternating bits distinguish each possible sign-extension width. A
    // pending unmasked exception makes the pointers observable on both CPUs.
    let pattern = 0xaaaa_aaaa_aaaa_aaaa_u64;
    let mut caller = Image([0; 512]);
    let mut seed = Image([0; 512]);
    seed.0[0..2].copy_from_slice(&0x037f_u16.to_le_bytes());
    seed.0[6..8].copy_from_slice(&0x0123_u16.to_le_bytes());
    seed.0[8..16].copy_from_slice(&pattern.to_le_bytes());
    seed.0[16..24].copy_from_slice(&pattern.to_le_bytes());
    seed.0[24..28].copy_from_slice(&0x1f80_u32.to_le_bytes());
    let mut quiet = Image([0x5a; 512]);
    let mut pending = Image([0x5a; 512]);
    // Linux signal frames on AVX hosts capture x87 through XSAVE.
    #[repr(align(64))]
    struct Xsave([u8; 576]);
    let mut xsave = Xsave([0; 576]);
    unsafe {
        core::arch::asm!(
            "fxsave64 [{caller}]",
            "fxrstor64 [{seed}]",
            "fxsave64 [{quiet}]",
            "xsave64 [{xsave}]",
            "mov word ptr [{seed}], 0x37e",
            "mov word ptr [{seed} + 2], 0x8081",
            "fxrstor64 [{seed}]",
            "fxsave64 [{pending}]",
            "fxrstor64 [{caller}]",
            caller = in(reg) caller.0.as_mut_ptr(),
            seed = in(reg) seed.0.as_mut_ptr(),
            xsave = in(reg) xsave.0.as_mut_ptr(),
            in("eax") 1u32,
            in("edx") 0u32,
            quiet = in(reg) quiet.0.as_mut_ptr(),
            pending = in(reg) pending.0.as_mut_ptr(),
            options(nostack, preserves_flags),
        );
    }
    assert_eq!(&pending.0[6..8], &0x0123_u16.to_le_bytes());
    let ip = pending.pointer(8);
    let dp = pending.pointer(16);
    let fip_bits = (1..=64)
        .find(|width| {
            let shift = 64 - width;
            ((pattern << shift) as i64 >> shift) as u64 == ip
        })
        .unwrap_or_else(|| panic!("unexpected FXRSTOR64 FIP {ip:#018x}"));
    assert!(
        dp == pattern || dp == ip,
        "unexpected FXRSTOR64 FDP {dp:#018x}"
    );
    let zero_idle_pointers = quiet.0[6..24] == [0; 18];
    if !zero_idle_pointers {
        assert_eq!(&quiet.0[6..24], &pending.0[6..24]);
    }
    let xsave_zero_idle_pointers = xsave.0[6..24] == [0; 18];
    if !xsave_zero_idle_pointers {
        assert_eq!(&xsave.0[6..24], &pending.0[6..24]);
    }
    FxProfile {
        xsave_zero_idle_pointers,
        fip_bits,
        zero_idle_pointers,
        canonical_fdp: dp != pattern,
    }
});

pub static AMD: LazyLock<bool> = LazyLock::new(|| {
    let vendor = core::arch::x86_64::__cpuid(0);
    vendor.ebx.to_le_bytes() == *b"Auth"
        && vendor.edx.to_le_bytes() == *b"enti"
        && vendor.ecx.to_le_bytes() == *b"cAMD"
});

pub fn decoder() -> architectura::x86::decode::IcedX86DecoderWithOptions {
    use architectura::x86::decode::IcedX86DecoderWithOptions;
    if *AMD {
        IcedX86DecoderWithOptions::AMD
    } else {
        IcedX86DecoderWithOptions(iced_x86::DecoderOptions::NONE)
    }
}

pub struct CompareProfile {
    pub es_first: bool,
    pub rep_es_first: bool,
    pub progress_flags: bool,
}

// Keep the probe's SIGSEGV handler private to its child process. The fault
// frame gives both the first operand read and ZF after one equal comparison.
extern "C" fn cmps_fault(_: i32, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    unsafe {
        let regs = &(*ctx.cast::<libc::ucontext_t>()).uc_mcontext.gregs;
        let address = (*info).si_addr() as libc::greg_t;
        let es = address == regs[libc::REG_RDI as usize];
        if !es && address != regs[libc::REG_RSI as usize] {
            libc::_exit(1);
        }
        let zf = regs[libc::REG_EFL as usize] & (1 << 6) != 0;
        libc::_exit(8 + 2 * i32::from(es) + i32::from(zf));
    }
}

fn probe_cmps(src: *const u8, dst: *const u8, repeat: bool) -> (bool, bool) {
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = cmps_fault as *const () as usize;
        action.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut action.sa_mask);
        let child = libc::fork();
        assert!(child >= 0);
        if child == 0 {
            if libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut()) != 0 {
                libc::_exit(1);
            }
            if repeat {
                core::arch::asm!("cld", "test ecx, ecx", "repe cmpsb",
                    inout("rcx") 2usize => _, inout("rsi") src.sub(1) => _, inout("rdi") dst.sub(1) => _);
            } else {
                core::arch::asm!("cld", "cmpsb", inout("rsi") src => _, inout("rdi") dst => _);
            }
            libc::_exit(1);
        }
        let mut status = 0;
        loop {
            let rc = libc::waitpid(child, &mut status, 0);
            if rc == child {
                break;
            }
            assert_eq!(
                std::io::Error::last_os_error().kind(),
                std::io::ErrorKind::Interrupted
            );
        }
        assert!(libc::WIFEXITED(status));
        let result = libc::WEXITSTATUS(status);
        assert!((8..12).contains(&result), "CMPS probe status {result}");
        (result & 2 != 0, result & 1 != 0)
    }
}

pub static CMPS: LazyLock<CompareProfile> = LazyLock::new(|| unsafe {
    let len = usize::try_from(libc::sysconf(libc::_SC_PAGESIZE)).unwrap();
    let pages = libc::mmap(
        std::ptr::null_mut(),
        4 * len,
        libc::PROT_READ,
        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
        -1,
        0,
    );
    assert_ne!(pages, libc::MAP_FAILED);
    let src = pages.cast::<u8>().add(len);
    let dst = pages.cast::<u8>().add(3 * len);
    for page in [src, dst] {
        assert_eq!(libc::mprotect(page.cast(), len, libc::PROT_NONE), 0);
    }
    let (es_first, _) = probe_cmps(src, dst, false);
    let (rep_es_first, progress_flags) = probe_cmps(src, dst, true);
    assert_eq!(libc::munmap(pages, 4 * len), 0);
    CompareProfile {
        es_first,
        rep_es_first,
        progress_flags,
    }
});

/// What this host leaves in EXTRQ/INSERTQ's undefined results.
pub struct Sse4aProfile {
    /// `SSE4A_HIGH_QWORD_POLICY`: 1 preserves XMM[127:64], 2 clears it.
    high_qword_policy: u64,
    /// An out-of-range field is clipped at bit 63.
    truncates_invalid_fields: bool,
}

/// `None` on a host without SSE4a, where EXTRQ/INSERTQ are `#UD`.
pub static SSE4A: LazyLock<Option<Sse4aProfile>> = LazyLock::new(|| {
    use core::arch::x86_64::__m128i;
    if !std::is_x86_feature_detected!("sse4a") {
        return None;
    }
    const LOW: u64 = 0xf123_4567_89ab_cdef;
    const HIGH: u64 = 0x0fed_cba9_8765_4321;
    let extrq = |in_range: bool| -> [u64; 2] {
        unsafe {
            let mut value = core::mem::transmute::<[u64; 2], __m128i>([LOW, HIGH]);
            if in_range {
                // extrq xmm0, 8, 4
                core::arch::asm!(
                    ".byte 0x66, 0x0f, 0x78, 0xc0, 8, 4",
                    inout("xmm0") value,
                    options(nomem, nostack, preserves_flags),
                );
            } else {
                // extrq xmm0, 8, 60: the field extends past bit 63.
                core::arch::asm!(
                    ".byte 0x66, 0x0f, 0x78, 0xc0, 8, 60",
                    inout("xmm0") value,
                    options(nomem, nostack, preserves_flags),
                );
            }
            core::mem::transmute::<__m128i, [u64; 2]>(value)
        }
    };
    let [field, high] = extrq(true);
    assert_eq!(field, (LOW >> 4) & 0xff, "EXTRQ field");
    let high_qword_policy = match high {
        HIGH => 1,
        0 => 2,
        other => panic!("unexpected EXTRQ XMM[127:64] {other:#018x}"),
    };
    let [clipped, _] = extrq(false);
    Some(Sse4aProfile {
        high_qword_policy,
        truncates_invalid_fields: clipped == LOW >> 60,
    })
});

/// The OS-managed extended state this process runs with.
pub struct XstateProfile {
    /// CR4.OSXSAVE, which CPUID.1:ECX[27] reflects.
    pub osxsave: bool,
    /// XCR0; x87 and SSE alone without OSXSAVE.
    pub xcr0: u64,
    /// The OS enabled the AMX components (XCR0[18:17]).
    pub tiles: bool,
    /// Linux granted this process XTILEDATA, so the kernel resolves the XFD
    /// `#NM` of the first tile-data use instead of raising SIGILL.
    pub tile_data: bool,
}

pub static XSTATE: LazyLock<XstateProfile> = LazyLock::new(|| {
    const TILE_COMPONENTS: u64 = 0x6_0000;
    const ARCH_REQ_XCOMP_PERM: i64 = 0x1023;
    const XFEATURE_XTILEDATA: i64 = 18;
    let osxsave = core::arch::x86_64::__cpuid(1).ecx & (1 << 27) != 0;
    let xcr0 = if osxsave {
        let (low, high): (u32, u32);
        unsafe {
            core::arch::asm!(
                "xgetbv",
                in("ecx") 0,
                out("eax") low,
                out("edx") high,
                options(nomem, nostack, preserves_flags),
            );
        }
        u64::from(low) | (u64::from(high) << 32)
    } else {
        3
    };
    let tiles = xcr0 & TILE_COMPONENTS == TILE_COMPONENTS;
    // Without the permission Linux keeps IA32_XFD[18] armed for this process.
    let tile_data = tiles
        && unsafe {
            libc::syscall(
                libc::SYS_arch_prctl,
                ARCH_REQ_XCOMP_PERM,
                XFEATURE_XTILEDATA,
            )
        } == 0;
    XstateProfile {
        osxsave,
        xcr0,
        tiles,
        tile_data,
    }
});

/// MXCSR.RC of a directed rounding mode. `None` for round-to-nearest and for
/// the dynamic mode, which follows the harnesses' round-to-nearest MXCSR, as
/// the Rust operators do.
pub fn directed_rc(round: RoundMode) -> Option<u32> {
    match round {
        RoundMode::Down => Some(1),
        RoundMode::Up => Some(2),
        RoundMode::Zero => Some(3),
        _ => None,
    }
}

/// Scalar SSE add, subtract, multiply or divide of binary32 (`bits` = 32) or
/// binary64 operands, run on this host under MXCSR.RC = `rc` with every
/// exception masked.
pub fn directed_binop(op: FpOp, bits: u16, left: u64, right: u64, rc: u32) -> Option<u64> {
    let mxcsr = 0x1f80_u32 | (rc << 13);
    let mut saved = 0_u32;
    macro_rules! run {
        ($insn:literal, $float:ident) => {{
            let mut value = $float::from_bits(left as _);
            let right = $float::from_bits(right as _);
            unsafe {
                core::arch::asm!(
                    "stmxcsr [{saved}]",
                    "ldmxcsr [{mxcsr}]",
                    concat!($insn, " {value}, {right}"),
                    "ldmxcsr [{saved}]",
                    saved = in(reg) &raw mut saved,
                    mxcsr = in(reg) &raw const mxcsr,
                    value = inout(xmm_reg) value,
                    right = in(xmm_reg) right,
                    options(nostack, preserves_flags),
                );
            }
            Some(u64::from(value.to_bits()))
        }};
    }
    match (op, bits) {
        (FpOp::Add, 32) => run!("addss", f32),
        (FpOp::Sub, 32) => run!("subss", f32),
        (FpOp::Mul, 32) => run!("mulss", f32),
        (FpOp::Div, 32) => run!("divss", f32),
        (FpOp::Add, 64) => run!("addsd", f64),
        (FpOp::Sub, 64) => run!("subsd", f64),
        (FpOp::Mul, 64) => run!("mulsd", f64),
        (FpOp::Div, 64) => run!("divsd", f64),
        _ => None,
    }
}

// Machine-profile keys declared in semantics/x86/choices.asem.
const ENTER_PROBES_STACK_TOP: u64 = 8850;
const CMPS_ES_BEFORE_DS: u64 = 8851;
const REP_COMPARE_PROGRESS_FLAGS: u64 = 8852;
const REP_CMPSB_REVERSE_ORDER: u64 = 8853;
const CLZERO_LINE_CODE: u64 = 9250;
const SSE4A_HIGH_QWORD_POLICY: u64 = 9248;
const SSE4A_TRUNCATES_INVALID_FIELDS: u64 = 9249;

pub fn choice(key: u64) -> Option<u64> {
    match key {
        ENTER_PROBES_STACK_TOP => Some(1),
        CMPS_ES_BEFORE_DS => Some(u64::from(CMPS.es_first)),
        REP_COMPARE_PROGRESS_FLAGS => Some(u64::from(CMPS.progress_flags)),
        REP_CMPSB_REVERSE_ORDER => Some(u64::from(CMPS.es_first != CMPS.rep_es_first)),
        CLZERO_LINE_CODE => {
            let units = (core::arch::x86_64::__cpuid(1).ebx >> 8) & 0xff;
            assert!(units.is_power_of_two());
            Some(u64::from(units.ilog2()))
        }
        SSE4A_HIGH_QWORD_POLICY => SSE4A.as_ref().map(|sse4a| sse4a.high_qword_policy),
        SSE4A_TRUNCATES_INVALID_FIELDS => SSE4A
            .as_ref()
            .map(|sse4a| u64::from(sse4a.truncates_invalid_fields)),
        FXSAVE_ZERO_IDLE_POINTERS_KEY => Some(u64::from(FX.zero_idle_pointers)),
        FDP_RESTORE_CANONICAL_KEY => Some(u64::from(FX.canonical_fdp)),
        _ => intel_core_policy(key),
    }
}
