use architectura::x86::x87_policy::{
    intel_core_policy, FDP_RESTORE_CANONICAL_KEY, FXSAVE_ZERO_IDLE_POINTERS_KEY,
};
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

// Machine-profile keys declared in semantics/x86/choices.asem.
const ENTER_PROBES_STACK_TOP: u64 = 8850;
const CMPS_ES_BEFORE_DS: u64 = 8851;
const REP_COMPARE_PROGRESS_FLAGS: u64 = 8852;
const REP_CMPSB_REVERSE_ORDER: u64 = 8853;
const CLZERO_LINE_CODE: u64 = 9250;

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
        FXSAVE_ZERO_IDLE_POINTERS_KEY => Some(u64::from(FX.zero_idle_pointers)),
        FDP_RESTORE_CANONICAL_KEY => Some(u64::from(FX.canonical_fdp)),
        _ => intel_core_policy(key),
    }
}
