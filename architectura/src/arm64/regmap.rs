//! AArch64 register identities. GPR `cid` 0..30 (arch byte `1`); `Wn` is the
//! low-32 slice of `Xn` (same cid). NZCV flags occupy flag cids `0x80..0x83`.
//! `XZR`/`WZR` is a distinct sentinel id so the operand reader can materialize
//! it as `imm(0)`.

use architectura_core::{RegisterDesc, RegisterId};

/// Architecture byte for AArch64.
pub const ARCH: u8 = 1;

/// Link register `X30`.
pub const LR: u32 = 30;
/// Stack pointer (distinct slot; consumers may alias the shared SP if needed).
pub const SP: u32 = 31;
/// Zero register `XZR`/`WZR` (sentinel — never a real GPR slot).
pub const XZR: u32 = 32;

// NZCV flag cids (ARM flag bank).
pub const N: u32 = 0x80;
pub const Z: u32 = 0x81;
pub const C: u32 = 0x82;
pub const V: u32 = 0x83;

/// Vector bank base (`Vn`/`Bn`/`Hn`/`Sn`/`Dn`/`Qn` share a cid).
pub const VEC_BASE: u32 = 0x100;

/// Z and V share storage: Vn is the low 128-bit view of Zn.
pub const fn scalable_vector(num: u32) -> RegisterDesc {
    RegisterDesc::physical(VEC_BASE + num, ARCH, 2048)
}

// Architectural floating-point control/status state. Keep these as
// system-role identities: they are implicit inputs/outputs of FP operations,
// not operand-selectable vector or general-purpose registers.
pub const FP_STATE_BASE: u32 = 0x200;
/// Floating-point Control Register (rounding mode, flush/default-NaN controls,
/// and exception trap enables).
pub const FPCR: u32 = FP_STATE_BASE;
/// Floating-point Status Register (cumulative exception state).
pub const FPSR: u32 = FP_STATE_BASE + 1;
/// Floating-point mode register, including FP8 format/scale controls.
pub const FPMR: u32 = FP_STATE_BASE + 2;
pub const REG_FPMR: RegisterDesc = system(FPMR, 64);

/// Scalable predicate storage, one bit for each byte of the maximum 2048-bit VL.
pub const PRED_BASE: u32 = 0x300;
pub const FFR: u32 = 0x310;
pub const REG_FFR: RegisterDesc = system(FFR, 256);
pub const fn predicate(num: u32) -> RegisterDesc {
    RegisterDesc::physical(PRED_BASE + num, ARCH, 256)
}

/// ZA is a byte-addressed square matrix, represented by 256 maximum-width rows.
pub const ZA_BASE: u32 = 0x400;
pub const fn za_row(row: u32) -> RegisterDesc {
    system(ZA_BASE + row, 2048)
}
/// SME2's independent 64-byte lookup table.
pub const ZT0: u32 = 0x500;
pub const REG_ZT0: RegisterDesc = system(ZT0, 512);
/// Explicit Apple AMX storage for guests selecting a vendor profile.
pub const AMX_X_BASE: u32 = 0x600;
pub const AMX_Y_BASE: u32 = 0x608;
pub const AMX_Z_BASE: u32 = 0x620;
pub const AMX_ENABLED: u32 = 0x660;
pub const TINDEX: u32 = 0x670;
pub const SAVED_TINDEX: u32 = 0x671;
pub const TENTER_RETURN: u32 = 0x672;
pub const RGSR_SEED: u32 = 0x680;
pub const RGSR_TAG: u32 = 0x681;
pub const STREAMING: u32 = 0x501;
pub const ZA_ENABLED: u32 = 0x502;
pub const REG_STREAMING: RegisterDesc = system(STREAMING, 1);
pub const REG_ZA_ENABLED: RegisterDesc = system(ZA_ENABLED, 1);
/// PSTATE pointer-authentication modifier state.
pub const PACM: u32 = 0x503;
pub const REG_PACM: RegisterDesc = system(PACM, 1);

/// A general register of the given width (`Xn`=64, `Wn`=32).
pub const fn gpr(num: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(num, ARCH, bits)
}

/// A 1-bit NZCV flag.
pub const fn flag(cid: u32) -> RegisterDesc {
    RegisterDesc::flag(cid, ARCH)
}

/// A system/control register of the given width.
pub const fn system(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(cid, ARCH), bits)
}

pub const REG_FPCR: RegisterDesc = system(FPCR, 32);
pub const REG_FPSR: RegisterDesc = system(FPSR, 32);

pub const REG_SP: RegisterDesc = gpr(SP, 64);
pub const REG_LR: RegisterDesc = gpr(LR, 64);

/// `XZR` identity — reads as 0, writes discarded.
pub const ZERO_REGISTER: Option<RegisterId> = Some(RegisterId::physical(XZR, ARCH));
