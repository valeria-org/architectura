//! Direct reference functions for the fixed-width AArch64 SHA-512, SHA-3,
//! SM3, and SM4 instruction forms decoded by farm64.
//!
//! These functions are semantics-validation support, not a hashing or cipher
//! API.  They intentionally expose the architectural 128-bit register shape:
//! lane zero is the least-significant lane, all source arguments are value
//! snapshots, and destructive destinations are passed by value.  Arithmetic is
//! explicitly wrapping at the lane width.
//!
//! # Live farm64 form matrix
//!
//! | Oracle | Fixed-width decoded operands | Destination/control contract |
//! |---|---|---|
//! | [`sha512h`], [`sha512h2`] | `Qd, Qn, Vm.2D` | old `Qd` is read |
//! | [`sha512su0`] | `Vd.2D, Vn.2D` | old `Vd` is read |
//! | [`sha512su1`] | `Vd.2D, Vn.2D, Vm.2D` | old `Vd` is read |
//! | [`eor3`], [`bcax`] | `Vd.16B, Vn.16B, Vm.16B, Va.16B` | three source snapshots |
//! | [`rax1`] | `Vd.2D, Vn.2D, Vm.2D` | two source snapshots |
//! | [`xar`] | `Vd.2D, Vn.2D, Vm.2D, #imm6` | rotate is exactly `0..=63` |
//! | [`sm3ss1`] | `Vd.4S, Vn.4S, Vm.4S, Va.4S` | only result lane 3 is nonzero |
//! | [`sm3tt1a`], [`sm3tt1b`], [`sm3tt2a`], [`sm3tt2b`] | `Vd.4S, Vn.4S, Vm.S[index]` | old `Vd` is read; index is `0..=3` |
//! | [`sm3partw1`], [`sm3partw2`] | `Vd.4S, Vn.4S, Vm.4S` | old `Vd` is read; lane updates are sequential |
//! | [`sm4e`] | `Vd.4S, Vn.4S` | old `Vd` is four-round state; `Vn` supplies four round keys |
//! | [`sm4ekey`] | `Vd.4S, Vn.4S, Vm.4S` | `Vn` is the prior key state; `Vm` supplies four constants |
//!
//! The equations are an independently written scalar transcription of the
//! fixed-width operations in the [Arm A-profile A64 ISA, DDI 0602,
//! 2026-03](https://developer.arm.com/documentation/ddi0602/2026-03/). They do
//! not call or copy QEMU helpers. The checked-in integration KATs were captured
//! separately by executing the actual A64 instructions under QEMU 10.0.0 TCG;
//! see `tests/aarch64_crypto_oracle.rs` for the exact source identity and
//! capture shape.

use core::fmt;

/// One fixed-width vector register viewed as two 64-bit architectural lanes.
pub type U64x2 = [u64; 2];

/// One fixed-width vector register viewed as four 32-bit architectural lanes.
pub type U32x4 = [u32; 4];

/// One fixed-width vector register viewed as sixteen architectural bytes.
pub type U8x16 = [u8; 16];

/// Invalid control supplied to a decoded-form oracle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Aarch64CryptoOracleError {
    /// An SM3 indexed source selected a lane outside `0..=3`.
    IndexedLaneOutOfRange(u8),
    /// XAR's immediate was outside its decoded six-bit range.
    RotateOutOfRange(u8),
}

impl fmt::Display for Aarch64CryptoOracleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexedLaneOutOfRange(lane) => {
                write!(formatter, "SM3 indexed lane {lane} is outside 0..=3")
            }
            Self::RotateOutOfRange(amount) => {
                write!(formatter, "XAR rotate {amount} is outside 0..=63")
            }
        }
    }
}

impl std::error::Error for Aarch64CryptoOracleError {}

#[inline]
const fn choose64(x: u64, y: u64, z: u64) -> u64 {
    (x & (y ^ z)) ^ z
}

#[inline]
const fn majority64(x: u64, y: u64, z: u64) -> u64 {
    (x & y) | ((x | y) & z)
}

#[inline]
const fn sha512_big_sigma0(value: u64) -> u64 {
    value.rotate_right(28) ^ value.rotate_right(34) ^ value.rotate_right(39)
}

#[inline]
const fn sha512_big_sigma1(value: u64) -> u64 {
    value.rotate_right(14) ^ value.rotate_right(18) ^ value.rotate_right(41)
}

#[inline]
const fn sha512_small_sigma0(value: u64) -> u64 {
    value.rotate_right(1) ^ value.rotate_right(8) ^ (value >> 7)
}

#[inline]
const fn sha512_small_sigma1(value: u64) -> u64 {
    value.rotate_right(19) ^ value.rotate_right(61) ^ (value >> 6)
}

/// Direct semantics of fixed-width `SHA512H Qd, Qn, Vm.2D`.
#[must_use]
pub fn sha512h(destination: U64x2, source_n: U64x2, source_m: U64x2) -> U64x2 {
    let mut result = destination;
    result[1] = result[1]
        .wrapping_add(sha512_big_sigma1(source_m[1]))
        .wrapping_add(choose64(source_m[1], source_n[0], source_n[1]));
    let intermediate = result[1].wrapping_add(source_m[0]);
    result[0] = result[0]
        .wrapping_add(sha512_big_sigma1(intermediate))
        .wrapping_add(choose64(intermediate, source_m[1], source_n[0]));
    result
}

/// Direct semantics of fixed-width `SHA512H2 Qd, Qn, Vm.2D`.
#[must_use]
pub fn sha512h2(destination: U64x2, source_n: U64x2, source_m: U64x2) -> U64x2 {
    let mut result = destination;
    result[1] = result[1]
        .wrapping_add(sha512_big_sigma0(source_m[0]))
        .wrapping_add(majority64(source_n[0], source_m[1], source_m[0]));
    result[0] = result[0]
        .wrapping_add(sha512_big_sigma0(result[1]))
        .wrapping_add(majority64(result[1], source_m[0], source_m[1]));
    result
}

/// Direct semantics of destructive `SHA512SU0 Vd.2D, Vn.2D`.
#[must_use]
pub fn sha512su0(destination: U64x2, source_n: U64x2) -> U64x2 {
    [
        destination[0].wrapping_add(sha512_small_sigma0(destination[1])),
        destination[1].wrapping_add(sha512_small_sigma0(source_n[0])),
    ]
}

/// Direct semantics of destructive `SHA512SU1 Vd.2D, Vn.2D, Vm.2D`.
#[must_use]
pub fn sha512su1(destination: U64x2, source_n: U64x2, source_m: U64x2) -> U64x2 {
    [
        destination[0]
            .wrapping_add(sha512_small_sigma1(source_n[0]))
            .wrapping_add(source_m[0]),
        destination[1]
            .wrapping_add(sha512_small_sigma1(source_n[1]))
            .wrapping_add(source_m[1]),
    ]
}

/// Direct byte semantics of fixed-width three-source `EOR3`.
#[must_use]
pub fn eor3(source_n: U8x16, source_m: U8x16, source_a: U8x16) -> U8x16 {
    let mut result = [0; 16];
    for index in 0..16 {
        result[index] = source_n[index] ^ source_m[index] ^ source_a[index];
    }
    result
}

/// Direct byte semantics of fixed-width `BCAX` (`N XOR (M AND NOT A)`).
#[must_use]
pub fn bcax(source_n: U8x16, source_m: U8x16, source_a: U8x16) -> U8x16 {
    let mut result = [0; 16];
    for index in 0..16 {
        result[index] = source_n[index] ^ (source_m[index] & !source_a[index]);
    }
    result
}

/// Direct semantics of fixed-width `RAX1 Vd.2D, Vn.2D, Vm.2D`.
#[must_use]
pub fn rax1(source_n: U64x2, source_m: U64x2) -> U64x2 {
    [
        source_n[0] ^ source_m[0].rotate_left(1),
        source_n[1] ^ source_m[1].rotate_left(1),
    ]
}

/// Direct semantics of fixed-width `XAR ... #imm6`.
///
/// Unlike Rust's rotate primitive, this decoded-form boundary rejects an
/// out-of-range control rather than reducing it modulo 64.
pub fn xar(
    source_n: U64x2,
    source_m: U64x2,
    rotate: u8,
) -> Result<U64x2, Aarch64CryptoOracleError> {
    if rotate >= 64 {
        return Err(Aarch64CryptoOracleError::RotateOutOfRange(rotate));
    }
    Ok([
        (source_n[0] ^ source_m[0]).rotate_right(u32::from(rotate)),
        (source_n[1] ^ source_m[1]).rotate_right(u32::from(rotate)),
    ])
}

#[inline]
const fn parity32(x: u32, y: u32, z: u32) -> u32 {
    x ^ y ^ z
}

#[inline]
const fn choose32(x: u32, y: u32, z: u32) -> u32 {
    (x & (y ^ z)) ^ z
}

#[inline]
const fn majority32(x: u32, y: u32, z: u32) -> u32 {
    (x & y) | ((x | y) & z)
}

#[inline]
const fn sm3_p1(value: u32) -> u32 {
    value ^ value.rotate_left(15) ^ value.rotate_left(23)
}

#[inline]
const fn sm3_p0(value: u32) -> u32 {
    value ^ value.rotate_left(9) ^ value.rotate_left(17)
}

/// Direct semantics of fixed-width `SM3SS1`.
///
/// The instruction reads lane 3 of each source and clears result lanes 0..=2.
#[must_use]
pub fn sm3ss1(source_n: U32x4, source_m: U32x4, source_a: U32x4) -> U32x4 {
    let value = source_n[3]
        .rotate_right(20)
        .wrapping_add(source_m[3])
        .wrapping_add(source_a[3])
        .rotate_right(25);
    [0, 0, 0, value]
}

#[derive(Clone, Copy)]
enum Sm3TtKind {
    Tt1A,
    Tt1B,
    Tt2A,
    Tt2B,
}

fn sm3tt(
    destination: U32x4,
    source_n: U32x4,
    indexed_source_m: U32x4,
    lane: u8,
    kind: Sm3TtKind,
) -> Result<U32x4, Aarch64CryptoOracleError> {
    let indexed = indexed_source_m
        .get(usize::from(lane))
        .copied()
        .ok_or(Aarch64CryptoOracleError::IndexedLaneOutOfRange(lane))?;
    let combine = match kind {
        Sm3TtKind::Tt1A | Sm3TtKind::Tt2A => {
            parity32(destination[3], destination[2], destination[1])
        }
        Sm3TtKind::Tt1B => majority32(destination[3], destination[2], destination[1]),
        Sm3TtKind::Tt2B => choose32(destination[3], destination[2], destination[1]),
    };
    let mut value = combine.wrapping_add(destination[0]).wrapping_add(indexed);

    let lane1 = match kind {
        Sm3TtKind::Tt1A | Sm3TtKind::Tt1B => {
            value = value.wrapping_add(source_n[3] ^ destination[3].rotate_right(20));
            destination[2].rotate_right(23)
        }
        Sm3TtKind::Tt2A | Sm3TtKind::Tt2B => {
            value = value.wrapping_add(source_n[3]);
            value = sm3_p0(value);
            destination[2].rotate_right(13)
        }
    };

    Ok([destination[1], lane1, destination[3], value])
}

/// Direct semantics of destructive `SM3TT1A Vd.4S, Vn.4S, Vm.S[index]`.
pub fn sm3tt1a(
    destination: U32x4,
    source_n: U32x4,
    source_m: U32x4,
    lane: u8,
) -> Result<U32x4, Aarch64CryptoOracleError> {
    sm3tt(destination, source_n, source_m, lane, Sm3TtKind::Tt1A)
}

/// Direct semantics of destructive `SM3TT1B Vd.4S, Vn.4S, Vm.S[index]`.
pub fn sm3tt1b(
    destination: U32x4,
    source_n: U32x4,
    source_m: U32x4,
    lane: u8,
) -> Result<U32x4, Aarch64CryptoOracleError> {
    sm3tt(destination, source_n, source_m, lane, Sm3TtKind::Tt1B)
}

/// Direct semantics of destructive `SM3TT2A Vd.4S, Vn.4S, Vm.S[index]`.
pub fn sm3tt2a(
    destination: U32x4,
    source_n: U32x4,
    source_m: U32x4,
    lane: u8,
) -> Result<U32x4, Aarch64CryptoOracleError> {
    sm3tt(destination, source_n, source_m, lane, Sm3TtKind::Tt2A)
}

/// Direct semantics of destructive `SM3TT2B Vd.4S, Vn.4S, Vm.S[index]`.
pub fn sm3tt2b(
    destination: U32x4,
    source_n: U32x4,
    source_m: U32x4,
    lane: u8,
) -> Result<U32x4, Aarch64CryptoOracleError> {
    sm3tt(destination, source_n, source_m, lane, Sm3TtKind::Tt2B)
}

/// Direct semantics of destructive `SM3PARTW1`.
///
/// Lane 3 consumes the newly computed lane 0, matching the architectural
/// sequential pseudocode rather than a parallel vector map.
#[must_use]
pub fn sm3partw1(destination: U32x4, source_n: U32x4, source_m: U32x4) -> U32x4 {
    let mut result = destination;
    for lane in 0..3 {
        let temporary = result[lane] ^ source_n[lane] ^ source_m[lane + 1].rotate_right(17);
        result[lane] = sm3_p1(temporary);
    }
    let temporary = result[3] ^ source_n[3] ^ result[0].rotate_right(17);
    result[3] = sm3_p1(temporary);
    result
}

/// Direct semantics of destructive `SM3PARTW2`.
#[must_use]
pub fn sm3partw2(destination: U32x4, source_n: U32x4, source_m: U32x4) -> U32x4 {
    let first = source_n[0] ^ source_m[0].rotate_right(25);
    let mut result = destination;
    result[0] ^= first;
    result[1] ^= source_n[1] ^ source_m[1].rotate_right(25);
    result[2] ^= source_n[2] ^ source_m[2].rotate_right(25);
    result[3] ^= source_n[3]
        ^ source_m[3].rotate_right(25)
        ^ first.rotate_right(17)
        ^ first.rotate_right(2)
        ^ first.rotate_right(26);
    result
}

const SM4_SBOX: [u8; 256] = [
    0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
    0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
    0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
    0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
    0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
    0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
    0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
    0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
    0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
    0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
    0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
    0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
    0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
    0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
    0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
];

#[inline]
fn sm4_subword(value: u32) -> u32 {
    u32::from(SM4_SBOX[(value & 0xff) as usize])
        | (u32::from(SM4_SBOX[((value >> 8) & 0xff) as usize]) << 8)
        | (u32::from(SM4_SBOX[((value >> 16) & 0xff) as usize]) << 16)
        | (u32::from(SM4_SBOX[(value >> 24) as usize]) << 24)
}

/// Direct four-round semantics of destructive `SM4E Vd.4S, Vn.4S`.
#[must_use]
pub fn sm4e(destination: U32x4, round_keys: U32x4) -> U32x4 {
    let mut result = destination;
    for lane in 0..4 {
        let substituted = sm4_subword(
            result[(lane + 1) % 4]
                ^ result[(lane + 2) % 4]
                ^ result[(lane + 3) % 4]
                ^ round_keys[lane],
        );
        result[lane] ^= substituted
            ^ substituted.rotate_left(2)
            ^ substituted.rotate_left(10)
            ^ substituted.rotate_left(18)
            ^ substituted.rotate_left(24);
    }
    result
}

/// Direct four-key semantics of `SM4EKEY Vd.4S, Vn.4S, Vm.4S`.
#[must_use]
pub fn sm4ekey(previous: U32x4, round_constants: U32x4) -> U32x4 {
    let mut result = previous;
    for lane in 0..4 {
        let substituted = sm4_subword(
            result[(lane + 1) % 4]
                ^ result[(lane + 2) % 4]
                ^ result[(lane + 3) % 4]
                ^ round_constants[lane],
        );
        result[lane] ^= substituted ^ substituted.rotate_left(13) ^ substituted.rotate_left(23);
    }
    result
}
