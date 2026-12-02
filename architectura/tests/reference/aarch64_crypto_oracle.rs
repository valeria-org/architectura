//! Self-validation for the standalone AArch64 crypto-instruction oracle.
//!
//! The per-instruction known-answer tuples were captured from a structurally
//! independent implementation: QEMU 10.0.0 TCG
//! (`v10.0.0-12080-g252feb9469`), executing the actual fixed-width A64
//! instructions under `qemu-system-aarch64 -M virt -cpu max`. LLVM 21.1.0
//! assembled the probe. The relevant independent QEMU sources are
//! `target/arm/tcg/crypto_helper.c` and `target/arm/tcg/gengvec64.c` in the
//! [QEMU v10.0.0 source](https://gitlab.com/qemu-project/qemu/-/tree/v10.0.0).
//!
//! SM4 is additionally composed only from `SM4EKEY`/`SM4E` oracle calls and
//! checked against Example 1 of GB/T 32907-2016, reproduced with its intermediate
//! round values in [draft-ribose-cfrg-sm4-08, Appendix A.1.1](https://datatracker.ietf.org/doc/draft-ribose-cfrg-sm4/08/).

use architectura::reference::aarch64_crypto::{
    bcax, eor3, rax1, sha512h, sha512h2, sha512su0, sha512su1, sm3partw1, sm3partw2, sm3ss1,
    sm3tt1a, sm3tt1b, sm3tt2a, sm3tt2b, sm4e, sm4ekey, xar, Aarch64CryptoOracleError, U32x4, U64x2,
    U8x16,
};

const D64: U64x2 = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
const N64: U64x2 = [0x0f1e_2d3c_4b5a_6978, 0x8877_6655_4433_2211];
const M64: U64x2 = [0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00];
const A64: U64x2 = [0x2468_ace0_1357_9bdf, 0xc001_d00d_0bad_f00d];

// The same 128-bit source registers viewed through architectural S lanes.
const D32: U32x4 = [0x89ab_cdef, 0x0123_4567, 0x7654_3210, 0xfedc_ba98];
const N32: U32x4 = [0x4b5a_6978, 0x0f1e_2d3c, 0x4433_2211, 0x8877_6655];
const M32: U32x4 = [0x5566_7788, 0x1122_3344, 0xddee_ff00, 0x99aa_bbcc];
const A32: U32x4 = [0x1357_9bdf, 0x2468_ace0, 0x0bad_f00d, 0xc001_d00d];

fn bytes(lanes: U64x2) -> U8x16 {
    let mut result = [0; 16];
    result[..8].copy_from_slice(&lanes[0].to_le_bytes());
    result[8..].copy_from_slice(&lanes[1].to_le_bytes());
    result
}

fn as_u128(value: U8x16) -> u128 {
    u128::from_le_bytes(value)
}

#[test]
fn qemu_sha512_instruction_kats_preserve_lane_and_snapshot_order() {
    assert_eq!(
        sha512h(D64, N64, M64),
        [0xf221_87af_14bd_61d2, 0xade8_df75_813c_30be]
    );
    assert_eq!(
        sha512h2(D64, N64, M64),
        [0x0acb_531c_fbaa_d3e6, 0xe39b_1f70_da0c_ae0a]
    );
    assert_eq!(
        sha512su0(D64, N64),
        [0x6f90_7deb_1d5c_b34d, 0x7e7a_ef81_d7c5_0c17]
    );
    assert_eq!(
        sha512su1(D64, N64, M64),
        [0x4827_8961_4d6b_f085, 0xbe60_54a2_ec86_a592]
    );
}

#[test]
fn qemu_sha3_primitive_kats_cover_ternary_rotate_and_zero_rotate() {
    assert_eq!(
        as_u128(eor3(bytes(N64), bytes(M64), bytes(A64))),
        0xd1dc_0d94_9270_2d1c_3a54_b298_0d6b_852f
    );
    assert_eq!(
        as_u128(bcax(bytes(N64), bytes(M64), bytes(A64))),
        0x91dd_4d95_9071_2d11_1e1c_3e38_0f7a_0d78
    );
    assert_eq!(
        rax1(N64, M64),
        [0x2d5a_4bb4_e196_8668, 0xbb22_11cc_ffee_dc10]
    );
    assert_eq!(
        xar(N64, M64, 0).unwrap(),
        [0x1e3c_1e78_1e3c_1ef0, 0x11dd_dd99_99dd_dd11]
    );
    assert_eq!(
        xar(N64, M64, 13).unwrap(),
        [0xf780_f1e0_f3c0_f1e0, 0xe888_8eee_eccc_ceee]
    );
    assert_eq!(
        xar(N64, M64, 63).unwrap(),
        [0x3c78_3cf0_3c78_3de0, 0x23bb_bb33_33bb_ba22]
    );
    assert_eq!(
        xar(N64, M64, 64),
        Err(Aarch64CryptoOracleError::RotateOutOfRange(64))
    );
}

#[test]
fn qemu_sm3_kats_cover_index_selection_and_sequential_destination_updates() {
    assert_eq!(sm3ss1(N32, M32, A32), [0, 0, 0, 0x08f2_3068]);
    assert_eq!(
        sm3tt1a(D32, N32, M32, 0).unwrap(),
        [0x0123_4567, 0xa864_20ec, 0xfedc_ba98, 0xac9c_fd1e]
    );
    assert_eq!(
        sm3tt1b(D32, N32, M32, 1).unwrap(),
        [0x0123_4567, 0xa864_20ec, 0xfedc_ba98, 0x5501_1cfb]
    );
    assert_eq!(
        sm3tt2a(D32, N32, M32, 2).unwrap(),
        [0x0123_4567, 0x9083_b2a1, 0xfedc_ba98, 0x07da_94bc]
    );
    assert_eq!(
        sm3tt2b(D32, N32, M32, 3).unwrap(),
        [0x0123_4567, 0x9083_b2a1, 0xfedc_ba98, 0x6684_2f4b]
    );
    assert_eq!(
        sm3tt1a(D32, N32, M32, 4),
        Err(Aarch64CryptoOracleError::IndexedLaneOutOfRange(4))
    );
    assert_eq!(
        sm3partw1(D32, N32, M32),
        [0x0e3d_6879, 0xa4d3_e0f1, 0xabdc_abba, 0x869f_f135]
    );
    assert_eq!(
        sm3partw2(D32, N32, M32),
        [0x71ca_60bd, 0x9f24_ca53, 0xc518_906f, 0xd32c_795b]
    );
}

#[test]
fn qemu_sm4_instruction_kats_preserve_four_round_lane_order() {
    assert_eq!(
        sm4e(D32, N32),
        [0x0769_5f13, 0x7e5e_0553, 0x7c84_21fe, 0xe6d5_3c5a]
    );
    assert_eq!(
        sm4ekey(N32, M32),
        [0xfde1_56ad, 0x122f_4658, 0xdeee_3da6, 0x7a39_7da5]
    );
}

#[test]
fn sm4_instruction_oracles_compose_to_the_gbt_32907_example() {
    const FK: U32x4 = [0xa3b1_bac6, 0x56aa_3350, 0x677d_9197, 0xb270_22dc];
    const CK: [u32; 32] = [
        0x0007_0e15,
        0x1c23_2a31,
        0x383f_464d,
        0x545b_6269,
        0x7077_7e85,
        0x8c93_9aa1,
        0xa8af_b6bd,
        0xc4cb_d2d9,
        0xe0e7_eef5,
        0xfc03_0a11,
        0x181f_262d,
        0x343b_4249,
        0x5057_5e65,
        0x6c73_7a81,
        0x888f_969d,
        0xa4ab_b2b9,
        0xc0c7_ced5,
        0xdce3_eaf1,
        0xf8ff_060d,
        0x141b_2229,
        0x3037_3e45,
        0x4c53_5a61,
        0x686f_767d,
        0x848b_9299,
        0xa0a7_aeb5,
        0xbcc3_cad1,
        0xd8df_e6ed,
        0xf4fb_0209,
        0x1017_1e25,
        0x2c33_3a41,
        0x484f_565d,
        0x646b_7279,
    ];
    const KEY_AND_PLAINTEXT: U32x4 = [0x0123_4567, 0x89ab_cdef, 0xfedc_ba98, 0x7654_3210];

    let mut key_state = [
        KEY_AND_PLAINTEXT[0] ^ FK[0],
        KEY_AND_PLAINTEXT[1] ^ FK[1],
        KEY_AND_PLAINTEXT[2] ^ FK[2],
        KEY_AND_PLAINTEXT[3] ^ FK[3],
    ];
    let mut round_keys = [0; 32];
    for group in 0..8 {
        let base = group * 4;
        key_state = sm4ekey(
            key_state,
            [CK[base], CK[base + 1], CK[base + 2], CK[base + 3]],
        );
        round_keys[base..base + 4].copy_from_slice(&key_state);
    }
    assert_eq!(round_keys[0], 0xf121_86f9);
    assert_eq!(round_keys[31], 0x9124_a012);

    let mut state = KEY_AND_PLAINTEXT;
    for group in 0..8 {
        let base = group * 4;
        state = sm4e(
            state,
            [
                round_keys[base],
                round_keys[base + 1],
                round_keys[base + 2],
                round_keys[base + 3],
            ],
        );
    }

    // SM4's ciphertext transform reverses the final four sequential words.
    assert_eq!(
        [state[3], state[2], state[1], state[0]],
        [0x681e_df34, 0xd206_965e, 0x86b3_e94f, 0x536e_4246]
    );
}
