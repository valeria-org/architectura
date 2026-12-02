//! From lua-rs 7d7be24e1bedd8e940c0eb2ddc808510b2dd2b99; see LUA_RS_LICENSE.txt.
pub fn ldexp(mut x: f64, mut e: i32) -> f64 {
    // Same staging as musl's scalbn: keeps the final scale > 2^-1075 so that
    // results in the subnormal range are rounded exactly once.
    const P1023: f64 = f64::from_bits(0x7fe0_0000_0000_0000);
    const PM969: f64 = f64::from_bits(0x0360_0000_0000_0000); // 2^-1022 * 2^53
    if e > 1023 {
        x *= P1023;
        e -= 1023;
        if e > 1023 {
            x *= P1023;
            e -= 1023;
            if e > 1023 {
                e = 1023;
            }
        }
    } else if e < -1022 {
        x *= PM969;
        e += 1022 - 53;
        if e < -1022 {
            x *= PM969;
            e += 1022 - 53;
            if e < -1022 {
                e = -1022;
            }
        }
    }
    x * f64::from_bits(((0x3ff + e) as u64) << 52)
}
