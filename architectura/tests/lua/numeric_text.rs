#![cfg(feature = "lua-runtime")]
use architectura::lua::{
    flua::Version,
    runtime::{
        c_locale_luajit_dualnum_string_number as dualnum_scan, c_locale_string_number as scan,
    },
    FLOAT_TAG, INTEGER_TAG,
};
fn float(n: f64) -> u128 {
    FLOAT_TAG | u128::from(n.to_bits())
}
fn int(n: i64) -> u128 {
    INTEGER_TAG | u128::from(n as u64)
}
#[test]
fn luajit_dualnum_vm_scanner_preserves_integer_tags_and_negative_zero() {
    for v in [Version::LuaJit21, Version::LuaJit21BitOps] {
        for (source, expected) in [
            (b"12".as_slice(), Some(int(12))),
            (b"-2147483648", Some(int(i32::MIN.into()))),
            (b"2147483648", Some(float(2147483648.0))),
            (b"0x7fffffff", Some(int(i32::MAX.into()))),
            (b"0b101", Some(int(5))),
            (b"2.0", Some(int(2))),
            (b"2e0", Some(int(2))),
            (b"-0", Some(float(-0.0))),
            (b"-0.0", Some(float(-0.0))),
            (b"0.5", Some(float(0.5))),
            (b"bad", None),
        ] {
            assert_eq!(
                dualnum_scan(v, source).unwrap(),
                expected,
                "{v:?} {source:?}"
            );
        }
        assert_eq!(scan(v, b"2").unwrap(), Some(float(2.0)));
    }
}
#[test]
fn decimal_and_hexadecimal_roundtrips_cover_every_finite_binary64_exponent() {
    let mut count = 0;
    for row in include_str!("fixtures/numeric-scan.tsv")
        .lines()
        .filter(|r| !r.starts_with('#'))
    {
        let cells: Vec<_> = row.split('\t').collect();
        let bits = u64::from_str_radix(cells[0], 16).unwrap();
        for &v in Version::ALL {
            for text in &cells[1..] {
                assert_eq!(
                    scan(v, text.as_bytes()).unwrap(),
                    Some(FLOAT_TAG | u128::from(bits)),
                    "{v:?} {text}"
                );
            }
        }
        count += 1;
    }
    assert!(count > 4000);
}
#[test]
fn dialect_integer_overflow_wrapping_whitespace_and_nul_rules() {
    for &v in Version::ALL {
        let modern = matches!(v, Version::Lua53 | Version::Lua54);
        for (text, n) in [
            ("12", 12),
            ("-0", 0),
            ("-9223372036854775808", i64::MIN),
            ("9223372036854775807", i64::MAX),
            ("0xffffffffffffffff", -1),
            ("-0xffffffffffffffff", 1),
            ("0x10000000000000001", 1),
        ] {
            if modern {
                assert_eq!(scan(v, text.as_bytes()).unwrap(), Some(int(n)), "{text}");
            }
        }
        assert_eq!(
            scan(v, b"  \t\r\n\x0b\x0c+12 \x0b").unwrap(),
            Some(if modern { int(12) } else { float(12.0) })
        );
        assert_eq!(
            scan(v, b"12\0garbage").unwrap(),
            if v == Version::Lua51 {
                Some(float(12.0))
            } else {
                None
            }
        );
        for text in [
            "", " ", "+", "-", ".", "0x", "0x.p0", "1e", "1e+", "1.2.3", "12f", "1_000", "12 LL",
            "1e 2", "12\u{a0}",
        ] {
            assert_eq!(scan(v, text.as_bytes()).unwrap(), None, "{v:?} {text}");
        }
        assert_eq!(
            scan(v, b"0b101").unwrap(),
            if v.is_luajit() {
                Some(float(5.0))
            } else {
                None
            }
        );
        assert_eq!(scan(v, b"-0.0").unwrap(), Some(float(-0.0)));
        assert_eq!(
            scan(v, b"9223372036854775808").unwrap(),
            Some(float(9223372036854775808.0))
        );
        assert_eq!(
            scan(v, b"1e9999999").unwrap(),
            if v.is_luajit() {
                None
            } else {
                Some(float(f64::INFINITY))
            }
        );
        assert_eq!(
            scan(v, b"-1e-9999999").unwrap(),
            if v.is_luajit() {
                None
            } else {
                Some(float(-0.0))
            }
        );
    }
}
#[test]
fn nonfinite_syntax_and_rounding_edges_follow_the_selected_profile() {
    for &v in Version::ALL {
        let nonfinite = v == Version::Lua51 || v.is_luajit();
        for text in ["inf", "+INF", "infinity", "-Infinity"] {
            let n = if text.starts_with('-') {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            assert_eq!(
                scan(v, text.as_bytes()).unwrap(),
                nonfinite.then_some(float(n))
            );
        }
        for text in ["nan", "-NaN"] {
            let result = scan(v, text.as_bytes()).unwrap();
            assert_eq!(result.is_some(), nonfinite);
            if let Some(n) = result {
                assert!(f64::from_bits(n as u64).is_nan());
            }
        }
        assert_eq!(
            scan(v, b"nan(payload)").unwrap().is_some(),
            v == Version::Lua51
        );
        for (text, bits) in [
            ("0x1.00000000000008p0", 0x3ff0000000000000u64),
            ("0x1.000000000000080001p0", 0x3ff0000000000001),
            ("0x0.00000000000008p-1022", 0),
            ("0x0.00000000000008001p-1022", 1),
            ("0x1.fffffffffffff8p1023", 0x7ff0000000000000),
        ] {
            assert_eq!(
                scan(v, text.as_bytes()).unwrap(),
                Some(FLOAT_TAG | u128::from(bits)),
                "{v:?} {text}"
            );
        }
        let long = format!("1.{}1", "0".repeat(10000));
        assert_eq!(scan(v, long.as_bytes()).unwrap(), Some(float(1.0)));
    }
}
