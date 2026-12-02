//! `.asemc` packages round-trip through the canonical `archsem-core` loader.
//!
//! A compiled unit is packaged, encoded to text, decoded, and every program is
//! re-admitted through the same bounded, self-identifying trust boundary that
//! `archsem-core` uses for standalone JSON/RON artifacts.

use architectura_core::limits::ResourceLimits;
use architectura_lang::package::{self, ASEMC_FORMAT, ASEMC_VERSION};

const SOURCE: &str = r#"
language asem 1.0;
module x86.opmask;

template binary_to_dest<Op: binop>(w: width) {
    let lhs    = read operand 1 : bits<w>;
    let rhs    = read operand 2 : bits<w>;
    let result = binop Op(lhs, rhs) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

template unary_to_dest<Op: unop>(w: width) {
    let src    = read operand 1 : bits<w>;
    let result = unop Op(src) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

program KANDB route "KANDB" = binary_to_dest<and>(8);
program KNOTB route "KNOTB" = unary_to_dest<not>(8);

form KANDB_K8_K8_K8 for KANDB {
    decoder "Kandb_kr_km_kr";
    family evex;
    modes(64);
    features(AVX512F);
    lowering alu_and;
    operand 0 write reg mask : bits<8> parent bits<64> preserve;
    operand 1 read reg mask : bits<8>;
    operand 2 read reg mask : bits<8>;
}
"#;

#[test]
fn package_round_trips_and_reverifies() {
    let unit = architectura_lang::compile("opmask.asem", SOURCE).expect("compiles");

    let built = package::build_package(&unit);
    assert_eq!(built.format, ASEMC_FORMAT);
    assert_eq!(built.version, ASEMC_VERSION);
    assert_eq!(built.module, "x86.opmask");
    assert_eq!(built.dialect, "asem");
    assert_eq!(built.language_version, "1.0");
    assert_eq!(built.programs.len(), 2);
    assert_eq!(built.forms.len(), 1);

    let text = package::encode(&built);

    // Decoding validates only the container framing.
    let decoded = package::decode(&text).expect("decodes");
    assert_eq!(decoded.programs[0].symbol, "KANDB");
    assert_eq!(decoded.programs[0].route, "KANDB");
    assert_eq!(decoded.programs[1].symbol, "KNOTB");
    assert_eq!(decoded.forms[0].descriptor.decoder, "Kandb_kr_km_kr");
    assert_eq!(
        decoded
            .forms_for_decoder("Kandb_kr_km_kr")
            .next()
            .expect("decoder form")
            .semantic,
        "KANDB"
    );
    assert_eq!(decoded.forms_for_semantic("KANDB").count(), 1);

    // Loading re-verifies every program through the canonical trust boundary.
    let loaded = package::load_package(&text, &ResourceLimits::STANDARD).expect("loads + verifies");
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].symbol, "KANDB");
    assert_eq!(loaded[1].symbol, "KNOTB");
}

#[test]
fn owned_program_matches_the_compiled_ops() {
    let unit = architectura_lang::compile("opmask.asem", SOURCE).expect("compiles");
    let built = package::build_package(&unit);

    // The owned mirror preserves slot count and op count exactly.
    let kandb = &unit.programs[0];
    assert_eq!(
        built.programs[0].program.n_slots,
        kandb.program.slot_count()
    );
    assert_eq!(
        built.programs[0].program.ops.len(),
        kandb.program.ops().len()
    );
}

#[test]
fn foreign_format_tag_is_rejected() {
    let error = package::decode(r#"{"format":"not-asemc","version":1,"module":"m","dialect":"asem","language_version":"1.0","programs":[]}"#)
        .expect_err("wrong format must fail");
    assert!(
        matches!(error, package::PackageError::WrongFormat(_)),
        "{error}"
    );
}

#[test]
fn newer_container_version_is_rejected() {
    let future = ASEMC_VERSION + 1;
    let text = format!(
        r#"{{"format":"{ASEMC_FORMAT}","version":{future},"module":"m","dialect":"asem","language_version":"1.0","programs":[]}}"#
    );
    let error = package::decode(&text).expect_err("future version must fail");
    assert!(
        matches!(error, package::PackageError::UnsupportedVersion(v) if v == future),
        "{error}"
    );
}
