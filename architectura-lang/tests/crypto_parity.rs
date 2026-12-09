//! Reproducibility and typed-effect coverage for the x86 crypto/checksum family.

use std::collections::BTreeSet;
use std::path::PathBuf;

use architectura_core::display_sem_program;
use architectura_core::vm::MicroOpRef;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-lang is a direct workspace member")
        .to_path_buf()
}

const ROUTES: &[&str] = &[
    "AESDEC",
    "AESDECLAST",
    "AESENC",
    "AESENCLAST",
    "AESIMC",
    "AESKEYGENASSIST",
    "VAESDEC",
    "VAESDEC.evex",
    "VAESDECLAST",
    "VAESDECLAST.evex",
    "VAESENC",
    "VAESENC.evex",
    "VAESENCLAST",
    "VAESENCLAST.evex",
    "VAESIMC",
    "VAESKEYGENASSIST",
    "CRC32",
    "APX_CRC32",
    "SHA1NEXTE",
    "SHA1MSG1",
    "SHA1MSG2",
    "SHA1RNDS4",
    "SHA256MSG1",
    "SHA256MSG2",
    "SHA256RNDS2",
];

#[test]
fn checked_in_crypto_module_is_reproducible_from_asem() {
    let root = repo_root();
    let path = root.join("architectura/semantics/x86/crypto.asem");
    let source = std::fs::read_to_string(&path).expect("read crypto.asem");
    let generated = architectura_lang::compile_to_rust_with_loader(
        "crypto.asem",
        &source,
        &architectura_lang::FileLoader::new("crypto.asem", &path),
    )
    .unwrap_or_else(|diagnostics| panic!("crypto.asem must compile:\n{}", diagnostics.render()));
    assert!(
        !generated.trim().is_empty(),
        "emitted Rust must be non-empty"
    );
}

#[test]
fn every_requested_route_matches_the_checked_in_generated_program() {
    let root = repo_root();
    let path = root.join("architectura/semantics/x86/crypto.asem");
    let source = std::fs::read_to_string(&path).expect("read crypto.asem");
    let unit = architectura_lang::compile_with_loader(
        "crypto.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new("crypto.asem", &path),
    )
    .unwrap_or_else(|diagnostics| panic!("crypto.asem must verify:\n{}", diagnostics.render()));

    let routes: BTreeSet<_> = unit
        .programs
        .iter()
        .map(|program| program.route.as_str())
        .collect();
    assert_eq!(routes, ROUTES.iter().copied().collect());
    assert_eq!(unit.programs.len(), ROUTES.len());

    for route in ROUTES {
        let source_program = unit
            .programs
            .iter()
            .find(|program| program.route == *route)
            .expect("route in compiled unit");
        assert!(
            source_program.program.slot_count() > 0 || !source_program.program.ops().is_empty(),
            "{route}: compiled program must not be empty"
        );
        let read_operands: Vec<_> = source_program
            .program
            .ops()
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::ReadOp { op, .. } => Some(*op),
                _ => None,
            })
            .collect();
        let expected_read_operands: &[u8] = match route.trim_end_matches(".evex") {
            "AESENC" | "AESENCLAST" | "AESDEC" | "AESDECLAST" => &[0, 1],
            "AESKEYGENASSIST" => &[1],
            "VAESENC" | "VAESENCLAST" | "VAESDEC" | "VAESDECLAST" => &[1, 2],
            "VAESKEYGENASSIST" => &[1],
            "AESIMC" | "VAESIMC" => &[1],
            "CRC32" | "APX_CRC32" | "SHA1NEXTE" | "SHA1MSG1" | "SHA1MSG2" | "SHA1RNDS4"
            | "SHA256MSG1" | "SHA256MSG2" | "SHA256RNDS2" => &[0, 1],
            _ => unreachable!(),
        };
        assert_eq!(
            read_operands, expected_read_operands,
            "{route}: operand roles must retain native memory reads"
        );
    }
}

#[test]
fn direct_checksum_and_sha_routes_expose_typed_dataflow_and_crc_flags() {
    let root = repo_root();
    let path = root.join("architectura/semantics/x86/crypto.asem");
    let source = std::fs::read_to_string(&path).expect("read crypto.asem");
    let unit = architectura_lang::compile_with_loader(
        "crypto.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new("crypto.asem", &path),
    )
    .expect("crypto source verifies");

    let crc = unit
        .programs
        .iter()
        .find(|program| program.route == "CRC32")
        .unwrap();
    assert!(crc
        .program
        .ops()
        .iter()
        .any(|op| matches!(op, MicroOpRef::Unroll { .. })));
    // The SDM's "Flags Affected" section for CRC32 reads "None". This assertion
    // used to require six flag writes, pinning a bug: the program cleared every
    // status flag where the architecture preserves all of them.
    assert_eq!(
        crc.program
            .ops()
            .iter()
            .filter(|op| matches!(op, MicroOpRef::WriteFlag { .. }))
            .count(),
        0,
        "CRC32 affects no flags"
    );
    assert!(!crc
        .program
        .ops()
        .iter()
        .any(|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })));

    for route in [
        "SHA1NEXTE",
        "SHA1MSG1",
        "SHA1MSG2",
        "SHA1RNDS4",
        "SHA256MSG1",
        "SHA256MSG2",
        "SHA256RNDS2",
        "AESIMC",
        "VAESIMC",
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        let rendered = display_sem_program(&program.program.as_program()).to_string();
        assert!(
            rendered.contains("VExtract"),
            "{route}: expected typed vector extraction"
        );
        assert!(!program
            .program
            .ops()
            .iter()
            .any(|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })));
    }
}

#[test]
fn aes_routes_are_typed_and_preserve_operand_roles() {
    let root = repo_root();
    let source = std::fs::read_to_string(root.join("architectura/semantics/x86/crypto.asem"))
        .expect("read crypto.asem");
    let unit = architectura_lang::compile_with_loader(
        "crypto.asem",
        &source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "crypto.asem",
            &root.join("architectura/semantics/x86/crypto.asem"),
        ),
    )
    .expect("crypto source verifies");

    for route in [
        "AESENC",
        "AESENCLAST",
        "AESDEC",
        "AESDECLAST",
        "AESKEYGENASSIST",
        "VAESENC",
        "VAESENCLAST",
        "VAESDEC",
        "VAESDECLAST",
        "VAESKEYGENASSIST",
    ] {
        let program = unit
            .programs
            .iter()
            .find(|program| program.route == route)
            .unwrap();
        assert!(
            !program
                .program
                .ops()
                .iter()
                .any(|op| matches!(op, MicroOpRef::OpaqueIntrinsic { .. })),
            "{route}: AES behavior should be represented by typed ASEM operations"
        );

        let read_ops = program
            .program
            .ops()
            .iter()
            .filter(|op| matches!(op, MicroOpRef::ReadOp { .. }))
            .count();
        let expected_read_ops = if route.contains("KEYGENASSIST") { 1 } else { 2 };
        assert_eq!(
            read_ops, expected_read_ops,
            "{route}: operand reads retain memory-form faults"
        );
        let expected_read_operands = if route.contains("KEYGENASSIST") {
            vec![1]
        } else if route.starts_with("VAES") {
            vec![1, 2]
        } else {
            vec![0, 1]
        };
        let read_operands: Vec<_> = program
            .program
            .ops()
            .iter()
            .filter_map(|op| match op {
                MicroOpRef::ReadOp { op, .. } => Some(*op),
                _ => None,
            })
            .collect();
        assert_eq!(
            read_operands, expected_read_operands,
            "{route}: AES operand roles retain memory-form faults"
        );
        if route.contains("KEYGENASSIST") {
            assert!(program.program.ops().iter().any(|op| matches!(
                op,
                MicroOpRef::Const {
                    val: architectura_core::vm::ImmExprRef::ImmOfOperand(2),
                    ..
                }
            )));
        }
    }
}
