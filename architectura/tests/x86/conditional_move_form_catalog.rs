//! The integer `CMOVcc` machine-form catalog, crosswalked against iced.
//!
//! The semantic program answers what `CMOVcc` does; these forms answer which
//! encodings may realize it. All three halves are checked here:
//!
//!  * against an explicit contract table, so a silent edit fails — in particular
//!    the read-modify-write destination (an untaken `CMOVcc` reproduces the
//!    prior value) and the 32-bit destinations' zero-extension into their 64-bit
//!    parent, which clears bits 63:32 on both paths and which the `archsem-ref`
//!    execution test cannot observe, its environment having no subregister
//!    aliasing;
//!  * against iced's own opcode metadata, so a form cannot admit an execution
//!    mode the decoder will not produce, claim the wrong encoding family, or
//!    describe operands the encoding does not have;
//!  * for completeness, by enumerating iced's `Code` inventory rather than a
//!    hand-written list, so a `CMOVcc` encoding with no form is a failure
//!    instead of a silent gap.
//!
//! One semantic row serves all sixteen conditions, so the contract below is one
//! row per operand size crossed with the condition table, rather than
//! forty-eight near-identical structs.

use architectura_core::{
    FormOperandAccess, FormOperandKind, FormRegisterClass, FormRegisterWriteExtension,
    FormValueExtension,
};
use iced_x86::{Code, EncodingKind, Mnemonic, OpCodeOperandKind};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_conditional_move {
    include!(concat!(
        env!("OUT_DIR"),
        "/x86/conditional_move_programs.rs"
    ));
}

/// The sixteen conditions, as the suffix Architectura spells them and the
/// suffix iced spells them.
const CONDITIONS: &[(&str, &str)] = &[
    ("O", "o"),
    ("NO", "no"),
    ("B", "b"),
    ("AE", "ae"),
    ("E", "e"),
    ("NE", "ne"),
    ("BE", "be"),
    ("A", "a"),
    ("S", "s"),
    ("NS", "ns"),
    ("P", "p"),
    ("NP", "np"),
    ("L", "l"),
    ("GE", "ge"),
    ("LE", "le"),
    ("G", "g"),
];

/// The per-operand-size contract every condition's form must satisfy.
struct SizeContract {
    bits: u16,
    modes: &'static [u16],
    /// `Some((parent, zero_extend))` when the encoded destination is a slice of
    /// a wider architectural register.
    destination_parent: Option<(u16, FormRegisterWriteExtension)>,
    destination_kind: OpCodeOperandKind,
    source_kind: OpCodeOperandKind,
}

const SIZES: &[SizeContract] = &[
    SizeContract {
        bits: 16,
        modes: &[16, 32, 64],
        destination_parent: Some((64, FormRegisterWriteExtension::Preserve)),
        destination_kind: OpCodeOperandKind::r16_reg,
        source_kind: OpCodeOperandKind::r16_or_mem,
    },
    SizeContract {
        bits: 32,
        modes: &[16, 32, 64],
        destination_parent: Some((64, FormRegisterWriteExtension::ZeroExtend)),
        destination_kind: OpCodeOperandKind::r32_reg,
        source_kind: OpCodeOperandKind::r32_or_mem,
    },
    SizeContract {
        bits: 64,
        modes: &[64],
        destination_parent: None,
        destination_kind: OpCodeOperandKind::r64_reg,
        source_kind: OpCodeOperandKind::r64_or_mem,
    },
];

/// `(architectura form name, iced decoder name, size contract)` for all
/// forty-eight encodings.
fn expected() -> Vec<(String, String, &'static SizeContract)> {
    let mut rows = Vec::new();
    for (upper, lower) in CONDITIONS {
        for size in SIZES {
            let bits = size.bits;
            rows.push((
                format!("CMOV{upper}_R{bits}_RM{bits}"),
                format!("Cmov{lower}_r{bits}_rm{bits}"),
                size,
            ));
        }
    }
    rows
}

fn code_of(decoder: &str) -> Code {
    Code::values()
        .find(|code| format!("{code:?}") == decoder)
        .unwrap_or_else(|| panic!("{decoder} is not an iced Code"))
}

/// iced's execution-mode support for one encoding.
fn supported_modes(code: Code) -> Vec<u16> {
    let opcode = code.op_code();
    [
        (16, opcode.mode16()),
        (32, opcode.mode32()),
        (64, opcode.mode64()),
    ]
    .into_iter()
    .filter_map(|(bits, supported)| supported.then_some(bits))
    .collect()
}

#[test]
fn every_form_matches_its_declared_contract() {
    for (name, decoder, size) in expected() {
        let form = generated_conditional_move::form_for_decoder(&decoder)
            .unwrap_or_else(|| panic!("{decoder}: no form in the generated catalog"));

        form.validate()
            .unwrap_or_else(|error| panic!("{decoder}: form does not validate: {error:?}"));

        assert_eq!(form.name, name, "{decoder}: form name");
        assert_eq!(
            form.semantic, "CMOVCC",
            "{decoder}: all conditions share one semantic row"
        );
        assert_eq!(form.family, "legacy", "{decoder}: encoding family");
        assert_eq!(form.modes, size.modes, "{decoder}: admitted modes");
        assert_eq!(form.features, &["cmov"], "{decoder}: features");
        assert_eq!(
            form.lowering,
            Some("conditional_move"),
            "{decoder}: lowering intent"
        );
        assert_eq!(form.operands.len(), 2, "{decoder}: operand count");

        let destination = &form.operands[0];
        assert_eq!(
            destination.kind,
            FormOperandKind::Register,
            "{decoder}: the destination is never memory"
        );
        assert_eq!(
            destination.register_class,
            FormRegisterClass::GeneralPurpose,
            "{decoder}: destination class"
        );
        assert_eq!(
            destination.access,
            FormOperandAccess::ReadWrite,
            "{decoder}: an untaken CMOVcc reproduces the destination, so it is read too"
        );
        assert_eq!(destination.bits, size.bits, "{decoder}: destination width");
        assert_eq!(
            destination.value_extension,
            FormValueExtension::Identity,
            "{decoder}: the destination is not a converted encoded input"
        );
        match (destination.register_write, size.destination_parent) {
            (Some(write), Some((parent_bits, extension))) => {
                assert_eq!(
                    write.parent_bits, parent_bits,
                    "{decoder}: destination parent width"
                );
                assert_eq!(
                    write.extension, extension,
                    "{decoder}: destination parent write contract"
                );
            }
            (None, None) => {}
            (found, wanted) => {
                panic!("{decoder}: parent write contract {found:?}, wanted {wanted:?}")
            }
        }

        let source = &form.operands[1];
        assert_eq!(
            source.kind,
            FormOperandKind::RegisterOrMemory,
            "{decoder}: the source has a memory form"
        );
        assert_eq!(
            source.register_class,
            FormRegisterClass::GeneralPurpose,
            "{decoder}: source class"
        );
        assert_eq!(
            source.access,
            FormOperandAccess::Read,
            "{decoder}: source access"
        );
        assert_eq!(source.bits, size.bits, "{decoder}: source width");
        assert_eq!(
            source.register_write, None,
            "{decoder}: the source is not written"
        );
    }
}

#[test]
fn no_form_admits_a_mode_or_operand_shape_the_decoder_cannot_produce() {
    for (_, decoder, size) in expected() {
        let code = code_of(&decoder);
        let form = generated_conditional_move::form_for_decoder(&decoder)
            .unwrap_or_else(|| panic!("{decoder}: no form in the generated catalog"));

        // A declared mode the decoder rejects would admit an encoding that can
        // never be decoded. The converse is allowed: the catalog may scope a
        // form more narrowly than iced's decode support.
        let decodable = supported_modes(code);
        for mode in form.modes {
            assert!(
                decodable.contains(mode),
                "{decoder}: form admits {mode}-bit mode, which iced does not decode ({decodable:?})"
            );
        }

        let opcode = code.op_code();
        let family = match opcode.encoding() {
            EncodingKind::Legacy => "legacy",
            EncodingKind::VEX => "vex",
            EncodingKind::EVEX => "evex",
            EncodingKind::XOP => "xop",
            EncodingKind::D3NOW => "3dnow",
            EncodingKind::MVEX => "mvex",
            other => panic!("{decoder}: iced grew encoding kind {other:?}"),
        };
        assert_eq!(
            form.family, family,
            "{decoder}: declared family disagrees with iced"
        );

        assert_eq!(
            opcode.op_count() as usize,
            form.operands.len(),
            "{decoder}: operand count disagrees with iced"
        );
        assert_eq!(
            opcode.op_kind(0),
            size.destination_kind,
            "{decoder}: destination operand kind disagrees with iced"
        );
        assert_eq!(
            opcode.op_kind(1),
            size.source_kind,
            "{decoder}: source operand kind disagrees with iced"
        );
    }
}

#[test]
fn declared_features_match_the_decoder_cpuid_requirements() {
    for (_, decoder, _) in expected() {
        let form = generated_conditional_move::form_for_decoder(&decoder)
            .unwrap_or_else(|| panic!("{decoder}: no form in the generated catalog"));
        let cpuid: Vec<String> = code_of(&decoder)
            .cpuid_features()
            .iter()
            .map(|feature| format!("{feature:?}").to_ascii_lowercase())
            .collect();
        let declared: Vec<String> = form.features.iter().map(|f| (*f).to_owned()).collect();
        assert_eq!(
            declared, cpuid,
            "{decoder}: declared features must be iced's CPUID set, lowercased"
        );
    }
}

#[test]
fn the_catalog_covers_every_conditional_move_encoding_iced_can_decode() {
    const CONDITIONAL_MOVES: &[Mnemonic] = &[
        Mnemonic::Cmovo,
        Mnemonic::Cmovno,
        Mnemonic::Cmovb,
        Mnemonic::Cmovae,
        Mnemonic::Cmove,
        Mnemonic::Cmovne,
        Mnemonic::Cmovbe,
        Mnemonic::Cmova,
        Mnemonic::Cmovs,
        Mnemonic::Cmovns,
        Mnemonic::Cmovp,
        Mnemonic::Cmovnp,
        Mnemonic::Cmovl,
        Mnemonic::Cmovge,
        Mnemonic::Cmovle,
        Mnemonic::Cmovg,
    ];

    // The mnemonic list is itself enumerated from iced, so a seventeenth
    // condition would fail here rather than escape the sweep below.
    let named: Vec<String> = Code::values()
        .map(|code| format!("{code:?}"))
        .filter(|name| name.starts_with("Cmov"))
        .collect();
    let covered_by_mnemonic: Vec<String> = Code::values()
        .filter(|code| CONDITIONAL_MOVES.contains(&code.mnemonic()))
        .map(|code| format!("{code:?}"))
        .collect();
    assert_eq!(
        named, covered_by_mnemonic,
        "iced's `Cmov*` inventory is not exactly the sixteen listed mnemonics"
    );

    let missing: Vec<&String> = covered_by_mnemonic
        .iter()
        .filter(|decoder| generated_conditional_move::form_for_decoder(decoder).is_none())
        .collect();
    assert!(
        missing.is_empty(),
        "conditional-move encodings with no form: {missing:?}"
    );
}

#[test]
fn the_conditional_move_route_owns_exactly_its_own_forms() {
    assert_eq!(
        generated_conditional_move::forms_for_semantic("CMOVCC").count(),
        48,
        "sixteen conditions at three operand sizes"
    );
    assert!(
        generated_conditional_move::program_for("CMOVcc").is_some(),
        "the forms must name a routed program in the same unit"
    );
    let names: Vec<String> = expected().into_iter().map(|(name, _, _)| name).collect();
    for form in generated_conditional_move::forms_for_semantic("CMOVCC") {
        assert!(
            names.iter().any(|name| name == form.name),
            "unexpected form {}",
            form.name
        );
    }
}
