//! The `PMOVMSKB`/`VPMOVMSKB` machine-form catalog, crosswalked against iced.
//!
//! The semantic program answers what the instruction does; these forms answer
//! which encodings may realize it. Both halves are checked here:
//!
//!  * against an explicit expectation table, so a silent contract edit fails —
//!    in particular the 32-bit destinations' zero-extension into their 64-bit
//!    parent, which the `archsem-ref` execution test cannot observe because its
//!    environment has no subregister aliasing;
//!  * against iced's own opcode metadata, so a form cannot admit an execution
//!    mode the decoder will not produce, claim the wrong encoding family, or
//!    describe operands the encoding does not have.
//!
//! The completeness test is the reason this file exists: it enumerates iced's
//! `Code` inventory rather than a hand-written list, so a `PMOVMSKB` encoding
//! with no form — or realized by more than one form across the owning units —
//! is a failure instead of a silent gap.
//!
//! Ownership is split across two units. The XMM/YMM sources are `PMOVMSKB` and
//! `VPMOVMSKB` in `lane_gpr_insert.asem`, beside the other sign-mask-to-GPR
//! programs. The MMX sources are `PMOVMSKB_MMX` (route `PMOVMSKB.mmx`) in
//! `mmx.asem`, because an MMX source is the low 64 bits of an x87 register and
//! every MMX instruction also moves the x87 unit into MMX state (tag word all
//! valid, `TOP` zero), which those forms declare as implicit writes.

use architectura_core::{
    FormDescriptorRef, FormImplicitOperandKind, FormOperandAccess, FormOperandKind,
    FormRegisterClass, FormRegisterWriteExtension, FormValueExtension,
};
use iced_x86::{Code, EncodingKind, Mnemonic, OpCodeOperandKind};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_lane_gpr_insert {
    include!(concat!(env!("OUT_DIR"), "/x86/lane_gpr_insert_programs.rs"));
}

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod generated_mmx {
    include!(concat!(env!("OUT_DIR"), "/x86/mmx_programs.rs"));
}

/// A generated unit that owns byte-mask forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unit {
    LaneGprInsert,
    Mmx,
}

type ImplicitRegister = (&'static str, FormRegisterClass, FormOperandAccess, u16);

impl Unit {
    const ALL: [Unit; 2] = [Unit::LaneGprInsert, Unit::Mmx];

    fn forms_for_decoder(self, decoder: &str) -> Vec<&'static FormDescriptorRef<'static>> {
        match self {
            Unit::LaneGprInsert => generated_lane_gpr_insert::forms_for_decoder(decoder).collect(),
            Unit::Mmx => generated_mmx::forms_for_decoder(decoder).collect(),
        }
    }

    fn forms_for_semantic(self, semantic: &str) -> Vec<&'static FormDescriptorRef<'static>> {
        match self {
            Unit::LaneGprInsert => {
                generated_lane_gpr_insert::forms_for_semantic(semantic).collect()
            }
            Unit::Mmx => generated_mmx::forms_for_semantic(semantic).collect(),
        }
    }

    fn has_program(self, route: &str) -> bool {
        match self {
            Unit::LaneGprInsert => generated_lane_gpr_insert::program_for(route).is_some(),
            Unit::Mmx => generated_mmx::program_for(route).is_some(),
        }
    }

    fn implicit_operands(self, form: &str) -> Vec<ImplicitRegister> {
        let extensions = match self {
            Unit::LaneGprInsert => generated_lane_gpr_insert::form_extensions_for(form),
            Unit::Mmx => generated_mmx::form_extensions_for(form),
        };
        extensions
            .map(|extensions| {
                extensions
                    .implicit_operands
                    .iter()
                    .map(|operand| {
                        assert_eq!(
                            operand.kind,
                            FormImplicitOperandKind::Register,
                            "{form}: implicit {} kind",
                            operand.name
                        );
                        let bits = operand
                            .bits
                            .unwrap_or_else(|| panic!("{form}: implicit {} width", operand.name));
                        (operand.name, operand.register_class, operand.access, bits)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// The single form realizing `decoder`, and the unit that owns it. Panics when
/// no unit has a form or the encoding is claimed more than once.
fn catalog_form(decoder: &str) -> (Unit, &'static FormDescriptorRef<'static>) {
    let owners: Vec<(Unit, &'static FormDescriptorRef<'static>)> = Unit::ALL
        .into_iter()
        .flat_map(|unit| {
            unit.forms_for_decoder(decoder)
                .into_iter()
                .map(move |form| (unit, form))
        })
        .collect();
    match owners.as_slice() {
        [owner] => *owner,
        [] => panic!("{decoder}: no form in the generated catalog"),
        many => panic!(
            "{decoder}: claimed by several forms: {:?}",
            many.iter()
                .map(|(unit, form)| (unit, form.name))
                .collect::<Vec<_>>()
        ),
    }
}

/// One expected form, spelled out rather than derived from the catalog.
struct ExpectedForm {
    name: &'static str,
    semantic: &'static str,
    code: Code,
    family: &'static str,
    modes: &'static [u16],
    features: &'static [&'static str],
    destination_bits: u16,
    /// `Some(parent)` when the encoded destination is a slice of a wider
    /// architectural register that the write zero-extends.
    destination_parent_bits: Option<u16>,
    source_class: FormRegisterClass,
    source_bits: u16,
}

impl ExpectedForm {
    /// MMX sources are owned by the MMX unit; vector sources by the
    /// sign-mask-to-GPR unit.
    fn owner(&self) -> Unit {
        match self.source_class {
            FormRegisterClass::Multimedia => Unit::Mmx,
            _ => Unit::LaneGprInsert,
        }
    }
}

const EXPECTED: &[ExpectedForm] = &[
    ExpectedForm {
        name: "PMOVMSKB_R32_MM",
        semantic: "PMOVMSKB_MMX",
        code: Code::Pmovmskb_r32_mm,
        family: "legacy",
        modes: &[16, 32, 64],
        features: &["sse"],
        destination_bits: 32,
        destination_parent_bits: Some(64),
        source_class: FormRegisterClass::Multimedia,
        source_bits: 64,
    },
    ExpectedForm {
        name: "PMOVMSKB_R64_MM",
        semantic: "PMOVMSKB_MMX",
        code: Code::Pmovmskb_r64_mm,
        family: "legacy",
        modes: &[64],
        features: &["sse"],
        destination_bits: 64,
        destination_parent_bits: None,
        source_class: FormRegisterClass::Multimedia,
        source_bits: 64,
    },
    ExpectedForm {
        name: "PMOVMSKB_R32_XMM",
        semantic: "PMOVMSKB",
        code: Code::Pmovmskb_r32_xmm,
        family: "legacy",
        modes: &[16, 32, 64],
        features: &["sse2"],
        destination_bits: 32,
        destination_parent_bits: Some(64),
        source_class: FormRegisterClass::Vector,
        source_bits: 128,
    },
    ExpectedForm {
        name: "PMOVMSKB_R64_XMM",
        semantic: "PMOVMSKB",
        code: Code::Pmovmskb_r64_xmm,
        family: "legacy",
        modes: &[64],
        features: &["sse2"],
        destination_bits: 64,
        destination_parent_bits: None,
        source_class: FormRegisterClass::Vector,
        source_bits: 128,
    },
    ExpectedForm {
        name: "VPMOVMSKB_R32_XMM",
        semantic: "VPMOVMSKB",
        code: Code::VEX_Vpmovmskb_r32_xmm,
        family: "vex",
        modes: &[32, 64],
        features: &["avx"],
        destination_bits: 32,
        destination_parent_bits: Some(64),
        source_class: FormRegisterClass::Vector,
        source_bits: 128,
    },
    ExpectedForm {
        name: "VPMOVMSKB_R64_XMM",
        semantic: "VPMOVMSKB",
        code: Code::VEX_Vpmovmskb_r64_xmm,
        family: "vex",
        modes: &[64],
        features: &["avx"],
        destination_bits: 64,
        destination_parent_bits: None,
        source_class: FormRegisterClass::Vector,
        source_bits: 128,
    },
    ExpectedForm {
        name: "VPMOVMSKB_R32_YMM",
        semantic: "VPMOVMSKB",
        code: Code::VEX_Vpmovmskb_r32_ymm,
        family: "vex",
        modes: &[32, 64],
        // The 256-bit byte mask is AVX2, not AVX: only the XMM width shipped
        // with the original VEX encoding of this instruction.
        features: &["avx2"],
        destination_bits: 32,
        destination_parent_bits: Some(64),
        source_class: FormRegisterClass::Vector,
        source_bits: 256,
    },
    ExpectedForm {
        name: "VPMOVMSKB_R64_YMM",
        semantic: "VPMOVMSKB",
        code: Code::VEX_Vpmovmskb_r64_ymm,
        family: "vex",
        modes: &[64],
        features: &["avx2"],
        destination_bits: 64,
        destination_parent_bits: None,
        source_class: FormRegisterClass::Vector,
        source_bits: 256,
    },
];

fn decoder_name(code: Code) -> String {
    format!("{code:?}")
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
fn every_expected_form_matches_its_declared_contract() {
    use FormOperandAccess::{Read, ReadWrite, Write};
    use FormRegisterClass::{System, X87};

    for expected in EXPECTED {
        let decoder = decoder_name(expected.code);
        let (unit, form) = catalog_form(&decoder);
        assert_eq!(unit, expected.owner(), "{decoder}: owning unit");

        form.validate()
            .unwrap_or_else(|error| panic!("{decoder}: form does not validate: {error:?}"));

        let implicit: &[ImplicitRegister] = match (unit, expected.family) {
            // MMX checks device state and declares the x87 state used for
            // exception checking and switching into MMX mode.
            (Unit::Mmx, "legacy") => &[
                ("CR0", System, Read, 64),
                ("FPCW", X87, Read, 16),
                ("FPSW", X87, ReadWrite, 16),
                ("FPTW", X87, Write, 16),
                ("X87_TOP", X87, Write, 3),
            ],
            (Unit::LaneGprInsert, "legacy") => {
                &[("CR0", System, Read, 64), ("CR4", System, Read, 64)]
            }
            (Unit::LaneGprInsert, "vex") => &[
                ("CR0", System, Read, 64),
                ("CR4", System, Read, 64),
                ("XCR0", System, Read, 64),
                ("RFLAGS_CONTROL", System, Read, 64),
            ],
            _ => panic!(
                "{decoder}: unsupported move-mask family {}",
                expected.family
            ),
        };
        assert_eq!(
            unit.implicit_operands(form.name),
            implicit,
            "{decoder}: implicit register contract"
        );

        assert_eq!(form.name, expected.name, "{decoder}: form name");
        assert_eq!(
            form.semantic, expected.semantic,
            "{decoder}: routed program"
        );
        assert_eq!(form.family, expected.family, "{decoder}: encoding family");
        assert_eq!(form.modes, expected.modes, "{decoder}: admitted modes");
        assert_eq!(form.features, expected.features, "{decoder}: features");
        assert_eq!(
            form.lowering,
            Some("move_mask"),
            "{decoder}: lowering intent"
        );
        assert_eq!(form.operands.len(), 2, "{decoder}: operand count");

        let destination = &form.operands[0];
        assert_eq!(
            destination.kind,
            FormOperandKind::Register,
            "{decoder}: destination kind"
        );
        assert_eq!(
            destination.register_class,
            FormRegisterClass::GeneralPurpose,
            "{decoder}: destination class"
        );
        assert_eq!(
            destination.access,
            FormOperandAccess::Write,
            "{decoder}: destination access"
        );
        assert_eq!(
            destination.bits, expected.destination_bits,
            "{decoder}: destination width"
        );
        assert_eq!(
            destination.value_extension,
            FormValueExtension::Identity,
            "{decoder}: the destination is not a converted encoded input"
        );
        match (destination.register_write, expected.destination_parent_bits) {
            (Some(write), Some(parent_bits)) => {
                assert_eq!(
                    write.parent_bits, parent_bits,
                    "{decoder}: destination parent width"
                );
                assert_eq!(
                    write.extension,
                    FormRegisterWriteExtension::ZeroExtend,
                    "{decoder}: a 32-bit destination write must zero its 64-bit parent"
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
            FormOperandKind::Register,
            "{decoder}: the source has no memory form"
        );
        assert_eq!(
            source.register_class, expected.source_class,
            "{decoder}: source class"
        );
        assert_eq!(
            source.access,
            FormOperandAccess::Read,
            "{decoder}: source access"
        );
        assert_eq!(source.bits, expected.source_bits, "{decoder}: source width");
        assert_eq!(
            source.register_write, None,
            "{decoder}: the source is not written"
        );
    }
}

#[test]
fn no_form_admits_a_mode_or_operand_shape_the_decoder_cannot_produce() {
    for expected in EXPECTED {
        let decoder = decoder_name(expected.code);
        let (_, form) = catalog_form(&decoder);

        // A declared mode the decoder rejects would admit an encoding that can
        // never be decoded. The converse is allowed: the catalog may scope a
        // form more narrowly than iced's decode support, as the sibling VEX
        // mask forms in this unit do by omitting 16-bit mode.
        let decodable = supported_modes(expected.code);
        for mode in form.modes {
            assert!(
                decodable.contains(mode),
                "{decoder}: form admits {mode}-bit mode, which iced does not decode ({decodable:?})"
            );
        }

        let opcode = expected.code.op_code();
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
        let (destination_kind, source_kind) = (opcode.op_kind(0), opcode.op_kind(1));
        let expected_destination = match form.operands[0].bits {
            32 => OpCodeOperandKind::r32_reg,
            64 => OpCodeOperandKind::r64_reg,
            other => panic!("{decoder}: unexpected destination width {other}"),
        };
        assert_eq!(
            destination_kind, expected_destination,
            "{decoder}: destination operand kind disagrees with iced"
        );
        let expected_source = match (form.operands[1].register_class, form.operands[1].bits) {
            (FormRegisterClass::Multimedia, 64) => OpCodeOperandKind::mm_rm,
            (FormRegisterClass::Vector, 128) => OpCodeOperandKind::xmm_rm,
            (FormRegisterClass::Vector, 256) => OpCodeOperandKind::ymm_rm,
            other => panic!("{decoder}: unexpected source contract {other:?}"),
        };
        assert_eq!(
            source_kind, expected_source,
            "{decoder}: source operand kind disagrees with iced"
        );
    }
}

#[test]
fn declared_features_match_the_decoder_cpuid_requirements() {
    for expected in EXPECTED {
        let decoder = decoder_name(expected.code);
        let (_, form) = catalog_form(&decoder);
        let cpuid: Vec<String> = expected
            .code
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
fn the_catalog_covers_every_byte_mask_encoding_iced_can_decode() {
    let mut missing = Vec::new();
    let mut duplicated = Vec::new();
    for decoder in Code::values()
        .filter(|code| matches!(code.mnemonic(), Mnemonic::Pmovmskb | Mnemonic::Vpmovmskb))
        .map(decoder_name)
    {
        let owners: Vec<(Unit, &str)> = Unit::ALL
            .into_iter()
            .flat_map(|unit| {
                unit.forms_for_decoder(&decoder)
                    .into_iter()
                    .map(move |form| (unit, form.name))
            })
            .collect();
        match owners.len() {
            0 => missing.push(decoder),
            1 => {}
            _ => duplicated.push((decoder, owners)),
        }
    }
    assert!(
        missing.is_empty(),
        "PMOVMSKB encodings with no machine form: {missing:?}"
    );
    assert!(
        duplicated.is_empty(),
        "PMOVMSKB encodings realized by more than one form: {duplicated:?}"
    );

    let cataloged = Code::values()
        .filter(|code| matches!(code.mnemonic(), Mnemonic::Pmovmskb | Mnemonic::Vpmovmskb))
        .count();
    assert_eq!(
        cataloged,
        EXPECTED.len(),
        "iced's byte-mask inventory changed; review the expectation table above"
    );
}

#[test]
fn each_byte_mask_route_owns_exactly_its_own_forms() {
    for (unit, semantic, route, expected_forms) in [
        (Unit::LaneGprInsert, "PMOVMSKB", "PMOVMSKB", 2),
        (Unit::LaneGprInsert, "VPMOVMSKB", "VPMOVMSKB", 4),
        (Unit::Mmx, "PMOVMSKB_MMX", "PMOVMSKB.mmx", 2),
    ] {
        let forms = unit.forms_for_semantic(semantic);
        assert_eq!(forms.len(), expected_forms, "{semantic}: form count");
        assert!(
            unit.has_program(route),
            "{semantic}: forms must name a program routed as {route:?} in the same unit"
        );
        for other in Unit::ALL.into_iter().filter(|other| *other != unit) {
            assert!(
                other.forms_for_semantic(semantic).is_empty(),
                "{semantic}: {other:?} also declares forms for this program"
            );
        }
        for form in forms {
            assert!(
                EXPECTED
                    .iter()
                    .any(|expected| expected.name == form.name && expected.semantic == semantic),
                "{semantic}: unexpected form {}",
                form.name
            );
        }
    }
}
