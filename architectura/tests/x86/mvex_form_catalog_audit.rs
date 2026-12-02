//! The Knights Corner MVEX form contracts must state exactly the `MVEX.SSS`
//! and `MVEX.EH` decorations the decoder admits.
//!
//! Every documented MVEX decoder identity has one `.asem` form in a
//! `semantics/x86/knc_*.asem` unit, and each such form carries a
//! `FORM_MVEX_CATALOG` entry. For every iced MVEX `Code` this compares that
//! entry with iced's own tables, which its decoder uses to reject reserved
//! `SSS` selectors:
//!
//! - the admitted memory conversions against `mvex_valid_conversion_funcs_mask`,
//!   and the access width of each against the `memory_size` iced reports for an
//!   instruction carrying that conversion;
//! - the admitted register swizzles against `mvex_valid_swizzle_funcs_mask`;
//! - the eviction-hint meaning against `mvex_can_use_eviction_hint` and
//!   `mvex_eh_bit`.
//!
//! The 32 `MVEX_Undoc_*` identities have no form: they are undocumented
//! reserved encodings that the KNC decoder refuses
//! (`undocumented_reserved_encoding`).

use architectura_core::{
    FormDescriptorRef, FormLegalityExtensionsRef, FormMvexEvictionHint, FormMvexRef,
    FormOperandEncodingAlternative,
};
use iced_x86::{Code, EncodingKind, Instruction, MvexEHBit, MvexRegMemConv, OpCodeOperandKind};

#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod knc_convert {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_convert_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod knc_fp {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_fp_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod knc_fp_special {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_fp_special_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod knc_gather {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_gather_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod knc_int {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_int_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod knc_move {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_move_programs.rs"));
}
#[allow(clippy::all, unused_imports, dead_code, non_upper_case_globals)]
mod knc_scalar {
    include!(concat!(env!("OUT_DIR"), "/x86/knc_scalar_programs.rs"));
}

type FormCatalog = &'static [FormDescriptorRef<'static>];
type LegalityCatalog = &'static [(&'static str, FormLegalityExtensionsRef<'static>)];
type MvexCatalog = &'static [(&'static str, FormMvexRef<'static>)];

const UNITS: &[(&str, FormCatalog, LegalityCatalog, MvexCatalog)] = &[
    (
        "knc_convert",
        knc_convert::FORM_CATALOG,
        knc_convert::FORM_LEGALITY_CATALOG,
        knc_convert::FORM_MVEX_CATALOG,
    ),
    (
        "knc_fp",
        knc_fp::FORM_CATALOG,
        knc_fp::FORM_LEGALITY_CATALOG,
        knc_fp::FORM_MVEX_CATALOG,
    ),
    (
        "knc_fp_special",
        knc_fp_special::FORM_CATALOG,
        knc_fp_special::FORM_LEGALITY_CATALOG,
        knc_fp_special::FORM_MVEX_CATALOG,
    ),
    (
        "knc_gather",
        knc_gather::FORM_CATALOG,
        knc_gather::FORM_LEGALITY_CATALOG,
        knc_gather::FORM_MVEX_CATALOG,
    ),
    (
        "knc_int",
        knc_int::FORM_CATALOG,
        knc_int::FORM_LEGALITY_CATALOG,
        knc_int::FORM_MVEX_CATALOG,
    ),
    (
        "knc_move",
        knc_move::FORM_CATALOG,
        knc_move::FORM_LEGALITY_CATALOG,
        knc_move::FORM_MVEX_CATALOG,
    ),
    (
        "knc_scalar",
        knc_scalar::FORM_CATALOG,
        knc_scalar::FORM_LEGALITY_CATALOG,
        knc_scalar::FORM_MVEX_CATALOG,
    ),
];

/// The memory `MvexRegMemConv` for each `MVEX.SSS` value.
const MEMORY_CONVERSIONS: [MvexRegMemConv; 8] = [
    MvexRegMemConv::MemConvNone,
    MvexRegMemConv::MemConvBroadcast1,
    MvexRegMemConv::MemConvBroadcast4,
    MvexRegMemConv::MemConvFloat16,
    MvexRegMemConv::MemConvUint8,
    MvexRegMemConv::MemConvSint8,
    MvexRegMemConv::MemConvUint16,
    MvexRegMemConv::MemConvSint16,
];

struct MvexForm {
    unit: &'static str,
    form: &'static FormDescriptorRef<'static>,
    alternatives: &'static [FormOperandEncodingAlternative],
    mvex: &'static FormMvexRef<'static>,
}

/// Every MVEX form, keyed by decoder identity, after checking that the MVEX
/// catalog covers exactly the `family mvex` forms and that each entry is a
/// structurally valid contract for its form.
fn mvex_forms() -> std::collections::BTreeMap<&'static str, MvexForm> {
    let mut forms = std::collections::BTreeMap::new();
    for &(unit, catalog, legality, mvex_catalog) in UNITS {
        for (name, _) in mvex_catalog {
            assert!(
                catalog
                    .iter()
                    .any(|form| form.name == *name && form.family == "mvex"),
                "{unit}: MVEX contract `{name}` names no `family mvex` form"
            );
        }
        for form in catalog.iter().filter(|form| form.family == "mvex") {
            let Some((_, mvex)) = mvex_catalog.iter().find(|(name, _)| *name == form.name) else {
                panic!(
                    "{unit}: MVEX form `{}` has no FORM_MVEX_CATALOG entry",
                    form.name
                );
            };
            let alternatives = legality
                .iter()
                .find(|(name, _)| *name == form.name)
                .map_or(&[][..], |(_, legality)| legality.operand_alternatives);
            mvex.validate_against(form, alternatives)
                .unwrap_or_else(|error| panic!("{unit}: `{}`: {error}", form.name));
            let previous = forms.insert(
                form.decoder,
                MvexForm {
                    unit,
                    form,
                    alternatives,
                    mvex,
                },
            );
            assert!(
                previous.is_none(),
                "{unit}: decoder identity `{}` has more than one MVEX form",
                form.decoder
            );
        }
    }
    forms
}

fn is_memory_operand(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::mem
            | OpCodeOperandKind::mem_vsib32z
            | OpCodeOperandKind::mem_vsib64z
            | OpCodeOperandKind::zmm_or_mem
    )
}

#[test]
fn every_mvex_form_states_the_decorations_iced_admits() {
    let forms = mvex_forms();
    let mut checked = 0usize;
    let mut failures = Vec::new();
    for code in Code::values().filter(|code| code.encoding() == EncodingKind::MVEX) {
        let identity = format!("{code:?}");
        let Some(entry) = forms.get(identity.as_str()) else {
            assert!(
                identity.starts_with("MVEX_Undoc_"),
                "documented MVEX identity `{identity}` has no knc_* form"
            );
            continue;
        };
        checked += 1;
        let opcode = code.op_code();
        let label = format!("{}::{} ({identity})", entry.unit, entry.form.name);

        // `MVEX.SSS` transforms the one register-or-memory / memory operand.
        let sss_operands: Vec<usize> = opcode
            .op_kinds()
            .iter()
            .enumerate()
            .filter(|(_, kind)| is_memory_operand(**kind))
            .map(|(index, _)| index)
            .collect();
        let [sss_operand] = sss_operands[..] else {
            panic!(
                "{label}: iced lists {} memory-capable operands in {:?}",
                sss_operands.len(),
                opcode.op_kinds()
            );
        };
        let [operand] = entry.mvex.operands else {
            failures.push(format!(
                "{label}: expected one MVEX operand contract, found {}",
                entry.mvex.operands.len()
            ));
            continue;
        };
        if usize::from(operand.operand) != sss_operand {
            failures.push(format!(
                "{label}: MVEX contract names operand {}, iced's memory operand is {sss_operand}",
                operand.operand
            ));
        }

        let conversion_mask = operand.conversions.iter().fold(0u8, |mask, conversion| {
            mask | 1 << conversion.conversion.sss()
        });
        if conversion_mask != opcode.mvex_valid_conversion_funcs_mask() {
            failures.push(format!(
                "{label}: memory conversions {conversion_mask:#010b}, iced admits {:#010b}",
                opcode.mvex_valid_conversion_funcs_mask()
            ));
        }
        let swizzle_mask = operand
            .swizzles
            .iter()
            .fold(0u8, |mask, swizzle| mask | 1 << swizzle.sss());
        if swizzle_mask != opcode.mvex_valid_swizzle_funcs_mask() {
            failures.push(format!(
                "{label}: register swizzles {swizzle_mask:#010b}, iced admits {:#010b}",
                opcode.mvex_valid_swizzle_funcs_mask()
            ));
        }

        let expected_hint = if opcode.mvex_can_use_eviction_hint() {
            FormMvexEvictionHint::Optional
        } else {
            match opcode.mvex_eh_bit() {
                MvexEHBit::EH0 => FormMvexEvictionHint::Opcode(false),
                MvexEHBit::EH1 => FormMvexEvictionHint::Opcode(true),
                _ => FormMvexEvictionHint::Ignored,
            }
        };
        if entry.mvex.eviction_hint != expected_hint {
            failures.push(format!(
                "{label}: eviction hint {:?}, iced implies {expected_hint:?}",
                entry.mvex.eviction_hint
            ));
        }

        // The memory realization's width bounds every conversion's access.
        let form_operand = entry.form.operands[usize::from(operand.operand)];
        let memory_bits = entry
            .alternatives
            .iter()
            .find(|alternative| {
                alternative.operand == operand.operand && alternative.kind.admits_memory()
            })
            .map_or(form_operand.bits, |alternative| alternative.bits);
        for conversion in operand.conversions {
            let mut instruction = Instruction::default();
            instruction.set_code(code);
            instruction.set_mvex_reg_mem_conv(
                MEMORY_CONVERSIONS[usize::from(conversion.conversion.sss())],
            );
            let iced_bits = instruction.memory_size().size() * 8;
            // The VPREFETCH* family ignores MVEX.EH and moves no data: the
            // instruction names a byte address (`m8`), while iced's size for
            // it is the 64-byte MVEX tuple it scales a disp8 by.
            let expected = if expected_hint == FormMvexEvictionHint::Ignored {
                usize::from(memory_bits)
            } else {
                iced_bits
            };
            if usize::from(conversion.bits) != expected {
                failures.push(format!(
                    "{label}: {:?} accesses {} bits, expected {expected} (iced memory size {iced_bits} bits)",
                    conversion.conversion, conversion.bits
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(
        checked,
        forms.len(),
        "every MVEX form must name an iced MVEX identity"
    );
    assert_eq!(checked, 175, "documented MVEX identities with a form");
}
