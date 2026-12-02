//! Decoded-form selection for the generated `semantics/arm64/sme_tile.asem`
//! routes: SME MOVA/MOVAZ tile slices, LD1/ST1 tile slices, LDR/STR ZA
//! vectors and the SME2 multi-register MOVA/MOVAZ tile groups. Tile numbers,
//! slice offsets and slice registers are read by the programs; only the
//! encoding shape (mnemonic, direction, element size, register count)
//! picks a route.
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    TileToVector,
    ClearToVector,
    VectorToTile,
    Load,
    Store,
}
#[cfg(feature = "arm64")]
#[derive(Clone, Copy)]
struct Form {
    kind: Kind,
    whole: bool,
    vertical: bool,
    bits: u16,
    /// Register count of a multi-register group, 1 for a single slice.
    span: u8,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::{Code, Operand, SliceIndicator};
    let (kind, operand, group) = match insn.code() {
        Code::SmeMovaTileToZ => (Kind::TileToVector, 2, false),
        Code::SmeMovazTileToZ => (Kind::ClearToVector, 1, false),
        Code::SmeMovaZToTile => (Kind::VectorToTile, 0, false),
        Code::SmeLd1bZa
        | Code::SmeLd1hZa
        | Code::SmeLd1wZa
        | Code::SmeLd1dZa
        | Code::SmeLd1qZa
        | Code::SmeLdrZa => (Kind::Load, 0, false),
        Code::SmeSt1bZa
        | Code::SmeSt1hZa
        | Code::SmeSt1wZa
        | Code::SmeSt1dZa
        | Code::SmeSt1qZa
        | Code::SmeStrZa => (Kind::Store, 0, false),
        Code::SmeMovaMultiTileToZ => (Kind::TileToVector, 1, true),
        Code::SmeMovazMultiTileToZ => (Kind::ClearToVector, 1, true),
        Code::SmeMovaMultiZToTile => (Kind::VectorToTile, 0, true),
        _ => return None,
    };
    if group {
        let Operand::SmeZaSlice {
            arr: Some(arr),
            span,
            slice,
            ..
        } = insn.op(operand)
        else {
            return None;
        };
        if !matches!(span, 2 | 4) || slice == SliceIndicator::None {
            return None;
        }
        return Some(Form {
            kind,
            whole: false,
            vertical: slice == SliceIndicator::Vertical,
            bits: arr.element_bits(),
            span,
        });
    }
    let whole = matches!(insn.code(), Code::SmeLdrZa | Code::SmeStrZa);
    let Operand::SmeTileSlice { slice, arr, .. } = insn.op(operand) else {
        return None;
    };
    Some(Form {
        kind,
        whole,
        vertical: !whole && slice == SliceIndicator::Vertical,
        bits: if whole { 8 } else { arr?.element_bits() },
        span: 1,
    })
}
#[cfg(feature = "arm64")]
pub fn memory_access_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn)
        .filter(|f| matches!(f.kind, Kind::Load | Kind::Store))
        .map(|f| f.bits)
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).map(|f| f.bits)
}
#[cfg(feature = "arm64")]
pub(crate) fn group_element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).filter(|f| f.span > 1).map(|f| f.bits)
}

/// Single-slice routes by kind, then horizontal/vertical, then log2 of the
/// element bytes.
#[cfg(feature = "arm64")]
const SINGLE: [[[&str; 5]; 2]; 5] = [
    [
        [
            "MOVA.tz.h.8",
            "MOVA.tz.h.16",
            "MOVA.tz.h.32",
            "MOVA.tz.h.64",
            "MOVA.tz.h.128",
        ],
        [
            "MOVA.tz.v.8",
            "MOVA.tz.v.16",
            "MOVA.tz.v.32",
            "MOVA.tz.v.64",
            "MOVA.tz.v.128",
        ],
    ],
    [
        [
            "MOVAZ.tz.h.8",
            "MOVAZ.tz.h.16",
            "MOVAZ.tz.h.32",
            "MOVAZ.tz.h.64",
            "MOVAZ.tz.h.128",
        ],
        [
            "MOVAZ.tz.v.8",
            "MOVAZ.tz.v.16",
            "MOVAZ.tz.v.32",
            "MOVAZ.tz.v.64",
            "MOVAZ.tz.v.128",
        ],
    ],
    [
        [
            "MOVA.zt.h.8",
            "MOVA.zt.h.16",
            "MOVA.zt.h.32",
            "MOVA.zt.h.64",
            "MOVA.zt.h.128",
        ],
        [
            "MOVA.zt.v.8",
            "MOVA.zt.v.16",
            "MOVA.zt.v.32",
            "MOVA.zt.v.64",
            "MOVA.zt.v.128",
        ],
    ],
    [
        ["LD1.h.8", "LD1.h.16", "LD1.h.32", "LD1.h.64", "LD1.h.128"],
        ["LD1.v.8", "LD1.v.16", "LD1.v.32", "LD1.v.64", "LD1.v.128"],
    ],
    [
        ["ST1.h.8", "ST1.h.16", "ST1.h.32", "ST1.h.64", "ST1.h.128"],
        ["ST1.v.8", "ST1.v.16", "ST1.v.32", "ST1.v.64", "ST1.v.128"],
    ],
];
/// Multi-register routes by kind (MOVA, MOVAZ to vectors; MOVA to tile),
/// then two/four registers, horizontal/vertical, log2 of the element bytes.
#[cfg(feature = "arm64")]
const GROUP: [[[[&str; 4]; 2]; 2]; 3] = [
    [
        [
            [
                "MOVA.g2.tz.h.8",
                "MOVA.g2.tz.h.16",
                "MOVA.g2.tz.h.32",
                "MOVA.g2.tz.h.64",
            ],
            [
                "MOVA.g2.tz.v.8",
                "MOVA.g2.tz.v.16",
                "MOVA.g2.tz.v.32",
                "MOVA.g2.tz.v.64",
            ],
        ],
        [
            [
                "MOVA.g4.tz.h.8",
                "MOVA.g4.tz.h.16",
                "MOVA.g4.tz.h.32",
                "MOVA.g4.tz.h.64",
            ],
            [
                "MOVA.g4.tz.v.8",
                "MOVA.g4.tz.v.16",
                "MOVA.g4.tz.v.32",
                "MOVA.g4.tz.v.64",
            ],
        ],
    ],
    [
        [
            [
                "MOVAZ.g2.tz.h.8",
                "MOVAZ.g2.tz.h.16",
                "MOVAZ.g2.tz.h.32",
                "MOVAZ.g2.tz.h.64",
            ],
            [
                "MOVAZ.g2.tz.v.8",
                "MOVAZ.g2.tz.v.16",
                "MOVAZ.g2.tz.v.32",
                "MOVAZ.g2.tz.v.64",
            ],
        ],
        [
            [
                "MOVAZ.g4.tz.h.8",
                "MOVAZ.g4.tz.h.16",
                "MOVAZ.g4.tz.h.32",
                "MOVAZ.g4.tz.h.64",
            ],
            [
                "MOVAZ.g4.tz.v.8",
                "MOVAZ.g4.tz.v.16",
                "MOVAZ.g4.tz.v.32",
                "MOVAZ.g4.tz.v.64",
            ],
        ],
    ],
    [
        [
            [
                "MOVA.g2.zt.h.8",
                "MOVA.g2.zt.h.16",
                "MOVA.g2.zt.h.32",
                "MOVA.g2.zt.h.64",
            ],
            [
                "MOVA.g2.zt.v.8",
                "MOVA.g2.zt.v.16",
                "MOVA.g2.zt.v.32",
                "MOVA.g2.zt.v.64",
            ],
        ],
        [
            [
                "MOVA.g4.zt.h.8",
                "MOVA.g4.zt.h.16",
                "MOVA.g4.zt.h.32",
                "MOVA.g4.zt.h.64",
            ],
            [
                "MOVA.g4.zt.v.8",
                "MOVA.g4.zt.v.16",
                "MOVA.g4.zt.v.32",
                "MOVA.g4.zt.v.64",
            ],
        ],
    ],
];
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let size = (f.bits / 8).trailing_zeros() as usize;
    let vertical = usize::from(f.vertical);
    let route = if f.span > 1 {
        let kind = match f.kind {
            Kind::TileToVector => 0,
            Kind::ClearToVector => 1,
            Kind::VectorToTile => 2,
            Kind::Load | Kind::Store => return None,
        };
        *GROUP[kind][usize::from(f.span == 4)][vertical].get(size)?
    } else if f.whole {
        if f.kind == Kind::Load {
            "LDR.za"
        } else {
            "STR.za"
        }
    } else {
        *SINGLE[f.kind as usize][vertical].get(size)?
    };
    crate::arm64::programs::sme_tile::program_for(route)
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sme_tile::program_for(match name {
        "MOVA" => "MOVA.tz.h.8",
        "MOVAZ" => "MOVAZ.tz.h.8",
        _ => return None,
    })
}
