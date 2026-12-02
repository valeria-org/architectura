//! Value types. Arbitrary-precision by construction: `Int(bits)` / `Float(bits)`
//! cover x87's 80-bit and ARM64 half-precision alike; `Vector` handles every
//! SIMD width. Custom architectures may declare any bit width.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A value's type in the neutral model.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum ValueType {
    /// Integer of `bits` width (also used for booleans as `Int(1)`).
    Int(u16),
    /// IEEE-754-ish float of `bits` width (16/32/64/80/128).
    Float(u16),
    /// Packed vector: `lanes` elements each `elem_bits` wide.
    Vector {
        elem: VecElem,
        elem_bits: u16,
        lanes: u16,
    },
}

impl ValueType {
    /// Total width in bits.
    pub const fn bits(self) -> u16 {
        match self {
            ValueType::Int(b) | ValueType::Float(b) => b,
            ValueType::Vector {
                elem_bits, lanes, ..
            } => elem_bits * lanes,
        }
    }

    pub const fn int(bits: u16) -> Self {
        ValueType::Int(bits)
    }
    pub const fn float(bits: u16) -> Self {
        ValueType::Float(bits)
    }
}

/// Element kind of a vector lane.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum VecElem {
    Int,
    Float,
}

/// Byte order. Default per architecture; bi-endian targets override per
/// [`ModeProfile`](crate::mode::ModeProfile) so `SETEND` / BE8 are mode edges.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum Endian {
    #[default]
    Little,
    Big,
}

/// Whether the image being lifted is executable code the loader mapped, or a raw
/// blob. Consulted by the effective-address and image-read helpers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum BinaryMode {
    /// A loaded PE/ELF/Mach-O with real virtual addresses.
    #[default]
    Image,
    /// A flat blob (shellcode, firmware dump) lifted at a nominal base.
    Raw,
}
