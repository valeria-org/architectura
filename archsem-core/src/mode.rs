//! CPU modes. The governing principle: **mode is a property of a control-flow
//! edge, not of the lifter.** Providers never branch on mode — mode-dependence
//! concentrates in the decoder config, the effective-address helper, the stack
//! helpers, PC reads, and a handful of L3 control-transfer providers, while the
//! entire semantic table stays mode-invariant.

use crate::types::Endian;

/// An opaque CPU-mode identity. Kept neutral (a dense id) so the core doesn't
/// enumerate any architecture's modes; each arch crate defines named constants
/// (e.g. `x86::LONG64`, `x86::REAL16`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpuMode(pub u16);

impl CpuMode {
    pub const fn new(id: u16) -> Self {
        CpuMode(id)
    }
}

/// What the decoder is configured with for a mode (x86 16/32/64 bitness, A32 vs
/// T32, microMIPS, RISC-V C). Opaque to the core; the decoder adapter interprets it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DecoderModeId(pub u16);

/// A full mode entry: `M1` decoder configuration + `M2` semantic parameters.
#[derive(Clone, Copy, Debug)]
pub struct ModeDesc {
    pub id: CpuMode,
    /// M1: what the decoder is configured with.
    pub decoder_mode: DecoderModeId,
    /// M2: semantic parameters consulted by shared helpers, never by providers.
    pub profile: ModeProfile,
}

/// Semantic-level ("M2") parameters that shared helpers consult.
#[derive(Clone, Copy, Debug)]
pub struct ModeProfile {
    /// Address width: 16 / 32 / 64.
    pub addr_bits: u16,
    pub default_operand_bits: u16,
    /// PUSH/POP/CALL granularity.
    pub stack_width: u16,
    /// ARM32: A32 reads PC as `insn+8`, T32 as `insn+4`; everyone else 0.
    pub pc_read_bias: i8,
    pub segmentation: SegSemantics,
    /// Per-mode for bi-endian archs (`SETEND`, BE8).
    pub endianness: Endian,
}

impl ModeProfile {
    /// A plain flat-addressing profile of the given width, little-endian, no
    /// segmentation, no PC bias.
    pub const fn flat(bits: u16) -> Self {
        ModeProfile {
            addr_bits: bits,
            default_operand_bits: bits,
            stack_width: bits,
            pc_read_bias: 0,
            segmentation: SegSemantics::None,
            endianness: Endian::Little,
        }
    }
}

/// How addresses are formed in a mode.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SegSemantics {
    /// Flat: the segment contributes nothing.
    #[default]
    None,
    /// Real mode: `seg << 4 + off`.
    RealMode,
    /// Protected: segment selects a descriptor whose base is added.
    Descriptor,
}

/// Consumer-provided resolver for [`ModeSwitch::Dynamic`](crate::control::ModeSwitch)
/// edges (an analysis pass, debug info, a user annotation). Optional — absent it,
/// dynamic mode changes conservatively terminate lifting.
pub trait DynamicModeProvider {
    fn resolve_mode(&self, from: CpuMode, at_va: u64) -> Option<CpuMode>;
}
