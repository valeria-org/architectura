//! Fixed-width SIMD writes through the overlapping scalable Z storage.
//! The write semantics are the `vector_overlap` write hook authored in
//! `semantics/arm64/neon_vector_state.asem`; this module only selects the
//! program the hook brackets, and binds the guest's write-extent state.
use architectura_core::{InsnView, SemEntry, SemProgram};
/// Identity of the hook's read-only, non-trapping guest state query: one
/// 16-bit result in bits, IsSVEEnabled(EL) ? CurrentVL() : 128.
pub const WRITE_EXTENT_ID: &str = "aarch64.simd.write_extent";
#[cfg(feature = "arm64")]
pub fn program_for_native(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    use crate::arm64::decoded_profile::{classify_decoded_form, DecodedFormProfile as P};
    // Keep optional and scalable profile admission separate from V write rules.
    if !matches!(
        classify_decoded_form(insn),
        P::FixedWidth | P::Fp16Arithmetic | P::DotProduct
    ) || !crate::arm64::decode::decoder_profile_supported(insn)
    {
        return None;
    }
    let index = crate::arm64::decode::sem_index_for_mnemonic(insn.mnemonic())?;
    let entry = &crate::arm64::ARM64_SEMANTICS[usize::from(index.get())];
    let view = crate::arm64::decode::FarmInsn::try_from(*insn).ok()?;
    program_for_view(&view, entry)
}
pub fn program_for_view(insn: &dyn InsnView, entry: &SemEntry) -> Option<&'static SemProgram> {
    let original = crate::arm64::programs::program_for(entry.mnemonic)?;
    crate::arm64::programs::neon_vector_state::vector_overlap(original, insn, entry.mnemonic)
}

/// Guest-resolved IsSVEEnabled(EL) and CurrentVL for the V setter. This models
/// the storage extent without treating a disabled SVE access as an exception.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorWriteState {
    pub sve_enabled: bool,
    pub current_vl: crate::arm64::sve::VectorLength,
}
impl VectorWriteState {
    pub fn extent(self) -> crate::arm64::sve::VectorLength {
        if self.sve_enabled {
            self.current_vl
        } else {
            crate::arm64::sve::VectorLength::new(128).expect("fixed Q extent")
        }
    }
}
