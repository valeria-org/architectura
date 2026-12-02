//! Scalable FP reductions with explicit ordered binary-node dataflow.
//! The semantics are authored in `semantics/arm64/sve_fp_reduce.asem`; this
//! module selects the generated route for a decoded form. The topology binding
//! keeps the architecture-owned reduction order explicit, including lengths
//! for which FPReducePredicated's power-of-two assertion cannot be applied.
//! It supplies indices, never result values.
#[cfg(feature = "arm64")]
use crate::arm64::sve_fp::Route;
use architectura_core::SemProgram;

#[cfg(feature = "arm64")]
fn route(insn: &farm64::Instruction) -> Option<Route> {
    use farm64::Code;
    Some(match insn.code() {
        Code::SveFadda => Route::Sized(["FADDA.h", "FADDA.s", "FADDA.d"]),
        Code::SveFaddqv => Route::Sized(["FADDQV.h", "FADDQV.s", "FADDQV.d"]),
        Code::SveFaddv => Route::Sized(["FADDV.h", "FADDV.s", "FADDV.d"]),
        Code::SveFmaxnmqv => Route::Sized(["FMAXNMQV.h", "FMAXNMQV.s", "FMAXNMQV.d"]),
        Code::SveFmaxnmv => Route::Sized(["FMAXNMV.h", "FMAXNMV.s", "FMAXNMV.d"]),
        Code::SveFmaxqv => Route::Sized(["FMAXQV.h", "FMAXQV.s", "FMAXQV.d"]),
        Code::SveFmaxv => Route::Sized(["FMAXV.h", "FMAXV.s", "FMAXV.d"]),
        Code::SveFminnmqv => Route::Sized(["FMINNMQV.h", "FMINNMQV.s", "FMINNMQV.d"]),
        Code::SveFminnmv => Route::Sized(["FMINNMV.h", "FMINNMV.s", "FMINNMV.d"]),
        Code::SveFminqv => Route::Sized(["FMINQV.h", "FMINQV.s", "FMINQV.d"]),
        Code::SveFminv => Route::Sized(["FMINV.h", "FMINV.s", "FMINV.d"]),
        _ => return None,
    })
}
/// The element size of the reduced Z source (operand 3 for FADDA's
/// `Vdn, Pg, Vdn, Zm`, operand 2 otherwise).
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    route(insn)?;
    let source = if insn.code() == farm64::Code::SveFadda {
        3
    } else {
        2
    };
    match insn.op(source) {
        farm64::Operand::Reg { arr: Some(arr), .. } => Some(arr.element_bits()),
        _ => None,
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let name = route(insn)?.select(element_bits(insn)?, 0)?;
    crate::arm64::programs::sve_fp_reduce::program_for(name)
}
/// The single-precision form stands for each mnemonic.
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    crate::arm64::programs::sve_fp_reduce::program_for(match name {
        "FADDV" => "FADDV.s",
        "FADDA" => "FADDA.s",
        "FADDQV" => "FADDQV.s",
        "FMAXQV" => "FMAXQV.s",
        "FMINQV" => "FMINQV.s",
        "FMAXNMQV" => "FMAXNMQV.s",
        "FMINNMQV" => "FMINNMQV.s",
        _ => return None,
    })
}
/// 127 postorder node records: low/high input and output indices occupy bytes
/// 0/1/2; bit 24 enables a node. Record 127 contains the root index in byte 0.
/// Indices name a packed bank: leaves first, then one fresh value per node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReductionPlan {
    words: [u32; 128],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidReductionPlan {
    ElementWidth,
    VectorLength,
    MissingArchitecturalTopology,
    MalformedTree,
}
impl core::fmt::Display for InvalidReductionPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "scalable FP reduction plan: {self:?}")
    }
}
impl core::error::Error for InvalidReductionPlan {}
impl ReductionPlan {
    pub fn words(&self) -> &[u32; 128] {
        &self.words
    }
    /// Validate a caller-supplied architectural topology, including non-power-
    /// of-two VL. Structural validity does not establish architecture order.
    pub fn try_from_words(
        vl: crate::arm64::sve::VectorLength,
        bits: u16,
        words: [u32; 128],
    ) -> Result<Self, InvalidReductionPlan> {
        if !matches!(bits, 16 | 32 | 64) {
            return Err(InvalidReductionPlan::ElementWidth);
        }
        let leaves = usize::from(vl.bits() / bits);
        Self::validate_leaves(leaves, words)
    }
    fn validate_leaves(leaves: usize, words: [u32; 128]) -> Result<Self, InvalidReductionPlan> {
        if leaves == 0 || leaves > 128 {
            return Err(InvalidReductionPlan::VectorLength);
        }
        let mut used = [false; 256];
        for (i, &word) in words[..127].iter().enumerate() {
            if i >= leaves - 1 {
                if word != 0 {
                    return Err(InvalidReductionPlan::MalformedTree);
                }
                continue;
            }
            let a = (word & 255) as usize;
            let b = ((word >> 8) & 255) as usize;
            let dst = ((word >> 16) & 255) as usize;
            if word & 0xfe000000 != 0
                || word & 0x01000000 == 0
                || dst != leaves + i
                || a >= dst
                || b >= dst
                || a == b
                || used[a]
                || used[b]
            {
                return Err(InvalidReductionPlan::MalformedTree);
            }
            used[a] = true;
            used[b] = true;
        }
        let root = 2 * leaves - 2;
        if words[127] != root as u32 || used[root] || used[..root].iter().any(|u| !*u) {
            return Err(InvalidReductionPlan::MalformedTree);
        }
        Ok(Self { words })
    }
    /// Arm FPReduce high-subtree-first postorder. Its published predicated
    /// helper asserts a power-of-two input width; other VL require an explicit
    /// architecture topology binding rather than an invented padding rule.
    pub fn recursive(
        vl: crate::arm64::sve::VectorLength,
        bits: u16,
    ) -> Result<Self, InvalidReductionPlan> {
        if !vl.bits().is_power_of_two() {
            return Err(InvalidReductionPlan::MissingArchitecturalTopology);
        }
        if !matches!(bits, 16 | 32 | 64) {
            return Err(InvalidReductionPlan::ElementWidth);
        }
        Self::recursive_leaves(usize::from(vl.bits() / bits))
    }
    fn recursive_leaves(leaves: usize) -> Result<Self, InvalidReductionPlan> {
        fn visit(
            first: usize,
            len: usize,
            next: &mut usize,
            words: &mut [u32; 128],
            node: &mut usize,
        ) -> usize {
            if len == 1 {
                return first;
            }
            let hi = visit(first + len / 2, len - len / 2, next, words, node);
            let lo = visit(first, len / 2, next, words, node);
            let dst = *next;
            *next += 1;
            words[*node] = lo as u32 | (hi as u32) << 8 | (dst as u32) << 16 | 0x01000000;
            *node += 1;
            dst
        }
        let mut next = leaves;
        let mut words = [0; 128];
        let mut node = 0;
        let root = visit(0, leaves, &mut next, &mut words, &mut node);
        words[127] = root as u32;
        Self::validate_leaves(leaves, words)
    }
    /// The same published tree over VL/128 segment leaves, encoded into the
    /// 16-record quad-reduction contract. Non-power-of-two VL stays explicit.
    pub fn quad_recursive(
        vl: crate::arm64::sve::VectorLength,
    ) -> Result<[u32; 16], InvalidReductionPlan> {
        if !vl.bits().is_power_of_two() {
            return Err(InvalidReductionPlan::MissingArchitecturalTopology);
        }
        let p = Self::recursive_leaves(usize::from(vl.bits() / 128))?;
        let mut words = [0; 16];
        words[..15].copy_from_slice(&p.words[..15]);
        words[15] = p.words[127];
        Ok(words)
    }
    pub fn validate_quad(
        vl: crate::arm64::sve::VectorLength,
        words: [u32; 16],
    ) -> Result<[u32; 16], InvalidReductionPlan> {
        let mut full = [0; 128];
        full[..15].copy_from_slice(&words[..15]);
        full[127] = words[15];
        Self::validate_leaves(usize::from(vl.bits() / 128), full)?;
        Ok(words)
    }
}
