//! Architectura-native, effect-aware integer simplification.
//!
//! The crate depends only on Architectura's neutral core and IR. It deliberately
//! keeps policy and scratch state in [`SimplifyContext`] rather than process
//! globals, and it never rewrites or removes observable effect nodes.

mod analysis;
mod demand;
#[allow(clippy::module_inception)]
mod simplify;

pub use analysis::{
    analyze_known_bits, prove_known_bits_compare, prove_known_bits_signed_greater,
    prove_small_unsigned_range_compare, prove_unsigned_range_compare, AnalysisError,
    KnownBitsAnalysis, ValueFacts,
};
pub use demand::{
    analyze_demanded_bits, register_bit_effects, repeat_register_bit_effects, DemandMask,
    DemandedBitsAnalysis, OutputDemand, RegisterBitAnalysis, RegisterBitEffects,
    RegisterReadDemand, RegisterWriteFacts, RepeatBitAnalysis,
};
// The lattices live in `archsem-core` so per-form analyses over semantic
// programs can use them; they stay importable from here for existing users.
pub use architectura_core::known_bits::{KnownBits, SmallUnsignedRange, UnsignedRange, MAX_BITS};
pub use simplify::{
    fuse_flag_conditions, simplify_fragment, simplify_fragment_with_summary, simplify_function,
    simplify_function_unsummarized, simplify_function_with_summary, FunctionRewriteReport,
    FunctionSimplifyReport, RuleDecisionStats, RuleId, RuleStats, SemanticsDelta, SimplifyConfig,
    SimplifyContext, SimplifyError, SimplifyOutcome, SimplifyReport, SimplifyStats, ValueAliases,
};
