//! Whole-code CFG lifting.
//!
//! One EVM code object is one function: execution enters at offset 0, and
//! Solidity's internal functions are ordinary jumps within it. Every jump's
//! targets are resolved ahead of time, so the generic CFG driver discovers
//! the complete control flow from the entry alone.

use crate::ir::{lift_reachable_stateless, CfgLiftConfig, CfgLiftFailure, CfgLiftOutcome};
use architectura_core::decoder::NoDecodeState;
use architectura_core::{DecodeContext, EnabledFeatures, ImageReader, LiftError, ResourceLimits};

use crate::evm::analysis::AnalysisLimits;
use crate::evm::code::EvmCode;
use crate::evm::normalize::{lift_with_limits, EvmDecoder, EvmFunction};
use crate::evm::{EVM, EVM_MANIFEST};

/// An image reader over one normalized code object: the code bytes, and
/// zero bytes for the synthesized instructions past them. The decoder never
/// reads instruction bytes, so the driver only needs the reads to succeed
/// inside the function's address range.
pub struct EvmImage<'a> {
    code: &'a [u8],
    range: std::ops::Range<u64>,
}

impl<'a> EvmImage<'a> {
    /// A reader for `function`'s address range over `code`.
    pub fn new(code: &'a EvmCode, function: &EvmFunction) -> Self {
        Self {
            code: code.bytes(),
            range: function.address_range(),
        }
    }
}

impl ImageReader for EvmImage<'_> {
    fn read_bytes(&self, address: u64, output: &mut [u8]) -> bool {
        if !self.range.contains(&address) {
            return false;
        }
        for (index, byte) in output.iter_mut().enumerate() {
            *byte = usize::try_from(address)
                .ok()
                .and_then(|base| base.checked_add(index))
                .and_then(|at| self.code.get(at))
                .copied()
                .unwrap_or(0);
        }
        true
    }
}

/// Why a code object could not be lifted to a CFG.
#[derive(Debug)]
pub enum CfgError {
    /// The decode context for the manifest was rejected.
    DecodeContext(architectura_core::DecodeContextError),
    /// The CFG driver failed; the partial function is retained inside.
    Driver(Box<CfgLiftFailure<LiftError>>),
}

impl std::fmt::Display for CfgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DecodeContext(error) => write!(f, "decode context: {error:?}"),
            Self::Driver(failure) => write!(f, "cfg driver: {:?}", failure.error),
        }
    }
}

impl std::error::Error for CfgError {}

/// A lifted code object: the CFG and the normalized instructions it was
/// built from.
pub struct LiftedCode {
    /// The driver's outcome: the function and its statistics.
    pub outcome: CfgLiftOutcome,
    /// The normalized code the decoder served.
    pub function: EvmFunction,
}

/// Lifts a code object to a complete CFG under `limits`, with the default
/// jump-analysis limits.
pub fn lift_code_cfg(code: &EvmCode, limits: &ResourceLimits) -> Result<LiftedCode, CfgError> {
    lift_code_cfg_with(code, limits, &AnalysisLimits::default())
}

/// Lifts a code object to a complete CFG under caller-selected lift and
/// analysis limits.
pub fn lift_code_cfg_with(
    code: &EvmCode,
    limits: &ResourceLimits,
    analysis: &AnalysisLimits,
) -> Result<LiftedCode, CfgError> {
    let function = EvmFunction::normalize_with_limits(code, analysis);
    let context = DecodeContext::for_manifest(
        &EVM_MANIFEST,
        EVM,
        EnabledFeatures::empty(),
        NoDecodeState,
        limits,
    )
    .map_err(CfgError::DecodeContext)?;
    let config = CfgLiftConfig {
        address_range: Some(function.address_range()),
        // The decoder never reads instruction bytes, but the driver checks
        // each instruction's length against what the reader served.
        max_instruction_bytes: function.max_instruction_bytes(),
        decode_limits: *limits,
        ..CfgLiftConfig::default()
    };
    let image = EvmImage::new(code, &function);
    let decoder = EvmDecoder::new(function.clone());
    let outcome = lift_reachable_stateless(
        &decoder,
        &image,
        &EVM_MANIFEST,
        0,
        context,
        &config,
        |insn, ctx| lift_with_limits(ctx, insn, limits),
    )
    .map_err(|failure| CfgError::Driver(Box::new(failure)))?;
    Ok(LiftedCode { outcome, function })
}
