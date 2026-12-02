use crate::ir::{lift_reachable_stateless, CfgLiftConfig, CfgLiftFailure, CfgLiftOutcome};
use architectura_core::{
    DecodeContext, EnabledFeatures, ImageReader, InsnView, LiftError, NoDecodeState, ResourceLimits,
};

use crate::lua::{
    lift_with_limits, mode_for_version, LuaDecodeError, LuaDecoder, LuaFunction, LuaModule,
    LUA_MANIFEST,
};

/// Image reader limited to one prototype. Bytes beyond its end are zero-filled
/// for the generic driver's lookahead; payload words are part of the image.
pub struct LuaImage<'a> {
    function: &'a LuaFunction,
}
impl<'a> LuaImage<'a> {
    pub fn new(function: &'a LuaFunction) -> Self {
        Self { function }
    }
}
impl ImageReader for LuaImage<'_> {
    fn read_bytes(&self, address: u64, output: &mut [u8]) -> bool {
        if self.function.synthetic_range().contains(&address) {
            output.fill(0);
            return true;
        }
        let Some(offset) = address
            .checked_sub(self.function.code_base())
            .and_then(|n| usize::try_from(n).ok())
        else {
            return false;
        };
        if offset >= self.function.code_len() {
            return false;
        }
        output.fill(0);
        let count = output.len().min(self.function.code_len() - offset);
        output[..count].copy_from_slice(&self.function.bytes()[offset..offset + count]);
        true
    }
}

/// Failure retains the generic driver's partial CFG when available.
#[derive(Debug)]
pub enum CfgError {
    Decode(LuaDecodeError),
    DecodeContext(architectura_core::DecodeContextError),
    Driver(Box<CfgLiftFailure<LiftError>>),
}
impl std::fmt::Display for CfgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "function decode: {e}"),
            Self::DecodeContext(e) => write!(f, "decode context: {e:?}"),
            Self::Driver(e) => write!(f, "CFG driver: {:?}", e.error),
        }
    }
}
impl std::error::Error for CfgError {}

pub struct LiftedLuaFunction {
    pub outcome: CfgLiftOutcome,
    pub function: LuaFunction,
    pub mode: architectura_core::CpuMode,
}

/// Lift a module prototype to an intraprocedural CFG. Dynamic calls summarize
/// their full invocation; tail calls and returns exit the current activation.
pub fn lift_function_cfg(
    module: &LuaModule<'_>,
    index: usize,
    limits: &ResourceLimits,
) -> Result<LiftedLuaFunction, CfgError> {
    lift_decoded_function_cfg(
        module
            .decode_function_with_limits(index, limits)
            .map_err(CfgError::Decode)?,
        limits,
    )
}

/// The same CFG entry point for a caller-decoded raw function.
pub fn lift_decoded_function_cfg(
    function: LuaFunction,
    limits: &ResourceLimits,
) -> Result<LiftedLuaFunction, CfgError> {
    let mode = mode_for_version(function.version());
    let context = DecodeContext::for_manifest(
        &LUA_MANIFEST,
        mode,
        EnabledFeatures::empty(),
        NoDecodeState,
        limits,
    )
    .map_err(CfgError::DecodeContext)?;
    let entry = function.code_base();
    let config = CfgLiftConfig {
        address_range: Some(entry..entry + function.code_len() as u64),
        extra_ranges: vec![function.synthetic_range()],
        max_instruction_bytes: function
            .instructions()
            .iter()
            .map(InsnView::byte_len)
            .max()
            .unwrap_or(4),
        max_total_bytes: function.modeled_byte_len(),
        decode_limits: *limits,
        ..CfgLiftConfig::default()
    };
    let image = LuaImage::new(&function);
    let decoder = LuaDecoder::new(function.clone());
    let outcome = lift_reachable_stateless(
        &decoder,
        &image,
        &LUA_MANIFEST,
        entry,
        context,
        &config,
        |insn, ctx| lift_with_limits(ctx, insn, limits),
    )
    .map_err(|e| CfgError::Driver(Box::new(e)))?;
    Ok(LiftedLuaFunction {
        outcome,
        function,
        mode,
    })
}
