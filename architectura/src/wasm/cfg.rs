//! Whole-function CFG lifting.
//!
//! A defined function lifts from its first instruction through the generic
//! reachable-CFG driver. Structured control is already explicit in the
//! decoded instructions: `br`/`br_if`/`if`/`else` target byte addresses
//! inside the function, and the function's final `end` falls through to the
//! first address past the body, which lies outside the function's scope and
//! therefore becomes the function's exit. `call` is an intraprocedural exit
//! whose direct target is the callee's **function index**, not an address;
//! `call_indirect` and `br_table` targets stay opaque.

use crate::ir::{lift_reachable_stateless, CfgLiftConfig, CfgLiftFailure, CfgLiftOutcome};
use architectura_core::decoder::NoDecodeState;
use architectura_core::{
    CpuMode, DecodeContext, EnabledFeatures, ImageReader, InsnView, LiftError, ResourceLimits,
};

use crate::wasm::{
    lift_with_limits, WasmDecodeError, WasmDecoder, WasmFunction, WasmModule, WASM32, WASM64,
    WASM_MANIFEST,
};

/// An image reader over a module's bytes, limited to one function body.
/// Reads that start inside the body succeed, zero-padded past the module's
/// end; the decoder itself never reads them.
pub struct WasmImage<'a> {
    bytes: &'a [u8],
    range: std::ops::Range<u64>,
}

impl<'a> WasmImage<'a> {
    /// A reader for `function`'s body within `module`.
    pub fn new(module: &'a WasmModule, function: &WasmFunction) -> Self {
        let start = function.code_base();
        Self {
            bytes: module.bytes(),
            range: start..start.saturating_add(function.code_len() as u64),
        }
    }
}

impl ImageReader for WasmImage<'_> {
    fn read_bytes(&self, address: u64, output: &mut [u8]) -> bool {
        if !self.range.contains(&address) {
            return false;
        }
        for (index, byte) in output.iter_mut().enumerate() {
            *byte = usize::try_from(address)
                .ok()
                .and_then(|base| base.checked_add(index))
                .and_then(|at| self.bytes.get(at))
                .copied()
                .unwrap_or(0);
        }
        true
    }
}

/// Why a function could not be lifted to a CFG.
#[derive(Debug)]
pub enum CfgError {
    /// The function is imported, out of range, or its body failed to decode.
    Decode(WasmDecodeError),
    /// The decode context for the manifest was rejected.
    DecodeContext(architectura_core::DecodeContextError),
    /// The CFG driver failed; the partial function is retained inside.
    Driver(Box<CfgLiftFailure<LiftError>>),
}

impl std::fmt::Display for CfgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(error) => write!(f, "function decode: {error}"),
            Self::DecodeContext(error) => write!(f, "decode context: {error:?}"),
            Self::Driver(failure) => write!(f, "cfg driver: {:?}", failure.error),
        }
    }
}

impl std::error::Error for CfgError {}

/// A lifted function: the CFG, the decoded body it was built from, and the
/// mode it was lifted in.
pub struct LiftedWasmFunction {
    /// The driver's outcome: the function and its statistics.
    pub outcome: CfgLiftOutcome,
    /// The decoded body the decoder served.
    pub function: WasmFunction,
    /// [`WASM64`] when the module declares a 64-bit memory, else [`WASM32`].
    pub mode: CpuMode,
}

/// The mode a module's functions lift in: [`WASM64`] when any memory is
/// 64-bit (Memory64), else [`WASM32`].
pub fn module_mode(module: &WasmModule) -> CpuMode {
    if module.memories().iter().any(|memory| memory.memory64) {
        WASM64
    } else {
        WASM32
    }
}

/// Lifts defined function `index` (in the module's whole function index
/// space, imports first) to a complete CFG under `limits`.
pub fn lift_function_cfg(
    module: &WasmModule,
    index: u32,
    limits: &ResourceLimits,
) -> Result<LiftedWasmFunction, CfgError> {
    let function = module.decode_function(index).map_err(CfgError::Decode)?;
    let mode = module_mode(module);
    let context = DecodeContext::for_manifest(
        &WASM_MANIFEST,
        mode,
        EnabledFeatures::empty(),
        NoDecodeState,
        limits,
    )
    .map_err(CfgError::DecodeContext)?;
    let entry = function.code_base();
    let config = CfgLiftConfig {
        address_range: Some(entry..entry.saturating_add(function.code_len() as u64)),
        // The decoder serves predecoded instructions, but the driver checks
        // each one's length against the bytes it read; `br_table` can be far
        // longer than a machine instruction.
        max_instruction_bytes: function
            .instructions()
            .iter()
            .map(InsnView::byte_len)
            .max()
            .unwrap_or(1)
            .max(1),
        decode_limits: *limits,
        max_total_bytes: function.code_len().max(1),
        ..CfgLiftConfig::default()
    };
    let image = WasmImage::new(module, &function);
    let decoder = WasmDecoder::new(function.clone());
    let outcome = lift_reachable_stateless(
        &decoder,
        &image,
        &WASM_MANIFEST,
        entry,
        context,
        &config,
        |insn, ctx| lift_with_limits(ctx, insn, limits),
    )
    .map_err(|failure| CfgError::Driver(Box::new(failure)))?;
    Ok(LiftedWasmFunction {
        outcome,
        function,
        mode,
    })
}
