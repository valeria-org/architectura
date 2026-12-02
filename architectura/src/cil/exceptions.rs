//! Exception regions as CFG edges, and whole-method CFG lifting.
//!
//! CIL exception handling is table-driven: a clause names a protected range
//! and a handler, and control reaches the handler only when an instruction
//! in the range faults or throws. The generic CFG driver follows the
//! architectural control transfers a program returns, which never include
//! those edges, so lifting a method is three steps:
//!
//! 1. discover the normal control flow from the entry, seeding every handler
//!    and filter entry as an additional block so the handlers are part of the
//!    same function ([`CfgLiftConfig::additional_entries`]);
//! 2. lift every instruction, `leave` chains included, through its route;
//! 3. attach one [`ExceptionalEdge`] from every potentially faulting event
//!    inside a protected range to the clause's handler, innermost clause
//!    first, so the function's exceptional successors are complete.
//!
//! [`lift_method_cfg`] does all three.

use crate::ir::{
    lift_reachable_stateless, BlockId, CfgLiftConfig, CfgLiftFailure, CfgLiftOutcome,
    ExceptionPriority, ExceptionalEdge, Function,
};
use architectura_core::decoder::NoDecodeState;
use architectura_core::{DecodeContext, EnabledFeatures, ImageReader, LiftError, ResourceLimits};
use cildec::HandlerKind;

use crate::cil::module::{CilMethodBody, CilModule, CilModuleError};
use crate::cil::normalize::{CilDecodeError, CilDecoder, CilFunction};
use crate::cil::{lift, CIL_MANIFEST};

/// An image reader over one normalized method: the body's bytes at their
/// RVAs, and zero bytes for the synthesized leave-chain steps just past
/// them. The decoder never reads instruction bytes (every instruction was
/// normalized ahead of time), so the driver only needs the reads to succeed
/// inside the function's address range.
pub struct CilFunctionImage<'a> {
    module: &'a CilModule<'a>,
    range: std::ops::Range<u64>,
}

impl<'a> CilFunctionImage<'a> {
    /// A reader for `function`'s address range over `module`'s image.
    pub fn new(module: &'a CilModule<'a>, function: &CilFunction) -> Self {
        Self {
            module,
            range: function.address_range(),
        }
    }
}

impl ImageReader for CilFunctionImage<'_> {
    fn read_bytes(&self, address: u64, output: &mut [u8]) -> bool {
        let Ok(rva) = u32::try_from(address) else {
            return false;
        };
        let end = address.saturating_add(output.len() as u64);
        if !self.range.contains(&address) || end > self.range.end.max(address) {
            // Reads past the function's range fail like any unmapped read.
            if !self.range.contains(&address) {
                return false;
            }
        }
        match self.module.image().rva_slice(rva, output.len()) {
            Ok(bytes) => {
                output.copy_from_slice(bytes);
                true
            }
            Err(_) => {
                // Synthetic steps and the tail of the range: zero-filled.
                output.fill(0);
                true
            }
        }
    }
}

/// What [`attach_unwind_edges`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnwindReport {
    /// Exceptional edges attached.
    pub edges: usize,
    /// Handler or filter entry addresses that are not a block of the
    /// function, so edges to them could not be attached. Empty when the
    /// function was discovered with the handler entries seeded.
    pub missing_handlers: Vec<u64>,
}

/// Attaches the exceptional edges a method's exception table implies.
///
/// For every potentially faulting event of every fragment whose address is
/// inside a clause's protected range, one edge is attached to that clause's
/// handler (the filter for a filter clause), with the priority of the
/// clause's nesting: the innermost clause is 0. Events with a declared fault
/// kind (a `throw`, a checked overflow) carry it; memory and opaque events
/// leave the kind unresolved. Returns the validated function's report.
pub fn attach_unwind_edges(
    function: &mut Function,
    cil: &CilFunction,
) -> Result<UnwindReport, crate::ir::FunctionError> {
    let mut report = UnwindReport::default();
    let block_at = |function: &Function, address: u64| {
        function
            .blocks()
            .values()
            .find(|block| block.start_address == address)
            .map(|block| block.id)
    };
    // Resolve every handler block first, so a missing one is reported once.
    let mut targets: Vec<(usize, Option<BlockId>)> = Vec::new();
    for (index, region) in cil.exception_regions().iter().enumerate() {
        let entry = region.filter.unwrap_or(region.handler);
        let target = block_at(function, entry);
        if target.is_none() {
            report.missing_handlers.push(entry);
        }
        targets.push((index, target));
    }

    let mut additions: Vec<(BlockId, ExceptionalEdge)> = Vec::new();
    for (id, block) in function.blocks() {
        for (fragment_index, fragment) in block.fragments.iter().enumerate() {
            let Some(address) = fragment.source_address else {
                continue;
            };
            // Clauses protecting this address, innermost first: the table
            // lists inner clauses before outer ones (II.25.4.6).
            let covering: Vec<BlockId> = targets
                .iter()
                .filter_map(|(index, target)| {
                    cil.exception_regions()[*index]
                        .protects(address)
                        .then_some(*target)
                        .flatten()
                })
                .collect();
            if covering.is_empty() {
                continue;
            }
            for event in fragment.events() {
                if !event.operation.may_fault() {
                    continue;
                }
                let kind = event.operation.declared_fault_kind();
                for (priority, target) in covering.iter().enumerate() {
                    let site = crate::ir::EventSite {
                        block: *id,
                        fragment: fragment_index,
                        event: event.identity.id,
                    };
                    let priority = ExceptionPriority(u16::try_from(priority).unwrap_or(u16::MAX));
                    let edge = match kind {
                        Some(kind) => ExceptionalEdge::fault(site, *target, kind, priority),
                        None => ExceptionalEdge {
                            site,
                            priority,
                            kind: None,
                            target: *target,
                        },
                    };
                    additions.push((*id, edge));
                }
            }
        }
    }
    let was_complete = function.completion() == crate::ir::Completion::Complete;
    for (id, edge) in additions {
        if let Some(block) = function.block_mut(id) {
            block.exceptional_edges.push(edge);
            report.edges += 1;
        }
    }
    // Mutating a block withdraws the completion mark; attaching edges adds
    // no block, so a function that was complete is complete again once it
    // revalidates.
    if was_complete {
        function.mark_complete()?;
    } else {
        function.validate()?;
    }
    Ok(report)
}

/// Why a method could not be lifted to a CFG.
#[derive(Debug)]
pub enum CfgError {
    /// Per-method context or admission failed.
    Module(CilModuleError),
    /// Normalization failed.
    Normalize(CilDecodeError),
    /// The decode context for the manifest was rejected.
    DecodeContext(architectura_core::DecodeContextError),
    /// The CFG driver failed; the partial function is retained inside.
    Driver(Box<CfgLiftFailure<LiftError>>),
    /// The exception edges could not be attached to the discovered function.
    Unwind(crate::ir::FunctionError),
}

impl std::fmt::Display for CfgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Module(error) => write!(f, "{error}"),
            Self::Normalize(error) => write!(f, "{error}"),
            Self::DecodeContext(error) => write!(f, "decode context: {error:?}"),
            Self::Driver(failure) => write!(f, "cfg driver: {:?}", failure.error),
            Self::Unwind(error) => write!(f, "unwind edges: {error:?}"),
        }
    }
}

impl std::error::Error for CfgError {}

/// A lifted method: the CFG, the normalized instructions it was built from,
/// and what the unwind pass attached.
pub struct LiftedMethod {
    /// The driver's outcome: the function and its statistics.
    pub outcome: CfgLiftOutcome,
    /// The normalized method the decoder served.
    pub function: CilFunction,
    /// The exceptional edges attached.
    pub unwind: UnwindReport,
}

/// Lifts one admitted method body to a complete CFG with its handlers and
/// exceptional edges, under `limits`.
pub fn lift_method_cfg(
    module: &CilModule<'_>,
    body: &CilMethodBody<'_>,
    limits: &ResourceLimits,
) -> Result<LiftedMethod, CfgError> {
    let function = CilFunction::normalize(module, body).map_err(CfgError::Normalize)?;
    let mode = body.method.mode;
    let context = DecodeContext::for_manifest(
        &CIL_MANIFEST,
        mode,
        EnabledFeatures::empty(),
        NoDecodeState,
        limits,
    )
    .map_err(CfgError::DecodeContext)?;
    let config = CfgLiftConfig {
        address_range: Some(function.address_range()),
        additional_entries: function.handler_entries(),
        // The decoder never reads instruction bytes, but the driver checks
        // each instruction's length against what the reader served.
        max_instruction_bytes: function.max_instruction_bytes(),
        decode_limits: *limits,
        ..CfgLiftConfig::default()
    };
    let image = CilFunctionImage::new(module, &function);
    let decoder = CilDecoder::new(function.clone());
    let mut outcome = lift_reachable_stateless(
        &decoder,
        &image,
        &CIL_MANIFEST,
        function.code_base(),
        context,
        &config,
        |insn, ctx| lift(ctx, insn),
    )
    .map_err(|failure| CfgError::Driver(Box::new(failure)))?;
    let unwind = attach_unwind_edges(&mut outcome.function, &function).map_err(CfgError::Unwind)?;
    Ok(LiftedMethod {
        outcome,
        function,
        unwind,
    })
}

/// The handler kind a region's clause declares, for callers inspecting
/// [`ExceptionRegion`](crate::cil::normalize::ExceptionRegion)s without naming `cildec`.
pub fn handler_kind(region: &crate::cil::normalize::ExceptionRegion) -> HandlerKind {
    region.clause.kind
}
