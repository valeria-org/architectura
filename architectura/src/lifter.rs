//! High-level, ergonomic lifting facade over Architectura's checked x86 and
//! AArch64 decoders and semantic tables.
//!
//! [`Lifter`] bundles architecture manifest selection, [`DecodeContext`] setup,
//! segmentation policy, optional simplification/optimization, and AArch64
//! pure-branch lowering (`B`, `B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`) into a
//! single immutable, thread-safe entry point:
//!
//! ```no_run
//! use architectura::lifter::{Lifter, TargetArch};
//!
//! let lifter = Lifter::builder(TargetArch::X86_64)
//!     .simplify(true)
//!     .build()?;
//! let add = lifter.lift_instruction(&[0x48, 0x01, 0xd8], 0x401000)?;
//! assert_eq!(add.metadata.mnemonic, "ADD");
//! # Ok::<(), architectura::lifter::LifterError>(())
//! ```
//!
//! Unlike the low-level [`architectura_core::LiftCtx`] entry points,
//! [`Lifter`] requires no manual manifest, decoder, or `sem_index` plumbing,
//! while preserving the exact same checked-lifting and validation contracts.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

use architectura_core::{
    ArchManifest, CpuMode, DecodeContext, DecodeFeature, DecoderFailure, EnabledFeatures,
    FlagDemand, FlowClass, ImageReader, LiftError, NoDecodeState, ResourceLimits,
    SegmentationModel, SemanticFidelity,
};

use crate::ir::{
    CfgCanonicalizeStats, CfgLiftConfig, CfgLiftFailure, Fragment, Function, FunctionError,
    FunctionOptimizeConfig, FunctionOptimizeStats, RepeatPartError, ValidationError,
};
pub use crate::native_op::{NativeControlDependency, NativeOpFamily, NativeOpIdentity};

#[cfg(feature = "simplify")]
use crate::simplify::{
    AnalysisError, FunctionRewriteReport, OutputDemand, RegisterBitAnalysis, RegisterBitEffects,
    RepeatBitAnalysis, SimplifyConfig, SimplifyContext, SimplifyError, SimplifyReport,
};

#[cfg(any(feature = "x86", feature = "arm64"))]
use crate::ir::{
    lift_reachable_stateless, lift_repeat_part, ArchitectureIdentity, InstructionOrigin,
    OriginOptional, RtlEmitter,
};
#[cfg(any(feature = "x86", feature = "arm64"))]
use architectura_core::program_effects::ProgramControlEffect;
#[cfg(any(feature = "x86", feature = "arm64"))]
use architectura_core::{
    infer_program_effects_for_insn_with_limits, BinaryMode, DecodedInsn, Decoder, EffectDimensions,
    FlagEffects, InsnView, InstructionExecutionGroupId, IrEmitter, LiftCtx, NoState,
    ProgramEffectSummary, RepeatProgramPart, SemanticControl, UnsupportedSemanticsReason,
};

/// Native ISA and execution mode supported by [`Lifter`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum TargetArch {
    /// 64-bit x86-64 (`LONG64`).
    X86_64,
    /// 32-bit x86 protected mode (`PROT32`).
    X86_32,
    /// 16-bit x86 real mode (`REAL16`).
    X86_16,
    /// 64-bit ARM (`A64`).
    AArch64,
}

impl TargetArch {
    /// Whether this target selects an x86 mode.
    pub const fn is_x86(self) -> bool {
        matches!(self, Self::X86_64 | Self::X86_32 | Self::X86_16)
    }

    /// Whether this target selects AArch64.
    pub const fn is_aarch64(self) -> bool {
        matches!(self, Self::AArch64)
    }

    /// Maximum encoded instruction length in bytes accepted by this target's
    /// decoder.
    pub const fn max_instruction_bytes(self) -> usize {
        match self {
            Self::X86_64 | Self::X86_32 | Self::X86_16 => 15,
            Self::AArch64 => 4,
        }
    }
}

/// Errors produced while configuring or running [`Lifter`].
#[derive(Debug)]
#[non_exhaustive]
pub enum LifterError {
    /// The Cargo feature required for the requested architecture is not enabled.
    FeatureNotEnabled {
        arch: TargetArch,
        feature: &'static str,
    },
    /// Invalid lifter configuration or argument.
    InvalidOption(String),
    /// A named decoder extension was not found in the target manifest.
    UnknownExtension { arch: &'static str, name: String },
    /// The caller provided an empty byte slice.
    EmptyInput,
    /// Instruction decoding failed.
    Decode(DecoderFailure),
    /// Checked semantic lifting failed or refused an unsupported form.
    Lift(LiftError),
    /// Lifting the body or latch of a `REP` instruction failed.
    RepeatPart(RepeatPartError),
    /// Lifted RTL failed structural validation.
    InvalidRtl(ValidationError),
    /// Reachable CFG discovery failed (retains the partial function).
    Cfg(Box<CfgLiftFailure<LiftError>>),
    /// Post-lift function optimization or CFG canonicalization failed.
    Function(FunctionError),
    /// Post-lift fragment simplification failed.
    #[cfg(feature = "simplify")]
    Simplify(SimplifyError),
}

impl fmt::Display for LifterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FeatureNotEnabled { arch, feature } => write!(
                f,
                "{arch:?} lifting requires enabling the `architectura/{feature}` Cargo feature"
            ),
            Self::InvalidOption(message) => f.write_str(message),
            Self::UnknownExtension { arch, name } => {
                write!(f, "unknown {arch} decoder extension {name:?}")
            }
            Self::EmptyInput => f.write_str("empty instruction byte slice"),
            Self::Decode(error) => write!(f, "decode failed: {error}"),
            Self::Lift(error) => write!(f, "lift failed: {error}"),
            Self::RepeatPart(error) => write!(f, "repeat-part lift failed: {error}"),
            Self::InvalidRtl(error) => write!(f, "invalid lifted RTL: {error}"),
            Self::Cfg(failure) => write!(f, "CFG discovery failed: {}", failure.error),
            Self::Function(error) => write!(f, "function transform failed: {error}"),
            #[cfg(feature = "simplify")]
            Self::Simplify(error) => write!(f, "simplification failed: {error}"),
        }
    }
}

impl std::error::Error for LifterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Lift(error) => Some(error),
            Self::RepeatPart(error) => Some(error),
            Self::InvalidRtl(error) => Some(error),
            Self::Cfg(failure) => Some(failure.error.as_ref()),
            Self::Function(error) => Some(error),
            #[cfg(feature = "simplify")]
            Self::Simplify(error) => Some(error),
            Self::FeatureNotEnabled { .. }
            | Self::InvalidOption(_)
            | Self::UnknownExtension { .. }
            | Self::EmptyInput => None,
        }
    }
}

/// Contiguous byte buffer mapped at a fixed base virtual address.
#[derive(Clone, Copy, Debug)]
pub struct SliceImage<'a> {
    start: u64,
    end: u64,
    bytes: &'a [u8],
}

impl<'a> SliceImage<'a> {
    /// Map `bytes` starting at `base_address`.
    pub fn new(base_address: u64, bytes: &'a [u8]) -> Result<Self, LifterError> {
        let len = u64::try_from(bytes.len())
            .map_err(|_| LifterError::InvalidOption("image length exceeds u64".to_owned()))?;
        let end = base_address.checked_add(len).ok_or_else(|| {
            LifterError::InvalidOption(format!(
                "image range {base_address:#x} + {len:#x} overflows u64"
            ))
        })?;
        Ok(Self {
            start: base_address,
            end,
            bytes,
        })
    }

    /// Mapped address range of this slice.
    pub fn range(&self) -> Range<u64> {
        self.start..self.end
    }
}

impl ImageReader for SliceImage<'_> {
    fn read_bytes(&self, va: u64, out: &mut [u8]) -> bool {
        let Some(end) = va.checked_add(out.len() as u64) else {
            return false;
        };
        if va < self.start || end > self.end {
            return false;
        }
        let start = (va - self.start) as usize;
        out.copy_from_slice(&self.bytes[start..start + out.len()]);
        true
    }
}

/// Decoder and semantic-catalog metadata captured alongside a lifted fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstructionMetadata {
    /// Virtual address the instruction was decoded at.
    pub address: u64,
    /// Encoded instruction length in bytes.
    pub length: usize,
    /// Uppercase architectural mnemonic.
    pub mnemonic: String,
    /// Formatted disassembly text.
    pub disassembly: String,
    /// Decoder control-flow classification.
    pub flow: FlowClass,
    /// Matched semantic table row mnemonic, or `None` for decoder-lowered
    /// AArch64 pure branches.
    pub semantic_row: Option<&'static str>,
    /// Audited semantic fidelity of the lifted form.
    pub fidelity: SemanticFidelity,
    /// Architecture-neutral native operation identity when the decoded
    /// instruction maps cleanly to a single native FP, bit-manipulation, or
    /// saturating integer primitive.
    pub native_op: Option<NativeOpIdentity>,
}

/// One decoded, lifted, and validated instruction fragment.
#[derive(Clone, Debug)]
pub struct LiftedInstruction {
    pub metadata: InstructionMetadata,
    pub fragment: Fragment,
}

impl LiftedInstruction {
    /// Simplify the lifted fragment in place with the default simplifier
    /// configuration.
    #[cfg(feature = "simplify")]
    pub fn simplify(&mut self) -> Result<SimplifyReport, SimplifyError> {
        crate::simplify::simplify_fragment(&mut self.fragment)
    }

    /// Build a reusable per-instruction register bit analysis (known bits,
    /// unsigned ranges, and demanded bits).
    #[cfg(feature = "simplify")]
    pub fn bit_analysis(&self) -> Result<RegisterBitAnalysis, AnalysisError> {
        RegisterBitAnalysis::new(self.fragment.clone())
    }

    /// Compute register read demands and write facts for `demand`.
    #[cfg(feature = "simplify")]
    pub fn bit_effects(&self, demand: &OutputDemand) -> Result<RegisterBitEffects, AnalysisError> {
        crate::simplify::register_bit_effects(&self.fragment, demand)
    }
}

/// All three fragments of a `REP`-prefixed instruction (`root`, `body`,
/// `latch`).
#[derive(Clone, Debug)]
pub struct LiftedRepeat {
    pub metadata: InstructionMetadata,
    pub root: Fragment,
    pub body: Fragment,
    pub latch: Fragment,
}

impl LiftedRepeat {
    /// Build a reusable repeat-group register bit analysis covering every
    /// iteration count.
    #[cfg(feature = "simplify")]
    pub fn bit_analysis(&self) -> Result<RepeatBitAnalysis, AnalysisError> {
        RepeatBitAnalysis::new(self.root.clone(), self.body.clone(), self.latch.clone())
    }

    /// Compute repeat-group register read demands and write facts for `demand`.
    #[cfg(feature = "simplify")]
    pub fn bit_effects(&self, demand: &OutputDemand) -> Result<RegisterBitEffects, AnalysisError> {
        crate::simplify::repeat_register_bit_effects(&self.root, &self.body, &self.latch, demand)
    }
}

/// A discovered, lifted, and validated control-flow graph with per-instruction
/// metadata.
#[derive(Clone, Debug)]
pub struct LiftedFunction {
    pub manifest: &'static ArchManifest,
    pub function: Function,
    /// Decoder and semantic metadata keyed by instruction virtual address.
    pub instructions: BTreeMap<u64, InstructionMetadata>,
}

impl LiftedFunction {
    /// Run function-level optimization passes in place.
    pub fn optimize(
        &mut self,
        config: &FunctionOptimizeConfig,
    ) -> Result<FunctionOptimizeStats, FunctionError> {
        self.function.optimize_function(self.manifest, config)
    }

    /// Thread jump trampolines and coalesce single-predecessor linear blocks.
    pub fn canonicalize_cfg(&mut self) -> Result<CfgCanonicalizeStats, FunctionError> {
        self.function.canonicalize_cfg()
    }

    /// Coalesce straight-line blocks, forward producer flags into flag
    /// consumers, fuse flag predicates into direct integer comparisons, and
    /// drop dead flag writes permitted by `config`.
    #[cfg(feature = "simplify")]
    pub fn fuse_flag_conditions(
        &mut self,
        config: &FunctionOptimizeConfig,
    ) -> Result<FunctionRewriteReport, SimplifyError> {
        crate::simplify::fuse_flag_conditions(&mut self.function, self.manifest, config)
    }
}

/// Policy controlling backwards flag-liveness narrowing in
/// [`Lifter::analyze_block_flag_demand`] and
/// [`Lifter::lift_block_with_flag_demand`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockFlagDemandOptions {
    /// Flags assumed live after the last instruction and on any side exit
    /// leaving the linear byte slice. Defaults to [`FlagDemand::ALL`].
    pub exit_demand: FlagDemand,
    /// Allow dropping flags live before a potentially faulting instruction
    /// under the assumption that fault-handler register state is unobserved.
    /// Defaults to `false` (strict architectural observation).
    pub assume_fault_state_unobserved: bool,
}

impl Default for BlockFlagDemandOptions {
    fn default() -> Self {
        Self {
            exit_demand: FlagDemand::ALL,
            assume_fault_state_unobserved: false,
        }
    }
}

impl BlockFlagDemandOptions {
    /// Construct strict options with the given `exit_demand`.
    pub const fn with_exit_demand(exit_demand: FlagDemand) -> Self {
        Self {
            exit_demand,
            assume_fault_state_unobserved: false,
        }
    }
}

/// Builder for [`Lifter`].
#[derive(Clone, Debug)]
pub struct LifterBuilder {
    arch: TargetArch,
    extensions: Option<Vec<String>>,
    segmentation: SegmentationModel,
    x86_amd_decode: bool,
    x86_suppress_empty_mask_alignment: bool,
    x86_mpx_state: bool,
    #[cfg(feature = "x86")]
    x86_shadow_stack: Option<crate::x86::ShadowStackPolicy>,
    #[cfg(feature = "x86")]
    x86_cet_ibt: bool,
    #[cfg(feature = "x86")]
    x86_descriptor_exits: bool,
    flag_demand: FlagDemand,
    #[cfg(feature = "simplify")]
    simplify: Option<SimplifyConfig>,
    #[cfg(feature = "simplify")]
    fuse_flag_conditions: bool,
    optimize_function: Option<FunctionOptimizeConfig>,
    canonicalize_cfg: bool,
    limits: ResourceLimits,
}

impl LifterBuilder {
    /// Create a builder for `arch` with the default manifest extensions
    /// enabled (all except opt-in profiles such as
    /// `arm64::ARM64_OPT_IN_FEATURES`), flat segmentation, full flag demand,
    /// standard resource limits, and no automatic post-lift rewrites.
    pub fn new(arch: TargetArch) -> Self {
        Self {
            arch,
            extensions: None,
            segmentation: SegmentationModel::Flat,
            x86_amd_decode: false,
            x86_suppress_empty_mask_alignment: false,
            x86_mpx_state: false,
            #[cfg(feature = "x86")]
            x86_shadow_stack: None,
            #[cfg(feature = "x86")]
            x86_cet_ibt: false,
            #[cfg(feature = "x86")]
            x86_descriptor_exits: false,
            flag_demand: FlagDemand::ALL,
            #[cfg(feature = "simplify")]
            simplify: None,
            #[cfg(feature = "simplify")]
            fuse_flag_conditions: false,
            optimize_function: None,
            canonicalize_cfg: false,
            limits: ResourceLimits::STANDARD,
        }
    }

    /// Restrict enabled decoder extensions to the given manifest extension
    /// names. By default every extension declared by the architecture manifest
    /// is enabled except the opt-in ones, which only an explicit list selects.
    pub fn extensions<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extensions = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// Select the guest segmentation model (flat by default). For x86,
    /// [`SegmentationModel::Architectural`] also checks 64-bit near-transfer
    /// targets against the guest's active paging mode and models FRED
    /// event-return frames and architectural state.
    pub fn segmentation(mut self, model: SegmentationModel) -> Self {
        self.segmentation = model;
        self
    }

    /// Enable AMD's x86 decoder personality (e.g. honouring `66h` operand-size
    /// overrides on 64-bit near branches). Rejected when targeting AArch64.
    pub fn x86_amd_decode(mut self, enabled: bool) -> Self {
        self.x86_amd_decode = enabled;
        self
    }

    /// Skip aligned EVEX move alignment checks when all vector lanes are
    /// masked off, as in the Bochs profile. The default retains the alignment
    /// check specified by Intel's E1 exception table.
    pub fn x86_suppress_empty_mask_alignment(mut self, enabled: bool) -> Self {
        self.x86_suppress_empty_mask_alignment = enabled;
        self
    }

    /// Include MPX state effects on x86 branches and system instructions.
    /// The lifted program reads the guest's effective MPX enable and
    /// configuration, so the effects follow the state at execution time.
    pub fn x86_mpx_state(mut self, enabled: bool) -> Self {
        self.x86_mpx_state = enabled;
        self
    }

    /// Include CET shadow-stack access in near CALL and RET using the given
    /// processor's fault order. With architectural segmentation, also model
    /// Intel far CALL/RETF, software interrupt and IRET shadow stacks,
    /// legacy hardware task switches, and vendor-specific fast system
    /// transfers. The guest supplies SSP, CET
    /// controls, the active paging or CS state, the applicable saved SSP MSRs,
    /// and the CPU's maximum linear-address width. An IST gate also uses
    /// IA32_INTERRUPT_SSP_TABLE_ADDR. Shadow-page accesses use typed services.
    #[cfg(feature = "x86")]
    pub fn x86_cet_shadow_stack(mut self, policy: Option<crate::x86::ShadowStackPolicy>) -> Self {
        self.x86_shadow_stack = policy;
        self
    }

    /// Include Intel CET tracker updates on near indirect CALL/JMP and ENDBR.
    /// With architectural segmentation, also track far CALL/JMP and supported
    /// system and software-interrupt transfers with FRED disabled. The shadow
    /// policy combines IBT with Intel far calls, returns, and interrupt shadow
    /// stacks, and with fast system shadow-stack transfers. The guest supplies IA32_U_CET,
    /// IA32_S_CET, CR4 and the active CS state. Use
    /// [`Lifter::lift_x86_cet_ibt_entry_check`] at the target's execution boundary.
    #[cfg(feature = "x86")]
    pub fn x86_cet_ibt(mut self, enabled: bool) -> Self {
        self.x86_cet_ibt = enabled;
        self
    }

    /// Include VMX and SVM intercepts for descriptor-table instructions.
    /// Requires architectural segmentation. The execution environment
    /// supplies live controls and handles the VM exit through opaque services.
    #[cfg(feature = "x86")]
    pub fn x86_descriptor_exits(mut self, enabled: bool) -> Self {
        self.x86_descriptor_exits = enabled;
        self
    }

    /// Set the default [`FlagDemand`] used by [`Lifter::lift_instruction`] and
    /// [`Lifter::lift_sequence`]. Defaults to [`FlagDemand::ALL`].
    ///
    /// [`Lifter::discover_function`] and [`Lifter::lift_repeat`] always lift
    /// with [`FlagDemand::ALL`] so intra-function and repeat-loop flag
    /// consumers never lose required flag writes; use
    /// [`Lifter::lift_block_with_flag_demand`] or
    /// [`Self::fuse_flag_conditions`] for liveness-justified flag stripping.
    pub fn flag_demand(mut self, demand: FlagDemand) -> Self {
        self.flag_demand = demand;
        self
    }

    /// Automatically run [`simplify_fragment`](crate::simplify::simplify_fragment)
    /// (with default [`SimplifyConfig`]) on every lifted fragment.
    #[cfg(feature = "simplify")]
    pub fn simplify(mut self, enabled: bool) -> Self {
        self.simplify = enabled.then(SimplifyConfig::default);
        self
    }

    /// Automatically simplify every lifted fragment using `config`.
    #[cfg(feature = "simplify")]
    pub fn simplify_config(mut self, config: SimplifyConfig) -> Self {
        self.simplify = Some(config);
        self
    }

    /// Automatically run [`crate::simplify::fuse_flag_conditions`] on functions
    /// returned by [`Lifter::discover_function`] and [`Lifter::discover_slice`].
    #[cfg(feature = "simplify")]
    pub fn fuse_flag_conditions(mut self, enabled: bool) -> Self {
        self.fuse_flag_conditions = enabled;
        self
    }

    /// Automatically run [`Function::optimize_function`] on functions returned
    /// by [`Lifter::discover_function`] and [`Lifter::discover_slice`].
    pub fn optimize_function(mut self, config: FunctionOptimizeConfig) -> Self {
        self.optimize_function = Some(config);
        self
    }

    /// Automatically run [`Function::canonicalize_cfg`] on discovered
    /// functions.
    pub fn canonicalize_cfg(mut self, enabled: bool) -> Self {
        self.canonicalize_cfg = enabled;
        self
    }

    /// Override the [`ResourceLimits`] enforced during decoding and lifting.
    pub fn limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Validate options and construct an immutable, thread-safe [`Lifter`].
    pub fn build(self) -> Result<Lifter, LifterError> {
        if self.x86_amd_decode && !self.arch.is_x86() {
            return Err(LifterError::InvalidOption(
                "x86_amd_decode is only valid for x86 targets".to_owned(),
            ));
        }
        if self.x86_suppress_empty_mask_alignment && !self.arch.is_x86() {
            return Err(LifterError::InvalidOption(
                "x86_suppress_empty_mask_alignment is only valid for x86 targets".to_owned(),
            ));
        }
        if self.x86_mpx_state && !self.arch.is_x86() {
            return Err(LifterError::InvalidOption(
                "x86_mpx_state is only valid for x86 targets".to_owned(),
            ));
        }
        #[cfg(feature = "x86")]
        if self.x86_shadow_stack.is_some() && !self.arch.is_x86() {
            return Err(LifterError::InvalidOption(
                "x86_cet_shadow_stack is only valid for x86 targets".to_owned(),
            ));
        }
        #[cfg(feature = "x86")]
        if self.x86_cet_ibt && !self.arch.is_x86() {
            return Err(LifterError::InvalidOption(
                "x86_cet_ibt is only valid for x86 targets".to_owned(),
            ));
        }
        #[cfg(feature = "x86")]
        if self.x86_descriptor_exits
            && (!self.arch.is_x86() || self.segmentation != SegmentationModel::Architectural)
        {
            return Err(LifterError::InvalidOption(
                "x86_descriptor_exits requires x86 with architectural segmentation".to_owned(),
            ));
        }

        let (backend, manifest, mode) = resolve_backend(
            self.arch,
            self.x86_amd_decode,
            self.x86_suppress_empty_mask_alignment,
        )?;
        let feature_ids = match &self.extensions {
            None => {
                let mut features = (0..manifest.extensions.len())
                    .map(|index| {
                        u16::try_from(index).map(DecodeFeature).map_err(|_| {
                            LifterError::InvalidOption("extension catalog exceeds u16".to_owned())
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                features.retain(|feature| !backend.opt_in_features().contains(feature));
                features
            }
            Some(names) => names
                .iter()
                .map(|name| {
                    manifest
                        .extensions
                        .iter()
                        .position(|extension| extension.name == name)
                        .ok_or_else(|| LifterError::UnknownExtension {
                            arch: manifest.name,
                            name: name.clone(),
                        })
                        .and_then(|index| {
                            u16::try_from(index).map(DecodeFeature).map_err(|_| {
                                LifterError::InvalidOption(
                                    "extension catalog exceeds u16".to_owned(),
                                )
                            })
                        })
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let features = EnabledFeatures::try_from_iter(feature_ids, &self.limits)
            .map_err(|error| LifterError::InvalidOption(error.to_string()))?;
        let context =
            DecodeContext::for_manifest(manifest, mode, features, NoDecodeState, &self.limits)
                .map_err(|error| LifterError::InvalidOption(error.to_string()))?;

        Ok(Lifter {
            arch: self.arch,
            backend,
            manifest,
            mode,
            context,
            segmentation: self.segmentation,
            #[cfg(feature = "x86")]
            x86_mpx_state: self.x86_mpx_state,
            #[cfg(feature = "x86")]
            x86_shadow_stack: self.x86_shadow_stack,
            #[cfg(feature = "x86")]
            x86_cet_ibt: self.x86_cet_ibt,
            #[cfg(feature = "x86")]
            x86_descriptor_exits: self.x86_descriptor_exits,
            flag_demand: self.flag_demand,
            #[cfg(feature = "simplify")]
            simplify: self.simplify,
            #[cfg(feature = "simplify")]
            fuse_flag_conditions: self.fuse_flag_conditions,
            optimize_function: self.optimize_function,
            canonicalize_cfg: self.canonicalize_cfg,
            limits: self.limits,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Backend {
    #[cfg(feature = "x86")]
    X86(crate::x86::decode::IcedX86DecoderWithOptions),
    #[cfg(feature = "arm64")]
    AArch64,
    #[cfg(not(any(feature = "x86", feature = "arm64")))]
    #[allow(dead_code)]
    Uninhabited(std::convert::Infallible),
}

impl Backend {
    /// Decode features a default lifter leaves disabled.
    fn opt_in_features(&self) -> &'static [DecodeFeature] {
        match self {
            #[cfg(feature = "arm64")]
            Backend::AArch64 => crate::arm64::ARM64_OPT_IN_FEATURES,
            #[allow(unreachable_patterns)]
            _ => &[],
        }
    }
}

fn resolve_backend(
    arch: TargetArch,
    x86_amd_decode: bool,
    x86_suppress_empty_mask_alignment: bool,
) -> Result<(Backend, &'static ArchManifest, CpuMode), LifterError> {
    match arch {
        TargetArch::X86_64 | TargetArch::X86_32 | TargetArch::X86_16 => {
            #[cfg(feature = "x86")]
            {
                let mode = match arch {
                    TargetArch::X86_64 => crate::x86::LONG64,
                    TargetArch::X86_32 => crate::x86::PROT32,
                    TargetArch::X86_16 => crate::x86::REAL16,
                    TargetArch::AArch64 => unreachable!(),
                };
                Ok((
                    Backend::X86(x86_decoder(
                        x86_amd_decode,
                        x86_suppress_empty_mask_alignment,
                    )),
                    &crate::x86::X86_MANIFEST,
                    mode,
                ))
            }
            #[cfg(not(feature = "x86"))]
            {
                let _ = (x86_amd_decode, x86_suppress_empty_mask_alignment);
                Err(LifterError::FeatureNotEnabled {
                    arch,
                    feature: "x86",
                })
            }
        }
        TargetArch::AArch64 => {
            #[cfg(feature = "arm64")]
            {
                let _ = (x86_amd_decode, x86_suppress_empty_mask_alignment);
                Ok((
                    Backend::AArch64,
                    &crate::arm64::ARM64_MANIFEST,
                    crate::arm64::A64,
                ))
            }
            #[cfg(not(feature = "arm64"))]
            {
                let _ = (x86_amd_decode, x86_suppress_empty_mask_alignment);
                Err(LifterError::FeatureNotEnabled {
                    arch,
                    feature: "arm64",
                })
            }
        }
    }
}

/// Immutable, thread-safe instruction and function lifter.
#[derive(Clone, Debug)]
pub struct Lifter {
    arch: TargetArch,
    backend: Backend,
    manifest: &'static ArchManifest,
    mode: CpuMode,
    context: DecodeContext<NoDecodeState>,
    segmentation: SegmentationModel,
    #[cfg(feature = "x86")]
    x86_mpx_state: bool,
    #[cfg(feature = "x86")]
    x86_shadow_stack: Option<crate::x86::ShadowStackPolicy>,
    #[cfg(feature = "x86")]
    x86_cet_ibt: bool,
    #[cfg(feature = "x86")]
    x86_descriptor_exits: bool,
    flag_demand: FlagDemand,
    #[cfg(feature = "simplify")]
    simplify: Option<SimplifyConfig>,
    #[cfg(feature = "simplify")]
    fuse_flag_conditions: bool,
    optimize_function: Option<FunctionOptimizeConfig>,
    canonicalize_cfg: bool,
    limits: ResourceLimits,
}

impl Lifter {
    /// Create a lifter for `arch` with default options.
    pub fn new(arch: TargetArch) -> Result<Self, LifterError> {
        Self::builder(arch).build()
    }

    /// Configure a lifter for `arch` using [`LifterBuilder`].
    pub fn builder(arch: TargetArch) -> LifterBuilder {
        LifterBuilder::new(arch)
    }

    /// Create an x86-64 (`LONG64`) lifter with default options.
    pub fn x86_64() -> Result<Self, LifterError> {
        Self::new(TargetArch::X86_64)
    }

    /// Create a 32-bit x86 (`PROT32`) lifter with default options.
    pub fn x86_32() -> Result<Self, LifterError> {
        Self::new(TargetArch::X86_32)
    }

    /// Create a 16-bit x86 (`REAL16`) lifter with default options.
    pub fn x86_16() -> Result<Self, LifterError> {
        Self::new(TargetArch::X86_16)
    }

    /// Create an AArch64 (`A64`) lifter with default options.
    pub fn aarch64() -> Result<Self, LifterError> {
        Self::new(TargetArch::AArch64)
    }

    /// Selected target architecture and mode.
    pub fn arch(&self) -> TargetArch {
        self.arch
    }

    /// Static architecture manifest backing this lifter.
    pub fn manifest(&self) -> &'static ArchManifest {
        self.manifest
    }

    /// Active CPU mode.
    pub fn mode(&self) -> CpuMode {
        self.mode
    }

    /// Active decode context.
    pub fn decode_context(&self) -> &DecodeContext<NoDecodeState> {
        &self.context
    }

    /// Active segmentation model.
    pub fn segmentation(&self) -> SegmentationModel {
        self.segmentation
    }

    /// Default flag demand used by [`Self::lift_instruction`] and
    /// [`Self::lift_sequence`].
    pub fn flag_demand(&self) -> FlagDemand {
        self.flag_demand
    }

    /// Maximum instruction byte length accepted by this target's decoder.
    pub fn max_instruction_bytes(&self) -> usize {
        self.arch.max_instruction_bytes()
    }

    /// Decode, lift, validate, and optionally simplify a single instruction at
    /// `address` using this lifter's configured [`FlagDemand`].
    pub fn lift_instruction(
        &self,
        bytes: &[u8],
        address: u64,
    ) -> Result<LiftedInstruction, LifterError> {
        self.lift_instruction_with_flag_demand(bytes, address, self.flag_demand)
    }

    /// Lift the CET entry guard for an ordinary target's linear address.
    /// Execute it after target fetch and instruction-breakpoint checks, before
    /// opcode faults such as #UD and #NM (Intel SDM Vol. 1 §18.3.7.2). On
    /// fallthrough, continue with the target instruction. Mode-matching ENDBR,
    /// INT1, INT3, and successful `ENCLU[ERESUME]` are exempt. When the legacy
    /// bitmap is enabled, the guest-linear memory backend applies the address
    /// and paging checks for the current CPL. Outside 64-bit code, EFER_LMA
    /// selects the bitmap address width.
    #[cfg(feature = "x86")]
    pub fn lift_x86_cet_ibt_entry_check(&self, address: u64) -> Result<Fragment, LifterError> {
        if !self.x86_cet_ibt {
            return Err(LifterError::InvalidOption(
                "the CET entry guard requires x86_cet_ibt".to_owned(),
            ));
        }
        let target = IbtEntryCheck { address };
        let mut emitter = RtlEmitter::new().with_segmentation_model(self.segmentation);
        emitter.set_instruction_origin(InstructionOrigin {
            architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
                id: self.manifest.id.0,
                name: self.manifest.name.to_owned(),
            }),
            address: OriginOptional::Known(address),
            ..InstructionOrigin::default()
        });
        let mut state = NoState;
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: self.manifest,
            mode: self.mode,
            profile: self.profile()?,
            insn_va: address,
            next_va: target.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        let control = crate::x86::lift_cet_ibt_entry_check(&mut ctx, &target, &self.limits)
            .map_err(LifterError::Lift)?;
        let fragment = emitter.finish(control);
        fragment.validate().map_err(LifterError::InvalidRtl)?;
        Ok(fragment)
    }

    /// Decode, lift, validate, and optionally simplify a single instruction at
    /// `address` with an explicit [`FlagDemand`] override.
    pub fn lift_instruction_with_flag_demand(
        &self,
        bytes: &[u8],
        address: u64,
        demand: FlagDemand,
    ) -> Result<LiftedInstruction, LifterError> {
        if bytes.is_empty() {
            return Err(LifterError::EmptyInput);
        }
        #[allow(unused_mut)]
        let mut lifted = self.lift_raw_instruction(bytes, address, demand)?;
        #[cfg(feature = "simplify")]
        if let Some(config) = &self.simplify {
            SimplifyContext::new(config.clone())
                .simplify_fragment(&mut lifted.fragment)
                .map_err(LifterError::Simplify)?;
        }
        Ok(lifted)
    }

    fn lift_raw_instruction(
        &self,
        bytes: &[u8],
        address: u64,
        demand: FlagDemand,
    ) -> Result<LiftedInstruction, LifterError> {
        match self.backend {
            #[cfg(feature = "x86")]
            Backend::X86(decoder) => {
                self.lift_one(&decoder, bytes, address, demand, lift_x86, describe_x86)
            }
            #[cfg(feature = "arm64")]
            Backend::AArch64 => self.lift_one(
                &crate::arm64::decode::Farm64Decoder,
                bytes,
                address,
                demand,
                lift_aarch64,
                describe_aarch64,
            ),
            #[cfg(not(any(feature = "x86", feature = "arm64")))]
            Backend::Uninhabited(never) => {
                let _ = (bytes, address, demand);
                match never {}
            }
        }
    }

    /// Compute the backwards-liveness [`FlagDemand`] for every instruction in a
    /// linear byte slice without emitting RTL.
    pub fn analyze_block_flag_demand(
        &self,
        bytes: &[u8],
        start_address: u64,
        options: BlockFlagDemandOptions,
    ) -> Result<Vec<(InstructionMetadata, FlagDemand)>, LifterError> {
        self.plan_block_flag_demand(bytes, start_address, options)
    }

    /// Decode a linear block, compute exact conservative backwards flag
    /// liveness according to `options`, and lift each instruction with only its
    /// demanded flags.
    pub fn lift_block_with_flag_demand(
        &self,
        bytes: &[u8],
        start_address: u64,
        options: BlockFlagDemandOptions,
    ) -> Result<Vec<LiftedInstruction>, LifterError> {
        let planned = self.plan_block_flag_demand(bytes, start_address, options)?;
        let mut out = Vec::with_capacity(planned.len());
        let mut offset = 0usize;
        for (metadata, demand) in planned {
            let va = metadata.address;
            let len = metadata.length;
            let lifted =
                self.lift_instruction_with_flag_demand(&bytes[offset..offset + len], va, demand)?;
            offset += len;
            out.push(lifted);
        }
        Ok(out)
    }

    fn plan_block_flag_demand(
        &self,
        bytes: &[u8],
        start_address: u64,
        options: BlockFlagDemandOptions,
    ) -> Result<Vec<(InstructionMetadata, FlagDemand)>, LifterError> {
        match self.backend {
            #[cfg(feature = "x86")]
            Backend::X86(decoder) => self.plan_block_with(
                &decoder,
                bytes,
                start_address,
                options,
                describe_x86,
                |insn| infer_x86_block_flag_info(insn, self.segmentation, &self.limits),
            ),
            #[cfg(feature = "arm64")]
            Backend::AArch64 => {
                let profile = self.profile()?;
                self.plan_block_with(
                    &crate::arm64::decode::Farm64Decoder,
                    bytes,
                    start_address,
                    options,
                    describe_aarch64,
                    |insn| {
                        infer_aarch64_block_flag_info(
                            insn,
                            self.manifest,
                            self.mode,
                            profile,
                            &self.limits,
                        )
                    },
                )
            }
            #[cfg(not(any(feature = "x86", feature = "arm64")))]
            Backend::Uninhabited(never) => {
                let _ = (bytes, start_address, options);
                match never {}
            }
        }
    }

    /// Linearly decode and lift every instruction in `bytes` starting at
    /// `start_address`.
    pub fn lift_sequence(
        &self,
        bytes: &[u8],
        start_address: u64,
    ) -> Result<Vec<LiftedInstruction>, LifterError> {
        let mut out = Vec::new();
        let mut offset = 0usize;
        while offset < bytes.len() {
            let va = start_address.checked_add(offset as u64).ok_or_else(|| {
                LifterError::InvalidOption("sequence address overflow".to_owned())
            })?;
            let lifted = self.lift_instruction(&bytes[offset..], va)?;
            let len = lifted.metadata.length;
            if len == 0 {
                return Err(LifterError::InvalidOption(
                    "decoded zero-length instruction".to_owned(),
                ));
            }
            offset += len;
            out.push(lifted);
        }
        Ok(out)
    }

    /// Decode and lift a `REP`-prefixed instruction into its `(root, body,
    /// latch)` fragments. Returns `Ok(None)` when the decoded instruction is
    /// not a repeat instruction.
    pub fn lift_repeat(
        &self,
        bytes: &[u8],
        address: u64,
    ) -> Result<Option<LiftedRepeat>, LifterError> {
        if bytes.is_empty() {
            return Err(LifterError::EmptyInput);
        }
        match self.backend {
            #[cfg(feature = "x86")]
            Backend::X86(decoder) => {
                self.lift_repeat_with(&decoder, bytes, address, lift_x86, describe_x86)
            }
            #[cfg(feature = "arm64")]
            Backend::AArch64 => self.lift_repeat_with(
                &crate::arm64::decode::Farm64Decoder,
                bytes,
                address,
                lift_aarch64,
                describe_aarch64,
            ),
            #[cfg(not(any(feature = "x86", feature = "arm64")))]
            Backend::Uninhabited(never) => {
                let _ = (bytes, address);
                match never {}
            }
        }
    }

    /// Discover and lift all blocks reachable from `entry` inside `image`.
    pub fn discover_function(
        &self,
        image: &dyn ImageReader,
        entry: u64,
        config: &CfgLiftConfig,
    ) -> Result<LiftedFunction, LifterError> {
        let mut config = config.clone();
        config.segmentation_model = self.segmentation;
        let mut lifted = self.discover_raw_function(image, entry, &config)?;

        #[cfg(feature = "simplify")]
        if self.fuse_flag_conditions {
            let opt_config = self.optimize_function.clone().unwrap_or_default();
            let simplify_config = self.simplify.clone().unwrap_or_default();
            SimplifyContext::new(simplify_config)
                .fuse_flag_conditions(&mut lifted.function, self.manifest, &opt_config)
                .map_err(LifterError::Simplify)?;
            return Ok(lifted);
        }

        #[cfg(feature = "simplify")]
        if let Some(simplify_config) = &self.simplify {
            SimplifyContext::new(simplify_config.clone())
                .simplify_function_unsummarized(&mut lifted.function)
                .map_err(LifterError::Simplify)?;
        }
        if let Some(opt_config) = &self.optimize_function {
            lifted
                .function
                .optimize_function(self.manifest, opt_config)
                .map_err(LifterError::Function)?;
        }
        if self.canonicalize_cfg {
            lifted
                .function
                .canonicalize_cfg()
                .map_err(LifterError::Function)?;
        }
        Ok(lifted)
    }

    fn discover_raw_function(
        &self,
        image: &dyn ImageReader,
        entry: u64,
        config: &CfgLiftConfig,
    ) -> Result<LiftedFunction, LifterError> {
        match self.backend {
            #[cfg(feature = "x86")]
            Backend::X86(decoder) => {
                self.discover_with(&decoder, image, entry, config, lift_x86, describe_x86)
            }
            #[cfg(feature = "arm64")]
            Backend::AArch64 => self.discover_with(
                &crate::arm64::decode::Farm64Decoder,
                image,
                entry,
                config,
                lift_aarch64,
                describe_aarch64,
            ),
            #[cfg(not(any(feature = "x86", feature = "arm64")))]
            Backend::Uninhabited(never) => {
                let _ = (image, entry, config);
                match never {}
            }
        }
    }

    /// Convenience wrapper over [`Self::discover_function`] that maps `bytes`
    /// at `base_address` and scopes CFG discovery to that slice.
    pub fn discover_slice(
        &self,
        bytes: &[u8],
        base_address: u64,
        entry: u64,
    ) -> Result<LiftedFunction, LifterError> {
        let image = SliceImage::new(base_address, bytes)?;
        let config = CfgLiftConfig {
            address_range: Some(image.range()),
            max_instruction_bytes: self.max_instruction_bytes(),
            decode_limits: self.limits,
            segmentation_model: self.segmentation,
            ..CfgLiftConfig::default()
        };
        self.discover_function(&image, entry, &config)
    }

    #[cfg(any(feature = "x86", feature = "arm64"))]
    fn profile(&self) -> Result<architectura_core::ModeProfile, LifterError> {
        let profile = match self.backend {
            #[cfg(feature = "x86")]
            Backend::X86(_) => crate::x86::profile_of(self.mode),
            #[cfg(feature = "arm64")]
            Backend::AArch64 => crate::arm64::profile_of(self.mode),
        };
        profile.ok_or_else(|| LifterError::InvalidOption("mode has no profile".to_owned()))
    }

    #[cfg(any(feature = "x86", feature = "arm64"))]
    fn lift_one<D>(
        &self,
        decoder: &D,
        bytes: &[u8],
        address: u64,
        demand: FlagDemand,
        lift: LiftFn<D::Insn>,
        describe: fn(&D::Insn) -> InstructionMetadata,
    ) -> Result<LiftedInstruction, LifterError>
    where
        D: Decoder<State = NoDecodeState>,
    {
        let insn = decoder
            .decode(bytes, address, &self.context)
            .map_err(LifterError::Decode)?
            .instruction;
        let metadata = describe(&insn);
        let exact_bytes = bytes.get(..metadata.length).ok_or_else(|| {
            LifterError::InvalidOption("decoder consumed past the input buffer".to_owned())
        })?;
        let mut emitter = RtlEmitter::new()
            .with_segmentation_model(self.segmentation)
            .with_flag_demand(demand);
        emitter.set_instruction_origin(InstructionOrigin {
            architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
                id: self.manifest.id.0,
                name: self.manifest.name.to_owned(),
            }),
            decode_context: OriginOptional::Known(
                self.context
                    .fingerprint(self.manifest, &self.limits)
                    .map_err(|error| LifterError::InvalidOption(error.to_string()))?,
            ),
            address: OriginOptional::Known(address),
            exact_bytes: OriginOptional::Known(exact_bytes.to_vec()),
            mnemonic: OriginOptional::Known(insn.mnemonic_label()),
            ..InstructionOrigin::default()
        });
        let mut state = NoState;
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: self.manifest,
            mode: self.mode,
            profile: self.profile()?,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        let control = self
            .lift_with_state(lift, &insn, &mut ctx)
            .map_err(LifterError::Lift)?;
        let fragment = emitter.finish(control);
        fragment.validate().map_err(LifterError::InvalidRtl)?;
        Ok(LiftedInstruction { metadata, fragment })
    }

    #[cfg(any(feature = "x86", feature = "arm64"))]
    fn lift_repeat_with<D>(
        &self,
        decoder: &D,
        bytes: &[u8],
        address: u64,
        lift: LiftFn<D::Insn>,
        describe: fn(&D::Insn) -> InstructionMetadata,
    ) -> Result<Option<LiftedRepeat>, LifterError>
    where
        D: Decoder<State = NoDecodeState>,
    {
        let insn = decoder
            .decode(bytes, address, &self.context)
            .map_err(LifterError::Decode)?
            .instruction;
        let metadata = describe(&insn);
        let exact_bytes = bytes.get(..metadata.length).ok_or_else(|| {
            LifterError::InvalidOption("decoder consumed past the input buffer".to_owned())
        })?;
        let profile = self.profile()?;
        let mut root_emitter = RtlEmitter::new().with_segmentation_model(self.segmentation);
        root_emitter.set_instruction_execution_root(InstructionExecutionGroupId::new(1));
        root_emitter.set_instruction_origin(InstructionOrigin {
            architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
                id: self.manifest.id.0,
                name: self.manifest.name.to_owned(),
            }),
            decode_context: OriginOptional::Known(
                self.context
                    .fingerprint(self.manifest, &self.limits)
                    .map_err(|error| LifterError::InvalidOption(error.to_string()))?,
            ),
            address: OriginOptional::Known(address),
            exact_bytes: OriginOptional::Known(exact_bytes.to_vec()),
            mnemonic: OriginOptional::Known(insn.mnemonic_label()),
            ..InstructionOrigin::default()
        });
        let mut state = NoState;
        let control = {
            let mut ctx = LiftCtx {
                emitter: &mut root_emitter,
                arch: self.manifest,
                mode: self.mode,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            self.lift_with_state(lift, &insn, &mut ctx)
                .map_err(LifterError::Lift)?
        };
        let root = root_emitter.finish(control);
        root.validate().map_err(LifterError::InvalidRtl)?;
        if root.control.repeat().is_none() {
            return Ok(None);
        }

        let lift_part = |part: RepeatProgramPart| -> Result<Fragment, LifterError> {
            let mut emitter = RtlEmitter::new().with_segmentation_model(self.segmentation);
            let mut part_state = NoState;
            let mut ctx = LiftCtx {
                emitter: &mut emitter,
                arch: self.manifest,
                mode: self.mode,
                profile,
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut part_state,
            };
            let fragment = lift_repeat_part(&root, part, &mut ctx, &insn, &self.limits)
                .map_err(LifterError::RepeatPart)?;
            fragment.validate().map_err(LifterError::InvalidRtl)?;
            Ok(fragment)
        };

        #[allow(unused_mut)]
        let mut body = lift_part(RepeatProgramPart::Body)?;
        #[allow(unused_mut)]
        let mut latch = lift_part(RepeatProgramPart::Latch)?;
        #[allow(unused_mut)]
        let mut root = root;
        #[cfg(feature = "simplify")]
        if let Some(config) = &self.simplify {
            let mut ctx = SimplifyContext::new(config.clone());
            ctx.simplify_fragment(&mut root)
                .map_err(LifterError::Simplify)?;
            ctx.simplify_fragment(&mut body)
                .map_err(LifterError::Simplify)?;
            ctx.simplify_fragment(&mut latch)
                .map_err(LifterError::Simplify)?;
        }
        Ok(Some(LiftedRepeat {
            metadata,
            root,
            body,
            latch,
        }))
    }

    #[cfg(any(feature = "x86", feature = "arm64"))]
    fn plan_block_with<D>(
        &self,
        decoder: &D,
        bytes: &[u8],
        start_address: u64,
        options: BlockFlagDemandOptions,
        describe: fn(&D::Insn) -> InstructionMetadata,
        infer: impl Fn(&D::Insn) -> BlockFlagInfo,
    ) -> Result<Vec<(InstructionMetadata, FlagDemand)>, LifterError>
    where
        D: Decoder<State = NoDecodeState>,
    {
        let mut decoded = Vec::new();
        let mut offset = 0usize;
        while offset < bytes.len() {
            let va = start_address
                .checked_add(offset as u64)
                .ok_or_else(|| LifterError::InvalidOption("block address overflow".to_owned()))?;
            let insn = decoder
                .decode(&bytes[offset..], va, &self.context)
                .map_err(LifterError::Decode)?
                .instruction;
            let metadata = describe(&insn);
            if metadata.length == 0 {
                return Err(LifterError::InvalidOption(
                    "decoded zero-length instruction".to_owned(),
                ));
            }
            if offset + metadata.length > bytes.len() {
                return Err(LifterError::InvalidOption(
                    "decoder consumed past the input buffer".to_owned(),
                ));
            }
            let info = infer(&insn);
            offset += metadata.length;
            decoded.push((metadata, info));
        }

        let mut demands = vec![FlagDemand::ALL; decoded.len()];
        let mut live = options.exit_demand;
        let last = decoded.len().saturating_sub(1);
        for (index, (metadata, info)) in decoded.iter().enumerate().rev() {
            if index < last && metadata.flow != FlowClass::Sequential {
                live = live.union(options.exit_demand);
            }
            demands[index] = if info.effects.unbounded {
                FlagDemand::ALL
            } else {
                live
            };
            live = if info.may_fault && !options.assume_fault_state_unobserved {
                FlagDemand::ALL
            } else {
                live.difference(info.effects.kills())
                    .union(info.effects.uses())
            };
        }

        Ok(decoded
            .into_iter()
            .zip(demands)
            .map(|((metadata, _), demand)| (metadata, demand))
            .collect())
    }

    #[cfg(any(feature = "x86", feature = "arm64"))]
    fn discover_with<D>(
        &self,
        decoder: &D,
        image: &dyn ImageReader,
        entry: u64,
        config: &CfgLiftConfig,
        lift: LiftFn<D::Insn>,
        describe: fn(&D::Insn) -> InstructionMetadata,
    ) -> Result<LiftedFunction, LifterError>
    where
        D: Decoder<State = NoDecodeState>,
    {
        let mut instructions = BTreeMap::new();
        let outcome = lift_reachable_stateless(
            decoder,
            image,
            self.manifest,
            entry,
            self.context.clone(),
            config,
            |insn: &D::Insn, ctx: &mut LiftCtx<'_, RtlEmitter>| {
                instructions.insert(insn.address(), describe(insn));
                self.lift_with_state(lift, insn, ctx)
            },
        )
        .map_err(|failure| LifterError::Cfg(Box::new(failure)))?;

        Ok(LiftedFunction {
            manifest: self.manifest,
            function: outcome.function,
            instructions,
        })
    }

    #[cfg(any(feature = "x86", feature = "arm64"))]
    fn lift_with_state<I>(
        &self,
        lift: LiftFn<I>,
        insn: &I,
        ctx: &mut LiftCtx<'_, RtlEmitter>,
    ) -> Result<SemanticControl<<RtlEmitter as IrEmitter>::Value>, LiftError> {
        #[cfg(feature = "x86")]
        if self.x86_mpx_state
            || self.x86_shadow_stack.is_some()
            || self.x86_cet_ibt
            || self.x86_descriptor_exits
        {
            let mut state = crate::x86::X86State {
                mpx: self.x86_mpx_state,
                shadow_stack: self.x86_shadow_stack,
                cet_ibt: self.x86_cet_ibt,
            };
            let mut guest_state = crate::x86::X86DescriptorExitState(state);
            let arch_state: &mut dyn architectura_core::ArchState = if self.x86_descriptor_exits {
                &mut guest_state
            } else {
                &mut state
            };
            let mut x86_ctx = LiftCtx {
                emitter: &mut *ctx.emitter,
                arch: ctx.arch,
                mode: ctx.mode,
                profile: ctx.profile,
                insn_va: ctx.insn_va,
                next_va: ctx.next_va,
                image: ctx.image,
                binary_mode: ctx.binary_mode,
                arch_state,
            };
            return lift(insn, &mut x86_ctx, &self.limits);
        }
        lift(insn, ctx, &self.limits)
    }
}

/// A pre-execution check can run before a target has a successful decode.
/// The VM requires an instruction extent, and the guard uses neither the
/// synthetic length nor the next address as architectural inputs.
#[cfg(feature = "x86")]
struct IbtEntryCheck {
    address: u64,
}

#[cfg(feature = "x86")]
impl InsnView for IbtEntryCheck {
    fn operand_count(&self) -> usize {
        0
    }

    fn operand(&self, _: usize) -> architectura_core::OperandView {
        unreachable!("the CET entry guard has no operands")
    }

    fn operand_width(&self) -> u16 {
        32
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        1
    }

    fn address(&self) -> u64 {
        self.address
    }

    fn next_address(&self) -> u64 {
        self.address.wrapping_add(1)
    }
}

#[cfg(any(feature = "x86", feature = "arm64"))]
#[derive(Clone, Copy, Debug)]
struct BlockFlagInfo {
    effects: FlagEffects,
    may_fault: bool,
}

#[cfg(any(feature = "x86", feature = "arm64"))]
impl BlockFlagInfo {
    const CONSERVATIVE: Self = Self {
        effects: FlagEffects {
            reads: FlagDemand::ALL,
            writes: FlagDemand::NONE,
            undefined: FlagDemand::NONE,
            always_defined: FlagDemand::NONE,
            unbounded: true,
        },
        may_fault: true,
    };
}

#[cfg(any(feature = "x86", feature = "arm64"))]
fn summary_to_block_flag_info(
    summary: &ProgramEffectSummary,
    manifest: &ArchManifest,
) -> BlockFlagInfo {
    let mut effects = summary.flag_effects_mask(&manifest.flag_model);
    let opaque_or_call_control = summary.control_effects.iter().any(|(effect, _)| {
        matches!(
            effect,
            ProgramControlEffect::Call
                | ProgramControlEffect::OpaqueDirectCall
                | ProgramControlEffect::OpaqueIndirectCall
                | ProgramControlEffect::OpaqueUnknown
        )
    });
    if opaque_or_call_control {
        effects.unbounded = true;
    }
    let may_fault = !summary.fault_effects.is_empty()
        || !summary.memory_effects.is_empty()
        || summary
            .unknown_dimensions
            .contains(EffectDimensions::FAULTS)
        || summary
            .unknown_dimensions
            .contains(EffectDimensions::MEMORY)
        || summary.control_effects.iter().any(|(effect, _)| {
            matches!(
                effect,
                ProgramControlEffect::Trap
                    | ProgramControlEffect::Fault
                    | ProgramControlEffect::Stop
                    | ProgramControlEffect::OpaqueUnknown
            )
        });
    BlockFlagInfo { effects, may_fault }
}

#[cfg(feature = "x86")]
fn infer_x86_block_flag_info(
    insn: &crate::x86::decode::IcedInsn,
    segmentation: SegmentationModel,
    limits: &ResourceLimits,
) -> BlockFlagInfo {
    use architectura_core::OperandView;

    if segmentation != SegmentationModel::Flat {
        return BlockFlagInfo::CONSERVATIVE;
    }
    let Some(index) = insn.semantic_index() else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    let Some(entry) = crate::x86::X86_SEMANTICS.get(usize::from(index.get())) else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    if crate::x86::x87_projection::owns(entry.mnemonic) {
        return BlockFlagInfo::CONSERVATIVE;
    }
    let has_mmx = (0..insn.operand_count()).any(|i| {
        matches!(insn.operand(i), OperandView::Register(reg) if crate::x86::regmap::is_mmx(reg))
    });
    let memory_destination = matches!(insn.operand(0), OperandView::Memory(_));
    let needs_atomic = (entry.mnemonic == "XCHG" && memory_destination) || insn.has_lock_prefix();
    let program = if has_mmx {
        crate::x86::programs::mmx_program_for(entry.mnemonic)
    } else if needs_atomic {
        crate::x86::programs::atomic_program_for(entry.mnemonic)
    } else {
        crate::x86::programs::program_for(entry.mnemonic).or(entry.program)
    };
    let Some(program) = program else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    let Ok(summary) = infer_program_effects_for_insn_with_limits(program, insn, entry, limits)
    else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    summary_to_block_flag_info(&summary, &crate::x86::X86_MANIFEST)
}

#[cfg(feature = "arm64")]
const fn cond_flag_reads(cond: architectura_core::Cond) -> FlagDemand {
    use architectura_core::{Cond, Flag};

    match cond {
        Cond::Always => FlagDemand::NONE,
        Cond::Eq | Cond::Ne => FlagDemand::only(Flag::Zero),
        Cond::Neg | Cond::Pos => FlagDemand::only(Flag::Sign),
        Cond::Ovf | Cond::NoOvf => FlagDemand::only(Flag::Overflow),
        Cond::ParityEven | Cond::ParityOdd => FlagDemand::only(Flag::Parity),
        Cond::ULt | Cond::UGe => FlagDemand::only(Flag::Carry),
        Cond::ULe | Cond::UGt => FlagDemand::only(Flag::Carry).with(Flag::Zero),
        Cond::SLt | Cond::SGe => FlagDemand::only(Flag::Sign).with(Flag::Overflow),
        Cond::SLe | Cond::SGt => FlagDemand::only(Flag::Sign)
            .with(Flag::Overflow)
            .with(Flag::Zero),
    }
}

#[cfg(feature = "arm64")]
fn infer_aarch64_block_flag_info(
    insn: &crate::arm64::decode::FarmInsn,
    manifest: &'static ArchManifest,
    mode: CpuMode,
    profile: architectura_core::ModeProfile,
    limits: &ResourceLimits,
) -> BlockFlagInfo {
    use crate::arm64::decode::{conditional_branch_metadata, ConditionalBranchPredicate};
    use architectura_core::ValidatedInsn;

    let native = insn.instruction();
    let Some(index) = crate::arm64::decode::sem_index(native) else {
        if let Some(branch) = conditional_branch_metadata(native) {
            let reads = match branch.predicate {
                ConditionalBranchPredicate::Flags(cond) => cond_flag_reads(cond),
                ConditionalBranchPredicate::Zero { .. }
                | ConditionalBranchPredicate::Bit { .. } => FlagDemand::NONE,
            };
            return BlockFlagInfo {
                effects: FlagEffects {
                    reads,
                    ..FlagEffects::default()
                },
                may_fault: false,
            };
        }
        if insn.flow_control() == FlowClass::UnconditionalBranch
            && native.mnemonic() == farm64::Mnemonic::B
        {
            return BlockFlagInfo {
                effects: FlagEffects::default(),
                may_fault: false,
            };
        }
        return BlockFlagInfo::CONSERVATIVE;
    };
    let Some(entry) = crate::arm64::ARM64_SEMANTICS.get(usize::from(index.get())) else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    let Ok(mut validated) = ValidatedInsn::new(manifest, mode, &profile, insn, limits) else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    if crate::arm64::ordinary_memory::unallocated_prefetch(entry.mnemonic, &validated) {
        return BlockFlagInfo {
            effects: FlagEffects::default(),
            may_fault: false,
        };
    }
    if crate::arm64::limited_order::instruction_for(entry.mnemonic, &validated).is_some() {
        return BlockFlagInfo::CONSERVATIVE;
    }
    if let Some(address) =
        crate::arm64::ordinary_memory::address_operands(entry.mnemonic, &validated)
        && validated
            .append_program_operands(manifest, &profile, &address, limits)
            .is_err()
    {
        return BlockFlagInfo::CONSERVATIVE;
    }
    if let Some(writeback) =
        crate::arm64::ordinary_memory::structured_writeback_operands(entry.mnemonic, &validated)
    {
        if validated
            .append_program_operands(manifest, &profile, &writeback, limits)
            .is_err()
        {
            return BlockFlagInfo::CONSERVATIVE;
        }
        validated.use_structured_writeback_in_program();
    }
    if let Some(sp) = crate::arm64::unprivileged::address_operand(entry.mnemonic, &validated)
        && validated
            .append_program_operands(manifest, &profile, &[sp], limits)
            .is_err()
    {
        return BlockFlagInfo::CONSERVATIVE;
    }
    let vector_overlap = manifest
        .register_file
        .bank_of(crate::arm64::regmap::scalable_vector(0).id)
        .is_some_and(|bank| bank.widths.contains(&crate::arm64::sve::MAX_VL_BITS));
    let program = if let Some(prog) =
        crate::arm64::scalable::program_for_view(&validated, vector_overlap)
    {
        Some(prog)
    } else if vector_overlap
        && let Some(prog) = crate::arm64::vector_state::program_for_view(&validated, entry)
    {
        Some(prog)
    } else if validated.vector_shape().is_none()
        && validated.operand_register_extension(2).is_some()
        && let Some(prog) = crate::arm64::programs::extended_register_program_for(entry.mnemonic)
    {
        Some(prog)
    } else if validated.vector_shape().is_none()
        && validated.operand_register_shift(2).is_some()
        && let Some(prog) = crate::arm64::programs::shifted_register_program_for(entry.mnemonic)
    {
        Some(prog)
    } else {
        crate::arm64::programs::program_for(entry.mnemonic).or(entry.program)
    };
    let Some(program) = program else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    let Ok(summary) =
        infer_program_effects_for_insn_with_limits(program, &validated, entry, limits)
    else {
        return BlockFlagInfo::CONSERVATIVE;
    };
    summary_to_block_flag_info(&summary, manifest)
}

#[cfg(any(feature = "x86", feature = "arm64"))]
type LiftFn<I> =
    for<'ctx> fn(
        &I,
        &mut LiftCtx<'ctx, RtlEmitter>,
        &ResourceLimits,
    ) -> Result<SemanticControl<<RtlEmitter as IrEmitter>::Value>, LiftError>;

#[cfg(feature = "x86")]
fn x86_decoder(
    amd_decode: bool,
    suppress_empty_mask_alignment: bool,
) -> crate::x86::decode::IcedX86DecoderWithOptions {
    use crate::x86::decode::IcedX86DecoderWithOptions as Options;

    let mut options = 0;
    if amd_decode {
        options |= Options::AMD.0;
    }
    if suppress_empty_mask_alignment {
        options |= Options::SUPPRESS_EMPTY_MASK_ALIGNMENT.0;
    }
    Options(options)
}

#[cfg(feature = "x86")]
fn describe_x86(insn: &crate::x86::decode::IcedInsn) -> InstructionMetadata {
    use iced_x86::Formatter as _;

    let native = insn.instruction();
    let disassembly = insn.supplemental_disassembly().unwrap_or_else(|| {
        let mut disassembly = String::new();
        let mut formatter = iced_x86::IntelFormatter::new();
        formatter.options_mut().set_first_operand_char_index(0);
        formatter.format(native, &mut disassembly);
        disassembly
    });
    let entry = insn
        .semantic_index()
        .and_then(|index| crate::x86::X86_SEMANTICS.get(usize::from(index.get())));
    InstructionMetadata {
        address: insn.address(),
        length: native.len(),
        mnemonic: insn.mnemonic_name(),
        disassembly,
        flow: insn.flow_control(),
        semantic_row: entry.map(|row| row.mnemonic),
        fidelity: entry.map_or(
            SemanticFidelity::UNKNOWN,
            crate::x86::coverage::audited_fidelity,
        ),
        native_op: crate::x86::native_op::for_instruction(insn),
    }
}

#[cfg(feature = "x86")]
fn lift_x86(
    insn: &crate::x86::decode::IcedInsn,
    ctx: &mut LiftCtx<'_, RtlEmitter>,
    limits: &ResourceLimits,
) -> Result<SemanticControl<<RtlEmitter as IrEmitter>::Value>, LiftError> {
    let index = insn.semantic_index().ok_or_else(|| {
        LiftError::unsupported(
            insn.mnemonic_name(),
            UnsupportedSemanticsReason::MissingProgram,
        )
    })?;
    let entry = architectura_core::lookup_checked(crate::x86::X86_SEMANTICS, index)?;
    crate::x86::lift_with_limits(ctx, insn, entry, limits)
}

#[cfg(feature = "arm64")]
fn describe_aarch64(insn: &crate::arm64::decode::FarmInsn) -> InstructionMetadata {
    use farm64::format::{BufSink, FmtFormatter, Formatter as _};

    let native = insn.instruction();
    let mut buffer = [0u8; 256];
    let mut sink = BufSink::new(&mut buffer);
    FmtFormatter::new().format(native, &mut sink);
    let disassembly = crate::arm64::decoder_extensions::Form::decode(native.word())
        .map(|form| form.disassembly(native.word()))
        .unwrap_or_else(|| sink.as_str().to_string());

    let entry = crate::arm64::decode::sem_index(native)
        .and_then(|index| crate::arm64::ARM64_SEMANTICS.get(usize::from(index.get())));
    InstructionMetadata {
        address: insn.address(),
        length: native.len(),
        mnemonic: insn.mnemonic_name().to_uppercase(),
        disassembly,
        flow: insn.flow_control(),
        semantic_row: entry.map(|row| row.mnemonic),
        fidelity: entry.map_or(
            SemanticFidelity::UNKNOWN,
            crate::arm64::coverage::audited_fidelity,
        ),
        native_op: crate::arm64::native_fp::native_op_for_instruction(insn),
    }
}

#[cfg(feature = "arm64")]
fn lift_aarch64(
    insn: &crate::arm64::decode::FarmInsn,
    ctx: &mut LiftCtx<'_, RtlEmitter>,
    limits: &ResourceLimits,
) -> Result<SemanticControl<<RtlEmitter as IrEmitter>::Value>, LiftError> {
    use crate::arm64::decode::{conditional_branch_metadata, ConditionalBranchPredicate};
    use architectura_core::{AnnulRule, BinOp, CmpOp, ControlEffect, Target, ValidatedInsn};

    let native = insn.instruction();
    if let Some(index) = crate::arm64::decode::sem_index(native) {
        let entry = architectura_core::lookup_checked(crate::arm64::ARM64_SEMANTICS, index)?;
        return crate::arm64::lift_with_limits(ctx, insn, entry, limits);
    }

    let unsupported = || {
        LiftError::unsupported(
            native.mnemonic().name().to_uppercase(),
            UnsupportedSemanticsReason::MissingProgram,
        )
    };
    let validated = ValidatedInsn::new(ctx.arch, ctx.mode, &ctx.profile, insn, limits)?;
    validated.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;

    let effect = if let Some(branch) = conditional_branch_metadata(native) {
        ctx.emitter.begin_instruction();
        let cond = match branch.predicate {
            ConditionalBranchPredicate::Flags(cond) => ctx.eval_cond(cond),
            ConditionalBranchPredicate::Zero {
                value_operand,
                taken_when_zero,
            } => {
                let operand = usize::from(value_operand);
                let bits = ctx.operand_bits(&validated, operand);
                let value = ctx.read_operand(&validated, operand, bits);
                let zero = ctx.emitter.imm(0, bits);
                let op = if taken_when_zero {
                    CmpOp::Eq
                } else {
                    CmpOp::Ne
                };
                ctx.emitter.compare(op, value, zero)
            }
            ConditionalBranchPredicate::Bit {
                value_operand,
                bit_operand,
                taken_when_set,
            } => {
                let operand = usize::from(value_operand);
                let bit = validated.immediate_u64(usize::from(bit_operand))?;
                let bits = ctx.operand_bits(&validated, operand);
                if bit >= u64::from(bits) {
                    return Err(unsupported());
                }
                let value = ctx.read_operand(&validated, operand, bits);
                let shift = ctx.emitter.imm(bit, bits);
                let shifted = ctx.emitter.binop(BinOp::LShr, value, shift, bits);
                let one = ctx.emitter.imm(1, bits);
                let masked = ctx.emitter.binop(BinOp::And, shifted, one, bits);
                let zero = ctx.emitter.imm(0, bits);
                let op = if taken_when_set { CmpOp::Ne } else { CmpOp::Eq };
                ctx.emitter.compare(op, masked, zero)
            }
        };
        ControlEffect::Branch {
            cond,
            taken: Target::direct(branch.taken),
            fallthrough: branch.fallthrough,
            delay_slots: 0,
            annul: AnnulRule::None,
        }
    } else if insn.flow_control() == FlowClass::UnconditionalBranch
        && native.mnemonic() == farm64::Mnemonic::B
    {
        ctx.emitter.begin_instruction();
        ControlEffect::Jump {
            target: Target::direct(native.near_branch_target()),
        }
    } else {
        return Err(unsupported());
    };
    effect
        .into_unified(SemanticFidelity::UNKNOWN, None, limits, |_| None)
        .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_rejects_amd_decode_on_aarch64() {
        let error = Lifter::builder(TargetArch::AArch64)
            .x86_amd_decode(true)
            .build()
            .unwrap_err();
        assert!(matches!(error, LifterError::InvalidOption(_)));
    }

    #[cfg(feature = "x86")]
    #[test]
    fn x86_single_instruction_sequence_repeat_and_cfg_lift() {
        let lifter = Lifter::x86_64().unwrap();
        let add = lifter
            .lift_instruction(&[0x48, 0x01, 0xd8], 0x401000)
            .unwrap();
        assert_eq!(add.metadata.address, 0x401000);
        assert_eq!(add.metadata.length, 3);
        assert_eq!(add.metadata.mnemonic, "ADD");
        assert_eq!(add.metadata.semantic_row, Some("ADD"));

        // Linear sequence: xor eax, eax; ret
        let seq = lifter.lift_sequence(&[0x31, 0xc0, 0xc3], 0x401000).unwrap();
        assert_eq!(seq.len(), 2);
        assert_eq!(seq[0].metadata.address, 0x401000);
        assert_eq!(seq[1].metadata.address, 0x401002);

        // Repeat instruction: rep movsb
        let rep = lifter
            .lift_repeat(&[0xf3, 0xa4], 0x402000)
            .unwrap()
            .unwrap();
        assert_eq!(rep.metadata.length, 2);
        assert!(rep.root.control.repeat().is_some());
        assert!(lifter
            .lift_repeat(&[0x31, 0xc0], 0x402000)
            .unwrap()
            .is_none());

        // CFG discovery on a small function: xor eax, eax; ret
        let func = lifter
            .discover_slice(&[0x31, 0xc0, 0xc3], 0x401000, 0x401000)
            .unwrap();
        assert_eq!(func.instructions.len(), 2);
        assert!(!func.function.blocks().is_empty());

        #[cfg(feature = "simplify")]
        {
            let effects = seq[0].bit_effects(&OutputDemand::all()).unwrap();
            assert!(effects.reads.iter().all(|r| r.demanded.is_empty()));
            let rep_effects = rep.bit_effects(&OutputDemand::all()).unwrap();
            assert!(!rep_effects.reads.is_empty());
        }
    }

    #[cfg(all(feature = "x86", feature = "simplify"))]
    #[test]
    fn x86_lifter_builder_simplifies_and_canonicalizes() {
        let lifter = Lifter::builder(TargetArch::X86_64)
            .simplify(true)
            .optimize_function(
                FunctionOptimizeConfig::assume_fault_boundary_register_state_unobserved(),
            )
            .canonicalize_cfg(true)
            .build()
            .unwrap();
        let xor = lifter.lift_instruction(&[0x31, 0xc0], 0x1000).unwrap();
        assert!(!xor
            .fragment
            .nodes
            .iter()
            .any(|node| matches!(node, crate::ir::Node::ReadReg { .. })));

        // xor eax, eax; add eax, 1; ret
        let func = lifter
            .discover_slice(&[0x31, 0xc0, 0x83, 0xc0, 0x01, 0xc3], 0x1000, 0x1000)
            .unwrap();
        assert_eq!(func.function.blocks().len(), 1);
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn aarch64_lifter_lifts_alu_and_pure_branches() {
        let lifter = Lifter::aarch64().unwrap();
        // add x0, x1, x2 (0x8b020020)
        let add = lifter
            .lift_instruction(&0x8b02_0020_u32.to_le_bytes(), 0x1000)
            .unwrap();
        assert_eq!(add.metadata.length, 4);
        assert_eq!(add.metadata.mnemonic, "ADD");

        // cbz x0, +8 (0xb4000040)
        let cbz = lifter
            .lift_instruction(&0xb400_0040_u32.to_le_bytes(), 0x1000)
            .unwrap();
        assert_eq!(cbz.metadata.semantic_row, None);
        assert_eq!(cbz.metadata.flow, FlowClass::ConditionalBranch);

        // b +4; ret -> two-instruction CFG
        let mut code = Vec::new();
        code.extend_from_slice(&0x1400_0001_u32.to_le_bytes()); // b +4
        code.extend_from_slice(&0xd65f_03c0_u32.to_le_bytes()); // ret
        let func = lifter.discover_slice(&code, 0x2000, 0x2000).unwrap();
        assert_eq!(func.instructions.len(), 2);
    }

    #[cfg(feature = "x86")]
    #[test]
    fn x86_flag_demand_and_block_liveness() {
        use architectura_core::{Flag, RegisterRole};

        let lifter = Lifter::x86_64().unwrap();
        let add_no_flags = lifter
            .lift_instruction_with_flag_demand(&[0x48, 0x01, 0xd8], 0x1000, FlagDemand::NONE)
            .unwrap();
        assert!(
            !add_no_flags.fragment.nodes.iter().any(|node| matches!(
                node,
                crate::ir::Node::WriteReg { reg, .. }
                    | crate::ir::Node::WriteRegCond { reg, .. }
                    if reg.id.role == RegisterRole::Flag
            )),
            "FlagDemand::NONE must omit all flag writes"
        );

        // add rax, rbx; add rcx, rdx; cmp rax, rcx; jle +2
        let block = [
            0x48, 0x01, 0xd8, // add rax, rbx
            0x48, 0x01, 0xd1, // add rcx, rdx
            0x48, 0x39, 0xc8, // cmp rax, rcx
            0x7e, 0x02, // jle +2
        ];
        let options = BlockFlagDemandOptions::with_exit_demand(FlagDemand::NONE);
        let plan = lifter
            .analyze_block_flag_demand(&block, 0x1000, options)
            .unwrap();
        let expected_cmp = FlagDemand::only(Flag::Zero)
            .with(Flag::Sign)
            .with(Flag::Overflow);
        assert_eq!(plan.len(), 4);
        assert_eq!(plan[0].1, FlagDemand::NONE);
        assert_eq!(plan[1].1, FlagDemand::NONE);
        assert_eq!(plan[2].1, expected_cmp);
        assert_eq!(plan[3].1, FlagDemand::NONE);

        let lifted = lifter
            .lift_block_with_flag_demand(&block, 0x1000, options)
            .unwrap();
        let written_flags = |fragment: &Fragment| -> Vec<u32> {
            fragment
                .nodes
                .iter()
                .filter_map(|node| match node {
                    crate::ir::Node::WriteReg { reg, .. }
                    | crate::ir::Node::WriteRegCond { reg, .. }
                        if reg.id.role == RegisterRole::Flag =>
                    {
                        Some(reg.id.cid)
                    }
                    _ => None,
                })
                .collect()
        };
        assert!(written_flags(&lifted[0].fragment).is_empty());
        assert!(written_flags(&lifted[1].fragment).is_empty());
        let cmp_flags = written_flags(&lifted[2].fragment);
        assert_eq!(cmp_flags.len(), 3);
        assert!(cmp_flags.contains(&crate::x86::regmap::ZF));
        assert!(cmp_flags.contains(&crate::x86::regmap::SF));
        assert!(cmp_flags.contains(&crate::x86::regmap::OF));
        assert!(!cmp_flags.contains(&crate::x86::regmap::CF));
        assert!(!cmp_flags.contains(&crate::x86::regmap::PF));
        assert!(!cmp_flags.contains(&crate::x86::regmap::AF));

        // Fault boundary: add rax, rbx; mov rcx, [rdx]; cmp rax, rcx; jle +2
        let faulting = [
            0x48, 0x01, 0xd8, // add rax, rbx
            0x48, 0x8b, 0x0a, // mov rcx, [rdx]
            0x48, 0x39, 0xc8, // cmp rax, rcx
            0x7e, 0x02, // jle +2
        ];
        let strict_plan = lifter
            .analyze_block_flag_demand(&faulting, 0x2000, options)
            .unwrap();
        assert_eq!(
            strict_plan[0].1,
            FlagDemand::ALL,
            "strict mode must preserve flags before a potentially faulting load"
        );
        let relaxed_plan = lifter
            .analyze_block_flag_demand(
                &faulting,
                0x2000,
                BlockFlagDemandOptions {
                    exit_demand: FlagDemand::NONE,
                    assume_fault_state_unobserved: true,
                },
            )
            .unwrap();
        assert_eq!(relaxed_plan[0].1, FlagDemand::NONE);
    }

    #[cfg(all(feature = "x86", feature = "simplify"))]
    #[test]
    fn x86_fuse_flag_conditions_collapses_cmp_and_test_consumers() {
        use architectura_core::{CmpOp, RegisterRole};

        let lifter = Lifter::builder(TargetArch::X86_64)
            .fuse_flag_conditions(true)
            .build()
            .unwrap();

        let branch_cases: &[(u8, CmpOp, u32, u32)] = &[
            (
                0x74,
                CmpOp::Eq,
                crate::x86::regmap::RAX,
                crate::x86::regmap::RBX,
            ),
            (
                0x75,
                CmpOp::Ne,
                crate::x86::regmap::RAX,
                crate::x86::regmap::RBX,
            ),
            (
                0x72,
                CmpOp::ULt,
                crate::x86::regmap::RAX,
                crate::x86::regmap::RBX,
            ),
            (
                0x73,
                CmpOp::ULe,
                crate::x86::regmap::RBX,
                crate::x86::regmap::RAX,
            ),
            (
                0x76,
                CmpOp::ULe,
                crate::x86::regmap::RAX,
                crate::x86::regmap::RBX,
            ),
            (
                0x77,
                CmpOp::ULt,
                crate::x86::regmap::RBX,
                crate::x86::regmap::RAX,
            ),
            (
                0x7c,
                CmpOp::SLt,
                crate::x86::regmap::RAX,
                crate::x86::regmap::RBX,
            ),
            (
                0x7d,
                CmpOp::SLe,
                crate::x86::regmap::RBX,
                crate::x86::regmap::RAX,
            ),
            (
                0x7e,
                CmpOp::SLe,
                crate::x86::regmap::RAX,
                crate::x86::regmap::RBX,
            ),
            (
                0x7f,
                CmpOp::SLt,
                crate::x86::regmap::RBX,
                crate::x86::regmap::RAX,
            ),
        ];

        for &(jcc, expected_op, expected_lhs, expected_rhs) in branch_cases {
            // cmp rax, rbx; jcc +6; mov eax, 1; ret; mov eax, 2; ret
            let code = [
                0x48, 0x39, 0xd8, // cmp rax, rbx
                jcc, 0x06, // jcc +6
                0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
                0xc3, // ret
                0xb8, 0x02, 0x00, 0x00, 0x00, // mov eax, 2
                0xc3, // ret
            ];
            let func = lifter.discover_slice(&code, 0x1000, 0x1000).unwrap();
            let entry = func.function.block(func.function.entry()).unwrap();
            let crate::ir::Terminator::Branch {
                condition: Some(cond),
                ..
            } = &entry.terminator
            else {
                panic!("expected branch terminator for jcc {jcc:#x}");
            };
            let frag = &entry.fragments[cond.fragment];
            assert!(
                !frag.nodes.iter().any(|node| matches!(
                    node,
                    crate::ir::Node::ReadReg { reg, .. } if reg.id.role == RegisterRole::Flag
                )),
                "fused jcc {jcc:#x} must not read any flag register"
            );
            let Some(crate::ir::Node::Compare { op, a, b, .. }) = frag
                .nodes
                .iter()
                .find(|n| n.outputs().contains(&cond.value))
            else {
                panic!(
                    "expected direct Compare for fused jcc {jcc:#x}, got {:?}",
                    frag.nodes
                );
            };
            assert_eq!(*op, expected_op, "jcc {jcc:#x}");
            let read_cid = |v: crate::ir::ValueId| {
                frag.nodes.iter().find_map(|n| match n {
                    crate::ir::Node::ReadReg { dst, reg } if *dst == v => Some(reg.id.cid),
                    _ => None,
                })
            };
            assert_eq!(read_cid(*a), Some(expected_lhs), "jcc {jcc:#x} lhs");
            assert_eq!(read_cid(*b), Some(expected_rhs), "jcc {jcc:#x} rhs");
        }

        // test rax, rax; jle +6; mov eax, 1; ret; mov eax, 2; ret
        for &(jcc, expected_op) in &[(0x7e_u8, CmpOp::SLe), (0x7f_u8, CmpOp::SLt)] {
            let code = [
                0x48, 0x85, 0xc0, // test rax, rax
                jcc, 0x06, // jcc +6
                0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3,
            ];
            let func = lifter.discover_slice(&code, 0x2000, 0x2000).unwrap();
            let entry = func.function.block(func.function.entry()).unwrap();
            let crate::ir::Terminator::Branch {
                condition: Some(cond),
                ..
            } = &entry.terminator
            else {
                panic!("expected branch terminator");
            };
            let frag = &entry.fragments[cond.fragment];
            assert!(!frag.nodes.iter().any(|node| matches!(
                node,
                crate::ir::Node::ReadReg { reg, .. } if reg.id.role == RegisterRole::Flag
            )));
            let Some(crate::ir::Node::Compare { op, .. }) = frag
                .nodes
                .iter()
                .find(|n| n.outputs().contains(&cond.value))
            else {
                panic!("expected direct Compare for fused test+jcc {jcc:#x}");
            };
            assert_eq!(*op, expected_op);
        }

        // cmp rax, rbx; cmovl rax, rcx; xor edx, edx; ret
        // (xor edx, edx kills cmp's flags before ret, so cmp's flag writes become dead)
        let cmov_code = [
            0x48, 0x39, 0xd8, // cmp rax, rbx
            0x48, 0x0f, 0x4c, 0xc1, // cmovl rax, rcx
            0x31, 0xd2, // xor edx, edx
            0xc3, // ret
        ];
        let cmov_func = lifter.discover_slice(&cmov_code, 0x3000, 0x3000).unwrap();
        let entry = cmov_func
            .function
            .block(cmov_func.function.entry())
            .unwrap();
        assert!(
            !entry.fragments[0].nodes.iter().any(|node| matches!(
                node,
                crate::ir::Node::WriteReg { reg, .. } if reg.id.role == RegisterRole::Flag
            )),
            "dead cmp flag writes should be eliminated once cmovl is fused"
        );
        assert!(entry.fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, crate::ir::Node::Compare { op: CmpOp::SLt, .. })));
        assert!(!entry.fragments[1].nodes.iter().any(|node| matches!(
            node,
            crate::ir::Node::ReadReg { reg, .. } if reg.id.role == RegisterRole::Flag
        )));

        // cmp rax, rbx; setge al; ret
        let setcc_code = [
            0x48, 0x39, 0xd8, // cmp rax, rbx
            0x0f, 0x9d, 0xc0, // setge al
            0xc3, // ret
        ];
        let setcc_func = lifter.discover_slice(&setcc_code, 0x4000, 0x4000).unwrap();
        let entry = setcc_func
            .function
            .block(setcc_func.function.entry())
            .unwrap();
        assert!(entry.fragments[1]
            .nodes
            .iter()
            .any(|node| matches!(node, crate::ir::Node::Compare { op: CmpOp::SLe, .. })));
        assert!(!entry.fragments[1].nodes.iter().any(|node| matches!(
            node,
            crate::ir::Node::ReadReg { reg, .. } if reg.id.role == RegisterRole::Flag
        )));
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn aarch64_flag_demand_and_fuse_flag_conditions() {
        use architectura_core::{Flag, RegisterRole};

        let lifter = Lifter::aarch64().unwrap();
        // adds x0, x1, x2 (0xab02_0020)
        let adds_no_flags = lifter
            .lift_instruction_with_flag_demand(
                &0xab02_0020_u32.to_le_bytes(),
                0x1000,
                FlagDemand::NONE,
            )
            .unwrap();
        assert!(!adds_no_flags.fragment.nodes.iter().any(|node| matches!(
            node,
            crate::ir::Node::WriteReg { reg, .. }
                | crate::ir::Node::WriteRegCond { reg, .. }
                if reg.id.role == RegisterRole::Flag
        )));

        // adds x0, x1, x2; cmp x0, x3; b.le +8
        let mut block = Vec::new();
        block.extend_from_slice(&0xab02_0020_u32.to_le_bytes()); // adds x0, x1, x2
        block.extend_from_slice(&0xeb03_001f_u32.to_le_bytes()); // cmp x0, x3
        block.extend_from_slice(&0x5400_004d_u32.to_le_bytes()); // b.le +8
        let options = BlockFlagDemandOptions::with_exit_demand(FlagDemand::NONE);
        let plan = lifter
            .analyze_block_flag_demand(&block, 0x1000, options)
            .unwrap();
        let expected_cmp = FlagDemand::only(Flag::Zero)
            .with(Flag::Sign)
            .with(Flag::Overflow);
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].1, FlagDemand::NONE);
        assert_eq!(plan[1].1, expected_cmp);
        assert_eq!(plan[2].1, FlagDemand::NONE);

        let lifted = lifter
            .lift_block_with_flag_demand(&block, 0x1000, options)
            .unwrap();
        assert!(!lifted[0].fragment.nodes.iter().any(|node| matches!(
            node,
            crate::ir::Node::WriteReg { reg, .. } if reg.id.role == RegisterRole::Flag
        )));
        let cmp_flag_cids: Vec<u32> = lifted[1]
            .fragment
            .nodes
            .iter()
            .filter_map(|node| match node {
                crate::ir::Node::WriteReg { reg, .. } if reg.id.role == RegisterRole::Flag => {
                    Some(reg.id.cid)
                }
                _ => None,
            })
            .collect();
        assert!(cmp_flag_cids.contains(&crate::arm64::regmap::N));
        assert!(cmp_flag_cids.contains(&crate::arm64::regmap::Z));
        assert!(cmp_flag_cids.contains(&crate::arm64::regmap::V));
        assert!(!cmp_flag_cids.contains(&crate::arm64::regmap::C));

        #[cfg(feature = "simplify")]
        {
            use architectura_core::CmpOp;

            let fused_lifter = Lifter::builder(TargetArch::AArch64)
                .fuse_flag_conditions(true)
                .build()
                .unwrap();

            let arm_cases: &[(u32, CmpOp)] = &[
                (0x0, CmpOp::Eq),  // b.eq
                (0x1, CmpOp::Ne),  // b.ne
                (0x2, CmpOp::ULe), // b.hs -> ULe(x1, x0)
                (0x3, CmpOp::ULt), // b.lo -> ULt(x0, x1)
                (0x8, CmpOp::ULt), // b.hi -> ULt(x1, x0)
                (0x9, CmpOp::ULe), // b.ls -> ULe(x0, x1)
                (0xa, CmpOp::SLe), // b.ge -> SLe(x1, x0)
                (0xb, CmpOp::SLt), // b.lt -> SLt(x0, x1)
                (0xc, CmpOp::SLt), // b.gt -> SLt(x1, x0)
                (0xd, CmpOp::SLe), // b.le -> SLe(x0, x1)
            ];
            for &(cond_bits, expected_op) in arm_cases {
                let mut code = Vec::new();
                code.extend_from_slice(&0xeb01_001f_u32.to_le_bytes()); // cmp x0, x1
                code.extend_from_slice(&(0x5400_0060_u32 | cond_bits).to_le_bytes()); // b.cond +12
                code.extend_from_slice(&0xd280_0020_u32.to_le_bytes()); // mov x0, #1
                code.extend_from_slice(&0xd65f_03c0_u32.to_le_bytes()); // ret
                code.extend_from_slice(&0xd280_0040_u32.to_le_bytes()); // mov x0, #2
                code.extend_from_slice(&0xd65f_03c0_u32.to_le_bytes()); // ret

                let func = fused_lifter.discover_slice(&code, 0x2000, 0x2000).unwrap();
                let entry = func.function.block(func.function.entry()).unwrap();
                let crate::ir::Terminator::Branch {
                    condition: Some(cond),
                    ..
                } = &entry.terminator
                else {
                    panic!("expected branch terminator for AArch64 cond {cond_bits:#x}");
                };
                let frag = &entry.fragments[cond.fragment];
                assert!(
                    !frag.nodes.iter().any(|node| matches!(
                        node,
                        crate::ir::Node::ReadReg { reg, .. } if reg.id.role == RegisterRole::Flag
                    )),
                    "fused AArch64 b.cond {cond_bits:#x} must not read any flag register"
                );
                let Some(crate::ir::Node::Compare { op, .. }) = frag
                    .nodes
                    .iter()
                    .find(|n| n.outputs().contains(&cond.value))
                else {
                    panic!(
                        "expected direct Compare for fused AArch64 b.cond {cond_bits:#x}, got {:?}",
                        frag.nodes
                    );
                };
                assert_eq!(*op, expected_op, "AArch64 cond {cond_bits:#x}");
            }
        }
    }

    #[cfg(feature = "x86")]
    #[test]
    fn x86_lifter_exposes_native_op_metadata() {
        let lifter = Lifter::x86_64().unwrap();
        // vfmadd132ps ymm0, ymm1, ymm2 (c4 e2 75 98 c2)
        let fma = lifter
            .lift_instruction(&[0xc4, 0xe2, 0x75, 0x98, 0xc2], 0x1000)
            .unwrap();
        let fma_op = fma.metadata.native_op.expect("VFMADD132PS native op");
        assert_eq!(fma_op.family, NativeOpFamily::FloatingPoint);
        assert_eq!(fma_op.operation, "VFMADD132PS");
        assert_eq!(fma_op.element_bits, 32);
        assert_eq!(fma_op.lanes, 8);
        assert!(fma_op.control.is_some());
        assert!(fma_op.updates_fp_status);

        // lzcnt rax, rbx (f3 48 0f bd c3)
        let lzcnt = lifter
            .lift_instruction(&[0xf3, 0x48, 0x0f, 0xbd, 0xc3], 0x1000)
            .unwrap();
        let lzcnt_op = lzcnt.metadata.native_op.expect("LZCNT native op");
        assert_eq!(lzcnt_op.family, NativeOpFamily::BitManip);
        assert_eq!(lzcnt_op.operation, "LZCNT");
        assert!(lzcnt_op.control.is_none());

        // paddsw xmm0, xmm1 (66 0f ed c1)
        let paddsw = lifter
            .lift_instruction(&[0x66, 0x0f, 0xed, 0xc1], 0x1000)
            .unwrap();
        let sat_op = paddsw.metadata.native_op.expect("PADDSW native op");
        assert_eq!(sat_op.family, NativeOpFamily::SaturatingArith);
        assert_eq!(sat_op.element_bits, 16);
        assert_eq!(sat_op.lanes, 8);
    }

    #[cfg(feature = "arm64")]
    #[test]
    fn aarch64_lifter_exposes_native_op_metadata() {
        let lifter = Lifter::aarch64().unwrap();
        // fmaxnm d0, d1, d2 (0x1e62_6820)
        let fmaxnm = lifter
            .lift_instruction(&0x1e62_6820_u32.to_le_bytes(), 0x1000)
            .unwrap();
        let fp_op = fmaxnm.metadata.native_op.expect("FMAXNM native op");
        assert_eq!(fp_op.family, NativeOpFamily::FloatingPoint);
        assert_eq!(fp_op.operation, "FMAXNM");
        assert_eq!(fp_op.element_bits, 64);
        assert_eq!(fp_op.lanes, 1);
        assert!(fp_op.control.is_some());
        assert!(fp_op.updates_fp_status);

        // clz x0, x1 (0xdac0_1020)
        let clz = lifter
            .lift_instruction(&0xdac0_1020_u32.to_le_bytes(), 0x1000)
            .unwrap();
        let clz_op = clz.metadata.native_op.expect("CLZ native op");
        assert_eq!(clz_op.family, NativeOpFamily::BitManip);
        assert_eq!(clz_op.operation, "CLZ");
        assert_eq!(clz_op.element_bits, 64);
        assert_eq!(clz_op.lanes, 1);
        assert!(clz_op.control.is_none());

        // uqadd v0.8h, v1.8h, v2.8h (0x6e62_0c20)
        let uqadd = lifter
            .lift_instruction(&0x6e62_0c20_u32.to_le_bytes(), 0x1000)
            .unwrap();
        let sat_op = uqadd.metadata.native_op.expect("UQADD native op");
        assert_eq!(sat_op.family, NativeOpFamily::SaturatingArith);
        assert_eq!(sat_op.operation, "UQADD");
        assert_eq!(sat_op.element_bits, 16);
        assert_eq!(sat_op.lanes, 8);
        assert!(sat_op.control.is_none());
    }
}
