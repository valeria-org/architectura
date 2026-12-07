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
    FlowClass, ImageReader, LiftError, NoDecodeState, ResourceLimits, SegmentationModel,
    SemanticFidelity,
};

use crate::ir::{
    CfgCanonicalizeStats, CfgLiftConfig, CfgLiftFailure, Fragment, Function, FunctionError,
    FunctionOptimizeConfig, FunctionOptimizeStats, RepeatPartError, ValidationError,
};

#[cfg(feature = "simplify")]
use crate::simplify::{
    AnalysisError, OutputDemand, RegisterBitAnalysis, RegisterBitEffects, RepeatBitAnalysis,
    SimplifyConfig, SimplifyContext, SimplifyError, SimplifyReport,
};

#[cfg(any(feature = "x86", feature = "arm64"))]
use crate::ir::{
    lift_reachable_stateless, lift_repeat_part, ArchitectureIdentity, InstructionOrigin,
    OriginOptional, RtlEmitter,
};
#[cfg(any(feature = "x86", feature = "arm64"))]
use architectura_core::{
    BinaryMode, DecodedInsn, Decoder, InsnView, InstructionExecutionGroupId, IrEmitter, LiftCtx,
    NoState, RepeatProgramPart, SemanticControl, UnsupportedSemanticsReason,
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
}

/// Builder for [`Lifter`].
#[derive(Clone, Debug)]
pub struct LifterBuilder {
    arch: TargetArch,
    extensions: Option<Vec<String>>,
    segmentation: SegmentationModel,
    x86_amd_decode: bool,
    #[cfg(feature = "simplify")]
    simplify: Option<SimplifyConfig>,
    optimize_function: Option<FunctionOptimizeConfig>,
    canonicalize_cfg: bool,
    limits: ResourceLimits,
}

impl LifterBuilder {
    /// Create a builder for `arch` with all manifest extensions enabled, flat
    /// segmentation, standard resource limits, and no automatic post-lift
    /// rewrites.
    pub fn new(arch: TargetArch) -> Self {
        Self {
            arch,
            extensions: None,
            segmentation: SegmentationModel::Flat,
            x86_amd_decode: false,
            #[cfg(feature = "simplify")]
            simplify: None,
            optimize_function: None,
            canonicalize_cfg: false,
            limits: ResourceLimits::STANDARD,
        }
    }

    /// Restrict enabled decoder extensions to the given manifest extension
    /// names. By default every extension declared by the architecture manifest
    /// is enabled.
    pub fn extensions<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extensions = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// Select the guest segmentation model (flat by default; x86 supports
    /// [`SegmentationModel::Architectural`]).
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

        let (backend, manifest, mode) = resolve_backend(self.arch, self.x86_amd_decode)?;
        let feature_ids = match &self.extensions {
            None => (0..manifest.extensions.len())
                .map(|index| {
                    u16::try_from(index).map(DecodeFeature).map_err(|_| {
                        LifterError::InvalidOption("extension catalog exceeds u16".to_owned())
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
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
            #[cfg(feature = "simplify")]
            simplify: self.simplify,
            optimize_function: self.optimize_function,
            canonicalize_cfg: self.canonicalize_cfg,
            limits: self.limits,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Backend {
    #[cfg(feature = "x86")]
    X86 { amd_decode: bool },
    #[cfg(feature = "arm64")]
    AArch64,
    #[cfg(not(any(feature = "x86", feature = "arm64")))]
    #[allow(dead_code)]
    Uninhabited(std::convert::Infallible),
}

fn resolve_backend(
    arch: TargetArch,
    x86_amd_decode: bool,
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
                    Backend::X86 {
                        amd_decode: x86_amd_decode,
                    },
                    &crate::x86::X86_MANIFEST,
                    mode,
                ))
            }
            #[cfg(not(feature = "x86"))]
            {
                let _ = x86_amd_decode;
                Err(LifterError::FeatureNotEnabled {
                    arch,
                    feature: "x86",
                })
            }
        }
        TargetArch::AArch64 => {
            #[cfg(feature = "arm64")]
            {
                let _ = x86_amd_decode;
                Ok((
                    Backend::AArch64,
                    &crate::arm64::ARM64_MANIFEST,
                    crate::arm64::A64,
                ))
            }
            #[cfg(not(feature = "arm64"))]
            {
                let _ = x86_amd_decode;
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
    #[cfg(feature = "simplify")]
    simplify: Option<SimplifyConfig>,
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

    /// Maximum instruction byte length accepted by this target's decoder.
    pub fn max_instruction_bytes(&self) -> usize {
        self.arch.max_instruction_bytes()
    }

    /// Decode, lift, validate, and optionally simplify a single instruction at
    /// `address`.
    pub fn lift_instruction(
        &self,
        bytes: &[u8],
        address: u64,
    ) -> Result<LiftedInstruction, LifterError> {
        if bytes.is_empty() {
            return Err(LifterError::EmptyInput);
        }
        #[allow(unused_mut)]
        let mut lifted = self.lift_raw_instruction(bytes, address)?;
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
    ) -> Result<LiftedInstruction, LifterError> {
        match self.backend {
            #[cfg(feature = "x86")]
            Backend::X86 { amd_decode } => {
                let decoder = x86_decoder(amd_decode);
                self.lift_one(&decoder, bytes, address, lift_x86, describe_x86)
            }
            #[cfg(feature = "arm64")]
            Backend::AArch64 => self.lift_one(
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
            Backend::X86 { amd_decode } => {
                let decoder = x86_decoder(amd_decode);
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
            Backend::X86 { amd_decode } => {
                let decoder = x86_decoder(amd_decode);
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
            Backend::X86 { .. } => crate::x86::profile_of(self.mode),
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
        let mut emitter = RtlEmitter::new().with_segmentation_model(self.segmentation);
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
            mnemonic: OriginOptional::Known(format!("{:?}", DecodedInsn::mnemonic(&insn))),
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
        let control = lift(&insn, &mut ctx, &self.limits).map_err(LifterError::Lift)?;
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
            mnemonic: OriginOptional::Known(format!("{:?}", DecodedInsn::mnemonic(&insn))),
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
            lift(&insn, &mut ctx, &self.limits).map_err(LifterError::Lift)?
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
        let limits = self.limits;
        let outcome = lift_reachable_stateless(
            decoder,
            image,
            self.manifest,
            entry,
            self.context.clone(),
            config,
            |insn: &D::Insn, ctx: &mut LiftCtx<'_, RtlEmitter>| {
                instructions.insert(insn.address(), describe(insn));
                lift(insn, ctx, &limits)
            },
        )
        .map_err(|failure| LifterError::Cfg(Box::new(failure)))?;

        Ok(LiftedFunction {
            manifest: self.manifest,
            function: outcome.function,
            instructions,
        })
    }
}

#[cfg(any(feature = "x86", feature = "arm64"))]
type LiftFn<I> =
    for<'ctx> fn(
        &I,
        &mut LiftCtx<'ctx, RtlEmitter>,
        &ResourceLimits,
    ) -> Result<SemanticControl<<RtlEmitter as IrEmitter>::Value>, LiftError>;

#[cfg(feature = "x86")]
fn x86_decoder(amd_decode: bool) -> crate::x86::decode::IcedX86DecoderWithOptions {
    if amd_decode {
        crate::x86::decode::IcedX86DecoderWithOptions::AMD
    } else {
        crate::x86::decode::IcedX86DecoderWithOptions(0)
    }
}

#[cfg(feature = "x86")]
fn describe_x86(insn: &crate::x86::decode::IcedInsn) -> InstructionMetadata {
    use iced_x86::Formatter as _;

    let native = insn.instruction();
    let mut disassembly = String::new();
    let mut formatter = iced_x86::IntelFormatter::new();
    formatter.options_mut().set_first_operand_char_index(0);
    formatter.format(native, &mut disassembly);

    let entry = crate::x86::decode::sem_index(native)
        .and_then(|index| crate::x86::X86_SEMANTICS.get(usize::from(index.get())));
    InstructionMetadata {
        address: insn.address(),
        length: native.len(),
        mnemonic: format!("{:?}", native.mnemonic()).to_uppercase(),
        disassembly,
        flow: insn.flow_control(),
        semantic_row: entry.map(|row| row.mnemonic),
        fidelity: entry.map_or(
            SemanticFidelity::UNKNOWN,
            crate::x86::coverage::audited_fidelity,
        ),
    }
}

#[cfg(feature = "x86")]
fn lift_x86(
    insn: &crate::x86::decode::IcedInsn,
    ctx: &mut LiftCtx<'_, RtlEmitter>,
    limits: &ResourceLimits,
) -> Result<SemanticControl<<RtlEmitter as IrEmitter>::Value>, LiftError> {
    let native = insn.instruction();
    let index = crate::x86::decode::sem_index(native).ok_or_else(|| {
        LiftError::unsupported(
            format!("{:?}", native.mnemonic()).to_uppercase(),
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
}
