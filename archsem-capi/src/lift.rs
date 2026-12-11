//! Decode and lift through the checked architecture entry points.
//!
//! Pure AArch64 branches (`B`/`B.cond`/`CBZ`/`TBZ`) deliberately carry no
//! semantic program: the decoder classifies them and the consumer owns the CFG
//! edge. A C++ caller asking for "the semantics of this instruction" expects
//! those edges too, so this layer lowers them from the exact decoder metadata.
//! It never guesses: a form without an exact predicate or target is refused as
//! unsupported. x86 near `JMP`/`Jcc` have semantic rows of their own.

use std::collections::BTreeMap;
use std::ops::Range;

use architectura::ir::{
    lift_reachable_stateless, lift_repeat_part, ArchitectureIdentity, CfgLiftConfig, CfgLiftError,
    Fragment, Function, InstructionOrigin, OriginOptional, RtlEmitter,
};
use architectura::x86::decode::IcedX86DecoderWithOptions;
use architectura_core::{
    AnnulRule, ArchManifest, BinOp, BinaryMode, CmpOp, ControlEffect, CpuMode, DecodeContext,
    DecodeFeature, DecodedInsn, Decoder, DecoderFailure, DecoderFailureKind, EnabledFeatures,
    FlowClass, ImageReader, InsnView, InstructionExecutionGroupId, IrEmitter, LiftCtx, LiftError,
    NoDecodeState, NoState, RepeatProgramPart, ResourceLimits, SegmentationModel, SemanticControl,
    SemanticFidelity, Target, UnsupportedSemanticsReason, ValidatedInsn,
};

use crate::abi;
use crate::optimize::OptimizeSettings;
use crate::platform::Platform;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Isa {
    X86,
    Aarch64,
}

/// A caller-visible failure: an ABI status plus a message.
#[derive(Debug)]
pub(crate) struct Failure {
    pub status: i32,
    pub message: String,
    /// The decoder's failure class when decoding the instruction failed:
    /// only `TruncatedInput` means the bytes ran out before the instruction
    /// did.
    pub decoder: Option<DecoderFailureKind>,
}

impl Failure {
    pub fn new(status: i32, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            decoder: None,
        }
    }

    fn decode(error: &DecoderFailure) -> Self {
        Self {
            decoder: Some(error.kind),
            ..Self::new(abi::STATUS_DECODE_FAILED, error.to_string())
        }
    }
}

fn lift_failure(error: &LiftError) -> Failure {
    let status = match error {
        LiftError::UnsupportedSemantics(_) => abi::STATUS_UNSUPPORTED,
        LiftError::DecoderFailure(_) | LiftError::MalformedDecodedInput(_) => {
            abi::STATUS_DECODE_FAILED
        }
        _ => abi::STATUS_LIFT_FAILED,
    };
    Failure::new(status, error.to_string())
}

/// Decoder and semantic-catalog facts the fragment itself does not carry.
#[derive(Clone, Debug, Default)]
pub(crate) struct InsnMeta {
    pub length: u32,
    pub mnemonic: String,
    pub disassembly: String,
    pub native_fp: Option<architectura::arm64::native_fp::NativeFpInstruction>,
    /// `FLOW_*`.
    pub flow: u32,
    /// The semantic-table row, or empty for a decoder-lowered branch.
    pub semantic_row: String,
    /// Where the semantics come from (see `provider`).
    pub provider: &'static str,
    /// `COVERAGE_*` of the row's audited fidelity.
    pub coverage: u32,
    /// The audited fidelity, rendered.
    pub fidelity: String,
    /// Architecture-profile names, comma-separated.
    pub profiles: String,
    /// The semantic program, when the row has one.
    pub program: Option<&'static architectura_core::SemProgram>,
}

pub(crate) fn flow_code(flow: FlowClass) -> u32 {
    match flow {
        FlowClass::Sequential => abi::FLOW_SEQUENTIAL,
        FlowClass::UnconditionalBranch => abi::FLOW_UNCONDITIONAL_BRANCH,
        FlowClass::ConditionalBranch => abi::FLOW_CONDITIONAL_BRANCH,
        FlowClass::Call => abi::FLOW_CALL,
        FlowClass::IndirectCall => abi::FLOW_INDIRECT_CALL,
        FlowClass::IndirectBranch => abi::FLOW_INDIRECT_BRANCH,
        FlowClass::Return => abi::FLOW_RETURN,
        FlowClass::Interrupt => abi::FLOW_INTERRUPT,
        FlowClass::Exception => abi::FLOW_EXCEPTION,
        #[allow(unreachable_patterns)]
        _ => abi::FLOW_OTHER,
    }
}

fn coverage_code(coverage: architectura_core::SemanticCoverage) -> u32 {
    use architectura_core::SemanticCoverage as C;
    match coverage {
        C::Exact => abi::COVERAGE_EXACT,
        C::ConservativeOverapproximation => abi::COVERAGE_CONSERVATIVE_OVERAPPROXIMATION,
        C::Underapproximation => abi::COVERAGE_UNDERAPPROXIMATION,
        C::MixedPartial => abi::COVERAGE_MIXED_PARTIAL,
        C::OpaqueDataflow => abi::COVERAGE_OPAQUE_DATAFLOW,
        C::Unsupported => abi::COVERAGE_UNSUPPORTED,
        #[allow(unreachable_patterns)]
        _ => abi::COVERAGE_UNKNOWN,
    }
}

/// Fill the semantic-catalog facts for a decoded instruction.
#[allow(clippy::too_many_arguments)]
fn catalog(
    meta: &mut InsnMeta,
    manifest: &ArchManifest,
    flow: FlowClass,
    index: Option<architectura_core::SemIndex>,
    table: &'static [architectura_core::SemEntry],
    program_for: fn(&str) -> Option<&'static architectura_core::SemProgram>,
    audit: fn(&architectura_core::SemEntry) -> SemanticFidelity,
    profiles: &[architectura_core::ArchitectureProfileId],
) {
    meta.flow = flow_code(flow);
    meta.profiles = profiles
        .iter()
        .filter_map(|id| {
            manifest
                .architecture_profile(*id)
                .map(|profile| profile.name)
        })
        .collect::<Vec<_>>()
        .join(",");
    let Some(entry) = index.and_then(|index| table.get(usize::from(index.get()))) else {
        meta.provider = if matches!(
            flow,
            FlowClass::ConditionalBranch
                | FlowClass::UnconditionalBranch
                | FlowClass::IndirectBranch
        ) {
            "decoder-branch"
        } else {
            "unsupported"
        };
        meta.coverage = abi::COVERAGE_UNKNOWN;
        meta.fidelity = format!("{:?}", SemanticFidelity::UNKNOWN);
        return;
    };
    let fidelity = audit(entry);
    meta.semantic_row = entry.mnemonic.to_string();
    meta.coverage = coverage_code(fidelity.coverage);
    meta.fidelity = format!("{fidelity:?}");
    let (provider, program) = if let Some(program) = program_for(entry.mnemonic) {
        ("architecture-program", Some(program))
    } else if let Some(program) = entry.program {
        ("entry-program", Some(program))
    } else if matches!(entry.pattern, architectura_core::Pattern::Opaque) {
        ("structured-opaque", None)
    } else {
        ("unsupported", None)
    };
    meta.provider = provider;
    meta.program = program;
}

pub(crate) struct LiftedInstruction {
    pub namer: crate::names::Namer,
    pub platform: Platform,
    pub address: u64,
    pub meta: InsnMeta,
    pub fragment: Fragment,
}

pub(crate) struct LiftedFunction {
    pub namer: crate::names::Namer,
    pub manifest: &'static ArchManifest,
    /// The machine ISA, when the function is machine code.
    pub isa: Option<Isa>,
    pub function: Function,
    /// Keyed by instruction address; every fragment lifted from that address
    /// (including repeat bodies and latches) shares the entry.
    pub meta: BTreeMap<u64, InsnMeta>,
}

/// Immutable lifting configuration; safe to share across threads.
pub(crate) struct Lifter {
    arch: u32,
    isa: Isa,
    manifest: &'static ArchManifest,
    mode: CpuMode,
    context: DecodeContext<NoDecodeState>,
    optimize: Option<OptimizeSettings>,
    segmentation: SegmentationModel,
    /// The x86 decoder personality: Intel's unless `LIFTER_X86_AMD_DECODE`.
    x86_decoder: IcedX86DecoderWithOptions,
}

impl Lifter {
    /// `extensions`: the decoder extensions to enable by manifest name, or
    /// `None` for all but the architecture's opt-in ones
    /// (`ARM64_OPT_IN_FEATURES`). `segmentation`: an `ARCHSEM_SEGMENTATION_*`
    /// value; anything else is rejected. `optimize` overrides the default
    /// settings `LIFTER_OPTIMIZE` selects, and enables optimization by itself.
    pub fn new(
        arch: u32,
        flags: u32,
        segmentation: u32,
        extensions: Option<&[String]>,
        optimize: Option<OptimizeSettings>,
    ) -> Result<Self, Failure> {
        if flags & !abi::LIFTER_KNOWN_FLAGS != 0 {
            return Err(Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                format!(
                    "unknown lifter flags {:#x}",
                    flags & !abi::LIFTER_KNOWN_FLAGS
                ),
            ));
        }
        let segmentation = match segmentation {
            abi::SEGMENTATION_FLAT => SegmentationModel::Flat,
            abi::SEGMENTATION_ARCHITECTURAL => SegmentationModel::Architectural,
            other => {
                return Err(Failure::new(
                    abi::STATUS_INVALID_ARGUMENT,
                    format!("unknown segmentation model {other}"),
                ))
            }
        };
        let (isa, manifest, mode) = architecture(arch).ok_or_else(|| {
            Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                format!("unknown architecture {arch}"),
            )
        })?;
        let x86_decoder = if flags & abi::LIFTER_X86_AMD_DECODE == 0 {
            IcedX86DecoderWithOptions(0)
        } else if isa == Isa::X86 {
            IcedX86DecoderWithOptions::AMD
        } else {
            return Err(Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                "LIFTER_X86_AMD_DECODE selects an x86 decoder personality",
            ));
        };
        let indices = match extensions {
            None => (0..manifest.extensions.len()).collect::<Vec<_>>(),
            Some(names) => names
                .iter()
                .map(|name| {
                    manifest
                        .extensions
                        .iter()
                        .position(|extension| extension.name == name)
                        .ok_or_else(|| {
                            let known: Vec<_> =
                                manifest.extensions.iter().map(|e| e.name).collect();
                            Failure::new(
                                abi::STATUS_INVALID_ARGUMENT,
                                format!(
                                    "unknown {} extension {name:?} (known: {})",
                                    manifest.name,
                                    known.join(", ")
                                ),
                            )
                        })
                })
                .collect::<Result<_, _>>()?,
        };
        let opt_in: &[DecodeFeature] = match (isa, extensions) {
            (Isa::Aarch64, None) => architectura::arm64::ARM64_OPT_IN_FEATURES,
            _ => &[],
        };
        let mut features = indices
            .into_iter()
            .map(|index| u16::try_from(index).map(DecodeFeature))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| Failure::new(abi::STATUS_INTERNAL, "extension catalog exceeds u16"))?;
        features.retain(|feature| !opt_in.contains(feature));
        let features = EnabledFeatures::try_from_iter(features, &ResourceLimits::STANDARD)
            .map_err(|error| Failure::new(abi::STATUS_INVALID_ARGUMENT, error.to_string()))?;
        let context = DecodeContext::for_manifest(
            manifest,
            mode,
            features,
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .map_err(|error| Failure::new(abi::STATUS_INTERNAL, error.to_string()))?;
        Ok(Self {
            arch,
            isa,
            manifest,
            mode,
            context,
            optimize: optimize
                .or_else(|| (flags & abi::LIFTER_OPTIMIZE != 0).then(OptimizeSettings::default)),
            segmentation,
            x86_decoder,
        })
    }

    pub fn arch(&self) -> u32 {
        self.arch
    }

    pub fn platform(&self) -> Platform {
        Platform::of_isa(self.isa)
    }

    pub fn namer(&self) -> crate::names::Namer {
        self.isa.namer()
    }

    /// The segmentation model every lift follows. An executing emitter handed
    /// to [`Self::execute_direct`] must select the same model.
    pub fn segmentation_model(&self) -> SegmentationModel {
        self.segmentation
    }

    /// The longest instruction the architecture's decoder accepts.
    pub fn max_instruction_bytes(&self) -> usize {
        match self.isa {
            Isa::X86 => 15,
            Isa::Aarch64 => 4,
        }
    }

    pub fn lift_instruction(
        &self,
        bytes: &[u8],
        address: u64,
    ) -> Result<LiftedInstruction, Failure> {
        let (meta, mut fragment) = match self.isa {
            Isa::X86 => self.lift_one(&self.x86_decoder, bytes, address, lift_x86, describe_x86)?,
            Isa::Aarch64 => self.lift_one(
                &architectura::arm64::decode::Farm64Decoder,
                bytes,
                address,
                lift_aarch64,
                describe_aarch64,
            )?,
        };
        if let Some(settings) = &self.optimize {
            settings.optimize_fragment(&mut fragment)?;
        }
        Ok(LiftedInstruction {
            namer: self.isa.namer(),
            platform: self.platform(),
            address,
            meta,
            fragment,
        })
    }

    /// Decode and lift a `REP` instruction into its grouped `(root, body, latch)`
    /// fragments, ready for [`architectura::simplify::RepeatBitAnalysis`].
    pub fn lift_repeat_group(
        &self,
        bytes: &[u8],
        address: u64,
    ) -> Result<(Fragment, Fragment, Fragment), Failure> {
        match self.isa {
            Isa::X86 => self.lift_repeat_one(&self.x86_decoder, bytes, address, lift_x86),
            Isa::Aarch64 => self.lift_repeat_one(
                &architectura::arm64::decode::Farm64Decoder,
                bytes,
                address,
                lift_aarch64,
            ),
        }
    }

    fn lift_repeat_one<D>(
        &self,
        decoder: &D,
        bytes: &[u8],
        address: u64,
        lift: LiftFn<D::Insn>,
    ) -> Result<(Fragment, Fragment, Fragment), Failure>
    where
        D: Decoder<State = NoDecodeState>,
    {
        if bytes.is_empty() {
            return Err(Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                "no instruction bytes",
            ));
        }
        let insn = decoder
            .decode(bytes, address, &self.context)
            .map_err(|error| Failure::decode(&error))?
            .instruction;
        let len = insn.byte_len();
        let exact_bytes = bytes
            .get(..len)
            .ok_or_else(|| Failure::new(abi::STATUS_INTERNAL, "decoded past the input"))?;
        let profile = self.profile()?;
        let limits = ResourceLimits::STANDARD;
        let mut root_emitter = RtlEmitter::new().with_segmentation_model(self.segmentation);
        root_emitter.set_instruction_execution_root(InstructionExecutionGroupId::new(1));
        root_emitter.set_instruction_origin(InstructionOrigin {
            architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
                id: self.manifest.id.0,
                name: self.manifest.name.to_owned(),
            }),
            decode_context: OriginOptional::Known(
                self.context
                    .fingerprint(self.manifest, &limits)
                    .map_err(|error| Failure::new(abi::STATUS_INTERNAL, error.to_string()))?,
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
            lift(&insn, &mut ctx).map_err(|error| lift_failure(&error))?
        };
        let mut root = root_emitter.finish(control);
        root.validate().map_err(|error| {
            Failure::new(
                abi::STATUS_INTERNAL,
                format!("checked lift produced invalid RTL: {error:?}"),
            )
        })?;
        if root.control.repeat().is_none() {
            return Err(Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                "instruction is not a repeat instruction",
            ));
        }
        let lift_part = |part: RepeatProgramPart| -> Result<Fragment, Failure> {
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
            let fragment =
                lift_repeat_part(&root, part, &mut ctx, &insn, &limits).map_err(|error| {
                    Failure::new(abi::STATUS_LIFT_FAILED, format!("repeat part: {error:?}"))
                })?;
            fragment.validate().map_err(|error| {
                Failure::new(
                    abi::STATUS_INTERNAL,
                    format!("checked repeat part produced invalid RTL: {error:?}"),
                )
            })?;
            Ok(fragment)
        };
        let mut body = lift_part(RepeatProgramPart::Body)?;
        let mut latch = lift_part(RepeatProgramPart::Latch)?;
        if let Some(settings) = &self.optimize {
            settings.optimize_fragment(&mut root)?;
            settings.optimize_fragment(&mut body)?;
            settings.optimize_fragment(&mut latch)?;
        }
        Ok((root, body, latch))
    }

    fn lift_one<D>(
        &self,
        decoder: &D,
        bytes: &[u8],
        address: u64,
        lift: LiftFn<D::Insn>,
        describe: fn(&D::Insn) -> InsnMeta,
    ) -> Result<(InsnMeta, Fragment), Failure>
    where
        D: Decoder<State = NoDecodeState>,
    {
        if bytes.is_empty() {
            return Err(Failure::new(
                abi::STATUS_INVALID_ARGUMENT,
                "no instruction bytes",
            ));
        }
        let insn = decoder
            .decode(bytes, address, &self.context)
            .map_err(|error| Failure::decode(&error))?
            .instruction;
        let meta = describe(&insn);
        let mut emitter = RtlEmitter::new().with_segmentation_model(self.segmentation);
        // Only here: in CFG discovery the driver records the same origin, and
        // a repeat body must share its root's origin exactly.
        let exact_bytes = bytes
            .get(..meta.length as usize)
            .ok_or_else(|| Failure::new(abi::STATUS_INTERNAL, "decoded past the input"))?;
        emitter.set_instruction_origin(InstructionOrigin {
            architecture: OriginOptional::Known(ArchitectureIdentity::NumericNamed {
                id: self.manifest.id.0,
                name: self.manifest.name.to_owned(),
            }),
            decode_context: OriginOptional::Known(
                self.context
                    .fingerprint(self.manifest, &ResourceLimits::STANDARD)
                    .map_err(|error| Failure::new(abi::STATUS_INTERNAL, error.to_string()))?,
            ),
            address: OriginOptional::Known(address),
            exact_bytes: OriginOptional::Known(exact_bytes.to_vec()),
            // As the driver spells it, so a lift fingerprints the same alone
            // and inside a discovered function.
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
        let control = lift(&insn, &mut ctx).map_err(|error| lift_failure(&error))?;
        let fragment = emitter.finish(control);
        fragment.validate().map_err(|error| {
            Failure::new(
                abi::STATUS_INTERNAL,
                format!("checked lift produced invalid RTL: {error:?}"),
            )
        })?;
        Ok((meta, fragment))
    }

    /// Discover and lift everything reachable from `entry` in `image`.
    /// `optimize` replaces the lifter's own optimization settings.
    pub fn lift_function(
        &self,
        image: &dyn ImageReader,
        entry: u64,
        config: &CfgLiftConfig,
        keep_partial: bool,
        optimize: Option<&OptimizeSettings>,
        canonicalize: bool,
    ) -> Result<LiftedFunction, (Failure, Option<Box<LiftedFunction>>)> {
        let (outcome, meta) = match self.isa {
            Isa::X86 => self.discover(
                &self.x86_decoder,
                image,
                entry,
                config,
                lift_x86,
                describe_x86,
            ),
            Isa::Aarch64 => self.discover(
                &architectura::arm64::decode::Farm64Decoder,
                image,
                entry,
                config,
                lift_aarch64,
                describe_aarch64,
            ),
        };
        let lifted = |function| LiftedFunction {
            namer: self.isa.namer(),
            manifest: self.manifest,
            isa: Some(self.isa),
            function,
            meta: meta.clone(),
        };
        match outcome {
            Ok(mut function) => {
                if let Some(settings) = optimize.or(self.optimize.as_ref()) {
                    // Each pass is transactional, so a failing one leaves the
                    // function as the passes before it left it.
                    if let Err(failure) = settings.optimize_function(self.manifest, &mut function) {
                        let partial = keep_partial.then(|| Box::new(lifted(function)));
                        return Err((failure, partial));
                    }
                }
                let canonicalized = if canonicalize {
                    crate::optimize::canonicalize(&mut function)
                } else {
                    Ok(())
                };
                if let Err(failure) = canonicalized {
                    let partial = keep_partial.then(|| Box::new(lifted(function)));
                    return Err((failure, partial));
                }
                Ok(lifted(function))
            }
            Err((failure, function)) => {
                let partial = keep_partial.then(|| Box::new(lifted(function)));
                Err((failure, partial))
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn discover<D>(
        &self,
        decoder: &D,
        image: &dyn ImageReader,
        entry: u64,
        config: &CfgLiftConfig,
        lift: LiftFn<D::Insn>,
        describe: fn(&D::Insn) -> InsnMeta,
    ) -> (
        Result<Function, (Failure, Function)>,
        BTreeMap<u64, InsnMeta>,
    )
    where
        D: Decoder<State = NoDecodeState>,
    {
        let mut meta = BTreeMap::new();
        let outcome = lift_reachable_stateless(
            decoder,
            image,
            self.manifest,
            entry,
            self.context.clone(),
            config,
            |insn: &D::Insn, ctx: &mut LiftCtx<'_, RtlEmitter>| {
                meta.insert(insn.address(), describe(insn));
                lift(insn, ctx)
            },
        );
        let outcome = match outcome {
            Ok(outcome) => Ok(outcome.function),
            Err(failure) => {
                let status = match failure.error.as_ref() {
                    CfgLiftError::Semantics { source, .. }
                    | CfgLiftError::Architecture { source, .. } => lift_failure(source).status,
                    CfgLiftError::DecodeFailed { .. } => abi::STATUS_DECODE_FAILED,
                    CfgLiftError::InvalidConfig(_) | CfgLiftError::EntryOutsideScope { .. } => {
                        abi::STATUS_INVALID_ARGUMENT
                    }
                    _ => abi::STATUS_INCOMPLETE,
                };
                Err((
                    Failure::new(status, failure.error.to_string()),
                    failure.function,
                ))
            }
        };
        (outcome, meta)
    }

    /// Decode the instruction at `address` and lift it directly into
    /// `emitter` (an executing emitter such as the reference emitter), running
    /// a `REP` body and latch until the latch condition clears. `taken`
    /// evaluates a 1-bit condition value concretely.
    pub fn execute_direct<E: IrEmitter>(
        &self,
        bytes: &[u8],
        address: u64,
        emitter: &mut E,
        taken: &dyn Fn(&E::Value) -> Option<bool>,
        max_iterations: u64,
    ) -> Result<DirectExecution<E::Value>, Failure> {
        match self.isa {
            Isa::X86 => self.direct(
                &self.x86_decoder,
                bytes,
                address,
                emitter,
                lift_x86::<E>,
                taken,
                max_iterations,
            ),
            Isa::Aarch64 => self.direct(
                &architectura::arm64::decode::Farm64Decoder,
                bytes,
                address,
                emitter,
                lift_aarch64::<E>,
                taken,
                max_iterations,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn direct<D, E>(
        &self,
        decoder: &D,
        bytes: &[u8],
        address: u64,
        emitter: &mut E,
        lift: LiftFn<D::Insn, E>,
        taken: &dyn Fn(&E::Value) -> Option<bool>,
        max_iterations: u64,
    ) -> Result<DirectExecution<E::Value>, Failure>
    where
        D: Decoder<State = NoDecodeState>,
        E: IrEmitter,
    {
        let insn = decoder
            .decode(bytes, address, &self.context)
            .map_err(|error| Failure::decode(&error))?
            .instruction;
        let length = insn.byte_len();
        let profile = self.profile()?;
        let mut state = NoState;
        let limits = ResourceLimits::STANDARD;
        let mut ctx = LiftCtx {
            emitter,
            arch: self.manifest,
            mode: self.mode,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        let root = lift(&insn, &mut ctx);
        let (program, parent) = match &root {
            Ok(control) => match control.repeat() {
                Some(repeat) if taken(repeat.condition()) == Some(true) => {
                    let program = repeat.body().clone();
                    match program.parent_site.clone() {
                        Some(parent) => (program, parent),
                        None => {
                            return Ok(DirectExecution {
                                length,
                                control: root,
                            })
                        }
                    }
                }
                _ => {
                    return Ok(DirectExecution {
                        length,
                        control: root,
                    })
                }
            },
            Err(_) => {
                return Ok(DirectExecution {
                    length,
                    control: root,
                })
            }
        };
        let mut iterations = 0u64;
        loop {
            if iterations == max_iterations {
                return Err(Failure::new(
                    abi::STATUS_LIFT_FAILED,
                    format!("repeat exceeded {max_iterations} iterations"),
                ));
            }
            iterations += 1;
            let body = architectura_core::run_repeat_program_with_limits(
                program.body,
                architectura_core::RepeatProgramPart::Body,
                &parent,
                &mut ctx,
                &insn,
                &program.entry,
                &limits,
            );
            match body {
                Ok(control)
                    if control.kind() == architectura_core::ControlTransferKind::Fallthrough => {}
                other => {
                    return Ok(DirectExecution {
                        length,
                        control: other,
                    })
                }
            }
            let latch = architectura_core::run_repeat_program_with_limits(
                program.latch,
                architectura_core::RepeatProgramPart::Latch,
                &parent,
                &mut ctx,
                &insn,
                &program.entry,
                &limits,
            );
            let again = match &latch {
                Ok(control) => match control.inner() {
                    architectura_core::ControlTransferInner::LoopLatch(latch) => {
                        taken(latch.condition())
                    }
                    _ => None,
                },
                Err(_) => None,
            };
            match again {
                Some(true) => {}
                Some(false) => {
                    return Ok(DirectExecution {
                        length,
                        control: root,
                    })
                }
                None => {
                    return Ok(DirectExecution {
                        length,
                        control: latch,
                    })
                }
            }
        }
    }

    fn profile(&self) -> Result<architectura_core::ModeProfile, Failure> {
        let profile = match self.isa {
            Isa::X86 => architectura::x86::profile_of(self.mode),
            Isa::Aarch64 => architectura::arm64::profile_of(self.mode),
        };
        profile.ok_or_else(|| Failure::new(abi::STATUS_INTERNAL, "mode has no profile"))
    }
}

type LiftFn<I, E = RtlEmitter> =
    for<'ctx> fn(
        &I,
        &mut LiftCtx<'ctx, E>,
    ) -> Result<SemanticControl<<E as IrEmitter>::Value>, LiftError>;

/// The outcome of lifting one instruction straight into an executing emitter.
pub(crate) struct DirectExecution<V> {
    pub length: usize,
    /// The instruction's control; for a completed `REP` loop, the root's
    /// repeat control, whose exit successor is where execution continues.
    pub control: Result<SemanticControl<V>, LiftError>,
}

/// A contiguous in-memory image.
pub(crate) struct SliceImage<'a> {
    pub range: Range<u64>,
    pub bytes: &'a [u8],
}

impl ImageReader for SliceImage<'_> {
    fn read_bytes(&self, va: u64, out: &mut [u8]) -> bool {
        let Some(end) = va.checked_add(out.len() as u64) else {
            return false;
        };
        if va < self.range.start || end > self.range.end {
            return false;
        }
        let start = (va - self.range.start) as usize;
        out.copy_from_slice(&self.bytes[start..start + out.len()]);
        true
    }
}

/// A caller-supplied reader: `read(context, address, out, len)` returns
/// non-zero when all `len` bytes at `address` were copied to `out`.
pub(crate) struct CallbackImage {
    pub read: abi::ReadFn,
    pub context: *mut core::ffi::c_void,
}

impl ImageReader for CallbackImage {
    fn read_bytes(&self, va: u64, out: &mut [u8]) -> bool {
        // SAFETY: the caller of `archsem_discover_function` promised that
        // `read` is callable with `context` for the duration of the call.
        unsafe { (self.read)(self.context, va, out.as_mut_ptr(), out.len()) != 0 }
    }
}

/// The ISA, manifest, and mode an `ARCHSEM_ARCH_*` value selects.
pub(crate) fn architecture(arch: u32) -> Option<(Isa, &'static ArchManifest, CpuMode)> {
    Some(match arch {
        abi::ARCH_X86_64 => (
            Isa::X86,
            &architectura::x86::X86_MANIFEST,
            architectura::x86::LONG64,
        ),
        abi::ARCH_X86_32 => (
            Isa::X86,
            &architectura::x86::X86_MANIFEST,
            architectura::x86::PROT32,
        ),
        abi::ARCH_X86_16 => (
            Isa::X86,
            &architectura::x86::X86_MANIFEST,
            architectura::x86::REAL16,
        ),
        abi::ARCH_AARCH64 => (
            Isa::Aarch64,
            &architectura::arm64::ARM64_MANIFEST,
            architectura::arm64::A64,
        ),
        _ => return None,
    })
}

// ─── x86 ─────────────────────────────────────────────────────────────────

fn describe_x86(insn: &architectura::x86::decode::IcedInsn) -> InsnMeta {
    use iced_x86::Formatter as _;

    let native = insn.instruction();
    let disassembly = insn.supplemental_disassembly().unwrap_or_else(|| {
        let mut disassembly = String::new();
        let mut formatter = iced_x86::IntelFormatter::new();
        formatter.options_mut().set_first_operand_char_index(0);
        formatter.format(native, &mut disassembly);
        disassembly
    });
    let mut meta = InsnMeta {
        length: native.len() as u32,
        mnemonic: insn.mnemonic_name(),
        disassembly,
        ..InsnMeta::default()
    };
    catalog(
        &mut meta,
        &architectura::x86::X86_MANIFEST,
        insn.flow_control(),
        insn.semantic_index(),
        architectura::x86::X86_SEMANTICS,
        architectura::x86::programs::program_for,
        architectura::x86::coverage::audited_fidelity,
        &insn.architecture_profiles(),
    );
    meta
}

fn lift_x86<E: IrEmitter>(
    insn: &architectura::x86::decode::IcedInsn,
    ctx: &mut LiftCtx<'_, E>,
) -> Result<SemanticControl<E::Value>, LiftError> {
    let index = insn.semantic_index().ok_or_else(|| {
        LiftError::unsupported(
            insn.mnemonic_name(),
            UnsupportedSemanticsReason::MissingProgram,
        )
    })?;
    let entry = architectura_core::lookup_checked(architectura::x86::X86_SEMANTICS, index)?;
    architectura::x86::lift(ctx, insn, entry)
}

// ─── AArch64 ─────────────────────────────────────────────────────────────

fn describe_aarch64(insn: &architectura::arm64::decode::FarmInsn) -> InsnMeta {
    use farm64::format::{BufSink, FmtFormatter, Formatter as _};

    let native = insn.instruction();
    let mut buffer = [0u8; 256];
    let mut sink = BufSink::new(&mut buffer);
    FmtFormatter::new().format(native, &mut sink);
    let mut meta = InsnMeta {
        length: native.len() as u32,
        mnemonic: insn.mnemonic_name().to_uppercase(),
        native_fp: architectura::arm64::native_fp::for_instruction(insn),
        disassembly: architectura::arm64::decoder_extensions::Form::decode(native.word())
            .map(|form| form.disassembly(native.word()))
            .unwrap_or_else(|| sink.as_str().to_string()),
        ..InsnMeta::default()
    };
    catalog(
        &mut meta,
        &architectura::arm64::ARM64_MANIFEST,
        insn.flow_control(),
        architectura::arm64::decode::sem_index(native),
        architectura::arm64::ARM64_SEMANTICS,
        architectura::arm64::programs::program_for,
        architectura::arm64::coverage::audited_fidelity,
        &architectura::arm64::decode::architecture_profiles_for_instruction(native),
    );
    meta
}

fn lift_aarch64<E: IrEmitter>(
    insn: &architectura::arm64::decode::FarmInsn,
    ctx: &mut LiftCtx<'_, E>,
) -> Result<SemanticControl<E::Value>, LiftError> {
    use architectura::arm64::decode::{conditional_branch_metadata, ConditionalBranchPredicate};

    let native = insn.instruction();
    if let Some(index) = architectura::arm64::decode::sem_index(native) {
        let entry = architectura_core::lookup_checked(architectura::arm64::ARM64_SEMANTICS, index)?;
        return architectura::arm64::lift(ctx, insn, entry);
    }

    let unsupported = || {
        LiftError::unsupported(
            native.mnemonic().name().to_uppercase(),
            UnsupportedSemanticsReason::MissingProgram,
        )
    };
    let validated = validate(ctx, insn)?;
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
            _ => return Err(unsupported()),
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
    unify(effect)
}

// ─── shared ──────────────────────────────────────────────────────────────

fn validate<E: IrEmitter>(
    ctx: &LiftCtx<'_, E>,
    insn: &dyn InsnView,
) -> Result<ValidatedInsn, LiftError> {
    let validated = ValidatedInsn::new(
        ctx.arch,
        ctx.mode,
        &ctx.profile,
        insn,
        &ResourceLimits::STANDARD,
    )?;
    validated.validate_lift_addresses(ctx.insn_va, ctx.next_va)?;
    Ok(validated)
}

fn unify<V: Clone>(effect: ControlEffect<V>) -> Result<SemanticControl<V>, LiftError> {
    effect
        .into_unified(
            SemanticFidelity::UNKNOWN,
            None,
            &ResourceLimits::STANDARD,
            |_| None,
        )
        .map_err(Into::into)
}
