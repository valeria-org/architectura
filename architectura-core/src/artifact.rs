//! Versioned, bounded loading for runtime semantic artifacts.
//!
//! Raw `OwnedProgram` and `OwnedDecodeTable` serde representations remain useful
//! as implementation details and migration tools. Executable artifacts cross a
//! stricter trust boundary: an explicit schema/kind/version envelope is checked
//! first, input bytes are bounded before parsing, and the decoded payload is
//! structurally admitted before it can be executed.

use crate::decode_table::owned::{DecodeTableValidationError, OwnedDecodeTable, OwnedTableDecoder};
use crate::limits::{LimitExceeded, ResourceKind, ResourceLimits};
use crate::vm_owned::{
    ExecutableProgram, ExecutableProgramError, OwnedEffectSpec, OwnedImmExpr, OwnedMicroOp,
    OwnedProgram, OwnedTargetSpec,
};
use crate::OpaqueValidationError;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Stable schema identifier carried by every executable artifact.
pub const ARCHSEM_ARTIFACT_SCHEMA: &str = "archsem.semantic-artifact";

/// The schema version understood by this build.
pub const ARCHSEM_ARTIFACT_VERSION: SchemaVersion = SchemaVersion { major: 1, minor: 1 };

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SchemaVersion {
    pub major: u16,
    pub minor: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ArtifactKind {
    SemanticProgram,
    DecodeTable,
}

impl ArtifactKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SemanticProgram => "semantic_program",
            Self::DecodeTable => "decode_table",
        }
    }
}

impl fmt::Display for ArtifactKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A self-identifying serialized semantic artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactEnvelope<T> {
    pub schema: String,
    pub version: SchemaVersion,
    pub kind: ArtifactKind,
    pub payload: T,
}

impl<T> ArtifactEnvelope<T> {
    pub fn new(kind: ArtifactKind, payload: T) -> Self {
        Self {
            schema: ARCHSEM_ARTIFACT_SCHEMA.to_owned(),
            version: ARCHSEM_ARTIFACT_VERSION,
            kind,
            payload,
        }
    }
}

impl ArtifactEnvelope<OwnedProgram> {
    pub fn semantic_program(payload: OwnedProgram) -> Self {
        Self::new(ArtifactKind::SemanticProgram, payload)
    }
}

impl ArtifactEnvelope<OwnedDecodeTable> {
    pub fn decode_table(payload: OwnedDecodeTable) -> Self {
        Self::new(ArtifactKind::DecodeTable, payload)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ArtifactFormat {
    Json,
    Ron,
}

impl fmt::Display for ArtifactFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json => formatter.write_str("JSON"),
            Self::Ron => formatter.write_str("RON"),
        }
    }
}

/// Typed failure from the runtime-artifact trust boundary.
#[derive(Debug)]
#[non_exhaustive]
pub enum ArtifactLoadError {
    LimitExceeded(LimitExceeded),
    Syntax {
        format: ArtifactFormat,
        message: String,
    },
    WrongSchema {
        expected: &'static str,
        found: String,
    },
    IncompatibleMajor {
        supported: u16,
        found: u16,
    },
    UnsupportedMinor {
        supported: u16,
        found: u16,
    },
    WrongKind {
        expected: ArtifactKind,
        found: String,
    },
    InvalidProgram(ExecutableProgramError),
    InvalidDecodeTable(DecodeTableValidationError),
}

impl fmt::Display for ArtifactLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(error) => write!(formatter, "artifact rejected: {error}"),
            Self::Syntax { format, message } => {
                write!(formatter, "invalid {format} semantic artifact: {message}")
            }
            Self::WrongSchema { expected, found } => write!(
                formatter,
                "semantic artifact uses schema {found:?}; expected {expected:?}"
            ),
            Self::IncompatibleMajor { supported, found } => write!(
                formatter,
                "semantic artifact major version {found} is incompatible with supported major {supported}"
            ),
            Self::UnsupportedMinor { supported, found } => write!(
                formatter,
                "semantic artifact minor version {found} is newer than supported minor {supported}"
            ),
            Self::WrongKind { expected, found } => write!(
                formatter,
                "semantic artifact kind {found:?} cannot be loaded as {expected}"
            ),
            Self::InvalidProgram(error) => write!(formatter, "{error}"),
            Self::InvalidDecodeTable(error) => {
                write!(formatter, "owned decode table was rejected: {error}")
            }
        }
    }
}

impl std::error::Error for ArtifactLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::LimitExceeded(error) => Some(error),
            Self::InvalidProgram(error) => Some(error),
            Self::InvalidDecodeTable(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LimitExceeded> for ArtifactLoadError {
    fn from(error: LimitExceeded) -> Self {
        Self::LimitExceeded(error)
    }
}

#[derive(Deserialize)]
struct ArtifactHeader {
    schema: String,
    version: SchemaVersion,
    #[serde(rename = "kind")]
    _kind: serde::de::IgnoredAny,
    #[serde(rename = "payload")]
    _payload: serde::de::IgnoredAny,
}

#[derive(Deserialize)]
struct ArtifactKindHeader {
    #[serde(rename = "schema")]
    _schema: serde::de::IgnoredAny,
    #[serde(rename = "version")]
    _version: serde::de::IgnoredAny,
    kind: ArtifactKind,
    #[serde(rename = "payload")]
    _payload: serde::de::IgnoredAny,
}

fn syntax(format: ArtifactFormat, error: impl fmt::Display) -> ArtifactLoadError {
    ArtifactLoadError::Syntax {
        format,
        message: error.to_string(),
    }
}

fn parse<T: DeserializeOwned>(input: &str, format: ArtifactFormat) -> Result<T, ArtifactLoadError> {
    match format {
        ArtifactFormat::Json => serde_json::from_str(input).map_err(|error| syntax(format, error)),
        ArtifactFormat::Ron => ron::from_str(input).map_err(|error| syntax(format, error)),
    }
}

fn validate_header(
    header: &ArtifactHeader,
    limits: &ResourceLimits,
) -> Result<(), ArtifactLoadError> {
    limits.check(ResourceKind::StringBytes, header.schema.len() as u64)?;
    if header.schema != ARCHSEM_ARTIFACT_SCHEMA {
        return Err(ArtifactLoadError::WrongSchema {
            expected: ARCHSEM_ARTIFACT_SCHEMA,
            found: header.schema.clone(),
        });
    }
    if header.version.major != ARCHSEM_ARTIFACT_VERSION.major {
        return Err(ArtifactLoadError::IncompatibleMajor {
            supported: ARCHSEM_ARTIFACT_VERSION.major,
            found: header.version.major,
        });
    }
    if header.version.minor > ARCHSEM_ARTIFACT_VERSION.minor {
        return Err(ArtifactLoadError::UnsupportedMinor {
            supported: ARCHSEM_ARTIFACT_VERSION.minor,
            found: header.version.minor,
        });
    }
    Ok(())
}

fn load_envelope<T: DeserializeOwned>(
    input: &str,
    format: ArtifactFormat,
    expected_kind: ArtifactKind,
    limits: &ResourceLimits,
) -> Result<ArtifactEnvelope<T>, ArtifactLoadError> {
    limits.check(ResourceKind::InputBytes, input.len() as u64)?;

    // Parse the small compatibility header independently. This ensures a newer
    // major version gets a version diagnostic even when its payload shape is
    // intentionally unknown to this reader.
    let header: ArtifactHeader = parse(input, format)?;
    validate_header(&header, limits)?;

    // Kind is a separate pass because JSON represents it as a string while RON
    // uses a unit-variant identifier. Both deserialize through ArtifactKind.
    let kind_header: ArtifactKindHeader = parse(input, format)?;
    if kind_header.kind != expected_kind {
        return Err(ArtifactLoadError::WrongKind {
            expected: expected_kind,
            found: kind_header.kind.as_str().to_owned(),
        });
    }

    let envelope: ArtifactEnvelope<T> = parse(input, format)?;
    debug_assert_eq!(envelope.schema, header.schema);
    debug_assert_eq!(envelope.version, header.version);
    Ok(envelope)
}

pub fn load_program_json(
    input: &str,
    limits: &ResourceLimits,
) -> Result<ExecutableProgram, ArtifactLoadError> {
    load_program(input, ArtifactFormat::Json, limits)
}

pub fn load_program_ron(
    input: &str,
    limits: &ResourceLimits,
) -> Result<ExecutableProgram, ArtifactLoadError> {
    load_program(input, ArtifactFormat::Ron, limits)
}

fn load_program(
    input: &str,
    format: ArtifactFormat,
    limits: &ResourceLimits,
) -> Result<ExecutableProgram, ArtifactLoadError> {
    let envelope =
        load_envelope::<OwnedProgram>(input, format, ArtifactKind::SemanticProgram, limits)?;
    admit_program_payload(&envelope.payload, limits)?;
    ExecutableProgram::with_limits(envelope.payload, *limits)
        .map_err(ArtifactLoadError::InvalidProgram)
}

enum ProgramWork<'a> {
    Ops(&'a [OwnedMicroOp], u64),
    Expression(&'a OwnedImmExpr, u64),
    Effect(&'a OwnedEffectSpec, u64),
    Target(&'a OwnedTargetSpec),
}

#[derive(Default)]
struct ProgramResourceUsage {
    operations: u64,
    expressions: u64,
    identifiers: u64,
    string_bytes: u64,
    lookup_table_bytes: u64,
    permutation_elements: u64,
}

fn add_bounded(
    value: &mut u64,
    amount: u64,
    resource: ResourceKind,
    limits: &ResourceLimits,
) -> Result<(), ArtifactLoadError> {
    *value = value.checked_add(amount).unwrap_or(u64::MAX);
    limits.check(resource, *value)?;
    Ok(())
}

fn admit_depth(depth: u64, limits: &ResourceLimits) -> Result<(), ArtifactLoadError> {
    limits.check(ResourceKind::NestingDepth, depth)?;
    Ok(())
}

fn admit_name(
    name: &str,
    usage: &mut ProgramResourceUsage,
    limits: &ResourceLimits,
) -> Result<(), ArtifactLoadError> {
    add_bounded(&mut usage.identifiers, 1, ResourceKind::Identifiers, limits)?;
    add_bounded(
        &mut usage.string_bytes,
        name.len() as u64,
        ResourceKind::StringBytes,
        limits,
    )
}

/// Preflight the owned tree without recursive calls. This deliberately runs
/// before arena projection: a deeply nested but syntactically valid artifact is
/// rejected as data instead of consuming the process stack in the VM verifier.
pub(crate) fn admit_program_payload(
    program: &OwnedProgram,
    limits: &ResourceLimits,
) -> Result<(), ArtifactLoadError> {
    let mut usage = ProgramResourceUsage::default();
    if let Some(identity) = &program.identity {
        admit_name(identity, &mut usage, limits)?;
    }
    let mut work = vec![ProgramWork::Ops(&program.ops, 1)];

    while let Some(item) = work.pop() {
        match item {
            ProgramWork::Ops(operations, depth) => {
                admit_depth(depth, limits)?;
                add_bounded(
                    &mut usage.operations,
                    operations.len() as u64,
                    ResourceKind::ProgramOps,
                    limits,
                )?;

                for operation in operations {
                    use OwnedMicroOp::*;
                    match operation {
                        ReadOp { w, .. }
                        | ReadWriteMask { w, .. }
                        | WriteWriteMask { w, .. }
                        | ReadReg { w, .. }
                        | WriteReg { w, .. }
                        | WriteRegCond { w, .. }
                        | BinOp { w, .. }
                        | UnOp { w, .. }
                        | Zext { w, .. }
                        | Sext { w, .. }
                        | Trunc { w, .. }
                        | Snapshot { w, .. }
                        | Load { w, .. }
                        | LoadTry { w, .. }
                        | LoadCond { w, .. }
                        | ProbeWrite { w, .. }
                        | LoadLinear { w, .. }
                        | LoadContract { w, .. }
                        | LoadContractCond { w, .. }
                        | FpBinOp { w, .. }
                        | FpFma { w, .. }
                        | FpFmaEx { w, .. }
                        | FpBinOpEx { w, .. }
                        | AtomicRmw { w, .. }
                        | LoadExcl { w, .. }
                        | StoreExcl { w, .. }
                        | StoreExclCond { w, .. }
                        | AtomicCmpxchg { w, .. }
                        | FpUnary { w, .. }
                        | FpUnaryEx { w, .. }
                        | FpToIntEx { to: w, .. }
                        | FpToInt { to: w, .. }
                        | IntToFp { to: w, .. }
                        | IntToFpEx { to: w, .. }
                        | FpCompare { w, .. }
                        | VInsert { lane: w, .. }
                        | EmitFlags { w, .. }
                        | BinOpEntry { w, .. }
                        | UnOpEntry { w, .. }
                        | ExtendEntry { w, .. }
                        | EmitFlagsEntry { w, .. } => {
                            work.push(ProgramWork::Expression(w, 1));
                        }
                        WriteMasked {
                            elem_bits, lanes, ..
                        }
                        | VBroadcast {
                            elem_bits, lanes, ..
                        }
                        | VecBinOp {
                            elem_bits, lanes, ..
                        }
                        | VecUnOp {
                            elem_bits, lanes, ..
                        }
                        | VecCompare {
                            elem_bits, lanes, ..
                        }
                        | VecReduce {
                            elem_bits, lanes, ..
                        }
                        | VecShiftVar {
                            elem_bits, lanes, ..
                        }
                        | VecFpBinOp {
                            elem_bits, lanes, ..
                        }
                        | VecFpUnary {
                            elem_bits, lanes, ..
                        }
                        | VecIntToFp {
                            elem_bits, lanes, ..
                        }
                        | VecFpToInt {
                            elem_bits, lanes, ..
                        }
                        | VecFpCompare {
                            elem_bits, lanes, ..
                        }
                        | VecFpFma {
                            elem_bits, lanes, ..
                        }
                        | VecBinOpEntry {
                            elem_bits, lanes, ..
                        }
                        | VecUnOpEntry {
                            elem_bits, lanes, ..
                        } => {
                            work.push(ProgramWork::Expression(elem_bits, 1));
                            work.push(ProgramWork::Expression(lanes, 1));
                        }
                        Const { val, w, .. }
                        | ReadRegComputed { offset: val, w, .. }
                        | WriteRegComputed { offset: val, w, .. }
                        | WriteRegCondComputed { offset: val, w, .. } => {
                            work.push(ProgramWork::Expression(val, 1));
                            work.push(ProgramWork::Expression(w, 1));
                        }
                        Choice { w, .. } => work.push(ProgramWork::Expression(w, 1)),
                        FpConvert { from, to, .. } | FpConvertEx { from, to, .. } => {
                            work.push(ProgramWork::Expression(from, 1));
                            work.push(ProgramWork::Expression(to, 1));
                        }
                        VExtract {
                            lane, elem_bits, ..
                        } => {
                            work.push(ProgramWork::Expression(lane, 1));
                            work.push(ProgramWork::Expression(elem_bits, 1));
                        }
                        Lut {
                            table, elem_bits, ..
                        } => {
                            add_bounded(
                                &mut usage.lookup_table_bytes,
                                table.len() as u64,
                                ResourceKind::LookupTableBytes,
                                limits,
                            )?;
                            work.push(ProgramWork::Expression(elem_bits, 1));
                        }
                        Intrinsic {
                            dsts,
                            name,
                            args,
                            w,
                            clobbers,
                            ..
                        } => {
                            let arity = dsts.len().saturating_add(args.len());
                            limits.check(ResourceKind::IntrinsicArguments, arity as u64)?;
                            limits
                                .check(ResourceKind::RegisterListEntries, clobbers.len() as u64)?;
                            admit_name(name, &mut usage, limits)?;
                            work.push(ProgramWork::Expression(w, 1));
                        }
                        OpaqueIntrinsic {
                            dsts,
                            args,
                            w,
                            descriptor,
                        } => {
                            let arity = dsts.len().saturating_add(args.len());
                            limits.check(ResourceKind::IntrinsicArguments, arity as u64)?;
                            admit_name(&descriptor.identity.name, &mut usage, limits)?;
                            let input_bits = vec![1_u16; args.len()];
                            let output_bits = vec![1_u16; dsts.len()];
                            if let Err(OpaqueValidationError::Resource(error)) = descriptor
                                .materialize_with_limits(&input_bits, &output_bits, limits)
                            {
                                return Err(error.into());
                            }
                            work.push(ProgramWork::Expression(w, 1));
                        }
                        TrapIf { kind, .. } | TrapIfCode { kind, .. } | Fault { kind } => {
                            admit_name(&kind.name, &mut usage, limits)?;
                        }
                        Require { reason, .. } => admit_name(reason, &mut usage, limits)?,
                        SegmentAddress { data, w, .. } => {
                            work.push(ProgramWork::Expression(data, 1));
                            work.push(ProgramWork::Expression(w, 1));
                        }
                        OperandGuestBase { bytes, w, .. } => {
                            work.push(ProgramWork::Expression(bytes, 1));
                            work.push(ProgramWork::Expression(w, 1));
                        }
                        StoreLinear { .. } => {}
                        StaticIf { then, els, .. } => {
                            let nested = depth.saturating_add(1);
                            work.push(ProgramWork::Ops(then, nested));
                            work.push(ProgramWork::Ops(els, nested));
                        }
                        Unroll { count, body } => {
                            work.push(ProgramWork::Expression(count, 1));
                            work.push(ProgramWork::Ops(body, depth.saturating_add(1)));
                        }
                        VLoop { max, body, .. } => {
                            work.push(ProgramWork::Expression(max, 1));
                            work.push(ProgramWork::Ops(body, depth.saturating_add(1)));
                        }
                        Return(effect) => work.push(ProgramWork::Effect(effect, depth)),
                        WriteOp { .. }
                        | MemBase { .. }
                        | MemIndex { .. }
                        | EffAddr { .. }
                        | EffOffset { .. }
                        | ApplyWriteback { .. }
                        | ApplyWritebackCond { .. }
                        | ReadFlag { .. }
                        | WriteFlag { .. }
                        | Cmp { .. }
                        | Store { .. }
                        | StoreCond { .. }
                        | StoreContract { .. }
                        | StoreContractCond { .. }
                        | Select { .. }
                        | Fence { .. }
                        | ClearReservation { .. }
                        | Transaction { .. }
                        | Progress { .. }
                        | Commit
                        | StructuredLoad { .. }
                        | StructuredStore { .. }
                        | VectorTableLookup { .. }
                        | EvalCond { .. } => {}
                        VShuffle { mask, .. } => {
                            add_bounded(
                                &mut usage.permutation_elements,
                                mask.len() as u64,
                                ResourceKind::PermutationElements,
                                limits,
                            )?;
                        }
                    }
                }
            }
            ProgramWork::Expression(expression, depth) => {
                admit_depth(depth, limits)?;
                add_bounded(
                    &mut usage.expressions,
                    1,
                    ResourceKind::ExpressionNodes,
                    limits,
                )?;
                use OwnedImmExpr::*;
                match expression {
                    Add(left, right)
                    | Sub(left, right)
                    | Mul(left, right)
                    | Shl(left, right)
                    | Shr(left, right)
                    | And(left, right)
                    | Xor(left, right)
                    | Div(left, right) => {
                        let nested = depth.saturating_add(1);
                        work.push(ProgramWork::Expression(left, nested));
                        work.push(ProgramWork::Expression(right, nested));
                    }
                    Mask(value) => {
                        work.push(ProgramWork::Expression(value, depth.saturating_add(1)));
                    }
                    Lit(_)
                    | DstWidth
                    | DstWidthX2
                    | HalfDst
                    | OperandWidth(_)
                    | ImmOfOperand(_)
                    | SystemRegisterSelectorOfOperand(_)
                    | OperandRegNum(_)
                    | OperandRegisterShiftAmount(_)
                    | OperandRegisterExtendAmount(_)
                    | InsnWord
                    | GuestAddrWidth
                    | X86FpuOpcode
                    | MemSegment(_)
                    | ElemBits
                    | LaneCount
                    | OperandLane(_)
                    | OperandLaneBits(_)
                    | OperandShift(_)
                    | MemScale(_)
                    | MemDisp(_)
                    | MemIndexWidth(_)
                    | Lane
                    | OuterLane(_)
                    | OperandVectorWidth(_)
                    | InsnAddr
                    | NextAddr
                    | EntryNarrowBits
                    | StackWidth
                    | AddrWidth
                    | AddressSize
                    | EmbeddedRounding => {}
                }
            }
            ProgramWork::Effect(effect, depth) => {
                use OwnedEffectSpec::*;
                match effect {
                    Trap { kind, .. } | ConditionalTrap { kind, .. } => {
                        admit_name(&kind.name, &mut usage, limits)?
                    }
                    Jump(target) | Call { target, .. } | CallNextInstruction { target, .. } => {
                        work.push(ProgramWork::Target(target))
                    }
                    Branch { taken, .. } => work.push(ProgramWork::Target(taken)),
                    Rep { body, latch, .. } => {
                        let nested = depth.saturating_add(1);
                        if let Some(identity) = &body.identity {
                            admit_name(identity, &mut usage, limits)?;
                        }
                        if let Some(identity) = &latch.identity {
                            admit_name(identity, &mut usage, limits)?;
                        }
                        work.push(ProgramWork::Ops(&body.ops, nested));
                        work.push(ProgramWork::Ops(&latch.ops, nested));
                    }
                    Switch { cases, default, .. } => {
                        let count = u64::try_from(cases.as_slice().len()).unwrap_or(u64::MAX);
                        add_bounded(
                            &mut usage.permutation_elements,
                            count,
                            ResourceKind::PermutationElements,
                            limits,
                        )?;
                        limits.check(ResourceKind::CfgEdges, count.saturating_add(1))?;
                        work.push(ProgramWork::Expression(default, 1));
                        for case in cases.as_slice() {
                            let limbs = u64::try_from(case.value.limbs().len()).unwrap_or(u64::MAX);
                            add_bounded(
                                &mut usage.permutation_elements,
                                limbs,
                                ResourceKind::PermutationElements,
                                limits,
                            )?;
                            limits.check(ResourceKind::InputBytes, limbs.saturating_mul(8))?;
                            work.push(ProgramWork::Expression(&case.target, 1));
                        }
                    }
                    FallThrough | Ret(_) | RetMode(_, _) | LoopLatch { .. } | Stop(_) => {}
                }
            }
            ProgramWork::Target(target) => match target {
                OwnedTargetSpec::Direct(expression)
                | OwnedTargetSpec::DirectMode(expression, _) => {
                    work.push(ProgramWork::Expression(expression, 1));
                }
                OwnedTargetSpec::Indirect(_) | OwnedTargetSpec::IndirectMode(_, _) => {}
            },
        }
    }

    Ok(())
}

pub fn load_decode_table_json(
    input: &str,
    limits: &ResourceLimits,
) -> Result<OwnedTableDecoder, ArtifactLoadError> {
    load_decode_table(input, ArtifactFormat::Json, limits)
}

pub fn load_decode_table_ron(
    input: &str,
    limits: &ResourceLimits,
) -> Result<OwnedTableDecoder, ArtifactLoadError> {
    load_decode_table(input, ArtifactFormat::Ron, limits)
}

fn load_decode_table(
    input: &str,
    format: ArtifactFormat,
    limits: &ResourceLimits,
) -> Result<OwnedTableDecoder, ArtifactLoadError> {
    let envelope =
        load_envelope::<OwnedDecodeTable>(input, format, ArtifactKind::DecodeTable, limits)?;
    OwnedTableDecoder::with_limits(envelope.payload, limits)
        .map_err(ArtifactLoadError::InvalidDecodeTable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode_table::owned::OwnedRule;
    use crate::decoder::FlowClass;
    use crate::vm::{EffectSpec, SemProgram};
    use crate::vm_owned::OwnedMicroOp;
    use crate::{
        CpuMode, DecodeContext, Decoder, DecoderFailure, DecoderFailureKind, DecoderModeId,
        EnabledFeatures, Endian, FieldKind, FieldSpec, MicroOp, NoDecodeState,
    };

    fn decode_context() -> DecodeContext<NoDecodeState> {
        DecodeContext::new(
            CpuMode(0),
            DecoderModeId(0),
            EnabledFeatures::empty(),
            Endian::Little,
            NoDecodeState,
        )
    }

    fn owned_program(program: &SemProgram) -> OwnedProgram {
        serde_json::from_str(&serde_json::to_string(program).unwrap()).unwrap()
    }

    fn table() -> OwnedDecodeTable {
        OwnedDecodeTable {
            rules: vec![OwnedRule {
                mask: 0xff,
                match_: 0x42,
                mnemonic: 7,
                width: 8,
                fields: vec![FieldSpec {
                    hi: 7,
                    lo: 0,
                    kind: FieldKind::Imm {
                        signed: false,
                        scale: 0,
                        bits: 8,
                    },
                }],
                flow: FlowClass::Sequential,
                predicate: None,
            }],
            arch: 9,
            insn_bytes: 1,
        }
    }

    #[test]
    fn json_and_ron_program_envelopes_load_as_verified_executables() {
        static PROGRAM: SemProgram =
            SemProgram::new(0, &[MicroOp::Return(EffectSpec::FallThrough)]);
        let envelope = ArtifactEnvelope::semantic_program(owned_program(&PROGRAM));
        let json = serde_json::to_string(&envelope).unwrap();
        let ron = ron::to_string(&envelope).unwrap();

        load_program_json(&json, &ResourceLimits::STANDARD).unwrap();
        load_program_ron(&ron, &ResourceLimits::STANDARD).unwrap();
    }

    #[test]
    fn decode_envelopes_are_validated_and_reclaimable() {
        let envelope = ArtifactEnvelope::decode_table(table());
        let json = serde_json::to_string(&envelope).unwrap();
        let ron = ron::to_string(&envelope).unwrap();
        let json_decoder = load_decode_table_json(&json, &ResourceLimits::STANDARD).unwrap();
        let ron_decoder = load_decode_table_ron(&ron, &ResourceLimits::STANDARD).unwrap();
        assert_eq!(
            json_decoder
                .decode(&[0x42], 0x1000, &decode_context())
                .unwrap()
                .instruction
                .mnemonic_index(),
            7
        );
        assert!(matches!(
            ron_decoder.decode(&[0x41], 0x1000, &decode_context()),
            Err(DecoderFailure {
                kind: DecoderFailureKind::InvalidEncoding,
                ..
            })
        ));
    }

    #[test]
    fn incompatible_header_wins_over_unknown_payload_shape() {
        let json = r#"{
            "schema":"archsem.semantic-artifact",
            "version":{"major":99,"minor":0},
            "kind":"semantic_program",
            "payload":{"future_shape":[1,2,3]}
        }"#;
        assert!(matches!(
            load_program_json(json, &ResourceLimits::STANDARD),
            Err(ArtifactLoadError::IncompatibleMajor {
                supported: 1,
                found: 99
            })
        ));
    }

    #[test]
    fn wrong_kind_and_newer_minor_have_typed_diagnostics() {
        let table_json = serde_json::to_string(&ArtifactEnvelope::decode_table(table())).unwrap();
        assert!(matches!(
            load_program_json(&table_json, &ResourceLimits::STANDARD),
            Err(ArtifactLoadError::WrongKind {
                expected: ArtifactKind::SemanticProgram,
                ..
            })
        ));

        let mut value: serde_json::Value = serde_json::from_str(&table_json).unwrap();
        let current_minor = ARCHSEM_ARTIFACT_VERSION.minor;
        value["version"]["minor"] = serde_json::json!(current_minor + 1);
        let newer = serde_json::to_string(&value).unwrap();
        assert!(matches!(
            load_decode_table_json(&newer, &ResourceLimits::STANDARD),
            Err(ArtifactLoadError::UnsupportedMinor {
                supported,
                found
            }) if supported == current_minor && found == current_minor + 1
        ));
    }

    #[test]
    fn truncated_and_oversized_inputs_fail_without_execution() {
        assert!(matches!(
            load_program_json("{\"schema\":", &ResourceLimits::STANDARD),
            Err(ArtifactLoadError::Syntax {
                format: ArtifactFormat::Json,
                ..
            })
        ));
        assert!(matches!(
            load_program_ron("(schema:", &ResourceLimits::STANDARD),
            Err(ArtifactLoadError::Syntax {
                format: ArtifactFormat::Ron,
                ..
            })
        ));

        let mut limits = ResourceLimits::STANDARD;
        limits.input_bytes = 4;
        assert!(matches!(
            load_program_json("12345", &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::InputBytes
        ));
    }

    #[test]
    fn malformed_program_is_rejected_at_load_time() {
        static PROGRAM: SemProgram = SemProgram::new(
            1,
            &[
                MicroOp::Const {
                    dst: 0,
                    val: crate::ImmExpr::Lit(1),
                    w: crate::ImmExpr::Lit(1),
                },
                MicroOp::Return(EffectSpec::FallThrough),
            ],
        );
        let mut program = owned_program(&PROGRAM);
        program.n_slots = 0;
        assert!(matches!(
            program.ops.first(),
            Some(OwnedMicroOp::Const { .. })
        ));
        let json = serde_json::to_string(&ArtifactEnvelope::semantic_program(program)).unwrap();
        assert!(matches!(
            load_program_json(&json, &ResourceLimits::STANDARD),
            Err(ArtifactLoadError::InvalidProgram(_))
        ));
    }

    #[test]
    fn owned_expression_depth_and_node_limits_precede_projection() {
        let mut expression = OwnedImmExpr::Lit(1);
        for _ in 0..8 {
            expression = OwnedImmExpr::Mask(Box::new(expression));
        }
        let program = OwnedProgram {
            n_slots: 1,
            ops: vec![OwnedMicroOp::Const {
                dst: 0,
                val: expression,
                w: OwnedImmExpr::Lit(1),
            }],
            ..OwnedProgram::default()
        };
        let json = serde_json::to_string(&ArtifactEnvelope::semantic_program(program)).unwrap();

        let mut depth_limits = ResourceLimits::STANDARD;
        depth_limits.nesting_depth = 4;
        assert!(matches!(
            load_program_json(&json, &depth_limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::NestingDepth
        ));

        let mut node_limits = ResourceLimits::STANDARD;
        node_limits.expression_nodes = 2;
        assert!(matches!(
            load_program_json(&json, &node_limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::ExpressionNodes
        ));
    }

    #[test]
    fn intrinsic_arity_identifier_and_name_bytes_are_bounded() {
        let program = |name: &str| OwnedProgram {
            n_slots: 1,
            ops: vec![OwnedMicroOp::Intrinsic {
                dsts: vec![0],
                name: name.to_owned(),
                args: vec![0, 0],
                w: OwnedImmExpr::Lit(8),
                clobbers: vec![],
                volatile: false,
            }],
            ..OwnedProgram::default()
        };

        let arity_json =
            serde_json::to_string(&ArtifactEnvelope::semantic_program(program("x"))).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.intrinsic_arguments = 2;
        assert!(matches!(
            load_program_json(&arity_json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::IntrinsicArguments
        ));

        let name_json =
            serde_json::to_string(&ArtifactEnvelope::semantic_program(program("long-name")))
                .unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.string_bytes = 4;
        assert!(matches!(
            load_program_json(&name_json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::StringBytes
        ));

        let mut limits = ResourceLimits::STANDARD;
        limits.identifiers = 0;
        assert!(matches!(
            load_program_json(&name_json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::Identifiers
        ));

        let clobber_program = OwnedProgram {
            n_slots: 1,
            ops: vec![OwnedMicroOp::Intrinsic {
                dsts: vec![],
                name: "clobber".to_owned(),
                args: vec![],
                w: OwnedImmExpr::Lit(8),
                clobbers: vec![
                    crate::RegisterId::physical(0, 1),
                    crate::RegisterId::physical(1, 1),
                ],
                volatile: true,
            }],
            ..OwnedProgram::default()
        };
        let json =
            serde_json::to_string(&ArtifactEnvelope::semantic_program(clobber_program)).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.register_list_entries = 1;
        assert!(matches!(
            load_program_json(&json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::RegisterListEntries
        ));
    }

    #[test]
    fn lookup_and_permutation_payloads_have_independent_limits() {
        let lookup = OwnedProgram {
            n_slots: 1,
            ops: vec![OwnedMicroOp::Lut {
                dst: 0,
                idx: 0,
                table: vec![0; 8],
                elem_bits: OwnedImmExpr::Lit(8),
            }],
            ..OwnedProgram::default()
        };
        let json = serde_json::to_string(&ArtifactEnvelope::semantic_program(lookup)).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.lookup_table_bytes = 4;
        assert!(matches!(
            load_program_json(&json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::LookupTableBytes
        ));

        let repeated_lookup = OwnedProgram {
            n_slots: 2,
            ops: vec![
                OwnedMicroOp::Lut {
                    dst: 0,
                    idx: 0,
                    table: vec![0; 8],
                    elem_bits: OwnedImmExpr::Lit(8),
                },
                OwnedMicroOp::Lut {
                    dst: 1,
                    idx: 0,
                    table: vec![0; 8],
                    elem_bits: OwnedImmExpr::Lit(8),
                },
            ],
            ..OwnedProgram::default()
        };
        let json =
            serde_json::to_string(&ArtifactEnvelope::semantic_program(repeated_lookup)).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.lookup_table_bytes = 8;
        assert!(matches!(
            load_program_json(&json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::LookupTableBytes && error.actual == 16
        ));

        let shuffle = OwnedProgram {
            n_slots: 1,
            ops: vec![OwnedMicroOp::VShuffle {
                dst: 0,
                a: 0,
                b: 0,
                mask: vec![0; 8],
            }],
            ..OwnedProgram::default()
        };
        let json = serde_json::to_string(&ArtifactEnvelope::semantic_program(shuffle)).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.permutation_elements = 4;
        assert!(matches!(
            load_program_json(&json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::PermutationElements
        ));

        let repeated_shuffle = OwnedProgram {
            n_slots: 2,
            ops: vec![
                OwnedMicroOp::VShuffle {
                    dst: 0,
                    a: 0,
                    b: 0,
                    mask: vec![0; 4],
                },
                OwnedMicroOp::VShuffle {
                    dst: 1,
                    a: 0,
                    b: 0,
                    mask: vec![0; 4],
                },
            ],
            ..OwnedProgram::default()
        };
        let json =
            serde_json::to_string(&ArtifactEnvelope::semantic_program(repeated_shuffle)).unwrap();
        let mut limits = ResourceLimits::STANDARD;
        limits.permutation_elements = 4;
        assert!(matches!(
            load_program_json(&json, &limits),
            Err(ArtifactLoadError::LimitExceeded(error))
                if error.resource == ResourceKind::PermutationElements && error.actual == 8
        ));
    }
}
