//! Shared concrete-execution harness for the Knights Corner (KNC) routes.
//!
//! Instructions are built with iced's encoder (MVEX swizzle/conversion and the
//! eviction hint are `Instruction` fields), decoded through the KNC decoder
//! personality, lifted, and run on the reference interpreter against an
//! explicitly seeded machine. Every register cell a route may read is seeded,
//! so an uninitialized read is a test failure rather than a silent default.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};

use architectura::reference::softfloat::{
    fused_multiply_add, FloatFormat, FmaSigns, FpControl, NanPropagation, Rounding, SubnormalPolicy,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteControl, ConcreteEnvironment, EnvironmentError,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment,
    OpaqueInvocation, ReferenceCompletion, ReferenceCompletionError, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86DecoderWithOptions};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, ChoiceContext, ChoiceDomainRef, ChoiceSpec, DecodeContext,
    DecodeFeature, Decoder, EnabledFeatures, FpCmp, FpExceptionFlags, FpOp, FpUnOp, InsnView,
    LiftCtx, MemoryAccessRequest, NoDecodeState, NoState, RegisterDesc, RegisterId,
    RegisterWritePolicy, ResourceLimits, RoundMode,
};
use iced_x86::{Encoder, Instruction};

/// Encode one instruction at `0x1000` in 64-bit mode.
pub fn encode(instruction: &Instruction) -> Vec<u8> {
    let mut encoder = Encoder::new(64);
    encoder
        .encode(instruction, 0x1000)
        .unwrap_or_else(|error| panic!("{instruction:?} does not encode: {error}"));
    encoder.take_buffer()
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

pub fn zmm(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 512)
}

pub fn kreg(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, 64)
}

pub fn mxcsr() -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32)
}

/// KNC's power-on MXCSR: DUE (bit 21, always 1 on KNC, KNC ISA Table 2.15),
/// round-to-nearest, no flags.
pub const KNC_MXCSR: u32 = 0x0020_0000;

/// The result of one concrete run.
#[derive(Debug)]
pub enum Outcome {
    /// The instruction completed and transferred control.
    Completed,
    /// The run stopped at a reference boundary or trap; the debug rendering.
    Stopped(String),
}

/// The machine state plus the environment hooks a KNC route may reach: the
/// floating-point oracle, the opaque boundary (cache hints and the legacy
/// status-bearing conversions), and scripted architectural choices. See
/// [`KncEnv`]. `env` dereferences to the underlying [`ConcreteEnvironment`].
pub struct Machine {
    pub env: KncEnv,
}

impl Default for Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine {
    /// Zeroed zmm0-31, k0-7, the sixteen GPRs, and KNC's MXCSR.
    pub fn new() -> Self {
        let mut env = KncEnv::default();
        for index in 0..32 {
            env.set_register(zmm(index), BitVector::zero(512).unwrap())
                .unwrap();
        }
        for index in 0..8 {
            env.set_register(kreg(index), BitVector::zero(64).unwrap())
                .unwrap();
        }
        for index in 0..16 {
            env.set_register(regmap::gpr(index, 64), BitVector::zero(64).unwrap())
                .unwrap();
        }
        env.set_register(
            mxcsr(),
            BitVector::from_u64(u64::from(KNC_MXCSR), 32).unwrap(),
        )
        .unwrap();
        Self { env }
    }

    pub fn set_zmm_u32(&mut self, index: u32, lanes: [u32; 16]) {
        let limbs: Vec<u64> = lanes
            .chunks(2)
            .map(|pair| u64::from(pair[0]) | (u64::from(pair[1]) << 32))
            .collect();
        self.env
            .set_register(zmm(index), BitVector::from_limbs(512, &limbs).unwrap())
            .unwrap();
    }

    pub fn set_zmm_u64(&mut self, index: u32, lanes: [u64; 8]) {
        self.env
            .set_register(zmm(index), BitVector::from_limbs(512, &lanes).unwrap())
            .unwrap();
    }

    pub fn zmm_u64(&self, index: u32) -> [u64; 8] {
        let limbs = self.env.register(zmm(index)).expect("zmm readable").limbs();
        let mut out = [0u64; 8];
        out.copy_from_slice(&limbs[..8]);
        out
    }

    pub fn zmm_u32(&self, index: u32) -> [u32; 16] {
        let mut out = [0u32; 16];
        for (lane, limb) in self.zmm_u64(index).iter().enumerate() {
            out[2 * lane] = *limb as u32;
            out[2 * lane + 1] = (*limb >> 32) as u32;
        }
        out
    }

    pub fn set_k(&mut self, index: u32, value: u64) {
        self.env
            .set_register(kreg(index), BitVector::from_u64(value, 64).unwrap())
            .unwrap();
    }

    pub fn k(&self, index: u32) -> u64 {
        self.env
            .register(kreg(index))
            .expect("k readable")
            .low_u64()
    }

    pub fn set_gpr(&mut self, index: u32, value: u64) {
        self.env
            .set_register(
                regmap::gpr(index, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }

    pub fn gpr(&self, index: u32) -> u64 {
        self.env
            .register(regmap::gpr(index, 64))
            .expect("gpr readable")
            .low_u64()
    }

    pub fn set_mxcsr(&mut self, value: u32) {
        self.env
            .set_register(mxcsr(), BitVector::from_u64(u64::from(value), 32).unwrap())
            .unwrap();
    }

    pub fn mxcsr(&self) -> u32 {
        self.env
            .register(mxcsr())
            .expect("MXCSR readable")
            .low_u64() as u32
    }

    pub fn write_memory(&mut self, address: u64, bytes: &[u8]) {
        self.env
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(address, 64).unwrap(),
                bytes,
            )
            .unwrap();
    }

    pub fn memory(&self, address: u64, len: usize) -> Vec<u8> {
        (0..len as u64)
            .map(|offset| {
                self.env
                    .memory_byte(
                        AddrSpace::Data,
                        &BitVector::from_u64(address + offset, 64).unwrap(),
                    )
                    .unwrap_or_else(|| panic!("memory byte {:#x} unset", address + offset))
            })
            .collect()
    }

    /// Decode `bytes` under the KNC personality, lift its `KNC_*` route, and
    /// run it. Returns the row mnemonic and the outcome.
    pub fn run(&mut self, bytes: &[u8]) -> (&'static str, Outcome) {
        let (mnemonic, completion) = self.execute(bytes);
        let outcome = match completion {
            Ok(ReferenceCompletion::Control(_)) => Outcome::Completed,
            other => Outcome::Stopped(format!("{other:?}")),
        };
        (mnemonic, outcome)
    }

    /// [`Self::run`], returning the concrete terminal control (successor
    /// edges with their evaluated guards) of a completed instruction.
    pub fn run_control(&mut self, bytes: &[u8]) -> (&'static str, Box<ConcreteControl>) {
        let (mnemonic, completion) = self.execute(bytes);
        match completion {
            Ok(ReferenceCompletion::Control(control)) => (mnemonic, control),
            other => panic!("{mnemonic} ({bytes:02x?}) did not complete: {other:?}"),
        }
    }

    fn execute(
        &mut self,
        bytes: &[u8],
    ) -> (
        &'static str,
        Result<ReferenceCompletion, ReferenceCompletionError>,
    ) {
        let instruction = IcedX86DecoderWithOptions::KNC
            .decode(bytes, 0x1000, &decode_context())
            .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode under KNC: {error}"))
            .instruction;
        assert_eq!(
            instruction.byte_len(),
            bytes.len(),
            "{bytes:02x?} decodes whole"
        );
        let entry = lookup(
            X86_SEMANTICS,
            sem_index(instruction.instruction())
                .unwrap_or_else(|| panic!("{bytes:02x?} has no semantic row")),
        )
        .expect("decoder semantic index is in range");
        let mut emitter = ReferenceEmitter::new(&mut self.env, ReferenceEmitterConfig::default());
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura::x86::lift(&mut context, &instruction, entry)
        };
        (entry.mnemonic, emitter.finish_vm(control).completion)
    }

    /// [`Self::run`], asserting the instruction completed.
    pub fn run_ok(&mut self, bytes: &[u8]) -> &'static str {
        let (mnemonic, outcome) = self.run(bytes);
        assert!(
            matches!(outcome, Outcome::Completed),
            "{mnemonic} ({bytes:02x?}) did not complete: {outcome:?}"
        );
        mnemonic
    }
}

// ───────────────────────────── environment hooks ─────────────────────────────

/// A test-supplied floating-point oracle: given the request and the MXCSR value
/// at evaluation time, answer `(value, neutral IEEE status bits)`, or `None` to
/// fall back to [`KncEnv`]'s built-in oracle.
pub type FpOracle = Box<dyn FnMut(&FloatingPointRequest, u32) -> Option<(u64, u32)>>;

/// One recorded non-floating-point opaque invocation: the descriptor identity
/// and the low 64 bits of each argument.
pub type OpaqueCall = (String, Vec<u64>);

/// A test-supplied answer for a value-producing opaque intrinsic (e.g. the
/// accuracy-specified KNC estimates): given the descriptor identity and the
/// arguments, answer the outputs, or `None` to fall back to the built-in
/// handling.
pub type OpaqueOracle = Box<dyn FnMut(&str, &[BitVector]) -> Option<Vec<BitVector>>>;

impl Machine {
    /// Answer choices correlated by `key` with `value` (truncated to the
    /// choice width). Unscripted unconstrained choices answer the default.
    pub fn set_choice(&mut self, key: u64, value: u64) {
        self.env.choices.insert(key, value);
    }

    /// The answer to an unconstrained choice no `set_choice` key scripts
    /// (initially zero).
    pub fn set_default_choice(&mut self, value: u64) {
        self.env.default_choice = value;
    }

    /// Every choice answered so far: correlation key (if any) and value.
    pub fn choice_log(&self) -> &[(Option<u64>, u64)] {
        &self.env.choice_log
    }

    /// Every output-free opaque invocation (cache/ordering hints) so far.
    pub fn opaque_log(&self) -> &[OpaqueCall] {
        &self.env.opaque_log
    }

    /// Every floating-point request evaluated so far, in program order.
    pub fn fp_log(&self) -> &[FloatingPointRequest] {
        &self.env.fp_log
    }

    /// Install an oracle consulted before the built-in one.
    pub fn set_fp_oracle(
        &mut self,
        oracle: impl FnMut(&FloatingPointRequest, u32) -> Option<(u64, u32)> + 'static,
    ) {
        self.env.fp_oracle = Some(Box::new(oracle));
    }

    /// Install an answer for value-producing opaque intrinsics, consulted
    /// before the built-in legacy-conversion handling.
    pub fn set_opaque_oracle(
        &mut self,
        oracle: impl FnMut(&str, &[BitVector]) -> Option<Vec<BitVector>> + 'static,
    ) {
        self.env.opaque_oracle = Some(Box::new(oracle));
    }
}

/// The reference environment of a KNC [`Machine`].
///
/// * Registers and memory are the exact [`ConcreteEnvironment`] cells.
/// * Floating point is answered with its IEEE status by a bit-exact integer
///   oracle (below) that reads MXCSR at evaluation time: `RC` resolves dynamic
///   rounding, `DAZ` flushes binary32/64 inputs and `FZ` binary32/64 tiny
///   results (KNC ISA §4.2.1: binary16 inputs are never flushed and binary16
///   outputs never flushed to zero). Tininess is detected after rounding (KNC
///   ISA §4.1.3.5). Float→integer out-of-range/NaN answers the x86 integer
///   indefinite (signed: `1 << (n-1)`, unsigned: all ones) with Invalid.
///   Add/sub/mul/FMA go through `architectura::reference::softfloat`; division, square
///   root, min/max and remainders are refused rather than approximated.
/// * The status-bearing legacy conversion intrinsics (`fp.convert*`,
///   `fp.to_sint*`, `fp.to_uint*`, `sint.to_fp*`, `uint.to_fp*`) that the
///   reference emitter routes through the opaque boundary are answered by the
///   same oracle; output-free opaque calls (eviction/ordering hints) are
///   recorded and complete; anything else is refused.
/// * Choices: scripted per correlation key, else the default for an
///   unconstrained domain, else the concrete environment's least member.
#[derive(Default)]
pub struct KncEnv {
    pub concrete: ConcreteEnvironment,
    choices: BTreeMap<u64, u64>,
    default_choice: u64,
    choice_log: Vec<(Option<u64>, u64)>,
    opaque_log: Vec<OpaqueCall>,
    fp_log: Vec<FloatingPointRequest>,
    fp_oracle: Option<FpOracle>,
    opaque_oracle: Option<OpaqueOracle>,
}

impl Deref for KncEnv {
    type Target = ConcreteEnvironment;
    fn deref(&self) -> &ConcreteEnvironment {
        &self.concrete
    }
}

impl DerefMut for KncEnv {
    fn deref_mut(&mut self) -> &mut ConcreteEnvironment {
        &mut self.concrete
    }
}

impl KncEnv {
    fn current_mxcsr(&self) -> Result<u32, EnvironmentError> {
        self.concrete
            .register(mxcsr())
            .map(|value| value.low_u64() as u32)
            .ok_or_else(|| EnvironmentError::unsupported("floating point", "MXCSR is unseeded"))
    }
}

impl RegisterEnvironment for KncEnv {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.concrete.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for KncEnv {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.store_memory(address, value, request)
    }
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.concrete.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for KncEnv {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let key = spec.request.correlation.map(|key| key.0);
        let scripted = key.and_then(|key| self.choices.get(&key).copied());
        let value = match (scripted, spec.request.domain) {
            (Some(value), _) => value,
            (None, ChoiceDomainRef::Any) => self.default_choice,
            (None, _) => {
                let value = self.concrete.choose(spec, context)?;
                self.choice_log.push((key, value.low_u64()));
                return Ok(value);
            }
        };
        let bits = spec.request.bits;
        let value = if bits >= 64 {
            value
        } else {
            value & ((1u64 << bits) - 1)
        };
        self.choice_log.push((key, value));
        BitVector::from_limbs(bits, &[value])
            .map_err(|error| EnvironmentError::failure("choice", error.to_string()))
    }
}

impl OpaqueEnvironment for KncEnv {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let name = invocation.descriptor.identity.name.as_str();
        let outputs = &invocation.descriptor.outputs;
        if outputs.is_empty() {
            let arguments = invocation
                .arguments
                .iter()
                .map(BitVector::low_u64)
                .collect();
            self.opaque_log.push((name.to_owned(), arguments));
            return Ok(Vec::new());
        }
        if let Some(outputs) = self
            .opaque_oracle
            .as_mut()
            .and_then(|oracle| oracle(name, invocation.arguments))
        {
            return Ok(outputs);
        }
        let Some(request) = legacy_fp_request(name, invocation.arguments, outputs[0].bits) else {
            return Err(EnvironmentError::unsupported(
                "opaque invocation",
                format!("the KNC harness models no outputs for `{name}`"),
            ));
        };
        let (value, status) = self.evaluate_fp_with_status(&request)?;
        match outputs.len() {
            1 => Ok(vec![value]),
            2 if outputs[1].bits == 32 => Ok(vec![
                value,
                BitVector::from_u64(u64::from(status), 32)
                    .map_err(|error| EnvironmentError::failure("opaque", error.to_string()))?,
            ]),
            _ => Err(EnvironmentError::unsupported(
                "opaque invocation",
                format!("unexpected output shape for `{name}`"),
            )),
        }
    }
}

impl FloatingPointEnvironment for KncEnv {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.evaluate_fp_with_status(request)
            .map(|(value, _)| value)
    }

    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        let mxcsr = self.current_mxcsr()?;
        self.fp_log.push(request.clone());
        let answer = match self
            .fp_oracle
            .as_mut()
            .and_then(|oracle| oracle(request, mxcsr))
        {
            Some(answer) => answer,
            None => knc_fp(request, mxcsr)?,
        };
        let value = BitVector::from_limbs(request.output_bits(), &[answer.0])
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?;
        Ok((value, answer.1))
    }
}

/// The FP request behind one legacy status-bearing conversion intrinsic.
fn legacy_fp_request(
    name: &str,
    arguments: &[BitVector],
    to_bits: u16,
) -> Option<FloatingPointRequest> {
    let suffix_round = |suffix: &str| match suffix {
        "rtz" => Some(RoundMode::Zero),
        "rne" => Some(RoundMode::Nearest),
        "rna" => Some(RoundMode::NearestAway),
        "rtp" => Some(RoundMode::Up),
        "rtn" => Some(RoundMode::Down),
        "rto" => Some(RoundMode::Odd),
        _ => None,
    };
    let (base, round) = name
        .rsplit_once('.')
        .and_then(|(base, suffix)| suffix_round(suffix).map(|round| (base, round)))
        .unwrap_or((name, RoundMode::Dynamic));
    let value = arguments.first()?.clone();
    match base {
        "fp.convert" => Some(FloatingPointRequest::Convert {
            from_bits: value.bits(),
            value,
            to_bits,
            round,
        }),
        "fp.to_sint" | "fp.to_uint" => Some(FloatingPointRequest::ToInteger {
            value,
            to_bits,
            signed: base == "fp.to_sint",
            round,
        }),
        "sint.to_fp" | "uint.to_fp" => Some(FloatingPointRequest::FromInteger {
            value,
            to_bits,
            signed: base == "sint.to_fp",
            round,
        }),
        _ => None,
    }
}

// ───────────────────────────── FP oracle ─────────────────────────────

const FP_INVALID: u32 = FpExceptionFlags::INVALID.bits();
const FP_OVERFLOW: u32 = FpExceptionFlags::OVERFLOW.bits();
const FP_UNDERFLOW: u32 = FpExceptionFlags::UNDERFLOW.bits();
const FP_INEXACT: u32 = FpExceptionFlags::INEXACT.bits();
const FP_SUBNORMAL: u32 = FpExceptionFlags::SUBNORMAL_INPUT.bits();

fn fp_refusal(detail: String) -> EnvironmentError {
    EnvironmentError::unsupported("floating point", detail)
}

/// The built-in oracle: `(value, status)` for one request under `mxcsr`.
pub fn knc_fp(request: &FloatingPointRequest, mxcsr: u32) -> Result<(u64, u32), EnvironmentError> {
    let daz = mxcsr & (1 << 6) != 0;
    let ftz = mxcsr & (1 << 15) != 0;
    let resolve = |round: RoundMode| -> Result<Rounding, EnvironmentError> {
        if round == RoundMode::Dynamic {
            return Ok(match (mxcsr >> 13) & 3 {
                0 => Rounding::NearestEven,
                1 => Rounding::TowardNegative,
                2 => Rounding::TowardPositive,
                _ => Rounding::TowardZero,
            });
        }
        Rounding::try_from(round).map_err(|error| fp_refusal(error.to_string()))
    };
    match request {
        FloatingPointRequest::Convert {
            value,
            from_bits,
            to_bits,
            round,
        } => {
            let (from, to) = (fmt(*from_bits)?, fmt(*to_bits)?);
            Ok(convert(
                from,
                to,
                value.low_u64(),
                resolve(*round)?,
                daz && *from_bits != 16,
                ftz && *to_bits != 16,
            ))
        }
        FloatingPointRequest::ToInteger {
            value,
            to_bits,
            signed,
            round,
        } => Ok(float_to_int(
            fmt(value.bits())?,
            value.low_u64(),
            *to_bits,
            *signed,
            resolve(*round)?,
            daz && value.bits() != 16,
        )),
        FloatingPointRequest::FromInteger {
            value,
            to_bits,
            signed,
            round,
        } => Ok(int_to_float(
            fmt(*to_bits)?,
            value.low_u64(),
            value.bits(),
            *signed,
            resolve(*round)?,
        )),
        FloatingPointRequest::Compare {
            predicate,
            left,
            right,
            bits,
        } => compare(
            fmt(*bits)?,
            *predicate,
            left.low_u64(),
            right.low_u64(),
            daz && *bits != 16,
        ),
        FloatingPointRequest::Unary {
            op,
            value,
            bits,
            round,
        } => {
            let f = fmt(*bits)?;
            let x = value.low_u64();
            match op {
                FpUnOp::Neg => Ok((x ^ f.sign(), 0)),
                FpUnOp::Abs => Ok((x & !f.sign(), 0)),
                FpUnOp::Round(_) => Ok(round_integral(f, x, resolve(*round)?, daz && *bits != 16)),
                other => Err(fp_refusal(format!("unary {other:?} is not modeled"))),
            }
        }
        FloatingPointRequest::Binary {
            op,
            left,
            right,
            bits,
            round,
        } => {
            let round = resolve(*round)?;
            let format =
                FloatFormat::for_width(*bits).ok_or_else(|| fp_refusal(format!("binary{bits}")))?;
            let f = fmt(*bits)?;
            let one = (f.bias() as u64) << f.man;
            let (a, b) = (left.low_u64(), right.low_u64());
            // a·1 ± b and a·b + 0 are exact single-rounding identities; the
            // zero addend is −0 except under round-down, so an exact-zero
            // product keeps its own sign.
            let (x, y, z, signs) = match op {
                FpOp::Add => (a, one, b, FmaSigns::ADD),
                FpOp::Sub => (a, one, b, FmaSigns::SUBTRACT),
                FpOp::Mul => {
                    let zero = if round == Rounding::TowardNegative {
                        0
                    } else {
                        f.sign()
                    };
                    (a, b, zero, FmaSigns::ADD)
                }
                other => return Err(fp_refusal(format!("binary {other:?} is not modeled"))),
            };
            let (value, flags) = fused_multiply_add(
                format,
                x,
                y,
                z,
                signs,
                softfloat_control(round, daz, ftz, *bits),
            );
            Ok((value, flags.bits()))
        }
        FloatingPointRequest::FusedMultiplyAdd {
            left,
            right,
            addend,
            bits,
            round,
        } => {
            let format =
                FloatFormat::for_width(*bits).ok_or_else(|| fp_refusal(format!("binary{bits}")))?;
            let (value, flags) = fused_multiply_add(
                format,
                left.low_u64(),
                right.low_u64(),
                addend.low_u64(),
                FmaSigns::ADD,
                softfloat_control(resolve(*round)?, daz, ftz, *bits),
            );
            Ok((value, flags.bits()))
        }
        other => Err(fp_refusal(format!("{other:?} is not modeled"))),
    }
}

fn softfloat_control(round: Rounding, daz: bool, ftz: bool, bits: u16) -> FpControl {
    FpControl {
        round,
        subnormal: SubnormalPolicy {
            flush_inputs: daz && bits != 16,
            flush_outputs: ftz && bits != 16,
        },
        nan: NanPropagation::IN_ORDER,
    }
}

#[derive(Clone, Copy)]
struct Fmt {
    bits: u32,
    man: u32,
    exp: u32,
}

fn fmt(bits: u16) -> Result<Fmt, EnvironmentError> {
    match bits {
        16 => Ok(Fmt {
            bits: 16,
            man: 10,
            exp: 5,
        }),
        32 => Ok(Fmt {
            bits: 32,
            man: 23,
            exp: 8,
        }),
        64 => Ok(Fmt {
            bits: 64,
            man: 52,
            exp: 11,
        }),
        other => Err(fp_refusal(format!("binary{other} is not modeled"))),
    }
}

impl Fmt {
    fn bias(self) -> i32 {
        (1 << (self.exp - 1)) - 1
    }
    fn exp_all(self) -> u64 {
        (1 << self.exp) - 1
    }
    fn sign(self) -> u64 {
        1 << (self.bits - 1)
    }
    fn man_mask(self) -> u64 {
        (1 << self.man) - 1
    }
    fn quiet(self) -> u64 {
        1 << (self.man - 1)
    }
    fn signed(self, sign: bool, magnitude: u64) -> u64 {
        if sign {
            magnitude | self.sign()
        } else {
            magnitude
        }
    }
    fn inf(self, sign: bool) -> u64 {
        self.signed(sign, self.exp_all() << self.man)
    }
    fn max_finite(self, sign: bool) -> u64 {
        self.signed(sign, ((self.exp_all() - 1) << self.man) | self.man_mask())
    }
}

enum Class {
    Nan {
        sign: bool,
        man: u64,
    },
    Inf(bool),
    Zero(bool),
    /// `(-1)^sign × sig × 2^exp`.
    Finite {
        sign: bool,
        sig: u128,
        exp: i32,
    },
}

/// Decode `x`; the flag reports an unflushed subnormal input.
fn classify(f: Fmt, x: u64, daz: bool) -> (Class, bool) {
    let sign = x & f.sign() != 0;
    let biased = (x >> f.man) & f.exp_all();
    let man = x & f.man_mask();
    if biased == f.exp_all() {
        let class = if man == 0 {
            Class::Inf(sign)
        } else {
            Class::Nan { sign, man }
        };
        return (class, false);
    }
    if biased == 0 {
        if man == 0 || daz {
            return (Class::Zero(sign), false);
        }
        let exp = 1 - f.bias() - f.man as i32;
        return (
            Class::Finite {
                sign,
                sig: u128::from(man),
                exp,
            },
            true,
        );
    }
    let exp = biased as i32 - f.bias() - f.man as i32;
    (
        Class::Finite {
            sign,
            sig: u128::from(man | (1 << f.man)),
            exp,
        },
        false,
    )
}

/// Drop the low `shift` bits of `sig`: `(kept, half bit, sticky)`. A
/// non-positive shift is an exact left shift.
fn shift_round(sig: u128, shift: i32) -> (u128, bool, bool) {
    if shift <= 0 {
        return (sig << shift.unsigned_abs(), false, false);
    }
    let shift = shift as u32;
    if shift > 128 {
        return (0, false, sig != 0);
    }
    if shift == 128 {
        return (0, sig >> 127 != 0, sig & (u128::MAX >> 1) != 0);
    }
    let sticky = sig & ((1u128 << (shift - 1)) - 1) != 0;
    (sig >> shift, (sig >> (shift - 1)) & 1 != 0, sticky)
}

fn round_up(round: Rounding, sign: bool, kept: u128, half: bool, sticky: bool) -> bool {
    match round {
        Rounding::NearestEven => half && (sticky || kept & 1 == 1),
        Rounding::NearestAway => half,
        Rounding::TowardZero => false,
        Rounding::TowardPositive => !sign && (half || sticky),
        Rounding::TowardNegative => sign && (half || sticky),
        Rounding::Odd => (half || sticky) && kept & 1 == 0,
    }
}

/// Round the nonzero `(-1)^sign × sig × 2^exp` into `f`.
fn round_pack(f: Fmt, sign: bool, sig: u128, exp: i32, round: Rounding, ftz: bool) -> (u64, u32) {
    let precision = f.man as i32 + 1;
    let emin = 1 - f.bias();
    let lead = exp + (127 - sig.leading_zeros() as i32);
    // Tininess after rounding: round to `precision` bits, exponent unbounded.
    let unbounded = lead - (precision - 1);
    let (kept, half, sticky) = shift_round(sig, unbounded - exp);
    let rounded = kept + u128::from(round_up(round, sign, kept, half, sticky));
    let tiny = if rounded >> precision != 0 {
        lead + 1
    } else {
        lead
    } < emin;
    let mut quantum = unbounded.max(emin - (precision - 1));
    let (kept, half, sticky) = shift_round(sig, quantum - exp);
    let inexact = half || sticky;
    let mut m = kept + u128::from(round_up(round, sign, kept, half, sticky));
    if m >> precision != 0 {
        m >>= 1;
        quantum += 1;
    }
    if m != 0 && quantum + (127 - m.leading_zeros() as i32) > f.bias() {
        let to_infinity = match round {
            Rounding::NearestEven | Rounding::NearestAway => true,
            Rounding::TowardZero | Rounding::Odd => false,
            Rounding::TowardPositive => !sign,
            Rounding::TowardNegative => sign,
        };
        let value = if to_infinity {
            f.inf(sign)
        } else {
            f.max_finite(sign)
        };
        return (value, FP_OVERFLOW | FP_INEXACT);
    }
    if tiny && ftz {
        return (f.signed(sign, 0), FP_UNDERFLOW | FP_INEXACT);
    }
    let mut flags = 0;
    if inexact {
        flags |= FP_INEXACT;
        if tiny {
            flags |= FP_UNDERFLOW;
        }
    }
    let m = m as u64;
    let magnitude = if m >> f.man != 0 {
        (((quantum + precision - 1 + f.bias()) as u64) << f.man) | (m & f.man_mask())
    } else {
        m
    };
    (f.signed(sign, magnitude), flags)
}

fn convert(from: Fmt, to: Fmt, x: u64, round: Rounding, daz: bool, ftz: bool) -> (u64, u32) {
    let (class, subnormal) = classify(from, x, daz);
    match class {
        Class::Nan { sign, man } => {
            let invalid = if man & from.quiet() == 0 {
                FP_INVALID
            } else {
                0
            };
            let man = if to.man >= from.man {
                man << (to.man - from.man)
            } else {
                man >> (from.man - to.man)
            };
            (
                to.signed(sign, (to.exp_all() << to.man) | man | to.quiet()),
                invalid,
            )
        }
        Class::Inf(sign) => (to.inf(sign), 0),
        Class::Zero(sign) => (to.signed(sign, 0), 0),
        Class::Finite { sign, sig, exp } => {
            let (value, flags) = round_pack(to, sign, sig, exp, round, ftz);
            // A binary16 source never reports a denormal operand (KNC ISA
            // §4.2.1.1, x86 VCVTPH2PS).
            let denormal = if subnormal && from.bits != 16 {
                FP_SUBNORMAL
            } else {
                0
            };
            (value, flags | denormal)
        }
    }
}

fn float_to_int(
    f: Fmt,
    x: u64,
    to_bits: u16,
    signed: bool,
    round: Rounding,
    daz: bool,
) -> (u64, u32) {
    let n = u32::from(to_bits);
    let all = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let indefinite = if signed { 1u64 << (n - 1) } else { all };
    let (sign, sig, exp) = match classify(f, x, daz).0 {
        Class::Nan { .. } | Class::Inf(_) => return (indefinite, FP_INVALID),
        Class::Zero(_) => return (0, 0),
        Class::Finite { sign, sig, exp } => (sign, sig, exp),
    };
    let (magnitude, inexact) = if exp >= 0 {
        if exp > 64 {
            return (indefinite, FP_INVALID);
        }
        (sig << exp as u32, false)
    } else {
        let (kept, half, sticky) = shift_round(sig, -exp);
        (
            kept + u128::from(round_up(round, sign, kept, half, sticky)),
            half || sticky,
        )
    };
    let limit = match (signed, sign) {
        (true, true) => 1u128 << (n - 1),
        (true, false) => (1u128 << (n - 1)) - 1,
        (false, true) => 0,
        (false, false) => u128::from(all),
    };
    if magnitude > limit {
        return (indefinite, FP_INVALID);
    }
    let value = if sign {
        (magnitude as u64).wrapping_neg() & all
    } else {
        magnitude as u64
    };
    (value, if inexact { FP_INEXACT } else { 0 })
}

fn int_to_float(f: Fmt, v: u64, from_bits: u16, signed: bool, round: Rounding) -> (u64, u32) {
    let n = u32::from(from_bits);
    let v = if n >= 64 { v } else { v & ((1u64 << n) - 1) };
    let negative = signed && (v >> (n - 1)) & 1 == 1;
    let magnitude = if negative {
        (1u128 << n) - u128::from(v)
    } else {
        u128::from(v)
    };
    if magnitude == 0 {
        return (0, 0);
    }
    round_pack(f, negative, magnitude, 0, round, false)
}

fn compare(
    f: Fmt,
    predicate: FpCmp,
    a: u64,
    b: u64,
    daz: bool,
) -> Result<(u64, u32), EnvironmentError> {
    let (class_a, sub_a) = classify(f, a, daz);
    let (class_b, sub_b) = classify(f, b, daz);
    let signaling = |class: &Class| matches!(class, Class::Nan { man, .. } if man & f.quiet() == 0);
    let mut flags = if sub_a || sub_b { FP_SUBNORMAL } else { 0 };
    if signaling(&class_a) || signaling(&class_b) {
        flags |= FP_INVALID;
    }
    let unordered = matches!(class_a, Class::Nan { .. }) || matches!(class_b, Class::Nan { .. });
    let key = |class: &Class, x: u64| -> i128 {
        match class {
            Class::Zero(_) => 0,
            _ => {
                let magnitude = i128::from(x & !f.sign());
                if x & f.sign() != 0 {
                    -magnitude
                } else {
                    magnitude
                }
            }
        }
    };
    let (ka, kb) = (key(&class_a, a), key(&class_b, b));
    #[allow(unreachable_patterns)]
    let result = match predicate {
        FpCmp::Oeq => !unordered && ka == kb,
        FpCmp::One => !unordered && ka != kb,
        FpCmp::Olt => !unordered && ka < kb,
        FpCmp::Ole => !unordered && ka <= kb,
        FpCmp::Ogt => !unordered && ka > kb,
        FpCmp::Oge => !unordered && ka >= kb,
        FpCmp::Ord => !unordered,
        FpCmp::Uno => unordered,
        FpCmp::Ueq => unordered || ka == kb,
        FpCmp::Une => unordered || ka != kb,
        other => return Err(fp_refusal(format!("compare {other:?} is not modeled"))),
    };
    Ok((u64::from(result), flags))
}

/// IEEE roundToIntegralExact: Invalid on sNaN, Inexact when the value moves.
fn round_integral(f: Fmt, x: u64, round: Rounding, daz: bool) -> (u64, u32) {
    match classify(f, x, daz).0 {
        Class::Nan { man, .. } => {
            let invalid = if man & f.quiet() == 0 { FP_INVALID } else { 0 };
            (x | f.quiet(), invalid)
        }
        Class::Inf(_) => (x, 0),
        Class::Zero(sign) => (f.signed(sign, 0), 0),
        Class::Finite { sign, sig, exp } => {
            if exp >= 0 {
                return (x, 0);
            }
            let (kept, half, sticky) = shift_round(sig, -exp);
            let m = kept + u128::from(round_up(round, sign, kept, half, sticky));
            let flags = if half || sticky { FP_INEXACT } else { 0 };
            if m == 0 {
                (f.signed(sign, 0), flags)
            } else {
                (round_pack(f, sign, m, 0, round, false).0, flags)
            }
        }
    }
}
