//! Host-CPU differential for NaN propagation through the negating FMA forms.
//!
//! VFMSUB*/VFNMADD*/VFNMSUB*/VFMADDSUB*/VFMSUBADD* negate the product and/or
//! the addend. On hardware the negation is part of the fused operation and
//! never touches a NaN operand: a NaN source comes back quieted with its own
//! sign. Lowering the negation to a separate sign flip of the source operand
//! would flip a NaN's sign too.
//!
//! Each VEX register form runs natively on the host and through
//! `architectura::x86::lift` with the reference emitter, with a QNaN or SNaN of
//! either sign in each operand position (and an all-finite baseline). The
//! environment's fused multiply-add primitive is itself the host's
//! `VFMADD231SS/SD`, and with exactly one NaN operand any FMA returns that NaN
//! quieted, so a difference isolates how the program composes negation.

#![cfg(all(target_arch = "x86_64", unix))]

use std::sync::Mutex;

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, Decoder, EnabledFeatures,
    FpExceptionFlags, FpUnOp, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    RegisterDesc, RegisterId, RegisterWritePolicy, ResourceLimits,
};
use iced_x86::{Code, Encoder, EncodingKind, Instruction, Register};

const MXCSR_DEFAULT: u32 = 0x1f80;

// ───────────────────────────── host execution ─────────────────────────────

/// One RWX page holding `ldmxcsr; load xmm0..2; <insn>; store xmm0; stmxcsr;
/// ldmxcsr; ret`, rewritten per call under the lock.
struct Jit(*mut u8);
unsafe impl Send for Jit {}

static JIT: Mutex<Option<Jit>> = Mutex::new(None);

/// Run `instruction` on the host with xmm0..xmm2 = `inputs` and MXCSR at its
/// default; returns xmm0 and the MXCSR status bits afterwards.
fn host_run(instruction: &[u8], inputs: [u128; 3]) -> (u128, u32) {
    const PROLOGUE: &[u8] = &[
        0x0f, 0xae, 0x57, 0x30, // ldmxcsr [rdi+48]
        0xc5, 0xfa, 0x6f, 0x07, // vmovdqu xmm0, [rdi]
        0xc5, 0xfa, 0x6f, 0x4f, 0x10, // vmovdqu xmm1, [rdi+16]
        0xc5, 0xfa, 0x6f, 0x57, 0x20, // vmovdqu xmm2, [rdi+32]
    ];
    const EPILOGUE: &[u8] = &[
        0xc5, 0xfa, 0x7f, 0x07, // vmovdqu [rdi], xmm0
        0x0f, 0xae, 0x5f, 0x34, // stmxcsr [rdi+52]
        0x0f, 0xae, 0x57, 0x30, // ldmxcsr [rdi+48]
        0xc3, // ret
    ];
    let mut guard = JIT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let page = guard
        .get_or_insert_with(|| {
            // SAFETY: an anonymous private mapping with no aliasing.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    4096,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "mmap JIT page");
            Jit(ptr.cast())
        })
        .0;
    let code: Vec<u8> = [PROLOGUE, instruction, EPILOGUE].concat();
    // SAFETY: the page is 4096 bytes and exclusively ours under the lock.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
    let mut frame = [0_u8; 64];
    for (index, value) in inputs.iter().enumerate() {
        frame[16 * index..16 * index + 16].copy_from_slice(&value.to_le_bytes());
    }
    frame[48..52].copy_from_slice(&MXCSR_DEFAULT.to_le_bytes());
    // SAFETY: the page holds a complete sysv64 leaf function that touches only
    // xmm0..xmm2, MXCSR (restored) and the 64-byte frame passed in rdi.
    let function: extern "sysv64" fn(*mut u8) = unsafe { std::mem::transmute(page) };
    function(frame.as_mut_ptr());
    let result = u128::from_le_bytes(frame[..16].try_into().unwrap());
    let mxcsr = u32::from_le_bytes(frame[52..56].try_into().unwrap());
    (result, mxcsr & 0x3f)
}

fn encode(instruction: &Instruction) -> Vec<u8> {
    let mut encoder = Encoder::new(64);
    encoder.encode(instruction, 0x1000).expect("encodes");
    encoder.take_buffer()
}

/// The host's fused `left * right + addend` (`VFMADD231Sx xmm0, xmm1, xmm2`).
fn host_fma(bits: u16, left: u64, right: u64, addend: u64) -> (u64, u32) {
    let code = if bits == 32 {
        Code::VEX_Vfmadd231ss_xmm_xmm_xmmm32
    } else {
        Code::VEX_Vfmadd231sd_xmm_xmm_xmmm64
    };
    let instruction =
        Instruction::with3(code, Register::XMM0, Register::XMM1, Register::XMM2).unwrap();
    let (value, status) = host_run(
        &encode(&instruction),
        [u128::from(addend), u128::from(left), u128::from(right)],
    );
    let mask = if bits == 32 {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    };
    (value as u64 & mask, status)
}

/// MXCSR IE DE ZE OE UE PE → the neutral `FpExceptionFlags` image.
fn neutral_flags(mxcsr: u32) -> u32 {
    let mut flags = FpExceptionFlags::NONE;
    for (bit, flag) in [
        (0, FpExceptionFlags::INVALID),
        (1, FpExceptionFlags::SUBNORMAL_INPUT),
        (2, FpExceptionFlags::DIVIDE_BY_ZERO),
        (3, FpExceptionFlags::OVERFLOW),
        (4, FpExceptionFlags::UNDERFLOW),
        (5, FpExceptionFlags::INEXACT),
    ] {
        if mxcsr >> bit & 1 == 1 {
            flags.insert(flag);
        }
    }
    flags.bits()
}

// ───────────────────────────── archsem execution ─────────────────────────────

#[derive(Default)]
struct HostFmaEnv {
    concrete: ConcreteEnvironment,
}

impl RegisterEnvironment for HostFmaEnv {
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

impl MemoryEnvironment for HostFmaEnv {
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
}

impl ChoiceEnvironment for HostFmaEnv {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.choose(spec, context)
    }
}

impl OpaqueEnvironment for HostFmaEnv {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.concrete.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for HostFmaEnv {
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
        let (value, bits, status) = match request {
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: bits @ (32 | 64),
                ..
            } => {
                let (value, mxcsr) =
                    host_fma(*bits, left.low_u64(), right.low_u64(), addend.low_u64());
                (value, *bits, neutral_flags(mxcsr))
            }
            // `FpUnOp::Neg` is the IEEE sign-bit flip.
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: bits @ (32 | 64),
                ..
            } => (value.low_u64() ^ (1 << (bits - 1)), *bits, 0),
            other => {
                return Err(EnvironmentError::unsupported(
                    "floating point",
                    format!("host FMA oracle: {other:?}"),
                ))
            }
        };
        let value = BitVector::from_u64(value, bits)
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?;
        Ok((value, status))
    }
}

fn mxcsr() -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32)
}

fn xmm(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 128)
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                architectura_core::DecodeFeature(u16::try_from(id).expect("small manifest"))
            }),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn archsem_run(bytes: &[u8], inputs: [u128; 3]) -> (u128, u32) {
    let insn = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .expect("decodes")
        .instruction;
    let index = sem_index(insn.instruction()).expect("has a row");
    let entry = lookup(X86_SEMANTICS, index).expect("valid row");
    let mut environment = HostFmaEnv::default();
    environment
        .concrete
        .set_register(
            mxcsr(),
            BitVector::from_u64(u64::from(MXCSR_DEFAULT), 32).unwrap(),
        )
        .unwrap();
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 10) | (1 << 18)), // OSXMMEXCPT, OSXSAVE
        (regmap::XCR0, 0xe7),
    ] {
        environment
            .concrete
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    for (index, value) in inputs.iter().enumerate() {
        environment
            .concrete
            .set_register(
                xmm(index as u32),
                BitVector::from_u128(*value, 128).unwrap(),
            )
            .unwrap();
    }
    let completion = {
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
        let mut state = NoState;
        let control = {
            let mut context = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).unwrap(),
                insn_va: insn.address(),
                next_va: insn.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
            };
            architectura::x86::lift(&mut context, &insn, entry)
        };
        emitter.finish_vm(control).completion
    };
    assert!(
        matches!(completion, Ok(ReferenceCompletion::Control(_))),
        "{} did not fall through: {completion:?}",
        entry.mnemonic
    );
    let value = environment.concrete.read_register(xmm(0)).unwrap();
    let limbs = value.limbs();
    let result = u128::from(limbs[0]) | (u128::from(limbs[1]) << 64);
    let status = environment
        .concrete
        .read_register(mxcsr())
        .unwrap()
        .low_u64() as u32
        & 0x3f;
    (result, status)
}

// ───────────────────────────── the differential ─────────────────────────────

fn replicate(element: u64, bits: u16) -> u128 {
    (0..128 / bits).fold(0, |acc, lane| acc | (u128::from(element) << (lane * bits)))
}

/// Every VEX FMA register form at VL=128, with its element width.
fn fma_forms() -> Vec<(Code, u16)> {
    Code::values()
        .filter(|code| code.encoding() == EncodingKind::VEX)
        .filter_map(|code| {
            let name = format!("{code:?}");
            let fma = ["VEX_Vfmadd", "VEX_Vfmsub", "VEX_Vfnmadd", "VEX_Vfnmsub"]
                .iter()
                .any(|prefix| name.starts_with(prefix));
            // FMA3 only: the AMD FMA4 forms share the prefixes but name no
            // 132/213/231 operand order, and the Intel host lacks FMA4.
            let fma3 = ["132", "213", "231"]
                .iter()
                .any(|order| name.contains(order));
            if !fma || !fma3 || !name.contains("_xmm_xmm_xmmm") {
                return None;
            }
            let lower = name.to_ascii_lowercase();
            let elem = if lower.contains("ps_") || lower.contains("ss_") {
                32
            } else {
                64
            };
            Some((code, elem))
        })
        .collect()
}

#[test]
fn negating_fma_forms_propagate_nan_signs_like_the_host_cpu() {
    if !std::arch::is_x86_feature_detected!("fma") {
        eprintln!("host has no FMA; skipping");
        return;
    }
    let forms = fma_forms();
    // 3 operand orders x {add, sub, nmadd, nmsub, addsub, subadd} x {ps, pd} +
    // 3 x {add, sub, nmadd, nmsub} x {ss, sd}.
    assert_eq!(forms.len(), 60, "VEX FMA xmm register forms");
    let mut mismatches = Vec::new();
    let mut compared = 0;
    for (code, bits) in forms {
        let (finite, nans): ([u64; 3], [u64; 4]) = if bits == 32 {
            (
                [0x3fc0_0000, 0xc010_0000, 0x3f40_0000], // 1.5, -2.25, 0.75
                [0x7fc0_0011, 0xffc0_0022, 0x7f80_0033, 0xff80_0044],
            )
        } else {
            (
                [
                    0x3ff8_0000_0000_0000,
                    0xc002_0000_0000_0000,
                    0x3fe8_0000_0000_0000,
                ],
                [
                    0x7ff8_0000_0000_0011,
                    0xfff8_0000_0000_0022,
                    0x7ff0_0000_0000_0033,
                    0xfff0_0000_0000_0044,
                ],
            )
        };
        let instruction =
            Instruction::with3(code, Register::XMM0, Register::XMM1, Register::XMM2).unwrap();
        let bytes = encode(&instruction);
        let mut cases = vec![finite];
        for position in 0..3 {
            for nan in nans {
                let mut operands = finite;
                operands[position] = nan;
                cases.push(operands);
            }
        }
        for operands in cases {
            let inputs = operands.map(|element| replicate(element, bits));
            let host = host_run(&bytes, inputs);
            let archsem = archsem_run(&bytes, inputs);
            compared += 1;
            if host != archsem {
                mismatches.push(format!(
                    "{code:?} inputs {operands:x?}: host {:#034x}/{:#04x} archsem {:#034x}/{:#04x}",
                    host.0, host.1, archsem.0, archsem.1
                ));
            }
        }
    }
    assert_eq!(compared, 60 * 13);
    assert!(
        mismatches.is_empty(),
        "{} of {compared} cases differ from the host:\n  {}",
        mismatches.len(),
        mismatches.join("\n  ")
    );
}
