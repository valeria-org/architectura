//! Host-CPU differential of archsem's 64-bit legacy-MMX semantics, including
//! the MMX/x87 aliased state.
//!
//! Every iced `Code` with an MMX operand that this host executes (MMX, SSE,
//! SSE2 and SSSE3 `mm` forms, register/immediate operands) plus EMMS runs
//! twice: through `archsem-ref` (LONG64 lift, concrete reference execution)
//! and on the CPU between `FXRSTOR64`/`FXSAVE64` of a seeded x87 image whose
//! TOP is non-zero, whose tag word has empty registers, and whose physical
//! registers hold arbitrary 80-bit patterns. Compared: the touched GPRs, all
//! eight physical registers (MMn = Rn[63:0] and the Rn[79:64] fill), the
//! abridged tag word and TOP. Memory forms are covered by the 32-bit
//! harness (`x86_host_cpu_fuzz_32.rs`). Any mismatch fails the test.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{coverage, profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature,
    Decoder as ArchDecoder, EnabledFeatures, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState,
    NoState, RegisterDesc, RegisterRole, RegisterWritePolicy, ResourceLimits, SemanticCoverage,
};
use iced_x86::{
    Code, CpuidFeature, Encoder, EncodingKind, Instruction, OpCodeOperandKind, Register,
};

const VA: u64 = 0x1000;
const MM: [Register; 4] = [Register::MM0, Register::MM1, Register::MM2, Register::MM3];
/// GPR operand slots; RBX/RBP/RSP are avoided (reserved by inline asm).
const GPR64: [Register; 4] = [Register::RAX, Register::RCX, Register::RDX, Register::RSI];
const GPR32: [Register; 4] = [Register::EAX, Register::ECX, Register::EDX, Register::ESI];
const GPR_CID: [u32; 4] = [0, 1, 2, 6];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Mmx {
    gpr: [u64; 4],
    /// Physical x87 registers R0..R7 (80 bits, little-endian).
    st: [[u8; 10]; 8],
    /// FXSAVE abridged tag: bit p set when physical register p is valid.
    ftw: u8,
    top: u8,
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

// ───────────────────────── cases ─────────────────────────

fn host_feature(feature: CpuidFeature) -> bool {
    matches!(
        feature,
        CpuidFeature::MMX
            | CpuidFeature::SSE
            | CpuidFeature::SSE2
            | CpuidFeature::SSSE3
            | CpuidFeature::X64
    )
}

fn cases() -> Vec<(Instruction, Vec<u8>)> {
    let mut out = Vec::new();
    for code in Code::values() {
        if code == Code::INVALID
            || !code.op_code().mode64()
            || code.encoding() != EncodingKind::Legacy
            || !code.cpuid_features().iter().all(|&f| host_feature(f))
        {
            continue;
        }
        let kinds = code.op_code().op_kinds();
        let has_mm = kinds.iter().any(|k| {
            matches!(
                k,
                OpCodeOperandKind::mm_reg | OpCodeOperandKind::mm_rm | OpCodeOperandKind::mm_or_mem
            )
        });
        if !has_mm && code != Code::Emms {
            continue;
        }
        let has_imm = kinds.contains(&OpCodeOperandKind::imm8);
        let imms: &[u32] = if has_imm {
            &[
                0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 0x1b, 0x93, 0xff,
            ]
        } else {
            &[0]
        };
        for &imm in imms {
            for rotate in 0..2 {
                let mut instr = Instruction::new();
                instr.set_code(code);
                let mut ok = true;
                for (i, kind) in kinds.iter().enumerate() {
                    let slot = (i + rotate) % 4;
                    let register = match kind {
                        OpCodeOperandKind::mm_reg
                        | OpCodeOperandKind::mm_rm
                        | OpCodeOperandKind::mm_or_mem => MM[slot],
                        OpCodeOperandKind::r32_or_mem
                        | OpCodeOperandKind::r32_reg
                        | OpCodeOperandKind::r32_rm => GPR32[slot],
                        OpCodeOperandKind::r64_or_mem
                        | OpCodeOperandKind::r64_reg
                        | OpCodeOperandKind::r64_rm => GPR64[slot],
                        OpCodeOperandKind::imm8 => {
                            instr.set_op_kind(i as u32, iced_x86::OpKind::Immediate8);
                            instr.set_immediate8(imm as u8);
                            continue;
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    };
                    instr.set_op_kind(i as u32, iced_x86::OpKind::Register);
                    instr.set_op_register(i as u32, register);
                }
                if !ok {
                    break;
                }
                let mut encoder = Encoder::new(64);
                if encoder.encode(&instr, VA).is_err() {
                    break;
                }
                out.push((instr, encoder.take_buffer()));
            }
        }
    }
    out
}

fn seeds() -> Vec<Mmx> {
    let patterns: [u64; 16] = [
        0,
        u64::MAX,
        0xAAAA_AAAA_AAAA_AAAA,
        0x5555_5555_5555_5555,
        0x8000_0000_8000_0000,
        1,
        0x0123_4567_89AB_CDEF,
        0xFEDC_BA98_7654_3210,
        0x7FFF_8000_0001_FFFF,
        0x8000_7FFF_FFFF_0001,
        0x80FF_7F01_00FE_8180,
        0x7F80_0000_FF80_0000,
        0x3F80_0000_C000_0000,
        0x0000_0001_8000_0000,
        0xFFFF_FFFF_0000_0000,
        0x1234_5678_9ABC_DEF0,
    ];
    let mut out = Vec::new();
    for (index, &pattern) in patterns.iter().enumerate() {
        let mut state = Mmx {
            gpr: [0; 4],
            st: [[0; 10]; 8],
            ftw: [0xA5, 0x00, 0xFF, 0x3C][index % 4],
            top: [5, 0, 3, 7][index % 4],
        };
        for (slot, gpr) in state.gpr.iter_mut().enumerate() {
            *gpr = pattern.rotate_left(slot as u32 * 17) ^ patterns[(index + slot + 3) % 16];
        }
        for (physical, st) in state.st.iter_mut().enumerate() {
            let value =
                pattern.rotate_left(physical as u32 * 13) ^ patterns[(index + physical) % 16];
            st[..8].copy_from_slice(&value.to_le_bytes());
            st[8..].copy_from_slice(
                &((0x3FF0 + physical as u16) ^ (index as u16) << 12).to_le_bytes(),
            );
        }
        out.push(state);
    }
    // Small shift counts in MM1 / the second GPR slot.
    for count in [
        0u64,
        1,
        3,
        7,
        8,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        1 << 32,
    ] {
        let mut state = out[7];
        state.st[1][..8].copy_from_slice(&count.to_le_bytes());
        state.st[2][..8].copy_from_slice(&count.to_le_bytes());
        out.push(state);
    }
    out
}

// ───────────────────────── host ─────────────────────────

#[repr(C, align(64))]
struct FxImage([u8; 512]);

struct ExecPage(*mut u8);

impl ExecPage {
    fn new(bytes: &[u8]) -> Self {
        unsafe {
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
            .cast::<u8>();
            assert!(ptr.cast() != libc::MAP_FAILED);
            // fxrstor64 [rdi]; <insn>; fxsave64 [rdi]; ret
            let mut code = vec![0x48, 0x0F, 0xAE, 0x0F];
            code.extend_from_slice(bytes);
            code.extend_from_slice(&[0x48, 0x0F, 0xAE, 0x07, 0xC3]);
            std::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            assert_eq!(
                libc::mprotect(ptr.cast(), 4096, libc::PROT_READ | libc::PROT_EXEC),
                0
            );
            Self(ptr)
        }
    }
}

impl Drop for ExecPage {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.0.cast(), 4096);
        }
    }
}

fn host_execute(bytes: &[u8], start: &Mmx) -> Mmx {
    let page = ExecPage::new(bytes);
    let mut image = FxImage([0; 512]);
    unsafe {
        core::arch::asm!("fxsave64 [{0}]", in(reg) image.0.as_mut_ptr(), options(nostack));
    }
    image.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
    image.0[2..4].copy_from_slice(&(u16::from(start.top) << 11).to_le_bytes());
    image.0[4] = start.ftw;
    image.0[6..24].fill(0);
    for i in 0..8 {
        let physical = (usize::from(start.top) + i) % 8;
        let field = 32 + 16 * i;
        image.0[field..field + 16].fill(0);
        image.0[field..field + 10].copy_from_slice(&start.st[physical]);
    }
    let [mut a, mut c, mut d, mut s] = start.gpr;
    unsafe {
        core::arch::asm!(
            "call {stub}",
            stub = in(reg) page.0,
            inout("rax") a,
            inout("rcx") c,
            inout("rdx") d,
            inout("rsi") s,
            in("rdi") image.0.as_mut_ptr(),
            clobber_abi("C"),
        );
        core::arch::asm!("fninit", options(nostack));
    }
    let top = (u16::from_le_bytes([image.0[2], image.0[3]]) >> 11) as u8 & 7;
    let mut st = [[0u8; 10]; 8];
    for (i, slot) in (0..8).map(|i| (i, (usize::from(top) + i) % 8)) {
        let field = 32 + 16 * i;
        st[slot].copy_from_slice(&image.0[field..field + 10]);
    }
    Mmx {
        gpr: [a, c, d, s],
        st,
        ftw: image.0[4],
        top,
    }
}

// ───────────────────────── archsem ─────────────────────────

/// GPR sub-registers alias their 64-bit parent (32-bit writes zero-extend);
/// the 64-bit MMX view of a physical x87 register aliases its low 64 bits.
struct Env {
    inner: ConcreteEnvironment,
}

fn parent(register: RegisterDesc) -> Option<RegisterDesc> {
    let id = register.id;
    if id.role != RegisterRole::Physical {
        return None;
    }
    if id.cid < 16 && register.bits < 64 {
        return Some(regmap::gpr(id.cid, 64));
    }
    if (regmap::ST_BASE..regmap::ST_BASE + 8).contains(&id.cid) && register.bits < 80 {
        return Some(RegisterDesc::physical(id.cid, regmap::ARCH, 80));
    }
    None
}

fn slice(full: &BitVector, offset: u16, bits: u16) -> Result<BitVector, EnvironmentError> {
    let fail = |e: architectura::reference::EvaluationError| {
        EnvironmentError::failure("register", e.to_string())
    };
    if offset == 0 {
        return full.truncate(bits).map_err(fail);
    }
    let value = (full.low_u64() >> offset) & ((1u64 << bits) - 1);
    BitVector::from_u64(value, bits).map_err(fail)
}

impl RegisterEnvironment for Env {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        match parent(register) {
            Some(p) => {
                let full = self.inner.read_register(p)?;
                slice(&full, register.id.offset, register.bits)
            }
            None => self.inner.read_register(register),
        }
    }

    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        let Some(p) = parent(register) else {
            return self.inner.write_register(register, value, policy);
        };
        let full = self.inner.read_register(p)?;
        let previous = slice(&full, register.id.offset, register.bits)?;
        let next = if p.bits == 64 && register.bits == 32 && register.id.offset == 0 {
            value.low_u64() & 0xFFFF_FFFF
        } else {
            let offset = u32::from(register.id.offset);
            let mask = if register.bits >= 64 {
                u64::MAX
            } else {
                ((1u64 << register.bits) - 1) << offset
            };
            (full.low_u64() & !mask) | ((value.low_u64() << offset) & mask)
        };
        let mut limbs = full.limbs().to_vec();
        limbs[0] = next;
        let next = BitVector::from_limbs(p.bits, &limbs)
            .map_err(|e| EnvironmentError::failure("register", e.to_string()))?;
        self.inner
            .write_register(p, &next, RegisterWritePolicy::Default)?;
        Ok(Some(previous))
    }
}

impl MemoryEnvironment for Env {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for Env {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        if spec.request.correlation
            == Some(architectura_core::ChoiceKey::new(
                architectura::x86::x87_policy::EMMS_RESETS_TOP_KEY,
            ))
        {
            static RESETS_TOP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
                let start = Mmx {
                    top: 3,
                    ..seeds()[0]
                };
                match host_execute(&[0x0f, 0x77], &start).top {
                    0 => true,
                    3 => false,
                    top => panic!("unexpected TOP after EMMS: {top}"),
                }
            });
            return BitVector::from_u64(u64::from(*RESETS_TOP), spec.request.bits)
                .map_err(|e| EnvironmentError::failure("EMMS choice", e.to_string()));
        }
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for Env {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for Env {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(request)
    }
}

fn st_bits(bytes: &[u8; 10]) -> BitVector {
    let low = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let high = u64::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    BitVector::from_limbs(80, &[low, high]).unwrap()
}

fn archsem_execute(bytes: &[u8], start: &Mmx) -> Result<Mmx, String> {
    let decoded = IcedX86Decoder
        .decode(bytes, VA, &decode_context())
        .map_err(|e| format!("decode: {e}"))?;
    let instruction = decoded.instruction;
    let index = sem_index(instruction.instruction()).ok_or("no semantic index")?;
    let entry = lookup(X86_SEMANTICS, index).ok_or("index out of range")?;
    let fidelity = coverage::audited_fidelity_for_form(entry, true);
    if !matches!(
        fidelity.coverage,
        SemanticCoverage::Exact | SemanticCoverage::OpaqueDataflow
    ) {
        return Err(format!("not admitted: {:?}", fidelity.coverage));
    }
    let mut env = Env {
        inner: ConcreteEnvironment::new(),
    };
    // Linux user mode runs with x87/MMX available (CR0.EM and CR0.TS clear).
    env.inner
        .set_register(
            regmap::system(regmap::CR_BASE, 64),
            BitVector::from_u64(0x8005_0033, 64).unwrap(),
        )
        .unwrap();
    // Match the native FXRSTOR image used by host_execute for the pending-#MF check.
    for (cid, word) in [
        (regmap::FPCW, 0x037f),
        (regmap::FPSW, u16::from(start.top) << 11),
    ] {
        env.inner
            .set_register(
                RegisterDesc::physical(cid, regmap::ARCH, 16),
                BitVector::from_u64(u64::from(word), 16).unwrap(),
            )
            .unwrap();
    }
    for cid in 0..16u32 {
        let value = GPR_CID
            .iter()
            .position(|&c| c == cid)
            .map_or(0x1111_1111_1111_1111 * u64::from(cid), |slot| {
                start.gpr[slot]
            });
        env.inner
            .set_register(
                regmap::gpr(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    for p in 0..8 {
        env.inner
            .set_register(
                RegisterDesc::physical(regmap::ST_BASE + p, regmap::ARCH, 80),
                st_bits(&start.st[p as usize]),
            )
            .unwrap();
    }
    let mut tags = 0u64;
    for p in 0..8 {
        if start.ftw & (1 << p) == 0 {
            tags |= 3 << (2 * p);
        }
    }
    env.inner
        .set_register(
            RegisterDesc::physical(regmap::FPTW, regmap::ARCH, 16),
            BitVector::from_u64(tags, 16).unwrap(),
        )
        .unwrap();
    env.inner
        .set_register(
            RegisterDesc::physical(regmap::X87_TOP, regmap::ARCH, 3),
            BitVector::from_u64(u64::from(start.top), 3).unwrap(),
        )
        .unwrap();
    let execution = {
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        let mut arch_state = NoState;
        let control = {
            let mut ctx = LiftCtx {
                emitter: &mut emitter,
                arch: &X86_MANIFEST,
                mode: LONG64,
                profile: profile_of(LONG64).expect("long64 profile"),
                insn_va: instruction.address(),
                next_va: instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut arch_state,
            };
            architectura::x86::lift(&mut ctx, &instruction, entry)
        };
        emitter.finish_vm(control)
    };
    match execution.completion {
        Ok(ReferenceCompletion::Control(_)) => {}
        other => return Err(format!("completion: {other:?}")),
    }
    let mut out = *start;
    for (slot, &cid) in GPR_CID.iter().enumerate() {
        out.gpr[slot] = env.inner.register(regmap::gpr(cid, 64)).unwrap().low_u64();
    }
    for p in 0..8u32 {
        let value = env
            .inner
            .register(RegisterDesc::physical(
                regmap::ST_BASE + p,
                regmap::ARCH,
                80,
            ))
            .unwrap();
        let limbs = value.limbs();
        out.st[p as usize][..8].copy_from_slice(&limbs[0].to_le_bytes());
        out.st[p as usize][8..].copy_from_slice(&(limbs[1] as u16).to_le_bytes());
    }
    let tags = env
        .inner
        .register(RegisterDesc::physical(regmap::FPTW, regmap::ARCH, 16))
        .unwrap()
        .low_u64();
    out.ftw = (0..8)
        .filter(|p| (tags >> (2 * p)) & 3 != 3)
        .fold(0u8, |acc, p| acc | (1 << p));
    out.top = env
        .inner
        .register(RegisterDesc::physical(regmap::X87_TOP, regmap::ARCH, 3))
        .unwrap()
        .low_u64() as u8;
    Ok(out)
}

#[test]
fn mmx_semantics_and_x87_alias_state_match_the_host_cpu() {
    assert!(
        std::is_x86_feature_detected!("ssse3"),
        "SSSE3 host required"
    );
    let cases = cases();
    let states = seeds();
    let mut compared = std::collections::BTreeSet::new();
    let mut refused = Vec::new();
    let mut mismatches = Vec::new();
    for (instr, bytes) in &cases {
        let name = format!("{:?}", instr.code());
        for start in &states {
            let asem = match archsem_execute(bytes, start) {
                Ok(state) => state,
                Err(error) => {
                    refused.push(format!("{name} {bytes:02x?}: {error}"));
                    break;
                }
            };
            let host = host_execute(bytes, start);
            compared.insert(name.clone());
            if host != asem {
                mismatches.push(format!(
                    "{name} {bytes:02x?}\n  start {start:x?}\n  host  {host:x?}\n  asem  {asem:x?}"
                ));
            }
        }
    }
    eprintln!(
        "host mmx: cases={} encodings_compared={} refused={} mismatches={}",
        cases.len(),
        compared.len(),
        refused.len(),
        mismatches.len()
    );
    assert!(
        refused.is_empty(),
        "archsem refused:\n{}",
        refused.join("\n")
    );
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        compared.len() >= 90,
        "only {} MMX encodings compared",
        compared.len()
    );
}
