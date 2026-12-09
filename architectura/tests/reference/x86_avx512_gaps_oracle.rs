//! Concrete execution of the AVX-512 families closed by the `avx512_gaps`
//! table slice, against expectations computed independently from the SDM
//! pseudocode.
//!
//! The host has no AVX-512, so real encodings (built with iced's encoder) are
//! decoded, lifted through `architectura::x86::lift` and executed by the reference
//! emitter. Integer families are checked bit-exactly. AVX512_4FMAPS uses
//! `architectura::reference::softfloat` as its binary32 oracle: the expected values come
//! from the same single-rounding FMA primitive, so these checks pin the
//! program's composition — the register block, the per-step operand order and
//! rounding points, the product negation, mask merge/zero, the mask-gated
//! MXCSR status, and the memory-fault-suppressing m128 load.

use architectura::reference::softfloat::{
    fused_multiply_add, FloatFormat, FmaSigns, FpControl, NanPropagation, Rounding, SubnormalPolicy,
};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, Decoder,
    EnabledFeatures, FpUnOp, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState, NoState,
    RegisterDesc, RegisterId, RegisterWritePolicy, ResourceLimits, RoundMode,
};
use iced_x86::{Code, Encoder, Instruction, MemoryOperand, Register};

const MXCSR_DEFAULT: u64 = 0x1f80;
const BASE: u64 = 0x10_0000;

// ───────────────────────────── environment ─────────────────────────────

fn control(round: Rounding) -> FpControl {
    FpControl {
        round,
        // MXCSR.DAZ/FTZ are clear in every test below.
        subnormal: SubnormalPolicy::IEEE,
        nan: NanPropagation::IN_ORDER,
    }
}

#[derive(Default)]
struct Oracle {
    concrete: ConcreteEnvironment,
}

impl Oracle {
    fn rounding(&mut self, mode: RoundMode) -> Result<Rounding, EnvironmentError> {
        if mode == RoundMode::Dynamic {
            let mxcsr = self.concrete.read_register(mxcsr())?.low_u64();
            return Ok(match (mxcsr >> 13) & 3 {
                0 => Rounding::NearestEven,
                1 => Rounding::TowardNegative,
                2 => Rounding::TowardPositive,
                _ => Rounding::TowardZero,
            });
        }
        Rounding::try_from(mode)
            .map_err(|error| EnvironmentError::unsupported("floating point", error.to_string()))
    }
}

impl RegisterEnvironment for Oracle {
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

impl MemoryEnvironment for Oracle {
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

impl ChoiceEnvironment for Oracle {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.choose(spec, context)
    }
}

impl OpaqueEnvironment for Oracle {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.concrete.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for Oracle {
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
        let refuse = |detail: &str| EnvironmentError::unsupported("floating point", detail);
        let (value, flags) = match request {
            FloatingPointRequest::FusedMultiplyAdd {
                left,
                right,
                addend,
                bits: 32,
                round,
            } => {
                let round = self.rounding(*round)?;
                let (value, flags) = fused_multiply_add(
                    FloatFormat::BINARY32,
                    left.low_u64(),
                    right.low_u64(),
                    addend.low_u64(),
                    FmaSigns::ADD,
                    control(round),
                );
                (value, flags.bits())
            }
            // x86 negation is a sign-bit flip that raises nothing.
            FloatingPointRequest::Unary {
                op: FpUnOp::Neg,
                value,
                bits: 32,
                ..
            } => (value.low_u64() ^ 0x8000_0000, 0),
            _ => return Err(refuse("binary32 oracle: fma and negation only")),
        };
        let value = BitVector::from_u64(value, 32)
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))?;
        Ok((value, flags))
    }
}

// ───────────────────────────── harness ─────────────────────────────

fn mxcsr() -> RegisterDesc {
    RegisterDesc::new(RegisterId::system(regmap::MXCSR, regmap::ARCH), 32)
}

fn vec(index: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, bits)
}

fn k(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, 64)
}

fn rax() -> RegisterDesc {
    RegisterDesc::physical(regmap::RAX, regmap::ARCH, 64)
}

fn lanes_to_bits(values: &[u64], elem_bits: u16) -> BitVector {
    let total = elem_bits as usize * values.len();
    let mut limbs = vec![0_u64; total.div_ceil(64)];
    for (lane, &value) in values.iter().enumerate() {
        let value = if elem_bits == 64 {
            value
        } else {
            value & ((1 << elem_bits) - 1)
        };
        let bit = lane * elem_bits as usize;
        limbs[bit / 64] |= value << (bit % 64);
    }
    BitVector::from_limbs(total as u16, &limbs).unwrap()
}

fn bits_to_lanes(value: &BitVector, elem_bits: u16) -> Vec<u64> {
    let limbs = value.limbs();
    (0..value.bits() as usize / elem_bits as usize)
        .map(|lane| {
            let bit = lane * elem_bits as usize;
            let raw = limbs[bit / 64] >> (bit % 64);
            if elem_bits == 64 {
                raw
            } else {
                raw & ((1 << elem_bits) - 1)
            }
        })
        .collect()
}

fn encode(instruction: Instruction) -> Vec<u8> {
    let mut encoder = Encoder::new(64);
    encoder.encode(&instruction, 0x1000).expect("encodes");
    encoder.take_buffer()
}

fn masked(mut instruction: Instruction, mask: Register, zeroing: bool) -> Instruction {
    instruction.set_op_mask(mask);
    instruction.set_zeroing_masking(zeroing);
    instruction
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

/// Lift and execute one instruction; every register it reads must be set.
fn run(
    instruction: Instruction,
    registers: &[(RegisterDesc, BitVector)],
    memory: &[(u64, Vec<u8>)],
) -> Oracle {
    let bytes = encode(instruction);
    let insn = IcedX86Decoder
        .decode(&bytes, 0x1000, &decode_context())
        .expect("decodes")
        .instruction;
    let index = sem_index(insn.instruction()).expect("has a row");
    let entry = lookup(X86_SEMANTICS, index).expect("valid row");
    let mut environment = Oracle::default();
    environment
        .concrete
        .set_register(mxcsr(), BitVector::from_u64(MXCSR_DEFAULT, 32).unwrap())
        .unwrap();
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 18) | (1 << 10)), // OSXSAVE, OSXMMEXCPT
        (regmap::XCR0, 0xe7),                         // x87 and AVX-512 state
    ] {
        environment
            .concrete
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    for (register, value) in registers {
        environment
            .concrete
            .set_register(*register, value.clone())
            .unwrap();
    }
    for (address, bytes) in memory {
        environment
            .concrete
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(*address, 64).unwrap(),
                bytes,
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
    match completion {
        Ok(ReferenceCompletion::Control(_)) => environment,
        other => panic!("{} did not fall through: {other:?}", entry.mnemonic),
    }
}

fn read(environment: &mut Oracle, register: RegisterDesc) -> BitVector {
    environment.concrete.read_register(register).unwrap()
}

fn byte_at(environment: &Oracle, address: u64) -> Option<u8> {
    environment
        .concrete
        .memory_byte(AddrSpace::Data, &BitVector::from_u64(address, 64).unwrap())
}

fn le_bytes(values: &[u64], elem_bits: u16) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes()[..elem_bits as usize / 8].to_vec())
        .collect()
}

/// Apply `{k}{z}` at element granularity.
fn merge(computed: &[u64], old: &[u64], mask: u64, zeroing: bool) -> Vec<u64> {
    computed
        .iter()
        .zip(old)
        .enumerate()
        .map(|(lane, (&new, &old))| {
            if mask >> lane & 1 == 1 {
                new
            } else if zeroing {
                0
            } else {
                old
            }
        })
        .collect()
}

/// A deterministic pseudo-random lane source.
fn lanes(seed: u64, count: usize, elem_bits: u16) -> Vec<u64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if elem_bits == 64 {
                state
            } else {
                state & ((1 << elem_bits) - 1)
            }
        })
        .collect()
}

// ───────────────────────────── block shuffles ─────────────────────────────

fn shuffle_expected(src1: &[u64], src2: &[u64], elem_bits: u16, imm: u8) -> Vec<u64> {
    let per_block = 128 / elem_bits as usize;
    let blocks = src1.len() / per_block;
    let field = blocks / 2; // 1-bit fields at VL=256, 2-bit at VL=512
    let mut out = Vec::new();
    for block in 0..blocks {
        let select = (imm as usize >> (block * field)) & (blocks - 1);
        let source = if block < blocks / 2 { src1 } else { src2 };
        out.extend_from_slice(&source[select * per_block..(select + 1) * per_block]);
    }
    out
}

#[test]
fn vshuf_block_shuffles_select_by_immediate_field_and_mask() {
    for (code, elem_bits, width, imm, mask, zeroing) in [
        (
            Code::EVEX_Vshufi64x2_zmm_k1z_zmm_zmmm512b64_imm8,
            64,
            512,
            0b10_01_11_00,
            0xff,
            false,
        ),
        (
            Code::EVEX_Vshuff32x4_zmm_k1z_zmm_zmmm512b32_imm8,
            32,
            512,
            0b00_11_01_10,
            0xa5c3,
            true,
        ),
        (
            Code::EVEX_Vshufi32x4_ymm_k1z_ymm_ymmm256b32_imm8,
            32,
            256,
            0b10,
            0x3c,
            false,
        ),
        (
            Code::EVEX_Vshuff64x2_ymm_k1z_ymm_ymmm256b64_imm8,
            64,
            256,
            0b01,
            0x0f,
            false,
        ),
    ] {
        let count = width / elem_bits as usize;
        let (dst, src1, src2) = (
            lanes(1, count, elem_bits),
            lanes(2, count, elem_bits),
            lanes(3, count, elem_bits),
        );
        let reg = |i| match width {
            512 => [Register::ZMM0, Register::ZMM1, Register::ZMM2][i],
            _ => [Register::YMM0, Register::YMM1, Register::YMM2][i],
        };
        let instruction = masked(
            Instruction::with4(code, reg(0), reg(1), reg(2), imm as i32).unwrap(),
            Register::K1,
            zeroing,
        );
        let w = width as u16;
        let mut environment = run(
            instruction,
            &[
                (vec(0, w), lanes_to_bits(&dst, elem_bits)),
                (vec(1, w), lanes_to_bits(&src1, elem_bits)),
                (vec(2, w), lanes_to_bits(&src2, elem_bits)),
                (k(1), BitVector::from_u64(mask, 64).unwrap()),
            ],
            &[],
        );
        let expected = merge(
            &shuffle_expected(&src1, &src2, elem_bits, imm),
            &dst,
            mask,
            zeroing,
        );
        assert_eq!(
            bits_to_lanes(&read(&mut environment, vec(0, w)), elem_bits),
            expected,
            "{code:?}"
        );
    }
}

#[test]
fn vshuf_broadcast_replicates_one_src2_element() {
    let src1 = lanes(4, 8, 64);
    let element = 0x0123_4567_89ab_cdef_u64;
    let mut instruction = Instruction::with4(
        Code::EVEX_Vshufi64x2_zmm_k1z_zmm_zmmm512b64_imm8,
        Register::ZMM0,
        Register::ZMM1,
        MemoryOperand::with_base(Register::RAX),
        0b11_10_01_00,
    )
    .unwrap();
    instruction.set_is_broadcast(true);
    let mut environment = run(
        instruction,
        &[
            (vec(1, 512), lanes_to_bits(&src1, 64)),
            (rax(), BitVector::from_u64(BASE, 64).unwrap()),
        ],
        &[(BASE, element.to_le_bytes().to_vec())],
    );
    let expected = shuffle_expected(&src1, &[element; 8], 64, 0b11_10_01_00);
    assert_eq!(
        bits_to_lanes(&read(&mut environment, vec(0, 512)), 64),
        expected
    );
}

// ───────────────────────────── word shifts and VPABS ─────────────────────────────

#[test]
fn word_variable_shifts_match_the_sdm_per_lane() {
    let source = lanes(5, 32, 16);
    // Counts cover in-range, exactly 16, and huge (only the full word counts).
    let counts: Vec<u64> = (0..32)
        .map(|lane| [0, 1, 7, 15, 16, 17, 0x8000, 0xffff][lane % 8])
        .collect();
    for (code, op) in [
        (Code::EVEX_Vpsllvw_zmm_k1z_zmm_zmmm512, 0),
        (Code::EVEX_Vpsrlvw_zmm_k1z_zmm_zmmm512, 1),
        (Code::EVEX_Vpsravw_zmm_k1z_zmm_zmmm512, 2),
    ] {
        let old = lanes(6, 32, 16);
        let mask = 0xdead_beef_u64;
        let instruction = masked(
            Instruction::with3(code, Register::ZMM0, Register::ZMM1, Register::ZMM2).unwrap(),
            Register::K2,
            false,
        );
        let mut environment = run(
            instruction,
            &[
                (vec(0, 512), lanes_to_bits(&old, 16)),
                (vec(1, 512), lanes_to_bits(&source, 16)),
                (vec(2, 512), lanes_to_bits(&counts, 16)),
                (k(2), BitVector::from_u64(mask, 64).unwrap()),
            ],
            &[],
        );
        let computed: Vec<u64> = source
            .iter()
            .zip(&counts)
            .map(|(&x, &count)| match op {
                0 if count < 16 => (x << count) & 0xffff,
                1 if count < 16 => x >> count,
                0 | 1 => 0,
                _ => ((x as u16 as i16) >> count.min(15)) as u16 as u64,
            })
            .collect();
        assert_eq!(
            bits_to_lanes(&read(&mut environment, vec(0, 512)), 16),
            merge(&computed, &old, mask, false),
            "{code:?}"
        );
    }
}

#[test]
fn vpabs_evex_forms_honour_masking_and_broadcast() {
    // VPABSQ zmm{k3}{z}, [rax]{1to8}
    let element = (-0x1234_5678_9abc_i64) as u64;
    let mut instruction = masked(
        Instruction::with2(
            Code::EVEX_Vpabsq_zmm_k1z_zmmm512b64,
            Register::ZMM0,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap(),
        Register::K3,
        true,
    );
    instruction.set_is_broadcast(true);
    let mut environment = run(
        instruction,
        &[
            (vec(0, 512), lanes_to_bits(&lanes(7, 8, 64), 64)),
            (k(3), BitVector::from_u64(0b1010_0110, 64).unwrap()),
            (rax(), BitVector::from_u64(BASE, 64).unwrap()),
        ],
        &[(BASE, element.to_le_bytes().to_vec())],
    );
    let computed = vec![0x1234_5678_9abc_u64; 8];
    assert_eq!(
        bits_to_lanes(&read(&mut environment, vec(0, 512)), 64),
        merge(&computed, &[0; 8], 0b1010_0110, true)
    );

    // VPABSB/W/D register forms merge under {k}; i64::MIN-style values stay put.
    for (code, elem_bits) in [
        (Code::EVEX_Vpabsb_zmm_k1z_zmmm512, 8_u16),
        (Code::EVEX_Vpabsw_zmm_k1z_zmmm512, 16),
        (Code::EVEX_Vpabsd_zmm_k1z_zmmm512b32, 32),
        (Code::EVEX_Vpabsq_zmm_k1z_zmmm512b64, 64),
    ] {
        let count = 512 / elem_bits as usize;
        let mut source = lanes(8, count, elem_bits);
        source[0] = 1 << (elem_bits - 1);
        let old = lanes(9, count, elem_bits);
        let mask = 0x5a5a_5a5a_5a5a_5a5a_u64;
        let instruction = masked(
            Instruction::with2(code, Register::ZMM0, Register::ZMM1).unwrap(),
            Register::K1,
            false,
        );
        let mut environment = run(
            instruction,
            &[
                (vec(0, 512), lanes_to_bits(&old, elem_bits)),
                (vec(1, 512), lanes_to_bits(&source, elem_bits)),
                (k(1), BitVector::from_u64(mask, 64).unwrap()),
            ],
            &[],
        );
        let modulus = if elem_bits == 64 {
            u64::MAX
        } else {
            (1 << elem_bits) - 1
        };
        let computed: Vec<u64> = source
            .iter()
            .map(|&x| {
                let negative = x >> (elem_bits - 1) & 1 == 1;
                if negative {
                    x.wrapping_neg() & modulus
                } else {
                    x
                }
            })
            .collect();
        assert_eq!(
            bits_to_lanes(&read(&mut environment, vec(0, 512)), elem_bits),
            merge(&computed, &old, mask, false),
            "{code:?}"
        );
    }
}

// ───────────────────────────── 32x2 broadcasts ─────────────────────────────

#[test]
fn broadcast_32x2_replicates_the_low_qword_from_register_or_m64() {
    let source = lanes(10, 4, 32);
    let old = lanes(11, 16, 32);
    let instruction = masked(
        Instruction::with2(
            Code::EVEX_Vbroadcasti32x2_zmm_k1z_xmmm64,
            Register::ZMM0,
            Register::XMM1,
        )
        .unwrap(),
        Register::K1,
        false,
    );
    let mut environment = run(
        instruction,
        &[
            (vec(0, 512), lanes_to_bits(&old, 32)),
            (vec(1, 128), lanes_to_bits(&source, 32)),
            (k(1), BitVector::from_u64(0x7ff3, 64).unwrap()),
        ],
        &[],
    );
    let computed: Vec<u64> = (0..16).map(|lane| source[lane % 2]).collect();
    assert_eq!(
        bits_to_lanes(&read(&mut environment, vec(0, 512)), 32),
        merge(&computed, &old, 0x7ff3, false)
    );

    let mut environment = run(
        Instruction::with2(
            Code::EVEX_Vbroadcastf32x2_ymm_k1z_xmmm64,
            Register::YMM0,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap(),
        &[(rax(), BitVector::from_u64(BASE, 64).unwrap())],
        &[(BASE, le_bytes(&[0x3f80_0000, 0xbf80_0000], 32))],
    );
    assert_eq!(
        bits_to_lanes(&read(&mut environment, vec(0, 256)), 32),
        [0x3f80_0000, 0xbf80_0000].repeat(4)
    );
}

// ───────────────────────────── VP2INTERSECT ─────────────────────────────

fn intersect(src1: &[u64], src2: &[u64]) -> (u64, u64) {
    let (mut first, mut second) = (0, 0);
    for (i, a) in src1.iter().enumerate() {
        for (j, b) in src2.iter().enumerate() {
            if a == b {
                first |= 1 << i;
                second |= 1 << j;
            }
        }
    }
    (first, second)
}

#[test]
fn vp2intersect_writes_both_match_masks_to_the_even_odd_pair() {
    let src1: Vec<u64> = (0..16)
        .map(|i| [3, 9, 27, 81, 5][i % 5] + (i as u64 / 5) * 1000)
        .collect();
    let src2: Vec<u64> = (0..16)
        .map(|i| [81, 4, 1003, 9, 2027][i % 5] + (i as u64 % 3))
        .collect();
    // k5 names the pair k4/k5.
    let mut environment = run(
        Instruction::with3(
            Code::EVEX_Vp2intersectd_kp1_zmm_zmmm512b32,
            Register::K5,
            Register::ZMM1,
            Register::ZMM2,
        )
        .unwrap(),
        &[
            (vec(1, 512), lanes_to_bits(&src1, 32)),
            (vec(2, 512), lanes_to_bits(&src2, 32)),
        ],
        &[],
    );
    let (first, second) = intersect(&src1, &src2);
    assert_ne!(first, 0);
    assert_eq!(read(&mut environment, k(4)).low_u64(), first);
    assert_eq!(read(&mut environment, k(5)).low_u64(), second);

    // VP2INTERSECTQ ymm with {1to4}: every SRC2 lane is the broadcast element.
    let src1 = vec![7_u64, 0x8000_0000_0000_0001, 7, 3];
    let mut instruction = Instruction::with3(
        Code::EVEX_Vp2intersectq_kp1_ymm_ymmm256b64,
        Register::K2,
        Register::YMM1,
        MemoryOperand::with_base(Register::RAX),
    )
    .unwrap();
    instruction.set_is_broadcast(true);
    let mut environment = run(
        instruction,
        &[
            (vec(1, 256), lanes_to_bits(&src1, 64)),
            (rax(), BitVector::from_u64(BASE, 64).unwrap()),
        ],
        &[(BASE, 7_u64.to_le_bytes().to_vec())],
    );
    assert_eq!(read(&mut environment, k(2)).low_u64(), 0b0101);
    assert_eq!(read(&mut environment, k(3)).low_u64(), 0b1111);
}

// ───────────────────────────── AVX512_4VNNIW ─────────────────────────────

fn vnniw_expected(
    dest: &[u64],
    block: &[Vec<u64>; 4],
    multipliers: &[u64],
    saturate: bool,
) -> Vec<u64> {
    (0..16)
        .map(|lane| {
            let mut acc = dest[lane] as u32 as i32 as i64;
            for (m, register) in block.iter().enumerate() {
                let word = |value: u64, half: usize| (value >> (16 * half)) as u16 as i16 as i64;
                let t = multipliers[m];
                let p1 = word(register[lane], 0) * word(t, 0);
                let p2 = word(register[lane], 1) * word(t, 1);
                acc = if saturate {
                    (acc + p1 + p2).clamp(i32::MIN as i64, i32::MAX as i64)
                } else {
                    (acc + p1 + p2) as i32 as i64
                };
            }
            acc as u32 as u64
        })
        .collect()
}

#[test]
fn vp4dpwssd_accumulates_four_register_steps_with_and_without_saturation() {
    // zmm9 names the block zmm8..zmm11.
    let mut block: [Vec<u64>; 4] = std::array::from_fn(|m| lanes(20 + m as u64, 16, 32));
    // Drive lane 0 to the positive bound and lane 1 to the negative bound.
    for register in block.iter_mut() {
        register[0] = 0x7fff_7fff;
        register[1] = 0x8000_8000;
    }
    let multipliers = vec![0x7fff_7fff_u64, 0x7fff_7fff, 0x7fff_7fff, 0x7fff_7fff];
    let mut dest = lanes(30, 16, 32);
    dest[0] = 0x7fff_0000;
    dest[1] = 0x8000_ffff;
    let mask = 0xfffb_u64;
    for (code, saturate) in [
        (Code::EVEX_Vp4dpwssd_zmm_k1z_zmmp3_m128, false),
        (Code::EVEX_Vp4dpwssds_zmm_k1z_zmmp3_m128, true),
    ] {
        let instruction = masked(
            Instruction::with3(
                code,
                Register::ZMM0,
                Register::ZMM9,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap(),
            Register::K1,
            false,
        );
        let mut registers = vec![
            (vec(0, 512), lanes_to_bits(&dest, 32)),
            (k(1), BitVector::from_u64(mask, 64).unwrap()),
            (rax(), BitVector::from_u64(BASE, 64).unwrap()),
        ];
        for (m, register) in block.iter().enumerate() {
            registers.push((vec(8 + m as u32, 512), lanes_to_bits(register, 32)));
        }
        let mut environment = run(
            instruction,
            &registers,
            &[(BASE, le_bytes(&multipliers, 32))],
        );
        let expected = merge(
            &vnniw_expected(&dest, &block, &multipliers, saturate),
            &dest,
            mask,
            false,
        );
        assert_eq!(
            bits_to_lanes(&read(&mut environment, vec(0, 512)), 32),
            expected,
            "{code:?}"
        );
        if saturate {
            assert_eq!(expected[0], 0x7fff_ffff);
            assert_eq!(expected[1], 0x8000_0000);
        }
    }
}

// ───────────────────────────── AVX512_4FMAPS ─────────────────────────────

fn fma32(a: u64, b: u64, c: u64, negate: bool) -> (u64, u32) {
    let signs = FmaSigns {
        negate_product: negate,
        ..FmaSigns::ADD
    };
    let (value, flags) = fused_multiply_add(
        FloatFormat::BINARY32,
        a,
        b,
        c,
        signs,
        control(Rounding::NearestEven),
    );
    (value, flags.bits())
}

fn mxcsr_bits(raw: u32) -> u64 {
    let raw = u64::from(raw);
    (raw & 1) | ((raw & 0x1e) << 1) | ((raw & 0x20) >> 4)
}

fn f32_bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

#[test]
fn v4fmaddps_runs_four_rounded_steps_over_the_register_block() {
    let block: [Vec<u64>; 4] = std::array::from_fn(|m| {
        (0..16)
            .map(|lane| f32_bits(1.0 + lane as f32 / 3.0 - m as f32 * 0.7))
            .collect()
    });
    // Step 2 overflows in lane 3 only (masked off): its status must not reach MXCSR.
    let mut block = block;
    block[2][3] = f32_bits(3.0e38);
    // Lane 5 carries a negative QNaN in the first block register: the fused
    // negation leaves a NaN's sign alone, so it propagates unchanged through
    // all four steps in both forms (the host-verified VFNMADD behaviour).
    const NEGATIVE_QNAN: u64 = 0xffc0_1234;
    block[0][5] = NEGATIVE_QNAN;
    let multipliers = vec![
        f32_bits(0.1),
        f32_bits(-2.5),
        f32_bits(1.0e-3),
        f32_bits(7.0),
    ];
    let multipliers_lanes = {
        let mut m = multipliers.clone();
        m[2] = f32_bits(1.0e3);
        m
    };
    let dest: Vec<u64> = (0..16)
        .map(|lane| f32_bits(lane as f32 * 1.25 - 4.0))
        .collect();
    let mask = 0xfff7_u64; // lane 3 off
    for (code, negate) in [
        (Code::EVEX_V4fmaddps_zmm_k1z_zmmp3_m128, false),
        (Code::EVEX_V4fnmaddps_zmm_k1z_zmmp3_m128, true),
    ] {
        let instruction = masked(
            Instruction::with3(
                code,
                Register::ZMM1,
                Register::ZMM6,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap(),
            Register::K1,
            true,
        );
        let mut registers = vec![
            (vec(1, 512), lanes_to_bits(&dest, 32)),
            (k(1), BitVector::from_u64(mask, 64).unwrap()),
            (rax(), BitVector::from_u64(BASE, 64).unwrap()),
        ];
        for (m, register) in block.iter().enumerate() {
            registers.push((vec(4 + m as u32, 512), lanes_to_bits(register, 32)));
        }
        let mut environment = run(
            instruction,
            &registers,
            &[(BASE, le_bytes(&multipliers_lanes, 32))],
        );
        let mut status = 0;
        let mut computed = Vec::new();
        for lane in 0..16 {
            let mut acc = dest[lane];
            let mut lane_status = 0;
            for (m, register) in block.iter().enumerate() {
                let (value, flags) = fma32(register[lane], multipliers_lanes[m], acc, negate);
                acc = value;
                lane_status |= flags;
            }
            if mask >> lane & 1 == 1 {
                status |= lane_status;
            }
            computed.push(if lane == 5 { NEGATIVE_QNAN } else { acc });
        }
        assert_eq!(
            bits_to_lanes(&read(&mut environment, vec(1, 512)), 32),
            merge(&computed, &dest, mask, true),
            "{code:?}"
        );
        assert_eq!(
            read(&mut environment, mxcsr()).low_u64(),
            MXCSR_DEFAULT | mxcsr_bits(status)
        );
        // The masked-off overflow is not reported.
        assert_eq!(
            read(&mut environment, mxcsr()).low_u64() & (1 << 3),
            0,
            "{code:?}"
        );
    }
}

#[test]
fn v4fmaddss_updates_element_zero_and_a_masked_off_form_does_not_load() {
    let block: [Vec<u64>; 4] =
        std::array::from_fn(|m| vec![f32_bits(1.5 + m as f32), 0x1111, 0x2222, 0x3333]);
    let multipliers = vec![f32_bits(2.0), f32_bits(-0.5), f32_bits(0.25), f32_bits(3.0)];
    let dest = vec![f32_bits(10.0), 0xaaaa, 0xbbbb, 0xcccc];
    let registers = |mask: u64| {
        let mut registers = vec![
            (vec(1, 128), lanes_to_bits(&dest, 32)),
            (k(1), BitVector::from_u64(mask, 64).unwrap()),
            (rax(), BitVector::from_u64(BASE, 64).unwrap()),
        ];
        for (m, register) in block.iter().enumerate() {
            registers.push((vec(12 + m as u32, 128), lanes_to_bits(register, 32)));
        }
        registers
    };
    let instruction = |zeroing| {
        masked(
            Instruction::with3(
                Code::EVEX_V4fnmaddss_xmm_k1z_xmmp3_m128,
                Register::XMM1,
                Register::XMM13,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap(),
            Register::K1,
            zeroing,
        )
    };
    let mut environment = run(
        instruction(false),
        &registers(1),
        &[(BASE, le_bytes(&multipliers, 32))],
    );
    let mut acc = dest[0];
    for (m, register) in block.iter().enumerate() {
        acc = fma32(register[0], multipliers[m], acc, true).0;
    }
    assert_eq!(
        bits_to_lanes(&read(&mut environment, vec(1, 128)), 32),
        vec![acc, 0xaaaa, 0xbbbb, 0xcccc]
    );

    // k1[0] clear: no memory is initialized, so any load would fail the run.
    let mut environment = run(instruction(true), &registers(0xfe), &[]);
    assert_eq!(
        bits_to_lanes(&read(&mut environment, vec(1, 128)), 32),
        vec![0, 0xaaaa, 0xbbbb, 0xcccc]
    );
    assert_eq!(read(&mut environment, mxcsr()).low_u64(), MXCSR_DEFAULT);
}

// ───────────────────────────── scatters ─────────────────────────────

#[test]
fn fp_and_asymmetric_scatters_store_active_lanes_and_clear_the_mask() {
    for (code, index_bits, elem_bits, source_bits, count, index_reg, source_reg) in [
        (
            Code::EVEX_Vscatterqps_vm64z_k1_ymm,
            64_u16,
            32_u16,
            256_u16,
            8,
            Register::ZMM2,
            Register::YMM3,
        ),
        (
            Code::EVEX_Vscatterdpd_vm32y_k1_zmm,
            32,
            64,
            512,
            8,
            Register::YMM2,
            Register::ZMM3,
        ),
        (
            Code::EVEX_Vscatterdps_vm32z_k1_zmm,
            32,
            32,
            512,
            16,
            Register::ZMM2,
            Register::ZMM3,
        ),
        (
            Code::EVEX_Vpscatterqd_vm64y_k1_xmm,
            64,
            32,
            128,
            4,
            Register::YMM2,
            Register::XMM3,
        ),
    ] {
        // Distinct, partly negative element indices.
        let indices: Vec<u64> = (0..count)
            .map(|lane| {
                ((lane as i64 * 3 - 5) as u64)
                    & if index_bits == 64 {
                        u64::MAX
                    } else {
                        0xffff_ffff
                    }
            })
            .collect();
        let index_width = index_bits * count as u16;
        let mut index_lanes = indices.clone();
        index_lanes.resize(index_width as usize / index_bits as usize, 0);
        let mut source = lanes(40, source_bits as usize / elem_bits as usize, elem_bits);
        source.truncate(source_bits as usize / elem_bits as usize);
        let mask = 0b1011_0110_1101_0011_u64 & ((1 << count) - 1);
        let scale = i32::from(elem_bits / 8);
        let instruction = masked(
            Instruction::with2(
                code,
                MemoryOperand::with_base_index_scale(
                    Register::RAX,
                    index_reg,
                    u32::try_from(scale).unwrap(),
                ),
                source_reg,
            )
            .unwrap(),
            Register::K1,
            false,
        );
        let base = BASE + 0x100;
        let mut environment = run(
            instruction,
            &[
                (rax(), BitVector::from_u64(base, 64).unwrap()),
                (vec(2, index_width), lanes_to_bits(&index_lanes, index_bits)),
                (vec(3, source_bits), lanes_to_bits(&source, elem_bits)),
                (
                    k(1),
                    BitVector::from_u64(mask | 0xffff_0000_0000_0000, 64).unwrap(),
                ),
            ],
            &[],
        );
        for lane in 0..count {
            let signed = if index_bits == 32 {
                indices[lane] as u32 as i32 as i64
            } else {
                indices[lane] as i64
            };
            let address = base.wrapping_add((signed * i64::from(scale)) as u64);
            let stored: Vec<Option<u8>> = (0..elem_bits as u64 / 8)
                .map(|byte| byte_at(&environment, address + byte))
                .collect();
            if mask >> lane & 1 == 1 {
                let expected = source[lane].to_le_bytes();
                let stored: Vec<u8> = stored
                    .into_iter()
                    .map(|byte| byte.expect("stored"))
                    .collect();
                assert_eq!(
                    stored,
                    expected[..elem_bits as usize / 8],
                    "{code:?} lane {lane}"
                );
            } else {
                assert!(
                    stored.iter().all(Option::is_none),
                    "{code:?} lane {lane} must not store"
                );
            }
        }
        assert_eq!(
            read(&mut environment, k(1)).low_u64(),
            0,
            "{code:?} clears k1"
        );
    }
}
