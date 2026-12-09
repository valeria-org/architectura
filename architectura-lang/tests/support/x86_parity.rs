//! Run independent register and memory expectations on decoded x86 forms.

#[path = "../../../architectura/tests/reference/support/knc.rs"]
mod knc;

use architectura::reference::{
    execute_sem_program, BitVector, FloatingPointRequest, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura::x86::{
    self,
    decode::{sem_index, IcedInsn, IcedX86Decoder},
    regmap, LONG64, X86_MANIFEST, X86_SEMANTICS,
};
use architectura_core::{
    vm::MicroOpRef, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, FpOp,
    FpUnOp, InsnView, NoDecodeState, NoState, OperandView, RegisterDesc, ResourceLimits,
    SemProgram,
};
use iced_x86::{Code, Encoder, EncodingKind, Instruction, OpKind, Register};

pub fn body(ops: impl Into<Box<[MicroOpRef<'static>]>>) -> &'static [MicroOpRef<'static>] {
    Box::leak(ops.into())
}

pub fn handwritten(slots: u16, ops: &[MicroOpRef<'static>]) -> SemProgram {
    SemProgram::new(slots, Box::leak(ops.to_vec().into_boxed_slice()))
}

fn register(kind: &str, slot: usize) -> Option<Register> {
    use Register::*;
    let choices = if kind.starts_with("xmm") {
        [XMM1, XMM2, XMM3, XMM4]
    } else if kind.starts_with("ymm") {
        [YMM1, YMM2, YMM3, YMM4]
    } else if kind.starts_with("zmm") {
        [ZMM1, ZMM2, ZMM3, ZMM4]
    } else if kind.starts_with("r32") {
        [EAX, ECX, EDX, EBX]
    } else if kind.starts_with("r64") {
        [RAX, RCX, RDX, RBX]
    } else if kind.starts_with("k_") {
        [K1, K2, K3, K4]
    } else {
        return Option::None;
    };
    choices.get(slot).copied()
}

fn register_form(code: Code, imm: u8) -> Option<Instruction> {
    let opcode = code.op_code();
    let mut insn = Instruction::default();
    insn.set_code(code);
    for slot in 0..opcode.op_count() {
        let kind = format!("{:?}", opcode.op_kind(slot));
        if kind == "imm8" {
            insn.set_op_kind(slot, OpKind::Immediate8);
            insn.set_immediate8(imm);
        } else {
            insn.set_op_kind(slot, OpKind::Register);
            insn.set_op_register(slot, register(&kind, slot as usize)?);
        }
    }
    Some(insn)
}

// The inputs are positive powers of four. Their quotients and square roots
// are exactly representable in both precisions, with no exception flags.
fn exact_fp(request: &FloatingPointRequest, _: u32) -> Option<(u64, u32)> {
    let (a, b, bits) = match request {
        FloatingPointRequest::Binary {
            op: FpOp::Div,
            left,
            right,
            bits,
            ..
        } => (left, Some(right), bits),
        FloatingPointRequest::Unary {
            op: FpUnOp::Sqrt,
            value,
            bits,
            ..
        } => (value, None, bits),
        _ => return None,
    };
    Some((
        match *bits {
            32 => {
                let a = f32::from_bits(a.low_u64() as u32);
                assert!([1., 4., 16., 64.].contains(&a));
                u64::from(
                    b.map_or_else(|| a.sqrt(), |b| a / f32::from_bits(b.low_u64() as u32))
                        .to_bits(),
                )
            }
            64 => {
                let a = f64::from_bits(a.low_u64());
                assert!([1., 4., 16., 64.].contains(&a));
                b.map_or_else(|| a.sqrt(), |b| a / f64::from_bits(b.low_u64()))
                    .to_bits()
            }
            _ => return None,
        },
        0,
    ))
}

fn execute(
    machine: &mut knc::Machine,
    insn: &IcedInsn,
    program: &SemProgram,
) -> architectura::reference::ReferenceExecution {
    let entry = &X86_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    execute_sem_program(
        &mut machine.env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: x86::profile_of(LONG64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
            insn,
            entry,
        },
    )
}

fn outcome(route: &str, insn: &IcedInsn, program: &SemProgram, seed: usize) -> (BitVector, u32) {
    let mut machine = knc::Machine::new();
    machine.set_fp_oracle(exact_fp);
    machine.set_k(7, 0xaaaa);
    machine.set_mxcsr(0x1f84);
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 9) | (1 << 10) | (1 << 18)),
        (regmap::XCR0, 0xe7),
    ] {
        machine
            .env
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    let src = route
        .trim_start_matches('V')
        .trim_start_matches("CVTT")
        .trim_start_matches("CVT")
        .split('2')
        .next()
        .unwrap();
    for slot in 0..insn.operand_count() {
        let OperandView::Register(reg) = insn.operand(slot) else {
            continue;
        };
        let lane = |i: usize| (i + seed + slot) % 4;
        if (regmap::VEC_BASE..regmap::VEC_BASE + 32).contains(&reg.id.cid) {
            let powers = [1., 4., 16., 64.];
            let signed = [-16_i64, 4, -1, 64];
            let limbs: [u64; 8] = std::array::from_fn(|i| {
                if src.ends_with("PD") || src.ends_with("SD") {
                    return f64::to_bits(powers[lane(i)]);
                }
                if src.ends_with("PH") || src.ends_with("SH") {
                    let half = [0x3c00_u64, 0x4400, 0x4c00, 0x5400];
                    return (0..4).fold(0, |word, n| word | half[lane(4 * i + n)] << (16 * n));
                }
                if src == "QQ" {
                    return signed[lane(i)] as u64;
                }
                if src == "UQQ" {
                    return powers[lane(i)] as u64;
                }
                let dword = |i| match src {
                    "DQ" => signed[lane(i)] as u32,
                    "UDQ" => powers[lane(i)] as u32,
                    _ => (powers[lane(i)] as f32).to_bits(),
                };
                u64::from(dword(2 * i)) | (u64::from(dword(2 * i + 1)) << 32)
            });
            for width in [128u16, 256, 512] {
                machine
                    .env
                    .set_register(
                        RegisterDesc::physical(reg.id.cid, regmap::ARCH, width),
                        BitVector::from_limbs(width, &limbs[..usize::from(width / 64)]).unwrap(),
                    )
                    .unwrap();
            }
        } else {
            machine
                .env
                .set_register(
                    reg,
                    BitVector::from_u64([1, 4, 16, 64][lane(0)], reg.bits).unwrap(),
                )
                .unwrap();
        }
    }
    let execution = execute(&mut machine, insn, program);
    let code = insn.instruction().code();
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{route} {code:?}: {:?}",
        execution.completion
    );
    let OperandView::Register(dst) = insn.operand(0) else {
        unreachable!()
    };
    let written = execution
        .outcome
        .state_delta
        .registers
        .iter()
        .rev()
        .find(|write| write.register.id == dst.id)
        .unwrap_or_else(|| panic!("{route} {code:?}: missing destination"));
    (written.value.clone(), machine.mxcsr())
}

fn context() -> DecodeContext<NoDecodeState> {
    let features = EnabledFeatures::try_from_iter(
        (0..X86_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

pub fn compare(route: &str, authored: &SemProgram, expected: &SemProgram) {
    let context = context();
    let mut count = 0;
    for code in Code::values().filter(|code| {
        let op = code.op_code();
        op.is_instruction()
            && op.mode64()
            && matches!(
                code.encoding(),
                EncodingKind::Legacy | EncodingKind::VEX | EncodingKind::EVEX
            )
            && format!("{:?}", code.mnemonic()).eq_ignore_ascii_case(route)
    }) {
        let masked = code.op_code().can_use_op_mask_register();
        let zeroing = code.op_code().can_use_zeroing_masking();
        let cases = if masked && zeroing {
            4
        } else if masked {
            3
        } else {
            2
        };
        for seed in 0..cases {
            let imm = [0, 5, 16, 31][seed];
            let Some(mut instruction) = register_form(code, imm) else {
                continue;
            };
            if seed >= 2 {
                instruction.set_op_mask(Register::K7);
            }
            if seed == 3 {
                instruction.set_zeroing_masking(true);
            }
            let mut encoder = Encoder::new(64);
            encoder.encode(&instruction, 0x1000).unwrap();
            let bytes = encoder.take_buffer();
            let insn = IcedX86Decoder
                .decode(&bytes, 0x1000, &context)
                .unwrap()
                .instruction;
            if sem_index(insn.instruction())
                .is_none_or(|idx| X86_SEMANTICS[usize::from(idx.get())].mnemonic != route)
            {
                continue;
            }
            assert_eq!(
                outcome(route, &insn, authored, seed),
                outcome(route, &insn, expected, seed),
                "{route} {code:?} immediate {imm}"
            );
            count += 1;
        }
    }
    assert!(count > 0, "{route}: no decoded register form");
}
// Check every decoded EVEX memory form against an element-wise broadcast.
// Each source element can be owned by several destination lanes.
pub fn check_broadcast(
    route: &str,
    program: &SemProgram,
    block_bytes: usize,
    element_bytes: usize,
    amd_reads_whole_block: bool,
) {
    use architectura::reference::ExecutionEvent;
    use iced_x86::MemoryOperand;

    let ctx = context();
    let mut forms = 0;
    for code in Code::values().filter(|c| {
        c.encoding() == EncodingKind::EVEX
            && format!("{:?}", c.mnemonic()).eq_ignore_ascii_case(route)
    }) {
        let Some(dst) = register(&format!("{:?}", code.op_code().op_kind(0)), 0) else {
            continue;
        };
        let mut instruction =
            Instruction::with2(code, dst, MemoryOperand::with_base(Register::RAX)).unwrap();
        instruction.set_op_mask(Register::K1);
        let width = dst.size();
        let data: Vec<u8> = (0..block_bytes).map(|i| (i + 1) as u8).collect();
        let lanes = width / element_bytes;
        for zeroing in [false, true] {
            instruction.set_zeroing_masking(zeroing);
            let bytes = knc::encode(&instruction);
            let insn = IcedX86Decoder
                .decode(&bytes, 0x1000, &ctx)
                .unwrap()
                .instruction;
            let entry = sem_index(insn.instruction()).expect("decoded broadcast route");
            assert_eq!(X86_SEMANTICS[usize::from(entry.get())].mnemonic, route);
            for mask in [0_u64, 1, 2, 1 << (lanes - 1), 0xaaaa, u64::MAX, 1 << lanes] {
                for policy in 0..3 {
                    let mut machine = knc::Machine::new();
                    for (cid, value) in [
                        (regmap::CR_BASE, 0),
                        (regmap::CR_BASE + 4, 1 << 18),
                        (regmap::XCR0, 0xe7),
                    ] {
                        machine
                            .env
                            .set_register(
                                regmap::system(cid, 64),
                                BitVector::from_u64(value, 64).unwrap(),
                            )
                            .unwrap();
                    }
                    machine.set_choice(9202, policy);
                    machine.set_k(1, mask);
                    machine.set_gpr(0, 0x2000);
                    machine.write_memory(0x2000, &data);
                    let OperandView::Register(dest) = insn.operand(0) else {
                        unreachable!()
                    };
                    for bits in [128, 256, 512] {
                        machine
                            .env
                            .set_register(
                                RegisterDesc::physical(dest.id.cid, regmap::ARCH, bits),
                                BitVector::ones(bits).unwrap(),
                            )
                            .unwrap();
                    }
                    let exec = execute(&mut machine, &insn, program);
                    assert!(
                        matches!(exec.completion, Ok(ReferenceCompletion::Control(_))),
                        "{code:?} {mask:#x} policy {policy}: {:?}",
                        exec.completion
                    );
                    let written = exec
                        .outcome
                        .state_delta
                        .registers
                        .iter()
                        .rev()
                        .find(|r| r.register.id == dest.id)
                        .unwrap();
                    let actual: Vec<u8> = written
                        .value
                        .limbs()
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect();
                    let mut expected = vec![0; actual.len()];
                    assert!(expected.len() >= width);
                    let mut accesses = vec![false; block_bytes];
                    for i in 0..width {
                        if mask & (1 << (i / element_bytes)) != 0 {
                            expected[i] = data[i % block_bytes];
                            accesses[i % block_bytes] = true;
                        } else if !zeroing {
                            expected[i] = 0xff;
                        }
                    }
                    if (policy == 1 && accesses.contains(&true))
                        || (policy == 2 && amd_reads_whole_block)
                    {
                        accesses.fill(true);
                    }
                    let mut loaded = vec![false; block_bytes];
                    for event in &exec.outcome.events {
                        if let ExecutionEvent::MemoryLoad {
                            address, request, ..
                        } = event
                        {
                            let start = usize::try_from(address.low_u64() - 0x2000).unwrap();
                            loaded[start..start + usize::from(request.data_width_bits / 8)]
                                .fill(true);
                        }
                    }
                    assert_eq!(
                        actual, expected,
                        "{code:?} mask {mask:#x} zeroing {zeroing}"
                    );
                    assert_eq!(loaded, accesses, "{code:?} mask {mask:#x} policy {policy}");
                }
            }
        }
        forms += 1;
    }
    assert!(forms > 0, "{route} has no decoded EVEX memory form");
}
