//! Concrete AVX-512 memory fault suppression through the reference interpreter.
//!
//! SDM Vol. 1 §15.6.1: "For some instructions with a memory operand, memory
//! faults are suppressed for elements with a mask bit of 0." Each check places
//! a write-masked memory operand so that some of its elements lie on an
//! unmapped page (every access touching it raises a page fault) and runs the
//! real decoder → lifter → reference interpreter: a masked-off element on the
//! unmapped page is neither read nor written and the instruction completes
//! with the merge/zero result, while the same element active faults. The
//! classes without fault suppression (E4NF `VPERMD`, E6NF `VEXTRACTF32X4`)
//! fault whatever the mask.

#[path = "support/knc.rs"]
mod knc;

use architectura::reference::{
    BitVector, ChoiceEnvironment, EnvironmentError, FloatingPointEnvironment, FloatingPointRequest,
    MemoryAccessKind, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86DecoderWithOptions};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ChoiceContext, ChoiceSpec, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, FaultClass, FaultKind, FaultTrigger, InsnView, LiftCtx, MemoryAccessRequest,
    NoDecodeState, NoState, RegisterDesc, RegisterWritePolicy, ResourceLimits,
};
use iced_x86::{Code, Encoder, Instruction, MemoryOperand, Register};
use knc::{KncEnv, Machine};

static PAGE_FAULT: FaultKind =
    FaultKind::new("test.unmapped_page", FaultTrigger::Page, FaultClass::Fault);

/// The unmapped page: every access touching `[PAGE, PAGE + 0x1000)` faults.
const PAGE: u64 = 0x20000;
/// The SSE/AVX power-on MXCSR: every exception masked, round to nearest.
const MXCSR: u32 = 0x1f80;

/// [`KncEnv`] (exact cells plus the bit-exact FP oracle) with one unmapped
/// page, or (with `read_only`) one page that reads but faults on any store or
/// write probe.
struct Unmapped {
    inner: KncEnv,
    accesses: usize,
    read_only: bool,
    /// The kind of the access that faulted.
    faulted: Option<MemoryAccessKind>,
}

impl Unmapped {
    fn check(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
        access: MemoryAccessKind,
    ) -> Result<(), EnvironmentError> {
        self.accesses += 1;
        let start = address.low_u64();
        let end = start + u64::from(request.data_width_bits.div_ceil(8));
        let denied = !(self.read_only && access == MemoryAccessKind::Load);
        if start < PAGE + 0x1000 && PAGE < end && denied {
            self.faulted = Some(access);
            return Err(EnvironmentError::architectural_memory_fault(
                PAGE_FAULT,
                access,
                self.accesses,
            ));
        }
        Ok(())
    }
}

impl RegisterEnvironment for Unmapped {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.inner.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.inner.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for Unmapped {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.check(address, request, MemoryAccessKind::Load)?;
        self.inner.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.check(address, request, MemoryAccessKind::Store)?;
        self.inner.store_memory(address, value, request)
    }
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.check(address, request, MemoryAccessKind::Store)?;
        self.inner.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for Unmapped {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.choose(spec, context)
    }
}

impl OpaqueEnvironment for Unmapped {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for Unmapped {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(request)
    }
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.inner.evaluate_fp_with_status(request)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Completed,
    /// The unmapped page faulted.
    Faulted,
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len())
                .map(|id| DecodeFeature(u16::try_from(id).expect("small manifest"))),
            &ResourceLimits::STANDARD,
        )
        .expect("every x86 extension"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

/// A machine with zeroed registers, the AVX MXCSR, and the page below
/// [`PAGE`] filled with `element` repeated.
fn seeded(element: &[u8]) -> Machine {
    let mut machine = Machine::new();
    machine.set_mxcsr(MXCSR);
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, (1 << 10) | (1 << 18)), // OSXMMEXCPT, OSXSAVE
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
    let bytes: Vec<u8> = element.iter().copied().cycle().take(0x1000).collect();
    machine.write_memory(PAGE - 0x1000, &bytes);
    machine
}

/// `insn` with write mask k1 (`{z}` when `zeroing`) and `rax` as the base of
/// its memory operand.
fn masked(mut insn: Instruction, zeroing: bool) -> Vec<u8> {
    insn.set_op_mask(Register::K1);
    insn.set_zeroing_masking(zeroing);
    let mut encoder = Encoder::new(64);
    encoder
        .encode(&insn, 0x1000)
        .unwrap_or_else(|error| panic!("{insn} does not encode: {error}"));
    encoder.take_buffer()
}

/// Decode, lift and run `bytes` with `rax = address` and `k1 = mask`.
fn run(machine: Machine, bytes: &[u8], address: u64, mask: u64) -> (Outcome, Machine) {
    run_with(machine, bytes, address, mask, false).0
}

/// [`run`] with [`PAGE`] unmapped or (`read_only`) read-only; also the kind
/// of the faulting access.
fn run_with(
    machine: Machine,
    bytes: &[u8],
    address: u64,
    mask: u64,
    read_only: bool,
) -> ((Outcome, Machine), Option<MemoryAccessKind>) {
    let mut machine = machine;
    machine.set_gpr(0, address);
    machine.set_k(1, mask);
    let instruction = IcedX86DecoderWithOptions(0)
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} does not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("a semantic row"),
    )
    .expect("semantic index in range");
    let mut env = Unmapped {
        inner: std::mem::take(&mut machine.env),
        accesses: 0,
        read_only,
        faulted: None,
    };
    let completion = {
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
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
        emitter.finish_vm(control).completion
    };
    machine.env = env.inner;
    let outcome = match completion {
        Ok(ReferenceCompletion::Control(_)) => Outcome::Completed,
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) if exit.kind == PAGE_FAULT => {
            Outcome::Faulted
        }
        other => panic!(
            "{} ({bytes:02x?}) stopped at a boundary: {other:?}",
            entry.mnemonic
        ),
    };
    let faulted = env.faulted;
    ((outcome, machine), faulted)
}

const OLD: u32 = 0xdead_beef;

/// The destination lanes after a masked 16 × 32-bit operation: `computed` for
/// active lanes, the old value (merge) or zero (`{z}`) for the rest.
fn expected_u32(mask: u64, zeroing: bool, computed: u32) -> [u32; 16] {
    std::array::from_fn(|lane| match (mask >> lane & 1 == 1, zeroing) {
        (true, _) => computed,
        (false, false) => OLD,
        (false, true) => 0,
    })
}

/// A full-vector 32-bit-element load-op (`zmm1{k1}, zmm2, [rax]`) whose
/// elements 12..15 lie on the unmapped page.
fn check_packed_dword(code: Code, src1: u32, memory: u32, computed: u32) {
    for zeroing in [false, true] {
        let bytes = masked(
            Instruction::with3(
                code,
                Register::ZMM1,
                Register::ZMM2,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap(),
            zeroing,
        );
        let fresh = || {
            let mut machine = seeded(&memory.to_le_bytes());
            machine.set_zmm_u32(1, [OLD; 16]);
            machine.set_zmm_u32(2, [src1; 16]);
            machine
        };
        // Elements 0..11 mapped, 12..15 on the unmapped page.
        let address = PAGE - 48;
        for mask in [0x0fff, 0x0a5a, 0x0000] {
            let (outcome, machine) = run(fresh(), &bytes, address, mask);
            assert_eq!(
                outcome,
                Outcome::Completed,
                "{code:?} k1={mask:#x} z={zeroing}"
            );
            assert_eq!(
                machine.zmm_u32(1),
                expected_u32(mask, zeroing, computed),
                "{code:?} k1={mask:#x} z={zeroing}"
            );
        }
        for mask in [0x1000, 0x8fff, 0xffff] {
            let (outcome, machine) = run(fresh(), &bytes, address, mask);
            assert_eq!(
                outcome,
                Outcome::Faulted,
                "{code:?} k1={mask:#x} z={zeroing}"
            );
            assert_eq!(
                machine.zmm_u32(1),
                [OLD; 16],
                "a faulting instruction writes nothing"
            );
        }
    }
}

/// Packed FP arithmetic (E2): VADDPS 1.0 + 2.0 = 3.0 per active lane.
#[test]
fn packed_fp_arithmetic_suppresses_masked_off_element_faults() {
    check_packed_dword(
        Code::EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32_er,
        1.0f32.to_bits(),
        2.0f32.to_bits(),
        3.0f32.to_bits(),
    );
}

/// Packed integer arithmetic (E4): VPADDD.
#[test]
fn packed_integer_arithmetic_suppresses_masked_off_element_faults() {
    check_packed_dword(Code::EVEX_Vpaddd_zmm_k1z_zmm_zmmm512b32, 40, 2, 42);
}

/// Word elements (E4.nb): VPADDW's 32 lanes; lanes 24..31 lie on the unmapped
/// page.
#[test]
fn packed_word_arithmetic_suppresses_per_word_lane() {
    let bytes = masked(
        Instruction::with3(
            Code::EVEX_Vpaddw_zmm_k1z_zmm_zmmm512,
            Register::ZMM1,
            Register::ZMM2,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap(),
        false,
    );
    let fresh = || {
        let mut machine = seeded(&3u16.to_le_bytes());
        machine.set_zmm_u32(1, [OLD; 16]);
        machine.set_zmm_u32(2, [0x0001_0001; 16]);
        machine
    };
    let (outcome, machine) = run(fresh(), &bytes, PAGE - 48, 0x00ff_ffff);
    assert_eq!(outcome, Outcome::Completed);
    let lanes = machine.zmm_u32(1);
    assert_eq!(&lanes[..12], &[0x0004_0004; 12]);
    assert_eq!(&lanes[12..], &[OLD; 4]);
    let (outcome, _) = run(fresh(), &bytes, PAGE - 48, 0x0100_0000);
    assert_eq!(outcome, Outcome::Faulted, "word lane 24 is active");
}

/// Conversions: VCVTPS2PD (E2, half-vector source: lane j reads source dword
/// j) and VPMOVZXBD (E5, lane j reads source byte j).
#[test]
fn conversions_suppress_per_source_element() {
    let bytes = masked(
        Instruction::with2(
            Code::EVEX_Vcvtps2pd_zmm_k1z_ymmm256b32_sae,
            Register::ZMM1,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap(),
        false,
    );
    let fresh = || {
        let mut machine = seeded(&2.0f32.to_bits().to_le_bytes());
        machine.set_zmm_u64(1, [u64::from(OLD); 8]);
        machine
    };
    // Source dwords 0..3 mapped, 4..7 on the unmapped page.
    let (outcome, machine) = run(fresh(), &bytes, PAGE - 16, 0x0f);
    assert_eq!(outcome, Outcome::Completed);
    let lanes = machine.zmm_u64(1);
    assert_eq!(&lanes[..4], &[2.0f64.to_bits(); 4]);
    assert_eq!(&lanes[4..], &[u64::from(OLD); 4]);
    let (outcome, _) = run(fresh(), &bytes, PAGE - 16, 0x10);
    assert_eq!(outcome, Outcome::Faulted);

    let bytes = masked(
        Instruction::with2(
            Code::EVEX_Vpmovzxbd_zmm_k1z_xmmm128,
            Register::ZMM1,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap(),
        true,
    );
    let fresh = || {
        let mut machine = seeded(&[0x85]);
        machine.set_zmm_u32(1, [OLD; 16]);
        machine
    };
    // Source bytes 0..7 mapped, 8..15 on the unmapped page.
    let (outcome, machine) = run(fresh(), &bytes, PAGE - 8, 0x00ff);
    assert_eq!(outcome, Outcome::Completed);
    assert_eq!(machine.zmm_u32(1), expected_u32(0x00ff, true, 0x85));
    let (outcome, _) = run(fresh(), &bytes, PAGE - 8, 0x0100);
    assert_eq!(outcome, Outcome::Faulted);
}

/// Masked moves (E4): a VMOVUPS load reads, and a VMOVUPS store writes, only
/// active elements.
#[test]
fn masked_moves_touch_only_active_elements() {
    let load = masked(
        Instruction::with2(
            Code::EVEX_Vmovups_zmm_k1z_zmmm512,
            Register::ZMM1,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap(),
        false,
    );
    let fresh = || {
        let mut machine = seeded(&7u32.to_le_bytes());
        machine.set_zmm_u32(1, [OLD; 16]);
        machine
    };
    let (outcome, machine) = run(fresh(), &load, PAGE - 48, 0x0fff);
    assert_eq!(outcome, Outcome::Completed);
    assert_eq!(machine.zmm_u32(1), expected_u32(0x0fff, false, 7));
    assert_eq!(run(fresh(), &load, PAGE - 48, 0x2000).0, Outcome::Faulted);

    let store = masked(
        Instruction::with2(
            Code::EVEX_Vmovups_zmmm512_k1z_zmm,
            MemoryOperand::with_base(Register::RAX),
            Register::ZMM1,
        )
        .unwrap(),
        false,
    );
    let (outcome, machine) = run(fresh(), &store, PAGE - 48, 0x0f0f);
    assert_eq!(outcome, Outcome::Completed);
    let written = machine.memory(PAGE - 48, 48);
    for (element, chunk) in written.chunks(4).enumerate() {
        let value = u32::from_le_bytes(chunk.try_into().unwrap());
        let expected = if 0x0f0f >> element & 1 == 1 { OLD } else { 7 };
        assert_eq!(value, expected, "element {element}");
    }
    assert_eq!(run(fresh(), &store, PAGE - 48, 0x4000).0, Outcome::Faulted);
}

/// Broadcasts: an embedded-broadcast element is read only when some lane is
/// active; a VBROADCASTF32X4 (E6) tuple element `e` only when a lane
/// `j ≡ e (mod 4)` is active.
#[test]
fn broadcast_elements_are_read_only_for_active_lanes() {
    let mut insn = Instruction::with3(
        Code::EVEX_Vaddps_zmm_k1z_zmm_zmmm512b32_er,
        Register::ZMM1,
        Register::ZMM2,
        MemoryOperand::with_base(Register::RAX),
    )
    .unwrap();
    insn.set_is_broadcast(true);
    let bytes = masked(insn, false);
    let fresh = || {
        let mut machine = seeded(&2.0f32.to_bits().to_le_bytes());
        machine.set_zmm_u32(1, [OLD; 16]);
        machine
    };
    // The broadcast element itself is on the unmapped page.
    let (outcome, machine) = run(fresh(), &bytes, PAGE, 0);
    assert_eq!(
        outcome,
        Outcome::Completed,
        "no active lane reads the element"
    );
    assert_eq!(machine.zmm_u32(1), [OLD; 16]);
    assert_eq!(run(fresh(), &bytes, PAGE, 0x8000).0, Outcome::Faulted);
    // Mapped: every active lane sees it.
    let mut mapped = fresh();
    mapped.set_zmm_u32(2, [1.0f32.to_bits(); 16]);
    let (outcome, machine) = run(mapped, &bytes, PAGE - 4, 0x8001);
    assert_eq!(outcome, Outcome::Completed);
    assert_eq!(
        machine.zmm_u32(1),
        expected_u32(0x8001, false, 3.0f32.to_bits())
    );

    // Element 3 of the first tuple is unmapped. Intel suppresses individual
    // elements, Bochs loads the tuple if any lane is active, and AMD requires
    // an unconditional tuple read for F32x4. F32x8 uses element suppression
    // on AMD too.
    for (code, amd_unconditional) in [
        (Code::EVEX_Vbroadcastf32x4_zmm_k1z_m128, true),
        (Code::EVEX_Vbroadcastf32x8_zmm_k1z_m256, false),
    ] {
        let bytes = masked(
            Instruction::with2(
                code,
                Register::ZMM1,
                MemoryOperand::with_base(Register::RAX),
            )
            .unwrap(),
            false,
        );
        for policy in [0, 1, 2] {
            for mask in [0, 1, 1 << 3] {
                let mut machine = seeded(&9u32.to_le_bytes());
                machine.set_zmm_u32(1, [OLD; 16]);
                machine.set_choice(9202, policy);
                let (outcome, machine) = run(machine, &bytes, PAGE - 12, mask);
                let faults = match policy {
                    1 => mask != 0,
                    2 if amd_unconditional => true,
                    _ => mask == 1 << 3,
                };
                assert_eq!(
                    outcome,
                    if faults {
                        Outcome::Faulted
                    } else {
                        Outcome::Completed
                    },
                    "{code:?} policy {policy} mask {mask:#x}"
                );
                assert_eq!(
                    machine.zmm_u32(1),
                    expected_u32(if faults { 0 } else { mask }, false, 9)
                );
            }
        }
    }
}

/// Classes without memory fault suppression fault whatever the mask: E4NF
/// VPERMD reads its whole table, E6NF VEXTRACTF32X4 faults on its whole
/// memory destination while writing only active elements.
#[test]
fn no_fault_suppression_classes_fault_on_masked_off_elements() {
    let bytes = masked(
        Instruction::with3(
            Code::EVEX_Vpermd_zmm_k1z_zmm_zmmm512b32,
            Register::ZMM1,
            Register::ZMM2,
            MemoryOperand::with_base(Register::RAX),
        )
        .unwrap(),
        false,
    );
    let fresh = || {
        let mut machine = seeded(&5u32.to_le_bytes());
        machine.set_zmm_u32(1, [OLD; 16]);
        machine
    };
    assert_eq!(run(fresh(), &bytes, PAGE - 48, 0x0001).0, Outcome::Faulted);
    assert_eq!(run(fresh(), &bytes, PAGE - 48, 0x0000).0, Outcome::Faulted);
    let (outcome, machine) = run(fresh(), &bytes, PAGE - 64, 0x0003);
    assert_eq!(outcome, Outcome::Completed);
    assert_eq!(machine.zmm_u32(1), expected_u32(0x0003, false, 5));

    let extract = Instruction::with3(
        Code::EVEX_Vextractf32x4_xmmm128_k1z_zmm_imm8,
        MemoryOperand::with_base(Register::RAX),
        Register::ZMM1,
        0u32,
    )
    .unwrap();
    let bytes = masked(extract, false);
    let fresh = || {
        let mut machine = seeded(&6u32.to_le_bytes());
        machine.set_zmm_u32(1, [OLD; 16]);
        machine
    };
    // Elements 0..1 mapped, 2..3 on the unmapped page, only 0..1 active.
    assert_eq!(run(fresh(), &bytes, PAGE - 8, 0x3).0, Outcome::Faulted);
    let (outcome, machine) = run(fresh(), &bytes, PAGE - 16, 0x5);
    assert_eq!(outcome, Outcome::Completed);
    let written = machine.memory(PAGE - 16, 16);
    let elements: Vec<u32> = written
        .chunks(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    assert_eq!(
        elements,
        [OLD, 6, OLD, 6],
        "only active elements are written"
    );
}

/// The E6NF masked memory destination of VEXTRACT* is checked for write
/// permission as a whole: with the destination's masked-off elements on a
/// read-only page, the write probe faults as a store (no read stands in for
/// it), and nothing is written; with the read-only page outside the operand
/// the active elements are written.
#[test]
fn e6nf_masked_destination_is_write_probed() {
    // (form, destination bytes, element bytes)
    for (code, size, element) in [
        (Code::EVEX_Vextractf32x4_xmmm128_k1z_zmm_imm8, 16u64, 4u64),
        (Code::EVEX_Vextracti64x2_xmmm128_k1z_zmm_imm8, 16, 8),
        (Code::EVEX_Vextractf64x4_ymmm256_k1z_zmm_imm8, 32, 8),
        (Code::EVEX_Vextracti32x8_ymmm256_k1z_zmm_imm8, 32, 4),
    ] {
        let extract = Instruction::with3(
            code,
            MemoryOperand::with_base(Register::RAX),
            Register::ZMM1,
            0u32,
        )
        .unwrap();
        let bytes = masked(extract, false);
        let fresh = || {
            let mut machine = seeded(&6u32.to_le_bytes());
            machine.set_zmm_u32(1, [OLD; 16]);
            machine
        };
        let seeded_bytes = 6u32.to_le_bytes().repeat(element as usize / 4);
        let old_bytes = OLD.to_le_bytes().repeat(element as usize / 4);
        // Only element 0 active and writable; the masked-off rest read-only.
        let at = PAGE - element;
        let ((outcome, machine), kind) = run_with(fresh(), &bytes, at, 0x1, true);
        assert_eq!(outcome, Outcome::Faulted, "{code:?}");
        assert_eq!(kind, Some(MemoryAccessKind::Store), "{code:?}");
        assert_eq!(
            machine.memory(at, element as usize),
            seeded_bytes,
            "{code:?}: nothing is written"
        );
        // The whole destination writable: the active element is written.
        let at = PAGE - size;
        let ((outcome, machine), _) = run_with(fresh(), &bytes, at, 0x1, true);
        assert_eq!(outcome, Outcome::Completed, "{code:?}");
        assert_eq!(machine.memory(at, element as usize), old_bytes, "{code:?}");
        assert_eq!(
            machine.memory(at + element, element as usize),
            seeded_bytes,
            "{code:?}"
        );
    }
}
