//! Shared harness of the x86 bit-effect reference tests: the instruction
//! corpus, lifting into a fragment, concrete `archsem-ref` execution, and the
//! check that a written value satisfies its reported facts.

#![allow(dead_code)]

use architectura::ir::{lift_repeat_part, Fragment, Node, RtlEmitter, ValueId};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, MemoryStoreProgress, OpaqueEnvironment,
    OpaqueInvocation, OpaqueResult, ReferenceEmitter, ReferenceEmitterConfig, ReferenceExecution,
    ReferenceValue, RegisterEnvironment, StateDelta,
};
use architectura::simplify::{RegisterBitEffects, ValueFacts};
use architectura::x86::decode::{sem_index, IcedInsn, IcedX86Decoder};
use architectura::x86::{profile_of, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, run_repeat_program_with_limits, BinaryMode, ChoiceContext, ChoiceDomainRef, ChoiceSpec,
    ControlTransferInner, ControlTransferKind, DecodeContext, DecodeFeature, Decoder,
    EnabledFeatures, InsnView, InstructionExecutionGroupId, IrEmitter, LiftCtx,
    MemoryAccessRequest, NoDecodeState, NoState, RegisterDesc, RegisterWritePolicy,
    RepeatProgramPart, ResourceLimits, SemEntry,
};
use archsem_conformance::CORE_LIMITS;

/// Register-only 64-bit-mode forms (ModRM `mod = 11`, no memory operands).
pub const REGISTER_CASES: &[(&str, &[u8])] = &[
    ("add al, bl", &[0x00, 0xd8]),
    ("add eax, ebx", &[0x01, 0xd8]),
    ("adc rax, rbx", &[0x48, 0x11, 0xd8]),
    ("sbb cx, dx", &[0x66, 0x19, 0xd1]),
    ("sub rax, rbx", &[0x48, 0x29, 0xd8]),
    ("and ecx, edx", &[0x21, 0xd1]),
    ("or rax, rbx", &[0x48, 0x09, 0xd8]),
    ("xor ah, bl", &[0x30, 0xdc]),
    ("cmp rax, rbx", &[0x48, 0x39, 0xd8]),
    ("test cl, dl", &[0x84, 0xd1]),
    ("inc rax", &[0x48, 0xff, 0xc0]),
    ("neg ebx", &[0xf7, 0xdb]),
    ("not dx", &[0x66, 0xf7, 0xd2]),
    ("shl rax, cl", &[0x48, 0xd3, 0xe0]),
    ("shl al, cl", &[0xd2, 0xe0]),
    ("shr eax, 5", &[0xc1, 0xe8, 0x05]),
    ("sar rbx, cl", &[0x48, 0xd3, 0xfb]),
    ("rol rax, cl", &[0x48, 0xd3, 0xc0]),
    ("ror dl, 3", &[0xc0, 0xca, 0x03]),
    ("rcl eax, cl", &[0xd3, 0xd0]),
    ("rcr bx, 1", &[0x66, 0xd1, 0xdb]),
    ("shld rax, rbx, cl", &[0x48, 0x0f, 0xa5, 0xd8]),
    ("shrd eax, ebx, 7", &[0x0f, 0xac, 0xd8, 0x07]),
    ("bt rax, rbx", &[0x48, 0x0f, 0xa3, 0xd8]),
    ("bts ecx, edx", &[0x0f, 0xab, 0xd1]),
    ("btr rax, 9", &[0x48, 0x0f, 0xba, 0xf0, 0x09]),
    ("bsf rax, rbx", &[0x48, 0x0f, 0xbc, 0xc3]),
    ("bsr ecx, edx", &[0x0f, 0xbd, 0xca]),
    ("lzcnt rax, rbx", &[0xf3, 0x48, 0x0f, 0xbd, 0xc3]),
    ("tzcnt ax, bx", &[0x66, 0xf3, 0x0f, 0xbc, 0xc3]),
    ("popcnt rax, rbx", &[0xf3, 0x48, 0x0f, 0xb8, 0xc3]),
    ("movzx eax, bl", &[0x0f, 0xb6, 0xc3]),
    ("movsx rax, bx", &[0x48, 0x0f, 0xbf, 0xc3]),
    ("movsxd rax, ebx", &[0x48, 0x63, 0xc3]),
    ("imul rax, rbx", &[0x48, 0x0f, 0xaf, 0xc3]),
    ("imul ecx, edx, 100", &[0x6b, 0xca, 0x64]),
    ("mul rbx", &[0x48, 0xf7, 0xe3]),
    ("setz al", &[0x0f, 0x94, 0xc0]),
    ("setl cl", &[0x0f, 0x9c, 0xc1]),
    ("cmovb rax, rbx", &[0x48, 0x0f, 0x42, 0xc3]),
    ("cmovg ecx, edx", &[0x0f, 0x4f, 0xca]),
    ("bswap rax", &[0x48, 0x0f, 0xc8]),
    ("bswap ecx", &[0x0f, 0xc9]),
    ("xchg rax, rbx", &[0x48, 0x87, 0xd8]),
    ("crc32 eax, bl", &[0xf2, 0x0f, 0x38, 0xf0, 0xc3]),
    ("andn rax, rbx, rcx", &[0xc4, 0xe2, 0xe0, 0xf2, 0xc1]),
    ("bextr rax, rbx, rcx", &[0xc4, 0xe2, 0xf0, 0xf7, 0xc3]),
    ("bzhi eax, ebx, ecx", &[0xc4, 0xe2, 0x70, 0xf5, 0xc3]),
    ("blsr rax, rbx", &[0xc4, 0xe2, 0xf8, 0xf3, 0xcb]),
    ("shlx rax, rbx, rcx", &[0xc4, 0xe2, 0xf1, 0xf7, 0xc3]),
    ("sarx eax, ebx, ecx", &[0xc4, 0xe2, 0x72, 0xf7, 0xc3]),
    ("rorx rax, rbx, 13", &[0xc4, 0xe3, 0xfb, 0xf0, 0xc3, 0x0d]),
    ("pext rax, rbx, rcx", &[0xc4, 0xe2, 0xe2, 0xf5, 0xc1]),
    ("pdep eax, ebx, ecx", &[0xc4, 0xe2, 0x63, 0xf5, 0xc1]),
    ("adcx rax, rbx", &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc3]),
    ("pshufb xmm0, xmm1", &[0x66, 0x0f, 0x38, 0x00, 0xc1]),
    ("pand xmm0, xmm1", &[0x66, 0x0f, 0xdb, 0xc1]),
    ("paddb xmm0, xmm1", &[0x66, 0x0f, 0xfc, 0xc1]),
    ("psllw xmm0, 3", &[0x66, 0x0f, 0x71, 0xf0, 0x03]),
    ("pmovmskb eax, xmm1", &[0x66, 0x0f, 0xd7, 0xc1]),
    ("pextrw eax, xmm1, 5", &[0x66, 0x0f, 0xc5, 0xc1, 0x05]),
    ("pinsrw xmm0, eax, 2", &[0x66, 0x0f, 0xc4, 0xc0, 0x02]),
    ("movq rax, xmm1", &[0x66, 0x48, 0x0f, 0x7e, 0xc8]),
    ("punpcklbw xmm0, xmm1", &[0x66, 0x0f, 0x60, 0xc1]),
];

/// 64-bit-mode forms with a memory operand: loads, read-modify-write
/// stores, pure stores, and bit-string addressing (`bt m, r`, whose bit
/// offset moves the address). No form needs alignment (legacy SSE m128
/// operands fault on a misaligned address) or an atomic access.
pub const MEMORY_CASES: &[(&str, &[u8])] = &[
    ("add eax, [rbx]", &[0x03, 0x03]),
    ("add qword [rbx], rax", &[0x48, 0x01, 0x03]),
    ("sub cl, [rbx+rdx]", &[0x2a, 0x0c, 0x13]),
    ("and [rbx+8], esi", &[0x21, 0x73, 0x08]),
    ("adc al, [rbx]", &[0x12, 0x03]),
    ("cmp byte [rbx], 0x7f", &[0x80, 0x3b, 0x7f]),
    ("test [rbx], eax", &[0x85, 0x03]),
    ("inc dword [rbx]", &[0xff, 0x03]),
    ("neg qword [rbx]", &[0x48, 0xf7, 0x1b]),
    ("not word [rbx]", &[0x66, 0xf7, 0x13]),
    ("shl dword [rbx], cl", &[0xd3, 0x23]),
    ("shr qword [rbx+8], 3", &[0x48, 0xc1, 0x6b, 0x08, 0x03]),
    ("sar byte [rbx], 1", &[0xd0, 0x3b]),
    ("rol word [rbx], cl", &[0x66, 0xd3, 0x03]),
    ("rcr dword [rbx], 2", &[0xc1, 0x1b, 0x02]),
    ("shld [rbx], eax, cl", &[0x0f, 0xa5, 0x03]),
    ("bt [rbx], rax", &[0x48, 0x0f, 0xa3, 0x03]),
    ("bts dword [rbx], 5", &[0x0f, 0xba, 0x2b, 0x05]),
    ("btc [rbx], ecx", &[0x0f, 0xbb, 0x0b]),
    ("bsf eax, [rbx]", &[0x0f, 0xbc, 0x03]),
    ("lzcnt eax, [rbx]", &[0xf3, 0x0f, 0xbd, 0x03]),
    ("tzcnt rax, [rbx]", &[0xf3, 0x48, 0x0f, 0xbc, 0x03]),
    ("popcnt rax, [rbx]", &[0xf3, 0x48, 0x0f, 0xb8, 0x03]),
    ("movzx eax, byte [rbx+8]", &[0x0f, 0xb6, 0x43, 0x08]),
    (
        "movsx rax, word [rbx+rcx*2]",
        &[0x48, 0x0f, 0xbf, 0x04, 0x4b],
    ),
    ("movsxd rax, [rbx]", &[0x48, 0x63, 0x03]),
    ("mov rax, [rbx+rcx*8+0x10]", &[0x48, 0x8b, 0x44, 0xcb, 0x10]),
    ("mov [rbx], ecx", &[0x89, 0x0b]),
    ("imul rax, [rbx]", &[0x48, 0x0f, 0xaf, 0x03]),
    ("mul dword [rbx]", &[0xf7, 0x23]),
    ("setz byte [rbx]", &[0x0f, 0x94, 0x03]),
    ("cmovl ecx, [rbx]", &[0x0f, 0x4c, 0x0b]),
    ("xadd [rbx], eax", &[0x0f, 0xc1, 0x03]),
    ("cmpxchg [rbx], ecx", &[0x0f, 0xb1, 0x0b]),
    ("crc32 eax, byte [rbx]", &[0xf2, 0x0f, 0x38, 0xf0, 0x03]),
    ("andn rax, rbx, [rcx]", &[0xc4, 0xe2, 0xe0, 0xf2, 0x01]),
    ("bextr eax, [rbx], ecx", &[0xc4, 0xe2, 0x70, 0xf7, 0x03]),
    ("shlx rax, [rbx], rcx", &[0xc4, 0xe2, 0xf1, 0xf7, 0x03]),
    ("pdep rax, rbx, [rcx]", &[0xc4, 0xe2, 0xe3, 0xf5, 0x01]),
    ("lea rax, [rbx+rcx*4+7]", &[0x48, 0x8d, 0x44, 0x8b, 0x07]),
    ("movq xmm0, [rbx]", &[0xf3, 0x0f, 0x7e, 0x03]),
    ("movdqu xmm0, [rbx]", &[0xf3, 0x0f, 0x6f, 0x03]),
    (
        "pinsrw xmm0, word [rbx], 2",
        &[0x66, 0x0f, 0xc4, 0x03, 0x02],
    ),
    ("vpaddb xmm0, xmm1, [rbx]", &[0xc5, 0xf1, 0xfc, 0x03]),
    ("vpshufb xmm0, xmm1, [rbx]", &[0xc4, 0xe2, 0x71, 0x00, 0x03]),
];

/// Both corpora.
pub fn cases() -> impl Iterator<Item = &'static (&'static str, &'static [u8])> {
    REGISTER_CASES.iter().chain(MEMORY_CASES)
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn limbs(&mut self, bits: u16) -> Vec<u64> {
        let mut limbs: Vec<u64> = (0..usize::from(bits).div_ceil(64))
            .map(|_| self.next())
            .collect();
        if !bits.is_multiple_of(64) {
            *limbs.last_mut().unwrap() &= (1 << (bits % 64)) - 1;
        }
        limbs
    }
}

/// Decodes one 64-bit-mode instruction and finds its semantics.
pub fn decode(bytes: &[u8]) -> (IcedInsn, &'static SemEntry) {
    let context = DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| DecodeFeature(id as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let insn = IcedX86Decoder
        .decode(bytes, 0x1000, &context)
        .expect("decodes")
        .instruction;
    let index = sem_index(insn.instruction()).expect("mnemonic in table");
    let entry = lookup(X86_SEMANTICS, index).expect("valid index");
    (insn, entry)
}

fn context<'a, E: IrEmitter>(
    emitter: &'a mut E,
    insn: &IcedInsn,
    state: &'a mut NoState,
) -> LiftCtx<'a, E> {
    LiftCtx {
        emitter,
        arch: &X86_MANIFEST,
        mode: LONG64,
        profile: profile_of(LONG64).unwrap(),
        insn_va: insn.address(),
        next_va: insn.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: state,
    }
}

pub fn lift(bytes: &[u8]) -> Fragment {
    let (insn, entry) = decode(bytes);
    let mut emitter = RtlEmitter::new();
    let control = architectura::x86::lift(
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        entry,
    )
    .expect("lifts");
    emitter.finish(control)
}

/// Lifts a repeat instruction into its root, body and latch fragments, the
/// way the CFG driver does.
pub fn lift_repeat(bytes: &[u8]) -> (Fragment, Fragment, Fragment) {
    let (insn, entry) = decode(bytes);
    let mut emitter = RtlEmitter::new();
    emitter.set_instruction_execution_root(InstructionExecutionGroupId::new(1));
    let control = architectura::x86::lift(
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        entry,
    )
    .expect("lifts");
    let root = emitter.finish(control);
    let part = |part| {
        lift_repeat_part(
            &root,
            part,
            &mut context(&mut RtlEmitter::new(), &insn, &mut NoState),
            &insn,
            &ResourceLimits::STANDARD,
        )
        .expect("repeat part lifts")
    };
    let body = part(RepeatProgramPart::Body);
    let latch = part(RepeatProgramPart::Latch);
    (root, body, latch)
}

/// Whether the fragment touches memory (the memory corpus must; the
/// register corpus must not).
pub fn touches_memory(fragment: &Fragment) -> bool {
    fragment.nodes.iter().any(|node| {
        matches!(
            node,
            Node::Load { .. }
                | Node::LoadCond { .. }
                | Node::LoadTry { .. }
                | Node::Store { .. }
                | Node::StoreCond { .. }
        )
    })
}

/// `choice` seeds the reference's choice environment: different seeds bind
/// the program's choices to different admissible values.
pub fn reference_config(choice: u64) -> ReferenceEmitterConfig {
    ReferenceEmitterConfig {
        execution: architectura::reference::ExecutionConfig {
            max_steps: 65_536,
            max_events: 4_096,
            max_state_deltas: 1_024,
            max_choice_cache_entries: 64,
            max_opaque_invocations: 64,
            max_opaque_outputs: 64,
        },
        control_limits: CORE_LIMITS,
        choice_context: ChoiceContext {
            instruction_execution: choice,
            session: 1,
            machine_profile: 1,
            observation: 1,
        },
        sequential_atomics: false,
        opaque_expansion: architectura_core::OpaqueExpansion::NONE,
    }
}

/// A concrete environment for the reference tests.
///
/// - **Memory** is a fixed function of the address: the first read of a byte
///   initializes it from `seed` and the address, so any computed address can
///   be read, and two executions with the same seed read the same bytes
///   wherever they read the same addresses. Stores land in the inner
///   environment as usual and are read back.
/// - **Choices** are bound to admissible values drawn from `choice`, not to
///   the domain minimum `ConcreteEnvironment` always picks, so a fact that
///   holds only for one binding fails. Two executions with the same seed and
///   the same sequence of choices bind them alike.
/// - **Opaque events** complete without effects or faults, with outputs
///   derived from the invocation and `seed` ([`AddressMemory::opaque_outputs`]),
///   so execution continues past them and two executions agree on an opaque
///   result exactly when they invoke it alike.
pub struct AddressMemory {
    pub inner: ConcreteEnvironment,
    pub seed: u64,
    pub choice: u64,
}

impl AddressMemory {
    pub fn new(memory: u64, choice: u64) -> Self {
        Self {
            inner: ConcreteEnvironment::new(),
            seed: memory,
            // Never zero (the xorshift fixed point).
            choice: choice | 1 << 63,
        }
    }

    /// One output per declared output of `invocation`, every bit a hash of
    /// the descriptor's identity name, the execution id, every argument and
    /// the memory seed.
    pub fn opaque_outputs(&self, invocation: OpaqueInvocation<'_>) -> Vec<BitVector> {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut absorb = |bytes: &[u8]| {
            for byte in bytes {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        };
        absorb(invocation.descriptor.identity.name.as_bytes());
        absorb(&invocation.execution.0.to_le_bytes());
        for argument in invocation.arguments {
            absorb(&argument.bits().to_le_bytes());
            for limb in argument.limbs() {
                absorb(&limb.to_le_bytes());
            }
        }
        absorb(&self.seed.to_le_bytes());
        invocation
            .descriptor
            .outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let mut state = hash ^ (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let mut limbs: Vec<u64> = (0..usize::from(output.bits).div_ceil(64))
                    .map(|_| {
                        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        let mut x = state;
                        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        x ^ (x >> 31)
                    })
                    .collect();
                if !output.bits.is_multiple_of(64) {
                    *limbs.last_mut().unwrap() &= (1 << (output.bits % 64)) - 1;
                }
                BitVector::from_limbs(output.bits, &limbs).unwrap()
            })
            .collect()
    }

    fn draw(&mut self) -> u64 {
        self.choice ^= self.choice << 13;
        self.choice ^= self.choice >> 7;
        self.choice ^= self.choice << 17;
        self.choice
    }

    fn draw_limbs(&mut self, bits: u16) -> Vec<u64> {
        let mut limbs: Vec<u64> = (0..usize::from(bits).div_ceil(64))
            .map(|_| self.draw())
            .collect();
        if !bits.is_multiple_of(64) {
            *limbs.last_mut().unwrap() &= (1 << (bits % 64)) - 1;
        }
        limbs
    }

    fn byte(&self, address: u64) -> u8 {
        let mut x = address ^ self.seed.rotate_left(17) ^ 0x9e37_79b9_7f4a_7c15;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x as u8
    }
}

impl RegisterEnvironment for AddressMemory {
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

impl MemoryEnvironment for AddressMemory {
    fn memory_store_progress_bound(
        &self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        self.inner
            .memory_store_progress_bound(address, value, request)
    }

    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<MemoryStoreProgress, EnvironmentError> {
        self.inner.store_memory_progress(address, value, request)
    }

    fn preflight_guest_atomicity(
        &self,
        policy: architectura_core::GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        self.inner.preflight_guest_atomicity(policy)
    }

    fn preflight_reservation_clear(
        &self,
        reservation: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        self.inner.preflight_reservation_clear(reservation)
    }

    fn clear_reservation(
        &mut self,
        reservation: architectura_core::ReservationId,
    ) -> Result<(), EnvironmentError> {
        self.inner.clear_reservation(reservation)
    }

    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        let base = address.limbs().first().copied().unwrap_or(0);
        for offset in 0..u64::from(request.data_width_bits / 8) {
            let at = base.wrapping_add(offset);
            let cell = BitVector::from_u64(at, address.bits())
                .map_err(|error| EnvironmentError::failure("test memory", error.to_string()))?;
            if self
                .inner
                .memory_byte(request.address_space, &cell)
                .is_none()
            {
                let byte = self.byte(at);
                self.inner
                    .initialize_memory_bytes(request.address_space, &cell, &[byte])?;
            }
        }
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

    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.inner.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for AddressMemory {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let bits = spec.request.bits;
        let limbs = match spec.request.domain {
            ChoiceDomainRef::Any => self.draw_limbs(bits),
            ChoiceDomainRef::Masked {
                known_zero,
                known_one,
            } => self
                .draw_limbs(bits)
                .iter()
                .enumerate()
                .map(|(index, limb)| {
                    let zero = known_zero.get(index).copied().unwrap_or(0);
                    let one = known_one.get(index).copied().unwrap_or(0);
                    (limb & !zero) | one
                })
                .collect(),
            ChoiceDomainRef::UnsignedRange { min, max } => {
                // The minimum, the maximum, or a drawn value inside them.
                let drawn = self.draw_limbs(bits);
                let below = |a: &[u64], b: &[u64]| {
                    (0..a.len().max(b.len())).rev().find_map(|index| {
                        let (x, y) = (
                            a.get(index).copied().unwrap_or(0),
                            b.get(index).copied().unwrap_or(0),
                        );
                        (x != y).then_some(x < y)
                    })
                };
                match self.draw() % 3 {
                    0 => min.to_vec(),
                    1 => max.to_vec(),
                    _ if below(&drawn, min) == Some(true) || below(max, &drawn) == Some(true) => {
                        min.to_vec()
                    }
                    _ => drawn,
                }
            }
            ChoiceDomainRef::Finite(values) => {
                let pick = (self.draw() % values.len() as u64) as usize;
                values[pick].limbs.to_vec()
            }
            _ => {
                return Err(EnvironmentError::unsupported(
                    "choice",
                    "unknown choice-domain variant",
                ))
            }
        };
        BitVector::from_limbs(bits, &limbs)
            .map_err(|error| EnvironmentError::failure("choice", error.to_string()))
    }
}

impl OpaqueEnvironment for AddressMemory {
    fn opaque_effect_bound(
        &self,
        _invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        Ok(Some(0))
    }

    fn invoke_opaque_with_effects(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<OpaqueResult, EnvironmentError> {
        Ok(OpaqueResult {
            outputs: self.opaque_outputs(invocation),
            effects: Some(StateDelta::default()),
            fault: None,
        })
    }

    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        Ok(self.opaque_outputs(invocation))
    }
}

impl FloatingPointEnvironment for AddressMemory {
    fn begin_fp_instruction(&mut self) {
        self.inner.begin_fp_instruction();
    }

    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.inner.evaluate_fp_with_status(request)
    }

    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(request)
    }
}

/// One concrete run: the execution, and the value every fragment value took
/// (`None` where the reference has no concrete value for it).
pub struct Run {
    pub execution: ReferenceExecution,
    pub values: Vec<Option<BitVector>>,
}

fn environment(inputs: &[(RegisterDesc, Vec<u64>)], memory: u64, choice: u64) -> AddressMemory {
    let mut environment = AddressMemory::new(memory, choice);
    for (register, limbs) in inputs {
        environment
            .inner
            .set_register(
                *register,
                BitVector::from_limbs(register.bits, limbs).unwrap(),
            )
            .unwrap();
    }
    environment
}

/// Executes `fragment` from the register state `inputs`, memory seeded by
/// `memory`, and choices bound by `choice`.
pub fn execute(
    fragment: &Fragment,
    inputs: &[(RegisterDesc, Vec<u64>)],
    memory: u64,
    choice: u64,
) -> Run {
    let mut environment = environment(inputs, memory, choice);
    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config(choice));
    let replay = fragment
        .replay_with_values(&mut emitter)
        .expect("reference replay");
    let values = replay
        .values()
        .iter()
        .map(|value| {
            value
                .as_ref()
                .and_then(|value| value.as_bitvector().cloned())
        })
        .collect();
    Run {
        execution: emitter.finish_vm(Ok(replay.into_control())),
        values,
    }
}

/// The most iterations [`execute_instruction`] runs.
pub const MAX_REPEATS: usize = 16;

fn is_set(value: &ReferenceValue) -> bool {
    value
        .as_bitvector()
        .expect("concrete repeat condition")
        .limbs()
        .iter()
        .any(|limb| *limb != 0)
}

/// Executes the instruction `bytes` directly in the reference, independently
/// of any neutral fragment, from the same environment as [`execute`]: the
/// root and, for a repeat, every iteration of its body and latch, with each
/// completed iteration committed. Returns the execution and the number of
/// iterations, or `None` when the repetition did not end within
/// [`MAX_REPEATS`].
pub fn execute_instruction(
    bytes: &[u8],
    inputs: &[(RegisterDesc, Vec<u64>)],
    memory: u64,
    choice: u64,
) -> (ReferenceExecution, Option<usize>) {
    let (insn, entry) = decode(bytes);
    let mut environment = environment(inputs, memory, choice);
    let mut emitter = ReferenceEmitter::new(&mut environment, reference_config(choice));
    let mut control = architectura::x86::lift(
        &mut context(&mut emitter, &insn, &mut NoState),
        &insn,
        entry,
    );
    let repeat = match &control {
        Ok(root) => root
            .repeat()
            .filter(|repeat| is_set(repeat.condition()))
            .map(|repeat| repeat.body().clone()),
        Err(_) => None,
    };
    let Some(repeat) = repeat else {
        return (emitter.finish_vm(control), Some(0));
    };
    let parent = repeat.parent_site.clone().expect("repeat parent site");
    let run = |emitter: &mut ReferenceEmitter<'_, AddressMemory>, program, part| {
        run_repeat_program_with_limits(
            program,
            part,
            &parent,
            &mut context(emitter, &insn, &mut NoState),
            &insn,
            &repeat.entry,
            &ResourceLimits::STANDARD,
        )
    };
    for iteration in 1..=MAX_REPEATS {
        let body = run(&mut emitter, repeat.body, RepeatProgramPart::Body);
        if !body
            .as_ref()
            .is_ok_and(|body| body.kind() == ControlTransferKind::Fallthrough)
        {
            return (emitter.finish_vm(body), Some(iteration));
        }
        control = run(&mut emitter, repeat.latch, RepeatProgramPart::Latch);
        let again = match control.as_ref().map(|latch| latch.inner()) {
            Ok(ControlTransferInner::LoopLatch(latch)) => is_set(latch.condition()),
            _ => false,
        };
        if !again {
            return (emitter.finish_vm(control), Some(iteration));
        }
        emitter.commit_effects();
    }
    (emitter.finish_vm(control), None)
}

/// The value written by each `WriteReg`/`WriteRegCond` node, in program
/// order (the order of `RegisterBitEffects::writes`).
pub fn written_values(fragment: &Fragment) -> Vec<(RegisterDesc, ValueId)> {
    fragment
        .nodes
        .iter()
        .filter_map(|node| match node {
            Node::WriteReg { reg, value, .. } | Node::WriteRegCond { reg, value, .. } => {
                Some((*reg, *value))
            }
            _ => None,
        })
        .collect()
}

/// What a fact check covered.
#[derive(Default)]
pub struct FactCoverage {
    /// Written values compared with their facts.
    pub values: u64,
    /// Bits claimed known, summed over those values.
    pub known_bits: u64,
    /// Values with a range narrower than the full width.
    pub ranged: u64,
}

/// Whether `value` satisfies `facts`: every bit claimed known has the
/// claimed value, and the unsigned range (if any) contains it.
pub fn violation(facts: &ValueFacts, value: &BitVector) -> Option<String> {
    for (index, limb) in value.limbs().iter().enumerate() {
        let zero = facts.known.known_zero_limb(index).unwrap_or(0);
        let one = facts.known.known_one_limb(index).unwrap_or(0);
        if limb & zero != 0 || !limb & one != 0 {
            return Some(format!(
                "limb {index} = {limb:#x}: known zero {zero:#x}, known one {one:#x}"
            ));
        }
    }
    if let Some(range) = facts.unsigned_range
        && !range.contains_limbs(value.limbs())
    {
        return Some(format!(
            "{:x?} outside [{:x?}, {:x?}]",
            value.limbs(),
            range.minimum_limbs(),
            range.maximum_limbs()
        ));
    }
    None
}

/// Checks every register write of `run` against the forward facts in
/// `effects` (computed under full demand), and adds what it covered.
pub fn check_write_facts(
    name: &str,
    fragment: &Fragment,
    effects: &RegisterBitEffects,
    run: &Run,
    coverage: &mut FactCoverage,
) {
    let written = written_values(fragment);
    assert_eq!(
        written.len(),
        effects.writes.len(),
        "{name}: one fact per write"
    );
    for ((register, value), write) in written.iter().zip(&effects.writes) {
        assert_eq!(*register, write.register, "{name}: writes in program order");
        let Some(concrete) = run.values.get(value.0 as usize).cloned().flatten() else {
            continue;
        };
        if let Some(why) = violation(&write.facts, &concrete) {
            panic!(
                "{name}: the value written to {register:?} breaks its facts: {why}\nfacts: {:?}",
                write.facts
            );
        }
        coverage.values += 1;
        coverage.known_bits +=
            u64::from(write.facts.known.known_one_count() + write.facts.known.known_zero_count());
        if write
            .facts
            .unsigned_range
            .is_some_and(|range| !range.minimum_is_zero() || !is_full(range))
        {
            coverage.ranged += 1;
        }
    }
}

fn is_full(range: architectura::simplify::UnsignedRange) -> bool {
    let width = range.width();
    range
        .maximum_limbs()
        .iter()
        .enumerate()
        .all(|(index, limb)| {
            let bits = (u32::from(width)).saturating_sub(index as u32 * 64).min(64);
            let full = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            *limb == full
        })
}
