//! Concrete execution of the x86 flag-control, flag-transfer, frame,
//! byte-swap and exchange-add instructions: CLC/STC/CMC, CLD/STD, LAHF/SAHF,
//! LEAVE, MOVBE and XADD.
//!
//! Each case decodes real bytes in long mode, lifts them through
//! `architectura::x86::lift`, executes the result in the reference emitter, and
//! checks the architectural registers, flags and memory afterwards. Every
//! status flag is seeded so that a flag the instruction must leave alone is
//! checked too.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};

const STACK_TOP: u64 = 0x8000;
const DATA_ADDRESS: u64 = 0x4000;

const RAX: u32 = regmap::RAX;
const RCX: u32 = regmap::RCX;
const RBX: u32 = regmap::RBX;
const RSP: u32 = regmap::RSP;
const RBP: u32 = regmap::RBP;

/// The status flags plus DF, in a fixed order.
const FLAGS: [u32; 7] = [
    regmap::CF,
    regmap::PF,
    regmap::AF,
    regmap::ZF,
    regmap::SF,
    regmap::OF,
    regmap::DF,
];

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

fn ah() -> RegisterDesc {
    let al = regmap::gpr(RAX, 8);
    RegisterDesc {
        id: al.id.at_offset(8),
        bits: 8,
    }
}

const fn mask(bits: u16) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

/// Machine state before an instruction: full 64-bit GPR values (every narrower
/// view, and `AH` for RAX, is seeded consistently), the flag bits, and a
/// 64-bit word at [`DATA_ADDRESS`] and at `STACK_TOP - 8`.
#[derive(Clone)]
struct State {
    gprs: Vec<(u32, u64)>,
    flags: [bool; 7],
    memory: u64,
}

impl State {
    fn new(flags: [bool; 7]) -> Self {
        State {
            gprs: Vec::new(),
            flags,
            memory: 0,
        }
    }

    fn gpr(mut self, id: u32, value: u64) -> Self {
        self.gprs.push((id, value));
        self
    }

    fn memory(mut self, value: u64) -> Self {
        self.memory = value;
        self
    }
}

struct Outcome {
    environment: ConcreteEnvironment,
}

impl Outcome {
    /// The 64-bit architectural value of a GPR, composed from the cells the
    /// instruction wrote: a narrower write is visible through its view.
    fn gpr(&self, id: u32, seeded: u64) -> u64 {
        let read = |bits: u16| {
            self.environment
                .register(regmap::gpr(id, bits))
                .map(BitVector::low_u64)
        };
        // The 64-bit cell is authoritative when the instruction wrote it;
        // otherwise a narrower write merges into the seeded value.
        let full = read(64).unwrap_or(seeded);
        let mut value = full;
        for bits in [32u16, 16, 8] {
            if let Some(narrow) = read(bits)
                && narrow != seeded & mask(bits)
                && full == seeded
            {
                value = if bits == 32 {
                    narrow
                } else {
                    (seeded & !mask(bits)) | narrow
                };
                break;
            }
        }
        value
    }

    fn ah(&self) -> u8 {
        self.environment
            .register(ah())
            .expect("AH was written or seeded")
            .low_u64() as u8
    }

    fn flag(&self, cid: u32) -> bool {
        self.environment
            .register(regmap::flag(cid))
            .expect("flag was written or seeded")
            .low_u64()
            != 0
    }

    fn flags(&self) -> [bool; 7] {
        FLAGS.map(|cid| self.flag(cid))
    }

    fn memory(&self, address: u64, bytes: usize) -> u64 {
        (0..bytes).fold(0, |value, index| {
            let byte = self
                .environment
                .memory_byte(
                    AddrSpace::Data,
                    &BitVector::from_u64(address + index as u64, 64).expect("address"),
                )
                .expect("memory was written or seeded");
            value | u64::from(byte) << (8 * index)
        })
    }
}

fn run(bytes: &[u8], mnemonic: &str, state: &State) -> Outcome {
    let instruction = IcedX86Decoder
        .decode(bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(
        entry.mnemonic, mnemonic,
        "{bytes:02x?} decoded as {}",
        entry.mnemonic
    );

    let mut environment = ConcreteEnvironment::new();
    for &(id, value) in &state.gprs {
        for bits in [8u16, 16, 32, 64] {
            environment
                .set_register(
                    regmap::gpr(id, bits),
                    BitVector::from_u64(value & mask(bits), bits).expect("seed fits"),
                )
                .expect("a GPR is a settable concrete register");
        }
        if id == RAX {
            environment
                .set_register(
                    ah(),
                    BitVector::from_u64((value >> 8) & 0xff, 8).expect("AH"),
                )
                .expect("AH is a settable concrete register");
        }
    }
    for (cid, value) in FLAGS.into_iter().zip(state.flags) {
        environment
            .set_register(
                regmap::flag(cid),
                BitVector::from_u64(u64::from(value), 1).expect("flag bit"),
            )
            .expect("flags are one bit wide");
    }
    for address in [DATA_ADDRESS, STACK_TOP - 8] {
        environment
            .initialize_memory_bytes(
                AddrSpace::Data,
                &BitVector::from_u64(address, 64).expect("address"),
                &state.memory.to_le_bytes(),
            )
            .expect("mapped memory is writable");
    }

    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let mut arch_state = NoState;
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
            arch_state: &mut arch_state,
        };
        architectura::x86::lift(&mut context, &instruction, entry)
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} ({bytes:02x?}) crossed a reference boundary: {:?}",
        execution.completion
    );
    Outcome { environment }
}

/// Every combination of the seven seeded flags.
fn all_flag_states() -> impl Iterator<Item = [bool; 7]> {
    (0u8..128).map(|bits| std::array::from_fn(|index| bits >> index & 1 != 0))
}

fn with_flag(mut flags: [bool; 7], cid: u32, value: bool) -> [bool; 7] {
    let index = FLAGS
        .iter()
        .position(|&flag| flag == cid)
        .expect("known flag");
    flags[index] = value;
    flags
}

fn flag_of(flags: [bool; 7], cid: u32) -> bool {
    flags[FLAGS
        .iter()
        .position(|&flag| flag == cid)
        .expect("known flag")]
}

#[test]
fn carry_and_direction_controls_change_only_their_flag() {
    for flags in all_flag_states() {
        let state = State::new(flags);
        let cases: [(&[u8], &str, u32, bool); 5] = [
            (&[0xF8], "CLC", regmap::CF, false),
            (&[0xF9], "STC", regmap::CF, true),
            (&[0xF5], "CMC", regmap::CF, !flag_of(flags, regmap::CF)),
            (&[0xFC], "CLD", regmap::DF, false),
            (&[0xFD], "STD", regmap::DF, true),
        ];
        for (bytes, mnemonic, cid, expected) in cases {
            assert_eq!(
                run(bytes, mnemonic, &state).flags(),
                with_flag(flags, cid, expected),
                "{mnemonic} from flags {flags:?}"
            );
        }
    }
}

#[test]
fn lahf_packs_the_status_flags_into_ah_and_leaves_rax_otherwise_alone() {
    const SEED: u64 = 0x1122_3344_5566_7788;
    for flags in all_flag_states() {
        let outcome = run(&[0x9F], "LAHF", &State::new(flags).gpr(RAX, SEED));
        let bit = |cid, position: u32| u8::from(flag_of(flags, cid)) << position;
        let expected = bit(regmap::SF, 7)
            | bit(regmap::ZF, 6)
            | bit(regmap::AF, 4)
            | bit(regmap::PF, 2)
            | 1 << 1
            | bit(regmap::CF, 0);
        assert_eq!(outcome.ah(), expected, "LAHF from flags {flags:?}");
        assert_eq!(outcome.flags(), flags, "LAHF must not change any flag");
        assert_eq!(
            outcome
                .environment
                .register(regmap::gpr(RAX, 8))
                .map(BitVector::low_u64),
            Some(SEED & 0xff),
            "LAHF must leave AL alone"
        );
    }
}

#[test]
fn sahf_loads_the_status_flags_from_ah_and_leaves_of_and_df_alone() {
    for flags in [[false; 7], [true; 7]] {
        for ah in 0u64..=0xff {
            let outcome = run(&[0x9E], "SAHF", &State::new(flags).gpr(RAX, ah << 8));
            let bit = |position: u32| ah >> position & 1 != 0;
            let mut expected = flags;
            for (cid, value) in [
                (regmap::SF, bit(7)),
                (regmap::ZF, bit(6)),
                (regmap::AF, bit(4)),
                (regmap::PF, bit(2)),
                (regmap::CF, bit(0)),
            ] {
                expected = with_flag(expected, cid, value);
            }
            assert_eq!(
                outcome.flags(),
                expected,
                "SAHF with AH={ah:#04x}, flags {flags:?}"
            );
        }
    }
}

#[test]
fn leave_unwinds_the_frame_through_rbp() {
    const SAVED: u64 = 0x1122_3344_5566_7788;
    const OLD_RSP: u64 = 0x1234;
    let frame = STACK_TOP - 8;
    let state = State::new([true; 7])
        .gpr(RBP, frame)
        .gpr(RSP, OLD_RSP)
        .memory(SAVED);

    // 64-bit LEAVE: RSP <- RBP, RBP <- pop64.
    let outcome = run(&[0xC9], "LEAVE", &state);
    assert_eq!(outcome.gpr(RBP, frame), SAVED);
    assert_eq!(outcome.gpr(RSP, OLD_RSP), STACK_TOP);
    assert_eq!(outcome.flags(), [true; 7], "LEAVE must not change any flag");

    // 16-bit LEAVE in long mode: RSP <- RBP (stack width 64), BP <- pop16 with
    // the upper RBP bits preserved, and RSP moves by the 2-byte slot.
    let outcome = run(&[0x66, 0xC9], "LEAVE", &state);
    assert_eq!(
        outcome.gpr(RBP, frame),
        (frame & !0xffff) | (SAVED & 0xffff)
    );
    assert_eq!(outcome.gpr(RSP, OLD_RSP), frame + 2);
}

#[test]
fn movbe_byte_swaps_loads_and_stores_at_every_width() {
    const MEMORY: u64 = 0x0102_0304_0506_0708;
    const SEED: u64 = 0xA1A2_A3A4_A5A6_A7A8;
    let state = State::new([false; 7])
        .gpr(RBX, DATA_ADDRESS)
        .gpr(RAX, SEED)
        .memory(MEMORY);

    // MOVBE rax, [rbx]
    let outcome = run(&[0x48, 0x0F, 0x38, 0xF0, 0x03], "MOVBE", &state);
    assert_eq!(outcome.gpr(RAX, SEED), MEMORY.swap_bytes());
    // MOVBE eax, [rbx]: a 32-bit write zero-extends.
    let outcome = run(&[0x0F, 0x38, 0xF0, 0x03], "MOVBE", &state);
    assert_eq!(
        outcome.gpr(RAX, SEED),
        u64::from((MEMORY as u32).swap_bytes())
    );
    // MOVBE ax, [rbx]: a 16-bit write preserves bits 16..63.
    let outcome = run(&[0x66, 0x0F, 0x38, 0xF0, 0x03], "MOVBE", &state);
    assert_eq!(
        outcome.gpr(RAX, SEED),
        (SEED & !0xffff) | u64::from((MEMORY as u16).swap_bytes())
    );

    // MOVBE [rbx], rax / eax / ax: only the operand-sized bytes are stored.
    let outcome = run(&[0x48, 0x0F, 0x38, 0xF1, 0x03], "MOVBE", &state);
    assert_eq!(outcome.memory(DATA_ADDRESS, 8), SEED.swap_bytes());
    let outcome = run(&[0x0F, 0x38, 0xF1, 0x03], "MOVBE", &state);
    assert_eq!(
        outcome.memory(DATA_ADDRESS, 8),
        (MEMORY & !0xffff_ffff) | u64::from((SEED as u32).swap_bytes())
    );
    let outcome = run(&[0x66, 0x0F, 0x38, 0xF1, 0x03], "MOVBE", &state);
    assert_eq!(
        outcome.memory(DATA_ADDRESS, 8),
        (MEMORY & !0xffff) | u64::from((SEED as u16).swap_bytes())
    );
    assert_eq!(
        outcome.flags(),
        [false; 7],
        "MOVBE must not change any flag"
    );
}

#[test]
fn xadd_exchanges_and_adds_with_add_flags() {
    // (dst, src): a carry-out, a signed overflow, a zero result.
    for (dst, src) in [
        (u64::MAX, 2u64),
        (0x7fff_ffff_ffff_ffff, 1),
        (5, 0u64.wrapping_sub(5)),
        (0x1234, 0x10),
    ] {
        let state = State::new([false, false, false, false, false, true, true])
            .gpr(RAX, dst)
            .gpr(RCX, src)
            .gpr(RBX, DATA_ADDRESS)
            .memory(dst);
        let sum = dst.wrapping_add(src);
        let expected_flags = [
            sum < dst,
            (sum as u8).count_ones().is_multiple_of(2),
            (dst ^ src ^ sum) & 0x10 != 0,
            sum == 0,
            (sum as i64) < 0,
            ((dst ^ sum) & (src ^ sum)) >> 63 != 0,
            true,
        ];

        // XADD rax, rcx
        let outcome = run(&[0x48, 0x0F, 0xC1, 0xC8], "XADD", &state);
        assert_eq!(
            outcome.gpr(RAX, dst),
            sum,
            "XADD rax: sum ({dst:#x}+{src:#x})"
        );
        assert_eq!(outcome.gpr(RCX, src), dst, "XADD rcx: old destination");
        assert_eq!(
            outcome.flags(),
            expected_flags,
            "XADD flags ({dst:#x}+{src:#x})"
        );

        // XADD [rbx], rcx
        let outcome = run(&[0x48, 0x0F, 0xC1, 0x0B], "XADD", &state);
        assert_eq!(outcome.memory(DATA_ADDRESS, 8), sum, "XADD [mem]: sum");
        assert_eq!(
            outcome.gpr(RCX, src),
            dst,
            "XADD [mem]: rcx gets the old value"
        );
        assert_eq!(outcome.flags(), expected_flags, "XADD [mem] flags");
    }

    // XADD rax, rax: the destination write lands last, so RAX holds the sum.
    let state = State::new([false; 7]).gpr(RAX, 21);
    let outcome = run(&[0x48, 0x0F, 0xC1, 0xC0], "XADD", &state);
    assert_eq!(outcome.gpr(RAX, 21), 42);
}
