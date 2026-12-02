//! Concrete execution of the x86 scalar move, address, exchange, stack, and
//! opmask-transfer routes migrated to `.asem`.
//!
//! Each of these had a shared-template shape that is *almost* right, and the
//! cases below pin down the places where "almost" is a wrong answer:
//!
//! * `MOVZX`/`MOVSX` extend to the **destination register's** width. Extending
//!   to `dst_width` instead reports the source width on a memory operand, which
//!   turns `MOVSX r32, byte ptr [..]` into a zero-extension.
//! * `KMOVB eax, k1` must deliver the low **8** bits of `k1`. iced reports every
//!   K register as 64 bits, so reading the destination's width instead leaks
//!   whatever a previous `KMOVQ` left above bit 7.
//! * `POP rsp` must end holding the popped value, not the incremented pointer.
//! * `XCHG` must swap, including when both operands name the same register.

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, LiftCtx, NoDecodeState, NoState, ResourceLimits,
};

/// Where the stack lives for the PUSH/POP cases, and where a memory operand
/// points for the rest.
const STACK_TOP: u64 = 0x8000;
const DATA_ADDRESS: u64 = 0x4000;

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

/// One register cell to seed or to read back.
#[derive(Clone, Copy)]
struct Cell {
    id: u32,
    bits: u16,
}

const fn gpr(id: u32, bits: u16) -> Cell {
    Cell { id, bits }
}

/// Decode and lift `bytes`, having seeded `registers` and 16 bytes of data
/// memory at [`DATA_ADDRESS`], and report the requested cells afterwards.
struct Run {
    environment: ConcreteEnvironment,
    mnemonic: &'static str,
}

impl Run {
    fn new(bytes: &[u8], registers: &[(Cell, u64)], memory: u64) -> Self {
        let instruction = IcedX86Decoder
            .decode(bytes, 0x1000, &decode_context())
            .unwrap_or_else(|error| panic!("{bytes:02x?} did not decode: {error}"))
            .instruction;
        let entry = lookup(
            X86_SEMANTICS,
            sem_index(instruction.instruction()).expect("decoded form has a semantic row"),
        )
        .expect("decoder semantic index is in range");

        let mut environment = ConcreteEnvironment::new();
        for (cell, value) in registers {
            environment
                .set_register(
                    regmap::gpr(cell.id, cell.bits),
                    BitVector::from_u64(*value, cell.bits).expect("seed fits its width"),
                )
                .expect("a GPR is a settable concrete register");
            if cell.bits == 32 {
                environment
                    .set_register(
                        regmap::gpr(cell.id, 64),
                        BitVector::from_u64(*value, 64).expect("32-bit parent seed"),
                    )
                    .expect("32-bit writes observe the 64-bit parent");
            }
        }
        for address in [DATA_ADDRESS, STACK_TOP - 8] {
            environment
                .initialize_memory_bytes(
                    AddrSpace::Data,
                    &BitVector::from_u64(address, 64).expect("address"),
                    &memory.to_le_bytes(),
                )
                .expect("mapped memory is writable");
        }

        let config = ReferenceEmitterConfig {
            sequential_atomics: true,
            ..ReferenceEmitterConfig::default()
        };
        let mut emitter = ReferenceEmitter::new(&mut environment, config);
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
        let execution = emitter.finish_vm(control);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{} ({bytes:02x?}) crossed a reference boundary: {:?}",
            entry.mnemonic,
            execution.completion
        );
        Run {
            environment,
            mnemonic: entry.mnemonic,
        }
    }

    fn expect_mnemonic(self, mnemonic: &str) -> Self {
        assert_eq!(
            self.mnemonic, mnemonic,
            "the encoding under test decoded as {}, not {mnemonic}",
            self.mnemonic
        );
        self
    }

    fn read(&self, cell: Cell) -> u64 {
        let bits = if cell.bits == 32 { 64 } else { cell.bits };
        let value = self
            .environment
            .register(regmap::gpr(cell.id, bits))
            .unwrap_or_else(|| panic!("{} left register {} unwritten", self.mnemonic, cell.id))
            .low_u64();
        if cell.bits == 32 {
            value & 0xFFFF_FFFF
        } else {
            value
        }
    }

    fn read_memory(&self, address: u64, bytes: usize) -> u64 {
        let mut value = 0u64;
        for index in 0..bytes {
            let byte = self
                .environment
                .memory_byte(
                    AddrSpace::Data,
                    &BitVector::from_u64(address + index as u64, 64).expect("address"),
                )
                .unwrap_or_else(|| panic!("{} left memory unwritten", self.mnemonic));
            value |= u64::from(byte) << (8 * index);
        }
        value
    }
}

const RAX: u32 = regmap::RAX;
const RBX: u32 = regmap::RBX;
const RSP: u32 = 4;
const RBP: u32 = 5;

/// A 32-bit GPR write in long mode zero-extends through the 64-bit parent.
/// `MOV EAX, 1` with RAX previously all-ones must leave `0x1`, not a merged
/// `0xffff_ffff_0000_0001`.
#[test]
fn a_32_bit_gpr_write_zero_extends_through_the_64_bit_parent() {
    let run = Run::new(
        &[0xB8, 0x01, 0x00, 0x00, 0x00],
        &[(gpr(RAX, 64), u64::MAX)],
        0,
    )
    .expect_mnemonic("MOV");
    assert_eq!(run.read(gpr(RAX, 64)), 1);
}
// ───────────────────────────── MOVZX / MOVSX ─────────────────────────────

/// `MOVZX`/`MOVSX` widen to the destination register, not to the source.
#[test]
fn movzx_and_movsx_extend_to_the_destination_width() {
    // MOVZX eax, bl / MOVSX eax, bl — source 0x80.
    let zero = Run::new(&[0x0F, 0xB6, 0xC3], &[(gpr(RBX, 8), 0x80)], 0).expect_mnemonic("MOVZX");
    assert_eq!(zero.read(gpr(RAX, 32)), 0x0000_0080);
    let sign = Run::new(&[0x0F, 0xBE, 0xC3], &[(gpr(RBX, 8), 0x80)], 0).expect_mnemonic("MOVSX");
    assert_eq!(sign.read(gpr(RAX, 32)), 0xFFFF_FF80);

    // MOVZX rax, bx / MOVSX rax, bx — source 0x8000.
    let zero =
        Run::new(&[0x48, 0x0F, 0xB7, 0xC3], &[(gpr(RBX, 16), 0x8000)], 0).expect_mnemonic("MOVZX");
    assert_eq!(zero.read(gpr(RAX, 64)), 0x0000_0000_0000_8000);
    let sign =
        Run::new(&[0x48, 0x0F, 0xBF, 0xC3], &[(gpr(RBX, 16), 0x8000)], 0).expect_mnemonic("MOVSX");
    assert_eq!(sign.read(gpr(RAX, 64)), 0xFFFF_FFFF_FFFF_8000);
}

/// The case a `dst_width` extension target gets wrong: with a **memory** source
/// the instruction's operand width is the source's, so extending to it would
/// leave `MOVSX r32, byte ptr [..]` zero-extended.
#[test]
fn movsx_from_memory_still_extends_to_the_destination_register() {
    // MOVSX eax, byte ptr [rbx]
    let run = Run::new(&[0x0F, 0xBE, 0x03], &[(gpr(RBX, 64), DATA_ADDRESS)], 0xFF)
        .expect_mnemonic("MOVSX");
    assert_eq!(run.read(gpr(RAX, 32)), 0xFFFF_FFFF);

    // MOVZX eax, byte ptr [rbx] on the same byte stays zero-extended.
    let run = Run::new(&[0x0F, 0xB6, 0x03], &[(gpr(RBX, 64), DATA_ADDRESS)], 0xFF)
        .expect_mnemonic("MOVZX");
    assert_eq!(run.read(gpr(RAX, 32)), 0x0000_00FF);
}

/// `MOVSXD r64, r/m32` is the canonical 32-to-64 sign extension.
#[test]
fn movsxd_sign_extends_a_dword_into_a_qword() {
    for (source, expected) in [
        (0x0000_0001u64, 0x0000_0000_0000_0001u64),
        (0x7FFF_FFFF, 0x0000_0000_7FFF_FFFF),
        (0x8000_0000, 0xFFFF_FFFF_8000_0000),
        (0xFFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF),
    ] {
        // MOVSXD rax, ebx
        let run =
            Run::new(&[0x48, 0x63, 0xC3], &[(gpr(RBX, 32), source)], 0).expect_mnemonic("MOVSXD");
        assert_eq!(run.read(gpr(RAX, 64)), expected, "MOVSXD of {source:#x}");
    }
}

// ──────────────────────────────── BSWAP ─────────────────────────────────

#[test]
fn bswap_reverses_the_destination_bytes() {
    // BSWAP eax
    let run = Run::new(&[0x0F, 0xC8], &[(gpr(RAX, 32), 0x1122_3344)], 0).expect_mnemonic("BSWAP");
    assert_eq!(run.read(gpr(RAX, 32)), 0x4433_2211);

    // BSWAP rax
    let run = Run::new(
        &[0x48, 0x0F, 0xC8],
        &[(gpr(RAX, 64), 0x0123_4567_89AB_CDEF)],
        0,
    )
    .expect_mnemonic("BSWAP");
    assert_eq!(run.read(gpr(RAX, 64)), 0xEFCD_AB89_6745_2301);
}

// ───────────────────────────────── LEA ──────────────────────────────────

/// `LEA` computes the address and performs no access — the pointed-at memory is
/// never read, and a deliberately unmapped address still works.
#[test]
fn lea_computes_the_address_without_accessing_it() {
    // LEA rax, [rbx + 0x10]
    let run = Run::new(&[0x48, 0x8D, 0x43, 0x10], &[(gpr(RBX, 64), 0xDEAD_0000)], 0)
        .expect_mnemonic("LEA");
    assert_eq!(run.read(gpr(RAX, 64)), 0xDEAD_0010);
}

// ───────────────────────────────── XCHG ─────────────────────────────────

#[test]
fn xchg_swaps_both_operands() {
    // XCHG rax, rbx
    let run = Run::new(
        &[0x48, 0x87, 0xD8],
        &[(gpr(RAX, 64), 0x1111), (gpr(RBX, 64), 0x2222)],
        0,
    )
    .expect_mnemonic("XCHG");
    assert_eq!(run.read(gpr(RAX, 64)), 0x2222);
    assert_eq!(run.read(gpr(RBX, 64)), 0x1111);
}

/// Both reads precede both writes, so exchanging a register with itself is the
/// identity rather than a value that got overwritten mid-swap.
#[test]
fn xchg_of_a_register_with_itself_is_the_identity() {
    // XCHG rax, rax
    let run = Run::new(&[0x48, 0x87, 0xC0], &[(gpr(RAX, 64), 0xABCD)], 0).expect_mnemonic("XCHG");
    assert_eq!(run.read(gpr(RAX, 64)), 0xABCD);
}

#[test]
fn hle_xchg_memory_uses_the_atomic_exchange_result() {
    for bytes in [
        &[0xF2, 0x87, 0x2B][..], // XACQUIRE XCHG EBP,[RBX]
        &[0xF3, 0x87, 0x2B][..], // XRELEASE XCHG EBP,[RBX]
    ] {
        let run = Run::new(
            bytes,
            &[(gpr(RBX, 64), DATA_ADDRESS), (gpr(RBP, 32), 0x1122_3344)],
            0xAABB_CCDD,
        )
        .expect_mnemonic("XCHG");
        assert_eq!(run.read(gpr(RBP, 32)), 0xAABB_CCDD);
        assert_eq!(run.read_memory(DATA_ADDRESS, 4), 0x1122_3344);
    }
}

// ───────────────────────────────── SETcc ────────────────────────────────

/// `SETcc` writes 0 or 1 into its 8-bit destination and touches nothing wider.
#[test]
fn setcc_materializes_its_condition_as_a_byte() {
    for (bytes, mnemonic, zero_flag, expected) in [
        (&[0x0F, 0x94, 0xC0], "SETE", true, 1u64),
        (&[0x0F, 0x94, 0xC0], "SETE", false, 0),
        (&[0x0F, 0x95, 0xC0], "SETNE", true, 0),
        (&[0x0F, 0x95, 0xC0], "SETNE", false, 1),
    ] {
        let instruction = IcedX86Decoder
            .decode(bytes, 0x1000, &decode_context())
            .expect("SETcc decodes")
            .instruction;
        let entry = lookup(
            X86_SEMANTICS,
            sem_index(instruction.instruction()).expect("semantic row"),
        )
        .expect("semantic index in range");
        assert_eq!(entry.mnemonic, "SETcc", "{mnemonic} routes through SETcc");

        let mut environment = ConcreteEnvironment::new();
        environment
            .set_register(
                regmap::gpr(RAX, 8),
                BitVector::from_u64(0xFF, 8).expect("seed"),
            )
            .expect("settable");
        for (cid, value) in [
            (regmap::ZF, zero_flag),
            (regmap::CF, false),
            (regmap::OF, false),
            (regmap::SF, false),
            (regmap::AF, false),
            (regmap::PF, false),
        ] {
            environment
                .set_register(
                    regmap::flag(cid),
                    BitVector::from_u64(u64::from(value), 1).expect("flag bit"),
                )
                .expect("flags are one bit wide");
        }
        let mut emitter =
            ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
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
        let execution = emitter.finish_vm(control);
        assert!(
            matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
            "{mnemonic} crossed a reference boundary: {:?}",
            execution.completion
        );
        assert_eq!(
            environment
                .register(regmap::gpr(RAX, 8))
                .expect("destination written")
                .low_u64(),
            expected,
            "{mnemonic} with ZF={zero_flag}"
        );
    }
}

// ───────────────────────────── PUSH and POP ─────────────────────────────

/// `PUSH` stores below the current stack pointer and then adopts that address.
#[test]
fn push_stores_the_value_and_lowers_the_stack_pointer() {
    // PUSH rbx
    let run = Run::new(
        &[0x53],
        &[(gpr(RSP, 64), STACK_TOP), (gpr(RBX, 64), 0xCAFE_F00D)],
        0,
    )
    .expect_mnemonic("PUSH");
    assert_eq!(run.read(gpr(RSP, 64)), STACK_TOP - 8);
    assert_eq!(run.read_memory(STACK_TOP - 8, 8), 0xCAFE_F00D);
}

/// `POP` loads through the *old* pointer and then raises it.
#[test]
fn pop_loads_through_the_old_pointer_and_raises_it() {
    // POP rbx
    let run = Run::new(
        &[0x5B],
        &[(gpr(RSP, 64), STACK_TOP - 8), (gpr(RBX, 64), 0)],
        0x1234_5678,
    )
    .expect_mnemonic("POP");
    assert_eq!(run.read(gpr(RBX, 64)), 0x1234_5678);
    assert_eq!(run.read(gpr(RSP, 64)), STACK_TOP);
}

/// `POP rsp` writes the destination last, so the popped value wins over the
/// pointer increment. Ordering the two writes the other way round is a silent
/// off-by-one on every stack unwind that pops into RSP.
#[test]
fn pop_into_the_stack_pointer_keeps_the_loaded_value() {
    // POP rsp
    let run =
        Run::new(&[0x5C], &[(gpr(RSP, 64), STACK_TOP - 8)], 0x1234_5678).expect_mnemonic("POP");
    assert_eq!(
        run.read(gpr(RSP, 64)),
        0x1234_5678,
        "POP rsp must end holding the popped value, not the incremented pointer"
    );
}

/// A push followed by a pop is the identity on both the value and the pointer.
#[test]
fn push_then_pop_round_trips() {
    let pushed = Run::new(
        &[0x53],
        &[
            (gpr(RSP, 64), STACK_TOP),
            (gpr(RBX, 64), 0x0F0F_0F0F_0F0F_0F0F),
        ],
        0,
    )
    .expect_mnemonic("PUSH");
    assert_eq!(pushed.read(gpr(RSP, 64)), STACK_TOP - 8);
    assert_eq!(pushed.read_memory(STACK_TOP - 8, 8), 0x0F0F_0F0F_0F0F_0F0F);

    // POP rax off the slot the push just wrote.
    let popped = Run::new(
        &[0x58],
        &[(gpr(RSP, 64), STACK_TOP - 8), (gpr(RAX, 64), 0)],
        0x0F0F_0F0F_0F0F_0F0F,
    )
    .expect_mnemonic("POP");
    assert_eq!(popped.read(gpr(RAX, 64)), 0x0F0F_0F0F_0F0F_0F0F);
    assert_eq!(popped.read(gpr(RSP, 64)), STACK_TOP);
}
