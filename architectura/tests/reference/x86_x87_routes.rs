//! Golden-trace differential of every x87 arithmetic, compare, load, store and
//! control route (`architectura/semantics/x86/x87_exact.asem`) through the
//! reference interpreter.
//!
//! The traces were first recorded from the hand-written exact provider the
//! routes replaced (`x87_exact.rs` with its soft-float `x87_float.rs`), then
//! re-recorded from the routes where they deliberately diverge from it:
//! FSTCW/FSTSW/FLDCW/FCLEX (and their no-wait forms) and FFREE(P) keep
//! C0..C3 (FFREE clears C1) instead of drawing the SDM's "undefined" bits as
//! unspecified choices; FPREM/FPREM1 keep C0/C3 when no remainder is computed
//! (NaN, unsupported, stack fault) instead of publishing quotient bits of
//! the non-finite division; FXAM classifies an empty ST(0) as empty whatever
//! stale denormal it holds; and FLD m32fp/m64fp of a denormal that also
//! overflows the stack reports only IE/SF, not DE (SDM Vol. 1 §4.9.2
//! priority). Any other mismatch is a behaviour change of the routes.
//!
//! Every x87 iced `Code` the default decoder (or its Cyrix / old-FPU
//! personality) maps to an x87 row is one representative per execution mode
//! (64-bit, 32-bit protected, 16-bit real under the flat model). Each case
//! derives, from a fixed seed, a random instruction realization (the ST(i)
//! index; for memory forms the addressing shape, segment override and address
//! size) and a random machine: register stack values drawn from every
//! extended class (zero, infinity, QNaN/SNaN/indefinite, denormal,
//! pseudo-denormal, unnormal, pseudo-infinity/NaN, exponent-range edges,
//! integers), TOP and the tag word (with empty and inconsistent tags), every
//! FCW precision/rounding control and mask combination, FSW with and without a
//! pending unmasked exception, EFLAGS, memory operands of the instruction's
//! format, the FPU pointer registers and segment selectors, and every
//! implementation-defined choice (8900-8907) and unspecified value.
//!
//! The observable outcome is the completion (fall-through or the delivered
//! fault), every register cell the route wrote with its final value, and the
//! memory around the operand. Each case's outcome is hashed; the golden file
//! keeps one hash per case so a mismatch names the case.
//!
//! `X87_ROUTE_CASES` overrides the number of cases per representative (the
//! golden file pins the first 24); `X87_ROUTE_GOLDEN_WRITE=1` rewrites the
//! file from the current routes.

use std::collections::BTreeMap;

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura::x86::decode::{sem_index, IcedX86DecoderWithOptions};
use architectura::x86::x87_policy::FSTPNCE_CHECKS_STACK_UNDERFLOW_KEY;
use architectura::x86::{profile_of, regmap, LONG64, PROT32, REAL16, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, AddrSpace, BinaryMode, ChoiceContext, ChoiceSpec, CpuMode, DecodeContext,
    DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx, MemoryAccessRequest, NoDecodeState,
    NoState, RegisterDesc, RegisterId, RegisterWritePolicy, ResourceLimits,
};
use iced_x86::{
    Code, DecoderOptions, Encoder, Instruction, MemoryOperand, OpCodeOperandKind, Register,
};

/// The rows the routes own.
const ROWS: &[&str] = &[
    "FADD", "FIADD", "FADDP", "FSUB", "FISUB", "FSUBP", "FSUBR", "FISUBR", "FSUBRP", "FMUL",
    "FIMUL", "FMULP", "FDIV", "FIDIV", "FDIVP", "FDIVR", "FIDIVR", "FDIVRP", "FSQRT", "FABS",
    "FCHS", "FRNDINT", "FRICHOP", "FRINEAR", "FRINT2", "FSCALE", "FXTRACT", "FPREM", "FPREM1",
    "FLD", "FILD", "FBLD", "FLDZ", "FLD1", "FLDPI", "FLDL2T", "FLDL2E", "FLDLG2", "FLDLN2", "FST",
    "FSTP", "FSTPNCE", "FIST", "FISTP", "FISTTP", "FBSTP", "FXCH", "FCMOVB", "FCMOVE", "FCMOVBE",
    "FCMOVU", "FCMOVNB", "FCMOVNE", "FCMOVNBE", "FCMOVNU", "FCOM", "FICOM", "FCOMP", "FICOMP",
    "FCOMPP", "FUCOM", "FUCOMP", "FUCOMPP", "FCOMI", "FCOMIP", "FUCOMI", "FUCOMIP", "FTST",
    "FTSTP", "FXAM", "FLDCW", "FINIT", "FNINIT", "FCLEX", "FNCLEX", "FSTSW", "FNSTSW", "FSTCW",
    "FNSTCW", "FINCSTP", "FDECSTP", "FNOP", "FFREE", "FFREEP", "FENI", "FDISI", "FSETPM", "FNENI",
    "FNDISI", "FNSETPM", "FRSTPM", "FSTDW", "FNSTDW", "FSTSG", "FNSTSG", "WAIT",
];

/// The choice keys of the routes (`architectura::x86::x87_policy`).
const FOP_COMPATIBILITY_KEY: u64 = 8900;
const FDP_EXCEPTION_ONLY_KEY: u64 = 8901;
const FCS_FDS_DEPRECATED_KEY: u64 = 8902;
const RESERVED_PRECISION_KEY: u64 = 8903;
const FCOMI_C1_PRESERVED_KEY: u64 = 8904;
const PARTIAL_REMAINDER_KEY: u64 = 8905;
const LEGACY_CONTROL_POINTER_KEY: u64 = 8906;
const SIGNATURE_WORD_KEY: u64 = 8907;

const DATA: u64 = 0x2000;
const WINDOW: u64 = 32;
const PINNED_CASES: usize = 24;
const GOLDEN: &str = "tests/reference/data/x87_route_golden.txt";

// ───────────────────────────── randomness ─────────────────────────────

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, numerator: u64, denominator: u64) -> bool {
        self.below(denominator) < numerator
    }
    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u64) as usize]
    }
}

fn fnv(seed: u64, bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// A biased exponent around `center`.
fn near(rng: &mut Rng, center: i64, spread: u64) -> u128 {
    let delta = rng.below(2 * spread + 1) as i64 - spread as i64;
    (center + delta).clamp(1, 0x7ffe) as u128
}

/// An 80-bit extended value from every class the x87 distinguishes.
fn ext80(rng: &mut Rng) -> u128 {
    let sign = u128::from(rng.next() & 1) << 79;
    let j = 1u64 << 63;
    let (exponent, significand): (u128, u64) = match rng.below(20) {
        0 => (0, 0),
        1 => (0x7fff, j),
        2 => (0x7fff, j | (1 << 62) | (rng.next() >> 2)),
        3 => (0x7fff, j | (1 << 62)),
        4 => (0x7fff, j | ((rng.next() >> 2) | 1)),
        5 => (0, (rng.next() >> 1) | 1),
        6 => (0, (rng.next() >> rng.below(63)) & !j | 1),
        7 => (0, j | rng.next()),
        8 => (1 + u128::from(rng.below(0x7ffe)), rng.next() >> 1),
        9 => (0x7fff, rng.next() >> 1),
        10 => {
            // Integers: few significant bits.
            let bits = 1 + rng.below(66) as u32;
            let low = if bits >= 64 {
                rng.next()
            } else {
                rng.next() << (64 - bits)
            };
            (near(rng, 16383 + 32, 40), j | low)
        }
        11 => (
            u128::from(rng.pick(&[1u64, 2, 3, 0x7ffc, 0x7ffd, 0x7ffe])),
            j | rng.next(),
        ),
        12 => {
            // Single/double range edges (FST m32/m64 over/underflow).
            let center = rng.pick(&[
                16383 - 126,
                16383 - 149,
                16383 + 127,
                16383 - 1022,
                16383 - 1074,
                16383 + 1023,
            ]);
            (near(rng, center, 4), j | rng.next())
        }
        13 => {
            // Significands one ulp from a rounding boundary.
            let pattern = rng.pick(&[
                0xffff_ffff_ffff_ffffu64,
                0xffff_ff80_0000_0000,
                0xffff_ffff_ffff_f800,
                0x8000_0000_0000_0001,
                0x8000_0080_0000_0000,
                0x8000_0000_0000_0400,
            ]);
            (near(rng, 16383, 70), pattern)
        }
        14 => (near(rng, 16383, 2), j | (rng.next() >> 40)),
        15 => (near(rng, 16383 + 62, 4), j | rng.next()),
        _ => (1 + u128::from(rng.below(0x7ffe)), j | rng.next()),
    };
    sign | (exponent << 64) | u128::from(significand)
}

fn ieee(rng: &mut Rng, exp_bits: u32, frac_bits: u32) -> u64 {
    let max = (1u64 << exp_bits) - 1;
    let frac_mask = (1u64 << frac_bits) - 1;
    let sign = (rng.next() & 1) << (exp_bits + frac_bits);
    let (exponent, fraction) = match rng.below(10) {
        0 => (0, 0),
        1 => (max, 0),
        2 => (max, (1 << (frac_bits - 1)) | (rng.next() & frac_mask)),
        3 => (max, ((rng.next() & frac_mask) >> 1) | 1),
        4 => (0, (rng.next() & frac_mask) | 1),
        5 => (rng.pick(&[1, 2, max - 1, max - 2]), rng.next() & frac_mask),
        6 => (
            (max >> 1) + rng.below(64) - 32,
            rng.next() & frac_mask & !0xff,
        ),
        _ => (1 + rng.below(max - 1), rng.next() & frac_mask),
    };
    sign | (exponent << frac_bits) | (fraction & frac_mask)
}

fn integer(rng: &mut Rng, bits: u32) -> u64 {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    };
    let min = 1u64 << (bits - 1);
    let value = match rng.below(8) {
        0 => 0,
        1 => 1,
        2 => mask,
        3 => min,
        4 => min - 1,
        5 => rng.below(1000),
        6 => (rng.below(1000)).wrapping_neg(),
        _ => rng.next(),
    };
    value & mask
}

fn bcd(rng: &mut Rng) -> u128 {
    let mut value = 0u128;
    let invalid = rng.chance(1, 6);
    for digit in 0..18 {
        let d = if invalid && rng.chance(1, 4) {
            10 + rng.below(6)
        } else if rng.chance(1, 3) {
            0
        } else {
            rng.below(10)
        };
        value |= u128::from(d) << (4 * digit);
    }
    let sign = if rng.chance(1, 4) {
        rng.below(256) as u128
    } else {
        u128::from(rng.pick(&[0u8, 0x80]))
    };
    value | (sign << 72)
}

fn tag_of(value: u128) -> u16 {
    let exponent = (value >> 64) & 0x7fff;
    let significand = value as u64;
    if exponent == 0 && significand == 0 {
        1
    } else if exponent == 0 || exponent == 0x7fff || significand >> 63 == 0 {
        2
    } else {
        0
    }
}

// ───────────────────────────── representatives ─────────────────────────────

#[derive(Clone, Copy)]
struct Rep {
    code: Code,
    mode: CpuMode,
    options: u32,
}

fn mode_bits(mode: CpuMode) -> u32 {
    if mode == LONG64 {
        64
    } else if mode == PROT32 {
        32
    } else {
        16
    }
}

fn decode_context(mode: CpuMode) -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        mode,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| DecodeFeature(id as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

/// The register-addressing shape of one memory realization.
#[derive(Clone, Copy)]
struct Addressing {
    base: Register,
    index: Register,
    scale: u32,
    displacement: i64,
    segment: Register,
}

fn addressing(rng: &mut Rng, mode: CpuMode) -> Addressing {
    let segment = rng.pick(&[
        Register::None,
        Register::None,
        Register::ES,
        Register::CS,
        Register::SS,
        Register::DS,
        Register::FS,
        Register::GS,
    ]);
    let plain = |base| Addressing {
        base,
        index: Register::None,
        scale: 1,
        displacement: 0,
        segment,
    };
    let indexed = |base, index, scale, displacement| Addressing {
        base,
        index,
        scale,
        displacement,
        segment,
    };
    match (mode_bits(mode), rng.below(4)) {
        (64, 0) => plain(Register::RSI),
        (64, 1) => indexed(Register::RSI, Register::RDI, 4, 0x30),
        (64, 2) => plain(Register::RIP),
        (64, _) => indexed(Register::ESI, Register::None, 1, -0x10),
        (32, 0) => plain(Register::ESI),
        (32, 1) => indexed(Register::ESI, Register::EDI, 2, 0x1234),
        (32, 2) => indexed(Register::BP, Register::DI, 1, 0x10),
        (32, _) => plain(Register::SI),
        (_, 0) => plain(Register::SI),
        (_, 1) => indexed(Register::BP, Register::SI, 1, -0x8),
        (_, 2) => indexed(Register::ESI, Register::EDI, 8, 0x40),
        (_, _) => indexed(Register::BX, Register::None, 1, 0x7f),
    }
}

/// One encoded realization of an iced form.
#[derive(Clone)]
struct Realized {
    bytes: Vec<u8>,
    instruction: Instruction,
}

/// Encode one realization of `code` at `ip`, or `None` when the form takes
/// operands this harness does not realize.
fn encode(code: Code, mode: CpuMode, ip: u64, sti: u32, memory: Addressing) -> Option<Realized> {
    let info = code.op_code();
    let mut operands = Vec::new();
    for i in 0..info.op_count() {
        operands.push(match info.op_kind(i) {
            OpCodeOperandKind::st0 => Some(Register::ST0),
            OpCodeOperandKind::sti_opcode => {
                Some(Register::try_from(Register::ST0 as usize + sti as usize).ok()?)
            }
            OpCodeOperandKind::ax => Some(Register::AX),
            OpCodeOperandKind::mem => None,
            _ => return None,
        });
    }
    let memory_operand = || {
        let displacement = if memory.base == Register::RIP {
            DATA as i64
        } else {
            memory.displacement
        };
        let size = if memory.base == Register::RIP || displacement == 0 {
            if displacement == 0 {
                0
            } else {
                8
            }
        } else if (-128..128).contains(&displacement) {
            1
        } else {
            mode_bits(mode).min(32) / 8
        };
        MemoryOperand::new(
            memory.base,
            memory.index,
            memory.scale,
            displacement,
            size,
            false,
            memory.segment,
        )
    };
    let instruction = match operands.as_slice() {
        [] => Instruction::with(code),
        [Some(a)] => Instruction::with1(code, *a).ok()?,
        [None] => Instruction::with1(code, memory_operand()).ok()?,
        [Some(a), Some(b)] => Instruction::with2(code, *a, *b).ok()?,
        _ => return None,
    };
    let mut encoder = Encoder::new(mode_bits(mode));
    encoder.encode(&instruction, ip).ok()?;
    Some(Realized {
        bytes: encoder.take_buffer(),
        instruction,
    })
}

const PERSONALITIES: [u32; 3] = [
    DecoderOptions::NONE,
    DecoderOptions::CYRIX,
    DecoderOptions::OLD_FPU,
];

/// The personality marker of forms no iced decoder produces from bytes: the
/// waiting `9B`-prefixed FINIT/FCLEX/FSTSW/FSTCW and the legacy waiting
/// controls. Their rows are reached from an iced `Instruction` built directly
/// (with its encoding attached), as a consumer that assembles code does.
const CONSTRUCTED: u32 = u32::MAX;

fn decode(rep: &Rep, realized: &Realized, ip: u64) -> Option<architectura::x86::decode::IcedInsn> {
    let bytes = &realized.bytes;
    if rep.options == CONSTRUCTED {
        let mut instruction = realized.instruction;
        instruction.set_len(bytes.len());
        instruction.set_ip(ip);
        instruction.set_next_ip(ip.wrapping_add(bytes.len() as u64));
        instruction.set_code_size(match mode_bits(rep.mode) {
            64 => iced_x86::CodeSize::Code64,
            32 => iced_x86::CodeSize::Code32,
            _ => iced_x86::CodeSize::Code16,
        });
        return architectura::x86::decode::IcedInsn::try_from(instruction)
            .ok()
            .map(|insn| insn.with_encoding(bytes));
    }
    let outcome = IcedX86DecoderWithOptions(rep.options)
        .decode(bytes, ip, &decode_context(rep.mode))
        .ok()?;
    let insn = outcome.instruction;
    (insn.instruction().code() == rep.code && insn.instruction().len() == bytes.len())
        .then_some(insn)
}

fn row_of(insn: &architectura::x86::decode::IcedInsn) -> Option<&'static str> {
    let entry = lookup(X86_SEMANTICS, sem_index(insn.instruction())?)?;
    ROWS.contains(&entry.mnemonic).then_some(entry.mnemonic)
}

fn representatives() -> Vec<Rep> {
    let mut reps = Vec::new();
    for mode in [LONG64, PROT32, REAL16] {
        for code in Code::values() {
            let ip = 0x1000;
            let mut rng = Rng::new(1);
            let Some(realized) = encode(code, mode, ip, 1, addressing(&mut rng, mode)) else {
                continue;
            };
            for options in PERSONALITIES.into_iter().chain([CONSTRUCTED]) {
                let rep = Rep {
                    code,
                    mode,
                    options,
                };
                if decode(&rep, &realized, ip)
                    .and_then(|insn| row_of(&insn))
                    .is_some()
                {
                    reps.push(rep);
                    break;
                }
            }
        }
    }
    reps
}

// ───────────────────────────── cases ─────────────────────────────

struct Case {
    rep: Rep,
    realized: Realized,
    ip: u64,
    memory: Addressing,
    seed: u64,
    st: [u128; 8],
    fcw: u16,
    fsw: u16,
    ftw: u16,
    top: u8,
    flags: [bool; 6],
    window: [u8; WINDOW as usize],
    selectors: [u16; 6],
    fip: u64,
    fdp: u64,
    fop: u16,
    fcs: u16,
    fds: u16,
    pointer_bits: u8,
    known_bits: u8,
    rax: u64,
}

const FLAG_CIDS: [u32; 6] = [
    regmap::CF,
    regmap::PF,
    regmap::AF,
    regmap::ZF,
    regmap::SF,
    regmap::OF,
];

fn case(rep: &Rep, n: usize) -> Option<Case> {
    let seed = fnv(
        n as u64,
        format!("{:?}/{}", rep.code, mode_bits(rep.mode)).as_bytes(),
    );
    let mut rng = Rng::new(seed);
    let random = rng.next();
    let ip = match mode_bits(rep.mode) {
        64 => rng.pick(&[
            0x1000,
            0x7fff_ffff_f000,
            0xffff_8000_0000_1000,
            random & !0xf,
        ]),
        32 => rng.pick(&[0x1000, 0xffff_f000, random & 0xffff_fff0]),
        _ => rng.pick(&[0x1000, 0xfff0, random & 0xfff0]),
    };
    let sti = rng.below(8) as u32;
    let mut memory = addressing(&mut rng, rep.mode);
    // A RIP-relative operand out of reach of `ip` falls back to `[base]`.
    let realized = match encode(rep.code, rep.mode, ip, sti, memory) {
        Some(realized) if decode(rep, &realized, ip).is_some() => realized,
        _ => {
            memory = Addressing {
                base: match mode_bits(rep.mode) {
                    64 => Register::RSI,
                    32 => Register::ESI,
                    _ => Register::SI,
                },
                index: Register::None,
                scale: 1,
                displacement: 0,
                segment: Register::None,
            };
            encode(rep.code, rep.mode, ip, sti, memory)?
        }
    };
    decode(rep, &realized, ip)?;

    let top = rng.below(8) as u8;
    let mut st = [0u128; 8];
    let mut ftw = 0u16;
    let empty_bias = rng.pick(&[0u64, 1, 2, 4]);
    for (p, slot) in st.iter_mut().enumerate() {
        *slot = ext80(&mut rng);
        let tag = if rng.chance(empty_bias, 8) {
            3
        } else if rng.chance(1, 10) {
            rng.below(3) as u16
        } else {
            tag_of(*slot)
        };
        ftw |= tag << (2 * p);
    }
    let mut fcw = rng.next() as u16;
    if rng.chance(1, 2) {
        fcw |= 0x3f;
    }
    let mut fsw = rng.next() as u16;
    if rng.chance(1, 2) {
        fsw &= !0x3f;
    }
    let flags = core::array::from_fn(|_| rng.chance(1, 2));
    let mut window = [0u8; WINDOW as usize];
    for byte in &mut window {
        *byte = rng.next() as u8;
    }
    let mnemonic = {
        let insn = decode(rep, &realized, ip)?;
        row_of(&insn)?
    };
    let size = rep.code.op_code().op_kind(0);
    let _ = size;
    let memory_bits = {
        let insn = decode(rep, &realized, ip)?;
        match insn.operand(0) {
            architectura_core::OperandView::Memory(m) => Some(m.size_bits),
            _ => None,
        }
    };
    let value: Option<(u128, usize)> = match (mnemonic, memory_bits) {
        (_, None) => None,
        ("FBLD" | "FBSTP", Some(80)) => Some((bcd(&mut rng), 10)),
        ("FLDCW", _) => Some((u128::from(rng.next() as u16), 2)),
        (m, Some(bits)) if m.starts_with("FI") => Some((
            u128::from(integer(&mut rng, u32::from(bits))),
            usize::from(bits / 8),
        )),
        (_, Some(32)) => Some((u128::from(ieee(&mut rng, 8, 23)), 4)),
        (_, Some(64)) => Some((u128::from(ieee(&mut rng, 11, 52)), 8)),
        (_, Some(80)) => Some((ext80(&mut rng), 10)),
        (_, Some(bits)) => Some((u128::from(rng.next()), usize::from(bits / 8))),
    };
    if let Some((value, len)) = value {
        window[..len].copy_from_slice(&value.to_le_bytes()[..len]);
    }
    let selectors = core::array::from_fn(|_| rng.next() as u16);
    Some(Case {
        rep: *rep,
        realized,
        ip,
        memory,
        seed,
        st,
        fcw,
        fsw,
        ftw,
        top,
        flags,
        window,
        selectors,
        fip: rng.next(),
        fdp: rng.next(),
        fop: rng.next() as u16 & 0x7ff,
        fcs: rng.next() as u16,
        fds: rng.next() as u16,
        pointer_bits: rng.pick(&[32, 48, 64]),
        known_bits: rng.pick(&[16, 32, 48, 64]),
        rax: rng.next(),
    })
}

// ───────────────────────────── execution ─────────────────────────────

/// A concrete environment that binds every choice from the case seed and
/// records every register write.
struct Recording {
    inner: ConcreteEnvironment,
    seed: u64,
    ordinal: u64,
    writes: BTreeMap<(RegisterId, u16), BitVector>,
}

impl RegisterEnvironment for Recording {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.inner.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.writes
            .insert((register.id, register.bits), value.clone());
        self.inner.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for Recording {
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
    fn probe_store_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<(), EnvironmentError> {
        self.inner.probe_store_memory(address, request)
    }
}

impl ChoiceEnvironment for Recording {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let bits = spec.request.bits;
        let value = match spec.request.correlation.map(|key| key.0) {
            Some(key) => {
                let mut rng = Rng::new(self.seed ^ key.wrapping_mul(0x2545_f491_4f6c_dd1d));
                match key {
                    RESERVED_PRECISION_KEY => u128::from(rng.pick(&[0u64, 2, 3])),
                    // The pinned FSTPNCE trace uses the checked FSTP alias.
                    FSTPNCE_CHECKS_STACK_UNDERFLOW_KEY => 1,
                    FOP_COMPATIBILITY_KEY
                    | FDP_EXCEPTION_ONLY_KEY
                    | FCS_FDS_DEPRECATED_KEY
                    | FCOMI_C1_PRESERVED_KEY
                    | LEGACY_CONTROL_POINTER_KEY
                    | PARTIAL_REMAINDER_KEY
                    | SIGNATURE_WORD_KEY => u128::from(rng.next()),
                    other => panic!("unexpected choice key {other}"),
                }
            }
            None => {
                self.ordinal += 1;
                let mut rng = Rng::new(self.seed ^ self.ordinal.wrapping_mul(0x9e37));
                u128::from(rng.next()) | (u128::from(rng.next()) << 64)
            }
        };
        let mask = if bits >= 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        };
        Ok(BitVector::from_u128(value & mask, bits).unwrap())
    }
}

impl OpaqueEnvironment for Recording {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.inner.invoke_opaque(invocation)
    }
}

impl FloatingPointEnvironment for Recording {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.inner.evaluate_fp(request)
    }
}

fn bv(value: u128, bits: u16) -> BitVector {
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    BitVector::from_u128(value & mask, bits).unwrap()
}

fn physical(cid: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(cid, regmap::ARCH, bits)
}

/// The machine of `case` as a concrete environment.
fn environment(case: &Case) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new();
    for bits in [16u16, 32, 64] {
        env.initialize_memory_bytes(
            AddrSpace::Data,
            &bv(u128::from(DATA - WINDOW), bits),
            &[0x5a; WINDOW as usize],
        )
        .unwrap();
        env.initialize_memory_bytes(AddrSpace::Data, &bv(u128::from(DATA), bits), &case.window)
            .unwrap();
    }
    let mut set = |register: RegisterDesc, value: u128| {
        env.set_register(register, bv(value, register.bits))
            .unwrap();
    };
    // The x87 unit is available (CR0.EM/TS clear) and reports native #MF
    // (CR0.NE set); real-address mode leaves protection and paging off.
    let cr0 = if case.rep.mode == REAL16 {
        0x30
    } else {
        0x8005_0033
    };
    set(regmap::system(regmap::CR_BASE, 64), cr0);
    for (p, &value) in case.st.iter().enumerate() {
        set(physical(regmap::ST_BASE + p as u32, 80), value);
    }
    set(physical(regmap::FPCW, 16), u128::from(case.fcw));
    set(physical(regmap::FPSW, 16), u128::from(case.fsw));
    set(physical(regmap::FPTW, 16), u128::from(case.ftw));
    set(physical(regmap::X87_TOP, 3), u128::from(case.top));
    set(regmap::system(regmap::FPU_IP, 64), u128::from(case.fip));
    set(regmap::system(regmap::FPU_DP, 64), u128::from(case.fdp));
    set(regmap::system(regmap::FPU_OP, 16), u128::from(case.fop));
    set(regmap::system(regmap::FPU_CS, 16), u128::from(case.fcs));
    set(regmap::system(regmap::FPU_DS, 16), u128::from(case.fds));
    set(
        regmap::system(regmap::FPU_POINTER_BITS, 8),
        u128::from(case.pointer_bits),
    );
    set(
        regmap::system(regmap::FPU_POINTER_KNOWN_BITS, 8),
        u128::from(case.known_bits),
    );
    for (n, &selector) in case.selectors.iter().enumerate() {
        set(
            regmap::system(regmap::SEG_BASE + n as u32, 16),
            u128::from(selector),
        );
        set(regmap::system(regmap::SEG_BASE + n as u32, 32), 0);
        set(regmap::system(regmap::SEG_BASE + n as u32, 64), 0);
    }
    for base in [regmap::FS_BASE, regmap::GS_BASE] {
        set(regmap::system(base, 32), 0);
        set(regmap::system(base, 64), 0);
    }
    for (flag, cid) in case.flags.iter().zip(FLAG_CIDS) {
        set(regmap::flag(cid), u128::from(*flag));
    }
    // Address registers: base + index * scale + displacement = DATA.
    let m = case.memory;
    let index_value: u64 = 0x10;
    let base_value = if m.base == Register::RIP {
        0
    } else {
        let index_part = if m.index == Register::None {
            0
        } else {
            index_value * u64::from(m.scale)
        };
        DATA.wrapping_sub(index_part)
            .wrapping_sub(m.displacement as u64)
    };
    let full = |r: Register| r.full_register();
    for cid in [
        regmap::RAX,
        regmap::RBX,
        regmap::RBP,
        regmap::RSI,
        regmap::RDI,
    ] {
        let value = match cid {
            regmap::RAX => case.rax,
            _ if m.base != Register::None
                && m.base != Register::RIP
                && regmap_gpr(full(m.base)) == Some(cid) =>
            {
                base_value
            }
            _ if m.index != Register::None && regmap_gpr(full(m.index)) == Some(cid) => index_value,
            _ => 0x0bad_0000,
        };
        for bits in [16u16, 32, 64] {
            set(regmap::gpr(cid, bits), u128::from(value));
        }
    }
    env
}

fn regmap_gpr(register: Register) -> Option<u32> {
    Some(match register {
        Register::RAX => regmap::RAX,
        Register::RBX => regmap::RBX,
        Register::RBP => regmap::RBP,
        Register::RSI => regmap::RSI,
        Register::RDI => regmap::RDI,
        _ => return None,
    })
}

/// The observable outcome of one case.
#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    completion: String,
    writes: BTreeMap<(RegisterId, u16), BitVector>,
    memory: Vec<u8>,
}

impl Outcome {
    fn digest(&self) -> u32 {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(self.completion.as_bytes());
        for ((id, bits), value) in &self.writes {
            bytes.extend_from_slice(format!("{id:?}/{bits}=").as_bytes());
            for limb in value.limbs() {
                bytes.extend_from_slice(&limb.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&self.memory);
        let hash = fnv(0, &bytes);
        (hash ^ (hash >> 32)) as u32
    }
}

fn run(case: &Case) -> Outcome {
    let insn = decode(&case.rep, &case.realized, case.ip).expect("case decodes");
    let entry = lookup(X86_SEMANTICS, sem_index(insn.instruction()).unwrap()).unwrap();
    let mut env = Recording {
        inner: environment(case),
        seed: case.seed,
        ordinal: 0,
        writes: BTreeMap::new(),
    };
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut ctx = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: case.rep.mode,
            profile: profile_of(case.rep.mode).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut ctx, &insn, entry)
    };
    let execution = emitter.finish_vm(control);
    let completion = match &execution.completion {
        Ok(ReferenceCompletion::Control(_)) => "fallthrough".to_owned(),
        Ok(ReferenceCompletion::ArchitecturalExit(exit)) => format!(
            "fault {} {:?} {:?} {:?}",
            exit.kind.name, exit.kind.trigger, exit.kind.class, exit.error_code
        ),
        Ok(other) => format!("other {other:?}"),
        Err(error) => format!("error {error}"),
    };
    let memory = [16u16, 32, 64]
        .into_iter()
        .flat_map(|bits| {
            let inner = &env.inner;
            (0..2 * WINDOW).map(move |i| {
                inner
                    .memory_byte(AddrSpace::Data, &bv(u128::from(DATA - WINDOW + i), bits))
                    .unwrap()
            })
        })
        .collect();
    Outcome {
        completion,
        writes: env.writes,
        memory,
    }
}

fn rep_name(rep: &Rep) -> String {
    format!("{}:{:?}", mode_bits(rep.mode), rep.code)
}

fn case_count() -> usize {
    std::env::var("X87_ROUTE_CASES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(PINNED_CASES)
}

/// One representative's name and per-case digests.
type Trace = (String, Vec<Option<u32>>);

/// Every representative's per-case digests (`None` where the case's random
/// realization does not encode in this mode).
fn traces(cases: usize) -> (Vec<Trace>, BTreeMap<String, usize>) {
    let mut summary = BTreeMap::new();
    let traces = representatives()
        .iter()
        .map(|rep| {
            let digests = (0..cases)
                .map(|n| {
                    case(rep, n).map(|case| {
                        let outcome = run(&case);
                        let kind = outcome
                            .completion
                            .split(' ')
                            .take(2)
                            .collect::<Vec<_>>()
                            .join(" ");
                        let kind = if kind.starts_with("error") {
                            format!("{kind} {}", rep_name(rep))
                        } else {
                            kind
                        };
                        *summary.entry(kind).or_insert(0) += 1;
                        outcome.digest()
                    })
                })
                .collect();
            (rep_name(rep), digests)
        })
        .collect();
    (traces, summary)
}

fn render(traces: &[(String, Vec<Option<u32>>)]) -> String {
    let mut out = String::new();
    for (name, digests) in traces {
        out.push_str(name);
        for digest in digests {
            match digest {
                Some(digest) => out.push_str(&format!(" {digest:08x}")),
                None => out.push_str(" -"),
            }
        }
        out.push('\n');
    }
    out
}

#[test]
fn every_x87_form_is_a_representative() {
    let reps = representatives();
    let mut rows: Vec<&str> = Vec::new();
    for rep in &reps {
        let mut rng = Rng::new(1);
        let realized = encode(
            rep.code,
            rep.mode,
            0x1000,
            1,
            addressing(&mut rng, rep.mode),
        )
        .unwrap();
        let insn = decode(rep, &realized, 0x1000).unwrap();
        let row = row_of(&insn).unwrap();
        if !rows.contains(&row) {
            rows.push(row);
        }
    }
    let missing: Vec<_> = ROWS.iter().filter(|row| !rows.contains(row)).collect();
    assert!(
        missing.is_empty(),
        "rows without a representative: {missing:?}"
    );
}

/// `X87_ROUTE_DUMP="<mode>:<Code> <case>"` prints one case's machine and
/// outcome, to diagnose a golden mismatch.
#[test]
fn dump_one_case() {
    let Ok(request) = std::env::var("X87_ROUTE_DUMP") else {
        return;
    };
    let (name, n) = request.split_once(' ').expect("`<mode>:<Code> <case>`");
    let n: usize = n.parse().unwrap();
    let rep = representatives()
        .into_iter()
        .find(|rep| rep_name(rep) == name)
        .unwrap_or_else(|| panic!("no representative {name}"));
    let case = case(&rep, n).expect("case realizes");
    eprintln!(
        "bytes {:02x?} ip {:#x} st {:x?} fcw {:#06x} fsw {:#06x} ftw {:#06x} top {} flags {:?}",
        case.realized.bytes, case.ip, case.st, case.fcw, case.fsw, case.ftw, case.top, case.flags
    );
    eprintln!("window {:02x?}", case.window);
    let outcome = run(&case);
    eprintln!("completion {}", outcome.completion);
    for ((id, bits), value) in &outcome.writes {
        eprintln!("  {id:?}/{bits} = {value:?}");
    }
    eprintln!("memory {:02x?}", outcome.memory);
    eprintln!("digest {:08x}", outcome.digest());
}

#[test]
fn x87_routes_match_golden_traces() {
    let cases = case_count();
    let (traces, summary) = traces(cases);
    eprintln!("x87 route outcomes: {summary:?}");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN);
    if std::env::var_os("X87_ROUTE_GOLDEN_WRITE").is_some() {
        std::fs::write(&path, render(&traces)).unwrap();
        return;
    }
    let golden = std::fs::read_to_string(&path).expect("golden traces present");
    let expected: BTreeMap<&str, Vec<&str>> = golden
        .lines()
        .map(|line| {
            let mut fields = line.split(' ');
            let name = fields.next().unwrap();
            (name, fields.collect())
        })
        .collect();
    assert_eq!(
        expected.len(),
        traces.len(),
        "representative set changed: {:?}",
        traces
            .iter()
            .map(|(name, _)| name.as_str())
            .filter(|name| !expected.contains_key(name))
            .collect::<Vec<_>>()
    );
    let mut mismatches = Vec::new();
    for (name, digests) in &traces {
        let pinned = expected
            .get(name.as_str())
            .unwrap_or_else(|| panic!("{name} has no golden trace"));
        for (n, digest) in digests.iter().enumerate().take(pinned.len()) {
            let actual = digest.map_or("-".to_owned(), |d| format!("{d:08x}"));
            if actual != pinned[n] {
                mismatches.push(format!("{name} case {n}: {actual} != {}", pinned[n]));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} mismatching cases:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}
