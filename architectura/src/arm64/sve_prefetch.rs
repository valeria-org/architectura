//! SVE prefetch route selection. The address graphs and the guarded
//! cache-visible hints are authored in `semantics/arm64/sve_mem_prefetch.asem`;
//! no architectural data load/store is substituted for Hint_Prefetch.
use architectura_core::SemProgram;
#[cfg(feature = "arm64")]
use std::collections::HashMap;
#[cfg(feature = "arm64")]
use std::sync::{Mutex, OnceLock};
#[cfg(feature = "arm64")]
#[derive(Clone, Copy)]
struct Form {
    kind: u8,
    bits: u16,
    bytes: u16,
    narrow: bool,
    signed: bool,
}
#[cfg(feature = "arm64")]
fn form(insn: &farm64::Instruction) -> Option<Form> {
    use farm64::Code;
    use farm64::{ExtendType, Operand, SveMemMode};
    if !matches!(
        insn.code(),
        Code::SvePrfbImm
            | Code::SvePrfbSs
            | Code::SvePrfbG32
            | Code::SvePrfbG64
            | Code::SvePrfbVi
            | Code::SvePrfhImm
            | Code::SvePrfhSs
            | Code::SvePrfhG32
            | Code::SvePrfhG64
            | Code::SvePrfhVi
            | Code::SvePrfwImm
            | Code::SvePrfwSs
            | Code::SvePrfwG32
            | Code::SvePrfwG64
            | Code::SvePrfwVi
            | Code::SvePrfdImm
            | Code::SvePrfdSs
            | Code::SvePrfdG32
            | Code::SvePrfdG64
            | Code::SvePrfdVi
    ) {
        return None;
    }

    if !insn.mnemonic().name().starts_with("prf")
        || !matches!(insn.op(1),Operand::Reg {reg,..} if reg.class()==farm64::RegClass::Predicate)
    {
        return None;
    }
    let bytes = match insn.mnemonic().name() {
        "prfb" => 1,
        "prfh" => 2,
        "prfw" => 4,
        "prfd" => 8,
        _ => return None,
    };
    let (kind, bits, narrow, signed) = match insn.op(2) {
        Operand::SveMem {
            mode: SveMemMode::ScalarImmMulVl,
            ..
        } => (0, bytes * 8, false, false),
        Operand::MemExt { .. } => (1, bytes * 8, false, false),
        Operand::SveMem {
            mode: SveMemMode::ScalarVec,
            arr: Some(a),
            extend,
            ..
        } => (
            2,
            a.element_bits(),
            matches!(extend, ExtendType::Uxtw | ExtendType::Sxtw),
            extend == ExtendType::Sxtw,
        ),
        Operand::SveMem {
            mode: SveMemMode::VecImm,
            arr: Some(a),
            ..
        } => (3, a.element_bits(), false, false),
        _ => return None,
    };
    Some(Form {
        kind,
        bits,
        bytes,
        narrow,
        signed,
    })
}
#[cfg(feature = "arm64")]
pub fn element_bits(insn: &farm64::Instruction) -> Option<u16> {
    form(insn).map(|f| f.bits)
}
/// The generated route: `PRF<T>.vl` (scalar + imm MUL VL), `.ss` (scalar +
/// scalar), `.sv<bits>[.uxtw|.sxtw]` (scalar + vector) or `.vi<bits>` (vector + imm).
#[cfg(feature = "arm64")]
fn route(f: Form) -> String {
    let mnemonic = match f.bytes {
        1 => "PRFB",
        2 => "PRFH",
        4 => "PRFW",
        _ => "PRFD",
    };
    let extend = match (f.narrow, f.signed) {
        (false, _) => "",
        (true, false) => ".uxtw",
        (true, true) => ".sxtw",
    };
    match f.kind {
        0 => format!("{mnemonic}.vl"),
        1 => format!("{mnemonic}.ss"),
        2 => format!("{mnemonic}.sv{}{extend}", f.bits),
        _ => format!("{mnemonic}.vi{}", f.bits),
    }
}
#[cfg(feature = "arm64")]
pub fn program_for(insn: &farm64::Instruction) -> Option<&'static SemProgram> {
    let f = form(insn)?;
    let key = u32::from(f.kind)
        | u32::from(f.bits) << 8
        | u32::from(f.bytes) << 20
        | u32::from(f.narrow) << 28
        | u32::from(f.signed) << 29;
    static CACHE: OnceLock<Mutex<HashMap<u32, Option<&'static SemProgram>>>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap();
    *cache
        .entry(key)
        .or_insert_with(|| crate::arm64::programs::sve_mem_prefetch::program_for(&route(f)))
}
pub fn prototype_for(name: &str) -> Option<&'static SemProgram> {
    if !matches!(name, "PRFB" | "PRFH" | "PRFW" | "PRFD") {
        return None;
    }
    crate::arm64::programs::sve_mem_prefetch::program_for(&format!("{name}.vl"))
}

#[cfg(all(test, feature = "arm64"))]
mod tests {
    /// One decoded word per generated route.
    const EXEMPLARS: &[(u32, &str)] = &[
        (0x8400c000, "PRFB.ss"),
        (0x84600000, "PRFB.sv32.sxtw"),
        (0x84200000, "PRFB.sv32.uxtw"),
        (0xc4608000, "PRFB.sv64"),
        (0xc4600000, "PRFB.sv64.sxtw"),
        (0xc4200000, "PRFB.sv64.uxtw"),
        (0x8400e000, "PRFB.vi32"),
        (0xc400e000, "PRFB.vi64"),
        (0x85c00000, "PRFB.vl"),
        (0x8580c000, "PRFD.ss"),
        (0x84606000, "PRFD.sv32.sxtw"),
        (0x84206000, "PRFD.sv32.uxtw"),
        (0xc460e000, "PRFD.sv64"),
        (0xc4606000, "PRFD.sv64.sxtw"),
        (0xc4206000, "PRFD.sv64.uxtw"),
        (0x8580e000, "PRFD.vi32"),
        (0xc580e000, "PRFD.vi64"),
        (0x85c06000, "PRFD.vl"),
        (0x8480c000, "PRFH.ss"),
        (0x84602000, "PRFH.sv32.sxtw"),
        (0x84202000, "PRFH.sv32.uxtw"),
        (0xc460a000, "PRFH.sv64"),
        (0xc4602000, "PRFH.sv64.sxtw"),
        (0xc4202000, "PRFH.sv64.uxtw"),
        (0x8480e000, "PRFH.vi32"),
        (0xc480e000, "PRFH.vi64"),
        (0x85c02000, "PRFH.vl"),
        (0x8500c000, "PRFW.ss"),
        (0x84604000, "PRFW.sv32.sxtw"),
        (0x84204000, "PRFW.sv32.uxtw"),
        (0xc460c000, "PRFW.sv64"),
        (0xc4604000, "PRFW.sv64.sxtw"),
        (0xc4204000, "PRFW.sv64.uxtw"),
        (0x8500e000, "PRFW.vi32"),
        (0xc500e000, "PRFW.vi64"),
        (0x85c04000, "PRFW.vl"),
    ];
    #[test]
    fn every_route_resolves() {
        for &(word, route) in EXEMPLARS {
            let bytes = word.to_le_bytes();
            let insn = farm64::Decoder::new(&bytes, 0, farm64::DecoderOptions::NONE).decode();
            let program = super::program_for(&insn).unwrap_or_else(|| panic!("{word:#010x}"));
            let generated = crate::arm64::programs::sve_mem_prefetch::program_for(route).unwrap();
            assert!(core::ptr::eq(program, generated), "{word:#010x} {route}");
        }
        for name in ["PRFB", "PRFH", "PRFW", "PRFD"] {
            assert!(super::prototype_for(name).is_some(), "{name}");
        }
    }

    #[cfg(feature = "arm64-guest")]
    #[test]
    fn prefetch_retires_with_lane_hints_and_no_architectural_transfer() {
        use crate::arm64::{self, guest::Bindings, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
        use crate::reference::{
            BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
            ReferenceEmitterConfig,
        };
        use architectura_core::{
            BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
            NoDecodeState, NoState, ResourceLimits,
        };

        const BASE: u64 = u64::MAX - 2;
        const INDEX: u64 = 0x8000_0001;
        let limits = ResourceLimits::STANDARD;
        let features = EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|index| DecodeFeature(index as u16)),
            &limits,
        )
        .unwrap();
        let decode =
            DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
                .unwrap();
        for &(word, route) in EXEMPLARS {
            let raw =
                farm64::Decoder::new(&word.to_le_bytes(), 0, farm64::DecoderOptions::NONE).decode();
            let form = super::form(&raw).unwrap();
            let modifier = match form.kind {
                0 => 63u32 << 16, // Signed MUL VL displacement of -1.
                3 => 3 << 16,     // Unsigned displacement scaled by element bytes.
                _ => 0,
            };
            let word = word | modifier | 11; // PSTL2STRM.
            let insn = arm64::decode::Farm64Decoder
                .decode(&word.to_le_bytes(), 0x1000, &decode)
                .unwrap()
                .instruction;
            let index = arm64::decode::sem_index(insn.instruction()).unwrap();
            let entry = &ARM64_SEMANTICS[usize::from(index.get())];
            let mut env = ConcreteEnvironment::new()
                .with_arm64_bindings(Bindings::configured(128, 128, 1, 1, None).unwrap());
            let mut vector = [0; 32];
            vector[0] = INDEX;
            if form.bits == 32 {
                vector[0] |= (INDEX + 1) << 32;
            } else {
                vector[1] = INDEX + 1;
            }
            let stride = form.bits / 8;
            for (register, value) in [
                (regmap::gpr(0, 64), BitVector::from_u64(BASE, 64).unwrap()),
                (
                    regmap::predicate(0),
                    BitVector::from_limbs(256, &[1 | (1 << stride), 0, 0, 0]).unwrap(),
                ),
                (
                    regmap::scalable_vector(0),
                    BitVector::from_limbs(2048, &vector).unwrap(),
                ),
            ] {
                env.set_register(register, value).unwrap();
            }
            let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
            let lifted = arm64::lift_checked(
                &mut LiftCtx {
                    emitter: &mut emitter,
                    arch: &ARM64_MANIFEST,
                    mode: A64,
                    profile: arm64::profile_of(A64).unwrap(),
                    insn_va: insn.address(),
                    next_va: insn.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut NoState,
                },
                &insn,
                entry,
            );
            let result = emitter.finish_vm(lifted);
            assert!(
                matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
                "{route}: {:?}",
                result.completion
            );
            let mut hints = Vec::new();
            for event in result.outcome.events {
                if let ExecutionEvent::Opaque {
                    descriptor,
                    arguments,
                    effects,
                    ..
                } = event
                    && descriptor.identity.name == "aarch64.sve.prefetch.hint"
                    && arguments[0].low_u64() == 1
                {
                    assert!(effects.is_some(), "{route}: unhandled hint");
                    assert_eq!(arguments[2].low_u64(), 11, "{route}");
                    hints.push(arguments[1].low_u64());
                }
            }
            let bytes = u64::from(form.bytes);
            let expected = [0u64, 1].map(|lane| match form.kind {
                0 => BASE.wrapping_sub(16).wrapping_add(lane * bytes),
                1 => BASE.wrapping_add(BASE.wrapping_add(lane).wrapping_mul(bytes)),
                2 => {
                    let value = INDEX + lane;
                    let offset = if form.signed {
                        value as i32 as i64 as u64
                    } else {
                        value
                    };
                    BASE.wrapping_add(offset.wrapping_mul(bytes))
                }
                3 => INDEX + lane + 3 * bytes,
                _ => unreachable!(),
            });
            assert_eq!(hints, expected, "{route}");
            assert!(result.outcome.state_delta.registers.is_empty(), "{route}");
            assert!(result.outcome.state_delta.memory.is_empty(), "{route}");
            assert_eq!(result.outcome.stats.memory_reads, 0, "{route}");
            assert_eq!(result.outcome.stats.memory_writes, 0, "{route}");
        }
    }
}
