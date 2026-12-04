//! Observe the checked scalar, SVE and ordered memory CPA paths.
use architectura::arm64::decode::{sem_index, Farm64Decoder};
use architectura::arm64::guest::{Bindings, FEATURE_NAMES};
use architectura::arm64::{
    self, regmap, CpaLevel, CpaPolicy, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::reference::aarch64_guest::State;
use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceCompletion, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView,
    LiftCtx, MemoryOrdering, NoDecodeState, NoState, OpaqueMemoryBehavior, ResourceLimits,
};
use std::io::{self, Write};

const SCALAR: [u32; 4] = [0x9a022c20, 0xda022c20, 0x9b620c20, 0x9b628c20];
const SVE: [u32; 6] = [
    0x04e20820, 0x04e20c20, 0x04c40040, 0x04c50040, 0x44c2d860, 0x44c2d020,
];
const DATA: [(u64, u64, u64); 5] = [
    (0x20ff_ffff_ffff_fff8, 8, 0x20ff_ffff_ffff_fff8),
    (0x2000_0000_0000_0000, 1, 0x2000_0000_0000_0000),
    (0x8000_0000_0000_0000, 2, 0x2000_0000_0000_4000),
    (0x2040_0000_0000_4000, 3, 0x2080_0000_0000_4000),
    (3, -7i64 as u64, 0x2000_0000_0000_4000),
];

fn configured(cpa: CpaPolicy, vl: u16) -> ConcreteEnvironment {
    let lrcpc3 = FEATURE_NAMES
        .iter()
        .position(|name| *name == "LRCPC3")
        .unwrap();
    let mut state = State::default();
    state.cpa = Some(cpa);
    ConcreteEnvironment::new()
        .with_arm64_bindings(Bindings::configured(vl, vl, 1 | (1 << lrcpc3), 5, None).unwrap())
        .with_arm64_services(state)
}

fn bits(value: u64, width: u16) -> BitVector {
    BitVector::from_u64(value, width).unwrap()
}

fn execute(
    decode: &DecodeContext<NoDecodeState>,
    env: &mut ConcreteEnvironment,
    word: u32,
) -> (&'static str, Option<u64>) {
    let insn = Farm64Decoder
        .decode(&word.to_le_bytes(), 0, decode)
        .unwrap()
        .instruction;
    let entry = &ARM64_SEMANTICS[usize::from(sem_index(insn.instruction()).unwrap().get())];
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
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
    let report = emitter.finish_vm(lifted);
    let fault = match report
        .completion
        .unwrap_or_else(|error| panic!("{word:08x}: {error:?}"))
    {
        ReferenceCompletion::Control(_) => "-",
        ReferenceCompletion::ArchitecturalExit(exit) => {
            assert!(report.outcome.state_delta.registers.is_empty());
            assert!(report.outcome.state_delta.memory.is_empty());
            exit.kind.name
        }
        other => panic!("unexpected completion {other:?}"),
    };
    let prepared = report.outcome.events.iter().find_map(|event| match event {
        ExecutionEvent::Opaque {
            descriptor,
            outputs,
            ..
        } if descriptor.identity.name == "aarch64.rcpc.simd.prepare" => {
            outputs.first().map(BitVector::low_u64)
        }
        _ => None,
    });
    if let Some(address) = prepared {
        let load = word & 1 << 22 != 0;
        let ordering = if load {
            MemoryOrdering::AcquirePerLocation
        } else {
            MemoryOrdering::Release
        };
        let mut accesses = report
            .outcome
            .events
            .iter()
            .filter_map(|event| match event {
                ExecutionEvent::Opaque {
                    descriptor,
                    arguments,
                    ..
                } => match &descriptor.memory {
                    OpaqueMemoryBehavior::Events(events) => Some((events, arguments)),
                    _ => None,
                },
                _ => None,
            });
        let (events, arguments) = accesses.next().unwrap();
        assert!(accesses.next().is_none());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].ordering, ordering);
        assert_eq!(arguments[1].low_u64(), address);
    }
    (fault, prepared)
}

fn register_result(
    decode: &DecodeContext<NoDecodeState>,
    mut env: ConcreteEnvironment,
    form: usize,
    vl: u16,
    (a, b, c): (u64, u64, u64),
) -> (&'static str, u64, u64, u64, u64) {
    if let Some(word) = SCALAR.get(form) {
        for (reg, value) in [0x9999, a, b, c].into_iter().enumerate() {
            env.set_register(regmap::gpr(reg as u32, 64), bits(value, 64))
                .unwrap();
        }
        let (fault, _) = execute(decode, &mut env, *word);
        let value = env.read_register(regmap::gpr(0, 64)).unwrap().low_u64();
        return (fault, value, 0, 0, 0);
    }

    let form = form - SCALAR.len();
    for (reg, value) in [if form == 5 { c } else { a }, a, b, c]
        .into_iter()
        .enumerate()
    {
        env.set_register(
            regmap::scalable_vector(reg as u32),
            BitVector::from_limbs(2048, &[value; 32]).unwrap(),
        )
        .unwrap();
    }
    let predicate = architectura_core::RegisterDesc::physical(regmap::PRED_BASE, regmap::ARCH, 256);
    env.set_register(predicate, bits(1, 256)).unwrap();
    env.set_register(regmap::REG_STREAMING, bits(0, 1)).unwrap();
    let (fault, _) = execute(decode, &mut env, SVE[form]);
    let value = env.read_register(regmap::scalable_vector(0)).unwrap();
    let limbs = value.limbs();
    let active = usize::from(vl / 64);
    let upper = limbs[active..]
        .iter()
        .copied()
        .fold(0, |acc, limb| acc | limb);
    (fault, limbs[0], limbs[1], limbs[active - 1], upper)
}

fn decoding(features: impl IntoIterator<Item = DecodeFeature>) -> DecodeContext<NoDecodeState> {
    let enabled = EnabledFeatures::try_from_iter(features, &ResourceLimits::STANDARD).unwrap();
    DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        enabled,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}

fn main() -> io::Result<()> {
    let decode = decoding((0..ARM64_MANIFEST.extensions.len()).map(|n| DecodeFeature(n as u16)));
    let mut out = io::BufWriter::new(io::stdout().lock());
    for isar in 0..16 {
        let level = CpaLevel::from_isar3(isar);
        if let Some(level) = level {
            let profile = decoding(level.decode_feature());
            for (form, word) in SCALAR.into_iter().chain(SVE).enumerate() {
                let admitted = Farm64Decoder
                    .decode(&word.to_le_bytes(), 0, &profile)
                    .is_ok();
                writeln!(out, "decode,{isar},{form},{}", u8::from(admitted))?;
            }
        }
        for sctlr2 in 0..16 {
            for flags in 0..4 {
                let cpa = level.map(|level| {
                    CpaPolicy::from_sctlr2(level, sctlr2 << 9, flags & 1 != 0, flags & 2 != 0)
                });
                let controls = cpa.map_or(-1, |cpa| i32::from(cpa.controls()));
                writeln!(out, "controls,{isar},{sctlr2},{flags},{controls}")?;
                let Some(cpa) = cpa else { continue };
                if flags == 0 && sctlr2 & 10 == 0 {
                    for (data, input) in DATA.into_iter().enumerate() {
                        for form in 0..SCALAR.len() + SVE.len() {
                            let lengths: &[u16] = if form >= SCALAR.len() {
                                &[128, 256, 2048]
                            } else {
                                &[128]
                            };
                            for &vl in lengths {
                                let (fault, lo, hi, last, upper) =
                                    register_result(&decode, configured(cpa, vl), form, vl, input);
                                writeln!(out, "register,{isar},{sctlr2},{data},{form},{vl},{fault},{lo:016x},{hi:016x},{last:016x},{upper:016x}")?;
                            }
                        }
                    }
                }
                for (base, offset) in [
                    (0x20ff_ffff_ffff_ffffu64, 1i64),
                    (0x2000_0000_0000_0000, -1),
                    (0x2040_0000_0000_4000, 0),
                    (0x2000_0000_0000_4000, 8),
                ] {
                    let unchecked = base.wrapping_add_signed(offset);
                    let checked = CpaPolicy::from_sctlr2(CpaLevel::Cpa2, 1 << 9, false, false)
                        .address_add(base, offset as u64);
                    for load in [false, true] {
                        let mut env = configured(cpa, 128);
                        env.set_register(regmap::gpr(1, 64), bits(base, 64))
                            .unwrap();
                        // The flat oracle maps both address candidates, so
                        // its trace records the logical address explicitly.
                        for address in [unchecked, checked] {
                            env.initialize_memory_bytes(
                                AddrSpace::Data,
                                &bits(address, 64),
                                &[0x5a],
                            )
                            .unwrap();
                        }
                        env.set_register(
                            regmap::scalable_vector(0),
                            BitVector::zero(2048).unwrap(),
                        )
                        .unwrap();
                        env.set_register(regmap::REG_STREAMING, bits(0, 1)).unwrap();
                        let q0 = architectura_core::RegisterDesc::physical(
                            regmap::VEC_BASE,
                            regmap::ARCH,
                            128,
                        );
                        env.set_register(q0, bits(0x5a, 128)).unwrap();
                        let v0 = architectura_core::RegisterDesc::physical(
                            regmap::VEC_BASE,
                            regmap::ARCH,
                            8,
                        );
                        env.set_register(v0, bits(0x5a, 8)).unwrap();
                        let word =
                            0x1d000820 | (u32::from(load) << 22) | ((offset as u32 & 511) << 12);
                        let (fault, address) = execute(&decode, &mut env, word);
                        assert_eq!(fault, "-");
                        writeln!(
                            out,
                            "address,{isar},{sctlr2},{flags},{base:016x},{offset},{},{:016x}",
                            u8::from(load),
                            address.unwrap()
                        )?;
                    }
                }
            }
        }
    }
    out.flush()
}
