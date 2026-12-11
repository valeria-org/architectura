//! Concrete, single-instruction oracle for the hardware campaign.
#[path = "vector_alias.rs"]
mod vector_alias;
use architectura::arm64::{
    self,
    apple::{self, amx, Generation},
    decode::{sem_index, Farm64Decoder, FarmInsn},
    guest::Bindings,
    regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura::core::{
    AddrSpace, BinaryMode, ChoiceContext, ChoiceKey, ChoiceKind, ChoiceScope, ChoiceSpec,
    ControlTransferKind, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    MemoryAccessRequest, MemoryEndian, NoDecodeState, NoState, RegisterDesc, RegisterWritePolicy,
    ResourceLimits, SemEntry,
};
use architectura::reference::{
    aarch64_guest::MemoryPolicy, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, ExecutionEvent, FloatingPointEnvironment, FloatingPointRequest,
    MemoryEnvironment, ObservedOpaqueResult, OpaqueEnvironment, OpaqueInvocation,
    ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig, ReferenceEnvironment,
    ReferenceExecution, RegisterEnvironment,
};
use vector_alias::VectorAliases;

const BASE: u64 = 0x8000;
const MAC16: u32 = 0x0020_11c0;
const GENLUT_INDICES_I32: u32 = 0x0020_12c0;
const GENLUT_LOOKUP_U32: u32 = 0x0020_12c1;
const FLAGS: [u32; 4] = [regmap::N, regmap::Z, regmap::C, regmap::V];

pub struct Model {
    instruction: FarmInsn,
    entry: &'static SemEntry,
    bindings: Bindings,
    memory: bool,
    prsv: Option<bool>,
    apflg: Option<bool>,
    amx_generation: Generation,
}

fn amx_generation(value: Option<&std::ffi::OsStr>) -> Result<Generation, String> {
    let Some(value) = value else {
        return Ok(Generation::M2);
    };
    match value.to_str() {
        Some("1") => Ok(Generation::M1),
        Some("2") => Ok(Generation::M2),
        Some("3") => Ok(Generation::M3),
        Some("4") => Ok(Generation::M4),
        Some("5") => Ok(Generation::M5),
        _ => Err("ARM64_HW_AMX_GENERATION must be 1, 2, 3, 4 or 5".into()),
    }
}

fn configured_flag(name: &str) -> Result<Option<bool>, String> {
    match std::env::var(name) {
        Ok(value) if value == "0" => Ok(Some(false)),
        Ok(value) if value == "1" => Ok(Some(true)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        _ => Err(format!("{name} must be 0 or 1 when set")),
    }
}

impl Model {
    pub fn new(word: u32) -> Result<Self, String> {
        Self::configured(
            word,
            configured_flag("ARM64_HW_PRSV")?,
            configured_flag("ARM64_HW_APFLG")?,
        )
    }

    fn configured(word: u32, prsv: Option<bool>, apflg: Option<bool>) -> Result<Self, String> {
        let limits = ResourceLimits::STANDARD;
        // Select fixed-width EL0 semantics. In particular, do not infer
        // privileged Apple FP/flag controls from the CPU's marketing name.
        let features = ARM64_MANIFEST
            .extensions
            .iter()
            .enumerate()
            .filter(|(_, feature)| {
                matches!(
                    feature.name,
                    "fp" | "neon" | "flagm" | "flagm2" | "apple_mul53" | "lse"
                ) || (prsv.is_some() && feature.name == "apple_prsv")
                    || (apflg.is_some() && feature.name == "apple_apflg")
                    || (matches!(word, crate::afpcr::READ | crate::afpcr::WRITE)
                        && feature.name == "apple_afp")
            })
            .map(|(index, _)| DecodeFeature(index as u16));
        let features =
            EnabledFeatures::try_from_iter(features, &limits).map_err(|e| e.to_string())?;
        let context =
            DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
                .map_err(|e| e.to_string())?;
        let instruction = Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &context)
            .map_err(|e| format!("decode {word:#010x}: {e}"))?
            .instruction;
        let index = sem_index(instruction.instruction())
            .ok_or_else(|| format!("no semantics for {word:#010x}"))?;
        let guest_features = arm64::guest::FEATURE_NAMES
            .iter()
            .enumerate()
            .filter(|(_, name)| {
                matches!(**name, "FP16" | "AdvSIMD" | "BF16" | "FHM")
                    || (crate::m5_fp_profile() && matches!(**name, "AFP" | "RPRES" | "EBF16"))
            })
            .fold(0u64, |mask, (index, _)| mask | (1 << index));
        let bindings = Bindings::configured(128, 128, guest_features, 1 << 2, None)
            .map_err(|e| format!("guest bindings: {e:?}"))?;
        Ok(Self {
            entry: &ARM64_SEMANTICS[usize::from(index.get())],
            instruction,
            bindings,
            memory: crate::is_memory(word),
            prsv,
            apflg,
            amx_generation: amx_generation(std::env::var_os("ARM64_HW_AMX_GENERATION").as_deref())?,
        })
    }

    pub fn run(&self, input: &[u64; 12]) -> Result<[u64; 5], String> {
        let word = self.instruction.instruction().word();
        if word == crate::afpcr::READ {
            return crate::afpcr::roundtrip(self, input);
        }
        if matches!(word, MAC16 | GENLUT_INDICES_I32 | GENLUT_LOOKUP_U32) {
            return amx_sequence(input, word, self.amx_generation);
        }
        let mut bindings = self.bindings.clone();
        bindings.fpcr = input[10] as u32;
        let mut env = ConcreteEnvironment::new().with_arm64_bindings(bindings);
        let packed = |lo, hi| u128::from(lo) | (u128::from(hi) << 64);
        // Each (identity, width) is a separate input cell in the reference
        // environment. Initialize all aliases from one architectural value.
        for i in 0..3 {
            let x = if self.memory && i == 1 {
                BASE
            } else {
                input[i]
            };
            for bits in [32, 64] {
                seed(&mut env, regmap::gpr(i as u32, bits), x.into());
            }
            let v = packed(input[3 + 2 * i], input[4 + 2 * i]);
            for bits in [8, 16, 32, 64, 128, 2048] {
                seed(
                    &mut env,
                    RegisterDesc::physical(regmap::VEC_BASE + i as u32, regmap::ARCH, bits),
                    v,
                );
            }
        }
        for (i, flag) in FLAGS.iter().enumerate() {
            seed(
                &mut env,
                regmap::flag(*flag),
                u128::from(input[9] >> (31 - i) & 1),
            );
        }
        seed(&mut env, regmap::REG_FPCR, input[10].into());
        seed(&mut env, regmap::REG_FPSR, input[11].into());
        seed(&mut env, regmap::REG_STREAMING, 0);
        if let Some(enabled) = self.prsv {
            seed(
                &mut env,
                apple::prsv::REG_APPLE_PRSV_ENABLED,
                u128::from(enabled),
            );
        }
        if let Some(enabled) = self.apflg {
            seed(
                &mut env,
                regmap::REG_APPLE_APFLG_ENABLED,
                u128::from(enabled),
            );
            seed(
                &mut env,
                regmap::REG_APPLE_APFLG_FLAGS,
                u128::from((input[9] >> 26) & 3),
            );
        }
        if self.memory {
            env = env
                .with_sequential_atomic_accesses()
                .with_arm64_memory(MemoryPolicy {
                    endian: MemoryEndian::Little,
                    enforce_sp_alignment: true,
                    enforce_zt_alignment: false,
                    address_mask: u64::MAX,
                    mops: None,
                })
                .map_err(|e| e.to_string())?;
            env.initialize_memory_bytes(
                AddrSpace::Data,
                &address(BASE),
                &packed(input[3], input[4]).to_le_bytes(),
            )
            .map_err(|e| e.to_string())?;
        }
        let execution = if self.memory {
            self.execute_in(&mut env)
        } else {
            self.execute_in(&mut RegisterCase(&mut env))
        };
        match execution.completion.map_err(|e| e.to_string())? {
            ReferenceCompletion::Control(control)
                if control.kind() == ControlTransferKind::Fallthrough => {}
            other => return Err(format!("unexpected completion {other:?}")),
        }
        for event in &execution.outcome.events {
            if let ExecutionEvent::Choice { spec, .. } = event {
                // neon_vector_state.asem's vector_overlap hook constrains this
                // choice to Z bits above bit 127. Our ABI observes the low Q.
                let choice = spec.request;
                if !(choice.bits == 1
                    && choice.kind == ChoiceKind::ConstrainedUnpredictable
                    && choice.scope == ChoiceScope::InstructionExecution
                    && choice.correlation == Some(ChoiceKey(0x5356455a45524f55)))
                {
                    return Err(format!("unresolved reference choice {choice:?}"));
                }
            }
        }
        // The native adapter writes the requested NZCV before executing the word.
        // A/P read as zero unless the effective Apple flag mode exposes them.
        let nzcv_mask = if self.apflg == Some(true) {
            0xfc00_0000
        } else {
            0xf000_0000
        };
        let mut output = [
            input[0],
            input[3],
            input[4],
            input[9] & nzcv_mask,
            input[11],
        ];
        for write in execution.outcome.state_delta.registers {
            let id = write.register.id;
            let lo = write.value.low_u64();
            if id == regmap::gpr(0, 64).id {
                output[0] = lo;
            } else if id == regmap::scalable_vector(0).id && !self.memory {
                let z0 = env
                    .register(regmap::scalable_vector(0))
                    .ok_or("missing Z0")?;
                output[1..3].copy_from_slice(&z0.limbs()[..2]);
            } else if id == regmap::REG_FPSR.id {
                output[4] = lo;
            } else if id == regmap::REG_APPLE_APFLG_FLAGS.id && self.apflg == Some(true) {
                output[3] = (output[3] & !(3 << 26)) | ((lo & 3) << 26);
            } else if let Some(i) = FLAGS.iter().position(|flag| regmap::flag(*flag).id == id) {
                let shift = 31 - i;
                output[3] = (output[3] & !(1 << shift)) | ((lo & 1) << shift);
            } else {
                return Err(format!("unexpected register write {:?}", write.register));
            }
        }
        if self.memory {
            if execution.outcome.state_delta.memory.iter().any(|w| {
                w.address
                    .low_u64()
                    .checked_sub(BASE)
                    .and_then(|offset| offset.checked_add(u64::from(w.value.bits().div_ceil(8))))
                    .is_none_or(|end| end > 16)
            }) {
                return Err("store outside scratch block".into());
            }
            for (index, slot) in output[1..3].iter_mut().enumerate() {
                let mut bytes = [0; 8];
                for (offset, byte) in bytes.iter_mut().enumerate() {
                    *byte = env
                        .memory_byte(
                            AddrSpace::Data,
                            &address(BASE + (8 * index + offset) as u64),
                        )
                        .ok_or("missing scratch byte")?;
                }
                *slot = u64::from_le_bytes(bytes);
            }
        } else if !execution.outcome.state_delta.memory.is_empty() {
            return Err("unexpected memory write".into());
        }
        Ok(output)
    }

    pub(crate) fn execute_in(&self, env: &mut impl ReferenceEnvironment) -> ReferenceExecution {
        let config = ReferenceEmitterConfig {
            sequential_atomics: self.memory, // private scratch, one uninterrupted operation
            ..ReferenceEmitterConfig::default()
        };
        let mut emitter = ReferenceEmitter::new(env, config);
        let lifted = arm64::lift_checked(
            &mut LiftCtx {
                emitter: &mut emitter,
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: arm64::profile_of(A64).expect("A64 profile"),
                insn_va: self.instruction.address(),
                next_va: self.instruction.next_address(),
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut NoState,
            },
            &self.instruction,
            self.entry,
        );
        emitter.finish_vm(lifted)
    }
}

struct RegisterCase<'a>(&'a mut ConcreteEnvironment);

impl RegisterEnvironment for RegisterCase<'_> {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        VectorAliases(self.0).read_register(reg)
    }

    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        VectorAliases(self.0).write_register(reg, value, policy)
    }
}

impl MemoryEnvironment for RegisterCase<'_> {
    fn load_memory(
        &mut self,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "register case",
            "unexpected memory read",
        ))
    }
    fn store_memory(
        &mut self,
        _: &BitVector,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "register case",
            "unexpected memory write",
        ))
    }
}
impl ChoiceEnvironment for RegisterCase<'_> {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.choose(spec, context)
    }
}
impl OpaqueEnvironment for RegisterCase<'_> {
    fn opaque_effect_bound(
        &self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Option<usize>, EnvironmentError> {
        self.0.opaque_effect_bound(invocation)
    }
    fn opaque_memory_trace_bound(&self, invocation: OpaqueInvocation<'_>) -> Option<usize> {
        self.0.opaque_memory_trace_bound(invocation)
    }
    fn invoke_opaque_observed(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<ObservedOpaqueResult, EnvironmentError> {
        self.0.invoke_opaque_observed(invocation)
    }
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        self.0.invoke_opaque(invocation)
    }
}
impl FloatingPointEnvironment for RegisterCase<'_> {
    fn begin_fp_instruction(&mut self) {
        self.0.begin_fp_instruction();
    }
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.0.evaluate_fp(request)
    }
    fn evaluate_fp_with_status(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<(BitVector, u32), EnvironmentError> {
        self.0.evaluate_fp_with_status(request)
    }
}

fn seed(env: &mut ConcreteEnvironment, reg: RegisterDesc, value: u128) {
    let value = BitVector::from_u128(value, reg.bits).expect("valid register width");
    env.set_register(reg, value)
        .expect("matching register width");
}

fn address(value: u64) -> BitVector {
    BitVector::from_u64(value, 64).expect("64-bit address")
}

// MAC16 is a vendor runtime service. Run the same row transfers as the
// hardware stub through the production M2 AMX state machine.
struct Rows([[u8; 64]; 3]);
impl amx::Memory for Rows {
    type Error = &'static str;
    fn read(&mut self, addr: u64) -> Result<[u8; 64], Self::Error> {
        match addr {
            0 => Ok(self.0[0]),
            64 => Ok(self.0[1]),
            128 => Ok(self.0[2]),
            _ => Err("invalid AMX source"),
        }
    }
    fn write(&mut self, addr: u64, row: &[u8; 64]) -> Result<(), Self::Error> {
        if addr != 128 {
            return Err("invalid AMX destination");
        }
        self.0[2] = *row;
        Ok(())
    }
}

fn amx_sequence(input: &[u64; 12], word: u32, generation: Generation) -> Result<[u64; 5], String> {
    let Some(apple::Operation::Amx(op)) = apple::Operation::decode(word) else {
        return Err("invalid AMX opcode".into());
    };
    let mut memory = Rows([[0; 64]; 3]);
    for (row, start) in memory.0.iter_mut().zip([5, 7, 3]) {
        for chunk in row.as_chunks_mut::<16>().0 {
            chunk[..8].copy_from_slice(&input[start].to_le_bytes());
            chunk[8..].copy_from_slice(&input[start + 1].to_le_bytes());
        }
    }
    let mut state = amx::State::default();
    // Row selectors occupy bits 63:56 of load/store operands. The virtual
    // backing rows at 0, 64 and 128 correspond to the adapter's private arrays.
    let y3 = (3 << 56) | 64;
    let x2 = (2 << 56) | 128;
    let body = match word {
        MAC16 => [(1, 64), (4, 128), (op, 1 << 63), (5, 128)],
        GENLUT_INDICES_I32 => [(1, y3), (0, x2), (op, 0x3860_0000_0020_0000), (2, x2)],
        GENLUT_LOOKUP_U32 => [(1, y3), (0, x2), (op, 0x3960_0000_0020_0000), (2, x2)],
        _ => return Err(format!("unknown AMX sequence {word:#010x}")),
    };
    for (op, operand) in [(17, 0), (0, 0)].into_iter().chain(body).chain([(17, 1)]) {
        state
            .execute(generation, op, operand, &mut memory)
            .map_err(|e| format!("AMX operation {op}: {e:?}"))?;
    }
    let row = &memory.0[2];
    Ok([
        input[0],
        u64::from_le_bytes(row[..8].try_into().unwrap()),
        u64::from_le_bytes(row[8..16].try_into().unwrap()),
        input[9],
        input[11],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amx_generation_selects_index_generation_and_active_lookup() {
        assert_eq!(amx_generation(None), Ok(Generation::M2));
        assert_eq!(amx_generation(Some("5".as_ref())), Ok(Generation::M5));
        assert!(amx_generation(Some("0".as_ref())).is_err());
        let mut input = [0; 12];
        input[3..5].fill(0xaaaa_aaaa_aaaa_aaaa);
        input[7..9].fill(0x1234_5678_1234_5678);
        let row = |word, generation| amx_sequence(&input, word, generation).unwrap()[1];
        assert_eq!(row(GENLUT_INDICES_I32, Generation::M5), input[3]);
        assert_ne!(row(GENLUT_INDICES_I32, Generation::M4), input[3]);
        for generation in [Generation::M4, Generation::M5] {
            assert_eq!(row(GENLUT_LOOKUP_U32, generation), input[7]);
        }
    }

    #[test]
    fn nzcv_readback_obeys_effective_apple_flag_mode() {
        let mut input = [0; 12];
        input[1] = 15;
        input[2] = 1;
        input[9] = 0xbc00_0000;
        for enabled in [None, Some(false), Some(true)] {
            let flags = |word| {
                Model::configured(word, None, enabled)
                    .unwrap()
                    .run(&input)
                    .unwrap()[3]
            };
            // FCSEL leaves flags alone. ADDS computes adjust=1 and parity=0.
            let expected = if enabled == Some(true) {
                [0xbc00_0000, 0x0800_0000]
            } else {
                [0xb000_0000, 0]
            };
            assert_eq!([flags(0x1e22_0c20), flags(0xab02_0020)], expected);
        }
    }

    #[test]
    fn catalog_executes_in_reference_environment() {
        let mut errors = Vec::new();
        for form in crate::FORMS {
            let result = Model::new(form.word).and_then(|model| {
                for seed in [0, 3, 10, 111] {
                    model.run(&crate::inputs::input(form.word, seed))?;
                }
                Ok(())
            });
            if let Err(error) = result {
                errors.push(format!("{}: {error}", form.name));
            }
        }
        assert!(errors.is_empty(), "{}", errors.join("\n"));
    }

    #[test]
    fn reference_register_views_flags_scratch_and_amx() {
        let mut input = [0; 12];
        input[0] = 0xffeeddccbbaa9988;
        input[1] = 0xffffffff;
        input[2] = 1;
        input[3] = 0x7;
        input[4] = 0x7766554433221100;
        input[9] = 0xf0000000;
        let eval = |word| {
            Model::configured(word, None, None)
                .unwrap()
                .run(&input)
                .unwrap()
        };
        // ADDS W0,W1,W2: the carry and zero flags are set; X0 zero-extends.
        assert_eq!(eval(0x2b020020), [0, input[3], input[4], 0x60000000, 0]);
        let flagged = Model::configured(0x2b020020, None, Some(true))
            .unwrap()
            .run(&input)
            .unwrap();
        // Zero has even parity, and the low nibble carries.
        assert_eq!(flagged[3], 0x6c000000);
        // LDR X0,[X1,#8], STR X0,[X1,#8].
        assert_eq!(
            eval(0xf9400420),
            [input[4], input[3], input[4], input[9], 0]
        );
        assert_eq!(
            eval(0xf9000420),
            [input[0], input[3], input[0], input[9], 0]
        );
        // The vector MAC16 probe uses 16-bit lanes: 7 + 2 * (-3) = 1.
        input[3..5].fill(0x0007000700070007);
        input[5..7].fill(0x0002000200020002);
        input[7..9].fill(0xfffdfffdfffdfffd);
        let result = Model::new(MAC16).unwrap().run(&input).unwrap();
        assert_eq!(result[1..3], [0x0001000100010001; 2]);
    }

    #[test]
    fn fmov_writes_the_full_architectural_destination() {
        let mut input = [0; 12];
        input[0] = 0x5555_5555_5555_5555;
        input[1] = 0x1122_3344_5566_7788;
        input[3] = 0xaaaa_aaaa_aaaa_aaaa;
        input[4] = 0xbbbb_bbbb_bbbb_bbbb;
        input[5] = 0xdead_beef_1234_5678;
        input[6] = 0x4321_8765_0fed_cba9;
        let q = |lo, hi| [input[0], lo, hi, 0, 0];
        let x = |v| [v, input[3], input[4], 0, 0];
        let mut failures = Vec::new();
        for (word, expected) in [
            (0x1e20_4020, q(0x1234_5678, 0)),           // FMOV S0, S1
            (0x1e60_4020, q(input[5], 0)),              // FMOV D0, D1
            (0x1e2e_1000, q(0x3f80_0000, 0)),           // FMOV S0, #1.0
            (0x1e27_0020, q(0x5566_7788, 0)),           // FMOV S0, W1
            (0x9e67_0020, q(input[1], 0)),              // FMOV D0, X1
            (0x1e26_0020, x(0x1234_5678)),              // FMOV W0, S1
            (0x9e66_0020, x(input[5])),                 // FMOV X0, D1
            (0x9eaf_0020, q(input[3], input[1])),       // FMOV V0.D[1], X1
            (0x9eae_0020, x(input[6])),                 // FMOV X0, V1.D[1]
            (0x0f03_f600, q(0x3f80_0000_3f80_0000, 0)), // FMOV V0.2S, #1.0
            (0x9ee6_0020, x(0x5678)),                   // FMOV X0, H1
            (0x1ee6_0020, x(0x5678)),                   // FMOV W0, H1
            (0x9ee7_0020, q(0x7788, 0)),                // FMOV H0, X1
            (0x1ee0_4020, q(0x5678, 0)),                // FMOV H0, H1
            (0x1eee_1000, q(0x3c00, 0)),                // FMOV H0, #1.0
        ] {
            let actual = Model::new(word).and_then(|model| model.run(&input));
            if actual.as_ref() != Ok(&expected) {
                failures.push(format!("{word:08x}: {actual:x?}, expected {expected:x?}"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn scalar_fp_projects_parent_and_apple_preservation() {
        let mut input = [0; 12];
        input[3..5].fill(u64::MAX);
        input[5] = 0x5678_1234_3f80_0000; // 1.0, with distinguishable upper lanes
        input[6] = 0x0123_4567_89ab_cdef;
        input[7] = 0x4000_0000; // 2.0
        for enabled in [None, Some(false), Some(true)] {
            let result = Model::configured(0x1e222820, enabled, None)
                .unwrap()
                .run(&input)
                .unwrap();
            let expected = if enabled == Some(true) {
                [0x5678_1234_4040_0000, input[6]]
            } else {
                [0x4040_0000, 0]
            };
            assert_eq!(result[1..3], expected, "FADD.S PRSV={enabled:?}");
        }
    }

    #[test]
    fn signed_and_unsigned_atomic_extrema_return_old_value() {
        let min = i64::MIN as u64;
        let max = i64::MAX as u64;
        for (initial, operand, signed_max, signed_min, unsigned_max, unsigned_min) in [
            (min, max, max, min, min, max),
            (max, min, max, min, min, max),
            (0, u64::MAX, 0, u64::MAX, u64::MAX, 0),
            (u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX),
        ] {
            let mut input = [0; 12];
            input[2] = operand;
            input[3] = initial;
            input[4] = 0x1234;
            for (word, updated) in [
                (0xf8e24020, signed_max),
                (0xf8e25020, signed_min),
                (0xf8e26020, unsigned_max),
                (0xf8e27020, unsigned_min),
            ] {
                let result = Model::new(word).unwrap().run(&input).unwrap();
                assert_eq!(result, [initial, updated, 0x1234, 0, 0]);
            }
        }
    }
}
