#[path = "fixtures/arm64_fp_state.rs"]
mod arm64_fp_state;
use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError,
    FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment,
    OpaqueInvocation, ReferenceEmitterConfig, ReferenceProgramInput, RegisterEnvironment,
};
use architectura_core::{
    BinaryMode, ChoiceContext, ChoiceSpec, Cond, DecodedImmediate, FlowClass, InsnView,
    MemoryAccessRequest, NoState, OperandView, RegisterDesc, RegisterWritePolicy, RoundMode,
};

#[derive(Default)]
struct RecordingEnvironment {
    concrete: ConcreteEnvironment,
    fp: Vec<FloatingPointRequest>,
    opaque: Vec<String>,
    opaque_arguments: Vec<Vec<BitVector>>,
}

impl RegisterEnvironment for RecordingEnvironment {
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

impl MemoryEnvironment for RecordingEnvironment {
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

impl ChoiceEnvironment for RecordingEnvironment {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "these scalar-FP tests contain no architectural choice",
        ))
    }
}

impl OpaqueEnvironment for RecordingEnvironment {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        let name = invocation.descriptor.identity.name.as_str();
        self.opaque.push(name.to_owned());
        self.opaque_arguments.push(invocation.arguments.to_vec());
        invocation
            .descriptor
            .outputs
            .iter()
            .map(|output| {
                BitVector::from_u64(0, output.bits)
                    .map_err(|error| EnvironmentError::failure("opaque", error.to_string()))
            })
            .collect()
    }
}

impl FloatingPointEnvironment for RecordingEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.fp.push(request.clone());
        let value = match request {
            FloatingPointRequest::Compare {
                predicate: architectura_core::FpCmp::Olt,
                ..
            } => 1,
            _ => 0,
        };
        BitVector::from_u64(value, request.output_bits())
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))
    }
}

struct ScalarInsn {
    operands: Vec<OperandView>,
    width: u16,
    predicate: Option<Cond>,
}

impl InsnView for ScalarInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        self.width
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        4
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1004
    }

    fn predicate(&self) -> Option<Cond> {
        self.predicate
    }
}

fn gpr(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(number, regmap::ARCH, bits)
}

fn fpreg(number: u32, bits: u16) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, bits)
}

fn immediate(value: u64, bits: u16) -> OperandView {
    OperandView::Immediate(DecodedImmediate::try_from_u64(value, bits).unwrap())
}

fn execute(environment: &mut RecordingEnvironment, instruction: &ScalarInsn, mnemonic: &str) {
    arm64_fp_state::initialize(&mut environment.concrete);
    let program = programs::program_for(mnemonic).expect("AArch64 scalar-FP program");
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .expect("AArch64 scalar-FP table row");
    let mut state = NoState;
    let execution = execute_sem_program(
        environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: instruction,
            entry,
        },
    );
    assert!(
        execution.completion.is_ok(),
        "{mnemonic} reference execution failed: {:?}",
        execution.completion
    );
}

#[test]
fn directed_fcvt_modes_reach_the_independent_fp_boundary_exactly() {
    for (mnemonic, round, signed) in [
        ("FCVTAS", RoundMode::NearestAway, true),
        ("FCVTAU", RoundMode::NearestAway, false),
        ("FCVTNS", RoundMode::Nearest, true),
        ("FCVTNU", RoundMode::Nearest, false),
        ("FCVTMS", RoundMode::Down, true),
        ("FCVTMU", RoundMode::Down, false),
        ("FCVTPS", RoundMode::Up, true),
        ("FCVTPU", RoundMode::Up, false),
        ("FCVTZS", RoundMode::Zero, true),
        ("FCVTZU", RoundMode::Zero, false),
    ] {
        let mut environment = RecordingEnvironment::default();
        environment
            .concrete
            .set_register(fpreg(1, 32), BitVector::from_u64(0x3fc0_0000, 32).unwrap())
            .unwrap();
        let instruction = ScalarInsn {
            operands: vec![
                OperandView::Register(gpr(0, 32)),
                OperandView::Register(fpreg(1, 32)),
            ],
            width: 32,
            predicate: None,
        };
        execute(&mut environment, &instruction, mnemonic);
        assert!(matches!(
            environment.fp.as_slice(),
            [FloatingPointRequest::ToInteger {
                to_bits: 32,
                signed: got_signed,
                round: got_round,
                ..
            }] if *got_signed == signed && *got_round == round
        ));
    }
}

#[test]
fn fpcr_selected_precision_and_integer_converts_remain_dynamic() {
    let mut environment = RecordingEnvironment::default();
    environment
        .concrete
        .set_register(
            fpreg(1, 64),
            BitVector::from_u64(0x3ff0_0000_0000_0000, 64).unwrap(),
        )
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(fpreg(0, 32)),
                OperandView::Register(fpreg(1, 64)),
            ],
            width: 32,
            predicate: None,
        },
        "FCVT",
    );
    assert!(matches!(
        environment.fp.as_slice(),
        [FloatingPointRequest::Convert {
            from_bits: 64,
            to_bits: 32,
            round: RoundMode::Dynamic,
            ..
        }]
    ));

    let mut environment = RecordingEnvironment::default();
    environment
        .concrete
        .set_register(gpr(1, 64), BitVector::from_u64(u64::MAX, 64).unwrap())
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(fpreg(0, 32)),
                OperandView::Register(gpr(1, 64)),
            ],
            width: 32,
            predicate: None,
        },
        "SCVTF",
    );
    assert!(matches!(
        environment.fp.as_slice(),
        [FloatingPointRequest::FromInteger {
            to_bits: 32,
            signed: true,
            round: RoundMode::Dynamic,
            ..
        }]
    ));
}

#[test]
fn fixed_point_converts_lower_through_concrete_fp_ops_and_effects() {
    for (mnemonic, destination, source, fbits, boundary, expected_scale) in [
        (
            "SCVTF",
            fpreg(0, 32),
            gpr(1, 32),
            8,
            "aarch64.scvtf.effects",
            (127u64 - 8) << 23,
        ),
        (
            "UCVTF",
            fpreg(2, 64),
            gpr(3, 64),
            16,
            "aarch64.ucvtf.effects",
            (1023u64 - 16) << 52,
        ),
        (
            "FCVTZS",
            gpr(4, 32),
            fpreg(5, 32),
            7,
            "aarch64.fcvtzs.effects",
            (127u64 + 7) << 23,
        ),
        (
            "FCVTZU",
            gpr(6, 64),
            fpreg(7, 64),
            32,
            "aarch64.fcvtzu.effects",
            (1023u64 + 32) << 52,
        ),
    ] {
        let mut environment = RecordingEnvironment::default();
        let src_val = if matches!(mnemonic, "SCVTF" | "UCVTF") {
            0x1234
        } else if source.bits == 32 {
            0x3f80_0000 // 1.0f
        } else {
            0x3ff0_0000_0000_0000 // 1.0
        };
        environment
            .concrete
            .set_register(source, BitVector::from_u64(src_val, source.bits).unwrap())
            .unwrap();
        execute(
            &mut environment,
            &ScalarInsn {
                operands: vec![
                    OperandView::Register(destination),
                    OperandView::Register(source),
                    immediate(fbits, 6),
                ],
                width: destination.bits,
                predicate: None,
            },
            mnemonic,
        );
        if matches!(mnemonic, "SCVTF" | "UCVTF") {
            assert_eq!(environment.opaque, ["aarch64.fp.round.controls", boundary]);
        } else {
            assert_eq!(environment.opaque, [boundary]);
        }
        assert_eq!(environment.fp.len(), 2, "{mnemonic}: {:?}", environment.fp);
        assert!(
            environment.fp.iter().any(|req| matches!(
                req,
                FloatingPointRequest::Binary {
                    op: architectura_core::FpOp::Mul,
                    right,
                    ..
                } if right.low_u64() == expected_scale
            )),
            "{mnemonic}: expected power-of-two scale {expected_scale:#x}, got {:?}",
            environment.fp
        );
    }
}

#[test]
fn frint_static_dynamic_and_exact_forms_stay_distinct() {
    for (mnemonic, result, marker, trace) in [
        ("FRINTN", 2.0f64, "aarch64.frintn.effects", 0),
        ("FRINTA", 2.0f64, "aarch64.frinta.effects", 0),
        ("FRINTI", 1.0f64, "aarch64.frinti.effects", 0),
        ("FRINTX", 1.0f64, "aarch64.frintx.exact.effects", 0x1000),
    ] {
        let mut environment = RecordingEnvironment::default();
        environment
            .concrete
            .set_register(regmap::REG_FPCR, BitVector::from_u64(2 << 22, 32).unwrap())
            .unwrap();
        environment
            .concrete
            .set_register(
                fpreg(1, 64),
                BitVector::from_u64(0x3ff8_0000_0000_0000, 64).unwrap(),
            )
            .unwrap();
        execute(
            &mut environment,
            &ScalarInsn {
                operands: vec![
                    OperandView::Register(fpreg(0, 64)),
                    OperandView::Register(fpreg(1, 64)),
                ],
                width: 64,
                predicate: None,
            },
            mnemonic,
        );
        assert!(environment.fp.is_empty());
        assert_eq!(
            environment
                .concrete
                .register(fpreg(0, 128))
                .unwrap()
                .low_u64(),
            result.to_bits()
        );
        assert_eq!(environment.opaque, ["aarch64.fp.round.controls", marker]);
        assert_eq!(
            environment.opaque_arguments.last().unwrap()[1].low_u64(),
            trace
        );
    }
}

#[test]
fn fccmp_false_path_copies_immediate_nzcv() {
    let mut environment = RecordingEnvironment::default();
    for register in [fpreg(0, 64), fpreg(1, 64)] {
        environment
            .concrete
            .set_register(register, BitVector::zero(64).unwrap())
            .unwrap();
    }
    environment
        .concrete
        .set_register(regmap::flag(regmap::Z), BitVector::from_u64(1, 1).unwrap())
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(fpreg(0, 64)),
                OperandView::Register(fpreg(1, 64)),
                immediate(0b1010, 4),
            ],
            width: 64,
            predicate: Some(Cond::Ne),
        },
        "FCCMP",
    );
    for (cid, expected) in [
        (regmap::N, 1),
        (regmap::Z, 0),
        (regmap::C, 1),
        (regmap::V, 0),
    ] {
        assert_eq!(
            environment
                .concrete
                .register(regmap::flag(cid))
                .unwrap()
                .low_u64(),
            expected
        );
    }
    assert!(environment.fp.is_empty());
    assert_eq!(
        environment.opaque,
        ["aarch64.fp.round.controls", "aarch64.fccmp.quiet.effects"]
    );
}

#[test]
fn fjcvtzs_uses_one_correlated_result_and_writes_exact_flags() {
    let mut environment = RecordingEnvironment::default();
    environment
        .concrete
        .set_register(
            fpreg(1, 64),
            BitVector::from_u64(0x41d0_0000_0000_0000, 64).unwrap(),
        )
        .unwrap();
    execute(
        &mut environment,
        &ScalarInsn {
            operands: vec![
                OperandView::Register(gpr(0, 32)),
                OperandView::Register(fpreg(1, 64)),
            ],
            width: 32,
            predicate: None,
        },
        "FJCVTZS",
    );
    assert_eq!(
        environment.opaque,
        ["aarch64.fp.round.controls", "aarch64.fjcvtzs.effects"]
    );
    // The W0 result lands as the zero-extended X0 write.
    assert_eq!(
        environment.concrete.register(gpr(0, 64)).unwrap().low_u64(),
        0x4000_0000
    );
    for (cid, expected) in [
        (regmap::N, 0),
        (regmap::Z, 1),
        (regmap::C, 0),
        (regmap::V, 0),
    ] {
        assert_eq!(
            environment
                .concrete
                .register(regmap::flag(cid))
                .unwrap()
                .low_u64(),
            expected
        );
    }
}

#[cfg(feature = "arm64-guest")]
#[test]
fn fixed_point_converts_match_ieee_oracle_across_scalar_vector_fp16_and_fpcr() {
    use architectura::arm64::{decode::Farm64Decoder, fp_values, guest::Bindings};
    use architectura::lifter::Lifter;
    use architectura::simplify::{OutputDemand, RegisterBitAnalysis};
    use architectura_core::{
        DecodeContext, DecodeFeature, Decoder, EnabledFeatures, NoDecodeState, ResourceLimits,
    };

    let features = EnabledFeatures::try_from_iter(
        (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
        &ResourceLimits::STANDARD,
    )
    .unwrap();
    let decode_ctx = DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        features,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap();

    let run_word = |word: u32,
                    src_reg: RegisterDesc,
                    src_val: BitVector,
                    dst_reg: RegisterDesc,
                    fpcr: u32,
                    afp: bool|
     -> Result<
        (architectura::reference::ReferenceCompletion, BitVector, u32),
        architectura::reference::ReferenceCompletionError,
    > {
        let insn = Farm64Decoder
            .decode(&word.to_le_bytes(), 0x1000, &decode_ctx)
            .expect("valid fixed-point encoding")
            .instruction;
        let idx = architectura::arm64::decode::sem_index(insn.instruction()).unwrap();
        let entry = &ARM64_SEMANTICS[usize::from(idx.get())];
        let program = programs::program_for(entry.mnemonic).unwrap();
        let features = (1u64 << 26) | (1u64 << 52) | if afp { 1u64 << 22 } else { 0 };
        let mut bindings = Bindings::configured(128, 128, features, 1 << 2, None).unwrap();
        bindings.afp = afp;
        bindings.fpcr = fpcr;
        let mut env = ConcreteEnvironment::default().with_arm64_bindings(bindings);
        env.set_register(
            regmap::REG_FPCR,
            BitVector::from_u64(fpcr.into(), 32).unwrap(),
        )
        .unwrap();
        env.set_register(regmap::REG_FPSR, BitVector::from_u64(0, 32).unwrap())
            .unwrap();
        env.set_register(src_reg, src_val.clone()).unwrap();
        if src_reg.bits == 128 {
            env.set_register(
                RegisterDesc::new(src_reg.id, 64),
                src_val.truncate(64).unwrap(),
            )
            .unwrap();
            env.set_register(
                RegisterDesc::new(src_reg.id, 32),
                src_val.truncate(32).unwrap(),
            )
            .unwrap();
            env.set_register(
                RegisterDesc::new(src_reg.id, 16),
                src_val.truncate(16).unwrap(),
            )
            .unwrap();
        }
        // Wd writes zero-extend into the 64-bit Xd parent cell, and scalar FP
        // writes into the 128-bit Q parent that IsMerging(FPCR()) may preserve.
        let dst_cell = if dst_reg.id.cid < regmap::VEC_BASE {
            RegisterDesc::new(dst_reg.id, 64)
        } else {
            RegisterDesc::new(dst_reg.id, 128)
        };
        env.set_register(
            dst_cell,
            BitVector::from_u128(u128::MAX, dst_cell.bits).unwrap_or_else(|_| {
                BitVector::from_u64(
                    if dst_cell.bits == 64 {
                        u64::MAX
                    } else {
                        (1u64 << dst_cell.bits) - 1
                    },
                    dst_cell.bits,
                )
                .unwrap()
            }),
        )
        .unwrap();
        let mut state = NoState;
        let execution = execute_sem_program(
            &mut env,
            ReferenceEmitterConfig::default(),
            ReferenceProgramInput {
                arch: &ARM64_MANIFEST,
                mode: A64,
                profile: profile_of(A64).unwrap(),
                insn_va: 0x1000,
                next_va: 0x1004,
                image: None,
                binary_mode: BinaryMode::Image,
                arch_state: &mut state,
                insn: &insn,
                entry,
                program,
            },
        );
        let completion = execution.completion?;
        let out = env.register(dst_cell).unwrap().clone();
        let fpsr = env.register(regmap::REG_FPSR).unwrap().low_u64() as u32;
        Ok((completion, out, fpsr))
    };

    let run_ok = |word: u32,
                  src_reg: RegisterDesc,
                  src_val: BitVector,
                  dst_reg: RegisterDesc,
                  fpcr: u32,
                  afp: bool|
     -> (BitVector, u32) {
        let (completion, out, fpsr) = run_word(word, src_reg, src_val, dst_reg, fpcr, afp).unwrap();
        assert!(
            matches!(
                completion,
                architectura::reference::ReferenceCompletion::Control(_)
            ),
            "expected untrapped completion for {word:#x}, got {completion:?}"
        );
        (out, fpsr)
    };

    // Issue #16 reproducer: `ucvtf d0, w8, #3` (`0x1e43_f500`).
    for raw in [0u32, 1, 7, 8, 0xfff, 0x7fff_ffff, 0xffff_ffff] {
        let (out, fpsr) = run_ok(
            0x1e43_f500,
            gpr(8, 32),
            BitVector::from_u64(u64::from(raw), 32).unwrap(),
            fpreg(0, 64),
            0,
            false,
        );
        let (exp_val, exp_st) =
            fp_values::ieee_from_fixed(32, 64, 3, false, 0, RoundMode::Dynamic, raw.into())
                .unwrap();
        assert_eq!(out.low_u64(), exp_val, "ucvtf d0, w8, #3 ({raw:#x})");
        assert_eq!(fpsr, exp_st);
    }

    // Scalar GPR <-> FP (H/S/D x W/X) across fbits, rounding modes, FZ/FZ16/FIZ/AH/AHP.
    // Encoding: sf:0:0:11110:ftype:0:rmode(2):opcode(3):scale(6):Rn(5):Rd(5)
    // SCVTF: rmode=00, opcode=010; UCVTF: rmode=00, opcode=011
    // FCVTZS: rmode=11, opcode=000; FCVTZU: rmode=11, opcode=001
    let enc_gpr_fixed =
        |sf: u32, ftype: u32, rmode: u32, opcode: u32, fbits: u32, rn: u32, rd: u32| -> u32 {
            let scale = 64 - fbits;
            (sf << 31)
                | (0b001_1110 << 24)
                | (ftype << 22)
                | (rmode << 19)
                | (opcode << 16)
                | (scale << 10)
                | (rn << 5)
                | rd
        };

    let fpcr_configs: &[(u32, bool)] = &[
        (0, false),                               // RN
        (1 << 22, false),                         // RP
        (2 << 22, false),                         // RM
        (3 << 22, false),                         // RZ
        (1 << 24, false),                         // FZ
        (1 << 19, false),                         // FZ16
        (1 << 26, false),                         // AHP (must be ignored!)
        ((1 << 19) | (1 << 1), true),             // FZ16 + AH (AFP)
        ((1 << 24) | (1 << 1), true),             // FZ + AH (AFP)
        (1 | (1 << 1), true),                     // FIZ + AH (AFP)
        ((1 << 22) | (1 << 19) | (1 << 1), true), // RP + FZ16 + AH
    ];

    let int_samples: &[u64] = &[
        0,
        1,
        3,
        7,
        0x7ff,
        0x800,
        0x7fff,
        0x8000,
        0xffff,
        0x1_0000,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        (1u64 << 63) | (1u64 << 52) | 1, // FP16 double-rounding witness
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0xffff_ffff_ffff_ffff,
    ];

    for &(sf, int_bits) in &[(0u32, 32u16), (1, 64)] {
        for &(ftype, fp_bits) in &[(0u32, 32u16), (1, 64), (3, 16)] {
            let fbits_list: &[u32] = if sf == 0 {
                &[1, 3, 15, 16, 24, 25, 32]
            } else {
                &[1, 16, 25, 32, 40, 64]
            };
            for &fbits in fbits_list {
                for &(signed, opcode) in &[(true, 0b010u32), (false, 0b011)] {
                    let word = enc_gpr_fixed(sf, ftype, 0b00, opcode, fbits, 1, 0);
                    for &(fpcr, afp) in fpcr_configs {
                        for &raw in int_samples {
                            let mask = if int_bits == 64 {
                                u64::MAX
                            } else {
                                (1u64 << int_bits) - 1
                            };
                            let input = raw & mask;
                            let (out, fpsr) = run_ok(
                                word,
                                gpr(1, int_bits),
                                BitVector::from_u64(input, int_bits).unwrap(),
                                fpreg(0, fp_bits),
                                fpcr,
                                afp,
                            );
                            let (exp_val, exp_st) = fp_values::ieee_from_fixed(
                                int_bits,
                                fp_bits,
                                fbits as u16,
                                signed,
                                fpcr,
                                RoundMode::Dynamic,
                                input,
                            )
                            .unwrap();
                            assert_eq!(
                                out.low_u64(),
                                exp_val,
                                "int->fp signed={signed} {int_bits}->{fp_bits} #{fbits} fpcr={fpcr:#x} afp={afp} in={input:#x}"
                            );
                            assert_eq!(
                                fpsr, exp_st,
                                "int->fp fpsr signed={signed} {int_bits}->{fp_bits} #{fbits} fpcr={fpcr:#x} afp={afp} in={input:#x}"
                            );
                        }
                    }
                }
            }
        }
    }

    let fp16_samples: &[u64] = &[
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3800, 0x3c00, 0xbc00, 0x3e00, 0xbe00,
        0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7c01, 0x7e00,
    ];
    let fp32_samples: &[u64] = &[
        0x0000_0000,
        0x8000_0000,
        0x0000_0001, // smallest subnormal
        0x8000_0001,
        0x007f_ffff, // max subnormal
        0x3e80_0000, // 0.25
        0xbe80_0000, // -0.25
        0x3f00_0000, // 0.5
        0xbf00_0000, // -0.5
        0x3f80_0000, // 1.0
        0xbf80_0000, // -1.0
        0x4f00_0000, // 2^31
        0xcf00_0000, // -2^31
        0x5f00_0000, // 2^63
        0x5f80_0000, // 2^64 (huge boundary!)
        0x7f7f_ffff, // FLT_MAX (must NOT raise OFC/IXC!)
        0xff7f_ffff,
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x7f80_0001, // SNaN
        0x7fc0_0000, // QNaN
    ];
    let fp64_samples: &[u64] = &[
        0x0000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0001, // smallest subnormal
        0x8000_0000_0000_0001,
        0x3fd0_0000_0000_0000, // 0.25
        0xbfd0_0000_0000_0000, // -0.25
        0x3fe0_0000_0000_0000, // 0.5
        0xbfe0_0000_0000_0000, // -0.5
        0x3ff0_0000_0000_0000, // 1.0
        0xbff0_0000_0000_0000, // -1.0
        0x43d0_0000_0000_0000, // 2^62
        0xc3d0_0000_0000_0000, // -2^62
        0x43e0_0000_0000_0000, // 2^63
        0x43f0_0000_0000_0000, // 2^64 (huge boundary!)
        0x7fef_ffff_ffff_ffff, // DBL_MAX (must NOT raise OFC/IXC!)
        0xffef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000, // +Inf
        0xfff0_0000_0000_0000, // -Inf
        0x7ff0_0000_0000_0001, // SNaN
        0x7ff8_0000_0000_0000, // QNaN
    ];

    for &(sf, int_bits) in &[(0u32, 32u16), (1, 64)] {
        for &(ftype, fp_bits, samples) in &[
            (0u32, 32u16, fp32_samples),
            (1, 64, fp64_samples),
            (3, 16, fp16_samples),
        ] {
            let fbits_list: &[u32] = if sf == 0 {
                &[1, 3, 15, 16, 32]
            } else {
                &[1, 16, 32, 64]
            };
            for &fbits in fbits_list {
                for &(signed, opcode) in &[(true, 0b000u32), (false, 0b001)] {
                    let word = enc_gpr_fixed(sf, ftype, 0b11, opcode, fbits, 1, 0);
                    for &(fpcr, afp) in fpcr_configs {
                        for &raw in samples {
                            let (out, fpsr) = run_ok(
                                word,
                                fpreg(1, fp_bits),
                                BitVector::from_u64(raw, fp_bits).unwrap(),
                                gpr(0, int_bits),
                                fpcr,
                                afp,
                            );
                            let (exp_val, exp_st) = fp_values::ieee_to_fixed(
                                fp_bits,
                                int_bits,
                                fbits as u16,
                                signed,
                                fpcr,
                                RoundMode::Zero,
                                raw,
                            )
                            .unwrap();
                            assert_eq!(
                                out.low_u64(),
                                exp_val,
                                "fp->int signed={signed} {fp_bits}->{int_bits} #{fbits} fpcr={fpcr:#x} afp={afp} in={raw:#x}"
                            );
                            assert_eq!(
                                fpsr, exp_st,
                                "fp->int fpsr signed={signed} {fp_bits}->{int_bits} #{fbits} fpcr={fpcr:#x} afp={afp} in={raw:#x}"
                            );
                        }
                    }
                }
            }
        }
    }

    // Subnormal FP64 input to FCVTZS with FPCR.UFE=1 must NOT trap on Underflow!
    let fcvtzs_x0_d1_1 = enc_gpr_fixed(1, 1, 0b11, 0b000, 1, 1, 0);
    let (out, fpsr) = run_ok(
        fcvtzs_x0_d1_1,
        fpreg(1, 64),
        BitVector::from_u64(1, 64).unwrap(),
        gpr(0, 64),
        1 << 11, // UFE=1
        false,
    );
    assert_eq!(out.low_u64(), 0);
    assert_eq!(fpsr, 16); // IXC only, no UFC trap!

    // FP16 SCVTF with FZ16=1 and UFE=1 must NOT trap (unconditional output flush),
    // whereas with FZ16=0 and UFE=1 an exact tiny result MUST trap on Underflow!
    let scvtf_h0_w1_20 = enc_gpr_fixed(0, 3, 0b00, 0b010, 20, 1, 0);
    let (flushed_out, flushed_fpsr) = run_ok(
        scvtf_h0_w1_20,
        gpr(1, 32),
        BitVector::from_u64(1, 32).unwrap(),
        fpreg(0, 16),
        (1 << 19) | (1 << 11), // FZ16 + UFE
        false,
    );
    assert_eq!(flushed_out.low_u64(), 0);
    assert_eq!(flushed_fpsr, 8); // UFC set, untrapped!

    let (trapped_completion, trapped_out, trapped_fpsr) = run_word(
        scvtf_h0_w1_20,
        gpr(1, 32),
        BitVector::from_u64(1, 32).unwrap(),
        fpreg(0, 16),
        1 << 11, // UFE without FZ16
        false,
    )
    .unwrap();
    assert!(
        matches!(
            trapped_completion,
            architectura::reference::ReferenceCompletion::ArchitecturalExit(_)
        ),
        "expected FP underflow architectural trap when UFE=1 and FZ16=0: {trapped_completion:?}"
    );
    assert_eq!(
        trapped_out,
        BitVector::from_u128(u128::MAX, 128).unwrap(),
        "trapped op must not write Q0"
    );
    assert_eq!(trapped_fpsr, 0, "trapped op must not commit FPSR");

    // AdvSIMD scalar and vector forms (4H, 8H, 2S, 4S, 2D) including Q=0 upper-half clearing.
    // AdvSIMD vector: 0:Q:U:011110:immh(4):immb(3):opcode(5):1:Rn(5):Rd(5)
    // AdvSIMD scalar: 0:1:U:111110:immh(4):immb(3):opcode(5):1:Rn(5):Rd(5)
    // SCVTF/UCVTF: opcode=11100; FCVTZS/FCVTZU: opcode=11111.
    let enc_simd_fixed = |scalar: bool,
                          q: u32,
                          u: u32,
                          esize: u32,
                          fbits: u32,
                          opcode: u32,
                          rn: u32,
                          rd: u32|
     -> u32 {
        let imm = 2 * esize - fbits;
        let immh = (imm >> 3) & 0xf;
        let immb = imm & 0x7;
        let top = if scalar {
            (1 << 30) | (u << 29) | (0b111110 << 23)
        } else {
            (q << 30) | (u << 29) | (0b011110 << 23)
        };
        top | (immh << 19) | (immb << 16) | (opcode << 11) | (1 << 10) | (rn << 5) | rd
    };

    for &(scalar, q, esize, lanes, fbits) in &[
        (true, 0u32, 16u32, 1usize, 5u32),
        (true, 0, 32, 1, 7),
        (true, 0, 64, 1, 13),
        (false, 0, 16, 4, 4),  // 4H (Q=0 must zero upper 64 bits!)
        (false, 1, 16, 8, 9),  // 8H
        (false, 0, 32, 2, 6),  // 2S (Q=0 must zero upper 64 bits!)
        (false, 1, 32, 4, 11), // 4S
        (false, 1, 64, 2, 19), // 2D
    ] {
        let eb = esize as u16;
        for &(is_to_fp, u, opcode) in &[
            (true, 0u32, 0b11100u32), // SCVTF
            (true, 1, 0b11100),       // UCVTF
            (false, 0, 0b11111),      // FCVTZS
            (false, 1, 0b11111),      // FCVTZU
        ] {
            let signed = u == 0;
            let word = enc_simd_fixed(scalar, q, u, esize, fbits, opcode, 1, 0);
            let mut src_bits_128 = 0u128;
            let mut expected_128 = 0u128;
            let mut expected_fpsr = 0u32;
            let lane_mask = if esize == 64 {
                u64::MAX
            } else {
                (1u64 << esize) - 1
            };
            for lane in 0..lanes {
                let raw = if is_to_fp {
                    int_samples[(lane * 3 + 1) % int_samples.len()] & lane_mask
                } else {
                    match esize {
                        16 => fp16_samples[(lane * 2 + 3) % fp16_samples.len()],
                        32 => fp32_samples[(lane * 2 + 5) % fp32_samples.len()],
                        _ => fp64_samples[(lane * 2 + 5) % fp64_samples.len()],
                    }
                };
                src_bits_128 |= u128::from(raw) << (lane * esize as usize);
                let (lane_out, lane_st) = if is_to_fp {
                    fp_values::ieee_from_fixed(
                        eb,
                        eb,
                        fbits as u16,
                        signed,
                        0,
                        RoundMode::Dynamic,
                        raw,
                    )
                    .unwrap()
                } else {
                    fp_values::ieee_to_fixed(eb, eb, fbits as u16, signed, 0, RoundMode::Zero, raw)
                        .unwrap()
                };
                expected_128 |= u128::from(lane_out & lane_mask) << (lane * esize as usize);
                expected_fpsr |= lane_st;
            }
            let dst_bits = if scalar { eb } else { 128 };
            let (out, fpsr) = run_ok(
                word,
                fpreg(1, 128),
                BitVector::from_u128(src_bits_128, 128).unwrap(),
                fpreg(0, dst_bits),
                0,
                false,
            );
            let got_128 = u128::from(out.limbs()[0])
                | (u128::from(out.limbs().get(1).copied().unwrap_or(0)) << 64);
            assert_eq!(
                got_128, expected_128,
                "simd fixed scalar={scalar} q={q} esize={esize} fbits={fbits} to_fp={is_to_fp} signed={signed}"
            );
            assert_eq!(
                fpsr, expected_fpsr,
                "simd fixed fpsr scalar={scalar} q={q} esize={esize} fbits={fbits} to_fp={is_to_fp} signed={signed}"
            );
        }
    }

    // Lifter: `ucvtf d0, w8, #3` lowers to concrete FromInteger + Mul(0.125)
    // with zero opaque dataflow; `fcvtzs w4, s5, #7` passes RegisterBitAnalysis
    // with exact 32-bit read demand on S5 and write to W4.
    let lifter = Lifter::aarch64().unwrap();
    let ucvtf_lifted = lifter
        .lift_instruction(&0x1e43_f500_u32.to_le_bytes(), 0x1000)
        .unwrap();
    assert!(
        ucvtf_lifted.fragment.nodes.iter().any(|n| matches!(
            n,
            architectura::ir::Node::FpUnary {
                kind: architectura::ir::FpUnaryKind::FromInteger { signed: false },
                to_bits: 64,
                ..
            }
        )),
        "ucvtf d0, w8, #3 must emit concrete unsigned int->f64 op"
    );
    assert!(
        ucvtf_lifted.fragment.nodes.iter().any(|n| matches!(
            n,
            architectura::ir::Node::Const { value, .. } if *value == 0.125_f64.to_bits()
        )),
        "ucvtf d0, w8, #3 must embed exact 0.125 scale constant"
    );
    assert!(
        !ucvtf_lifted.fragment.nodes.iter().any(|n| matches!(
            n,
            architectura::ir::Node::Intrinsic { descriptor, .. }
                | architectura::ir::Node::IntrinsicMulti { descriptor, .. }
                if descriptor.identity.name.ends_with(".fixed")
        )),
        "ucvtf d0, w8, #3 must not emit an unmodeled .fixed opaque"
    );

    let fcvtzs_lifted = lifter
        .lift_instruction(&0x1e18_e4a4_u32.to_le_bytes(), 0x1000)
        .unwrap();
    let analysis = RegisterBitAnalysis::new(fcvtzs_lifted.fragment).unwrap();
    let effects = analysis.effects(&OutputDemand::all());
    assert!(
        effects
            .reads
            .iter()
            .any(|r| r.register.id == fpreg(5, 32).id && r.demanded.is_full()),
        "expected full 32-bit S5 demand: {:?}",
        effects.reads
    );
    assert!(
        effects
            .writes
            .iter()
            .any(|w| w.register.id == gpr(4, 32).id),
        "expected W4 write in bit-fact analysis: {:?}",
        effects.writes
    );
}
