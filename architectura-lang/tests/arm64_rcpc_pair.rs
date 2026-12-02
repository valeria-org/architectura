use architectura::arm64::{
    decode::{Farm64Decoder, FarmInsn},
    profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura_core::{
    vm, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, IrEmitter,
    LiftCtx, NoDecodeState, NoState, ResourceLimits, SemProgram,
};
use std::sync::OnceLock;

#[path = "support/emitted.rs"]
mod emitted;

fn authored() -> &'static SemProgram {
    static PROGRAM: OnceLock<SemProgram> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let unit = Box::leak(Box::new(
            architectura_lang::compile_with_loader(
                "rcpc_pair.asem",
                include_str!("../../architectura/semantics/arm64/rcpc_pair.asem"),
                &architectura_lang::RegisterEnv::new(),
                &architectura_lang::FileLoader::new(
                    "rcpc_pair.asem",
                    std::path::Path::new(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../architectura/semantics/arm64/rcpc_pair.asem"
                    )),
                ),
            )
            .unwrap_or_else(|d| panic!("{}", d.render())),
        ));
        unit.programs
            .iter()
            .find(|p| p.route == "STILP")
            .unwrap()
            .program
            .as_program()
    })
}
fn context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &ARM64_MANIFEST,
        A64,
        EnabledFeatures::try_from_iter(
            (0..ARM64_MANIFEST.extensions.len()).map(|id| DecodeFeature(id as u16)),
            &ResourceLimits::STANDARD,
        )
        .unwrap(),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .unwrap()
}
fn decoded(width: u16, n: u32, t: u32, t2: u32, pre: bool) -> FarmInsn {
    let word: u32 = 0x1900_0800
        | (if width == 64 { 3 } else { 2 }) << 30
        | t2 << 16
        | (if pre { 0 } else { 1 }) << 12
        | n << 5
        | t;
    Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context())
        .unwrap()
        .instruction
}
fn run<E: IrEmitter>(
    emitter: &mut E,
    insn: &FarmInsn,
    program: &SemProgram,
) -> architectura_core::SemanticControl<E::Value> {
    let entry = &ARM64_SEMANTICS[architectura::arm64::decode::sem_index(insn.instruction())
        .unwrap()
        .get() as usize];
    assert!(matches!(entry.mnemonic, "STILP" | "LDIAPP"));
    vm::run(
        program,
        &mut LiftCtx {
            emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut NoState,
        },
        insn,
        entry,
    )
    .unwrap()
}

#[test]
fn stilp_authored_source_and_native_program_verify_for_every_shape() {
    for width in [32, 64] {
        for pre in [false, true] {
            for (n, t, t2) in [(2, 0, 1), (0, 0, 1), (1, 0, 1), (0, 0, 0), (31, 31, 31)] {
                let insn = decoded(width, n, t, t2, pre);
                for program in [&programs::STILP, authored()] {
                    let mut emitter = architectura::ir::RtlEmitter::new();
                    let control = run(&mut emitter, &insn, program);
                    emitter.finish(control).validate().unwrap();
                }
            }
        }
    }
}

#[test]
fn stilp_source_retains_policies_and_writeback_predicate_in_portable_and_rust_output() {
    let unit = architectura_lang::compile_with_loader(
        "rcpc_pair.asem",
        include_str!("../../architectura/semantics/arm64/rcpc_pair.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "rcpc_pair.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/rcpc_pair.asem"
            )),
        ),
    )
    .unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    assert_eq!(loaded.len(), 2);
    let rust = architectura_lang::emit::render_module("rcpc_pair.asem", &unit).unwrap();
    assert!(emitted::contains(&rust, "OperandHasWriteback(2)"));
    for selector in [1380122625u32, 1380122626] {
        assert!(emitted::contains(
            &rust,
            &format!("GuestAtomicityPolicy::new(architectura_core::Architecture(1), {selector})")
        ));
    }
    for width in [32, 64] {
        for pre in [false, true] {
            let insn = decoded(width, 2, 0, 1, pre);
            let report = loaded[0]
                .program
                .verify_for_insn(&insn, &ARM64_SEMANTICS[500])
                .unwrap();
            assert_eq!(
                report.guest_atomicity_policies,
                [if pre {
                    programs::A64_RCPC3_PAIR_HIGH_FIRST
                } else {
                    programs::A64_RCPC3_PAIR_LOW_FIRST
                }]
            );
        }
    }
    for index in ["-1", "256"] {
        let invalid = include_str!("../../architectura/semantics/arm64/rcpc_pair.asem").replace(
            "operand_has_writeback(2)",
            &format!("operand_has_writeback({index})"),
        );
        assert!(architectura_lang::compile_with_loader(
            "bad.asem",
            &invalid,
            &architectura_lang::RegisterEnv::new(),
            &architectura_lang::FileLoader::new(
                "bad.asem",
                std::path::Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../architectura/semantics/arm64/rcpc_pair.asem"
                ))
            )
        )
        .is_err());
    }
}

use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryAccessKind, MemoryEnvironment, MemoryStoreProgress,
    MemoryWriteFragment, OpaqueEnvironment, OpaqueInvocation, ReferenceCompletion,
    ReferenceEmitter, ReferenceEmitterConfig, ReferenceEnvironment, ReferenceExecution,
    RegisterEnvironment,
};
use architectura_core::{
    AddrSpace, Atomicity, ChoiceContext, ChoiceKind, ChoiceSpec, FaultClass, FaultKind,
    FaultTrigger, GuestAtomicityPolicy, MemoryAccessRequest, MemoryEndian, MemoryOrdering,
    OperandView, RegisterDesc, RegisterWritePolicy, Writeback,
};

const BASE: u64 = 0x4000;
const FAULT: FaultKind = FaultKind::new("test.stilp", FaultTrigger::Page, FaultClass::Fault);
const ARBITRARY: [u64; 2] = [0xfedc_ba98_7654_3210, 0x1234_5678_9abc_def0];
fn bits(value: u64, width: u16) -> BitVector {
    BitVector::from_u64(value, width).unwrap()
}
fn initial_register(cid: u32, n: u32) -> u64 {
    if cid == n {
        BASE
    } else {
        0xaaaa_0000_0000_0055 | u64::from(cid) << 16
    }
}
#[derive(Clone, Copy, Debug)]
enum Units {
    Members,
    Whole,
    Bytes,
}
struct Environment {
    concrete: ConcreteEnvironment,
    selection: u64,
    selectors: usize,
    arbitrary: usize,
    units: Units,
    fault_after: Option<usize>,
    calls: usize,
    completion_order: Vec<u16>,
}
impl Environment {
    fn new(n: u32, selection: u64, units: Units, fault_after: Option<usize>) -> Self {
        let mut concrete = ConcreteEnvironment::new();
        for cid in 0..=31 {
            for width in [32, 64] {
                let raw =
                    initial_register(cid, n) + u64::from(cid == n && matches!(units, Units::Bytes));
                let raw = if width == 32 {
                    raw & u64::from(u32::MAX)
                } else {
                    raw
                };
                concrete
                    .set_register(regmap::gpr(cid, width), bits(raw, width))
                    .unwrap();
            }
        }
        concrete
            .initialize_memory_bytes(AddrSpace::Data, &bits(BASE - 32, 64), &[0xa5; 64])
            .unwrap();
        Self {
            concrete,
            selection,
            selectors: 0,
            arbitrary: 0,
            units,
            fault_after,
            calls: 0,
            completion_order: Vec::new(),
        }
    }
}
impl RegisterEnvironment for Environment {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.concrete.read_register(reg)
    }
    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.write_register(reg, value, policy)
    }
}
impl MemoryEnvironment for Environment {
    fn preflight_guest_atomicity(
        &self,
        policy: GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        if [
            programs::A64_RCPC3_PAIR_LOW_FIRST,
            programs::A64_RCPC3_PAIR_HIGH_FIRST,
        ]
        .contains(&policy)
        {
            Ok(())
        } else {
            Err(EnvironmentError::unsupported(
                "guest pair policy",
                "unknown selector",
            ))
        }
    }
    fn memory_store_progress_bound(
        &self,
        address: &BitVector,
        _: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<u16>, EnvironmentError> {
        assert!(matches!(request.data_width_bits, 64 | 128));
        let half = u64::from(request.data_width_bits / 16);
        match self.units {
            Units::Members => assert_eq!(address.low_u64() % half, 0),
            Units::Whole => {
                assert!(address.low_u64() % 16 + u64::from(request.data_width_bits / 8) <= 16)
            }
            Units::Bytes => assert_ne!(address.low_u64() % half, 0),
        }
        Ok(Some(match self.units {
            Units::Whole => 1,
            Units::Members => 2,
            Units::Bytes => request.data_width_bits / 8,
        }))
    }
    fn store_memory_progress(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<MemoryStoreProgress, EnvironmentError> {
        self.calls += 1;
        assert_eq!(request.ordering, MemoryOrdering::Release);
        assert_eq!(request.endian, MemoryEndian::Little);
        let Atomicity::GuestDefined {
            policy,
            group: None,
        } = request.atomicity
        else {
            panic!()
        };
        self.preflight_guest_atomicity(policy)?;
        let half = request.data_width_bits / 16;
        let high_first = policy == programs::A64_RCPC3_PAIR_HIGH_FIRST;
        let members = if high_first { [half, 0] } else { [0, half] };
        // This test adapter selects three explicit guest-state cases: aligned
        // member atomics, qualifying LSE2 whole-pair granule, or nAA-permitted
        // unaligned byte units. Byte completion order within a member is reversed.
        let spans: Vec<(u16, u16)> = match self.units {
            Units::Whole => vec![(0, request.data_width_bits)],
            Units::Members => members
                .into_iter()
                .map(|offset| (offset, half * 8))
                .collect(),
            Units::Bytes => members
                .into_iter()
                .flat_map(|offset| (offset..offset + half).rev().map(|byte| (byte, 8)))
                .collect(),
        };
        let mut writes = Vec::new();
        let mut bytes: Vec<u8> = value
            .limbs()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        bytes.truncate(usize::from(request.data_width_bits / 8));
        for (index, (offset_bytes, width_bits)) in spans.into_iter().enumerate() {
            if self.fault_after == Some(index) {
                return Ok(MemoryStoreProgress {
                    writes,
                    fault: Some(EnvironmentError::architectural_memory_fault(
                        FAULT,
                        MemoryAccessKind::Store,
                        1,
                    )),
                });
            }
            let start = usize::from(offset_bytes);
            let span = &bytes[start..start + usize::from(width_bits / 8)];
            self.concrete
                .initialize_memory_bytes(
                    AddrSpace::Data,
                    &bits(address.low_u64().wrapping_add(u64::from(offset_bytes)), 64),
                    span,
                )
                .unwrap();
            writes.push(MemoryWriteFragment {
                offset_bytes,
                width_bits,
                previous: None,
            });
            self.completion_order.push(offset_bytes);
        }
        Ok(MemoryStoreProgress {
            writes,
            fault: None,
        })
    }
    fn load_memory(
        &mut self,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        panic!("STILP never loads memory")
    }
    fn store_memory(
        &mut self,
        _: &BitVector,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        panic!("compound stores require progress")
    }
}
impl ChoiceEnvironment for Environment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let request = spec.request;
        if request.kind == ChoiceKind::ConstrainedUnpredictable {
            assert_eq!(
                request.correlation,
                Some(programs::STILP_OVERLAP_CHOICE_KEY)
            );
            self.selectors += 1;
            Ok(bits(self.selection, request.bits))
        } else {
            assert_eq!(request.kind, ChoiceKind::Unspecified);
            let raw = ARBITRARY[self.arbitrary];
            self.arbitrary += 1;
            Ok(bits(
                if request.bits == 32 {
                    raw & u64::from(u32::MAX)
                } else {
                    raw
                },
                request.bits,
            ))
        }
    }
}
impl OpaqueEnvironment for Environment {
    fn invoke_opaque(
        &mut self,
        _: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        panic!("STILP has explicit semantics")
    }
}
impl FloatingPointEnvironment for Environment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        panic!("STILP has no FP")
    }
}
fn execute<E: ReferenceEnvironment>(
    environment: &mut E,
    insn: &FarmInsn,
    program: &SemProgram,
    replay: bool,
) -> ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(environment, ReferenceEmitterConfig::default());
    let control = if replay {
        let mut rtl = architectura::ir::RtlEmitter::new();
        let control = run(&mut rtl, insn, program);
        let mut fragment = rtl.finish(control);
        fragment
            .optimize(architectura::ir::OptimizeConfig::default())
            .unwrap();
        fragment
            .replay_with_values(&mut emitter)
            .unwrap()
            .into_control()
    } else {
        run(&mut emitter, insn, program)
    };
    emitter.finish_vm(Ok(control))
}

#[test]
fn stilp_decodes_all_registers_widths_and_addressing_forms_without_alias_confusion() {
    let context = context();
    for width in [32, 64] {
        for pre in [false, true] {
            for n in 0..32 {
                for t in 0..32 {
                    for t2 in 0..32 {
                        let word: u32 = 0x1900_0800
                            | (if width == 64 { 3 } else { 2 }) << 30
                            | t2 << 16
                            | (if pre { 0 } else { 1 }) << 12
                            | n << 5
                            | t;
                        let insn = Farm64Decoder
                            .decode(&word.to_le_bytes(), 0x1000, &context)
                            .unwrap()
                            .instruction;
                        assert_eq!(
                            architectura::arm64::decode::sem_index(insn.instruction())
                                .unwrap()
                                .get(),
                            500
                        );
                        for (op, cid) in [(0, t), (1, t2)] {
                            let OperandView::Register(reg) = insn.operand(op) else {
                                panic!()
                            };
                            assert_eq!(reg.id.cid, if cid == 31 { regmap::XZR } else { cid });
                            assert_eq!(reg.bits, width);
                        }
                        let OperandView::Memory(memory) = insn.operand(2) else {
                            panic!()
                        };
                        assert_eq!(memory.base.unwrap().id.cid, n);
                        assert_eq!(memory.size_bits, width * 2);
                        assert_eq!(
                            memory.displacement,
                            if pre { -(i64::from(width) / 4) } else { 0 }
                        );
                        assert_eq!(memory.writeback != Writeback::None, pre);
                    }
                }
            }
        }
    }
}

#[test]
fn stilp_sources_overlap_choices_order_and_partial_faults_match_independent_oracles() {
    for width in [32, 64] {
        for pre in [false, true] {
            for (n, t, t2) in [
                (2, 0, 1),
                (0, 0, 1),
                (1, 0, 1),
                (0, 0, 0),
                (2, 0, 0),
                (31, 31, 31),
                (31, 0, 31),
            ] {
                let overlap = pre && n != 31 && (n == t || n == t2);
                for selection in 0..if overlap { 4 } else { 1 } {
                    for units in [Units::Members, Units::Whole, Units::Bytes] {
                        // SP alignment is checked before address generation. The
                        // byte-splitting cases use an unaligned general-purpose base.
                        if n == 31 && matches!(units, Units::Bytes) {
                            continue;
                        }
                        let base = BASE + u64::from(matches!(units, Units::Bytes));
                        let member_bytes = usize::from(width / 8);
                        let offsets: Vec<usize> = match units {
                            Units::Whole => vec![0],
                            Units::Members => {
                                if pre {
                                    vec![member_bytes, 0]
                                } else {
                                    vec![0, member_bytes]
                                }
                            }
                            Units::Bytes => {
                                if pre {
                                    (member_bytes..2 * member_bytes)
                                        .rev()
                                        .chain((0..member_bytes).rev())
                                        .collect()
                                } else {
                                    (0..member_bytes)
                                        .rev()
                                        .chain((member_bytes..2 * member_bytes).rev())
                                        .collect()
                                }
                            }
                        };
                        for fault_after in [None, Some(0), Some(offsets.len() - 1)] {
                            for program in [&programs::STILP, authored()] {
                                for replay in [false, true] {
                                    let mut environment =
                                        Environment::new(n, selection, units, fault_after);
                                    let insn = decoded(width, n, t, t2, pre);
                                    let execution =
                                        execute(&mut environment, &insn, program, replay);
                                    let taken = !overlap || selection < 2;
                                    assert_eq!(environment.selectors, usize::from(overlap));
                                    assert_eq!(environment.calls, usize::from(taken));
                                    let undefined = overlap && selection == 2;
                                    let faulted = taken && fault_after.is_some();
                                    if undefined || faulted {
                                        assert!(
                                            matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
                                    if exit.kind == if undefined { programs::AARCH64_UNDEFINED_INSTRUCTION } else { FAULT })
                                        );
                                    } else {
                                        assert!(
                                            matches!(
                                                execution.completion,
                                                Ok(ReferenceCompletion::Control(_))
                                            ),
                                            "{:?}",
                                            execution.completion
                                        );
                                    }
                                    let mut expected_sources = [0u64; 2];
                                    let mut unknown_index = 0;
                                    for (i, cid) in [t, t2].into_iter().enumerate() {
                                        let raw = if cid == 31 {
                                            0
                                        } else if cid == n {
                                            base
                                        } else {
                                            initial_register(cid, n)
                                        };
                                        let unknown = overlap && selection == 1 && cid == n;
                                        expected_sources[i] = if unknown {
                                            let raw = ARBITRARY[unknown_index];
                                            unknown_index += 1;
                                            raw
                                        } else {
                                            raw
                                        };
                                    }
                                    let bytes: Vec<u8> = expected_sources
                                        .into_iter()
                                        .flat_map(|raw| raw.to_le_bytes()[..member_bytes].to_vec())
                                        .collect();
                                    let addr = if pre { base - (width / 4) as u64 } else { base };
                                    let completed = if taken {
                                        fault_after.unwrap_or(offsets.len())
                                    } else {
                                        0
                                    };
                                    let mut expected = [0xa5; 64];
                                    for &offset in offsets.iter().take(completed) {
                                        let len = match units {
                                            Units::Whole => bytes.len(),
                                            Units::Members => member_bytes,
                                            Units::Bytes => 1,
                                        };
                                        for i in offset..offset + len {
                                            expected[(addr - (BASE - 32)) as usize + i] = bytes[i];
                                        }
                                    }
                                    for (i, byte) in expected.into_iter().enumerate() {
                                        assert_eq!(environment.concrete.memory_byte(AddrSpace::Data,
                                    &bits(BASE - 32 + i as u64, 64)), Some(byte),
                                    "width={width} pre={pre} regs={n}/{t}/{t2} choice={selection} unit={units:?} fault={fault_after:?} replay={replay}");
                                    }
                                    assert_eq!(
                                        environment.completion_order,
                                        offsets
                                            .iter()
                                            .take(completed)
                                            .map(|o| *o as u16)
                                            .collect::<Vec<_>>()
                                    );
                                    assert_eq!(
                                        execution.outcome.state_delta.memory.len(),
                                        completed
                                    );
                                    assert_eq!(
                                        execution.outcome.state_delta.registers.len(),
                                        usize::from(taken && !faulted && pre)
                                    );
                                    for cid in 0..=31 {
                                        let expected = if cid == n && taken && !faulted && pre {
                                            addr
                                        } else if cid == n {
                                            base
                                        } else {
                                            initial_register(cid, n)
                                        };
                                        assert_eq!(
                                            environment.concrete.register(regmap::gpr(cid, 64)),
                                            Some(&bits(expected, 64))
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rcpc3_stock_environment_rejects_guest_policy_before_register_reads_or_mutation() {
    for width in [32, 64] {
        for pre in [false, true] {
            for (insn, program, entry) in [
                (
                    decoded(width, 2, 0, 1, pre),
                    &programs::STILP,
                    &ARM64_SEMANTICS[500],
                ),
                (
                    decoded(width, 2, 0, 1, pre),
                    authored(),
                    &ARM64_SEMANTICS[500],
                ),
                (
                    decoded_load(width, 2, 0, 1, pre),
                    &programs::LDIAPP,
                    &ARM64_SEMANTICS[501],
                ),
                (
                    decoded_load(width, 2, 0, 1, pre),
                    authored_load(),
                    &ARM64_SEMANTICS[501],
                ),
            ] {
                for replay in [false, true] {
                    let mut environment =
                        ConcreteEnvironment::new().with_sequential_atomic_accesses();
                    let mut emitter =
                        ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
                    let execution = if replay {
                        let mut rtl = architectura::ir::RtlEmitter::new();
                        let control = run(&mut rtl, &insn, program);
                        let mut fragment = rtl.finish(control);
                        fragment
                            .optimize(architectura::ir::OptimizeConfig::default())
                            .unwrap();
                        assert!(fragment.replay_with_values(&mut emitter).is_err());
                        emitter.finish_vm(Ok(architectura_core::SemanticControl::fallthrough(
                            architectura_core::DecodeTransitionIntent::Preserve,
                            architectura_core::SemanticFidelity::exact(
                                architectura_core::ObservableFacets::MEMORY,
                                architectura_core::DeterminismClass::Deterministic,
                            ),
                        )
                        .unwrap()))
                    } else {
                        let result = vm::run(
                            program,
                            &mut LiftCtx {
                                emitter: &mut emitter,
                                arch: &ARM64_MANIFEST,
                                mode: A64,
                                profile: profile_of(A64).unwrap(),
                                insn_va: insn.address(),
                                next_va: insn.next_address(),
                                image: None,
                                binary_mode: BinaryMode::Image,
                                arch_state: &mut NoState,
                            },
                            &insn,
                            entry,
                        );
                        assert!(result.is_err());
                        emitter.finish_vm(result)
                    };
                    assert!(execution.outcome.events.is_empty());
                    assert!(execution.outcome.state_delta.registers.is_empty());
                    assert!(execution.outcome.state_delta.memory.is_empty());
                }
            }
        }
    }
}

#[test]
fn stilp_w_sources_do_not_truncate_the_full_address_writeback_parent() {
    let base = 0x0000_1234_0000_4000u64;
    for width in [32, 64] {
        for selection in [0, 1] {
            for program in [&programs::STILP, authored()] {
                for replay in [false, true] {
                    let mut environment = Environment::new(0, selection, Units::Members, None);
                    environment
                        .concrete
                        .set_register(regmap::gpr(0, 64), bits(base, 64))
                        .unwrap();
                    environment
                        .concrete
                        .set_register(regmap::gpr(0, 32), bits(base & u64::from(u32::MAX), 32))
                        .unwrap();
                    let address = base - u64::from(width / 4);
                    environment
                        .concrete
                        .initialize_memory_bytes(AddrSpace::Data, &bits(address, 64), &[0xa5; 16])
                        .unwrap();
                    let execution = execute(
                        &mut environment,
                        &decoded(width, 0, 0, 1, true),
                        program,
                        replay,
                    );
                    assert!(matches!(
                        execution.completion,
                        Ok(ReferenceCompletion::Control(_))
                    ));
                    assert_eq!(
                        environment.concrete.register(regmap::gpr(0, 64)),
                        Some(&bits(address, 64))
                    );
                    let source = if selection == 0 { base } else { ARBITRARY[0] };
                    for (i, byte) in source
                        .to_le_bytes()
                        .into_iter()
                        .take(usize::from(width / 8))
                        .enumerate()
                    {
                        assert_eq!(
                            environment
                                .concrete
                                .memory_byte(AddrSpace::Data, &bits(address + i as u64, 64)),
                            Some(byte)
                        );
                    }
                    assert_eq!(execution.outcome.state_delta.registers[0].value.bits(), 64);
                }
            }
        }
    }
}

fn authored_load() -> &'static SemProgram {
    static PROGRAM: OnceLock<SemProgram> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let unit = Box::leak(Box::new(
            architectura_lang::compile_with_loader(
                "rcpc_pair.asem",
                include_str!("../../architectura/semantics/arm64/rcpc_pair.asem"),
                &architectura_lang::RegisterEnv::new(),
                &architectura_lang::FileLoader::new(
                    "rcpc_pair.asem",
                    std::path::Path::new(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../architectura/semantics/arm64/rcpc_pair.asem"
                    )),
                ),
            )
            .unwrap_or_else(|d| panic!("{}", d.render())),
        ));
        unit.programs
            .iter()
            .find(|p| p.route == "LDIAPP")
            .unwrap()
            .program
            .as_program()
    })
}
fn decoded_load(width: u16, n: u32, t: u32, t2: u32, post: bool) -> FarmInsn {
    let word: u32 = 0x1940_0800
        | (if width == 64 { 3 } else { 2 }) << 30
        | t2 << 16
        | (if post { 0 } else { 1 }) << 12
        | n << 5
        | t;
    Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, &context())
        .unwrap()
        .instruction
}
const UNKNOWN_BASE: u64 = 0xfedc_0123_7654_abcd;
const LOADED_BYTES: [u8; 16] = [
    0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
];
struct LoadEnvironment {
    base: Environment,
    width: u16,
    same_pair: bool,
    expected_key: Option<architectura_core::ChoiceKey>,
    ordering: MemoryOrdering,
}
impl RegisterEnvironment for LoadEnvironment {
    fn read_register(&mut self, reg: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.base.read_register(reg)
    }
    fn write_register(
        &mut self,
        reg: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.base.write_register(reg, value, policy)
    }
}
impl MemoryEnvironment for LoadEnvironment {
    fn preflight_guest_atomicity(
        &self,
        policy: GuestAtomicityPolicy,
    ) -> Result<(), EnvironmentError> {
        assert_eq!(policy, programs::A64_RCPC3_PAIR_LOW_FIRST);
        Ok(())
    }
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.base.calls += 1;
        assert_eq!(request.data_width_bits, self.width * 2);
        assert_eq!(request.ordering, self.ordering);
        assert_eq!(request.endian, MemoryEndian::Little);
        assert_eq!(
            request.atomicity,
            Atomicity::GuestDefined {
                policy: programs::A64_RCPC3_PAIR_LOW_FIRST,
                group: None,
            }
        );
        let half = self.width / 8;
        match self.base.units {
            Units::Members => assert_eq!(address.low_u64() % u64::from(half), 0),
            Units::Whole => assert!(address.low_u64() % 16 + u64::from(half * 2) <= 16),
            Units::Bytes => assert_ne!(address.low_u64() % u64::from(half), 0),
        }
        let spans: Vec<(u16, u16)> = match self.base.units {
            Units::Whole => vec![(0, half * 2)],
            Units::Members => vec![(0, half), (half, half)],
            Units::Bytes => (0..half)
                .rev()
                .chain((half..half * 2).rev())
                .map(|i| (i, 1))
                .collect(),
        };
        let mut value = 0u128;
        for (index, (offset, len)) in spans.into_iter().enumerate() {
            if self.base.fault_after == Some(index) {
                return Err(EnvironmentError::architectural_memory_fault(
                    FAULT,
                    MemoryAccessKind::Load,
                    1,
                ));
            }
            for i in offset..offset + len {
                let byte = self
                    .base
                    .concrete
                    .memory_byte(
                        AddrSpace::Data,
                        &bits(address.low_u64().wrapping_add(u64::from(i)), 64),
                    )
                    .unwrap();
                value |= u128::from(byte) << (i * 8);
            }
            self.base.completion_order.push(offset);
        }
        Ok(BitVector::from_u128(value, self.width * 2).unwrap())
    }
    fn store_memory(
        &mut self,
        _: &BitVector,
        _: &BitVector,
        _: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        panic!("LDIAPP never stores")
    }
}
impl ChoiceEnvironment for LoadEnvironment {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        _: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        let request = spec.request;
        if request.kind == ChoiceKind::ConstrainedUnpredictable {
            assert_eq!(request.correlation, self.expected_key);
            if request.correlation == Some(programs::LDIAPP_RT_CHOICE_KEY) {
                let architectura_core::ChoiceDomainRef::Finite(values) = request.domain else {
                    panic!()
                };
                assert_eq!(values.len(), 3);
            }
            self.base.selectors += 1;
            Ok(bits(self.base.selection, request.bits))
        } else {
            assert_eq!(request.kind, ChoiceKind::Unspecified);
            let value = if self.same_pair && self.base.arbitrary == 0 {
                let mask = if self.width == 64 {
                    u64::MAX
                } else {
                    u64::from(u32::MAX)
                };
                u128::from(ARBITRARY[0] & mask) | (u128::from(ARBITRARY[1] & mask) << self.width)
            } else {
                u128::from(UNKNOWN_BASE)
            };
            self.base.arbitrary += 1;
            Ok(BitVector::from_u128(value, request.bits).unwrap())
        }
    }
}
impl OpaqueEnvironment for LoadEnvironment {
    fn invoke_opaque(
        &mut self,
        _: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        panic!("LDIAPP is explicit")
    }
}
impl FloatingPointEnvironment for LoadEnvironment {
    fn evaluate_fp(&mut self, _: &FloatingPointRequest) -> Result<BitVector, EnvironmentError> {
        panic!("LDIAPP has no FP")
    }
}

#[test]
fn ldiapp_all_registers_widths_and_forms_decode_to_appended_route() {
    let ctx = context();
    for width in [32, 64] {
        for post in [false, true] {
            for n in 0..32 {
                for t in 0..32 {
                    for t2 in 0..32 {
                        let word: u32 = 0x1940_0800
                            | (if width == 64 { 3 } else { 2 }) << 30
                            | t2 << 16
                            | (if post { 0 } else { 1 }) << 12
                            | n << 5
                            | t;
                        let insn = Farm64Decoder
                            .decode(&word.to_le_bytes(), 0x1000, &ctx)
                            .unwrap()
                            .instruction;
                        assert_eq!(
                            architectura::arm64::decode::sem_index(insn.instruction())
                                .unwrap()
                                .get(),
                            501
                        );
                        for (op, cid) in [(0, t), (1, t2)] {
                            let OperandView::Register(reg) = insn.operand(op) else {
                                panic!()
                            };
                            assert_eq!(reg.id.cid, if cid == 31 { regmap::XZR } else { cid });
                            assert_eq!(reg.bits, width);
                        }
                        let OperandView::Memory(mem) = insn.operand(2) else {
                            panic!()
                        };
                        assert_eq!(mem.base.unwrap().id.cid, n);
                        assert_eq!(mem.size_bits, width * 2);
                        assert_eq!(mem.writeback != Writeback::None, post);
                        assert_eq!(
                            mem.displacement,
                            if post { i64::from(width) / 4 } else { 0 }
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn ldiapp_order_overlap_and_faults_match_independent_state_oracle() {
    for width in [32, 64] {
        for post in [false, true] {
            for (n, t, t2) in [
                (2, 0, 1),
                (0, 0, 1),
                (1, 0, 1),
                (0, 0, 0),
                (2, 0, 0),
                (31, 31, 31),
                (31, 0, 31),
                (2, 31, 1),
                (2, 0, 31),
            ] {
                let wb_overlap = post && n != 31 && (n == t || n == t2);
                let same = t == t2;
                let key = match (wb_overlap, same) {
                    (true, true) => Some(programs::LDIAPP_JOINT_CHOICE_KEY),
                    (true, false) => Some(programs::LDIAPP_WB_CHOICE_KEY),
                    (false, true) => Some(programs::LDIAPP_RT_CHOICE_KEY),
                    (false, false) => None,
                };
                let count = match (wb_overlap, same) {
                    (true, true) => 8,
                    (true, false) => 4,
                    (false, true) => 3,
                    _ => 1,
                };
                for selection in 0..count {
                    // Independent decoding of architectural WB and RT outcomes.
                    let (wb, rt) = if wb_overlap && same {
                        if selection < 6 {
                            (selection / 3, selection % 3)
                        } else {
                            (selection - 4, 0)
                        }
                    } else if wb_overlap {
                        (selection, 3)
                    } else {
                        (4, if same { selection } else { 3 })
                    };
                    let undef = wb == 2 || (wb < 2 || wb == 4) && rt == 1;
                    let taken = !undef && wb != 3 && rt != 2;
                    for (units, root_base) in [Units::Members, Units::Whole, Units::Bytes]
                        .into_iter()
                        .flat_map(|units| {
                            [BASE, 0x0000_1234_0000_4000u64].map(|base| (units, base))
                        })
                    {
                        if n == 31 && matches!(units, Units::Bytes) {
                            continue;
                        }
                        let base = root_base + u64::from(matches!(units, Units::Bytes));
                        let half = width / 8;
                        let offsets: Vec<u16> = match units {
                            Units::Whole => vec![0],
                            Units::Members => vec![0, half],
                            Units::Bytes => (0..half).rev().chain((half..half * 2).rev()).collect(),
                        };
                        for fault_after in [None, Some(0), Some(offsets.len() - 1)] {
                            for program in [&programs::LDIAPP, authored_load()] {
                                for replay in [false, true] {
                                    let mut env = LoadEnvironment {
                                        base: Environment::new(n, selection, units, fault_after),
                                        width,
                                        same_pair: same,
                                        expected_key: key,
                                        ordering: if t == 31 && t2 == 31 {
                                            MemoryOrdering::Relaxed
                                        } else {
                                            MemoryOrdering::AcquirePerLocation
                                        },
                                    };
                                    env.base
                                        .concrete
                                        .set_register(regmap::gpr(n, 64), bits(base, 64))
                                        .unwrap();
                                    env.base
                                        .concrete
                                        .set_register(
                                            regmap::gpr(n, 32),
                                            bits(base & u64::from(u32::MAX), 32),
                                        )
                                        .unwrap();
                                    env.base
                                        .concrete
                                        .initialize_memory_bytes(
                                            AddrSpace::Data,
                                            &bits(base, 64),
                                            &LOADED_BYTES,
                                        )
                                        .unwrap();
                                    let execution = execute(
                                        &mut env,
                                        &decoded_load(width, n, t, t2, post),
                                        program,
                                        replay,
                                    );
                                    let faulted = taken && fault_after.is_some();
                                    if undef || faulted {
                                        assert!(
                                            matches!(execution.completion, Ok(ReferenceCompletion::ArchitecturalExit(exit))
                                    if exit.kind == if undef {programs::AARCH64_UNDEFINED_INSTRUCTION} else {FAULT})
                                        );
                                    } else {
                                        assert!(
                                            matches!(
                                                execution.completion,
                                                Ok(ReferenceCompletion::Control(_))
                                            ),
                                            "{:?}",
                                            execution.completion
                                        );
                                    }
                                    assert_eq!(env.base.selectors, usize::from(key.is_some()));
                                    assert_eq!(env.base.calls, usize::from(taken));
                                    let completed = if taken {
                                        fault_after.unwrap_or(offsets.len())
                                    } else {
                                        0
                                    };
                                    assert_eq!(env.base.completion_order, offsets[..completed]);
                                    assert!(execution.outcome.state_delta.memory.is_empty());
                                    let mut expected: Vec<u64> = (0..=31)
                                        .map(|cid| {
                                            if cid == n {
                                                base
                                            } else {
                                                initial_register(cid, n)
                                            }
                                        })
                                        .collect();
                                    if taken && !faulted {
                                        for (i, cid) in [t, t2].into_iter().enumerate() {
                                            if cid == 31 {
                                                continue;
                                            }
                                            let raw = if rt == 0 {
                                                ARBITRARY[i]
                                            } else {
                                                let start = i * usize::from(half);
                                                let mut bytes = [0u8; 8];
                                                bytes[..usize::from(half)].copy_from_slice(
                                                    &LOADED_BYTES[start..start + usize::from(half)],
                                                );
                                                u64::from_le_bytes(bytes)
                                            };
                                            expected[cid as usize] = if width == 32 {
                                                raw & u64::from(u32::MAX)
                                            } else {
                                                raw
                                            };
                                        }
                                        if wb == 1 {
                                            expected[n as usize] = UNKNOWN_BASE;
                                        } else if post && wb == 4 {
                                            expected[n as usize] = base + u64::from(width / 4);
                                        }
                                    }
                                    for cid in 0..=31 {
                                        assert_eq!(env.base.concrete.register(regmap::gpr(cid,64)),Some(&bits(expected[cid as usize],64)),
                                    "width={width} post={post} regs={n}/{t}/{t2} selection={selection} unit={units:?} fault={fault_after:?} replay={replay}");
                                    }
                                    if !taken || faulted {
                                        assert!(execution.outcome.state_delta.registers.is_empty());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn ldiapp_portable_and_rust_output_preserve_finite_choices_and_register_predicate() {
    let unit = architectura_lang::compile_with_loader(
        "pair.asem",
        include_str!("../../architectura/semantics/arm64/rcpc_pair.asem"),
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            "pair.asem",
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/rcpc_pair.asem"
            )),
        ),
    )
    .unwrap();
    let wire =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    let rust = architectura_lang::emit::render_module("pair.asem", &unit).unwrap();
    assert!(emitted::contains(
        &rust,
        "OperandsSameRegister { left: 0, right: 1 }"
    ));
    assert!(emitted::contains(&rust, "ChoiceDomain::Finite"));
    for width in [32, 64] {
        for post in [false, true] {
            for (n, t, t2) in [(2, 0, 1), (0, 0, 1), (0, 0, 0), (2, 0, 0), (31, 31, 31)] {
                let insn = decoded_load(width, n, t, t2, post);
                let report = loaded
                    .iter()
                    .find(|p| p.route == "LDIAPP")
                    .unwrap()
                    .program
                    .verify_for_insn(&insn, &ARM64_SEMANTICS[501])
                    .unwrap();
                assert_eq!(
                    report.guest_atomicity_policies,
                    [programs::A64_RCPC3_PAIR_LOW_FIRST]
                );
            }
        }
    }
    for values in ["", "-1, 1, 2", "0, 1, 4", "0, 1,"] {
        let invalid = include_str!("../../architectura/semantics/arm64/rcpc_pair.asem")
            .replace("values(0, 1, 2)", &format!("values({values})"));
        assert!(architectura_lang::compile_with_loader(
            "bad.asem",
            &invalid,
            &architectura_lang::RegisterEnv::new(),
            &architectura_lang::FileLoader::new(
                "bad.asem",
                std::path::Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../architectura/semantics/arm64/rcpc_pair.asem"
                ))
            )
        )
        .is_err());
    }
    for indices in ["-1, 1", "0, 256"] {
        let invalid = include_str!("../../architectura/semantics/arm64/rcpc_pair.asem").replace(
            "operands_same_register(0, 1)",
            &format!("operands_same_register({indices})"),
        );
        assert!(architectura_lang::compile_with_loader(
            "bad.asem",
            &invalid,
            &architectura_lang::RegisterEnv::new(),
            &architectura_lang::FileLoader::new(
                "bad.asem",
                std::path::Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../architectura/semantics/arm64/rcpc_pair.asem"
                ))
            )
        )
        .is_err());
    }
}
