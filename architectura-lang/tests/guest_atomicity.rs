//! Guest policy and compound group metadata at the portable/Rust boundaries.
use architectura_core::vm::{EffectSpecRef, ImmExprRef, MemoryContractSpec, MicroOpRef};
use architectura_core::vm_owned::OwnedMicroOp;
use architectura_core::{
    AddrSpace, Architecture, AtomicAccess, AtomicDomain, AtomicGroupId, AtomicGroupMembership,
    AtomicInterleaving, AtomicScope, AtomicUnit, Atomicity, GuestAtomicityPolicy, MemoryOrdering,
    MemoryPrivilegePolicy, MemoryVolatility, ResourceLimits, SemProgramBuilder,
};

#[path = "support/emitted.rs"]
mod emitted;

#[test]
fn authored_guest_policies_preserve_all_memory_qualifiers_and_guard_kinds() {
    for qualifier in [
        "guest_atomicity(1, 19)",
        "ordered release guest_atomicity(1, 19, 41, 1, 2)",
        "volatile acquire_per_location guest_atomicity(1, 19, 41, 0, 2)",
        "unprivileged ordered acquire guest_atomicity(1, 19)",
    ] {
        for transfer in [
            format!("let loaded = load(address) : bits<64> {qualifier};"),
            format!("store(address, value) {qualifier};"),
            format!("let loaded = load_cond(address, predicate) : bits<64> {qualifier};"),
            format!("store_cond(address, value, predicate) {qualifier};"),
        ] {
            let source = format!("language asem 1.0; module test.policy; pattern POLICY {{ let address = const 16384 : bits<64>; let value = const 42 : bits<64>; let predicate = const 0 : bits<1>; {transfer} finish fallthrough; }}");
            let unit = architectura_lang::compile("policy.asem", &source).unwrap();
            assert_eq!(
                unit.programs[0].program.report().guest_atomicity_policies,
                [GuestAtomicityPolicy::new(Architecture::ARM64, 19)]
            );
            let contract = unit.programs[0]
                .program
                .ops()
                .iter()
                .find_map(|op| match op {
                    MicroOpRef::LoadContract { contract, .. }
                    | MicroOpRef::StoreContract { contract, .. }
                    | MicroOpRef::LoadContractCond { contract, .. }
                    | MicroOpRef::StoreContractCond { contract, .. } => Some(*contract),
                    _ => None,
                })
                .unwrap();
            assert!(matches!(contract.atomicity, Atomicity::GuestDefined { .. }));
            assert_eq!(
                contract.privilege == MemoryPrivilegePolicy::Unprivileged,
                qualifier.starts_with("unprivileged")
            );
            assert_eq!(
                contract.volatility == MemoryVolatility::Volatile,
                qualifier.starts_with("volatile")
            );
            let wire = architectura_lang::package::encode(
                &architectura_lang::package::build_package(&unit),
            );
            let loaded =
                architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
            assert!(loaded[0].program.owned().ops.iter().any(|op| match op {
                OwnedMicroOp::LoadContract {
                    contract: retained, ..
                }
                | OwnedMicroOp::StoreContract {
                    contract: retained, ..
                }
                | OwnedMicroOp::LoadContractCond {
                    contract: retained, ..
                }
                | OwnedMicroOp::StoreContractCond {
                    contract: retained, ..
                } => *retained == contract,
                _ => false,
            }));
            let rust = architectura_lang::emit::render_module("policy.asem", &unit).unwrap();
            assert!(emitted::contains(
                &rust,
                "GuestAtomicityPolicy::new(architectura_core::Architecture(1), 19)"
            ));
        }
    }
}

#[test]
fn guest_policy_fields_and_group_membership_are_bounded() {
    for fields in [
        "65536, 19",
        "1, 4294967296",
        "1, 19, 4294967296, 0, 2",
        "1, 19, 41, 65536, 2",
        "1, 19, 41, 0, 65536",
        "1, 19, 41, 0, 0",
        "1, 19, 41, 2, 2",
        "1, 19, 41",
        "1, 19, 41, 0",
        "-1, 19",
    ] {
        let source = format!("language asem 1.0; module test.policy; pattern POLICY {{ let address = const 0 : bits<64>; let value = load(address) : bits<64> guest_atomicity({fields}); finish fallthrough; }}");
        assert!(
            architectura_lang::compile("policy.asem", &source).is_err(),
            "{fields}"
        );
    }
    let source = "language asem 1.0; module test.policy; pattern POLICY { let address = const 0 : bits<64>; let value = load(address) : bits<64> guest_atomicity(65535, 4294967295, 4294967295, 65534, 65535); finish fallthrough; }";
    assert!(architectura_lang::compile("policy.asem", source).is_ok());
}

struct EmptyInsn;
impl architectura_core::InsnView for EmptyInsn {
    fn operand_count(&self) -> usize {
        0
    }
    fn operand(&self, _: usize) -> architectura_core::OperandView {
        panic!("no operands")
    }
    fn operand_width(&self) -> u16 {
        64
    }
    fn flow_control(&self) -> architectura_core::FlowClass {
        architectura_core::FlowClass::Sequential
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
}

#[test]
fn unsupported_guest_policy_prevents_prior_register_writes_in_native_and_rtl_execution() {
    use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST};
    use architectura::ir::{OptimizeConfig, RtlEmitter};
    use architectura::reference::{
        BitVector, ConcreteEnvironment, ReferenceEmitter, ReferenceEmitterConfig,
    };
    use architectura_core::{BinaryMode, LiftCtx, NoState, SemEntry};
    let unit = architectura_lang::compile("policy.asem", "language asem 1.0; module test.policy; register X0 = physical 0 arch 1; pattern POLICY { let address = const 16384 : bits<64>; let value = const 42 : bits<64>; write reg X0 <- value : bits<64>; let loaded = load(address) : bits<64> guest_atomicity(1, 19); finish fallthrough; }").unwrap();
    let program = unit.programs[0].program.clone().leak_static();
    fn context<'a, E: architectura_core::IrEmitter>(
        emitter: &'a mut E,
        state: &'a mut NoState,
    ) -> LiftCtx<'a, E> {
        LiftCtx {
            emitter,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: state,
        }
    }
    for replay in [false, true] {
        let mut env = ConcreteEnvironment::new().with_sequential_atomic_accesses();
        env.set_register(regmap::gpr(0, 64), BitVector::from_u64(0x1234, 64).unwrap())
            .unwrap();
        let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
        let mut state = NoState;
        if replay {
            let mut rtl = RtlEmitter::new();
            let control = architectura_core::vm::run(
                program,
                &mut context(&mut rtl, &mut state),
                &EmptyInsn,
                &SemEntry::native("POLICY"),
            )
            .unwrap();
            let mut fragment = rtl.finish(control);
            fragment.optimize(OptimizeConfig::default()).unwrap();
            assert!(fragment.replay(&mut emitter).is_err());
            let nop = architectura_core::SemProgram::new(
                0,
                &[MicroOpRef::Return(EffectSpecRef::FallThrough)],
            );
            let control = architectura_core::vm::run(
                &nop,
                &mut context(&mut emitter, &mut state),
                &EmptyInsn,
                &SemEntry::native("NOP"),
            )
            .unwrap();
            let result = emitter.finish_vm(Ok(control));
            assert!(result.outcome.events.is_empty());
        } else {
            let error = architectura_core::vm::run(
                program,
                &mut context(&mut emitter, &mut state),
                &EmptyInsn,
                &SemEntry::native("POLICY"),
            )
            .unwrap_err();
            assert!(error.to_string().contains("guest atomicity policy"));
            let result = emitter.finish_vm(Err(error));
            assert!(result.outcome.events.is_empty());
        }
        assert_eq!(env.register(regmap::gpr(0, 64)).unwrap().low_u64(), 0x1234);
    }
}

#[test]
fn guest_atomicity_and_fixed_groups_survive_portable_programs_and_rust_emission() {
    let group = AtomicGroupMembership {
        group: AtomicGroupId(41),
        member_index: 1,
        member_count: 2,
    };
    let policy = GuestAtomicityPolicy::new(Architecture::ARM64, 19);
    for atomicity in [
        Atomicity::GuestDefined {
            policy,
            group: Some(group),
        },
        Atomicity::GuestDefined {
            policy,
            group: None,
        },
        Atomicity::Atomic(AtomicAccess {
            unit: AtomicUnit::Access,
            scope: AtomicScope::System,
            domain: AtomicDomain::FullSystem,
            group: Some(group),
            interleaving: AtomicInterleaving::GroupIndivisible,
        }),
    ] {
        let mut unit = architectura_lang::compile(
            "policy.asem",
            "language asem 1.0; module test.policy; pattern POLICY { finish fallthrough; }",
        )
        .unwrap();
        let contract = MemoryContractSpec {
            space: AddrSpace::Data,
            volatility: MemoryVolatility::NonVolatile,
            ordering: MemoryOrdering::Release,
            atomicity,
            privilege: MemoryPrivilegePolicy::Current,
        };
        let mut builder = SemProgramBuilder::new();
        let address = builder
            .constant(ImmExprRef::Lit(0x4000), ImmExprRef::Lit(64))
            .unwrap();
        let value = builder
            .constant(ImmExprRef::Lit(7), ImmExprRef::Lit(32))
            .unwrap();
        builder
            .push_untyped(MicroOpRef::StoreContract {
                addr: address.slot(),
                src: value.slot(),
                contract,
            })
            .unwrap();
        builder.terminate(EffectSpecRef::FallThrough).unwrap();
        unit.programs[0].program = builder.finish().unwrap();
        let wire =
            architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
        let loaded =
            architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
        assert!(
            matches!(loaded[0].program.owned().ops[2], OwnedMicroOp::StoreContract { contract: retained, .. } if retained == contract)
        );
        let rust = architectura_lang::emit::render_module("policy.asem", &unit).unwrap();
        if let Atomicity::GuestDefined { group, .. } = atomicity {
            assert!(emitted::contains(
                &rust,
                "GuestAtomicityPolicy::new(architectura_core::Architecture(1), 19)"
            ));
            assert!(emitted::contains(&rust, "Atomicity::GuestDefined"));
            if group.is_none() {
                assert!(emitted::contains(&rust, "group: None"));
            }
        }
        if !matches!(atomicity, Atomicity::GuestDefined { group: None, .. }) {
            assert!(emitted::contains(
                &rust,
                "AtomicGroupId(41), member_index: 1, member_count: 2"
            ));
        }
    }
}
