//! The `switch` terminal and the `volatile [ORDERING]` memory contract on
//! `load`/`store`: parse, lower to the core micro-ops, and emit Rust.

use architectura_core::vm::{EffectSpecRef, MicroOpRef};
use architectura_core::{AddrSpace, MemoryOrdering, MemoryVolatility};

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.extensions;

pattern SWITCH3 {
    let selector = read operand 0 : bits<32>;
    switch selector : bits<32> {
        case 0 to direct(imm_of_operand(1));
        case 1 to direct(imm_of_operand(2));
        case 2 to direct(imm_of_operand(3));
        default to direct(next_addr);
    }
}

pattern VOLATILE_LOAD {
    let address = read operand 1 : bits<64>;
    let value = load(address) : bits<32> volatile acquire;
    write operand 0 <- value;
    finish fallthrough;
}

pattern VOLATILE_STORE {
    let address = read operand 0 : bits<64>;
    let value = read operand 1 : bits<32>;
    store(address, value) volatile release;
    finish fallthrough;
}

pattern VOLATILE_PLAIN {
    let address = read operand 0 : bits<64>;
    let value = load(address) : bits<8> volatile;
    write operand 1 <- value;
    finish fallthrough;
}
"#;

#[test]
fn limited_region_memory_contracts_round_trip_without_strengthening() {
    for (keyword, ordering) in [
        (
            "acquire_limited_region",
            MemoryOrdering::AcquireLimitedRegion,
        ),
        (
            "release_limited_region",
            MemoryOrdering::ReleaseLimitedRegion,
        ),
        (
            "relaxed_limited_region",
            MemoryOrdering::RelaxedLimitedRegion,
        ),
    ] {
        let source = format!(
            r#"language asem 1.0; module test.lor;
pattern LOAD {{
    let address = read operand 1 : bits<64>;
    let value = load(address) : bits<32> ordered {keyword};
    write operand 0 <- value;
    finish fallthrough;
}}
pattern STORE {{
    let address = read operand 1 : bits<64>;
    let value = read operand 0 : bits<32>;
    store(address, value) ordered {keyword};
    finish fallthrough;
}}"#
        );
        let module = architectura_lang::compile("lor.asem", &source).unwrap();
        assert!(
            matches!(module.programs[0].program.ops()[1], MicroOpRef::LoadContract { contract, .. } if contract.ordering == ordering)
        );
        assert!(
            matches!(module.programs[1].program.ops()[2], MicroOpRef::StoreContract { contract, .. } if contract.ordering == ordering)
        );
        let rust = architectura_lang::compile_to_rust("lor.asem", &source).unwrap();
        assert!(emitted::contains(
            &rust,
            &format!("MemoryOrdering::{ordering:?}")
        ));
    }
}

#[test]
fn unprivileged_policy_is_independent_of_volatility_and_ordering() {
    for (qualifier, volatile, ordering) in [
        ("unprivileged", false, MemoryOrdering::Unordered),
        ("unprivileged volatile", true, MemoryOrdering::Unordered),
        (
            "unprivileged ordered acquire",
            false,
            MemoryOrdering::Acquire,
        ),
        (
            "unprivileged volatile acquire_per_location",
            true,
            MemoryOrdering::AcquirePerLocation,
        ),
    ] {
        let source = format!(
            r#"language asem 1.0; module test.permissions;
pattern LOAD {{
    let address = read operand 1 : bits<64>;
    let value = load(address) : bits<32> {qualifier};
    write operand 0 <- value;
    finish fallthrough;
}}
pattern STORE {{
    let address = read operand 1 : bits<64>;
    let value = read operand 0 : bits<32>;
    store(address, value) {qualifier};
    finish fallthrough;
}}"#
        );
        let unit = architectura_lang::compile("permissions.asem", &source).unwrap();
        for program in &unit.programs {
            let contract = program
                .program
                .ops()
                .iter()
                .find_map(|op| match op {
                    MicroOpRef::LoadContract { contract, .. }
                    | MicroOpRef::StoreContract { contract, .. } => Some(contract),
                    _ => None,
                })
                .unwrap();
            assert_eq!(
                contract.privilege,
                architectura_core::MemoryPrivilegePolicy::Unprivileged
            );
            assert_eq!(
                contract.volatility,
                if volatile {
                    MemoryVolatility::Volatile
                } else {
                    MemoryVolatility::NonVolatile
                }
            );
            assert_eq!(contract.ordering, ordering);
        }
        let generated = architectura_lang::compile_to_rust("permissions.asem", &source).unwrap();
        assert!(emitted::contains(
            &generated,
            "privilege: architectura_core::MemoryPrivilegePolicy::Unprivileged"
        ));
        assert!(architectura_lang::compile(
            "missing-order.asem",
            &source.replace(qualifier, "unprivileged ordered")
        )
        .is_err());
        assert!(architectura_lang::compile(
            "missing-qualifier.asem",
            &source.replace(qualifier, "unprivileged acquire")
        )
        .is_err());
    }
}

#[test]
fn switch_lowers_to_the_core_terminal_with_exact_cases() {
    let unit = architectura_lang::compile("extensions.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let Some(MicroOpRef::Return(EffectSpecRef::Switch {
        value,
        cases,
        default,
    })) = unit.programs[0].program.ops().last()
    else {
        panic!("SWITCH3 ends in a switch terminal");
    };
    assert_eq!(*value, 0);
    assert_eq!(cases.len(), 3);
    for (index, case) in cases.iter().enumerate() {
        assert_eq!(case.bits(), 32);
        assert_eq!(case.value_limbs(), [index as u64]);
        assert!(matches!(
            case.target(),
            architectura_core::vm::ImmExprRef::ImmOfOperand(operand) if usize::from(operand) == index + 1
        ));
    }
    assert!(matches!(
        default,
        architectura_core::vm::ImmExprRef::NextAddr
    ));

    let rust = architectura_lang::compile_to_rust("extensions.asem", SOURCE).unwrap();
    assert!(emitted::contains(&rust, "EffectSpec::Switch"), "{rust}");
    assert!(
        emitted::contains(&rust, "ControlCaseSpecRef::u64(2, 32, ImmOfOperand(3))"),
        "{rust}"
    );
}

#[test]
fn volatile_accesses_lower_to_contracted_loads_and_stores() {
    let unit = architectura_lang::compile("extensions.asem", SOURCE)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let load = unit.programs[1]
        .program
        .ops()
        .iter()
        .find_map(|op| match op {
            MicroOpRef::LoadContract { contract, .. } => Some(*contract),
            _ => None,
        })
        .expect("VOLATILE_LOAD has a contracted load");
    assert_eq!(load.space, AddrSpace::Data);
    assert_eq!(load.volatility, MemoryVolatility::Volatile);
    assert_eq!(load.ordering, MemoryOrdering::Acquire);
    assert!(matches!(
        load.atomicity,
        architectura_core::Atomicity::Atomic(_)
    ));

    let store = unit.programs[2]
        .program
        .ops()
        .iter()
        .find_map(|op| match op {
            MicroOpRef::StoreContract { contract, .. } => Some(*contract),
            _ => None,
        })
        .expect("VOLATILE_STORE has a contracted store");
    assert_eq!(store.ordering, MemoryOrdering::Release);

    // `volatile` alone leaves the ordering as a plain access has it.
    let plain = unit.programs[3]
        .program
        .ops()
        .iter()
        .find_map(|op| match op {
            MicroOpRef::LoadContract { contract, .. } => Some(*contract),
            _ => None,
        })
        .expect("VOLATILE_PLAIN has a contracted load");
    assert_eq!(plain.ordering, MemoryOrdering::Unordered);
    assert_eq!(plain.volatility, MemoryVolatility::Volatile);
    assert_eq!(plain.atomicity, architectura_core::Atomicity::NonAtomic);

    let rust = architectura_lang::compile_to_rust("extensions.asem", SOURCE).unwrap();
    assert!(emitted::contains(&rust, "LoadContract {"), "{rust}");
    assert!(
        emitted::contains(&rust, "MemoryOrdering::Acquire"),
        "{rust}"
    );
    assert!(emitted::contains(&rust, "StoreContract {"), "{rust}");
}

#[test]
fn ordered_accesses_are_non_volatile_and_register_predicates_are_qualified() {
    let source = r#"
language asem 1.0;
module test.ordered;
register ZR = physical 32 arch 1;
pattern LOAD {
    let address = effective_address operand 1;
    static if operand_register_is(0, ZR) {
        let value = load(address) : bits<32> ordered relaxed;
        write operand 0 <- value;
    } else {
        let value = load(address) : bits<32> ordered acquire;
        write operand 0 <- value;
    }
    finish fallthrough;
}
pattern STORE {
    let address = effective_address operand 1;
    let value = read operand 0 : bits<32>;
    store(address, value) ordered release;
    finish fallthrough;
}
"#;
    let unit = architectura_lang::compile("ordered.asem", source)
        .unwrap_or_else(|errors| panic!("{}", errors.render()));
    let MicroOpRef::StaticIf { pred, then, els } = unit.programs[0].program.ops()[1] else {
        panic!("static predicate");
    };
    assert!(
        matches!(pred, architectura_core::BuildPred::OperandRegisterIs { op: 0, id } if id == architectura_core::RegisterId::physical(32, 1))
    );
    for (arm, ordering) in [
        (then, MemoryOrdering::Relaxed),
        (els, MemoryOrdering::Acquire),
    ] {
        let MicroOpRef::LoadContract { contract, .. } = arm[0] else {
            panic!("contracted load");
        };
        assert_eq!(contract.volatility, MemoryVolatility::NonVolatile);
        assert_eq!(contract.ordering, ordering);
    }
    let rendered = architectura_lang::compile_to_rust("ordered.asem", source).unwrap();
    assert!(emitted::contains(
        &rendered,
        "OperandRegisterIs { op: 0, id: architectura_core::RegisterId"
    ));
    let ranged_source = source.replace(
        "operand_register_is(0, ZR)",
        "operand_register_in_range(0, ZR, 32)",
    );
    let ranged = architectura_lang::compile("ranged.asem", &ranged_source).unwrap();
    assert!(
        matches!(ranged.programs[0].program.ops()[1], MicroOpRef::StaticIf { pred: architectura_core::BuildPred::OperandRegisterInRange { op: 0, first, count: 32 }, .. } if first == architectura_core::RegisterId::physical(32, 1))
    );
    let ranged_rust = architectura_lang::compile_to_rust("ranged.asem", &ranged_source).unwrap();
    assert!(emitted::contains(
        &ranged_rust,
        "OperandRegisterInRange { op: 0, first: architectura_core::RegisterId"
    ));
    let overlap_source = source.replace(
        "operand_register_is(0, ZR)",
        "writeback_overlaps_register(0, 1)",
    );
    let overlapped = architectura_lang::compile("overlapped.asem", &overlap_source).unwrap();
    assert!(matches!(
        overlapped.programs[0].program.ops()[1],
        MicroOpRef::StaticIf {
            pred: architectura_core::BuildPred::WritebackOverlapsRegister {
                register: 0,
                memory: 1
            },
            ..
        }
    ));
    assert!(architectura_lang::compile(
        "bad.asem",
        &ranged_source.replace(", ZR, 32)", ", ZR, 4294967296)")
    )
    .is_err());
    assert!(
        architectura_lang::compile("bad.asem", &overlap_source.replace("(0, 1)", "(0, 256)"))
            .is_err()
    );
    let rcpc_source = source.replace("ordered acquire", "ordered acquire_per_location");
    let rcpc = architectura_lang::compile("rcpc.asem", &rcpc_source).unwrap();
    let MicroOpRef::StaticIf { els, .. } = rcpc.programs[0].program.ops()[1] else {
        panic!("static predicate");
    };
    assert!(
        matches!(els[0], MicroOpRef::LoadContract { contract, .. } if contract.ordering == MemoryOrdering::AcquirePerLocation)
    );
    // Register numbers alone are insufficient: architecture, role, and slice
    // also matter. Width aliases of one identity must select the same arm.
    struct IdentityInsn(architectura_core::RegisterDesc);
    impl architectura_core::InsnView for IdentityInsn {
        fn operand_count(&self) -> usize {
            3
        }
        fn operand(&self, index: usize) -> architectura_core::OperandView {
            use architectura_core::{MemoryView, OperandView, RegisterDesc};
            match index {
                0 => OperandView::Register(self.0),
                1 => OperandView::Memory(MemoryView::base(RegisterDesc::physical(1, 1, 64), 32)),
                2 => OperandView::Register(RegisterDesc::physical(0, 1, 32)),
                _ => panic!("three operands"),
            }
        }
        fn operand_width(&self) -> u16 {
            32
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
    let source = source.replace("write operand 0", "write operand 2");
    let selected = architectura_lang::compile("identity.asem", &source).unwrap();
    for (register, expected) in [
        (
            architectura_core::RegisterDesc::physical(32, 1, 32),
            MemoryOrdering::Relaxed,
        ),
        (
            architectura_core::RegisterDesc::physical(32, 1, 64),
            MemoryOrdering::Relaxed,
        ),
        (
            architectura_core::RegisterDesc::physical(32, 2, 32),
            MemoryOrdering::Acquire,
        ),
        (
            architectura_core::RegisterDesc::new(architectura_core::RegisterId::system(32, 1), 32),
            MemoryOrdering::Acquire,
        ),
        (
            architectura_core::RegisterDesc::new(
                architectura_core::RegisterId {
                    offset: 8,
                    ..architectura_core::RegisterId::physical(32, 1)
                },
                32,
            ),
            MemoryOrdering::Acquire,
        ),
        (
            architectura_core::RegisterDesc::physical(31, 1, 32),
            MemoryOrdering::Acquire,
        ),
    ] {
        let summary = architectura_core::infer_program_effects_for_insn(
            &selected.programs[0].program.as_program(),
            &IdentityInsn(register),
            &architectura_core::SemEntry::native("LOAD"),
        )
        .unwrap();
        assert_eq!(summary.memory_effects.len(), 1);
        assert_eq!(
            summary.memory_effects[0].ordering,
            architectura_core::ProgramMemoryOrdering::Explicit(expected)
        );
    }
    for bad in [
        source.replace("ordered relaxed", "ordered"),
        source.replace("operand_register_is(0, ZR)", "operand_register_is(256, ZR)"),
        source.replace(
            "operand_register_is(0, ZR)",
            "operand_register_is(0, MISSING)",
        ),
    ] {
        assert!(architectura_lang::compile("bad.asem", &bad).is_err());
    }
}

#[test]
fn switch_rejects_a_case_that_does_not_fit_and_an_indirect_target() {
    let too_wide = r#"
language asem 1.0;
module test.bad;
pattern BAD {
    let selector = read operand 0 : bits<8>;
    switch selector : bits<8> {
        case 300 to direct(next_addr);
        default to direct(next_addr);
    }
}


"#;
    let error = architectura_lang::compile("bad.asem", too_wide).unwrap_err();
    assert!(
        error.render().contains("does not fit in 8 bits"),
        "{}",
        error.render()
    );

    let indirect = r#"
language asem 1.0;
module test.bad;
pattern BAD {
    let selector = read operand 0 : bits<32>;
    let target = read operand 1 : bits<64>;
    switch selector : bits<32> {
        case 0 to indirect(target);
        default to direct(next_addr);
    }
}
"#;
    let error = architectura_lang::compile("bad.asem", indirect).unwrap_err();
    assert!(error.render().contains("direct"), "{}", error.render());
}

#[test]
fn address_space_privilege_and_guest_atomicity_survive_combined_qualifiers() {
    let source = r#"
language asem 1.0;
module test.combined_memory;
pattern LOAD {
    let address = effective_address operand 1;
    let value = load(address) : bits<32> unprivileged ordered acquire space io guest_atomicity(1, 7);
    write operand 0 <- value;
}
"#;
    let unit = architectura_lang::compile("combined-memory.asem", source)
        .unwrap_or_else(|errors| panic!("{}", errors.render()));
    let contract = unit.programs[0]
        .program
        .ops()
        .iter()
        .find_map(|op| match op {
            MicroOpRef::LoadContract { contract, .. } => Some(*contract),
            _ => None,
        })
        .unwrap();
    assert_eq!(contract.space, AddrSpace::Io);
    assert_eq!(
        contract.privilege,
        architectura_core::MemoryPrivilegePolicy::Unprivileged
    );
    assert_eq!(contract.volatility, MemoryVolatility::NonVolatile);
    assert_eq!(contract.ordering, MemoryOrdering::Acquire);
    assert!(matches!(
        contract.atomicity,
        architectura_core::Atomicity::GuestDefined { .. }
    ));
    let rust = architectura_lang::compile_to_rust("combined-memory.asem", source).unwrap();
    assert!(emitted::contains(&rust, "AddrSpace::Io"), "{rust}");
    assert!(
        emitted::contains(&rust, "MemoryPrivilegePolicy::Unprivileged"),
        "{rust}"
    );
    assert!(emitted::contains(&rust, "GuestDefined"), "{rust}");
}
