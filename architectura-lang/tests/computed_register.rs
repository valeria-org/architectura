//! Register-bank members named by a non-constant meta index
//! (`ReadRegComputed`/`WriteRegComputed`/`WriteRegCondComputed`): resolved per
//! instruction and lane to one named register, never a select over the bank.
use architectura::arm64::{profile_of, regmap, A64, ARM64_MANIFEST};
use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::vm::SemProgramRef;
use architectura_core::{
    BinaryMode, FlowClass, InsnView, NoState, OperandView, RegisterDesc, ResourceLimits, SemEntry,
    VerifyErrorKind,
};

#[path = "support/emitted.rs"]
mod emitted;

struct TestInsn;
impl InsnView for TestInsn {
    fn operand_count(&self) -> usize {
        0
    }
    fn operand(&self, _: usize) -> OperandView {
        panic!("no operands")
    }
    fn operand_width(&self) -> u16 {
        64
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
}

fn reg(index: u32) -> RegisterDesc {
    RegisterDesc::physical(index, regmap::ARCH, 64)
}

const SOURCE: &str = r##"
language asem 1.0;
module arm64.computed_register;
register ZA = physical 8 arch 1 count 4;
register X0 = physical 0 arch 1;

pattern BANK {
    let one = const 1 : bits<1>;
    static for i in 0 .. 4 {
        let v = const add(mul(i, 16), 5) : bits<64>;
        write reg ZA[i] <- v : bits<64>;
    }
    static for i in 0 .. 2 {
        let r = read reg ZA[xor(i, 3)] : bits<64>;
        when one { write reg ZA[i] <- r : bits<64>; }
    }
    let x = read reg ZA[0] : bits<64>;
    write reg X0 <- x : bits<64>;
    finish fallthrough;
}
"##;

fn run(program: &SemProgramRef<'static>) -> ConcreteEnvironment {
    let mut env = ConcreteEnvironment::new();
    let mut state = NoState;
    let result = execute_sem_program(
        &mut env,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).unwrap(),
            insn_va: 0x1000,
            next_va: 0x1004,
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &TestInsn,
            entry: &SemEntry::native("BANK"),
        },
    );
    assert!(
        matches!(result.completion, Ok(ReferenceCompletion::Control(_))),
        "{:?}",
        result.completion
    );
    env
}

#[test]
fn computed_bank_members_resolve_per_lane() {
    let unit: &'static _ = Box::leak(Box::new(
        architectura_lang::compile("computed.asem", SOURCE)
            .unwrap_or_else(|d| panic!("must compile:\n{}", d.render())),
    ));
    let rust = architectura_lang::compile_to_rust("computed.asem", SOURCE).unwrap();
    assert!(emitted::contains(&rust, "WriteRegComputed"), "{rust}");
    assert!(emitted::contains(&rust, "ReadRegComputed"), "{rust}");
    assert!(emitted::contains(&rust, "WriteRegCondComputed"), "{rust}");
    // A constant index still names the register statically.
    assert!(emitted::contains(&rust, "ReadReg { dst"), "{rust}");

    let program = unit.programs[0].program.as_program();
    program
        .verify_for_insn(&TestInsn, &SemEntry::native("BANK"))
        .unwrap();
    let env = run(&program);
    let bits = |value| BitVector::from_u64(value, 64).unwrap();
    // ZA = [5, 21, 37, 53]; then ZA[0] <- ZA[3], ZA[1] <- ZA[2].
    assert_eq!(env.register(reg(8)), Some(&bits(53)));
    assert_eq!(env.register(reg(9)), Some(&bits(37)));
    assert_eq!(env.register(reg(10)), Some(&bits(37)));
    assert_eq!(env.register(reg(11)), Some(&bits(53)));
    assert_eq!(env.register(reg(0)), Some(&bits(53)));

    let wire = architectura_lang::package::encode(&architectura_lang::package::build_package(unit));
    let loaded =
        architectura_lang::package::load_package(&wire, &ResourceLimits::STANDARD).unwrap();
    loaded[0]
        .program
        .verify_for_insn(&TestInsn, &SemEntry::native("BANK"))
        .unwrap();

    let naming = architectura_lang::schematic::Naming::for_unit(unit);
    let schematic = architectura_lang::schematic::schematic(unit, &unit.programs[0], &naming);
    assert!(schematic.contains("ZA[i]/4"), "{schematic}");
}

#[test]
fn out_of_bank_offset_is_rejected_for_a_concrete_instruction() {
    // Generic verification cannot decide a lane-dependent offset; the
    // instruction-specific verification (run before every execution) does.
    let source = SOURCE.replace("static for i in 0 .. 4 {", "static for i in 0 .. 5 {");
    let unit: &'static _ = Box::leak(Box::new(
        architectura_lang::compile("computed.asem", &source).unwrap(),
    ));
    let program = unit.programs[0].program.as_program();
    let error = program
        .verify_for_insn(&TestInsn, &SemEntry::native("BANK"))
        .expect_err("lane 4 leaves the 4-register bank");
    assert!(error.contains(|kind| matches!(
        kind,
        VerifyErrorKind::ComputedRegisterOffsetOutOfBounds {
            offset: Some(4),
            count: 4
        }
    )));
}

#[test]
fn computed_index_needs_a_bank_size() {
    let source = SOURCE.replace(" count 4;", ";");
    let error = architectura_lang::compile("computed.asem", &source).expect_err("no count");
    assert!(
        error.render().contains("needs the bank size"),
        "{}",
        error.render()
    );
}
