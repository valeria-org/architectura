//! Program-level VM control constructs: `@fidelity(…)`,
//! `call … link next_instruction`, and the `@preserve_form` opaque boundary.
//!
//! Each construct is checked through parse → lower → verify, its Rust
//! rendering, the `.asemc` round trip, and execution through the VM against
//! the independent reference emitter.

use architectura::arm64::{profile_of, A64, ARM64_MANIFEST};
use architectura::reference::{
    BitVector, ChoiceEnvironment, ConcreteEnvironment, EnvironmentError, FloatingPointEnvironment,
    FloatingPointRequest, MemoryEnvironment, OpaqueEnvironment, OpaqueInvocation, ReferenceEmitter,
    ReferenceEmitterConfig, RegisterEnvironment,
};
use architectura_core::limits::ResourceLimits;
use architectura_core::vm::{EffectSpecRef, MicroOpRef};
use architectura_core::{
    BinaryMode, ChoiceContext, ChoiceKinds, ChoiceSpec, ControlLinkValue, ControlTarget,
    DeterminismClass, FidelityReasons, LiftCtx, MemoryAccessRequest, NoState, ObservableFacets,
    ProgramFidelity, RegisterDesc, RegisterWritePolicy, SemEntry, SemProgram, SemanticFidelity,
};
use architectura_lang::package;

#[path = "support/emitted.rs"]
mod emitted;

const HEADER: &str = "language asem 1.0;\nmodule test.vm_control;\n";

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

fn compile(body: &str) -> &'static architectura_lang::CompiledUnit {
    let source = format!("{HEADER}{body}");
    // The VM requires static micro-op slices; bounded fixtures.
    Box::leak(Box::new(
        architectura_lang::compile("vm_control.asem", &source)
            .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render())),
    ))
}

fn compile_error(body: &str) -> String {
    let source = format!("{HEADER}{body}");
    architectura_lang::compile("vm_control.asem", &source)
        .expect_err("must be rejected")
        .render()
}

fn program<'u>(
    unit: &'u architectura_lang::CompiledUnit,
    symbol: &str,
) -> &'u architectura_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.symbol == symbol)
        .unwrap_or_else(|| panic!("no program `{symbol}`"))
}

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

/// Concrete state plus an opaque hook that records every invocation it
/// serves; the preserved form's boundary is a zero-output opaque call.
#[derive(Default)]
struct OpaqueRecorder {
    state: ConcreteEnvironment,
    invocations: Vec<String>,
}
impl RegisterEnvironment for OpaqueRecorder {
    fn read_register(&mut self, r: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.state.read_register(r)
    }
    fn write_register(
        &mut self,
        r: RegisterDesc,
        v: &BitVector,
        p: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.write_register(r, v, p)
    }
}
impl MemoryEnvironment for OpaqueRecorder {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.state.store_memory(address, value, request)
    }
}
impl ChoiceEnvironment for OpaqueRecorder {
    fn choose(
        &mut self,
        spec: ChoiceSpec,
        context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.choose(spec, context)
    }
}
impl FloatingPointEnvironment for OpaqueRecorder {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.state.evaluate_fp(request)
    }
}
impl OpaqueEnvironment for OpaqueRecorder {
    fn invoke_opaque(
        &mut self,
        invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        assert!(invocation.arguments.is_empty());
        self.invocations
            .push(format!("{:?}", invocation.descriptor));
        Ok(Vec::new())
    }
}

/// The emission of the deleted core `Pattern::Opaque` dispatch fallback,
/// reproduced as the oracle for preserved forms: admit the zero-operand
/// `pattern_opaque` descriptor, open the instruction without a semantic site,
/// emit one zero-argument intrinsic and fall through.
fn legacy_opaque_row<E: architectura_core::IrEmitter>(
    context: &mut architectura_core::LiftCtx<E>,
    entry: &SemEntry,
) -> Result<architectura_core::SemanticControl<E::Value>, architectura_core::LiftError> {
    let descriptor =
        architectura_core::OpaqueIntrinsic::pattern_opaque(entry.mnemonic, 0, entry.clobbers);
    architectura_core::preflight_preserved_opaque_form(
        &*context.emitter,
        entry.mnemonic,
        entry.recompilation,
        &descriptor,
        &ResourceLimits::STANDARD,
    )?;
    context.emitter.begin_instruction();
    context.emitter.set_semantic_site(None);
    context.emitter.set_terminal_semantic_site(None);
    context
        .emitter
        .set_recompilation_disposition(entry.recompilation);
    context.emitter.set_semantic_fidelity(entry.fidelity);
    let outputs = context.emitter.opaque_intrinsic(descriptor, &[]);
    assert!(outputs.is_empty());
    architectura_core::ControlTransfer::fallthrough(
        architectura_core::DecodeTransitionIntent::Preserve,
        entry.fidelity,
    )
    .map_err(Into::into)
}

/// Run `program` (or, without one, the replicated legacy opaque row) on the
/// reference emitter.
fn execute_in<E: architectura::reference::ReferenceEnvironment>(
    env: &mut E,
    program: Option<&'static SemProgram>,
    entry: &SemEntry,
) -> architectura::reference::ReferenceExecution {
    let mut emitter = ReferenceEmitter::new(env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = match program {
        Some(program) => architectura_core::vm::run(
            program,
            &mut context(&mut emitter, &mut state),
            &EmptyInsn,
            entry,
        ),
        None => legacy_opaque_row(&mut context(&mut emitter, &mut state), entry),
    };
    emitter.finish_vm(control)
}

fn execute(
    program: Option<&'static SemProgram>,
    entry: &SemEntry,
) -> architectura::reference::ReferenceExecution {
    execute_in(&mut ConcreteEnvironment::new(), program, entry)
}

const FIDELITY_SOURCE: &str = "\
template plain() @fidelity(exact, error_codes) {
    let v = const 1 : bits<64>;
    write reg X0 <- v : bits<64>;
    finish fallthrough;
}
program PLAIN route \"PLAIN\" = plain();
program OVERRIDE @fidelity(exact) route \"OVERRIDE\" = plain();
pattern REASONED @fidelity(exact, reasons(missing_fault_detail)) {
    finish fallthrough;
}
pattern FIXED @fidelity(exact, determinism(architectural_choice), choice_kinds(unspecified, implementation_defined, environment), reasons(missing_fault_detail)) {
    finish fallthrough;
}
pattern UNDECLARED {
    finish fallthrough;
}
";

fn fixed_record() -> SemanticFidelity {
    SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::ArchitecturalChoice)
        .with_choice_kinds(
            ChoiceKinds::UNSPECIFIED
                .union(ChoiceKinds::IMPLEMENTATION_DEFINED)
                .union(ChoiceKinds::ENVIRONMENT),
        )
        .with_reasons(FidelityReasons::MISSING_FAULT_DETAIL)
}

#[test]
fn fidelity_annotations_lower_to_program_declarations() {
    let unit = compile(&format!(
        "register X0 = physical 0 arch 1;\n{FIDELITY_SOURCE}"
    ));
    let declared = |symbol| program(unit, symbol).program.as_program().fidelity();
    assert_eq!(
        declared("PLAIN"),
        Some(ProgramFidelity::EXACT_WITH_ERROR_CODES)
    );
    assert_eq!(declared("OVERRIDE"), Some(ProgramFidelity::EXACT));
    assert_eq!(
        declared("REASONED"),
        Some(ProgramFidelity::Exact {
            error_codes: false,
            reasons: FidelityReasons::MISSING_FAULT_DETAIL,
        })
    );
    assert_eq!(
        declared("FIXED"),
        Some(ProgramFidelity::Fixed(fixed_record()))
    );
    assert_eq!(declared("UNDECLARED"), None);

    let rust = architectura_lang::compile_to_rust(
        "vm_control.asem",
        &format!("{HEADER}register X0 = physical 0 arch 1;\n{FIDELITY_SOURCE}"),
    )
    .unwrap();
    assert!(emitted::contains(
        &rust,
        ".with_fidelity(architectura_core::ProgramFidelity::EXACT_WITH_ERROR_CODES)"
    ));
    assert!(emitted::contains(
        &rust,
        ".with_fidelity(architectura_core::ProgramFidelity::EXACT)"
    ));
    assert!(emitted::contains(&rust,
        ".with_fidelity(architectura_core::ProgramFidelity::Exact { error_codes: false, reasons: architectura_core::FidelityReasons::from_bits(128) })"
    ));
    assert!(emitted::contains(&rust,
        ".with_fidelity(architectura_core::ProgramFidelity::Fixed(architectura_core::SemanticFidelity {"
    ));
    assert_eq!(emitted::count(&rust, ".with_fidelity("), 4);
}

#[test]
fn fidelity_derives_per_run_from_executed_choices() {
    let exact = ProgramFidelity::EXACT_WITH_ERROR_CODES;
    let none = exact.derive(ChoiceKinds::NONE, true);
    assert_eq!(
        none,
        SemanticFidelity::exact(ObservableFacets::ALL, DeterminismClass::Deterministic)
    );
    let architectural = exact.derive(ChoiceKinds::UNSPECIFIED, true);
    assert_eq!(
        architectural.determinism,
        DeterminismClass::ArchitecturalChoice
    );
    assert_eq!(architectural.choice_kinds, ChoiceKinds::UNSPECIFIED);
    let environment = exact.derive(
        ChoiceKinds::UNSPECIFIED.union(ChoiceKinds::ENVIRONMENT),
        true,
    );
    assert_eq!(environment.determinism, DeterminismClass::EnvironmentInput);
    assert!(environment.choice_kinds.contains(ChoiceKinds::UNSPECIFIED));
    assert_eq!(
        exact.derive(ChoiceKinds::NONE, false).reasons,
        FidelityReasons::MISSING_FAULT_DETAIL
    );
    assert_eq!(
        ProgramFidelity::EXACT
            .derive(ChoiceKinds::NONE, false)
            .reasons,
        FidelityReasons::NONE
    );
    assert_eq!(
        ProgramFidelity::Fixed(fixed_record()).derive(ChoiceKinds::NONE, false),
        fixed_record()
    );
}

#[test]
fn runs_report_the_declared_fidelity_instead_of_the_entry() {
    let unit = compile(&format!(
        "register X0 = physical 0 arch 1;\n{FIDELITY_SOURCE}"
    ));
    let run = |symbol| {
        let program = program(unit, symbol).program.clone().leak_static();
        let execution = execute(Some(program), &SemEntry::native("FIDELITY"));
        assert!(
            execution.completion.is_ok(),
            "{symbol}: {:?}",
            execution.completion
        );
        execution.metadata.fidelity
    };
    // The reference emitter preserves fault error codes, so `error_codes`
    // adds no reason here.
    assert_eq!(
        run("PLAIN"),
        Some(SemanticFidelity::exact(
            ObservableFacets::ALL,
            DeterminismClass::Deterministic
        ))
    );
    assert_eq!(
        run("REASONED").map(|fidelity| fidelity.reasons),
        Some(FidelityReasons::MISSING_FAULT_DETAIL)
    );
    assert_eq!(run("FIXED"), Some(fixed_record()));
    assert_eq!(
        run("UNDECLARED"),
        Some(SemEntry::native("FIDELITY").fidelity)
    );
}

#[test]
fn malformed_fidelity_annotations_are_rejected() {
    for (body, message) in [
        (
            "pattern P @fidelity(partial) { finish fallthrough; }",
            "unknown program fidelity coverage `partial`",
        ),
        (
            "pattern P @fidelity(exact, determinism(deterministic), error_codes) { finish fallthrough; }",
            "`error_codes` derives per run",
        ),
        (
            "pattern P @fidelity(exact, choice_kinds(unspecified)) { finish fallthrough; }",
            "needs `determinism(..)`",
        ),
        (
            "pattern P @fidelity(exact, determinism(architectural_choice)) { finish fallthrough; }",
            "invalid fixed program fidelity",
        ),
        (
            "pattern P @fidelity(exact) @fidelity(exact) { finish fallthrough; }",
            "duplicate `@fidelity` annotation",
        ),
        (
            "pattern P @fidelity(exact, error_codes, error_codes) { finish fallthrough; }",
            "duplicate program fidelity qualifier",
        ),
    ] {
        let rendered = compile_error(body);
        assert!(rendered.contains(message), "{body}:\n{rendered}");
    }
}

const CALL_SOURCE: &str = "\
pattern CALL_NEXT {
    let target = const 8192 : bits<64>;
    call indirect(target) link next_instruction timing before_transfer;
}
";

#[test]
fn call_link_next_instruction_needs_no_link_write() {
    let unit = compile(CALL_SOURCE);
    let compiled = program(unit, "CALL_NEXT");
    assert!(matches!(
        compiled.program.ops().last(),
        Some(MicroOpRef::Return(EffectSpecRef::CallNextInstruction {
            target: architectura_core::vm::TargetSpecRef::Indirect(0),
            timing: architectura_core::LinkTiming::BeforeTransfer,
        }))
    ));
    let rust =
        architectura_lang::compile_to_rust("vm_control.asem", &format!("{HEADER}{CALL_SOURCE}"))
            .unwrap();
    assert!(emitted::contains(&rust,
        "Return(EffectSpec::CallNextInstruction { target: architectura_core::vm::TargetSpecRef::Indirect(0), timing: architectura_core::LinkTiming::BeforeTransfer }),"
    ));

    let program = compiled.program.clone().leak_static();
    let mut env = ConcreteEnvironment::new();
    let mut emitter = ReferenceEmitter::new(&mut env, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = architectura_core::vm::run(
        program,
        &mut context(&mut emitter, &mut state),
        &EmptyInsn,
        &SemEntry::native("CALL_NEXT"),
    )
    .expect("runs");
    let call = control.call().expect("a call transfer");
    assert!(matches!(
        call.link().return_address(),
        ControlLinkValue::NextInstruction
    ));
    assert_eq!(
        call.link().timing(),
        architectura_core::LinkTiming::BeforeTransfer
    );
    assert!(matches!(
        call.continuation()
            .map(|continuation| continuation.target()),
        Some(ControlTarget::Direct(0x1004))
    ));

    // A computed link still requires its authored write.
    let rendered = compile_error(
        "pattern P { let target = const 8192 : bits<64>; call indirect(target) link target timing before_transfer; }",
    );
    assert!(rendered.contains("CallLinkWriteCount"), "{rendered}");
}

const PAUSE_SOURCE: &str = "\
opaque intrinsic pause_form {
    identity: \"PAUSE\";
    revision: 0;
    reason: pattern_opaque;
    inputs: ();
    outputs: ();
    registers: (all_architectural_state conservative_clobber);
    memory: unknown;
    faults: unknown;
    control: fall_through;
    choices: ();
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: unknown;
        choice_kinds: (none);
        facets: (external, memory, faults, ordering, registers, flags);
        approximation: unknown;
        evidence: (none);
        reasons: (opaque_primitive, unsupported_form, missing_architectural_state);
    };
}
pattern PAUSE @preserve_form {
    opaque () = pause_form() : bits<1>;
    finish fallthrough;
}
";

#[test]
fn preserved_form_spells_the_pattern_opaque_descriptor() {
    let unit = compile(PAUSE_SOURCE);
    let pause = program(unit, "PAUSE").program.as_program();
    assert!(pause.preserved_form());
    let [MicroOpRef::OpaqueIntrinsic { descriptor, .. }, MicroOpRef::Return(EffectSpecRef::FallThrough)] =
        pause.ops
    else {
        panic!("unexpected preserved-form shape: {:?}", pause.ops);
    };
    let descriptor = descriptor
        .materialize_with_limits(&[], &[], &ResourceLimits::STANDARD)
        .unwrap();
    assert_eq!(
        format!("{descriptor:?}"),
        format!(
            "{:?}",
            architectura_core::OpaqueIntrinsic::pattern_opaque("PAUSE", 0, &[])
        )
    );
    let rust =
        architectura_lang::compile_to_rust("vm_control.asem", &format!("{HEADER}{PAUSE_SOURCE}"))
            .unwrap();
    assert!(emitted::contains(&rust, ".with_preserved_form();"));
}

#[test]
fn preserved_form_runs_exactly_as_the_pattern_opaque_fallback() {
    let unit = compile(PAUSE_SOURCE);
    let program = program(unit, "PAUSE").program.clone().leak_static();
    let entry = SemEntry::preserve_form("PAUSE");
    let mut fallback_env = OpaqueRecorder::default();
    let fallback = execute_in(&mut fallback_env, None, &entry);
    let mut authored_env = OpaqueRecorder::default();
    let authored = execute_in(&mut authored_env, Some(program), &entry.program(program));
    assert!(fallback.completion.is_ok(), "{:?}", fallback.completion);
    assert_eq!(authored_env.invocations.len(), 1);
    assert_eq!(authored_env.invocations, fallback_env.invocations);
    assert_eq!(
        format!("{:?}", authored.outcome),
        format!("{:?}", fallback.outcome)
    );
    assert_eq!(
        format!("{:?}", authored.trace),
        format!("{:?}", fallback.trace)
    );
    assert_eq!(authored.metadata, fallback.metadata);
    assert_eq!(
        format!("{:?}", authored.visible_state),
        format!("{:?}", fallback.visible_state)
    );
    assert_eq!(
        format!("{:?}", authored.completion),
        format!("{:?}", fallback.completion)
    );

    // An ordinary lowering row cannot use the preserved-form boundary, and a
    // plain program cannot claim a preserved-form row.
    let mut env = OpaqueRecorder::default();
    let lowered = execute_in(&mut env, Some(program), &SemEntry::native("PAUSE"));
    assert!(lowered.completion.is_err());
    assert!(env.invocations.is_empty());
    let plain = compile("pattern PLAIN { finish fallthrough; }");
    let plain = plain.programs[0].program.clone().leak_static();
    let mut env = OpaqueRecorder::default();
    let rejected = execute_in(&mut env, Some(plain), &entry.program(plain));
    assert!(rejected.completion.is_err());
}

#[test]
fn preserved_form_requires_the_bare_boundary_shape() {
    let rendered = compile_error(&PAUSE_SOURCE.replace(
        "    opaque () = pause_form() : bits<1>;\n",
        "    opaque () = pause_form() : bits<1>;\n    let v = const 1 : bits<1>;\n    write flag carry <- v;\n",
    ));
    assert!(rendered.contains("MalformedPreservedForm"), "{rendered}");
    let rendered = compile_error("subprogram S @preserve_form { finish fallthrough; }");
    assert!(
        rendered.contains("unknown annotation `@preserve_form`"),
        "{rendered}"
    );
}

#[test]
fn declarations_round_trip_through_asemc() {
    let unit = compile(&format!(
        "register X0 = physical 0 arch 1;\n{FIDELITY_SOURCE}{CALL_SOURCE}{PAUSE_SOURCE}"
    ));
    let text = package::encode(&package::build_package(unit));
    let loaded = package::load_package(&text, &ResourceLimits::STANDARD).expect("reloads");
    let owned = |symbol: &str| {
        loaded
            .iter()
            .find(|program| program.symbol == symbol)
            .unwrap_or_else(|| panic!("no packaged `{symbol}`"))
            .program
            .owned()
    };
    assert_eq!(
        owned("PLAIN").fidelity,
        Some(ProgramFidelity::EXACT_WITH_ERROR_CODES)
    );
    assert_eq!(
        owned("REASONED").fidelity,
        Some(ProgramFidelity::Exact {
            error_codes: false,
            reasons: FidelityReasons::MISSING_FAULT_DETAIL,
        })
    );
    assert_eq!(
        owned("FIXED").fidelity,
        Some(ProgramFidelity::Fixed(fixed_record()))
    );
    assert_eq!(owned("UNDECLARED").fidelity, None);
    assert!(owned("PAUSE").preserved_form);
    assert!(!owned("PLAIN").preserved_form);
    assert!(matches!(
        owned("CALL_NEXT").ops.last(),
        Some(architectura_core::vm_owned::OwnedMicroOp::Return(
            architectura_core::vm_owned::OwnedEffectSpec::CallNextInstruction { .. }
        ))
    ));
    // The undeclared programs keep their historical package encoding.
    assert!(!text.contains("\"preserved_form\": false"));
}
