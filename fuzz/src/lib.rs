//! Shared bounded drivers for the `cargo-fuzz` entry points.

use std::sync::OnceLock;

use architectura::ir::{Fragment, OptimizeConfig, RtlEmitter};
use architectura_core::{
    load_decode_table_json, load_decode_table_ron, load_program_json, load_program_ron,
    run_program_with_limits, verify_program_ref_with_limits, ArtifactEnvelope, BinOp, BinaryMode,
    CmpOp, ControlEffect, CpuMode, DecodeContext, Decoder, DecoderModeId, EffectSpec,
    EnabledFeatures, Endian, ExecutableProgram, FlowClass, ImmExpr, InsnView, IrEmitter, LiftCtx,
    MicroOp, NoDecodeState, NoState, OperandView, OwnedTableDecoder, ResourceLimits, SemEntry,
    SemProgram, SemProgramBuilder, SemProgramRef, UnOp,
};

/// Harness-local caps deliberately stay below the production defaults. A fuzz
/// input must not be able to turn one iteration into a denial of service.
pub const FUZZ_LIMITS: ResourceLimits = ResourceLimits {
    input_bytes: 16 * 1024,
    string_bytes: 8 * 1024,
    program_ops: 128,
    expression_nodes: 1_024,
    nesting_depth: 8,
    expansion_ops: 512,
    value_slots: 128,
    identifiers: 256,
    instruction_bytes: 16,
    instruction_operands: 16,
    ir_values: 2_048,
    ir_events: 2_048,
    dependency_edges: 8_192,
    cfg_blocks: 16,
    cfg_edges: 64,
    diagnostics: 64,
    ..ResourceLimits::STANDARD
};

#[derive(Clone, Copy)]
struct EmptyInsn;

impl InsnView for EmptyInsn {
    fn operand_count(&self) -> usize {
        0
    }

    fn operand(&self, _index: usize) -> OperandView {
        unreachable!("the generated arithmetic programs have no operands")
    }

    fn operand_width(&self) -> u16 {
        64
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        1
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1001
    }
}

fn generated_programs() -> &'static [&'static SemProgram] {
    static PROGRAMS: OnceLock<Vec<&'static SemProgram>> = OnceLock::new();
    PROGRAMS.get_or_init(|| {
        (0_u16..256)
            .map(|seed| {
                let widths = [1_i64, 2, 7, 8, 16, 32, 64, 128, 256, 512];
                let width = widths[usize::from(seed) % widths.len()];
                let mut state = u64::from(seed) | 1;
                let mut builder = SemProgramBuilder::with_limits(FUZZ_LIMITS)
                    .with_operand_count(0)
                    .with_identity("fuzz.generated-arithmetic");
                let mut current = builder
                    .constant(ImmExpr::Lit(i64::from(seed)), ImmExpr::Lit(width))
                    .expect("bounded seed constant verifies");
                let one = builder
                    .constant(ImmExpr::Lit(1), ImmExpr::Lit(width))
                    .expect("bounded one constant verifies");

                for _ in 0..12 {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    current = match (state >> 61) as u8 {
                        0 => builder
                            .binary(BinOp::Add, &current, &one, ImmExpr::Lit(width))
                            .expect("same-width add verifies"),
                        1 => builder
                            .binary(BinOp::Sub, &current, &one, ImmExpr::Lit(width))
                            .expect("same-width subtract verifies"),
                        2 => builder
                            .binary(BinOp::Mul, &current, &one, ImmExpr::Lit(width))
                            .expect("same-width multiply verifies"),
                        3 => builder
                            .binary(BinOp::Xor, &current, &one, ImmExpr::Lit(width))
                            .expect("same-width xor verifies"),
                        4 => builder
                            .unary(UnOp::Not, &current, ImmExpr::Lit(width))
                            .expect("same-width not verifies"),
                        5 => builder
                            .unary(UnOp::Neg, &current, ImmExpr::Lit(width))
                            .expect("same-width negation verifies"),
                        _ => {
                            let predicate = builder
                                .compare(CmpOp::Eq, &current, &one)
                                .expect("same-width comparison verifies");
                            builder
                                .select(&predicate, &current, &one)
                                .expect("same-width select verifies")
                        }
                    };
                }
                builder
                    .terminate(EffectSpec::FallThrough)
                    .expect("terminal is appended once");
                builder
                    .finish_static()
                    .expect("generated arithmetic program must verify")
            })
            .collect()
    })
}

/// Exercise both rejection of malformed borrowed programs and checked VM
/// interpretation of a bounded family of canonically verified programs.
pub fn fuzz_sem_program(data: &[u8]) {
    let data = &data[..data.len().min(FUZZ_LIMITS.input_bytes as usize)];
    if data.is_empty() {
        return;
    }

    // This structural half intentionally fabricates bad widths, slots, and
    // operation order. Verification may accept or reject, but must stay bounded
    // and diagnostic construction must never panic.
    let slot_count = u16::from(data[0] & 0x7f);
    let mut operations = Vec::with_capacity((data.len() / 6).min(127) + 1);
    for chunk in data[1..].chunks(6).take(127) {
        let byte = |index: usize| chunk.get(index).copied().unwrap_or(0);
        let dst = u16::from(byte(1) & 0x7f);
        let a = u16::from(byte(2) & 0x7f);
        let b = u16::from(byte(3) & 0x7f);
        let widths = [-1_i64, 0, 1, 7, 8, 16, 64, 128, 512, 513];
        let width = ImmExpr::Lit(widths[usize::from(byte(4)) % widths.len()]);
        let operation = match byte(0) % 12 {
            0 => MicroOp::Const {
                dst,
                val: ImmExpr::Lit(i64::from(i8::from_ne_bytes([byte(5)]))),
                w: width,
            },
            1 => MicroOp::BinOp {
                dst,
                op: BinOp::Add,
                a,
                b,
                w: width,
            },
            2 => MicroOp::BinOp {
                dst,
                op: BinOp::Shl,
                a,
                b,
                w: width,
            },
            3 => MicroOp::UnOp {
                dst,
                op: UnOp::Not,
                a,
                w: width,
            },
            4 => MicroOp::Cmp {
                dst,
                op: CmpOp::ULt,
                a,
                b,
            },
            5 => MicroOp::Zext { dst, a, w: width },
            6 => MicroOp::Trunc { dst, a, w: width },
            7 => MicroOp::Select {
                dst,
                cond: u16::from(byte(5) & 0x7f),
                a,
                b,
            },
            8 => MicroOp::Load {
                dst,
                addr: a,
                w: width,
            },
            9 => MicroOp::Store { addr: a, src: b },
            10 => MicroOp::VExtract {
                dst,
                vec: a,
                lane: ImmExpr::Lit(i64::from(byte(5))),
                elem_bits: width,
            },
            _ => MicroOp::VInsert {
                dst,
                vec: a,
                elem: b,
                lane: ImmExpr::Lit(i64::from(byte(5))),
            },
        };
        operations.push(operation);
    }
    operations.push(MicroOp::Return(EffectSpec::FallThrough));
    let candidate = SemProgramRef::new(slot_count, &operations);
    let _ = verify_program_ref_with_limits(&candidate, &FUZZ_LIMITS);

    // The execution half is finite (256 process-lifetime definitions), so it
    // covers the real VM without a per-iteration leak.
    let program = generated_programs()[usize::from(data[0])];
    let mut emitter = RtlEmitter::new();
    let mut state = NoState;
    let entry = SemEntry::nop("FUZZ").program(program);
    let mut context = LiftCtx {
        emitter: &mut emitter,
        arch: &architectura::x86::X86_MANIFEST,
        mode: architectura::x86::LONG64,
        profile: architectura::x86::profile_of(architectura::x86::LONG64)
            .expect("long mode profile is static"),
        insn_va: 0x1000,
        next_va: 0x1001,
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    let control = run_program_with_limits(program, &mut context, &EmptyInsn, &entry, &FUZZ_LIMITS)
        .expect("preverified generated program must execute");
    let mut fragment = emitter.finish(control);
    fragment
        .validate()
        .expect("successful VM emission must produce valid RTL");
    fragment
        .optimize(OptimizeConfig::default())
        .expect("valid generated RTL must remain optimizable");
    fragment
        .validate()
        .expect("RTL optimization must preserve structural validity");
}

fn round_trip_program(program: &ExecutableProgram) {
    let envelope = ArtifactEnvelope::semantic_program(program.owned().clone());
    let json =
        serde_json::to_string(&envelope).expect("an admitted program must serialize to JSON");
    let ron = ron::to_string(&envelope).expect("an admitted program must serialize to RON");
    load_program_json(&json, &FUZZ_LIMITS)
        .expect("an admitted program's canonical JSON must reload");
    load_program_ron(&ron, &FUZZ_LIMITS).expect("an admitted program's canonical RON must reload");
}

/// Treat arbitrary UTF-8 as a versioned owned-program envelope. Successfully
/// admitted artifacts must survive both canonical encodings and revalidation.
pub fn fuzz_owned_serialization(data: &[u8]) {
    let data = &data[..data.len().min(FUZZ_LIMITS.input_bytes as usize)];
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    if let Ok(program) = load_program_json(text, &FUZZ_LIMITS) {
        round_trip_program(&program);
    }
    if let Ok(program) = load_program_ron(text, &FUZZ_LIMITS) {
        round_trip_program(&program);
    }
}

fn exercise_owned_decoder(decoder: &OwnedTableDecoder, input: &[u8]) {
    let context = DecodeContext::new(
        CpuMode(0),
        DecoderModeId(0),
        EnabledFeatures::empty(),
        Endian::Little,
        NoDecodeState,
    );
    let probes = [
        input.get(..input.len().min(4)).unwrap_or_default(),
        &[0_u8; 4][..],
        &[0xff_u8; 4][..],
    ];
    for probe in probes {
        if let Ok(outcome) = decoder.decode(probe, 0x4000, &context) {
            let instruction = outcome.instruction;
            let _ = instruction.mnemonic_index();
            let _ = instruction.flow_control();
            let _ = instruction.operand_width();
            let _ = instruction.next_address();
            for index in 0..instruction.operand_count() {
                let _ = instruction.operand(index);
            }
        }
    }
}

fn round_trip_decode_table(decoder: &OwnedTableDecoder, input: &[u8]) {
    let envelope = ArtifactEnvelope::decode_table(decoder.owned().clone());
    let json =
        serde_json::to_string(&envelope).expect("an admitted decode table must serialize to JSON");
    let ron = ron::to_string(&envelope).expect("an admitted decode table must serialize to RON");
    let json_decoder = load_decode_table_json(&json, &FUZZ_LIMITS)
        .expect("an admitted decode table's canonical JSON must reload");
    let ron_decoder = load_decode_table_ron(&ron, &FUZZ_LIMITS)
        .expect("an admitted decode table's canonical RON must reload");
    exercise_owned_decoder(&json_decoder, input);
    exercise_owned_decoder(&ron_decoder, input);
}

/// Fuzz versioned runtime decode-table admission, shadow/field validation,
/// canonical round trips, and bounded decoding of every accepted table.
pub fn fuzz_decode_table(data: &[u8]) {
    let data = &data[..data.len().min(FUZZ_LIMITS.input_bytes as usize)];
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    if let Ok(decoder) = load_decode_table_json(text, &FUZZ_LIMITS) {
        exercise_owned_decoder(&decoder, data);
        round_trip_decode_table(&decoder, data);
    }
    if let Ok(decoder) = load_decode_table_ron(text, &FUZZ_LIMITS) {
        exercise_owned_decoder(&decoder, data);
        round_trip_decode_table(&decoder, data);
    }
}

fn validate_lifted_fragment(
    emitter: RtlEmitter,
    control: architectura_core::SemanticControl<architectura::ir::ValueId>,
) {
    let mut fragment = emitter.finish(control);
    fragment
        .validate()
        .expect("a successful checked lift must produce valid RTL");
    #[cfg(feature = "transform-check")]
    let lifted = fragment.clone();
    let _stats = fragment
        .optimize(OptimizeConfig::default())
        .expect("successfully lifted RTL must be optimizable");
    fragment
        .validate()
        .expect("optimization must preserve lifted RTL validity");
    #[cfg(feature = "transform-check")]
    {
        check_transform("optimization", &lifted, &fragment, &_stats.mappings);
        // Real instructions are the directed simplifier's workload too.
        let mut simplified = lifted.clone();
        if let Ok(report) =
            architectura::simplify::SimplifyContext::default().simplify_fragment(&mut simplified)
        {
            check_transform(
                "directed simplification",
                &lifted,
                &simplified,
                &report.mappings,
            );
        }
    }
}

/// With `transform-check`, a rewrite of `before` into `after` that bitwright refutes (a value
/// changed, or made invalid somewhere else) ends the run. A pair it cannot decide passes.
#[cfg(feature = "transform-check")]
fn check_transform(
    stage: &str,
    before: &Fragment,
    after: &Fragment,
    mappings: &architectura::ir::FragmentTransformMappings,
) {
    let report = architectura::symex::check_fragment_transform(
        before,
        after,
        mappings,
        &architectura::symex::TransformCheckConfig::default(),
    );
    assert!(
        report.refuted.is_empty(),
        "{stage} rewrote a value wrongly: {:?}",
        report.refuted
    );
}

/// Compile arbitrary text as an Asem source unit.
///
/// Run this target with `ASAN_OPTIONS=detect_leaks=0`. The lowerer produces `&'static`
/// micro-op slices by `Box::leak`, which is deliberate — a `SemProgram` *is* a
/// static borrow, and `archsemc` compiles once and exits — so LeakSanitizer
/// reports every successful compile as a leak. Turning it off for this target
/// keeps the signal; leaving it on means the first valid unit ends the run.
///
/// The front end is a trust boundary with no fuzz coverage until now: it parses
/// attacker-shaped text, resolves names, allocates value slots, and emits
/// `SemProgram`s that the rest of the pipeline then trusts. A rejected unit is a
/// valid result — most inputs are — but a panic is not, and neither is a unit
/// that compiles and then fails canonical verification, because every consumer
/// treats `compile` as having established that.
pub fn fuzz_asem_compile(data: &[u8]) {
    // Text only: the lexer's own UTF-8 handling is the `str::from_utf8` above
    // it, not something this target needs to re-derive.
    let Ok(source) = std::str::from_utf8(data) else {
        return;
    };
    if source.len() > 8 * 1024 {
        return;
    }
    let Ok(unit) = architectura_lang::compile("fuzz.asem", source) else {
        return;
    };
    // `compile` already verifies against `STANDARD`, so re-verifying proves
    // nothing. What it does not establish is *determinism*: the lowerer resolves
    // names and allocates value slots through hash maps, and a compiler whose
    // output depends on iteration order would produce checked-in modules that
    // differ between runs while every parity test still passed on each one.
    // Compiling twice and comparing the rendered programs is the property worth
    // holding, and it is cheap.
    let Ok(again) = architectura_lang::compile("fuzz.asem", source) else {
        panic!("a source that compiled once must compile again");
    };
    assert_eq!(
        unit.programs.len(),
        again.programs.len(),
        "compiling the same source twice produced a different program count"
    );
    for (first, second) in unit.programs.iter().zip(again.programs.iter()) {
        assert_eq!(
            first.route, second.route,
            "compiling the same source twice produced a different route order"
        );
        assert_eq!(
            format!(
                "{}",
                architectura_core::display_sem_program(&first.program.as_program())
            ),
            format!(
                "{}",
                architectura_core::display_sem_program(&second.program.as_program())
            ),
            "compiling the same source twice produced a different program for {}",
            first.route
        );
    }
}

/// Decode arbitrary x86 byte prefixes in all supported modes and, whenever the
/// decoder/table admission layer selects semantics, run the complete checked
/// decode-to-VM-to-RTL path. Typed invalid/unsupported results are expected.
pub fn fuzz_x86_decode_lift(data: &[u8]) {
    if data.len() < 2 {
        return;
    }
    let mode = match data[0] % 3 {
        0 => architectura::x86::REAL16,
        1 => architectura::x86::PROT32,
        _ => architectura::x86::LONG64,
    };
    // The enabled feature set is input-derived, not fixed.
    //
    // This used to be `EnabledFeatures::empty()`, which gates the decoder shut:
    // `IcedX86Decoder` rejects any instruction whose CPUID features are not
    // enabled, so with an empty set the target could never decode an SSE2, AVX,
    // AVX2, BMI2 or AES instruction at all — that is most of the vector and
    // floating-point semantics, and all of the AVX-512 encodings, unreachable
    // no matter how long it ran. Taking the set from a byte keeps the rejection
    // path reachable too: a mask that omits a feature still exercises the
    // gate, which an unconditional "enable everything" would stop testing.
    let feature_mask = data[1];
    let features = EnabledFeatures::try_from_iter(
        (0..architectura::x86::X86_MANIFEST.extensions.len())
            .filter(|id| *id >= 8 || feature_mask & (1 << id) != 0)
            .map(|id| architectura_core::DecodeFeature(u16::try_from(id).unwrap_or(u16::MAX))),
        &FUZZ_LIMITS,
    )
    .expect("the manifest's extension count is within the identifier budget");
    let context = DecodeContext::for_manifest(
        &architectura::x86::X86_MANIFEST,
        mode,
        features,
        NoDecodeState,
        &FUZZ_LIMITS,
    )
    .expect("a built-in x86 mode must form a valid decode context");
    let bytes = &data[2..data.len().min(18)];
    let Ok(outcome) = architectura::x86::decode::IcedX86Decoder.decode(bytes, 0x1000, &context)
    else {
        return;
    };
    let instruction = outcome.instruction;
    let Some(index) = architectura::x86::decode::sem_index(instruction.instruction()) else {
        return;
    };
    let Some(entry) = architectura::x86::X86_SEMANTICS.get(usize::from(index.get())) else {
        panic!("decoder returned an out-of-range x86 semantic index")
    };

    let mut emitter = RtlEmitter::new();
    let mut state = NoState;
    let mut lift = LiftCtx {
        emitter: &mut emitter,
        arch: &architectura::x86::X86_MANIFEST,
        mode,
        profile: architectura::x86::profile_of(mode).expect("built-in x86 mode has a profile"),
        insn_va: instruction.address(),
        next_va: instruction.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    if let Ok(control) =
        architectura::x86::lift_with_limits(&mut lift, &instruction, entry, &FUZZ_LIMITS)
    {
        validate_lifted_fragment(emitter, control);
    }
}

/// Decode arbitrary AArch64 words and drive every admitted fixed-width form
/// through its checked semantic program and neutral RTL validation.
#[cfg(feature = "aarch64-target")]
pub fn fuzz_aarch64_decode_lift(data: &[u8]) {
    let bytes = &data[..data.len().min(8)];
    let context = DecodeContext::for_manifest(
        &architectura::arm64::ARM64_MANIFEST,
        architectura::arm64::A64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &FUZZ_LIMITS,
    )
    .expect("the built-in A64 mode must form a valid decode context");
    let Ok(outcome) = architectura::arm64::decode::Farm64Decoder.decode(bytes, 0x2000, &context)
    else {
        return;
    };
    let instruction = outcome.instruction;
    let Some(index) = architectura::arm64::decode::sem_index(instruction.instruction()) else {
        return;
    };
    let Some(entry) = architectura::arm64::ARM64_SEMANTICS.get(usize::from(index.get())) else {
        panic!("decoder returned an out-of-range AArch64 semantic index")
    };

    let mut emitter = RtlEmitter::new();
    let mut state = NoState;
    let mut lift = LiftCtx {
        emitter: &mut emitter,
        arch: &architectura::arm64::ARM64_MANIFEST,
        mode: architectura::arm64::A64,
        profile: architectura::arm64::profile_of(architectura::arm64::A64)
            .expect("the A64 mode has a profile"),
        insn_va: instruction.address(),
        next_va: instruction.next_address(),
        image: None,
        binary_mode: BinaryMode::Image,
        arch_state: &mut state,
    };
    if let Ok(control) =
        architectura::arm64::lift_with_limits(&mut lift, &instruction, entry, &FUZZ_LIMITS)
    {
        validate_lifted_fragment(emitter, control);
    }
}

/// Build a valid, effect-rooted RTL fragment whose pure expression graph is
/// controlled by bounded input bytes. This helper is shared with the symex
/// budget target so both stages see precisely the same neutral semantics.
pub fn generated_rtl_fragment(data: &[u8]) -> Fragment {
    let widths = [1_u16, 2, 7, 8, 16, 32, 64, 65, 128, 256, 512];
    let width = widths[usize::from(data.first().copied().unwrap_or(0)) % widths.len()];
    let mut emitter = RtlEmitter::new();
    let mut current = emitter.imm(u64::from(data.get(1).copied().unwrap_or(0)), width);
    let one = emitter.imm(1, width);

    for chunk in data.get(2..).unwrap_or_default().chunks(3).take(96) {
        let kind = chunk.first().copied().unwrap_or(0) % 14;
        let literal = u64::from(chunk.get(1).copied().unwrap_or(0))
            | (u64::from(chunk.get(2).copied().unwrap_or(0)) << 8);
        let operand = emitter.imm(literal, width);
        current = match kind {
            0 => emitter.binop(BinOp::Add, current, operand, width),
            1 => emitter.binop(BinOp::Sub, current, operand, width),
            2 => emitter.binop(BinOp::Mul, current, operand, width),
            3 => emitter.binop(BinOp::And, current, operand, width),
            4 => emitter.binop(BinOp::Or, current, operand, width),
            5 => emitter.binop(BinOp::Xor, current, operand, width),
            6 => emitter.binop(BinOp::Shl, current, operand, width),
            7 => emitter.binop(BinOp::LShr, current, operand, width),
            8 => emitter.binop(BinOp::AShr, current, operand, width),
            9 => emitter.binop(BinOp::Rol, current, operand, width),
            10 => emitter.binop(BinOp::Ror, current, operand, width),
            11 => emitter.unop(UnOp::Not, current, width),
            12 => emitter.unop(UnOp::Neg, current, width),
            _ => {
                let predicate = emitter.compare(CmpOp::Eq, current, operand);
                emitter.select(predicate, current, one)
            }
        };
    }

    // Keep the generated graph observable at every width by folding it into a
    // 64-bit architectural write through an explicit conversion.
    let output = match width.cmp(&64) {
        std::cmp::Ordering::Less => emitter.zext(current, 64),
        std::cmp::Ordering::Equal => current,
        std::cmp::Ordering::Greater => emitter.trunc(current, 64),
    };
    emitter.write_reg(
        architectura::x86::X86_MANIFEST.register_file.stack_pointer,
        output,
    );
    emitter.finish_legacy(ControlEffect::FallThrough)
}

/// Drive input-shaped valid fragments through configurable neutral optimization
/// and the directed simplifier. Every successful stage is revalidated.
pub fn fuzz_rtl_optimize(data: &[u8]) {
    let data = &data[..data.len().min(FUZZ_LIMITS.input_bytes as usize)];
    let mut fragment = generated_rtl_fragment(data);
    fragment
        .validate()
        .expect("the typed RTL emitter must construct a valid fragment");

    let flags = data.first().copied().unwrap_or(u8::MAX);
    let optimize = OptimizeConfig {
        fold_constants: flags & 0x01 != 0,
        simplify_identities: flags & 0x02 != 0,
        eliminate_dead_pure: flags & 0x04 != 0,
        simplify_false_predicates: flags & 0x08 != 0,
        canonicalize_expressions: flags & 0x10 != 0,
        eliminate_common_subexpressions: flags & 0x20 != 0,
    };
    #[cfg(feature = "transform-check")]
    let generated = fragment.clone();
    let _stats = fragment
        .optimize(optimize)
        .expect("valid RTL must have a typed optimization result");
    fragment
        .validate()
        .expect("neutral optimization must preserve validity");
    #[cfg(feature = "transform-check")]
    check_transform("optimization", &generated, &fragment, &_stats.mappings);

    let simplify = architectura::simplify::SimplifyConfig {
        max_iterations: usize::from(data.get(1).copied().unwrap_or(8) & 0x0f),
        max_node_visits: usize::from(data.get(2).copied().unwrap_or(64)).saturating_mul(64),
        fold_constants: flags & 0x01 != 0,
        simplify_identities: flags & 0x02 != 0,
        use_known_bits: flags & 0x40 != 0,
        simplify_structural: flags & 0x08 != 0,
        eliminate_dead_pure: flags & 0x04 != 0,
    };
    let mut context = architectura::simplify::SimplifyContext::new(simplify);
    #[cfg(feature = "transform-check")]
    let optimized = fragment.clone();
    let _report = context
        .simplify_fragment(&mut fragment)
        .expect("valid RTL must have a typed simplification result");
    fragment
        .validate()
        .expect("directed simplification must preserve validity");
    #[cfg(feature = "transform-check")]
    check_transform(
        "directed simplification",
        &optimized,
        &fragment,
        &_report.mappings,
    );
}

/// Build a valid multi-block function over three x86 registers whose statements, sub-register
/// writes, branches, switches, and back edges are chosen by the input bytes. The shapes are the
/// ones the function passes rewrite: values written in one fragment and read in a later one,
/// constants flowing across blocks, and branches on values those constants decide.
pub fn generated_function(data: &[u8]) -> architectura::ir::Function {
    use architectura::ir::{BasicBlock, BlockId, BlockValue, CfgTarget, Terminator};
    use architectura_core::RegisterDesc;

    let mut bytes = data.iter().copied();
    let mut next = move |bound: u8| bytes.next().map_or(0, |byte| byte % bound);
    let edge = decode_edge();
    let target = |block: u8| CfgTarget::Block {
        block: BlockId(u32::from(block)),
        context: edge.clone(),
    };
    let registers = [
        architectura::x86::regmap::RAX,
        architectura::x86::regmap::RBX,
        architectura::x86::regmap::RCX,
    ];
    let register = |index: u8, bits| {
        RegisterDesc::physical(
            registers[usize::from(index)],
            architectura::x86::regmap::ARCH,
            bits,
        )
    };

    let blocks = 2 + next(7);
    let mut function = architectura::ir::Function::new(BlockId(0));
    for id in 0..blocks {
        let mut block = BasicBlock::new(BlockId(u32::from(id)), 0x1000 + u64::from(id) * 0x10);
        let mut last = None;
        for fragment in 0..1 + usize::from(next(3)) {
            let mut emitter = RtlEmitter::new();
            let mut pool = Vec::new();
            for _ in 0..1 + next(3) {
                let value = match next(4) {
                    0 => {
                        let low = emitter.reg(register(next(3), 32));
                        emitter.zext(low, 64)
                    }
                    _ => emitter.reg(register(next(3), 64)),
                };
                pool.push(value);
            }
            for _ in 0..next(6) {
                let a = pool[usize::from(next(pool.len() as u8))];
                let b = pool[usize::from(next(pool.len() as u8))];
                let constant = emitter.imm(u64::from(next(4)), 64);
                let value = match next(10) {
                    0 => constant,
                    1 => emitter.binop(BinOp::Add, a, b, 64),
                    2 => emitter.binop(BinOp::Sub, a, constant, 64),
                    3 => emitter.binop(BinOp::Xor, a, b, 64),
                    4 => emitter.binop(BinOp::And, a, b, 64),
                    5 => emitter.binop(BinOp::Mul, a, b, 64),
                    6 => emitter.binop(BinOp::Shl, a, constant, 64),
                    7 => emitter.binop(BinOp::UDiv, a, b, 64),
                    8 => {
                        let predicate = emitter.compare(CmpOp::ULt, a, b);
                        emitter.select(predicate, a, constant)
                    }
                    _ => emitter.binop(BinOp::Add, a, constant, 64),
                };
                pool.push(value);
            }
            for _ in 0..next(3) {
                let value = pool[usize::from(next(pool.len() as u8))];
                let destination = next(3);
                match next(4) {
                    0 => {
                        let low = emitter.trunc(value, 32);
                        emitter.write_reg(register(destination, 32), low);
                    }
                    1 => {
                        let low = emitter.trunc(value, 8);
                        emitter.write_reg(register(destination, 8), low);
                    }
                    _ => emitter.write_reg(register(destination, 64), value),
                }
            }
            let value = pool[usize::from(next(pool.len() as u8))];
            let constant = emitter.imm(u64::from(next(3)), 64);
            let condition = emitter.compare(CmpOp::Eq, value, constant);
            let selector = emitter.trunc(value, 8);
            last = Some((fragment, condition, selector));
            block
                .fragments
                .push(emitter.finish_legacy(ControlEffect::FallThrough));
        }
        let (fragment, condition, selector) = last.expect("every block has a fragment");
        // Forward edges keep most paths finite; the rare back edge makes a loop.
        let later = |next: &mut dyn FnMut(u8) -> u8| id + 1 + next(blocks - id - 1);
        block.terminator = if id + 1 == blocks {
            Terminator::Return { target: None }
        } else {
            match next(8) {
                0 => Terminator::Jump(target(later(&mut next))),
                1 => Terminator::Switch {
                    selector: Some(BlockValue {
                        fragment,
                        value: selector,
                    }),
                    cases: (0..next(3) + 1)
                        .map(|case| {
                            let constant = architectura_core::ControlCaseConstant::try_new(
                                8,
                                &[u64::from(case)],
                                &FUZZ_LIMITS,
                            )
                            .expect("an 8-bit case constant is admissible");
                            (constant, target(later(&mut next)))
                        })
                        .collect(),
                    default: target(later(&mut next)),
                },
                2 if id > 0 => Terminator::Branch {
                    condition: Some(BlockValue {
                        fragment,
                        value: condition,
                    }),
                    taken: target(next(id)),
                    fallthrough: target(later(&mut next)),
                },
                _ => Terminator::Branch {
                    condition: Some(BlockValue {
                        fragment,
                        value: condition,
                    }),
                    taken: target(later(&mut next)),
                    fallthrough: target(later(&mut next)),
                },
            }
        };
        function.insert_block(block);
    }
    function
        .mark_complete()
        .expect("generated function must be complete and valid");
    function
}

fn decode_edge() -> architectura_core::MaterializedDecodeEdge {
    let current = DecodeContext::for_manifest(
        &architectura::x86::X86_MANIFEST,
        architectura::x86::LONG64,
        EnabledFeatures::empty(),
        NoDecodeState,
        &FUZZ_LIMITS,
    )
    .expect("the x86 long-mode decode context is valid");
    architectura_core::materialize_decode_edge(
        &current,
        &architectura_core::DecodeContextTransition::default(),
        architectura_core::DecodeTransitionIntent::Preserve,
        None,
        None,
        &architectura::x86::X86_MANIFEST,
        &FUZZ_LIMITS,
    )
    .expect("a preserving decode edge materializes")
    .0
}

/// Run register-expression forwarding, register constant propagation, and constant control-flow
/// folding over an input-shaped function. A pass may refuse a function (it then leaves it
/// unchanged); a pass that accepts one must keep it valid. With `transform-check`, every rewrite
/// is also checked with bitwright (see `architectura::symex::check_function_transform`).
pub fn fuzz_function_passes(data: &[u8]) {
    let data = &data[..data.len().min(FUZZ_LIMITS.input_bytes as usize)];
    let arch = &architectura::x86::X86_MANIFEST;
    let mut function = generated_function(data);

    #[cfg(feature = "transform-check")]
    let before = function.clone();
    if let Ok(_stats) = function.forward_pure_register_expressions(
        arch,
        &architectura::ir::ExpressionForwardConfig::strict(),
    ) {
        function
            .validate()
            .expect("forwarding must preserve function validity");
        #[cfg(feature = "transform-check")]
        check_function_transform("forwarding", &before, &function, &_stats.mappings);
    }

    #[cfg(feature = "transform-check")]
    let before = function.clone();
    if let Ok(_stats) = function.propagate_register_constants(arch) {
        function
            .validate()
            .expect("constant propagation must preserve function validity");
        #[cfg(feature = "transform-check")]
        check_function_transform("constant propagation", &before, &function, &_stats.mappings);
    }

    #[cfg(feature = "transform-check")]
    let before = function.clone();
    if let Ok(_stats) = function.simplify_constant_control_flow() {
        function
            .validate()
            .expect("control-flow folding must preserve function validity");
        #[cfg(feature = "transform-check")]
        check_function_transform("control-flow folding", &before, &function, &_stats.mappings);
    }
}

/// With `transform-check`, a function rewrite that bitwright refutes ends the run.
#[cfg(feature = "transform-check")]
fn check_function_transform(
    stage: &str,
    before: &architectura::ir::Function,
    after: &architectura::ir::Function,
    mappings: &architectura::ir::FunctionTransformMappings,
) {
    let report = architectura::symex::check_function_transform(
        before,
        after,
        mappings,
        &architectura::x86::X86_MANIFEST,
        &architectura::symex::TransformCheckConfig::default(),
    );
    assert!(
        report.refuted.is_empty(),
        "{stage} rewrote the function wrongly: {:?}",
        report.refuted
    );
}

#[cfg(feature = "symex-target")]
fn generated_single_block_function(data: &[u8]) -> architectura::ir::Function {
    let fragment = generated_rtl_fragment(data);
    let mut block = architectura::ir::BasicBlock::new(architectura::ir::BlockId(0), 0x1000);
    block.fragments.push(fragment);
    block.terminator = architectura::ir::Terminator::Return { target: None };
    let mut function = architectura::ir::Function::new(architectura::ir::BlockId(0));
    function.insert_block(block);
    function
        .mark_complete()
        .expect("generated single-block function must be complete and valid");
    function
}

/// Vary every independently selectable symbolic-execution budget over the same
/// valid program. Building or execution may hit a typed frontier; two fresh
/// executions with identical inputs must nevertheless produce identical reports.
#[cfg(feature = "symex-target")]
pub fn fuzz_symex_budgets(data: &[u8]) {
    use std::collections::HashMap;

    use architectura::symex::{
        build_symbolic_program_with_budget, execute, DiagnosticBudgets, ExecutionConfig,
        ExpressionBudgets, MemoryBudgets, PathBudgets, RecursionBudgets, SimplificationBudgets,
        SubstitutionBudgets,
    };

    let data = &data[..data.len().min(FUZZ_LIMITS.input_bytes as usize)];
    let byte = |index: usize, default: u8| data.get(index).copied().unwrap_or(default);
    let node_budget = usize::from(byte(0, 32)).saturating_mul(4);
    let config = ExecutionConfig {
        paths: PathBudgets {
            max_steps_per_path: usize::from(byte(1, 32)),
            max_paths: usize::from(byte(2, 8) & 0x1f),
            max_block_visits_per_path: usize::from(byte(3, 4) & 0x0f),
        },
        expressions: ExpressionBudgets {
            max_nodes: usize::from(byte(4, 32)).saturating_mul(4),
        },
        substitution: SubstitutionBudgets {
            max_work_items_per_phase: usize::from(byte(5, 64)).saturating_mul(8),
        },
        recursion: RecursionBudgets {
            max_feasibility_depth: usize::from(byte(6, 8) & 0x3f),
        },
        memory: MemoryBudgets {
            max_events_per_path: usize::from(byte(7, 8) & 0x1f),
            max_bytes_per_path: usize::from(byte(8, 32)).saturating_mul(8),
        },
        diagnostics: DiagnosticBudgets {
            max_constraints_per_path: usize::from(byte(9, 8) & 0x1f),
            max_exceptional_outcomes_per_path: usize::from(byte(10, 8) & 0x1f),
            max_event_trace_entries_per_path: usize::from(byte(11, 8) & 0x1f),
        },
        // The retired recursion byte's high bits drive simplification, and the block-visit
        // byte's high bits equality saturation (small allowances, so searches are cut short).
        simplification: SimplificationBudgets {
            enabled: byte(6, 8) & 0x40 == 0,
            max_work_per_expression: u64::from(byte(6, 8) & 0x3f) * 64,
            max_saturation_work_per_expression: u64::from(byte(3, 4) >> 4) * 2048,
        },
    };
    let function = generated_single_block_function(data.get(12..).unwrap_or_default());
    let first = build_symbolic_program_with_budget(
        &function,
        &architectura::x86::X86_MANIFEST,
        node_budget,
    );
    let second = build_symbolic_program_with_budget(
        &function,
        &architectura::x86::X86_MANIFEST,
        node_budget,
    );
    match (first, second) {
        (Ok(mut first), Ok(mut second)) => {
            let bindings = HashMap::new();
            let first_report = execute(&mut first, &config, &bindings);
            let second_report = execute(&mut second, &config, &bindings);
            assert_eq!(
                first_report, second_report,
                "bounded symex must be deterministic for identical inputs"
            );
        }
        (Err(_), Err(_)) => {}
        (left, right) => panic!(
            "symbolic construction is unstable: left_ok={}, right_ok={}",
            left.is_ok(),
            right.is_ok()
        ),
    }
}

/// Disassemble, analyze, and lift arbitrary EVM bytecode.
///
/// Any byte string is a legacy EVM code object, so every input must
/// normalize, every normalized instruction must lift into valid RTL, and the
/// whole code must lift to a CFG. The analysis limits are small so that both
/// of its modes and every joining rule are reached.
#[cfg(feature = "evm-target")]
pub fn fuzz_evm_decode_lift(data: &[u8]) {
    use architectura::evm::{AnalysisLimits, EvmCode, EvmFork, EvmFunction};

    let Some((&selector, code)) = data.split_first() else {
        return;
    };
    let Ok(code) = EvmCode::parse(code, EvmFork::default()) else {
        return;
    };
    let limits = AnalysisLimits {
        call_depth: usize::from(selector % 4),
        contexts: 1 + usize::from(selector >> 5),
        max_values: 64,
        max_data_values: 4,
        work_budget: if selector & 0x10 != 0 { 0 } else { 1 << 16 },
    };
    let function = EvmFunction::normalize_with_limits(&code, &limits);
    let profile = architectura::evm::evm_profile();
    // `FUZZ_LIMITS` is sized for x86. EVM instructions are up to 33 bytes, a
    // jump-table step has 66 operands, and `EXP` unrolls 256 rounds, so the
    // EVM routes run under the standard limits a real lift uses.
    let lift_limits = architectura_core::ResourceLimits::STANDARD;
    for insn in function.instructions() {
        let mut emitter = RtlEmitter::new();
        let mut state = NoState;
        let mut lift = LiftCtx {
            emitter: &mut emitter,
            arch: &architectura::evm::EVM_MANIFEST,
            mode: architectura::evm::EVM,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        match architectura::evm::lift_with_limits(&mut lift, insn, &lift_limits) {
            Ok(control) => validate_lifted_fragment(emitter, control),
            Err(error) => panic!(
                "a normalized EVM instruction must lift: {} at 0x{:x}: {error}",
                insn.route(),
                insn.address()
            ),
        }
    }
    if let Err(error) = architectura::evm::lift_code_cfg_with(&code, &lift_limits, &limits) {
        panic!("EVM code must lift to a CFG: {error}");
    }
}

/// Normalize and lift an arbitrary CIL method body.
///
/// The fuzz input is the body's code; it is wrapped in a tiny method header
/// and lifted in the context of a real method of the checked-in
/// `IlFeatures.dll` fixture (its arguments, locals, and metadata), so token
/// operands resolve against real tables. Every instruction that normalizes
/// must lift into valid RTL; a body the normalizer rejects is a legitimate
/// outcome (unbalanced stacks, bad targets), not a crash.
#[cfg(feature = "cil-target")]
pub fn fuzz_cil_decode_lift(data: &[u8]) {
    use architectura::cil::{CilFunction, CilModule};

    static IMAGE: &[u8] = include_bytes!("../../architectura/tests/cil/fixtures/IlFeatures.dll");
    static MODULE: OnceLock<CilModule<'static>> = OnceLock::new();
    let module = MODULE.get_or_init(|| CilModule::parse(IMAGE).expect("the fixture parses"));

    // A tiny header carries at most 63 bytes of code; a fat one is not
    // needed to reach every route.
    let code = &data[..data.len().min(63)];
    if code.is_empty() {
        return;
    }
    let Some(rid) = module.methods_named("IndirectAdd").first().copied() else {
        return;
    };
    let mode = if data.len().is_multiple_of(2) {
        architectura::cil::CIL64
    } else {
        architectura::cil::CIL32
    };
    let Ok(mut body) = module.method_body(rid, mode) else {
        return;
    };
    let mut bytes = Vec::with_capacity(code.len() + 1);
    bytes.push(((code.len() as u8) << 2) | 0x2);
    bytes.extend_from_slice(code);
    let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    let Ok(parsed) = architectura::cil::cildec::MethodBody::parse(leaked, body.body.code_rva)
    else {
        return;
    };
    body.body = parsed;
    let Ok(function) = CilFunction::normalize(module, &body) else {
        return;
    };
    let profile = architectura_core::ModeProfile::flat(
        architectura::cil::pointer_bits(mode).expect("declared mode"),
    );
    for insn in function.instructions() {
        let mut emitter = RtlEmitter::new();
        let mut state = NoState;
        let mut lift = LiftCtx {
            emitter: &mut emitter,
            arch: &architectura::cil::CIL_MANIFEST,
            mode,
            profile,
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        match architectura::cil::lift_with_limits(&mut lift, insn, &FUZZ_LIMITS) {
            Ok(control) => validate_lifted_fragment(emitter, control),
            Err(error) => panic!(
                "a normalized CIL instruction must lift: {} at IL_{:04x}: {error}",
                insn.route(),
                insn.offset()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROGRAM_SEED: &str = include_str!("../corpus/owned_serialization/valid-program.json");
    const TABLE_SEED: &str = include_str!("../corpus/decode_table/valid-catch-all.json");

    #[test]
    fn checked_in_artifact_seeds_reach_the_admitted_paths() {
        load_program_json(PROGRAM_SEED.trim(), &FUZZ_LIMITS)
            .expect("owned-program seed must remain version-compatible and valid");
        load_decode_table_json(TABLE_SEED.trim(), &FUZZ_LIMITS)
            .expect("decode-table seed must remain version-compatible and valid");
        fuzz_owned_serialization(PROGRAM_SEED.trim().as_bytes());
        fuzz_decode_table(TABLE_SEED.trim().as_bytes());
    }

    #[test]
    fn deterministic_seed_smoke_covers_vm_decode_and_optimization() {
        fuzz_sem_program(include_bytes!("../corpus/sem_program/width-and-slot-seed"));
        fuzz_x86_decode_lift(include_bytes!("../corpus/x86_decode_lift/pop-rax"));
        fuzz_rtl_optimize(include_bytes!("../corpus/rtl_optimize/mutation-pattern"));
    }

    /// Input-shaped functions keep every function pass's result valid (and, with
    /// `transform-check`, proven). The inputs are a fixed pseudo-random sequence, so the passes
    /// see branches, switches, loops, and sub-register writes without a corpus.
    #[test]
    fn function_passes_smoke() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rewrites = 0;
        for _ in 0..256 {
            let input: Vec<u8> = (0..160)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    (state >> 56) as u8
                })
                .collect();
            fuzz_function_passes(&input);
            let mut function = generated_function(&input);
            let arch = &architectura::x86::X86_MANIFEST;
            let config = architectura::ir::ExpressionForwardConfig::strict();
            rewrites += function
                .forward_pure_register_expressions(arch, &config)
                .map_or(0, |stats| stats.register_reads_replaced);
            rewrites += function
                .propagate_register_constants(arch)
                .map_or(0, |stats| stats.register_reads_replaced);
            rewrites += function
                .simplify_constant_control_flow()
                .map_or(0, |stats| stats.branches_folded);
        }
        assert!(rewrites > 100, "the passes rewrote only {rewrites} times");
    }

    #[cfg(feature = "aarch64-target")]
    #[test]
    fn aarch64_seed_smoke() {
        fuzz_aarch64_decode_lift(include_bytes!(
            "../corpus/aarch64_decode_lift/arbitrary-word"
        ));
    }

    #[cfg(feature = "symex-target")]
    #[test]
    fn symex_budget_seed_smoke() {
        fuzz_symex_budgets(include_bytes!(
            "../corpus/symex_budgets/zero-and-small-budgets"
        ));
    }
}
