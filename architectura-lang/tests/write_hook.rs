//! `write_hook`: the Asem form of a dispatch-time register-write transformer.
//! `VECTOR_OVERLAP` below exercises the language; the checked-in ARM64 V/Z
//! overlap hook (`architectura/semantics/arm64/neon_vector_state.asem`, which replaced the
//! hand-written `vector_state::wrap_program` slot for slot) is compiled here
//! and must match the generated module used at dispatch for every program.
use architectura::arm64::{
    decode::{Farm64Decoder, FarmInsn},
    programs, A64, ARM64_MANIFEST, ARM64_SEMANTICS,
};
use architectura_core::{
    apply_write_hook, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, MicroOpRef,
    NoDecodeState, RegRef, ResourceLimits, SemProgram, WriteHookRef,
};
use std::sync::OnceLock;

#[path = "support/emitted.rs"]
mod emitted;

const VECTOR_OVERLAP: &str = r#"
language asem 1.0;
module arm64.write_hook_test;

register V = physical 256 arch 1 count 32;
register STREAMING = system 1281 arch 1;

opaque intrinsic write_extent {
    identity: "aarch64.simd.write_extent";
    revision: 0;
    reason: architecture_intrinsic;
    inputs: ();
    outputs: ();
    default_output: value defined;
    registers: (register(STREAMING) : bits<1> read);
    memory: none;
    faults: none;
    control: fall_through;
    choices: none;
    volatile: true;
    fidelity: {
        coverage: opaque_dataflow;
        determinism: deterministic;
        choice_kinds: (none);
        facets: (external, registers, ordering);
        approximation: unknown;
        evidence: (none);
        reasons: (missing_architectural_state, opaque_primitive);
    };
}

write_hook vector_overlap on register V max_bits 128 {
    identity "aarch64.simd.{mnemonic}.overlap.{hash}";
    list_spill @slot(9) count 4;
    prologue {
        opaque (extent) = write_extent() : bits<16>;
        let zero_upper = choose constrained_unpredictable scope instruction_execution key 0x5356455a4552_4f55 : bits<1>;
    }
    before_write(target) {
        let saved = read decoded operand target parent bits<2048> zero_extend;
    }
    after_write(target, guard) {
        let low = read decoded operand target parent bits<128> preserve;
        let merged = const 0 : bits<2048>;
        let merged = vec_insert(merged, low, 0);
        let zero @slot(8) = const 0 : bits<128>;
        static for part in {1 .. 16} {
            let offset = const lit(mul(part, 128)) : bits<16>;
            let inside = cmp ult(offset, extent);
            let inside = binop or(inside, zero_upper) : bits<1>;
            let upper = vec_extract(saved, part) : bits<128>;
            let upper = select(inside, zero, upper);
            let merged = vec_insert(merged, upper, part);
        }
        when guard {
            write decoded operand target <- merged : bits<2048> parent bits<2048> zero_extend;
        }
    }
}
"#;

fn hook() -> &'static WriteHookRef<'static> {
    static HOOK: OnceLock<&'static WriteHookRef<'static>> = OnceLock::new();
    HOOK.get_or_init(|| {
        let unit = architectura_lang::compile("write_hook_test.asem", VECTOR_OVERLAP)
            .unwrap_or_else(|d| panic!("{}", d.render()));
        assert_eq!(unit.write_hooks.len(), 1);
        unit.write_hooks[0].hook
    })
}

fn checked_in_hook() -> &'static WriteHookRef<'static> {
    static HOOK: OnceLock<&'static WriteHookRef<'static>> = OnceLock::new();
    HOOK.get_or_init(|| {
        let unit = architectura_lang::compile_with_loader(
            "neon_vector_state.asem",
            include_str!("../../architectura/semantics/arm64/neon_vector_state.asem"),
            &architectura_lang::RegisterEnv::new(),
            &architectura_lang::FileLoader::new(
                "neon_vector_state.asem",
                std::path::Path::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../architectura/semantics/arm64/neon_vector_state.asem"
                )),
            ),
        )
        .unwrap_or_else(|d| panic!("{}", d.render()));
        assert_eq!(unit.write_hooks.len(), 1);
        unit.write_hooks[0].hook
    })
}

fn context() -> &'static DecodeContext<NoDecodeState> {
    static CONTEXT: OnceLock<DecodeContext<NoDecodeState>> = OnceLock::new();
    CONTEXT.get_or_init(|| {
        DecodeContext::for_manifest(
            &ARM64_MANIFEST,
            A64,
            EnabledFeatures::try_from_iter(
                (0..ARM64_MANIFEST.extensions.len()).map(|i| DecodeFeature(i as u16)),
                &ResourceLimits::STANDARD,
            )
            .unwrap(),
            NoDecodeState,
            &ResourceLimits::STANDARD,
        )
        .unwrap()
    })
}

fn decoded(word: u32) -> FarmInsn {
    Farm64Decoder
        .decode(&word.to_le_bytes(), 0x1000, context())
        .unwrap_or_else(|e| panic!("{word:#010x}: {e:?}"))
        .instruction
}

/// Decoded operand shapes: V registers at 128/64/32 bits, one- and
/// four-register lists, table lists, element inserts, pairs, a scalable Z
/// form (rejected by `max_bits`), and a GPR-only form (no class operand).
const WORDS: &[u32] = &[
    0x4e22_8420, // ADD v0.16b, v1.16b, v2.16b
    0x0e22_8420, // ADD v0.8b, v1.8b, v2.8b
    0x1e22_2820, // FADD s0, s1, s2
    0x4c40_0020, // LD4 {v0.16b-v3.16b}, [x1]
    0x4c40_7020, // LD1 {v0.16b}, [x1]
    0x4d40_9020, // LD1 {v0.s}[1], [x1]
    0x4e03_2020, // TBL v0.16b, {v1.16b, v2.16b}, v3.16b
    0x4e0c_1c20, // MOV v0.s[1], w1
    0x3dc0_0020, // LDR q0, [x1]
    0xad40_0440, // LDP q0, q1, [x2]
    0x0422_0000, // ADD z0.b, z1.b, z2.b
    0x8b02_0020, // ADD x0, x1, x2
];

/// Slot count, canonical encoding (every op, slot, register, width and
/// descriptor; independent of borrowed/owned descriptor storage) and identity.
fn rendered(program: Option<&'static SemProgram>) -> Option<(u16, Vec<u8>, Option<&'static str>)> {
    use architectura_core::{CanonicalEncode, CanonicalEncoder};
    program.map(|p| {
        let mut encoded = CanonicalEncoder::new(64 * 1024 * 1024).unwrap();
        p.encode_canonical(&mut encoded).unwrap();
        (
            p.n_slots,
            encoded.as_bytes().to_vec(),
            p.explicit_identity(),
        )
    })
}

/// Every ARM64 program × every operand shape: the checked-in hook source,
/// compiled now, and the generated hook `vector_state` dispatches through
/// agree op for op, slot for slot, and on identity, revision and compound
/// boundaries — including when neither applies.
#[test]
fn checked_in_vector_overlap_source_matches_dispatch_for_every_program() {
    let hook = checked_in_hook();
    let mut hooked = 0usize;
    let mut compared = 0usize;
    for &word in WORDS {
        let insn = decoded(word);
        for entry in ARM64_SEMANTICS.iter() {
            let Some(original) = programs::program_for(entry.mnemonic) else {
                continue;
            };
            let expected = architectura::arm64::vector_state::program_for_view(&insn, entry);
            let actual = apply_write_hook(hook, original, &insn, entry.mnemonic);
            compared += 1;
            if let (Some(e), Some(a)) = (expected, actual) {
                hooked += 1;
                assert_eq!(e.revision(), a.revision(), "{word:#x} {}", entry.mnemonic);
                assert_eq!(
                    format!("{:?}", e.compound_instruction()),
                    format!("{:?}", a.compound_instruction()),
                    "{word:#x} {}",
                    entry.mnemonic
                );
            }
            assert_eq!(
                rendered(expected),
                rendered(actual),
                "{word:#x} {}",
                entry.mnemonic
            );
        }
    }
    eprintln!("{compared} program/shape pairs compared, {hooked} hooked by both");
    assert!(compared > 1000, "only {compared} programs compared");
    assert!(hooked > 100, "only {hooked} programs hooked");
}

/// `apply_write_hook` caches per class-operand shape. `LD1 {v0.16b}` (operand
/// 0 is a one-register list) and `LDR q0` (operand 0 is the register itself)
/// name the same register at the same index, but only a register operand is a
/// `WriteOp` target, so the two must not share a cache entry. Each hook here is
/// compiled fresh, so no other test can have filled its entries; the order of
/// the two lookups must not change either answer.
#[test]
fn cache_tells_a_one_register_list_from_a_register() {
    let fresh = || {
        let unit = architectura_lang::compile("write_hook_test.asem", VECTOR_OVERLAP)
            .unwrap_or_else(|d| panic!("{}", d.render()));
        unit.write_hooks[0].hook
    };
    let list = decoded(0x4c40_7020); // LD1 {v0.16b}, [x1]
    let register = decoded(0x3dc0_0020); // LDR q0, [x1]
    for mnemonic in ["MOV", "LDR"] {
        let original = programs::program_for(mnemonic).expect("program");
        let alone_list = rendered(apply_write_hook(fresh(), original, &list, mnemonic));
        let alone_register = rendered(apply_write_hook(fresh(), original, &register, mnemonic));
        assert!(
            alone_register.is_some(),
            "{mnemonic} writes the LDR q0 register"
        );

        let hook = fresh();
        let register_first = rendered(apply_write_hook(hook, original, &register, mnemonic));
        let list_second = rendered(apply_write_hook(hook, original, &list, mnemonic));
        assert_eq!(register_first, alone_register, "{mnemonic}: register first");
        assert_eq!(list_second, alone_list, "{mnemonic}: list after register");

        let hook = fresh();
        let list_first = rendered(apply_write_hook(hook, original, &list, mnemonic));
        let register_second = rendered(apply_write_hook(hook, original, &register, mnemonic));
        assert_eq!(list_first, alone_list, "{mnemonic}: list first");
        assert_eq!(
            register_second, alone_register,
            "{mnemonic}: register after list"
        );
    }
}

#[test]
fn hooked_program_verifies_for_its_instruction() {
    let insn = decoded(0x4e22_8420);
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|e| e.mnemonic == "ADD")
        .expect("ADD entry");
    let original = programs::program_for("ADD").expect("ADD program");
    let hooked = apply_write_hook(hook(), original, &insn, "ADD").expect("ADD v writes V");
    assert_eq!(hooked.n_slots, original.n_slots + 13);
    assert!(hooked
        .explicit_identity()
        .unwrap()
        .starts_with("aarch64.simd.add.overlap."));
    architectura_core::verify_program_for_insn(hooked, &insn, entry).expect("hooked ADD verifies");
}

#[test]
fn compiled_hook_layout() {
    let hook = hook();
    assert_eq!(hook.slots, 13);
    assert_eq!(hook.max_bits, 128);
    assert_eq!(hook.class.first_cid, 256);
    assert_eq!(hook.class.count, 32);
    let spill = hook.list_spill.unwrap();
    assert_eq!(
        (spill.first, spill.count, spill.saved, spill.width),
        (9, 4, 2, 2048)
    );
    assert_eq!(hook.prologue.len(), 2);
    assert_eq!(hook.before_write.len(), 1);
    // low, merged, insert, zero, 15 × 6 per part, the guarded commit.
    assert_eq!(hook.after_write.len(), 4 + 15 * 6 + 1);
    assert!(matches!(
        hook.after_write.last(),
        Some(MicroOpRef::WriteRegCond {
            reg: RegRef::DecodedOperand {
                operand: architectura_core::HOOK_TARGET_OPERAND,
                parent_bits: 2048,
                ..
            },
            src: 4,
            cond: architectura_core::HOOK_GUARD_SLOT,
            ..
        })
    ));
}

#[test]
fn rust_emission_renders_hook_data_and_transformer() {
    let unit = architectura_lang::compile("write_hook_test.asem", VECTOR_OVERLAP).unwrap();
    let module = architectura_lang::emit::render_module("write_hook_test.asem", &unit).unwrap();
    assert!(emitted::contains(&module,
        "pub static VECTOR_OVERLAP: architectura_core::WriteHookRef<'static> = architectura_core::WriteHookRef {"
    ));
    assert!(emitted::contains(&module, "list_spill: Some(architectura_core::WriteHookListSpill { first: 9, count: 4, saved: 2, width: 2048 }),"));
    assert!(emitted::contains(&module, "pub fn vector_overlap(original: &'static SemProgram, insn: &dyn architectura_core::InsnView, mnemonic: &'static str) -> Option<&'static SemProgram> {"));
    assert!(emitted::contains(
        &module,
        "architectura_core::apply_write_hook(&VECTOR_OVERLAP, original, insn, mnemonic)"
    ));
}

#[test]
fn asemc_package_round_trips_the_hook() {
    let unit = architectura_lang::compile("write_hook_test.asem", VECTOR_OVERLAP).unwrap();
    let text =
        architectura_lang::package::encode(&architectura_lang::package::build_package(&unit));
    let loaded = architectura_lang::package::load_write_hooks(&text).unwrap();
    assert_eq!(loaded.len(), 1);
    let insn = decoded(0x4c40_0020);
    for entry in ARM64_SEMANTICS
        .iter()
        .filter(|e| e.mnemonic.starts_with("LD"))
    {
        let Some(original) = programs::program_for(entry.mnemonic) else {
            continue;
        };
        assert_eq!(
            rendered(apply_write_hook(loaded[0], original, &insn, entry.mnemonic)),
            rendered(apply_write_hook(hook(), original, &insn, entry.mnemonic)),
            "{}",
            entry.mnemonic
        );
    }
}

fn hook_error(body: &str) -> String {
    let source = format!(
        "language asem 1.0;\nmodule t;\nregister V = physical 256 arch 1 count 32;\nregister X = physical 0 arch 1;\n{body}"
    );
    match architectura_lang::compile("t.asem", &source) {
        Ok(_) => panic!("expected a diagnostic for:\n{body}"),
        Err(diagnostics) => diagnostics.render(),
    }
}

#[test]
fn write_hook_diagnostics() {
    let ok_before =
        "before_write(t) { let s = read decoded operand t parent bits<2048> zero_extend; }";
    let ok_after = "after_write(t, g) { when g { write decoded operand t <- s : bits<2048> parent bits<2048> zero_extend; } }";
    let cases = [
        (
            format!("write_hook h on register X max_bits 128 {{ identity \"i\"; {ok_before} {ok_after} }}"),
            "is not a register bank",
        ),
        (
            format!("write_hook h on register V max_bits 128 {{ {ok_before} {ok_after} }}"),
            "needs an `identity",
        ),
        (
            format!("write_hook h on register V max_bits 128 {{ identity \"i\"; prologue {{ let x = read decoded operand t parent bits<128> preserve; }} {ok_before} {ok_after} }}"),
            "names no register",
        ),
        (
            format!("write_hook h on register V max_bits 128 {{ identity \"i\"; {ok_before} after_write(t, g) {{ let x = select(g, s, s); }} }}"),
            "uses the write guard outside a guarded register write",
        ),
        (
            format!("write_hook h on register V max_bits 128 {{ identity \"i\"; list_spill @slot(9) count 4; before_write(t) {{ let s = read decoded operand t parent bits<2048> zero_extend; let u = snapshot(s) : bits<2048>; }} {ok_after} }}"),
            "must bind exactly one value",
        ),
        (
            format!("write_hook h on register V max_bits 128 {{ identity \"i\"; {ok_before} after_write(t, g) {{ store(s, s); }} }}"),
            "outside the write-hook vocabulary",
        ),
        (
            "pattern p { let x = read decoded operand t parent bits<128> preserve; finish fallthrough; }".to_owned(),
            "names no register",
        ),
    ];
    for (body, expected) in cases {
        let rendered = hook_error(&body);
        assert!(rendered.contains(expected), "{body}\n---\n{rendered}");
    }
}
