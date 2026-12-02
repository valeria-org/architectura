//! Asem surface constructs over existing VM ops: structured NEON accesses,
//! register banks, user `table`s, hex/negative literals, meta operand
//! indices, range members in `static for` sets, and `@exact`.

use architectura_core::limits::ResourceLimits;
use architectura_core::vm::{ImmExprRef, MicroOpRef};
use architectura_core::RegRef;
use architectura_lang::package;

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r#"
language asem 1.0;
module test.surface;

register ZA = system 1024 arch 1 count 256;
register ZT = physical 40;

table qarma_sub : bits<4> = { 11, 6, 8, 15, 12, 0, 9, 14, 3, 7, 4, 5, 13, 2, 1, 10 };
table wide : bits<32> = { 0x7f800000, -1, 3 };

pattern LD2 {
    structured_load(list: operand 0, mem: operand 1, interleave: true, replicate: false);
    finish fallthrough;
}

pattern ST1 {
    structured_store(list: operand 0, mem: operand add(0, 1), interleave: false);
    finish fallthrough;
}

pattern BANKS {
    let idx = read operand 1 : bits<8>;
    let row = read reg ZA[idx] : bits<2048>;
    let one = read reg ZA[3] : bits<2048>;
    write reg ZA[idx] <- one : bits<2048>;
    let c = cmp eq(idx, idx);
    when c {
        write reg ZA[idx] <- row : bits<2048>;
    }
    let t = read reg ZT[idx; 4] : bits<512>;
    write reg ZT[sub(4, 1)] <- t : bits<512>;
    finish fallthrough;
}

pattern LUTS {
    let x = read operand 1 : bits<4>;
    let y = lut qarma_sub(x) : bits<4>;
    let k = const wide[0] : bits<32>;
    let m = const -1 : bits<256>;
    let h = const 0xfffc : bits<16>;
    write operand 0 <- y;
    finish fallthrough;
}

template meta_ops(p: width) {
    let a = read operand p : bits<64>;
    let e = effective_address operand add(p, 1);
    let b = memory_base operand add(p, 1);
    let i = memory_index operand add(p, 1);
    let d = const mem_disp(add(p, 1)) : bits<64>;
    write operand sub(p, 1) <- a;
    finish fallthrough;
}

program META route "META" = meta_ops(1);

pattern RANGES @exact {
    static for n in {0 .. 4, 7} {
        let v = read reg ZA[n] : bits<2048>;
        static for lane in 0 .. 2 {
            let z = const 0 : bits<8>;
        }
        write reg ZA[add(n, 1)] <- v : bits<2048>;
    }
    finish fallthrough;
}
"#;

fn program<'a>(
    unit: &'a architectura_lang::CompiledUnit,
    symbol: &str,
) -> &'a architectura_lang::CompiledProgram {
    unit.programs
        .iter()
        .find(|program| program.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} compiled"))
}

fn compile() -> architectura_lang::CompiledUnit {
    architectura_lang::compile("surface.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()))
}

#[test]
fn structured_accesses_lower_without_slots() {
    let unit = compile();
    let ld2 = program(&unit, "LD2");
    assert_eq!(ld2.program.slot_count(), 0);
    assert!(matches!(
        ld2.program.ops()[0],
        MicroOpRef::StructuredLoad {
            list: 0,
            mem: 1,
            interleave: true,
            replicate: false
        }
    ));
    assert!(matches!(
        program(&unit, "ST1").program.ops()[0],
        MicroOpRef::StructuredStore {
            list: 0,
            mem: 1,
            interleave: false
        }
    ));
}

#[test]
fn register_banks_resolve_dynamic_and_static_indices() {
    let unit = compile();
    let ops = program(&unit, "BANKS").program.ops();
    let MicroOpRef::ReadReg {
        reg:
            RegRef::Indexed {
                base,
                index: 0,
                count: 256,
                index_bits: 8,
            },
        ..
    } = ops[1]
    else {
        panic!("dynamic bank read: {:?}", ops[1]);
    };
    assert_eq!(base.cid, 1024);
    let MicroOpRef::ReadReg {
        reg: RegRef::Named(three),
        ..
    } = ops[2]
    else {
        panic!("static bank read: {:?}", ops[2]);
    };
    assert_eq!(three.cid, 1027);
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::WriteRegCond {
            reg: RegRef::Indexed { count: 256, .. },
            ..
        }
    )));
    assert!(ops.iter().any(|op| matches!(
        op,
        MicroOpRef::ReadReg {
            reg: RegRef::Indexed { count: 4, .. },
            ..
        }
    )));
    assert!(ops.iter().any(
        |op| matches!(op, MicroOpRef::WriteReg { reg: RegRef::Named(id), .. } if id.cid == 43)
    ));
}

#[test]
fn static_bank_index_is_bounds_checked() {
    let source = SOURCE.replace("read reg ZA[3]", "read reg ZA[256]");
    let error = architectura_lang::compile("surface.asem", &source).expect_err("out of range");
    assert!(
        error.render().contains("out of range"),
        "{}",
        error.render()
    );
}

#[test]
fn user_tables_and_literals() {
    let unit = compile();
    let ops = program(&unit, "LUTS").program.ops();
    let MicroOpRef::Lut {
        table,
        elem_bits: ImmExprRef::Lit(4),
        ..
    } = ops[1]
    else {
        panic!("lut: {:?}", ops[1]);
    };
    assert_eq!(
        table,
        &[11, 6, 8, 15, 12, 0, 9, 14, 3, 7, 4, 5, 13, 2, 1, 10]
    );
    assert!(matches!(
        ops[2],
        MicroOpRef::Const {
            val: ImmExprRef::Lit(0x7f80_0000),
            ..
        }
    ));
    assert!(matches!(
        ops[3],
        MicroOpRef::Const {
            val: ImmExprRef::Lit(-1),
            w: ImmExprRef::Lit(256),
            ..
        }
    ));
    assert!(matches!(
        ops[4],
        MicroOpRef::Const {
            val: ImmExprRef::Lit(0xfffc),
            ..
        }
    ));
    let rust = architectura_lang::compile_to_rust("surface.asem", SOURCE).expect("emits");
    assert!(
        emitted::contains(
            &rust,
            "table: &[11, 6, 8, 15, 12, 0, 9, 14, 3, 7, 4, 5, 13, 2, 1, 10]"
        ),
        "{rust}"
    );
    assert!(emitted::contains(
        &rust,
        "StructuredLoad { list: 0, mem: 1, interleave: true, replicate: false }"
    ));
}

#[test]
fn meta_operand_indices_fold_at_instantiation() {
    let unit = compile();
    let ops = program(&unit, "META").program.ops();
    assert!(matches!(ops[0], MicroOpRef::ReadOp { op: 1, .. }));
    assert!(matches!(ops[1], MicroOpRef::EffAddr { op: 2, .. }));
    assert!(matches!(ops[2], MicroOpRef::MemBase { op: 2, .. }));
    assert!(matches!(ops[3], MicroOpRef::MemIndex { op: 2, .. }));
    assert!(matches!(
        ops[4],
        MicroOpRef::Const {
            val: ImmExprRef::MemDisp(2),
            ..
        }
    ));
    assert!(matches!(ops[5], MicroOpRef::WriteOp { op: 0, .. }));
}

#[test]
fn set_ranges_expand_and_exact_keeps_loop_bodies() {
    let unit = compile();
    let ops = program(&unit, "RANGES").program.ops();
    let reads: Vec<u32> = ops
        .iter()
        .filter_map(|op| match op {
            MicroOpRef::ReadReg {
                reg: RegRef::Named(id),
                ..
            } => Some(id.cid - 1024),
            _ => None,
        })
        .collect();
    assert_eq!(reads, [0, 1, 2, 3, 7]);
    // `@exact`: the invariant constant stays inside each `Unroll`.
    for op in ops {
        if let MicroOpRef::Unroll { body, .. } = op {
            assert_eq!(body.len(), 1);
        }
    }
}

#[test]
fn surface_package_round_trips() {
    let unit = compile();
    let text = package::encode(&package::build_package(&unit));
    let loaded = package::load_package(&text, &ResourceLimits::STANDARD).expect("loads + verifies");
    assert_eq!(loaded.len(), unit.programs.len());
}

#[test]
fn stack_effect_metadata_follows_template_instantiation() {
    use architectura_core::OperandStackEffect::{Apply, Peek};

    let source = r#"
language asem 1.0;
module evm.effects;
register EVM_SP = physical 4094 arch 6;
fault EVM_STACK_UNDERFLOW = "evm.stack_underflow" trigger software class trap;
fault EVM_STACK_OVERFLOW = "evm.stack_overflow" trigger software class trap;

template binary<Op: binop>() stack evm (a, b) -> (r) {
    let r = binop Op(a, b) : bits<256>;
}
template dup() stack evm peek(value) -> (value) {}
template store_word() stack evm (address, value) -> () {
    let dest = trunc(address) : bits<64>;
    store(dest, value);
}
template raw() { finish fallthrough; }

program FIRST route "ADD" = binary<add>();
program SECOND route "SUB" = binary<sub>();
program COPY route "DUP" = dup();
program STORE route "STORE" = store_word();
program FIRST_STACK_EFFECT route "LEGACY" = raw();
"#;
    let unit = architectura_lang::compile("effects.asem", source)
        .unwrap_or_else(|d| panic!("must compile:\n{}", d.render()));
    let rust = architectura_lang::emit::render_module("effects.asem", &unit).expect("renders");
    let (_, metadata) = rust
        .split_once("pub mod stack_effects {\n")
        .expect("public metadata");
    let (metadata, _) = metadata.split_once("\n}\n").expect("end of metadata");
    for (symbol, effect) in [
        ("FIRST", Apply { pops: 2, pushes: 1 }),
        ("SECOND", Apply { pops: 2, pushes: 1 }),
        ("COPY", Peek),
        ("STORE", Apply { pops: 2, pushes: 0 }),
    ] {
        assert_eq!(program(&unit, symbol).stack_effect, Some(effect));
    }
    for declaration in [
        "pub const FIRST: OperandStackEffect = OperandStackEffect::Apply { pops: 2, pushes: 1 };",
        "pub const SECOND: OperandStackEffect = OperandStackEffect::Apply { pops: 2, pushes: 1 };",
        "pub const COPY: OperandStackEffect = OperandStackEffect::Peek;",
        "pub const STORE: OperandStackEffect = OperandStackEffect::Apply { pops: 2, pushes: 0 };",
    ] {
        assert!(emitted::contains(metadata, declaration), "{declaration}");
    }
    // The authored program still owns the former flat constant's name and route.
    assert_eq!(program(&unit, "FIRST_STACK_EFFECT").stack_effect, None);
    assert!(!emitted::contains(metadata, "FIRST_STACK_EFFECT"));
    assert!(emitted::contains(
        &rust,
        "pub static FIRST_STACK_EFFECT: SemProgram"
    ));
    assert!(emitted::contains(
        &rust,
        "\"LEGACY\" => Some(&FIRST_STACK_EFFECT)"
    ));

    let raw = "language asem 1.0; module test.raw; pattern RAW { finish fallthrough; }";
    let raw_rust =
        architectura_lang::compile_to_rust("raw.asem", raw).expect("renders raw program");
    assert!(!emitted::contains(&raw_rust, "mod stack_effects"));
}

#[test]
fn stack_effect_rejects_width_and_profile_mismatches() {
    use architectura_core::RegisterId;
    use architectura_lang::RegisterEnv;

    const SOURCE: &str = r#"
language asem 1.0;
module evm.profile;
register EVM_SP = physical 4094 arch 6;
register EVM_MSIZE = physical 4093 arch 6;
fault EVM_STACK_UNDERFLOW = "evm.stack_underflow" trigger software class trap;
template size() stack evm (a, b) -> (r) {
    let r = binop add(a, b) : bits<256>;
    let size = trunc(a) : bits<64>;
    write reg EVM_MSIZE <- size : bits<64>;
}
program SIZE route "SIZE" = size();
"#;
    let plain = RegisterEnv::new();
    let diagnostic = |source: &str, registers: &RegisterEnv| {
        architectura_lang::compile_with("profile.asem", source, registers)
            .expect_err("invalid stack contract")
            .render()
    };
    let narrow = SOURCE.replace("binop add(a, b) : bits<256>", "cmp eq(a, b)");
    let error = diagnostic(&narrow, &plain);
    assert!(
        error.contains("stack output") && error.contains("expected bits<256>"),
        "{error}"
    );

    let wrong_fault = SOURCE.replace("evm.stack_underflow", "wrong.fault");
    assert!(diagnostic(&wrong_fault, &plain).contains("evm.stack_underflow"));
    let alias = SOURCE
        .replace(
            "template size",
            "fault AGAIN = \"evm.stack_underflow\" trigger software class trap;\ntemplate size",
        )
        .replace(
            "let size =",
            "let same = cmp eq(a, b); fault AGAIN when same;\nlet size =",
        );
    assert!(diagnostic(&alias, &plain).contains("aliases EVM_STACK_UNDERFLOW"));
    let wrong_sp = SOURCE.replace("physical 4094", "physical 0");
    assert!(diagnostic(&wrong_sp, &plain).contains("requires EVM_SP"));
    let wrong_size = SOURCE.replace("physical 4093", "physical 0");
    assert!(diagnostic(&wrong_size, &plain).contains("requires EVM_MSIZE"));

    // The compile-time environment takes precedence over a sound source declaration.
    let mut aliased = RegisterEnv::new();
    aliased.insert("EVM_MSIZE", RegisterId::physical(4094, 6).at_offset(8));
    assert!(diagnostic(SOURCE, &aliased).contains("aliases EVM_SP"));
}
