//! Surface syntax for the segmentation / linear-memory / rebased-register /
//! modifier-predicate VM vocabulary, plus `vec_shift_var`.

use architectura_core::limits::ResourceLimits;
use architectura_core::vm::{BuildPred, ImmExprRef, MicroOpRef};
use architectura_core::{RegRef, RegisterExtendKind, RegisterShiftKind, Segment, SegmentAccess};
use architectura_lang::package;

#[path = "support/emitted.rs"]
mod emitted;

const SOURCE: &str = r##"
language asem 1.0;
module test.x86surface;

register ST0 = physical 160;
register ESP = physical 4;
fault GP = "#GP" trigger privileged class fault;

pattern SEG {
    let off = read operand 1 : bits<32>;
    let c = cmp eq(off, off);
    let ec = const 0 : bits<32>;
    let lin = segment_address ss(off) : bits<64> data bits<32> access write stack when c code ec;
    let v = load linear(lin) : bits<32>;
    let w = load_cond linear(lin, c) : bits<32>;
    store linear(lin, v);
    store_cond linear(lin, w, c);
    let base = operand_guest_base operand 0 bytes(add(14, 80)) read : bits<64>;
    require c "flat model only";
    fault GP when c code ec;
    write reg ESP <- off : bits<32> raw;
    finish fallthrough;
}

pattern MMX {
    let x = read reg ST0[operand 0 from 160 count 8 xor 1] : bits<80>;
    write reg ST0[operand 1 from 160 count 8] <- x : bits<80>;
    let a = read operand 1 : bits<128>;
    let s = vec_shift_var signed(a, a) lanes(16, 8);
    static if operand_register_shift(2, lsr) {
        write operand 0 <- s;
    } else {
        static if operand_register_extend(2, sxtw) {
            write operand 0 <- a;
        } else {
            write operand 0 <- s;
        }
    }
    finish fallthrough;
}
"##;

fn compile() -> architectura_lang::CompiledUnit {
    architectura_lang::compile("x86surface.asem", SOURCE)
        .unwrap_or_else(|diagnostics| panic!("must compile:\n{}", diagnostics.render()))
}

fn ops<'a>(unit: &'a architectura_lang::CompiledUnit, symbol: &str) -> &'a [MicroOpRef<'static>] {
    unit.programs
        .iter()
        .find(|program| program.symbol == symbol)
        .unwrap_or_else(|| panic!("{symbol} compiled"))
        .program
        .ops()
}

#[test]
fn segmentation_and_linear_memory() {
    let unit = compile();
    let ops = ops(&unit, "SEG");
    assert!(matches!(
        ops[3],
        MicroOpRef::SegmentAddress {
            segment: Segment::Ss,
            access: SegmentAccess::Write,
            stack: true,
            guard: Some(1),
            code: Some(2),
            data: ImmExprRef::Lit(32),
            w: ImmExprRef::Lit(64),
            ..
        }
    ));
    assert!(matches!(ops[4], MicroOpRef::LoadLinear { cond: None, .. }));
    assert!(matches!(
        ops[5],
        MicroOpRef::LoadLinear { cond: Some(1), .. }
    ));
    assert!(matches!(ops[6], MicroOpRef::StoreLinear { cond: None, .. }));
    assert!(matches!(
        ops[7],
        MicroOpRef::StoreLinear { cond: Some(1), .. }
    ));
    assert!(matches!(
        ops[8],
        MicroOpRef::OperandGuestBase {
            op: 0,
            access: SegmentAccess::Read,
            ..
        }
    ));
    assert!(matches!(
        ops[9],
        MicroOpRef::Require {
            cond: 1,
            reason: "flat model only"
        }
    ));
    assert!(matches!(
        ops[10],
        MicroOpRef::TrapIfCode {
            cond: 1,
            code: 2,
            ..
        }
    ));
    assert!(matches!(
        ops[11],
        MicroOpRef::WriteReg {
            reg: RegRef::Raw(_),
            ..
        }
    ));
}

#[test]
fn rebased_registers_shift_var_and_modifier_predicates() {
    let unit = compile();
    let ops = ops(&unit, "MMX");
    assert!(matches!(
        ops[0],
        MicroOpRef::ReadReg {
            reg: RegRef::RebasedOperand {
                operand: 0,
                from_cid: 160,
                count: 8,
                xor: 1,
                ..
            },
            ..
        }
    ));
    assert!(matches!(
        ops[1],
        MicroOpRef::WriteReg {
            reg: RegRef::RebasedOperand {
                operand: 1,
                xor: 0,
                ..
            },
            ..
        }
    ));
    assert!(matches!(
        ops[3],
        MicroOpRef::VecShiftVar { signed: true, .. }
    ));
    let MicroOpRef::StaticIf { pred, els, .. } = ops[4] else {
        panic!("{:?}", ops[4])
    };
    assert!(matches!(
        pred,
        BuildPred::OperandRegisterShiftIs {
            op: 2,
            kind: RegisterShiftKind::Lsr
        }
    ));
    assert!(matches!(
        els[0],
        MicroOpRef::StaticIf {
            pred: BuildPred::OperandRegisterExtendIs {
                op: 2,
                kind: RegisterExtendKind::Sxtw
            },
            ..
        }
    ));
}

#[test]
fn x86_surface_emits_and_round_trips() {
    let rust = architectura_lang::compile_to_rust("x86surface.asem", SOURCE).expect("emits");
    for needle in [
        "SegmentAddress { dst: 3, segment: architectura_core::Segment::Ss",
        "RegRef::RebasedOperand { operand: 0",
        "RegRef::Raw(",
        "TrapIfCode {",
        "kind: architectura_core::RegisterShiftKind::Lsr",
        "VecShiftVar {",
    ] {
        assert!(
            emitted::contains(&rust, needle),
            "missing {needle}:\n{rust}"
        );
    }
    let unit = compile();
    let text = package::encode(&package::build_package(&unit));
    let loaded = package::load_package(&text, &ResourceLimits::STANDARD).expect("loads + verifies");
    assert_eq!(loaded.len(), unit.programs.len());
}
