//! Reference check of the forward facts `register_bit_effects` reports for
//! register writes: every bit claimed known, and every unsigned range, must
//! hold for the value the independent `archsem-ref` evaluator writes.
//!
//! Facts are must-facts over every input and every admissible choice binding
//! (see the Architectura Book on bit-facts soundness). Each form of the register and memory
//! corpora runs from edge-value and random register states, address-derived
//! memory, and several choice bindings per state, so an undefined output
//! bound to different admissible values is checked against the same facts.
//! `demanded_bits_reference` runs the same check on every input it executes.

#[path = "support/x86_reference.rs"]
mod reference;

use architectura::simplify::{register_bit_effects, OutputDemand, RegisterBitEffects};
use architectura_core::{RegisterDesc, RegisterRole};
use reference::{cases, check_write_facts, execute, lift, FactCoverage, Rng};

/// Random register states per form, on top of the edge states.
const RANDOM_STATES: usize = 48;
/// Choice bindings per register state.
const CHOICES: u64 = 4;

/// Edge values for a `bits`-wide register: zero, all ones, the sign bit
/// alone, one below it, alternating patterns, and small counts.
fn edges(bits: u16) -> Vec<Vec<u64>> {
    let limbs = usize::from(bits).div_ceil(64);
    let fill = |pattern: u64| -> Vec<u64> {
        let mut out = vec![pattern; limbs];
        if !bits.is_multiple_of(64) {
            *out.last_mut().unwrap() &= (1 << (bits % 64)) - 1;
        }
        out
    };
    let bit = |index: u16| -> Vec<u64> {
        let mut out = vec![0; limbs];
        out[usize::from(index / 64)] = 1 << (index % 64);
        out
    };
    let mut out = vec![
        fill(0),
        fill(u64::MAX),
        fill(0xaaaa_aaaa_aaaa_aaaa),
        fill(0x5555_5555_5555_5555),
        bit(bits - 1),
        bit(0),
    ];
    let mut below_sign = fill(u64::MAX);
    let top = bits - 1;
    below_sign[usize::from(top / 64)] &= !(1 << (top % 64));
    out.push(below_sign);
    for small in [1_u64, 2, 7, 31, 32, 63, 64, 65] {
        let mut value = vec![0; limbs];
        value[0] = small & fill(u64::MAX)[0];
        out.push(value);
    }
    out
}

fn check_form(
    name: &str,
    bytes: &[u8],
    rng: &mut Rng,
    coverage: &mut FactCoverage,
) -> RegisterBitEffects {
    let fragment = lift(bytes);
    let effects = register_bit_effects(&fragment, &OutputDemand::all())
        .unwrap_or_else(|error| panic!("{name}: analysis failed: {error:?}"));
    let reads: Vec<RegisterDesc> = effects.reads.iter().map(|read| read.register).collect();
    let mut states: Vec<Vec<(RegisterDesc, Vec<u64>)>> = Vec::new();
    // Every read register at the same edge value, then each register at an
    // edge value with the others random.
    let edge_count = reads.iter().map(|r| edges(r.bits).len()).max().unwrap_or(0);
    for index in 0..edge_count {
        states.push(
            reads
                .iter()
                .map(|r| {
                    let all = edges(r.bits);
                    (*r, all[index % all.len()].clone())
                })
                .collect(),
        );
    }
    for (slot, register) in reads.iter().enumerate() {
        for edge in edges(register.bits) {
            states.push(
                reads
                    .iter()
                    .enumerate()
                    .map(|(other, r)| {
                        let value = if other == slot {
                            edge.clone()
                        } else {
                            rng.limbs(r.bits)
                        };
                        (*r, value)
                    })
                    .collect(),
            );
        }
    }
    for _ in 0..RANDOM_STATES {
        states.push(reads.iter().map(|r| (*r, rng.limbs(r.bits))).collect());
    }
    for state in &states {
        let memory = rng.next();
        for choice in 0..CHOICES {
            let run = execute(&fragment, state, memory, rng.next() ^ choice);
            assert!(
                run.execution.completion.is_ok(),
                "{name}: {:?}",
                run.execution.completion
            );
            check_write_facts(name, &fragment, &effects, &run, coverage);
        }
    }
    effects
}

#[test]
fn written_values_satisfy_their_reported_facts() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut coverage = FactCoverage::default();
    for (name, bytes) in cases() {
        check_form(name, bytes, &mut rng, &mut coverage);
    }
    assert!(coverage.values > 10_000, "{}", coverage.values);
    assert!(coverage.known_bits > 0 && coverage.ranged > 0);
}

/// The facts the semantics determine for a few forms, so that a regression
/// to weaker (still sound) facts is noticed too. Each is checked in the
/// written value's own coordinates.
#[test]
fn x86_forms_report_the_expected_write_facts() {
    let writes = |bytes: &[u8]| register_bit_effects(&lift(bytes), &OutputDemand::all()).unwrap();
    // The value written to the general register with this `cid`.
    let gpr = |effects: &RegisterBitEffects, cid: u32| {
        effects
            .writes
            .iter()
            .find(|w| w.register.id.cid == cid && w.register.id.role != RegisterRole::Flag)
            .unwrap_or_else(|| panic!("no write of register {cid}: {:?}", effects.writes))
            .facts
            .clone()
    };
    let max = |facts: &architectura::simplify::ValueFacts| {
        facts.unsigned_range.map(|range| range.maximum_limbs()[0])
    };
    // lzcnt rax, rbx and popcnt rax, rbx: RAX in [0, 64].
    for bytes in [
        &[0xf3, 0x48, 0x0f, 0xbd, 0xc3][..],
        &[0xf3, 0x48, 0x0f, 0xb8, 0xc3][..],
    ] {
        assert_eq!(max(&gpr(&writes(bytes), 0)), Some(64));
    }
    // lzcnt eax, [rbx]: in [0, 32], the upper half of RAX known zero.
    let lzcnt_mem = gpr(&writes(&[0xf3, 0x0f, 0xbd, 0x03]), 0);
    assert_eq!(max(&lzcnt_mem), Some(32));
    // movzx eax, bl and movzx eax, byte [rbx+8]: RAX in [0, 255].
    assert_eq!(max(&gpr(&writes(&[0x0f, 0xb6, 0xc3]), 0)), Some(255));
    assert_eq!(max(&gpr(&writes(&[0x0f, 0xb6, 0x43, 0x08]), 0)), Some(255));
    // setz al: AL in {0, 1}.
    let setz = writes(&[0x0f, 0x94, 0xc0]);
    assert_eq!(max(&gpr(&setz, 0)), Some(1));
    // add eax, ebx and add eax, [rbx]: RAX[63:32] known zero.
    for bytes in [&[0x01, 0xd8][..], &[0x03, 0x03][..]] {
        let facts = gpr(&writes(bytes), 0);
        assert_eq!(facts.known.width(), 64);
        assert_eq!(
            facts.known.known_zero_limb(0).unwrap() >> 32,
            0xffff_ffff,
            "{facts:?}"
        );
    }
}
