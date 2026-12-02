//! Differential flag-semantics equivalence for x86 `SAHF`.
//!
//! See `support/flag_differential.rs` for what is checked and why. `SAHF` does
//! not fit that harness's `Shape`/decoded-operand model: it reads/writes no
//! decoded operand at all, only the implicit `AH` register (a sliced physical
//! register, distinct from any GPR the `Shape` machinery can address). So this
//! suite drives `ConcreteEnvironment` directly over every possible `AH` byte
//! instead of reusing `harness::execute`. It still reuses the harness's
//! flag-effect and determinate-flag inference, which does not depend on
//! operand shape.
//!
//! `LAHF` is unchanged by the migration (it only reads flags, never writes
//! one), so it is not covered here.

#[path = "support/flag_differential.rs"]
mod harness;

#[path = "baselines/flag_transfer_baseline.rs"]
mod flag_transfer_baseline;

use std::collections::{BTreeMap, BTreeSet};

use architectura::reference::{
    BitVector, ConcreteEnvironment, ExecutionEvent, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::regmap;
use architectura_core::{Flag, RegisterDesc, RegisterId, SemProgram};
use archsem_conformance::run_program_case;
use harness::{current, determinate_flags, fidelity, flag_effects, flag_label, ScalarInsn};

/// `AH`: physical GPR 0, sliced at bit offset 8 — matches the identity
/// `flag_transfer.asem` reads/writes and `regmap.rs` cannot express (its `gpr`
/// helper only builds whole/low-aliased registers, never a mid-register slice).
fn ah_register() -> RegisterDesc {
    RegisterDesc::new(RegisterId::physical(0, 0).at_offset(8), 8)
}

const STATUS_FLAGS: [(Flag, u32); 6] = [
    (Flag::Carry, regmap::CF),
    (Flag::Parity, regmap::PF),
    (Flag::AuxCarry, regmap::AF),
    (Flag::Zero, regmap::ZF),
    (Flag::Sign, regmap::SF),
    (Flag::Overflow, regmap::OF),
];

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    written: BTreeSet<&'static str>,
    flags: BTreeMap<&'static str, Option<u64>>,
}

/// Run `SAHF` with a concrete `AH` byte and incoming flag bits, observing only
/// the flags named in `observed` (mirrors `harness::execute`, but keyed on the
/// `AH` register instead of a `Shape`-addressed GPR operand).
fn execute_sahf(program: &'static SemProgram, ah: u8, flags_in: u64, observed: &[Flag]) -> Outcome {
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(
            ah_register(),
            BitVector::from_u64(ah as u64, 8).expect("AH is 8 bits"),
        )
        .expect("AH is a settable concrete register");
    for (position, (_, storage)) in STATUS_FLAGS.iter().enumerate() {
        let bit = (flags_in >> position) & 1;
        environment
            .set_register(
                regmap::flag(*storage),
                BitVector::from_u64(bit, 1).expect("a flag is one bit"),
            )
            .expect("a flag is a settable concrete register");
    }

    let insn = ScalarInsn {
        operands: Vec::new(),
        width: 8,
    };
    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let control = run_program_case("SAHF", program, fidelity(), &insn, &mut emitter);
    let execution = emitter.finish_vm(control);
    assert!(
        execution.completion.is_ok(),
        "SAHF crossed a reference boundary: {:?}",
        execution.completion
    );

    let mut written = BTreeSet::new();
    for event in &execution.outcome.events {
        if let ExecutionEvent::RegisterWrite(delta) = event {
            for (flag, storage) in STATUS_FLAGS {
                if delta.register == regmap::flag(storage) {
                    written.insert(flag_label(flag));
                }
            }
        }
    }

    let flags = observed
        .iter()
        .map(|flag| {
            let storage = STATUS_FLAGS
                .iter()
                .find(|(candidate, _)| candidate == flag)
                .map(|(_, storage)| *storage)
                .expect("observed flags are x86 status flags");
            (
                flag_label(*flag),
                environment
                    .register(regmap::flag(storage))
                    .map(|value| value.low_u64()),
            )
        })
        .collect();

    Outcome { written, flags }
}

#[test]
fn sahf_flag_semantics_survive_the_rewrite() {
    let baseline = &flag_transfer_baseline::SAHF;
    let current = current("SAHF");

    assert_eq!(
        flag_effects("SAHF", baseline),
        flag_effects("SAHF", current),
        "SAHF: the rewritten program declares different flag effects"
    );

    let observed = determinate_flags("SAHF", baseline);
    assert_eq!(
        observed,
        determinate_flags("SAHF", current),
        "SAHF: the rewritten program determines a different set of flags"
    );
    assert!(
        !observed.is_empty(),
        "SAHF: no determinate flags — this case would prove nothing"
    );
    assert!(
        !observed.contains(&Flag::Overflow),
        "SAHF never touches OF; a determinate OF would mean the rewrite invented an effect"
    );

    for ah in 0u16..=255 {
        for flags_in in [0u64, 0b11_1111, 0b01_0101] {
            let before = execute_sahf(baseline, ah as u8, flags_in, &observed);
            let after = execute_sahf(current, ah as u8, flags_in, &observed);
            assert_eq!(
                before, after,
                "SAHF: AH={ah:#04x} with incoming flags {flags_in:#08b} \
                 produce different architectural state after the rewrite"
            );
        }
    }
}

/// A guard on the harness itself: if the baseline and the current program were
/// accidentally the same static, the equivalence test above would pass
/// vacuously.
#[test]
fn the_baseline_is_a_distinct_program_from_the_current_one() {
    let baseline = std::ptr::from_ref(&flag_transfer_baseline::SAHF);
    let current = std::ptr::from_ref(current("SAHF"));
    assert!(
        !std::ptr::eq(baseline, current),
        "the baseline snapshot must be a separate static, or the suite proves nothing"
    );
}

/// And a guard that the comparison can actually see a flag difference:
/// dropping one flag from the observed set must change the recorded outcome.
#[test]
fn the_harness_detects_a_changed_flag_set() {
    let baseline = &flag_transfer_baseline::SAHF;
    let full = determinate_flags("SAHF", baseline);
    let dropped: Vec<Flag> = full.iter().copied().skip(1).collect();

    let all = execute_sahf(baseline, 0xff, 0, &full);
    let fewer = execute_sahf(baseline, 0xff, 0, &dropped);
    assert_ne!(
        all, fewer,
        "the value comparison must be sensitive to which flags it observes"
    );
}
