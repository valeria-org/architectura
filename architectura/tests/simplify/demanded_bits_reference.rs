//! Reference check of the demanded-bits analysis on real x86 semantics.
//!
//! For each instruction form, register-only and with a memory operand, the
//! fragment is executed by the independent `archsem-ref` evaluator from a
//! random register state and an address-derived memory, and again after every
//! bit the analysis reports as undemanded has been randomized. The two
//! executions must agree on the terminal outcome, on every memory write, and
//! on every demanded bit of every register write. This is checked under full
//! demand and under consumer demands that drop flags or narrow written
//! registers. Every execution also checks the forward facts of the written
//! values (`write_facts_reference` adds edge inputs and choice bindings).
//!
//! Forms whose opaque events declare register effects are checked the same
//! way. Repeat instructions are analysed as a group of root, body and latch
//! and checked against the whole instruction, every iteration included,
//! executed directly by the reference from small counts.

#[path = "support/x86_reference.rs"]
mod reference;

use std::collections::BTreeSet;

use architectura::ir::{Fragment, Node};
use architectura::reference::{BitVector, ExecutionEvent, ReferenceExecution};
use architectura::simplify::{
    register_bit_effects, repeat_register_bit_effects, AnalysisError, OutputDemand,
    RegisterBitAnalysis, RegisterBitEffects, RepeatBitAnalysis,
};
use architectura::x86::regmap;
use architectura_core::{RegisterDesc, RegisterRole};
use reference::{
    cases, check_write_facts, execute, execute_instruction, lift, lift_repeat, touches_memory,
    FactCoverage, Rng, MEMORY_CASES,
};

const TRIALS: usize = 24;

/// The demanded bits of a value written to `register`, in the value's own
/// coordinates.
fn written_mask(demand: &OutputDemand, register: RegisterDesc) -> Vec<u64> {
    let mut mask = vec![0; usize::from(register.bits).div_ceil(64)];
    for bit in 0..register.bits {
        let parent_bit = usize::from(register.id.offset + bit);
        let demanded = demand.register_mask(register.id).is_none_or(|parent| {
            parent
                .get(parent_bit / 64)
                .is_some_and(|limb| limb & (1 << (parent_bit % 64)) != 0)
        });
        if demanded {
            mask[usize::from(bit) / 64] |= 1 << (bit % 64);
        }
    }
    mask
}

fn masked(value: &BitVector, mask: &[u64]) -> Vec<u64> {
    value
        .limbs()
        .iter()
        .zip(mask)
        .map(|(limb, mask)| limb & mask)
        .collect()
}

/// Demands to check for a group of fragments: full, all flags dropped, and
/// random narrowings of every written register.
fn demands(fragments: &[&Fragment], rng: &mut Rng) -> Vec<OutputDemand> {
    let writes: Vec<RegisterDesc> = fragments
        .iter()
        .flat_map(|fragment| &fragment.nodes)
        .filter_map(|node| match node {
            Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } => Some(*reg),
            _ => None,
        })
        .collect();
    let mut no_flags = OutputDemand::all();
    for register in writes
        .iter()
        .filter(|reg| reg.id.role == RegisterRole::Flag)
    {
        no_flags.drop_register(register.id);
    }
    let mut out = vec![OutputDemand::all(), no_flags];
    for _ in 0..3 {
        let mut narrowed = OutputDemand::all();
        for register in &writes {
            let parent_bits = register.id.offset + register.bits;
            let mut mask = rng.limbs(parent_bits.max(64));
            // Sometimes keep only one bit, sometimes drop the register.
            match rng.next() % 4 {
                0 => mask = vec![0; mask.len()],
                1 => {
                    let bit = rng.next() % u64::from(parent_bits);
                    mask = vec![0; mask.len()];
                    mask[(bit / 64) as usize] = 1 << (bit % 64);
                }
                _ => {}
            }
            narrowed.set_register(register.id, &mask);
        }
        out.push(narrowed);
    }
    out
}

/// `base` with every bit `effects` reports undemanded randomized. Adds the
/// number of changed bits to `flipped`.
fn flip_undemanded(
    base: &[(RegisterDesc, Vec<u64>)],
    effects: &RegisterBitEffects,
    rng: &mut Rng,
    flipped: &mut u64,
) -> Vec<(RegisterDesc, Vec<u64>)> {
    base.iter()
        .zip(&effects.reads)
        .map(|((register, limbs), read)| {
            assert_eq!(*register, read.register);
            let noise = rng.limbs(register.bits);
            let limbs = limbs
                .iter()
                .zip(noise)
                .zip(read.demanded.limbs())
                .map(|((value, noise), demanded)| {
                    let change = noise & !demanded;
                    *flipped += u64::from(change.count_ones());
                    value ^ change
                })
                .collect();
            (*register, limbs)
        })
        .collect()
}

/// The two executions agree on completion, memory writes, and every register
/// result bit `demand` observes.
fn assert_same_outcome(
    name: &str,
    demand: &OutputDemand,
    effects: &RegisterBitEffects,
    left: &ReferenceExecution,
    right: &ReferenceExecution,
) {
    assert_eq!(
        format!("{:?}", left.completion),
        format!("{:?}", right.completion),
        "{name}: completion changed with undemanded bits ({demand:?})"
    );
    assert_eq!(
        left.outcome.state_delta.memory, right.outcome.state_delta.memory,
        "{name}: memory writes changed with undemanded bits ({demand:?})"
    );
    let observed = |execution: &ReferenceExecution| {
        execution
            .outcome
            .state_delta
            .registers
            .iter()
            .filter_map(|delta| {
                let mask = written_mask(demand, delta.register);
                mask.iter()
                    .any(|limb| *limb != 0)
                    .then(|| (delta.register, delta.policy, masked(&delta.value, &mask)))
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        observed(left),
        observed(right),
        "{name}: demanded register results changed ({demand:?})\nreads: {:?}",
        effects.reads
    );
}

#[test]
fn undemanded_input_bits_never_change_demanded_results() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut flipped_somewhere = 0_u64;
    let mut facts = FactCoverage::default();
    for (name, bytes) in cases() {
        let fragment = lift(bytes);
        // Every memory form but `lea` (an address, no access) touches memory.
        let memory_form = MEMORY_CASES.iter().any(|(case, _)| case == name);
        assert_eq!(
            touches_memory(&fragment),
            memory_form && !name.starts_with("lea "),
            "{name}: the memory corpus reads or writes memory, the register corpus does not"
        );
        let full = register_bit_effects(&fragment, &OutputDemand::all())
            .unwrap_or_else(|error| panic!("{name}: analysis failed: {error:?}"));
        for demand in demands(&[&fragment], &mut rng) {
            let effects = register_bit_effects(&fragment, &demand)
                .unwrap_or_else(|error| panic!("{name}: analysis failed: {error:?}"));
            assert!(!effects.indexed_access, "{name}");
            for _ in 0..TRIALS {
                let (memory, choice) = (rng.next(), rng.next());
                let base: Vec<(RegisterDesc, Vec<u64>)> = effects
                    .reads
                    .iter()
                    .map(|read| (read.register, rng.limbs(read.register.bits)))
                    .collect();
                let flipped = flip_undemanded(&base, &effects, &mut rng, &mut flipped_somewhere);
                let left = execute(&fragment, &base, memory, choice);
                let right = execute(&fragment, &flipped, memory, choice);
                check_write_facts(name, &fragment, &full, &left, &mut facts);
                check_write_facts(name, &fragment, &full, &right, &mut facts);
                assert!(
                    left.execution.completion.is_ok(),
                    "{name}: {:?}",
                    left.execution.completion
                );
                assert_same_outcome(name, &demand, &effects, &left.execution, &right.execution);
            }
        }
    }
    assert!(
        flipped_somewhere > 0,
        "the check must randomize some input bits"
    );
    assert!(
        facts.values > 0 && facts.known_bits > 0 && facts.ranged > 0,
        "the fact check must cover written values with known bits and ranges"
    );
}

/// Forms with opaque events that declare register effects: far returns read
/// every register and clobber segment state; VMX accesses clobber the flags.
const OPAQUE_REGISTER_CASES: &[(&str, &[u8])] = &[
    ("retf", &[0xcb]),
    ("retf 8", &[0xca, 0x08, 0x00]),
    ("retfq", &[0x48, 0xcb]),
    ("vmread rcx, rax", &[0x0f, 0x78, 0xc1]),
    ("vmread [rbx], rax", &[0x0f, 0x78, 0x03]),
    ("vmwrite rax, rcx", &[0x0f, 0x79, 0xc1]),
    ("vmwrite rax, [rbx]", &[0x0f, 0x79, 0x03]),
];

#[test]
fn opaque_register_effects_are_reported_and_keep_undemanded_bits_irrelevant() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut declaring = 0_u64;
    let mut past_opaque = 0_u64;
    let mut facts = FactCoverage::default();
    for (name, bytes) in OPAQUE_REGISTER_CASES {
        let fragment = lift(bytes);
        let declared: Vec<_> = fragment
            .nodes
            .iter()
            .filter_map(Node::intrinsic_descriptor)
            .flat_map(|descriptor| descriptor.registers.iter().copied())
            .collect();
        declaring += u64::from(!declared.is_empty());
        let full = register_bit_effects(&fragment, &OutputDemand::all())
            .unwrap_or_else(|error| panic!("{name}: analysis failed: {error:?}"));
        assert_eq!(full.opaque_register_effects, declared, "{name}");
        for demand in demands(&[&fragment], &mut rng) {
            let effects = register_bit_effects(&fragment, &demand)
                .unwrap_or_else(|error| panic!("{name}: analysis failed: {error:?}"));
            assert_eq!(effects.opaque_register_effects, declared, "{name}");
            for _ in 0..TRIALS {
                let (memory, choice) = (rng.next(), rng.next());
                let base: Vec<(RegisterDesc, Vec<u64>)> = effects
                    .reads
                    .iter()
                    .map(|read| (read.register, rng.limbs(read.register.bits)))
                    .collect();
                let flipped = flip_undemanded(&base, &effects, &mut rng, &mut 0);
                let left = execute(&fragment, &base, memory, choice);
                let right = execute(&fragment, &flipped, memory, choice);
                check_write_facts(name, &fragment, &full, &left, &mut facts);
                check_write_facts(name, &fragment, &full, &right, &mut facts);
                assert!(
                    left.execution.completion.is_ok(),
                    "{name}: {:?}",
                    left.execution.completion
                );
                past_opaque += u64::from(
                    left.execution
                        .outcome
                        .events
                        .iter()
                        .any(|event| matches!(event, ExecutionEvent::Opaque { .. })),
                );
                assert_same_outcome(name, &demand, &effects, &left.execution, &right.execution);
            }
        }
    }
    assert!(
        declaring > 0,
        "the check must cover opaque events that declare register effects"
    );
    assert!(
        past_opaque > 0,
        "the check must execute past an opaque event"
    );
}

/// Repeat string forms, analysed as root, body and latch.
const REPEAT_CASES: &[(&str, &[u8])] = &[
    ("rep movsb", &[0xf3, 0xa4]),
    ("rep movsd", &[0xf3, 0xa5]),
    ("rep movsq", &[0xf3, 0x48, 0xa5]),
    ("rep stosb", &[0xf3, 0xaa]),
    ("rep stosq", &[0xf3, 0x48, 0xab]),
    ("rep lodsb", &[0xf3, 0xac]),
    ("repe cmpsb", &[0xf3, 0xa6]),
    ("repne scasb", &[0xf2, 0xae]),
    ("rep movsb (a32)", &[0x67, 0xf3, 0xa4]),
    ("rep stosd (a32)", &[0x67, 0xf3, 0xab]),
];

fn rcx_slice(register: RegisterDesc) -> bool {
    register.id.role == RegisterRole::Physical && register.id.cid == regmap::RCX
}

/// The string forms demand every bit they read: counts, addresses, the
/// direction flag, stored and compared data. Reading an uninitialized register
/// fails the execution, so the check also shows that the group's reads cover
/// everything the whole instruction reads.
#[test]
fn repeat_groups_keep_undemanded_bits_irrelevant_for_every_iteration_count() {
    let mut rng = Rng(0x6a09_e667_f3bc_c909);
    let mut iteration_counts = BTreeSet::new();
    for (name, bytes) in REPEAT_CASES {
        let (root, body, latch) = lift_repeat(bytes);
        let analysis = RepeatBitAnalysis::new(root.clone(), body.clone(), latch.clone())
            .unwrap_or_else(|error| panic!("{name}: analysis failed: {error:?}"));
        for demand in demands(&[&root, &body, &latch], &mut rng) {
            let effects = analysis.effects(&demand);
            assert!(!effects.indexed_access, "{name}");
            assert_eq!(
                effects.writes.len(),
                repeat_register_bit_effects(&root, &body, &latch, &demand)
                    .unwrap()
                    .writes
                    .len(),
                "{name}"
            );
            for _ in 0..TRIALS {
                let (memory, choice) = (rng.next(), rng.next());
                // Counts 0..=4. The count register is fully demanded, so the
                // flipped run repeats as often.
                let count = rng.next() % 5;
                let base: Vec<(RegisterDesc, Vec<u64>)> = effects
                    .reads
                    .iter()
                    .map(|read| {
                        let mut limbs = rng.limbs(read.register.bits);
                        if rcx_slice(read.register) {
                            assert_eq!(read.register.id.offset, 0, "{name}");
                            limbs.fill(0);
                            limbs[0] = count;
                        }
                        (read.register, limbs)
                    })
                    .collect();
                let flipped = flip_undemanded(&base, &effects, &mut rng, &mut 0);
                let (left, left_iterations) = execute_instruction(bytes, &base, memory, choice);
                let (right, right_iterations) =
                    execute_instruction(bytes, &flipped, memory, choice);
                assert!(left.completion.is_ok(), "{name}: {:?}", left.completion);
                assert!(
                    left_iterations.is_some_and(|iterations| iterations as u64 <= count),
                    "{name}: {left_iterations:?} iterations from count {count}"
                );
                assert_eq!(
                    left_iterations, right_iterations,
                    "{name}: iterations changed with undemanded bits ({demand:?})"
                );
                iteration_counts.insert(left_iterations);
                assert_same_outcome(name, &demand, &effects, &left, &right);
            }
        }
    }
    assert!(
        iteration_counts.contains(&Some(0)) && iteration_counts.contains(&Some(4)),
        "the check must run no iteration and several: {iteration_counts:?}"
    );
}

#[test]
fn repeat_groups_report_loop_carried_reads_and_their_writes() {
    let all = OutputDemand::all();
    for (bytes, source) in [(&[0xf3, 0xa4][..], true), (&[0xf3, 0xaa][..], false)] {
        let (root, body, latch) = lift_repeat(bytes);
        assert!(root.control.repeat().is_some());
        for fragment in [&root, &body, &latch] {
            assert!(matches!(
                register_bit_effects(fragment, &all),
                Err(AnalysisError::UnsupportedDemand { .. })
            ));
            assert!(matches!(
                RegisterBitAnalysis::new(fragment.clone()),
                Err(AnalysisError::UnsupportedDemand { .. })
            ));
        }
        for [a, b, c] in [
            [&body, &root, &latch],
            [&root, &latch, &body],
            [&root, &body, &body],
        ] {
            assert!(matches!(
                repeat_register_bit_effects(a, b, c, &all),
                Err(AnalysisError::UnsupportedDemand { .. })
            ));
        }

        // Dropping every written register and flag leaves the reads: each
        // is read again by a later iteration.
        let mut nothing_written = OutputDemand::all();
        for node in [&root, &body, &latch].iter().flat_map(|f| &f.nodes) {
            if let Node::WriteReg { reg, .. } | Node::WriteRegCond { reg, .. } = node {
                nothing_written.drop_register(reg.id);
            }
        }
        for demand in [&all, &nothing_written] {
            let effects = repeat_register_bit_effects(&root, &body, &latch, demand).unwrap();
            let reads = |role, cid| {
                effects
                    .reads
                    .iter()
                    .filter(|read| read.register.id.role == role && read.register.id.cid == cid)
                    .map(|read| {
                        (
                            read.register.id.offset,
                            read.register.bits,
                            read.demanded.limbs().to_vec(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let physical = RegisterRole::Physical;
            // The root also reads EDI (and ESI for MOVS) for the guarded
            // zero-count pointer write of a 32-bit address size
            // (`rep_string_start`). A later iteration reads the whole
            // register, so the write's low half stays demanded with it.
            let pointer = [(0, 32, vec![u64::from(u32::MAX)]), (0, 64, vec![u64::MAX])];
            assert_eq!(reads(physical, regmap::RCX), [(0, 64, vec![u64::MAX])]);
            assert_eq!(reads(physical, regmap::RDI), pointer);
            assert_eq!(reads(RegisterRole::Flag, regmap::DF), [(0, 1, vec![1])]);
            if source {
                assert_eq!(reads(physical, regmap::RSI), pointer);
                assert!(reads(physical, regmap::RAX).is_empty());
            } else {
                assert!(reads(physical, regmap::RSI).is_empty());
                assert_eq!(reads(physical, regmap::RAX), [(0, 8, vec![0xff])]);
            }

            let written: BTreeSet<u32> = effects
                .writes
                .iter()
                .filter(|write| write.register.id.role == physical)
                .map(|write| write.register.id.cid)
                .collect();
            let expected: BTreeSet<u32> = if source {
                [regmap::RCX, regmap::RSI, regmap::RDI].into()
            } else {
                [regmap::RCX, regmap::RDI].into()
            };
            assert_eq!(written, expected);
            let root_writes = root
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::WriteReg { .. } | Node::WriteRegCond { .. }))
                .count();
            assert!(effects.writes[root_writes..]
                .iter()
                .all(|write| write.conditional));
        }
    }
}

#[test]
fn x86_forms_report_the_expected_input_demand() {
    let expect = |bytes: &[u8], demand: &OutputDemand| -> Vec<(u32, Vec<u64>)> {
        register_bit_effects(&lift(bytes), demand)
            .unwrap()
            .reads
            .iter()
            .filter(|read| read.register.id.role != RegisterRole::Flag)
            .map(|read| (read.register.id.cid, read.demanded.limbs().to_vec()))
            .collect()
    };
    let all = OutputDemand::all();
    // shl rax, cl: only CL[5:0] of the count matters.
    assert!(expect(&[0x48, 0xd3, 0xe0], &all).contains(&(1, vec![0x3f])));
    // shl al, cl: CL[4:0].
    assert!(expect(&[0xd2, 0xe0], &all).contains(&(1, vec![0x1f])));
    // shl dword [rbx], cl: CL[4:0], and every bit of the address (RBX).
    let shl_mem = expect(&[0xd3, 0x23], &all);
    assert!(shl_mem.contains(&(1, vec![0x1f])), "{shl_mem:x?}");
    assert!(shl_mem.contains(&(3, vec![u64::MAX])), "{shl_mem:x?}");
    // bt [rbx], rax: the bit offset moves the address, so all of RAX counts.
    let bt_mem = expect(&[0x48, 0x0f, 0xa3, 0x03], &all);
    assert!(bt_mem.contains(&(0, vec![u64::MAX])), "{bt_mem:x?}");
    // pshufb: bits 0..=3 and 7 of every control byte.
    assert!(expect(&[0x66, 0x0f, 0x38, 0x00, 0xc1], &all)
        .contains(&(0x101, vec![0x8f8f_8f8f_8f8f_8f8f; 2])));
    // bt rax, rbx writes only CF: with every flag dropped nothing is read.
    let bt = lift(&[0x48, 0x0f, 0xa3, 0xd8]);
    let mut no_flags = OutputDemand::all();
    for node in &bt.nodes {
        if let Node::WriteReg { reg, .. } = node {
            no_flags.drop_register(reg.id);
        }
    }
    assert!(register_bit_effects(&bt, &no_flags)
        .unwrap()
        .reads
        .iter()
        .all(|read| read.demanded.is_empty()));
    // bt [rbx], rax with every flag dropped still reads its operand: the load
    // is an effect. RBX stays fully demanded, and of RAX only the bits that
    // move the address (63..6): the bit index within the qword feeds only CF.
    let bt_mem = lift(&[0x48, 0x0f, 0xa3, 0x03]);
    let mut no_flags = OutputDemand::all();
    for node in &bt_mem.nodes {
        if let Node::WriteReg { reg, .. } = node {
            no_flags.drop_register(reg.id);
        }
    }
    let reads = register_bit_effects(&bt_mem, &no_flags).unwrap().reads;
    let demand_of = |cid: u32| {
        reads
            .iter()
            .find(|read| read.register.id.cid == cid)
            .map(|read| read.demanded.limbs()[0])
    };
    assert_eq!(demand_of(3), Some(u64::MAX), "{reads:?}");
    assert_eq!(demand_of(0), Some(!0x3f), "{reads:?}");
    // add rcx, rdx with every flag dropped: RCX is still demanded. `CF` is flag
    // 1 and `RCX` physical register 1, so dropping the flag must not drop it.
    let add = lift(&[0x48, 0x01, 0xd1]);
    let mut no_flags = OutputDemand::all();
    for node in &add.nodes {
        if let Node::WriteReg { reg, .. } = node
            && reg.id.role == RegisterRole::Flag
        {
            no_flags.drop_register(reg.id);
        }
    }
    assert_eq!(
        expect(&[0x48, 0x01, 0xd1], &no_flags),
        vec![(1, vec![u64::MAX]), (2, vec![u64::MAX])]
    );
}
