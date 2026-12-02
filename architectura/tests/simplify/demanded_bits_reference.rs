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

#[path = "support/x86_reference.rs"]
mod reference;

use architectura::ir::{Fragment, Node};
use architectura::reference::{BitVector, ReferenceExecution};
use architectura::simplify::{
    register_bit_effects, AnalysisError, OutputDemand, RegisterBitAnalysis,
};
use architectura_core::{RegisterDesc, RegisterRole};
use reference::{
    cases, check_write_facts, execute, lift, touches_memory, FactCoverage, Rng, MEMORY_CASES,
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

/// Demands to check for one fragment: full, all flags dropped, and random
/// narrowings of every written register.
fn demands(fragment: &Fragment, rng: &mut Rng) -> Vec<OutputDemand> {
    let writes: Vec<RegisterDesc> = fragment
        .nodes
        .iter()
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
        for demand in demands(&fragment, &mut rng) {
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
                let flipped: Vec<(RegisterDesc, Vec<u64>)> = base
                    .iter()
                    .zip(&effects.reads)
                    .map(|((register, limbs), read)| {
                        let noise = rng.limbs(register.bits);
                        let limbs = limbs
                            .iter()
                            .zip(noise)
                            .zip(read.demanded.limbs())
                            .map(|((value, noise), demanded)| {
                                let change = noise & !demanded;
                                flipped_somewhere += u64::from(change.count_ones());
                                value ^ change
                            })
                            .collect();
                        (*register, limbs)
                    })
                    .collect();

                let left = execute(&fragment, &base, memory, choice);
                let right = execute(&fragment, &flipped, memory, choice);
                check_write_facts(name, &fragment, &full, &left, &mut facts);
                check_write_facts(name, &fragment, &full, &right, &mut facts);
                let (left, right) = (&left.execution, &right.execution);
                assert_eq!(
                    format!("{:?}", left.completion),
                    format!("{:?}", right.completion),
                    "{name}: completion changed with undemanded bits ({demand:?})"
                );
                assert!(left.completion.is_ok(), "{name}: {:?}", left.completion);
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
                            let mask = written_mask(&demand, delta.register);
                            mask.iter().any(|limb| *limb != 0).then(|| {
                                (delta.register, delta.policy, masked(&delta.value, &mask))
                            })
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

#[test]
fn rep_movsb_requires_group_analysis_not_an_empty_register_summary() {
    let fragment = lift(&[0xf3, 0xa4]);
    assert!(fragment.control.repeat().is_some());
    let demand = OutputDemand::all();
    assert!(matches!(
        register_bit_effects(&fragment, &demand),
        Err(AnalysisError::UnsupportedDemand { .. })
    ));
    assert!(matches!(
        RegisterBitAnalysis::new(fragment),
        Err(AnalysisError::UnsupportedDemand { .. })
    ));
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
