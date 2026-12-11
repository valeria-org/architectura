//! Concrete lane-0 mask/merge/zero checks for scalar EVEX move semantics.
//!
//! FP arithmetic remains an explicit reference-emitter boundary, so VMOVSS is
//! used here as the exact bitwise witness for the shared scalar EVEX write
//! composition. Real decoder-byte tests in `archsem-x86` cover the FP/FMA routes.

use architectura::reference::{
    execute_sem_program, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceExecution, ReferenceProgramInput,
};
use architectura::x86::{profile_of, programs, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    BinaryMode, FlowClass, InsnView, MemoryView, NoState, OperandView, RegisterDesc, SemEntry,
    WriteMask,
};

#[derive(Clone)]
struct ScalarInsn {
    operands: Vec<OperandView>,
    mask: WriteMask,
}

impl InsnView for ScalarInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }

    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }

    fn operand_width(&self) -> u16 {
        128
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
    }

    fn byte_len(&self) -> usize {
        6
    }

    fn address(&self) -> u64 {
        0x1000
    }

    fn next_address(&self) -> u64 {
        0x1006
    }

    fn write_mask(&self) -> Option<WriteMask> {
        Some(self.mask)
    }
}

fn vector(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + index, regmap::ARCH, 128)
}

fn mask(index: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::K_BASE + index, regmap::ARCH, 64)
}

fn gpr(cid: u32) -> RegisterDesc {
    RegisterDesc::physical(cid, regmap::ARCH, 64)
}

fn entry(mnemonic: &str) -> &'static SemEntry {
    X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"))
}

fn execute(
    insn: &ScalarInsn,
    registers: &[(RegisterDesc, BitVector)],
) -> (ConcreteEnvironment, ReferenceExecution) {
    let mut environment = ConcreteEnvironment::new();
    // EVEX needs CR4.OSXSAVE and the AVX-512 XCR0 components.
    for (cid, value) in [
        (regmap::CR_BASE, 0),
        (regmap::CR_BASE + 4, 1 << 18),
        (regmap::XCR0, 0xe7),
    ] {
        environment
            .set_register(
                regmap::system(cid, 64),
                BitVector::from_u64(value, 64).unwrap(),
            )
            .unwrap();
    }
    for (register, value) in registers {
        environment
            .set_register(*register, value.clone())
            .expect("test register width matches its value");
    }
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program: &programs::VMOVSS,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long mode profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn,
            entry: entry("VMOVSS"),
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "VMOVSS crossed a concrete-execution boundary: {:?}",
        execution.completion
    );
    (environment, execution)
}

fn value128(value: u128) -> BitVector {
    BitVector::from_u128(value, 128).unwrap()
}

#[test]
fn register_form_separates_lane0_fallback_from_src1_upper_lanes() {
    let old = 0x5555_6666_7777_8888_1111_2222_3333_4444_u128;
    let src1 = 0xeeee_ffff_0000_1111_aaaa_bbbb_cccc_dddd_u128;
    let src2 = 0x9999_aaaa_bbbb_cccc_1234_5678_dead_beef_u128;
    let operands = vec![
        OperandView::Register(vector(0)),
        OperandView::Register(vector(2)),
        OperandView::Register(vector(3)),
    ];

    for (zeroing, mask_bit, expected_low) in [
        (false, 0_u64, old as u32),
        (true, 0_u64, 0_u32),
        (false, 1_u64, src2 as u32),
    ] {
        let insn = ScalarInsn {
            operands: operands.clone(),
            mask: WriteMask {
                reg: mask(1).id,
                zeroing,
            },
        };
        let (environment, _) = execute(
            &insn,
            &[
                (vector(0), value128(old)),
                (vector(2), value128(src1)),
                (vector(3), value128(src2)),
                (mask(1), BitVector::from_u64(mask_bit, 64).unwrap()),
            ],
        );
        let expected = (src1 & !u128::from(u32::MAX)) | u128::from(expected_low);
        assert_eq!(environment.register(vector(0)), Some(&value128(expected)));
    }
}

#[test]
fn masked_off_scalar_memory_forms_have_no_external_access_or_fault() {
    let base = gpr(regmap::RAX);
    let old = 0x5555_6666_7777_8888_1111_2222_3333_4444_u128;
    let load = ScalarInsn {
        operands: vec![
            OperandView::Register(vector(0)),
            OperandView::Memory(MemoryView::base(base, 32)),
        ],
        mask: WriteMask {
            reg: mask(1).id,
            zeroing: false,
        },
    };
    let (environment, execution) = execute(
        &load,
        &[
            (vector(0), value128(old)),
            (base, BitVector::from_u64(0x4000, 64).unwrap()),
            (mask(1), BitVector::from_u64(0, 64).unwrap()),
        ],
    );
    assert_eq!(execution.outcome.stats.memory_reads, 0);
    assert_eq!(
        environment.register(vector(0)),
        Some(&value128(u128::from(old as u32)))
    );

    let store = ScalarInsn {
        operands: vec![
            OperandView::Memory(MemoryView::base(base, 32)),
            OperandView::Register(vector(3)),
        ],
        mask: WriteMask {
            reg: mask(1).id,
            zeroing: false,
        },
    };
    let (_, execution) = execute(
        &store,
        &[
            (vector(3), value128(0xfeed_face_dead_beef_u128)),
            (base, BitVector::from_u64(0x5000, 64).unwrap()),
            (mask(1), BitVector::from_u64(0, 64).unwrap()),
        ],
    );
    assert_eq!(execution.outcome.stats.memory_writes, 0);
}
