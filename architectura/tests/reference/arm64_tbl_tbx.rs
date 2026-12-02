//! Independent concrete checks for fixed-width AArch64 Advanced-SIMD TBL/TBX.
//!
//! Expected bytes are selected from an ordinary Rust `Vec<u8>` built by
//! concatenating the table registers. No semantic-program operation is reused.

use architectura::arm64::{profile_of, programs, regmap, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ConcreteEnvironment, ReferenceCompletion,
    ReferenceEmitterConfig, ReferenceProgramInput,
};
use architectura_core::{BinaryMode, FlowClass, InsnView, NoState, OperandView, RegisterDesc};

#[derive(Clone)]
struct TableInsn {
    destination: RegisterDesc,
    tables: Vec<RegisterDesc>,
    indices: RegisterDesc,
    lanes: u16,
}

impl InsnView for TableInsn {
    fn operand_count(&self) -> usize {
        3
    }

    fn operand(&self, index: usize) -> OperandView {
        match index {
            0 => OperandView::Register(self.destination),
            1 => OperandView::MultiReg(self.tables.iter().copied().collect()),
            2 => OperandView::Register(self.indices),
            _ => panic!("table instruction has three operands"),
        }
    }

    fn operand_width(&self) -> u16 {
        128
    }

    fn flow_control(&self) -> FlowClass {
        FlowClass::Sequential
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

    fn vector_shape(&self) -> Option<(u16, u16)> {
        Some((8, self.lanes))
    }
}

fn vector(number: u32) -> RegisterDesc {
    RegisterDesc::physical(regmap::VEC_BASE + number, regmap::ARCH, 128)
}

fn packed(bytes: &[u8; 16]) -> BitVector {
    let mut result = BitVector::zero(128).expect("architectural vector width");
    for (lane, byte) in bytes.iter().copied().enumerate() {
        result = insert_element(
            &result,
            &BitVector::from_u64(u64::from(byte), 8).expect("byte width"),
            lane as u32,
        )
        .expect("sixteen bytes fit one vector register");
    }
    result
}

fn reference_lookup(
    tables: &[[u8; 16]],
    indices: &[u8; 16],
    old_destination: &[u8; 16],
    lanes: usize,
    preserve_out_of_range: bool,
) -> [u8; 16] {
    let concatenated = tables
        .iter()
        .flat_map(|table| table.iter().copied())
        .collect::<Vec<_>>();
    let mut result = [0_u8; 16];
    for lane in 0..lanes {
        result[lane] = concatenated
            .get(usize::from(indices[lane]))
            .copied()
            .unwrap_or_else(|| {
                if preserve_out_of_range {
                    old_destination[lane]
                } else {
                    0
                }
            });
    }
    result
}

fn execute(
    mnemonic: &'static str,
    instruction: &TableInsn,
    registers: &[(RegisterDesc, BitVector)],
) -> ConcreteEnvironment {
    let program = programs::program_for(mnemonic).expect("TBL/TBX shadow program");
    let entry = ARM64_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"));
    let verification = program
        .verify_for_insn(instruction, entry)
        .unwrap_or_else(|error| panic!("{mnemonic} verification failed: {error}"));
    assert!(verification.obligations.is_empty(), "{mnemonic}");

    let mut environment = ConcreteEnvironment::new();
    for (register, value) in registers {
        environment
            .set_register(*register, value.clone())
            .expect("test register width matches value");
    }
    let mut state = NoState;
    let execution = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &ARM64_MANIFEST,
            mode: A64,
            profile: profile_of(A64).expect("A64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: instruction,
            entry,
        },
    );
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{mnemonic} concrete execution failed: {:?}",
        execution.completion
    );
    environment
}

fn table_bytes(register: usize) -> [u8; 16] {
    std::array::from_fn(|byte| (register as u8).wrapping_mul(0x40) | byte as u8)
}

#[test]
fn every_table_arity_obeys_exact_boundary_and_fallback_rules() {
    let destination = vector(0);
    let indices_register = vector(10);
    let old_destination = std::array::from_fn(|lane| 0xa0_u8.wrapping_add(lane as u8));

    for table_len in 1_usize..=4 {
        let table_registers = (0..table_len)
            .map(|register| vector(1 + register as u32))
            .collect::<Vec<_>>();
        let tables = (0..table_len).map(table_bytes).collect::<Vec<_>>();
        let limit = (table_len * 16) as u8;
        let mut indices = [0_u8; 16];
        indices.copy_from_slice(&[
            0,
            15,
            16,
            31,
            32,
            47,
            48,
            63,
            limit - 1,
            limit,
            limit.saturating_add(1),
            255,
            14,
            17,
            46,
            62,
        ]);
        let instruction = TableInsn {
            destination,
            tables: table_registers.clone(),
            indices: indices_register,
            lanes: 16,
        };
        let mut initial = vec![
            (destination, packed(&old_destination)),
            (indices_register, packed(&indices)),
        ];
        initial.extend(
            table_registers
                .iter()
                .copied()
                .zip(tables.iter().map(packed)),
        );

        for (mnemonic, preserve_out_of_range) in [("TBL", false), ("TBX", true)] {
            let expected = reference_lookup(
                &tables,
                &indices,
                &old_destination,
                16,
                preserve_out_of_range,
            );
            let environment = execute(mnemonic, &instruction, &initial);
            assert_eq!(
                environment.register(destination),
                Some(&packed(&expected)),
                "{mnemonic} table length {table_len}"
            );
        }
    }
}

#[test]
fn q0_forms_zero_the_physical_upper_half_for_tbl_and_tbx() {
    let destination = vector(12);
    let table_register = vector(13);
    let indices_register = vector(14);
    let table = table_bytes(2);
    let indices = [0, 15, 16, 255, 7, 8, 17, 1, 0, 1, 2, 3, 4, 5, 6, 7];
    let old_destination = [
        0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6,
        0xf7,
    ];
    let instruction = TableInsn {
        destination,
        tables: vec![table_register],
        indices: indices_register,
        lanes: 8,
    };
    for (mnemonic, preserve_out_of_range) in [("TBL", false), ("TBX", true)] {
        let expected = reference_lookup(
            &[table],
            &indices,
            &old_destination,
            8,
            preserve_out_of_range,
        );
        assert_eq!(&expected[8..], &[0; 8], "oracle upper half");
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (destination, packed(&old_destination)),
                (table_register, packed(&table)),
                (indices_register, packed(&indices)),
            ],
        );
        assert_eq!(
            environment.register(destination),
            Some(&packed(&expected)),
            "{mnemonic} Q=0"
        );
    }
}

#[test]
fn legal_destination_table_and_index_aliases_snapshot_before_write() {
    let aliased = vector(20);
    let second_table = vector(21);
    // V20 simultaneously supplies old destination bytes, table bytes 0..15,
    // and lookup indices. Several lanes are out of range for the two-register
    // table, forcing TBX to reuse that same pre-write snapshot.
    let aliased_bytes = [0, 1, 15, 16, 31, 32, 255, 7, 8, 30, 33, 14, 17, 29, 200, 2];
    let second_bytes = table_bytes(3);
    let instruction = TableInsn {
        destination: aliased,
        tables: vec![aliased, second_table],
        indices: aliased,
        lanes: 16,
    };
    for (mnemonic, preserve_out_of_range) in [("TBL", false), ("TBX", true)] {
        let expected = reference_lookup(
            &[aliased_bytes, second_bytes],
            &aliased_bytes,
            &aliased_bytes,
            16,
            preserve_out_of_range,
        );
        let environment = execute(
            mnemonic,
            &instruction,
            &[
                (aliased, packed(&aliased_bytes)),
                (second_table, packed(&second_bytes)),
            ],
        );
        assert_eq!(
            environment.register(aliased),
            Some(&packed(&expected)),
            "{mnemonic} aliased sources"
        );
    }
}
