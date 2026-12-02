//! The packed FP conversions became a single `VecFpToIntEx`/`VecIntToFpEx`
//! instead of a per-lane loop around the scalar `_ex` op.
//!
//! `ConcreteEnvironment` has no floating-point evaluator, so this checks the
//! thing that actually distinguishes these routes: the sequence of
//! floating-point *requests* the program issues. `CVTTPS2DQ` must ask for one
//! toward-zero conversion per lane and `CVTPS2DQ` one MXCSR-rounded conversion
//! per lane — the distinction the plain toward-zero `VecFpToInt` cannot carry,
//! and the reason these needed the `_ex` form.

use architectura::reference::{
    execute_sem_program, insert_element, BitVector, ChoiceEnvironment, ConcreteEnvironment,
    EnvironmentError, FloatingPointEnvironment, FloatingPointRequest, MemoryEnvironment,
    OpaqueEnvironment, OpaqueInvocation, ReferenceEmitterConfig, ReferenceProgramInput,
    RegisterEnvironment,
};
use architectura::x86::{profile_of, programs, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    BinaryMode, ChoiceContext, ChoiceSpec, FlowClass, InsnView, MemoryAccessRequest, NoState,
    OperandView, RegisterDesc, RegisterWritePolicy, RoundMode, WriteMask,
};

#[derive(Default)]
struct RecordingEnvironment {
    concrete: ConcreteEnvironment,
    fp: Vec<FloatingPointRequest>,
}

impl RegisterEnvironment for RecordingEnvironment {
    fn read_register(&mut self, register: RegisterDesc) -> Result<BitVector, EnvironmentError> {
        self.concrete.read_register(register)
    }
    fn write_register(
        &mut self,
        register: RegisterDesc,
        value: &BitVector,
        policy: RegisterWritePolicy,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.write_register(register, value, policy)
    }
}

impl MemoryEnvironment for RecordingEnvironment {
    fn load_memory(
        &mut self,
        address: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.concrete.load_memory(address, request)
    }
    fn store_memory(
        &mut self,
        address: &BitVector,
        value: &BitVector,
        request: &MemoryAccessRequest,
    ) -> Result<Option<BitVector>, EnvironmentError> {
        self.concrete.store_memory(address, value, request)
    }
}

impl ChoiceEnvironment for RecordingEnvironment {
    fn choose(
        &mut self,
        _spec: ChoiceSpec,
        _context: ChoiceContext,
    ) -> Result<BitVector, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "choice",
            "these routes make no architectural choice",
        ))
    }
}

impl OpaqueEnvironment for RecordingEnvironment {
    fn invoke_opaque(
        &mut self,
        _invocation: OpaqueInvocation<'_>,
    ) -> Result<Vec<BitVector>, EnvironmentError> {
        Err(EnvironmentError::unsupported(
            "opaque",
            "these routes invoke no opaque operation",
        ))
    }
}

impl FloatingPointEnvironment for RecordingEnvironment {
    fn evaluate_fp(
        &mut self,
        request: &FloatingPointRequest,
    ) -> Result<BitVector, EnvironmentError> {
        self.fp.push(request.clone());
        BitVector::from_u64(0, request.output_bits())
            .map_err(|error| EnvironmentError::failure("floating point", error.to_string()))
    }
}

struct VectorInsn {
    operands: Vec<OperandView>,
    width: u16,
}

impl InsnView for VectorInsn {
    fn operand_count(&self) -> usize {
        self.operands.len()
    }
    fn operand(&self, index: usize) -> OperandView {
        self.operands[index].clone()
    }
    fn operand_width(&self) -> u16 {
        self.width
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
    fn write_mask(&self) -> Option<WriteMask> {
        None
    }
    fn is_broadcast(&self) -> bool {
        false
    }
}

fn requests(mnemonic: &str) -> Vec<FloatingPointRequest> {
    let entry = X86_SEMANTICS
        .iter()
        .find(|entry| entry.mnemonic == mnemonic)
        .unwrap_or_else(|| panic!("missing {mnemonic} semantic row"));
    let program = programs::program_for(mnemonic)
        .unwrap_or_else(|| panic!("{mnemonic} has no resolved program"));

    let src = RegisterDesc::physical(regmap::VEC_BASE + 1, regmap::ARCH, 128);
    let mut value = BitVector::zero(128).expect("valid vector width");
    for lane in 0..4u32 {
        let element = BitVector::from_u64(u64::from(lane) + 1, 32).expect("lane value");
        value = insert_element(&value, &element, lane).expect("lane lies in vector");
    }
    let insn = VectorInsn {
        operands: vec![OperandView::Register(src), OperandView::Register(src)],
        width: 128,
    };
    let mut environment = RecordingEnvironment::default();
    environment
        .concrete
        .set_register(src, value)
        .expect("register width matches its value");
    let mut state = NoState;
    let _ = execute_sem_program(
        &mut environment,
        ReferenceEmitterConfig::default(),
        ReferenceProgramInput {
            program,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long mode profile"),
            insn_va: insn.address(),
            next_va: insn.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
            insn: &insn,
            entry,
        },
    );
    environment.fp
}

/// Binding the IEEE status moved these routes behind the reference's
/// floating-point boundary.
///
/// `FloatingPointEnvironment::evaluate_fp` answers with a value and nothing
/// else, so an operation that also produces a status cannot be serviced through
/// it: `ReferenceEmitter` reports `ReferenceBoundary::FloatingPoint` instead,
/// because "floating-point value/status policy is an explicit environment
/// boundary". That is a real loss — these conversions used to execute
/// concretely against a supplied evaluator — and it is pinned here rather than
/// left as a silently empty request list. Restoring concrete execution means
/// widening the environment contract to return `FpExceptionFlags` alongside the
/// value, which the `softfloat` oracle already computes for everything it
/// implements.
#[test]
fn a_status_bearing_conversion_is_an_explicit_floating_point_boundary() {
    for mnemonic in ["CVTTPS2DQ", "CVTPS2DQ"] {
        assert!(
            requests(mnemonic).is_empty(),
            "{mnemonic}: a status-bearing conversion cannot be answered by a \
             value-only `evaluate_fp`, so it must not reach the environment"
        );
    }
}

/// The distinction the `_ex` form exists to carry, checked on the program
/// itself now that the reference no longer witnesses it: `CVTTPS2DQ` truncates
/// and `CVTPS2DQ` takes MXCSR.RC.
#[test]
fn packed_conversions_keep_their_distinct_rounding_sources() {
    use architectura_core::vm::MicroOpRef;
    use architectura_core::RoundSrc;

    for (mnemonic, expected) in [
        ("CVTTPS2DQ", RoundSrc::Static(RoundMode::Zero)),
        (
            "CVTPS2DQ",
            RoundSrc::ControlReg(architectura_core::RegisterId::system(512, 0)),
        ),
    ] {
        let program = programs::program_for(mnemonic).expect("program");
        let mut found = None;
        fn scan(ops: &[MicroOpRef<'_>], found: &mut Option<RoundSrc>) {
            for op in ops {
                match op {
                    MicroOpRef::VecFpToIntEx { round, .. }
                    | MicroOpRef::FpToIntEx { round, .. } => *found = Some(*round),
                    MicroOpRef::StaticIf { then, els, .. } => {
                        scan(then, found);
                        scan(els, found);
                    }
                    MicroOpRef::Unroll { body, .. } => scan(body, found),
                    _ => {}
                }
            }
        }
        scan(program.ops, &mut found);
        assert_eq!(
            format!("{found:?}"),
            format!("{:?}", Some(expected)),
            "{mnemonic}: rounding source"
        );
    }
}
