//! Common deterministic x86-64 semantics against the executing CPU.
//!
//! The host oracle is intentionally narrow: ordinary register-only integer
//! instructions with no environment-sensitive behavior. Non-x86 hosts report a
//! typed unsupported result. A mismatch is serialized through the shared
//! disagreement schema before the test fails.

use std::fmt;

use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx,
    NoDecodeState, NoState, RegisterDesc, ResourceLimits,
};
use archsem_conformance::oracle::{
    ArtifactBits, EnvironmentInput, EnvironmentValue, InitialState, InstructionContext, NamedBits,
    OracleArtifactError, OracleCompletion, OracleDisagreementArtifact, OracleDisagreementPayload,
    OracleEvent, OracleEventKind, OracleIdentity, OracleObservation, OracleStateDelta,
};
use archsem_conformance::CORE_LIMITS;

#[derive(Clone, Copy, Debug)]
enum HardwareOp {
    Add,
    Sub,
    Xor,
    And,
    Or,
    Mul,
    ByteSwap,
    RotateLeft65,
    ShiftLeft65,
    ShiftRight65,
    ArithmeticShiftRight65,
}

#[derive(Clone, Copy, Debug)]
struct DifferentialCase {
    name: &'static str,
    bytes: &'static [u8],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    operation: HardwareOp,
    left: u64,
    right: u64,
}

const CASES: &[DifferentialCase] = &[
    DifferentialCase {
        name: "add-wrap",
        bytes: &[0x48, 0x01, 0xd8],
        operation: HardwareOp::Add,
        left: u64::MAX - 2,
        right: 7,
    },
    DifferentialCase {
        name: "sub-borrow",
        bytes: &[0x48, 0x29, 0xd8],
        operation: HardwareOp::Sub,
        left: 3,
        right: 9,
    },
    DifferentialCase {
        name: "xor-pattern",
        bytes: &[0x48, 0x31, 0xd8],
        operation: HardwareOp::Xor,
        left: 0xaaaa_5555_ffff_0000,
        right: 0x1357_9bdf_2468_ace0,
    },
    DifferentialCase {
        name: "and-pattern",
        bytes: &[0x48, 0x21, 0xd8],
        operation: HardwareOp::And,
        left: 0xaaaa_5555_ffff_0000,
        right: 0x1357_9bdf_2468_ace0,
    },
    DifferentialCase {
        name: "or-pattern",
        bytes: &[0x48, 0x09, 0xd8],
        operation: HardwareOp::Or,
        left: 0xaaaa_5555_ffff_0000,
        right: 0x1357_9bdf_2468_ace0,
    },
    DifferentialCase {
        name: "imul-wrap",
        bytes: &[0x48, 0x0f, 0xaf, 0xc3],
        operation: HardwareOp::Mul,
        left: 0xfedc_ba98_7654_3211,
        right: 0x1020_3040_5060_7081,
    },
    DifferentialCase {
        name: "bswap",
        bytes: &[0x48, 0x0f, 0xc8],
        operation: HardwareOp::ByteSwap,
        left: 0x0123_4567_89ab_cdef,
        right: 0,
    },
    DifferentialCase {
        name: "rol-count-masked",
        bytes: &[0x48, 0xc1, 0xc0, 0x41],
        operation: HardwareOp::RotateLeft65,
        left: 0x8000_0000_0000_0001,
        right: 0,
    },
    DifferentialCase {
        name: "shl-count-masked",
        bytes: &[0x48, 0xc1, 0xe0, 0x41],
        operation: HardwareOp::ShiftLeft65,
        left: 0x4000_0000_0000_0001,
        right: 0,
    },
    DifferentialCase {
        name: "shr-count-masked",
        bytes: &[0x48, 0xc1, 0xe8, 0x41],
        operation: HardwareOp::ShiftRight65,
        left: 0x8000_0000_0000_0003,
        right: 0,
    },
    DifferentialCase {
        name: "sar-count-masked",
        bytes: &[0x48, 0xc1, 0xf8, 0x41],
        operation: HardwareOp::ArithmeticShiftRight65,
        left: 0x8000_0000_0000_0003,
        right: 0,
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
enum HardwareUnsupported {
    HostArchitecture(&'static str),
}

impl fmt::Display for HardwareUnsupported {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostArchitecture(architecture) => {
                write!(
                    formatter,
                    "native x86-64 oracle unavailable on {architecture}"
                )
            }
        }
    }
}

fn decode_context() -> DecodeContext<NoDecodeState> {
    DecodeContext::for_manifest(
        &X86_MANIFEST,
        LONG64,
        EnabledFeatures::try_from_iter(
            (0..X86_MANIFEST.extensions.len()).map(|id| {
                DecodeFeature(u16::try_from(id).expect("x86 extension catalog fits u16"))
            }),
            &ResourceLimits::STANDARD,
        )
        .expect("all x86 extensions form a valid feature set"),
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .expect("long64 decode context")
}

fn gpr(index: u32) -> RegisterDesc {
    regmap::gpr(index, 64)
}

fn execute_archsem(case: DifferentialCase) -> u64 {
    let instruction = IcedX86Decoder
        .decode(case.bytes, 0x1000, &decode_context())
        .unwrap_or_else(|error| panic!("{} did not decode: {error}", case.name))
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction())
            .unwrap_or_else(|| panic!("{} has no semantic-table identity", case.name)),
    )
    .expect("decoder semantic index is in range");

    let rax = gpr(regmap::RAX);
    let rbx = gpr(regmap::RBX);
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(rax, BitVector::from_u64(case.left, 64).unwrap())
        .unwrap();
    environment
        .set_register(rbx, BitVector::from_u64(case.right, 64).unwrap())
        .unwrap();
    for flag in [
        regmap::CF,
        regmap::PF,
        regmap::AF,
        regmap::ZF,
        regmap::SF,
        regmap::OF,
        regmap::DF,
    ] {
        environment
            .set_register(regmap::flag(flag), BitVector::from_u64(0, 1).unwrap())
            .unwrap();
    }

    let mut emitter = ReferenceEmitter::new(&mut environment, ReferenceEmitterConfig::default());
    let mut state = NoState;
    let control = {
        let mut context = LiftCtx {
            emitter: &mut emitter,
            arch: &X86_MANIFEST,
            mode: LONG64,
            profile: profile_of(LONG64).expect("long64 profile"),
            insn_va: instruction.address(),
            next_va: instruction.next_address(),
            image: None,
            binary_mode: BinaryMode::Image,
            arch_state: &mut state,
        };
        architectura::x86::lift(&mut context, &instruction, entry)
    };
    let execution = emitter.finish_vm(control);
    assert!(
        matches!(execution.completion, Ok(ReferenceCompletion::Control(_))),
        "{} crossed a reference boundary: {:?}",
        case.name,
        execution.completion
    );
    environment
        .register(rax)
        .unwrap_or_else(|| panic!("{} did not write RAX", case.name))
        .low_u64()
}

#[cfg(target_arch = "x86_64")]
fn execute_hardware(case: DifferentialCase) -> Result<u64, HardwareUnsupported> {
    use std::arch::asm;

    let mut value = case.left;
    // SAFETY: every instruction is register-only, touches no memory or stack,
    // and its complete explicit input/output set is declared to `asm!`.
    unsafe {
        match case.operation {
            HardwareOp::Add => asm!(
                "add {value}, {right}",
                value = inout(reg) value,
                right = in(reg) case.right,
                options(nomem, nostack)
            ),
            HardwareOp::Sub => asm!(
                "sub {value}, {right}",
                value = inout(reg) value,
                right = in(reg) case.right,
                options(nomem, nostack)
            ),
            HardwareOp::Xor => asm!(
                "xor {value}, {right}",
                value = inout(reg) value,
                right = in(reg) case.right,
                options(nomem, nostack)
            ),
            HardwareOp::And => asm!(
                "and {value}, {right}",
                value = inout(reg) value,
                right = in(reg) case.right,
                options(nomem, nostack)
            ),
            HardwareOp::Or => asm!(
                "or {value}, {right}",
                value = inout(reg) value,
                right = in(reg) case.right,
                options(nomem, nostack)
            ),
            HardwareOp::Mul => asm!(
                "imul {value}, {right}",
                value = inout(reg) value,
                right = in(reg) case.right,
                options(nomem, nostack)
            ),
            HardwareOp::ByteSwap => asm!(
                "bswap {value}",
                value = inout(reg) value,
                options(nomem, nostack)
            ),
            HardwareOp::RotateLeft65 => asm!(
                "rol {value}, 65",
                value = inout(reg) value,
                options(nomem, nostack)
            ),
            HardwareOp::ShiftLeft65 => asm!(
                "shl {value}, 65",
                value = inout(reg) value,
                options(nomem, nostack)
            ),
            HardwareOp::ShiftRight65 => asm!(
                "shr {value}, 65",
                value = inout(reg) value,
                options(nomem, nostack)
            ),
            HardwareOp::ArithmeticShiftRight65 => asm!(
                "sar {value}, 65",
                value = inout(reg) value,
                options(nomem, nostack)
            ),
        }
    }
    Ok(value)
}

#[cfg(not(target_arch = "x86_64"))]
fn execute_hardware(_case: DifferentialCase) -> Result<u64, HardwareUnsupported> {
    Err(HardwareUnsupported::HostArchitecture(
        std::env::consts::ARCH,
    ))
}

fn observation(result: u64, next_address: u64) -> OracleObservation {
    let value = ArtifactBits::from_u64(result, 64);
    OracleObservation {
        state_delta: OracleStateDelta {
            registers: vec![NamedBits {
                name: "rax".to_owned(),
                value: value.clone(),
            }],
            ..OracleStateDelta::default()
        },
        events: vec![OracleEvent {
            ordinal: 0,
            event: OracleEventKind::RegisterWrite {
                register: "rax".to_owned(),
                value,
                policy: "replace".to_owned(),
            },
        }],
        completion: OracleCompletion::Control {
            control: "fallthrough".to_owned(),
            target: Some(ArtifactBits::from_u64(next_address, 64)),
        },
    }
}

fn disagreement(
    case: DifferentialCase,
    expected: u64,
    actual: u64,
) -> Result<OracleDisagreementArtifact, OracleArtifactError> {
    OracleDisagreementArtifact::new(
        OracleDisagreementPayload {
            case_id: format!("x86.hardware.{}", case.name),
            instruction: InstructionContext {
                architecture: "x86".to_owned(),
                profile: "long64".to_owned(),
                context: vec![archsem_conformance::oracle::ContextEntry {
                    key: "host-architecture".to_owned(),
                    value: std::env::consts::ARCH.to_owned(),
                }],
                address: 0x1000,
                bytes: case.bytes.to_vec(),
            },
            initial_state: InitialState {
                registers: vec![
                    NamedBits {
                        name: "rax".to_owned(),
                        value: ArtifactBits::from_u64(case.left, 64),
                    },
                    NamedBits {
                        name: "rbx".to_owned(),
                        value: ArtifactBits::from_u64(case.right, 64),
                    },
                ],
                ..InitialState::default()
            },
            supplied_choices: Vec::new(),
            environment: vec![EnvironmentInput {
                name: "execution-environment".to_owned(),
                value: EnvironmentValue::Text("native-user-mode-register-only".to_owned()),
            }],
            expected_oracle: OracleIdentity {
                name: "native-x86-64".to_owned(),
                version: std::env::consts::OS.to_owned(),
                model_revision: "executing-cpu".to_owned(),
            },
            actual_oracle: OracleIdentity {
                name: "archsem-ref".to_owned(),
                version: env!("CARGO_PKG_VERSION").to_owned(),
                model_revision: format!(
                    "core-canonical-wire-{}",
                    architectura_core::CORE_CANONICAL_WIRE_REVISION
                ),
            },
            expected: observation(expected, 0x1000 + case.bytes.len() as u64),
            actual: observation(actual, 0x1000 + case.bytes.len() as u64),
        },
        &CORE_LIMITS,
    )
}

fn persist(artifact: &OracleDisagreementArtifact) -> std::io::Result<std::path::PathBuf> {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("target")
        .join("oracle-disagreements");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("{}.json", artifact.case_id));
    let json = artifact
        .to_json(&CORE_LIMITS)
        .expect("an admitted disagreement remains serializable");
    std::fs::write(&path, json)?;
    Ok(path)
}

#[test]
fn common_integer_semantics_match_native_x86_64() {
    for &case in CASES {
        let expected = match execute_hardware(case) {
            Ok(value) => value,
            Err(HardwareUnsupported::HostArchitecture(architecture)) => {
                assert_ne!(architecture, "x86_64");
                eprintln!(
                    "hardware differential unsupported for {}: {}",
                    case.name,
                    HardwareUnsupported::HostArchitecture(architecture)
                );
                return;
            }
        };
        let actual = execute_archsem(case);
        if expected != actual {
            let artifact = disagreement(case, expected, actual)
                .expect("different concrete results form a valid disagreement");
            let path = persist(&artifact).expect("disagreement artifact must be persisted");
            panic!(
                "{} differs: hardware={expected:#018x}, archsem={actual:#018x}; artifact: {}",
                case.name,
                path.display()
            );
        }
    }
}
