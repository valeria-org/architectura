use architectura::reference::{
    BitVector, ConcreteEnvironment, ReferenceCompletion, ReferenceEmitter, ReferenceEmitterConfig,
};
use architectura::x86::decode::{sem_index, IcedX86Decoder};
use architectura::x86::{profile_of, regmap, LONG64, X86_MANIFEST, X86_SEMANTICS};
use architectura_core::{
    lookup, BinaryMode, ControlDestination, ControlTarget, ControlTransferKind, DecodeContext,
    DecodeFeature, Decoder, EnabledFeatures, InsnView, LiftCtx, NoDecodeState, NoState,
    RegisterDesc, ResourceLimits,
};
use archsem_conformance::external_oracle::{
    compare_external_result, ExternalOracleComparison, ExternalOracleRequest,
    ExternalOracleRequestPayload, ExternalOracleResponse, ExternalOracleResult,
    ExternalOracleUnavailableReason,
};
use archsem_conformance::oracle::{
    ArtifactBits, ContextEntry, EnvironmentInput, EnvironmentValue, InitialState,
    InstructionContext, MemoryBits, NamedBits, OracleCompletion, OracleIdentity, OracleObservation,
    OracleStateDelta,
};
use archsem_conformance::CORE_LIMITS;

const ADDRESS: u64 = 0x1000;
const BYTES: &[u8] = &[0x48, 0x89, 0xd8];
const INITIAL_RAX: u64 = 0x1111;
const INITIAL_RBX: u64 = 0x2222;
const MODEL_SOURCE_DIGEST: &str =
    "x86isa-concat-sha256:cd581818d11651829aeba548cc7be140ebf8b8659f32be49e043b0a3f3e4cb51";
const RETAINED_REQUEST: &str = include_str!("../oracles/x86isa/fixtures/mov_rax_rbx.request.json");
const RETAINED_RESPONSE: &str =
    include_str!("../oracles/x86isa/fixtures/mov_rax_rbx.response.json");
const RETAINED_EVIDENCE: &str = include_str!("../oracles/x86isa/evidence.json");

fn bits(value: u64, width: u16) -> ArtifactBits {
    ArtifactBits::from_u64(value, width)
}

fn model() -> OracleIdentity {
    OracleIdentity {
        name: "acl2-x86isa".to_owned(),
        version: "ACL2 8.5; Ubuntu acl2-books 8.5dfsg-5build3".to_owned(),
        model_revision: MODEL_SOURCE_DIGEST.to_owned(),
    }
}

fn exact_request() -> ExternalOracleRequest {
    ExternalOracleRequest::new(
        ExternalOracleRequestPayload {
            case_id: "x86.x86isa.mov-r64-r64-0001".to_owned(),
            instruction: InstructionContext {
                architecture: "x86".to_owned(),
                profile: "long64".to_owned(),
                context: vec![
                    ContextEntry {
                        key: "app-view".to_owned(),
                        value: "true".to_owned(),
                    },
                    ContextEntry {
                        key: "mode".to_owned(),
                        value: "64-bit".to_owned(),
                    },
                    ContextEntry {
                        key: "step-count".to_owned(),
                        value: "1".to_owned(),
                    },
                ],
                address: ADDRESS,
                bytes: BYTES.to_vec(),
            },
            initial_state: InitialState {
                registers: vec![
                    NamedBits {
                        name: "rax".to_owned(),
                        value: bits(INITIAL_RAX, 64),
                    },
                    NamedBits {
                        name: "rbx".to_owned(),
                        value: bits(INITIAL_RBX, 64),
                    },
                    NamedBits {
                        name: "rip".to_owned(),
                        value: bits(ADDRESS, 64),
                    },
                ],
                flags: vec![NamedBits {
                    name: "rflags".to_owned(),
                    value: bits(2, 64),
                }],
                memory: BYTES
                    .iter()
                    .enumerate()
                    .map(|(offset, &byte)| MemoryBits {
                        address_space: "linear".to_owned(),
                        address: bits(ADDRESS + offset as u64, 64),
                        value: bits(u64::from(byte), 8),
                    })
                    .collect(),
            },
            supplied_choices: Vec::new(),
            environment: vec![EnvironmentInput {
                name: "execution-view".to_owned(),
                value: EnvironmentValue::Text(
                    "x86isa-application-level-single-instruction".to_owned(),
                ),
            }],
            requested_model: model(),
        },
        &CORE_LIMITS,
    )
    .expect("maintained x86isa request is admitted")
}

fn observation(rax: u64) -> OracleObservation {
    OracleObservation {
        state_delta: OracleStateDelta {
            registers: vec![NamedBits {
                name: "rax".to_owned(),
                value: bits(rax, 64),
            }],
            ..OracleStateDelta::default()
        },
        // x86isa exposes final state for this run, not an ordered event trace.
        events: Vec::new(),
        completion: OracleCompletion::Control {
            control: "fallthrough".to_owned(),
            target: Some(bits(ADDRESS + BYTES.len() as u64, 64)),
        },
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

fn execute_archsem() -> OracleObservation {
    let instruction = IcedX86Decoder
        .decode(BYTES, ADDRESS, &decode_context())
        .expect("maintained MOV case decodes")
        .instruction;
    let entry = lookup(
        X86_SEMANTICS,
        sem_index(instruction.instruction()).expect("MOV has a semantic-table identity"),
    )
    .expect("decoder semantic index is in range");
    assert_eq!(entry.mnemonic, "MOV");

    let rax = gpr(regmap::RAX);
    let rbx = gpr(regmap::RBX);
    let flags = [
        regmap::CF,
        regmap::PF,
        regmap::AF,
        regmap::ZF,
        regmap::SF,
        regmap::OF,
        regmap::DF,
    ];
    let mut environment = ConcreteEnvironment::new();
    environment
        .set_register(rax, BitVector::from_u64(INITIAL_RAX, 64).unwrap())
        .unwrap();
    environment
        .set_register(rbx, BitVector::from_u64(INITIAL_RBX, 64).unwrap())
        .unwrap();
    for flag in flags {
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
    let Ok(ReferenceCompletion::Control(control)) = &execution.completion else {
        panic!(
            "MOV crossed a reference boundary: {:?}",
            execution.completion
        )
    };
    assert_eq!(control.kind(), ControlTransferKind::Fallthrough);
    let successors = control
        .edges()
        .expect("fallthrough is represented by control edges")
        .successors();
    assert_eq!(successors.len(), 1);
    assert!(matches!(
        successors[0].destination(),
        ControlDestination::Target(ControlTarget::NextInstruction)
    ));

    assert_eq!(
        environment
            .register(rbx)
            .expect("RBX remains present")
            .low_u64(),
        INITIAL_RBX,
        "MOV must preserve its source register"
    );
    for flag in flags {
        assert_eq!(
            environment
                .register(regmap::flag(flag))
                .expect("initialized flag remains present")
                .low_u64(),
            0,
            "MOV must preserve RFLAGS"
        );
    }
    observation(environment.register(rax).expect("MOV writes RAX").low_u64())
}

fn archsem_identity() -> OracleIdentity {
    OracleIdentity {
        name: "archsem-ref".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        model_revision: "archsem-x86-table+reference-emitter".to_owned(),
    }
}

#[test]
fn retained_genuine_x86isa_output_is_bound_and_agrees_with_archsem() {
    let evidence: serde_json::Value = serde_json::from_str(RETAINED_EVIDENCE).unwrap();
    assert_eq!(
        evidence["concat_sha256"].as_str().unwrap(),
        MODEL_SOURCE_DIGEST
            .strip_prefix("x86isa-concat-sha256:")
            .unwrap()
    );
    assert_eq!(evidence["packages"]["acl2"], "8.5dfsg-5build3");
    assert_eq!(evidence["packages"]["acl2-books"], "8.5dfsg-5build3");
    assert_eq!(
        evidence["stdout_result_excerpt"][1],
        "((:RAX . 8738) (:RBX . 8738) (:RIP . 4099) (:RFLAGS . 2) (:MS) (:FAULT))"
    );

    let request = ExternalOracleRequest::load_json(RETAINED_REQUEST, &CORE_LIMITS).unwrap();
    assert_eq!(request, exact_request());
    assert_eq!(
        request.binding(&CORE_LIMITS).unwrap().digest,
        "0b8f5e10a91e12fcc581802071167578140af20824c60e26cfba8c80b4a2bff9"
    );
    let response =
        ExternalOracleResponse::load_json_for_request(RETAINED_RESPONSE, &request, &CORE_LIMITS)
            .unwrap();
    assert_eq!(
        compare_external_result(
            &response,
            archsem_identity(),
            execute_archsem(),
            &CORE_LIMITS,
        )
        .unwrap(),
        ExternalOracleComparison::Agreement
    );
}

#[test]
fn retained_case_still_produces_a_self_contained_disagreement() {
    let request = ExternalOracleRequest::load_json(RETAINED_REQUEST, &CORE_LIMITS).unwrap();
    let response =
        ExternalOracleResponse::load_json_for_request(RETAINED_RESPONSE, &request, &CORE_LIMITS)
            .unwrap();
    let ExternalOracleComparison::Disagreement { artifact } = compare_external_result(
        &response,
        archsem_identity(),
        observation(INITIAL_RBX + 1),
        &CORE_LIMITS,
    )
    .unwrap() else {
        panic!("a perturbed archsem observation must not agree")
    };
    assert_eq!(artifact.case_id, request.case_id);
    assert_eq!(artifact.expected, observation(INITIAL_RBX));
    assert_eq!(artifact.actual, observation(INITIAL_RBX + 1));
    artifact
        .to_json(&CORE_LIMITS)
        .expect("genuine retained request remains disagreement-compatible");
}

#[test]
fn opt_in_live_x86isa_rerun_agrees_or_returns_typed_unavailable() {
    if std::env::var_os("ARCHSEM_X86ISA_LIVE").is_none() {
        eprintln!("skipped: set ARCHSEM_X86ISA_LIVE=1 to run ACL2/x86isa in WSL");
        return;
    }

    let request = ExternalOracleRequest::load_json(RETAINED_REQUEST, &CORE_LIMITS).unwrap();
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("oracles")
        .join("x86isa")
        .join("reproduce.ps1");
    let shell = if cfg!(windows) { "powershell" } else { "pwsh" };
    let output = std::process::Command::new(shell)
        .arg("-NoProfile")
        .args(if cfg!(windows) {
            &["-ExecutionPolicy", "Bypass", "-File"][..]
        } else {
            &["-File"][..]
        })
        .arg(script)
        .output();

    let output = match output {
        Ok(output) => output,
        Err(error) => {
            let unavailable = ExternalOracleResponse::new(
                &request,
                ExternalOracleResult::Unavailable {
                    reason: ExternalOracleUnavailableReason::ModelNotInstalled,
                    detail: format!("live sidecar shell is unavailable: {error}"),
                },
                &CORE_LIMITS,
            )
            .unwrap()
            .admit_for_request(&request, &CORE_LIMITS)
            .unwrap();
            assert!(matches!(
                compare_external_result(
                    &unavailable,
                    archsem_identity(),
                    execute_archsem(),
                    &CORE_LIMITS,
                )
                .unwrap(),
                ExternalOracleComparison::Unavailable { .. }
            ));
            eprintln!("skipped: {error}");
            return;
        }
    };

    let stdout = String::from_utf8(output.stdout).expect("sidecar JSON is UTF-8");
    if !output.status.success() && output.status.code() != Some(77) {
        panic!(
            "live ACL2/x86isa rerun failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let response =
        ExternalOracleResponse::load_json_for_request(&stdout, &request, &CORE_LIMITS).unwrap();
    let comparison = compare_external_result(
        &response,
        archsem_identity(),
        execute_archsem(),
        &CORE_LIMITS,
    )
    .unwrap();
    if output.status.code() == Some(77) {
        assert!(matches!(
            comparison,
            ExternalOracleComparison::Unavailable { .. }
        ));
        eprintln!("skipped: live ACL2/x86isa package or pinned version is unavailable");
    } else {
        assert_eq!(comparison, ExternalOracleComparison::Agreement);
    }
}
