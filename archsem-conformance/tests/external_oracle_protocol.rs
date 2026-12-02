use architectura_core::ResourceLimits;
use archsem_conformance::external_oracle::{
    compare_external_result, ExternalOracleComparison, ExternalOracleError, ExternalOracleRequest,
    ExternalOracleRequestPayload, ExternalOracleResponse, ExternalOracleResult,
    ExternalOracleUnavailableReason, ExternalOracleUnsupportedReason,
};
use archsem_conformance::oracle::{
    ArtifactBits, ContextEntry, EnvironmentInput, EnvironmentValue, InitialState,
    InstructionContext, MemoryBits, NamedBits, OracleArtifactError, OracleCompletion, OracleEvent,
    OracleEventKind, OracleIdentity, OracleObservation, OracleStateDelta, SuppliedChoice,
};

fn bits(value: u64, width: u16) -> ArtifactBits {
    ArtifactBits::from_u64(value, width)
}

fn model(name: &str, version: &str, revision: &str) -> OracleIdentity {
    OracleIdentity {
        name: name.to_owned(),
        version: version.to_owned(),
        model_revision: revision.to_owned(),
    }
}

fn request(limits: &ResourceLimits) -> ExternalOracleRequest {
    ExternalOracleRequest::new(
        ExternalOracleRequestPayload {
            case_id: "x86.add.external-0001".to_owned(),
            instruction: InstructionContext {
                architecture: "x86".to_owned(),
                profile: "long64".to_owned(),
                context: vec![
                    ContextEntry {
                        key: "features".to_owned(),
                        value: "base".to_owned(),
                    },
                    ContextEntry {
                        key: "mode".to_owned(),
                        value: "64".to_owned(),
                    },
                ],
                address: 0x1000,
                bytes: vec![0x48, 0x01, 0xd8],
            },
            initial_state: InitialState {
                registers: vec![
                    NamedBits {
                        name: "rax".to_owned(),
                        value: bits(1, 64),
                    },
                    NamedBits {
                        name: "rbx".to_owned(),
                        value: bits(2, 64),
                    },
                ],
                flags: vec![
                    NamedBits {
                        name: "af".to_owned(),
                        value: bits(0, 1),
                    },
                    NamedBits {
                        name: "zf".to_owned(),
                        value: bits(0, 1),
                    },
                ],
                memory: vec![
                    MemoryBits {
                        address_space: "linear".to_owned(),
                        address: bits(0x2000, 64),
                        value: bits(0xaa, 8),
                    },
                    MemoryBits {
                        address_space: "linear".to_owned(),
                        address: bits(0x2001, 64),
                        value: bits(0xbb, 8),
                    },
                ],
            },
            supplied_choices: vec![SuppliedChoice {
                site: "undefined-af".to_owned(),
                kind: "unspecified".to_owned(),
                scope: "produced-value".to_owned(),
                correlation: Some(17),
                value: bits(0, 1),
            }],
            environment: vec![
                EnvironmentInput {
                    name: "memory_model".to_owned(),
                    value: EnvironmentValue::Text("single-thread".to_owned()),
                },
                EnvironmentInput {
                    name: "privilege".to_owned(),
                    value: EnvironmentValue::Unsigned(3),
                },
            ],
            requested_model: model("k-x86-64", "legacy-mint", "model-4f3c2a1"),
        },
        limits,
    )
    .unwrap()
}

fn observation(value: u64) -> OracleObservation {
    let value = bits(value, 64);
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
            target: Some(bits(0x1003, 64)),
        },
    }
}

#[test]
fn requests_and_all_result_kinds_round_trip_and_admit() {
    let limits = ResourceLimits::STANDARD;
    let request = request(&limits);
    let binding = request.binding(&limits).unwrap();
    assert_eq!(binding.digest.len(), 64);
    assert_eq!(
        binding.digest,
        "2af3e456c8775fa85afcdbff19d042a62ab2df40de53a881c12dad07bcf18cdd"
    );
    assert_eq!(request.binding(&limits).unwrap(), binding);

    let json = request.to_json(&limits).unwrap();
    let ron = request.to_ron(&limits).unwrap();
    assert_eq!(
        ExternalOracleRequest::load_json(&json, &limits).unwrap(),
        request
    );
    assert_eq!(
        ExternalOracleRequest::load_ron(&ron, &limits).unwrap(),
        request
    );

    let results = [
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        ExternalOracleResult::Unsupported {
            reason: ExternalOracleUnsupportedReason::Instruction,
            detail: "instruction is outside this model revision".to_owned(),
        },
        ExternalOracleResult::Unavailable {
            reason: ExternalOracleUnavailableReason::ToolchainIncompatible,
            detail: "model requires its pinned K revision".to_owned(),
        },
    ];
    for result in results {
        let response = ExternalOracleResponse::new(&request, result, &limits).unwrap();
        let json = response.to_json(&limits).unwrap();
        let ron = response.to_ron(&limits).unwrap();
        let from_json =
            ExternalOracleResponse::load_json_for_request(&json, &request, &limits).unwrap();
        let from_ron =
            ExternalOracleResponse::load_ron_for_request(&ron, &request, &limits).unwrap();
        assert_eq!(from_json.response(), &response);
        assert_eq!(from_ron.response(), &response);
        assert_eq!(from_json.request(), &request);
    }
}

#[test]
fn request_digest_binds_every_case_component_not_only_case_id() {
    let limits = ResourceLimits::STANDARD;
    let original = request(&limits);
    let expected = original.binding(&limits).unwrap();
    let mut mutations = Vec::new();

    let mut changed = original.clone();
    changed.case_id.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.instruction.architecture.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.instruction.bytes[2] ^= 1;
    mutations.push(changed);
    let mut changed = original.clone();
    changed.instruction.profile.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.instruction.context[0].key.push('x');
    mutations.push(changed);
    let mut changed = original.clone();
    changed.instruction.context[0].value.push_str("+sse2");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.instruction.address += 1;
    mutations.push(changed);
    let mut changed = original.clone();
    changed.initial_state.registers[0].name.push('x');
    mutations.push(changed);
    let mut changed = original.clone();
    changed.initial_state.registers[0].value = bits(9, 64);
    mutations.push(changed);
    let mut changed = original.clone();
    changed.initial_state.flags[0].name.push('x');
    mutations.push(changed);
    let mut changed = original.clone();
    changed.initial_state.flags[0].value = bits(1, 1);
    mutations.push(changed);
    let mut changed = original.clone();
    for memory in &mut changed.initial_state.memory {
        memory.address_space.push('2');
    }
    mutations.push(changed);
    let mut changed = original.clone();
    changed.initial_state.memory[0].address = bits(0x1fff, 64);
    mutations.push(changed);
    let mut changed = original.clone();
    changed.initial_state.memory[0].value = bits(0xcc, 8);
    mutations.push(changed);
    let mut changed = original.clone();
    changed.supplied_choices[0].site.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.supplied_choices[0].kind.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.supplied_choices[0].scope.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.supplied_choices[0].correlation = Some(18);
    mutations.push(changed);
    let mut changed = original.clone();
    changed.supplied_choices[0].value = bits(1, 1);
    mutations.push(changed);
    let mut changed = original.clone();
    changed.environment[0].name.push('x');
    mutations.push(changed);
    let mut changed = original.clone();
    changed.environment[0].value = EnvironmentValue::Boolean(true);
    mutations.push(changed);
    let mut changed = original.clone();
    changed.requested_model.name.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.requested_model.version.push_str("-changed");
    mutations.push(changed);
    let mut changed = original.clone();
    changed.requested_model.model_revision.push_str("-changed");
    mutations.push(changed);

    for changed in mutations {
        changed.validate(&limits).unwrap();
        assert_ne!(changed.binding(&limits).unwrap(), expected);
    }

    let response = ExternalOracleResponse::new(
        &original,
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        &limits,
    )
    .unwrap();
    let mut same_case_different_input = original.clone();
    same_case_different_input.initial_state.registers[0].value = bits(7, 64);
    assert!(matches!(
        response.validate_for_request(&same_case_different_input, &limits),
        Err(ExternalOracleError::RequestBindingMismatch { .. })
    ));
}

#[test]
fn hostile_schema_limits_and_noncanonical_input_fail_closed() {
    let limits = ResourceLimits::STANDARD;
    let request = request(&limits);
    let json = request.to_json(&limits).unwrap();

    let unknown = json.replacen('{', "{\"unexpected\":true,", 1);
    assert!(matches!(
        ExternalOracleRequest::load_json(&unknown, &limits),
        Err(ExternalOracleError::Syntax { .. })
    ));
    let nested_unknown = json.replacen("\"bits\":64", "\"unexpected\":0,\"bits\":64", 1);
    assert!(matches!(
        ExternalOracleRequest::load_json(&nested_unknown, &limits),
        Err(ExternalOracleError::Syntax { .. })
    ));
    let unknown_version_field = json.replacen(
        "\"version\":{\"major\":1,\"minor\":0}",
        "\"version\":{\"major\":1,\"minor\":0,\"patch\":0}",
        1,
    );
    assert!(matches!(
        ExternalOracleRequest::load_json(&unknown_version_field, &limits),
        Err(ExternalOracleError::Syntax { .. })
    ));
    let incompatible = json.replacen(
        "\"version\":{\"major\":1,\"minor\":0}",
        "\"version\":{\"major\":2,\"minor\":0}",
        1,
    );
    assert!(matches!(
        ExternalOracleRequest::load_json(&incompatible, &limits),
        Err(ExternalOracleError::IncompatibleMajor { .. })
    ));

    let tiny_input = ResourceLimits {
        input_bytes: (json.len() - 1) as u64,
        ..limits
    };
    assert!(matches!(
        ExternalOracleRequest::load_json(&json, &tiny_input),
        Err(ExternalOracleError::LimitExceeded(_))
    ));
    let preparse_limit = ResourceLimits {
        input_bytes: 4,
        ..limits
    };
    let malformed_oversize = "this is not valid JSON";
    assert!(matches!(
        ExternalOracleRequest::load_json(malformed_oversize, &preparse_limit),
        Err(ExternalOracleError::LimitExceeded(_))
    ));
    assert!(matches!(
        ExternalOracleResponse::load_json(malformed_oversize, &preparse_limit),
        Err(ExternalOracleError::LimitExceeded(_))
    ));
    let tiny_strings = ResourceLimits {
        string_bytes: 8,
        ..limits
    };
    assert!(matches!(
        request.validate(&tiny_strings),
        Err(ExternalOracleError::InvalidPayload(
            OracleArtifactError::LimitExceeded(_)
        ))
    ));

    let mut unordered = request.clone();
    unordered.instruction.context.swap(0, 1);
    assert!(matches!(
        unordered.validate(&limits),
        Err(ExternalOracleError::InvalidPayload(
            OracleArtifactError::NonCanonicalOrdering {
                field: "instruction.context"
            }
        ))
    ));
    let mut duplicate_memory = request.clone();
    duplicate_memory.initial_state.memory[1].address = bits(0x2000, 64);
    duplicate_memory.initial_state.memory[1].value = bits(0xdd, 8);
    assert!(matches!(
        duplicate_memory.validate(&limits),
        Err(ExternalOracleError::InvalidPayload(
            OracleArtifactError::DuplicateKey {
                field: "initial_state.memory",
                ..
            }
        ))
    ));
    let mut invalid_bits = request.clone();
    invalid_bits.initial_state.registers[0].value = ArtifactBits {
        bits: 65,
        limbs: vec![0, 2],
    };
    assert!(matches!(
        invalid_bits.validate(&limits),
        Err(ExternalOracleError::InvalidPayload(
            OracleArtifactError::NonCanonicalHighBits { .. }
        ))
    ));
}

#[test]
fn hostile_responses_fail_before_comparison() {
    let limits = ResourceLimits::STANDARD;
    let request = request(&limits);
    let mut response = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        &limits,
    )
    .unwrap();

    response.request_binding.digest.make_ascii_uppercase();
    assert!(matches!(
        response.validate(&limits),
        Err(ExternalOracleError::InvalidRequestDigest)
    ));

    let response = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        &limits,
    )
    .unwrap();
    let json = response.to_json(&limits).unwrap();
    let unknown_algorithm =
        json.replacen("\"algorithm\":\"sha256\"", "\"algorithm\":\"sha512\"", 1);
    assert!(matches!(
        ExternalOracleResponse::load_json(&unknown_algorithm, &limits),
        Err(ExternalOracleError::Syntax { .. })
    ));

    let mut response = response;
    response.request_binding.digest.pop();
    assert!(matches!(
        response.validate(&limits),
        Err(ExternalOracleError::InvalidRequestDigest)
    ));

    let mut response = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        &limits,
    )
    .unwrap();
    response.request_binding.digest = "0".repeat(64);
    assert!(matches!(
        response.validate_for_request(&request, &limits),
        Err(ExternalOracleError::RequestBindingMismatch { .. })
    ));

    let mut response = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        &limits,
    )
    .unwrap();
    response.model.version.push_str("-other");
    assert!(matches!(
        response.validate_for_request(&request, &limits),
        Err(ExternalOracleError::ModelIdentityMismatch)
    ));

    let mut response = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        &limits,
    )
    .unwrap();
    let ExternalOracleResult::Observed { observation } = &mut response.result else {
        unreachable!()
    };
    observation.events[0].ordinal = 9;
    assert!(matches!(
        response.validate(&limits),
        Err(ExternalOracleError::InvalidPayload(
            OracleArtifactError::InvalidEventOrdinal {
                side: "external",
                ..
            }
        ))
    ));

    let response = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Unavailable {
            reason: ExternalOracleUnavailableReason::ModelNotInstalled,
            detail: "not installed".to_owned(),
        },
        &limits,
    )
    .unwrap();
    let json = response.to_json(&limits).unwrap();
    let unknown = json.replacen('{', "{\"unexpected\":true,", 1);
    assert!(matches!(
        ExternalOracleResponse::load_json(&unknown, &limits),
        Err(ExternalOracleError::Syntax { .. })
    ));
}

#[test]
fn admitted_results_compare_to_agreement_disagreement_or_typed_boundary() {
    let limits = ResourceLimits::STANDARD;
    let request = request(&limits);
    let archsem = model("archsem", "0.1.0", "semantics-table-17");

    let agreement = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Observed {
            observation: observation(3),
        },
        &limits,
    )
    .unwrap()
    .admit_for_request(&request, &limits)
    .unwrap();
    assert!(matches!(
        compare_external_result(&agreement, archsem.clone(), observation(3), &limits).unwrap(),
        ExternalOracleComparison::Agreement
    ));

    let mut changed_state_only = observation(3);
    changed_state_only.state_delta.registers[0].value = bits(4, 64);
    let mut changed_event_only = observation(3);
    let OracleEventKind::RegisterWrite { policy, .. } = &mut changed_event_only.events[0].event
    else {
        unreachable!()
    };
    policy.push_str("-changed");
    let mut changed_completion_only = observation(3);
    let OracleCompletion::Control { target, .. } = &mut changed_completion_only.completion else {
        unreachable!()
    };
    *target = Some(bits(0x1004, 64));
    for partial_match in [
        changed_state_only,
        changed_event_only,
        changed_completion_only,
    ] {
        assert!(matches!(
            compare_external_result(&agreement, archsem.clone(), partial_match, &limits).unwrap(),
            ExternalOracleComparison::Disagreement { .. }
        ));
    }

    let disagreement =
        compare_external_result(&agreement, archsem.clone(), observation(4), &limits).unwrap();
    let ExternalOracleComparison::Disagreement { artifact } = disagreement else {
        panic!("different observations must produce a disagreement artifact")
    };
    assert_eq!(artifact.case_id, request.case_id);
    assert_eq!(artifact.instruction, request.instruction);
    assert_eq!(artifact.expected_oracle, request.requested_model);
    assert_eq!(artifact.actual_oracle, archsem);
    let persisted = artifact.to_json(&limits).unwrap();
    assert_eq!(
        archsem_conformance::oracle::OracleDisagreementArtifact::load_json(&persisted, &limits)
            .unwrap(),
        *artifact
    );

    let unsupported = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Unsupported {
            reason: ExternalOracleUnsupportedReason::ObservationVocabulary,
            detail: "model exposes an event the bridge cannot translate".to_owned(),
        },
        &limits,
    )
    .unwrap()
    .admit_for_request(&request, &limits)
    .unwrap();
    assert!(matches!(
        compare_external_result(
            &unsupported,
            model("archsem", "0.1.0", "semantics-table-17"),
            observation(3),
            &limits
        )
        .unwrap(),
        ExternalOracleComparison::Unsupported {
            reason: ExternalOracleUnsupportedReason::ObservationVocabulary,
            ..
        }
    ));

    let unavailable = ExternalOracleResponse::new(
        &request,
        ExternalOracleResult::Unavailable {
            reason: ExternalOracleUnavailableReason::LicenseNotAccepted,
            detail: "ASL package terms have not been accepted by this runner".to_owned(),
        },
        &limits,
    )
    .unwrap()
    .admit_for_request(&request, &limits)
    .unwrap();
    assert!(matches!(
        compare_external_result(
            &unavailable,
            model("archsem", "0.1.0", "semantics-table-17"),
            observation(3),
            &limits
        )
        .unwrap(),
        ExternalOracleComparison::Unavailable {
            reason: ExternalOracleUnavailableReason::LicenseNotAccepted,
            ..
        }
    ));
}
