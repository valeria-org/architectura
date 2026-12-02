use std::collections::{BTreeMap, HashMap};

use architectura::ir::{
    BasicBlock, BlockId, BlockValue, EventSite, Function, FunctionEventMapping,
    FunctionTransformMappings, FunctionValueMapping, FunctionValueSite, InstructionOrigin, Node,
    OriginId, OriginNodeKind, OriginOptional, RtlEmitter, Terminator,
};
use architectura::symex::{
    build_symbolic_program, execute_concolic, ConcolicExecutionArtifact,
    ConcolicExecutionArtifactLimits, ConcolicLimits, ConcolicObservation, ConcolicTrace,
    ConcolicValue, ExecutionConfig, InstructionCounterexampleArtifact,
    InstructionCounterexampleChoiceAssignment, InstructionCounterexampleClaim,
    InstructionCounterexampleInputAssignment, InstructionCounterexampleLimits,
    InstructionCounterexampleModel, InstructionCounterexampleTermAssignment,
    InstructionCounterexampleTermValue, InstructionValidationArtifact,
    InstructionValidationBoundary, InstructionValidationChoiceQuantifier,
    InstructionValidationChoiceSelector, InstructionValidationControlCompletion,
    InstructionValidationEventSite, InstructionValidationIdentity,
    InstructionValidationInputSource, InstructionValidationLimits,
    InstructionValidationObligationBuilder, InstructionValidationStateDelta,
    InstructionValidationValueSite, PathExit, ProofExecutionEvent, ProofMemoryOperation,
    ProofObligation, ProofObligationArtifact, ProofObligationBuilder, ProofObligationLimits,
    ProofOutputKind, ProofRootKind, ProofTermName, ProofTermOp, SymbolicOrigin,
};
use architectura_core::{
    AddrSpace, BinOp, ChoiceKind, ChoiceKinds, ChoiceScope, ChoiceTemplate, CmpOp, ControlEffect,
    DeterminismClass, IrEmitter, MayFaultPolicy, MemoryAccessRequest, MemoryEndian,
    ObservableFacets, RegisterId, ResourceLimits, SemanticFidelity, SemanticPathElement,
    SemanticProgramIdentity, SemanticProgramRevision, SemanticSite, UnOp, ValidationEvidence,
};
use archsem_examples::{toy_cfg_block, TOY_MANIFEST, TOY_REGISTER};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConsumerRootKind {
    BranchConstraint,
    IndirectTarget,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ConsumerResult {
    kind: ConsumerRootKind,
    value: u64,
    source_sites: Vec<SemanticSite>,
}

fn mask(bits: u16) -> u64 {
    if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

fn term_value(values: &[u64], name: &ProofTermName) -> Result<u64, String> {
    values
        .get(
            name.index()
                .ok_or_else(|| format!("invalid proof term name {name}"))?,
        )
        .copied()
        .ok_or_else(|| format!("proof term {name} is not topologically available"))
}

/// A deliberately small external consumer. It sees only the stable proof
/// schema, never `ExprId`, `ExprKind`, the symbolic arena, or the source IR.
fn process_exported_obligation(
    obligation: &ProofObligation,
    initial_registers: &BTreeMap<RegisterId, u64>,
) -> Result<Vec<ConsumerResult>, String> {
    let mut symbolic_inputs = BTreeMap::new();
    for input in &obligation.inputs {
        let term = obligation
            .terms
            .get(
                input
                    .term
                    .index()
                    .ok_or_else(|| format!("invalid input term {}", input.term))?,
            )
            .ok_or_else(|| format!("unknown input term {}", input.term))?;
        let register = term
            .metadata
            .provenance
            .origins
            .iter()
            .find_map(|origin| match origin {
                SymbolicOrigin::ArchitecturalInput { register, .. }
                | SymbolicOrigin::BlockInput { register, .. } => Some(*register),
                _ => None,
            })
            .ok_or_else(|| format!("input {} has no architectural origin", input.term))?;
        let value = initial_registers
            .get(&register)
            .copied()
            .ok_or_else(|| format!("no concrete value supplied for register {register:?}"))?;
        symbolic_inputs.insert(input.term.clone(), value & mask(input.bits));
    }

    let mut values = Vec::with_capacity(obligation.terms.len());
    for term in &obligation.terms {
        if term.bits > 64 {
            return Err(format!(
                "test consumer supports at most 64 bits, got {}",
                term.bits
            ));
        }
        let value = match &term.op {
            ProofTermOp::Constant { limbs } => limbs.first().copied().unwrap_or(0),
            ProofTermOp::Symbol { .. } => symbolic_inputs
                .get(&term.name)
                .copied()
                .ok_or_else(|| format!("unbound symbolic input {}", term.name))?,
            ProofTermOp::Binary {
                op: BinOp::Add,
                left,
                right,
            } => term_value(&values, left)?.wrapping_add(term_value(&values, right)?),
            ProofTermOp::Unary {
                op: UnOp::Not,
                value,
            } => !term_value(&values, value)?,
            ProofTermOp::Compare {
                op: CmpOp::Ne,
                left,
                right,
            } => u64::from(term_value(&values, left)? != term_value(&values, right)?),
            ProofTermOp::Compare {
                op: CmpOp::Eq,
                left,
                right,
            } => u64::from(term_value(&values, left)? == term_value(&values, right)?),
            ProofTermOp::ZeroExtend { value } | ProofTermOp::Truncate { value } => {
                term_value(&values, value)?
            }
            ProofTermOp::Select {
                condition,
                if_true,
                if_false,
            } => {
                if term_value(&values, condition)? != 0 {
                    term_value(&values, if_true)?
                } else {
                    term_value(&values, if_false)?
                }
            }
            ProofTermOp::Defined { .. } => 1,
            unsupported => {
                return Err(format!(
                    "unsupported operation in independent test consumer: {unsupported:?}"
                ))
            }
        } & mask(term.bits);
        values.push(value);
    }

    obligation
        .roots
        .iter()
        .filter_map(|root| {
            let kind = match &root.kind {
                ProofRootKind::Assumption => ConsumerRootKind::BranchConstraint,
                ProofRootKind::Output(ProofOutputKind::ReturnTarget) => {
                    ConsumerRootKind::IndirectTarget
                }
                _ => return None,
            };
            Some((kind, root))
        })
        .map(|(kind, root)| {
            let index = root
                .term
                .index()
                .ok_or_else(|| format!("invalid root term {}", root.term))?;
            let term = obligation
                .terms
                .get(index)
                .ok_or_else(|| format!("unknown root term {}", root.term))?;
            let source_sites = term
                .metadata
                .provenance
                .origins
                .iter()
                .filter_map(|origin| match origin {
                    SymbolicOrigin::SemanticSite(site) => Some(site.clone()),
                    _ => None,
                })
                .collect();
            Ok(ConsumerResult {
                kind,
                value: values[index],
                source_sites,
            })
        })
        .collect()
}

/// Stand-in for an external solver model: it consumes only the versioned
/// validation vocabulary and returns a complete concrete assignment table.
fn synthetic_counterexample_model(
    validation: &InstructionValidationArtifact,
) -> Result<InstructionCounterexampleModel, String> {
    let obligation = &validation.payload;
    let inputs: Vec<_> = obligation
        .inputs
        .iter()
        .map(|input| {
            Ok(InstructionCounterexampleInputAssignment {
                selector: input
                    .sources
                    .first()
                    .cloned()
                    .ok_or_else(|| format!("input {} has no selector", input.term))?,
                term: input.term.clone(),
                value: input
                    .concrete
                    .clone()
                    .ok_or_else(|| format!("input {} is not fixed by the trace", input.term))?,
            })
        })
        .collect::<Result<_, String>>()?;
    let choices: Vec<_> = obligation
        .choices
        .iter()
        .enumerate()
        .map(|(index, choice)| {
            let occurrence = obligation.choices[..index]
                .iter()
                .filter(|prior| {
                    prior.choice.kind == choice.choice.kind
                        && prior.choice.scope == choice.choice.scope
                        && prior.choice.correlation == choice.choice.correlation
                })
                .count() as u32;
            let InstructionValidationChoiceQuantifier::Fixed(value) = &choice.quantifier else {
                return Err(format!("choice {} is not fixed by the trace", choice.term));
            };
            Ok(InstructionCounterexampleChoiceAssignment {
                selector: InstructionValidationChoiceSelector {
                    kind: choice.choice.kind,
                    scope: choice.choice.scope,
                    correlation: choice.choice.correlation,
                    occurrence,
                },
                term: choice.term.clone(),
                value: value.clone(),
            })
        })
        .collect::<Result<_, String>>()?;
    let input_values: BTreeMap<_, _> = inputs
        .iter()
        .map(|assignment| {
            (
                assignment.term.clone(),
                assignment.value.limbs().first().copied().unwrap_or(0),
            )
        })
        .collect();
    let choice_values: BTreeMap<_, _> = choices
        .iter()
        .map(|assignment| {
            (
                assignment.term.clone(),
                assignment.value.limbs().first().copied().unwrap_or(0),
            )
        })
        .collect();
    let mut values = Vec::with_capacity(obligation.proof.terms.len());
    let mut terms = Vec::with_capacity(obligation.proof.terms.len());
    for term in &obligation.proof.terms {
        if term.bits > 64 {
            return Err(format!(
                "synthetic model does not support {} bits",
                term.bits
            ));
        }
        let value = match &term.op {
            ProofTermOp::Constant { limbs } => limbs.first().copied().unwrap_or(0),
            ProofTermOp::Symbol { .. } => input_values
                .get(&term.name)
                .copied()
                .ok_or_else(|| format!("missing input assignment for {}", term.name))?,
            ProofTermOp::Choice(_) => choice_values
                .get(&term.name)
                .copied()
                .ok_or_else(|| format!("missing choice assignment for {}", term.name))?,
            ProofTermOp::Binary {
                op: BinOp::Add,
                left,
                right,
            } => term_value(&values, left)?.wrapping_add(term_value(&values, right)?),
            ProofTermOp::Compare {
                op: CmpOp::Eq,
                left,
                right,
            } => u64::from(term_value(&values, left)? == term_value(&values, right)?),
            ProofTermOp::Compare {
                op: CmpOp::Ne,
                left,
                right,
            } => u64::from(term_value(&values, left)? != term_value(&values, right)?),
            ProofTermOp::ZeroExtend { value }
            | ProofTermOp::SignExtend { value }
            | ProofTermOp::Truncate { value } => term_value(&values, value)?,
            ProofTermOp::Select {
                condition,
                if_true,
                if_false,
            } => {
                if term_value(&values, condition)? == 0 {
                    term_value(&values, if_false)?
                } else {
                    term_value(&values, if_true)?
                }
            }
            ProofTermOp::Defined { .. } => 1,
            unsupported => {
                return Err(format!(
                    "unsupported operation in synthetic model: {unsupported:?}"
                ))
            }
        } & mask(term.bits);
        values.push(value);
        terms.push(InstructionCounterexampleTermAssignment {
            term: term.name.clone(),
            value: InstructionCounterexampleTermValue::Value(
                ConcolicValue::from_u64(term.bits, value).map_err(|error| error.to_string())?,
            ),
        });
    }
    let InstructionValidationControlCompletion::Return {
        target: Some(target),
    } = &obligation.completion
    else {
        return Err("validation path has no symbolic return target".to_owned());
    };
    let target_index = target
        .index()
        .ok_or_else(|| format!("invalid return target {target}"))?;
    let expected =
        values[target_index].wrapping_add(1) & mask(obligation.proof.terms[target_index].bits);
    Ok(InstructionCounterexampleModel {
        inputs,
        choices,
        terms,
        claims: vec![InstructionCounterexampleClaim {
            term: target.clone(),
            expected: ConcolicValue::from_u64(obligation.proof.terms[target_index].bits, expected)
                .map_err(|error| error.to_string())?,
        }],
    })
}

fn instruction_origin(address: u64, mnemonic: &str, site: &SemanticSite) -> InstructionOrigin {
    InstructionOrigin {
        address: OriginOptional::Known(address),
        exact_bytes: OriginOptional::Known(vec![address as u8]),
        mnemonic: OriginOptional::Known(mnemonic.to_owned()),
        semantic_program: OriginOptional::Known(site.program().clone()),
        ..InstructionOrigin::default()
    }
}

fn instruction_address_for_site(function: &Function, site: &SemanticSite) -> Option<u64> {
    for block in function.blocks().values() {
        for fragment in &block.fragments {
            let graph = fragment.origin_graph();
            for index in 0..graph.len() {
                let node = graph.node(OriginId(index as u32))?;
                let OriginNodeKind::SemanticSite { site: candidate } = &node.kind else {
                    continue;
                };
                if candidate != site {
                    continue;
                }
                for parent in &node.parents {
                    let Some(parent) = graph.node(*parent) else {
                        continue;
                    };
                    if let OriginNodeKind::Instruction(instruction) = &parent.kind
                        && let OriginOptional::Known(address) = &instruction.address
                    {
                        return Some(*address);
                    }
                }
            }
        }
    }
    None
}

fn semantic_site(
    program: &SemanticProgramIdentity,
    operation: u32,
) -> Result<SemanticSite, Box<dyn std::error::Error>> {
    Ok(SemanticSite::try_new(
        program.clone(),
        [SemanticPathElement::Op(operation)],
        None,
        None,
        &ResourceLimits::STANDARD,
    )?)
}

#[test]
fn external_consumer_round_trips_branch_and_indirect_target_to_instructions(
) -> Result<(), Box<dyn std::error::Error>> {
    let identity = SemanticProgramIdentity::try_new(
        "external-consumer-roundtrip",
        SemanticProgramRevision::new(1),
        &ResourceLimits::STANDARD,
    )?;
    let branch_site = semantic_site(&identity, 1)?;
    let target_site = semantic_site(&identity, 2)?;

    let mut branch_emitter = RtlEmitter::new();
    branch_emitter.set_instruction_origin(instruction_origin(0x4000, "BRANCH", &branch_site));
    branch_emitter.set_semantic_fidelity(SemanticFidelity::exact(
        ObservableFacets::CONTROL,
        DeterminismClass::Deterministic,
    ));
    branch_emitter.set_semantic_site(Some(branch_site.as_ref()));
    let branch_input = branch_emitter.reg(TOY_REGISTER);
    let zero = branch_emitter.imm(0, 64);
    let condition = branch_emitter.compare(CmpOp::Ne, branch_input, zero);
    let branch_fragment = branch_emitter.finish_legacy(ControlEffect::FallThrough);

    let mut target_emitter = RtlEmitter::new();
    target_emitter.set_instruction_origin(instruction_origin(0x4010, "INDIRECT", &target_site));
    target_emitter.set_semantic_fidelity(SemanticFidelity::exact(
        ObservableFacets::CONTROL,
        DeterminismClass::Deterministic,
    ));
    target_emitter.set_semantic_site(Some(target_site.as_ref()));
    let target_input = target_emitter.reg(TOY_REGISTER);
    let displacement = target_emitter.imm(0x20, 64);
    let target = target_emitter.binop(BinOp::Add, target_input, displacement, 64);
    let target_fragment = target_emitter.finish_legacy(ControlEffect::FallThrough);

    let mut entry = BasicBlock::new(BlockId(0), 0x4000);
    entry.fragments.push(branch_fragment);
    entry.terminator = Terminator::Branch {
        condition: Some(BlockValue {
            fragment: 0,
            value: condition,
        }),
        taken: toy_cfg_block(BlockId(1))?,
        fallthrough: toy_cfg_block(BlockId(2))?,
    };

    let mut indirect = BasicBlock::new(BlockId(1), 0x4010);
    indirect.fragments.push(target_fragment);
    indirect.terminator = Terminator::Return {
        target: Some(BlockValue {
            fragment: 0,
            value: target,
        }),
    };

    let mut fallthrough = BasicBlock::new(BlockId(2), 0x4020);
    fallthrough.terminator = Terminator::Return { target: None };

    let mut function = Function::new(BlockId(0));
    for block in [entry, indirect, fallthrough] {
        assert!(function.insert_block(block).is_none());
    }
    function.mark_complete()?;

    let mut program = build_symbolic_program(&function, &TOY_MANIFEST)?;
    let report = execute_concolic(
        &mut program,
        &ExecutionConfig::default(),
        &ConcolicTrace {
            observations: vec![
                ConcolicObservation::Branch { taken: true },
                ConcolicObservation::IndirectTarget {
                    target: ConcolicValue::from_u64(64, 0x27)?,
                },
            ],
        },
        &ConcolicLimits::default(),
        &HashMap::new(),
    )?;
    let concolic_limits = ConcolicExecutionArtifactLimits::default();
    let concolic_artifact = ConcolicExecutionArtifact::from_report(&report, &concolic_limits)?;
    let concolic_wire = concolic_artifact.to_json(&concolic_limits)?;
    let concolic_received = ConcolicExecutionArtifact::load_json(&concolic_wire, &concolic_limits)?;
    assert_eq!(concolic_received.payload.next_observation, 2);
    assert_eq!(concolic_received.payload.consumed.len(), 2);
    assert_eq!(concolic_received.payload.alternatives.len(), 2);
    let path = &report.execution.paths[0];
    assert!(matches!(path.exit, PathExit::Return { target: Some(_) }));

    let limits = ProofObligationLimits::default();
    let symbols: Vec<_> = program.arena().symbol_ids().collect();
    let mut builder = ProofObligationBuilder::from_program_path(&program, path);
    for symbol in symbols {
        builder.input_symbol(symbol)?;
    }
    let artifact = ProofObligationArtifact::new(builder.build(&limits)?, &limits)?;

    // This string is the only handoff to the consumer. Loading it validates the
    // public schema and demonstrates that no arena-local identity crossed it.
    let wire = artifact.to_json(&limits)?;
    let received = ProofObligationArtifact::load_json(&wire, &limits)?;
    let initial_registers = BTreeMap::from([(TOY_REGISTER.id, 7)]);
    let results = process_exported_obligation(&received.payload, &initial_registers)?;

    let branch = results
        .iter()
        .find(|result| result.kind == ConsumerRootKind::BranchConstraint)
        .expect("external consumer returned the branch constraint");
    assert_eq!(branch.value, 1);
    assert_eq!(branch.source_sites, vec![branch_site.clone()]);
    assert_eq!(
        instruction_address_for_site(&function, &branch.source_sites[0]),
        Some(0x4000)
    );

    let indirect_target = results
        .iter()
        .find(|result| result.kind == ConsumerRootKind::IndirectTarget)
        .expect("external consumer returned the indirect target");
    assert_eq!(indirect_target.value, 0x27);
    assert_eq!(indirect_target.source_sites, vec![target_site.clone()]);
    assert_eq!(
        instruction_address_for_site(&function, &indirect_target.source_sites[0]),
        Some(0x4010)
    );

    Ok(())
}

#[test]
fn instruction_validation_artifact_retains_real_memory_control_and_state_contract(
) -> Result<(), Box<dyn std::error::Error>> {
    let semantic_program = SemanticProgramIdentity::try_new(
        "external-instruction-validation",
        SemanticProgramRevision::new(1),
        &ResourceLimits::STANDARD,
    )?;
    let site = semantic_site(&semantic_program, 0)?;
    let mut emitter = RtlEmitter::new();
    emitter.set_instruction_origin(instruction_origin(0x5000, "LOAD_CHOICE_RET", &site));
    emitter.set_semantic_fidelity(
        SemanticFidelity::exact(
            ObservableFacets::REGISTERS
                .union(ObservableFacets::MEMORY)
                .union(ObservableFacets::CONTROL),
            DeterminismClass::ArchitecturalChoice,
        )
        .with_choice_kinds(ChoiceKinds::from_kind(ChoiceKind::Unspecified))
        .with_evidence(ValidationEvidence::ALL),
    );
    emitter.set_semantic_site(Some(site.as_ref()));
    let address = emitter.reg(TOY_REGISTER);
    let mut request = MemoryAccessRequest::new(AddrSpace::Data, 64, 64, 8, MemoryEndian::Little);
    request.may_fault = MayFaultPolicy::Never;
    let loaded = emitter.load(address, request);
    let choice = emitter.choice(ChoiceTemplate::unspecified().resolve(64));
    let result = emitter.binop(BinOp::Add, loaded, choice, 64);
    emitter.write_reg(TOY_REGISTER, result);
    let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
    let load_event = fragment
        .nodes_with_ids()
        .find_map(|(event, node)| matches!(node, Node::Load { .. }).then_some(event))
        .expect("the authored load has a stable event identity");

    let mut block = BasicBlock::new(BlockId(0), 0x5000);
    block.fragments.push(fragment);
    block.terminator = Terminator::Return {
        target: Some(BlockValue {
            fragment: 0,
            value: result,
        }),
    };
    let mut function = Function::new(BlockId(0));
    assert!(function.insert_block(block).is_none());
    function.mark_complete()?;

    let execution_limits = ExecutionConfig::default();
    let concolic_limits = ConcolicLimits::default();
    let mut program = build_symbolic_program(&function, &TOY_MANIFEST)?;
    let report = execute_concolic(
        &mut program,
        &execution_limits,
        &ConcolicTrace {
            observations: vec![
                ConcolicObservation::Load {
                    address: ConcolicValue::from_u64(64, 0x7000)?,
                    value: ConcolicValue::from_u64(64, 0x100)?,
                },
                ConcolicObservation::IndirectTarget {
                    target: ConcolicValue::from_u64(64, 0x123)?,
                },
            ],
        },
        &concolic_limits,
        &HashMap::new(),
    )?;
    let path = &report.execution.paths[0];
    assert!(matches!(path.exit, PathExit::Return { target: Some(_) }));

    let limits = InstructionValidationLimits::default();
    let identity = InstructionValidationIdentity::new(
        "archsem-examples",
        "toy64",
        "LOAD_CHOICE_RET",
        "memory-choice-return",
    )
    .with_address(0x5000)
    .with_bytes([0x40, 0x01])
    .with_semantic_program(semantic_program);
    let mut builder =
        InstructionValidationObligationBuilder::new(&program, path, identity, execution_limits);
    let result_site = FunctionValueSite {
        block: BlockId(0),
        fragment: 0,
        value: result,
    };
    let load_site = EventSite {
        block: BlockId(0),
        fragment: 0,
        event: load_event,
    };
    builder.rewrite_mappings(&FunctionTransformMappings {
        values: vec![FunctionValueMapping {
            old: result_site,
            new: Some(result_site),
        }],
        events: vec![FunctionEventMapping {
            old: load_site,
            new: Some(load_site),
        }],
        ..FunctionTransformMappings::default()
    })?;
    builder.concolic_limits(concolic_limits);
    builder.concrete_input(
        InstructionValidationInputSource::ArchitecturalRegister {
            register: TOY_REGISTER.id,
            bits: TOY_REGISTER.bits,
        },
        ConcolicValue::from_u64(64, 0x7000)?,
    )?;
    builder.choice_quantifier(
        InstructionValidationChoiceSelector {
            kind: ChoiceKind::Unspecified,
            scope: ChoiceScope::ProducedValue,
            correlation: None,
            occurrence: 0,
        },
        InstructionValidationChoiceQuantifier::Fixed(ConcolicValue::from_u64(64, 0x23)?),
    )?;
    let mut obligation = builder.build(&limits)?;
    let InstructionValidationControlCompletion::Return {
        target: Some(return_target),
    } = &obligation.completion
    else {
        panic!("the validation obligation retains its symbolic return target")
    };
    obligation.bind_term_sources(
        return_target.clone(),
        vec![InstructionValidationValueSite {
            block: 0,
            fragment: 0,
            value: result.0,
        }],
        Vec::new(),
    )?;
    obligation.bind_execution_event_source(
        0,
        InstructionValidationEventSite {
            block: 0,
            fragment: 0,
            event: load_event.0,
        },
    )?;
    let artifact = InstructionValidationArtifact::new(obligation, &limits)?;

    let wire = artifact.to_json(&limits)?;
    let received = InstructionValidationArtifact::load_json(&wire, &limits)?;
    assert_eq!(received.payload.identity.case_id, "memory-choice-return");
    assert_eq!(received.payload.provenance.source_sites, vec![site]);
    assert_eq!(received.payload.inputs.len(), 1);
    assert_eq!(
        received.payload.inputs[0]
            .concrete
            .as_ref()
            .unwrap()
            .limbs(),
        &[0x7000]
    );
    assert!(matches!(
        received.payload.choices[0].quantifier,
        InstructionValidationChoiceQuantifier::Fixed(_)
    ));
    assert_eq!(received.payload.preconditions.len(), 2);
    assert!(matches!(
        received.payload.proof.events.as_slice(),
        [ProofExecutionEvent::Memory(event)]
            if matches!(event.operation, ProofMemoryOperation::Load { .. })
                && event.address.is_some()
                && event.result.is_some()
                && event.visibility == architectura::symex::EventVisibility::Visible
    ));
    assert!(matches!(
        received.payload.state_delta,
        InstructionValidationStateDelta::Complete { ref registers }
            if registers.len() == 1
                && registers[0].before.is_some()
                && registers[0].after.is_some()
    ));
    assert!(matches!(
        received.payload.completion,
        InstructionValidationControlCompletion::Return { target: Some(_) }
    ));
    assert!(matches!(
        received.payload.coverage.boundary,
        InstructionValidationBoundary::Complete
    ));
    assert_eq!(received.payload.limits.execution, execution_limits);
    assert_eq!(received.payload.limits.concolic, Some(concolic_limits));

    let counterexample_limits = InstructionCounterexampleLimits {
        validation: limits,
        ..InstructionCounterexampleLimits::default()
    };
    let counterexample = InstructionCounterexampleArtifact::new(
        &received,
        synthetic_counterexample_model(&received)?,
        &counterexample_limits,
    )?;
    let counterexample_wire = counterexample.to_json(&received, &counterexample_limits)?;
    let imported = InstructionCounterexampleArtifact::load_json(
        &counterexample_wire,
        &received,
        &counterexample_limits,
    )?
    .import(&received, &counterexample_limits)?;
    assert_eq!(imported.identity.case_id, "memory-choice-return");
    assert_eq!(imported.inputs[0].value.limbs(), &[0x7000]);
    assert_eq!(imported.choices[0].value.limbs(), &[0x23]);
    assert_eq!(imported.claims[0].actual.limbs(), &[0x123]);
    assert_eq!(imported.claims[0].expected.limbs(), &[0x124]);
    assert_eq!(
        imported.claims[0].source_values,
        vec![InstructionValidationValueSite {
            block: 0,
            fragment: 0,
            value: result.0,
        }]
    );
    assert_eq!(
        imported.events[0].source_events,
        vec![InstructionValidationEventSite {
            block: 0,
            fragment: 0,
            event: load_event.0,
        }]
    );

    Ok(())
}
