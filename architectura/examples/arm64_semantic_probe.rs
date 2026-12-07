//! Check concrete retained encodings against their Code-specific definitions.
//! Run after implementation; --word HEX focuses a failing native form.
use architectura_core::InsnView;
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args
        .first()
        .is_some_and(|argument| argument == "--encoding-audit")
    {
        let decoder_only = args.iter().skip(1).any(|arg| arg == "--decoder-only");
        let load_barriers = args.iter().skip(1).any(|arg| arg == "--load-barriers");
        let address_dependencies = args
            .iter()
            .skip(1)
            .any(|arg| arg == "--address-dependencies");
        let features = args.iter().skip(1).find(|arg| !arg.starts_with("--"));
        encoding_audit(
            features.map(String::as_str),
            decoder_only,
            load_barriers,
            address_dependencies,
        )
        .expect("read and write encoding audit records");
        return;
    }
    let mut words = if args.first().is_some_and(|s| s == "--word") {
        vec![u32::from_str_radix(args[1].trim_start_matches("0x"), 16).unwrap()]
    } else {
        {
            let source = if args.first().is_some_and(|s| s == "--file") {
                std::fs::read_to_string(&args[1]).unwrap()
            } else {
                include_str!("../src/arm64/decoder_contract_words.rs").to_owned()
            };
            source
                .match_indices("0x")
                .filter_map(|(n, _)| {
                    source
                        .get(n + 2..n + 10)
                        .and_then(|s| u32::from_str_radix(s, 16).ok())
                })
                .collect::<Vec<_>>()
        }
    };
    if args.is_empty() {
        // Authored MOPS field combinations: Rd0, Rn1, Rs2; each copy stage/options,
        // and SET/SETG Rd0,count2,value1. Distinct registers exercise live transfers.
        for family in 0..2 {
            for stage in [0, 2, 4] {
                for options in 0..16 {
                    words.push(0x19010440 | (family << 26) | (stage << 21) | (options << 12));
                }
            }
            for stage in 0..3 {
                for options in 0..4 {
                    words.push(
                        0x19010440 | (family << 26) | (6 << 21) | ((stage * 4 + options) << 12),
                    );
                }
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    words.retain(|word| seen.insert(*word));
    let mut checked = 0;
    let mut errors = 0;
    let mut rejected = 0;
    for word in words {
        let bytes = word.to_le_bytes();
        let mut d = farm64::Decoder::new(&bytes, 0x1000, farm64::DecoderOptions::NONE);
        let native = d.decode();
        if native.is_invalid() {
            continue;
        }
        if args.first().is_some_and(|s| s == "--word") {
            eprintln!("NATIVE {native:?}");
        }
        if !architectura::arm64::decode::decoder_profile_supported(&native) {
            rejected += 1;
            eprintln!(
                "REJECT {word:08x} {:?} {:?}",
                native.code(),
                architectura::arm64::decode::specification_boundary(native.code())
            );
            continue;
        }
        let Some(index) = architectura::arm64::decode::sem_index(&native) else {
            eprintln!(
                "UNMAPPED {word:08x} {:?} {}",
                native.code(),
                native.mnemonic().name()
            );
            errors += 1;
            continue;
        };
        let entry = &architectura::arm64::ARM64_SEMANTICS[usize::from(index.get())];
        let view = match architectura::arm64::decode::FarmInsn::try_from(native) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("OPERANDS {word:08x} {:?}: {e}", native.code());
                errors += 1;
                continue;
            }
        };
        let concrete = architectura::arm64::scalable::program_for(&native);
        let program = concrete
            .or_else(|| architectura::arm64::programs::program_for(entry.mnemonic))
            .or(entry.program);
        let Some(program) = program else {
            continue;
        };
        checked += 1;
        if let Err(e) = architectura_core::vm_verify::verify_program_for_insn(program, &view, entry)
        {
            errors += 1;
            eprintln!(
                "VERIFY {word:08x} {:?} {} operands={} shape={:?}: {e}",
                native.code(),
                entry.mnemonic,
                view.operand_count(),
                view.vector_shape()
            );
        }
    }
    println!("checked={checked} rejected={rejected} failures={errors}");
    if errors != 0 {
        std::process::exit(1);
    }
}

/// One input line per Arm encoding-index row. Columns are a stable row key,
/// published mnemonics (including known aliases), and candidate instruction
/// words. Output the strongest result and retain its exact decoder witness.
fn encoding_audit(
    feature_names: Option<&str>,
    decoder_only: bool,
    load_barriers: bool,
    address_dependencies: bool,
) -> std::io::Result<()> {
    use std::io::{self, BufRead, Write};

    use architectura::arm64::decode::{sem_index, Farm64Decoder};
    use architectura::arm64::{self, A64, ARM64_MANIFEST, ARM64_SEMANTICS};
    use architectura::record::ActionRecorder;
    use architectura_core::{
        BinaryMode, DecodeContext, DecodeFeature, Decoder, EnabledFeatures, LiftCtx, NoDecodeState,
        NoState, ResourceLimits,
    };

    let limits = ResourceLimits::STANDARD;
    let feature_ids = if let Some(names) = feature_names {
        names
            .split(',')
            .filter(|name| !name.is_empty())
            .map(|name| {
                ARM64_MANIFEST
                    .extensions
                    .iter()
                    .position(|extension| extension.name == name)
                    .map(|index| DecodeFeature(index as u16))
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("unknown A64 decoder feature {name}"),
                        )
                    })
            })
            .collect::<io::Result<Vec<_>>>()?
    } else {
        (0..ARM64_MANIFEST.extensions.len())
            .map(|index| DecodeFeature(index as u16))
            .collect()
    };
    let features = EnabledFeatures::try_from_iter(feature_ids, &limits).expect("manifest features");
    let context =
        DecodeContext::for_manifest(&ARM64_MANIFEST, A64, features, NoDecodeState, &limits)
            .expect("A64 decode profile");
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut columns = line.splitn(3, '\t');
        let key = columns.next().expect("encoding index key");
        let names = columns.next().expect("encoding mnemonic");
        let words = columns.next().expect("encoding words");
        let mut best = (0, "", String::new(), String::new(), String::new());
        for word in words.split_ascii_whitespace() {
            let encoding = u32::from_str_radix(word, 16).expect("candidate instruction word");
            let decoded = match Farm64Decoder.decode(&encoding.to_le_bytes(), 0x1000, &context) {
                Ok(decoded) => decoded.instruction,
                Err(error) => {
                    if best.0 == 0 {
                        best = (
                            1,
                            word,
                            "decode_rejected".into(),
                            String::new(),
                            error.to_string(),
                        );
                    }
                    continue;
                }
            };
            let native = decoded.instruction();
            let printed = decoded.mnemonic_name().to_ascii_uppercase();
            let identity = arm64::decoder_extensions::Form::decode(encoding).map_or_else(
                || format!("{:?}", native.code()),
                |form| form.identity().to_string(),
            );
            let entry = sem_index(native).map(|index| &ARM64_SEMANTICS[usize::from(index.get())]);
            let matches = names
                .split(',')
                .any(|name| name == printed || entry.is_some_and(|entry| name == entry.mnemonic));
            let (rank, status, detail) = if !matches {
                (2, "different_mnemonic", String::new())
            } else if let Some(entry) = entry {
                if decoder_only {
                    best = (
                        5,
                        word,
                        "decoded_route".into(),
                        format!("{printed}/{identity}"),
                        entry.mnemonic.to_string(),
                    );
                    break;
                }
                let mut recorder = ActionRecorder::new();
                let mut state = NoState;
                let mut ctx = LiftCtx {
                    emitter: &mut recorder,
                    arch: &ARM64_MANIFEST,
                    mode: A64,
                    profile: arm64::profile_of(A64).expect("A64 lift profile"),
                    insn_va: decoded.address(),
                    next_va: decoded.next_address(),
                    image: None,
                    binary_mode: BinaryMode::Image,
                    arch_state: &mut state,
                };
                match arm64::lift_checked(&mut ctx, &decoded, entry) {
                    Ok(_) if load_barriers => (
                        5,
                        "lifted",
                        load_barrier_details(&decoded, recorder.actions()),
                    ),
                    Ok(_) if address_dependencies => (
                        5,
                        "lifted",
                        address_dependency_details(&decoded, recorder.actions()),
                    ),
                    Ok(_) => (5, "lifted", entry.mnemonic.to_string()),
                    Err(error) => (4, "lift_rejected", error.to_string()),
                }
            } else if matches!(
                printed.as_str(),
                "B" | "B.COND" | "BC" | "BC.COND" | "CBZ" | "CBNZ" | "TBZ" | "TBNZ"
            ) && matches!(
                decoded.flow_control(),
                architectura_core::FlowClass::ConditionalBranch
                    | architectura_core::FlowClass::UnconditionalBranch
            ) {
                (5, "control_flow", format!("{:?}", decoded.flow_control()))
            } else {
                (3, "missing_route", String::new())
            };
            if rank > best.0 {
                best = (
                    rank,
                    word,
                    status.into(),
                    format!("{printed}/{identity}"),
                    detail,
                );
            }
            if rank == 5 {
                break;
            }
        }
        let (_, word, status, identity, detail) = best;
        let detail = detail.replace(['\n', '\r', '\t'], " ");
        writeln!(output, "{key}\t{word}\t{status}\t{identity}\t{detail}")?;
    }
    output.flush()
}

fn address_dependency_details(
    decoded: &architectura::arm64::decode::FarmInsn,
    actions: &[architectura::record::SemanticAction],
) -> String {
    use architectura::arm64::address_dependency::AddressDependencyRules;
    use architectura::record::SemanticAction;

    let mut details = vec![format!(
        "decoded:{}",
        decoded.aarch64_non_temporal_pair_read()
    )];
    for action in actions {
        let request = match action {
            SemanticAction::Load { request, .. } | SemanticAction::LoadCond { request, .. } => {
                request
            }
            _ => continue,
        };
        details.push(format!(
            "read:{}:{}:{}",
            request.aarch64_non_temporal_pair_read,
            AddressDependencyRules::ConcurrencyModel.retains_direct_read_dependency(request),
            AddressDependencyRules::InstructionReference.retains_direct_read_dependency(request),
        ));
    }
    details.join(";")
}

fn load_barrier_details(
    decoded: &architectura::arm64::decode::FarmInsn,
    actions: &[architectura::record::SemanticAction],
) -> String {
    use architectura::record::SemanticAction;

    let mut details = vec![format!(
        "decoded:{}",
        decoded.aarch64_load_barrier_read_excluded()
    )];
    for action in actions {
        let (kind, request, failure) = match action {
            SemanticAction::AtomicRmw { event, .. }
            | SemanticAction::AtomicCmpxchg { event, .. } => {
                let descriptor = event.descriptor();
                (
                    descriptor.kind,
                    event.request(),
                    descriptor.compare_exchange_failure_ordering,
                )
            }
            SemanticAction::LoadExcl { event, .. } => (
                event.descriptor().kind,
                event.request(),
                event.descriptor().compare_exchange_failure_ordering,
            ),
            SemanticAction::Load { request, .. } => (
                architectura_core::MemoryEventKind::Read,
                request,
                architectura_core::CompareExchangeFailureOrdering::Unknown,
            ),
            SemanticAction::Fence { request } => {
                details.push(format!("fence:{:?}:{:?}", request.access, request.ordering));
                continue;
            }
            #[cfg(feature = "arm64-guest")]
            SemanticAction::IntrinsicMulti {
                execution,
                descriptor,
                ..
            } if descriptor.identity.name.as_str() == "aarch64.rcw.prepare" => {
                let request =
                    rcw_read_request(decoded.instruction().word(), *execution, descriptor);
                details.push(format!(
                    "rcw-read:{:?}:{}",
                    request.ordering, request.aarch64_load_barrier_read_excluded,
                ));
                continue;
            }
            _ => continue,
        };
        details.push(format!(
            "{kind:?}:{:?}:{}:{failure:?}",
            request.ordering, request.aarch64_load_barrier_read_excluded,
        ));
    }
    details.join(";")
}

#[cfg(feature = "arm64-guest")]
fn rcw_read_request(
    word: u32,
    execution: architectura_core::OpaqueExecutionId,
    descriptor: &architectura_core::OpaqueIntrinsic,
) -> architectura_core::MemoryAccessRequest {
    use architectura::arm64::guest::Bindings;
    use architectura::reference::aarch64_guest::{AtomicPolicy, MemoryPolicy, State};
    use architectura::reference::{
        BitVector, ChoiceEnvironment, EnvironmentError, MemoryEnvironment, OpaqueInvocation,
        RegisterEnvironment,
    };
    use architectura_core::{
        ChoiceContext, ChoiceSpec, MemoryAccessRequest, MemoryEndian, RegisterDesc,
        RegisterWritePolicy,
    };

    #[derive(Default)]
    struct ReadProbe(Option<MemoryAccessRequest>);
    impl MemoryEnvironment for ReadProbe {
        fn load_memory(
            &mut self,
            _: &BitVector,
            request: &MemoryAccessRequest,
        ) -> Result<BitVector, EnvironmentError> {
            assert!(self.0.replace(request.clone()).is_none());
            Ok(BitVector::zero(request.data_width_bits).unwrap())
        }
        fn store_memory(
            &mut self,
            _: &BitVector,
            _: &BitVector,
            _: &MemoryAccessRequest,
        ) -> Result<Option<BitVector>, EnvironmentError> {
            unreachable!("RCW prepare does not write memory")
        }
    }
    impl RegisterEnvironment for ReadProbe {
        fn read_register(&mut self, _: RegisterDesc) -> Result<BitVector, EnvironmentError> {
            unreachable!("RCW prepare uses supplied operands")
        }
        fn write_register(
            &mut self,
            _: RegisterDesc,
            _: &BitVector,
            _: RegisterWritePolicy,
        ) -> Result<Option<BitVector>, EnvironmentError> {
            unreachable!("RCW prepare does not write registers")
        }
    }
    impl ChoiceEnvironment for ReadProbe {
        fn choose(
            &mut self,
            _: ChoiceSpec,
            _: ChoiceContext,
        ) -> Result<BitVector, EnvironmentError> {
            unreachable!("RCW prepare uses the selected policy")
        }
    }

    let mut service = State::default();
    service.memory = Some(MemoryPolicy {
        endian: MemoryEndian::Little,
        enforce_sp_alignment: true,
        enforce_zt_alignment: false,
        address_mask: u64::MAX,
        mops: None,
    });
    service.atomic = Some(AtomicPolicy {
        single_agent: true,
        the: true,
        d128: true,
        lsfe: false,
        protection_enabled: false,
        write_failed_cas: false,
        rcwmask: [0; 2],
        rcwsmask: [0; 2],
    });
    let mut memory = ReadProbe::default();
    let bindings = Bindings::configured(128, 128, 0, 0, None).unwrap();
    let arguments = [
        BitVector::from_u64(u64::from(word), 32).unwrap(),
        BitVector::from_u64(0x10000, 64).unwrap(),
    ];
    let invocation = OpaqueInvocation {
        execution,
        descriptor,
        arguments: &arguments,
    };
    let outcome = service
        .invoke(&mut memory, &bindings, invocation)
        .unwrap()
        .unwrap();
    assert!(outcome.fault.is_none(), "RCW prepare fault for {word:08x}");
    memory.0.expect("RCW prepare must issue a read")
}
