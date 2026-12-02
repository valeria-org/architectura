//! Load a compact JSON snapshot produced by the offline importer and drive a
//! handful of real x86-64 queries against every microarchitecture that has an
//! applicable record. Intended for local smoke testing against a full
//! `archsem-uops-info/local-output/*.json` file; not a redistribution target.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use architectura::x86::decode::IcedInsn;
use architectura::x86::form::resolve_iced_form;
use architectura::x86::performance::{
    performance_candidates_for_form_in, performance_for_instruction_in, x86_microarchitecture_id,
    X86Microarchitecture, X86PerformanceDatabase, X86PerformanceQueryResult,
    X86UnknownMeasurementReason,
};
use architectura_core::{CostBound, CyclesPerInstruction, InstructionPerformance, Rational};
use archsem_uops_info::load_x86_performance_database_from_path;
use iced_x86::{Decoder, DecoderOptions};

fn main() -> ExitCode {
    let mut arguments = env::args().skip(1);
    let path = match arguments.next() {
        Some(path) => PathBuf::from(path),
        None => {
            eprintln!(
                "usage: query_smoke PATH_TO_COMPACT_JSON [micro1 micro2 ...]\n\n\
                 Runs a fixed set of decoded instructions against the compact JSON\n\
                 snapshot produced by `archsem-uops-info` and prints latency /\n\
                 throughput / uop counts per microarchitecture."
            );
            return ExitCode::from(2);
        }
    };
    let explicit_targets: Vec<String> = arguments.collect();

    let load = match load_x86_performance_database_from_path(&path) {
        Ok(load) => load,
        Err(error) => {
            eprintln!("could not load compact JSON {}: {error}", path.display());
            return ExitCode::FAILURE;
        }
    };
    println!(
        "loaded {} performance records ({} rows intentionally skipped)",
        load.database.instructions.len(),
        load.skipped_records.len(),
    );

    let targets = if explicit_targets.is_empty() {
        infer_microarchitectures(&load.database)
    } else {
        explicit_targets
    };
    if targets.is_empty() {
        eprintln!("no known microarchitectures indexed in this snapshot");
        return ExitCode::FAILURE;
    }
    println!("querying microarchitectures: {}", targets.join(", "));

    let cases: &[(&str, &[u8])] = &[
        ("ADD RAX, RBX", &[0x48, 0x01, 0xd8]),
        ("SUB RAX, RBX", &[0x48, 0x29, 0xd8]),
        ("XOR RAX, RAX", &[0x48, 0x31, 0xc0]),
        ("AND RAX, RBX", &[0x48, 0x21, 0xd8]),
        ("OR RAX, RBX", &[0x48, 0x09, 0xd8]),
        ("CMP RAX, RBX", &[0x48, 0x39, 0xd8]),
        ("TEST RAX, RBX", &[0x48, 0x85, 0xd8]),
        ("MOV RAX, RBX", &[0x48, 0x89, 0xd8]),
        ("IMUL RAX, RBX", &[0x48, 0x0f, 0xaf, 0xc3]),
        ("ADD RAX, [RBX]", &[0x48, 0x03, 0x03]),
    ];

    for (asm, bytes) in cases {
        let insn = match decode(bytes) {
            Some(insn) => insn,
            None => {
                println!("\n== {asm} == (decode failed)");
                continue;
            }
        };
        println!("\n== {asm} == ({})", hex(bytes));
        for target in &targets {
            let microarchitecture = X86Microarchitecture::new(target.as_str());
            match performance_for_instruction_in(&load.database, &microarchitecture, &insn) {
                X86PerformanceQueryResult::Available { measurement, .. } => {
                    let latency = latency_summary(measurement);
                    let throughput = throughput_summary(measurement);
                    let uops = uop_summary(measurement);
                    println!("  {target:<5} lat {latency}  thr {throughput}  uops {uops}");
                }
                X86PerformanceQueryResult::UnknownMeasurement { reason, .. } => {
                    println!(
                        "  {target:<5} (no applicable record: {})",
                        unknown_reason(reason),
                    );
                }
                X86PerformanceQueryResult::AmbiguousMeasurement { measurements, .. } => {
                    println!(
                        "  {target:<5} (ambiguous: {} candidates)",
                        measurements.len()
                    );
                }
                X86PerformanceQueryResult::UnknownForm { reason, .. } => {
                    println!("  {target:<5} (unknown form: {reason:?})");
                }
            }
        }
        // Also demonstrate the pre-register-allocation candidates surface for
        // the first case per instruction.
        let form = match resolve_iced_form(&insn) {
            Ok(resolved) => resolved.id,
            Err(_) => continue,
        };
        let microarchitecture = X86Microarchitecture::new(targets[0].as_str());
        let candidates =
            performance_candidates_for_form_in(&load.database, &microarchitecture, form);
        println!(
            "  ({}, form-only candidates: {})",
            targets[0],
            candidates.measurements.len()
        );
    }

    ExitCode::SUCCESS
}

fn decode(bytes: &[u8]) -> Option<IcedInsn> {
    let mut decoder = Decoder::new(64, bytes, DecoderOptions::NONE);
    let native = decoder.decode();
    IcedInsn::try_from(native).ok()
}

fn hex(bytes: &[u8]) -> String {
    let mut result = String::with_capacity(bytes.len() * 3);
    for (index, byte) in bytes.iter().enumerate() {
        if index > 0 {
            result.push(' ');
        }
        result.push_str(&format!("{byte:02x}"));
    }
    result
}

fn infer_microarchitectures(database: &X86PerformanceDatabase) -> Vec<String> {
    const CANDIDATES: &[&str] = &[
        "CON", "WOL", "NHM", "WSM", "SNB", "IVB", "HSW", "BDW", "SKL", "SKX", "KBL", "CFL", "CNL",
        "ICL", "TGL", "RKL", "EMR", "CLX", "BNL", "GLM", "GLP", "AMT", "TRM", "ZEN2", "ZEN3",
        "ZEN4", "ZEN5",
    ];
    let mut names = Vec::new();
    for name in CANDIDATES {
        let identity = x86_microarchitecture_id(name);
        if database
            .instructions
            .iter()
            .any(|record| record.microarchitecture == identity)
        {
            names.push((*name).to_string());
        }
    }
    names
}

fn latency_summary(measurement: &InstructionPerformance) -> String {
    if measurement.latency_edges.is_empty() {
        return "-".to_string();
    }
    let mut summaries: Vec<String> = measurement
        .latency_edges
        .iter()
        .filter_map(|edge| match &edge.cycles {
            CostBound::Exact(cycles) => Some(format_rational(cycles.0)),
            CostBound::UpperBound(cycles) => Some(format!("<={}", format_rational(cycles.0))),
            CostBound::LowerBound(cycles) => Some(format!(">={}", format_rational(cycles.0))),
            CostBound::Range { lower, upper } => Some(format!(
                "{}..{}",
                format_rational(lower.0),
                format_rational(upper.0)
            )),
            CostBound::Unknown => None,
            _ => None,
        })
        .collect();
    summaries.sort();
    summaries.dedup();
    if summaries.is_empty() {
        "-".to_string()
    } else {
        summaries.join("/")
    }
}

fn throughput_summary(measurement: &InstructionPerformance) -> String {
    let loop_ = format_cpi(&measurement.throughput.measured_loop);
    let unrolled = format_cpi(&measurement.throughput.measured_unrolled);
    let ports = format_cpi(&measurement.throughput.port_derived);
    format!("loop={loop_} unrolled={unrolled} ports={ports}")
}

fn format_cpi(bound: &CostBound<CyclesPerInstruction>) -> String {
    match bound {
        CostBound::Exact(value) => format_rational(value.0),
        CostBound::UpperBound(value) => format!("<={}", format_rational(value.0)),
        CostBound::LowerBound(value) => format!(">={}", format_rational(value.0)),
        CostBound::Range { lower, upper } => {
            format!("{}..{}", format_rational(lower.0), format_rational(upper.0))
        }
        CostBound::Unknown => "?".to_string(),
        _ => "?".to_string(),
    }
}

fn uop_summary(measurement: &InstructionPerformance) -> String {
    let counts = &measurement.pipeline_uops;
    format!(
        "retire={} exec={} mite={} ms={}",
        format_bound(&counts.retire_slots),
        format_bound(&counts.backend_executed),
        format_bound(&counts.legacy_decode_mite),
        format_bound(&counts.microcode_sequencer),
    )
}

fn format_bound(bound: &CostBound<Rational>) -> String {
    match bound {
        CostBound::Exact(value) => format_rational(*value),
        CostBound::UpperBound(value) => format!("<={}", format_rational(*value)),
        CostBound::LowerBound(value) => format!(">={}", format_rational(*value)),
        CostBound::Range { lower, upper } => {
            format!("{}..{}", format_rational(*lower), format_rational(*upper))
        }
        CostBound::Unknown => "?".to_string(),
        _ => "?".to_string(),
    }
}

fn format_rational(value: Rational) -> String {
    if value.denominator() == 1 {
        format!("{}", value.numerator())
    } else {
        format!("{}/{}", value.numerator(), value.denominator())
    }
}

fn unknown_reason(reason: X86UnknownMeasurementReason) -> &'static str {
    match reason {
        X86UnknownMeasurementReason::NoRecordsForForm => "no records for form",
        X86UnknownMeasurementReason::NoApplicableScenario => "no applicable scenario",
        _ => "unknown reason",
    }
}
