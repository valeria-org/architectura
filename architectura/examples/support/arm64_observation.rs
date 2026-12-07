//! Bounded observation scenarios for the checked A64 ordering projection.

use super::{barrier_request, lift};
use architectura::arm64::address_dependency::AddressDependencyRules;
use architectura::arm64::ordering::dependencies::{EffectPoint, Provenance};
use architectura::arm64::ordering::observation::DescriptorReadGroup;
use architectura::arm64::ordering::observation::{
    BreakBeforeMakeProjection, ObservationCandidate, ObservationEdge, ObservationEvent,
    ObservationId, ObservationKind, ObservationLocation, ObservationProjection, ObservationSearch,
    ObservationSearchResult, TranslationProjection, TranslationScopePair,
};
use architectura::arm64::ordering::{Access, Barrier, MemoryEffect, OrderingProjection};
use architectura::arm64::release_scope::{ProgramPoint, ReleaseScopes};
use architectura::record::SemanticAction;
use architectura_core::{DecodeContext, NoDecodeState, ResourceLimits};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn number(value: &Value) -> u64 {
    value.as_u64().unwrap()
}

fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn point(pe: &Value, instruction: &Value) -> ProgramPoint {
    ProgramPoint {
        pe: number(pe) as u32,
        instruction: number(instruction) as usize,
    }
}

fn input_edges(input: &Value) -> Vec<ObservationEdge> {
    array(input)
        .iter()
        .map(|edge| {
            ObservationEdge::new(
                ObservationId(number(&edge[0]) as usize),
                ObservationId(number(&edge[1]) as usize),
            )
        })
        .collect()
}

fn evaluate(decode: &DecodeContext<NoDecodeState>, input: &Value, search: bool) -> Value {
    let rows = array(&input["events"]);
    let records = rows
        .iter()
        .map(|row| row[7].as_u64().map(|word| lift(word as u32, decode)))
        .collect::<Vec<_>>();
    let mut effects = Vec::with_capacity(rows.len());
    let mut events = Vec::with_capacity(rows.len());
    for (row, record) in rows.iter().zip(&records) {
        let location = if row[4].is_null() {
            ObservationLocation::NonMemory
        } else if row[3].as_bool().unwrap() {
            ObservationLocation::AllocationTag(number(&row[4]))
        } else {
            ObservationLocation::Data(number(&row[4]))
        };
        let kind = match number(&row[2]) {
            0 => ObservationKind::ExplicitRead,
            1 => ObservationKind::ExplicitWrite,
            2 => ObservationKind::ImplicitTagRead,
            3 => ObservationKind::TranslationTableRead,
            4 => ObservationKind::HardwareUpdate,
            5 | 6 => ObservationKind::TranslationFault {
                tlb_uncacheable: number(&row[2]) == 5,
            },
            7 => ObservationKind::TranslationInvalidation,
            kind => panic!("unknown observation kind {kind}"),
        };
        let point = (!row[0].is_null()).then(|| point(&row[0], &row[1]));
        let effect = if let Some(record) = record {
            let mut requests = record.semantic_actions().filter_map(|action| match action {
                SemanticAction::Load { request, .. } => Some(Access::Read(request)),
                SemanticAction::Store { request, .. } => Some(Access::Write(request)),
                _ => None,
            });
            let access = requests.next().expect("one decoded memory access");
            assert!(requests.next().is_none());
            match access {
                Access::Read(_) => assert_eq!(kind, ObservationKind::ExplicitRead),
                Access::Write(_) => assert_eq!(kind, ObservationKind::ExplicitWrite),
                Access::ImplicitTagRead => unreachable!(),
            }
            Some(MemoryEffect {
                point: point.unwrap(),
                access,
            })
        } else {
            (kind == ObservationKind::ImplicitTagRead).then(|| MemoryEffect {
                point: point.unwrap(),
                access: Access::ImplicitTagRead,
            })
        };
        let value = number(&row[5]) as u8;
        let sca = row[6].as_u64().map(|class| class as u32);
        let event = match effect {
            Some(effect) => ObservationEvent::from_effect(effect, location, value, sca),
            None => ObservationEvent {
                point,
                location,
                kind,
                value,
                single_copy_atomic: sca,
            },
        };
        effects.push(effect);
        events.push(event);
    }

    let scope = ReleaseScopes::default();
    let projection = OrderingProjection {
        address_dependencies: AddressDependencyRules::ConcurrencyModel,
        release_scopes: &scope,
    };
    let barriers = array(&input["barriers"])
        .iter()
        .map(|row| {
            let record = lift(number(&row[2]) as u32, decode);
            Barrier::from_request(point(&row[0], &row[1]), barrier_request(&record).unwrap())
                .unwrap()
        })
        .collect::<Vec<_>>();
    let effect_point = |index: &Value| {
        let effect = number(index) as usize;
        EffectPoint {
            instruction: effects[effect].unwrap().point,
            effect,
        }
    };
    let provenance = input["provenance"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|row| {
            let read = effect_point(&row[1]);
            match number(&row[0]) {
                0 => Provenance::Address {
                    read,
                    access: effect_point(&row[2]),
                },
                1 => Provenance::Data {
                    read,
                    write: effect_point(&row[2]),
                },
                2 => Provenance::Control {
                    read,
                    branch: point(&row[2], &row[3]),
                },
                kind => panic!("unknown provenance {kind}"),
            }
        })
        .collect::<Vec<_>>();

    let mut limits = ResourceLimits::STANDARD;
    if let Some(limit) = input["expansion_limit"].as_u64() {
        limits.expansion_ops = limit;
    }
    let atomic_pairs = input_edges(&input["rmw"]);
    let hardware_required = input_edges(&input["hardware"]);
    let projection = ObservationProjection {
        effects: &effects,
        instructions: &projection,
        barriers: &barriers,
        provenance: &provenance,
    };
    let fields = input["translation"].as_object();
    let read_edges = |name| {
        fields
            .and_then(|fields| fields.get(name))
            .map(input_edges)
            .unwrap_or_default()
    };
    let fetch_barriers = input["translation"]["ifb"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|row| point(&row[0], &row[1]))
        .collect::<Vec<_>>();
    let bbm = &input["translation"]["bbm"];
    let bbm_edges = |name: &str| bbm.get(name).map(input_edges).unwrap_or_default();
    let changes = bbm_edges("changes");
    let invalidation_scope = bbm_edges("scope");
    let uncacheable = bbm["uncacheable"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|id| ObservationId(number(id) as usize))
        .collect::<Vec<_>>();
    let descriptor_read_groups = input["translation"]["descriptor_read_groups"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|id| DescriptorReadGroup {
            first: ObservationId(number(id) as usize),
        })
        .collect::<Vec<_>>();
    let translation = TranslationProjection {
        intrinsic: &read_edges("tr_ib"),
        descriptor_read_groups: &descriptor_read_groups,
        invalidation_order: &read_edges("tlbi_after"),
        low_order_aliases: &read_edges("aliases"),
        same_translation_context: &read_edges("contexts"),
        instruction_fetch_barriers: &fetch_barriers,
        ets2: input["translation"]["ets2"].as_bool().unwrap_or(false),
        ets3: input["translation"]["ets3"].as_bool().unwrap_or(false),
        break_before_make: bbm.is_object().then_some(BreakBeforeMakeProjection {
            changes: &changes,
            uncacheable: &uncacheable,
            invalidation_scope: &invalidation_scope,
        }),
    };
    if search {
        let query = ObservationSearch {
            events: &events,
            atomic_pairs: &atomic_pairs,
            hardware_required: &hardware_required,
        };
        let max_candidates = number(&input["max_candidates"]);
        let result = if fields.is_some() {
            let eligible = read_edges("eligible")
                .into_iter()
                .map(|pair| TranslationScopePair {
                    invalidation: pair.before,
                    descriptor_start: pair.after,
                })
                .collect::<Vec<_>>();
            query.find_with_translation_scope(
                &translation,
                &eligible,
                Some(&projection),
                max_candidates,
                &limits,
            )
        } else if input["projected"].as_bool() == Some(false) {
            query.find(max_candidates, &limits)
        } else {
            query.find_projected(&projection, max_candidates, &limits)
        };
        return match result {
            Ok(ObservationSearchResult::Witness(witness)) => {
                assert!(witness.graph.violation().is_none());
                let mut result = json!({
                    "checked": witness.checked_candidates,
                    "co": witness.coherence.iter().map(|id| id.0).collect::<Vec<_>>(),
                    "rf": witness.reads_from.iter().map(|edge| [edge.before.0, edge.after.0]).collect::<Vec<_>>(),
                });
                if fields.is_some() {
                    result["tlbi_after"] = json!(witness
                        .invalidation_order
                        .iter()
                        .map(|edge| [edge.before.0, edge.after.0])
                        .collect::<Vec<_>>());
                }
                result
            }
            Ok(ObservationSearchResult::Impossible { checked_candidates }) => {
                json!({"impossible": true, "checked": checked_candidates})
            }
            Err(error) => json!({"error": format!("{error:?}")}),
        };
    }
    let coherence = array(&input["co"])
        .iter()
        .map(|id| ObservationId(number(id) as usize))
        .collect::<Vec<_>>();
    let candidate = ObservationCandidate {
        events: &events,
        coherence: &coherence,
        reads_from: &input_edges(&input["rf"]),
        atomic_pairs: &atomic_pairs,
        hardware_required: &hardware_required,
    };
    let graph = if fields.is_some() {
        candidate.analyze_translated(&translation, Some(&projection), &limits)
    } else {
        candidate.analyze_projected(&projection, &limits)
    };
    let graph = match graph {
        Ok(graph) => graph,
        Err(error) => return json!({"error": format!("{error:?}")}),
    };
    let edges: Vec<_> = graph
        .edges()
        .map(|entry| {
            json!([
                entry.edge.before.0,
                entry.edge.after.0,
                format!("{:?}", entry.cause)
            ])
        })
        .collect();
    let mut ob = Vec::new();
    for first in 0..events.len() {
        for second in 0..events.len() {
            if graph.ordered_before(ObservationId(first), ObservationId(second)) {
                ob.push([first, second]);
            }
        }
    }
    let bbm = graph.break_before_make_warnings().map(|warnings| {
        warnings
            .iter()
            .map(|edge| [edge.before.0, edge.after.0])
            .collect::<Vec<_>>()
    });
    json!({"edges": edges, "ob": ob, "violation": graph.violation().map(|v| format!("{v:?}")), "bbm": bbm})
}

pub fn report(decode: &DecodeContext<NoDecodeState>, output: &mut impl Write) -> io::Result<()> {
    report_mode(decode, output, false)
}

pub fn report_search(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
) -> io::Result<()> {
    report_mode(decode, output, true)
}

fn report_mode(
    decode: &DecodeContext<NoDecodeState>,
    output: &mut impl Write,
    search: bool,
) -> io::Result<()> {
    for line in io::stdin().lock().lines() {
        let input = serde_json::from_str(&line?).unwrap();
        writeln!(output, "{}", evaluate(decode, &input, search))?;
    }
    Ok(())
}
