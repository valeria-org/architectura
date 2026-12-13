//! Optional specializations for the static stages. Never take constants from
//! the concrete run, whose initial registers and writes describe just one path.

use std::collections::BTreeMap;

use architectura::ir::{EventSite, Function, Node};
use architectura_core::{ArchManifest, ImageReader};
use serde::Serialize;

use crate::sandbox::{parse_hex_slice, parse_u64_addr, SandboxConfig};
use crate::sequence::FragmentMeta;

/// Only the unchanged part of a mapped image can supply a static constant.
/// An explicit data initializer hides the corresponding instruction byte even
/// when it currently happens to have the same value.
pub struct MappedImage<'a> {
    base: u64,
    bytes: &'a [u8],
    overridden: Vec<bool>,
}

impl<'a> MappedImage<'a> {
    pub fn new(base: u64, bytes: &'a [u8], config: &SandboxConfig) -> Self {
        let mut overridden = vec![false; bytes.len()];
        for row in &config.memory {
            if let (Ok(address), Ok(data)) =
                (parse_u64_addr(&row.address), parse_hex_slice(&row.hex))
            {
                for i in 0..data.len() {
                    let offset = address.wrapping_add(i as u64).wrapping_sub(base);
                    if let Ok(index) = usize::try_from(offset)
                        && let Some(byte) = overridden.get_mut(index)
                    {
                        *byte = true;
                    }
                }
            }
        }
        Self {
            base,
            bytes,
            overridden,
        }
    }
}

impl ImageReader for MappedImage<'_> {
    fn read_bytes(&self, address: u64, out: &mut [u8]) -> bool {
        let Ok(start) = usize::try_from(address.wrapping_sub(self.base)) else {
            return false;
        };
        let Some(end) = start.checked_add(out.len()) else {
            return false;
        };
        if end > self.bytes.len() || self.overridden[start..end].contains(&true) {
            return false;
        }
        out.copy_from_slice(&self.bytes[start..end]);
        true
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ForwardedLoad {
    insn_index: usize,
    source: &'static str,
    bits: u16,
    value: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    address: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stack_offset: Option<String>,
}

fn index_of(
    function: &Function,
    meta: &BTreeMap<u64, FragmentMeta>,
    site: EventSite,
) -> Option<usize> {
    let source = function
        .block(site.block)?
        .fragments
        .get(site.fragment)?
        .source_address?;
    Some(meta.get(&source)?.insn_index)
}

pub fn apply(
    function: &mut Function,
    meta: &BTreeMap<u64, FragmentMeta>,
    arch: &ArchManifest,
    image: Option<&MappedImage<'_>>,
) -> (Vec<ForwardedLoad>, Option<&'static str>) {
    let mut loads = Vec::new();
    if let Some(image) = image {
        let Ok(report) = function.specialize_image_loads(image) else {
            return (loads, Some("Image forwarding skipped because the lifted function could not be specialized."));
        };
        for load in report.loads {
            if let Some(insn_index) = index_of(function, meta, load.site) {
                loads.push(ForwardedLoad {
                    insn_index,
                    source: "image",
                    address: Some(format!("{:#x}", load.address)),
                    stack_offset: None,
                    bits: (load.bytes.len() * 8) as u16,
                    value: format!("{:#x}", load.value),
                });
            }
        }
    }

    // Stack SSA keeps the entry and exit state of each block. Bound the
    // worst-case cell count before building it, even for disjoint accesses.
    let mut read = false;
    let mut written = false;
    let mut bytes = 0usize;
    for node in function
        .blocks()
        .values()
        .flat_map(|b| &b.fragments)
        .flat_map(|f| &f.nodes)
    {
        let request = match node {
            Node::Load { request, .. } => {
                read = true;
                request
            }
            Node::Store { request, .. } => {
                written = true;
                request
            }
            _ => continue,
        };
        bytes = bytes.saturating_add(usize::from(request.data_width_bits).div_ceil(8));
    }
    if !read || !written {
        return (loads, None);
    }
    if !within_stack_budget(function.blocks().len(), bytes) {
        return (loads, Some("Stack forwarding skipped because this program exceeds the browser analysis budget."));
    }
    let Ok(report) = function.forward_private_stack_loads(arch) else {
        return (
            loads,
            Some("The function does not meet the private stack forwarding requirements."),
        );
    };
    for (site, (slot, value)) in report.forwarded_loads {
        if let Some(insn_index) = index_of(function, meta, site) {
            loads.push(ForwardedLoad {
                insn_index,
                source: "stack",
                address: None,
                stack_offset: Some(slot.offset.to_string()),
                bits: slot.bits,
                value: crate::format::limbs_to_hex(value.limbs(), slot.bits),
            });
        }
    }
    (loads, None)
}

fn within_stack_budget(blocks: usize, bytes: usize) -> bool {
    blocks.saturating_mul(bytes) <= 131_072
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    #[test]
    fn large_inputs_skip_stack_analysis_before_allocating_block_states() {
        assert!(super::within_stack_budget(128, 1024));
        assert!(!super::within_stack_budget(129, 1024));
        assert!(!super::within_stack_budget(usize::MAX, 2));
    }

    fn analysis(hex: &str, map: bool, forward: bool, memory: Value) -> Value {
        let request = json!({
            "arch": "x86_64", "base": "0x401000", "hex": hex,
            "sequence": {"exit_liveness": "ignore_flags", "forward_memory": forward},
            "sandbox": {"map_code": map, "registers": {"RSP":"0x1000"}, "memory": memory}
        });
        let result: Value =
            serde_json::from_str(&crate::analyze_json(&request.to_string())).unwrap();
        assert_eq!(result["ok"], true, "{}", result["error"]);
        assert_eq!(result["execution"]["completed"], true);
        result
    }

    fn output(result: &Value, stage: usize, instruction: usize, name: &str) -> Value {
        result["sequence"]["stages"][stage]["instructions"][instruction]["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["name"] == name)
            .unwrap()
            .clone()
    }

    fn final_rax(result: &Value) -> &str {
        result["execution"]["steps"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()["registers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "RAX")
            .unwrap()["hex"]
            .as_str()
            .unwrap()
    }

    const CODE: &str = "0f b6 05 02 00 00 00 b9 44 33 22 11";

    #[test]
    fn data_dependency_survives_dead_register_write() {
        for (tail, dead) in [("", false), (" 31 c9", true)] {
            let code = format!("{CODE}{tail}");
            let run = analysis(&code, true, true, json!([]));
            assert_eq!(final_rax(&run), "0x33");
            assert_eq!(
                run["execution"]["steps"][1]["memory_events"][0]["bytes"][0]["source"],
                json!({"kind":"mapped", "insn_index":1, "offset":2})
            );
            assert_eq!(
                run["sequence"]["forwarded_loads"],
                json!([{
                    "insn_index":0, "source":"image", "address":"0x401009", "bits":8, "value":"0x33"
                }])
            );
            assert_eq!(output(&run, 3, 1, "RCX")["status"] == "eliminated", dead);
            assert!(output(&run, 1, 0, "RAX")["known_const"].is_null());
            assert_eq!(output(&run, 3, 0, "RAX")["known_const"], "0x33");
        }
        let changed = analysis(
            &format!("{} 31 c9", CODE.replace("33", "91")),
            true,
            true,
            json!([]),
        );
        assert_eq!(final_rax(&changed), "0x91");
        assert_eq!(changed["sequence"]["forwarded_loads"][0]["value"], "0x91");
    }

    #[test]
    fn mapping_and_forwarding_are_independent_and_overrides_are_dynamic_only() {
        for (mapped, forward, memory, expected) in [
            (false, true, json!([]), "0x0"),
            (true, false, json!([]), "0x33"),
            (
                true,
                true,
                json!([{"address":"0x401009","hex":"7e"}]),
                "0x7e",
            ),
            (
                true,
                true,
                json!([{"address":"0x401008","hex":"00 33"}]),
                "0x33",
            ),
        ] {
            let result = analysis(CODE, mapped, forward, memory);
            assert_eq!(final_rax(&result), expected);
            assert_eq!(result["sequence"]["forwarded_loads"], json!([]));
            assert!(output(&result, 3, 0, "RAX")["known_const"].is_null());
        }
        let disjoint = analysis(CODE, true, true, json!([{"address":"0x401008","hex":"66"}]));
        assert_eq!(disjoint["sequence"]["forwarded_loads"][0]["value"], "0x33");
    }

    #[test]
    fn one_load_can_span_two_instruction_encodings() {
        let code = "8b 05 03 00 00 00 b9 44 33 22 11 31 c9";
        let result = analysis(code, true, true, json!([]));
        assert_eq!(final_rax(&result), "0xc9311122");
        assert_eq!(output(&result, 3, 0, "RAX")["known_const"], "0xc9311122");
        let lanes = &result["execution"]["steps"][1]["memory_events"][0]["bytes"];
        for (i, (insn, offset)) in [(1, 3), (1, 4), (2, 0), (2, 1)].into_iter().enumerate() {
            assert_eq!(
                lanes[i]["source"],
                json!({"kind":"mapped", "insn_index":insn, "offset":offset})
            );
        }
        let mixed = analysis(code, true, true, json!([{"address":"0x40100b","hex":"7e"}]));
        assert_eq!(final_rax(&mixed), "0xc97e1122");
        assert_eq!(mixed["sequence"]["forwarded_loads"], json!([]));
    }

    #[test]
    fn possible_writes_prevent_static_image_specialization() {
        // A store to the mapped byte replaces its source in the data view.
        let edited = analysis(
            &format!("c6 05 09 00 00 00 7e {CODE}"),
            true,
            true,
            json!([]),
        );
        assert_eq!(final_rax(&edited), "0x7e");
        let steps = &edited["execution"]["steps"];
        assert_eq!(
            steps[1]["memory_events"][0]["bytes"][0]["old_source"]["insn_index"],
            2
        );
        assert_eq!(
            steps[2]["memory_events"][0]["bytes"][0]["source"]["step_index"],
            1
        );
        assert_eq!(edited["sequence"]["forwarded_loads"], json!([]));

        // RSP happens to be disjoint for this run. Other inputs can alias.
        let unknown = analysis(&format!("c6 04 24 7e {CODE}"), true, true, json!([]));
        assert_eq!(final_rax(&unknown), "0x33");
        assert_eq!(unknown["sequence"]["forwarded_loads"], json!([]));
    }

    #[test]
    fn each_reloaded_byte_uses_its_last_writer() {
        let code = "c7 04 24 44 33 22 11 c6 44 24 01 aa 8b 04 24";
        let result = analysis(code, false, true, json!([]));
        assert_eq!(final_rax(&result), "0x1122aa44");
        let bytes = &result["execution"]["steps"][3]["memory_events"][0]["bytes"];
        for (i, writer) in [0, 1, 0, 0].into_iter().enumerate() {
            assert_eq!(bytes[i]["source"]["insn_index"], writer);
        }
        assert_eq!(
            result["sequence"]["forwarded_loads"],
            json!([{
                "insn_index":2, "source":"stack", "stack_offset":"0", "bits":32, "value":"0x1122aa44"
            }])
        );
        assert_eq!(output(&result, 3, 2, "RAX")["known_const"], "0x1122aa44");
        let original = analysis(code, false, false, json!([]));
        assert_eq!(original["execution"], result["execution"]);
        assert_eq!(original["sequence"]["forwarded_loads"], json!([]));
        // A missing byte supplied by this concrete state is not a constant.
        let partial = analysis(
            "c6 44 24 01 aa 8b 04 24",
            false,
            true,
            json!([{"address":"0x1000","hex":"44 33 22 11"}]),
        );
        assert_eq!(final_rax(&partial), "0x1122aa44");
        assert_eq!(partial["sequence"]["forwarded_loads"], json!([]));
    }
}
