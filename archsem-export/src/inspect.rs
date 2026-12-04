use architectura_core::{
    display_sem_program, ArchManifest, DecodeContext, DecodeFeature, Decoder, EnabledFeatures,
    InsnView, NoDecodeState, ResourceLimits, SemEntry, SemIndex, SemProgram,
};

const DEFAULT_ADDRESS: u64 = 0x1000;

pub(crate) fn inspect_command(
    architecture: &str,
    encoded: &str,
    address: Option<&str>,
) -> Result<String, String> {
    let address = address.map_or(Ok(DEFAULT_ADDRESS), parse_address)?;
    match architecture {
        "x86" | "x86-64" | "amd64" => inspect_x86(&parse_hex_bytes(encoded)?, address),
        "arm64" | "aarch64" => inspect_arm64(parse_arm_word(encoded)?, address),
        other => Err(format!(
            "unknown architecture {other:?} (expected x86 | arm64)"
        )),
    }
}

fn all_features(manifest: &ArchManifest) -> Result<EnabledFeatures, String> {
    let features = (0..manifest.extensions.len())
        .map(|index| {
            u16::try_from(index).map(DecodeFeature).map_err(|_| {
                "manifest extension count exceeds the decode feature space".to_string()
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    EnabledFeatures::try_from_iter(features, &ResourceLimits::STANDARD)
        .map_err(|error| error.to_string())
}

fn context(
    manifest: &ArchManifest,
    mode: architectura_core::CpuMode,
) -> Result<DecodeContext<NoDecodeState>, String> {
    DecodeContext::for_manifest(
        manifest,
        mode,
        all_features(manifest)?,
        NoDecodeState,
        &ResourceLimits::STANDARD,
    )
    .map_err(|error| error.to_string())
}

fn inspect_x86(bytes: &[u8], address: u64) -> Result<String, String> {
    if bytes.is_empty() {
        return Err("x86 inspection requires at least one instruction byte".to_string());
    }
    let decoded = architectura::x86::decode::IcedX86Decoder
        .decode(
            bytes,
            address,
            &context(&architectura::x86::X86_MANIFEST, architectura::x86::LONG64)?,
        )
        .map_err(|error| error.to_string())?
        .instruction;
    let native = decoded.instruction();
    if native.len() != bytes.len() {
        return Err(format!(
            "x86 inspection expects exactly one instruction; {} trailing byte(s) remain",
            bytes.len() - native.len()
        ));
    }
    let encoding = format!("{:?}", native.code());
    let mnemonic = format!("{:?}", native.mnemonic()).to_uppercase();
    let semantic_index = architectura::x86::decode::sem_index(native);
    let profiles = profile_names(
        &architectura::x86::X86_MANIFEST,
        &architectura::x86::decode::architecture_profiles_for_code(native.code()),
    )?;
    inspect_decoded(
        "x86-64",
        address,
        bytes,
        &encoding,
        &mnemonic,
        &profiles,
        &decoded,
        semantic_index,
        architectura::x86::X86_SEMANTICS,
        architectura::x86::programs::program_for,
        architectura::x86::coverage::audited_fidelity,
    )
}

fn inspect_arm64(bytes: [u8; 4], address: u64) -> Result<String, String> {
    let decoded = architectura::arm64::decode::Farm64Decoder
        .decode(
            &bytes,
            address,
            &context(
                &architectura::arm64::ARM64_MANIFEST,
                architectura::arm64::A64,
            )?,
        )
        .map_err(|error| error.to_string())?
        .instruction;
    let native = decoded.instruction();
    let encoding = architectura::arm64::decoder_extensions::Form::decode(native.word())
        .map_or_else(
            || format!("{:?}", native.code()),
            |form| form.identity().to_string(),
        );
    let mnemonic = decoded.mnemonic_name().to_uppercase();
    let semantic_index = architectura::arm64::decode::sem_index(native);
    let profiles = profile_names(
        &architectura::arm64::ARM64_MANIFEST,
        &architectura::arm64::decode::architecture_profiles_for_instruction(native),
    )?;
    inspect_decoded(
        "aarch64",
        address,
        &bytes,
        &encoding,
        &mnemonic,
        &profiles,
        &decoded,
        semantic_index,
        architectura::arm64::ARM64_SEMANTICS,
        |name| {
            architectura::arm64::scalable::program_for(native)
                .or_else(|| architectura::arm64::programs::program_for(name))
        },
        architectura::arm64::coverage::audited_fidelity,
    )
}

#[allow(clippy::too_many_arguments)]
fn inspect_decoded(
    architecture: &str,
    address: u64,
    bytes: &[u8],
    encoding: &str,
    mnemonic: &str,
    profiles: &[&str],
    instruction: &dyn InsnView,
    semantic_index: Option<SemIndex>,
    table: &'static [SemEntry],
    program_for: impl Fn(&str) -> Option<&'static SemProgram>,
    audit: fn(&SemEntry) -> architectura_core::SemanticFidelity,
) -> Result<String, String> {
    use core::fmt::Write as _;

    let mut output = String::new();
    writeln!(output, "architecture: {architecture}").expect("String writes cannot fail");
    writeln!(output, "address: 0x{address:016x}").expect("String writes cannot fail");
    writeln!(output, "bytes: {}", format_bytes(bytes)).expect("String writes cannot fail");
    writeln!(output, "encoding: {encoding}").expect("String writes cannot fail");
    writeln!(output, "mnemonic: {mnemonic}").expect("String writes cannot fail");
    writeln!(output, "profiles: {}", profiles.join(", ")).expect("String writes cannot fail");
    writeln!(output, "operands: {}", instruction.operand_count())
        .expect("String writes cannot fail");
    writeln!(output, "dominant-width: {}", instruction.operand_width())
        .expect("String writes cannot fail");
    writeln!(output, "flow: {:?}", instruction.flow_control()).expect("String writes cannot fail");

    let Some(index) = semantic_index else {
        writeln!(output, "semantic-route: decoder-flow-or-unsupported")
            .expect("String writes cannot fail");
        return Ok(output);
    };
    let entry = table
        .get(usize::from(index.get()))
        .ok_or_else(|| format!("semantic index {} is outside the table", index.get()))?;
    let fidelity = audit(entry);
    writeln!(output, "semantic-index: {}", index.get()).expect("String writes cannot fail");
    writeln!(output, "semantic-row: {}", entry.mnemonic).expect("String writes cannot fail");
    writeln!(output, "fidelity: {fidelity:?}").expect("String writes cannot fail");

    let (provider, program) = if let Some(program) = program_for(entry.mnemonic) {
        ("architecture-program", Some(program))
    } else if let Some(program) = entry.program {
        ("entry-program", Some(program))
    } else if matches!(entry.pattern, architectura_core::Pattern::Opaque) {
        ("structured-opaque", None)
    } else {
        ("unsupported", None)
    };
    writeln!(output, "provider: {provider}").expect("String writes cannot fail");
    if let Some(program) = program {
        let identity = program.explicit_identity().unwrap_or(entry.mnemonic);
        writeln!(
            output,
            "semantic-definition: {identity}@{}",
            program.revision().get()
        )
        .expect("String writes cannot fail");
        writeln!(output, "{0}", display_sem_program(program)).expect("String writes cannot fail");
    }
    Ok(output)
}

fn profile_names<'manifest>(
    manifest: &'manifest ArchManifest,
    profiles: &[architectura_core::ArchitectureProfileId],
) -> Result<Vec<&'manifest str>, String> {
    profiles
        .iter()
        .map(|profile| {
            manifest
                .architecture_profile(*profile)
                .map(|descriptor| descriptor.name)
                .ok_or_else(|| format!("decoder returned unknown architecture profile {profile:?}"))
        })
        .collect()
}

fn parse_address(value: &str) -> Result<u64, String> {
    let value = value.strip_prefix("0x").unwrap_or(value);
    u64::from_str_radix(value, 16).map_err(|error| format!("invalid hexadecimal address: {error}"))
}

fn parse_arm_word(value: &str) -> Result<[u8; 4], String> {
    let compact = compact_hex(value);
    if compact.len() != 8 {
        return Err(format!(
            "AArch64 inspection expects one 32-bit word (8 hex digits), got {}",
            compact.len()
        ));
    }
    u32::from_str_radix(&compact, 16)
        .map(u32::to_le_bytes)
        .map_err(|error| format!("invalid AArch64 instruction word: {error}"))
}

fn parse_hex_bytes(value: &str) -> Result<Vec<u8>, String> {
    let compact = compact_hex(value);
    if !compact.len().is_multiple_of(2) {
        return Err("instruction byte text must contain complete hex byte pairs".to_string());
    }
    compact
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let pair = core::str::from_utf8(pair).expect("compact hexadecimal text is UTF-8");
            u8::from_str_radix(pair, 16)
                .map_err(|error| format!("invalid instruction byte: {error}"))
        })
        .collect()
}

fn compact_hex(value: &str) -> String {
    value
        .strip_prefix("0x")
        .unwrap_or(value)
        .chars()
        .filter(|character| !character.is_ascii_whitespace() && *character != '_')
        .collect()
}

fn format_bytes(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_inspection_selects_and_formats_the_real_program() {
        let output = inspect_command("x86", "48 01 d8", None).unwrap();
        assert!(output.contains("encoding: Add_rm64_r64"));
        assert!(output.contains("mnemonic: ADD"));
        assert!(output.contains("profiles: x86-64.baseline"));
        assert!(output.contains("semantic-row: ADD"));
        assert!(output.contains("provider: architecture-program"));
        assert!(output.contains("semantic-definition: ADD@0"));
        assert!(output.contains("program"));
    }

    #[test]
    fn arm64_word_input_uses_architectural_hex_order() {
        let output = inspect_command("arm64", "0xd2800020", Some("2000")).unwrap();
        assert!(output.contains("address: 0x0000000000002000"));
        assert!(output.contains("bytes: 20 00 80 d2"));
        assert!(output.contains("mnemonic: MOV"));
        assert!(output.contains("profiles: aarch64.base"));
        assert!(output.contains("semantic-row: MOV"));
    }

    #[test]
    fn malformed_inputs_fail_without_decoder_mutation() {
        assert!(inspect_command("x86", "9", None).is_err());
        assert!(inspect_command("x86", "90 90", None).is_err());
        assert!(inspect_command("arm64", "d28000", None).is_err());
        assert!(inspect_command("mips", "00", None).is_err());
    }
}
