//! Stable Architectura-owned identities for decoded x86 machine forms.
//!
//! iced's [`Code`] discriminants are generated decoder implementation details.
//! They are useful for dense in-process dispatch, but must not become durable
//! Architectura identities. This module instead hashes a versioned canonical
//! key containing the symbolic iced `Code` spelling and the concrete execution
//! mode. Register-vs-memory realization and other operand/addressing details are
//! deliberately left to the performance scenario layer.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use architectura_core::{Architecture, InstructionFormId};
use iced_x86::{Code, CodeSize, EncodingKind};

use crate::x86::decode::IcedInsn;

/// Versioned namespace of the x86 form-key and local-id scheme.
///
/// Changing the spelling or component order changes durable identities and
/// therefore requires a new namespace version rather than an in-place edit.
pub const X86_FORM_KEY_NAMESPACE: &str = "architectura.x86.form.v1";

/// iced catalog version against which the initial key sentinels were reviewed.
///
/// This is provenance and an upgrade-review guard, not part of the stable ID.
/// New iced releases may append forms without renumbering any existing ID.
pub const ICED_X86_FORM_CATALOG_VERSION: &str = "1.21.0";

/// Reviewed iced 1.21.0 machine-form universe at the v1 identity boundary.
pub const ICED_X86_V1_FORM_COUNT: usize = 13_028;
/// FNV-1a digest over every canonical v1 key in iced declaration/mode order,
/// with a `0xFF` byte between keys.
pub const ICED_X86_V1_FORM_CATALOG_FINGERPRINT: u64 = 0x8602_9610_d141_f896;

const FNV1A64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Concrete x86 execution mode participating in form identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum X86ExecutionMode {
    Mode16,
    Mode32,
    Mode64,
}

impl X86ExecutionMode {
    pub const ALL: [Self; 3] = [Self::Mode16, Self::Mode32, Self::Mode64];

    /// Execution-mode width in bits.
    pub const fn bits(self) -> u16 {
        match self {
            Self::Mode16 => 16,
            Self::Mode32 => 32,
            Self::Mode64 => 64,
        }
    }

    fn is_supported_by(self, code: Code) -> bool {
        let opcode = code.op_code();
        match self {
            Self::Mode16 => opcode.mode16(),
            Self::Mode32 => opcode.mode32(),
            Self::Mode64 => opcode.mode64(),
        }
    }

    fn from_code_size(code_size: CodeSize) -> Option<Self> {
        match code_size {
            CodeSize::Code16 => Some(Self::Mode16),
            CodeSize::Code32 => Some(Self::Mode32),
            CodeSize::Code64 => Some(Self::Mode64),
            CodeSize::Unknown => None,
        }
    }
}

impl fmt::Display for X86ExecutionMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.bits())
    }
}

/// Architecture-owned encoding-family vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum X86EncodingFamily {
    Legacy,
    Vex,
    Evex,
    Xop,
    D3Now,
    Mvex,
}

impl X86EncodingFamily {
    /// Canonical architecture-owned scenario spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Vex => "vex",
            Self::Evex => "evex",
            Self::Xop => "xop",
            Self::D3Now => "3dnow",
            Self::Mvex => "mvex",
        }
    }
}

/// Stable x86 instruction-form identity.
///
/// The wrapped local value is a namespaced FNV-1a digest, never an iced enum
/// discriminant. The architecture component matches the x86 manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct X86FormId(InstructionFormId);

impl X86FormId {
    const fn from_local(local: u64) -> Self {
        Self(InstructionFormId::new(Architecture::AMD64, local))
    }

    pub const fn architecture(self) -> Architecture {
        self.0.architecture()
    }

    pub const fn local(self) -> u64 {
        self.0.local()
    }

    pub const fn instruction_form_id(self) -> InstructionFormId {
        self.0
    }
}

impl From<X86FormId> for InstructionFormId {
    fn from(value: X86FormId) -> Self {
        value.instruction_form_id()
    }
}

/// Canonical, architecture-owned string key from which [`X86FormId`] is made.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct X86FormKey(String);

impl X86FormKey {
    fn new(iced_symbolic_code: &str, mode: X86ExecutionMode) -> Self {
        Self(format!(
            "{X86_FORM_KEY_NAMESPACE}/{mode}/{iced_symbolic_code}"
        ))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn into_string(self) -> String {
        self.0
    }
}

impl fmt::Display for X86FormKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl AsRef<str> for X86FormKey {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// One resolved exact `Code` × execution-mode form.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResolvedX86Form {
    pub id: X86FormId,
    pub key: X86FormKey,
    /// Exact iced `Code` debug spelling retained only as decoder provenance and
    /// for validated importer crosswalks. It is not the serialized identity.
    pub iced_symbolic_code: String,
    pub encoding_family: X86EncodingFamily,
    pub mode: X86ExecutionMode,
}

/// Failure to resolve or validate an x86 form identity.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum X86FormResolutionError {
    InvalidInstructionCode {
        iced_symbolic_code: String,
    },
    UnknownExecutionMode {
        iced_symbolic_code: String,
    },
    UnsupportedExecutionMode {
        iced_symbolic_code: String,
        mode: X86ExecutionMode,
    },
    UnknownIcedSymbolicCode {
        iced_symbolic_code: String,
    },
    UnsupportedEncodingFamily {
        iced_symbolic_code: String,
        family: String,
    },
    StableIdCollision {
        local: u64,
        first_key: String,
        second_key: String,
    },
    CatalogVersionMismatch {
        expected_count: usize,
        found_count: usize,
        expected_fingerprint: u64,
        found_fingerprint: u64,
    },
}

impl fmt::Display for X86FormResolutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInstructionCode { iced_symbolic_code } => write!(
                formatter,
                "iced Code {iced_symbolic_code:?} is not a machine instruction"
            ),
            Self::UnknownExecutionMode { iced_symbolic_code } => write!(
                formatter,
                "iced instruction {iced_symbolic_code} has no checked execution mode"
            ),
            Self::UnsupportedExecutionMode {
                iced_symbolic_code,
                mode,
            } => write!(
                formatter,
                "iced instruction {iced_symbolic_code} is not admitted in {mode}-bit mode"
            ),
            Self::UnknownIcedSymbolicCode { iced_symbolic_code } => write!(
                formatter,
                "{iced_symbolic_code:?} is not an exact iced Code spelling"
            ),
            Self::UnsupportedEncodingFamily {
                iced_symbolic_code,
                family,
            } => write!(
                formatter,
                "iced instruction {iced_symbolic_code} uses unsupported encoding family {family}"
            ),
            Self::StableIdCollision {
                local,
                first_key,
                second_key,
            } => write!(
                formatter,
                "x86 form keys {first_key:?} and {second_key:?} collide at stable local id {local:#018x}"
            ),
            Self::CatalogVersionMismatch {
                expected_count,
                found_count,
                expected_fingerprint,
                found_fingerprint,
            } => write!(
                formatter,
                "iced {ICED_X86_FORM_CATALOG_VERSION} x86 form catalog guard mismatch: expected {expected_count} keys / {expected_fingerprint:#018x}, found {found_count} keys / {found_fingerprint:#018x}; review aliases and bump the form namespace before exposing changed IDs"
            ),
        }
    }
}

impl std::error::Error for X86FormResolutionError {}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV1A64_OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(FNV1A64_PRIME)
    })
}

fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(FNV1A64_PRIME);
    }
    hash
}

fn catalog_fingerprint(catalog: &[ResolvedX86Form]) -> u64 {
    catalog.iter().fold(FNV1A64_OFFSET_BASIS, |hash, form| {
        let hash = fnv1a64_update(hash, form.key.as_str().as_bytes());
        fnv1a64_update(hash, &[0xff])
    })
}

fn encoding_family(
    code: Code,
    iced_symbolic_code: &str,
) -> Result<X86EncodingFamily, X86FormResolutionError> {
    Ok(match code.encoding() {
        EncodingKind::Legacy => X86EncodingFamily::Legacy,
        EncodingKind::VEX => X86EncodingFamily::Vex,
        EncodingKind::EVEX => X86EncodingFamily::Evex,
        EncodingKind::XOP => X86EncodingFamily::Xop,
        EncodingKind::D3NOW => X86EncodingFamily::D3Now,
        EncodingKind::MVEX => X86EncodingFamily::Mvex,
        family => {
            return Err(X86FormResolutionError::UnsupportedEncodingFamily {
                iced_symbolic_code: iced_symbolic_code.to_string(),
                family: format!("{family:?}"),
            })
        }
    })
}

fn resolve_code(
    code: Code,
    mode: X86ExecutionMode,
) -> Result<ResolvedX86Form, X86FormResolutionError> {
    let iced_symbolic_code = format!("{code:?}");
    if !code.op_code().is_instruction() {
        return Err(X86FormResolutionError::InvalidInstructionCode { iced_symbolic_code });
    }
    if !mode.is_supported_by(code) {
        return Err(X86FormResolutionError::UnsupportedExecutionMode {
            iced_symbolic_code,
            mode,
        });
    }
    let encoding_family = encoding_family(code, &iced_symbolic_code)?;
    let key = X86FormKey::new(&iced_symbolic_code, mode);
    let id = X86FormId::from_local(fnv1a64(key.as_str().as_bytes()));
    Ok(ResolvedX86Form {
        id,
        key,
        iced_symbolic_code,
        encoding_family,
        mode,
    })
}

fn build_catalog() -> Result<Vec<ResolvedX86Form>, X86FormResolutionError> {
    let mut ids = BTreeMap::<u64, String>::new();
    let mut catalog = Vec::new();
    for code in Code::values().filter(|code| code.op_code().is_instruction()) {
        for mode in X86ExecutionMode::ALL {
            if !mode.is_supported_by(code) {
                continue;
            }
            let resolved = resolve_code(code, mode)?;
            if let Some(first_key) = ids.insert(resolved.id.local(), resolved.key.to_string()) {
                return Err(X86FormResolutionError::StableIdCollision {
                    local: resolved.id.local(),
                    first_key,
                    second_key: resolved.key.to_string(),
                });
            }
            catalog.push(resolved);
        }
    }
    let found_count = catalog.len();
    let found_fingerprint = catalog_fingerprint(&catalog);
    if found_count != ICED_X86_V1_FORM_COUNT
        || found_fingerprint != ICED_X86_V1_FORM_CATALOG_FINGERPRINT
    {
        return Err(X86FormResolutionError::CatalogVersionMismatch {
            expected_count: ICED_X86_V1_FORM_COUNT,
            found_count,
            expected_fingerprint: ICED_X86_V1_FORM_CATALOG_FINGERPRINT,
            found_fingerprint,
        });
    }
    Ok(catalog)
}

/// Exhaustive, deterministic `Code` × admitted execution-mode catalog.
///
/// The catalog is built once and rejects any stable-ID collision before it is
/// exposed. Iced's invalid sentinel and data-declaration pseudo-instructions
/// are not machine forms and are therefore excluded.
pub fn x86_form_catalog() -> Result<&'static [ResolvedX86Form], X86FormResolutionError> {
    static CATALOG: OnceLock<Result<Vec<ResolvedX86Form>, X86FormResolutionError>> =
        OnceLock::new();
    match CATALOG.get_or_init(build_catalog) {
        Ok(catalog) => Ok(catalog.as_slice()),
        Err(error) => Err(error.clone()),
    }
}

/// Resolve a checked decoded instruction through its retained native iced form.
pub fn resolve_iced_form(insn: &IcedInsn) -> Result<ResolvedX86Form, X86FormResolutionError> {
    let native = insn.instruction();
    let iced_symbolic_code = format!("{:?}", native.code());
    if native.is_invalid() || !native.code().op_code().is_instruction() {
        return Err(X86FormResolutionError::InvalidInstructionCode { iced_symbolic_code });
    }
    let mode = X86ExecutionMode::from_code_size(native.code_size()).ok_or_else(|| {
        X86FormResolutionError::UnknownExecutionMode {
            iced_symbolic_code: iced_symbolic_code.clone(),
        }
    })?;

    // Force the exhaustive collision audit before exposing any individual ID.
    x86_form_catalog()?;
    resolve_code(native.code(), mode)
}

/// Resolve an importer key by exact iced `Code` spelling and execution mode.
///
/// This deliberately performs no mnemonic join, case folding, substring
/// matching, or other fuzzy recovery. Unknown and mode-incompatible keys stay
/// explicit coverage gaps.
pub fn resolve_iced_symbolic_form(
    iced_symbolic_code: &str,
    mode: X86ExecutionMode,
) -> Result<ResolvedX86Form, X86FormResolutionError> {
    let catalog = x86_form_catalog()?;
    if let Some(resolved) = catalog
        .iter()
        .find(|resolved| resolved.iced_symbolic_code == iced_symbolic_code && resolved.mode == mode)
    {
        return Ok(resolved.clone());
    }

    let code = Code::values()
        .find(|code| format!("{code:?}") == iced_symbolic_code)
        .ok_or_else(|| X86FormResolutionError::UnknownIcedSymbolicCode {
            iced_symbolic_code: iced_symbolic_code.to_string(),
        })?;
    resolve_code(code, mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, Instruction};

    fn decode(bytes: &[u8], bitness: u32) -> IcedInsn {
        let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
        IcedInsn::try_from(decoder.decode()).expect("valid checked iced instruction")
    }

    #[test]
    fn stable_ids_are_not_iced_discriminants_and_sentinels_are_fixed() {
        let add64 = resolve_iced_symbolic_form("Add_rm64_r64", X86ExecutionMode::Mode64)
            .expect("reviewed ADD form");
        assert_ne!(add64.id.local(), Code::Add_rm64_r64 as u64);
        assert_eq!(
            add64.key.as_str(),
            "architectura.x86.form.v1/64/Add_rm64_r64"
        );
        assert_eq!(add64.id.architecture(), Architecture::AMD64);

        let add32_in_16 = resolve_iced_symbolic_form("Add_rm32_r32", X86ExecutionMode::Mode16)
            .expect("32-bit operand form is admitted in 16-bit mode");
        let add32_in_64 = resolve_iced_symbolic_form("Add_rm32_r32", X86ExecutionMode::Mode64)
            .expect("32-bit operand form is admitted in 64-bit mode");
        assert_ne!(add32_in_16.id, add32_in_64.id);

        // These values freeze the v1 namespace, byte spelling, component order,
        // and FNV-1a constants. Update only by introducing a new namespace.
        assert_eq!(add64.id.local(), 0xd0c2_3eae_9940_161d);
        assert_eq!(add32_in_16.id.local(), 0x8353_fc2c_d49b_77da);
        assert_eq!(add32_in_64.id.local(), 0x719a_115f_1e3e_f499);
    }

    #[test]
    fn exact_symbolic_lookup_rejects_fuzzy_invalid_and_wrong_mode_keys() {
        assert!(matches!(
            resolve_iced_symbolic_form("ADD_RM64_R64", X86ExecutionMode::Mode64),
            Err(X86FormResolutionError::UnknownIcedSymbolicCode { .. })
        ));
        assert!(matches!(
            resolve_iced_symbolic_form("INVALID", X86ExecutionMode::Mode64),
            Err(X86FormResolutionError::InvalidInstructionCode { .. })
        ));
        assert!(matches!(
            resolve_iced_symbolic_form("Add_rm64_r64", X86ExecutionMode::Mode32),
            Err(X86FormResolutionError::UnsupportedExecutionMode { .. })
        ));
    }

    #[test]
    fn checked_instruction_resolution_uses_native_code_and_mode() {
        let add = decode(&[0x48, 0x01, 0xd8], 64);
        let resolved = resolve_iced_form(&add).expect("checked ADD form");
        assert_eq!(resolved.iced_symbolic_code, "Add_rm64_r64");
        assert_eq!(resolved.mode, X86ExecutionMode::Mode64);
        assert_eq!(resolved.encoding_family, X86EncodingFamily::Legacy);

        let mut unknown_mode: Instruction = add.into_instruction();
        unknown_mode.set_code_size(CodeSize::Unknown);
        let checked = IcedInsn::try_from(unknown_mode).expect("operands remain checked");
        assert!(matches!(
            resolve_iced_form(&checked),
            Err(X86FormResolutionError::UnknownExecutionMode { .. })
        ));
    }

    #[test]
    fn exhaustive_catalog_is_collision_free_and_covers_every_machine_code_mode() {
        let catalog = x86_form_catalog().expect("collision-free x86 form catalog");
        let expected = Code::values()
            .filter(|code| code.op_code().is_instruction())
            .map(|code| {
                X86ExecutionMode::ALL
                    .into_iter()
                    .filter(|mode| mode.is_supported_by(code))
                    .count()
            })
            .sum::<usize>();
        assert_eq!(catalog.len(), expected);

        let mut ids = BTreeMap::new();
        for resolved in catalog {
            assert_eq!(resolved.id.architecture(), Architecture::AMD64);
            assert_eq!(
                resolved.id.local(),
                fnv1a64(resolved.key.as_str().as_bytes())
            );
            assert!(ids
                .insert(resolved.id.local(), resolved.key.as_str())
                .is_none());
        }
    }

    /// Decoder identities whose `.asem` forms are deliberately admitted in
    /// fewer modes than the decoder decodes them in, as `(identity, omitted
    /// modes, reason)`. Anything not listed must match the decoder. Currently
    /// none: each declared identity's forms cover every mode it decodes in.
    const FORM_MODES_NARROWER_THAN_DECODER: &[(&str, &[u16], &str)] = &[];

    /// `(form name, decoder identity, modes)` of every `form` declared by a
    /// compiled `.asem` module, read from the generated `FORM_CATALOG`s.
    ///
    /// The generated modules are private to `programs.rs` and there is no
    /// aggregate catalog, so this reads the build script's `$OUT_DIR/x86`
    /// output, the exact sources `programs.rs` includes. Reading the directory
    /// means a new `.asem` unit is covered without registering it here. The
    /// parse tolerates any whitespace layout of the printed struct literals.
    fn declared_asem_forms() -> Vec<(String, String, Vec<u16>)> {
        /// The text right after `name:` inside one `FormDescriptorRef { .. }`.
        fn field<'a>(block: &'a str, name: &str) -> &'a str {
            let mut rest = block;
            loop {
                let at = rest
                    .find(name)
                    .unwrap_or_else(|| panic!("FormDescriptorRef without `{name}`"));
                let preceded_by_ident = rest[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
                let after = rest[at + name.len()..].trim_start();
                if !preceded_by_ident && let Some(value) = after.strip_prefix(':') {
                    return value.trim_start();
                }
                rest = &rest[at + name.len()..];
            }
        }
        fn string_field(block: &str, name: &str) -> String {
            let value = field(block, name)
                .strip_prefix('"')
                .unwrap_or_else(|| panic!("`{name}` is not a string literal"));
            value[..value.find('"').expect("string literal ends")].to_owned()
        }
        let directory = std::path::Path::new(env!("OUT_DIR")).join("x86");
        let mut forms = Vec::new();
        for entry in std::fs::read_dir(&directory).expect("read generated modules") {
            let path = entry.expect("generated module entry").path();
            if !path.to_string_lossy().ends_with("_programs.rs") {
                continue;
            }
            let source = std::fs::read_to_string(&path).expect("read generated module");
            for block in source.split("FormDescriptorRef {").skip(1) {
                let block = &block[..block.find('}').expect("struct literal ends")];
                let modes = field(block, "modes")
                    .strip_prefix('&')
                    .map(str::trim_start)
                    .and_then(|rest| rest.strip_prefix('['))
                    .expect("`modes` is a slice literal");
                let modes = modes[..modes.find(']').expect("slice literal ends")]
                    .split(',')
                    .map(str::trim)
                    .filter(|mode| !mode.is_empty())
                    .map(|mode| mode.parse().expect("numeric form mode"))
                    .collect();
                forms.push((
                    string_field(block, "name"),
                    string_field(block, "decoder"),
                    modes,
                ));
            }
        }
        forms
    }

    /// Every `.asem` form names a catalog encoding (`decoder "..."`) and declares the
    /// execution modes it is admitted in. Across all forms of one decoder
    /// identity, those modes must be exactly the modes the decoder admits the
    /// encoding in. The catalog includes iced codes and supplemental encodings. A
    /// form claiming a mode the decoder rejects describes an encoding that does
    /// not exist; one omitting a mode the decoder admits leaves a decoded
    /// instruction without a form unless the omission is listed above.
    #[test]
    fn asem_form_modes_match_decoder_admission() {
        let catalog: BTreeMap<_, _> = crate::x86::decode::decoder_catalog()
            .into_iter()
            .map(|entry| {
                (
                    entry.encoding,
                    [(16, entry.mode16), (32, entry.mode32), (64, entry.mode64)],
                )
            })
            .collect();
        let mut declared: BTreeMap<String, (Vec<u16>, Vec<String>)> = BTreeMap::new();
        let mut failures = Vec::new();
        let forms = declared_asem_forms();
        assert!(forms.len() > 1000, "found only {} forms", forms.len());
        for (name, decoder, modes) in forms {
            if !catalog.contains_key(&decoder) {
                failures.push(format!(
                    "{name}: decoder {decoder:?} is absent from the catalog"
                ));
                continue;
            }
            let (union, names) = declared.entry(decoder).or_default();
            union.extend(modes);
            union.sort_unstable();
            union.dedup();
            names.push(name);
        }
        let mut used_exceptions = Vec::new();
        for (decoder, (modes, names)) in &declared {
            let admitted: Vec<u16> = catalog[decoder]
                .into_iter()
                .filter_map(|(bits, admitted)| admitted.then_some(bits))
                .collect();
            let extra: Vec<u16> = modes
                .iter()
                .copied()
                .filter(|m| !admitted.contains(m))
                .collect();
            let missing: Vec<u16> = admitted
                .iter()
                .copied()
                .filter(|m| !modes.contains(m))
                .collect();
            if !extra.is_empty() {
                failures.push(format!(
                    "{decoder} ({names:?}): forms claim modes {extra:?} the decoder rejects"
                ));
            }
            if missing.is_empty() {
                continue;
            }
            match FORM_MODES_NARROWER_THAN_DECODER
                .iter()
                .find(|(listed, _, _)| listed == decoder)
            {
                Some((_, omitted, _)) if *omitted == missing.as_slice() => {
                    used_exceptions.push(decoder.as_str());
                }
                _ => failures.push(format!(
                    "{decoder} ({names:?}): forms omit decoder-admitted modes {missing:?}"
                )),
            }
        }
        for (decoder, _, _) in FORM_MODES_NARROWER_THAN_DECODER {
            if !used_exceptions.contains(decoder) {
                failures.push(format!("stale form-mode exception {decoder}"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// Decoder identities that resolve to an admitted program-backed semantic
    /// row but deliberately have no `.asem` form, as `(identity, reason)`.
    /// Anything not listed must be named by at least one `form`.
    const PROGRAM_BACKED_WITHOUT_FORM: &[(&str, &str)] = &[];

    /// Every decoder identity that lifts through an `.asem` program is named by
    /// at least one `form`. An identity qualifies when the decoder admits it in
    /// some mode, nothing refuses it (`unmodelled_encoding_reason`), and its
    /// semantic row (`sem_index_for_code`) resolves a program — the same
    /// the coverage export validates decoder contracts against.
    #[test]
    fn every_program_backed_decoder_identity_has_an_asem_form() {
        let named: std::collections::BTreeSet<String> = declared_asem_forms()
            .into_iter()
            .map(|(_, decoder, _)| decoder)
            .collect();
        let mut missing = Vec::new();
        let mut used_exceptions = Vec::new();
        for code in Code::values() {
            if !code.op_code().is_instruction()
                || ![16, 32, 64]
                    .into_iter()
                    .any(|bits| crate::x86::decode::code_admitted_in_mode(code, bits))
                || crate::x86::decode::unmodelled_encoding_reason(code).is_some()
            {
                continue;
            }
            let Some(index) = crate::x86::decode::sem_index_for_code(code) else {
                continue;
            };
            let entry = &crate::x86::table::X86_SEMANTICS[usize::from(index.get())];
            let program_backed = crate::x86::programs::program_for(entry.mnemonic)
                .or(entry.program)
                .is_some();
            if !program_backed {
                continue;
            }
            let identity = format!("{code:?}");
            if named.contains(&identity) {
                continue;
            }
            if PROGRAM_BACKED_WITHOUT_FORM
                .iter()
                .any(|(listed, _)| *listed == identity)
            {
                used_exceptions.push(identity);
                continue;
            }
            missing.push(format!("{identity} ({})", entry.mnemonic));
        }
        for (listed, _) in PROGRAM_BACKED_WITHOUT_FORM {
            if !used_exceptions.iter().any(|used| used == listed) {
                missing.push(format!("stale form exception {listed}"));
            }
        }
        assert!(
            missing.is_empty(),
            "{} program-backed decoder identities have no `.asem` form:\n{}",
            missing.len(),
            missing.join("\n")
        );
    }
}
