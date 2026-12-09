//! `.asemc` — a portable, verified package of compiled Asem programs.
//!
//! The Rust emitter ([`crate::emit`]) targets architecture crates that link
//! `archsem-core` at build time. `.asemc` targets the other direction: a
//! self-describing artifact that a *runtime* can load, re-verify, and execute
//! without a Rust toolchain or the source. It is the source-language analogue of
//! the JSON/RON semantic-artifact envelopes that `archsem-core` already loads.
//!
//! The container is deliberately thin. Each program is stored as an
//! [`OwnedProgram`] — the same owned mirror `archsem-core` deserializes — and is
//! loaded back through the canonical, bounded, self-identifying
//! [`architectura_core::load_program_json`] trust boundary. `.asemc` adds only the
//! unit-level framing (module path, dialect, per-program symbol and route) and
//! source-authored machine-code form contracts that a single-program envelope
//! has no place for.
//!
//! ```text
//! CompiledUnit ──build_package──▶ AsemPackage ──encode──▶ .asemc text
//!        .asemc text ──load_package──▶ [ExecutableProgram] (re-verified)
//! ```

use architectura_core::limits::ResourceLimits;
use architectura_core::{
    load_program_json, ArtifactEnvelope, ArtifactLoadError, ExecutableProgram, FormDescriptor,
    FormExtensionValidationError, FormExtensions, FormMvex, FormValidationError, OwnedProgram,
    OwnedWriteHook, SemProgramRef, WriteHookError, WriteHookRef,
};
use serde::{Deserialize, Serialize};

use crate::{ast::RouteKind, lower::CompiledUnit};

/// Format tag stored in every `.asemc` file. Distinct from the `archsem-core`
/// artifact schema because this is a unit-level container, not a single program.
pub const ASEMC_FORMAT: &str = "archsem.asemc";

/// Container revision. Version 6 introduces compare-exchange failure writeback
/// in its program bodies, which older readers would otherwise silently ignore.
pub const ASEMC_VERSION: u32 = 6;

/// One compiled program inside a package.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackagedProgram {
    /// The program's architectural symbol (e.g. `KANDB`).
    pub symbol: String,
    /// The decoder route the program is bound to.
    pub route: String,
    /// The dispatch namespace for `route`. Missing in legacy packages means ordinary.
    #[serde(default)]
    pub route_kind: RouteKind,
    /// The owned, serializable program body — identical to the representation
    /// `archsem-core` loads from a JSON/RON semantic-program envelope.
    pub program: OwnedProgram,
}

/// One legal encoded realization attached to a routed semantic program.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackagedForm {
    /// The fully checked, portable form contract.
    pub descriptor: FormDescriptor,
    /// Optional decorator/prefix/addressing extensions. Missing in v2 packages
    /// means the base form carries no additional constraints.
    #[serde(default)]
    pub extensions: FormExtensions,
    /// Knights Corner MVEX decorator contract. Absent for every non-MVEX form
    /// and in packages written before MVEX contracts existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mvex: Option<FormMvex>,
}

/// A decoded `.asemc` package: unit framing plus every program in source order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AsemPackage {
    /// Always [`ASEMC_FORMAT`]; rejected on load otherwise.
    pub format: String,
    /// Container revision; see [`ASEMC_VERSION`].
    pub version: u32,
    /// The compiled module path (e.g. `x86.opmask`).
    pub module: String,
    /// The source dialect (`asem`).
    pub dialect: String,
    /// The dialect version the source declared (e.g. `1.0`).
    pub language_version: String,
    /// Every program in the unit, in source order.
    pub programs: Vec<PackagedProgram>,
    /// Every form contract in source order.  Missing in v1 packages means no
    /// lowering catalog was supplied.
    #[serde(default)]
    pub forms: Vec<PackagedForm>,
    /// Every `write_hook` in source order. Missing in packages written before
    /// write hooks existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub write_hooks: Vec<OwnedWriteHook>,
}

impl AsemPackage {
    /// Iterate every semantic/prefix/decorator realization of one symbolic
    /// decoder-form name. One iced `Code` can legally correspond to multiple
    /// form contracts when a prefix changes the routed semantic program.
    pub fn forms_for_decoder<'a>(
        &'a self,
        decoder: &'a str,
    ) -> impl Iterator<Item = &'a FormDescriptor> + 'a {
        self.forms
            .iter()
            .map(|form| &form.descriptor)
            .filter(move |form| form.decoder == decoder)
    }

    /// Iterate the forms that realize one routed semantic program.
    pub fn forms_for_semantic<'a>(
        &'a self,
        semantic: &'a str,
    ) -> impl Iterator<Item = &'a FormDescriptor> + 'a {
        self.forms
            .iter()
            .map(|form| &form.descriptor)
            .filter(move |form| form.semantic == semantic)
    }

    /// Iterate decorator/prefix/addressing constraints by symbolic decoder form.
    pub fn form_extensions_for_decoder<'a>(
        &'a self,
        decoder: &'a str,
    ) -> impl Iterator<Item = &'a FormExtensions> + 'a {
        self.forms
            .iter()
            .filter(move |form| form.descriptor.decoder == decoder)
            .map(|form| &form.extensions)
    }
}

/// A loaded, re-verified program recovered from a `.asemc` package.
pub struct LoadedProgram {
    pub symbol: String,
    pub route: String,
    pub route_kind: RouteKind,
    /// Structurally admitted and ready to execute at the VM trust boundary.
    pub program: ExecutableProgram,
}

/// Failure decoding or admitting a `.asemc` package.
#[derive(Debug)]
pub enum PackageError {
    /// The text is not valid `.asemc` JSON.
    Decode(String),
    /// The `format` tag is not [`ASEMC_FORMAT`].
    WrongFormat(String),
    /// The container `version` is newer than this build understands.
    UnsupportedVersion(u32),
    /// A contained program failed the canonical load/verify trust boundary.
    Program {
        symbol: String,
        source: ArtifactLoadError,
    },
    /// A form violated the target-neutral structural contract.
    Form {
        name: String,
        source: FormValidationError,
    },
    /// Additive decorator/prefix/addressing data failed validation against its
    /// base form descriptor.
    FormExtension {
        name: String,
        source: FormExtensionValidationError,
    },
    /// A write hook failed `WriteHookRef::validate`.
    WriteHook {
        name: String,
        source: WriteHookError,
    },
    /// A form points to no routed program in the same package.
    UnknownFormSemantic { name: String, semantic: String },
}

impl std::fmt::Display for PackageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(message) => write!(formatter, "invalid .asemc package: {message}"),
            Self::WrongFormat(found) => {
                write!(formatter, "not a .asemc package (format tag `{found}`)")
            }
            Self::UnsupportedVersion(found) => write!(
                formatter,
                "unsupported .asemc container version {found} (this build understands {ASEMC_VERSION})"
            ),
            Self::Program { symbol, source } => {
                write!(formatter, "program `{symbol}` failed to load: {source}")
            }
            Self::Form { name, source } => {
                write!(formatter, "form `{name}` failed validation: {source}")
            }
            Self::FormExtension { name, source } => {
                write!(formatter, "form `{name}` extension failed validation: {source}")
            }
            Self::UnknownFormSemantic { name, semantic } => write!(
                formatter,
                "form `{name}` references routed semantic program `{semantic}`, which is absent from this package"
            ),
            Self::WriteHook { name, source } => {
                write!(formatter, "write hook `{name}` failed validation: {source}")
            }
        }
    }
}

impl std::error::Error for PackageError {}

/// Reduce a verified [`SemProgramRef`] to its owned, serializable mirror.
///
/// This is the reverse of [`OwnedProgram::project`]: the `Serialize` impl on the
/// ref and the `Deserialize` impl on `OwnedProgram` share field and variant
/// names, so a JSON round-trip is a faithful, total conversion.
#[must_use]
pub fn to_owned_program(program: &SemProgramRef<'_>) -> OwnedProgram {
    let json = serde_json::to_string(program).expect("SemProgramRef always serializes");
    serde_json::from_str(&json).expect("OwnedProgram mirrors SemProgramRef exactly")
}

/// Build a package from a compiled unit, ready to [`encode`].
#[must_use]
pub fn build_package(unit: &CompiledUnit) -> AsemPackage {
    let programs = unit
        .programs
        .iter()
        .filter(|compiled| compiled.routed)
        .map(|compiled| PackagedProgram {
            symbol: compiled.symbol.clone(),
            route: compiled.route.clone(),
            route_kind: compiled.route_kind,
            program: to_owned_program(&compiled.program.as_program()),
        })
        .collect();
    let forms = unit
        .forms
        .iter()
        .map(|compiled| PackagedForm {
            descriptor: compiled.descriptor.clone(),
            extensions: compiled.extensions.clone(),
            mvex: compiled.mvex.clone(),
        })
        .collect();
    let write_hooks = unit
        .write_hooks
        .iter()
        .map(|compiled| {
            let json =
                serde_json::to_string(compiled.hook).expect("WriteHookRef always serializes");
            serde_json::from_str(&json).expect("OwnedWriteHook mirrors WriteHookRef exactly")
        })
        .collect();
    AsemPackage {
        format: ASEMC_FORMAT.to_owned(),
        version: ASEMC_VERSION,
        module: unit.module.clone(),
        dialect: unit.dialect.clone(),
        language_version: unit.version.clone(),
        programs,
        forms,
        write_hooks,
    }
}

/// Serialize a package to the on-disk `.asemc` text (pretty JSON).
#[must_use]
pub fn encode(package: &AsemPackage) -> String {
    serde_json::to_string_pretty(package).expect("AsemPackage always serializes")
}

/// Decode `.asemc` text into a package without admitting its programs.
///
/// This validates container framing and form contracts. Use [`load_package`] to
/// also run each program through the canonical verifier.
pub fn decode(text: &str) -> Result<AsemPackage, PackageError> {
    let package: AsemPackage =
        serde_json::from_str(text).map_err(|error| PackageError::Decode(error.to_string()))?;
    if package.format != ASEMC_FORMAT {
        return Err(PackageError::WrongFormat(package.format));
    }
    if package.version > ASEMC_VERSION {
        return Err(PackageError::UnsupportedVersion(package.version));
    }
    for form in &package.forms {
        form.descriptor
            .validate()
            .map_err(|source| PackageError::Form {
                name: form.descriptor.name.clone(),
                source,
            })?;
        form.extensions
            .validate_against(&form.descriptor)
            .map_err(|source| PackageError::FormExtension {
                name: form.descriptor.name.clone(),
                source,
            })?;
        if let Some(mvex) = &form.mvex {
            mvex.validate_against(&form.descriptor, &form.extensions)
                .map_err(|source| PackageError::FormExtension {
                    name: form.descriptor.name.clone(),
                    source,
                })?;
        }
        if !package
            .programs
            .iter()
            .any(|program| program.symbol == form.descriptor.semantic)
        {
            return Err(PackageError::UnknownFormSemantic {
                name: form.descriptor.name.clone(),
                semantic: form.descriptor.semantic.clone(),
            });
        }
    }
    Ok(package)
}

/// Decode `.asemc` text and load every program through the canonical,
/// bounded, self-identifying `archsem-core` trust boundary.
///
/// Each returned [`LoadedProgram`] has been structurally admitted and re-verified
/// under `limits`; the source is never trusted to have been verified before.
pub fn load_package(
    text: &str,
    limits: &ResourceLimits,
) -> Result<Vec<LoadedProgram>, PackageError> {
    let package = decode(text)?;
    package
        .programs
        .into_iter()
        .map(|packaged| {
            // Re-wrap in the single-program envelope and go through the exact
            // same verified path `archsem-core` uses for standalone artifacts.
            let envelope = ArtifactEnvelope::semantic_program(packaged.program);
            let json =
                serde_json::to_string(&envelope).expect("ArtifactEnvelope always serializes");
            let program =
                load_program_json(&json, limits).map_err(|source| PackageError::Program {
                    symbol: packaged.symbol.clone(),
                    source,
                })?;
            Ok(LoadedProgram {
                symbol: packaged.symbol,
                route: packaged.route,
                route_kind: packaged.route_kind,
                program,
            })
        })
        .collect()
}

/// Decode `.asemc` text and admit every write hook into process-lifetime
/// storage, validated, ready for `architectura_core::apply_write_hook`.
pub fn load_write_hooks(text: &str) -> Result<Vec<&'static WriteHookRef<'static>>, PackageError> {
    decode(text)?
        .write_hooks
        .into_iter()
        .map(|hook| {
            let name = hook.name.clone();
            hook.leak()
                .map_err(|source| PackageError::WriteHook { name, source })
        })
        .collect()
}
