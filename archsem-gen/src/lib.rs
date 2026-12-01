//! Deterministic generation of the checked-in AVX-512 opmask programs.
//!
//! This is a host tool, never a build script. Since the introduction of the
//! Asem source language, the opmask programs have a single source of truth —
//! `semantics/x86/opmask.asem` — and this crate is a thin shim that compiles
//! that file through `archsem-lang` (which runs the canonical `archsem-core`
//! verifier) and renders the checked-in Rust. It exists so the historical
//! `cargo run -p archsem-gen -- --check|--write` workflow and the freshness
//! test keep working; the equivalent CLI is
//! `archsemc build --emit rust --out <target> --write semantics/x86/opmask.asem`.
//!
//! The two are byte-equivalent, deliberately: this crate names the source the
//! way `archsemc` does (by base name) so the provenance banner it renders is
//! the one `archsemc --check` expects, and neither tool reports the other's
//! output as stale.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const X86_OPMASK_TARGET: &str = "archsem-x86/src/generated/opmask_programs.rs";
const X86_OPMASK_SOURCE: &str = "semantics/x86/opmask.asem";
/// The source spelling that reaches the generated provenance banner. It is the
/// base name because that is what `archsemc` puts there for the same file.
const X86_OPMASK_SOURCE_NAME: &str = "opmask.asem";

/// Failure while compiling, rendering, checking, or writing generated source.
#[derive(Debug)]
pub enum GenerationError {
    /// The `.asem` source failed to parse, type-check, or verify.
    Compile(String),
    Io {
        action: &'static str,
        path: PathBuf,
        source: io::Error,
    },
    OutOfDate {
        path: PathBuf,
    },
}

impl std::fmt::Display for GenerationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(diagnostics) => {
                write!(formatter, "opmask source failed to compile:\n{diagnostics}")
            }
            Self::Io {
                action,
                path,
                source,
            } => {
                write!(formatter, "could not {action} {}: {source}", path.display())
            }
            Self::OutOfDate { path } => write!(
                formatter,
                "{} is out of date; run `cargo run -p archsem-gen -- --write`",
                path.display()
            ),
        }
    }
}

impl std::error::Error for GenerationError {}

/// Result of an explicit checked-in source update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteOutcome {
    Unchanged,
    Updated,
}

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("archsem-gen must remain a direct workspace member")
}

/// Absolute path of the checked-in x86 opmask module.
#[must_use]
pub fn x86_opmask_target() -> PathBuf {
    workspace_root().join(X86_OPMASK_TARGET)
}

/// Absolute path of the Asem source of truth.
#[must_use]
pub fn x86_opmask_source() -> PathBuf {
    workspace_root().join(X86_OPMASK_SOURCE)
}

/// Compile the opmask `.asem` source and render the checked-in Rust module.
pub fn generate_x86_opmask_programs() -> Result<String, GenerationError> {
    let path = x86_opmask_source();
    let source = fs::read_to_string(&path).map_err(|source| GenerationError::Io {
        action: "read",
        path: path.clone(),
        source,
    })?;
    // The file name, not the workspace-relative path: `archsemc` names a source
    // by its base name in the provenance banner, and the two tools must render
    // the same bytes for the same source or whichever runs second reports the
    // checked-in module as stale.
    archsem_lang::compile_to_rust(X86_OPMASK_SOURCE_NAME, &source)
        .map_err(|diagnostics| GenerationError::Compile(diagnostics.render()))
}

/// Byte-compare regenerated output with the checked-in source.
pub fn check_x86_opmask_programs() -> Result<(), GenerationError> {
    let expected = generate_x86_opmask_programs()?;
    let path = x86_opmask_target();
    let actual = fs::read(&path).map_err(|source| GenerationError::Io {
        action: "read",
        path: path.clone(),
        source,
    })?;
    if actual == expected.as_bytes() {
        Ok(())
    } else {
        Err(GenerationError::OutOfDate { path })
    }
}

/// Explicitly update checked-in output, leaving an already-current file alone.
pub fn write_x86_opmask_programs() -> Result<WriteOutcome, GenerationError> {
    let generated = generate_x86_opmask_programs()?;
    let path = x86_opmask_target();
    match fs::read(&path) {
        Ok(existing) if existing == generated.as_bytes() => return Ok(WriteOutcome::Unchanged),
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(GenerationError::Io {
                action: "read",
                path,
                source,
            });
        }
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| GenerationError::Io {
            action: "create directory for",
            path: parent.to_path_buf(),
            source,
        })?;
    }
    fs::write(&path, generated).map_err(|source| GenerationError::Io {
        action: "write",
        path,
        source,
    })?;
    Ok(WriteOutcome::Updated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_deterministic_and_current() {
        let first = generate_x86_opmask_programs().expect("opmask generation");
        let second = generate_x86_opmask_programs().expect("repeat opmask generation");
        assert_eq!(first, second);
        assert!(first.ends_with('\n'));
        check_x86_opmask_programs().expect("checked-in output must be current");
    }
}
