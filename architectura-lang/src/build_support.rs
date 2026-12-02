//! Parallel Cargo `build.rs` driver for compiling `.asem` semantics into `OUT_DIR`.
//!
//! Architecture crates invoke [`SemanticsBuild`] from their `build.rs` to
//! compile every `.asem` module in a semantics directory in parallel and emit
//! bare Rust bodies ([`crate::emit::render_body`]) ready for
//! `include!(concat!(env!("OUT_DIR"), "/..."))`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::{compile_with_loader, emit, FileLoader, RegisterEnv};

/// Stack size (16 MiB) for worker threads so deep `.asem` recursive parsing
/// and lowering never overflows Windows' 1 MiB default thread stack.
const WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;

/// Output filename convention for compiled `.asem` modules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NamingMode {
    /// Emit `<stem>_programs.rs` (default).
    #[default]
    ProgramsSuffix,
    /// Emit `<stem>.rs`.
    StemOnly,
}

/// Builder for compiling a directory of `.asem` files in a Cargo `build.rs`.
#[derive(Clone, Debug)]
pub struct SemanticsBuild {
    semantics_dir: PathBuf,
    out_subdir: Option<PathBuf>,
    naming: NamingMode,
    renames: HashMap<String, String>,
}

impl SemanticsBuild {
    /// Create a build driver targeting `semantics_dir`.
    #[must_use]
    pub fn new(semantics_dir: impl Into<PathBuf>) -> Self {
        Self {
            semantics_dir: semantics_dir.into(),
            out_subdir: None,
            naming: NamingMode::ProgramsSuffix,
            renames: HashMap::new(),
        }
    }

    /// Emit generated files into a subdirectory beneath `OUT_DIR`
    /// (e.g. `.out_subdir("x86")` writes to `$OUT_DIR/x86/<module>.rs`).
    #[must_use]
    pub fn out_subdir(mut self, subdir: impl Into<PathBuf>) -> Self {
        self.out_subdir = Some(subdir.into());
        self
    }

    /// Configure the output filename convention.
    #[must_use]
    pub const fn output_naming(mut self, mode: NamingMode) -> Self {
        self.naming = mode;
        self
    }

    /// Override the output filename for a specific source file stem
    /// (e.g. `.rename_stem("calls", "call_programs.rs")`).
    #[must_use]
    pub fn rename_stem(mut self, from: impl Into<String>, to_filename: impl Into<String>) -> Self {
        self.renames.insert(from.into(), to_filename.into());
        self
    }

    /// Compile all `.asem` files in `semantics_dir` in parallel and emit the
    /// generated Rust bodies into Cargo's `OUT_DIR` (or `OUT_DIR/<out_subdir>`).
    ///
    /// Prints `cargo:rerun-if-changed` directives for `semantics_dir` and each
    /// `.asem` file, uses worker threads with a 16 MiB stack, skips shared
    /// declaration-only files that produce no items, and only writes output
    /// files when their contents change.
    ///
    /// # Panics
    ///
    /// Panics if `OUT_DIR` is unset, `semantics_dir` cannot be read, or any
    /// `.asem` file fails to compile, render, or write.
    pub fn compile_to_out_dir(&self) {
        let mut out_dir = PathBuf::from(
            std::env::var_os("OUT_DIR")
                .expect("OUT_DIR must be set by Cargo when running build.rs"),
        );
        if let Some(sub) = &self.out_subdir {
            out_dir.push(sub);
        }
        self.compile_to_dir(&out_dir, true);
    }

    fn output_filename(&self, stem: &str) -> String {
        if let Some(overridden) = self.renames.get(stem) {
            return overridden.clone();
        }
        match self.naming {
            NamingMode::ProgramsSuffix => format!("{stem}_programs.rs"),
            NamingMode::StemOnly => format!("{stem}.rs"),
        }
    }

    fn compile_to_dir(&self, out_dir: &Path, emit_cargo_directives: bool) {
        if emit_cargo_directives {
            println!("cargo:rerun-if-changed={}", self.semantics_dir.display());
        }

        let mut files = collect_asem_files(&self.semantics_dir);
        files.sort();

        if emit_cargo_directives {
            for path in &files {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }

        if files.is_empty() {
            return;
        }

        std::fs::create_dir_all(out_dir).unwrap_or_else(|error| {
            panic!(
                "failed to create build output directory {}: {error}",
                out_dir.display()
            )
        });

        let worker_count = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(files.len());
        let next_index = AtomicUsize::new(0);
        let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            for worker_id in 0..worker_count {
                let handle = std::thread::Builder::new()
                    .name(format!("asem-build-{worker_id}"))
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn_scoped(scope, || loop {
                        let idx = next_index.fetch_add(1, Ordering::Relaxed);
                        let Some(path) = files.get(idx) else {
                            break;
                        };
                        if let Err(err) = self.compile_one(path, out_dir) {
                            errors.lock().expect("error mutex poisoned").push(err);
                        }
                    })
                    .unwrap_or_else(|error| {
                        panic!("failed to spawn semantics worker thread: {error}")
                    });
                handles.push(handle);
            }
            for handle in handles {
                if handle.join().is_err() {
                    errors
                        .lock()
                        .expect("error mutex poisoned")
                        .push("semantics worker thread panicked".to_owned());
                }
            }
        });

        let failures = errors.into_inner().expect("error mutex poisoned");
        if !failures.is_empty() {
            panic!(
                "failed to compile .asem semantics in {}:\n{}",
                self.semantics_dir.display(),
                failures.join("\n\n")
            );
        }
    }

    fn compile_one(&self, path: &Path, out_dir: &Path) -> Result<(), String> {
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("invalid UTF-8 file name: {}", path.display()))?;
        let stem = path
            .file_stem()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("invalid UTF-8 file stem: {}", path.display()))?;

        let source = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        let loader = FileLoader::new(file_name, path);
        let unit = compile_with_loader(file_name, &source, &RegisterEnv::new(), &loader)
            .map_err(|diagnostics| format!("{}:\n{}", path.display(), diagnostics.render()))?;

        if unit.programs.is_empty()
            && unit.forms.is_empty()
            && unit.write_hooks.is_empty()
            && unit.choice_keys.is_empty()
        {
            return Ok(());
        }

        let rendered = emit::render_body(&unit)
            .map_err(|error| format!("cannot emit {}: {error}", path.display()))?;
        let dest = out_dir.join(self.output_filename(stem));
        write_if_changed(&dest, rendered.as_bytes())
            .map_err(|error| format!("cannot write {}: {error}", dest.display()))?;
        Ok(())
    }
}

fn collect_asem_files(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|error| {
        panic!("cannot read semantics directory {}: {error}", dir.display())
    });
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.unwrap_or_else(|error| {
            panic!(
                "cannot read entry in semantics directory {}: {error}",
                dir.display()
            )
        });
        let path = entry.path();
        if path.is_file() && path.extension().is_some_and(|ext| ext == "asem") {
            files.push(path);
        }
    }
    files
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Ok(existing) = std::fs::read(path)
        && existing == bytes
    {
        return Ok(());
    }
    std::fs::write(path, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let unique = format!(
            "archsem_build_support_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn compiles_modules_skips_empty_helpers_and_respects_naming() {
        let root = temp_dir("naming");
        let sem = root.join("sem");
        let out = root.join("out");
        std::fs::create_dir_all(&sem).unwrap();

        std::fs::write(
            sem.join("common.asem"),
            "language asem 1.0;\nmodule test.common;\ntemplate id_op() {\n  let v = read operand 1 : bits<64>;\n  write operand 0 <- v;\n  finish fallthrough;\n}\n",
        )
        .unwrap();
        std::fs::write(
            sem.join("calls.asem"),
            "language asem 1.0;\nmodule test.calls;\nimport \"common.asem\";\nprogram CALL route \"CALL\" = id_op();\n",
        )
        .unwrap();
        std::fs::write(
            sem.join("alu.asem"),
            "language asem 1.0;\nmodule test.alu;\nimport \"common.asem\";\nprogram MOV route \"MOV\" = id_op();\n",
        )
        .unwrap();

        SemanticsBuild::new(&sem)
            .output_naming(NamingMode::ProgramsSuffix)
            .rename_stem("calls", "call_programs.rs")
            .compile_to_dir(&out, false);

        assert!(!out.join("common_programs.rs").exists());
        assert!(out.join("call_programs.rs").exists());
        assert!(out.join("alu_programs.rs").exists());

        let alu_rs = std::fs::read_to_string(out.join("alu_programs.rs")).unwrap();
        assert!(!alu_rs.contains("//!"));
        assert!(!alu_rs.contains("#!["));
        assert!(alu_rs.contains("pub static MOV: SemProgram"));

        // StemOnly mode check + write_if_changed preservation.
        let out_stem = root.join("out_stem");
        SemanticsBuild::new(&sem)
            .output_naming(NamingMode::StemOnly)
            .compile_to_dir(&out_stem, false);
        assert!(out_stem.join("alu.rs").exists());
        assert!(out_stem.join("calls.rs").exists());

        let before = std::fs::read(out_stem.join("alu.rs")).unwrap();
        SemanticsBuild::new(&sem)
            .output_naming(NamingMode::StemOnly)
            .compile_to_dir(&out_stem, false);
        assert_eq!(std::fs::read(out_stem.join("alu.rs")).unwrap(), before);

        let _ = std::fs::remove_dir_all(&root);
    }
}
