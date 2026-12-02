//! Asem — the Architectura Semantics source language.
//!
//! `archsem-lang` is the compiler front/middle/back-end for `.asem` source
//! files. It parses Asem, type-checks and instantiates typed semantic
//! templates, lowers each program to the canonical `archsem-core`
//! [`architectura_core::SemProgramBuilder`] (which runs the authoritative semantic
//! verifier), and emits verified Rust modules through [`emit`] and
//! [`rust_builder`].
//!
//! Architecture and VM crates (`archsem-x86`, `archsem-arm64`, `archsem-wasm`,
//! `archsem-evm`, `archsem-cil`, `archsem-lua`, `archsem-python`) invoke
//! [`build_support::SemanticsBuild`] from their `build.rs` scripts to compile
//! their `semantics/*.asem` sources in parallel into Cargo's `OUT_DIR` at build
//! time. The standalone `archsemc` CLI wraps the same compiler for interactive
//! inspection and validation.
//!
//! Pipeline:
//! ```text
//! source ──▶ lex ──▶ parse (AST) ──▶ lower (resolve/typeck/instantiate)
//!        ──▶ SemProgramBuilder ──▶ canonical verifier ──▶ emit Rust
//! ```

pub mod ast;
pub mod build_support;
pub mod cleanup;
pub mod diag;
pub mod emit;
pub mod lexer;
pub mod lint;
pub mod lower;
#[cfg(feature = "serde")]
pub mod package;
pub mod parser;
pub mod rust_builder;
pub mod schematic;

/// Compiler options controlling optional static verification passes.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompileOptions {
    /// Run opt-in static lints (`form_mismatch`, `fault_after_commit`,
    /// `unhygienic_fragment`, `duplicate_register`) across the entire unit.
    pub lint: bool,
}

pub use ast::RouteKind;
pub use diag::{Diagnostic, Diagnostics, ImportedSource, SourceFile, Span};
pub use lower::{CompiledForm, CompiledProgram, CompiledUnit, CompiledWriteHook, RegisterEnv};
#[cfg(feature = "serde")]
pub use package::{AsemPackage, LoadedProgram, PackageError, PackagedForm, PackagedProgram};
pub use schematic::{Format as SchematicFormat, Naming};

/// One source file produced by a [`SourceLoader`].
#[derive(Clone, Debug)]
pub struct LoadedSource {
    /// The file's identity: two imports that load the same file must return
    /// the same name (it deduplicates diamond imports and detects cycles), and
    /// it is the name diagnostics in that file render with.
    pub name: String,
    pub text: String,
}

/// Resolves `import "PATH";` declarations to source text.
pub trait SourceLoader {
    /// Load `path` as written in an `import` of the file named `importer`
    /// (the root unit's `source_name`, or a [`LoadedSource::name`]).
    ///
    /// # Errors
    /// A human-readable reason the file cannot be loaded; it is reported at the
    /// `import`.
    fn load(&self, importer: &str, path: &str) -> Result<LoadedSource, String>;
}

/// The loader of [`compile`] and [`compile_with`]: a unit compiled without one
/// must not `import`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoImports;

impl SourceLoader for NoImports {
    fn load(&self, _importer: &str, path: &str) -> Result<LoadedSource, String> {
        Err(format!(
            "cannot import `{path}`: this compilation has no source loader \
             (compile with `compile_with_loader` and a `FileLoader`, as `archsemc` does)"
        ))
    }
}

/// Resolves imports on the filesystem, relative to the importing file's
/// directory. Imported files are named by their canonical path. The root
/// unit's `source_name` is a display label (it is printed in the generated
/// banner), so its path is given separately; an import that reaches the root
/// file again is reported as a cycle.
#[derive(Clone, Debug)]
pub struct FileLoader {
    root_name: String,
    root_dir: std::path::PathBuf,
    root_file: Option<std::path::PathBuf>,
}

impl FileLoader {
    /// The loader for the root unit compiled as `source_name` from the file
    /// at `root_path`.
    #[must_use]
    pub fn new(source_name: impl Into<String>, root_path: &std::path::Path) -> Self {
        Self {
            root_name: source_name.into(),
            root_dir: root_path
                .parent()
                .map_or_else(std::path::PathBuf::new, std::path::Path::to_path_buf),
            root_file: std::fs::canonicalize(root_path).ok(),
        }
    }
}

impl SourceLoader for FileLoader {
    fn load(&self, importer: &str, path: &str) -> Result<LoadedSource, String> {
        let directory = if importer == self.root_name {
            self.root_dir.clone()
        } else {
            std::path::Path::new(importer)
                .parent()
                .map_or_else(std::path::PathBuf::new, std::path::Path::to_path_buf)
        };
        let joined = directory.join(path);
        let canonical = std::fs::canonicalize(&joined)
            .map_err(|error| format!("cannot import `{}`: {error}", joined.display()))?;
        let text = std::fs::read_to_string(&canonical)
            .map_err(|error| format!("cannot read `{}`: {error}", canonical.display()))?;
        let name = if self.root_file.as_ref() == Some(&canonical) {
            self.root_name.clone()
        } else {
            canonical.display().to_string()
        };
        Ok(LoadedSource { name, text })
    }
}

/// In-memory sources keyed by import path (tests, editors with unsaved
/// buffers): `import "x.asem";` loads the entry `"x.asem"` from any importer.
impl SourceLoader for std::collections::HashMap<String, String> {
    fn load(&self, _importer: &str, path: &str) -> Result<LoadedSource, String> {
        self.get(path)
            .map(|text| LoadedSource {
                name: path.to_owned(),
                text: text.clone(),
            })
            .ok_or_else(|| format!("cannot import `{path}`: no such source"))
    }
}

/// Compile Asem source text into verified programs.
///
/// `source_name` is used only for diagnostics and the generated provenance
/// banner. On any lexical, syntactic, semantic, or verification failure this
/// returns the full [`Diagnostics`] set, already bound to the source so callers
/// can render `file:line:col` messages. A unit that `import`s needs
/// [`compile_with_loader`].
pub fn compile(source_name: &str, source: &str) -> Result<CompiledUnit, Diagnostics> {
    compile_with(source_name, source, &RegisterEnv::new())
}

/// Compile Asem source with a named-register environment.
///
/// `registers` maps architectural register names (`RAX`, `NZCV`, ...) to their
/// [`architectura_core::RegisterId`]s, keeping the language itself architecture
/// agnostic. The stack pointer is always available as `stack_pointer`.
pub fn compile_with(
    source_name: &str,
    source: &str,
    registers: &RegisterEnv,
) -> Result<CompiledUnit, Diagnostics> {
    compile_with_loader(source_name, source, registers, &NoImports)
}

/// Compile Asem source whose `import`s `loader` resolves.
///
/// Every imported file (transitively, each loaded once) contributes its
/// declarations — fragments, templates, registers, faults, tables, opaque
/// intrinsics, atomic events — to this unit's namespace, and nothing else: its
/// programs, patterns, subprograms, forms and write hooks are not compiled here. A name
/// declared by two files is a collision error; an import cycle is an error.
pub fn compile_with_loader(
    source_name: &str,
    source: &str,
    registers: &RegisterEnv,
    loader: &dyn SourceLoader,
) -> Result<CompiledUnit, Diagnostics> {
    compile_with_options(
        source_name,
        source,
        registers,
        loader,
        CompileOptions::default(),
    )
}

/// Compile Asem source with explicit [`CompileOptions`].
pub fn compile_with_options(
    source_name: &str,
    source: &str,
    registers: &RegisterEnv,
    loader: &dyn SourceLoader,
    options: CompileOptions,
) -> Result<CompiledUnit, Diagnostics> {
    let mut file_source = SourceFile::new(source_name, source);
    let ast = match parse_unit(source, 0) {
        Ok(ast) => ast,
        Err(diagnostic) => return Err(Diagnostics::new(file_source, vec![diagnostic])),
    };
    let mut imports = Vec::new();
    let mut stack = vec![source_name.to_owned()];
    if let Err(diagnostic) = load_imports(
        &ast,
        source_name,
        loader,
        &mut stack,
        &mut file_source,
        &mut imports,
    ) {
        return Err(Diagnostics::new(file_source, vec![diagnostic]));
    }

    match lower::lower_unit(&ast, &imports, registers) {
        Ok(unit) => {
            let lint_diagnostics = lint::lint_unit(&ast, &imports, &unit, options.lint);
            if lint_diagnostics.is_empty() {
                Ok(unit)
            } else {
                Err(Diagnostics::new(file_source, lint_diagnostics))
            }
        }
        Err(diagnostics) => Err(Diagnostics::new(file_source, diagnostics)),
    }
}

/// Lex and parse one file whose spans start at `base`, enforcing the dialect.
fn parse_unit(source: &str, base: usize) -> Result<ast::File, Diagnostic> {
    let shift = |span: Span| Span::new(span.start + base, span.end + base);
    let mut tokens = lexer::lex(source).map_err(|mut diagnostic| {
        diagnostic.span = shift(diagnostic.span);
        diagnostic
    })?;
    for token in &mut tokens {
        token.span = shift(token.span);
    }
    let ast = parser::parse(&tokens)?;
    // Enforce the dialect the compiler understands.
    if ast.language.dialect.node != "asem" {
        return Err(Diagnostic::error(
            ast.language.dialect.span,
            format!(
                "unknown source dialect `{}`; this compiler only understands `asem`",
                ast.language.dialect.node
            ),
        ));
    }
    Ok(ast)
}

/// Load, depth first, every file `file` imports and (transitively) theirs.
/// `stack` is the chain of files being loaded, for cycle detection; a file
/// already loaded through another path is not loaded again.
fn load_imports(
    file: &ast::File,
    file_name: &str,
    loader: &dyn SourceLoader,
    stack: &mut Vec<String>,
    sources: &mut SourceFile,
    imports: &mut Vec<ast::File>,
) -> Result<(), Diagnostic> {
    for import in &file.imports {
        let loaded = loader
            .load(file_name, &import.node)
            .map_err(|reason| Diagnostic::error(import.span, reason))?;
        if let Some(position) = stack.iter().position(|name| *name == loaded.name) {
            let mut cycle = stack[position..].to_vec();
            cycle.push(loaded.name.clone());
            return Err(Diagnostic::error(
                import.span,
                format!("import cycle: {}", cycle.join(" -> ")),
            ));
        }
        if sources.imported.iter().any(|seen| seen.name == loaded.name) {
            continue;
        }
        let base = sources
            .imported
            .last()
            .map_or(sources.text.len(), |last| last.base + last.text.len())
            + 1;
        sources.imported.push(ImportedSource {
            base,
            name: loaded.name.clone(),
            text: loaded.text.clone(),
        });
        let unit = parse_unit(&loaded.text, base)?;
        stack.push(loaded.name.clone());
        load_imports(&unit, &loaded.name, loader, stack, sources, imports)?;
        stack.pop();
        imports.push(unit);
    }
    Ok(())
}

/// Compile Asem source and render the complete generated Rust module.
pub fn compile_to_rust(source_name: &str, source: &str) -> Result<String, Diagnostics> {
    compile_to_rust_with_loader(source_name, source, &NoImports)
}

/// [`compile_to_rust`] for a unit whose `import`s `loader` resolves.
pub fn compile_to_rust_with_loader(
    source_name: &str,
    source: &str,
    loader: &dyn SourceLoader,
) -> Result<String, Diagnostics> {
    let unit = compile_with_loader(source_name, source, &RegisterEnv::new(), loader)?;
    emit::render_module(source_name, &unit).map_err(|error| {
        Diagnostics::new(
            SourceFile::new(source_name, source),
            vec![Diagnostic::error(Span::point(0), error.to_string())],
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r#"
language asem 1.0;
module x86.opmask;

template binary_to_dest<Op: binop>(w: width) {
    let lhs    = read operand 1 : bits<w>;
    let rhs    = read operand 2 : bits<w>;
    let result = binop Op(lhs, rhs) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

template unary_to_dest<Op: unop>(w: width) {
    let src    = read operand 1 : bits<w>;
    let result = unop Op(src) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

program KANDB route "KANDB" = binary_to_dest<and>(8);
program KNOTB route "KNOTB" = unary_to_dest<not>(8);
"#;

    #[test]
    fn compiles_minimal_binary_and_unary_forms() {
        let unit = compile("minimal.asem", MINIMAL).expect("must compile");
        assert_eq!(unit.module, "x86.opmask");
        assert_eq!(unit.programs.len(), 2);

        let kandb = &unit.programs[0];
        assert_eq!(kandb.symbol, "KANDB");
        assert_eq!(kandb.route, "KANDB");
        assert_eq!(kandb.program.slot_count(), 3);
        assert_eq!(kandb.program.ops().len(), 5);

        let knotb = &unit.programs[1];
        assert_eq!(knotb.program.slot_count(), 2);
        assert_eq!(knotb.program.ops().len(), 4);
    }

    #[test]
    fn unknown_operator_is_reported_with_a_span() {
        let source = MINIMAL.replace("binary_to_dest<and>", "binary_to_dest<frobnicate>");
        let error = compile("bad.asem", &source).expect_err("must fail");
        let rendered = error.render();
        assert!(
            rendered.contains("not a known binary operator"),
            "{rendered}"
        );
    }

    #[test]
    fn width_kind_mismatch_uses_verifier_diagnostics() {
        // A unary template fed a binop-only body would fail resolution; here we
        // instead force a zero width, which only the canonical verifier rejects.
        let source = MINIMAL.replace("binary_to_dest<and>(8)", "binary_to_dest<and>(0)");
        let error = compile("zero.asem", &source).expect_err("must fail");
        let rendered = error.render();
        assert!(
            rendered.contains("failed canonical verification"),
            "expected verifier-backed diagnostic, got: {rendered}"
        );
    }
}
