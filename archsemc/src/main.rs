//! `archsemc` — the host command-line front-end for the Asem source language.
//!
//! This is a host tool, never a `cargo build` dependency of an architecture
//! crate. It compiles `.asem` files through `archsem-lang` (which runs the
//! canonical `archsem-core` verifier) and emits Rust or `.asemc` packages.
//!
//! Usage:
//! ```text
//! archsemc check <file.asem>
//! archsemc build <file.asem> [--emit rust] [--out <path>] [--stdout|--check|--write]
//!                [--source-label <path>]
//! archsemc fmt --check <file.asem>
//! archsemc schematic <file.asem> [--program NAME] [--emit schematic|dot|json]
//! ```
//!
//! With `--out <path>`: `--check` byte-compares the complete emitted file —
//! provenance header, module body, and form catalog, exactly the bytes
//! `--write` would produce — against the target; `--write` updates it. Without
//! `--out`, output goes to stdout. Exit status is non-zero on any diagnostic,
//! mismatch, or I/O failure.
//!
//! `--source-label` names the source in the provenance banner (default: the
//! file name):
//! ```text
//! archsemc build --emit rust --source-label architectura/semantics/arm64/<n>.asem \
//!   --out <out.rs> --write architectura/semantics/arm64/<n>.asem
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use architectura_lang::{emit, package, schematic};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--deny-dead-values") {
        // SAFETY: `set_var` runs on the main thread before any worker thread is spawned.
        unsafe { std::env::set_var("ARCHSEMC_DENY_DEAD_VALUES", "1") };
    }
    // Windows defaults the main thread to a 1 MiB stack, which unoptimized
    // debug builds can exhaust when emitting deeply nested `static if` chains.
    let result = std::thread::Builder::new()
        .name("archsemc".to_string())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || run(&args))
        .expect("failed to spawn archsemc worker thread")
        .join()
        .expect("archsemc worker thread panicked");
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("{failure}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some((command, rest)) = args.split_first() else {
        return Err(usage());
    };
    match command.as_str() {
        "check" => command_check(rest),
        "build" => command_build(rest),
        "fmt" => command_fmt(rest),
        "schematic" => command_schematic(rest),
        "-h" | "--help" | "help" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown command `{other}`\n\n{}", usage())),
    }
}

fn usage() -> String {
    "archsemc — Asem source-language compiler\n\
     \n\
     commands:\n\
     \u{20}   check [--lint] <file.asem>            parse, type-check, and verify only\n\
     \u{20}   build <file.asem> [flags]             compile and emit Rust\n\
     \u{20}   fmt --check <file.asem>               check source is well-formed\n\
     \u{20}   schematic <file.asem> [flags]         print the symbolic schematic or graph\n\
     \n\
     build flags:\n\
     \u{20}   --emit rust                           emit checked-in Rust (default)\n\
     \u{20}   --emit asemc                          emit a portable .asemc package\n\
     \u{20}   --out <path>                          target module path\n\
     \u{20}   --stdout                              write generated module to stdout (default)\n\
     \u{20}   --check                               byte-compare the complete emitted file against --out\n\
     \u{20}   --write                               write generated module to --out\n\
     \u{20}   --lint                                run Form-Program, fault-order, and hygiene lints\n\
     \u{20}   --deny-dead-values                    reject a program that computes a value nothing reads\n\
     \u{20}   --source-label <path>                 source name for the provenance banner (default: file name)\n\
     \n\
     schematic flags:\n\
     \u{20}   --emit schematic|dot|json             symbolic listing (default), Graphviz, or JSON graph\n\
     \u{20}   --program <SYMBOL>                    render one program instead of every routed one\n\
     \u{20}   --internal                            include internal subprograms\n\
     \u{20}   --out <path>                          write to a file instead of stdout"
        .to_string()
}

fn command_check(args: &[String]) -> Result<(), String> {
    let mut lint = false;
    let mut input = None;
    for arg in args {
        match arg.as_str() {
            "--lint" => lint = true,
            // Handled in `main()` before spawning the worker thread.
            "--deny-dead-values" => {}
            other if other.starts_with("--") => {
                return Err(format!("unknown check flag `{other}`"));
            }
            other => {
                if input.is_some() {
                    return Err("expected exactly one source file".to_string());
                }
                input = Some(PathBuf::from(other));
            }
        }
    }
    let file = input.ok_or_else(|| "expected a source file".to_string())?;
    let (name, source) = read_source(&file)?;
    match compile_source_with_options(
        &file,
        &name,
        &source,
        architectura_lang::CompileOptions { lint },
    ) {
        Ok(unit) => {
            println!(
                "ok: {} — {} program(s) verified in module `{}`",
                name,
                unit.programs.len(),
                unit.module
            );
            Ok(())
        }
        Err(diagnostics) => Err(diagnostics.render()),
    }
}

fn command_fmt(args: &[String]) -> Result<(), String> {
    let mut check = false;
    let mut write = false;
    let mut input = None;
    for arg in args {
        match arg.as_str() {
            "--check" => check = true,
            // Handled in `main()` before spawning the worker thread.
            "--deny-dead-values" => {}
            "--write" => write = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown fmt flag `{other}`"));
            }
            other => input = Some(other.to_string()),
        }
    }
    let file = input.ok_or_else(|| "fmt: expected a source file".to_string())?;
    let path = PathBuf::from(&file);
    let (name, source) = read_source(&path)?;

    // The file must be valid Asem.
    compile_source(&path, &name, &source).map_err(|diagnostics| diagnostics.render())?;

    // Canonical whitespace: LF line endings, no tabs, no trailing spaces, a
    // single trailing newline. This is a text-level normalization, so comments
    // and layout are preserved (a full AST reformatter is future work).
    let normalized = normalize_whitespace(&source);

    if write {
        if normalized != source {
            std::fs::write(&path, &normalized)
                .map_err(|error| format!("could not write {}: {error}", path.display()))?;
            println!("formatted {name}");
        } else {
            println!("ok: {name} already formatted");
        }
        return Ok(());
    }

    if check && normalized != source {
        let issues = whitespace_issues(&source);
        return Err(format!(
            "{name} is not formatted ({}); run `archsemc fmt --write {file}`",
            issues.join(", ")
        ));
    }
    println!("ok: {name} is well-formed and canonically whitespaced");
    Ok(())
}

/// Normalize to LF, tabs→4 spaces, strip trailing whitespace, single final newline.
fn normalize_whitespace(source: &str) -> String {
    let lf = source.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(lf.len());
    for line in lf.split('\n') {
        let expanded = line.replace('\t', "    ");
        out.push_str(expanded.trim_end());
        out.push('\n');
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn whitespace_issues(source: &str) -> Vec<&'static str> {
    let mut issues = Vec::new();
    if source.contains('\r') {
        issues.push("CRLF line endings");
    }
    if source.contains('\t') {
        issues.push("tab characters");
    }
    if source
        .lines()
        .any(|l| l.ends_with(' ') || l.ends_with('\t'))
    {
        issues.push("trailing whitespace");
    }
    if !source.ends_with('\n') || source.ends_with("\n\n") {
        issues.push("final newline");
    }
    issues
}

enum BuildSink {
    Stdout,
    Check,
    Write,
}

fn command_build(args: &[String]) -> Result<(), String> {
    let mut emit_kind = "rust".to_string();
    let mut out: Option<PathBuf> = None;
    let mut sink = BuildSink::Stdout;
    let mut input: Option<String> = None;
    let mut source_label: Option<String> = None;
    let mut lint = false;

    let mut iterator = args.iter();
    while let Some(arg) = iterator.next() {
        match arg.as_str() {
            "--emit" => {
                emit_kind = iterator
                    .next()
                    .cloned()
                    .ok_or_else(|| "--emit expects a value (rust)".to_string())?;
            }
            "--out" => {
                let value = iterator
                    .next()
                    .cloned()
                    .ok_or_else(|| "--out expects a path".to_string())?;
                out = Some(PathBuf::from(value));
            }
            "--source-label" => {
                source_label = Some(
                    iterator
                        .next()
                        .cloned()
                        .ok_or_else(|| "--source-label expects a path".to_string())?,
                );
            }
            "--stdout" => sink = BuildSink::Stdout,
            "--check" => sink = BuildSink::Check,
            "--lint" => lint = true,
            // Handled in `main()` before spawning the worker thread.
            "--deny-dead-values" => {}
            "--write" => sink = BuildSink::Write,
            other if other.starts_with("--") => {
                return Err(format!("unknown build flag `{other}`"));
            }
            other => input = Some(other.to_string()),
        }
    }

    if emit_kind != "rust" && emit_kind != "asemc" {
        return Err(format!(
            "unsupported emit target `{emit_kind}`; expected `rust` or `asemc`"
        ));
    }
    let file = input.ok_or_else(|| "build: expected a source file".to_string())?;
    let path = PathBuf::from(&file);
    let (name, source) = read_source(&path)?;
    let unit = compile_source_with_options(
        &path,
        &name,
        &source,
        architectura_lang::CompileOptions { lint },
    )
    .map_err(|diagnostics| diagnostics.render())?;

    if emit_kind == "asemc" {
        return emit_asemc(&name, &unit, &sink, out.as_deref());
    }

    // The provenance banner names the source as given by `--source-label`
    // (e.g. repo-relative `architectura/semantics/arm64/<n>.asem`), else by its
    // file name.
    let label = source_label.as_deref().unwrap_or(&name);
    let module = emit::render_module(label, &unit).map_err(|error| error.to_string())?;

    match sink {
        BuildSink::Stdout => {
            print!("{module}");
            Ok(())
        }
        BuildSink::Check => {
            let target = out.ok_or_else(|| "--check requires --out <path>".to_string())?;
            let existing = std::fs::read_to_string(&target)
                .map_err(|error| format!("could not read {}: {error}", target.display()))?;
            // Compare the complete emitted file — exactly the bytes `--write`
            // would leave behind. Comparing only the module body passed a
            // catalog left stale by a `features()`/`modes()`-only form edit,
            // which changes no program and so changes nothing before it.
            let differences = emit::module_differences(&module, &existing);
            if differences.is_empty() {
                println!("ok: {} matches {}", name, target.display());
                Ok(())
            } else {
                let sections: Vec<&str> =
                    differences.iter().map(|section| section.name()).collect();
                Err(format!(
                    "{} is out of date with {} ({} differs); run `archsemc build --emit rust --out {} --write {}`",
                    target.display(),
                    name,
                    sections.join(", "),
                    target.display(),
                    name
                ))
            }
        }
        BuildSink::Write => {
            let target = out.ok_or_else(|| "--write requires --out <path>".to_string())?;
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
            }
            std::fs::write(&target, module)
                .map_err(|error| format!("could not write {}: {error}", target.display()))?;
            println!("wrote {}", target.display());
            Ok(())
        }
    }
}

/// Emit a `.asemc` package (a portable, re-verifiable artifact) for the unit.
fn emit_asemc(
    name: &str,
    unit: &architectura_lang::CompiledUnit,
    sink: &BuildSink,
    out: Option<&Path>,
) -> Result<(), String> {
    let text = package::encode(&package::build_package(unit));
    match sink {
        BuildSink::Stdout => {
            print!("{text}");
            Ok(())
        }
        BuildSink::Check => {
            let target = out.ok_or_else(|| "--check requires --out <path>".to_string())?;
            let existing = std::fs::read_to_string(target)
                .map_err(|error| format!("could not read {}: {error}", target.display()))?;
            if existing.replace("\r\n", "\n") == text.replace("\r\n", "\n") {
                println!("ok: {} matches {}", name, target.display());
                Ok(())
            } else {
                Err(format!(
                    "{} is out of date with {}; run `archsemc build --emit asemc --out {} --write {}`",
                    target.display(),
                    name,
                    target.display(),
                    name
                ))
            }
        }
        BuildSink::Write => {
            let target = out.ok_or_else(|| "--write requires --out <path>".to_string())?;
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
            }
            std::fs::write(target, text)
                .map_err(|error| format!("could not write {}: {error}", target.display()))?;
            println!("wrote {}", target.display());
            Ok(())
        }
    }
}

/// Compile the source read from `path`, resolving its `import`s relative to
/// the file.
fn compile_source(
    path: &Path,
    name: &str,
    source: &str,
) -> Result<architectura_lang::CompiledUnit, architectura_lang::Diagnostics> {
    compile_source_with_options(
        path,
        name,
        source,
        architectura_lang::CompileOptions::default(),
    )
}

fn compile_source_with_options(
    path: &Path,
    name: &str,
    source: &str,
    options: architectura_lang::CompileOptions,
) -> Result<architectura_lang::CompiledUnit, architectura_lang::Diagnostics> {
    architectura_lang::compile_with_options(
        name,
        source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(name, path),
        options,
    )
}

fn read_source(path: &Path) -> Result<(String, String), String> {
    let source = std::fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .map_or_else(|| path.display().to_string(), ToString::to_string);
    Ok((name, source))
}

/// `archsemc schematic <file.asem> [--program NAME] [--emit ...] [--out <path>]`
///
/// A read-only view of already-verified programs: the source is compiled the
/// same way `check` compiles it, and nothing is emitted unless it verified.
fn command_schematic(args: &[String]) -> Result<(), String> {
    let mut format = schematic::Format::Schematic;
    let mut selected: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut input: Option<String> = None;
    let mut include_internal = false;

    let mut iterator = args.iter();
    while let Some(arg) = iterator.next() {
        match arg.as_str() {
            "--emit" => {
                let value = iterator
                    .next()
                    .ok_or_else(|| "--emit expects a value (schematic | dot | json)".to_string())?;
                format = schematic::Format::parse(value).ok_or_else(|| {
                    format!("unsupported schematic target `{value}`; expected `schematic`, `dot`, or `json`")
                })?;
            }
            "--program" => {
                selected = Some(
                    iterator
                        .next()
                        .cloned()
                        .ok_or_else(|| "--program expects a program symbol".to_string())?,
                );
            }
            "--out" => {
                let value = iterator
                    .next()
                    .cloned()
                    .ok_or_else(|| "--out expects a path".to_string())?;
                out = Some(PathBuf::from(value));
            }
            "--internal" => include_internal = true,
            "--stdout" => out = None,
            other if other.starts_with("--") => {
                return Err(format!("unknown schematic flag `{other}`"));
            }
            other => input = Some(other.to_string()),
        }
    }

    let file = input.ok_or_else(|| "schematic: expected a source file".to_string())?;
    let path = PathBuf::from(&file);
    let (name, source) = read_source(&path)?;
    let unit = compile_source(&path, &name, &source).map_err(|diagnostics| diagnostics.render())?;
    let naming = schematic::Naming::for_unit(&unit);

    let programs: Vec<&architectura_lang::CompiledProgram> = unit
        .programs
        .iter()
        .filter(|program| match &selected {
            Some(symbol) => &program.symbol == symbol,
            // Internal subprograms are reachable through the routed program
            // that embeds them, so they are off by default rather than absent.
            None => program.routed || include_internal,
        })
        .collect();
    if programs.is_empty() {
        return Err(match selected {
            Some(symbol) => format!(
                "no program `{symbol}` in {name}; this unit defines: {}",
                unit.programs
                    .iter()
                    .map(|program| program.symbol.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            None => format!("{name} defines no routed program (try --internal)"),
        });
    }

    let text = match format {
        schematic::Format::Schematic => programs
            .iter()
            .map(|program| schematic::schematic(&unit, program, &naming))
            .collect::<Vec<_>>()
            .join("\n"),
        schematic::Format::Dot => programs
            .iter()
            .map(|program| schematic::dot(&unit, program, &naming))
            .collect::<Vec<_>>()
            .join("\n"),
        schematic::Format::Json => {
            let documents: Vec<serde_json::Value> = programs
                .iter()
                .map(|program| schematic::json_value(&unit, program, &naming))
                .collect();
            match documents.as_slice() {
                [single] => format!(
                    "{}\n",
                    serde_json::to_string_pretty(single)
                        .map_err(|error| format!("could not render JSON: {error}"))?
                ),
                many => format!(
                    "{}\n",
                    serde_json::to_string_pretty(many)
                        .map_err(|error| format!("could not render JSON: {error}"))?
                ),
            }
        }
    };

    match out {
        None => {
            print!("{text}");
            Ok(())
        }
        Some(target) => {
            if let Some(parent) = target.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
            }
            std::fs::write(&target, text)
                .map_err(|error| format!("could not write {}: {error}", target.display()))?;
            println!("wrote {}", target.display());
            Ok(())
        }
    }
}
