//! Authoritative compilation, run in a short-lived child process.
//!
//! Diagnostics come from the real compiler — lex, parse, lower, and the
//! canonical `archsem-core` verifier — so what the editor underlines is exactly
//! what `archsemc check` would reject. That compiler is a *batch* tool, and two
//! of its properties make it unsuitable to call in-process on every keystroke:
//!
//! * `architectura_lang::lower` leaks the op arrays of every program it builds into
//!   process-lifetime storage (`Box::leak`), which is correct for a one-shot CLI
//!   and unbounded growth for a server that recompiles a buffer for hours.
//! * A batch compiler is allowed to panic on input no author would write; a
//!   language server is not allowed to disappear when it does.
//!
//! Running the check in a child process solves both: the leak dies with the
//! process, and a panic becomes a failed check rather than a dead server.

use std::io::{Read, Write};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

/// The argument that puts this binary into check mode.
pub const CHECK_FLAG: &str = "--check-json";

/// Overrides the executable spawned to run a check. It exists so a test harness
/// — whose own `current_exe` is libtest, not this server — can point at the real
/// binary, and so a packaging that separates the two can still find the checker.
pub const CHECKER_ENV: &str = "ARCHSEM_LSP_CHECKER";

/// One diagnostic, in compiler byte-span coordinates.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CheckDiagnostic {
    pub start: usize,
    pub end: usize,
    pub message: String,
    pub notes: Vec<String>,
}

/// Verified facts about one compiled program, used for hovers and for
/// corroborating the server's own slot model.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProgramFacts {
    pub symbol: String,
    pub route: String,
    pub routed: bool,
    pub slots: u16,
    pub ops: usize,
    pub compound: usize,
    /// Proof obligations the verifier deferred, rendered for display. Deferral
    /// is legitimate: an obligation is resolved per-instruction, not per-program.
    pub obligations: Vec<String>,
}

/// The result of one check.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CheckResult {
    pub ok: bool,
    pub module: String,
    pub diagnostics: Vec<CheckDiagnostic>,
    pub programs: Vec<ProgramFacts>,
    pub forms: usize,
    /// Set when the compiler panicked or the child could not be run at all.
    pub failure: Option<String>,
}

impl CheckResult {
    #[must_use]
    pub fn facts(&self, symbol: &str) -> Option<&ProgramFacts> {
        self.programs.iter().find(|facts| facts.symbol == symbol)
    }
}

/// Compile `source` in a child process and return its verdict.
///
/// A child that cannot be spawned, dies, or emits something unparseable yields
/// a result whose `failure` is set and whose `diagnostics` are empty — never a
/// clean bill of health. A check that did not run is not a check that passed.
#[must_use]
pub fn check(name: &str, source: &str) -> CheckResult {
    match run_child(name, source) {
        Ok(result) => result,
        Err(reason) => CheckResult {
            ok: false,
            failure: Some(reason),
            ..CheckResult::default()
        },
    }
}

fn run_child(name: &str, source: &str) -> Result<CheckResult, String> {
    let executable = match std::env::var_os(CHECKER_ENV) {
        Some(path) => std::path::PathBuf::from(path),
        None => std::env::current_exe()
            .map_err(|error| format!("cannot locate this binary: {error}"))?,
    };
    let mut child = Command::new(executable)
        .arg(CHECK_FLAG)
        .arg(name)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("cannot start the checker: {error}"))?;

    // Feed stdin from a thread: a source larger than the pipe buffer would
    // otherwise deadlock against a child that has not started reading.
    let mut stdin = child.stdin.take().ok_or("checker stdin was not piped")?;
    let payload = source.to_string();
    let writer = std::thread::spawn(move || stdin.write_all(payload.as_bytes()));

    let mut stdout = child.stdout.take().ok_or("checker stdout was not piped")?;
    let mut json = String::new();
    let read = stdout.read_to_string(&mut json);
    let _ = writer.join();
    let status = child
        .wait()
        .map_err(|error| format!("the checker did not exit cleanly: {error}"))?;
    read.map_err(|error| format!("cannot read the checker's output: {error}"))?;

    if json.trim().is_empty() {
        return Err(format!("the checker produced no output ({status})"));
    }
    serde_json::from_str(&json)
        .map_err(|error| format!("the checker produced unreadable output: {error}"))
}

/// The child half: read source from stdin, compile it, print the verdict as
/// JSON. Returns the process exit code.
#[must_use]
pub fn run_check_mode(name: &str) -> i32 {
    let mut source = String::new();
    if let Err(error) = std::io::stdin().read_to_string(&mut source) {
        emit(&CheckResult {
            ok: false,
            failure: Some(format!("cannot read source from stdin: {error}")),
            ..CheckResult::default()
        });
        return 2;
    }

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_to_result(name, &source)
    }));
    let result = outcome.unwrap_or_else(|payload| CheckResult {
        ok: false,
        failure: Some(format!(
            "the compiler panicked: {}",
            panic_message(&payload)
        )),
        ..CheckResult::default()
    });
    let ok = result.ok;
    emit(&result);
    i32::from(!ok)
}

/// `name` is the buffer's file path when it has one: its `import`s resolve
/// relative to it, against the files on disk.
fn compile_to_result(name: &str, source: &str) -> CheckResult {
    let loader = architectura_lang::FileLoader::new(name, std::path::Path::new(name));
    let registers = architectura_lang::RegisterEnv::new();
    match architectura_lang::compile_with_loader(name, source, &registers, &loader) {
        Ok(unit) => CheckResult {
            ok: true,
            module: unit.module.clone(),
            diagnostics: Vec::new(),
            programs: unit
                .programs
                .iter()
                .map(|program| ProgramFacts {
                    symbol: program.symbol.clone(),
                    route: program.route.clone(),
                    routed: program.routed,
                    slots: program.program.slot_count(),
                    ops: program.program.ops().len(),
                    compound: program
                        .program
                        .as_program()
                        .compound_instruction()
                        .map_or(0, |spec| spec.members.len()),
                    obligations: program
                        .program
                        .report()
                        .obligations
                        .iter()
                        .map(|obligation| {
                            format!("{} — {:?}", obligation.operation, obligation.requirement)
                        })
                        .collect(),
                })
                .collect(),
            forms: unit.forms.len(),
            failure: None,
        },
        Err(diagnostics) => CheckResult {
            ok: false,
            module: String::new(),
            diagnostics: diagnostics
                .items
                .iter()
                .map(
                    |item| match diagnostics.source.imported_at(item.span.start) {
                        // A diagnostic inside an imported file has no position in
                        // this buffer: report it at the top, naming where it is.
                        Some((file, _, _)) => {
                            let location = diagnostics.source.locate(item.span.start);
                            CheckDiagnostic {
                                start: 0,
                                end: 0,
                                message: format!(
                                    "in imported {file}:{}:{}: {}",
                                    location.line, location.column, item.message
                                ),
                                notes: item.notes.clone(),
                            }
                        }
                        None => CheckDiagnostic {
                            start: item.span.start,
                            end: item.span.end,
                            message: item.message.clone(),
                            notes: item.notes.clone(),
                        },
                    },
                )
                .collect(),
            programs: Vec::new(),
            forms: 0,
            failure: None,
        },
    }
}

fn emit(result: &CheckResult) {
    let json = serde_json::to_string(result)
        .unwrap_or_else(|_| r#"{"ok":false,"failure":"unserializable result"}"#.to_string());
    let mut stdout = std::io::stdout();
    let _ = stdout.write_all(json.as_bytes());
    let _ = stdout.flush();
}

fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_valid_unit_reports_verified_program_facts() {
        let source = r#"language asem 1.0;
module x86.demo;

template binary_to_dest<Op: binop>(w: width) {
    let lhs    = read operand 1 : bits<w>;
    let rhs    = read operand 2 : bits<w>;
    let result = binop Op(lhs, rhs) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

program KANDB route "KANDB" = binary_to_dest<and>(8);
"#;
        let result = compile_to_result("demo.asem", source);
        assert!(result.ok, "{:?}", result.diagnostics);
        assert_eq!(result.module, "x86.demo");
        let facts = result.facts("KANDB").expect("KANDB was compiled");
        assert_eq!(facts.slots, 3);
        assert_eq!(facts.ops, 5);
        assert_eq!(facts.route, "KANDB");
    }

    #[test]
    fn a_rejected_unit_reports_spans_not_a_pass() {
        let source = "language asem 1.0;\nmodule x86.demo;\n\npattern p {\n    let a = binop frobnicate(a, a) : bits<8>;\n}\n";
        let result = compile_to_result("demo.asem", source);
        assert!(!result.ok);
        assert!(result.failure.is_none());
        assert!(!result.diagnostics.is_empty());
        let first = &result.diagnostics[0];
        assert!(first.end > first.start);
    }

    /// A buffer's `import`s resolve against the files next to it, and an error
    /// inside an imported file is reported at the top of the buffer, naming it.
    #[test]
    fn imports_resolve_relative_to_the_buffer_and_name_imported_errors() {
        let dir = std::env::temp_dir().join(format!("asem_lsp_import_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let common = "language asem 1.0;\nmodule x86.common;\n\nfragment double(x: value) -> (out) {\n    let out = binop add(x, x) : bits<8>;\n}\n";
        std::fs::write(dir.join("common.asem"), common).unwrap();
        let main_path = dir.join("main.asem");
        let source = "language asem 1.0;\nmodule x86.demo;\nimport \"common.asem\";\n\npattern p {\n    let a = read operand 1 : bits<8>;\n    expand double(a) -> (b);\n    write operand 0 <- b;\n    finish fallthrough;\n}\n";
        let name = main_path.display().to_string();
        let result = compile_to_result(&name, source);
        assert!(result.ok, "{:?}", result.diagnostics);

        std::fs::write(
            dir.join("common.asem"),
            common.replace("add(x, x)", "add(x, y)"),
        )
        .unwrap();
        let result = compile_to_result(&name, source);
        assert!(!result.ok);
        let first = &result.diagnostics[0];
        assert_eq!((first.start, first.end), (0, 0));
        assert!(
            first.message.contains("common.asem:5:") && first.message.contains("unknown value `y`"),
            "{}",
            first.message
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A check that could not run must not read as a check that passed. The
    /// child-process round trip itself is covered by `tests/child_check.rs`,
    /// which can name the real binary.
    #[test]
    fn an_unrunnable_checker_is_a_failure_not_a_pass() {
        let previous = std::env::var_os(CHECKER_ENV);
        // SAFETY: `set_var`/`remove_var` are unsafe from Rust 2024 because a
        // concurrent read of the environment from another thread is a data race.
        // This test is single-threaded, mutates the variable only around its own
        // `check` call, and restores the previous value before returning, so no
        // other thread observes the environment mid-change.
        unsafe {
            std::env::set_var(CHECKER_ENV, "definitely-not-an-executable-9d3f1a");
        }
        let result = check("demo.asem", "language asem 1.0;\n");
        // SAFETY: as above — the restore is part of the same single-threaded
        // window.
        unsafe {
            match previous {
                Some(value) => std::env::set_var(CHECKER_ENV, value),
                None => std::env::remove_var(CHECKER_ENV),
            }
        }
        assert!(!result.ok);
        assert!(result.failure.is_some());
        assert!(result.diagnostics.is_empty());
    }
}
