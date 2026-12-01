//! `archsem-lsp` — the Asem language server.
//!
//! Usage:
//!
//! ```text
//! archsem-lsp [--trace FILE]        speak LSP over stdin/stdout
//! archsem-lsp --check-json NAME     compile stdin, print the verdict as JSON
//! ```
//!
//! The second form is how the server compiles: it re-executes this binary so
//! that the batch compiler's process-lifetime allocations and any panic it
//! takes are confined to a process that exits. See `archsem_lsp::check`.

use std::process::ExitCode;

use archsem_lsp::trace::Trace;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.split_first() {
        Some((flag, rest)) if flag == archsem_lsp::check::CHECK_FLAG => {
            let name = rest.first().map_or("stdin.asem", String::as_str);
            let code = archsem_lsp::check::run_check_mode(name);
            ExitCode::from(u8::try_from(code).unwrap_or(2))
        }
        Some((flag, _)) if flag == "--help" || flag == "-h" => {
            println!("{}", usage());
            ExitCode::SUCCESS
        }
        Some((flag, _)) if flag == "--version" => {
            println!("archsem-lsp {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        _ => match server_options(&arguments) {
            Ok(trace) => match archsem_lsp::server::run(trace) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("archsem-lsp: {error}");
                    ExitCode::FAILURE
                }
            },
            Err(message) => {
                eprintln!("archsem-lsp: {message}\n\n{}", usage());
                ExitCode::from(2)
            }
        },
    }
}

fn server_options(arguments: &[String]) -> Result<Trace, String> {
    let mut trace = Trace::off();
    let mut remaining = arguments.iter();
    while let Some(argument) = remaining.next() {
        match argument.as_str() {
            "--trace" => {
                let path = remaining
                    .next()
                    .ok_or_else(|| "`--trace` needs a file path".to_string())?;
                trace = Trace::to_file(path);
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(trace)
}

fn usage() -> String {
    "\
archsem-lsp — the Asem language server

    archsem-lsp [--trace FILE]     speak LSP over stdin/stdout, optionally
                                   appending each inbound request to FILE
    archsem-lsp --check-json NAME  compile stdin, print the verdict as JSON
    archsem-lsp --version          print the version"
        .to_string()
}
