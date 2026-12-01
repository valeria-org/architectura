use std::env;
use std::process::ExitCode;

use archsem_gen::{
    check_x86_opmask_programs, generate_x86_opmask_programs, write_x86_opmask_programs,
    x86_opmask_target, WriteOutcome,
};

const USAGE: &str = "\
Generate checked-in semantic-family definitions after canonical verification.

Usage: cargo run -p archsem-gen -- [--check|--write|--stdout]

  --check   Regenerate in memory and byte-compare with checked-in source (default)
  --write   Explicitly replace checked-in source when it differs
  --stdout  Print regenerated source without changing the workspace
";

fn main() -> ExitCode {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let result = match arguments.as_slice() {
        [] => check_x86_opmask_programs().map(|()| {
            println!("checked {}", x86_opmask_target().display());
        }),
        [flag] if flag == "--check" => check_x86_opmask_programs().map(|()| {
            println!("checked {}", x86_opmask_target().display());
        }),
        [flag] if flag == "--write" => write_x86_opmask_programs().map(|outcome| match outcome {
            WriteOutcome::Unchanged => println!("unchanged {}", x86_opmask_target().display()),
            WriteOutcome::Updated => println!("updated {}", x86_opmask_target().display()),
        }),
        [flag] if flag == "--stdout" => generate_x86_opmask_programs().map(|source| {
            print!("{source}");
        }),
        [flag] if flag == "--help" || flag == "-h" => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("archsem-gen: {error}");
            ExitCode::FAILURE
        }
    }
}
