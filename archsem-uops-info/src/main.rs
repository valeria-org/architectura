use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use archsem_uops_info::{generate, write_artifacts, ImportConfig};

const USAGE: &str = "\
Offline import of a caller-supplied, pinned uops.info instructions.xml snapshot.

Usage:
  archsem-uops-info --input PATH --crosswalk PATH --output PATH --coverage PATH
                    [--dataset-version LABEL] [--dataset-date YYYY-MM-DD]

Required crosswalk CSV columns:
  xed_iform,iced_code,mode

`iced_code` is the exact case-sensitive symbolic iced Code spelling. `mode` is
exactly 16, 32, or 64. This command performs no network access.
";

#[derive(Debug)]
struct Cli {
    input: PathBuf,
    crosswalk: PathBuf,
    output: PathBuf,
    coverage: PathBuf,
    dataset_version: Option<String>,
    dataset_date: Option<String>,
}

fn main() -> ExitCode {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    if arguments
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let cli = match parse_cli(&arguments) {
        Ok(cli) => cli,
        Err(reason) => {
            eprintln!("archsem-uops-info: {reason}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let mut config = ImportConfig::new(&cli.input, &cli.crosswalk);
    config.dataset_version = cli.dataset_version;
    config.dataset_date = cli.dataset_date;
    let artifacts = match generate(&config) {
        Ok(artifacts) => artifacts,
        Err(error) => {
            eprintln!("archsem-uops-info: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = write_artifacts(&artifacts, &cli.output, &cli.coverage) {
        eprintln!("archsem-uops-info: {error}");
        return ExitCode::FAILURE;
    }
    println!(
        "wrote {} records to {} and coverage to {} (input sha256 {})",
        artifacts.dataset.records.len(),
        cli.output.display(),
        cli.coverage.display(),
        artifacts.dataset.metadata.input_sha256
    );
    ExitCode::SUCCESS
}

fn parse_cli(arguments: &[String]) -> Result<Cli, String> {
    let mut values = std::collections::BTreeMap::<&str, String>::new();
    let mut index = 0;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        if !matches!(
            flag,
            "--input"
                | "--crosswalk"
                | "--output"
                | "--coverage"
                | "--dataset-version"
                | "--dataset-date"
        ) {
            return Err(format!("unknown argument {flag:?}"));
        }
        let value = arguments
            .get(index + 1)
            .filter(|value| !value.starts_with("--"))
            .ok_or_else(|| format!("{flag} requires a value"))?;
        if values.insert(flag, value.clone()).is_some() {
            return Err(format!("{flag} was supplied more than once"));
        }
        index += 2;
    }
    let required = |flag: &'static str| {
        values
            .get(flag)
            .cloned()
            .ok_or_else(|| format!("missing required {flag}"))
    };
    Ok(Cli {
        input: required("--input")?.into(),
        crosswalk: required("--crosswalk")?.into(),
        output: required("--output")?.into(),
        coverage: required("--coverage")?.into(),
        dataset_version: values.get("--dataset-version").cloned(),
        dataset_date: values.get("--dataset-date").cloned(),
    })
}
