//! Optional developer setup command: pull a pinned `instructions.xml` snapshot
//! from uops.info (or an equivalent caller-supplied mirror) into a
//! git-ignored local directory. The importer itself remains offline; this
//! binary is invoked explicitly by a developer or a private CI job that is
//! allowed to reach the network.
//!
//! No HTTP client is added to the workspace. This binary shells out to a
//! system downloader (`curl` on any platform, then Windows `Invoke-WebRequest`
//! as a fallback) so the offline invariant of the importer holds, and no new
//! transitive dependency (TLS stack, async runtime, etc.) enters `Cargo.lock`.
//!
//! The final file is written atomically after the declared SHA-256 (if any)
//! matches. The computed digest is always printed so a follow-up pin can be
//! recorded in a caller-owned changelog.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use archsem_uops_info::UOPS_INFO_SOURCE;
use sha2::{Digest, Sha256};

const USAGE: &str = "\
Fetch a caller-selected uops.info instructions.xml snapshot into a local,
git-ignored directory. This binary is not invoked by build scripts and is not
required to run the offline importer against an already-cached snapshot.

Usage:
  archsem-uops-info-fetch [--url URL] [--output PATH]
                          [--expected-sha256 HEX] [--force]

Defaults:
  --url    https://www.uops.info/instructions.xml
  --output archsem-uops-info/local-input/instructions.xml

Behavior:
  * The download is written to a sibling `.partial` file, hashed, and only
    renamed onto the final path once the digest matches --expected-sha256
    (when supplied) and the file is complete.
  * The computed SHA-256 is always printed. Record it in caller-owned pinning
    notes; the importer refuses to promise a dataset version otherwise.
  * The default output lives under a git-ignored directory. Passing --force is
    required to overwrite an existing file.
";

#[derive(Debug)]
struct Cli {
    url: String,
    output: PathBuf,
    expected_sha256: Option<String>,
    force: bool,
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
            eprintln!("archsem-uops-info-fetch: {reason}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&cli) {
        Ok(digest) => {
            println!(
                "wrote {} ({} bytes) sha256 {}",
                cli.output.display(),
                file_size(&cli.output).unwrap_or(0),
                digest,
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("archsem-uops-info-fetch: {error}");
            ExitCode::FAILURE
        }
    }
}

fn parse_cli(arguments: &[String]) -> Result<Cli, String> {
    let mut url: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut expected: Option<String> = None;
    let mut force = false;
    let mut index = 0;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        match flag {
            "--url" | "--output" | "--expected-sha256" => {
                let value = arguments
                    .get(index + 1)
                    .filter(|value| !value.starts_with("--"))
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                match flag {
                    "--url" => {
                        if url.replace(value.clone()).is_some() {
                            return Err(format!("{flag} was supplied more than once"));
                        }
                    }
                    "--output" => {
                        if output.replace(PathBuf::from(value)).is_some() {
                            return Err(format!("{flag} was supplied more than once"));
                        }
                    }
                    "--expected-sha256" => {
                        if expected.replace(normalize_digest(value)?).is_some() {
                            return Err(format!("{flag} was supplied more than once"));
                        }
                    }
                    _ => unreachable!(),
                }
                index += 2;
            }
            "--force" => {
                if force {
                    return Err(format!("{flag} was supplied more than once"));
                }
                force = true;
                index += 1;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(Cli {
        url: url.unwrap_or_else(|| UOPS_INFO_SOURCE.to_string()),
        output: output.unwrap_or_else(default_output_path),
        expected_sha256: expected,
        force,
    })
}

fn normalize_digest(raw: &str) -> Result<String, String> {
    let cleaned: String = raw
        .chars()
        .filter(|character| !character.is_ascii_whitespace())
        .collect();
    if cleaned.len() != 64
        || !cleaned
            .chars()
            .all(|character| character.is_ascii_hexdigit())
    {
        return Err(format!(
            "--expected-sha256 must be 64 hexadecimal characters, got {raw:?}"
        ));
    }
    Ok(cleaned.to_ascii_lowercase())
}

fn default_output_path() -> PathBuf {
    // The binary is compiled from within the `archsem-uops-info` crate, so
    // `CARGO_MANIFEST_DIR` points at that crate root when the binary is built
    // from this workspace. The default therefore drops the snapshot beside
    // the pre-existing `local-input/` (git-ignored) directory the importer
    // reads from.
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.join("local-input").join("instructions.xml")
}

fn run(cli: &Cli) -> Result<String, String> {
    if cli.output.exists() && !cli.force {
        return Err(format!(
            "{} already exists; pass --force to overwrite",
            cli.output.display()
        ));
    }
    let parent = cli
        .output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    if let Some(parent) = parent {
        fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    let partial = partial_path(&cli.output);
    // Always start clean: a truncated leftover from a previous failed run must
    // not be reused as if it were the just-downloaded content.
    if partial.exists() {
        fs::remove_file(&partial)
            .map_err(|error| format!("could not remove {}: {error}", partial.display()))?;
    }
    fetch(&cli.url, &partial)?;
    let digest = sha256_file(&partial).map_err(|error| error.to_string())?;
    if let Some(expected) = &cli.expected_sha256
        && &digest != expected
    {
        let _ = fs::remove_file(&partial);
        return Err(format!(
            "downloaded content sha256 {digest} does not match --expected-sha256 {expected}"
        ));
    }
    fs::rename(&partial, &cli.output).map_err(|error| {
        format!(
            "could not rename {} to {}: {error}",
            partial.display(),
            cli.output.display()
        )
    })?;
    Ok(digest)
}

fn partial_path(output: &Path) -> PathBuf {
    let mut name = output
        .file_name()
        .unwrap_or_else(|| OsStr::new("download"))
        .to_os_string();
    name.push(".partial");
    output.with_file_name(name)
}

fn file_size(path: &Path) -> io::Result<u64> {
    Ok(fs::metadata(path)?.len())
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn fetch(url: &str, output: &Path) -> Result<(), String> {
    let mut attempts = Vec::new();
    for downloader in downloaders(url, output) {
        match invoke(&downloader) {
            Ok(()) if output.exists() && file_size(output).unwrap_or(0) > 0 => return Ok(()),
            Ok(()) => attempts.push(format!(
                "{}: exited successfully but produced no output",
                downloader.label
            )),
            Err(error) => {
                let _ = fs::remove_file(output);
                attempts.push(format!("{}: {error}", downloader.label));
            }
        }
    }
    Err(format!(
        "could not download {url}; tried:\n  {}",
        attempts.join("\n  ")
    ))
}

struct Downloader {
    label: &'static str,
    program: &'static str,
    arguments: Vec<String>,
}

fn downloaders(url: &str, output: &Path) -> Vec<Downloader> {
    let output_display = output.to_string_lossy().into_owned();
    let mut list = vec![
        Downloader {
            label: "curl",
            program: "curl",
            arguments: vec![
                "--location".into(),
                "--fail".into(),
                "--silent".into(),
                "--show-error".into(),
                "--proto".into(),
                "=https,http,file".into(),
                "--output".into(),
                output_display.clone(),
                url.to_string(),
            ],
        },
        Downloader {
            label: "wget",
            program: "wget",
            arguments: vec![
                "--quiet".into(),
                "--output-document".into(),
                output_display.clone(),
                url.to_string(),
            ],
        },
    ];
    if cfg!(windows) {
        // Windows 10+ ships curl.exe, but a stripped-down environment or an
        // administratively locked PATH might not resolve it. Fall back to
        // PowerShell's Invoke-WebRequest which is always present.
        let script = format!(
            "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri '{}' -OutFile '{}'",
            powershell_escape(url),
            powershell_escape(&output_display),
        );
        list.push(Downloader {
            label: "powershell Invoke-WebRequest",
            program: "powershell",
            arguments: vec![
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-ExecutionPolicy".into(),
                "Bypass".into(),
                "-Command".into(),
                script,
            ],
        });
    }
    list
}

fn powershell_escape(value: &str) -> String {
    value.replace('\'', "''")
}

fn invoke(downloader: &Downloader) -> Result<(), String> {
    let child = Command::new(downloader.program)
        .args(&downloader.arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let child = match child {
        Ok(child) => child,
        Err(error) => return Err(format!("could not spawn {}: {error}", downloader.program)),
    };
    let output = child
        .wait_with_output()
        .map_err(|error| format!("could not wait for {}: {error}", downloader.program))?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stderr = stderr.trim();
    if stderr.is_empty() {
        Err(format!(
            "{} exited with status {}",
            downloader.program, output.status
        ))
    } else {
        Err(format!(
            "{} exited with status {}: {stderr}",
            downloader.program, output.status
        ))
    }
}
