//! `include/archsem.h` and `include/archsem.hpp` against the Rust ABI.
//!
//! The header is hand-written, so these tests are what keeps it honest:
//!
//! * a generated C99 program prints every `ARCHSEM_*` constant and every
//!   record's size and field offsets, which must equal `abi::CONSTANTS` and
//!   `abi::layout()`; and the header may not define a constant Rust lacks;
//! * the C++ smoke test and both examples compile warning-free as C++17, link
//!   against the freshly built `libarchsem`, and run.
//!
//! A missing C or C++ compiler skips these tests with a note, unless
//! `ARCHSEM_REQUIRE_CXX` is set (CI sets it). The header conformance check
//! also runs on Windows (with `clang` unless `CC` names another compiler);
//! the general C++ programs are Unix-only; the guest-value client also runs on
//! Windows using the DLL import library.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use archsem::abi;

const INCLUDE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/include");

fn manifest_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archsem-capi");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// The compiler named by `variable`, or `fallback`; `None` (skip) if absent.
fn compiler(variable: &str, fallback: &str) -> Option<String> {
    let program = std::env::var(variable).unwrap_or_else(|_| fallback.to_string());
    let found = Command::new(&program)
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success());
    if found {
        return Some(program);
    }
    assert!(
        std::env::var_os("ARCHSEM_REQUIRE_CXX").is_none(),
        "{program} is required (ARCHSEM_REQUIRE_CXX is set) but was not found"
    );
    eprintln!("skipping: no {program} on PATH");
    None
}

fn run(command: &mut Command) -> String {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"));
    assert!(
        output.status.success(),
        "{command:?} failed with {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

/// The directory holding the `libarchsem` cdylib built for this test run.
///
/// Cargo's classic layout puts the test executable and the cdylib together in
/// `target/<profile>/deps`. The per-unit build-dir layout gives every unit its
/// own `build/<package>/<hash>/out` directory instead, so the cdylib is in a
/// sibling unit directory of this executable's; the newest one is the library
/// this run built (the C ABI does not differ between feature sets).
fn library_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let own = exe.parent().unwrap();
    let name = if cfg!(windows) {
        "archsem.dll"
    } else if cfg!(target_os = "macos") {
        "libarchsem.dylib"
    } else {
        "libarchsem.so"
    };
    if own.join(name).exists() {
        return own.to_path_buf();
    }
    let package_units = own
        .parent()
        .and_then(Path::parent)
        .expect("test executable has a package build directory");
    std::fs::read_dir(package_units)
        .into_iter()
        .flatten()
        .filter_map(|unit| {
            let dir = unit.ok()?.path().join("out");
            let modified = dir.join(name).metadata().ok()?.modified().ok()?;
            Some((modified, dir))
        })
        .max_by_key(|(modified, _)| *modified)
        .map(|(_, dir)| dir)
        .unwrap_or_else(|| {
            panic!(
                "{name} was built neither next to {} nor in a unit directory of {}",
                exe.display(),
                package_units.display()
            )
        })
}

#[test]
fn cpp_guest_fault_values_are_owned_across_executions_and_machine_lifetime() {
    let Some(cxx) = compiler("CXX", if cfg!(windows) { "clang++" } else { "c++" }) else {
        return;
    };
    let library = library_dir();
    let binary = scratch(if cfg!(windows) {
        "guest_values.exe"
    } else {
        "guest_values"
    });
    let mut build = Command::new(cxx);
    build
        .args([
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-I",
            INCLUDE,
        ])
        .arg(manifest_path("tests/cpp/guest_values.cpp"))
        .arg("-o")
        .arg(&binary);
    if cfg!(windows) {
        build.arg(library.join("archsem.dll.lib"));
    } else {
        build
            .arg(format!("-L{}", library.display()))
            .arg(format!("-Wl,-rpath,{}", library.display()))
            .arg("-larchsem");
    }
    run(&mut build);
    let mut execute = Command::new(binary);
    execute.arg(manifest_path(
        "../architectura/tests/lua/fixtures/numbers54.luac",
    ));
    if cfg!(windows) {
        let mut paths = vec![library];
        paths.extend(std::env::split_paths(
            &std::env::var_os("PATH").unwrap_or_default(),
        ));
        execute.env("PATH", std::env::join_paths(paths).unwrap());
    }
    assert!(run(&mut execute).contains("guest fault values passed"));
}

#[test]
fn header_constants_and_record_layouts_match_the_rust_abi() {
    let Some(cc) = compiler("CC", if cfg!(windows) { "clang" } else { "cc" }) else {
        return;
    };
    let mut source = String::from(
        "#include <stddef.h>\n#include <stdio.h>\n#include \"archsem.h\"\nint main(void) {\n",
    );
    for (name, _) in abi::CONSTANTS {
        writeln!(
            source,
            "    printf(\"const {name} %lld\\n\", (long long)(ARCHSEM_{name}));"
        )
        .unwrap();
    }
    for (record, field, _) in abi::layout() {
        let expression = if field == "sizeof" {
            format!("sizeof({record})")
        } else {
            format!("offsetof({record}, {field})")
        };
        writeln!(
            source,
            "    printf(\"layout {record}.{field} %zu\\n\", {expression});"
        )
        .unwrap();
    }
    source.push_str("    return 0;\n}\n");

    let c_file = scratch("conformance.c");
    let binary = scratch(if cfg!(windows) {
        "conformance.exe"
    } else {
        "conformance"
    });
    std::fs::write(&c_file, source).unwrap();
    run(Command::new(&cc)
        .args([
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-pedantic",
            "-Werror",
            "-I",
            INCLUDE,
        ])
        .arg(&c_file)
        .arg("-o")
        .arg(&binary));
    let output = run(&mut Command::new(&binary));

    let mut from_c = BTreeMap::new();
    for line in output.lines() {
        let mut parts = line.split(' ');
        let (kind, name, value) = (
            parts.next().unwrap(),
            parts.next().unwrap(),
            parts.next().unwrap(),
        );
        from_c.insert(format!("{kind} {name}"), value.parse::<i64>().unwrap());
    }
    let mut expected = BTreeMap::new();
    for (name, value) in abi::CONSTANTS {
        expected.insert(format!("const {name}"), *value);
    }
    for (record, field, value) in abi::layout() {
        expected.insert(format!("layout {record}.{field}"), value as i64);
    }
    let mismatches: Vec<_> = expected
        .iter()
        .filter(|(key, value)| from_c.get(*key) != Some(value))
        .map(|(key, value)| format!("{key}: rust {value}, header {:?}", from_c.get(key)))
        .collect();
    assert!(
        mismatches.is_empty(),
        "archsem.h drifted:\n{}",
        mismatches.join("\n")
    );

    // Every object-like constant in the C header has a Rust definition.
    let header = std::fs::read_to_string(manifest_path("include/archsem.h")).unwrap();
    let known: Vec<_> = abi::CONSTANTS.iter().map(|(name, _)| *name).collect();
    let stale: Vec<_> = header
        .lines()
        .filter_map(|line| line.strip_prefix("#define ARCHSEM_"))
        .map(|rest| rest.split_whitespace().next().unwrap())
        .filter(|name| !name.contains('(') && *name != "H" && !known.contains(name))
        .collect();
    assert!(
        stale.is_empty(),
        "archsem.h defines unknown constants: {stale:?}"
    );
}

/// Compile `sources` as one C++17 program linked against `libarchsem`.
#[cfg(unix)]
fn build_cpp(cxx: &str, sources: &[&str], output: &str) -> PathBuf {
    let binary = scratch(output);
    let library = library_dir();
    let mut command = Command::new(cxx);
    command
        .args([
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-pthread",
            "-I",
            INCLUDE,
        ])
        .args(sources.iter().map(|source| manifest_path(source)))
        .arg("-o")
        .arg(&binary)
        .arg(format!("-L{}", library.display()))
        .arg(format!("-Wl,-rpath,{}", library.display()))
        .arg("-larchsem");
    run(&mut command);
    binary
}

#[cfg(unix)]
#[test]
fn cpp_smoke_test_passes_against_the_built_library() {
    let Some(cxx) = compiler("CXX", "c++") else {
        return;
    };
    let binary = build_cpp(&cxx, &["tests/cpp/smoke.cpp"], "smoke");
    // `build_cpp` defines ARCHSEM_CIL_FIXTURE so the smoke test covers CIL too.
    let output = run(&mut Command::new(binary));
    assert!(output.contains("smoke test passed"), "{output}");
}

#[cfg(unix)]
#[test]
fn cpp_examples_build_and_run() {
    let Some(cxx) = compiler("CXX", "c++") else {
        return;
    };
    let lift = build_cpp(&cxx, &["examples/lift.cpp"], "lift");
    let output = run(Command::new(&lift).args(["x86-64", "48", "01", "d8"]));
    assert!(output.contains("add rax,rbx"), "{output}");
    assert!(output.contains("writes: rax"), "{output}");
    assert!(output.contains("control: fallthrough"), "{output}");
    let output = run(Command::new(&lift).args(["aarch64", "43", "00", "00", "b4"]));
    assert!(output.contains("control: branch"), "{output}");

    let emulate = build_cpp(&cxx, &["examples/emulate.cpp"], "emulate");
    let output = run(&mut Command::new(emulate));
    assert!(output.contains("fib(10) = 55"), "{output}");

    let cfg = build_cpp(&cxx, &["examples/cfg.cpp"], "cfg");
    let output = run(&mut Command::new(cfg));
    assert!(output.contains("complete: yes"), "{output}");
    assert!(output.contains("branch block"), "{output}");
}
