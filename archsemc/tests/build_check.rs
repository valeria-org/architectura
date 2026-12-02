//! `archsemc build --check` against a checked-in module, end to end.
//!
//! The interesting case is the one that used to pass: a `features()`-only form
//! edit changes no program, so the module body is byte-identical and only the
//! form catalog is stale. A body-scoped comparison reports that file as
//! current; the complete-file comparison must not.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SOURCE: &str = r#"language asem 1.0;
module x86.build_check;

pattern move_gpr {
    let value = read operand 1 : bits<64>;
    write operand 0 <- value;
    finish fallthrough;
}

form MOV_R64_RM64 for move_gpr {
    decoder "Mov_r64_rm64";
    family legacy;
    modes(64);
    features(avx);
    lowering copy;
    operand 0 write reg gpr : bits<64>;
    operand 1 read rm gpr : bits<64>;
}
"#;

/// A scratch directory removed when the test ends, however it ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "archsemc-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create scratch directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn archsemc(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_archsemc"))
        .args(arguments)
        .output()
        .expect("archsemc must run")
}

fn build(flag: &str, source: &Path, out: &Path) -> Output {
    archsemc(&[
        "build",
        "--emit",
        "rust",
        "--out",
        out.to_str().expect("utf-8 path"),
        flag,
        source.to_str().expect("utf-8 path"),
    ])
}

#[test]
fn a_features_only_edit_fails_check_naming_the_stale_catalog() {
    let scratch = Scratch::new("features");
    let source = scratch.path().join("build_check.asem");
    let out = scratch.path().join("build_check_programs.rs");
    std::fs::write(&source, SOURCE).expect("write source");

    let written = build("--write", &source, &out);
    assert!(
        written.status.success(),
        "{}",
        String::from_utf8_lossy(&written.stderr)
    );
    let checked = build("--check", &source, &out);
    assert!(
        checked.status.success(),
        "a freshly written module must check clean: {}",
        String::from_utf8_lossy(&checked.stderr)
    );

    // The edit a body comparison cannot see: no micro-op changes, so every
    // program, route, and generated test is byte-identical.
    std::fs::write(&source, SOURCE.replace("features(avx);", "features(avx2);"))
        .expect("rewrite source");
    let stale = build("--check", &source, &out);
    assert!(
        !stale.status.success(),
        "a stale form catalog must fail --check"
    );
    let message = String::from_utf8_lossy(&stale.stderr);
    assert!(
        message.contains("form catalog differs"),
        "the failure must name the stale section: {message}"
    );
    assert!(
        !message.contains("module body"),
        "only the catalog moved: {message}"
    );

    let rewritten = build("--write", &source, &out);
    assert!(rewritten.status.success());
    assert!(build("--check", &source, &out).status.success());
}

#[test]
fn a_hand_edited_provenance_header_fails_check() {
    let scratch = Scratch::new("header");
    let source = scratch.path().join("build_check.asem");
    let out = scratch.path().join("build_check_programs.rs");
    std::fs::write(&source, SOURCE).expect("write source");
    assert!(build("--write", &source, &out).status.success());

    let generated = std::fs::read_to_string(&out).expect("read generated module");
    std::fs::write(
        &out,
        generated.replace(
            "build_check.asem",
            "architectura/semantics/x86/build_check.asem",
        ),
    )
    .expect("rewrite generated module");

    let stale = build("--check", &source, &out);
    assert!(
        !stale.status.success(),
        "a banner naming a different source spelling must fail --check"
    );
    assert!(
        String::from_utf8_lossy(&stale.stderr).contains("provenance header differs"),
        "{}",
        String::from_utf8_lossy(&stale.stderr)
    );
}
