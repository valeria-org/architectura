//! No store route approximates a write-permission check with a read.
//!
//! An instruction whose memory destination faults as a whole although some of
//! its bytes are left unwritten (EVEX `E##NF` masked stores, the unwritten
//! reserved/software bytes of FXSAVE and FNSTENV/FNSAVE, ENTER's final
//! stack-top check) must check those bytes with `probe_write` /
//! `IrEmitter::probe_write`: a read reports a read access and misses a
//! read-only page, and a read followed by a rewrite of the same value adds a
//! store event the architecture does not make. This audit scans the Asem
//! sources and the hand-written lifter for both idioms:
//!
//! * Asem: a `load`/`load_cond` whose result is never used, in a body that
//!   stores (a read standing in for a write probe), and a `store`/`store_cond`
//!   writing back a value just loaded from the same address (a rewrite
//!   probe);
//! * Rust: a function that emits a store and also a discarded load
//!   (`let _ = load…`) or a `ProbeIntent::Read` probe.

use std::fs;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == ext))
        .collect();
    out.sort();
    out
}

/// Strip `//` comments.
fn code(line: &str) -> &str {
    line.split("//").next().unwrap_or("")
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn mentions(text: &str, name: &str) -> bool {
    text.match_indices(name).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let after = text[at + name.len()..].chars().next();
        !before.is_some_and(is_ident) && !after.is_some_and(is_ident)
    })
}

/// `(name, address)` of `let name = load(address…` / `load_cond(address…`.
fn load_binding(line: &str) -> Option<(&str, &str)> {
    let rest = line.trim().strip_prefix("let ")?;
    let (name, rhs) = rest.split_once('=')?;
    let rhs = rhs.trim();
    let args = rhs
        .strip_prefix("load_cond(")
        .or_else(|| rhs.strip_prefix("load("))?;
    let address = args.split([',', ')']).next()?.trim();
    // `let name @slot(n) = …` pins a slot; the binding is the identifier.
    let name = name.split(['@', ' ', '\t']).next()?.trim();
    Some((name, address))
}

/// `(address, value)` of `store(address, value…` / `store_cond(…`.
fn store_args(line: &str) -> Option<(&str, &str)> {
    let line = line.trim();
    let args = line
        .strip_prefix("store_cond(")
        .or_else(|| line.strip_prefix("store("))?;
    let mut parts = args.split([',', ')']);
    Some((parts.next()?.trim(), parts.next()?.trim()))
}

/// Top-level bodies: a `template`/`semantics`/`fn` header starts a new body.
fn bodies(lines: &[&str], starts: &[&str]) -> Vec<(usize, usize)> {
    let heads: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| starts.iter().any(|s| l.starts_with(s)))
        .map(|(i, _)| i)
        .collect();
    heads
        .iter()
        .enumerate()
        .map(|(n, &h)| (h, heads.get(n + 1).copied().unwrap_or(lines.len())))
        .collect()
}

fn asem_violations(path: &Path, text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().map(code).collect();
    let mut out = Vec::new();
    let heads = [
        "template ",
        "program ",
        "subprogram ",
        "fragment ",
        "pattern ",
        "atomic ",
        "form ",
    ];
    for (start, end) in bodies(&lines, &heads) {
        let body = &lines[start..end];
        let stores = body.iter().any(|l| store_args(l).is_some());
        for (i, line) in body.iter().enumerate() {
            let Some((name, address)) = load_binding(line) else {
                continue;
            };
            let used = body[i + 1..].iter().any(|l| mentions(l, name));
            if !used && stores {
                out.push(format!(
                    "{}:{}: discarded `{name}` read in a storing body (use probe_write)",
                    path.display(),
                    start + i + 1
                ));
            }
            // A store of the loaded value, unchanged (no rebinding in
            // between), back to the address it came from.
            for (j, later) in body[i + 1..].iter().enumerate() {
                let rebinds = later.trim().strip_prefix("let ").is_some_and(|rest| {
                    rest.split(['=', '@', ' ']).next().map(str::trim) == Some(name)
                });
                if rebinds {
                    break;
                }
                if let Some((at, value)) = store_args(later)
                    && at == address
                    && value == name
                {
                    out.push(format!(
                        "{}:{}: `{name}` read from `{address}` and stored back (use probe_write)",
                        path.display(),
                        start + i + j + 2
                    ));
                }
            }
        }
    }
    out
}

fn rust_violations(path: &Path, text: &str) -> Vec<String> {
    // Unit tests at the end of a file are not lifter code.
    let text = text.split("#[cfg(test)]").next().unwrap_or(text);
    let lines: Vec<&str> = text.lines().map(code).collect();
    let mut out = Vec::new();
    let starts = ["fn ", "pub fn ", "pub(crate) fn ", "pub(super) fn "];
    for (start, end) in bodies(&lines, &starts) {
        let body = &lines[start..end];
        let stores = body
            .iter()
            .any(|l| l.contains("emitter.store") || l.trim_start().starts_with("store(ctx"));
        if !stores {
            continue;
        }
        for (i, line) in body.iter().enumerate() {
            let t = line.trim();
            let discarded = t.starts_with("let _ = load")
                || t.starts_with("let _ = ctx.emitter.load")
                || t.contains("ProbeIntent::Read");
            if discarded {
                out.push(format!(
                    "{}:{}: read probe in a storing function (use probe_write)",
                    path.display(),
                    start + i + 1
                ));
            }
        }
    }
    out
}

#[test]
fn no_read_or_rewrite_write_probe_idiom_remains() {
    let root = repo();
    let mut violations = Vec::new();
    let asem = files(&root.join("architectura/semantics/x86"), "asem");
    assert!(!asem.is_empty());
    for path in &asem {
        let text = fs::read_to_string(path).unwrap();
        violations.extend(asem_violations(path, &text));
    }
    let src = files(&root.join("architectura/src/x86"), "rs");
    assert!(!src.is_empty());
    for path in &src {
        let text = fs::read_to_string(path).unwrap();
        violations.extend(rust_violations(path, &text));
    }
    assert!(violations.is_empty(), "{}", violations.join("\n"));
}

#[test]
fn audit_detects_both_idioms() {
    let read_probe = "template t() {\n    let p = load(a) : bits<8>;\n    store(b, v);\n}\n";
    assert_eq!(asem_violations(Path::new("x"), read_probe).len(), 1);
    let rewrite =
        "template t() {\n    let v = load_cond(a, c) : bits<8>;\n    store_cond(a, v, c);\n}\n";
    assert_eq!(asem_violations(Path::new("x"), rewrite).len(), 1);
    let clean = "template t() {\n    probe_write(a) : bits<8>;\n    store(a, v);\n}\n";
    assert!(asem_violations(Path::new("x"), clean).is_empty());
    // A slot-pinned load whose value is stored elsewhere is a real transfer.
    let transfer = "program p {\n    let v @slot(1) = load(a) : bits<8>;\n    store(b, v);\n}\n";
    assert!(asem_violations(Path::new("x"), transfer).is_empty());
    // A read-modify-write rebinds the value before storing it back.
    let rmw = "template t() {\n    let v = load(a) : bits<8>;\n    let v = binop add(v, one) : bits<8>;\n    store(a, v);\n}\n";
    assert!(asem_violations(Path::new("x"), rmw).is_empty());
    let rust = "fn f() {\n    let _ = load(ctx, base, 0, 8);\n    store(ctx, &base, 0, v, 8);\n}\n";
    assert_eq!(rust_violations(Path::new("x"), rust).len(), 1);
}
