use std::{collections::HashSet, env, fmt::Write, fs, path::PathBuf};

fn main() {
    let mut names = HashSet::new();
    let mut words = HashSet::new();
    let mut table = String::from("static FORMS: &[Form] = &[\n");
    for (file, memory) in [
        ("catalog.def", false),
        ("memory.def", true),
        ("integer-extra.def", false),
        ("scalar-extra.def", false),
        ("vector-extra.def", false),
        ("alias-extra.def", false),
        ("memory-extra.def", true),
        ("apple-extra.def", false),
    ] {
        println!("cargo:rerun-if-changed={file}");
        for line in fs::read_to_string(file).unwrap().lines().map(str::trim) {
            if !line.starts_with("OP(") {
                assert!(
                    line.is_empty()
                        || line.starts_with("//")
                        || line.starts_with("/*")
                        || line.starts_with('*'),
                    "unexpected catalog line {line}"
                );
                continue;
            }
            let (entry, _) = line[3..].split_once(')').expect("OP(name, word)");
            let (name, word) = entry.split_once(',').unwrap();
            let name = name.trim();
            let word = u32::from_str_radix(word.trim().strip_prefix("0x").unwrap(), 16).unwrap();
            assert!(
                names.insert(name.to_owned()) && words.insert(word),
                "duplicate {line}"
            );
            writeln!(
                table,
                "Form {{ name: {name:?}, word: {word}, memory: {memory} }},"
            )
            .unwrap();
        }
    }
    table.push_str("];\n");
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("forms.rs"),
        table,
    )
    .unwrap();
    println!("cargo:rustc-check-cfg=cfg(native_worker)");
    if env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64"
        && matches!(
            env::var("CARGO_CFG_TARGET_OS").unwrap().as_str(),
            "linux" | "macos"
        )
        && env::var("CARGO_CFG_TARGET_ENDIAN").unwrap() == "little"
    {
        println!("cargo:rustc-cfg=native_worker");
        cc::Build::new()
            .files(["native.c", "memory.c"])
            .compile("arm64_probes");
    }
    for file in ["native.c", "memory.c"] {
        println!("cargo:rerun-if-changed={file}");
    }
}
