//! The `name` custom section and custom-section retention.
//!
//! A release-mode WebAssembly binary carries no relocations and no symbol
//! table; the `name` custom section is normally the only place a function has
//! a name at all. These tests build modules byte by byte so the encoding under
//! test is exactly the one in the specification's appendix, not whatever a
//! producer happened to emit.

use architectura::wasm::WasmModule;

/// A section: id, then the payload's length, then the payload.
fn section(id: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![id];
    out.extend_from_slice(&uleb(payload.len() as u64));
    out.extend_from_slice(payload);
    out
}

fn uleb(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

/// A WebAssembly name: its length, then its UTF-8 bytes.
fn name(text: &str) -> Vec<u8> {
    let mut out = uleb(text.len() as u64);
    out.extend_from_slice(text.as_bytes());
    out
}

/// A vector: the element count, then the concatenated elements.
fn vector(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = uleb(items.len() as u64);
    for item in items {
        out.extend_from_slice(item);
    }
    out
}

/// One `namemap` entry: an index and its name.
fn naming(index: u32, text: &str) -> Vec<u8> {
    let mut out = uleb(u64::from(index));
    out.extend_from_slice(&name(text));
    out
}

/// A `name` subsection: its id, then its length, then its payload.
fn name_subsection(id: u8, payload: &[u8]) -> Vec<u8> {
    section(id, payload)
}

/// A module with one import, one defined function with one local, one global,
/// a complete `name` section, and a `producers` section.
///
/// ```wat
/// (module $demo
///   (import "env" "host_log" (func $host_log (param i32)))
///   (global $counter (mut i32) (i32.const 0))
///   (func $run_it (local $tmp i32)
///     i32.const 7
///     local.set $tmp
///     local.get $tmp
///     call $host_log)
///   (export "run" (func $run_it)))
/// ```
fn named_module() -> Vec<u8> {
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    // (func (param i32)) and (func)
    let types = vector(&[vec![0x60, 0x01, 0x7f, 0x00], vec![0x60, 0x00, 0x00]]);
    out.extend_from_slice(&section(1, &types));

    let mut import = name("env");
    import.extend_from_slice(&name("host_log"));
    import.extend_from_slice(&[0x00, 0x00]); // func, type 0
    out.extend_from_slice(&section(2, &vector(&[import])));

    out.extend_from_slice(&section(3, &vector(&[vec![0x01]]))); // func 1: type 1

    // (mut i32) = 0x00
    out.extend_from_slice(&section(6, &vector(&[vec![0x7f, 0x01, 0x41, 0x00, 0x0b]])));

    let mut export = name("run");
    export.extend_from_slice(&[0x00, 0x01]); // func index 1
    out.extend_from_slice(&section(7, &vector(&[export])));

    let mut body = vector(&[vec![0x01, 0x7f]]); // one i32 local
    body.extend_from_slice(&[
        0x41, 0x07, // i32.const 7
        0x21, 0x00, // local.set 0
        0x20, 0x00, // local.get 0
        0x10, 0x00, // call 0
        0x0b, // end
    ]);
    let mut sized_body = uleb(body.len() as u64);
    sized_body.extend_from_slice(&body);
    out.extend_from_slice(&section(10, &vector(&[sized_body])));

    let mut names = name("name");
    names.extend_from_slice(&name_subsection(0, &name("demo")));
    names.extend_from_slice(&name_subsection(
        1,
        &vector(&[naming(0, "host_log"), naming(1, "run_it")]),
    ));
    let mut locals_of_run_it = uleb(1); // function index 1
    locals_of_run_it.extend_from_slice(&vector(&[naming(0, "tmp")]));
    names.extend_from_slice(&name_subsection(2, &vector(&[locals_of_run_it])));
    names.extend_from_slice(&name_subsection(7, &vector(&[naming(0, "counter")])));
    out.extend_from_slice(&section(0, &names));

    let mut producers = name("producers");
    let mut language = name("language");
    let mut rust = name("Rust");
    rust.extend_from_slice(&name(""));
    language.extend_from_slice(&vector(&[rust]));
    producers.extend_from_slice(&vector(&[language]));
    out.extend_from_slice(&section(0, &producers));

    out
}

#[test]
fn resolves_every_name_subsection() {
    let bytes = named_module();
    let module = WasmModule::parse(&bytes).expect("module parses");
    let names = module.names();

    assert_eq!(names.module.as_deref(), Some("demo"));
    // The function index space puts imports first, so the import is 0.
    assert_eq!(module.function_name(0), Some("host_log"));
    assert_eq!(module.function_name(1), Some("run_it"));
    assert_eq!(module.function_name(2), None);
    assert_eq!(module.local_name(1, 0), Some("tmp"));
    assert_eq!(module.local_name(1, 1), None);
    assert_eq!(module.local_name(0, 0), None);
    assert_eq!(module.global_name(0), Some("counter"));
    assert!(!names.is_empty());
}

#[test]
fn retains_custom_sections_with_their_ranges() {
    let bytes = named_module();
    let module = WasmModule::parse(&bytes).expect("module parses");

    let kinds: Vec<&str> = module
        .custom_sections()
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(kinds, ["name", "producers"]);

    let producers = module
        .custom_section("producers")
        .expect("the producers section is retained");
    // The retained range must address the module's own bytes, so a consumer
    // can read a section this crate does not model (DWARF, dylink.0).
    let payload = &bytes[producers.data_range.clone()];
    assert!(
        payload.windows(4).any(|w| w == b"Rust"),
        "payload range does not cover the section's data"
    );
    assert!(producers.range.start < producers.data_range.start);
    assert!(producers.range.end >= producers.data_range.end);
    assert_eq!(module.custom_section("dylink.0"), None);
}

#[test]
fn a_module_without_a_name_section_reports_no_names() {
    // The same module with both custom sections removed.
    let full = named_module();
    let end_of_code = full
        .windows(5)
        .position(|w| w == [0x00, 0x37, 0x04, b'n', b'a'])
        .expect("the name section starts where the builder put it");
    let stripped = &full[..end_of_code];

    let module = WasmModule::parse(stripped).expect("a module without names still parses");
    assert!(module.names().is_empty());
    assert!(module.custom_sections().is_empty());
    assert_eq!(module.function_name(1), None);
    // Everything semantic is unaffected.
    assert_eq!(module.functions().len(), 2);
    assert!(module.decode_function(1).is_ok());
}

#[test]
fn a_malformed_name_section_keeps_the_module_usable() {
    let mut bytes = named_module();
    // Truncate the function-name subsection's last entry: the `name` section
    // is not covered by validation, so this must cost only the names it ate.
    let marker = bytes
        .windows(6)
        .position(|w| w == b"run_it")
        .expect("the function name is in the encoding");
    bytes[marker - 1] = 0x40; // claim a 64-byte name in a 6-byte tail

    let module = WasmModule::parse(&bytes).expect("a bad name section is not a parse failure");
    assert_eq!(module.function_name(0), Some("host_log"));
    assert_eq!(module.function_name(1), None);
    assert_eq!(module.global_name(0), Some("counter"));
}

#[test]
fn inventories_every_section_with_its_range() {
    let bytes = named_module();
    let module = WasmModule::parse(&bytes).expect("module parses");

    let listed: Vec<(u8, &str)> = module
        .sections()
        .iter()
        .map(|s| (s.id, s.name.as_str()))
        .collect();
    assert_eq!(
        listed,
        [
            (1, "type"),
            (2, "import"),
            (3, "function"),
            (6, "global"),
            (7, "export"),
            (10, "code"),
            (0, "name"),
            (0, "producers"),
        ]
    );

    // Ranges must be in the module's own bytes, ordered, and non-overlapping.
    let mut previous = 0usize;
    for section in module.sections() {
        assert!(section.range.start >= previous, "{} overlaps", section.name);
        assert!(section.range.end <= bytes.len());
        previous = section.range.end;
    }
}

#[test]
fn imports_and_exports_carry_their_own_offsets() {
    let bytes = named_module();
    let module = WasmModule::parse(&bytes).expect("module parses");

    let import = &module.imports()[0];
    assert_eq!(import.module, "env");
    assert_eq!(import.name, "host_log");
    // The offset addresses this entry's own encoding, so the name it declares
    // is right there.
    assert_eq!(&bytes[import.offset..import.offset + 4], b"\x03env");

    let export = &module.exports()[0];
    assert_eq!(export.name, "run");
    assert_eq!(&bytes[export.offset..export.offset + 4], b"\x03run");

    // Both live inside the section the inventory reports for them.
    let import_section = module.sections().iter().find(|s| s.id == 2).unwrap();
    assert!(import_section.range.contains(&import.offset));
    let export_section = module.sections().iter().find(|s| s.id == 7).unwrap();
    assert!(export_section.range.contains(&export.offset));
}
