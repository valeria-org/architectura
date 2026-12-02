//! Layout-independent checks on emitted Rust.
//!
//! `prettyplease` decides where an emitted item breaks across lines, so these
//! checks compare tokens rather than layout: whitespace is dropped, and so is
//! the trailing comma a literal gains before its closing delimiter when it is
//! broken across lines. A needle's own trailing comma (written to mark the end
//! of an element) is dropped too.

// Each test file includes this module as its own copy and uses a subset of it.
#![allow(dead_code)]

/// Whether emitted `rust` contains `needle`, ignoring layout.
pub fn contains(rust: &str, needle: &str) -> bool {
    compact(rust).contains(compact(needle).trim_end_matches(','))
}

/// How many times `needle` occurs in emitted `rust`, ignoring layout.
pub fn count(rust: &str, needle: &str) -> usize {
    compact(rust)
        .matches(compact(needle).trim_end_matches(','))
        .count()
}

fn compact(rust: &str) -> String {
    let squashed: String = rust.split_whitespace().collect();
    squashed
        .replace(",}", "}")
        .replace(",)", ")")
        .replace(",]", "]")
}
