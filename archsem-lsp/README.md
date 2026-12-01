# archsem-lsp — the Asem language server

`archsem-lsp` is the editor front end for Asem (`semantics/ASEM_SPEC.md` in the
[Architectura repository](https://github.com/valeria-org/architectura)). It
links `archsem-lang` — the same compiler `archsemc` drives —
so what an editor shows is what the compiler and the canonical `archsem-core`
verifier actually say, not a second opinion from a second grammar.

Like `archsem-gen` and `archsemc` it is a host tool: a workspace member, but not
a default member, so a plain `cargo build` never touches it.

```bash
cargo build --release -p archsem-lsp
```

For the editor side, see `editors/zed/asem`.

## What it provides

| Feature | Source of truth |
|-|-|
| Diagnostics | `archsem_lang::compile` — lex, parse, lower, and the canonical verifier. A rejected program is underlined at the compiler's own span, with its notes. |
| Hover | The catalog in `vocab.rs` for keywords and operators; the AST for items and bindings; the *verifier* for a program's slot count, op count, route, compound phases, and deferred proof obligations. |
| Completion | Position in the grammar. After `binop` you get binary operators, inside `bits< >` symbolic widths and the enclosing template's width parameters, after `read reg` the declared registers, after a `program`'s `=` the templates in the file. |
| Go to definition, references, rename, highlight | The AST, scoped the way Asem scopes: a top-level name across the file, a binding inside its own body. |
| Document and workspace symbols | Items, with each body's bindings as children labelled by slot. |
| Inlay hints | The slot each `let` binding is allocated (§8), including which re-bindings update a slot in place. |
| Formatting | Byte-identical to `archsemc fmt`, so the editor and `archsemc fmt --check` can never disagree. |
| Semantic tokens | The whole of syntax highlighting: Asem has no tree-sitter grammar, so this is the only source an editor has. |

## Three design decisions

**Compilation runs in a child process.** `archsem-lang`'s lowering leaks its op
arrays into process-lifetime storage — correct for a one-shot CLI, unbounded
growth for a server that recompiles a buffer for hours. A batch compiler is also
allowed to panic on input no author would write, and a language server is not
allowed to disappear when it does. Re-executing this binary as
`archsem-lsp --check-json NAME` confines both. A check that could not run is
reported as a failed check, never as a clean file.

**A parse failure does not blank the file.** A parser is all-or-nothing and a
buffer being edited is usually rejected — the moment you type `read reg ` the
file no longer parses. `index::skeleton` recovers the declared items and `let`
bindings from a token walk, so completion and navigation keep working through an
incomplete construct. It is not a second parser: the index is flagged unparsed,
and the features that would mislead if wrong check that flag.

**Slot numbers are corroborated before they are shown.** The sequential slot
model of §8 is re-derived here because the compiler does not expose it per-`let`.
Inlay hints appear only when the server's slot count for an item matches the
count the verifier computed for every program built from it. A slot number the
compiler would disagree with is worse than no slot number.

## Debugging

`--trace FILE` appends every inbound request to `FILE`. When a feature does not
appear in an editor, the first question is whether the editor ever asked for it,
and this answers it without a debugger.

```bash
archsem-lsp --trace /tmp/asem-lsp.log
```

The keyword catalog in `vocab.rs` is the one hand-maintained table, and it exists
because Asem's keywords are *contextual*: the lexer emits every keyword as a
plain identifier and the parser recognizes it by position, so there is no table
inside the compiler for an editor to read. Its `vocabulary_matches_the_parser`
test pins every word the parser dispatches on.

## License

Licensed under the MIT License.
