# Asem support for Zed

This directory is the [Zed](https://zed.dev) extension that registers the
**Asem** language and starts `archsem-lsp`, the Asem
language server.

The extension is deliberately thin. Everything shown for a `.asem` buffer —
diagnostics from the canonical verifier, hovers with verified slot and op
counts, completion, and the syntax highlighting itself — comes from
`archsem-lsp`. All the extension does is find that binary.

## Install

```powershell
pwsh -File editors/zed/asem/install.ps1
```

The script builds the language server (`cargo build --release -p archsem-lsp`)
and the extension (`cargo build --release --target wasm32-wasip2`), then copies
the extension into Zed's `extensions/installed/asem` directory. Restart Zed
afterwards, or run **zed: reload extensions** from the command palette.

Prerequisites: `rustup target add wasm32-wasip2`.

To work on the extension itself instead, run **zed: install dev extension** from
the command palette and pick this directory. Zed then builds it on every reload,
which the copy-based install does not.

## Zed settings

Two settings matter, both of which the install script leaves to you:

```jsonc
{
  "languages": {
    "Asem": {
      // Asem has no tree-sitter grammar, so every highlight comes from the
      // server's semantic tokens. "full" is correct here; "combined" would
      // layer them over a grammar that does not exist.
      "semantic_tokens": "full",
      // Shows the slot each `let` binding is allocated.
      "inlay_hints": { "enabled": true }
    }
  }
}
```

Without `semantic_tokens`, Zed never asks the server for tokens and a `.asem`
buffer renders unhighlighted — the server is working, but nothing has asked it
to colour anything.

## Finding the server

The extension looks for `archsem-lsp` in this order:

1. `lsp.archsem-lsp.binary.path` in your Zed settings — set this if you edit
   `.asem` files outside an Architectura checkout;
2. `target/release/archsem-lsp[.exe]`, then `target/debug/...`, under the
   worktree root, so a checkout works with no configuration;
3. `archsem-lsp` on `PATH`.

You can also pass arguments through `lsp.archsem-lsp.binary.arguments`. The one
worth knowing is `--trace FILE`, which appends every request the editor makes to
`FILE`; when a feature does not appear, it answers whether Zed asked for it.

## Layout

| Path | Purpose |
|-|-|
| `extension.toml` | Extension manifest; declares the language and the server. |
| `src/lib.rs` | Locates the `archsem-lsp` binary. |
| `languages/asem/config.toml` | Language name, `.asem` suffix, comments, brackets. No `grammar`. |
| `languages/asem/semantic_token_rules.json` | Maps the server's token types to theme styles. |
