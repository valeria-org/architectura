//! Zed extension registering the Asem language and the `archsem-lsp` server.
//!
//! The extension itself is deliberately thin: everything an editor shows for a
//! `.asem` file — diagnostics, hovers, completion, and (because Asem has no
//! tree-sitter grammar) syntax highlighting via semantic tokens — comes from
//! `archsem-lsp`, which links the real Asem compiler. All this crate does is
//! find that binary.

use zed_extension_api::{self as zed, LanguageServerId, Result, Worktree};

struct AsemExtension;

impl zed::Extension for AsemExtension {
    fn new() -> Self {
        Self
    }

    fn language_server_command(
        &mut self,
        server_id: &LanguageServerId,
        worktree: &Worktree,
    ) -> Result<zed::Command> {
        let (command, mut args) = resolve(server_id, worktree)?;
        args.retain(|argument| !argument.is_empty());
        Ok(zed::Command {
            command,
            args,
            env: worktree.shell_env(),
        })
    }
}

/// Find `archsem-lsp`, in order of how explicit the choice is:
///
/// 1. an explicit `lsp.archsem-lsp.binary.path` in the user's Zed settings;
/// 2. a build inside the worktree, so a checkout of Architectura works with no
///    configuration and no install step;
/// 3. `archsem-lsp` on `PATH`.
fn resolve(server_id: &LanguageServerId, worktree: &Worktree) -> Result<(String, Vec<String>)> {
    if let Ok(settings) = zed::settings::LspSettings::for_worktree(server_id.as_ref(), worktree) {
        if let Some(binary) = settings.binary {
            if let Some(path) = binary.path {
                return Ok((path, binary.arguments.unwrap_or_default()));
            }
        }
    }

    let root = worktree.root_path();
    for profile in ["release", "debug"] {
        for name in ["archsem-lsp.exe", "archsem-lsp"] {
            let candidate = format!("{root}/target/{profile}/{name}");
            if std::fs::metadata(&candidate).is_ok() {
                return Ok((candidate, Vec::new()));
            }
        }
    }

    worktree
        .which("archsem-lsp")
        .map(|path| (path, Vec::new()))
        .ok_or_else(|| {
            "archsem-lsp was not found. Build it with `cargo build --release -p archsem-lsp` \
             inside your Architectura checkout, put it on PATH, or set \
             `lsp.archsem-lsp.binary.path` in your Zed settings."
                .to_string()
        })
}

zed::register_extension!(AsemExtension);
