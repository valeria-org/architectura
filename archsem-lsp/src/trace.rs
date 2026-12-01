//! An opt-in log of the traffic the server sees.
//!
//! A language server is driven by an editor, so when something does not appear
//! in one the first question is always whether the request was ever made. This
//! answers it without a debugger: pass `--trace <path>` and every inbound
//! method plus the outcome of every compile is appended there.
//!
//! It is off unless asked for, and every write failure is ignored: tracing must
//! never be able to take down the session it is meant to explain.

use std::io::Write;
use std::path::{Path, PathBuf};

/// Where to append trace lines, if anywhere.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    path: Option<PathBuf>,
}

impl Trace {
    /// A trace that writes nothing.
    #[must_use]
    pub const fn off() -> Self {
        Self { path: None }
    }

    /// A trace appending to `path`.
    ///
    /// It appends rather than truncates because an editor runs one server per
    /// worktree, and several of them are pointed at the same `--trace` path by
    /// one settings entry. Truncating would mean each new session silently
    /// erased the sessions already being recorded.
    #[must_use]
    pub fn to_file(path: impl AsRef<Path>) -> Self {
        let trace = Self {
            path: Some(path.as_ref().to_path_buf()),
        };
        trace.line(&format!("--- session, pid {} ---", std::process::id()));
        trace
    }

    #[must_use]
    pub const fn is_on(&self) -> bool {
        self.path.is_some()
    }

    /// Append one line. Silently does nothing when tracing is off.
    pub fn line(&self, message: &str) {
        let Some(path) = &self.path else { return };
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
        {
            let _ = writeln!(file, "{message}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_off_trace_writes_nothing_and_cannot_fail() {
        let trace = Trace::off();
        assert!(!trace.is_on());
        trace.line("ignored");
    }

    /// Two servers pointed at one path must both survive in it. Each opens its
    /// own `Trace`, and neither may erase the other's lines.
    #[test]
    fn concurrent_sessions_append_rather_than_erase_each_other() {
        let path = std::env::temp_dir().join("archsem-lsp-trace-test.log");
        let _ = std::fs::remove_file(&path);

        let first = Trace::to_file(&path);
        first.line("from the first server");
        let second = Trace::to_file(&path);
        second.line("from the second server");
        first.line("the first server is still running");

        let contents = std::fs::read_to_string(&path).expect("read back");
        assert_eq!(contents.matches("--- session, pid ").count(), 2);
        assert!(contents.contains("from the first server"), "{contents}");
        assert!(contents.contains("from the second server"), "{contents}");
        assert!(
            contents.contains("the first server is still running"),
            "{contents}"
        );
        let _ = std::fs::remove_file(&path);
    }
}
