//! The Asem language server.
//!
//! `archsem-lsp` gives an editor the same view of a `.asem` file that
//! `archsemc` has: the compiler's own lexer and parser drive navigation, and the
//! compiler's own lowering and canonical verifier drive diagnostics. Nothing
//! here re-implements the grammar.
//!
//! Layout:
//!
//! * [`scan`] — a never-failing re-scan used for the half-typed buffers an
//!   editor sees, and the only thing hover, completion, and highlighting need to
//!   locate a construct.
//! * [`index`] — the symbol index, built from `architectura_lang`'s AST.
//! * [`check`] — the authoritative compile, run in a child process.
//! * [`vocab`] — the documented keyword catalog, which the compiler does not
//!   have because its keywords are contextual.
//! * [`complete`], [`server`] — the protocol surface.
//! * [`trace`] — the opt-in `--trace` log of what the editor actually asks for.

pub mod check;
pub mod complete;
pub mod index;
pub mod scan;
pub mod server;
pub mod text;
pub mod trace;
pub mod vocab;
