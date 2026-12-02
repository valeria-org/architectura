//! The Language Server Protocol front end.
//!
//! One rule shapes the whole design: *the compiler is the authority*. Anything
//! that can be answered by parsing with `architectura_lang` is answered that way, and
//! anything that requires lowering and verification is delegated to a child
//! process running the real compiler (see [`crate::check`]). The server's own
//! logic is limited to what no compiler stage exposes — locating the construct
//! under a cursor, and the sequential slot numbering of §8, which is corroborated
//! against the verifier's slot count before it is ever shown.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};
use lsp_server::{Connection, ExtractError, Message, Request, RequestId, Response};
use lsp_types::notification::Notification as _;
use lsp_types::request::Request as _;
use lsp_types::{
    CompletionOptions, CompletionParams, CompletionResponse, Diagnostic, DiagnosticSeverity,
    DidChangeTextDocumentParams, DidCloseTextDocumentParams, DidOpenTextDocumentParams,
    DocumentFormattingParams, DocumentHighlight, DocumentHighlightKind, DocumentHighlightParams,
    DocumentSymbol, DocumentSymbolParams, DocumentSymbolResponse, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverContents, HoverParams, HoverProviderCapability, InlayHint,
    InlayHintLabel, InlayHintParams, Location, MarkupContent, MarkupKind, OneOf, Position,
    PublishDiagnosticsParams, Range, ReferenceParams, RenameParams, SemanticToken,
    SemanticTokenModifier, SemanticTokenType, SemanticTokens, SemanticTokensFullOptions,
    SemanticTokensLegend, SemanticTokensOptions, SemanticTokensParams, SemanticTokensResult,
    SemanticTokensServerCapabilities, ServerCapabilities, SymbolInformation,
    TextDocumentSyncCapability, TextDocumentSyncKind, TextEdit, Url, WorkspaceEdit,
    WorkspaceSymbolParams, WorkspaceSymbolResponse,
};

use crate::check::{check, CheckResult};
use crate::index::{self, Index, Symbol, SymbolKind};
use crate::scan::{self, RawKind, RawTok};
use crate::text::LineIndex;
use crate::trace::Trace;
use crate::vocab::{self, Group};

/// The semantic-token legend, in the order the protocol indexes it.
const TOKEN_TYPES: &[SemanticTokenType] = &[
    SemanticTokenType::KEYWORD,
    SemanticTokenType::TYPE,
    SemanticTokenType::FUNCTION,
    SemanticTokenType::VARIABLE,
    SemanticTokenType::PARAMETER,
    SemanticTokenType::PROPERTY,
    SemanticTokenType::NUMBER,
    SemanticTokenType::STRING,
    SemanticTokenType::COMMENT,
    SemanticTokenType::OPERATOR,
    SemanticTokenType::NAMESPACE,
    SemanticTokenType::ENUM_MEMBER,
    SemanticTokenType::DECORATOR,
];

const TOKEN_MODIFIERS: &[SemanticTokenModifier] = &[
    SemanticTokenModifier::DECLARATION,
    SemanticTokenModifier::DEFAULT_LIBRARY,
];

mod token {
    pub const KEYWORD: u32 = 0;
    pub const TYPE: u32 = 1;
    pub const FUNCTION: u32 = 2;
    pub const VARIABLE: u32 = 3;
    pub const PARAMETER: u32 = 4;
    pub const PROPERTY: u32 = 5;
    pub const NUMBER: u32 = 6;
    pub const STRING: u32 = 7;
    pub const COMMENT: u32 = 8;
    pub const OPERATOR: u32 = 9;
    pub const NAMESPACE: u32 = 10;
    pub const ENUM_MEMBER: u32 = 11;
    pub const DECORATOR: u32 = 12;

    pub const MOD_DECLARATION: u32 = 1;
    pub const MOD_DEFAULT_LIBRARY: u32 = 2;
}

/// One open buffer, plus everything derived from it.
pub struct Document {
    pub text: String,
    pub version: i32,
    pub lines: LineIndex,
    pub tokens: Vec<RawTok>,
    pub index: Index,
    /// The most recent verdict from the compiler, if one has come back yet.
    pub check: Option<CheckResult>,
}

impl Document {
    #[must_use]
    pub fn new(text: String, version: i32) -> Self {
        let lines = LineIndex::new(&text);
        let tokens = scan::scan(&text);
        let index = parse_index(&text, &tokens);
        Self {
            text,
            version,
            lines,
            tokens,
            index,
            check: None,
        }
    }

    fn offset(&self, position: Position) -> usize {
        self.lines.offset(&self.text, position)
    }

    fn range(&self, span: architectura_lang::Span) -> Range {
        self.lines.range(&self.text, span)
    }

    /// The identifier under the cursor, if there is one.
    fn word_at(&self, offset: usize) -> Option<&RawTok> {
        let index = scan::token_covering(&self.tokens, offset)?;
        (self.tokens[index].kind == RawKind::Ident).then(|| &self.tokens[index])
    }
}

/// Index a buffer, preferring the compiler's AST and falling back to a token
/// walk when the buffer does not parse — which, mid-edit, is the common case.
///
/// The parse runs under `catch_unwind` because the parser is a batch component:
/// a half-typed buffer is input it was never asked to survive, and a server that
/// disappears on one is worse than one that degrades.
fn parse_index(text: &str, tokens: &[RawTok]) -> Index {
    let parsed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let lexed = architectura_lang::lexer::lex(text).ok()?;
        let file = architectura_lang::parser::parse(&lexed).ok()?;
        Some(index::build(&file, text, tokens))
    }));
    parsed
        .ok()
        .flatten()
        .unwrap_or_else(|| index::skeleton(text, tokens))
}

struct CheckRequest {
    uri: Url,
    name: String,
    text: String,
    version: i32,
}

struct CheckDone {
    uri: Url,
    version: i32,
    result: CheckResult,
}

/// Run the server over stdio until the client shuts it down.
///
/// # Errors
/// Returns the transport error if the connection fails.
pub fn run(trace: Trace) -> Result<(), Box<dyn std::error::Error + Sync + Send>> {
    let (connection, io_threads) = Connection::stdio();
    let capabilities = serde_json::to_value(capabilities())?;
    let initialize = connection.initialize(capabilities)?;
    let roots = workspace_roots(&initialize);
    trace.line(&format!(
        "initialized with {} workspace root(s)",
        roots.len()
    ));

    let (request_tx, request_rx) = crossbeam_channel::unbounded::<CheckRequest>();
    let (done_tx, done_rx) = crossbeam_channel::unbounded::<CheckDone>();
    let worker = std::thread::Builder::new()
        .name("asem-check".to_string())
        .spawn(move || check_worker(&request_rx, &done_tx))?;

    let mut server = ServerState {
        documents: HashMap::new(),
        roots,
        requests: request_tx,
        trace,
    };
    let outcome = server.main_loop(&connection, &done_rx);

    // Order matters on the way out. Dropping the server closes the request
    // channel, which lets the check worker finish; dropping the connection
    // releases the last clone of the writer's sender, without which
    // `io_threads.join` waits on a writer that can never see a disconnect.
    drop(server);
    let _ = worker.join();
    drop(connection);
    io_threads.join()?;
    outcome
}

fn capabilities() -> ServerCapabilities {
    ServerCapabilities {
        text_document_sync: Some(TextDocumentSyncCapability::Kind(TextDocumentSyncKind::FULL)),
        hover_provider: Some(HoverProviderCapability::Simple(true)),
        completion_provider: Some(CompletionOptions {
            trigger_characters: Some(vec![
                " ".to_string(),
                "<".to_string(),
                "(".to_string(),
                ":".to_string(),
                "@".to_string(),
                ".".to_string(),
            ]),
            ..CompletionOptions::default()
        }),
        definition_provider: Some(OneOf::Left(true)),
        references_provider: Some(OneOf::Left(true)),
        document_highlight_provider: Some(OneOf::Left(true)),
        document_symbol_provider: Some(OneOf::Left(true)),
        workspace_symbol_provider: Some(OneOf::Left(true)),
        document_formatting_provider: Some(OneOf::Left(true)),
        rename_provider: Some(OneOf::Left(true)),
        inlay_hint_provider: Some(OneOf::Left(true)),
        semantic_tokens_provider: Some(SemanticTokensServerCapabilities::SemanticTokensOptions(
            SemanticTokensOptions {
                legend: SemanticTokensLegend {
                    token_types: TOKEN_TYPES.to_vec(),
                    token_modifiers: TOKEN_MODIFIERS.to_vec(),
                },
                full: Some(SemanticTokensFullOptions::Bool(true)),
                ..SemanticTokensOptions::default()
            },
        )),
        ..ServerCapabilities::default()
    }
}

fn workspace_roots(initialize: &serde_json::Value) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(folders) = initialize
        .get("workspaceFolders")
        .and_then(|v| v.as_array())
    {
        for folder in folders {
            if let Some(uri) = folder.get("uri").and_then(|v| v.as_str())
                && let Ok(url) = Url::parse(uri)
                && let Ok(path) = url.to_file_path()
            {
                roots.push(path);
            }
        }
    }
    if roots.is_empty()
        && let Some(uri) = initialize.get("rootUri").and_then(|v| v.as_str())
        && let Some(path) = Url::parse(uri).ok().and_then(|url| url.to_file_path().ok())
    {
        roots.push(path);
    }
    roots
}

/// Debounce, then run every pending buffer through the real compiler.
fn check_worker(requests: &Receiver<CheckRequest>, done: &Sender<CheckDone>) {
    let mut pending: HashMap<Url, CheckRequest> = HashMap::new();
    loop {
        if pending.is_empty() {
            match requests.recv() {
                Ok(request) => {
                    pending.insert(request.uri.clone(), request);
                }
                Err(_) => return,
            }
        }
        // Coalesce the burst of edits a typist produces into one compile.
        loop {
            match requests.recv_timeout(Duration::from_millis(250)) {
                Ok(request) => {
                    pending.insert(request.uri.clone(), request);
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => break,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
            }
        }
        for (uri, request) in pending.drain() {
            let result = check(&request.name, &request.text);
            if done
                .send(CheckDone {
                    uri,
                    version: request.version,
                    result,
                })
                .is_err()
            {
                return;
            }
        }
    }
}

struct ServerState {
    documents: HashMap<Url, Document>,
    roots: Vec<PathBuf>,
    requests: Sender<CheckRequest>,
    trace: Trace,
}

impl ServerState {
    fn main_loop(
        &mut self,
        connection: &Connection,
        done: &Receiver<CheckDone>,
    ) -> Result<(), Box<dyn std::error::Error + Sync + Send>> {
        loop {
            crossbeam_channel::select! {
                recv(connection.receiver) -> message => {
                    let Ok(message) = message else { return Ok(()) };
                    match message {
                        Message::Request(request) => {
                            if connection.handle_shutdown(&request)? {
                                return Ok(());
                            }
                            let response = self.handle_request(request);
                            connection.sender.send(Message::Response(response))?;
                        }
                        Message::Notification(notification) => {
                            self.handle_notification(connection, &notification)?;
                        }
                        Message::Response(_) => {}
                    }
                }
                recv(done) -> finished => {
                    let Ok(finished) = finished else { continue };
                    self.apply_check(connection, finished)?;
                }
            }
        }
    }

    fn apply_check(
        &mut self,
        connection: &Connection,
        finished: CheckDone,
    ) -> Result<(), Box<dyn std::error::Error + Sync + Send>> {
        let Some(document) = self.documents.get_mut(&finished.uri) else {
            return Ok(());
        };
        let diagnostics = diagnostics_for(document, &finished.result);
        self.trace.line(&format!(
            "checked {} -> ok={} diagnostics={} programs={}",
            finished.uri,
            finished.result.ok,
            diagnostics.len(),
            finished.result.programs.len()
        ));
        document.check = Some(finished.result);
        let version = document.version;
        publish(
            connection,
            &finished.uri,
            diagnostics,
            (version == finished.version).then_some(version),
        )
    }

    fn handle_notification(
        &mut self,
        connection: &Connection,
        notification: &lsp_server::Notification,
    ) -> Result<(), Box<dyn std::error::Error + Sync + Send>> {
        self.trace
            .line(&format!("notification {}", notification.method));
        match notification.method.as_str() {
            lsp_types::notification::DidOpenTextDocument::METHOD => {
                let params: DidOpenTextDocumentParams =
                    serde_json::from_value(notification.params.clone())?;
                let uri = params.text_document.uri.clone();
                let document =
                    Document::new(params.text_document.text, params.text_document.version);
                self.request_check(&uri, &document);
                self.documents.insert(uri, document);
            }
            lsp_types::notification::DidChangeTextDocument::METHOD => {
                let params: DidChangeTextDocumentParams =
                    serde_json::from_value(notification.params.clone())?;
                let Some(change) = params.content_changes.into_iter().next_back() else {
                    return Ok(());
                };
                let uri = params.text_document.uri.clone();
                let mut document = Document::new(change.text, params.text_document.version);
                // Keep the last verdict while the new one is computed, so hovers
                // do not lose their verified facts mid-edit.
                document.check = self
                    .documents
                    .get(&uri)
                    .and_then(|previous| previous.check.clone());
                self.request_check(&uri, &document);
                self.documents.insert(uri, document);
            }
            lsp_types::notification::DidCloseTextDocument::METHOD => {
                let params: DidCloseTextDocumentParams =
                    serde_json::from_value(notification.params.clone())?;
                self.documents.remove(&params.text_document.uri);
                publish(connection, &params.text_document.uri, Vec::new(), None)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn request_check(&self, uri: &Url, document: &Document) {
        // The full path, so the checker resolves the buffer's `import`s.
        let name = uri
            .to_file_path()
            .ok()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| uri.to_string());
        let _ = self.requests.send(CheckRequest {
            uri: uri.clone(),
            name,
            text: document.text.clone(),
            version: document.version,
        });
    }

    fn handle_request(&mut self, request: Request) -> Response {
        let id = request.id.clone();
        self.trace.line(&format!("request {}", request.method));
        match request.method.as_str() {
            lsp_types::request::HoverRequest::METHOD => {
                self.respond::<HoverParams, _>(id, request, |state, params| state.hover(&params))
            }
            lsp_types::request::GotoDefinition::METHOD => {
                self.respond::<GotoDefinitionParams, _>(id, request, |state, params| {
                    state.definition(&params)
                })
            }
            lsp_types::request::References::METHOD => {
                self.respond::<ReferenceParams, _>(id, request, |state, params| {
                    state.references(&params)
                })
            }
            lsp_types::request::DocumentHighlightRequest::METHOD => self
                .respond::<DocumentHighlightParams, _>(id, request, |state, params| {
                    state.highlights(&params)
                }),
            lsp_types::request::DocumentSymbolRequest::METHOD => self
                .respond::<DocumentSymbolParams, _>(id, request, |state, params| {
                    state.document_symbols(&params)
                }),
            lsp_types::request::WorkspaceSymbolRequest::METHOD => self
                .respond::<WorkspaceSymbolParams, _>(id, request, |state, params| {
                    state.workspace_symbols(&params)
                }),
            lsp_types::request::Completion::METHOD => {
                self.respond::<CompletionParams, _>(id, request, |state, params| {
                    state.completion(&params)
                })
            }
            lsp_types::request::Formatting::METHOD => {
                self.respond::<DocumentFormattingParams, _>(id, request, |state, params| {
                    state.formatting(&params)
                })
            }
            lsp_types::request::Rename::METHOD => {
                self.respond::<RenameParams, _>(id, request, |state, params| state.rename(&params))
            }
            lsp_types::request::InlayHintRequest::METHOD => {
                self.respond::<InlayHintParams, _>(id, request, |state, params| {
                    state.inlay_hints(&params)
                })
            }
            lsp_types::request::SemanticTokensFullRequest::METHOD => self
                .respond::<SemanticTokensParams, _>(id, request, |state, params| {
                    state.semantic_tokens(&params)
                }),
            _ => Response::new_err(
                id,
                lsp_server::ErrorCode::MethodNotFound as i32,
                format!("unsupported request `{}`", request.method),
            ),
        }
    }

    fn respond<P, R>(
        &mut self,
        id: RequestId,
        request: Request,
        handler: impl FnOnce(&mut Self, P) -> R,
    ) -> Response
    where
        P: serde::de::DeserializeOwned,
        R: serde::Serialize,
    {
        let method = request.method.clone();
        match request.extract::<P>(&method) {
            Ok((_, params)) => match serde_json::to_value(handler(self, params)) {
                Ok(value) => Response::new_ok(id, value),
                Err(error) => Response::new_err(
                    id,
                    lsp_server::ErrorCode::InternalError as i32,
                    error.to_string(),
                ),
            },
            Err(ExtractError::JsonError { method, error }) => Response::new_err(
                id,
                lsp_server::ErrorCode::InvalidParams as i32,
                format!("malformed `{method}` parameters: {error}"),
            ),
            Err(ExtractError::MethodMismatch(request)) => Response::new_err(
                id,
                lsp_server::ErrorCode::MethodNotFound as i32,
                format!("unsupported request `{}`", request.method),
            ),
        }
    }

    fn document(&self, uri: &Url) -> Option<&Document> {
        self.documents.get(uri)
    }

    // ------------------------------------------------------------- features

    fn hover(&self, params: &HoverParams) -> Option<Hover> {
        let position = &params.text_document_position_params;
        let document = self.document(&position.text_document.uri)?;
        let offset = document.offset(position.position);
        let token = *document.word_at(offset)?;
        let word = token.text(&document.text);
        let markdown = hover_markdown(document, word, offset)?;
        Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: markdown,
            }),
            range: Some(document.range(architectura_lang::Span::new(token.start, token.end))),
        })
    }

    fn definition(&self, params: &GotoDefinitionParams) -> Option<GotoDefinitionResponse> {
        let position = &params.text_document_position_params;
        let uri = &position.text_document.uri;
        let document = self.document(uri)?;
        let offset = document.offset(position.position);
        let token = document.word_at(offset)?;
        let word = token.text(&document.text);

        if let Some(symbol) = document.index.symbol(word) {
            return Some(GotoDefinitionResponse::Scalar(Location {
                uri: uri.clone(),
                range: document.range(symbol.name_span),
            }));
        }
        let owner = document.index.symbol_at(offset)?;
        let binding = owner
            .bindings
            .iter()
            .find(|binding| binding.name == word && !binding.rebinds)?;
        Some(GotoDefinitionResponse::Scalar(Location {
            uri: uri.clone(),
            range: document.range(binding.span),
        }))
    }

    fn references(&self, params: &ReferenceParams) -> Option<Vec<Location>> {
        let uri = &params.text_document_position.text_document.uri;
        let document = self.document(uri)?;
        let offset = document.offset(params.text_document_position.position);
        let spans = occurrences(document, offset)?;
        Some(
            spans
                .into_iter()
                .map(|span| Location {
                    uri: uri.clone(),
                    range: document.range(span),
                })
                .collect(),
        )
    }

    fn highlights(&self, params: &DocumentHighlightParams) -> Option<Vec<DocumentHighlight>> {
        let position = &params.text_document_position_params;
        let document = self.document(&position.text_document.uri)?;
        let offset = document.offset(position.position);
        let spans = occurrences(document, offset)?;
        Some(
            spans
                .into_iter()
                .map(|span| DocumentHighlight {
                    range: document.range(span),
                    kind: Some(DocumentHighlightKind::TEXT),
                })
                .collect(),
        )
    }

    fn document_symbols(&self, params: &DocumentSymbolParams) -> Option<DocumentSymbolResponse> {
        let document = self.document(&params.text_document.uri)?;
        let symbols = document
            .index
            .symbols
            .iter()
            .map(|symbol| document_symbol(document, symbol))
            .collect();
        Some(DocumentSymbolResponse::Nested(symbols))
    }

    fn workspace_symbols(&self, params: &WorkspaceSymbolParams) -> Option<WorkspaceSymbolResponse> {
        let query = params.query.to_ascii_lowercase();
        let mut found = Vec::new();
        for path in self.sources() {
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let tokens = scan::scan(&text);
            let index = parse_index(&text, &tokens);
            if index.symbols.is_empty() {
                continue;
            }
            let lines = LineIndex::new(&text);
            let Ok(uri) = Url::from_file_path(&path) else {
                continue;
            };
            for symbol in &index.symbols {
                if !query.is_empty() && !symbol.name.to_ascii_lowercase().contains(&query) {
                    continue;
                }
                #[allow(deprecated)]
                found.push(SymbolInformation {
                    name: symbol.name.clone(),
                    kind: symbol.kind.lsp(),
                    tags: None,
                    deprecated: None,
                    location: Location {
                        uri: uri.clone(),
                        range: lines.range(&text, symbol.name_span),
                    },
                    container_name: Some(index.module.clone()),
                });
                if found.len() >= 512 {
                    return Some(WorkspaceSymbolResponse::Flat(found));
                }
            }
        }
        Some(WorkspaceSymbolResponse::Flat(found))
    }

    /// Every `.asem` file under the workspace roots. Bounded so a root that
    /// happens to contain a huge tree cannot stall a symbol query.
    fn sources(&self) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let mut queue: Vec<PathBuf> = self.roots.clone();
        let mut visited = 0usize;
        while let Some(directory) = queue.pop() {
            visited += 1;
            if visited > 4096 || found.len() >= 4096 {
                break;
            }
            let Ok(entries) = std::fs::read_dir(&directory) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.') || name == "target" || name == "node_modules" {
                    continue;
                }
                match entry.file_type() {
                    Ok(kind) if kind.is_dir() => queue.push(path),
                    Ok(kind)
                        if kind.is_file()
                            && path.extension().is_some_and(|suffix| suffix == "asem") =>
                    {
                        found.push(path);
                    }
                    _ => {}
                }
            }
        }
        found
    }

    fn completion(&self, params: &CompletionParams) -> Option<CompletionResponse> {
        let position = &params.text_document_position;
        let document = self.document(&position.text_document.uri)?;
        let offset = document.offset(position.position);
        Some(CompletionResponse::Array(crate::complete::items(
            document, offset,
        )))
    }

    fn formatting(&self, params: &DocumentFormattingParams) -> Option<Vec<TextEdit>> {
        let document = self.document(&params.text_document.uri)?;
        let formatted = normalize_whitespace(&document.text);
        if formatted == document.text {
            return Some(Vec::new());
        }
        let end = document.lines.position(&document.text, document.text.len());
        Some(vec![TextEdit {
            range: Range {
                start: Position {
                    line: 0,
                    character: 0,
                },
                end,
            },
            new_text: formatted,
        }])
    }

    fn rename(&self, params: &RenameParams) -> Option<WorkspaceEdit> {
        let position = &params.text_document_position;
        let uri = &position.text_document.uri;
        let document = self.document(uri)?;
        if !is_identifier(&params.new_name) || vocab::is_reserved(&params.new_name) {
            return None;
        }
        let offset = document.offset(position.position);
        let spans = occurrences(document, offset)?;
        let edits: Vec<TextEdit> = spans
            .into_iter()
            .map(|span| TextEdit {
                range: document.range(span),
                new_text: params.new_name.clone(),
            })
            .collect();
        Some(WorkspaceEdit {
            changes: Some([(uri.clone(), edits)].into_iter().collect()),
            ..WorkspaceEdit::default()
        })
    }

    fn inlay_hints(&self, params: &InlayHintParams) -> Option<Vec<InlayHint>> {
        let document = self.document(&params.text_document.uri)?;
        let start = document.offset(params.range.start);
        let end = document.offset(params.range.end);
        let mut hints = Vec::new();
        for symbol in &document.index.symbols {
            if symbol.span.end < start || symbol.span.start > end {
                continue;
            }
            if !slots_are_corroborated(&document.index, symbol, document.check.as_ref()) {
                continue;
            }
            for binding in &symbol.bindings {
                if binding.span.start < start || binding.span.start > end {
                    continue;
                }
                let label = if binding.rebinds {
                    format!("slot {} in place", binding.slot)
                } else {
                    format!("slot {}", binding.slot)
                };
                hints.push(InlayHint {
                    position: document.lines.position(&document.text, binding.span.end),
                    label: InlayHintLabel::String(label),
                    kind: None,
                    text_edits: None,
                    tooltip: None,
                    padding_left: Some(true),
                    padding_right: Some(false),
                    data: None,
                });
            }
        }
        Some(hints)
    }

    fn semantic_tokens(&self, params: &SemanticTokensParams) -> Option<SemanticTokensResult> {
        let document = self.document(&params.text_document.uri)?;
        Some(SemanticTokensResult::Tokens(SemanticTokens {
            result_id: None,
            data: semantic_tokens(document),
        }))
    }
}

fn publish(
    connection: &Connection,
    uri: &Url,
    diagnostics: Vec<Diagnostic>,
    version: Option<i32>,
) -> Result<(), Box<dyn std::error::Error + Sync + Send>> {
    let params = PublishDiagnosticsParams {
        uri: uri.clone(),
        diagnostics,
        version,
    };
    connection
        .sender
        .send(Message::Notification(lsp_server::Notification {
            method: lsp_types::notification::PublishDiagnostics::METHOD.to_string(),
            params: serde_json::to_value(params)?,
        }))?;
    Ok(())
}

fn diagnostics_for(document: &Document, result: &CheckResult) -> Vec<Diagnostic> {
    // A check that could not run is reported as such. Publishing an empty list
    // would render as a clean file, which is the one thing it is not.
    if let Some(failure) = &result.failure {
        return vec![Diagnostic {
            range: document.range(architectura_lang::Span::new(0, 0)),
            severity: Some(DiagnosticSeverity::WARNING),
            source: Some("asem".to_string()),
            message: format!("the Asem compiler could not check this file: {failure}"),
            ..Diagnostic::default()
        }];
    }
    result
        .diagnostics
        .iter()
        .map(|item| Diagnostic {
            range: document.range(architectura_lang::Span::new(item.start, item.end)),
            severity: Some(DiagnosticSeverity::ERROR),
            source: Some("asem".to_string()),
            message: if item.notes.is_empty() {
                item.message.clone()
            } else {
                format!("{}\n{}", item.message, item.notes.join("\n"))
            },
            ..Diagnostic::default()
        })
        .collect()
}

/// Normalize to LF, tabs to four spaces, no trailing whitespace, one final
/// newline. This is deliberately identical to `archsemc fmt`, so formatting in
/// the editor and `archsemc fmt --check` in CI can never disagree.
#[must_use]
pub fn normalize_whitespace(source: &str) -> String {
    let lf = source.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(lf.len());
    for line in lf.split('\n') {
        let expanded = line.replace('\t', "    ");
        out.push_str(expanded.trim_end());
        out.push('\n');
    }
    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

/// Every occurrence of the word under the cursor, scoped the way the language
/// scopes it: a top-level name across the file, a binding inside its own body.
fn occurrences(document: &Document, offset: usize) -> Option<Vec<architectura_lang::Span>> {
    let token = document.word_at(offset)?;
    let word = token.text(&document.text);
    let scope = if document.index.symbol(word).is_some() {
        architectura_lang::Span::new(0, document.text.len())
    } else {
        let owner = document.index.symbol_at(offset)?;
        if !owner.bindings.iter().any(|binding| binding.name == word)
            && !owner.params.iter().any(|(name, _, _)| name == word)
        {
            return None;
        }
        owner.span
    };
    Some(
        document
            .tokens
            .iter()
            .filter(|candidate| {
                candidate.kind == RawKind::Ident
                    && candidate.start >= scope.start
                    && candidate.end <= scope.end
                    && candidate.text(&document.text) == word
            })
            .map(|candidate| architectura_lang::Span::new(candidate.start, candidate.end))
            .collect(),
    )
}

#[allow(deprecated)]
fn document_symbol(document: &Document, symbol: &Symbol) -> DocumentSymbol {
    let children: Vec<DocumentSymbol> = symbol
        .bindings
        .iter()
        .filter(|binding| !binding.rebinds)
        .map(|binding| DocumentSymbol {
            name: binding.name.clone(),
            detail: Some(format!("slot {} = {}", binding.slot, binding.detail)),
            kind: lsp_types::SymbolKind::VARIABLE,
            tags: None,
            deprecated: None,
            range: document.range(binding.span),
            selection_range: document.range(binding.span),
            children: None,
        })
        .collect();
    DocumentSymbol {
        name: symbol.name.clone(),
        detail: Some(symbol.detail.clone()),
        kind: symbol.kind.lsp(),
        tags: None,
        deprecated: None,
        range: document.range(symbol.span),
        selection_range: document.range(symbol.name_span),
        children: (!children.is_empty()).then_some(children),
    }
}

/// Whether the server's sequential slot model for `symbol` agrees with the slot
/// count the verifier computed. Inlay hints are shown only when it does: a slot
/// number the compiler would not agree with is worse than no slot number.
fn slots_are_corroborated(index: &Index, symbol: &Symbol, check: Option<&CheckResult>) -> bool {
    let Some(check) = check else { return false };
    if !check.ok || symbol.bindings.is_empty() {
        return false;
    }
    let Some(computed) = symbol.computed_slots else {
        return false;
    };
    let agrees = |facts: &crate::check::ProgramFacts| {
        let verified = usize::from(facts.slots);
        computed == verified
            // An explicit `@slots(n)` reserves capacity beyond what the body
            // binds, so the body's own count is allowed to be smaller.
            || symbol
                .declared_slots
                .is_some_and(|declared| declared as usize == verified && computed <= verified)
    };
    match symbol.kind {
        SymbolKind::Pattern | SymbolKind::Subprogram => {
            check.facts(&symbol.name).is_some_and(agrees)
        }
        SymbolKind::Template => {
            let mut instantiations = index.symbols.iter().filter(|candidate| {
                candidate
                    .instantiates
                    .as_ref()
                    .is_some_and(|(name, _)| *name == symbol.name)
            });
            let mut any = false;
            let all = instantiations.all(|program| {
                any = true;
                check.facts(&program.name).is_some_and(agrees)
            });
            any && all
        }
        _ => false,
    }
}

fn hover_markdown(document: &Document, word: &str, offset: usize) -> Option<String> {
    if let Some(symbol) = document.index.symbol(word) {
        return Some(symbol_hover(document, symbol));
    }
    if let Some(owner) = document.index.symbol_at(offset) {
        if let Some(binding) = owner
            .bindings
            .iter()
            .find(|binding| binding.name == word && !binding.rebinds)
        {
            let rebound = owner
                .bindings
                .iter()
                .filter(|candidate| candidate.name == word)
                .count()
                - 1;
            let mut out = format!(
                "```asem\nlet {} = {};\n```\n\nSlot **{}** of `{}`.",
                binding.name, binding.detail, binding.slot, owner.name
            );
            if rebound > 0 {
                out.push_str(&format!(
                    "\n\nRe-bound {rebound} more time(s); each re-binding updates this slot in place."
                ));
            }
            return Some(out);
        }
        if let Some((name, _, is_type)) = owner.params.iter().find(|(name, _, _)| name == word) {
            let kind = if *is_type {
                "template type parameter"
            } else {
                "template width parameter"
            };
            return Some(format!("**{kind}** `{name}` of `{}`", owner.name));
        }
    }
    let entry = vocab::lookup(word)?;
    Some(format!(
        "```asem\n{}\n```\n\n**{}** `{}`\n\n{}",
        entry.signature,
        entry.group.label(),
        entry.name,
        entry.doc
    ))
}

fn symbol_hover(document: &Document, symbol: &Symbol) -> String {
    let mut out = format!("```asem\n{}\n```", symbol.detail);
    if !symbol.doc.is_empty() {
        out.push_str(&format!("\n\n{}", symbol.doc));
    }
    if let Some(check) = &document.check {
        if let Some(facts) = check.facts(&symbol.name) {
            out.push_str(&format!(
                "\n\n**Verified** — {} slot(s), {} op(s), route `{}`{}.",
                facts.slots,
                facts.ops,
                facts.route,
                if facts.routed {
                    ""
                } else {
                    " (not in mnemonic dispatch)"
                }
            ));
            if facts.compound > 0 {
                out.push_str(&format!(" {} compound phase(s).", facts.compound));
            }
            if !facts.obligations.is_empty() {
                out.push_str(&format!(
                    "\n\nDeferred proof obligation(s), to be resolved per instruction:\n{}",
                    facts
                        .obligations
                        .iter()
                        .map(|obligation| format!("- {obligation}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                ));
            }
        } else if symbol.kind == SymbolKind::Template {
            let programs: Vec<&str> = document
                .index
                .symbols
                .iter()
                .filter(|candidate| {
                    candidate
                        .instantiates
                        .as_ref()
                        .is_some_and(|(name, _)| *name == symbol.name)
                })
                .map(|candidate| candidate.name.as_str())
                .collect();
            if !programs.is_empty() {
                out.push_str(&format!(
                    "\n\nInstantiated by {} program(s): {}.",
                    programs.len(),
                    programs.join(", ")
                ));
            }
        }
    }
    if let Some((template, _)) = &symbol.instantiates {
        out.push_str(&format!("\n\nInstantiates template `{template}`."));
    }
    if let Some((semantic, _)) = &symbol.realizes {
        out.push_str(&format!("\n\nRealizes `{semantic}`."));
    }
    out
}

/// Classify every token in the buffer. Asem has no tree-sitter grammar, so this
/// is the *only* source of syntax highlighting an editor gets — which is why it
/// runs off the never-failing scanner rather than off a successful parse.
fn semantic_tokens(document: &Document) -> Vec<SemanticToken> {
    let mut data = Vec::new();
    let mut previous = Position {
        line: 0,
        character: 0,
    };
    for (position, token) in document.tokens.iter().enumerate() {
        let Some((token_type, modifiers)) = classify(document, position, token) else {
            continue;
        };
        let start = document.lines.position(&document.text, token.start);
        let end = document.lines.position(&document.text, token.end);
        // A multi-line token (a block comment) has no single length; emit one
        // entry per line so the client still colors all of it.
        if end.line != start.line {
            for line in start.line..=end.line {
                let line_start = if line == start.line {
                    start.character
                } else {
                    0
                };
                let line_end = if line == end.line {
                    end.character
                } else {
                    line_length(document, line)
                };
                if line_end <= line_start {
                    continue;
                }
                push_token(
                    &mut data,
                    &mut previous,
                    Position {
                        line,
                        character: line_start,
                    },
                    line_end - line_start,
                    token_type,
                    modifiers,
                );
            }
            continue;
        }
        push_token(
            &mut data,
            &mut previous,
            start,
            end.character - start.character,
            token_type,
            modifiers,
        );
    }
    data
}

fn line_length(document: &Document, line: u32) -> u32 {
    document.text.lines().nth(line as usize).map_or(0, |text| {
        text.chars().map(char::len_utf16).sum::<usize>() as u32
    })
}

fn push_token(
    data: &mut Vec<SemanticToken>,
    previous: &mut Position,
    start: Position,
    length: u32,
    token_type: u32,
    token_modifiers_bitset: u32,
) {
    let delta_line = start.line - previous.line;
    let delta_start = if delta_line == 0 {
        start.character - previous.character
    } else {
        start.character
    };
    data.push(SemanticToken {
        delta_line,
        delta_start,
        length,
        token_type,
        token_modifiers_bitset,
    });
    *previous = start;
}

fn classify(document: &Document, position: usize, token: &RawTok) -> Option<(u32, u32)> {
    match token.kind {
        RawKind::LineComment | RawKind::BlockComment => Some((token::COMMENT, 0)),
        RawKind::Str => Some((token::STRING, 0)),
        RawKind::Int | RawKind::Version => Some((token::NUMBER, 0)),
        RawKind::Unknown => None,
        RawKind::Punct => {
            let text = token.text(&document.text);
            matches!(text, "<-" | "->" | "=" | ".." | ">=" | ":" | "~")
                .then_some((token::OPERATOR, 0))
        }
        RawKind::Ident => Some(classify_ident(document, position, token)),
    }
}

fn classify_ident(document: &Document, position: usize, token: &RawTok) -> (u32, u32) {
    let word = token.text(&document.text);

    // A declaration's own name, and the module path, come first: they are the
    // only classifications a later contextual rule must never override.
    if let Some(symbol) = document.index.declaration_at(token.start) {
        return (symbol_token(symbol.kind), token::MOD_DECLARATION);
    }
    if is_module_path(document, position) {
        return (token::NAMESPACE, 0);
    }
    if let Some(symbol) = document.index.symbol(word) {
        return (symbol_token(symbol.kind), 0);
    }
    if let Some(owner) = document.index.symbol_at(token.start) {
        if owner.bindings.iter().any(|binding| binding.name == word) {
            return (token::VARIABLE, 0);
        }
        if owner.params.iter().any(|(name, _, _)| name == word) {
            return (token::PARAMETER, 0);
        }
    }
    // An `@name(..)` annotation reads as a decorator regardless of the word.
    if position > 0
        && document.tokens[position - 1].kind == RawKind::Punct
        && document.tokens[position - 1].text(&document.text) == "@"
    {
        return (token::DECORATOR, 0);
    }
    match vocab::lookup(word).map(|entry| entry.group) {
        Some(
            Group::Header
            | Group::Item
            | Group::Statement
            | Group::Rvalue
            | Group::Modifier
            | Group::Annotation
            | Group::Predicate,
        ) => (token::KEYWORD, 0),
        Some(Group::Type) => (token::TYPE, 0),
        Some(Group::MetaLeaf | Group::MetaFn) => (token::FUNCTION, token::MOD_DEFAULT_LIBRARY),
        Some(Group::FlagName | Group::FormField) => (token::PROPERTY, 0),
        Some(_) => (token::ENUM_MEMBER, 0),
        None => (token::VARIABLE, 0),
    }
}

const fn symbol_token(kind: SymbolKind) -> u32 {
    match kind {
        SymbolKind::Template | SymbolKind::Fragment => token::FUNCTION,
        SymbolKind::Form | SymbolKind::OpaqueIntrinsic | SymbolKind::AtomicEvent => token::TYPE,
        _ => token::VARIABLE,
    }
}

/// Whether this identifier is part of the dotted path of the `module` header.
fn is_module_path(document: &Document, position: usize) -> bool {
    let mut cursor = position;
    loop {
        let Some(previous) = cursor.checked_sub(1) else {
            return false;
        };
        let token = &document.tokens[previous];
        match token.kind {
            RawKind::Ident if token.text(&document.text) == "module" => return true,
            RawKind::Punct if token.text(&document.text) == "." => {}
            RawKind::Ident if previous > 0 => {}
            _ => return false,
        }
        cursor = previous;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(source: &str) -> Document {
        Document::new(source.to_string(), 1)
    }

    const SOURCE: &str = r#"language asem 1.0;
module x86.demo;

template shift<Op: binop>(w: width) {
    let src    = read operand 1 : bits<w>;
    let result = binop Op(src, src) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

program RORX route "RORX" = shift<ror>(8);
"#;

    #[test]
    fn hovers_a_binding_with_its_slot_and_source() {
        let document = document(SOURCE);
        let offset = SOURCE.find("src, src").expect("use site");
        let markdown = hover_markdown(&document, "src", offset).expect("hover");
        assert!(markdown.contains("read operand 1 : bits<w>"), "{markdown}");
        assert!(markdown.contains("Slot **0**"), "{markdown}");
    }

    #[test]
    fn hovers_a_keyword_from_the_catalog() {
        let document = document(SOURCE);
        let offset = SOURCE.find("snapshot").unwrap_or(0);
        let markdown = hover_markdown(&document, "binop", offset).expect("hover");
        assert!(markdown.contains("binary operation"), "{markdown}");
    }

    #[test]
    fn scopes_occurrences_to_the_enclosing_body() {
        let source = r#"language asem 1.0;
module x86.demo;

pattern first {
    let value = const 0 : bits<8>;
    write operand 0 <- value;
    finish fallthrough;
}

pattern second {
    let value = const 1 : bits<8>;
    write operand 0 <- value;
    finish fallthrough;
}
"#;
        let document = document(source);
        let offset = source.find("let value").expect("binding") + 4;
        let spans = occurrences(&document, offset).expect("occurrences");
        assert_eq!(spans.len(), 2, "only the first body's `value` occurrences");
        assert!(spans
            .iter()
            .all(|span| span.end < source.find("pattern second").unwrap()));
    }

    #[test]
    fn renames_across_a_whole_item_but_refuses_a_keyword() {
        let document = document(SOURCE);
        assert!(!is_identifier("2x"));
        assert!(vocab::is_reserved("let"));
        let offset = SOURCE.find("let src").expect("binding") + 4;
        assert_eq!(occurrences(&document, offset).expect("spans").len(), 3);
    }

    #[test]
    fn slot_hints_stay_hidden_until_the_verifier_agrees() {
        let mut document = document(SOURCE);
        let template = document.index.symbol("shift").expect("template").clone();
        assert!(!slots_are_corroborated(&document.index, &template, None));

        document.check = Some(CheckResult {
            ok: true,
            programs: vec![crate::check::ProgramFacts {
                symbol: "RORX".to_string(),
                route: "RORX".to_string(),
                routed: true,
                slots: 2,
                ops: 4,
                compound: 0,
                obligations: Vec::new(),
            }],
            ..CheckResult::default()
        });
        assert!(slots_are_corroborated(
            &document.index,
            &template,
            document.check.as_ref()
        ));

        // A verifier that disagrees with the model silences the hints.
        document.check.as_mut().expect("check").programs[0].slots = 9;
        assert!(!slots_are_corroborated(
            &document.index,
            &template,
            document.check.as_ref()
        ));
    }

    #[test]
    fn semantic_tokens_cover_comments_keywords_and_declarations() {
        let source = "// note\nlanguage asem 1.0;\nmodule x86.demo;\n";
        let document = document(source);
        let tokens = semantic_tokens(&document);
        assert_eq!(tokens[0].token_type, token::COMMENT);
        assert_eq!(tokens[1].token_type, token::KEYWORD);
        assert!(tokens
            .iter()
            .any(|token| token.token_type == token::NAMESPACE));
    }

    #[test]
    fn formatting_matches_archsemc_fmt() {
        assert_eq!(normalize_whitespace("a\t\r\n\r\n\r\n"), "a\n");
        assert_eq!(normalize_whitespace("a  \nb"), "a\nb\n");
    }

    #[test]
    fn a_failed_check_is_surfaced_rather_than_reported_as_clean() {
        let document = document(SOURCE);
        let diagnostics = diagnostics_for(
            &document,
            &CheckResult {
                ok: false,
                failure: Some("the compiler panicked".to_string()),
                ..CheckResult::default()
            },
        );
        assert_eq!(diagnostics.len(), 1);
        assert!(diagnostics[0].message.contains("could not check"));
    }
}
