//! End-to-end tests over the real binary and the real protocol framing.
//!
//! The unit tests exercise each feature's logic directly. These exist for what
//! they cannot reach: that the shipped executable speaks LSP, that its
//! child-process checker really runs the compiler, and that a checked-in
//! `.asem` source from this repository comes back clean through the whole path.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const SERVER: &str = env!("CARGO_BIN_EXE_archsem-lsp");

const SOURCE: &str = r#"language asem 1.0;
module x86.demo;

template binary_to_dest<Op: binop>(w: width) {
    let lhs    = read operand 1 : bits<w>;
    let rhs    = read operand 2 : bits<w>;
    let result = binop Op(lhs, rhs) : bits<w>;
    write operand 0 <- result;
    finish fallthrough;
}

program KANDB route "KANDB" = binary_to_dest<and>(8);
"#;

struct Session {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: i64,
}

impl Session {
    fn start() -> Self {
        let mut child = Command::new(SERVER)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the language server binary starts");
        let stdin = child.stdin.take().expect("stdin is piped");
        let stdout = BufReader::new(child.stdout.take().expect("stdout is piped"));
        let mut session = Self {
            child,
            stdin,
            stdout,
            next_id: 0,
        };
        let response = session.request(
            "initialize",
            serde_json::json!({ "processId": null, "capabilities": {} }),
        );
        assert!(
            response["result"]["capabilities"]["hoverProvider"] == serde_json::json!(true),
            "the server must advertise hover: {response}"
        );
        session.notify("initialized", serde_json::json!({}));
        session
    }

    fn send(&mut self, message: &serde_json::Value) {
        let body = serde_json::to_string(message).expect("serializes");
        write!(self.stdin, "Content-Length: {}\r\n\r\n{body}", body.len()).expect("writes");
        self.stdin.flush().expect("flushes");
    }

    fn receive(&mut self) -> serde_json::Value {
        let mut length = 0usize;
        loop {
            let mut line = String::new();
            let read = self.stdout.read_line(&mut line).expect("reads a header");
            assert!(read > 0, "the server closed the connection");
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some(value) = trimmed.strip_prefix("Content-Length:") {
                length = value.trim().parse().expect("a numeric content length");
            }
        }
        let mut body = vec![0u8; length];
        self.stdout.read_exact(&mut body).expect("reads a body");
        serde_json::from_slice(&body).expect("a JSON-RPC message")
    }

    /// Read messages until one satisfies `wanted`, so an interleaved
    /// notification never desynchronizes a response.
    fn receive_until(&mut self, wanted: impl Fn(&serde_json::Value) -> bool) -> serde_json::Value {
        for _ in 0..64 {
            let message = self.receive();
            if wanted(&message) {
                return message;
            }
        }
        panic!("the server never sent the expected message");
    }

    fn request(&mut self, method: &str, params: serde_json::Value) -> serde_json::Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&serde_json::json!({
            "jsonrpc": "2.0", "id": id, "method": method, "params": params
        }));
        self.receive_until(|message| message["id"] == serde_json::json!(id))
    }

    fn notify(&mut self, method: &str, params: serde_json::Value) {
        self.send(&serde_json::json!({
            "jsonrpc": "2.0", "method": method, "params": params
        }));
    }

    fn open(&mut self, uri: &str, text: &str) {
        self.notify(
            "textDocument/didOpen",
            serde_json::json!({
                "textDocument": {
                    "uri": uri, "languageId": "asem", "version": 1, "text": text
                }
            }),
        );
    }

    fn diagnostics(&mut self) -> serde_json::Value {
        self.receive_until(|message| {
            message["method"] == serde_json::json!("textDocument/publishDiagnostics")
        })["params"]["diagnostics"]
            .clone()
    }

    fn shutdown(mut self) {
        let _ = self.request("shutdown", serde_json::Value::Null);
        self.notify("exit", serde_json::Value::Null);
        let status = self.child.wait().expect("the server exits");
        assert!(status.success(), "the server exited with {status}");
    }
}

#[test]
fn a_valid_document_reports_no_diagnostics_and_hovers_with_verified_facts() {
    let mut session = Session::start();
    session.open("file:///demo.asem", SOURCE);
    assert_eq!(
        session.diagnostics(),
        serde_json::json!([]),
        "a valid unit must come back clean"
    );

    // Hover the program symbol: the facts can only come from a real compile.
    let line = SOURCE
        .lines()
        .position(|l| l.starts_with("program"))
        .expect("program line");
    let hover = session.request(
        "textDocument/hover",
        serde_json::json!({
            "textDocument": { "uri": "file:///demo.asem" },
            "position": { "line": line, "character": 9 }
        }),
    );
    let value = hover["result"]["contents"]["value"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(value.contains("Verified"), "hover was: {value}");
    assert!(value.contains("3 slot(s), 5 op(s)"), "hover was: {value}");

    session.shutdown();
}

#[test]
fn a_rejected_document_reports_the_compilers_own_diagnostic_at_its_span() {
    let mut session = Session::start();
    let broken = SOURCE.replace("binary_to_dest<and>", "binary_to_dest<frobnicate>");
    session.open("file:///broken.asem", &broken);
    let diagnostics = session.diagnostics();
    let diagnostics = diagnostics.as_array().expect("an array");
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    assert!(
        diagnostics[0]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("not a known binary operator"),
        "{diagnostics:?}"
    );
    let range = &diagnostics[0]["range"];
    assert_eq!(range["start"]["line"], range["end"]["line"]);
    assert!(range["end"]["character"].as_u64() > range["start"]["character"].as_u64());
    session.shutdown();
}

#[test]
fn semantic_tokens_are_produced_for_a_buffer_with_no_grammar() {
    let mut session = Session::start();
    session.open("file:///demo.asem", SOURCE);
    let response = session.request(
        "textDocument/semanticTokens/full",
        serde_json::json!({ "textDocument": { "uri": "file:///demo.asem" } }),
    );
    let data = response["result"]["data"].as_array().expect("token data");
    assert!(!data.is_empty(), "highlighting has no other source");
    assert_eq!(data.len() % 5, 0, "tokens are five integers each");
    session.shutdown();
}

#[test]
fn document_symbols_expose_items_and_their_slots() {
    let mut session = Session::start();
    session.open("file:///demo.asem", SOURCE);
    let response = session.request(
        "textDocument/documentSymbol",
        serde_json::json!({ "textDocument": { "uri": "file:///demo.asem" } }),
    );
    let symbols = response["result"].as_array().expect("symbols");
    let names: Vec<&str> = symbols
        .iter()
        .map(|symbol| symbol["name"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(names, vec!["binary_to_dest", "KANDB"]);
    let children = symbols[0]["children"].as_array().expect("bindings");
    assert_eq!(children.len(), 3);
    assert!(children[0]["detail"]
        .as_str()
        .unwrap_or_default()
        .starts_with("slot 0 = read operand 1"));
    session.shutdown();
}

/// The pipeline has to hold on real input, not just on a hand-written fixture.
/// The buffer is opened at its real location, so its `import`s resolve against
/// the files next to it.
#[test]
fn a_checked_in_semantics_source_comes_back_clean() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("architectura")
        .join("semantics")
        .join("x86")
        .join("bmi2_shift.asem");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let uri = lsp_types::Url::from_file_path(&path)
        .unwrap_or_else(|()| panic!("{} is not an absolute path", path.display()));

    let mut session = Session::start();
    session.open(uri.as_str(), &text);
    assert_eq!(
        session.diagnostics(),
        serde_json::json!([]),
        "{} must compile clean",
        path.display()
    );
    session.shutdown();
}

#[test]
fn the_check_subcommand_compiles_stdin_and_prints_a_verdict() {
    let mut child = Command::new(SERVER)
        .arg("--check-json")
        .arg("demo.asem")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("the checker starts");
    child
        .stdin
        .take()
        .expect("stdin is piped")
        .write_all(SOURCE.as_bytes())
        .expect("writes the source");
    let output = child.wait_with_output().expect("the checker exits");
    assert!(output.status.success());
    let verdict: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("JSON on stdout");
    assert_eq!(verdict["ok"], serde_json::json!(true));
    assert_eq!(verdict["module"], serde_json::json!("x86.demo"));
    assert_eq!(verdict["programs"][0]["symbol"], serde_json::json!("KANDB"));
}
