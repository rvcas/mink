//! Mink Language Server (`mink-lsp`) built on `lsp-server` + `lsp-types`.
//!
//! Provides compiler-backed diagnostics, hover, go-to-definition, find-references,
//! document symbols, completions, and formatting (`mink-fmt`) over standard LSP JSON-RPC.

pub mod convert;
pub mod handlers;
pub mod state;

use std::error::Error;

use lsp_server::{Connection, ExtractError, Message, Notification, Request, RequestId, Response};
use lsp_types::notification::{
    DidChangeTextDocument, DidCloseTextDocument, DidOpenTextDocument, DidSaveTextDocument,
    Notification as LspNotification, PublishDiagnostics,
};
use lsp_types::request::{
    Completion, DocumentSymbolRequest, Formatting, GotoDefinition, HoverRequest, References,
    Request as LspRequest,
};
use lsp_types::{
    CompletionOptions, OneOf, PublishDiagnosticsParams, ServerCapabilities,
    TextDocumentSyncCapability, TextDocumentSyncKind, Uri,
};

use crate::convert::diagnostics_for_file;
use crate::state::LspState;

/// Returns the LSP [`ServerCapabilities`] advertised by `mink-lsp`.
pub fn server_capabilities() -> ServerCapabilities {
    ServerCapabilities {
        text_document_sync: Some(TextDocumentSyncCapability::Kind(TextDocumentSyncKind::FULL)),
        hover_provider: Some(lsp_types::HoverProviderCapability::Simple(true)),
        definition_provider: Some(OneOf::Left(true)),
        references_provider: Some(OneOf::Left(true)),
        document_symbol_provider: Some(OneOf::Left(true)),
        document_formatting_provider: Some(OneOf::Left(true)),
        completion_provider: Some(CompletionOptions {
            trigger_characters: Some(vec![".".to_owned()]),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Starts the Mink language server over stdin/stdout (used by `mink lsp`).
pub fn run_stdio() -> Result<(), Box<dyn Error + Sync + Send>> {
    let (connection, io_threads) = Connection::stdio();
    let res = run_connection(&connection);
    io_threads.join()?;
    res
}

/// Runs the Mink language server event loop over an existing [`Connection`]
/// (including `Connection::memory()` for zero-spawn in-process protocol tests).
pub fn run_connection(connection: &Connection) -> Result<(), Box<dyn Error + Sync + Send>> {
    let caps = serde_json::to_value(server_capabilities())?;
    let _init_params = connection.initialize(caps)?;

    let mut state = LspState::default();

    for msg in &connection.receiver {
        match msg {
            Message::Request(req) => {
                if connection.handle_shutdown(&req)? {
                    return Ok(());
                }
                let resp = dispatch_request(&state, req);
                connection.sender.send(Message::Response(resp))?;
            }
            Message::Notification(notif) => {
                if let Some(uri) = handle_notification(&mut state, notif) {
                    publish_diagnostics_for(connection, &state, uri)?;
                }
            }
            Message::Response(_) => {}
        }
    }

    Ok(())
}

fn handle_notification(state: &mut LspState, notif: Notification) -> Option<Uri> {
    if let Ok(params) = cast_notif::<DidOpenTextDocument>(notif.clone()) {
        let doc = params.text_document;
        let uri = doc.uri;
        state.open(uri.clone(), doc.text, doc.version);
        return Some(uri);
    }
    if let Ok(params) = cast_notif::<DidChangeTextDocument>(notif.clone()) {
        let uri = params.text_document.uri;
        if let Some(change) = params.content_changes.into_iter().last() {
            state.update(&uri, change.text, params.text_document.version);
            return Some(uri);
        }
        return None;
    }
    if let Ok(params) = cast_notif::<DidSaveTextDocument>(notif.clone()) {
        let uri = params.text_document.uri;
        if let Some(text) = params.text {
            let ver = state.get(&uri).map_or(0, |d| d.version);
            state.update(&uri, text, ver);
        }
        return Some(uri);
    }
    if let Ok(params) = cast_notif::<DidCloseTextDocument>(notif) {
        let uri = params.text_document.uri;
        state.close(&uri);
        return Some(uri);
    }
    None
}

fn publish_diagnostics_for(
    connection: &Connection,
    state: &LspState,
    uri: Uri,
) -> Result<(), Box<dyn Error + Sync + Send>> {
    let (diagnostics, version) = match state.analyze(&uri) {
        Some(analyzed) => {
            let diags = diagnostics_for_file(
                &analyzed.output.diagnostics,
                &analyzed.output.sources,
                analyzed.file_id,
            );
            let ver = state.get(&uri).map(|d| d.version);
            (diags, ver)
        }
        None => (Vec::new(), None),
    };
    let params = PublishDiagnosticsParams {
        uri,
        diagnostics,
        version,
    };
    let notif = Notification::new(PublishDiagnostics::METHOD.to_owned(), params);
    connection.sender.send(Message::Notification(notif))?;
    Ok(())
}

fn dispatch_request(state: &LspState, req: Request) -> Response {
    let req = match cast_req::<HoverRequest>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position_params.text_document.uri;
            let pos = params.text_document_position_params.position;
            let res = state
                .analyze(uri)
                .and_then(|doc| handlers::hover(&doc, pos));
            return ok_response(id, res);
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(ExtractError::JsonError { method, error }) => {
            return err_response(RequestId::from(0), format!("{method}: {error}"));
        }
    };

    let req = match cast_req::<GotoDefinition>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position_params.text_document.uri;
            let pos = params.text_document_position_params.position;
            let res = state
                .analyze(uri)
                .and_then(|doc| handlers::goto_definition(&doc, pos));
            return ok_response(id, res);
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(ExtractError::JsonError { method, error }) => {
            return err_response(RequestId::from(0), format!("{method}: {error}"));
        }
    };

    let req = match cast_req::<References>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position.text_document.uri;
            let pos = params.text_document_position.position;
            let include_decl = params.context.include_declaration;
            let res = state
                .analyze(uri)
                .and_then(|doc| handlers::references(&doc, pos, include_decl));
            return ok_response(id, res);
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(ExtractError::JsonError { method, error }) => {
            return err_response(RequestId::from(0), format!("{method}: {error}"));
        }
    };

    let req = match cast_req::<DocumentSymbolRequest>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document.uri;
            let res = state
                .analyze(uri)
                .and_then(|doc| handlers::document_symbols(&doc));
            return ok_response(id, res);
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(ExtractError::JsonError { method, error }) => {
            return err_response(RequestId::from(0), format!("{method}: {error}"));
        }
    };

    let req = match cast_req::<Completion>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document_position.text_document.uri;
            let pos = params.text_document_position.position;
            let res = state
                .analyze(uri)
                .and_then(|doc| handlers::completion(&doc, pos));
            return ok_response(id, res);
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(ExtractError::JsonError { method, error }) => {
            return err_response(RequestId::from(0), format!("{method}: {error}"));
        }
    };

    let req = match cast_req::<Formatting>(req) {
        Ok((id, params)) => {
            let uri = &params.text_document.uri;
            let res = state
                .get(uri)
                .and_then(|doc| handlers::formatting(&doc.text));
            return ok_response(id, res);
        }
        Err(ExtractError::MethodMismatch(req)) => req,
        Err(ExtractError::JsonError { method, error }) => {
            return err_response(RequestId::from(0), format!("{method}: {error}"));
        }
    };

    Response::new_err(
        req.id,
        lsp_server::ErrorCode::MethodNotFound as i32,
        format!("unsupported method `{}`", req.method),
    )
}

fn cast_req<R: LspRequest>(req: Request) -> Result<(RequestId, R::Params), ExtractError<Request>> {
    req.extract(R::METHOD)
}

fn cast_notif<N: LspNotification>(
    notif: Notification,
) -> Result<N::Params, ExtractError<Notification>> {
    notif.extract(N::METHOD)
}

fn ok_response<T: serde::Serialize>(id: RequestId, value: T) -> Response {
    match serde_json::to_value(value) {
        Ok(v) => Response::new_ok(id, v),
        Err(e) => err_response(id, e.to_string()),
    }
}

fn err_response(id: RequestId, message: String) -> Response {
    Response::new_err(id, lsp_server::ErrorCode::InternalError as i32, message)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;
    use std::thread;

    use lsp_types::notification::{Exit, Initialized};
    use lsp_types::request::{Initialize, Shutdown};
    use lsp_types::{
        ClientCapabilities, CompletionParams, DidChangeTextDocumentParams,
        DidOpenTextDocumentParams, DocumentFormattingParams, DocumentSymbolParams,
        DocumentSymbolResponse, FormattingOptions, GotoDefinitionParams, GotoDefinitionResponse,
        HoverContents, HoverParams, InitializeParams, InitializedParams, Position,
        ReferenceContext, ReferenceParams, TextDocumentContentChangeEvent, TextDocumentIdentifier,
        TextDocumentItem, TextDocumentPositionParams, VersionedTextDocumentIdentifier,
    };

    use super::*;

    fn send_req<R: LspRequest>(conn: &Connection, id: i32, params: R::Params) -> R::Result {
        let req = Request::new(RequestId::from(id), R::METHOD.to_owned(), params);
        conn.sender.send(Message::Request(req)).unwrap();
        loop {
            match conn.receiver.recv().unwrap() {
                Message::Response(resp) if resp.id == RequestId::from(id) => {
                    let val = resp
                        .response_result
                        .unwrap_or_else(|e| panic!("LSP error: {e:?}"));
                    return serde_json::from_value(val).unwrap();
                }
                Message::Notification(_) => continue,
                other => panic!("unexpected LSP message: {other:?}"),
            }
        }
    }

    fn recv_diagnostics(conn: &Connection) -> PublishDiagnosticsParams {
        loop {
            if let Message::Notification(n) = conn.receiver.recv().unwrap()
                && n.method == PublishDiagnostics::METHOD
            {
                return serde_json::from_value(n.params).unwrap();
            }
        }
    }

    #[test]
    fn lsp_in_memory_diagnostics_hover_definition_references_symbols_completion_and_format() {
        let (server_conn, client_conn) = Connection::memory();
        let server_handle = thread::spawn(move || run_connection(&server_conn).unwrap());

        // 1. Initialize handshake
        let init_res = send_req::<Initialize>(
            &client_conn,
            1,
            InitializeParams {
                capabilities: ClientCapabilities::default(),
                ..Default::default()
            },
        );
        assert!(init_res.capabilities.hover_provider.is_some());
        assert!(init_res.capabilities.definition_provider.is_some());
        assert!(init_res.capabilities.document_formatting_provider.is_some());

        client_conn
            .sender
            .send(Message::Notification(Notification::new(
                Initialized::METHOD.to_owned(),
                InitializedParams {},
            )))
            .unwrap();

        let uri = Uri::from_str("file:///tmp/mink_lsp_test_main.mink").unwrap();
        let source = r#"package main

type Point struct {
    X int
    Y int
}

impl Point {
    fn Sum(self) int {
        return self.X + self.Y
    }
}

fn Compute(a int) int {
    p := Point{X: a, Y: 2}
    return p.Sum()
}
"#;

        // 2. Open valid document -> 0 diagnostics
        client_conn
            .sender
            .send(Message::Notification(Notification::new(
                DidOpenTextDocument::METHOD.to_owned(),
                DidOpenTextDocumentParams {
                    text_document: TextDocumentItem {
                        uri: uri.clone(),
                        language_id: "mink".to_owned(),
                        version: 1,
                        text: source.to_owned(),
                    },
                },
            )))
            .unwrap();
        let diags = recv_diagnostics(&client_conn);
        assert!(diags.diagnostics.is_empty(), "expected 0 diags: {diags:?}");

        // 3. Hover over `p.Sum()` (line 15, col 14 -> `Sum`)
        let hover_res = send_req::<HoverRequest>(
            &client_conn,
            2,
            HoverParams {
                text_document_position_params: TextDocumentPositionParams {
                    text_document: TextDocumentIdentifier { uri: uri.clone() },
                    position: Position::new(15, 14),
                },
                work_done_progress_params: Default::default(),
            },
        )
        .expect("expected hover");
        let HoverContents::Markup(markup) = hover_res.contents else {
            panic!("expected markdown hover");
        };
        assert!(
            markup.value.contains("fn Sum(self) int"),
            "unexpected hover: {}",
            markup.value
        );

        // 4. Go-to-definition from `p.Sum()` -> line 8 (`fn Sum`)
        let def_res = send_req::<GotoDefinition>(
            &client_conn,
            3,
            GotoDefinitionParams {
                text_document_position_params: TextDocumentPositionParams {
                    text_document: TextDocumentIdentifier { uri: uri.clone() },
                    position: Position::new(15, 14),
                },
                work_done_progress_params: Default::default(),
                partial_result_params: Default::default(),
            },
        )
        .expect("expected definition");
        let GotoDefinitionResponse::Scalar(loc) = def_res else {
            panic!("expected scalar location");
        };
        assert_eq!(loc.range.start.line, 8);

        // 5. Find references for `Point` (line 2, col 6) -> decl + impl + struct literal
        let refs = send_req::<References>(
            &client_conn,
            4,
            ReferenceParams {
                text_document_position: TextDocumentPositionParams {
                    text_document: TextDocumentIdentifier { uri: uri.clone() },
                    position: Position::new(2, 6),
                },
                work_done_progress_params: Default::default(),
                partial_result_params: Default::default(),
                context: ReferenceContext {
                    include_declaration: true,
                },
            },
        )
        .expect("expected references");
        assert!(
            refs.len() >= 2,
            "expected at least 2 references to Point, got {refs:?}"
        );

        // 6. Document symbols -> Point (with fields X, Y), impl Point (with Sum), Compute
        let syms = send_req::<DocumentSymbolRequest>(
            &client_conn,
            5,
            DocumentSymbolParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                work_done_progress_params: Default::default(),
                partial_result_params: Default::default(),
            },
        )
        .expect("expected symbols");
        let DocumentSymbolResponse::Nested(sym_list) = syms else {
            panic!("expected nested symbols");
        };
        let names: Vec<&str> = sym_list.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"Point"), "symbols: {names:?}");
        assert!(names.contains(&"Compute"), "symbols: {names:?}");

        // 7. Completion inside `Compute` -> includes `Point`, `Compute`, `p`, `a`
        let comp = send_req::<Completion>(
            &client_conn,
            6,
            CompletionParams {
                text_document_position: TextDocumentPositionParams {
                    text_document: TextDocumentIdentifier { uri: uri.clone() },
                    position: Position::new(15, 11),
                },
                work_done_progress_params: Default::default(),
                partial_result_params: Default::default(),
                context: None,
            },
        )
        .expect("expected completions");
        let lsp_types::CompletionResponse::Array(items) = comp else {
            panic!("expected array completions");
        };
        let labels: Vec<&str> = items.iter().map(|i| i.label.as_str()).collect();
        assert!(labels.contains(&"p"), "completions: {labels:?}");

        // 8. Push a type error via didChange -> receives non-empty diagnostic with error code
        let broken = "package main\nfn Bad() int {\n    return \"not an int\"\n}\n";
        client_conn
            .sender
            .send(Message::Notification(Notification::new(
                DidChangeTextDocument::METHOD.to_owned(),
                DidChangeTextDocumentParams {
                    text_document: VersionedTextDocumentIdentifier {
                        uri: uri.clone(),
                        version: 2,
                    },
                    content_changes: vec![TextDocumentContentChangeEvent {
                        range: None,
                        range_length: None,
                        text: broken.to_owned(),
                    }],
                },
            )))
            .unwrap();
        let err_diags = recv_diagnostics(&client_conn);
        assert_eq!(err_diags.diagnostics.len(), 1);
        assert_eq!(err_diags.diagnostics[0].source.as_deref(), Some("mink"));

        // 9. Formatting on messy valid code returns canonical TextEdit
        let messy = "package main\nfn F(x int) int{\nreturn x+1\n}\n";
        client_conn
            .sender
            .send(Message::Notification(Notification::new(
                DidChangeTextDocument::METHOD.to_owned(),
                DidChangeTextDocumentParams {
                    text_document: VersionedTextDocumentIdentifier {
                        uri: uri.clone(),
                        version: 3,
                    },
                    content_changes: vec![TextDocumentContentChangeEvent {
                        range: None,
                        range_length: None,
                        text: messy.to_owned(),
                    }],
                },
            )))
            .unwrap();
        let _ = recv_diagnostics(&client_conn);

        let edits = send_req::<Formatting>(
            &client_conn,
            7,
            DocumentFormattingParams {
                text_document: TextDocumentIdentifier { uri: uri.clone() },
                options: FormattingOptions::default(),
                work_done_progress_params: Default::default(),
            },
        )
        .expect("expected formatting edits");
        assert_eq!(edits.len(), 1);
        assert!(edits[0].new_text.contains("    return x + 1\n"));

        // 10. Clean shutdown + exit
        let () = send_req::<Shutdown>(&client_conn, 8, ());
        client_conn
            .sender
            .send(Message::Notification(Notification::new(
                Exit::METHOD.to_owned(),
                (),
            )))
            .unwrap();
        server_handle.join().unwrap();
    }
}
