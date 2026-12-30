//! Open document tracking and frontend analysis snapshots for `mink-lsp`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use lsp_types::Uri;
use mink_driver::{CompileOutput, collect_mink_files, is_test_mink_file};
use mink_span::FileId;

use crate::convert::uri_to_path;

/// An open editor buffer tracked by the language server.
#[derive(Debug, Clone)]
pub struct OpenDocument {
    pub uri: Uri,
    pub path: PathBuf,
    pub text: String,
    pub version: i32,
}

/// Snapshot of frontend analysis for a single target document and its enclosing package.
pub struct AnalyzedDocument {
    pub output: CompileOutput,
    pub file_id: FileId,
    pub text: String,
}

/// Mutable in-memory server state tracking all open editor documents.
#[derive(Default)]
pub struct LspState {
    docs: HashMap<Uri, OpenDocument>,
}

impl LspState {
    pub fn open(&mut self, uri: Uri, text: String, version: i32) {
        let path = uri_to_path(&uri).unwrap_or_else(|| PathBuf::from(uri.as_str()));
        self.docs.insert(
            uri.clone(),
            OpenDocument {
                uri,
                path,
                text,
                version,
            },
        );
    }

    pub fn update(&mut self, uri: &Uri, text: String, version: i32) {
        if let Some(doc) = self.docs.get_mut(uri) {
            doc.text = text;
            doc.version = version;
        } else {
            self.open(uri.clone(), text, version);
        }
    }

    pub fn close(&mut self, uri: &Uri) {
        self.docs.remove(uri);
    }

    pub fn get(&self, uri: &Uri) -> Option<&OpenDocument> {
        self.docs.get(uri)
    }

    /// Analyzes the open document at `uri` together with sibling package files in the same
    /// directory and any open overlays, stopping after semantic analysis for low latency.
    pub fn analyze(&self, uri: &Uri) -> Option<AnalyzedDocument> {
        let doc = self.docs.get(uri)?;
        let root_dir = doc
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();

        let include_tests = is_test_mink_file(&doc.path);
        let mut disk_files = if root_dir.is_dir() {
            collect_mink_files(&root_dir, include_tests).unwrap_or_default()
        } else {
            Vec::new()
        };
        // When editing a single `*_test.mink` file, keep sibling non-test files + this test file
        // (avoiding pulling unrelated `foo_test` black-box packages into the same package unit).
        if include_tests {
            disk_files.retain(|p| !is_test_mink_file(p) || p == &doc.path);
        }

        // Collect all open overlays that live inside `root_dir` (and match test inclusion).
        let mut overlays: Vec<(PathBuf, String)> = self
            .docs
            .values()
            .filter(|d| {
                d.path.parent().unwrap_or(Path::new(".")) == root_dir
                    && (!is_test_mink_file(&d.path) || d.path == doc.path)
            })
            .map(|d| (d.path.clone(), d.text.clone()))
            .collect();
        if !overlays.iter().any(|(p, _)| p == &doc.path) {
            overlays.push((doc.path.clone(), doc.text.clone()));
        }

        let output = mink_driver::analyze_frontend_with_overlays(&root_dir, &disk_files, &overlays);
        let target_name = doc.path.display().to_string();
        let file_id = find_file_id(&output, &target_name).unwrap_or(FileId(0));

        Some(AnalyzedDocument {
            output,
            file_id,
            text: doc.text.clone(),
        })
    }
}

fn find_file_id(output: &CompileOutput, target_name: &str) -> Option<FileId> {
    for (idx, file) in output.sources.files().iter().enumerate() {
        if file.name == target_name {
            return Some(FileId(idx as u32));
        }
    }
    None
}
