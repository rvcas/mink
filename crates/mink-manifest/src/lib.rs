//! `mink.toml` project manifest parser, project discovery, dependency resolution,
//! and package scaffolding for Mink projects.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{FileId, SourceMap, Span};

/// Standard manifest filename searched by `mink` commands.
pub const MANIFEST_FILE: &str = "mink.toml";

/// Parsed `[package]` metadata from `mink.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageMeta {
    pub name: String,
    pub version: String,
    pub edition: Option<String>,
    pub entry: Option<String>,
    pub description: Option<String>,
}

/// Dependency specification from `[dependencies]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencySpec {
    pub path: Option<PathBuf>,
    pub version: Option<String>,
}

/// Parsed `mink.toml` manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub package: PackageMeta,
    pub dependencies: BTreeMap<String, DependencySpec>,
}

/// A loaded Mink project rooted at the directory containing `mink.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Project {
    pub root_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest: Manifest,
}

impl Manifest {
    /// Parses and validates a `mink.toml` source string, attaching spans into `sources`.
    pub fn parse_into(
        filename: &str,
        source: &str,
        sources: &mut SourceMap,
    ) -> Result<Self, DiagnosticBag> {
        let file_id = sources.add_file(filename, source);
        let mut diagnostics = DiagnosticBag::new();
        let parsed = parse_toml(source, file_id, &mut diagnostics);
        if diagnostics.has_errors() {
            return Err(diagnostics);
        }

        let pkg_table = parsed.sections.get("package");
        let Some(pkg_entries) = pkg_table else {
            diagnostics.push(
                Diagnostic::error("missing required `[package]` section in `mink.toml`")
                    .with_code("E0901")
                    .with_label(Span::new(file_id, 0, 0), "expected `[package]` table"),
            );
            return Err(diagnostics);
        };

        let name = match pkg_entries.get("name") {
            Some((TomlValue::Str(s), sp)) => {
                if !is_valid_package_name(s) {
                    diagnostics.push(
                        Diagnostic::error(format!("invalid package name `{s}`"))
                            .with_code("E0902")
                            .with_label(
                                *sp,
                                "must start with a letter or `_` and contain only ASCII alphanumerics, `_`, or `-`",
                            ),
                    );
                }
                s.clone()
            }
            Some((_, sp)) => {
                diagnostics.push(
                    Diagnostic::error("`package.name` must be a string")
                        .with_code("E0902")
                        .with_label(*sp, "expected string"),
                );
                String::new()
            }
            None => {
                diagnostics.push(
                    Diagnostic::error("missing required field `package.name` in `mink.toml`")
                        .with_code("E0901")
                        .with_label(
                            parsed
                                .section_spans
                                .get("package")
                                .copied()
                                .unwrap_or(Span::new(file_id, 0, 0)),
                            "missing `name = \"...\"`",
                        ),
                );
                String::new()
            }
        };

        let version = match pkg_entries.get("version") {
            Some((TomlValue::Str(s), sp)) => {
                if !is_valid_semver(s) {
                    diagnostics.push(
                        Diagnostic::error(format!("invalid semantic version `{s}`"))
                            .with_code("E0903")
                            .with_label(*sp, "expected `MAJOR.MINOR.PATCH` (e.g. `0.1.0`)"),
                    );
                }
                s.clone()
            }
            Some((_, sp)) => {
                diagnostics.push(
                    Diagnostic::error("`package.version` must be a string")
                        .with_code("E0903")
                        .with_label(*sp, "expected string"),
                );
                String::new()
            }
            None => {
                diagnostics.push(
                    Diagnostic::error("missing required field `package.version` in `mink.toml`")
                        .with_code("E0901")
                        .with_label(
                            parsed
                                .section_spans
                                .get("package")
                                .copied()
                                .unwrap_or(Span::new(file_id, 0, 0)),
                            "missing `version = \"0.1.0\"`",
                        ),
                );
                String::new()
            }
        };

        let edition = extract_optional_str(pkg_entries, "edition", &mut diagnostics);
        let entry = extract_optional_str(pkg_entries, "entry", &mut diagnostics);
        let description = extract_optional_str(pkg_entries, "description", &mut diagnostics);

        let mut dependencies = BTreeMap::new();
        if let Some(dep_entries) = parsed.sections.get("dependencies") {
            for (dep_name, (val, sp)) in dep_entries {
                if !is_valid_package_name(dep_name) {
                    diagnostics.push(
                        Diagnostic::error(format!("invalid dependency name `{dep_name}`"))
                            .with_code("E0904")
                            .with_label(*sp, "invalid dependency identifier"),
                    );
                    continue;
                }
                match val {
                    TomlValue::Str(ver) => {
                        if !is_valid_semver(ver) {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "invalid version `{ver}` for dependency `{dep_name}`"
                                ))
                                .with_code("E0904")
                                .with_label(*sp, "expected `MAJOR.MINOR.PATCH`"),
                            );
                        }
                        dependencies.insert(
                            dep_name.clone(),
                            DependencySpec {
                                path: None,
                                version: Some(ver.clone()),
                            },
                        );
                    }
                    TomlValue::InlineTable(fields) => {
                        let path = match fields.get("path") {
                            Some((TomlValue::Str(p), _)) => Some(PathBuf::from(p)),
                            Some((_, fsp)) => {
                                diagnostics.push(
                                    Diagnostic::error(format!(
                                        "dependency `{dep_name}` field `path` must be a string"
                                    ))
                                    .with_code("E0904")
                                    .with_label(*fsp, "expected string"),
                                );
                                None
                            }
                            None => None,
                        };
                        let version = match fields.get("version") {
                            Some((TomlValue::Str(v), _)) => Some(v.clone()),
                            Some((_, fsp)) => {
                                diagnostics.push(
                                    Diagnostic::error(format!(
                                        "dependency `{dep_name}` field `version` must be a string"
                                    ))
                                    .with_code("E0904")
                                    .with_label(*fsp, "expected string"),
                                );
                                None
                            }
                            None => None,
                        };
                        if path.is_none() && version.is_none() {
                            diagnostics.push(
                                Diagnostic::error(format!(
                                    "dependency `{dep_name}` must specify `path` or `version`"
                                ))
                                .with_code("E0904")
                                .with_label(*sp, "empty dependency specification"),
                            );
                        }
                        dependencies.insert(dep_name.clone(), DependencySpec { path, version });
                    }
                    _ => {
                        diagnostics.push(
                            Diagnostic::error(format!(
                                "invalid specification for dependency `{dep_name}`"
                            ))
                            .with_code("E0904")
                            .with_label(
                                *sp,
                                "expected version string or inline table `{ path = \"...\" }`",
                            ),
                        );
                    }
                }
            }
        }

        if diagnostics.has_errors() {
            return Err(diagnostics);
        }

        Ok(Self {
            package: PackageMeta {
                name,
                version,
                edition,
                entry,
                description,
            },
            dependencies,
        })
    }

    /// Convenience parser that creates its own temporary [`SourceMap`].
    pub fn parse(source: &str) -> Result<Self, (SourceMap, DiagnosticBag)> {
        let mut sources = SourceMap::new();
        match Self::parse_into(MANIFEST_FILE, source, &mut sources) {
            Ok(m) => Ok(m),
            Err(bag) => Err((sources, bag)),
        }
    }

    /// Renders this manifest back to canonical `mink.toml` format.
    pub fn to_toml(&self) -> String {
        let mut out = String::new();
        out.push_str("[package]\n");
        out.push_str(&format!(
            "name = \"{}\"\n",
            escape_toml_str(&self.package.name)
        ));
        out.push_str(&format!(
            "version = \"{}\"\n",
            escape_toml_str(&self.package.version)
        ));
        if let Some(edition) = &self.package.edition {
            out.push_str(&format!("edition = \"{}\"\n", escape_toml_str(edition)));
        }
        if let Some(entry) = &self.package.entry {
            out.push_str(&format!("entry = \"{}\"\n", escape_toml_str(entry)));
        }
        if let Some(desc) = &self.package.description {
            out.push_str(&format!("description = \"{}\"\n", escape_toml_str(desc)));
        }
        if !self.dependencies.is_empty() {
            out.push_str("\n[dependencies]\n");
            for (name, spec) in &self.dependencies {
                match (&spec.path, &spec.version) {
                    (Some(path), Some(ver)) => {
                        out.push_str(&format!(
                            "{name} = {{ path = \"{}\", version = \"{}\" }}\n",
                            escape_toml_str(&path.display().to_string()),
                            escape_toml_str(ver)
                        ));
                    }
                    (Some(path), None) => {
                        out.push_str(&format!(
                            "{name} = {{ path = \"{}\" }}\n",
                            escape_toml_str(&path.display().to_string())
                        ));
                    }
                    (None, Some(ver)) => {
                        out.push_str(&format!("{name} = \"{}\"\n", escape_toml_str(ver)));
                    }
                    (None, None) => {}
                }
            }
        }
        out
    }
}

impl Project {
    /// Walks upward from `start` (a file or directory) looking for a `mink.toml` file.
    pub fn discover(start: &Path) -> Option<PathBuf> {
        let mut cur = if start.is_file() {
            start.parent()?.to_path_buf()
        } else {
            start.to_path_buf()
        };
        if cur.as_os_str().is_empty() {
            cur = PathBuf::from(".");
        }
        loop {
            let candidate = cur.join(MANIFEST_FILE);
            if candidate.is_file() {
                return Some(candidate);
            }
            if !cur.pop() {
                return None;
            }
        }
    }

    /// Loads a [`Project`] from a `mink.toml` file or a directory containing `mink.toml`.
    pub fn load(path: &Path) -> Result<Self, (SourceMap, DiagnosticBag)> {
        let manifest_path = if path.is_dir() {
            path.join(MANIFEST_FILE)
        } else {
            path.to_path_buf()
        };
        let root_dir = manifest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        let mut sources = SourceMap::new();
        let src = match fs::read_to_string(&manifest_path) {
            Ok(s) => s,
            Err(err) => {
                let mut bag = DiagnosticBag::new();
                bag.push(
                    Diagnostic::error(format!(
                        "failed to read `{}`: {err}",
                        manifest_path.display()
                    ))
                    .with_code("E0900"),
                );
                return Err((sources, bag));
            }
        };
        let manifest =
            Manifest::parse_into(&manifest_path.display().to_string(), &src, &mut sources)
                .map_err(|bag| (sources, bag))?;
        Ok(Self {
            root_dir,
            manifest_path,
            manifest,
        })
    }

    /// Discovers and loads the nearest enclosing [`Project`] for `start`, if any.
    pub fn discover_and_load(start: &Path) -> Option<Result<Self, (SourceMap, DiagnosticBag)>> {
        let manifest_path = Self::discover(start)?;
        Some(Self::load(&manifest_path))
    }

    /// Returns the entry package directory for this project (`package.entry`, or `src/`
    /// if it contains `.mink` files, otherwise `root_dir`).
    pub fn entry_dir(&self) -> PathBuf {
        if let Some(entry) = &self.manifest.package.entry {
            return self.root_dir.join(entry);
        }
        let src_dir = self.root_dir.join("src");
        if src_dir.is_dir() && dir_has_mink_files(&src_dir) {
            return src_dir;
        }
        self.root_dir.clone()
    }

    /// Resolves a non-`std/*` import path against this project's dependencies and local
    /// package tree (e.g. `"mylib"`, `"mylib/sub"`, `"<pkg_name>/util"`, or `"util"`).
    pub fn resolve_import(&self, import_path: &str) -> Option<PathBuf> {
        if import_path.is_empty() || import_path.starts_with("std/") {
            return None;
        }
        let (head, rest) = match import_path.split_once('/') {
            Some((h, r)) => (h, Some(r)),
            None => (import_path, None),
        };

        // 1. Named path dependency (`[dependencies] <head> = { path = "..." }`)
        if let Some(dep) = self.manifest.dependencies.get(head)
            && let Some(dep_rel) = &dep.path
        {
            let dep_root = self.root_dir.join(dep_rel);
            let dep_base = Project::load(&dep_root)
                .map(|p| p.entry_dir())
                .unwrap_or(dep_root);
            let candidate = match rest {
                Some(sub) => dep_base.join(sub),
                None => dep_base,
            };
            if candidate.is_dir() {
                return Some(candidate);
            }
        }

        // 2. Self-prefixed project import (`"<package.name>/sub"`)
        if head == self.manifest.package.name
            && let Some(sub) = rest
        {
            let in_root = self.root_dir.join(sub);
            if in_root.is_dir() {
                return Some(in_root);
            }
            let in_src = self.root_dir.join("src").join(sub);
            if in_src.is_dir() {
                return Some(in_src);
            }
        }

        // 3. Direct subdirectory under project root or `src/`
        let in_root = self.root_dir.join(import_path);
        if in_root.is_dir() {
            return Some(in_root);
        }
        let in_src = self.root_dir.join("src").join(import_path);
        if in_src.is_dir() {
            return Some(in_src);
        }
        None
    }

    /// Scaffolds a new Mink project in `dir` with `mink.toml` and starter `.mink` files.
    pub fn scaffold(dir: &Path, name: &str, is_lib: bool) -> std::io::Result<Self> {
        fs::create_dir_all(dir)?;
        let manifest = Manifest {
            package: PackageMeta {
                name: name.to_owned(),
                version: "0.1.0".to_owned(),
                edition: Some("2026".to_owned()),
                entry: None,
                description: None,
            },
            dependencies: BTreeMap::new(),
        };
        let manifest_path = dir.join(MANIFEST_FILE);
        if !manifest_path.exists() {
            fs::write(&manifest_path, manifest.to_toml())?;
        }
        if is_lib {
            let pkg_ident = sanitize_ident(name);
            let lib_path = dir.join(format!("{pkg_ident}.mink"));
            if !lib_path.exists() {
                fs::write(
                    &lib_path,
                    format!(
                        "package {pkg_ident}\n\nfn Add(a int, b int) int {{\n    return a + b\n}}\n"
                    ),
                )?;
            }
            let test_path = dir.join(format!("{pkg_ident}_test.mink"));
            if !test_path.exists() {
                fs::write(
                    &test_path,
                    format!(
                        "package {pkg_ident}\n\nimport \"std/testing\"\n\nfn TestAdd(t *testing.T) {{\n    t.AssertEq(Add(2, 3), 5)\n}}\n"
                    ),
                )?;
            }
        } else {
            let main_path = dir.join("main.mink");
            if !main_path.exists() {
                fs::write(
                    &main_path,
                    "package main\n\nimport \"std/fmt\"\n\nfn Main() {\n    fmt.Println(\"Hello from Mink!\")\n}\n",
                )?;
            }
            let test_path = dir.join("main_test.mink");
            if !test_path.exists() {
                fs::write(
                    &test_path,
                    "package main\n\nimport \"std/testing\"\n\nfn TestSmoke(t *testing.T) {\n    t.AssertEq(1 + 1, 2)\n}\n",
                )?;
            }
        }
        Ok(Self {
            root_dir: dir.to_path_buf(),
            manifest_path,
            manifest,
        })
    }
}

fn dir_has_mink_files(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().is_some_and(|e| e == "mink") {
            return true;
        }
    }
    false
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::new();
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else if ch == '-' {
            out.push('_');
        }
    }
    if out.is_empty() {
        "pkg".to_owned()
    } else {
        out
    }
}

fn is_valid_package_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn is_valid_semver(s: &str) -> bool {
    let base = s.split(['-', '+']).next().unwrap_or("");
    let parts: Vec<&str> = base.split('.').collect();
    if parts.len() != 3 {
        return false;
    }
    parts
        .iter()
        .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

fn escape_toml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

// ============================================================================
// Lightweight Span-Preserving TOML Subset Parser
// ============================================================================

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum TomlValue {
    Str(String),
    Int(i64),
    Bool(bool),
    Array(Vec<(TomlValue, Span)>),
    InlineTable(BTreeMap<String, (TomlValue, Span)>),
}

struct ParsedToml {
    sections: BTreeMap<String, BTreeMap<String, (TomlValue, Span)>>,
    section_spans: BTreeMap<String, Span>,
}

fn extract_optional_str(
    table: &BTreeMap<String, (TomlValue, Span)>,
    key: &str,
    diagnostics: &mut DiagnosticBag,
) -> Option<String> {
    match table.get(key) {
        Some((TomlValue::Str(s), _)) => Some(s.clone()),
        Some((_, sp)) => {
            diagnostics.push(
                Diagnostic::error(format!("`package.{key}` must be a string"))
                    .with_code("E0902")
                    .with_label(*sp, "expected string"),
            );
            None
        }
        None => None,
    }
}

struct TomlParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    file: FileId,
    diagnostics: &'a mut DiagnosticBag,
}

impl<'a> TomlParser<'a> {
    fn span(&self, start: usize, end: usize) -> Span {
        Span::new(self.file, start as u32, end as u32)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws_inline(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
    }

    fn skip_comment(&mut self) {
        if self.peek() == Some(b'#') {
            while let Some(b) = self.peek() {
                if b == b'\n' {
                    break;
                }
                self.pos += 1;
            }
        }
    }

    fn skip_ws_and_newlines(&mut self) {
        loop {
            while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                self.pos += 1;
            }
            if self.peek() == Some(b'#') {
                self.skip_comment();
            } else {
                break;
            }
        }
    }

    fn skip_to_next_line(&mut self) {
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'\n' {
                break;
            }
        }
    }

    fn parse_bare_or_quoted_key(&mut self) -> Option<(String, Span)> {
        self.skip_ws_inline();
        let start = self.pos;
        match self.peek()? {
            b'"' => self.parse_basic_string(),
            b'\'' => self.parse_literal_string(),
            _ => {
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if self.pos == start {
                    None
                } else {
                    Some((
                        self.src[start..self.pos].to_owned(),
                        self.span(start, self.pos),
                    ))
                }
            }
        }
    }

    fn parse_basic_string(&mut self) -> Option<(String, Span)> {
        let start = self.pos;
        self.pos += 1; // opening `"`
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.pos += 1;
                return Some((out, self.span(start, self.pos)));
            }
            if b == b'\n' {
                self.diagnostics.push(
                    Diagnostic::error("unterminated string literal in `mink.toml`")
                        .with_code("E0905")
                        .with_label(self.span(start, self.pos), "unterminated string"),
                );
                return None;
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek()?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => {
                        self.diagnostics.push(
                            Diagnostic::error(format!(
                                "invalid escape sequence `\\{}` in `mink.toml`",
                                other as char
                            ))
                            .with_code("E0905")
                            .with_label(self.span(self.pos - 2, self.pos), "unknown escape"),
                        );
                        return None;
                    }
                }
            } else {
                let ch = self.src[self.pos..].chars().next()?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        self.diagnostics.push(
            Diagnostic::error("unterminated string literal in `mink.toml`")
                .with_code("E0905")
                .with_label(self.span(start, self.pos), "unterminated string"),
        );
        None
    }

    fn parse_literal_string(&mut self) -> Option<(String, Span)> {
        let start = self.pos;
        self.pos += 1; // opening `'`
        let content_start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'\'' {
                let s = self.src[content_start..self.pos].to_owned();
                self.pos += 1;
                return Some((s, self.span(start, self.pos)));
            }
            if b == b'\n' {
                break;
            }
            self.pos += 1;
        }
        self.diagnostics.push(
            Diagnostic::error("unterminated literal string in `mink.toml`")
                .with_code("E0905")
                .with_label(self.span(start, self.pos), "unterminated string"),
        );
        None
    }

    fn parse_value(&mut self) -> Option<(TomlValue, Span)> {
        self.skip_ws_inline();
        let start = self.pos;
        match self.peek()? {
            b'"' => {
                let (s, sp) = self.parse_basic_string()?;
                Some((TomlValue::Str(s), sp))
            }
            b'\'' => {
                let (s, sp) = self.parse_literal_string()?;
                Some((TomlValue::Str(s), sp))
            }
            b'{' => self.parse_inline_table(),
            b'[' => self.parse_array(),
            _ => {
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'+' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let raw = &self.src[start..self.pos];
                let sp = self.span(start, self.pos);
                if raw == "true" {
                    Some((TomlValue::Bool(true), sp))
                } else if raw == "false" {
                    Some((TomlValue::Bool(false), sp))
                } else if let Ok(n) = raw.replace('_', "").parse::<i64>() {
                    Some((TomlValue::Int(n), sp))
                } else {
                    self.diagnostics.push(
                        Diagnostic::error(format!("invalid TOML value `{raw}`"))
                            .with_code("E0905")
                            .with_label(sp, "unexpected value"),
                    );
                    None
                }
            }
        }
    }

    fn parse_inline_table(&mut self) -> Option<(TomlValue, Span)> {
        let start = self.pos;
        self.pos += 1; // `{`
        let mut map = BTreeMap::new();
        loop {
            self.skip_ws_inline();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Some((TomlValue::InlineTable(map), self.span(start, self.pos)));
            }
            let Some((k, ksp)) = self.parse_bare_or_quoted_key() else {
                self.diagnostics.push(
                    Diagnostic::error("expected key in inline table")
                        .with_code("E0905")
                        .with_label(self.span(self.pos, self.pos), "expected key"),
                );
                return None;
            };
            self.skip_ws_inline();
            if self.peek() != Some(b'=') {
                self.diagnostics.push(
                    Diagnostic::error("expected `=` after inline table key")
                        .with_code("E0905")
                        .with_label(ksp, "expected `=` after this key"),
                );
                return None;
            }
            self.pos += 1;
            let (val, vsp) = self.parse_value()?;
            map.insert(k, (val, vsp));
            self.skip_ws_inline();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Some((TomlValue::InlineTable(map), self.span(start, self.pos)));
                }
                _ => {
                    self.diagnostics.push(
                        Diagnostic::error("expected `,` or `}` in inline table")
                            .with_code("E0905")
                            .with_label(self.span(start, self.pos), "unclosed inline table"),
                    );
                    return None;
                }
            }
        }
    }

    fn parse_array(&mut self) -> Option<(TomlValue, Span)> {
        let start = self.pos;
        self.pos += 1; // `[`
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_newlines();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Some((TomlValue::Array(items), self.span(start, self.pos)));
            }
            let item = self.parse_value()?;
            items.push(item);
            self.skip_ws_and_newlines();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Some((TomlValue::Array(items), self.span(start, self.pos)));
                }
                _ => {
                    self.diagnostics.push(
                        Diagnostic::error("expected `,` or `]` in array")
                            .with_code("E0905")
                            .with_label(self.span(start, self.pos), "unclosed array"),
                    );
                    return None;
                }
            }
        }
    }
}

fn parse_toml(source: &str, file: FileId, diagnostics: &mut DiagnosticBag) -> ParsedToml {
    let mut p = TomlParser {
        src: source,
        bytes: source.as_bytes(),
        pos: 0,
        file,
        diagnostics,
    };
    let mut sections: BTreeMap<String, BTreeMap<String, (TomlValue, Span)>> = BTreeMap::new();
    let mut section_spans: BTreeMap<String, Span> = BTreeMap::new();
    let mut current_section = String::new();

    loop {
        p.skip_ws_and_newlines();
        let Some(b) = p.peek() else {
            break;
        };
        if b == b'[' {
            let start = p.pos;
            p.pos += 1;
            let Some((sec_name, _)) = p.parse_bare_or_quoted_key() else {
                p.diagnostics.push(
                    Diagnostic::error("expected table header name after `[`")
                        .with_code("E0905")
                        .with_label(p.span(start, p.pos), "expected section name"),
                );
                p.skip_to_next_line();
                continue;
            };
            p.skip_ws_inline();
            if p.peek() != Some(b']') {
                p.diagnostics.push(
                    Diagnostic::error("expected `]` to close table header")
                        .with_code("E0905")
                        .with_label(p.span(start, p.pos), "unclosed `[section` header"),
                );
                p.skip_to_next_line();
                continue;
            }
            p.pos += 1;
            let sp = p.span(start, p.pos);
            current_section = sec_name.clone();
            section_spans.entry(sec_name.clone()).or_insert(sp);
            sections.entry(sec_name).or_default();
            p.skip_ws_inline();
            p.skip_comment();
            continue;
        }

        let Some((key, ksp)) = p.parse_bare_or_quoted_key() else {
            let start = p.pos;
            p.skip_to_next_line();
            p.diagnostics.push(
                Diagnostic::error("expected key or `[section]` header in `mink.toml`")
                    .with_code("E0905")
                    .with_label(p.span(start, p.pos), "unexpected syntax"),
            );
            continue;
        };
        p.skip_ws_inline();
        if p.peek() != Some(b'=') {
            p.diagnostics.push(
                Diagnostic::error(format!("expected `=` after key `{key}`"))
                    .with_code("E0905")
                    .with_label(ksp, "expected `=`"),
            );
            p.skip_to_next_line();
            continue;
        }
        p.pos += 1;
        if let Some((val, vsp)) = p.parse_value() {
            sections
                .entry(current_section.clone())
                .or_default()
                .insert(key, (val, vsp));
        } else {
            p.skip_to_next_line();
            continue;
        }
        p.skip_ws_inline();
        p.skip_comment();
        if let Some(next_b) = p.peek()
            && next_b != b'\n'
            && next_b != b'\r'
        {
            let err_start = p.pos;
            p.skip_to_next_line();
            p.diagnostics.push(
                Diagnostic::error("unexpected trailing tokens in `mink.toml`")
                    .with_code("E0905")
                    .with_label(p.span(err_start, p.pos), "unexpected token"),
            );
        }
    }

    ParsedToml {
        sections,
        section_spans,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_manifest_and_roundtrips() {
        let src = r#"
# Example Mink manifest
[package]
name = "demo_app"
version = "0.2.1"
edition = "2026"
entry = "src"

[dependencies]
mylib = { path = "../mylib" }
utils = { path = "./vendor/utils", version = "1.0.0" }
"#;
        let m = Manifest::parse(src).expect("valid manifest");
        assert_eq!(m.package.name, "demo_app");
        assert_eq!(m.package.version, "0.2.1");
        assert_eq!(m.package.edition.as_deref(), Some("2026"));
        assert_eq!(m.package.entry.as_deref(), Some("src"));
        assert_eq!(
            m.dependencies["mylib"].path.as_deref(),
            Some(Path::new("../mylib"))
        );
        assert_eq!(m.dependencies["utils"].version.as_deref(), Some("1.0.0"));

        let rendered = m.to_toml();
        let reparsed = Manifest::parse(&rendered).expect("reparse rendered toml");
        assert_eq!(reparsed, m);
    }

    #[test]
    fn reports_missing_fields_and_invalid_semver() {
        let (_, bag) = Manifest::parse("[package]\nname = \"bad name\"\nversion = \"1.2\"\n")
            .expect_err("expected errors");
        assert!(bag.has_errors());
        assert_eq!(bag.len(), 2);

        let (_, bag2) = Manifest::parse("[dependencies]\nfoo = \"0.1.0\"\n")
            .expect_err("expected missing package");
        assert!(bag2.has_errors());
    }
}
