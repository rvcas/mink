//! Built-in hygienic `#[derive(Clone)]` and `#[derive(Eq)]` expansion for Mink
//! `struct` and `enum` declarations (including generic types).

use std::collections::HashMap;
use std::fmt::Write;

use mink_ast::{Ast, DeclId, DeclKind, IdxRange, TypeParamId};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
use mink_span::{Interner, SourceMap, Span, SyntaxContext};

#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_builtin_derive(
    derive_name: &str,
    decl_id: DeclId,
    attr_span: Span,
    ctx: SyntaxContext,
    ast: &mut Ast,
    sources: &mut SourceMap,
    interner: &mut Interner,
    diagnostics: &mut DiagnosticBag,
) -> Option<Vec<DeclId>> {
    let generated = match derive_name {
        "Clone" => generate_clone(decl_id, attr_span, ast, interner, diagnostics)?,
        "Eq" => generate_eq(decl_id, attr_span, ast, interner, diagnostics)?,
        _ => return None,
    };

    let file_id = sources.add_file(format!("<derive({derive_name})>"), &generated);
    ast.record_expansion_file(file_id, attr_span.file);
    let empty_splices = HashMap::new();
    let decls = mink_parser::parse_decls_fragment(
        file_id,
        &generated,
        ctx,
        &empty_splices,
        ast,
        interner,
        diagnostics,
    );
    Some(decls)
}

fn format_type_params_decl(
    ast: &Ast,
    range: IdxRange<TypeParamId>,
    interner: &Interner,
) -> (String, String) {
    if range.is_empty() {
        return (String::new(), String::new());
    }
    let mut decl_parts = Vec::new();
    let mut use_parts = Vec::new();
    for &tpid in ast.type_param_slice(range) {
        let name = interner.resolve(ast.type_params.name()[tpid.index()]);
        let bounds = ast.type_params.bounds()[tpid.index()];
        if bounds.is_empty() {
            decl_parts.push(name.to_owned());
        } else {
            let bs: Vec<String> = ast
                .type_slice(bounds)
                .iter()
                .map(|&b| ast.format_type(b, interner))
                .collect();
            decl_parts.push(format!("{name} {}", bs.join(" + ")));
        }
        use_parts.push(name.to_owned());
    }
    (
        format!("[{}]", decl_parts.join(", ")),
        format!("[{}]", use_parts.join(", ")),
    )
}

fn generate_clone(
    decl_id: DeclId,
    attr_span: Span,
    ast: &Ast,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> Option<String> {
    match ast.decl_kind(decl_id) {
        DeclKind::Struct {
            name,
            type_params,
            fields,
            ..
        } => {
            let type_name = interner.resolve(name);
            let (tp_decl, tp_use) = format_type_params_decl(ast, type_params, interner);
            let mut inits = Vec::new();
            for &fid in ast.field_slice(fields) {
                let fname = interner.resolve(ast.fields.name()[fid.index()]);
                inits.push(format!("{fname}: self.{fname}"));
            }
            Some(format!(
                "impl{tp_decl} {type_name}{tp_use} {{\n    fn Clone(*self) {type_name}{tp_use} {{\n        return {type_name}{tp_use}{{{}}}\n    }}\n}}\n",
                inits.join(", ")
            ))
        }
        DeclKind::Enum {
            name,
            type_params,
            variants,
            ..
        } => {
            let type_name = interner.resolve(name);
            let (tp_decl, tp_use) = format_type_params_decl(ast, type_params, interner);
            let mut arms = String::new();
            for &vid in ast.variant_slice(variants) {
                let vname = interner.resolve(ast.variants.name()[vid.index()]);
                let fcount = ast.variants.fields()[vid.index()].len();
                if fcount == 0 {
                    let _ = writeln!(
                        arms,
                        "            {type_name}.{vname} => {{ return {type_name}{tp_use}.{vname} }}"
                    );
                } else {
                    let bindings: Vec<String> = (0..fcount).map(|i| format!("_f{i}")).collect();
                    let blist = bindings.join(", ");
                    let _ = writeln!(
                        arms,
                        "            {type_name}.{vname}({blist}) => {{ return {type_name}{tp_use}.{vname}({blist}) }}"
                    );
                }
            }
            Some(format!(
                "impl{tp_decl} {type_name}{tp_use} {{\n    fn Clone(*self) {type_name}{tp_use} {{\n        match *self {{\n{arms}        }}\n    }}\n}}\n"
            ))
        }
        _ => {
            diagnostics.push(
                Diagnostic::error("`#[derive(Clone)]` can only be applied to a `struct` or `enum`")
                    .with_code("E0275")
                    .with_label(attr_span, "expected `struct` or `enum` declaration"),
            );
            None
        }
    }
}

fn generate_eq(
    decl_id: DeclId,
    attr_span: Span,
    ast: &Ast,
    interner: &Interner,
    diagnostics: &mut DiagnosticBag,
) -> Option<String> {
    match ast.decl_kind(decl_id) {
        DeclKind::Struct {
            name,
            type_params,
            fields,
            ..
        } => {
            let type_name = interner.resolve(name);
            let (tp_decl, tp_use) = format_type_params_decl(ast, type_params, interner);
            let mut checks = String::new();
            for &fid in ast.field_slice(fields) {
                let fname = interner.resolve(ast.fields.name()[fid.index()]);
                let _ = writeln!(
                    checks,
                    "        if self.{fname} != other.{fname} {{ return false }}"
                );
            }
            Some(format!(
                "impl{tp_decl} {type_name}{tp_use} {{\n    fn Eq(*self, other *{type_name}{tp_use}) bool {{\n{checks}        return true\n    }}\n}}\n"
            ))
        }
        DeclKind::Enum {
            name,
            type_params,
            variants,
            ..
        } => {
            let type_name = interner.resolve(name);
            let (tp_decl, tp_use) = format_type_params_decl(ast, type_params, interner);
            let mut arms = String::new();
            let vcount = variants.len();
            for &vid in ast.variant_slice(variants) {
                let vname = interner.resolve(ast.variants.name()[vid.index()]);
                let fcount = ast.variants.fields()[vid.index()].len();
                let fallback = if vcount > 1 {
                    "                    _ => { return false }\n"
                } else {
                    ""
                };
                if fcount == 0 {
                    let _ = write!(
                        arms,
                        "            {type_name}.{vname} => {{\n                match *other {{\n                    {type_name}.{vname} => {{ return true }}\n{fallback}                }}\n            }}\n"
                    );
                } else {
                    let lhs_b: Vec<String> = (0..fcount).map(|i| format!("_a{i}")).collect();
                    let rhs_b: Vec<String> = (0..fcount).map(|i| format!("_b{i}")).collect();
                    let mut cmps = String::new();
                    for i in 0..fcount {
                        let _ = write!(cmps, "if _a{i} != _b{i} {{ return false }}; ");
                    }
                    let _ = write!(
                        arms,
                        "            {type_name}.{vname}({}) => {{\n                match *other {{\n                    {type_name}.{vname}({}) => {{ {cmps}return true }}\n{fallback}                }}\n            }}\n",
                        lhs_b.join(", "),
                        rhs_b.join(", ")
                    );
                }
            }
            Some(format!(
                "impl{tp_decl} {type_name}{tp_use} {{\n    fn Eq(*self, other *{type_name}{tp_use}) bool {{\n        match *self {{\n{arms}        }}\n    }}\n}}\n"
            ))
        }
        _ => {
            diagnostics.push(
                Diagnostic::error("`#[derive(Eq)]` can only be applied to a `struct` or `enum`")
                    .with_code("E0275")
                    .with_label(attr_span, "expected `struct` or `enum` declaration"),
            );
            None
        }
    }
}
