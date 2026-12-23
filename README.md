# Mink

Mink is a statically typed, compiled programming language written in Rust with a Cranelift AOT backend and a custom Rust runtime.

It combines Go's simplicity, syntax, and concurrency/GC runtime model with:
- Algebraic data types (`type Foo enum { ... }`) and `Option[T]` / `Result[T, E]` (no `nil`, no zero initialization)
- Explicit interfaces (`type Foo interface { ... }`, `impl Interface for Type`, orphan rule, associated types, default methods) with monomorphized static dispatch in generic bounds and fat-pointer dynamic dispatch in value positions (no `dyn` keyword)
- Pure, hygienic, untyped AST macros executed via Cranelift JIT (`#[derive(...)]`, `Macro!(...)`)
- Explicit function signatures (return type wins) and explicit returns (zero implicit values)

## Workspace Crates

- `mink-span` — source files, byte spans, `SyntaxContext` hygiene marks, string interner
- `mink-diagnostics` — shared `miette`-backed diagnostics crate (no per-pass error enums)
- `mink-status` — Cargo-inspired terminal status reporter with Mink's glyph + rail style
- `mink-lexer` — lexer with Go-style automatic semicolon insertion (ASI)
- `mink-ast` — Data-Oriented Design Struct-of-Arrays (SoA) AST
- `mink-parser` — recursive-descent + Pratt parser with error recovery
- `mink-types` — interned type arena, generic substitution, interface definitions, and C/Go memory layouts + GC pointer bitmaps
- `mink-sema` — name resolution, interface/impl verification, local Hindley-Milner / bidirectional type checking, exhaustiveness, and escape analysis
- `mink-mono` — worklist-driven monomorphization and dynamic interface vtable collection
- `mink-mir` — typed CFG mid-level IR
- `mink-codegen` — shared Cranelift CLIF lowering (with vtable trampolines) for both AOT (`cranelift-object`) and in-process JIT (`cranelift-jit`)
- `mink-rt` — linkable Rust runtime
- `mink-driver` — end-to-end compiler pipeline driver
- `mink-test-support` — custom `indoc` + `insta` snapshot macros embedding Mink source text
- `mink-cli` — CLI wrapper (`mink check`, `mink build`)
