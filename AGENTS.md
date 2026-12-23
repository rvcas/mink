# Mink Engineering & Compiler Conventions

## Architecture Rules
- **Workspace crates:** Keep passes separated into logical, focused crates (`mink-span`, `mink-diagnostics`, `mink-status`, `mink-lexer`, `mink-ast`, `mink-parser`, `mink-types`, `mink-sema`, `mink-mono`, `mink-mir`, `mink-codegen`, `mink-rt`, `mink-driver`, `mink-test-support`, `mink-cli`). Split crates before any single crate grows overly large.
- **Data-Oriented Design (SoA AST):** `mink-ast` stores AST nodes in parallel Struct-of-Arrays tables indexed by compact `u32` handle newtypes (`ExprId`, `StmtId`, `DeclId`, `TypeId`, `ParamId`) and contiguous `IdxRange` slices into flat pools. Avoid pointer-chasing (`Box<Expr>`) trees.
- **Shared Diagnostics (`mink-diagnostics`):** All passes emit `miette`-backed `Diagnostic` values directly into a `DiagnosticBag`. Never define per-pass error enums for lexer, parser, or typechecker errors.
- **End-to-End Slices:** Develop features vertically through the full pipeline (lex → parse → sema → mono → MIR → Cranelift CLIF / AOT / JIT → runtime) so the whole compiler stays coherent at every step.

## Testing Rules
- **Never write tests that invoke the `mink` binary or spawn compiled output executables.**
  - End-to-end execution tests run the shared CLIF lowering through `cranelift-jit` in-process.
  - AOT emission tests verify `cranelift-object` produces object bytes in-process without spawning processes.
- **Never write tests that verify third-party libraries do what they promise** (do not test `miette`, `insta`, `indoc`, or Cranelift library internals).
- **Snapshot testing:** Use `cargo insta` via the custom `indoc`-based macros in `mink-test-support` (`snapshot_ast!`, `snapshot_diag!`, `snapshot_mir!`, `snapshot_clif!`) so every `.snap` file embeds the Mink source text directly and omits inline Rust expressions.
