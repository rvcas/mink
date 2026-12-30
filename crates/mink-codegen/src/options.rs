use std::path::PathBuf;
use std::str::FromStr;

use cranelift_codegen::settings::{self, Configurable};
use mink_diagnostics::{Diagnostic, DiagnosticBag};
pub use mink_mir::OptLevel;
pub use target_lexicon::Triple;
use target_lexicon::{
    Aarch64Architecture, Architecture, BinaryFormat, CallingConvention, Endianness,
    OperatingSystem, PointerWidth,
};

/// Default native executable suffix for `triple` (`".exe"` on Windows, `""` elsewhere).
pub fn default_exe_extension(triple: &Triple) -> &'static str {
    if triple.operating_system == OperatingSystem::Windows {
        ".exe"
    } else {
        ""
    }
}

/// Default relocatable object file suffix for `triple` (`".obj"` for COFF, `".o"` elsewhere).
pub fn default_obj_extension(triple: &Triple) -> &'static str {
    if triple.binary_format == BinaryFormat::Coff {
        ".obj"
    } else {
        ".o"
    }
}

/// Configuration controlling optimization level, cross-compilation target, DWARF debug emission,
/// extra native linker inputs, and incremental per-package CGU caching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodegenOptions {
    pub opt_level: OptLevel,
    pub target: Option<Triple>,
    pub debug_info: bool,
    pub link_libs: Vec<String>,
    pub link_search_dirs: Vec<PathBuf>,
    pub cache_dir: Option<PathBuf>,
}

impl Default for CodegenOptions {
    fn default() -> Self {
        Self {
            opt_level: OptLevel::O0,
            target: None,
            debug_info: true,
            link_libs: Vec::new(),
            link_search_dirs: Vec::new(),
            cache_dir: None,
        }
    }
}

impl CodegenOptions {
    /// Builds options for `opt_level` using the CLI default debug-info policy
    /// (`true` for `O0`/`O1`, `false` for `O2`/`Os`).
    pub fn for_opt_level(opt_level: OptLevel) -> Self {
        Self {
            opt_level,
            debug_info: opt_level.default_debug_info(),
            ..Self::default()
        }
    }

    /// Resolves `self.target` or falls back to [`Triple::host()`].
    pub fn effective_triple(&self) -> Triple {
        self.target.clone().unwrap_or_else(Triple::host)
    }
}

/// Applies Mink's [`OptLevel`] settings to a Cranelift `settings::Builder`.
///
/// Every level produces a distinct `(opt_level, enable_licm, enable_alias_analysis)` configuration:
/// - `O0`: `opt_level = "none"`
/// - `O1`: `opt_level = "speed"`, `enable_licm = "false"`, `enable_alias_analysis = "false"`
/// - `O2`: `opt_level = "speed"`, `enable_licm = "true"`, `enable_alias_analysis = "true"`
/// - `Os`: `opt_level = "speed_and_size"`, `enable_licm = "true"`, `enable_alias_analysis = "true"`
pub(crate) fn configure_opt_level(flag_builder: &mut settings::Builder, opt_level: OptLevel) {
    flag_builder
        .set("opt_level", opt_level.cranelift_opt_level())
        .expect("valid opt_level setting");
    match opt_level {
        OptLevel::O0 => {}
        OptLevel::O1 => {
            flag_builder
                .set("enable_licm", "false")
                .expect("valid enable_licm setting");
            flag_builder
                .set("enable_alias_analysis", "false")
                .expect("valid enable_alias_analysis setting");
        }
        OptLevel::O2 | OptLevel::Os => {
            flag_builder
                .set("enable_licm", "true")
                .expect("valid enable_licm setting");
            flag_builder
                .set("enable_alias_analysis", "true")
                .expect("valid enable_alias_analysis setting");
        }
    }
}

const SUPPORTED_TARGETS_HELP: &str = "supported target triples include `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, and `x86_64-pc-windows-msvc`";

/// Parses a target triple string (`E0317` on invalid syntax) and validates it against Mink's
/// supported Cranelift target matrix (`E0318` on unsupported architecture/ABI/format).
pub fn parse_target_triple(raw: &str, diagnostics: &mut DiagnosticBag) -> Option<Triple> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        diagnostics.push(
            Diagnostic::error("invalid target triple ``: target triple cannot be empty")
                .with_code("E0317")
                .with_help(SUPPORTED_TARGETS_HELP),
        );
        return None;
    }
    let triple = match Triple::from_str(trimmed) {
        Ok(t) => t,
        Err(err) => {
            diagnostics.push(
                Diagnostic::error(format!("invalid target triple `{trimmed}`: {err}"))
                    .with_code("E0317")
                    .with_help(SUPPORTED_TARGETS_HELP),
            );
            return None;
        }
    };
    validate_target_triple(&triple, diagnostics)?;
    Some(triple)
}

/// Validates that `triple` is supported by Mink's 64-bit little-endian codegen backend and
/// Cranelift's `cranelift-object` relocator without triggering upstream assertions/panics.
///
/// Emits `E0318` on any unsupported architecture, pointer width, endianness, binary format,
/// calling convention, or ISA lookup error.
pub fn validate_target_triple(triple: &Triple, diagnostics: &mut DiagnosticBag) -> Option<()> {
    let reject = |reason: String, diagnostics: &mut DiagnosticBag| -> Option<()> {
        diagnostics.push(
            Diagnostic::error(format!("unsupported target triple `{triple}`: {reason}"))
                .with_code("E0318")
                .with_help(SUPPORTED_TARGETS_HELP),
        );
        None
    };

    if triple.pointer_width() != Ok(PointerWidth::U64) {
        return reject(
            "Mink codegen requires a 64-bit target architecture".to_owned(),
            diagnostics,
        );
    }

    if triple.endianness() != Ok(Endianness::Little) {
        return reject(
            "Mink codegen requires a little-endian target architecture".to_owned(),
            diagnostics,
        );
    }

    match triple.architecture {
        Architecture::X86_64
        | Architecture::Aarch64(Aarch64Architecture::Aarch64)
        | Architecture::Riscv64(_) => {}
        other => {
            return reject(
                format!("architecture `{other}` is not supported for Mink AOT codegen"),
                diagnostics,
            );
        }
    }

    match triple.binary_format {
        BinaryFormat::Elf | BinaryFormat::Macho | BinaryFormat::Coff => {}
        other => {
            return reject(
                format!("object binary format `{other}` is not supported"),
                diagnostics,
            );
        }
    }

    // Guard Cranelift 0.139.1 `cranelift-object` AArch64 COFF relocation gap
    // (`unimplemented!("Aarch64AdrGotPage21 is not supported for this file format")`).
    if matches!(
        (&triple.architecture, triple.binary_format),
        (Architecture::Aarch64(_), BinaryFormat::Coff)
    ) {
        return reject(
            "AArch64 COFF/Windows object relocations are not supported by the Cranelift backend"
                .to_owned(),
            diagnostics,
        );
    }

    if matches!(triple.architecture, Architecture::Riscv64(_))
        && triple.binary_format != BinaryFormat::Elf
    {
        return reject(
            format!(
                "binary format `{}` is not supported for `riscv64` targets (ELF required)",
                triple.binary_format
            ),
            diagnostics,
        );
    }

    // Guard Cranelift `CallConv::triple_default` panic on unimplemented calling conventions.
    match triple.default_calling_convention() {
        Ok(
            CallingConvention::SystemV
            | CallingConvention::AppleAarch64
            | CallingConvention::WindowsFastcall,
        )
        | Err(()) => {}
        Ok(other) => {
            return reject(
                format!("calling convention `{other:?}` is not supported by Cranelift"),
                diagnostics,
            );
        }
    }

    if *triple != Triple::host()
        && let Err(err) = cranelift_codegen::isa::lookup(triple.clone())
    {
        return reject(format!("Cranelift ISA unavailable: {err}"), diagnostics);
    }

    Some(())
}
