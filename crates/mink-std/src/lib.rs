//! Embedded Mink standard library (`std/*`) source packages.
//!
//! Each standard library package is written in Mink itself (using `mink-rt` hooks where OS/runtime
//! interaction is required) and resolved automatically when user code imports `"std/<pkg>"`.

/// Looks up the embedded Mink source file `(virtual_filename, source_text)` for a built-in
/// standard library import path (e.g. `"std/fmt"`, `"std/time"`, `"std/sync"`, `"std/os"`,
/// `"std/io"`, `"std/strings"`).
pub fn lookup_std_package(import_path: &str) -> Option<(&'static str, &'static str)> {
    match import_path {
        "std/fmt" => Some(("std/fmt/fmt.mink", include_str!("../std/fmt/fmt.mink"))),
        "std/time" => Some(("std/time/time.mink", include_str!("../std/time/time.mink"))),
        "std/sync" => Some(("std/sync/sync.mink", include_str!("../std/sync/sync.mink"))),
        "std/os" => Some(("std/os/os.mink", include_str!("../std/os/os.mink"))),
        "std/io" => Some(("std/io/io.mink", include_str!("../std/io/io.mink"))),
        "std/strings" => Some((
            "std/strings/strings.mink",
            include_str!("../std/strings/strings.mink"),
        )),
        _ => None,
    }
}

/// Returns all available `std/*` import paths.
pub const fn std_package_paths() -> &'static [&'static str] {
    &[
        "std/fmt",
        "std/time",
        "std/sync",
        "std/os",
        "std/io",
        "std/strings",
    ]
}
