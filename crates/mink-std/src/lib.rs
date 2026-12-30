//! Embedded Mink standard library (`std/*`) source packages.
//!
//! Each standard library package is written in Mink itself (using `mink-rt` hooks where OS/runtime
//! interaction is required) and resolved automatically when user code imports `"std/<pkg>"`.

/// Looks up the embedded Mink source files `(virtual_filename, source_text)` for a built-in
/// standard library import path (e.g. `"std/fmt"`, `"std/time"`, `"std/sync"`, `"std/os"`,
/// `"std/io"`, `"std/strings"`).
pub fn lookup_std_package(import_path: &str) -> Option<&'static [(&'static str, &'static str)]> {
    match import_path {
        "std/fmt" => Some(&[("std/fmt/fmt.mink", include_str!("../std/fmt/fmt.mink"))]),
        "std/time" => Some(&[("std/time/time.mink", include_str!("../std/time/time.mink"))]),
        "std/sync" => Some(&[("std/sync/sync.mink", include_str!("../std/sync/sync.mink"))]),
        "std/os" => Some(&[("std/os/os.mink", include_str!("../std/os/os.mink"))]),
        "std/io" => Some(&[("std/io/io.mink", include_str!("../std/io/io.mink"))]),
        "std/strings" => Some(&[(
            "std/strings/strings.mink",
            include_str!("../std/strings/strings.mink"),
        )]),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_std_package_paths_resolve_to_non_empty_mink_files() {
        let paths = std_package_paths();
        assert!(!paths.is_empty());
        for &path in paths {
            let files = lookup_std_package(path)
                .unwrap_or_else(|| panic!("expected embedded files for `{path}`"));
            assert!(!files.is_empty(), "`{path}` must contain at least one file");
            for &(filename, src) in files {
                assert!(
                    filename.ends_with(".mink"),
                    "std file `{filename}` in `{path}` must end with `.mink`"
                );
                assert!(
                    !src.trim().is_empty(),
                    "std file `{filename}` in `{path}` must be non-empty"
                );
            }
        }
    }

    #[test]
    fn unknown_std_package_returns_none() {
        assert_eq!(lookup_std_package(""), None);
        assert_eq!(lookup_std_package("std/does_not_exist"), None);
        assert_eq!(lookup_std_package("fmt"), None);
    }
}
