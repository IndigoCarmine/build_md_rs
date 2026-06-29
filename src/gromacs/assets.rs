//! Embedded `DefaultFiles/` — the templates `mylibs/src/gromacs` ships on disk
//! and reads with `default_file_content`.
//!
//! Python's `default_file_content(name)` opens `DefaultFiles/<name>` at runtime;
//! we embed every one with [`include_str!`] so the library is self-contained (no
//! data dir to locate). [`default_file_content`] is the byte-for-byte analogue:
//! same names, same contents. An unknown name is a programming error here (the
//! Python equivalent raises `FileNotFoundError`), so it panics rather than
//! returning a `Result` — every call site uses a compile-time-known name.

macro_rules! default_files {
    ($($name:literal),* $(,)?) => {
        /// Returns the embedded content of `DefaultFiles/<name>`.
        ///
        /// Panics on an unknown name (mirrors Python's `FileNotFoundError`); all
        /// call sites pass a fixed, known filename.
        pub fn default_file_content(name: &str) -> &'static str {
            match name {
                $($name => include_str!(concat!("default_files/", $name)),)*
                other => panic!("DefaultFiles/{other} not found"),
            }
        }

        /// All embedded default-file names (for tests / introspection).
        pub const DEFAULT_FILE_NAMES: &[&str] = &[$($name),*];
    };
}

default_files! {
    // shell drivers
    "grommp.sh",
    "mdrun.sh",
    "em_ovito.sh",
    "ovito.sh",
    "generate_xtc.sh",
    "runtime_solvation.sh",
    "solvation.sh",
    // embedded python helpers (copied verbatim into calc dirs)
    "runtime_solvation.py",
    "solvation.py",
    "top_mod.py",
    "add_mchitp.py",
    // mdp templates read at runtime
    "awh_setting.mdp",
    "barmethod.mdp",
    "em.mdp",
    "v_rescale_c_rescale.mdp",
    "nose_hoover_parinello_rahman.mdp",
    // solvent topology / coordinates
    "MCH.itp",
    "MCH.gro",
    "MCH_solventbox.gro",
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_default_files_load() {
        for name in DEFAULT_FILE_NAMES {
            let _ = default_file_content(name);
        }
    }

    #[test]
    fn grommp_has_options_placeholder() {
        assert!(default_file_content("grommp.sh").contains("{options}"));
    }
}
