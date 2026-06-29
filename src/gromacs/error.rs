//! Error type for the `gromacs` control module, standing in for the Python
//! `raise`s in `mylibs/src/gromacs`.
//!
//! Kept separate from [`crate::mole::error::Error`]: the two modules have
//! disjoint failure modes, so they each carry their own typed enum. Most
//! `generate()` paths are infallible (they always return a file map, as in
//! Python); fallibility shows up in validation (`ValueError`), file I/O, the
//! `launch()` orchestrator, and the deliberately-unimplemented `top` helpers.

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// `mdp.py` `from_text`: a non-comment line had no `=`.
    #[error("malformed MDP line: {0}")]
    ParseMdp(String),

    /// `calculation.py` `__post_init__` / `RuntimeSolvation.__init__` etc.:
    /// the Python `raise ValueError(...)` validation sites.
    #[error("invalid parameter: {0}")]
    Validation(String),

    /// `top.py`: `modify_top` / `load_molecules_from_file` are `raise
    /// NotImplementedError` in Python — faithfully unimplemented here too.
    #[error("not implemented: {0}")]
    NotImplemented(&'static str),

    /// `calculation.py` `launch`: two calculations share a `name`.
    #[error("duplicate calculation names")]
    DuplicateNames,

    /// `calculation.py` `launch`: a per-calculation directory already exists
    /// and `overwrite` is [`crate::gromacs::calculation::OverwriteType::No`].
    #[error("working directory already exists: {0}")]
    WorkingDirExists(String),
}

pub type Result<T> = std::result::Result<T, Error>;
