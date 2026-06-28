//! Crate error type, replacing the Python exceptions / `raise`s.
//!
//! Each variant cites the Python site it stands in for. Pure constructors
//! (`from_*_str`) and indexed lookups return [`Result`]; in-place transforms
//! (`translate`/`rotate`/`part`) stay infallible, as in Python.

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// `gro.py`: number of atoms in gro and xyz are not equal.
    #[error("atom count mismatch: gro has {gro}, xyz has {xyz}")]
    AtomCountMismatch { gro: usize, xyz: usize },

    /// `gro.py`: xyz atom count is not a multiple of the gro atom count.
    #[error("xyz atom count {xyz} is not a multiple of gro atom count {gro}")]
    AtomCountNotMultiple { gro: usize, xyz: usize },

    /// `gro.py` `get_child`: no atom with that index.
    #[error("atom with index {0} not found")]
    AtomNotFound(i64),

    /// `gro.py` `get_child`: more than one atom with that index.
    #[error("multiple atoms with index {0} found")]
    MultipleAtoms(i64),

    /// `fast_molecules.py` `translate_one`/`rotate_one`, and positional OOB lookups.
    #[error("index out of range: {0}")]
    IndexOutOfRange(usize),

    #[error("malformed XYZ: {0}")]
    ParseXyz(String),

    #[error("malformed MOL2: {0}")]
    ParseMol2(String),

    #[error("malformed GRO line: {0}")]
    ParseGro(String),

    #[error("malformed PDB line: {0}")]
    ParsePdb(String),

    /// `make()` on an empty atom list (Python indexes `atoms[0]`).
    #[error("cannot build a molecule from an empty atom list")]
    EmptyAtoms,
}

pub type Result<T> = std::result::Result<T, Error>;
