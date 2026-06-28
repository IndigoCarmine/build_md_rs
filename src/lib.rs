//! `build_md_rs` — Rust port of the `mole` module of **mylibs** (molecular file reading).
//!
//! Standalone library. The Python library `mylibs/src/mole` is the **byte-for-byte
//! oracle**: where Python is lossy or buggy we match it by default and document the
//! divergence; "better than Python" behaviour is opt-in and off in the parity path.
//!
//! The Gromacs-control port is deferred; `mole` is the first pass. The module tree
//! leaves a clean slot for a future `gromacs` sibling (its `top`/`xtc`/`ndx` parsers
//! — features absent from the Python library — will follow the conventions of
//! <https://github.com/IndigoCarmine/manul_cat_rs/tree/master/src/parsing>).
pub mod mole;

// Foundation re-exports.
pub use mole::atom::{Atom, AtomBase};
pub use mole::error::{Error, Result};
pub use mole::molecule::{Molecule, Substructure, coords_equal};
pub use mole::transform::{Coordinate, Plane, Rotation, Transform, fit_plane};

// Per-format types, so external users can write `build_md_rs::GroFile`.
pub use mole::fast::{DEFAULT_CLASH_DISTANCE, FastStruct};
pub use mole::gro::{GroAtom, GroFile};
pub use mole::pdb::{PdbAtom, PdbFile};
pub use mole::xyz::{GAUSSIAN_PARAM_DEFAULT, XyzAtom, XyzMolecule, XyzSubstructure};
