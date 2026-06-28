//! The `mole` module: atoms, molecules, rigid-body transforms, and the molecular
//! file formats (XYZ, GRO, PDB, MOL2).
//!
//! Layout mirrors `mylibs/src/mole`. Foundation modules (`atom`, `molecule`,
//! `transform`, `format`, `error`) define the shared contract every format builds on.

pub mod atom;
pub mod error;
pub mod format;
pub mod molecule;
pub mod transform;

pub mod fast;
pub mod gro;
pub mod pdb;
pub mod xyz;

pub use atom::{Atom, AtomBase};
pub use error::{Error, Result};
pub use molecule::{Molecule, Substructure, coords_equal};
pub use transform::{Coordinate, Plane, Rotation, Transform, fit_plane};

// Per-format types.
pub use fast::{DEFAULT_CLASH_DISTANCE, FastStruct};
pub use gro::{GroAtom, GroFile};
pub use pdb::{PdbAtom, PdbFile};
pub use xyz::{GAUSSIAN_PARAM_DEFAULT, XyzAtom, XyzMolecule, XyzSubstructure};
