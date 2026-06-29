//! The `gromacs` module: setting up and managing GROMACS simulations.
//!
//! Layout mirrors `mylibs/src/gromacs`. The Python library is the byte-for-byte
//! oracle for every generated file (`.mdp`, `.sh`, run scripts, the embedded
//! `DefaultFiles/`), verified against goldens under `tests/golden/gromacs`.
//!
//! Foundation: [`error`], [`assets`] (the embedded `DefaultFiles/`), and [`mdp`]
//! (the `MDParameters` contract). On top sit [`calculation`] (the `Calculation`
//! types + `launch` orchestration), [`itp`], [`top`], and the molecular-assembly
//! helpers [`rosette_maker`] / [`pre_coordinator`].
//!
//! Out of scope (documented divergences): `analyzing.py` (depends on MDAnalysis
//! / pandas for trajectory post-processing — no faithful pure-Rust analogue) and
//! `pre_coordinator.get_substructure_match` (depends on RDKit).

pub mod assets;
pub mod error;
pub mod mdp;

pub mod calculation;
pub mod itp;
pub mod pre_coordinator;
pub mod rosette_maker;
pub mod top;

pub use error::{Error, Result};
pub use mdp::{
    EM_MDP, MDParameters, MdpValue, NOSE_HOOVER_PARINELLO_RAHMAN_MDP, PyNum,
    V_RESCALE_C_RESCALE_MDP, V_RESCALE_ONLY_NVT_MDP,
};
