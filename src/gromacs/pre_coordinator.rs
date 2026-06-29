//! Port of `mylibs/src/gromacs/pre_coordinator.py` — molecule pre-orientation.
//!
//! Each routine translates a chosen "top" atom to the origin and then applies a
//! sequence of `atan2`-driven axis rotations (scipy convention via [`Rotation`]) to
//! line the molecule up with the axes. Mutates the molecule in place. Cross-library
//! f64 is not byte-stable, so the goldens are matched to a tolerance (see
//! `tests/gromacs_geom.rs`).
//!
//! Divergence: Python's `get_substructure_match` (RDKit `GetSubstructMatch`) is
//! **deliberately not ported** — it depends on RDKit's substructure matcher, which
//! has no faithful pure-Rust analogue.

use nalgebra::{UnitQuaternion, Vector3};

use crate::mole::atom::Atom;
use crate::mole::molecule::Molecule;
use crate::mole::transform::{Coordinate, Rotation, Transform};
use crate::mole::xyz::XyzMolecule;

/// Positional atom coordinate (Python `molecule.get_child(i).coordinate`).
fn coord(molecule: &XyzMolecule, i: usize) -> Coordinate {
    molecule
        .get_child(i as i64)
        .expect("atom index out of range")
        .coordinate()
}

/// Pre-orient via two C=O–side oxygens: move `top_o` to the origin, rotate the
/// summed O+O vector onto the x-axis (shortest-arc), then roll about x so
/// `aromaticside_o` lands in the xz-plane.
pub fn pre_coordinate(
    molecule: &mut XyzMolecule,
    top_o: usize,
    aromaticside_o: usize,
    aromaticotherside_o: usize,
) {
    let top = coord(molecule, top_o);
    molecule.translate(&(-top));

    // C=O bond (barbiturate) vector, normalised, mapped to the x-axis.
    let v = coord(molecule, aromaticside_o) + coord(molecule, aromaticotherside_o);
    let v = v / v.norm();
    // scipy `Rotation.align_vectors([[1,0,0]], [v])[0]` == shortest-arc v -> x.
    let rot = Rotation(
        UnitQuaternion::rotation_between(&v, &Vector3::x())
            .unwrap_or_else(UnitQuaternion::identity),
    );
    molecule.rotate(&rot);

    // roll about x so the first O sits in the xz-plane.
    let v = coord(molecule, aromaticside_o);
    molecule.rotate(&Rotation::from_euler_x(v.y.atan2(v.z)));
}

/// Pre-orient via an NH and an O: move `top_o` to the origin, rotate `aromaticside_nh`
/// onto the x-axis (yaw about z, then pitch about y), then roll about x so
/// `aromaticotherside_o` lands in the xz-plane.
pub fn precoordinate2(
    molecule: &mut XyzMolecule,
    top_o: usize,
    aromaticside_nh: usize,
    aromaticotherside_o: usize,
) {
    let top = coord(molecule, top_o);
    molecule.translate(&(-top));

    // yaw the NH into the xz-plane, then pitch it onto the x-axis.
    let v = coord(molecule, aromaticside_nh);
    molecule.rotate(&Rotation::from_euler_z(-v.y.atan2(v.x)));
    let v = coord(molecule, aromaticside_nh);
    molecule.rotate(&Rotation::from_euler_y(v.z.atan2(v.x)));

    // roll about x so the other O sits in the xz-plane.
    let v = coord(molecule, aromaticotherside_o);
    molecule.rotate(&Rotation::from_euler_x(v.z.atan2(-v.y)));
}
