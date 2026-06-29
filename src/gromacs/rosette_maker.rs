//! Port of `mylibs/src/gromacs/rosette_maker.py` — rosette / oligorosette assembly.
//!
//! Builds supramolecular assemblies from a monomer by deep-copying it and applying
//! a per-copy rigid transform (quaternion rotate + translate, scipy convention via
//! [`Rotation`]). Cross-library f64 is not byte-stable, so the goldens are matched
//! to a tolerance (see `tests/gromacs_geom.rs`), not byte-for-byte.
//!
//! Python's `make_oligorosette` stacks deep-copies of a whole rosette, i.e. a
//! `Substructure` of `Substructure`s. Our [`Substructure`] is not itself a
//! [`Molecule`], so it cannot nest; we instead emit a **flat**
//! `Substructure<XyzMolecule>` whose molecules are, in depth-first order, every
//! rosette molecule with that layer's transform applied. The geometry golden is a
//! flat atom list, so the flattened result is equivalent.

use std::f64::consts::PI;

use crate::mole::molecule::Substructure;
use crate::mole::transform::{Coordinate, Rotation, Transform};
use crate::mole::xyz::XyzMolecule;

/// Arrange `n` copies of `monomer` on a circle of diameter `size`, each tilted by
/// `angle` (degrees if `degree`, else radians) about y, then fanned radially.
pub fn make_rosette(
    monomer: &XyzMolecule,
    n: usize,
    size: f64,
    angle: f64,
    degree: bool,
) -> Substructure<XyzMolecule> {
    let radius = size / 2.0;
    let angle_rad = if degree { angle.to_radians() } else { angle };
    let mut molecules = Vec::with_capacity(n);
    for i in 0..n {
        let mut m = monomer.clone();
        // tilt the monomer, push its head onto the circle, then fan it radially.
        m.rotate(&Rotation::from_euler_y(-angle_rad));
        m.translate(&Coordinate::new(radius, 0.0, 0.0));
        m.rotate(&Rotation::from_euler_y(
            (360.0 / n as f64 * i as f64).to_radians(),
        ));
        molecules.push(m);
    }
    Substructure::new(molecules)
}

/// Arrange `n` copies of `monomer` on a circle of radius `size`, fanned about z.
pub fn make_rosette2(monomer: &XyzMolecule, n: usize, size: f64) -> Substructure<XyzMolecule> {
    let mut molecules = Vec::with_capacity(n);
    for i in 0..n {
        let mut m = monomer.clone();
        m.translate(&Coordinate::new(size, 0.0, 0.0));
        m.rotate(&Rotation::from_euler_z(
            (360.0 / n as f64 * i as f64).to_radians(),
        ));
        molecules.push(m);
    }
    Substructure::new(molecules)
}

/// Like [`make_rosette2`] but fanned over a half turn (180° / n per copy).
pub fn make_half_rosette2(monomer: &XyzMolecule, n: usize, size: f64) -> Substructure<XyzMolecule> {
    let mut molecules = Vec::with_capacity(n);
    for i in 0..n {
        let mut m = monomer.clone();
        m.translate(&Coordinate::new(size, 0.0, 0.0));
        m.rotate(&Rotation::from_euler_z(
            (180.0 / n as f64 * i as f64).to_radians(),
        ));
        molecules.push(m);
    }
    Substructure::new(molecules)
}

/// Stack `n` copies of `rosette` along z (spacing `length`), each twisted by
/// `angle` and slipped onto a helix of radius `(slip/2) / sin(angle/2)`.
///
/// Returns a flat `Substructure<XyzMolecule>` (see the module note): for each layer
/// `i`, every molecule of `rosette` is cloned and given that layer's transform.
/// Note the Python quirk reproduced here: the helix `radius` and the per-layer slip
/// `sin`/`cos` always treat their angle as **degrees** (`* PI/180`), whereas the
/// stacking twist honours the `degree` flag.
pub fn make_oligorosette(
    rosette: &Substructure<XyzMolecule>,
    n: usize,
    length: f64,
    angle: f64,
    slip: f64,
    degree: bool,
) -> Substructure<XyzMolecule> {
    // distance between the polymer axis and each rosette (0 when no slip).
    let radius = if slip != 0.0 {
        (slip / 2.0) / ((angle / 2.0) * PI / 180.0).sin()
    } else {
        0.0
    };

    let mut molecules = Vec::with_capacity(n * rosette.molecules.len());
    for i in 0..n {
        let i_f = i as f64;
        let twist = if degree {
            (angle * i_f).to_radians()
        } else {
            angle * i_f
        };
        let rot = Rotation::from_euler_z(twist);
        let stack = Coordinate::new(0.0, 0.0, length * i_f);
        let theta = i_f * angle * PI / 180.0;
        let slip_v = Coordinate::new(radius * theta.sin(), radius * theta.cos(), 0.0);
        for mol in rosette.iter() {
            let mut m = mol.clone();
            m.translate(&stack);
            m.rotate(&rot);
            m.translate(&slip_v);
            molecules.push(m);
        }
    }
    Substructure::new(molecules)
}
