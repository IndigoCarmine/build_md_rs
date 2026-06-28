//! Molecules and substructures, mirroring Python `IMolecule[Atom]` and
//! `Substructure[A, T]`.
//!
//! Each concrete molecule type implements [`Molecule`] and provides a small
//! [`Transform`] impl that delegates to [`translate_atoms`] / [`rotate_atoms`]
//! (a free-function instead of a blanket impl, to stay coherence-safe alongside
//! `Substructure`/`FastStruct`).

use crate::mole::atom::{Atom, AtomBase};
use crate::mole::error::Result;
use crate::mole::transform::{Coordinate, Rotation, Transform};

/// Translate a slice of atoms in place (Python `IObject.translate`).
pub fn translate_atoms<A: Atom>(atoms: &mut [A], v: &Coordinate) {
    for a in atoms.iter_mut() {
        *a.coordinate_mut() += v;
    }
}

/// Rotate a slice of atoms in place about the origin (Python `IObject.rotate`).
pub fn rotate_atoms<A: Atom>(atoms: &mut [A], r: &Rotation) {
    for a in atoms.iter_mut() {
        let rotated = r.apply(&a.coordinate());
        *a.coordinate_mut() = rotated;
    }
}

/// A molecule: an ordered collection of atoms. Mirrors Python `IMolecule[Atom]`.
pub trait Molecule: Transform + Sized {
    type Atom: Atom;

    fn children(&self) -> &[Self::Atom];
    fn children_mut(&mut self) -> &mut [Self::Atom];

    /// Retrieve a child. `Xyz`/`Pdb` are positional (by `Vec` position); `Gro`
    /// overrides to search by atom index (erroring on 0 / multiple matches).
    fn get_child(&self, index: i64) -> Result<&Self::Atom>;

    /// Factory from type-erased atoms (Python `IMolecule.make` classmethod, the
    /// `not isinstance(...)` branch). Lossy: subclass fields are defaulted
    /// (`Xyz` drops charge; `Gro` gets residue `MOL`/`1`; `Pdb` gets `UNK`/`1`).
    fn make(atoms: Vec<AtomBase>) -> Self;

    /// Faithful factory from concrete atoms — preserves every per-atom field.
    /// Mirrors Python's `make` *isinstance-True* branch (`Gro`/`Pdb`) and is the
    /// metadata-preserving path used by `part` overrides and
    /// `FastStruct::generate_as_molecule`.
    fn from_children(atoms: Vec<Self::Atom>) -> Self;

    /// A sub-range `[start, end)` as a new molecule (Python `IMolecule.part`).
    ///
    /// Default erases through `make` — correct for `Xyz` (whose Python `part`
    /// loses charge anyway). `Gro`/`Pdb` **override** to `from_children` so their
    /// residue/chain metadata survives, matching Python's `isinstance` shortcut.
    fn part(&self, start: usize, end: usize) -> Self {
        Self::make(
            self.children()[start..end]
                .iter()
                .map(Atom::to_base)
                .collect(),
        )
    }
}

/// Python `IMolecule.__eq__`: equal iff the coordinate sequences match exactly.
pub fn coords_equal<M: Molecule, N: Molecule>(a: &M, b: &N) -> bool {
    a.children().len() == b.children().len()
        && a.children()
            .iter()
            .zip(b.children().iter())
            .all(|(x, y)| x.coordinate() == y.coordinate())
}

/// A collection of molecules manipulated together (Python `Substructure[A, T]`).
#[derive(Debug, Clone)]
pub struct Substructure<M: Molecule> {
    pub molecules: Vec<M>,
    pub name: String,
}

impl<M: Molecule> Substructure<M> {
    pub fn new(molecules: Vec<M>) -> Self {
        Self {
            molecules,
            name: String::new(),
        }
    }

    pub fn with_name(molecules: Vec<M>, name: impl Into<String>) -> Self {
        Self {
            molecules,
            name: name.into(),
        }
    }

    pub fn get_children(&self) -> &[M] {
        &self.molecules
    }

    pub fn iter(&self) -> std::slice::Iter<'_, M> {
        self.molecules.iter()
    }

    /// Flatten every atom into a single type-erased list (Python `press`).
    pub fn press(&self) -> Vec<AtomBase> {
        self.molecules
            .iter()
            .flat_map(|m| m.children().iter().map(Atom::to_base))
            .collect()
    }

    /// Combine into a single molecule of the requested type (Python `as_molecule`).
    /// Use turbofish: `sub.as_molecule::<XyzMolecule>()`.
    pub fn as_molecule<N: Molecule>(&self) -> N {
        N::make(self.press())
    }
}

impl<M: Molecule> Transform for Substructure<M> {
    fn translate(&mut self, v: &Coordinate) {
        for m in self.molecules.iter_mut() {
            m.translate(v);
        }
    }
    fn rotate(&mut self, r: &Rotation) {
        for m in self.molecules.iter_mut() {
            m.rotate(r);
        }
    }
}

impl<M: Molecule> IntoIterator for Substructure<M> {
    type Item = M;
    type IntoIter = std::vec::IntoIter<M>;
    fn into_iter(self) -> Self::IntoIter {
        self.molecules.into_iter()
    }
}
