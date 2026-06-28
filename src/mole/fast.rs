//! Fast bulk transforms: [`FastStruct<M>`] (replicate/tile, per-molecule and
//! linear translate/rotate, O(N²) clash detection).
//!
//! Port of `mylibs/src/mole/fast_molecules.py` (`FastStructWapper`). The wrapper
//! keeps a flat coordinate buffer (`coords`) plus a `template` of atoms so it can
//! move/replicate molecules without paying the per-atom object cost, then rebuild
//! a concrete molecule on demand.
//!
//! ## Divergences from the Python oracle
//! - **F3 (metadata preservation).** [`FastStruct::generate_as_molecule`] rebuilds
//!   via `Molecule::from_children`, which clones the original concrete atoms and
//!   only overwrites their coordinate. Python's `Type.make(...)` erases to base
//!   atoms (e.g. `Xyz` loses its charge). We deliberately preserve every per-atom
//!   field — a beneficial divergence that holds for all formats.
//! - **`np.kron` mask → double loop.** Python builds the full pairwise
//!   `distance_matrix`, then adds a `np.kron(I*1000, ones)` block-diagonal mask to
//!   exclude same-molecule pairs before taking the min. We instead iterate pairs
//!   `(i < j)` directly and skip pairs whose atoms share a molecule
//!   (`g / n_atoms`). Same Euclidean norm, same strict `< distance` boundary, no
//!   masking allocation.
//! - **Dropped `print`.** Python's `is_too_close` had a `print(np.min(a))` side
//!   effect; we drop it. (The min is still available via
//!   [`FastStruct::min_inter_distance`].)
//! - **`replicate`.** Python `np.tile` + a `gc.collect()` workaround for a numpy
//!   memory quirk is replaced by a single `reserve_exact` + `extend_from_within`,
//!   i.e. one allocation and no temporary, which is what the gc comment wanted.

use crate::mole::atom::Atom;
use crate::mole::error::{Error, Result};
use crate::mole::molecule::{Molecule, Substructure};
use crate::mole::transform::{Coordinate, Rotation, Transform};

/// Default clash threshold (nm), matching the Python default of
/// `FastStructWapper.is_too_close`.
pub const DEFAULT_CLASH_DISTANCE: f64 = 0.09953893710503443;

/// A fast bulk-transform wrapper around one or more copies of a molecule.
///
/// `coords` is a flat buffer of every atom's coordinate, ordered molecule by
/// molecule (`n_mols` blocks of `n_atoms`). `template` holds the first molecule's
/// atoms, used to rebuild a concrete molecule in [`FastStruct::generate_as_molecule`].
pub struct FastStruct<M: Molecule> {
    template: Vec<M::Atom>,
    coords: Vec<Coordinate>,
    n_atoms: usize,
    n_mols: usize,
}

impl<M: Molecule> FastStruct<M> {
    // ---- constructors -------------------------------------------------------

    /// Wrap a single molecule (Python `__init__`).
    pub fn from_molecule(molecule: &M) -> Self {
        let template: Vec<M::Atom> = molecule.children().to_vec();
        let coords: Vec<Coordinate> = template.iter().map(|a| a.coordinate()).collect();
        let n_atoms = template.len();
        Self {
            template,
            coords,
            n_atoms,
            n_mols: 1,
        }
    }

    /// Wrap a substructure (Python `from_substructure`). The first molecule is the
    /// template; `coords` is every molecule's coordinates concatenated. Atom counts
    /// are assumed uniform (as in Python).
    pub fn from_substructure(substructure: &Substructure<M>) -> Self {
        Self::from_molecules(&substructure.molecules)
    }

    /// Like [`from_substructure`](Self::from_substructure) but from a raw slice of
    /// molecules.
    pub fn from_molecules(molecules: &[M]) -> Self {
        let template: Vec<M::Atom> = molecules[0].children().to_vec();
        let n_atoms = template.len();
        let n_mols = molecules.len();
        let coords: Vec<Coordinate> = molecules
            .iter()
            .flat_map(|m| m.children().iter().map(|a| a.coordinate()))
            .collect();
        Self {
            template,
            coords,
            n_atoms,
            n_mols,
        }
    }

    // ---- accessors ----------------------------------------------------------

    /// The flat coordinate buffer (`n_mols * n_atoms` entries).
    pub fn coords(&self) -> &[Coordinate] {
        &self.coords
    }
    /// Atom count per molecule.
    pub fn n_atoms(&self) -> usize {
        self.n_atoms
    }
    /// Number of molecules currently held.
    pub fn n_mols(&self) -> usize {
        self.n_mols
    }

    // ---- whole-buffer transforms (Python `translate` / `rotate`) ------------

    fn apply_translation(&mut self, v: &Coordinate) {
        for c in self.coords.iter_mut() {
            *c += v;
        }
    }

    fn apply_rotation(&mut self, r: &Rotation) {
        for c in self.coords.iter_mut() {
            let v = *c;
            *c = r.apply(&v);
        }
    }

    /// Translate the whole buffer by `v` (Python `translate`).
    pub fn translate(&mut self, v: &Coordinate) {
        self.apply_translation(v);
    }

    /// Rotate the whole buffer about the origin by `r` (Python `rotate`).
    pub fn rotate(&mut self, r: &Rotation) {
        self.apply_rotation(r);
    }

    // ---- per-molecule transforms (Python `translate_one` / `rotate_one`) ----

    /// Translate only molecule `index`. Returns [`Error::IndexOutOfRange`] if
    /// `index >= n_mols` (Python raised `ValueError`).
    pub fn translate_one(&mut self, index: usize, v: &Coordinate) -> Result<()> {
        if index >= self.n_mols {
            return Err(Error::IndexOutOfRange(index));
        }
        let start = index * self.n_atoms;
        let end = start + self.n_atoms;
        for c in &mut self.coords[start..end] {
            *c += v;
        }
        Ok(())
    }

    /// Rotate only molecule `index` about the origin. Returns
    /// [`Error::IndexOutOfRange`] if `index >= n_mols`.
    pub fn rotate_one(&mut self, index: usize, r: &Rotation) -> Result<()> {
        if index >= self.n_mols {
            return Err(Error::IndexOutOfRange(index));
        }
        let start = index * self.n_atoms;
        let end = start + self.n_atoms;
        for c in &mut self.coords[start..end] {
            let v = *c;
            *c = r.apply(&v);
        }
        Ok(())
    }

    // ---- replicate / reset (Python `replicate` / `reset`) -------------------

    /// Tile the current buffer into `n` copies (Python `np.tile(coords, (n,1))`).
    ///
    /// Single allocation: `reserve_exact` the extra space then
    /// `extend_from_within` the original block `n - 1` further times. Sets
    /// `n_mols = n`.
    pub fn replicate(&mut self, n: usize) {
        let base_len = self.coords.len();
        if n == 0 {
            self.coords.clear();
        } else {
            self.coords.reserve_exact(base_len * (n - 1));
            for _ in 1..n {
                self.coords.extend_from_within(0..base_len);
            }
        }
        self.n_mols = n;
    }

    /// Restore `coords` to the template's coordinates and `n_mols = 1`
    /// (Python `reset`).
    pub fn reset(&mut self) {
        self.coords = self.template.iter().map(|a| a.coordinate()).collect();
        self.n_mols = 1;
    }

    // ---- linear sweeps (Python `linear_translate` / `linear_rotate`) --------

    /// Translate molecule `i` by `v * i`, so molecule 0 is unmoved
    /// (Python `linear_translate`).
    pub fn linear_translate(&mut self, v: &Coordinate) {
        for i in 0..self.n_mols {
            let scaled = v * i as f64;
            // i < n_mols by construction, so this never errors.
            self.translate_one(i, &scaled)
                .expect("i < n_mols within linear_translate");
        }
    }

    /// Rotate molecule `i` by `r.pow(i)` (scipy `r**i` geodesic power), so
    /// molecule 0 is unrotated (Python `linear_rotate`).
    pub fn linear_rotate(&mut self, r: &Rotation) {
        for i in 0..self.n_mols {
            let ri = r.pow(i as i32);
            self.rotate_one(i, &ri)
                .expect("i < n_mols within linear_rotate");
        }
    }

    // ---- rebuild (Python `generate_as_molecule`) ----------------------------

    /// Rebuild a concrete molecule from the current coordinates. Atom `i` clones
    /// `template[i % template.len()]` and overwrites its coordinate with
    /// `coords[i]`. Uses `Molecule::from_children`, preserving per-atom metadata
    /// (divergence **F3**).
    pub fn generate_as_molecule(&self) -> M {
        let tlen = self.template.len();
        let atoms: Vec<M::Atom> = self
            .coords
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut atom = self.template[i % tlen].clone();
                *atom.coordinate_mut() = *c;
                atom
            })
            .collect();
        M::from_children(atoms)
    }

    // ---- clash detection (Python `is_too_close`) ----------------------------

    /// The minimum Euclidean distance between atoms of *different* molecules, or
    /// `None` if there are no inter-molecular pairs (e.g. `n_mols <= 1`).
    pub fn min_inter_distance(&self) -> Option<f64> {
        let n = self.coords.len();
        let mut min: Option<f64> = None;
        for i in 0..n {
            let mol_i = i / self.n_atoms;
            for j in (i + 1)..n {
                if mol_i == j / self.n_atoms {
                    continue;
                }
                let d = (self.coords[i] - self.coords[j]).norm();
                min = Some(match min {
                    Some(m) => m.min(d),
                    None => d,
                });
            }
        }
        min
    }

    /// True iff some pair of atoms from different molecules is closer than
    /// `distance` (Python `is_too_close`).
    ///
    /// With a single molecule the test is meaningless: warns to stderr (matching
    /// Python's `cui.warning`) and returns `false`.
    pub fn is_too_close(&self, distance: f64) -> bool {
        if self.n_mols == 1 {
            eprintln!("warning: Only one molecule. The test is meaningless.");
            eprintln!("warning: Do you mistakenly call this function?");
            return false;
        }
        match self.min_inter_distance() {
            Some(min) => min < distance,
            None => false,
        }
    }

    /// [`is_too_close`](Self::is_too_close) with [`DEFAULT_CLASH_DISTANCE`].
    pub fn is_too_close_default(&self) -> bool {
        self.is_too_close(DEFAULT_CLASH_DISTANCE)
    }
}

/// Whole-buffer transforms also satisfy the shared [`Transform`] contract.
impl<M: Molecule> Transform for FastStruct<M> {
    fn translate(&mut self, v: &Coordinate) {
        self.apply_translation(v);
    }
    fn rotate(&mut self, r: &Rotation) {
        self.apply_rotation(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mole::atom::AtomBase;
    use crate::mole::molecule::{rotate_atoms, translate_atoms};
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    const INPUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/fast_input.txt");
    const EXPECTED: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/fast_expected.txt");
    const FLAGS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/fast_flags.txt");

    /// Minimal in-test molecule whose atom type is `AtomBase` directly.
    #[derive(Clone)]
    struct TestMol {
        atoms: Vec<AtomBase>,
    }

    impl Transform for TestMol {
        fn translate(&mut self, v: &Coordinate) {
            translate_atoms(&mut self.atoms, v);
        }
        fn rotate(&mut self, r: &Rotation) {
            rotate_atoms(&mut self.atoms, r);
        }
    }

    impl Molecule for TestMol {
        type Atom = AtomBase;
        fn children(&self) -> &[AtomBase] {
            &self.atoms
        }
        fn children_mut(&mut self) -> &mut [AtomBase] {
            &mut self.atoms
        }
        fn get_child(&self, index: i64) -> Result<&AtomBase> {
            self.atoms
                .get(index as usize)
                .ok_or(Error::IndexOutOfRange(index as usize))
        }
        fn make(atoms: Vec<AtomBase>) -> Self {
            Self { atoms }
        }
        fn from_children(atoms: Vec<AtomBase>) -> Self {
            Self { atoms }
        }
    }

    fn read_coords(path: &str) -> Vec<Coordinate> {
        std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("read {path}: {e}"))
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|line| {
                let mut it = line.split_whitespace().map(|s| s.parse::<f64>().unwrap());
                Coordinate::new(
                    it.next().unwrap(),
                    it.next().unwrap(),
                    it.next().unwrap(),
                )
            })
            .collect()
    }

    /// Build the exact golden scenario: 21-atom molecule, replicate(3),
    /// linear_translate([1,0,0]), linear_rotate(z=30°).
    fn build_scenario() -> FastStruct<TestMol> {
        let input = read_coords(INPUT);
        assert_eq!(input.len(), 21, "input molecule should have 21 atoms");
        let atoms: Vec<AtomBase> = input
            .iter()
            .enumerate()
            .map(|(i, c)| AtomBase::new("X", i as i64, *c))
            .collect();
        let mol = TestMol::make(atoms);

        let mut fs = FastStruct::from_molecule(&mol);
        fs.replicate(3);
        fs.linear_translate(&Coordinate::new(1.0, 0.0, 0.0));
        fs.linear_rotate(&Rotation::from_euler_z(30f64.to_radians()));
        fs
    }

    #[test]
    fn golden_coordinates_match() {
        let fs = build_scenario();
        let expected = read_coords(EXPECTED);
        assert_eq!(expected.len(), 63);
        assert_eq!(fs.coords().len(), 63);
        // molecule 0 must be untouched (v*0, r^0 = identity).
        for (got, exp) in fs.coords().iter().zip(expected.iter()).take(21) {
            assert_eq!(got, exp);
        }
        for (got, exp) in fs.coords().iter().zip(expected.iter()) {
            assert_relative_eq!(got.x, exp.x, epsilon = 1e-9);
            assert_relative_eq!(got.y, exp.y, epsilon = 1e-9);
            assert_relative_eq!(got.z, exp.z, epsilon = 1e-9);
        }
    }

    #[test]
    fn golden_flags_match() {
        let fs = build_scenario();
        let text = std::fs::read_to_string(FLAGS).unwrap();
        let mut checked = 0;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let mut parts = line.split_whitespace();
            let name = parts.next().unwrap();
            let expected: bool = parts.next().unwrap() == "true";
            let rest = name
                .strip_prefix("is_too_close_")
                .unwrap_or_else(|| panic!("unexpected flag name {name}"));
            let got = if rest == "default" {
                fs.is_too_close_default()
            } else {
                let thr: f64 = rest.parse().unwrap();
                fs.is_too_close(thr)
            };
            assert_eq!(got, expected, "flag mismatch for {name}");
            checked += 1;
        }
        assert_eq!(checked, 4, "expected 4 golden flags");
    }

    #[test]
    fn default_threshold_matches_python_constant() {
        // sanity: the convenience method and the parametrized call agree.
        let fs = build_scenario();
        assert_eq!(
            fs.is_too_close_default(),
            fs.is_too_close(DEFAULT_CLASH_DISTANCE)
        );
    }

    #[test]
    fn out_of_range_one_ops_error() {
        let mut fs = build_scenario();
        let n = fs.n_mols();
        assert_eq!(n, 3);
        let v = Coordinate::new(1.0, 0.0, 0.0);
        let r = Rotation::from_euler_z(0.1);
        assert!(matches!(
            fs.translate_one(n, &v),
            Err(Error::IndexOutOfRange(i)) if i == n
        ));
        assert!(matches!(
            fs.rotate_one(n, &r),
            Err(Error::IndexOutOfRange(i)) if i == n
        ));
        // valid indices still succeed.
        assert!(fs.translate_one(n - 1, &v).is_ok());
    }

    #[test]
    fn generate_as_molecule_preserves_coords_and_metadata() {
        let fs = build_scenario();
        let m = fs.generate_as_molecule();
        assert_eq!(m.children().len(), 63);
        for (atom, coord) in m.children().iter().zip(fs.coords().iter()) {
            assert_eq!(atom.coordinate(), *coord);
        }
        // metadata (symbol + index) preserved from the 21-atom template, cycled.
        for (i, atom) in m.children().iter().enumerate() {
            assert_eq!(atom.symbol(), "X");
            assert_eq!(atom.index(), (i % 21) as i64);
        }
    }

    #[test]
    fn replicate_then_reset_round_trips() {
        let input = read_coords(INPUT);
        let atoms: Vec<AtomBase> = input
            .iter()
            .enumerate()
            .map(|(i, c)| AtomBase::new("X", i as i64, *c))
            .collect();
        let mol = TestMol::make(atoms);
        let mut fs = FastStruct::from_molecule(&mol);

        fs.replicate(4);
        assert_eq!(fs.n_mols(), 4);
        assert_eq!(fs.coords().len(), 84);
        // every replicated block equals block 0.
        let block0 = fs.coords()[0..21].to_vec();
        for blk in 1..4 {
            assert_eq!(&fs.coords()[blk * 21..blk * 21 + 21], block0.as_slice());
        }

        fs.reset();
        assert_eq!(fs.n_mols(), 1);
        assert_eq!(fs.coords().len(), 21);
        for (got, exp) in fs.coords().iter().zip(input.iter()) {
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn single_molecule_is_too_close_warns_false() {
        let input = read_coords(INPUT);
        let atoms: Vec<AtomBase> = input
            .iter()
            .enumerate()
            .map(|(i, c)| AtomBase::new("X", i as i64, *c))
            .collect();
        let fs = FastStruct::from_molecule(&TestMol::make(atoms));
        assert!(!fs.is_too_close(1000.0));
        assert!(!fs.is_too_close_default());
    }

    /// Independent O(N²) reference over all ordered pairs in different molecules.
    fn naive_is_too_close(
        coords: &[Coordinate],
        n_atoms: usize,
        n_mols: usize,
        distance: f64,
    ) -> bool {
        if n_mols <= 1 {
            return false;
        }
        for i in 0..coords.len() {
            for j in 0..coords.len() {
                if i / n_atoms == j / n_atoms {
                    continue;
                }
                if (coords[i] - coords[j]).norm() < distance {
                    return true;
                }
            }
        }
        false
    }

    proptest! {
        #[test]
        fn clash_matches_naive(
            n_atoms in 1usize..=4,
            n_mols in 2usize..=4,
            pool in prop::collection::vec(-2.0f64..2.0, 48),
            threshold in 0.0f64..3.0,
        ) {
            let total = n_atoms * n_mols;
            let coords: Vec<Coordinate> = (0..total)
                .map(|k| Coordinate::new(pool[3 * k], pool[3 * k + 1], pool[3 * k + 2]))
                .collect();
            let template: Vec<AtomBase> = (0..n_atoms)
                .map(|i| AtomBase::new("X", i as i64, Coordinate::zeros()))
                .collect();
            let fs = FastStruct::<TestMol> {
                template,
                coords: coords.clone(),
                n_atoms,
                n_mols,
            };
            let got = fs.is_too_close(threshold);
            let expected = naive_is_too_close(&coords, n_atoms, n_mols, threshold);
            prop_assert_eq!(got, expected);
        }
    }
}
