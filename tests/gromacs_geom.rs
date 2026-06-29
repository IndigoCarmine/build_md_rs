//! Differential geometry tests for `gromacs::rosette_maker` and
//! `gromacs::pre_coordinator` against the Python oracle.
//!
//! These are quaternion rigid-body transforms: cross-library f64 results are not
//! byte-stable, so coordinates are compared to the goldens with a max-abs-diff
//! tolerance of 1e-9 (symbols must match exactly). Goldens live under
//! `tests/golden/gromacs/geom/` as `SYMBOL x y z` lines in depth-first atom order.

use build_md_rs::gromacs::pre_coordinator::{pre_coordinate, precoordinate2};
use build_md_rs::gromacs::rosette_maker::{
    make_half_rosette2, make_oligorosette, make_rosette, make_rosette2,
};
use build_md_rs::{Coordinate, Substructure, XyzAtom, XyzMolecule};
use std::path::Path;

const TOL: f64 = 1e-9;

/// The exact 6-atom monomer the oracle used (indices 0..5).
fn monomer() -> XyzMolecule {
    XyzMolecule::new(
        "monomer",
        0,
        vec![
            XyzAtom::new("O", 0, Coordinate::new(1.0, 0.5, 2.0)),
            XyzAtom::new("C", 1, Coordinate::new(2.0, 0.0, 0.0)),
            XyzAtom::new("O", 2, Coordinate::new(3.0, 1.0, 0.5)),
            XyzAtom::new("N", 3, Coordinate::new(0.5, 2.0, 1.0)),
            XyzAtom::new("O", 4, Coordinate::new(-1.0, 0.5, 1.5)),
            XyzAtom::new("H", 5, Coordinate::new(0.0, -1.0, -0.5)),
        ],
    )
}

/// Flatten a molecule to `(symbol, coordinate)` in atom order.
fn flatten_mol(m: &XyzMolecule) -> Vec<(String, Coordinate)> {
    m.children
        .iter()
        .map(|a| (a.base.symbol.clone(), a.base.coordinate))
        .collect()
}

/// Flatten a substructure depth-first: molecule 0's atoms, then molecule 1's, ...
fn flatten(sub: &Substructure<XyzMolecule>) -> Vec<(String, Coordinate)> {
    sub.molecules.iter().flat_map(flatten_mol).collect()
}

/// Parse a `SYMBOL x y z` golden into `(symbol, coordinate)` rows.
fn read_golden(name: &str) -> Vec<(String, Coordinate)> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/golden/gromacs/geom/{name}"));
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let c: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(c.len(), 4, "golden line needs 4 columns: {line:?}");
            let f = |s: &str| s.parse::<f64>().expect("parse golden float");
            (c[0].to_string(), Coordinate::new(f(c[1]), f(c[2]), f(c[3])))
        })
        .collect()
}

/// Assert a flattened atom list matches the named golden (symbols exact, coords ≤ TOL).
fn assert_matches(got: &[(String, Coordinate)], golden: &str) {
    let want = read_golden(golden);
    assert_eq!(got.len(), want.len(), "{golden}: atom count mismatch");
    for (i, ((sym, c), (wsym, w))) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(sym, wsym, "{golden}: symbol mismatch at atom {i}");
        let (dx, dy, dz) = ((c.x - w.x).abs(), (c.y - w.y).abs(), (c.z - w.z).abs());
        assert!(
            dx <= TOL && dy <= TOL && dz <= TOL,
            "{golden}: atom {i} coord diff ({dx:e},{dy:e},{dz:e}) exceeds {TOL:e}\n  got  {c:?}\n  want {w:?}"
        );
    }
}

#[test]
fn make_rosette_matches_golden() {
    let r = make_rosette(&monomer(), 3, 2.0, 30.0, true);
    assert_matches(&flatten(&r), "make_rosette.txt");
}

#[test]
fn make_rosette2_matches_golden() {
    let r = make_rosette2(&monomer(), 4, 1.5);
    assert_matches(&flatten(&r), "make_rosette2.txt");
}

#[test]
fn make_half_rosette2_matches_golden() {
    let r = make_half_rosette2(&monomer(), 3, 1.0);
    assert_matches(&flatten(&r), "make_half_rosette2.txt");
}

#[test]
fn make_oligorosette_matches_golden() {
    let rosette = make_rosette2(&monomer(), 3, 1.5);
    let oligo = make_oligorosette(&rosette, 2, 0.34, 30.0, 0.1, true);
    assert_matches(&flatten(&oligo), "make_oligorosette.txt");
}

#[test]
fn pre_coordinate_matches_golden() {
    let mut m = monomer();
    pre_coordinate(&mut m, 0, 2, 4);
    assert_matches(&flatten_mol(&m), "pre_coordinate.txt");
}

#[test]
fn precoordinate2_matches_golden() {
    let mut m = monomer();
    precoordinate2(&mut m, 0, 3, 4);
    assert_matches(&flatten_mol(&m), "precoordinate2.txt");
}
