//! Minimal end-to-end usage of the public API (also a compile-time smoke test
//! that the crate-root re-exports resolve). Run with `cargo run --example api_smoke`.

use build_md_rs::{Coordinate, GroAtom, GroFile, Rotation, Transform, XyzAtom, XyzMolecule};

fn main() {
    // Build an XYZ molecule and serialise it (byte-compatible with mylibs).
    let mut mol = XyzMolecule::new(
        "demo",
        0,
        vec![
            XyzAtom::new("C", 0, Coordinate::new(1.0, 2.0, 3.0)),
            XyzAtom::new("H", 0, Coordinate::new(4.0, 5.0, 6.0)),
        ],
    );
    mol.translate(&Coordinate::new(0.0, 0.0, 1.0));
    mol.rotate(&Rotation::from_euler_z(std::f64::consts::FRAC_PI_2));
    println!("{}", mol.to_xyz_string());

    // Build a GRO file (coords in nm) and export it as XYZ (nm -> Angstrom).
    let gro = GroFile::new(
        "demo-gro",
        vec![GroAtom::new(
            1,
            "C1",
            "MOL",
            1,
            Coordinate::new(-0.182, -0.129, 0.106),
        )],
        [0.0, 0.0, 0.0],
    );
    print!("{}", gro.generate_xyz_string());
}
