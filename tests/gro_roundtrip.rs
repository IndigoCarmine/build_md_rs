//! Differential round-trip test against the Python oracle on a large, real GRO
//! file (`MCH_solventbox.gro`, 2142 atoms, non-zero box). The golden outputs were
//! produced by `mylibs/src/mole/gro.py` (`generate_gro_text` / `generate_xyz_text`)
//! and must match byte-for-byte.

use build_md_rs::GroFile;
use std::path::Path;

fn read(rel: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

#[test]
fn solventbox_gro_roundtrip_matches_python() {
    let gro = GroFile::from_gro_str(&read("tests/fixtures/MCH_solventbox.gro"))
        .expect("parse MCH_solventbox.gro");
    assert_eq!(gro.len(), 2142, "atom count");

    // GRO serialisation is byte-identical to the Python oracle.
    assert_eq!(
        gro.to_gro_string(),
        read("tests/golden/MCH_solventbox.gro.gen"),
        "generate_gro_text parity"
    );

    // nm -> Angstrom XYZ export is byte-identical too.
    assert_eq!(
        gro.generate_xyz_string(),
        read("tests/golden/MCH_solventbox.xyz.gen"),
        "generate_xyz_text parity"
    );
}

#[test]
fn solventbox_indices_and_residues_preserved() {
    let gro = GroFile::from_gro_str(&read("tests/fixtures/MCH_solventbox.gro")).unwrap();
    let max_idx = gro.atoms.iter().map(|a| a.base.index).max().unwrap();
    let max_res = gro.atoms.iter().map(|a| a.residue_number).max().unwrap();
    assert_eq!(max_idx, 2142);
    assert_eq!(max_res, 102);
}
