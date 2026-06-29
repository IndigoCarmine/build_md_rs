//! Differential test against the Python oracle for
//! `gromacs::itp::generate_intermolecular_interactions`
//! (Python `mylibs/src/gromacs/itp.py`). Generated file bytes and the returned
//! global-bond list must match the goldens byte-for-byte.

use build_md_rs::gromacs::itp::generate_intermolecular_interactions;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn golden(rel: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gromacs")
        .join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// A process/time-unique scratch path under the system temp dir.
fn unique_temp(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("bmd_{}_{}_{}", std::process::id(), nanos, name))
}

#[test]
fn intermolecular_interactions_matches_python() {
    let out = unique_temp("intermolecular_bond.itp");
    let bonds =
        generate_intermolecular_interactions(20, 12, &[(0, 5), (3, 8)], 6, 0.3, 5000.0, &out)
            .expect("generate intermolecular interactions");

    // Generated file is byte-identical to the Python oracle's output.
    let written = std::fs::read_to_string(&out).expect("read generated itp");
    let _ = std::fs::remove_file(&out);
    assert_eq!(
        written,
        golden("itp_intermolecular_bond.itp"),
        "itp file bytes parity"
    );

    // Returned global-bond list, one `a b` per line, matches the oracle.
    let rendered: String = bonds.iter().map(|(a, b)| format!("{a} {b}\n")).collect();
    assert_eq!(
        rendered,
        golden("itp_bonds_returned.txt"),
        "returned bond list parity"
    );
}
