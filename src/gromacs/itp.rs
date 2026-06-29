//! Port of `mylibs/src/gromacs/itp.py` — intermolecular bond `.itp` generation.
//!
//! Builds global bond indices for `nmols` copies of an `natoms`-atom monomer,
//! wrapping each bond within its rosette of `nmols_in_rosette` molecules (ring
//! closure), then writes them in GROMACS `[ intermolecular_interactions ]`
//! format, ready to append to a topology file.

use std::fmt::Write as _;
use std::path::Path;

use crate::gromacs::error::Result;

/// Python `generate_inermolecular_interactions` (upstream typo; corrected here).
///
/// For each of `nmols` monomers (`natoms` atoms each), wraps every `(ai, aj)`
/// bond inside its rosette of `nmols_in_rosette` molecules, then shifts it to
/// that rosette's atom block. Writes the global bonds to `outfile_path` (LF
/// newlines) and returns them. Python defaults: `nmols_in_rosette=6`,
/// `bondleng=0.3`, `k=5000`.
pub fn generate_intermolecular_interactions(
    natoms: usize,
    nmols: usize,
    bonds: &[(usize, usize)],
    nmols_in_rosette: usize,
    bondleng: f64,
    k: f64,
    outfile_path: &Path,
) -> Result<Vec<(usize, usize)>> {
    let natoms_in_rosette = natoms * nmols_in_rosette;
    let mut grobalbond: Vec<(usize, usize)> = Vec::new();
    // generate global bond list
    for i in 0..nmols {
        // which rosette molecule i belongs to, and its position within that rosette
        let rosette_base = (i / nmols_in_rosette) * natoms_in_rosette;
        let pos_in_rosette = (i % nmols_in_rosette) * natoms;
        for &(b0, b1) in bonds {
            // wrap each bond within its own rosette (ring closure), then shift
            grobalbond.push((
                rosette_base + (b0 + pos_in_rosette) % natoms_in_rosette,
                rosette_base + (b1 + pos_in_rosette) % natoms_in_rosette,
            ));
        }
    }

    // Mirror Python's f-string: {:6d} {:6d}   6    {:6.3f}   {:6.0f}.
    let mut out = String::new();
    out.push_str("[ intermolecular_interactions ]\n");
    out.push_str("[ bonds ]\n");
    out.push_str(";  ai    aj funct   length    k\n");
    for &(a, b) in &grobalbond {
        // writing to a String is infallible
        let _ = writeln!(out, "{a:6} {b:6}   6    {bondleng:6.3}   {k:6.0}");
    }
    std::fs::write(outfile_path, out)?;

    Ok(grobalbond)
}
