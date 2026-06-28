//! PDB format: [`PdbAtom`], [`PdbFile`] (guarded fixed-column parse with a
//! whitespace-split fallback, header/footer/CONECT preservation, and three
//! heuristic `save_pdb` layouts).
//!
//! Byte-for-byte faithful to the Python oracle `mylibs/src/mole/pdb.py`. The
//! oracle keeps separate `header_lines` / `footer_lines` / `connections` lists
//! and therefore **loses the original interleaving** of CONECT vs footer records
//! (and silently drops non-atom lines that appear in the middle of the atom
//! block). We reproduce these quirks deliberately — see the divergence notes.
//!
//! # Divergences from the oracle
//! - **D1 (positional `get_child`):** Python `self.atoms[index]` wraps negative
//!   indices and raises `IndexError` when out of range. Rust [`PdbFile::get_child`]
//!   returns [`Error::IndexOutOfRange`] for negative *or* out-of-range indices
//!   (no negative-wrap). Faithful for the in-range, non-negative case.
//! - **D2 (fallback parse failure):** when a line falls through to the
//!   whitespace-split fallback, has ≥8 fields, but a numeric field
//!   (`parts[1]`/`parts[4]`/`parts[5..8]`) does not parse, Python raises an
//!   uncaught exception that aborts the whole parse. We map that to
//!   [`Error::ParsePdb`] (the same "abort with an error" semantics).
//! - **D3 (line splitting):** Python opens files in text mode (universal
//!   newlines), so a classic-Mac lone `\r` acts as a line separator. We split
//!   only on `\n` (CR is stripped from `raw_line`). PDB files use `\n` / `\r\n`,
//!   so this only differs for lone-`\r` files.
//! - **D4 (`len < 60` branch test):** uses `chars().count()` to mirror Python's
//!   character-based `len()`; identical to byte length for the ASCII PDB column
//!   set. The `raw_line[54:]` tail in branch 1 uses byte `get(54..)` per spec
//!   (ASCII-safe; never panics).
//! - **D5 (interleaving):** CONECT records are always written before footer
//!   records, regardless of their original order (matches the oracle; demonstrated
//!   by `tests/fixtures/pdb_default.pdb`).
//!
//! # Possible future improvement
//! manul_cat_rs models a PDB as `enum PdbLine { Atom, Conect, Other }` preserving
//! line order, which would fix the D5 interleaving loss. We deliberately do *not*
//! adopt that here, to stay byte-identical to the Python oracle's lossy model.

use std::path::Path;

use crate::mole::atom::{Atom, AtomBase};
use crate::mole::error::{Error, Result};
use crate::mole::molecule::{Molecule, rotate_atoms, translate_atoms};
use crate::mole::transform::{Coordinate, Rotation, Transform};

// ---------------------------------------------------------------------------
// Python-slicing / -parsing helpers (guarded, panic-free)
// ---------------------------------------------------------------------------

/// Python `s[start:end]` over characters: clamping, never panics. For
/// `start >= len` returns `""`; for `end > len` returns the available tail.
/// Mirrors CPython string slicing (used for the fixed-column fields).
fn py_slice(s: &str, start: usize, end: usize) -> String {
    s.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .collect()
}

/// Python `s[i]` single-character index: `None` instead of raising `IndexError`.
fn py_index(s: &str, i: usize) -> Option<char> {
    s.chars().nth(i)
}

/// Python `int(s)`: strips surrounding whitespace, then parses (decimal only).
fn py_int(s: &str) -> Option<i64> {
    s.trim().parse::<i64>().ok()
}

/// Python `float(s)`: strips surrounding whitespace, then parses.
fn py_float(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok()
}

// ---------------------------------------------------------------------------
// PdbAtom
// ---------------------------------------------------------------------------

/// An atom in a PDB file. Embeds an [`AtomBase`] (symbol/index/coordinate) and
/// carries the PDB-specific column metadata plus the original `raw_line`.
///
/// Mirrors the Python `PdbAtom` dataclass. [`element`](PdbAtom::element) defaults
/// to the base `symbol` when constructed empty (matches `__init__`).
#[derive(Debug, Clone)]
pub struct PdbAtom {
    pub base: AtomBase,
    pub atom_name: String,
    pub residue_name: String,
    pub residue_number: i64,
    pub chain_id: char,
    pub record_type: String,
    pub occupancy: f64,
    pub temp_factor: f64,
    pub element: String,
    pub alt_loc: char,
    pub insertion_code: char,
    /// Original line (trailing `\r\n` stripped) when parsed from a file.
    pub raw_line: Option<String>,
}

impl PdbAtom {
    /// Full constructor mirroring the Python `PdbAtom.__init__`. An empty
    /// `element` defaults to `symbol`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        symbol: impl Into<String>,
        index: i64,
        coordinate: Coordinate,
        atom_name: impl Into<String>,
        residue_name: impl Into<String>,
        residue_number: i64,
        chain_id: char,
        record_type: impl Into<String>,
        occupancy: f64,
        temp_factor: f64,
        element: impl Into<String>,
        alt_loc: char,
        insertion_code: char,
        raw_line: Option<String>,
    ) -> Self {
        let symbol = symbol.into();
        let element = {
            let e = element.into();
            if e.is_empty() { symbol.clone() } else { e }
        };
        Self {
            base: AtomBase::new(symbol, index, coordinate),
            atom_name: atom_name.into(),
            residue_name: residue_name.into(),
            residue_number,
            chain_id,
            record_type: record_type.into(),
            occupancy,
            temp_factor,
            element,
            alt_loc,
            insertion_code,
            raw_line,
        }
    }

    /// Python `PdbAtom.cast_to_pdb`: build a PDB atom from a bare [`AtomBase`],
    /// with `atom_name = symbol + index`, residue `"UNK"`/`1`, and all other
    /// PDB fields at their defaults.
    pub fn cast_to_pdb(atom: AtomBase) -> Self {
        let atom_name = format!("{}{}", atom.symbol, atom.index);
        PdbAtom::new(
            atom.symbol,
            atom.index,
            atom.coordinate,
            atom_name,
            "UNK",
            1,
            ' ',
            "ATOM",
            1.0,
            0.0,
            "",
            ' ',
            ' ',
            None,
        )
    }

    /// Render this atom's `save_pdb` line, choosing one of the three layouts
    /// exactly as the Python oracle does:
    /// 1. `raw_line` contains `"  1.00  0.00"` ⇒ standard / Open-Babel layout
    ///    (rebuild columns `0..54`, then append `raw_line[54:]`).
    /// 2. `raw_line` is non-empty and shorter than 60 chars ⇒ LigParGen layout.
    /// 3. otherwise ⇒ default layout.
    ///
    /// A `None`/empty `raw_line` is falsy (like Python's `if atom.raw_line`),
    /// so it routes to the default layout.
    pub fn format_atom_line(&self) -> String {
        let c = self.coordinate();
        // `if atom.raw_line and ...`: None or "" is falsy in Python.
        let raw = self.raw_line.as_deref().filter(|s| !s.is_empty());
        match raw {
            Some(rl) if rl.contains("  1.00  0.00") => {
                // Branch 1: standard / Open-Babel.
                let head = format!(
                    "{:<6}{:5} {:>4}{:1}{:3} {:1}{:4}{:1}   {:8.3}{:8.3}{:8.3}",
                    self.record_type,
                    self.base.index,
                    self.atom_name,
                    self.alt_loc,
                    self.residue_name,
                    self.chain_id,
                    self.residue_number,
                    self.insertion_code,
                    c.x,
                    c.y,
                    c.z,
                );
                // Python `raw_line[54:66] + raw_line[66:]` == `raw_line[54:]`;
                // guarded to be panic-free for short lines.
                let tail = rl.get(54..).unwrap_or("");
                format!("{head}{tail}")
            }
            // D4: char count mirrors Python `len()` (== byte len for ASCII).
            Some(rl) if rl.chars().count() < 60 => {
                // Branch 2: LigParGen.
                format!(
                    "{:<6}{:5}  {:3} {:4}{:1}{:4}    {:8.3}{:8.3}{:8.3}",
                    self.record_type,
                    self.base.index,
                    self.atom_name,
                    self.residue_name,
                    self.chain_id,
                    self.residue_number,
                    c.x,
                    c.y,
                    c.z,
                )
            }
            _ => {
                // Branch 3: default.
                format!(
                    "{:<6}{:5} {:>4} {:3} {:1}{:4}    {:8.3}{:8.3}{:8.3}",
                    self.record_type,
                    self.base.index,
                    self.atom_name,
                    self.residue_name,
                    self.chain_id,
                    self.residue_number,
                    c.x,
                    c.y,
                    c.z,
                )
            }
        }
    }
}

/// Python `PdbAtom.__eq__`: base equality (symbol/index/coordinate) **and**
/// matching `atom_name` / `residue_name` / `residue_number` / `chain_id`.
impl PartialEq for PdbAtom {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base
            && self.atom_name == other.atom_name
            && self.residue_name == other.residue_name
            && self.residue_number == other.residue_number
            && self.chain_id == other.chain_id
    }
}

impl Atom for PdbAtom {
    fn symbol(&self) -> &str {
        &self.base.symbol
    }
    fn index(&self) -> i64 {
        self.base.index
    }
    fn set_index(&mut self, index: i64) {
        self.base.index = index;
    }
    fn coordinate(&self) -> Coordinate {
        self.base.coordinate
    }
    fn coordinate_mut(&mut self) -> &mut Coordinate {
        &mut self.base.coordinate
    }
    fn to_base(&self) -> AtomBase {
        self.base.clone()
    }
}

// ---------------------------------------------------------------------------
// PdbFile
// ---------------------------------------------------------------------------

/// A parsed PDB file: the atoms plus the preserved (but de-interleaved) header,
/// footer, and CONECT lines. Mirrors the Python `PdbFile`.
#[derive(Debug, Clone)]
pub struct PdbFile {
    pub atoms: Vec<PdbAtom>,
    pub header_lines: Vec<String>,
    pub footer_lines: Vec<String>,
    pub connections: Vec<String>,
}

impl PdbFile {
    pub fn new(
        atoms: Vec<PdbAtom>,
        header_lines: Vec<String>,
        footer_lines: Vec<String>,
        connections: Vec<String>,
    ) -> Self {
        Self {
            atoms,
            header_lines,
            footer_lines,
            connections,
        }
    }

    /// Parse a PDB document from a string (the core of [`from_pdb_file`]).
    ///
    /// Iterates lines the way Python's file iterator does (split on `\n`,
    /// keeping the separator for column slicing; `raw_line` has trailing `\r\n`
    /// stripped). See the module-level divergence notes for the exact routing.
    ///
    /// [`from_pdb_file`]: PdbFile::from_pdb_file
    pub fn from_pdb_str(s: &str) -> Result<Self> {
        let mut atoms: Vec<PdbAtom> = Vec::new();
        let mut header: Vec<String> = Vec::new();
        let mut footer: Vec<String> = Vec::new();
        let mut connections: Vec<String> = Vec::new();

        let mut reached_atoms = false;
        let mut reached_footer = false;

        for line in s.split_inclusive('\n') {
            // `line[0:6].strip()` (clamping slice on the line *with* its newline).
            let rec = py_slice(line, 0, 6);
            let rec = rec.trim();
            // `line.rstrip("\r\n")`.
            let raw_line: String = line.trim_end_matches(['\r', '\n']).to_string();

            if rec == "ATOM" || rec == "HETATM" {
                reached_atoms = true;
                match parse_fixed(line, rec, &raw_line) {
                    Some(atom) => atoms.push(atom),
                    None => {
                        // Whitespace-split fallback (Python's `except` branch).
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() >= 8 {
                            let err = || Error::ParsePdb(raw_line.clone());
                            let index = py_int(parts[1]).ok_or_else(err)?;
                            let res_num = py_int(parts[4]).ok_or_else(err)?;
                            let x = py_float(parts[5]).ok_or_else(err)?;
                            let y = py_float(parts[6]).ok_or_else(err)?;
                            let z = py_float(parts[7]).ok_or_else(err)?;
                            let symbol = parts[2].chars().next().ok_or_else(err)?;
                            atoms.push(PdbAtom::new(
                                symbol.to_string(),
                                index,
                                Coordinate::new(x, y, z),
                                parts[2],
                                parts[3],
                                res_num,
                                ' ',
                                rec,
                                1.0,
                                0.0,
                                "",
                                ' ',
                                ' ',
                                Some(raw_line.clone()),
                            ));
                        }
                        // < 8 fields: silently dropped (matches the oracle).
                    }
                }
            } else if rec == "CONECT" {
                reached_footer = true;
                connections.push(raw_line);
            } else if rec == "TER" || rec == "END" || rec == "MASTER" {
                reached_footer = true;
                footer.push(raw_line);
            } else if reached_footer {
                footer.push(raw_line);
            } else if !reached_atoms {
                header.push(raw_line);
            }
            // else: a non-atom line in the middle of the atom block — dropped,
            // reproducing the oracle's mid-atom loss.
        }

        Ok(Self::new(atoms, header, footer, connections))
    }

    /// Read and parse a PDB file from disk (Python `PdbFile.from_pdb_file`).
    pub fn from_pdb_file(path: impl AsRef<Path>) -> Result<Self> {
        let contents = std::fs::read_to_string(path)?;
        Self::from_pdb_str(&contents)
    }

    /// Render the whole file (Python `save_pdb`, returned as a string):
    /// `header_lines`, then each atom via [`PdbAtom::format_atom_line`], then
    /// `connections`, then `footer_lines` — every line terminated by `\n`.
    pub fn to_pdb_string(&self) -> String {
        let mut out = String::new();
        for line in &self.header_lines {
            out.push_str(line);
            out.push('\n');
        }
        for atom in &self.atoms {
            out.push_str(&atom.format_atom_line());
            out.push('\n');
        }
        for line in &self.connections {
            out.push_str(line);
            out.push('\n');
        }
        for line in &self.footer_lines {
            out.push_str(line);
            out.push('\n');
        }
        out
    }

    /// Write the rendered file to disk (Python `save_pdb`).
    pub fn save_pdb(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.to_pdb_string())?;
        Ok(())
    }
}

/// Try the fixed-column parser. Returns `None` if any required field is missing
/// or unparseable, exactly where Python's `try` block would raise and fall into
/// the `except` (whitespace-split) branch.
fn parse_fixed(line: &str, rec: &str, raw_line: &str) -> Option<PdbAtom> {
    let serial = py_int(&py_slice(line, 6, 11))?;
    let name_field = py_slice(line, 12, 16);
    let name = name_field.trim();
    let alt = py_index(line, 16)?;
    let res_field = py_slice(line, 17, 21);
    let res_name = res_field.trim();
    let chain = py_index(line, 21)?;
    let res_seq = py_int(&py_slice(line, 22, 26))?;
    let icode = py_index(line, 26)?;
    let x = py_float(&py_slice(line, 30, 38))?;
    let y = py_float(&py_slice(line, 38, 46))?;
    let z = py_float(&py_slice(line, 46, 54))?;

    // `line[76:78].strip() or (name[0] if name else "X")`
    let elem_field = py_slice(line, 76, 78);
    let elem = elem_field.trim();
    let symbol: String = if !elem.is_empty() {
        elem.to_string()
    } else if let Some(c) = name.chars().next() {
        c.to_string()
    } else {
        "X".to_string()
    };

    Some(PdbAtom::new(
        symbol,
        serial,
        Coordinate::new(x, y, z),
        name,
        res_name,
        res_seq,
        chain,
        rec,
        1.0,
        0.0,
        "",
        alt,
        icode,
        Some(raw_line.to_string()),
    ))
}

impl Transform for PdbFile {
    fn translate(&mut self, v: &Coordinate) {
        translate_atoms(&mut self.atoms, v);
    }
    fn rotate(&mut self, r: &Rotation) {
        rotate_atoms(&mut self.atoms, r);
    }
}

impl Molecule for PdbFile {
    type Atom = PdbAtom;

    fn children(&self) -> &[PdbAtom] {
        &self.atoms
    }
    fn children_mut(&mut self) -> &mut [PdbAtom] {
        &mut self.atoms
    }

    /// Positional lookup (Python `self.atoms[index]`). See divergence D1.
    fn get_child(&self, index: i64) -> Result<&PdbAtom> {
        usize::try_from(index)
            .ok()
            .and_then(|i| self.atoms.get(i))
            .ok_or(Error::IndexOutOfRange(index.unsigned_abs() as usize))
    }

    /// Type-erased factory: every atom is cast via [`PdbAtom::cast_to_pdb`]
    /// (Python `make`'s `not isinstance(...)` branch — here all inputs are bare).
    fn make(atoms: Vec<AtomBase>) -> Self {
        let pdb_atoms = atoms.into_iter().map(PdbAtom::cast_to_pdb).collect();
        Self::new(pdb_atoms, Vec::new(), Vec::new(), Vec::new())
    }

    /// Faithful factory: wrap concrete atoms unchanged (Python `make`'s
    /// isinstance-true branch).
    fn from_children(atoms: Vec<PdbAtom>) -> Self {
        Self::new(atoms, Vec::new(), Vec::new(), Vec::new())
    }

    /// Override to clone the concrete atoms, preserving every per-atom field
    /// (Python `part` → `make` keeps `PdbAtom`s as-is). Header/footer/CONECT are
    /// reset, matching the oracle.
    fn part(&self, start: usize, end: usize) -> Self {
        Self::from_children(self.atoms[start..end].to_vec())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        let path = format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
    }

    fn golden(name: &str) -> String {
        let path = format!("{}/tests/golden/{}", env!("CARGO_MANIFEST_DIR"), name);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
    }

    fn roundtrip(fixture_name: &str, golden_name: &str) {
        let pdb = PdbFile::from_pdb_str(&fixture(fixture_name)).expect("parse");
        let got = pdb.to_pdb_string();
        let want = golden(golden_name);
        assert_eq!(got, want, "byte mismatch for {fixture_name}");
    }

    // --- Golden byte-parity: one per save_pdb branch ---

    #[test]
    fn openbabel_branch_standard_matches_golden() {
        // Branch 1: lines contain "  1.00  0.00"; tail comes from raw_line[54:].
        roundtrip("pdb_openbabel.pdb", "pdb_openbabel.expected");
    }

    #[test]
    fn ligpargen_branch_short_matches_golden() {
        // Branch 2: raw_line length < 60.
        roundtrip("pdb_ligpargen.pdb", "pdb_ligpargen.expected");
    }

    #[test]
    fn default_branch_matches_golden() {
        // Branch 3: neither heuristic; also exercises CONECT-before-footer (D5).
        roundtrip("pdb_default.pdb", "pdb_default.expected");
    }

    #[test]
    fn branch_selection_is_correct_per_fixture() {
        let ob = PdbFile::from_pdb_str(&fixture("pdb_openbabel.pdb")).unwrap();
        assert_eq!(ob.atoms.len(), 2);
        assert!(
            ob.atoms[0]
                .raw_line
                .as_deref()
                .unwrap()
                .contains("  1.00  0.00")
        );

        let lp = PdbFile::from_pdb_str(&fixture("pdb_ligpargen.pdb")).unwrap();
        assert!(lp.atoms[0].raw_line.as_deref().unwrap().chars().count() < 60);
        assert!(
            !lp.atoms[0]
                .raw_line
                .as_deref()
                .unwrap()
                .contains("  1.00  0.00")
        );

        let df = PdbFile::from_pdb_str(&fixture("pdb_default.pdb")).unwrap();
        let raw = df.atoms[0].raw_line.as_deref().unwrap();
        assert!(raw.chars().count() >= 60);
        assert!(!raw.contains("  1.00  0.00"));
        // D5: CONECT was after END in the file but is emitted before it.
        assert_eq!(df.connections, vec!["CONECT    1".to_string()]);
        assert_eq!(df.footer_lines, vec!["END".to_string()]);
    }

    // --- Fallback parser (Python's except branch) ---

    #[test]
    fn garbage_atom_line_uses_whitespace_fallback() {
        // [6:11] = " 9 Cl" -> int() fails -> fallback; 8 fields -> built.
        let s = "ATOM   9 Cl LIG 4 1.1 2.2 3.3\n";
        let f = PdbFile::from_pdb_str(s).unwrap();
        assert_eq!(f.atoms.len(), 1);
        let a = &f.atoms[0];
        assert_eq!(a.index(), 9);
        assert_eq!(a.symbol(), "C"); // parts[2][0] of "Cl"
        assert_eq!(a.atom_name, "Cl");
        assert_eq!(a.residue_name, "LIG");
        assert_eq!(a.residue_number, 4);
        assert_eq!(a.chain_id, ' '); // default in the fallback path
        assert_eq!(a.coordinate(), Coordinate::new(1.1, 2.2, 3.3));
        assert_eq!(a.element, "C"); // empty -> defaults to symbol
    }

    #[test]
    fn short_atom_line_under_eight_fields_is_dropped() {
        let s = "ATOM   8 C UNK\n"; // 4 whitespace fields -> dropped
        let f = PdbFile::from_pdb_str(s).unwrap();
        assert!(f.atoms.is_empty());
    }

    #[test]
    fn fallback_with_bad_numeric_field_errors() {
        // 8 fields but parts[1] is not an int -> Python raises -> Err (D2).
        let s = "ATOM   xx Cl LIG 4 1.1 2.2 3.3\n";
        assert!(matches!(PdbFile::from_pdb_str(s), Err(Error::ParsePdb(_))));
    }

    // --- PartialEq ---

    #[test]
    fn partial_eq_ignores_non_identity_fields_but_checks_residue() {
        let mk = |occ: f64, resnum: i64| {
            PdbAtom::new(
                "C",
                1,
                Coordinate::new(0.0, 0.0, 0.0),
                "C1",
                "UNL",
                resnum,
                ' ',
                "ATOM",
                occ,
                0.0,
                "",
                ' ',
                ' ',
                None,
            )
        };
        // Differing occupancy only -> equal (not part of __eq__).
        assert_eq!(mk(1.0, 1), mk(0.5, 1));
        // Differing residue_number -> not equal.
        assert_ne!(mk(1.0, 1), mk(1.0, 2));
    }

    #[test]
    fn partial_eq_checks_base_coordinate() {
        let a = PdbAtom::new(
            "C",
            1,
            Coordinate::new(0.0, 0.0, 0.0),
            "C1",
            "UNL",
            1,
            ' ',
            "ATOM",
            1.0,
            0.0,
            "",
            ' ',
            ' ',
            None,
        );
        let b = PdbAtom::new(
            "C",
            1,
            Coordinate::new(0.0, 0.0, 1.0),
            "C1",
            "UNL",
            1,
            ' ',
            "ATOM",
            1.0,
            0.0,
            "",
            ' ',
            ' ',
            None,
        );
        assert_ne!(a, b);
    }

    // --- cast_to_pdb ---

    #[test]
    fn cast_to_pdb_sets_expected_defaults() {
        let base = AtomBase::new("N", 7, Coordinate::new(1.0, 2.0, 3.0));
        let a = PdbAtom::cast_to_pdb(base);
        assert_eq!(a.atom_name, "N7");
        assert_eq!(a.residue_name, "UNK");
        assert_eq!(a.residue_number, 1);
        assert_eq!(a.chain_id, ' ');
        assert_eq!(a.record_type, "ATOM");
        assert_eq!(a.element, "N"); // empty -> symbol
        assert!(a.raw_line.is_none());
        assert_eq!(a.symbol(), "N");
        assert_eq!(a.index(), 7);
    }

    #[test]
    fn make_casts_bare_atoms() {
        let bases = vec![
            AtomBase::new("C", 1, Coordinate::new(0.0, 0.0, 0.0)),
            AtomBase::new("O", 2, Coordinate::new(1.0, 0.0, 0.0)),
        ];
        let f = PdbFile::make(bases);
        assert_eq!(f.atoms.len(), 2);
        assert_eq!(f.atoms[0].residue_name, "UNK");
        assert_eq!(f.atoms[1].atom_name, "O2");
        assert!(f.header_lines.is_empty());
    }

    // --- part metadata preservation ---

    #[test]
    fn part_preserves_concrete_metadata() {
        let pdb = PdbFile::from_pdb_str(&fixture("pdb_openbabel.pdb")).unwrap();
        let sub = pdb.part(1, 2);
        assert_eq!(sub.atoms.len(), 1);
        let a = &sub.atoms[0];
        // Metadata survives (would be lost if part went through cast_to_pdb).
        assert_eq!(a.atom_name, "O1");
        assert_eq!(a.residue_name, "UNL");
        assert_eq!(a.element, "O");
        assert!(a.raw_line.is_some());
        // Header/footer/connections reset, matching the oracle.
        assert!(sub.header_lines.is_empty());
        assert!(sub.connections.is_empty());
    }

    // --- get_child (positional) ---

    #[test]
    fn get_child_is_positional() {
        let pdb = PdbFile::from_pdb_str(&fixture("pdb_openbabel.pdb")).unwrap();
        assert_eq!(pdb.get_child(0).unwrap().atom_name, "C1");
        assert_eq!(pdb.get_child(1).unwrap().atom_name, "O1");
        assert!(pdb.get_child(2).is_err());
        assert!(pdb.get_child(-1).is_err()); // D1: no negative wrap
    }

    // --- transforms ---

    #[test]
    fn translate_shifts_all_atoms() {
        let mut pdb = PdbFile::from_pdb_str(&fixture("pdb_openbabel.pdb")).unwrap();
        pdb.translate(&Coordinate::new(1.0, 2.0, 3.0));
        assert_eq!(pdb.atoms[0].coordinate(), Coordinate::new(1.0, 2.0, 3.0));
        assert_eq!(pdb.atoms[1].coordinate(), Coordinate::new(2.2, 2.0, 3.0));
    }

    #[test]
    fn rotate_about_z_maps_x_to_y() {
        use approx::assert_relative_eq;
        use std::f64::consts::PI;
        let mut pdb = PdbFile::from_pdb_str(&fixture("pdb_openbabel.pdb")).unwrap();
        // atom[1] is at (1.2, 0, 0); a 90° z-rotation sends it to (0, 1.2, 0).
        pdb.rotate(&Rotation::from_euler_z(PI / 2.0));
        let c = pdb.atoms[1].coordinate();
        assert_relative_eq!(c.x, 0.0, epsilon = 1e-12);
        assert_relative_eq!(c.y, 1.2, epsilon = 1e-12);
        assert_relative_eq!(c.z, 0.0, epsilon = 1e-12);
    }
}
