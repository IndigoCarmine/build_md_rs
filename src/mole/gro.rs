//! GRO format: [`GroAtom`], [`GroFile`] (GRO read/write, GRO↔XYZ with nm↔Å,
//! renumber, residue grouping, `.ndx` generation, index-search `get_child`).
//!
//! Byte-for-byte port of `mylibs/src/mole/gro.py`. The atom line is fixed-width
//! `(i5,2a5,i5,3f8.3)`; box/XYZ float formatting reuses [`crate::mole::format`].
//!
//! ## Documented divergences
//! * **G1 — box line never round-trips the raw token.** Python `generate_gro_text`
//!   always re-emits the box as `f"{box_x} {box_y} {box_z}"` (i.e. via Python
//!   `str(float)` ⇒ our [`py_float_str`]), discarding the original fixed-width
//!   `"   0.00000 ..."` text it parsed. [`GroFile::to_gro_string`] reproduces that
//!   exactly. We additionally *retain* the raw last line in [`GroFile::box_raw`] and
//!   expose an opt-in [`GroFile::to_gro_string_raw`] that emits it verbatim — this is
//!   OFF the parity path (Python has no such round-trip) and exists only for callers
//!   who need to preserve the source box token.
//! * **`part` override.** The default [`Molecule::part`] erases through `make`
//!   (residue metadata → `MOL`/`1`); `GroFile` overrides it to [`GroFile::from_children`]
//!   so residue name/number survive, matching Python's `isinstance` shortcut.
//! * **nm↔Å scaling.** GRO→XYZ multiplies coordinates by `10.0` (nm→Å); XYZ→GRO
//!   multiplies by `0.1` (Å→nm). These mirror Python's `NM_TO_ANGSTROM = 10` /
//!   `ANGSTROM_TO_NM = 0.1` (a literal `* 10.0` / `* 0.1`, NOT `/ 0.1`).

use std::path::{Path, PathBuf};

use crate::mole::atom::{Atom, AtomBase};
use crate::mole::error::{Error, Result};
use crate::mole::format::{fmt8_3, fmt12_6, py_float_str};
use crate::mole::molecule::{Molecule, rotate_atoms, translate_atoms};
use crate::mole::transform::{Coordinate, Rotation, Transform};

/// An atom in a GROMACS GRO file. Embeds an [`AtomBase`] (composition replaces
/// Python subclassing) and adds the GRO-specific residue fields.
///
/// `base.symbol` is kept synced to the first character of `atom_name` (Python
/// `GroAtom.atom_symbol`), so [`Atom::symbol`] returns the chemical symbol.
#[derive(Debug, Clone)]
pub struct GroAtom {
    pub base: AtomBase,
    pub atom_name: String,
    pub residue_name: String,
    pub residue_number: i64,
}

impl GroAtom {
    /// Mirror Python `GroAtom.__init__(atom_number, atom_name, residue_name,
    /// residue_number, coordinate)`. Note `atom_number` is the atom *index*.
    /// `base.symbol` is derived from `atom_name`'s first character.
    pub fn new(
        atom_number: i64,
        atom_name: impl Into<String>,
        residue_name: impl Into<String>,
        residue_number: i64,
        coordinate: Coordinate,
    ) -> Self {
        let atom_name = atom_name.into();
        let symbol = Self::symbol_of(&atom_name);
        Self {
            base: AtomBase::new(symbol, atom_number, coordinate),
            atom_name,
            residue_name: residue_name.into(),
            residue_number,
        }
    }

    /// Chemical symbol = first character of `atom_name` (Python `atom_name[0]`).
    /// Empty names yield an empty symbol rather than panicking.
    fn symbol_of(atom_name: &str) -> String {
        atom_name
            .chars()
            .next()
            .map(String::from)
            .unwrap_or_default()
    }

    /// Set `atom_name`, keeping `base.symbol` synced to its first character.
    pub fn set_atom_name(&mut self, atom_name: impl Into<String>) {
        self.atom_name = atom_name.into();
        self.base.symbol = Self::symbol_of(&self.atom_name);
    }

    /// Python `GroAtom.atom_symbol` property.
    pub fn atom_symbol(&self) -> &str {
        &self.base.symbol
    }

    /// Parse a single GRO atom line by fixed BYTE columns
    /// (`res_num[0:5] res_name[5:10] atom_name[10:15] index[15:20]
    /// x[20:28] y[28:36] z[36:44]`). The atom-number column is read verbatim —
    /// it is non-sequential in real files.
    pub fn from_gro_line(line: &str) -> Result<Self> {
        let b = line.as_bytes();
        if b.len() < 44 {
            return Err(Error::ParseGro(format!(
                "atom line too short ({} bytes, need >=44): {line:?}",
                b.len()
            )));
        }
        let field = |start: usize, end: usize| -> &str {
            std::str::from_utf8(&b[start..end]).unwrap_or("").trim()
        };
        let parse_i = |s: &str| -> Result<i64> {
            s.parse::<i64>()
                .map_err(|e| Error::ParseGro(format!("bad integer {s:?}: {e}")))
        };
        let parse_f = |s: &str| -> Result<f64> {
            s.parse::<f64>()
                .map_err(|e| Error::ParseGro(format!("bad float {s:?}: {e}")))
        };
        let residue_number = parse_i(field(0, 5))?;
        let residue_name = field(5, 10).to_string();
        let atom_name = field(10, 15).to_string();
        let atom_number = parse_i(field(15, 20))?;
        let x = parse_f(field(20, 28))?;
        let y = parse_f(field(28, 36))?;
        let z = parse_f(field(36, 44))?;
        Ok(GroAtom::new(
            atom_number,
            atom_name,
            residue_name,
            residue_number,
            Coordinate::new(x, y, z),
        ))
    }

    /// GRO atom line (Python `__str__`): `(i5,2a5,i5,3f8.3)`. Byte-exact vs
    /// `MCH.gro` atom lines.
    pub fn to_line(&self) -> String {
        let c = &self.base.coordinate;
        format!(
            "{:>5}{:<5}{:>5}{:>5}{}{}{}",
            self.residue_number,
            self.residue_name,
            self.atom_name,
            self.base.index,
            fmt8_3(c[0]),
            fmt8_3(c[1]),
            fmt8_3(c[2]),
        )
    }
}

impl std::fmt::Display for GroAtom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_line())
    }
}

impl Atom for GroAtom {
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

/// A GROMACS GRO file: title, atoms, box vector + angles, and the raw box line.
///
/// Mirrors the Python `GroFile` dataclass. `box_angle` defaults to `[90,90,90]`;
/// `box_raw` holds the source last line (see divergence G1) and is `None` for
/// programmatically built files.
#[derive(Debug, Clone)]
pub struct GroFile {
    pub title: String,
    pub atoms: Vec<GroAtom>,
    pub r#box: [f64; 3],
    pub box_angle: [f64; 3],
    /// Raw source box line, retained for [`GroFile::to_gro_string_raw`] (G1).
    pub box_raw: Option<String>,
}

impl GroFile {
    /// Build a `GroFile` from parts. `box_angle` defaults to `[90,90,90]` and
    /// `box_raw` to `None`.
    pub fn new(title: impl Into<String>, atoms: Vec<GroAtom>, r#box: [f64; 3]) -> Self {
        Self {
            title: title.into(),
            atoms,
            r#box,
            box_angle: [90.0, 90.0, 90.0],
            box_raw: None,
        }
    }

    /// Number of atoms (Python `__len__`).
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    // ---------------------------- GRO input -----------------------------

    /// Parse a GRO file from a string (Python `from_gro_text`/`from_gro_file`).
    /// Title = first line trimmed; atoms = `lines[2..len-1]`; box = first three
    /// whitespace-split tokens of the last line (also stashed raw in `box_raw`).
    pub fn from_gro_str(data: &str) -> Result<Self> {
        let lines: Vec<&str> = data.lines().collect();
        if lines.len() < 3 {
            return Err(Error::ParseGro(format!(
                "GRO needs >=3 lines (title, count, box); got {}",
                lines.len()
            )));
        }
        let title = lines[0].trim().to_string();
        let mut atoms = Vec::with_capacity(lines.len().saturating_sub(3));
        for line in &lines[2..lines.len() - 1] {
            atoms.push(GroAtom::from_gro_line(line)?);
        }
        let last = lines[lines.len() - 1];
        let cols: Vec<&str> = last.split_whitespace().collect();
        if cols.len() < 3 {
            return Err(Error::ParseGro(format!(
                "box line needs >=3 values: {last:?}"
            )));
        }
        let bp = |s: &str| -> Result<f64> {
            s.parse::<f64>()
                .map_err(|e| Error::ParseGro(format!("bad box value {s:?}: {e}")))
        };
        let r#box = [bp(cols[0])?, bp(cols[1])?, bp(cols[2])?];
        Ok(Self {
            title,
            atoms,
            r#box,
            box_angle: [90.0, 90.0, 90.0],
            box_raw: Some(last.to_string()),
        })
    }

    /// Parse a GRO file from disk (Python `from_gro_file`).
    pub fn from_gro_file(path: impl AsRef<Path>) -> Result<Self> {
        let data = std::fs::read_to_string(path)?;
        Self::from_gro_str(&data)
    }

    // --------------------------- GRO output -----------------------------

    /// GRO file content as lines (Python `generate_gro_text`): title; count line
    /// `"   {n}"` (three literal spaces); atom lines; box line via [`py_float_str`].
    pub fn generate_gro_text(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.atoms.len() + 3);
        out.push(self.title.clone());
        out.push(format!("   {}", self.atoms.len()));
        for a in &self.atoms {
            out.push(a.to_line());
        }
        out.push(self.box_line());
        out
    }

    fn box_line(&self) -> String {
        format!(
            "{} {} {}",
            py_float_str(self.r#box[0]),
            py_float_str(self.r#box[1]),
            py_float_str(self.r#box[2]),
        )
    }

    /// Parity GRO text: `generate_gro_text` joined by `"\n"`, NO trailing newline.
    pub fn to_gro_string(&self) -> String {
        self.generate_gro_text().join("\n")
    }

    /// Opt-in GRO text emitting `box_raw` verbatim instead of the regenerated box
    /// line (falls back to the regenerated line when `box_raw` is `None`).
    ///
    /// **OFF the Python parity path (divergence G1):** Python never round-trips the
    /// raw box token, so this output will differ from `generate_gro_text` whenever
    /// the source box used a different textual form than `str(float)`.
    pub fn to_gro_string_raw(&self) -> String {
        let mut out = Vec::with_capacity(self.atoms.len() + 3);
        out.push(self.title.clone());
        out.push(format!("   {}", self.atoms.len()));
        for a in &self.atoms {
            out.push(a.to_line());
        }
        out.push(match &self.box_raw {
            Some(raw) => raw.clone(),
            None => self.box_line(),
        });
        out.join("\n")
    }

    /// Save GRO to disk (Python `save_gro`): joined by `"\n"`, NO trailing newline.
    pub fn save_gro(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.to_gro_string())?;
        Ok(())
    }

    // ------------------------------ XYZ I/O -----------------------------

    /// XYZ content as lines (Python `generate_xyz_text`): count; title; then
    /// `"{symbol} {x} {y} {z}"` with coordinates scaled nm→Å (`* 10.0`) and each
    /// float formatted `{:12.6}`.
    pub fn generate_xyz_text(&self) -> Vec<String> {
        const NM_TO_ANGSTROM: f64 = 10.0;
        let mut out = Vec::with_capacity(self.atoms.len() + 2);
        out.push(format!("{}", self.atoms.len()));
        out.push(self.title.clone());
        for a in &self.atoms {
            let c = &a.base.coordinate;
            out.push(format!(
                "{} {} {} {}",
                a.symbol(),
                fmt12_6(c[0] * NM_TO_ANGSTROM),
                fmt12_6(c[1] * NM_TO_ANGSTROM),
                fmt12_6(c[2] * NM_TO_ANGSTROM),
            ));
        }
        out
    }

    /// Parity XYZ text: `generate_xyz_text` joined by `"\n"`, NO trailing newline.
    pub fn to_xyz_string(&self) -> String {
        self.generate_xyz_text().join("\n")
    }

    /// Spec-named alias for [`Self::to_xyz_string`] (`generate_xyz_text` joined by
    /// `"\n"`, NO trailing newline). Byte-equals `tests/golden/MCH.xyz.gen`.
    pub fn generate_xyz_string(&self) -> String {
        self.to_xyz_string()
    }

    /// Save XYZ to disk (Python `save_xyz`): joined by `"\n"`, NO trailing newline.
    pub fn save_xyz(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.to_xyz_string())?;
        Ok(())
    }

    /// Load coordinates from XYZ text (Python `load_xyz_text`). Coordinates are
    /// scaled Å→nm (`* 0.1`).
    ///
    /// * `atomnum` = first line trimmed, parsed only when it is all ASCII digits,
    ///   else `0`.
    /// * Single molecule: requires `atomnum == self.atoms.len()`, else
    ///   [`Error::AtomCountMismatch`]; sets coordinate `i` from columns 1..4 of
    ///   line `i + 2`.
    /// * Multiple molecules: requires `atomnum % len == 0`, else
    ///   [`Error::AtomCountNotMultiple`]; tiles the template `molnum = atomnum/len`
    ///   times, offsetting each tiled atom's index by `n*len`.
    pub fn load_xyz_str(&mut self, data: &str, multiple_molecules: bool) -> Result<()> {
        const ANGSTROM_TO_NM: f64 = 0.1;
        let lines: Vec<&str> = data.lines().collect();

        let first = lines.first().map(|s| s.trim()).unwrap_or("");
        let atomnum: usize = if !first.is_empty() && first.bytes().all(|c| c.is_ascii_digit()) {
            first.parse().unwrap_or(0)
        } else {
            0
        };

        let len = self.atoms.len();

        // Parse columns 1..=3 of an XYZ body line (column 0 is the symbol).
        let coord_of = |line: &str| -> Result<Coordinate> {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 4 {
                return Err(Error::ParseXyz(format!(
                    "XYZ body line needs >=4 columns: {line:?}"
                )));
            }
            let p = |s: &str| -> Result<f64> {
                s.parse::<f64>()
                    .map_err(|e| Error::ParseXyz(format!("bad coordinate {s:?}: {e}")))
            };
            Ok(Coordinate::new(p(cols[1])?, p(cols[2])?, p(cols[3])?))
        };
        let body = |i: usize| -> Result<&str> {
            lines
                .get(i)
                .copied()
                .ok_or_else(|| Error::ParseXyz(format!("missing XYZ line {i}")))
        };

        if !multiple_molecules {
            if atomnum != len {
                return Err(Error::AtomCountMismatch {
                    gro: len,
                    xyz: atomnum,
                });
            }
            for i in 0..atomnum {
                let coord = coord_of(body(i + 2)?)? * ANGSTROM_TO_NM;
                self.atoms[i].base.coordinate = coord;
            }
        } else {
            if len == 0 || !atomnum.is_multiple_of(len) {
                return Err(Error::AtomCountNotMultiple {
                    gro: len,
                    xyz: atomnum,
                });
            }
            let molnum = atomnum / len;
            let mut atoms = Vec::with_capacity(atomnum);
            for n in 0..molnum {
                for i in 0..len {
                    let coord = coord_of(body(n * len + i + 2)?)? * ANGSTROM_TO_NM;
                    let mut atom = self.atoms[i].clone();
                    atom.base.index += (n * len) as i64;
                    atom.base.coordinate = coord;
                    atoms.push(atom);
                }
            }
            self.atoms = atoms;
        }
        Ok(())
    }

    /// Load coordinates from an XYZ file (Python `load_xyz_file`).
    pub fn load_xyz_file(
        &mut self,
        path: impl AsRef<Path>,
        multiple_molecules: bool,
    ) -> Result<()> {
        let data = std::fs::read_to_string(path)?;
        self.load_xyz_str(&data, multiple_molecules)
    }

    // --------------------------- atom lookup ----------------------------

    /// All atoms whose index equals `index` (Python `find_atom`).
    pub fn find_atom(&self, index: i64) -> Vec<&GroAtom> {
        self.atoms
            .iter()
            .filter(|a| a.base.index == index)
            .collect()
    }

    // ------------------------- mutation helpers -------------------------

    /// Renumber atom indices to `i + start` (Python `renumber`, default start=1).
    pub fn renumber(&mut self, start: i64) {
        for (i, a) in self.atoms.iter_mut().enumerate() {
            a.base.index = i as i64 + start;
        }
    }

    /// Set every atom's residue number (Python `set_residue_number`).
    pub fn set_residue_number(&mut self, number: i64) {
        for a in self.atoms.iter_mut() {
            a.residue_number = number;
        }
    }

    // ------------------------- index (.ndx) -----------------------------

    /// GROMACS `.ndx` content grouped by residue (Python `generate_ndx`). Each new
    /// residue emits `"\n\n[ Mol{res} ]\n"`; indices are space-separated, wrapping
    /// after 10 per line. (Note the two leading blank lines before the first group.)
    pub fn generate_ndx_string(&self) -> String {
        let mut out = String::new();
        let mut last_residue: i64 = 0;
        let mut line_length = 0;
        for atom in &self.atoms {
            if atom.residue_number != last_residue {
                out.push_str(&format!("\n\n[ Mol{} ]\n", atom.residue_number));
                last_residue = atom.residue_number;
                line_length = 0;
            }
            out.push_str(&format!("{} ", atom.base.index));
            line_length += 1;
            if line_length >= 10 {
                out.push('\n');
                line_length = 0;
            }
        }
        out
    }

    /// Write the `.ndx` to disk (Python `generate_ndx`). Appends `.ndx` to `path`
    /// when it does not already end with it.
    pub fn generate_ndx(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let s = path.to_string_lossy();
        let target: PathBuf = if s.ends_with(".ndx") {
            path.to_path_buf()
        } else {
            PathBuf::from(format!("{s}.ndx"))
        };
        std::fs::write(target, self.generate_ndx_string())?;
        Ok(())
    }
}

impl Transform for GroFile {
    fn translate(&mut self, v: &Coordinate) {
        translate_atoms(&mut self.atoms, v);
    }
    fn rotate(&mut self, r: &Rotation) {
        rotate_atoms(&mut self.atoms, r);
    }
}

impl Molecule for GroFile {
    type Atom = GroAtom;

    fn children(&self) -> &[GroAtom] {
        &self.atoms
    }
    fn children_mut(&mut self) -> &mut [GroAtom] {
        &mut self.atoms
    }

    /// Search by atom *index* (Python `get_child` override): 0 matches →
    /// [`Error::AtomNotFound`], >1 → [`Error::MultipleAtoms`], else the one.
    fn get_child(&self, index: i64) -> Result<&GroAtom> {
        let found = self.find_atom(index);
        match found.len() {
            0 => Err(Error::AtomNotFound(index)),
            1 => Ok(found[0]),
            _ => Err(Error::MultipleAtoms(index)),
        }
    }

    /// Python `make` non-isinstance branch: title `"MOL"`, box `[0,0,0]`, each
    /// `AtomBase` → `GroAtom::new(index, symbol, "MOL", 1, coordinate)`.
    fn make(atoms: Vec<AtomBase>) -> Self {
        let atoms = atoms
            .into_iter()
            .map(|a| GroAtom::new(a.index, a.symbol, "MOL", 1, a.coordinate))
            .collect();
        Self {
            title: "MOL".to_string(),
            atoms,
            r#box: [0.0, 0.0, 0.0],
            box_angle: [90.0, 90.0, 90.0],
            box_raw: None,
        }
    }

    /// Python `make` isinstance branch: title `"MOL"`, box `[0,0,0]`, atoms as-is.
    fn from_children(atoms: Vec<GroAtom>) -> Self {
        Self {
            title: "MOL".to_string(),
            atoms,
            r#box: [0.0, 0.0, 0.0],
            box_angle: [90.0, 90.0, 90.0],
            box_raw: None,
        }
    }

    /// Override the default `part`: preserve residue metadata via `from_children`.
    fn part(&self, start: usize, end: usize) -> Self {
        Self::from_children(self.atoms[start..end].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mole::molecule::Molecule;

    const MCH_GRO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/MCH.gro");
    const MCH_GRO_GEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/MCH.gro.gen");
    const MCH_XYZ_GEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/MCH.xyz.gen");
    const NDX_GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/gro_ndx.txt");

    fn load_mch() -> GroFile {
        GroFile::from_gro_file(MCH_GRO).expect("parse MCH.gro")
    }

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "expected {a} ≈ {b}");
    }

    // Test 1: parse fixture — 21 atoms, title, box, non-sequential index, coords.
    #[test]
    fn parse_mch_fixture() {
        let gro = load_mch();
        assert_eq!(gro.len(), 21);
        assert_eq!(gro.title, "MCH");
        assert_eq!(gro.r#box, [0.0, 0.0, 0.0]);

        let a0 = &gro.atoms[0];
        assert_eq!(a0.atom_name, "C1");
        assert_eq!(a0.base.index, 15); // NON-sequential
        assert_eq!(a0.symbol(), "C"); // symbol synced to atom_name[0]
        assert_eq!(a0.residue_name, "MCH");
        assert_eq!(a0.residue_number, 1);
        approx(a0.base.coordinate[0], -0.182);
        approx(a0.base.coordinate[1], -0.129);
        approx(a0.base.coordinate[2], 0.106);

        // a couple more non-sequential indices
        assert_eq!(gro.atoms[1].base.index, 19);
        assert_eq!(gro.atoms[20].base.index, 18);
    }

    // Test 2: to_gro_string() == MCH.gro.gen byte-exact.
    #[test]
    fn to_gro_string_matches_golden() {
        let gro = load_mch();
        let golden = std::fs::read_to_string(MCH_GRO_GEN).unwrap();
        assert_eq!(gro.to_gro_string(), golden);
    }

    // Test 3: atom-line section is byte-identical to the fixture's atom lines.
    #[test]
    fn atom_section_matches_fixture() {
        let gro = load_mch();
        let produced = gro.to_gro_string();
        let produced_lines: Vec<&str> = produced.lines().collect();

        let fixture = std::fs::read_to_string(MCH_GRO).unwrap();
        let fixture_lines: Vec<&str> = fixture.lines().collect();

        // lines 2..23 (the 21 atom lines)
        assert_eq!(produced_lines[2..23], fixture_lines[2..23]);
    }

    // Test 4: to_xyz_string() == MCH.xyz.gen byte-exact.
    #[test]
    fn to_xyz_string_matches_golden() {
        let gro = load_mch();
        let golden = std::fs::read_to_string(MCH_XYZ_GEN).unwrap();
        assert_eq!(gro.to_xyz_string(), golden);
    }

    // Test 5: parse -> write -> re-parse is a fixpoint.
    #[test]
    fn round_trip_fixpoint() {
        let gro = load_mch();
        let text = gro.to_gro_string();
        let reparsed = GroFile::from_gro_str(&text).unwrap();

        assert_eq!(reparsed.len(), gro.len());
        for (a, b) in reparsed.atoms.iter().zip(gro.atoms.iter()) {
            assert_eq!(a.base.index, b.base.index);
            assert_eq!(a.atom_name, b.atom_name);
            approx(a.base.coordinate[0], b.base.coordinate[0]);
            approx(a.base.coordinate[1], b.base.coordinate[1]);
            approx(a.base.coordinate[2], b.base.coordinate[2]);
        }
        // and the text itself is stable
        assert_eq!(reparsed.to_gro_string(), text);
    }

    // Test 6: get_child by index — present returns it, missing -> AtomNotFound.
    #[test]
    fn get_child_by_index() {
        let gro = load_mch();
        let a = gro.get_child(15).expect("index 15 exists");
        assert_eq!(a.atom_name, "C1");

        match gro.get_child(9999) {
            Err(Error::AtomNotFound(9999)) => {}
            other => panic!("expected AtomNotFound(9999), got {other:?}"),
        }
    }

    // Test 7a: load_xyz_str single-molecule round trip + ×0.1 scaling.
    #[test]
    fn load_xyz_single_roundtrip_and_scale() {
        let mut gro = load_mch();
        // originals (nm)
        let orig: Vec<Coordinate> = gro.atoms.iter().map(|a| a.base.coordinate).collect();

        // export to Å, then perturb atom 0 to a known Å value.
        let mut xyz_lines = gro.generate_xyz_text();
        xyz_lines[2] = "C     5.000000     6.000000     7.000000".to_string();
        let xyz = xyz_lines.join("\n");

        gro.load_xyz_str(&xyz, false).expect("load single xyz");

        // perturbed atom 0: Å (5,6,7) -> nm (0.5,0.6,0.7)
        approx(gro.atoms[0].base.coordinate[0], 0.5);
        approx(gro.atoms[0].base.coordinate[1], 0.6);
        approx(gro.atoms[0].base.coordinate[2], 0.7);

        // every other atom returns to its original nm coordinate (×10 then ×0.1)
        for (orig_c, atom) in orig.iter().zip(gro.atoms.iter()).skip(1) {
            approx(atom.base.coordinate[0], orig_c[0]);
            approx(atom.base.coordinate[1], orig_c[1]);
            approx(atom.base.coordinate[2], orig_c[2]);
        }
    }

    // Test 7a-bis: mismatched atom count -> AtomCountMismatch.
    #[test]
    fn load_xyz_count_mismatch() {
        let mut gro = load_mch();
        let xyz = "3\ntitle\nC 0 0 0\nC 0 0 0\nC 0 0 0";
        match gro.load_xyz_str(xyz, false) {
            Err(Error::AtomCountMismatch { gro: 21, xyz: 3 }) => {}
            other => panic!("expected AtomCountMismatch, got {other:?}"),
        }
    }

    // Test 7b: generate_ndx_string against the Python-oracle golden (byte-exact).
    #[test]
    fn generate_ndx_matches_python_golden() {
        // Hand-built multi-residue GroFile matching scratchpad/gen_ndx.py:
        // residue 1 -> indices 1..=12, residue 2 -> indices 13..=15.
        let mut atoms = Vec::new();
        for idx in 1..=12 {
            atoms.push(GroAtom::new(
                idx,
                "C1",
                "MOL",
                1,
                Coordinate::new(0.0, 0.0, 0.0),
            ));
        }
        for idx in 13..=15 {
            atoms.push(GroAtom::new(
                idx,
                "C1",
                "MOL",
                2,
                Coordinate::new(0.0, 0.0, 0.0),
            ));
        }
        let gro = GroFile::new("TEST", atoms, [0.0, 0.0, 0.0]);

        let golden = std::fs::read_to_string(NDX_GOLDEN).unwrap();
        assert_eq!(gro.generate_ndx_string(), golden);
    }

    // Test 7c: load_xyz_str multiple_molecules — tiles the template, offsets
    // indices by n*len, scales Å→nm (×0.1).
    #[test]
    fn load_xyz_multiple_molecules() {
        // Two-atom template (indices 1, 2).
        let mut gro = GroFile::new(
            "TEMPLATE",
            vec![
                GroAtom::new(1, "C", "MOL", 1, Coordinate::new(0.0, 0.0, 0.0)),
                GroAtom::new(2, "H", "MOL", 1, Coordinate::new(0.0, 0.0, 0.0)),
            ],
            [0.0, 0.0, 0.0],
        );

        // 4 atoms = 2 molecules of the 2-atom template.
        let xyz = "4\ntitle\n\
                   C 1.0 2.0 3.0\n\
                   H 4.0 5.0 6.0\n\
                   C 7.0 8.0 9.0\n\
                   H 10.0 11.0 12.0";
        gro.load_xyz_str(xyz, true).expect("load multiple xyz");

        assert_eq!(gro.len(), 4);
        // Indices: molecule 0 keeps 1,2; molecule 1 is offset by len=2 -> 3,4.
        let idx: Vec<i64> = gro.atoms.iter().map(|a| a.base.index).collect();
        assert_eq!(idx, vec![1, 2, 3, 4]);
        // Coordinates scaled ×0.1 (Å -> nm).
        approx(gro.atoms[0].base.coordinate[0], 0.1);
        approx(gro.atoms[0].base.coordinate[2], 0.3);
        approx(gro.atoms[2].base.coordinate[0], 0.7); // mol 1, atom 0
        approx(gro.atoms[3].base.coordinate[2], 1.2); // mol 1, atom 1
        // Template metadata (atom_name) survives the clone.
        assert_eq!(gro.atoms[2].atom_name, "C");
        assert_eq!(gro.atoms[3].atom_name, "H");
    }

    // Test 7d: multiple_molecules with a non-multiple atom count -> error.
    #[test]
    fn load_xyz_count_not_multiple() {
        let mut gro = GroFile::new(
            "TEMPLATE",
            vec![
                GroAtom::new(1, "C", "MOL", 1, Coordinate::new(0.0, 0.0, 0.0)),
                GroAtom::new(2, "H", "MOL", 1, Coordinate::new(0.0, 0.0, 0.0)),
            ],
            [0.0, 0.0, 0.0],
        );
        // 3 is not a multiple of 2.
        let xyz = "3\ntitle\nC 0 0 0\nC 0 0 0\nC 0 0 0";
        match gro.load_xyz_str(xyz, true) {
            Err(Error::AtomCountNotMultiple { gro: 2, xyz: 3 }) => {}
            other => panic!("expected AtomCountNotMultiple, got {other:?}"),
        }
    }

    // Test 6b: get_child with duplicate indices -> MultipleAtoms.
    #[test]
    fn get_child_multiple_atoms() {
        let atoms = vec![
            GroAtom::new(5, "C1", "MOL", 1, Coordinate::new(0.0, 0.0, 0.0)),
            GroAtom::new(5, "C2", "MOL", 1, Coordinate::new(1.0, 1.0, 1.0)),
        ];
        let gro = GroFile::new("DUP", atoms, [0.0, 0.0, 0.0]);
        // find_atom should return both.
        assert_eq!(gro.find_atom(5).len(), 2);
        match gro.get_child(5) {
            Err(Error::MultipleAtoms(5)) => {}
            other => panic!("expected MultipleAtoms(5), got {other:?}"),
        }
    }

    // Test 8: translate / rotate move every atom (delegated to molecule helpers).
    #[test]
    fn translate_and_rotate() {
        use std::f64::consts::PI;

        // translate: every atom shifts by the same vector.
        let mut gro = load_mch();
        let orig: Vec<Coordinate> = gro.atoms.iter().map(|a| a.base.coordinate).collect();
        let shift = Coordinate::new(1.0, 2.0, 3.0);
        gro.translate(&shift);
        for (o, a) in orig.iter().zip(gro.atoms.iter()) {
            approx(a.base.coordinate[0], o[0] + 1.0);
            approx(a.base.coordinate[1], o[1] + 2.0);
            approx(a.base.coordinate[2], o[2] + 3.0);
        }

        // rotate: 90° about z maps (x, y, z) -> (-y, x, z).
        let mut gro2 = load_mch();
        let orig2: Vec<Coordinate> = gro2.atoms.iter().map(|a| a.base.coordinate).collect();
        gro2.rotate(&Rotation::from_euler_z(PI / 2.0));
        for (o, a) in orig2.iter().zip(gro2.atoms.iter()) {
            approx(a.base.coordinate[0], -o[1]);
            approx(a.base.coordinate[1], o[0]);
            approx(a.base.coordinate[2], o[2]);
        }
    }

    // Test 4b: generate_xyz_string (spec-named alias) equals to_xyz_string / golden.
    #[test]
    fn generate_xyz_string_matches_golden() {
        let gro = load_mch();
        let golden = std::fs::read_to_string(MCH_XYZ_GEN).unwrap();
        assert_eq!(gro.generate_xyz_string(), golden);
        assert_eq!(gro.generate_xyz_string(), gro.to_xyz_string());
    }

    // Bonus: part() preserves residue metadata (vs make's MOL/1 default).
    #[test]
    fn part_preserves_residue_metadata() {
        let gro = load_mch();
        let sub = gro.part(0, 4);
        assert_eq!(sub.len(), 4);
        assert_eq!(sub.atoms[0].residue_name, "MCH");
        assert_eq!(sub.atoms[0].base.index, 15);
        assert_eq!(sub.title, "MOL"); // from_children sets MOL title/box
    }

    // Bonus: make() from type-erased atoms uses MOL residue defaults.
    #[test]
    fn make_from_basebases_defaults() {
        let bases = vec![
            AtomBase::new("Cl", 7, Coordinate::new(1.0, 2.0, 3.0)),
            AtomBase::new("H", 8, Coordinate::new(4.0, 5.0, 6.0)),
        ];
        let gro = GroFile::make(bases);
        assert_eq!(gro.title, "MOL");
        assert_eq!(gro.r#box, [0.0, 0.0, 0.0]);
        assert_eq!(gro.atoms[0].atom_name, "Cl"); // atom_name = symbol
        assert_eq!(gro.atoms[0].symbol(), "C"); // re-derived first char
        assert_eq!(gro.atoms[0].residue_name, "MOL");
        assert_eq!(gro.atoms[0].residue_number, 1);
    }
}
