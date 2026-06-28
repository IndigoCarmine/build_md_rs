//! XYZ format: [`XyzAtom`], [`XyzMolecule`], [`XyzSubstructure`] (XYZ + MOL2 read,
//! XYZ + Gaussian `.gjf` write, plane-fit alignment).
//!
//! Port of `mylibs/src/mole/xyz.py`. The Python library is the byte-for-byte
//! oracle; the file writers reproduce its output exactly (verified against the
//! golden files under `tests/golden/`). Three deliberate divergences are flagged
//! in-place and summarised here:
//!
//! - **G2 — `inner_move_to_xz_plane`:** Python fits the plane with scipy
//!   `curve_fit` (mathematically degenerate for this parameterisation) and then
//!   feeds an `arctan` **radian** result into `Rotation.from_euler(..., degrees=True)`
//!   — a unit bug. We implement the *intended* behaviour: an SVD/total-least-squares
//!   best-fit plane ([`fit_plane`]) and rotations interpreted in radians.
//! - **F5 — Gaussian fragment coordinates:** Python writes `str(np.float64(x))`.
//!   We reproduce that with [`py_float_str`]; the rarely-hit scientific-notation
//!   edge is an accepted low-risk divergence (see `format::py_float_str`).
//! - **MOL2 blank-line guard:** Python computes `line.strip()[0]` while scanning the
//!   `@<TRIPOS>ATOM` block, which raises `IndexError` (crash) on a blank line inside
//!   the block. We instead **terminate the block** at the first blank line, which is
//!   strictly safer and parses the same atoms for well-formed files.

use std::path::Path;

use crate::mole::atom::{Atom, AtomBase};
use crate::mole::error::{Error, Result};
use crate::mole::format::{fmt6, py_float_str};
use crate::mole::molecule::{Molecule, Substructure, rotate_atoms, translate_atoms};
use crate::mole::transform::{Coordinate, Rotation, Transform, fit_plane};

/// Default Gaussian header template (Python `gaussian_param_default`). `{name}` is
/// filled with the molecule/substructure name. Carries a trailing newline, exactly
/// like the Python triple-quoted string.
pub const GAUSSIAN_PARAM_DEFAULT: &str =
    "%NProcShared=24\n%Chk={name}.chk\n#p opt b3lyp/6-31+g(d,p) int=fine pop=full\n";

/// An atom in an XYZ structure: a base record plus an optional partial charge.
/// Mirrors Python `XyzAtom(AtomBase)` (`charge: Optional[float] = None`).
#[derive(Debug, Clone)]
pub struct XyzAtom {
    pub base: AtomBase,
    pub charge: Option<f64>,
}

impl XyzAtom {
    /// Construct from parts (charge defaults to `None` via [`XyzAtom::from_base`]).
    pub fn new(symbol: impl Into<String>, index: i64, coordinate: Coordinate) -> Self {
        Self {
            base: AtomBase::new(symbol, index, coordinate),
            charge: None,
        }
    }

    /// Wrap an [`AtomBase`] with no charge (the `make` / parse path — charge dropped).
    pub fn from_base(base: AtomBase) -> Self {
        Self { base, charge: None }
    }
}

/// Python `XyzAtom.__eq__`: base-equal (symbol+index+exact coordinate) **and**
/// charge-equal.
impl PartialEq for XyzAtom {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base && self.charge == other.charge
    }
}

/// [`Atom`] is delegated to the embedded [`AtomBase`].
impl Atom for XyzAtom {
    fn symbol(&self) -> &str {
        self.base.symbol()
    }
    fn index(&self) -> i64 {
        self.base.index()
    }
    fn set_index(&mut self, index: i64) {
        self.base.set_index(index);
    }
    fn coordinate(&self) -> Coordinate {
        self.base.coordinate()
    }
    fn coordinate_mut(&mut self) -> &mut Coordinate {
        self.base.coordinate_mut()
    }
    fn to_base(&self) -> AtomBase {
        self.base.clone()
    }
}

/// A molecule parsed from / written to XYZ. Mirrors Python `XyzMolecule`.
#[derive(Debug, Clone)]
pub struct XyzMolecule {
    pub name: String,
    pub index: i64,
    pub children: Vec<XyzAtom>,
}

impl XyzMolecule {
    /// Direct constructor (Python `XyzMolecule(name, index, children)`).
    pub fn new(name: impl Into<String>, index: i64, children: Vec<XyzAtom>) -> Self {
        Self {
            name: name.into(),
            index,
            children,
        }
    }

    // ---- parsing -----------------------------------------------------------

    /// Parse an XYZ document. Line 0 = atom count (ignored), line 1 = name (trimmed),
    /// lines 2.. = atoms (`symbol x y z`). Each atom's index is hard-coded to `0`
    /// (matching Python). Blank atom lines are dropped.
    pub fn from_xyz_str(s: &str) -> Result<XyzMolecule> {
        let lines: Vec<&str> = s.lines().collect();
        if lines.len() < 2 {
            return Err(Error::ParseXyz(
                "need at least 2 lines (count + name)".to_string(),
            ));
        }
        let name = lines[1].trim().to_string();
        let mut children = Vec::new();
        for raw in &lines[2..] {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 4 {
                return Err(Error::ParseXyz(format!(
                    "atom line needs 4+ columns: {line:?}"
                )));
            }
            let x = parse_xyz_f64(cols[1])?;
            let y = parse_xyz_f64(cols[2])?;
            let z = parse_xyz_f64(cols[3])?;
            children.push(XyzAtom::new(cols[0], 0, Coordinate::new(x, y, z)));
        }
        Ok(XyzMolecule {
            name,
            index: 0,
            children,
        })
    }

    /// Read an XYZ file (Python `from_xyz_file`).
    pub fn from_xyz_file(path: impl AsRef<Path>) -> Result<XyzMolecule> {
        let text = std::fs::read_to_string(path)?;
        Self::from_xyz_str(&text)
    }

    /// Parse the `@<TRIPOS>ATOM` block of a MOL2 document. `symbol = col1`
    /// (digits stripped), `index = col0`, `coordinate = cols[2..5]`. `name` is
    /// supplied by the caller. See the module-level MOL2 blank-line guard note.
    pub fn from_mol2_str(s: &str, name: &str) -> Result<XyzMolecule> {
        let lines: Vec<&str> = s.lines().collect();
        let start = lines
            .iter()
            .position(|l| l.trim() == "@<TRIPOS>ATOM")
            .ok_or_else(|| Error::ParseMol2("missing @<TRIPOS>ATOM section".to_string()))?;

        let mut children = Vec::new();
        for raw in &lines[start + 1..] {
            let line = raw.trim();
            // Blank line: Python crashes here (`strip()[0]`); we terminate the block.
            if line.is_empty() {
                break;
            }
            // Next `@<TRIPOS>...` section ends the ATOM block (Python `strip()[0] == '@'`).
            if line.starts_with('@') {
                break;
            }
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 5 {
                return Err(Error::ParseMol2(format!(
                    "atom line needs 5+ columns: {line:?}"
                )));
            }
            let index = cols[0]
                .parse::<i64>()
                .map_err(|_| Error::ParseMol2(format!("bad atom index: {:?}", cols[0])))?;
            let x = parse_mol2_f64(cols[2])?;
            let y = parse_mol2_f64(cols[3])?;
            let z = parse_mol2_f64(cols[4])?;
            // Strip ASCII digits from the atom name (`C1` -> `C`, `H12` -> `H`).
            let symbol: String = cols[1].chars().filter(|c| !c.is_ascii_digit()).collect();
            children.push(XyzAtom::new(symbol, index, Coordinate::new(x, y, z)));
        }
        Ok(XyzMolecule {
            name: name.to_string(),
            index: 0,
            children,
        })
    }

    /// Read a MOL2 file. `name` is the basename up to the first `.`
    /// (Python `os.path.basename(path).split('.')[0]`).
    pub fn from_mol2_file(path: impl AsRef<Path>) -> Result<XyzMolecule> {
        let path = path.as_ref();
        let stem = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .split('.')
            .next()
            .unwrap_or("")
            .to_string();
        let text = std::fs::read_to_string(path)?;
        Self::from_mol2_str(&text, &stem)
    }

    // ---- writing -----------------------------------------------------------

    /// XYZ document as a single string (Python `save_xyz_text`). Count line, name
    /// line, then `symbol x y z` per atom (each coordinate via [`fmt6`]), joined by
    /// `\n` with **no trailing newline**.
    pub fn to_xyz_string(&self) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(self.children.len() + 2);
        parts.push(self.children.len().to_string());
        parts.push(self.name.clone());
        for a in &self.children {
            parts.push(atom_line_fmt6(a));
        }
        parts.join("\n")
    }

    /// Write an XYZ file (Python `save_xyz`): count line, name line, then one
    /// `symbol x y z` line per atom — each terminated by `\n`, so the file **has** a
    /// trailing newline (distinct from [`to_xyz_string`](Self::to_xyz_string)).
    ///
    /// `filename` mirrors Python's `save_xyz(filename=None)`: when `None`, the file
    /// is written as `name + ".xyz"` in the current directory. (Python deletes any
    /// pre-existing file then opens with mode `"x"`; `File::create` truncates, which
    /// reaches the same end state — a documented, safe simplification.)
    pub fn save_xyz(&self, filename: Option<&str>) -> Result<()> {
        use std::io::Write;
        let default = format!("{}.xyz", self.name);
        let path = filename.unwrap_or(&default);
        let mut f = std::fs::File::create(path)?;
        writeln!(f, "{}", self.children.len())?;
        writeln!(f, "{}", self.name)?;
        for a in &self.children {
            writeln!(f, "{}", atom_line_fmt6(a))?;
        }
        Ok(())
    }

    /// Gaussian `.gjf` body as a string (Python `generate_gaussian_input`, returned
    /// rather than written). `param` defaults to [`GAUSSIAN_PARAM_DEFAULT`] with
    /// `{name}` filled with `self.name`; the body is `param`, blank line, name,
    /// blank line, `0 1`, then `symbol x y z` (via [`fmt6`]) per atom, then two
    /// trailing blank lines.
    pub fn generate_gaussian_text(&self, param: Option<&str>) -> String {
        let default = GAUSSIAN_PARAM_DEFAULT.replace("{name}", &self.name);
        let param = param.unwrap_or(&default);
        let mut out = String::new();
        out.push_str(param);
        out.push('\n');
        out.push_str(&self.name);
        out.push('\n');
        out.push('\n');
        out.push_str("0 1\n");
        for a in &self.children {
            out.push_str(&atom_line_fmt6(a));
            out.push('\n');
        }
        out.push('\n');
        out.push('\n');
        out
    }

    /// Write a Gaussian input file to `dir + name + ".gjf"` (string concat, no path
    /// separator — matching Python). Body is [`generate_gaussian_text`](Self::generate_gaussian_text).
    pub fn generate_gaussian_input(&self, dir: &str, param: Option<&str>) -> Result<()> {
        use std::io::Write;
        let text = self.generate_gaussian_text(param);
        let path = format!("{dir}{}.gjf", self.name);
        let mut f = std::fs::File::create(path)?;
        f.write_all(text.as_bytes())?;
        Ok(())
    }

    // ---- geometry ----------------------------------------------------------

    /// Geometric centre = mean of all atom coordinates (Python `get_inner_center`).
    pub fn inner_center(&self) -> Coordinate {
        let n = self.children.len().max(1) as f64;
        let sum = self
            .children
            .iter()
            .fold(Coordinate::zeros(), |acc, a| acc + a.coordinate());
        sum / n
    }

    /// Align the molecule so the best-fit plane of `target_atoms` lands on the xz
    /// plane. See divergence **G2** in the module docs: we use the intended
    /// SVD-plane + radian rotations, not Python's degenerate `curve_fit` /
    /// `degrees=True` formulation.
    pub fn inner_move_to_xz_plane(&mut self, target_atoms: &[XyzAtom]) {
        let coords: Vec<Coordinate> = target_atoms.iter().map(|a| a.coordinate()).collect();
        let p = fit_plane(&coords);
        self.rotate(&Rotation::from_euler_x((-p.b / p.c).atan()));
        self.rotate(&Rotation::from_euler_y((-p.a / p.c).atan()));
        self.translate(&Coordinate::new(0.0, 0.0, -p.d / p.c));
    }

    /// Number of atoms (Python `sizeofAtoms`).
    pub fn size_of_atoms(&self) -> usize {
        self.children.len()
    }

    /// Number of atoms.
    pub fn len(&self) -> usize {
        self.children.len()
    }

    /// Whether the molecule has no atoms.
    pub fn is_empty(&self) -> bool {
        self.children.is_empty()
    }
}

impl Transform for XyzMolecule {
    fn translate(&mut self, v: &Coordinate) {
        translate_atoms(&mut self.children, v);
    }
    fn rotate(&mut self, r: &Rotation) {
        rotate_atoms(&mut self.children, r);
    }
}

impl Molecule for XyzMolecule {
    type Atom = XyzAtom;

    fn children(&self) -> &[XyzAtom] {
        &self.children
    }
    fn children_mut(&mut self) -> &mut [XyzAtom] {
        &mut self.children
    }

    /// Positional lookup (Python `self.children[index]`); out-of-range is an error.
    fn get_child(&self, index: i64) -> Result<&XyzAtom> {
        self.children
            .get(index as usize)
            .ok_or(Error::IndexOutOfRange(index as usize))
    }

    /// Erasing factory: name `"molecule"`, index `0`, charge dropped (Python `make`).
    fn make(atoms: Vec<AtomBase>) -> Self {
        XyzMolecule {
            name: "molecule".to_string(),
            index: 0,
            children: atoms.into_iter().map(XyzAtom::from_base).collect(),
        }
    }

    /// Faithful factory: name `"molecule"`, index `0`, children kept as-is.
    fn from_children(atoms: Vec<XyzAtom>) -> Self {
        XyzMolecule {
            name: "molecule".to_string(),
            index: 0,
            children: atoms,
        }
    }
}

/// A collection of [`XyzMolecule`]s (Python `XyzSubstructure`).
#[derive(Debug, Clone)]
pub struct XyzSubstructure {
    pub molecules: Vec<XyzMolecule>,
    pub name: String,
}

impl XyzSubstructure {
    /// Construct from molecules + name.
    pub fn new(molecules: Vec<XyzMolecule>, name: impl Into<String>) -> Self {
        Self {
            molecules,
            name: name.into(),
        }
    }

    /// Build from a generic [`Substructure`] (Python `from_Substructure`): each
    /// molecule's atoms are copied into fresh `XyzAtom`s (charge dropped), the
    /// molecule name/index preserved, and the substructure name set to `""`.
    pub fn from_substructure(sub: &Substructure<XyzMolecule>) -> XyzSubstructure {
        let molecules = sub
            .molecules
            .iter()
            .map(|m| XyzMolecule {
                name: m.name.clone(),
                index: m.index,
                children: m
                    .children
                    .iter()
                    .map(|a| XyzAtom::new(a.symbol(), a.index(), a.coordinate()))
                    .collect(),
            })
            .collect();
        XyzSubstructure {
            molecules,
            name: String::new(),
        }
    }

    /// Total atom count across all molecules.
    fn total_atoms(&self) -> usize {
        self.molecules.iter().map(|m| m.children.len()).sum()
    }

    /// All atoms of all molecules as one XYZ-style document (the string content
    /// Python's `extract_xyz` writes): total-count line, a **blank** line (NOT the
    /// name — matching Python), then `symbol x y z` (via [`fmt6`]) per atom — each
    /// terminated by `\n` (trailing newline present).
    pub fn extract_xyz_string(&self) -> String {
        let mut out = String::new();
        out.push_str(&self.total_atoms().to_string());
        out.push('\n');
        out.push('\n');
        for m in &self.molecules {
            for a in &m.children {
                out.push_str(&atom_line_fmt6(a));
                out.push('\n');
            }
        }
        out
    }

    /// Write the [`extract_xyz_string`](Self::extract_xyz_string) document to `path`
    /// (Python `extract_xyz(filename)`).
    pub fn extract_xyz(&self, path: impl AsRef<Path>) -> Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(path)?;
        f.write_all(self.extract_xyz_string().as_bytes())?;
        Ok(())
    }

    /// Gaussian `.gjf` body for the whole substructure as a string (Python
    /// `XyzSubstructure.generate_gaussian_input`, returned rather than written).
    /// Molecule names are reassigned to `"1".."n"`; in `fragment` mode each atom
    /// carries a `(Fragment=<i>)` tag and coordinates are written with
    /// [`py_float_str`] (divergence **F5**). `param` defaults to
    /// [`GAUSSIAN_PARAM_DEFAULT`] with `{name}` filled with `self.name`.
    pub fn generate_gaussian_text(&self, param: Option<&str>, fragment: bool) -> String {
        let default = GAUSSIAN_PARAM_DEFAULT.replace("{name}", &self.name);
        let param = param.unwrap_or(&default);
        let n = self.molecules.len();
        let mut out = String::new();
        out.push_str(param);
        out.push('\n');
        out.push_str(&self.name);
        out.push('\n');
        out.push('\n');

        if fragment {
            // charge/spin line: "0 1 " repeated (n+1) times, then "1 0\n".
            out.push_str(&"0 1 ".repeat(n + 1));
            out.push_str("1 0\n");
            for (i, m) in self.molecules.iter().enumerate() {
                let frag = (i + 1).to_string();
                for a in &m.children {
                    let c = a.coordinate();
                    out.push_str(a.symbol());
                    out.push_str("(Fragment=");
                    out.push_str(&frag);
                    out.push_str(") ");
                    out.push_str(&py_float_str(c.x));
                    out.push(' ');
                    out.push_str(&py_float_str(c.y));
                    out.push(' ');
                    out.push_str(&py_float_str(c.z));
                    out.push('\n');
                }
            }
        } else {
            out.push_str("0 1\n");
            for m in &self.molecules {
                for a in &m.children {
                    out.push_str(&atom_line_fmt6(a));
                    out.push('\n');
                }
            }
        }
        out.push('\n');
        out.push('\n');
        out
    }

    /// Write a substructure Gaussian input file to `dir + name + ".gjf"`. `param`
    /// defaults to [`GAUSSIAN_PARAM_DEFAULT`] with `{name}` filled.
    pub fn generate_gaussian_input(
        &self,
        dir: &str,
        param: Option<&str>,
        fragment: bool,
    ) -> Result<()> {
        use std::io::Write;
        let text = self.generate_gaussian_text(param, fragment);
        let path = format!("{dir}{}.gjf", self.name);
        let mut f = std::fs::File::create(path)?;
        f.write_all(text.as_bytes())?;
        Ok(())
    }
}

impl Transform for XyzSubstructure {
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

// ---- small helpers ---------------------------------------------------------

/// `symbol x y z` with each coordinate formatted via [`fmt6`] (Python
/// `atom.symbol + " " + " ".join(format_float(c) ...)`).
fn atom_line_fmt6<A: Atom>(a: &A) -> String {
    let c = a.coordinate();
    format!("{} {} {} {}", a.symbol(), fmt6(c.x), fmt6(c.y), fmt6(c.z))
}

fn parse_xyz_f64(s: &str) -> Result<f64> {
    s.parse::<f64>()
        .map_err(|_| Error::ParseXyz(format!("bad coordinate: {s:?}")))
}

fn parse_mol2_f64(s: &str) -> Result<f64> {
    s.parse::<f64>()
        .map_err(|_| Error::ParseMol2(format!("bad coordinate: {s:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mole::molecule::Substructure;
    use std::fs;

    fn golden(name: &str) -> String {
        let path = format!("{}/tests/golden/{}", env!("CARGO_MANIFEST_DIR"), name);
        fs::read_to_string(path).expect("read golden")
    }

    fn fixture(name: &str) -> String {
        format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)
    }

    fn tmp_path(name: &str) -> String {
        let mut p = std::env::temp_dir();
        let unique = format!(
            "xyz_test_{}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            name
        );
        p.push(unique);
        p.to_string_lossy().into_owned()
    }

    // 1. Parse the XYZ fixture.
    #[test]
    fn parse_xyz_fixture() {
        let m = XyzMolecule::from_xyz_file(fixture("test_molecule.xyz")).unwrap();
        assert_eq!(m.name, "test molecule");
        assert_eq!(m.children.len(), 2);
        assert_eq!(m.children[0].symbol(), "C");
        assert_eq!(m.children[0].coordinate(), Coordinate::new(1.0, 2.0, 3.0));
        assert_eq!(m.children[1].symbol(), "H");
        assert_eq!(m.children[1].coordinate(), Coordinate::new(4.0, 5.0, 6.0));
        // index hard-coded to 0 for every atom, charge dropped.
        assert!(
            m.children
                .iter()
                .all(|a| a.index() == 0 && a.charge.is_none())
        );
    }

    // 2. to_xyz_string is byte-exact with the golden (no trailing newline).
    #[test]
    fn to_xyz_string_matches_golden() {
        let m = XyzMolecule::from_xyz_file(fixture("test_molecule.xyz")).unwrap();
        assert_eq!(m.to_xyz_string(), golden("test_molecule.savexyz.txt"));
    }

    // 3. save_xyz writes a file that ends in a trailing newline.
    #[test]
    fn save_xyz_has_trailing_newline() {
        let m = XyzMolecule::from_xyz_file(fixture("test_molecule.xyz")).unwrap();
        let path = tmp_path("save.xyz");
        m.save_xyz(Some(&path)).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).ok();
        assert!(text.ends_with('\n'), "save_xyz must end with a newline");
        // Body equals to_xyz_string + exactly one trailing newline.
        assert_eq!(text, format!("{}\n", m.to_xyz_string()));
    }

    // 4. MOL2 parse: symbols digit-stripped, index from col0, coords from cols[2..5].
    #[test]
    fn parse_mol2_fixture() {
        let m = XyzMolecule::from_mol2_file(fixture("xyz_sample.mol2")).unwrap();
        // name = basename up to first '.'
        assert_eq!(m.name, "xyz_sample");
        assert_eq!(m.children.len(), 3);
        // Oracle values (verified with the Python from_mol2_file):
        let expect = [
            ("C", 1_i64, Coordinate::new(-7.1834, 9.1696, -1.7595)),
            ("H", 2, Coordinate::new(1.0, 2.0, 3.0)),
            ("O", 3, Coordinate::new(0.5, -0.5, 0.25)),
        ];
        for (a, (sym, idx, coord)) in m.children.iter().zip(expect.iter()) {
            assert_eq!(a.symbol(), *sym);
            assert_eq!(a.index(), *idx);
            assert_eq!(a.coordinate(), *coord);
        }
    }

    // 4b. MOL2 blank-line guard: a blank line inside the ATOM block terminates it
    //     (Python would IndexError-crash here).
    #[test]
    fn mol2_blank_line_guard() {
        let doc = "\
@<TRIPOS>ATOM
      1 C1   1.0 2.0 3.0 C.ar 1 **** 0.0

      2 H1   4.0 5.0 6.0 H 1 **** 0.0
@<TRIPOS>BOND
";
        let m = XyzMolecule::from_mol2_str(doc, "guarded").unwrap();
        assert_eq!(m.children.len(), 1, "block terminates at the blank line");
        assert_eq!(m.children[0].symbol(), "C");
        assert_eq!(m.children[0].coordinate(), Coordinate::new(1.0, 2.0, 3.0));
    }

    // 5. Gaussian text (molecule) matches the Python-generated golden, and the file
    //    writer (`generate_gaussian_input`) writes exactly that text to `dir+name.gjf`.
    #[test]
    fn gaussian_molecule_matches_golden() {
        let m = XyzMolecule::from_xyz_file(fixture("test_molecule.xyz")).unwrap();
        let text = m.generate_gaussian_text(None);
        assert_eq!(text, golden("xyz_gaussian.gjf"));

        let dir = tmp_path("gjf_dir");
        fs::create_dir_all(&dir).unwrap();
        let dir_with_sep = format!("{dir}/");
        m.generate_gaussian_input(&dir_with_sep, None).unwrap();
        let produced = fs::read_to_string(format!("{dir_with_sep}{}.gjf", m.name)).unwrap();
        fs::remove_dir_all(&dir).ok();
        assert_eq!(produced, text);
    }

    // 5b. Gaussian input (substructure, fragment + non-fragment) matches goldens.
    #[test]
    fn gaussian_substructure_matches_golden() {
        let mol1 = XyzMolecule::new(
            "one",
            0,
            vec![XyzAtom::new("C", 1, Coordinate::new(1.0, 2.0, 3.0))],
        );
        let mol2 = XyzMolecule::new(
            "two",
            0,
            vec![
                XyzAtom::new("H", 2, Coordinate::new(4.0, 5.0, 6.0)),
                XyzAtom::new("O", 3, Coordinate::new(-0.5, 0.25, 7.125)),
            ],
        );

        // fragment = true
        let sub = XyzSubstructure::new(vec![mol1.clone(), mol2.clone()], "frag");
        let frag_text = sub.generate_gaussian_text(None, true);
        assert_eq!(frag_text, golden("xyz_gaussian_fragment.gjf"));
        let dir = tmp_path("gjf_frag");
        fs::create_dir_all(&dir).unwrap();
        let dws = format!("{dir}/");
        sub.generate_gaussian_input(&dws, None, true).unwrap();
        let produced = fs::read_to_string(format!("{dws}{}.gjf", sub.name)).unwrap();
        fs::remove_dir_all(&dir).ok();
        assert_eq!(produced, frag_text);

        // fragment = false
        let sub2 = XyzSubstructure::new(vec![mol1, mol2], "nofrag");
        let nofrag_text = sub2.generate_gaussian_text(None, false);
        assert_eq!(nofrag_text, golden("xyz_gaussian_nofrag.gjf"));
        let dir2 = tmp_path("gjf_nofrag");
        fs::create_dir_all(&dir2).unwrap();
        let dws2 = format!("{dir2}/");
        sub2.generate_gaussian_input(&dws2, None, false).unwrap();
        let produced2 = fs::read_to_string(format!("{dws2}{}.gjf", sub2.name)).unwrap();
        fs::remove_dir_all(&dir2).ok();
        assert_eq!(produced2, nofrag_text);
    }

    // 5c. extract_xyz matches the Python golden (blank 2nd line, trailing newline).
    #[test]
    fn extract_xyz_matches_golden() {
        let mol1 = XyzMolecule::new(
            "one",
            0,
            vec![XyzAtom::new("C", 1, Coordinate::new(1.0, 2.0, 3.0))],
        );
        let mol2 = XyzMolecule::new(
            "two",
            0,
            vec![
                XyzAtom::new("H", 2, Coordinate::new(4.0, 5.0, 6.0)),
                XyzAtom::new("O", 3, Coordinate::new(-0.5, 0.25, 7.125)),
            ],
        );
        let sub = XyzSubstructure::new(vec![mol1, mol2], "ex");
        assert_eq!(sub.extract_xyz_string(), golden("xyz_extract.txt"));

        // The file writer emits exactly the same bytes.
        let path = tmp_path("extract.xyz");
        sub.extract_xyz(&path).unwrap();
        let written = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).ok();
        assert_eq!(written, sub.extract_xyz_string());
    }

    // 6. translate-then-rotate is reversible to ~1e-9.
    #[test]
    fn transform_round_trip() {
        let mut m = XyzMolecule::from_xyz_file(fixture("test_molecule.xyz")).unwrap();
        let orig: Vec<Coordinate> = m.children.iter().map(|a| a.coordinate()).collect();

        let v = Coordinate::new(1.5, -2.3, 0.7);
        let angle = 0.9_f64;
        let r = Rotation::from_euler_z(angle);

        // forward: x -> R(x + v)
        m.translate(&v);
        m.rotate(&r);
        // inverse: apply R^-1 then subtract v
        m.rotate(&Rotation::from_euler_z(-angle));
        m.translate(&(-v));

        for (a, o) in m.children.iter().zip(orig.iter()) {
            let d = a.coordinate() - o;
            assert!(d.norm() < 1e-9, "round-trip drift {} too large", d.norm());
        }
    }

    // Extra: make() drops charge / index erases to base; from_children preserves.
    #[test]
    fn make_and_from_children_semantics() {
        let bases = vec![
            AtomBase::new("C", 7, Coordinate::new(0.0, 0.0, 0.0)),
            AtomBase::new("N", 9, Coordinate::new(1.0, 1.0, 1.0)),
        ];
        let m = XyzMolecule::make(bases);
        assert_eq!(m.name, "molecule");
        assert_eq!(m.index, 0);
        assert_eq!(m.children.len(), 2);
        assert!(m.children.iter().all(|a| a.charge.is_none()));
        assert_eq!(m.children[0].index(), 7); // index preserved from base

        let atoms = vec![XyzAtom {
            base: AtomBase::new("C", 3, Coordinate::new(0.0, 0.0, 0.0)),
            charge: Some(-0.5),
        }];
        let m2 = XyzMolecule::from_children(atoms);
        assert_eq!(m2.name, "molecule");
        assert_eq!(m2.children[0].charge, Some(-0.5)); // charge preserved
    }

    // Extra: get_child positional + out-of-range error.
    #[test]
    fn get_child_positional_and_oob() {
        let m = XyzMolecule::from_xyz_file(fixture("test_molecule.xyz")).unwrap();
        assert_eq!(m.get_child(1).unwrap().symbol(), "H");
        assert!(matches!(m.get_child(5), Err(Error::IndexOutOfRange(5))));
    }

    // Extra: from_substructure copies molecules, drops charge, names substructure "".
    #[test]
    fn from_substructure_copies() {
        let mol = XyzMolecule::new(
            "m",
            4,
            vec![XyzAtom {
                base: AtomBase::new("C", 2, Coordinate::new(1.0, 2.0, 3.0)),
                charge: Some(0.3),
            }],
        );
        let sub = Substructure::with_name(vec![mol], "orig");
        let xsub = XyzSubstructure::from_substructure(&sub);
        assert_eq!(xsub.name, "");
        assert_eq!(xsub.molecules.len(), 1);
        assert_eq!(xsub.molecules[0].name, "m");
        assert_eq!(xsub.molecules[0].index, 4);
        assert_eq!(xsub.molecules[0].children[0].index(), 2);
        assert!(xsub.molecules[0].children[0].charge.is_none()); // charge dropped
    }

    // Extra: inner_center is the coordinate mean.
    #[test]
    fn inner_center_mean() {
        let m = XyzMolecule::from_xyz_file(fixture("test_molecule.xyz")).unwrap();
        let c = m.inner_center();
        assert_eq!(c, Coordinate::new(2.5, 3.5, 4.5));
    }
}
