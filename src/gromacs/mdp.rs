//! Port of `mylibs/src/gromacs/mdp.py` — parse, modify, and export GROMACS MDP
//! (Molecular Dynamics Parameters) files, plus the default parameter sets.
//!
//! Byte-for-byte oracle notes:
//! - `MDParameters` keeps **insertion order** (Python `dict`): `add_or_update`
//!   updates an existing key in place, otherwise appends; `export` iterates in
//!   that order. We back it with a `Vec<(String, MdpValue)>`.
//! - `export` left-justifies each key to the longest key width, then `" = "`,
//!   then `str(value)`. Rust `{:<width$}` and Python `str.ljust` are identical
//!   for the ASCII keys used here.
//! - The trickiest fidelity point is `str(value)`. Python stores `str|int|float`
//!   and pydantic does **not** coerce dataclass defaults, so a field annotated
//!   `float` may hold an `int` at runtime: `EM(emtol=300)` →`emtol = 300`,
//!   while `AWH()` (whose default is literally `300.0`) → `ref_t = 300.0`. We
//!   preserve that int/float identity with [`MdpValue`] / [`PyNum`].

use crate::mole::format::py_float_str;

/// A GROMACS MDP value, mirroring Python's `str | int | float`.
///
/// `render` reproduces Python `str(value)`: ints print decimal, floats go
/// through [`py_float_str`] (CPython `str(float)`), strings pass through.
#[derive(Debug, Clone, PartialEq)]
pub enum MdpValue {
    Str(String),
    Int(i64),
    Float(f64),
}

impl MdpValue {
    /// Python `str(value)`.
    pub fn render(&self) -> String {
        match self {
            MdpValue::Str(s) => s.clone(),
            MdpValue::Int(i) => i.to_string(),
            MdpValue::Float(f) => py_float_str(*f),
        }
    }
}

impl From<&str> for MdpValue {
    fn from(s: &str) -> Self {
        MdpValue::Str(s.to_string())
    }
}
impl From<String> for MdpValue {
    fn from(s: String) -> Self {
        MdpValue::Str(s)
    }
}
impl From<i64> for MdpValue {
    fn from(i: i64) -> Self {
        MdpValue::Int(i)
    }
}
impl From<f64> for MdpValue {
    fn from(f: f64) -> Self {
        MdpValue::Float(f)
    }
}
impl From<PyNum> for MdpValue {
    fn from(n: PyNum) -> Self {
        match n {
            PyNum::Int(i) => MdpValue::Int(i),
            PyNum::Float(f) => MdpValue::Float(f),
        }
    }
}

/// A Python numeric whose int-vs-float identity survives for `str()` rendering.
///
/// Used by calculation structs for fields Python annotates `float` but whose
/// *default literal* (and hence runtime type, since pydantic does not coerce
/// defaults) decides the rendering — e.g. `emtol`, `temperature`. Construct
/// from `i64` or `f64`: `PyNum::from(300)` → `"300"`, `PyNum::from(300.0)` →
/// `"300.0"`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PyNum {
    Int(i64),
    Float(f64),
}

impl PyNum {
    /// Python `str(value)`.
    pub fn render(self) -> String {
        match self {
            PyNum::Int(i) => i.to_string(),
            PyNum::Float(f) => py_float_str(f),
        }
    }
}

impl From<i64> for PyNum {
    fn from(i: i64) -> Self {
        PyNum::Int(i)
    }
}
impl From<f64> for PyNum {
    fn from(f: f64) -> Self {
        PyNum::Float(f)
    }
}

/// GROMACS MDP parameter set — an insertion-ordered key/value map.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MDParameters {
    data: Vec<(String, MdpValue)>,
}

impl MDParameters {
    /// Empty parameter set (Python `MDParameters()`).
    pub fn new() -> Self {
        Self { data: Vec::new() }
    }

    /// Build from one of the default `&[(key, value)]` tables (all-string
    /// values), e.g. [`EM_MDP`]. Equivalent to `MDParameters(EM_MDP)` with the
    /// deep-copy that Python performs (we own fresh `String`s anyway).
    pub fn from_defaults(pairs: &[(&str, &str)]) -> Self {
        Self {
            data: pairs
                .iter()
                .map(|(k, v)| (k.to_string(), MdpValue::Str(v.to_string())))
                .collect(),
        }
    }

    /// Python `MDParameters.from_text`: parse MDP text. Blank lines and lines
    /// beginning with `;` are skipped; every other line splits on the first
    /// `=`, stripping key and value (inline `;` comments stay in the value, as
    /// in Python).
    pub fn from_text(text: &str) -> crate::gromacs::error::Result<Self> {
        let mut mdp = Self::new();
        for raw in text.split('\n') {
            let line = raw.trim();
            if line.is_empty() || line.starts_with(';') {
                continue;
            }
            let (key, value) = line
                .split_once('=')
                .ok_or_else(|| crate::gromacs::error::Error::ParseMdp(line.to_string()))?;
            // Last write wins, preserving Python dict semantics (here just a set).
            mdp.set(
                key.trim().to_string(),
                MdpValue::Str(value.trim().to_string()),
            );
        }
        Ok(mdp)
    }

    /// Python `MDParameters.from_file`.
    pub fn from_file<P: AsRef<std::path::Path>>(path: P) -> crate::gromacs::error::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_text(&text)
    }

    /// Internal: set without returning `&mut Self` (insertion-order preserving).
    fn set(&mut self, key: String, value: MdpValue) {
        if let Some(slot) = self.data.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = value;
        } else {
            self.data.push((key, value));
        }
    }

    /// Python `check`: is `key` present?
    pub fn check(&self, key: &str) -> bool {
        self.data.iter().any(|(k, _)| k == key)
    }

    /// Python `add_or_update`: insert or update in place; returns `&mut Self`
    /// so calls chain (`m.add_or_update(..).add_or_update(..)`).
    pub fn add_or_update(
        &mut self,
        key: impl Into<String>,
        value: impl Into<MdpValue>,
    ) -> &mut Self {
        self.set(key.into(), value.into());
        self
    }

    /// Python `remove`: drop `key` if present; returns `&mut Self` for chaining.
    pub fn remove(&mut self, key: &str) -> &mut Self {
        self.data.retain(|(k, _)| k != key);
        self
    }

    /// Python `get`: the value for `key`, or `None`.
    pub fn get(&self, key: &str) -> Option<&MdpValue> {
        self.data.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Python `export`: `key.ljust(max_key_len) + " = " + str(value)` per entry,
    /// joined by `\n` (no trailing newline).
    pub fn export(&self) -> String {
        let max_len = self.data.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
        self.data
            .iter()
            .map(|(k, v)| format!("{:<width$} = {}", k, v.render(), width = max_len))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Python `__str__`: the `export` body wrapped in preview comment lines.
    pub fn preview(&self) -> String {
        format!(
            "; GROMACS MDP parameters file preview\n{}\n; End of MDP parameters file preview",
            self.export()
        )
    }
}

impl std::fmt::Display for MDParameters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.preview())
    }
}

// ----------------------------------------------------------------------------
// Default parameter tables — transcribed verbatim (key order matters) from
// mylibs/src/gromacs/mdp.py. Placeholder values such as `"nsteps"` are
// overwritten by the calculation classes via `add_or_update`.
// ----------------------------------------------------------------------------

/// Energy-minimisation defaults (`mdp.EM_MDP`).
pub const EM_MDP: &[(&str, &str)] = &[
    ("integrator", "steep"),
    ("nsteps", "100000000"),
    ("emtol", "100"),
    ("emstep", "0.1"),
    ("ns_type", "grid"),
    ("rlist", "1"),
    ("rcoulomb", "1"),
    ("rvdw", "1"),
    ("pbc", "xyz"),
];

/// NPT with v-rescale thermostat + c-rescale barostat (`mdp.V_RESCALE_C_RESCALE_MDP`).
pub const V_RESCALE_C_RESCALE_MDP: &[(&str, &str)] = &[
    ("integrator", "md"),
    ("dt", "0.002"),
    ("nsteps", "nsteps"),
    ("nstxout", "nstxout"),
    ("nstvout", "nstvout"),
    ("nstfout", "nstfout"),
    ("nstenergy", "nstenergy"),
    ("cutoff-scheme", "verlet"),
    ("constraints", "h-bonds"),
    ("constraint_algorithm", "LINCS"),
    ("nstlist", "10"),
    ("ns_type", "grid"),
    ("tcoupl", "v-rescale"),
    ("tc_grps", "system"),
    ("tau_t", "0.2"),
    ("ref_t", "ref_t"),
    ("rlist", "1.4"),
    ("coulombtype", "PME"),
    ("rcoulomb", "1.4"),
    ("fourierspacing", "0.30"),
    ("pme_order", "4"),
    ("vdwtype", "Cut-off"),
    ("rvdw", "1.4"),
    ("Pcoupl", "c-rescale"),
    ("tau_p", "2.0"),
    ("ref_p", "1"),
    ("compressibility", "4.5e-05"),
    ("gen_vel", "gen_vel"),
    ("gen_temp", "gen_temp"),
    ("pbc", "xyz"),
];

/// NVT with v-rescale thermostat, no barostat (`mdp.V_RESCALE_ONLY_NVT_MDP`).
pub const V_RESCALE_ONLY_NVT_MDP: &[(&str, &str)] = &[
    ("integrator", "md"),
    ("dt", "0.002"),
    ("nsteps", "nsteps"),
    ("nstxout", "nstxout"),
    ("nstvout", "nstvout"),
    ("nstfout", "nstfout"),
    ("nstenergy", "nstenergy"),
    ("cutoff-scheme", "verlet"),
    ("constraints", "h-bonds"),
    ("constraint_algorithm", "LINCS"),
    ("nstlist", "10"),
    ("ns_type", "grid"),
    ("tcoupl", "v-rescale"),
    ("tc_grps", "system"),
    ("tau_t", "0.2"),
    ("ref_t", "ref_t"),
    ("rlist", "1.4"),
    ("coulombtype", "PME"),
    ("rcoulomb", "1.4"),
    ("fourierspacing", "0.30"),
    ("pme_order", "4"),
    ("vdwtype", "Cut-off"),
    ("rvdw", "1.4"),
    ("Pcoupl", "no"),
    ("gen_vel", "gen_vel"),
    ("gen_temp", "gen_temp"),
    ("pbc", "xyz"),
];

/// NPT with Nose-Hoover thermostat + Parrinello-Rahman barostat
/// (`mdp.NOSE_HOOVER_PARINELLO_RAHMAN_MDP`).
pub const NOSE_HOOVER_PARINELLO_RAHMAN_MDP: &[(&str, &str)] = &[
    ("integrator", "md"),
    ("dt", "0.002"),
    ("nsteps", "10000"),
    ("nstxout", "5000"),
    ("nstvout", "1000"),
    ("nstfout", "1000"),
    ("nstenergy", "1000"),
    ("cutoff-scheme", "verlet"),
    ("continuation", "yes"),
    ("constraints", "h-bonds"),
    ("constraint_algorithm", "LINCS"),
    ("nstlist", "10"),
    ("ns_type", "grid"),
    ("tcoupl", "nose-hoover"),
    ("tc_grps", "system"),
    ("tau_t", "1"),
    ("ref_t", "300"),
    ("rlist", "1.4"),
    ("coulombtype", "PME"),
    ("rcoulomb", "1.4"),
    ("fourierspacing", "0.30"),
    ("pme_order", "4"),
    ("vdwtype", "Cut-off"),
    ("rvdw", "1.4"),
    ("Pcoupl", "Parrinello-Rahman"),
    ("tau_p", "5.0"),
    ("ref_p", "1"),
    ("compressibility", "2.0e-05"),
    ("gen_vel", "no"),
    ("pbc", "xyz"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn golden(rel: &str) -> String {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden/gromacs")
            .join(rel);
        std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
    }

    #[test]
    fn value_rendering_matches_python_str() {
        assert_eq!(MdpValue::Int(300).render(), "300");
        assert_eq!(MdpValue::Float(300.0).render(), "300.0");
        assert_eq!(MdpValue::Float(0.5).render(), "0.5");
        assert_eq!(MdpValue::Str("v-rescale".into()).render(), "v-rescale");
        assert_eq!(PyNum::from(300).render(), "300");
        assert_eq!(PyNum::from(300.0).render(), "300.0");
    }

    #[test]
    fn add_or_update_preserves_position() {
        let mut m = MDParameters::from_defaults(EM_MDP);
        m.add_or_update("nsteps", 3000i64); // existing key, keep position
        m.add_or_update("newkey", "v"); // appended
        let exported = m.export();
        let lines: Vec<&str> = exported.lines().collect();
        assert!(lines[1].starts_with("nsteps"));
        // EM_MDP's longest key is `integrator` (10), so keys pad to width 10.
        assert_eq!(lines[1], format!("{:<width$} = 3000", "nsteps", width = 10));
        assert!(lines.last().unwrap().starts_with("newkey"));
    }

    #[test]
    fn export_em_modified_matches_oracle() {
        // mirrors gen_golden.py: EM_MDP, set nsteps/emtol, remove pbc.
        let mut m = MDParameters::from_defaults(EM_MDP);
        m.add_or_update("nsteps", 3000i64)
            .add_or_update("emtol", 300i64)
            .remove("pbc");
        assert_eq!(m.export(), golden("mdp_em_modified.txt"));
    }

    #[test]
    fn vrcr_file_roundtrip_matches_oracle() {
        let m = MDParameters::from_text(crate::gromacs::assets::default_file_content(
            "v_rescale_c_rescale.mdp",
        ))
        .expect("parse v_rescale_c_rescale.mdp");
        assert_eq!(m.export(), golden("mdp_vrcr_roundtrip.txt"));
    }

    #[test]
    fn get_and_check() {
        let m = MDParameters::from_defaults(V_RESCALE_C_RESCALE_MDP);
        assert!(m.check("ref_p"));
        assert_eq!(m.get("ref_p"), Some(&MdpValue::Str("1".into())));
        assert!(!m.check("nonexistent"));
        assert_eq!(m.get("nonexistent"), None);
    }
}
