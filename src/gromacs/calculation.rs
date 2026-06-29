//! Port of `mylibs/src/gromacs/calculation.py` — the `Calculation` types
//! (`EM`, `MD`, `AWH`, `BarMethod`, the solvation variants, `FileControl`) plus
//! the `launch` pipeline orchestrator and the run-file helpers.
//!
//! Byte-for-byte oracle notes / deliberate divergences:
//! - **Silence.** Every Python `print(...)` / `warnings.warn(...)` is dropped: a
//!   library stays quiet. The `check()` methods (which only printed) instead
//!   *return* the computed molecule count, which is testable and useful.
//! - **int/float rendering** follows the same pydantic rule documented in
//!   [`crate::gromacs::mdp`]: fields Python annotates `float` but whose default
//!   *literal* is an int render as ints ([`PyNum::Int`]); a user-provided value
//!   is coerced to float ([`PyNum::Float`]) — see the `with_temperature` /
//!   `with_emtol` setters. `additional_mdp_parameters` is an ordered
//!   `Vec<(String, MdpValue)>`; for MD/BarMethod (`dict[str, str|float]`) an int
//!   value is coerced to float, for AWH (`dict[str, str|int|float]`) it is left
//!   as-is.
//! - **`launch`** skips the interactive `input("Type 'yes' ...")` confirmation of
//!   the `full_overwrite` path (a library must not block on stdin).
//! - **`generate` is infallible** (always returns a file map, as in Python).
//!   Validation (`ValueError`) is surfaced through `new(...)/validate()` instead.
//!   The `MDType::Berendsen` arm is `NotImplementedError` in Python → `panic!`
//!   here; never hit by goldens. AWH's `settingfile_abs_path` read error
//!   likewise panics (not exercised by goldens).
//! - **Out of scope:** `save_json` / `load_json` / `CalculationJSONEncoder` /
//!   `CALCULATION_REGISTRY` rely on Python `dataclasses.asdict` /
//!   class-introspection and have no golden — not ported.

use std::collections::HashSet;
use std::path::Path;

use crate::gromacs::assets::default_file_content;
use crate::gromacs::error::{Error, Result};
use crate::gromacs::mdp::{self, MDParameters, MdpValue, PyNum};
use crate::mole::format::py_float_str;

/// `'echo "this is a dummy file for automation"'` — Solvation / RuntimeSolvation
/// / FileControl `grommp.sh` (double quotes inside).
const DUMMY_DOUBLE: &str = "echo \"this is a dummy file for automation\"";
/// `"echo 'this is a dummy file for automation'"` — SolvationScp216 / SolvationMch
/// `grommp.sh` (single quotes inside).
const DUMMY_SINGLE: &str = "echo 'this is a dummy file for automation'";

/// Module-level `_gmx_alias`, transcribed verbatim. Note the leading newline and
/// the three trailing newlines (`...support\n\n\n`).
const GMX_ALIAS: &str = "
# for supporting all gmx (gmx_d, gmx_mpi, gmx) commands
# Enable alias expansion
shopt -s expand_aliases
if command -v gmx_d &> /dev/null
then
    alias inner_gmx=gmx_d
elif command -v gmx_mpi &> /dev/null
then
    alias inner_gmx=gmx_mpi
elif command -v gmx &> /dev/null
then
    alias inner_gmx=gmx
else
    echo \"No gromacs installation found.\"
    exit 1
fi
# end of alias support


";

/// Abstract `Calculation`: a named bundle of generated files.
///
/// `generate` returns `(filename, content)` pairs in the **same order** as the
/// Python dict literal (the goldens' `_manifest.txt` is the order authority).
pub trait Calculation {
    fn name(&self) -> &str;
    fn generate(&self) -> Vec<(String, String)>;
}

// ----------------------------------------------------------------------------
// Small shared helpers (mirror the inline Python expressions).
// ----------------------------------------------------------------------------

/// `default_file_content("grommp.sh").format(options=options_txt)`.
fn grommp_sh(options_txt: &str) -> String {
    default_file_content("grommp.sh").replace("{options}", options_txt)
}

/// `" ".join(["-D" + d for d in defines])`.
fn define_line(defines: &[String]) -> String {
    defines
        .iter()
        .map(|d| format!("-D{d}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `" ".join(str(v) for v in lambdas)` — each `v` via Python `str(float)`.
fn lambda_join(lambdas: &[f64]) -> String {
    lambdas
        .iter()
        .map(|v| py_float_str(*v))
        .collect::<Vec<_>>()
        .join(" ")
}

/// MD / BarMethod `additional_mdp_parameters` are `dict[str, str|float]`, so an
/// int value is pydantic-coerced to float before `str(value)`.
fn coerce_md_additional(v: &MdpValue) -> MdpValue {
    match v {
        MdpValue::Int(i) => MdpValue::Float(*i as f64),
        other => other.clone(),
    }
}

/// Python `value < 0` for a runtime `int|float`.
fn pynum_is_negative(n: PyNum) -> bool {
    match n {
        PyNum::Int(i) => i < 0,
        PyNum::Float(f) => f < 0.0,
    }
}

// ----------------------------------------------------------------------------
// EM — energy minimisation
// ----------------------------------------------------------------------------

/// Energy-minimisation calculation (`EM`).
#[derive(Debug, Clone, PartialEq)]
pub struct EM {
    pub nsteps: i64,
    /// Python `float = 300`: int default, float when user-set (see [`EM::with_emtol`]).
    pub emtol: PyNum,
    pub calculation_name: String,
    pub defines: Vec<String>,
    pub maxwarn: i64,
    pub use_restraint: bool,
}

impl Default for EM {
    fn default() -> Self {
        Self {
            nsteps: 3000,
            emtol: PyNum::Int(300),
            calculation_name: "em".to_string(),
            defines: Vec::new(),
            maxwarn: 0,
            use_restraint: false,
        }
    }
}

impl EM {
    /// Set `emtol`, coercing to float as pydantic does for a provided value.
    pub fn with_emtol(mut self, emtol: f64) -> Self {
        self.emtol = PyNum::Float(emtol);
        self
    }
}

impl Calculation for EM {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let mut options_txt = format!(" -maxwarn {}", self.maxwarn);
        if self.use_restraint {
            options_txt.push_str(" -r input.gro");
        }

        let mut m = MDParameters::from_defaults(mdp::EM_MDP);
        m.add_or_update("nsteps", self.nsteps)
            .add_or_update("emtol", self.emtol);
        if !self.defines.is_empty() {
            m.add_or_update("define", define_line(&self.defines));
        }

        vec![
            ("setting.mdp".to_string(), m.export()),
            ("grommp.sh".to_string(), grommp_sh(&options_txt)),
            (
                "mdrun.sh".to_string(),
                default_file_content("mdrun.sh").to_string(),
            ),
            (
                "ovito.sh".to_string(),
                default_file_content("em_ovito.sh").to_string(),
            ),
        ]
    }
}

// ----------------------------------------------------------------------------
// MD — molecular dynamics
// ----------------------------------------------------------------------------

/// The MD thermostat/barostat preset selecting the base MDP table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MDType {
    VRescaleCRescale,
    VRescaleOnlyNvt,
    NoseHooverParinelloRahman,
    Berendsen,
}

/// Molecular-dynamics calculation (`MD`).
#[derive(Debug, Clone, PartialEq)]
pub struct MD {
    pub md_type: MDType,
    pub calculation_name: String,
    pub nsteps: i64,
    pub nstout: i64,
    pub gen_vel: String,
    /// Python `float = 300`: int default, float when user-set (see [`MD::with_temperature`]).
    pub temperature: PyNum,
    pub defines: Vec<String>,
    pub maxwarn: i64,
    pub use_restraint: bool,
    pub use_semiisotropic: bool,
    pub additional_mdp_parameters: Vec<(String, MdpValue)>,
}

impl MD {
    /// `MD(type=..., calculation_name=...)` with the Python defaults.
    pub fn new(md_type: MDType, calculation_name: impl Into<String>) -> Self {
        Self {
            md_type,
            calculation_name: calculation_name.into(),
            nsteps: 10000,
            nstout: 1000,
            gen_vel: "yes".to_string(),
            temperature: PyNum::Int(300),
            defines: Vec::new(),
            maxwarn: 0,
            use_restraint: false,
            use_semiisotropic: false,
            additional_mdp_parameters: Vec::new(),
        }
    }

    /// Set `temperature`, coercing to float as pydantic does for a provided value.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = PyNum::Float(temperature);
        self
    }

    /// Python `__post_init__` validation (`gen_vel ∈ {yes,no}`, `temperature ≥ 0`).
    pub fn validate(&self) -> Result<()> {
        if self.gen_vel != "yes" && self.gen_vel != "no" {
            return Err(Error::Validation("Invalid gen_vel value".to_string()));
        }
        if pynum_is_negative(self.temperature) {
            return Err(Error::Validation("Invalid temperature value".to_string()));
        }
        Ok(())
    }

    /// Common body for the three implemented MDTypes; `allow_semiiso` gates the
    /// semiisotropic block (NVT only warns, NHPR ignores it).
    fn build_files(&self, base: &[(&str, &str)], allow_semiiso: bool) -> Vec<(String, String)> {
        let mut options_txt = format!(" -maxwarn {}", self.maxwarn);

        let mut m = MDParameters::from_defaults(base);
        m.add_or_update("nsteps", self.nsteps)
            .add_or_update("nstxout", self.nstout)
            .add_or_update("nstvout", self.nstout)
            .add_or_update("nstfout", self.nstout)
            .add_or_update("nstenergy", self.nstout)
            .add_or_update("gen_vel", self.gen_vel.clone())
            .add_or_update("ref_t", self.temperature)
            .add_or_update("gen_temp", self.temperature);

        for (k, v) in &self.additional_mdp_parameters {
            m.add_or_update(k.clone(), coerce_md_additional(v));
        }
        if self.use_restraint {
            options_txt.push_str(" -r input.gro");
            m.add_or_update("refcoord_scaling", "all");
        }
        if !self.defines.is_empty() {
            m.add_or_update("define", define_line(&self.defines));
        }
        if allow_semiiso && self.use_semiisotropic {
            m.add_or_update("pcoupltype", "semiisotropic");
            let ref_p = m.get("ref_p").map(MdpValue::render).unwrap_or_default();
            m.add_or_update("ref_p", format!("{ref_p} {ref_p}"));
            let comp = m
                .get("compressibility")
                .map(MdpValue::render)
                .unwrap_or_default();
            m.add_or_update("compressibility", format!("{comp} {comp}"));
        }

        vec![
            ("setting.mdp".to_string(), m.export()),
            ("grommp.sh".to_string(), grommp_sh(&options_txt)),
            (
                "mdrun.sh".to_string(),
                default_file_content("mdrun.sh").to_string(),
            ),
            (
                "generate_xtc.sh".to_string(),
                default_file_content("generate_xtc.sh").to_string(),
            ),
            (
                "ovito.sh".to_string(),
                default_file_content("ovito.sh").to_string(),
            ),
        ]
    }
}

impl Calculation for MD {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        match self.md_type {
            MDType::VRescaleCRescale => self.build_files(mdp::V_RESCALE_C_RESCALE_MDP, true),
            MDType::VRescaleOnlyNvt => self.build_files(mdp::V_RESCALE_ONLY_NVT_MDP, false),
            MDType::NoseHooverParinelloRahman => {
                self.build_files(mdp::NOSE_HOOVER_PARINELLO_RAHMAN_MDP, false)
            }
            MDType::Berendsen => panic!("berendsen is not implemented"),
        }
    }
}

// ----------------------------------------------------------------------------
// RuntimeSolvation / Solvation — MCH solvent insertion
// ----------------------------------------------------------------------------

/// Avogadro's number scaled as in the Python `check`/`from_cell_size` (`6.022 * 100`).
const NA_SCALED: f64 = 6.022 * 100.0;
/// MCH density (g/cm^3) and molar mass (g/mol).
const MCH_DENSITY: f64 = 0.77;
const MCH_MASS: f64 = 98.186;

/// `int(volume / (mass/density) * rate * Na)` — MCH molecule count.
fn mch_molecule_count(cell_size: [f64; 3], rate: f64) -> usize {
    let volume = cell_size[0] * cell_size[1] * cell_size[2];
    let mass_den = MCH_MASS / MCH_DENSITY;
    (volume / mass_den * rate * NA_SCALED) as usize
}

/// Runtime solvation — insert solvent into the cell (`RuntimeSolvation`).
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeSolvation {
    pub solvent: String,
    pub rate: f64,
    pub ntry: i64,
    pub calculation_name: String,
}

impl Default for RuntimeSolvation {
    fn default() -> Self {
        Self {
            solvent: "MCH".to_string(),
            rate: 1.0,
            ntry: 300,
            calculation_name: "solvation".to_string(),
        }
    }
}

impl RuntimeSolvation {
    /// `RuntimeSolvation(solvent=..., calculation_name=..., rate=..., ntry=...)`;
    /// only `"MCH"` is valid (`"H2O"` and others raise `ValueError`).
    pub fn new(
        solvent: impl Into<String>,
        calculation_name: impl Into<String>,
        rate: f64,
        ntry: i64,
    ) -> Result<Self> {
        let solvent = validate_solvent(solvent.into())?;
        Ok(Self {
            solvent,
            rate,
            ntry,
            calculation_name: calculation_name.into(),
        })
    }

    /// Python `check`: returns the MCH molecule count for `cell_size` (the
    /// `print`s are dropped).
    pub fn check(&self, cell_size: [f64; 3]) -> usize {
        mch_molecule_count(cell_size, self.rate)
    }
}

impl Calculation for RuntimeSolvation {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let mdrun = default_file_content("runtime_solvation.sh")
            .replace("SOLVENT", &self.solvent)
            .replace("RATE", &py_float_str(self.rate))
            .replace("TRY", &self.ntry.to_string());
        vec![
            ("mdrun.sh".to_string(), mdrun),
            (
                format!("{}.itp", self.solvent),
                default_file_content(&format!("{}.itp", self.solvent)).to_string(),
            ),
            (
                format!("{}.gro", self.solvent),
                default_file_content(&format!("{}.gro", self.solvent)).to_string(),
            ),
            (
                "runtime_solvation.py".to_string(),
                default_file_content("runtime_solvation.py").to_string(),
            ),
            ("grommp.sh".to_string(), DUMMY_DOUBLE.to_string()),
        ]
    }
}

/// Solvation with an explicit molecule count (`Solvation`).
#[derive(Debug, Clone, PartialEq)]
pub struct Solvation {
    pub solvent: String,
    pub calculation_name: String,
    pub nmol: i64,
    pub ntry: i64,
}

impl Default for Solvation {
    fn default() -> Self {
        Self {
            solvent: "MCH".to_string(),
            calculation_name: "solvation".to_string(),
            nmol: 100,
            ntry: 300,
        }
    }
}

impl Solvation {
    /// `Solvation(solvent, calculation_name, nmol, ntry)`; only `"MCH"` is valid.
    pub fn new(
        solvent: impl Into<String>,
        calculation_name: impl Into<String>,
        nmol: i64,
        ntry: i64,
    ) -> Result<Self> {
        let solvent = validate_solvent(solvent.into())?;
        Ok(Self {
            solvent,
            calculation_name: calculation_name.into(),
            nmol,
            ntry,
        })
    }

    /// Python `Solvation.from_cell_size`: build with `nmol` derived from the cell
    /// volume (the diagnostic `print`s are dropped). `ntry` is fixed at 300.
    pub fn from_cell_size(
        cell_size: [f64; 3],
        name: impl Into<String>,
        solvent: impl Into<String>,
        rate: f64,
    ) -> Result<Self> {
        let solvent = validate_solvent(solvent.into())?;
        let nmol = mch_molecule_count(cell_size, rate) as i64;
        Ok(Self {
            solvent,
            calculation_name: name.into(),
            nmol,
            ntry: 300,
        })
    }
}

impl Calculation for Solvation {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let mdrun = default_file_content("solvation.sh")
            .replace("SOLVENT", &self.solvent)
            .replace("NMOL", &self.nmol.to_string())
            .replace("TRY", &self.ntry.to_string());
        vec![
            ("mdrun.sh".to_string(), mdrun),
            (
                format!("{}.itp", self.solvent),
                default_file_content(&format!("{}.itp", self.solvent)).to_string(),
            ),
            (
                format!("{}.gro", self.solvent),
                default_file_content(&format!("{}.gro", self.solvent)).to_string(),
            ),
            (
                "solvation.py".to_string(),
                default_file_content("solvation.py").to_string(),
            ),
            ("grommp.sh".to_string(), DUMMY_DOUBLE.to_string()),
        ]
    }
}

/// Python solvent guard: `"MCH"` ok, `"H2O"` and anything else are `ValueError`.
fn validate_solvent(solvent: String) -> Result<String> {
    match solvent.as_str() {
        "MCH" => Ok(solvent),
        "H2O" => Err(Error::Validation(
            "H2O should be used spc216.gro (SolvateSCP216 class)".to_string(),
        )),
        _ => Err(Error::Validation("Invalid solvent".to_string())),
    }
}

// ----------------------------------------------------------------------------
// AWH — accelerated weight histogram
// ----------------------------------------------------------------------------

/// Accelerated-weight-histogram calculation (`AWH`).
#[derive(Debug, Clone, PartialEq)]
pub struct AWH {
    pub calculation_name: String,
    pub settingfile_abs_path: Option<String>,
    pub nsteps: i64,
    pub nstout: i64,
    pub nstout_energy: Option<i64>,
    pub gen_vel: String,
    /// Python `float = 300.0`: float default (renders `300.0`).
    pub temperature: PyNum,
    pub defines: Vec<String>,
    /// `dict[str, str|int|float]` — int values kept as ints (no float coercion).
    pub additional_mdp_parameters: Vec<(String, MdpValue)>,
    pub maxwarn: i64,
    pub use_restraint: bool,
    pub index_file: String,
}

impl Default for AWH {
    fn default() -> Self {
        Self {
            calculation_name: "awh".to_string(),
            settingfile_abs_path: None,
            nsteps: 500000,
            nstout: 5000,
            nstout_energy: None,
            gen_vel: "no".to_string(),
            temperature: PyNum::Float(300.0),
            defines: Vec::new(),
            additional_mdp_parameters: Vec::new(),
            maxwarn: 0,
            use_restraint: false,
            index_file: "index.ndx".to_string(),
        }
    }
}

impl AWH {
    /// Set `temperature`, coercing to float as pydantic does for a provided value.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = PyNum::Float(temperature);
        self
    }

    /// Python `__post_init__` validation (`gen_vel ∈ {yes,no}`, `temperature ≥ 0`).
    pub fn validate(&self) -> Result<()> {
        if self.gen_vel != "yes" && self.gen_vel != "no" {
            return Err(Error::Validation("Invalid gen_vel value".to_string()));
        }
        if pynum_is_negative(self.temperature) {
            return Err(Error::Validation("Invalid temperature value".to_string()));
        }
        Ok(())
    }
}

impl Calculation for AWH {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let mut m = match &self.settingfile_abs_path {
            Some(path) => MDParameters::from_file(path).expect("read AWH settingfile"),
            None => MDParameters::from_text(default_file_content("awh_setting.mdp"))
                .expect("parse awh_setting.mdp"),
        };

        m.add_or_update("nsteps", self.nsteps)
            .add_or_update("nstxout", self.nstout)
            .add_or_update("nstvout", self.nstout)
            .add_or_update("nstfout", self.nstout)
            .add_or_update("nstenergy", self.nstout_energy.unwrap_or(self.nstout))
            .add_or_update("gen_vel", self.gen_vel.clone())
            .add_or_update("ref_t", self.temperature)
            .add_or_update("gen_temp", self.temperature);

        if !self.defines.is_empty() {
            m.add_or_update("define", define_line(&self.defines));
        }
        for (k, v) in &self.additional_mdp_parameters {
            m.add_or_update(k.clone(), v.clone());
        }

        let mut options_txt = format!(" -maxwarn {}", self.maxwarn);
        if self.use_restraint {
            options_txt.push_str(" -r input.gro");
        }
        if !self.index_file.is_empty() {
            options_txt.push_str(&format!(" -n {}", self.index_file));
        }

        vec![
            ("setting.mdp".to_string(), m.export()),
            ("grommp.sh".to_string(), grommp_sh(&options_txt)),
            (
                "mdrun.sh".to_string(),
                default_file_content("mdrun.sh").to_string(),
            ),
            (
                "generate_xtc.sh".to_string(),
                default_file_content("generate_xtc.sh").to_string(),
            ),
            (
                "ovito.sh".to_string(),
                default_file_content("ovito.sh").to_string(),
            ),
        ]
    }
}

// ----------------------------------------------------------------------------
// SolvationScp216 / SolvationMch — gmx solvate drivers
// ----------------------------------------------------------------------------

/// Solvation with the SPC216 water model (`SolvationSCP216`).
#[derive(Debug, Clone, PartialEq)]
pub struct SolvationScp216 {
    pub calculation_name: String,
}

impl Default for SolvationScp216 {
    fn default() -> Self {
        Self {
            calculation_name: "solvation".to_string(),
        }
    }
}

impl SolvationScp216 {
    pub fn new(calculation_name: impl Into<String>) -> Self {
        Self {
            calculation_name: calculation_name.into(),
        }
    }
}

impl Calculation for SolvationScp216 {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let mdrun = format!(
            "{GMX_ALIAS}\n\n\ninner_gmx solvate -cp input.gro -cs spc216.gro -o output.gro -p dummy.top \n\n\npython top_mod.py"
        );
        vec![
            ("dummy.top".to_string(), String::new()),
            ("grommp.sh".to_string(), DUMMY_SINGLE.to_string()),
            (
                "top_mod.py".to_string(),
                default_file_content("top_mod.py").to_string(),
            ),
            ("mdrun.sh".to_string(), mdrun),
        ]
    }
}

/// Solvation with the MCH solvent box (`SolvationMCH`).
#[derive(Debug, Clone, PartialEq)]
pub struct SolvationMch {
    pub calculation_name: String,
    /// `gmx solvate -scale` radius scaling factor.
    pub scale: f64,
}

impl Default for SolvationMch {
    fn default() -> Self {
        Self {
            calculation_name: "solvation".to_string(),
            scale: 0.57,
        }
    }
}

impl SolvationMch {
    pub fn new(calculation_name: impl Into<String>, scale: f64) -> Self {
        Self {
            calculation_name: calculation_name.into(),
            scale,
        }
    }

    /// Python `check`: MCH molecule count for `cell_size` at full density (`rate
    /// = 1`); the `print`s are dropped.
    pub fn check(&self, cell_size: [f64; 3]) -> usize {
        mch_molecule_count(cell_size, 1.0)
    }
}

impl Calculation for SolvationMch {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let scale = py_float_str(self.scale);
        let mdrun = format!(
            "{GMX_ALIAS}\n\n\ninner_gmx solvate -cp input.gro -cs MCH_solventbox.gro -o output.gro -p dummy.top -scale {scale} \n\n\npython top_mod.py \n\n\npython add_mchitp.py"
        );
        vec![
            ("dummy.top".to_string(), String::new()),
            ("grommp.sh".to_string(), DUMMY_SINGLE.to_string()),
            (
                "top_mod.py".to_string(),
                default_file_content("top_mod.py").to_string(),
            ),
            (
                "add_mchitp.py".to_string(),
                default_file_content("add_mchitp.py").to_string(),
            ),
            ("mdrun.sh".to_string(), mdrun),
            (
                "MCH.itp".to_string(),
                default_file_content("MCH.itp").to_string(),
            ),
            (
                "MCH_solventbox.gro".to_string(),
                default_file_content("MCH_solventbox.gro").to_string(),
            ),
        ]
    }
}

// ----------------------------------------------------------------------------
// FileControl — arbitrary shell-command step
// ----------------------------------------------------------------------------

/// A file-manipulation step running a custom shell command (`FileControl`).
#[derive(Debug, Clone, PartialEq)]
pub struct FileControl {
    pub calculation_name: String,
    pub command: String,
}

impl FileControl {
    pub fn new(calculation_name: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            calculation_name: calculation_name.into(),
            command: command.into(),
        }
    }

    /// `FileControl.remove_MCH`: strip MCH from the system + topology (`topol.top`).
    pub fn remove_mch(name: impl Into<String>) -> Self {
        let commands = [
            "{ echo -e '!rMCH'; echo -e 'q'; } | inner_gmx make_ndx -f input.gro -o withoutMCH.ndx",
            "echo '!MCH' | inner_gmx trjconv -f input.gro -s input.gro -o output.gro -n withoutMCH.ndx",
            "sed -i '/MCH/d' topol.top",
        ];
        Self::new(name, commands.join("\n"))
    }

    /// `FileControl.cell_resizing`: strip MCH (note: `topo.top`, as in Python) then
    /// `editconf -box x y z`.
    pub fn cell_resizing(name: impl Into<String>, x: f64, y: f64, z: f64) -> Self {
        let commands = [
            "{ echo -e '!rMCH'; echo -e 'q'; } | inner_gmx make_ndx -f input.gro -o withoutMCH.ndx".to_string(),
            "echo '!MCH' | inner_gmx trjconv -f input.gro -s input.gro -o output.gro -n withoutMCH.ndx".to_string(),
            "sed -i '/MCH/d' topo.top".to_string(),
            format!(
                "echo 1 | inner_gmx editconf -f output.gro -o output.gro -box {} {} {}",
                py_float_str(x),
                py_float_str(y),
                py_float_str(z)
            ),
        ];
        Self::new(name, commands.join("\n"))
    }
}

impl Calculation for FileControl {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let command = format!("{GMX_ALIAS}{}", self.command);
        vec![
            ("grommp.sh".to_string(), DUMMY_DOUBLE.to_string()),
            ("mdrun.sh".to_string(), command),
        ]
    }
}

// ----------------------------------------------------------------------------
// BarMethod — BAR free-energy perturbation
// ----------------------------------------------------------------------------

/// BAR-method free-energy-perturbation calculation (`BarMethod`).
#[derive(Debug, Clone, PartialEq)]
pub struct BarMethod {
    pub md_type: MDType,
    pub calculation_name: String,
    pub nsteps: i64,
    pub nstout: i64,
    pub gen_vel: String,
    /// Python `float = 300`: int default, float when user-set.
    pub temperature: PyNum,
    pub defines: Vec<String>,
    pub maxwarn: i64,
    pub use_restraint: bool,
    /// Present for parity; the Python `generate` never reads it.
    pub use_semiisotropic: bool,
    pub additional_mdp_parameters: Vec<(String, MdpValue)>,
    pub vdw_lambdas: Vec<f64>,
    pub coul_lambdas: Vec<f64>,
    pub bonded_lambdas: Vec<f64>,
    pub restraint_lambdas: Vec<f64>,
    pub mass_lambdas: Vec<f64>,
    pub temperature_lambdas: Vec<f64>,
    pub couple_moltype: String,
    pub couple_lamda0: String,
    pub couple_lamda1: String,
    pub nstdhdl: i64,
}

impl BarMethod {
    /// `BarMethod(type, calculation_name, <six lambda lists>, ...)` with the Python
    /// defaults for the remaining kw fields; runs `__post_init__` validation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        md_type: MDType,
        calculation_name: impl Into<String>,
        vdw_lambdas: Vec<f64>,
        coul_lambdas: Vec<f64>,
        bonded_lambdas: Vec<f64>,
        restraint_lambdas: Vec<f64>,
        mass_lambdas: Vec<f64>,
        temperature_lambdas: Vec<f64>,
    ) -> Result<Self> {
        let bar = Self {
            md_type,
            calculation_name: calculation_name.into(),
            nsteps: 10000,
            nstout: 1000,
            gen_vel: "yes".to_string(),
            temperature: PyNum::Int(300),
            defines: Vec::new(),
            maxwarn: 0,
            use_restraint: false,
            use_semiisotropic: false,
            additional_mdp_parameters: Vec::new(),
            vdw_lambdas,
            coul_lambdas,
            bonded_lambdas,
            restraint_lambdas,
            mass_lambdas,
            temperature_lambdas,
            couple_moltype: "System".to_string(),
            couple_lamda0: "vdw".to_string(),
            couple_lamda1: "none".to_string(),
            nstdhdl: 100,
        };
        bar.validate()?;
        Ok(bar)
    }

    /// Set `temperature`, coercing to float as pydantic does for a provided value.
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = PyNum::Float(temperature);
        self
    }

    /// Python `__post_init__`: `gen_vel ∈ {yes,no}`, `temperature ≥ 0`, all six
    /// lambda lists equal and non-zero length.
    pub fn validate(&self) -> Result<()> {
        if self.gen_vel != "yes" && self.gen_vel != "no" {
            return Err(Error::Validation("Invalid gen_vel value".to_string()));
        }
        if pynum_is_negative(self.temperature) {
            return Err(Error::Validation("Invalid temperature value".to_string()));
        }
        let n = self.vdw_lambdas.len();
        if n == 0 {
            return Err(Error::Validation("vdw_lambdas is empty".to_string()));
        }
        for (other, label) in [
            (&self.coul_lambdas, "coul_lambdas"),
            (&self.bonded_lambdas, "bonded_lambdas"),
            (&self.restraint_lambdas, "restraint_lambdas"),
            (&self.mass_lambdas, "mass_lambdas"),
            (&self.temperature_lambdas, "temperature_lambdas"),
        ] {
            if other.len() != n {
                return Err(Error::Validation(format!(
                    "{label} is not same length as vdw_lambdas"
                )));
            }
        }
        Ok(())
    }
}

impl Calculation for BarMethod {
    fn name(&self) -> &str {
        &self.calculation_name
    }

    fn generate(&self) -> Vec<(String, String)> {
        let mut options_txt = format!(" -maxwarn {}", self.maxwarn);
        if self.use_restraint {
            options_txt.push_str(" -r input.gro");
        }

        let mut m = MDParameters::from_text(default_file_content("barmethod.mdp"))
            .expect("parse barmethod.mdp");
        m.add_or_update("nsteps", self.nsteps)
            .add_or_update("nstxout", self.nstout)
            .add_or_update("nstvout", self.nstout)
            .add_or_update("nstfout", self.nstout)
            .add_or_update("nstenergy", self.nstout)
            .add_or_update("gen_vel", self.gen_vel.clone())
            .add_or_update("ref_t", self.temperature)
            .add_or_update("gen_temp", self.temperature)
            .add_or_update("vdw_lambdas", lambda_join(&self.vdw_lambdas))
            .add_or_update("coul_lambdas", lambda_join(&self.coul_lambdas))
            .add_or_update("bonded_lambdas", lambda_join(&self.bonded_lambdas))
            .add_or_update("restraint_lambdas", lambda_join(&self.restraint_lambdas))
            .add_or_update("mass_lambdas", lambda_join(&self.mass_lambdas))
            .add_or_update(
                "temperature_lambdas",
                lambda_join(&self.temperature_lambdas),
            )
            .add_or_update("couple-moltype", self.couple_moltype.clone())
            .add_or_update("couple-lambda0", self.couple_lamda0.clone())
            .add_or_update("couple-lambda1", self.couple_lamda1.clone())
            .add_or_update("nstdhdl", self.nstdhdl);

        if !self.defines.is_empty() {
            m.add_or_update("define", define_line(&self.defines));
        }
        if self.use_restraint {
            m.add_or_update("refcoord_scaling", "all");
        }
        for (k, v) in &self.additional_mdp_parameters {
            m.add_or_update(k.clone(), coerce_md_additional(v));
        }

        vec![
            ("setting.mdp".to_string(), m.export()),
            ("grommp.sh".to_string(), grommp_sh(&options_txt)),
            (
                "mdrun.sh".to_string(),
                default_file_content("mdrun.sh").to_string(),
            ),
            (
                "generate_xtc.sh".to_string(),
                default_file_content("generate_xtc.sh").to_string(),
            ),
            (
                "ovito.sh".to_string(),
                default_file_content("ovito.sh").to_string(),
            ),
        ]
    }
}

// ----------------------------------------------------------------------------
// Run-file helpers
// ----------------------------------------------------------------------------

/// `cp *.{extension} ../{destination}`.
pub fn copy_file_script(extension: &str, destination: &str) -> String {
    format!("cp *.{extension} ../{destination}")
}

/// Bash to copy inherited `*.top` / `*.itp` and `output.gro` into the next dir.
pub fn copy_inherited_files_script(destination: &str) -> String {
    [
        copy_file_script("top", destination),
        copy_file_script("itp", destination),
        format!("cp output.gro ../{destination}/input.gro"),
    ]
    .join("\n")
}

/// Strategy for an existing per-calculation directory in [`launch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverwriteType {
    No,
    FullOverwrite,
    AddCalculation,
}

const RUN_HEADER_NONLAST: &str = r#"#!/bin/bash

if [ -f "output.gro" ]; then
    echo "output.gro already exists. This calculation is finished."
    . copy.sh
    exit 0
fi

if ls ./*.pdb >/dev/null 2>&1; then
    echo "this calculation has problems and this is already calculated."
    exit 1
fi
"#;

const RUN_HEADER_LAST: &str = r#"#!/bin/bash

if [ -f "output.gro" ]; then
    echo "output.gro already exists. This calculation is finished."
    exit 0
fi

if ls ./*.pdb >/dev/null 2>&1; then
    echo "this calculation has problems and this is already calculated."
    exit 1
fi
"#;

/// Port of `launch()`: create `<i>_<name>` dirs, write each calculation's files
/// (with `\n` newlines), the per-dir `run.sh` (+ `copy.sh` for non-last steps),
/// the top-level `run.sh`, and copy `input_gro` into the first dir.
///
/// Divergence: the `full_overwrite` interactive `input()` confirmation is skipped.
pub fn launch(
    calculations: &[&dyn Calculation],
    input_gro: &Path,
    working_dir: &Path,
    overwrite: OverwriteType,
) -> Result<()> {
    let names: Vec<&str> = calculations.iter().map(|c| c.name()).collect();
    if names.iter().collect::<HashSet<_>>().len() != names.len() {
        return Err(Error::DuplicateNames);
    }

    if working_dir.exists() && overwrite == OverwriteType::FullOverwrite {
        // (Python prompts for "yes" here; a library cannot block on stdin.)
        std::fs::remove_dir_all(working_dir)?;
    }
    std::fs::create_dir_all(working_dir)?;

    let last = calculations.len() - 1;
    for (i, calc) in calculations.iter().enumerate() {
        let dirname = working_dir.join(format!("{i}_{}", calc.name()));
        if dirname.exists() {
            match overwrite {
                OverwriteType::No => {
                    return Err(Error::WorkingDirExists(dirname.display().to_string()));
                }
                OverwriteType::FullOverwrite => std::fs::remove_dir_all(&dirname)?,
                OverwriteType::AddCalculation => continue,
            }
        }
        std::fs::create_dir(&dirname)?;

        for (name, content) in calc.generate() {
            std::fs::write(dirname.join(&name), content.as_bytes())?;
        }

        let is_last = i == last;
        let mut run = String::from(if is_last {
            RUN_HEADER_LAST
        } else {
            RUN_HEADER_NONLAST
        });
        run.push_str("bash grommp.sh\n");
        run.push_str("bash mdrun.sh\n");
        if !is_last {
            run.push_str(". copy.sh\n");
        }
        std::fs::write(dirname.join("run.sh"), run.as_bytes())?;

        if is_last {
            break;
        }

        let next = format!("{}_{}", i + 1, calculations[i + 1].name());
        let mut copy = copy_inherited_files_script(&next);
        copy.push_str(&format!("\necho {} is done", calc.name()));
        copy.push_str(&format!(
            "\necho Next calculation is {}",
            calculations[i + 1].name()
        ));
        std::fs::write(dirname.join("copy.sh"), copy.as_bytes())?;
    }

    let first_dir = working_dir.join(format!("0_{}", calculations[0].name()));
    std::fs::copy(input_gro, first_dir.join("input.gro"))?;

    let mut top = String::from("#!/bin/bash\nset -e\n");
    for (i, calc) in calculations.iter().enumerate() {
        top.push_str(&format!("cd {i}_{}\n", calc.name()));
        top.push_str("bash run.sh\n");
        top.push_str("cd ..\n\n\n\n");
    }
    top.push_str("echo All calculations are done");
    std::fs::write(working_dir.join("run.sh"), top.as_bytes())?;

    Ok(())
}

/// Port of `generate_stepbystep_runfile`: write a `<name>.sh` per calculation
/// (optionally backgrounding `run.sh` for parallel jobs) plus the aggregate
/// `stebystep.sh` (Python's filename typo preserved).
pub fn generate_stepbystep_runfile(
    init_structures: &[&str],
    calculation_name_and_isparaleljob: &[(&str, bool)],
    calc_path: &Path,
) -> Result<()> {
    for (calculation_name, do_paralel) in calculation_name_and_isparaleljob {
        let mut f = String::new();
        if *do_paralel {
            f.push_str("echo 'Starting paralel job'\n");
        }
        for file in init_structures {
            f.push_str(&format!("cd {file}/{calculation_name}\n"));
            f.push_str(if *do_paralel {
                "bash run.sh &\n"
            } else {
                "bash run.sh\n"
            });
            f.push_str("cd ../..\n");
            f.push('\n');
        }
        if *do_paralel {
            f.push_str("wait\n");
        }
        f.push('\n');
        std::fs::write(
            calc_path.join(format!("{calculation_name}.sh")),
            f.as_bytes(),
        )?;
    }

    let mut s = String::new();
    for (calculation_name, _) in calculation_name_and_isparaleljob {
        s.push_str(&format!("bash {calculation_name}.sh\n"));
        s.push('\n');
    }
    s.push_str("echo All calculations are done");
    std::fs::write(calc_path.join("stebystep.sh"), s.as_bytes())?;
    Ok(())
}

/// Port of `generate_batch_execution_script`: write a `run.sh` in `base_dir` that
/// `cd`s into each `os.path.basename(file).split('.')[0]` directory (and an
/// optional `calc_path` subdir) and runs `command`.
pub fn generate_batch_execution_script(
    init_name: &[&str],
    base_dir: &Path,
    calc_path: Option<&str>,
    command: &str,
) -> Result<()> {
    let mut f = String::new();
    for file in init_name {
        let base = Path::new(file)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(file);
        let stem = base.split('.').next().unwrap_or(base);
        f.push_str(&format!("cd {stem}\n"));
        if let Some(cp) = calc_path {
            f.push_str(&format!("cd {cp}\n"));
        }
        f.push_str(command);
        f.push('\n');
        if calc_path.is_some() {
            f.push_str("cd ..\n");
        }
        f.push_str("cd ..\n");
        f.push_str("\n\n\n");
    }
    f.push_str("echo All calculations are done");
    std::fs::write(base_dir.join("run.sh"), f.as_bytes())?;
    Ok(())
}
