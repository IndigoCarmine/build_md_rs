//! Differential tests for `gromacs::calculation` against the Python oracle
//! (`mylibs/src/gromacs/calculation.py`). Every `generate()` variant is compared
//! file-by-file against `tests/golden/gromacs/<variant>/` (order taken from each
//! `_manifest.txt`); `launch()` is compared as a whole directory tree. The script
//! helpers (no golden) are checked against hand-derived expected strings.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use build_md_rs::gromacs::Error;
use build_md_rs::gromacs::calculation::{
    AWH, BarMethod, Calculation, EM, FileControl, MD, MDType, OverwriteType, RuntimeSolvation,
    Solvation, SolvationMch, SolvationScp216, copy_file_script, copy_inherited_files_script,
    generate_batch_execution_script, generate_stepbystep_runfile, launch,
};
use build_md_rs::gromacs::mdp::MdpValue;

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn golden_root() -> PathBuf {
    manifest_dir().join("tests/golden/gromacs")
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Build the object, `generate()`, and assert the returned `(name, content)`
/// pairs match the golden variant dir exactly (order from `_manifest.txt`).
fn assert_variant(variant: &str, calc: &dyn Calculation) {
    let dir = golden_root().join(variant);
    let manifest = read(&dir.join("_manifest.txt"));
    let expected_names: Vec<&str> = manifest.lines().collect();

    let generated = calc.generate();
    let got_names: Vec<&str> = generated.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(got_names, expected_names, "{variant}: file names/order");

    for (name, content) in &generated {
        let golden = read(&dir.join(name));
        assert_eq!(content, &golden, "{variant}/{name}: byte mismatch");
    }
}

// ---------------------------------------------------------------------------
// generate() golden parity
// ---------------------------------------------------------------------------

#[test]
fn em_variants() {
    assert_variant("em_default", &EM::default());
    assert_variant(
        "em_defines",
        &EM {
            defines: vec!["FLEXIBLE".to_string(), "POSRES".to_string()],
            ..EM::default()
        },
    );
    assert_variant(
        "em_restraint",
        &EM {
            use_restraint: true,
            maxwarn: 1,
            ..EM::default()
        },
    );
}

#[test]
fn md_variants() {
    assert_variant("md_vrcr", &MD::new(MDType::VRescaleCRescale, "md"));
    assert_variant("md_vrnvt", &MD::new(MDType::VRescaleOnlyNvt, "md"));
    assert_variant("md_nhpr", &MD::new(MDType::NoseHooverParinelloRahman, "md"));

    let mut md = MD::new(MDType::VRescaleCRescale, "md").with_temperature(310.5);
    md.nsteps = 50000;
    md.nstout = 500;
    md.gen_vel = "no".to_string();
    md.defines = vec!["POSRES".to_string()];
    md.use_restraint = true;
    md.use_semiisotropic = true;
    md.additional_mdp_parameters = vec![
        ("foo".to_string(), MdpValue::Str("bar".to_string())),
        ("nsteps".to_string(), MdpValue::Int(99)),
    ];
    assert_variant("md_full", &md);
}

#[test]
fn awh_variants() {
    assert_variant("awh_default", &AWH::default());

    let mut awh = AWH::default().with_temperature(298.15);
    awh.nsteps = 123456;
    awh.nstout = 789;
    awh.nstout_energy = Some(321);
    awh.defines = vec!["A".to_string()];
    awh.additional_mdp_parameters = vec![("k".to_string(), MdpValue::Int(3))];
    assert_variant("awh_opts", &awh);
}

#[test]
fn bar_default_variant() {
    let bar = BarMethod::new(
        MDType::VRescaleCRescale,
        "bar",
        vec![0.0, 0.5, 1.0],
        vec![0.0, 0.5, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
    )
    .expect("valid BarMethod");
    assert_variant("bar_default", &bar);
}

#[test]
fn solvation_variants() {
    assert_variant("solvation", &Solvation::default());
    assert_variant("solvation_mch", &SolvationMch::default());
    assert_variant("solvation_scp216", &SolvationScp216::default());
    assert_variant("runtime_solvation", &RuntimeSolvation::default());
}

#[test]
fn file_control_variants() {
    assert_variant("fc_removemch", &FileControl::remove_mch("rm"));
    assert_variant(
        "fc_cellresize",
        &FileControl::cell_resizing("rs", 5.0, 6.0, 7.0),
    );
    assert_variant("fc_custom", &FileControl::new("cust", "echo hi\nls -la"));
}

// ---------------------------------------------------------------------------
// launch() pipeline
// ---------------------------------------------------------------------------

fn unique_temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("bmd_gmx_{tag}_{}_{}", std::process::id(), n));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn collect_files(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                walk(&p, root, out);
            } else {
                out.push(p.strip_prefix(root).unwrap().to_path_buf());
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, &mut out);
    out.sort();
    out
}

fn assert_tree_equal(golden: &Path, actual: &Path) {
    assert_eq!(
        collect_files(actual),
        collect_files(golden),
        "produced file set differs from golden"
    );
    for rel in collect_files(golden) {
        let gb = fs::read(golden.join(&rel)).unwrap();
        let ab = fs::read(actual.join(&rel)).unwrap();
        assert_eq!(ab, gb, "byte mismatch in {}", rel.display());
    }
}

#[test]
fn launch_pipeline_matches_golden() {
    let em = EM::default();
    let md = MD::new(MDType::VRescaleCRescale, "md");
    let calcs: Vec<&dyn Calculation> = vec![&em, &md];

    let input_gro = manifest_dir().join("tests/fixtures/MCH.gro");
    let work = unique_temp_dir("launch_pipeline");

    launch(&calcs, &input_gro, &work, OverwriteType::No).expect("launch");
    assert_tree_equal(&golden_root().join("launch_pipeline"), &work);

    fs::remove_dir_all(&work).ok();
}

#[test]
fn launch_duplicate_names_error() {
    let a = EM {
        calculation_name: "x".to_string(),
        ..EM::default()
    };
    let b = MD::new(MDType::VRescaleCRescale, "x");
    let calcs: Vec<&dyn Calculation> = vec![&a, &b];

    let work = unique_temp_dir("dup");
    let input = manifest_dir().join("tests/fixtures/MCH.gro");
    assert!(matches!(
        launch(&calcs, &input, &work, OverwriteType::No),
        Err(Error::DuplicateNames)
    ));
    fs::remove_dir_all(&work).ok();
}

#[test]
fn launch_existing_dir_no_overwrite_errors() {
    let em = EM::default();
    let md = MD::new(MDType::VRescaleCRescale, "md");
    let calcs: Vec<&dyn Calculation> = vec![&em, &md];

    let work = unique_temp_dir("exists");
    fs::create_dir_all(work.join("0_em")).unwrap();
    let input = manifest_dir().join("tests/fixtures/MCH.gro");
    assert!(matches!(
        launch(&calcs, &input, &work, OverwriteType::No),
        Err(Error::WorkingDirExists(_))
    ));
    fs::remove_dir_all(&work).ok();
}

// ---------------------------------------------------------------------------
// Script helpers (no golden — hand-derived expectations)
// ---------------------------------------------------------------------------

#[test]
fn copy_scripts_match_python() {
    assert_eq!(copy_file_script("top", "1_md"), "cp *.top ../1_md");
    assert_eq!(copy_file_script("itp", "2_x"), "cp *.itp ../2_x");
    assert_eq!(
        copy_inherited_files_script("1_md"),
        "cp *.top ../1_md\ncp *.itp ../1_md\ncp output.gro ../1_md/input.gro"
    );
}

#[test]
fn stepbystep_runfile_matches_python() {
    let dir = unique_temp_dir("stepbystep");
    fs::create_dir_all(&dir).unwrap();

    generate_stepbystep_runfile(&["sA", "sB"], &[("em", false), ("md", true)], &dir)
        .expect("write stepbystep");

    assert_eq!(
        read(&dir.join("em.sh")),
        "cd sA/em\nbash run.sh\ncd ../..\n\ncd sB/em\nbash run.sh\ncd ../..\n\n\n"
    );
    assert_eq!(
        read(&dir.join("md.sh")),
        "echo 'Starting paralel job'\n\
         cd sA/md\nbash run.sh &\ncd ../..\n\n\
         cd sB/md\nbash run.sh &\ncd ../..\n\n\
         wait\n\n"
    );
    assert_eq!(
        read(&dir.join("stebystep.sh")),
        "bash em.sh\n\nbash md.sh\n\necho All calculations are done"
    );

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn batch_execution_script_matches_python() {
    let dir = unique_temp_dir("batch");
    fs::create_dir_all(&dir).unwrap();

    // With a calc_path subdir; basename-without-extension drives the cd.
    generate_batch_execution_script(&["foo.gro", "sub/bar.pdb"], &dir, Some("em"), "bash run.sh")
        .expect("write batch");
    assert_eq!(
        read(&dir.join("run.sh")),
        "cd foo\ncd em\nbash run.sh\ncd ..\ncd ..\n\n\n\
         \ncd bar\ncd em\nbash run.sh\ncd ..\ncd ..\n\n\n\
         \necho All calculations are done"
    );

    // Without calc_path: no inner cd.
    generate_batch_execution_script(&["foo.gro"], &dir, None, "bash run.sh").expect("write batch2");
    assert_eq!(
        read(&dir.join("run.sh")),
        "cd foo\nbash run.sh\ncd ..\n\n\n\necho All calculations are done"
    );

    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// Validation (__post_init__ / __init__ ValueErrors) and check() counts
// ---------------------------------------------------------------------------

#[test]
fn solvent_validation() {
    assert!(matches!(
        RuntimeSolvation::new("H2O", "s", 1.0, 300),
        Err(Error::Validation(_))
    ));
    assert!(matches!(
        RuntimeSolvation::new("ABC", "s", 1.0, 300),
        Err(Error::Validation(_))
    ));
    assert!(RuntimeSolvation::new("MCH", "s", 1.0, 300).is_ok());
    assert!(matches!(
        Solvation::new("H2O", "s", 1, 1),
        Err(Error::Validation(_))
    ));
    assert!(Solvation::from_cell_size([5.0, 5.0, 5.0], "s", "MCH", 1.0).is_ok());
}

#[test]
fn md_and_awh_validation() {
    let mut md = MD::new(MDType::VRescaleCRescale, "md");
    md.gen_vel = "maybe".to_string();
    assert!(matches!(md.validate(), Err(Error::Validation(_))));

    let cold = MD::new(MDType::VRescaleCRescale, "md").with_temperature(-1.0);
    assert!(matches!(cold.validate(), Err(Error::Validation(_))));

    assert!(MD::new(MDType::VRescaleCRescale, "md").validate().is_ok());

    let awh = AWH {
        gen_vel: "x".to_string(),
        ..AWH::default()
    };
    assert!(matches!(awh.validate(), Err(Error::Validation(_))));
    assert!(AWH::default().validate().is_ok());
}

#[test]
fn bar_lambda_validation() {
    // Mismatched lambda lengths.
    assert!(matches!(
        BarMethod::new(
            MDType::VRescaleCRescale,
            "bar",
            vec![0.0, 0.5, 1.0],
            vec![0.0, 0.5],
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
        ),
        Err(Error::Validation(_))
    ));

    // Empty vdw_lambdas.
    assert!(matches!(
        BarMethod::new(
            MDType::VRescaleCRescale,
            "bar",
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        ),
        Err(Error::Validation(_))
    ));
}

#[test]
fn check_returns_molecule_count() {
    // Hand-computed: int(volume / (mass/density) * rate * Na), Na = 6.022 * 100.
    let mass_den = 98.186_f64 / 0.77;
    let expected = (125.0 / mass_den * 1.0 * 602.2) as usize;

    assert_eq!(RuntimeSolvation::default().check([5.0, 5.0, 5.0]), expected);
    assert_eq!(SolvationMch::default().check([5.0, 5.0, 5.0]), expected);
}
