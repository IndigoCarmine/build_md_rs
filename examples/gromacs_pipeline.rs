//! End-to-end use of the `gromacs` control API (also a compile-time smoke test
//! that the crate-root re-exports resolve). Run: `cargo run --example gromacs_pipeline`.

use build_md_rs::gromacs::{Calculation, EM, MD, MDParameters, MDType, mdp};

fn main() {
    // An energy-minimisation step: tweak its parameters, then see the files it
    // would emit (byte-compatible with mylibs `EM(...).generate()`).
    let em = EM {
        nsteps: 5000,
        calculation_name: "min".to_string(),
        ..Default::default()
    }
    .with_emtol(250.0);

    println!("== EM '{}' generates ==", em.name());
    for (filename, content) in em.generate() {
        println!("  {filename} ({} bytes)", content.len());
    }

    // A v-rescale / c-rescale MD step at 310.5 K.
    let md = MD::new(MDType::VRescaleCRescale, "prod").with_temperature(310.5);
    md.validate().expect("valid MD parameters");
    let files = md.generate();
    let setting = &files.iter().find(|(n, _)| n == "setting.mdp").unwrap().1;
    println!("\n== MD 'prod' setting.mdp (first lines) ==");
    for line in setting.lines().take(4) {
        println!("  {line}");
    }

    // The MDParameters builder directly: start from a default table and edit it.
    let mut params = MDParameters::from_defaults(mdp::EM_MDP);
    params.add_or_update("emtol", 100i64).remove("pbc");
    println!("\n== hand-built MDParameters ==\n{}", params.export());
}
