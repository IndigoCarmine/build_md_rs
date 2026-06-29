//! Port of `mylibs/src/gromacs/top.py` — `[ molecules ]` topology helpers.
//!
//! Both Python helpers `raise NotImplementedError` as their very first
//! statement, so their `[ molecules ]`-editing bodies are dead code. We mirror
//! that faithfully: each returns [`Error::NotImplemented`] rather than guessing
//! at the unfinished behaviour.

use std::collections::HashMap;
use std::path::Path;

use crate::gromacs::error::{Error, Result};

/// Python `modify_top`: unimplemented (`raise NotImplementedError`).
pub fn modify_top(_path: &Path, _molecules: &HashMap<String, i64>) -> Result<()> {
    Err(Error::NotImplemented("modify_top"))
}

/// Python `load_molecules_from_file`: unimplemented (`raise NotImplementedError`).
pub fn load_molecules_from_file(_path: &Path) -> Result<HashMap<String, i64>> {
    Err(Error::NotImplemented("load_molecules_from_file"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_are_unimplemented() {
        let p = Path::new("dummy.top");
        let mols: HashMap<String, i64> = HashMap::new();
        assert!(matches!(
            modify_top(p, &mols),
            Err(Error::NotImplemented("modify_top"))
        ));
        assert!(matches!(
            load_molecules_from_file(p),
            Err(Error::NotImplemented("load_molecules_from_file"))
        ));
    }
}
