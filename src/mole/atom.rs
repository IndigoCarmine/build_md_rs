//! Atoms. [`AtomBase`] mirrors the Python `AtomBase` dataclass; concrete atom
//! types (in `xyz`/`gro`/`pdb`) **embed** an `AtomBase` (composition replaces
//! subclassing) and delegate the [`Atom`] trait to it.

use crate::mole::transform::Coordinate;

/// Base atom record: chemical symbol, index, and 3-D coordinate.
/// Mirrors Python `AtomBase` (`symbol: str`, `index: int`, `coordinate: ndarray`).
#[derive(Debug, Clone)]
pub struct AtomBase {
    pub symbol: String,
    pub index: i64,
    pub coordinate: Coordinate,
}

impl AtomBase {
    pub fn new(symbol: impl Into<String>, index: i64, coordinate: Coordinate) -> Self {
        Self {
            symbol: symbol.into(),
            index,
            coordinate,
        }
    }
}

/// Python `AtomBase.__eq__`: equal symbol, index, and (exact) coordinate
/// (`np.array_equal`).
impl PartialEq for AtomBase {
    fn eq(&self, other: &Self) -> bool {
        self.symbol == other.symbol
            && self.index == other.index
            && self.coordinate == other.coordinate
    }
}

/// Behaviour shared by every concrete atom type.
pub trait Atom: Clone {
    fn symbol(&self) -> &str;
    fn index(&self) -> i64;
    fn set_index(&mut self, index: i64);
    fn coordinate(&self) -> Coordinate;
    fn coordinate_mut(&mut self) -> &mut Coordinate;
    /// Erase to a base record (used by `Molecule::make` / `Substructure::press`).
    fn to_base(&self) -> AtomBase;
}

/// `AtomBase` is itself an `Atom` (used as the type-erased element of `make`/`press`).
impl Atom for AtomBase {
    fn symbol(&self) -> &str {
        &self.symbol
    }
    fn index(&self) -> i64 {
        self.index
    }
    fn set_index(&mut self, index: i64) {
        self.index = index;
    }
    fn coordinate(&self) -> Coordinate {
        self.coordinate
    }
    fn coordinate_mut(&mut self) -> &mut Coordinate {
        &mut self.coordinate
    }
    fn to_base(&self) -> AtomBase {
        self.clone()
    }
}
