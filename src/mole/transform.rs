//! Coordinates and rigid-body transforms, mirroring the Python `IObject`
//! interface and scipy `Rotation`.
//!
//! Coordinates are `f64` (`nalgebra::Vector3<f64>`) to preserve the 6-decimal
//! byte contract of the file writers; the Python library uses numpy float64.
//! (manul_cat_rs uses `f32` because it targets a 3-D viewer — we deliberately
//! diverge for fidelity.)

use nalgebra::{Matrix3, UnitQuaternion, Vector3};

/// A 3-D coordinate / vector in the molecule's length unit (Å for XYZ, nm for GRO).
pub type Coordinate = Vector3<f64>;

/// A rotation, wrapping a unit quaternion. Mirrors scipy `Rotation`: [`apply`] is
/// `q * v`, [`pow`] is the geodesic power `q**n` (scipy `r**i`).
///
/// [`apply`]: Rotation::apply
/// [`pow`]: Rotation::pow
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotation(pub UnitQuaternion<f64>);

impl Rotation {
    pub fn identity() -> Self {
        Rotation(UnitQuaternion::identity())
    }

    /// Rotation of `rad` radians about an arbitrary (normalised) axis.
    pub fn from_axis_angle(axis: &Vector3<f64>, rad: f64) -> Self {
        let unit = nalgebra::Unit::new_normalize(*axis);
        Rotation(UnitQuaternion::from_axis_angle(&unit, rad))
    }

    /// scipy `Rotation.from_euler("x", rad)` (single-axis ⇒ axis-angle).
    pub fn from_euler_x(rad: f64) -> Self {
        Rotation(UnitQuaternion::from_axis_angle(&Vector3::x_axis(), rad))
    }
    pub fn from_euler_y(rad: f64) -> Self {
        Rotation(UnitQuaternion::from_axis_angle(&Vector3::y_axis(), rad))
    }
    pub fn from_euler_z(rad: f64) -> Self {
        Rotation(UnitQuaternion::from_axis_angle(&Vector3::z_axis(), rad))
    }

    /// Apply the rotation to a vector (scipy `Rotation.apply`).
    pub fn apply(&self, v: &Coordinate) -> Coordinate {
        self.0 * v
    }

    /// Compose: apply `self` first, then `other` (i.e. `other ∘ self`).
    pub fn then(&self, other: &Rotation) -> Rotation {
        Rotation(other.0 * self.0)
    }

    /// Geodesic power, equivalent to scipy `rotation ** n` (verified: `r**2` of a
    /// 30° z-rotation equals a 60° z-rotation equals `powf(2.0)`).
    pub fn pow(&self, n: i32) -> Rotation {
        Rotation(self.0.powf(n as f64))
    }
}

impl Default for Rotation {
    fn default() -> Self {
        Self::identity()
    }
}

/// A plane `a*x + b*y + c*z + d = 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
}

/// Best-fit plane through `points` (total least squares: the eigenvector of the
/// covariance matrix's smallest eigenvalue is the plane normal).
///
/// This is the *intended* behaviour of the Python `inner_move_to_xz_plane`, whose
/// scipy `curve_fit` formulation is mathematically degenerate — see the divergence
/// note on `XyzMolecule::inner_move_to_xz_plane`.
pub fn fit_plane(points: &[Coordinate]) -> Plane {
    let n = points.len().max(1) as f64;
    let centroid = points.iter().fold(Vector3::zeros(), |acc, p| acc + p) / n;
    let mut cov = Matrix3::<f64>::zeros();
    for p in points {
        let d = p - centroid;
        cov += d * d.transpose();
    }
    let eig = cov.symmetric_eigen();
    let mut idx = 0usize;
    for i in 1..3 {
        if eig.eigenvalues[i] < eig.eigenvalues[idx] {
            idx = i;
        }
    }
    let normal = eig.eigenvectors.column(idx);
    let (a, b, c) = (normal[0], normal[1], normal[2]);
    let d = -(a * centroid[0] + b * centroid[1] + c * centroid[2]);
    Plane { a, b, c, d }
}

/// Translate / rotate in place (Python `IObject`).
pub trait Transform {
    fn translate(&mut self, v: &Coordinate);
    fn rotate(&mut self, r: &Rotation);
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    #[test]
    fn pow_of_z_rotation_matches_multiplied_angle() {
        let r30 = Rotation::from_euler_z(PI / 6.0); // 30°
        let r60 = Rotation::from_euler_z(PI / 3.0); // 60°
        let v = Coordinate::new(1.0, 0.0, 0.0);
        let a = r30.pow(2).apply(&v);
        let b = r60.apply(&v);
        assert_relative_eq!(a.x, b.x, epsilon = 1e-12);
        assert_relative_eq!(a.y, b.y, epsilon = 1e-12);
        assert_relative_eq!(a.z, b.z, epsilon = 1e-12);
    }

    #[test]
    fn apply_rotates_about_origin() {
        let r = Rotation::from_euler_z(PI / 2.0); // 90° about z: x -> y
        let v = Coordinate::new(1.0, 0.0, 0.0);
        let out = r.apply(&v);
        assert_relative_eq!(out.x, 0.0, epsilon = 1e-12);
        assert_relative_eq!(out.y, 1.0, epsilon = 1e-12);
        assert_relative_eq!(out.z, 0.0, epsilon = 1e-12);
    }

    #[test]
    fn fit_plane_recovers_xy_plane_normal() {
        // points on z = 2 ⇒ normal ∝ (0,0,1), d = -2
        let pts = [
            Coordinate::new(0.0, 0.0, 2.0),
            Coordinate::new(1.0, 0.0, 2.0),
            Coordinate::new(0.0, 1.0, 2.0),
            Coordinate::new(1.0, 1.0, 2.0),
        ];
        let p = fit_plane(&pts);
        // normal should be ±(0,0,1)
        assert_relative_eq!(p.a, 0.0, epsilon = 1e-9);
        assert_relative_eq!(p.b, 0.0, epsilon = 1e-9);
        assert_relative_eq!(p.c.abs(), 1.0, epsilon = 1e-9);
        // plane passes through z=2 ⇒ c*2 + d = 0
        assert_relative_eq!(p.c * 2.0 + p.d, 0.0, epsilon = 1e-9);
    }
}
