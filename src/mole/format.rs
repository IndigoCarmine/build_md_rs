//! Exact float / fixed-width formatting helpers that reproduce Python's
//! `format()` and `str(float)` byte-for-byte.
//!
//! Rust's `{:.6}` / `{:>8.3}` and Python's `{:.6f}` / `{:>8.3f}` both use IEEE-754
//! round-half-to-even and identical sign/width handling, so the fixed-precision
//! helpers are byte-identical. `py_float_str` reproduces the trickier `str(float)`
//! (shortest round-trip + Python's scientific-notation thresholds).

/// Python `"{:.6f}".format(x)` (xyz `format_float`).
pub fn fmt6(x: f64) -> String {
    format!("{:.6}", x)
}

/// Python f-string `f"{x:>8.3f}"` (GRO atom line).
pub fn fmt8_3(x: f64) -> String {
    format!("{:>8.3}", x)
}

/// Python f-string `f"{x:12.6f}"` (GRO→XYZ export).
pub fn fmt12_6(x: f64) -> String {
    format!("{:12.6}", x)
}

/// Emulate Python `str(float)` / `f"{x}"`: shortest round-trip representation,
/// always carrying a decimal point or exponent, switching to scientific notation
/// for `|x| < 1e-4` or `|x| >= 1e16` exactly as CPython does.
///
/// Used for the GRO box line (`f"{box_x} {box_y} {box_z}"`) and the Gaussian
/// fragment coordinate output. Normal-magnitude values are exact; the rarely-hit
/// scientific branch is best-effort (documented divergence F5).
pub fn py_float_str(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".to_string()
        } else if x < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        };
    }
    let a = x.abs();
    if !(1e-4..1e16).contains(&a) {
        return py_scientific(x);
    }
    let s = format!("{}", x);
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{}.0", s)
    }
}

/// Python-style scientific notation: shortest mantissa, `e`, explicit sign,
/// exponent zero-padded to at least two digits (`1e-5` → `1e-05`).
fn py_scientific(x: f64) -> String {
    let raw = format!("{:e}", x); // Rust: shortest mantissa, signed exponent, no padding
    let (mantissa, exp) = match raw.split_once('e') {
        Some((m, e)) => (m.to_string(), e.parse::<i64>().unwrap_or(0)),
        None => (raw, 0),
    };
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{}e{}{:02}", mantissa, sign, exp.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_precision_matches_python() {
        assert_eq!(fmt6(1.0), "1.000000");
        assert_eq!(fmt6(2.0), "2.000000");
        // GRO atom line field, negative value (MCH.gro: -0.182)
        assert_eq!(fmt8_3(-0.182), "  -0.182");
        assert_eq!(fmt8_3(0.106), "   0.106");
        assert_eq!(fmt12_6(1.0), "    1.000000");
    }

    #[test]
    fn py_float_str_basics() {
        assert_eq!(py_float_str(0.0), "0.0");
        assert_eq!(py_float_str(1.0), "1.0");
        assert_eq!(py_float_str(-7.1834), "-7.1834");
        assert_eq!(py_float_str(0.5), "0.5");
        // scientific thresholds (Python: str(1e-5) == "1e-05")
        assert_eq!(py_float_str(1e-5), "1e-05");
    }
}
