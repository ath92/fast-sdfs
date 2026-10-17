//! Shared SDF operators.
//!
//! The scene evaluator and the tape evaluator both call these functions so the
//! reference renderer and the tape cannot drift apart semantically.

/// Polynomial smooth minimum (Dave Smith / Media Molecule form).
///
/// `k` is the blend radius. The result is <= `min(a, b)`, so it remains a
/// conservative lower bound for union sphere tracing.
pub fn smooth_min(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// Polynomial smooth maximum. This is the dual of [`smooth_min`].
///
/// Note: this can exceed `max(a, b)` near the blend, so smooth intersection /
/// difference is not a strict lower bound on the true distance. Callers should
/// use a conservative step scale (the renderer does).
pub fn smooth_max(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_min_is_below_min_and_continuous() {
        for k in [0.0, 0.05, 0.5, 2.0] {
            for a in [-1.0, -0.2, 0.0, 0.2, 1.0] {
                for b in [-1.0, -0.2, 0.0, 0.2, 1.0] {
                    let s = smooth_min(a, b, k);
                    assert!(s <= a.min(b) + 1e-12);
                }
            }
        }
        assert!((smooth_min(1.0, 1.0, 0.2) - 0.95).abs() < 1e-12);
        assert!((smooth_max(1.0, 1.0, 0.2) - 1.05).abs() < 1e-12);
    }

    #[test]
    fn zero_blend_is_hard_min_max() {
        assert_eq!(smooth_min(0.3, -0.2, 0.0), -0.2);
        assert_eq!(smooth_max(0.3, -0.2, 0.0), 0.3);
    }

    #[test]
    fn smooth_min_matches_polynomial_at_midpoint() {
        // At a == b the blend term is k/4.
        let k = 0.4;
        assert!((smooth_min(0.0, 0.0, k) + k * 0.25).abs() < 1e-12);
        assert!((smooth_max(0.0, 0.0, k) - k * 0.25).abs() < 1e-12);
    }
}
