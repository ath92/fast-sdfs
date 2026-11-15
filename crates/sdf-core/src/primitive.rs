//! Primitive signed distance functions and their local bounds.

use crate::error::SceneError;
use crate::math::{Aabb, Vec3};

/// A closed-form SDF primitive in its own local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Primitive {
    Sphere {
        radius: f64,
    },
    RoundedBox {
        half_extents: Vec3,
        rounding: f64,
    },
    Cylinder {
        radius: f64,
        half_height: f64,
    },
    Torus {
        major: f64,
        minor: f64,
    },
    Plane {
        normal: Vec3,
        offset: f64,
    },
    /// An axis-aligned slab `|p[axis]| <= half_width`, unbounded on the other
    /// two axes. Two intersecting slabs form an infinite beam, which is how the
    /// Menger cross is built without six boxes.
    Slab {
        axis: u8,
        half_width: f64,
    },
}

impl Primitive {
    pub fn sphere(radius: f64) -> Self {
        Self::Sphere { radius }
    }

    pub fn rounded_box(half_extents: Vec3, rounding: f64) -> Self {
        Self::RoundedBox {
            half_extents,
            rounding,
        }
    }

    pub fn cuboid(half_extents: Vec3) -> Self {
        Self::rounded_box(half_extents, 0.0)
    }

    pub fn cylinder(radius: f64, half_height: f64) -> Self {
        Self::Cylinder {
            radius,
            half_height,
        }
    }

    pub fn torus(major: f64, minor: f64) -> Self {
        Self::Torus { major, minor }
    }

    /// A plane whose normal is normalized. A zero normal is kept as-is so
    /// validation can report it instead of silently producing a different scene.
    pub fn plane(normal: Vec3, offset: f64) -> Self {
        let normal = normal.try_normalize().unwrap_or(Vec3::ZERO);
        Self::Plane { normal, offset }
    }

    /// An axis-aligned slab: `axis` 0/1/2 selects x/y/z.
    pub fn slab(axis: u8, half_width: f64) -> Self {
        Self::Slab { axis, half_width }
    }

    pub fn eval(&self, p: Vec3) -> f64 {
        match *self {
            Self::Sphere { radius } => p.length() - radius,
            Self::RoundedBox {
                half_extents,
                rounding,
            } => {
                let q = p.abs() - (half_extents - Vec3::splat(rounding));
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - rounding
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                let dx = (p.x * p.x + p.z * p.z).sqrt() - radius;
                let dy = p.y.abs() - half_height;
                let ox = dx.max(0.0);
                let oy = dy.max(0.0);
                (ox * ox + oy * oy).sqrt() + dx.max(dy).min(0.0)
            }
            Self::Torus { major, minor } => {
                let q = (p.x * p.x + p.z * p.z).sqrt() - major;
                (q * q + p.y * p.y).sqrt() - minor
            }
            Self::Plane { normal, offset } => p.dot(normal) - offset,
            Self::Slab { axis, half_width } => p[axis as usize].abs() - half_width,
        }
    }

    pub fn aabb(&self) -> Aabb {
        match *self {
            Self::Sphere { radius } => Aabb::from_center_half(Vec3::ZERO, Vec3::splat(radius)),
            Self::RoundedBox { half_extents, .. } => {
                Aabb::from_center_half(Vec3::ZERO, half_extents)
            }
            Self::Cylinder {
                radius,
                half_height,
            } => Aabb::from_center_half(Vec3::ZERO, Vec3::new(radius, half_height, radius)),
            Self::Torus { major, minor } => {
                let r = major + minor;
                Aabb::from_center_half(Vec3::ZERO, Vec3::new(r, minor, r))
            }
            Self::Plane { .. } => Aabb::infinite(),
            Self::Slab { axis, half_width } => {
                let mut half = Vec3::splat(f64::INFINITY);
                half[axis as usize] = half_width;
                Aabb::from_center_half(Vec3::ZERO, half)
            }
        }
    }

    /// All primitives are exact or conservative 1-Lipschitz fields.
    pub fn lipschitz(&self) -> f64 {
        1.0
    }

    pub fn validate(&self) -> Result<(), SceneError> {
        match *self {
            Self::Sphere { radius } => {
                if !radius.is_finite() {
                    return Err(SceneError::NonFinite("sphere radius"));
                }
                if radius <= 0.0 {
                    return Err(SceneError::SphereRadius(radius));
                }
            }
            Self::RoundedBox {
                half_extents,
                rounding,
            } => {
                if !half_extents.is_finite() {
                    return Err(SceneError::NonFinite("box half-extents"));
                }
                if half_extents.min_element() <= 0.0 {
                    return Err(SceneError::BoxExtents(half_extents));
                }
                if !rounding.is_finite() {
                    return Err(SceneError::NonFinite("box rounding"));
                }
                if rounding < 0.0 || rounding > half_extents.min_element() {
                    return Err(SceneError::BoxRounding(rounding));
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if !radius.is_finite() || !half_height.is_finite() {
                    return Err(SceneError::NonFinite("cylinder radius/half-height"));
                }
                if radius <= 0.0 || half_height <= 0.0 {
                    return Err(SceneError::Cylinder(radius, half_height));
                }
            }
            Self::Torus { major, minor } => {
                if !major.is_finite() || !minor.is_finite() {
                    return Err(SceneError::NonFinite("torus radii"));
                }
                if major <= 0.0 || minor <= 0.0 {
                    return Err(SceneError::Torus(major, minor));
                }
            }
            Self::Plane { normal, offset } => {
                if !normal.is_finite() || !offset.is_finite() {
                    return Err(SceneError::NonFinite("plane normal/offset"));
                }
                if normal.length_squared() < 1e-24 {
                    return Err(SceneError::PlaneNormal(normal));
                }
            }
            Self::Slab { axis, half_width } => {
                if axis > 2 {
                    return Err(SceneError::SlabAxis(axis));
                }
                if !half_width.is_finite() {
                    return Err(SceneError::NonFinite("slab half-width"));
                }
                if half_width <= 0.0 {
                    return Err(SceneError::SlabWidth(half_width));
                }
            }
        }
        Ok(())
    }
}
