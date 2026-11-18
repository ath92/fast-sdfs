//! Small f64 math layer used by the CPU reference implementation.
//!
//! The renderer will eventually use f32 on the GPU; the CPU side stays f64 so it
//! can act as the correctness oracle.

pub use glam::{DMat4, DQuat, DVec3};

pub type Vec3 = DVec3;
pub type Mat4 = DMat4;
pub type Quat = DQuat;

/// Conservative axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f64::INFINITY),
            max: Vec3::splat(f64::NEG_INFINITY),
        }
    }

    pub fn infinite() -> Self {
        Self {
            min: Vec3::splat(f64::NEG_INFINITY),
            max: Vec3::splat(f64::INFINITY),
        }
    }

    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    pub fn from_center_half(center: Vec3, half_extents: Vec3) -> Self {
        Self {
            min: center - half_extents,
            max: center + half_extents,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    pub fn is_finite(&self) -> bool {
        self.min.is_finite() && self.max.is_finite()
    }

    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn intersection(&self, other: &Self) -> Self {
        Self {
            min: self.min.max(other.min),
            max: self.max.min(other.max),
        }
    }

    pub fn expand(&self, amount: f64) -> Self {
        if self.is_empty() {
            return *self;
        }
        Self {
            min: self.min - Vec3::splat(amount),
            max: self.max + Vec3::splat(amount),
        }
    }

    /// Overlap test. Empty boxes never intersect anything.
    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    pub fn contains(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.y >= self.min.y
            && p.z >= self.min.z
            && p.x <= self.max.x
            && p.y <= self.max.y
            && p.z <= self.max.z
    }

    /// Euclidean distance between two closed boxes; zero when they overlap or
    /// touch. An empty box is at distance zero from everything so callers that
    /// do not special-case it stay conservative.
    pub fn distance_to(&self, other: &Self) -> f64 {
        if self.is_empty() || other.is_empty() {
            return 0.0;
        }
        let dx = (other.min.x - self.max.x).max(self.min.x - other.max.x);
        let dy = (other.min.y - self.max.y).max(self.min.y - other.max.y);
        let dz = (other.min.z - self.max.z).max(self.min.z - other.max.z);
        let dx = dx.max(0.0);
        let dy = dy.max(0.0);
        let dz = dz.max(0.0);
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    pub fn surface_area(&self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let s = self.size();
        2.0 * (s.x * s.y + s.y * s.z + s.z * s.x)
    }

    /// Transform the eight corners and take the new AABB.
    ///
    /// Infinite or empty boxes stay infinite/empty: transforming an infinite box
    /// would otherwise produce NaNs from `inf * 0`.
    pub fn transform(&self, m: &Mat4) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        if !self.is_finite() {
            return Self::infinite();
        }

        let corners = [
            Vec3::new(self.min.x, self.min.y, self.min.z),
            Vec3::new(self.max.x, self.min.y, self.min.z),
            Vec3::new(self.min.x, self.max.y, self.min.z),
            Vec3::new(self.max.x, self.max.y, self.min.z),
            Vec3::new(self.min.x, self.min.y, self.max.z),
            Vec3::new(self.max.x, self.min.y, self.max.z),
            Vec3::new(self.min.x, self.max.y, self.max.z),
            Vec3::new(self.max.x, self.max.y, self.max.z),
        ];

        let mut out = Self::empty();
        for c in corners {
            let p = m.transform_point3(c);
            out = Self {
                min: out.min.min(p),
                max: out.max.max(p),
            };
        }
        out
    }
}

/// Local-to-world transform represented as translate * rotate * scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform {
    pub fn identity() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    pub fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            ..Self::identity()
        }
    }

    pub fn from_rotation(rotation: Quat) -> Self {
        Self {
            rotation,
            ..Self::identity()
        }
    }

    pub fn from_scale(scale: Vec3) -> Self {
        Self {
            scale,
            ..Self::identity()
        }
    }

    pub fn from_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    pub fn world_to_local_mat4(&self) -> Option<Mat4> {
        Some(self.to_mat4().inverse())
    }

    /// Transform a world-space point into the local space of this node.
    pub fn world_to_local_point(&self, p: Vec3) -> Vec3 {
        self.rotation.inverse().mul_vec3(p - self.translation) / self.scale
    }

    pub fn is_finite(&self) -> bool {
        self.translation.is_finite()
            && self.scale.is_finite()
            && self.rotation.to_array().iter().all(|v| v.is_finite())
    }
}

/// A ray with a normalized direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        Self { origin, dir }
    }

    pub fn at(&self, t: f64) -> Vec3 {
        self.origin + self.dir * t
    }
}
