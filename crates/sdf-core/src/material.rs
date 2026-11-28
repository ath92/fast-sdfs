//! World-space albedo volumes sampled at the final shaded hit.

use crate::{Aabb, Vec3};

/// Shape of the uncut material volume. The shaded geometry can expose any
/// section through it, including the interiors of CSG cuts.
#[derive(Clone, Copy, Debug)]
pub enum MaterialShape {
    Solid { bounds: Aabb },
    Box { rounding: f64 },
    Drum { rounding: f64 },
    Sphere,
    Gable,
}

/// Eight colours ordered from the exterior to the core, in display RGB.
pub type ShellColours = [u32; 8];

/// An authored material volume. Later regions take precedence where they overlap.
#[derive(Clone, Copy, Debug)]
pub struct MaterialRegion {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub shape: MaterialShape,
    pub yaw: f64,
    pub min_y: f64,
    /// Depth spanned by the palette. Zero means a solid colour.
    pub depth: f64,
    pub colours: ShellColours,
}

impl MaterialRegion {
    /// Construct a box of solid colour from `0xRRGGBB`.
    pub fn from_rgb(bounds: Aabb, rgb: u32) -> Self {
        Self::shell(
            Vec3::ZERO,
            Vec3::ZERO,
            MaterialShape::Solid { bounds },
            0.0,
            [rgb; 8],
        )
    }

    pub fn shell(
        center: Vec3,
        half_extents: Vec3,
        shape: MaterialShape,
        depth: f64,
        colours: ShellColours,
    ) -> Self {
        Self {
            center,
            half_extents,
            shape,
            yaw: 0.0,
            min_y: f64::NEG_INFINITY,
            depth,
            colours,
        }
    }

    /// Allow for the small surface displacement in discretized fields.
    fn surface_tolerance(&self) -> f64 {
        if self.depth > 0.0 {
            (0.18 * self.half_extents.min_element()).clamp(0.025, 0.18)
        } else {
            0.0
        }
    }

    fn colour_at(&self, point: Vec3) -> Option<u32> {
        if let MaterialShape::Solid { bounds } = self.shape {
            return bounds.contains(point).then_some(self.colours[0]);
        }
        let local = point - self.center;
        let half = self.half_extents;
        let padding = self.surface_tolerance();
        if point.y < self.min_y || local.y.abs() > half.y + padding {
            return None;
        }
        let (sin, cos) = self.yaw.sin_cos();
        let p = Vec3::new(
            local.x * cos - local.z * sin,
            local.y,
            local.x * sin + local.z * cos,
        );
        if (p.abs() - half).max_element() > padding {
            return None;
        }
        let (field, depth) = match self.shape {
            MaterialShape::Solid { .. } => unreachable!("solid regions are handled above"),
            MaterialShape::Box { rounding } => {
                let q = p.abs() - (half - Vec3::splat(rounding));
                let field = q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - rounding;
                (field, -field)
            }
            MaterialShape::Drum { rounding } => {
                let radius = p.x.hypot(p.z);
                let x = radius - (half.x - rounding);
                let y = p.y.abs() - (half.y - rounding);
                let field = x.max(0.0).hypot(y.max(0.0)) + x.max(y).min(0.0) - rounding;
                // Compress the shells vertically to match a cake's proportions.
                // Rounded contours turn back into the centre near the caps.
                let radial = radius / half.x;
                let vertical = p.y.abs() / half.y;
                let level = (radial.powi(4) + vertical.powi(4)).sqrt().sqrt();
                (field, (1.0 - level) * half.x)
            }
            MaterialShape::Sphere => {
                let field = p.length() - half.x;
                (field, -field)
            }
            MaterialShape::Gable => {
                let slope = 2.0 * half.y / half.x;
                let pitched = (p.x.abs() * slope + p.y - half.y) / (1.0 + slope * slope).sqrt();
                let field = pitched.max(-p.y - half.y).max(p.z.abs() - half.z);
                (field, -field)
            }
        };
        if field > padding {
            return None;
        }
        let layer = if self.depth > 0.0 {
            ((depth / self.depth).clamp(0.0, 1.0) * 8.0) as usize
        } else {
            0
        };
        Some(self.colours[layer.min(7)])
    }
}

pub fn material_at(regions: &[MaterialRegion], point: Vec3) -> Option<Vec3> {
    regions
        .iter()
        .rev()
        .find_map(|region| region.colour_at(point))
        .map(|rgb| {
            let linear = |shift: u32| (f64::from((rgb >> shift) & 255) / 255.0).powf(2.2);
            Vec3::new(linear(16), linear(8), linear(0))
        })
}
