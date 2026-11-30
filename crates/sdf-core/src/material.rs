//! World-space albedo volumes sampled at the final shaded hit.
//!
//! Authored volumes do not have to cover the whole scene. Geometry the author
//! never painted — a brushed blob, a new sphere — borrows the paint of the
//! volume whose bounds are nearest, so it reads as part of the world instead of
//! falling back to the renderer's plain clay.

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

    /// Point in the region's yawed frame.
    fn local_point(&self, point: Vec3) -> Vec3 {
        let local = point - self.center;
        let (sin, cos) = self.yaw.sin_cos();
        Vec3::new(
            local.x * cos - local.z * sin,
            local.y,
            local.x * sin + local.z * cos,
        )
    }

    /// Signed field and palette depth inside a shell volume. `None` for the
    /// solid volumes, which are painted by bounds alone.
    fn shell_sample(&self, point: Vec3) -> Option<(f64, f64)> {
        let half = self.half_extents;
        let p = self.local_point(point);
        let sample = match self.shape {
            MaterialShape::Solid { .. } => return None,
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
        Some(sample)
    }

    fn palette_layer(&self, depth: f64) -> usize {
        if self.depth > 0.0 {
            ((depth / self.depth).clamp(0.0, 1.0) * 8.0) as usize
        } else {
            0
        }
    }

    fn colour_at(&self, point: Vec3) -> Option<u32> {
        if let MaterialShape::Solid { bounds } = self.shape {
            return bounds.contains(point).then_some(self.colours[0]);
        }
        let padding = self.surface_tolerance();
        if point.y < self.min_y {
            return None;
        }
        let p = self.local_point(point);
        let half = self.half_extents;
        if p.y.abs() > half.y + padding || (p.abs() - half).max_element() > padding {
            return None;
        }
        let (field, depth) = self.shell_sample(point)?;
        if field > padding {
            return None;
        }
        Some(self.colours[self.palette_layer(depth).min(7)])
    }

    /// Distance from `point` to the volume's bounds: zero inside, metres
    /// outside. Only the nearest volume matters, so rounding and the palette
    /// depth are ignored.
    fn distance_to_bounds(&self, point: Vec3) -> f64 {
        let outside = match self.shape {
            MaterialShape::Solid { bounds } => (bounds.min - point).max(point - bounds.max),
            _ => self.local_point(point).abs() - self.half_extents,
        };
        outside.max(Vec3::ZERO).length()
    }

    /// Paint for a point outside every authored volume: the nearest volume's
    /// outer palette colour, sampled through the same shell formula it uses.
    fn colour_beyond(&self, point: Vec3) -> u32 {
        match self.shell_sample(point) {
            Some((_, depth)) => self.colours[self.palette_layer(depth).min(7)],
            None => self.colours[0],
        }
    }
}

pub fn material_at(regions: &[MaterialRegion], point: Vec3) -> Option<Vec3> {
    let rgb = regions
        .iter()
        .rev()
        .find_map(|region| region.colour_at(point))
        .or_else(|| {
            // Nothing covers this point: borrow from the nearest volume. Ties
            // go to the later region, matching the paint precedence.
            regions
                .iter()
                .rev()
                .min_by(|a, b| {
                    a.distance_to_bounds(point)
                        .total_cmp(&b.distance_to_bounds(point))
                })
                .map(|region| region.colour_beyond(point))
        })?;
    let linear = |shift: u32| (f64::from((rgb >> shift) & 255) / 255.0).powf(2.2);
    Some(Vec3::new(linear(16), linear(8), linear(0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: u32 = 0xff0000;
    const GREEN: u32 = 0x00ff00;

    fn drum(center: Vec3, half: Vec3, rgb: u32) -> MaterialRegion {
        MaterialRegion::shell(
            center,
            half,
            MaterialShape::Drum { rounding: 0.3 },
            half.x,
            [rgb; 8],
        )
    }

    fn linear(rgb: u32) -> Vec3 {
        let channel = |shift: u32| (f64::from((rgb >> shift) & 255) / 255.0).powf(2.2);
        Vec3::new(channel(16), channel(8), channel(0))
    }

    #[test]
    fn empty_palette_paints_nothing() {
        assert!(material_at(&[], Vec3::ZERO).is_none());
    }

    #[test]
    fn unpainted_points_borrow_the_nearest_volume() {
        let regions = [
            drum(Vec3::ZERO, Vec3::new(4.0, 1.0, 4.0), RED),
            drum(Vec3::new(20.0, 0.0, 0.0), Vec3::new(4.0, 1.0, 4.0), GREEN),
        ];
        // Both points are well outside every volume, and the authored geometry
        // there is not covered at all.
        assert_eq!(
            material_at(&regions, Vec3::new(0.0, 10.0, 0.0)),
            Some(linear(RED))
        );
        assert_eq!(
            material_at(&regions, Vec3::new(20.0, 10.0, 0.0)),
            Some(linear(GREEN))
        );
    }

    #[test]
    fn nearest_ties_prefer_the_later_region() {
        let regions = [
            drum(Vec3::ZERO, Vec3::new(4.0, 1.0, 4.0), RED),
            drum(Vec3::ZERO, Vec3::new(4.0, 1.0, 4.0), GREEN),
        ];
        assert_eq!(
            material_at(&regions, Vec3::new(0.0, 6.0, 0.0)),
            Some(linear(GREEN))
        );
    }

    #[test]
    fn borrowing_ignores_the_paint_floor() {
        // Props are floored at the frosting so paint cannot leak underneath it.
        // Geometry above that floor still borrows their colour.
        let mut region = drum(Vec3::ZERO, Vec3::new(4.0, 2.0, 4.0), GREEN);
        region.min_y = 5.0;
        assert_eq!(
            material_at(&[region], Vec3::new(0.0, 1.0, 0.0)),
            Some(linear(GREEN))
        );
    }
}
