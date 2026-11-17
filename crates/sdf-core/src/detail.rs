//! World-anchored fine patches. Patches replace the complete local field, not
//! individual edits, and remain resident independently of clipmap recenters.
use crate::{Aabb, BrickmapDomain, CellPlanner, EMPTY_SLOT, Node, Vec3};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct DetailPatch {
    pub origin: Vec3,
    pub dims: [u32; 3],
    /// Local detail slots, or EMPTY_SLOT (known empty, not coarse fallback).
    pub cells: Vec<u32>,
}
impl DetailPatch {
    pub fn bounds(&self, brick: f64) -> Aabb {
        Aabb::new(
            self.origin,
            self.origin
                + Vec3::new(
                    self.dims[0] as f64,
                    self.dims[1] as f64,
                    self.dims[2] as f64,
                ) * brick,
        )
    }
}
#[derive(Clone, Debug)]
pub struct DetailBatch {
    pub domain: BrickmapDomain,
    /// (domain-local cell, detail-local slot). Shared bricks are baked once.
    pub cells: Vec<(u32, u32)>,
}
#[derive(Clone, Debug, Default)]
pub struct DetailPlan {
    pub brick_size: f64,
    pub patches: Vec<DetailPatch>,
    pub batches: Vec<DetailBatch>,
    pub slots: usize,
}
impl DetailPlan {
    /// `max_slots` is a hard reservation limit. Fail before allocating GPU
    /// resources rather than silently dropping visible features under pressure.
    pub fn plan(
        scene: &Node,
        regions: &[Aabb],
        brick: f64,
        max_slots: usize,
    ) -> Result<Self, String> {
        if !brick.is_finite() || brick <= 0.0 {
            return Err("invalid detail brick size".into());
        }
        let mut result = Self {
            brick_size: brick,
            ..Self::default()
        };
        if regions.is_empty() {
            return Ok(result);
        }
        let tile = brick * 64.0;
        let domain = BrickmapDomain::new(Vec3::ZERO, 64, brick).map_err(|e| e.to_string())?;
        let mut planner = CellPlanner::new(scene, domain).map_err(|e| e.to_string())?;
        let mut slots = HashMap::<[i64; 3], u32>::new();
        for region in regions {
            if region.is_empty() || !region.min.is_finite() || !region.max.is_finite() {
                return Err("invalid detail region".into());
            }
            // One brick of padding keeps the feature away from replacement seams.
            let bounds = region.expand(brick);
            let lo = (bounds.min / tile).floor().as_i64vec3().to_array();
            let hi = (bounds.max / tile).floor().as_i64vec3().to_array();
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        let origin = Vec3::new(x as f64, y as f64, z as f64) * tile;
                        let domain =
                            BrickmapDomain::new(origin, 64, brick).map_err(|e| e.to_string())?;
                        planner.reseat(domain).map_err(|e| e.to_string())?;
                        let min = ((bounds.min - origin) / brick)
                            .floor()
                            .clamp(Vec3::ZERO, Vec3::splat(63.0))
                            .as_uvec3()
                            .to_array();
                        let max = ((bounds.max - origin) / brick)
                            .floor()
                            .clamp(Vec3::ZERO, Vec3::splat(63.0))
                            .as_uvec3()
                            .to_array();
                        let dims = [
                            max[0] - min[0] + 1,
                            max[1] - min[1] + 1,
                            max[2] - min[2] + 1,
                        ];
                        let mut patch = DetailPatch {
                            origin: origin
                                + Vec3::new(min[0] as f64, min[1] as f64, min[2] as f64) * brick,
                            dims,
                            cells: vec![EMPTY_SLOT; (dims[0] * dims[1] * dims[2]) as usize],
                        };
                        let mut batch = DetailBatch {
                            domain,
                            cells: Vec::new(),
                        };
                        for cell in planner
                            .occupied_in_box(min, max)
                            .map_err(|e| e.to_string())?
                        {
                            let c = [cell % 64, (cell / 64) % 64, cell / 4096];
                            let key = [
                                x * 64 + c[0] as i64,
                                y * 64 + c[1] as i64,
                                z * 64 + c[2] as i64,
                            ];
                            let slot = if let Some(&slot) = slots.get(&key) {
                                slot
                            } else {
                                if slots.len() >= max_slots {
                                    return Err(format!(
                                        "detail needs more than {max_slots} reserved bricks"
                                    ));
                                }
                                let slot = slots.len() as u32;
                                slots.insert(key, slot);
                                batch.cells.push((cell, slot));
                                slot
                            };
                            let local = (c[0] - min[0])
                                + dims[0] * ((c[1] - min[1]) + dims[1] * (c[2] - min[2]));
                            patch.cells[local as usize] = slot;
                        }
                        result.patches.push(patch);
                        if !batch.cells.is_empty() {
                            result.batches.push(batch);
                        }
                    }
                }
            }
        }
        result.slots = slots.len();
        Ok(result)
    }
}
