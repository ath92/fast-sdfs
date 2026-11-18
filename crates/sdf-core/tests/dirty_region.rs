use sdf_core::bake::prune_domain;
use sdf_core::dirty_region::{DirtyCellBox, DirtyRegionError, project_dirty_regions};
use sdf_core::{Aabb, BRICK_GRID, BrickmapDomain, Vec3};

fn domain(origin: Vec3, brick_size: f64) -> BrickmapDomain {
    BrickmapDomain::new(origin, BRICK_GRID, brick_size).unwrap()
}

fn point(at: Vec3) -> Aabb {
    Aabb::new(at, at)
}

fn assert_matches_brute_force(domain: &BrickmapDomain, influences: &[Aabb]) -> usize {
    let projected = project_dirty_regions(domain, influences).unwrap();
    let mut selected = vec![false; domain.capacity()];
    for region in projected {
        for axis in 0..3 {
            assert!(region.min[axis] <= region.max[axis]);
            assert!(region.max[axis] < domain.cells());
        }
        for z in region.min[2]..=region.max[2] {
            for y in region.min[1]..=region.max[1] {
                for x in region.min[0]..=region.max[0] {
                    let cell = domain.index(x, y, z) as usize;
                    assert!(!selected[cell], "duplicate cell ({x}, {y}, {z})");
                    selected[cell] = true;
                }
            }
        }
    }
    for (cell, &selected) in selected.iter().enumerate() {
        let prune_box = prune_domain(domain, cell as u32);
        let expected = influences
            .iter()
            .any(|influence| influence.intersects(&prune_box));
        assert_eq!(selected, expected, "cell {cell}, bounds {prune_box:?}");
    }
    selected.into_iter().filter(|selected| *selected).count()
}

#[test]
fn margin_and_shared_faces_are_closed_at_negative_coordinates() {
    let domain = domain(Vec3::splat(-56.0), 1.75);
    let left = domain.index(30, 31, 31);
    let at = Vec3::new(prune_domain(&domain, left).max.x, 0.0, 0.0);
    assert!(at.x < 0.0);
    assert_eq!(
        project_dirty_regions(&domain, &[point(at)]).unwrap(),
        vec![DirtyCellBox {
            min: [30, 31, 31],
            max: [32, 32, 32],
        }],
    );
    assert_eq!(
        project_dirty_regions(&domain, &[point(Vec3::new(at.x.next_up(), at.y, at.z))]).unwrap(),
        vec![DirtyCellBox {
            min: [31, 31, 31],
            max: [32, 32, 32],
        }],
    );
}

#[test]
fn clips_to_expanded_grid_without_selecting_off_window_edits() {
    let domain = domain(Vec3::splat(-56.0), 1.75);
    let edge = prune_domain(&domain, 0).min.x;
    let outside = point(Vec3::new(edge.next_down(), 0.0, 0.0));
    assert!(
        project_dirty_regions(&domain, &[outside])
            .unwrap()
            .is_empty()
    );
    let touching = point(Vec3::new(edge, 0.0, 0.0));
    assert_eq!(
        project_dirty_regions(&domain, &[touching]).unwrap(),
        vec![DirtyCellBox {
            min: [0, 31, 31],
            max: [0, 32, 32],
        }],
    );
    let crossing = Aabb::from_center_half(domain.aabb().max - Vec3::splat(0.125), Vec3::splat(2.0));
    assert_matches_brute_force(&domain, &[touching, outside, crossing]);
}

#[test]
fn overlapping_and_disjoint_move_regions_match_brute_force_at_multiple_resolutions() {
    let old = Aabb::from_center_half(Vec3::new(-4.0, 0.0, -1.0), Vec3::splat(0.6));
    let new = Aabb::from_center_half(Vec3::new(4.0, 0.0, -1.0), Vec3::splat(0.6));
    let overlap = Aabb::from_center_half(Vec3::new(-4.2, 0.6, -0.9), Vec3::splat(0.5));
    let notch = Aabb::from_center_half(Vec3::new(-3.4, 0.6, -1.3), Vec3::splat(0.4));
    let influences = [old, new, overlap, old, notch];
    let fine = domain(Vec3::splat(-8.0), 0.25);
    let coarse = domain(Vec3::splat(-32.0), 1.0);
    for domain in [&fine, &coarse] {
        let just_move = project_dirty_regions(domain, &[old, new]).unwrap();
        assert_eq!(just_move.len(), 2);
        assert!(just_move[0].max[0] + 1 < just_move[1].min[0]);
    }
    let fine_count = assert_matches_brute_force(&fine, &influences);
    let coarse_count = assert_matches_brute_force(&coarse, &influences);
    assert!(fine_count > coarse_count);
}

#[test]
fn rejects_invalid_bounds_and_reports_the_input_index() {
    let domain = domain(Vec3::ZERO, 1.0);
    let valid = point(Vec3::ONE);
    assert!(project_dirty_regions(&domain, &[]).unwrap().is_empty());
    for invalid in [
        Aabb::empty(),
        Aabb::infinite(),
        Aabb::new(Vec3::ONE, Vec3::ZERO),
        point(Vec3::splat(f64::NAN)),
    ] {
        assert_eq!(
            project_dirty_regions(&domain, &[valid, invalid]),
            Err(DirtyRegionError::InvalidInfluence { index: 1 }),
        );
    }
    let overflowing_domain = BrickmapDomain::new(Vec3::ZERO, BRICK_GRID, f64::MAX).unwrap();
    assert_eq!(
        project_dirty_regions(&overflowing_domain, &[valid]),
        Err(DirtyRegionError::InvalidDomain),
    );
}
