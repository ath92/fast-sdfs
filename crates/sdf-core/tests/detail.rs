use sdf_core::detail::DetailPlan;
use sdf_core::{EMPTY_SLOT, LargeWorld, LargeWorldParams, Node, Vec3};

#[test]
fn overlapping_negative_world_patches_share_slots_and_preserve_full_csg() {
    let rail = Node::translate(
        Vec3::new(-16.0, 0.5, -0.1),
        Node::cuboid(Vec3::new(2.0, 0.04, 0.04)),
    );
    let bounds = rail.aabb();
    let plan = DetailPlan::plan(&rail, &[bounds, bounds], 0.25, 8192).unwrap();
    let single = DetailPlan::plan(&rail, &[bounds], 0.25, 8192).unwrap();
    assert_eq!(plan.slots, single.slots);
    assert_eq!(
        plan.batches.iter().map(|b| b.cells.len()).sum::<usize>(),
        plan.slots
    );
    assert!(plan.patches.len() >= 4, "crosses world tile boundaries");
    for patch in &plan.patches {
        assert_eq!((patch.origin / 0.25).fract(), Vec3::ZERO);
        assert!(
            patch
                .cells
                .iter()
                .all(|&s| s == EMPTY_SLOT || (s as usize) < plan.slots)
        );
    }
    // A completely removed feature still owns its replacement region. Empty
    // detail must suppress coarse artifacts rather than reveal the source edit.
    let cut = Node::difference(
        rail,
        Node::translate(Vec3::new(-16.0, 0.5, -0.1), Node::cuboid(Vec3::splat(4.0))),
    );
    let removed = DetailPlan::plan(&cut, &[bounds], 0.25, 8192).unwrap();
    assert_eq!(removed.slots, 0);
    assert!(!removed.patches.is_empty());
}

#[test]
fn detail_reservation_is_bounded_and_world_tags_cover_the_thin_band() {
    let scene = Node::sphere(1.0);
    assert!(DetailPlan::plan(&scene, &[scene.aabb()], 0.25, 1).is_err());
    let world = LargeWorld::generate(LargeWorldParams::default());
    assert_eq!(world.detail_regions.len(), world.counts.thin);
    let plan =
        DetailPlan::plan(&world.edits.to_node(), &world.detail_regions, 0.25, 131072).unwrap();
    assert!(plan.slots > 0 && plan.slots < 131072);
}
