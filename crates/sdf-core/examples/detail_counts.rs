use sdf_core::detail::DetailPlan;
use sdf_core::{LargeWorld, LargeWorldParams};
fn main() -> Result<(), String> {
    let world = LargeWorld::generate(LargeWorldParams::default());
    let start = std::time::Instant::now();
    let plan = DetailPlan::plan(&world.edits.to_node(), &world.detail_regions, 0.25, 131072)?;
    println!(
        "{} regions, {} patches, {} bricks, {:.2} MiB maps, {:.0} ms planning",
        world.detail_regions.len(),
        plan.patches.len(),
        plan.slots,
        plan.patches
            .iter()
            .map(|p| p.cells.len() * 4)
            .sum::<usize>() as f64
            / 1048576.0,
        start.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}
