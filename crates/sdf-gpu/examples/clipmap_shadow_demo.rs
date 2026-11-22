//! Minimal sun-shadow visual check: a ground box with a sphere above it.
//!
//! Writes three images under `artifacts/`:
//! - `clipmap_shadow_demo_off.ppm` — current clay shading, no shadows
//! - `clipmap_shadow_demo_on.ppm` — same view with the single visibility ray
//! - `clipmap_shadow_demo_mask.ppm` — sun visibility as black/white
//!
//! ```text
//! cargo run --release -p sdf-gpu --example clipmap_shadow_demo
//! ```

use std::fs;

use sdf_core::clipmap::{Clipmap, ClipmapConfig, ClipmapPlan, Coverage, atlas_capacity};
use sdf_core::{Camera, EditIndex, EditList, Node, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, ShadowSettings};

fn main() -> Result<(), String> {
    let ctx = GpuContext::new_metal().map_err(|error| format!("Metal: {error}"))?;
    let scene = Node::union([
        Node::translate(
            Vec3::new(0.0, -1.0, 0.0),
            Node::cuboid(Vec3::new(6.0, 1.0, 6.0)),
        ),
        Node::translate(Vec3::new(-1.0, 1.0, 0.0), Node::sphere(1.0)),
    ]);
    let list = EditList::from_node(&scene).map_err(|error| format!("flatten: {error}"))?;
    let index = EditIndex::build(&list);
    let clipmap = Clipmap::around(
        ClipmapConfig {
            base_extent: 16.0,
            levels: 3,
            coverage: Coverage::FullNested,
            ..ClipmapConfig::default()
        },
        Vec3::ZERO,
    )
    .map_err(|error| format!("clipmap: {error}"))?;
    let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512))
        .map_err(|error| format!("plan: {error}"))?;
    let width = 960;
    let height = 540;
    let settings = RenderSettings {
        width: width as usize,
        height: height as usize,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 100.0,
    };
    let camera = Camera::new(
        Vec3::new(4.5, 4.0, 7.0),
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::Y,
        45.0_f64.to_radians(),
    );
    let mut renderer = ClipmapRenderer::new(
        ctx.device(),
        ctx.queue(),
        &list,
        &index,
        plan,
        ClipmapRenderConfig {
            width,
            height,
            atlas_side: 512,
            step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
            normals: sdf_gpu::ClipmapNormalSource::default(),
        },
    )
    .map_err(|error| format!("renderer: {error}"))?;
    renderer.build().map_err(|error| format!("bake: {error}"))?;

    fs::create_dir_all("artifacts").map_err(|error| format!("artifacts: {error}"))?;

    renderer.set_shadows(false);
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .map_err(|error| format!("off render: {error}"))?;
    let off = renderer
        .read_frame()
        .map_err(|error| format!("off read: {error}"))?;
    fs::write("artifacts/clipmap_shadow_demo_off.ppm", off.image.to_ppm())
        .map_err(|error| format!("off write: {error}"))?;

    renderer.set_shadow_settings(ShadowSettings {
        enabled: true,
        ..ShadowSettings::default()
    });
    renderer
        .render(&camera, &settings, DebugView::Shaded)
        .map_err(|error| format!("on render: {error}"))?;
    let on = renderer
        .read_frame()
        .map_err(|error| format!("on read: {error}"))?;
    fs::write("artifacts/clipmap_shadow_demo_on.ppm", on.image.to_ppm())
        .map_err(|error| format!("on write: {error}"))?;

    renderer
        .render(&camera, &settings, DebugView::Shadow)
        .map_err(|error| format!("mask render: {error}"))?;
    let mask = renderer
        .read_frame()
        .map_err(|error| format!("mask read: {error}"))?;
    fs::write(
        "artifacts/clipmap_shadow_demo_mask.ppm",
        mask.image.to_ppm(),
    )
    .map_err(|error| format!("mask write: {error}"))?;

    println!("wrote artifacts/clipmap_shadow_demo_{{off,on,mask}}.ppm at {width}x{height}");
    Ok(())
}
