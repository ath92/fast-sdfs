//! Compare streaming with fully resolved reference frames. Set
//! `SDF_SCENE=large_world` for the 1,503-edit world.
//! Uses blocking readback for each primary-hit frame, outside the viewer.

use std::collections::{HashMap, HashSet};

use sdf_core::clipmap::{
    Clipmap, ClipmapConfig, ClipmapPlan, Coverage, DEFAULT_BASE_EXTENT, DEFAULT_LEVEL_COUNT,
    WORLD_PAGE_MOVING_LEVELS,
};
use sdf_core::fbm_world::{CLIPMAP_BASE_EXTENT, CLIPMAP_LEVELS, FbmWorld, FbmWorldParams};
use sdf_core::{Camera, EditIndex, LargeWorld, LargeWorldParams, RenderSettings, Vec3};
use sdf_gpu::{ClipmapRenderConfig, ClipmapRenderer, DebugView, GpuContext, GpuFrame, PrimaryHit};

const STOP_FRAME: usize = 120;
const CHECKPOINTS: [usize; 15] = [
    0, 29, 59, 89, 119, STOP_FRAME, 121, 122, 124, 128, 136, 152, 184, 248, 376,
];
const SPRINT_CHECKPOINTS: &[usize] = &[
    0, 29, 59, 89, 119, 140, 149, 150, 151, 179, 209, 239, 269, 285, 340, 480,
];
const TELEPORT_CHECKPOINTS: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 128, 240];
const HOLD_CHECKPOINTS: &[usize] = &[STOP_FRAME - 1, STOP_FRAME + 90];

#[derive(Clone, Copy)]
enum Route {
    StopTurn,
    SprintReturn,
    SprintHold,
    Teleport,
}

impl Route {
    fn camera(self, frame: usize, eye: Vec3, forward: Vec3, teleport_distance: f64) -> Camera {
        let reversed = Vec3::new(-forward.x, forward.y, -forward.z);
        let (eye, heading) = match self {
            Self::StopTurn => (
                eye + forward * ((frame + 1).min(STOP_FRAME) as f64 * 0.1),
                if frame < STOP_FRAME {
                    forward
                } else {
                    reversed
                },
            ),
            Self::SprintHold => (
                eye + forward * ((frame + 1).min(STOP_FRAME) as f64 * 32.0 / 60.0),
                forward,
            ),
            Self::SprintReturn => {
                let travel = (frame + 1)
                    .min(STOP_FRAME)
                    .saturating_sub((frame + 1).saturating_sub(150).min(STOP_FRAME));
                (
                    eye + forward * (travel as f64 * 32.0 / 60.0),
                    if frame < 150 { forward } else { reversed },
                )
            }
            // Start beyond the reach of any moving window, then jump to a
            // playable position the fixed fallback already covers.
            Self::Teleport if frame == 0 => (eye - Vec3::X * teleport_distance, forward),
            Self::Teleport => (eye, forward),
        };
        Camera::new(eye, eye + heading, Vec3::Y, 45.0_f64.to_radians())
    }
}

#[derive(Default)]
struct FrameDelta {
    rgb: usize,
    depth: usize,
    silhouette: usize,
}

struct HoldSample {
    frame: usize,
    lattice: Clipmap,
    displayed: Option<FrameDelta>,
    hard_switch: Option<FrameDelta>,
    region_level: Option<u32>,
    origin_publish: bool,
    pending: usize,
}

impl FrameDelta {
    fn compare(previous: &GpuFrame, current: &GpuFrame) -> Self {
        let rgb = previous
            .image
            .pixels
            .chunks_exact(3)
            .zip(current.image.pixels.chunks_exact(3))
            .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 16))
            .count();
        let mut delta = Self {
            rgb,
            ..Self::default()
        };
        for (i, (&before, &after)) in previous
            .gbuffer
            .hit
            .iter()
            .zip(&current.gbuffer.hit)
            .enumerate()
        {
            delta.silhouette += usize::from(before != after);
            delta.depth += usize::from(
                before != 0
                    && after != 0
                    && (previous.gbuffer.depth[i] - current.gbuffer.depth[i]).abs() > 0.02,
            );
        }
        delta
    }
}

struct Checkpoint {
    frame: usize,
    camera: Camera,
    pending: usize,
    camera_pending: bool,
    focus_error: f64,
    fine_origin_error: [f64; 2],
    page_reuses: u64,
    hits: Vec<Option<PrimaryHit>>,
}

#[derive(Default)]
struct CoverageCounts {
    fresh_surface: u32,
    coarser: u32,
    missing: u32,
    fresh_l01: u32,
    coarser_l01: u32,
    miss_l01: u32,
}

fn compare(fresh: &[Option<PrimaryHit>], streamed: &[Option<PrimaryHit>]) -> CoverageCounts {
    assert_eq!(fresh.len(), streamed.len());
    let mut counts = CoverageCounts::default();
    for (fresh, streamed) in fresh.iter().zip(streamed) {
        let Some(fresh) = fresh else { continue };
        let near = u32::from(fresh.level <= 1);
        counts.fresh_surface += 1;
        counts.fresh_l01 += near;
        match streamed {
            Some(hit) if hit.level > fresh.level => {
                counts.coarser += 1;
                counts.coarser_l01 += near;
            }
            None => {
                counts.missing += 1;
                counts.miss_l01 += near;
            }
            _ => {}
        }
    }
    counts
}

fn main() -> Result<(), String> {
    let (route, sample_frames): (Route, &[usize]) = match std::env::args().nth(1).as_deref() {
        None | Some("stop-turn") => (Route::StopTurn, &CHECKPOINTS),
        Some("sprint-return") => (Route::SprintReturn, SPRINT_CHECKPOINTS),
        Some("sprint-hold") => (Route::SprintHold, HOLD_CHECKPOINTS),
        Some("teleport") => (Route::Teleport, TELEPORT_CHECKPOINTS),
        Some(name) => {
            return Err(format!(
                "unknown route {name:?}, expected stop-turn, sprint-return, sprint-hold or teleport"
            ));
        }
    };
    let world_pages = std::env::var("SDF_STREAM_WORLD_PAGES").as_deref() == Ok("1");
    let fixed_fallback = std::env::var("SDF_STREAM_FIXED_FALLBACK").as_deref() == Ok("1");
    let ctx = GpuContext::new_metal()?;
    let (edits, pose, summary, base_extent, levels) =
        if std::env::var("SDF_SCENE").as_deref() == Ok("large_world") {
            let world = LargeWorld::generate(LargeWorldParams::default());
            let summary = world.summary();
            (
                world.edits,
                world.poses[0],
                summary,
                DEFAULT_BASE_EXTENT,
                DEFAULT_LEVEL_COUNT,
            )
        } else {
            let world = FbmWorld::generate(FbmWorldParams::default());
            let summary = world.summary();
            (
                world.edits,
                world.poses[0],
                summary,
                CLIPMAP_BASE_EXTENT,
                CLIPMAP_LEVELS,
            )
        };
    let scene = edits.to_node();
    let region_levels = match std::env::var("SDF_STREAM_REGION_LEVELS") {
        Ok(value) => value
            .parse::<u32>()
            .ok()
            .filter(|&count| count <= levels)
            .ok_or("SDF_STREAM_REGION_LEVELS exceeds the moving level count")?,
        Err(_) => 4,
    };
    let reference_config = ClipmapConfig {
        base_extent,
        levels,
        coverage: if region_levels == 0 {
            Coverage::Ring
        } else {
            Coverage::RingRegions(region_levels)
        },
        focus_bias: 0.1,
        ..ClipmapConfig::default()
    };
    let streaming_config = if world_pages {
        ClipmapConfig {
            levels: WORLD_PAGE_MOVING_LEVELS,
            coverage: Coverage::RingRegions(WORLD_PAGE_MOVING_LEVELS),
            ..reference_config
        }
    } else {
        reference_config
    };
    let settings = RenderSettings {
        width: 320,
        height: 180,
        max_steps: 256,
        epsilon: 1e-3,
        max_distance: 2100.0,
    };
    let render_config = ClipmapRenderConfig {
        width: settings.width as u32,
        height: settings.height as u32,
        step_scale: 1.0 / scene.lipschitz().max(1.0) as f32,
        ..ClipmapRenderConfig::default()
    };
    let forward = (pose.target - pose.eye).normalize();
    let coarsest_extent = base_extent * 2_f64.powi(streaming_config.levels as i32 - 1);
    let teleport_distance = (coarsest_extent * 0.67).max(700.0);
    let initial_eye = if matches!(route, Route::Teleport) {
        route.camera(0, pose.eye, forward, teleport_distance).eye
    } else {
        pose.eye
    };
    let initial = Clipmap::for_camera(streaming_config, initial_eye, forward)
        .map_err(|error| error.to_string())?;
    let initial = if fixed_fallback {
        initial
            .with_world_fallback(scene.aabb())
            .map_err(|error| error.to_string())?
    } else {
        initial
    };
    let plan = ClipmapPlan::plan(&scene, initial, render_config.atlas_capacity())
        .map_err(|error| error.to_string())?;
    let mut renderer = ClipmapRenderer::new_streaming_list(
        ctx.device(),
        ctx.queue(),
        &edits,
        plan,
        render_config,
    )?;
    renderer.set_split_recenter(true);
    renderer.set_latest_camera(true);
    renderer.set_focus_bias(streaming_config.focus_bias);
    renderer.set_stream_focus_step(1.0);
    renderer.set_stream_plan_budget_ms(2.0);
    renderer.set_camera_work_budget(Some(4.0));
    renderer.set_stream_max_edge(60_000);
    if world_pages && !renderer.enable_world_pages() {
        return Err("world pages require a fixed fallback".into());
    }
    eprintln!("{} · classifier {:?}", summary, renderer.classify_mode());

    let index = EditIndex::build(&edits);
    let fresh_renderer = |clipmap| -> Result<_, String> {
        let plan = ClipmapPlan::plan(&scene, clipmap, render_config.atlas_capacity())
            .map_err(|error| error.to_string())?;
        let mut renderer = ClipmapRenderer::new(
            ctx.device(),
            ctx.queue(),
            &edits,
            &index,
            plan,
            render_config,
        )?;
        renderer.build()?;
        Ok(renderer)
    };

    let mut checkpoints = Vec::new();
    let mut regions_by_slot = HashMap::new();
    let mut unsampled_regions = Vec::new();
    let mut first_hit_delays = Vec::new();
    let mut last_region_frame = None;
    let mut previous_frame = None;
    let mut previous_hard_switch = None;
    let mut hold_deltas = Vec::new();
    let mut plan_ms = 0.0;
    for frame in 0..=*sample_frames.last().unwrap() {
        let camera = route.camera(frame, pose.eye, forward, teleport_distance);
        let eye = camera.eye;
        let direction = (camera.target - eye).normalize();
        renderer.begin_gpu_frame(frame as u64, 0);
        let step = renderer.stream_step_interactive(eye, direction, camera.fov_y, 8192)?;
        plan_ms += step.plan_ms;
        if let Some(error) = step.failed {
            return Err(format!("frame {frame}: {error}"));
        }
        if matches!(route, Route::SprintHold) {
            renderer.render(&camera, &settings, DebugView::Shaded)?;
            renderer.submit_background_streaming();
            ctx.wait()?;
            renderer.poll_gpu_spans();
            if frame >= STOP_FRAME - 1 {
                let captured = renderer.read_frame()?;
                let hard_switch = renderer.capture_without_lod_fade(&camera, &settings)?;
                let displayed = previous_frame
                    .as_ref()
                    .map(|previous| FrameDelta::compare(previous, &captured));
                let hard_delta = previous_hard_switch
                    .as_ref()
                    .map(|previous| FrameDelta::compare(previous, &hard_switch));
                previous_frame = Some(captured);
                previous_hard_switch = Some(hard_switch);
                let lattice = renderer.stream().unwrap().clipmap().clone();
                let region_level = step.published.as_ref().and_then(|publication| {
                    publication.regions.as_ref().map(|region| region.level)
                });
                hold_deltas.push(HoldSample {
                    frame,
                    lattice,
                    displayed,
                    hard_switch: hard_delta,
                    region_level,
                    origin_publish: step.published.is_some() && region_level.is_none(),
                    pending: step.pending,
                });
            }
            continue;
        }
        if let Some(publication) = step.published {
            // Retire the diagnostic owner when a publication reuses a slot.
            for slot in &publication.baked_slots {
                regions_by_slot.remove(slot);
            }
            if let Some(regions) = publication.regions {
                last_region_frame = Some(frame);
                let baked: HashSet<_> = publication.baked_slots.into_iter().collect();
                let stream = renderer.stream().expect("streaming renderer");
                let level = stream
                    .clipmap()
                    .level(regions.level)
                    .expect("published level");
                let cells = stream
                    .published_cells(regions.level as usize)
                    .expect("published grid");
                for (min, max) in regions.bounds {
                    let region_id = unsampled_regions.len();
                    let mut has_surface = false;
                    for z in min[2]..=max[2] {
                        for y in min[1]..=max[1] {
                            for x in min[0]..=max[0] {
                                let cell = level.brick_index((x, y, z)) as usize;
                                if baked.contains(&cells[cell]) {
                                    regions_by_slot.insert(cells[cell], region_id);
                                    has_surface = true;
                                }
                            }
                        }
                    }
                    if has_surface {
                        unsampled_regions.push(Some(frame));
                    }
                }
            }
        }
        let hits = renderer.trace_primary_hits(&camera, &settings)?;
        if (world_pages || fixed_fallback) && matches!(route, Route::Teleport) && frame == 1 {
            let fallback = renderer
                .stream()
                .unwrap()
                .clipmap()
                .world_fallback()
                .unwrap()
                .level();
            let fallback_hits = hits
                .iter()
                .flatten()
                .filter(|hit| hit.level == fallback)
                .count();
            if fallback_hits == 0 || (world_pages && step.baked != 0) {
                return Err("first teleport frame did not use the pinned fallback".into());
            }
            eprintln!("first teleport frame · {fallback_hits} fixed-fallback surface pixels");
        }
        renderer.submit_background_streaming();
        renderer.poll_gpu_spans();
        for hit in hits.iter().flatten() {
            if let Some(region_id) = regions_by_slot.remove(&hit.slot) {
                if let Some(published) = unsampled_regions[region_id].take() {
                    first_hit_delays.push(frame - published);
                }
            }
        }
        if sample_frames.contains(&frame) {
            let desired = Clipmap::for_camera(streaming_config, eye, direction)
                .map_err(|error| error.to_string())?;
            let fine_origin_error = std::array::from_fn(|index| {
                let expected = desired.levels()[index].origin();
                let actual = renderer.level_frame(index).expect("fine level").0;
                (expected - actual).length()
            });
            checkpoints.push(Checkpoint {
                frame,
                camera,
                pending: step.pending,
                camera_pending: step.camera_pending,
                focus_error: (step.requested_focus - renderer.focus()).length(),
                fine_origin_error,
                page_reuses: step.stream.world_page_reuses,
                hits,
            });
        }
    }
    renderer.validate_stream()?;
    let stream_stats = renderer.stream().expect("streaming renderer").stats();
    eprintln!(
        "camera planning: {plan_ms:.0} ms · {} cache hits · {} cached cells · {} restored atlas slots",
        stream_stats.static_plan_hits,
        stream_stats.static_plan_cells,
        stream_stats.static_bake_slots
    );
    let last_lattice = renderer
        .stream()
        .expect("streaming renderer")
        .clipmap()
        .clone();
    drop(renderer);

    if matches!(route, Route::SprintHold) {
        let camera = route.camera(STOP_FRAME, pose.eye, forward, teleport_distance);
        let mut reference = None;
        let mut reference_lattice = None;
        println!(
            "frame,region_level,origin_publish,pending,rgb_jumps,depth_jumps,silhouette_jumps,hard_rgb_jumps,hard_depth_jumps,hard_silhouette_jumps,fresh_rgb_jumps,fresh_depth_jumps,fresh_silhouette_jumps"
        );
        for sample in hold_deltas {
            let mut fresh = FrameDelta::default();
            if reference_lattice.as_ref() != Some(&sample.lattice) {
                let renderer = fresh_renderer(sample.lattice.clone())?;
                renderer.render(&camera, &settings, DebugView::Shaded)?;
                let captured = renderer.read_frame()?;
                if let Some(previous) = &reference {
                    fresh = FrameDelta::compare(previous, &captured);
                }
                reference = Some(captured);
                reference_lattice = Some(sample.lattice);
            }
            if let (Some(delta), Some(hard)) = (sample.displayed, sample.hard_switch) {
                let region = sample
                    .region_level
                    .map_or_else(String::new, |level| level.to_string());
                println!(
                    "{},{region},{},{},{},{},{},{},{},{},{},{},{}",
                    sample.frame,
                    sample.origin_publish,
                    sample.pending,
                    delta.rgb,
                    delta.depth,
                    delta.silhouette,
                    hard.rgb,
                    hard.depth,
                    hard.silhouette,
                    fresh.rgb,
                    fresh.depth,
                    fresh.silhouette
                );
            }
        }
        return Ok(());
    }

    first_hit_delays.sort_unstable();
    let observed = first_hit_delays.len();
    let p95 = observed
        .checked_sub(1)
        .map(|_| first_hit_delays[(observed * 95).div_ceil(100) - 1]);
    let same_frame = first_hit_delays
        .iter()
        .take_while(|&&delay| delay == 0)
        .count();
    eprintln!(
        "{} surface-bearing region publications · {observed} observed as primary hits · \
         {same_frame} on the publication frame · conditional first-hit p95 {p95:?} frames · \
         last region publication {last_region_frame:?}",
        unsampled_regions.len()
    );

    // A fresh build of the same layout has no unresolved streaming cells.
    // At the stop the pose is held, so the reference is shared.
    let fresh_hits =
        |clipmap, camera: &Camera| fresh_renderer(clipmap)?.trace_primary_hits(camera, &settings);
    let mut reference = Vec::new();
    let mut reference_pose = None;
    println!(
        "frame,pending,camera_pending,page_reuses,focus_error_m,l0_origin_error_m,l1_origin_error_m,fresh_surface,coarser,stream_miss,coarser_pct,stream_miss_pct,fresh_l01,coarser_l01,miss_l01"
    );
    for checkpoint in &checkpoints {
        let camera = &checkpoint.camera;
        let pose = (camera.eye, camera.target);
        if reference_pose != Some(pose) {
            let direction = (camera.target - camera.eye).normalize();
            let clipmap = Clipmap::for_camera(reference_config, camera.eye, direction)
                .map_err(|error| error.to_string())?;
            reference = fresh_hits(clipmap, camera)?;
            reference_pose = Some(pose);
        }

        let CoverageCounts {
            fresh_surface,
            coarser,
            missing,
            fresh_l01,
            coarser_l01,
            miss_l01,
        } = compare(&reference, &checkpoint.hits);
        let denom = f64::from(fresh_surface.max(1));
        println!(
            "{},{},{},{},{:.4},{:.4},{:.4},{fresh_surface},{coarser},{missing},{:.4},{:.4},{fresh_l01},{coarser_l01},{miss_l01}",
            checkpoint.frame,
            checkpoint.pending,
            checkpoint.camera_pending,
            checkpoint.page_reuses,
            checkpoint.focus_error,
            checkpoint.fine_origin_error[0],
            checkpoint.fine_origin_error[1],
            100.0 * f64::from(coarser) / denom,
            100.0 * f64::from(missing) / denom
        );
    }
    let last = checkpoints.last().expect("final checkpoint");
    let same_lattice = fresh_hits(last_lattice, &last.camera)?;
    let counts = compare(&same_lattice, &last.hits);
    eprintln!(
        "last frame vs fresh build on its published lattice · {} surface hits · {} coarser · {} missing",
        counts.fresh_surface, counts.coarser, counts.missing
    );
    Ok(())
}
