//! Portable core for a CSG signed-distance-field renderer.
//!
//! Phase 0 scope:
//! - editable CSG scene graph (primitives, booleans, smooth ops, transforms, finite repeat)
//! - conservative AABBs and Lipschitz bounds
//! - straight-line SSA tape compiler + f64 evaluator
//! - CPU reference sphere tracer to PPM
//!
//! The core deliberately avoids native-only APIs so it can be compiled for
//! `wasm32-unknown-unknown`. See `WEB_PORTABILITY.md` at the workspace root.

#![forbid(unsafe_code)]

pub mod bench;
pub mod brickmap;
pub mod error;
pub mod gbuffer;
pub mod golden;
pub mod interval;
pub mod math;
pub mod ops;
pub mod presets;
pub mod primitive;
pub mod render;
pub mod scene;
pub mod tape;

pub use bench::thousand_spheres;
pub use brickmap::{
    BRICK_CELLS, BRICK_GRID, BRICK_SAMPLES, BrickPlan, BrickTree, BrickTreeNode, BrickmapError,
    DeduplicatedPrunedTapes, EMPTY_SLOT, NODE_LEAF, TREE_BRANCH, TREE_NODE_COUNT,
    build_deduplicated_csg_tapes, build_deduplicated_pruned_tapes, build_tree,
    compile_pruned_union, has_hard_difference, plan_brickmap, prune_scene_for_brick,
    prune_union_scene, supports_pruned_union,
};
pub use error::{CompileError, SceneError, TapeError};
pub use gbuffer::GBuffer;
pub use golden::{GOLDEN_COUNT, golden_scenes};
pub use interval::Interval;
pub use math::{Aabb, Mat4, Quat, Ray, Transform, Vec3};
pub use presets::Preset;
pub use primitive::Primitive;
pub use render::{
    Camera, Hit, Image, RenderFrame, RenderResult, RenderSettings, RenderStats, render,
    render_frame, trace_ray,
};
pub use scene::Node;
pub use tape::{Instr, Op, Tape, compile};
