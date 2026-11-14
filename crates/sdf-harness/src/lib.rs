//! Verification metrics shared by the image/G-buffer harness.

pub mod diff;
pub mod hash;
pub mod metrics;

pub use diff::{DEFAULT_DEPTH_SCALE, difference_image};
pub use hash::{hash_bytes, hash_depth, hash_image, hash_normal, hash_tape, hex};
pub use metrics::{GeometryMetrics, ImageMetrics, compare_gbuffers, compare_images};
