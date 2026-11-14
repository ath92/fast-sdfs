//! Renderer-neutral G-buffer returned by the teacher and later the fast path.
//!
//! Missing pixels are represented by `hit == 0` and `depth == -1.0`.

/// A CPU-side hit/depth/normal capture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GBuffer {
    pub width: usize,
    pub height: usize,
    /// Ray distance at the hit, or `-1.0` for a miss.
    pub depth: Vec<f32>,
    /// `1` for a hit, `0` for a miss.
    pub hit: Vec<u8>,
    /// World-space unit normal at the hit; zero for a miss.
    pub normal: Vec<[f32; 3]>,
    /// Sphere-tracing steps for the pixel.
    pub steps: Vec<u32>,
    /// SDF value at the hit; zero for a miss.
    pub sdf: Vec<f32>,
}

impl GBuffer {
    pub fn new(width: usize, height: usize) -> Self {
        let pixels = width.saturating_mul(height);
        Self {
            width,
            height,
            depth: vec![-1.0; pixels],
            hit: vec![0; pixels],
            normal: vec![[0.0; 3]; pixels],
            steps: vec![0; pixels],
            sdf: vec![0.0; pixels],
        }
    }

    pub fn pixel_count(&self) -> usize {
        self.width.saturating_mul(self.height)
    }

    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    pub fn hit_fraction(&self) -> f64 {
        if self.hit.is_empty() {
            return 0.0;
        }
        self.hit.iter().filter(|&&h| h != 0).count() as f64 / self.hit.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_buffer_is_all_miss() {
        let g = GBuffer::new(3, 2);
        assert_eq!(g.pixel_count(), 6);
        assert_eq!(g.hit_fraction(), 0.0);
        assert!(g.depth.iter().all(|&d| d == -1.0));
        assert_eq!(g.index(2, 1), 5);
    }
}
