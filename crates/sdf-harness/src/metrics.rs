//! Image and G-buffer metrics used by the Phase 2 harness.

use sdf_core::{GBuffer, Image};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageMetrics {
    pub psnr: f64,
    pub ssim: f64,
    pub bad_pixel_fraction: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryMetrics {
    pub hit_iou: f64,
    pub depth_p95: f32,
    pub normal_p95_degrees: f32,
    pub hit_disagreement: f64,
}

/// Compare two RGB images. `bad_pixel_threshold` is the per-channel tolerance
/// (in 0..=255) before a pixel is counted as bad.
pub fn compare_images(a: &Image, b: &Image, bad_pixel_threshold: u8) -> ImageMetrics {
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "image size mismatch"
    );

    let mut sq_error = 0.0;
    let mut bad_pixels = 0usize;
    for (pa, pb) in a.pixels.chunks_exact(3).zip(b.pixels.chunks_exact(3)) {
        let mut bad = false;
        for channel in 0..3 {
            let d = i32::from(pa[channel]) - i32::from(pb[channel]);
            sq_error += f64::from(d * d);
            if d.unsigned_abs() > u32::from(bad_pixel_threshold) {
                bad = true;
            }
        }
        if bad {
            bad_pixels += 1;
        }
    }

    let mse = sq_error / a.pixels.len().max(1) as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    };
    let pixel_count = (a.width * a.height).max(1);

    ImageMetrics {
        psnr,
        ssim: ssim(a, b),
        bad_pixel_fraction: bad_pixels as f64 / pixel_count as f64,
    }
}

/// Compare hit masks and, where both images hit, depth and normal errors.
pub fn compare_gbuffers(a: &GBuffer, b: &GBuffer) -> GeometryMetrics {
    assert_eq!(
        (a.width, a.height),
        (b.width, b.height),
        "G-buffer size mismatch"
    );

    let mut intersection = 0usize;
    let mut union = 0usize;
    let mut disagreements = 0usize;
    let mut depths = Vec::new();
    let mut angles = Vec::new();

    for i in 0..a.pixel_count() {
        let ha = a.hit[i] != 0;
        let hb = b.hit[i] != 0;
        if ha && hb {
            intersection += 1;
            depths.push((a.depth[i] - b.depth[i]).abs());

            let na = normalize(a.normal[i]);
            let nb = normalize(b.normal[i]);
            let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2]).clamp(-1.0, 1.0);
            angles.push(dot.acos().to_degrees());
        }
        if ha || hb {
            union += 1;
        }
        if ha != hb {
            disagreements += 1;
        }
    }

    GeometryMetrics {
        hit_iou: if union == 0 {
            1.0
        } else {
            intersection as f64 / union as f64
        },
        depth_p95: percentile(&mut depths, 0.95),
        normal_p95_degrees: percentile(&mut angles, 0.95),
        hit_disagreement: disagreements as f64 / a.pixel_count().max(1) as f64,
    }
}

fn normalize(n: [f32; 3]) -> [f32; 3] {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len > 0.0 {
        [n[0] / len, n[1] / len, n[2] / len]
    } else {
        n
    }
}

fn percentile(values: &mut [f32], p: f64) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let index = ((values.len() - 1) as f64 * p).round() as usize;
    values[index]
}

fn luma(image: &Image) -> Vec<f64> {
    image
        .pixels
        .chunks_exact(3)
        .map(|rgb| {
            (0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2]))
                / 255.0
        })
        .collect()
}

fn ssim(a: &Image, b: &Image) -> f64 {
    const WINDOW: usize = 8;
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;

    let la = luma(a);
    let lb = luma(b);
    let mut total = 0.0;
    let mut windows = 0usize;

    for y0 in (0..a.height).step_by(WINDOW) {
        for x0 in (0..a.width).step_by(WINDOW) {
            let x1 = (x0 + WINDOW).min(a.width);
            let y1 = (y0 + WINDOW).min(a.height);
            let count = (x1 - x0) * (y1 - y0);
            if count == 0 {
                continue;
            }

            let mut ma = 0.0;
            let mut mb = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * a.width + x;
                    ma += la[i];
                    mb += lb[i];
                }
            }
            ma /= count as f64;
            mb /= count as f64;

            let mut va = 0.0;
            let mut vb = 0.0;
            let mut cov = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * a.width + x;
                    let da = la[i] - ma;
                    let db = lb[i] - mb;
                    va += da * da;
                    vb += db * db;
                    cov += da * db;
                }
            }
            let denom = count as f64;
            va /= denom;
            vb /= denom;
            cov /= denom;

            let numerator = (2.0 * ma * mb + C1) * (2.0 * cov + C2);
            let denominator = (ma * ma + mb * mb + C1) * (va + vb + C2);
            total += numerator / denominator;
            windows += 1;
        }
    }

    if windows == 0 {
        1.0
    } else {
        total / windows as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: usize, height: usize, value: u8) -> Image {
        Image {
            width,
            height,
            pixels: vec![value; width * height * 3],
        }
    }

    #[test]
    fn identical_images_are_perfect() {
        let a = image(16, 16, 42);
        let m = compare_images(&a, &a, 0);
        assert!(m.psnr.is_infinite());
        assert!((m.ssim - 1.0).abs() < 1e-12);
        assert_eq!(m.bad_pixel_fraction, 0.0);
    }

    #[test]
    fn single_bad_pixel_is_counted() {
        let a = image(8, 8, 10);
        let mut b = a.clone();
        b.pixels[0] = 200;
        let m = compare_images(&a, &b, 24);
        assert_eq!(m.bad_pixel_fraction, 1.0 / 64.0);
        assert!(m.psnr.is_finite());
        assert!(m.ssim < 1.0);
    }

    #[test]
    fn identical_gbuffers_are_perfect() {
        let g = GBuffer::new(4, 3);
        let m = compare_gbuffers(&g, &g);
        assert_eq!(m.hit_iou, 1.0);
        assert_eq!(m.depth_p95, 0.0);
        assert_eq!(m.normal_p95_degrees, 0.0);
        assert_eq!(m.hit_disagreement, 0.0);
    }

    #[test]
    fn hit_mismatch_and_errors_are_measured() {
        let mut a = GBuffer::new(2, 2);
        let mut b = GBuffer::new(2, 2);
        a.hit[0] = 1;
        a.depth[0] = 1.0;
        a.normal[0] = [0.0, 1.0, 0.0];
        b.hit[0] = 1;
        b.depth[0] = 1.5;
        b.normal[0] = [0.0, 1.0, 0.0];
        b.hit[1] = 1;

        let m = compare_gbuffers(&a, &b);
        assert!((m.hit_iou - 0.5).abs() < 1e-12);
        assert!((m.depth_p95 - 0.5).abs() < 1e-6);
        assert!((m.normal_p95_degrees - 0.0).abs() < 1e-6);
        assert!((m.hit_disagreement - 0.25).abs() < 1e-12);
    }
}
