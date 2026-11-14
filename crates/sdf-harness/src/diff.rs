//! Difference visualization for image/G-buffer comparisons.

use sdf_core::{GBuffer, Image};

/// Default depth error (world units) that saturates the green channel.
pub const DEFAULT_DEPTH_SCALE: f32 = 0.05;

/// Build an RGB difference image:
/// - red: A hit, B missed
/// - blue: B hit, A missed
/// - green: both hit; intensity combines depth and RGB error
/// - black: both missed or exact match
pub fn difference_image(
    a: &Image,
    b: &Image,
    a_g: &GBuffer,
    b_g: &GBuffer,
    depth_scale: f32,
) -> Image {
    assert_eq!((a.width, a.height), (b.width, b.height), "image size");
    assert_eq!(
        (a_g.width, a_g.height),
        (b_g.width, b_g.height),
        "G-buffer size"
    );
    assert_eq!(
        (a.width, a.height),
        (a_g.width, a_g.height),
        "image/G-buffer"
    );
    assert!(depth_scale > 0.0);

    let mut out = Image::new(a.width, a.height);
    for y in 0..a.height {
        for x in 0..a.width {
            let i = y * a.width + x;
            let ha = a_g.hit[i] != 0;
            let hb = b_g.hit[i] != 0;
            let color = match (ha, hb) {
                (true, false) => [255, 0, 0],
                (false, true) => [0, 0, 255],
                (false, false) => [0, 0, 0],
                (true, true) => {
                    let depth_error = (a_g.depth[i] - b_g.depth[i]).abs() / depth_scale;
                    let rgb_error = (0..3)
                        .map(|c| {
                            (i32::from(a.pixels[i * 3 + c]) - i32::from(b.pixels[i * 3 + c])).abs()
                                as f32
                                / 255.0
                        })
                        .sum::<f32>()
                        / 3.0;
                    let green = (depth_error * 0.75 + rgb_error * 0.25).clamp(0.0, 1.0);
                    [0, (green * 255.0).round() as u8, 0]
                }
            };
            out.set(x, y, color);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mismatch_colors_and_depth_error() {
        let a = Image::new(2, 1);
        let b = Image::new(2, 1);
        let mut a_g = GBuffer::new(2, 1);
        let mut b_g = GBuffer::new(2, 1);

        a_g.hit[0] = 1;
        b_g.hit[0] = 1;
        a_g.depth[0] = 1.0;
        b_g.depth[0] = 1.05;
        a_g.hit[1] = 1;
        b_g.hit[1] = 0;

        let diff = difference_image(&a, &b, &a_g, &b_g, DEFAULT_DEPTH_SCALE);
        assert_eq!(diff.pixel(0, 0), [0, 191, 0]);
        assert_eq!(diff.pixel(1, 0), [255, 0, 0]);
    }

    #[test]
    fn identical_inputs_are_black() {
        let a = Image::new(1, 1);
        let g = GBuffer::new(1, 1);
        let diff = difference_image(&a, &a, &g, &g, DEFAULT_DEPTH_SCALE);
        assert_eq!(diff.pixel(0, 0), [0, 0, 0]);
    }
}
