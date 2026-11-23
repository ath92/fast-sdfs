// iq's fBM SDF terrain (https://iquilezles.org/articles/fbmsdf/), shared by
// every tape interpreter.
//
// The CPU implementation lives in `sdf_core::primitive::FbmTerrain`; this file
// must stay formula-for-formula identical. The hash is integer-based so the
// lattice radii agree across CPU f64, GPU f32, and platforms; only the
// surrounding arithmetic differs in precision.
//
// Opcode 18 (`Op::FbmTerrain`) passes:
//   a, b   -> x and y of the local point
//   imm    -> low 16 bits: first constant of the parameter block
//             high 16 bits: z register
// Block layout: half_width, depth, cell_size, octaves, seed, unused.

fn fbm_hash_u32(value: u32) -> u32 {
    var x = value;
    x = x ^ (x >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn fbm_hash_unit(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let h = fbm_hash_u32(
        (bitcast<u32>(ix) * 0x9E3779B1u)
            ^ (bitcast<u32>(iy) * 0x85EBCA77u)
            ^ (bitcast<u32>(iz) * 0xC2B2AE3Du)
            ^ seed,
    );
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn fbm_sd_base(p: vec3<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let ii = vec3<i32>(i);
    var best = 1e30;
    for (var cz: i32 = 0; cz < 2; cz = cz + 1) {
        for (var cy: i32 = 0; cy < 2; cy = cy + 1) {
            for (var cx: i32 = 0; cx < 2; cx = cx + 1) {
                let radius = 0.5 * fbm_hash_unit(ii.x + cx, ii.y + cy, ii.z + cz, seed);
                let d = f - vec3<f32>(f32(cx), f32(cy), f32(cz));
                best = min(best, length(d) - radius);
            }
        }
    }
    return best;
}

fn fbm_smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn fbm_smooth_max(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return max(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

fn fbm_box_sdf(p: vec3<f32>, half: vec3<f32>) -> f32 {
    let q = abs(p) - half;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// iq's octave transform. Every column has length two, so the lattice frequency
// doubles while distances stay in the same metric space.
fn fbm_rotate_scale(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        -1.60 * p.y - 1.20 * p.z,
        1.60 * p.x + 0.72 * p.y - 0.96 * p.z,
        1.20 * p.x - 0.96 * p.y + 1.28 * p.z,
    );
}

fn fbm_terrain(
    p: vec3<f32>,
    half_width: f32,
    depth: f32,
    cell_size: f32,
    octaves: u32,
    seed: u32,
) -> f32 {
    let scale = cell_size;
    let q = p / scale;
    let half = vec3<f32>(half_width, 0.5 * depth, half_width) / scale;
    let centre = vec3<f32>(0.0, -half.y, 0.0);
    var d = fbm_box_sdf(q - centre, half);

    var r = q;
    var s = 1.0;
    for (var i: u32 = 0u; i < octaves; i = i + 1u) {
        let n = s * fbm_sd_base(r, seed);
        let clamped = fbm_smooth_max(n, d - 0.1 * s, 0.3 * s);
        d = fbm_smooth_min(clamped, d, 0.3 * s);
        r = fbm_rotate_scale(r);
        s = s * 0.40;
    }
    return d * scale;
}
