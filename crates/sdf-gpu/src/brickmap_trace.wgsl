// Sparse brickmap traversal with exact tape refinement.

struct TraceParams {
    eye: vec4<f32>,
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    light: vec4<f32>,
    // width, height, debug mode, max steps
    resolution: vec4<u32>,
    // tan(fov/2), aspect, epsilon, max distance
    misc: vec4<f32>,
    grid_min: vec4<f32>,
    grid_extent: vec4<f32>,
    // grid, slot count, output register, exact refine flag
    grid_info: vec4<u32>,
    // atlas width, 0, 0, 0
    atlas_info: vec4<u32>,
    // 1 / Lipschitz, 0, 0, 0
    step_scale: vec4<f32>,
};

struct BrickMeta {
    aabb_min: vec3<f32>,
    scale: f32,
    aabb_max: vec3<f32>,
    flags: u32,
};

struct BrickNode {
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    first_child: u32,
    flags: u32,
    mask_lo: u32,
    mask_hi: u32,
};

@group(0) @binding(0) var<uniform> params: TraceParams;
@group(0) @binding(3) var brick_map: texture_3d<u32>;
@group(0) @binding(4) var<storage, read> brick_meta: array<BrickMeta>;
@group(0) @binding(5) var<storage, read> tree: array<BrickNode>;
@group(0) @binding(6) var atlas: texture_3d<f32>;
@group(0) @binding(7) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var depth_hit: texture_storage_2d<rgba32float, write>;
@group(0) @binding(9) var normal_out: texture_storage_2d<rgba32float, write>;

const LEAF: u32 = 1u;
const EMPTY: u32 = 0xffffffffu;
const STACK: u32 = 256u;

fn cell_coords(cell: u32) -> vec3<u32> {
    let g = params.grid_info.x;
    return vec3<u32>(cell % g, (cell / g) % g, cell / (g * g));
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv = vec3<f32>(1.0) / rd;
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

fn load_atlas(c: vec3<i32>) -> f32 {
    let limit = i32(params.atlas_info.x) - 1;
    return textureLoad(atlas, clamp(c, vec3<i32>(0), vec3<i32>(limit)), 0).r;
}

fn sample_brick(p: vec3<f32>, cell: u32, slot: u32, scale: f32) -> f32 {
    let grid = params.grid_info.x;
    let atlas_width = params.atlas_info.x;
    let cell_size = params.grid_extent.x / f32(grid);
    let h = cell_size / 7.0;
    let cc = cell_coords(cell);
    let brick_min = params.grid_min.xyz + vec3<f32>(cc) * cell_size;
    let local = clamp((p - brick_min) / h, vec3<f32>(0.0), vec3<f32>(7.0));
    let base = clamp(vec3<i32>(floor(local)), vec3<i32>(0), vec3<i32>(7));
    let f = clamp(fract(local), vec3<f32>(0.0), vec3<f32>(1.0));
    let slice_x = i32(slot % grid);
    let slice_y = i32((slot / grid) % grid);
    let slice_z = i32(slot / (grid * grid));
    let base_atlas = vec3<i32>(slice_x * 8, slice_y * 8, slice_z * 8);
    let x0 = base.x;
    let y0 = base.y;
    let z0 = base.z;
    let x1 = min(x0 + 1, 7);
    let y1 = min(y0 + 1, 7);
    let z1 = min(z0 + 1, 7);
    let c000 = load_atlas(base_atlas + vec3<i32>(x0, y0, z0));
    let c100 = load_atlas(base_atlas + vec3<i32>(x1, y0, z0));
    let c010 = load_atlas(base_atlas + vec3<i32>(x0, y1, z0));
    let c110 = load_atlas(base_atlas + vec3<i32>(x1, y1, z0));
    let c001 = load_atlas(base_atlas + vec3<i32>(x0, y0, z1));
    let c101 = load_atlas(base_atlas + vec3<i32>(x1, y0, z1));
    let c011 = load_atlas(base_atlas + vec3<i32>(x0, y1, z1));
    let c111 = load_atlas(base_atlas + vec3<i32>(x1, y1, z1));
    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    let q = mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
    return (q - 0.5) * scale;
}

fn normal_tape(p: vec3<f32>, h: f32) -> vec3<f32> {
    let k0 = vec3<f32>(1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0, 1.0);
    let k2 = vec3<f32>(-1.0, 1.0, -1.0);
    let k3 = vec3<f32>(1.0, 1.0, 1.0);
    var n = k0 * eval_tape(p + k0 * h, params.grid_info.z);
    n += k1 * eval_tape(p + k1 * h, params.grid_info.z);
    n += k2 * eval_tape(p + k2 * h, params.grid_info.z);
    n += k3 * eval_tape(p + k3 * h, params.grid_info.z);
    return normalize(n);
}

struct Hit {
    hit: bool,
    t: f32,
    p: vec3<f32>,
    normal: vec3<f32>,
    steps: u32,
    d: f32,
};

fn refine(ro: vec3<f32>, rd: vec3<f32>, t0: f32, tmax: f32, voxel: f32) -> f32 {
    var lo = max(t0 - 2.0 * voxel, 0.0);
    var hi = min(t0 + 2.0 * voxel, tmax);
    var dlo = eval_tape(ro + rd * lo, params.grid_info.z);
    var dhi = eval_tape(ro + rd * hi, params.grid_info.z);
    if (dlo <= 0.0 && dhi > 0.0) {
        let ts = lo;
        lo = hi;
        hi = ts;
        let ds = dlo;
        dlo = dhi;
        dhi = ds;
    }
    if (!(dlo > 0.0 && dhi <= 0.0)) {
        return -1.0;
    }
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let mid = 0.5 * (lo + hi);
        if (eval_tape(ro + rd * mid, params.grid_info.z) > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn bisect_hit(ro: vec3<f32>, rd: vec3<f32>, lo_in: f32, hi_in: f32) -> f32 {
    var lo = lo_in;
    var hi = hi_in;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let mid = 0.5 * (lo + hi);
        if (eval_tape(ro + rd * mid, params.grid_info.z) > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn march_brick(
    ro: vec3<f32>,
    rd: vec3<f32>,
    cell: u32,
    slot: u32,
    m: BrickMeta,
    t_entry: f32,
    t_exit: f32,
    steps: ptr<function, u32>,
) -> Hit {
    var hit = Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), *steps, 0.0);
    let grid = params.grid_info.x;
    let cell_size = params.grid_extent.x / f32(grid);
    let h = cell_size / 7.0;
    let normal_h = max(params.misc.z * 2.0, 1e-6);
    var t = max(t_entry, 0.0);
    var prev_t = t;
    var prev_d = sample_brick(ro + rd * t, cell, slot, m.scale);
    for (var i: u32 = 0u; i < params.resolution.w; i = i + 1u) {
        *steps = *steps + 1u;
        if (t > t_exit) {
            break;
        }
        let p = ro + rd * t;
        let d = sample_brick(p, cell, slot, m.scale);
        if (abs(d) < params.misc.z) {
            let ht = refine(ro, rd, t, t_exit, h);
            if (ht >= 0.0) {
                let hp = ro + rd * ht;
                hit.hit = true;
                hit.t = ht;
                hit.p = hp;
                hit.normal = normal_tape(hp, normal_h);
                hit.steps = *steps;
                hit.d = eval_tape(hp, params.grid_info.z);
                return hit;
            }
        }
        // A coarse step can jump from positive to negative without ever
        // sampling inside the hit epsilon. Bisect that sign change exactly.
        if (d < 0.0 && prev_d > 0.0) {
            let ht = bisect_hit(ro, rd, prev_t, t);
            let hp = ro + rd * ht;
            hit.hit = true;
            hit.t = ht;
            hit.p = hp;
            hit.normal = normal_tape(hp, normal_h);
            hit.steps = *steps;
            hit.d = eval_tape(hp, params.grid_info.z);
            return hit;
        }
        if (d > 0.0) {
            prev_t = t;
            prev_d = d;
        }
        let step = max(abs(d) * params.step_scale.x * 0.9, h * 0.25);
        // Always sample the brick exit; otherwise a surface in the last
        // fraction of the brick can be skipped and show as a one-pixel crack.
        let next_t = min(t + step, t_exit);
        if (next_t <= t) {
            break;
        }
        t = next_t;
    }
    hit.steps = *steps;
    return hit;
}

fn trace(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    var miss = Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u, 0.0);
    let root = tree[0];
    let rb = intersect_aabb(ro, rd, root.aabb_min.xyz, root.aabb_max.xyz);
    if (rb.x > rb.y || rb.y < 0.0) {
        return miss;
    }

    var stack_node: array<u32, STACK>;
    var stack_t: array<f32, STACK>;
    var stack_len: u32 = 0u;
    stack_node[0] = 0u;
    stack_t[0] = max(rb.x, 0.0);
    stack_len = 1u;
    var steps: u32 = 0u;

    for (var iter: u32 = 0u; iter < 4096u; iter = iter + 1u) {
        if (stack_len == 0u) {
            break;
        }
        var best: u32 = 0u;
        for (var i: u32 = 1u; i < stack_len; i = i + 1u) {
            if (stack_t[i] < stack_t[best]) {
                best = i;
            }
        }
        let node_index = stack_node[best];
        stack_len = stack_len - 1u;
        stack_node[best] = stack_node[stack_len];
        stack_t[best] = stack_t[stack_len];
        let node = tree[node_index];

        if ((node.flags & LEAF) != 0u) {
            var tested_lo: u32 = 0u;
            var tested_hi: u32 = 0u;
            for (var pick: u32 = 0u; pick < 64u; pick = pick + 1u) {
                var best_t = 1e30;
                var best_exit = 0.0;
                var best_bit: u32 = 64u;
                var best_cell: u32 = EMPTY;
                var best_slot: u32 = EMPTY;
                var best_meta = brick_meta[0];
                for (var bit: u32 = 0u; bit < 64u; bit = bit + 1u) {
                    let mask = select(node.mask_hi, node.mask_lo, bit < 32u);
                    let bit_in_word = bit % 32u;
                    if ((mask & (1u << bit_in_word)) == 0u) {
                        continue;
                    }
                    let tested = select(tested_hi, tested_lo, bit < 32u);
                    if ((tested & (1u << bit_in_word)) != 0u) {
                        continue;
                    }
                    let lx = bit & 3u;
                    let ly = (bit >> 2u) & 3u;
                    let lz = bit >> 4u;
                    let cell = node.first_child + lx + params.grid_info.x * (ly + params.grid_info.x * lz);
                    let cc = cell_coords(cell);
                    let slot = textureLoad(brick_map, vec3<i32>(cc), 0).r;
                    if (slot == EMPTY) {
                        continue;
                    }
                    let m = brick_meta[slot];
                    let ab = intersect_aabb(ro, rd, m.aabb_min.xyz, m.aabb_max.xyz);
                    if (ab.x <= ab.y && ab.y >= 0.0 && ab.x < best_t) {
                        best_t = max(ab.x, 0.0);
                        best_exit = min(ab.y, params.misc.w);
                        best_bit = bit;
                        best_cell = cell;
                        best_slot = slot;
                        best_meta = m;
                    }
                }
                if (best_slot == EMPTY) {
                    break;
                }
                if (best_bit < 32u) {
                    tested_lo = tested_lo | (1u << best_bit);
                } else {
                    tested_hi = tested_hi | (1u << (best_bit - 32u));
                }
                let hit = march_brick(ro, rd, best_cell, best_slot, best_meta, best_t, best_exit, &steps);
                if (hit.hit) {
                    return hit;
                }
            }
        } else {
            for (var i: u32 = 0u; i < 64u; i = i + 1u) {
                let child = tree[node.first_child + i];
                if (child.aabb_min.x > child.aabb_max.x) {
                    continue;
                }
                let ab = intersect_aabb(ro, rd, child.aabb_min.xyz, child.aabb_max.xyz);
                if (ab.x <= ab.y && ab.y >= 0.0 && stack_len < STACK) {
                    stack_node[stack_len] = node.first_child + i;
                    stack_t[stack_len] = max(ab.x, 0.0);
                    stack_len = stack_len + 1u;
                }
            }
        }
    }
    miss.steps = steps;
    return miss;
}

fn shade(normal: vec3<f32>) -> vec3<f32> {
    let ndl = max(dot(normal, params.light.xyz), 0.0);
    let base = vec3<f32>(0.78, 0.73, 0.64);
    let ambient = vec3<f32>(0.10, 0.12, 0.16);
    let sky = vec3<f32>(0.16, 0.20, 0.28) * (0.5 + 0.5 * normal.y);
    return base * (0.18 + 0.82 * ndl) + ambient + sky * 0.35;
}

fn background(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(0.5 * (dir.y + 1.0), 0.0, 1.0);
    return mix(vec3<f32>(0.03, 0.04, 0.07), vec3<f32>(0.30, 0.40, 0.55), t);
}

fn gamma(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.resolution.xy;
    if (gid.x >= res.x || gid.y >= res.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(res);
    let tan_half = params.misc.x;
    let aspect = params.misc.y;
    let dir = normalize(
        params.forward.xyz
            + params.right.xyz * ((uv.x * 2.0 - 1.0) * tan_half * aspect)
            + params.up.xyz * ((1.0 - uv.y * 2.0) * tan_half),
    );
    let hit = trace(params.eye.xyz, dir);
    let debug = params.resolution.z;
    var color = background(dir);
    if (hit.hit) {
        if (debug == 0u) {
            color = shade(hit.normal);
        } else if (debug == 1u) {
            let x = clamp(hit.t / params.misc.w, 0.0, 1.0);
            color = vec3<f32>(x, x, x);
        } else if (debug == 2u) {
            color = hit.normal * 0.5 + vec3<f32>(0.5);
        } else if (debug == 3u) {
            let x = f32(hit.steps) / max(f32(params.resolution.w), 1.0);
            color = vec3<f32>(x, 1.0 - x, 0.2);
        } else if (debug == 4u) {
            color = vec3<f32>(1.0);
        } else {
            color = vec3<f32>(abs(hit.d) / max(params.misc.z, 1e-8));
        }
    } else if (debug == 4u) {
        color = vec3<f32>(0.0);
    }
    let hit_flag = select(0.0, 1.0, hit.hit);
    textureStore(depth_hit, vec2<i32>(gid.xy), vec4<f32>(select(-1.0, hit.t, hit.hit), hit_flag, f32(hit.steps), hit.d));
    textureStore(normal_out, vec2<i32>(gid.xy), vec4<f32>(hit.normal * hit_flag, 0.0));
    textureStore(output, vec2<i32>(gid.xy), vec4<f32>(gamma(color), 1.0));
}
