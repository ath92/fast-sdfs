// Dense SDF traversal: trilinear grid sampling plus optional tape refine.

struct TraceParams {
    eye: vec4<f32>,
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // xyz = sun direction, w = camera fill strength.
    light: vec4<f32>,
    // width, height, debug mode, max steps
    resolution: vec4<u32>,
    // tan(fov/2), aspect, epsilon, max distance
    misc: vec4<f32>,
    grid_min: vec4<f32>,
    grid_extent: vec4<f32>,
    // nx, ny, nz, exact refine flag
    grid_res: vec4<u32>,
    // output register, 0, 0, 0
    info: vec4<u32>,
    // 1 / Lipschitz, 0, 0, 0
    step_scale: vec4<f32>,
    pipe: CutPipeUniform,
};

@group(0) @binding(0) var<uniform> params: TraceParams;
@group(0) @binding(3) var grid: texture_3d<f32>;
@group(0) @binding(4) var output: texture_storage_2d<rgba8unorm, write>;
// r = depth, g = hit flag, b = steps, a = SDF at hit
@group(0) @binding(5) var depth_hit: texture_storage_2d<rgba32float, write>;
// rgb = world normal, a = 0
@group(0) @binding(6) var normal_out: texture_storage_2d<rgba32float, write>;

fn load_voxel(c: vec3<i32>) -> f32 {
    let res = vec3<i32>(params.grid_res.xyz);
    let cc = clamp(c, vec3<i32>(0), res - vec3<i32>(1));
    return textureLoad(grid, cc, 0).r;
}

fn sample_grid(p: vec3<f32>) -> f32 {
    let res = params.grid_res.xyz;
    let scale = vec3<f32>(res) - vec3<f32>(1.0);
    let g = (p - params.grid_min.xyz) / params.grid_extent.xyz * scale;
    let base = clamp(vec3<i32>(floor(g)), vec3<i32>(0), vec3<i32>(res) - vec3<i32>(1));
    let f = clamp(fract(g), vec3<f32>(0.0), vec3<f32>(1.0));

    let x0 = base.x;
    let y0 = base.y;
    let z0 = base.z;
    let x1 = min(x0 + 1, i32(res.x) - 1);
    let y1 = min(y0 + 1, i32(res.y) - 1);
    let z1 = min(z0 + 1, i32(res.z) - 1);

    let c000 = load_voxel(vec3<i32>(x0, y0, z0));
    let c100 = load_voxel(vec3<i32>(x1, y0, z0));
    let c010 = load_voxel(vec3<i32>(x0, y1, z0));
    let c110 = load_voxel(vec3<i32>(x1, y1, z0));
    let c001 = load_voxel(vec3<i32>(x0, y0, z1));
    let c101 = load_voxel(vec3<i32>(x1, y0, z1));
    let c011 = load_voxel(vec3<i32>(x0, y1, z1));
    let c111 = load_voxel(vec3<i32>(x1, y1, z1));

    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

fn normal_grid(p: vec3<f32>, h: f32) -> vec3<f32> {
    let dx = sample_grid(p + vec3<f32>(h, 0.0, 0.0)) - sample_grid(p - vec3<f32>(h, 0.0, 0.0));
    let dy = sample_grid(p + vec3<f32>(0.0, h, 0.0)) - sample_grid(p - vec3<f32>(0.0, h, 0.0));
    let dz = sample_grid(p + vec3<f32>(0.0, 0.0, h)) - sample_grid(p - vec3<f32>(0.0, 0.0, h));
    let n = vec3<f32>(dx, dy, dz);
    let len = length(n);
    if (len > 0.0) {
        return n / len;
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

fn normal_tape(p: vec3<f32>, h: f32) -> vec3<f32> {
    let k0 = vec3<f32>(1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0, 1.0);
    let k2 = vec3<f32>(-1.0, 1.0, -1.0);
    let k3 = vec3<f32>(1.0, 1.0, 1.0);
    var n = k0 * eval_tape(p + k0 * h, params.info.x);
    n += k1 * eval_tape(p + k1 * h, params.info.x);
    n += k2 * eval_tape(p + k2 * h, params.info.x);
    n += k3 * eval_tape(p + k3 * h, params.info.x);
    return normalize(n);
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv = vec3<f32>(1.0) / rd;
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    return vec2<f32>(
        max(max(tmin.x, tmin.y), tmin.z),
        min(min(tmax.x, tmax.y), tmax.z),
    );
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
    // Bracket the true tape surface around the grid hit and bisect. Returning a
    // negative value means "no crossing here", so the caller continues marching
    // instead of shading a false positive.
    var lo = max(t0 - 4.0 * voxel, 0.0);
    var hi = min(t0 + 4.0 * voxel, tmax);
    var dlo = eval_tape(ro + rd * lo, params.info.x);
    var dhi = eval_tape(ro + rd * hi, params.info.x);

    if (dlo <= 0.0 && dhi > 0.0) {
        let swap = lo;
        lo = hi;
        hi = swap;
        let dswap = dlo;
        dlo = dhi;
        dhi = dswap;
    }
    if (!(dlo > 0.0 && dhi <= 0.0)) {
        return -1.0;
    }

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let mid = 0.5 * (lo + hi);
        let dm = eval_tape(ro + rd * mid, params.info.x);
        if (dm > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // Bias the hit to the outside of the surface, like the teacher's
    // d < epsilon termination, so the tape normal is evaluated in a
    // well-defined region at CSG seams.
    return lo;
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    var hit = Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u, 0.0);
    let bmin = params.grid_min.xyz;
    let bmax = bmin + params.grid_extent.xyz;
    let ab = intersect_aabb(ro, rd, bmin, bmax);
    let t_enter = max(ab.x, 0.0);
    let t_exit = min(ab.y, params.misc.w);
    if (t_enter > t_exit) {
        return hit;
    }

    let res = params.grid_res.xyz;
    let voxel = max(max(params.grid_extent.x, params.grid_extent.y), params.grid_extent.z)
        / f32(max(res.x, max(res.y, res.z)));
    let grid_normal_h = max(voxel * 0.5, params.misc.z);
    let tape_normal_h = max(params.misc.z * 2.0, 1e-6);
    var t = t_enter;
    var steps = 0u;

    for (var i: u32 = 0u; i < params.resolution.w; i = i + 1u) {
        steps = i;
        if (t > t_exit) {
            break;
        }
        let p = ro + rd * t;
        let d = sample_grid(p);
        if (!(d == d)) {
            break;
        }
        if (d < params.misc.z) {
            var ht = t;
            var hd = d;
            var hn = normal_grid(p, grid_normal_h);
            var hp = p;
            if (params.grid_res.w != 0u) {
                ht = refine(ro, rd, t, t_exit, voxel);
                if (ht < 0.0) {
                    // Trilinear false positive: keep marching.
                    t += max(voxel, params.misc.z * 0.25);
                    if (t > t_exit) {
                        break;
                    }
                    continue;
                }
                hp = ro + rd * ht;
                hd = eval_tape(hp, params.info.x);
                hn = normal_tape(hp, tape_normal_h);
            }
            hit.hit = true;
            hit.t = ht;
            hit.p = hp;
            hit.normal = hn;
            hit.steps = steps;
            hit.d = hd;
            return hit;
        }

        let step = max(d * params.step_scale.x, params.misc.z * 0.25);
        t += step;
        if (t > t_exit) {
            break;
        }
    }

    hit.steps = steps;
    return hit;
}

fn trace(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    if (params.pipe.center.w == 0.0) { return trace_scene(ro, rd); }
    let exit = pipe_interval(ro, rd).y;
    if (exit <= 0.0) { return trace_scene(ro, rd); }
    if (exit >= params.misc.w) {
        return Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u, 0.0);
    }
    let p = ro + rd * exit;
    if (all(p >= params.grid_min.xyz) && all(p <= params.grid_min.xyz + params.grid_extent.xyz)) {
        var d = sample_grid(p);
        if (params.grid_res.w != 0u) { d = eval_tape(p, params.info.x); }
        if (d <= 0.0) { return Hit(true, exit, p, pipe_normal(p), 1u, 0.0); }
    }
    var hit = trace_scene(p, rd);
    hit.t += exit;
    hit.hit = hit.hit && hit.t <= params.misc.w;
    return hit;
}

fn shade(hit: Hit) -> vec3<f32> {
    let ndl = max(dot(hit.normal, params.light.xyz), 0.0);
    let fill = camera_fill(hit.normal, params.eye.xyz - hit.p, params.light.w);
    return shade_surface(hit.p, hit.normal, ndl, fill);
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
            color = shade(hit);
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
        } else if (debug == 8u) {
            // Sun shadows are clipmap-only; fall back to the shaded view.
            color = shade(hit);
        } else {
            color = vec3<f32>(abs(hit.d) / max(params.misc.z, 1e-8));
        }
    } else if (debug == 4u) {
        color = vec3<f32>(0.0);
    }

    let hit_flag = select(0.0, 1.0, hit.hit);
    textureStore(
        depth_hit,
        vec2<i32>(gid.xy),
        vec4<f32>(select(-1.0, hit.t, hit.hit), hit_flag, f32(hit.steps), hit.d),
    );
    textureStore(normal_out, vec2<i32>(gid.xy), vec4<f32>(hit.normal * hit_flag, 0.0));
    textureStore(output, vec2<i32>(gid.xy), vec4<f32>(gamma(color), 1.0));
}
