// Phase 1 GPU teacher: sphere tracer on the shared tape interpreter.

struct Params {
    eye: vec4<f32>,
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    light: vec4<f32>,
    // width, height, debug mode, max steps
    resolution: vec4<u32>,
    // tan(fov/2), aspect, epsilon, max distance
    misc: vec4<f32>,
    // step scale (1 / Lipschitz), 0, 0, 0
    misc2: vec4<f32>,
    // output register, register count, 0, 0
    misc3: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(3) var output: texture_storage_2d<rgba8unorm, write>;
// r = depth, g = hit flag, b = steps, a = SDF at hit
@group(0) @binding(4) var depth_hit: texture_storage_2d<rgba32float, write>;
// rgb = world normal, a = 0
@group(0) @binding(5) var normal_out: texture_storage_2d<rgba32float, write>;

struct Hit {
    hit: bool,
    t: f32,
    p: vec3<f32>,
    normal: vec3<f32>,
    steps: u32,
    d: f32,
};

fn normal_at(p: vec3<f32>) -> vec3<f32> {
    let h = max(params.misc.z * 2.0, 1e-6);
    let k0 = vec3<f32>(1.0, -1.0, -1.0);
    let k1 = vec3<f32>(-1.0, -1.0, 1.0);
    let k2 = vec3<f32>(-1.0, 1.0, -1.0);
    let k3 = vec3<f32>(1.0, 1.0, 1.0);
    var n = k0 * eval_tape(p + k0 * h, params.misc3.x);
    n += k1 * eval_tape(p + k1 * h, params.misc3.x);
    n += k2 * eval_tape(p + k2 * h, params.misc3.x);
    n += k3 * eval_tape(p + k3 * h, params.misc3.x);
    return normalize(n);
}

fn trace(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    var hit = Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u, 0.0);
    var t = 0.0;
    var steps = 0u;
    for (var i: u32 = 0u; i < params.resolution.w; i = i + 1u) {
        steps = i;
        let p = ro + rd * t;
        let d = eval_tape(p, params.misc3.x);
        if (!(d == d)) {
            break;
        }
        if (d < params.misc.z) {
            hit.hit = true;
            hit.t = t;
            hit.p = p;
            hit.normal = normal_at(p);
            hit.steps = steps;
            hit.d = d;
            return hit;
        }
        let step = max(d * params.misc2.x, params.misc.z * 0.25);
        t += step;
        if (t > params.misc.w) {
            break;
        }
    }
    hit.steps = steps;
    return hit;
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

    let hit_flag = select(0.0, 1.0, hit.hit);
    textureStore(
        depth_hit,
        vec2<i32>(gid.xy),
        vec4<f32>(select(-1.0, hit.t, hit.hit), hit_flag, f32(hit.steps), hit.d),
    );
    textureStore(normal_out, vec2<i32>(gid.xy), vec4<f32>(hit.normal * hit_flag, 0.0));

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
        } else if (debug == 8u) {
            // Sun shadows are clipmap-only; fall back to the shaded view.
            color = shade(hit.normal);
        } else {
            color = vec3<f32>(abs(hit.d) / max(params.misc.z, 1e-8));
        }
    } else if (debug == 4u) {
        color = vec3<f32>(0.0);
    }

    textureStore(output, vec2<i32>(gid.xy), vec4<f32>(gamma(color), 1.0));
}
