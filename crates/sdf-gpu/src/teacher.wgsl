// Phase 1 GPU teacher: a scalar tape interpreter + sphere tracer.
//
// The tape opcode numbers must match `sdf_core::tape::Op`:
//   0 InputX, 1 InputY, 2 InputZ, 3 Const,
//   4 Add, 5 Sub, 6 Mul, 7 Div, 8 Neg, 9 Abs, 10 Sqrt, 11 Square,
//   12 Min, 13 Max, 14 SmoothMin, 15 SmoothMax, 16 Copy, 17 Floor.
//
// This is deliberately an interpreter, not generated code. It is the GPU
// semantic reference for the fast renderer.

const MAX_REGS: u32 = 128u;

struct Instr {
    op: u32,
    dst: u32,
    a: u32,
    b: u32,
    imm: u32,
};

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
@group(0) @binding(1) var<storage, read> instrs: array<Instr>;
@group(0) @binding(2) var<storage, read> constants: array<f32>;
@group(0) @binding(3) var output: texture_storage_2d<rgba8unorm, write>;
// r = depth, g = hit flag, b = steps, a = SDF at hit
@group(0) @binding(4) var depth_hit: texture_storage_2d<rgba32float, write>;
// rgb = world normal, a = 0
@group(0) @binding(5) var normal_out: texture_storage_2d<rgba32float, write>;

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return max(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

fn eval_tape(p: vec3<f32>) -> f32 {
    var regs: array<f32, MAX_REGS>;

    for (var pc: u32 = 0u; pc < arrayLength(&instrs); pc = pc + 1u) {
        let ins = instrs[pc];
        switch ins.op {
            case 0u: {
                regs[ins.dst] = p.x;
            }
            case 1u: {
                regs[ins.dst] = p.y;
            }
            case 2u: {
                regs[ins.dst] = p.z;
            }
            case 3u: {
                regs[ins.dst] = constants[ins.imm];
            }
            case 4u: {
                regs[ins.dst] = regs[ins.a] + regs[ins.b];
            }
            case 5u: {
                regs[ins.dst] = regs[ins.a] - regs[ins.b];
            }
            case 6u: {
                regs[ins.dst] = regs[ins.a] * regs[ins.b];
            }
            case 7u: {
                regs[ins.dst] = regs[ins.a] / regs[ins.b];
            }
            case 8u: {
                regs[ins.dst] = -regs[ins.a];
            }
            case 9u: {
                regs[ins.dst] = abs(regs[ins.a]);
            }
            case 10u: {
                regs[ins.dst] = sqrt(max(regs[ins.a], 0.0));
            }
            case 11u: {
                let v = regs[ins.a];
                regs[ins.dst] = v * v;
            }
            case 12u: {
                regs[ins.dst] = min(regs[ins.a], regs[ins.b]);
            }
            case 13u: {
                regs[ins.dst] = max(regs[ins.a], regs[ins.b]);
            }
            case 14u: {
                regs[ins.dst] = smooth_min(regs[ins.a], regs[ins.b], constants[ins.imm]);
            }
            case 15u: {
                regs[ins.dst] = smooth_max(regs[ins.a], regs[ins.b], constants[ins.imm]);
            }
            case 16u: {
                regs[ins.dst] = regs[ins.a];
            }
            case 17u: {
                regs[ins.dst] = floor(regs[ins.a]);
            }
            default: {
            }
        }
    }

    return regs[params.misc3.x];
}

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
    var n = k0 * eval_tape(p + k0 * h);
    n += k1 * eval_tape(p + k1 * h);
    n += k2 * eval_tape(p + k2 * h);
    n += k3 * eval_tape(p + k3 * h);
    return normalize(n);
}

fn trace(ro: vec3<f32>, rd: vec3<f32>) -> Hit {
    var hit = Hit(false, 0.0, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0u, 0.0);
    var t = 0.0;
    var steps = 0u;
    for (var i: u32 = 0u; i < params.resolution.w; i = i + 1u) {
        steps = i;
        let p = ro + rd * t;
        let d = eval_tape(p);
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
        } else {
            color = vec3<f32>(abs(hit.d) / max(params.misc.z, 1e-8));
        }
    } else if (debug == 4u) {
        color = vec3<f32>(0.0);
    }

    textureStore(output, vec2<i32>(gid.xy), vec4<f32>(gamma(color), 1.0));
}
