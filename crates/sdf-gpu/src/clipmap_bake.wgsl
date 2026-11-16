// Sparse brickmap bake: one workgroup per allocated brick.
// The shared tape interpreter and bindings 1/2 are prepended by the host.

struct BakeParams {
    grid_min: vec4<f32>,
    grid_extent: vec4<f32>,
    // grid, slot count, output register, atlas width
    grid_info: vec4<u32>,
    // bake source: 0 = pruned tapes, 1 = active edit lists, 2 = global tape;
    // then [first slot, end slot) for the dispatch. The end is separate from
    // grid_info.y because a clipmap bakes one level at a time while the active
    // edit ranges stay global.
    bake_info: vec4<u32>,
};

struct BrickMeta {
    aabb_min: vec3<f32>,
    scale: f32,
    aabb_max: vec3<f32>,
    flags: u32,
};

@group(0) @binding(0) var<uniform> params: BakeParams;
@group(0) @binding(3) var<storage, read> brick_cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> brick_meta: array<BrickMeta>;
@group(0) @binding(5) var<storage, read_write> atlas: array<u32>;

// One brick's active list from the streaming job/ref buffers. References have
// the same two-word `[edit id, op | k_index << 8]` shape as the full build and
// live in the tail of `pruned_instrs`, past the baked edit tapes.
fn eval_job_fold(p: vec3<f32>, first: u32, count: u32, info_base: u32) -> f32 {
    var acc = 1e30;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let base = (first + i) * 2u;
        let id = pruned_instrs[base];
        let opk = pruned_instrs[base + 1u];
        let op = opk & 0xFFu;
        let k = pruned_consts[opk >> 8u];
        let d = eval_edit_tape(p, id, info_base);
        if (op == 0u) {
            acc = min(acc, d);
        } else if (op == 1u) {
            acc = max(acc, -d);
        } else if (op == 2u) {
            acc = max(acc, d);
        } else if (op == 3u) {
            acc = smooth_min(acc, d, k);
        } else if (op == 4u) {
            acc = smooth_max(acc, -d, k);
        } else {
            acc = smooth_max(acc, d, k);
        }
    }
    return acc;
}

fn eval_brick_tape(p: vec3<f32>, slot: u32) -> f32 {
    if (params.bake_info.x == 2u) {
        return eval_tape(p, params.grid_info.z);
    }
    if (params.bake_info.x == 1u) {
        return eval_active_fold(p, slot, params.grid_info.y);
    }
    return eval_pruned_tape(p, slot);
}

var<workgroup> samples: array<f32, 512>;
var<workgroup> brick_scale: f32;

fn cell_coords(cell: u32, grid: u32) -> vec3<u32> {
    return vec3<u32>(cell % grid, (cell / grid) % grid, cell / (grid * grid));
}

@compute @workgroup_size(2, 8, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let job_index = wid.x + wid.y * 65535u;
    var slot: u32 = 0u;
    var cell: u32 = 0u;
    var ref_first: u32 = 0u;
    var ref_count: u32 = 0u;
    if (params.bake_info.x == 3u) {
        // Streaming: one workgroup per dirty brick, with its slot, window cell,
        // and private active-list range.
        if (job_index >= params.bake_info.z) {
            return;
        }
        // Four words per job in the level's `brick_cells` buffer.
        let job_base = job_index * 4u;
        slot = brick_cells[job_base];
        cell = brick_cells[job_base + 1u];
        ref_first = brick_cells[job_base + 2u];
        ref_count = brick_cells[job_base + 3u];
    } else {
        slot = params.bake_info.y + job_index;
        if (slot >= params.bake_info.z) {
            return;
        }
        // A clipmap binds only this level's cells and bakes a global slot
        // range, so the local cell index is relative to the dispatch's first
        // slot.
        cell = brick_cells[slot - params.bake_info.y];
    }

    let grid = params.grid_info.x;
    let atlas_width = params.grid_info.w;
    let cc = cell_coords(cell, grid);
    let cell_size = params.grid_extent.x / f32(grid);
    let h = cell_size / 7.0;
    let grid_min = params.grid_min.xyz;
    let brick_min = grid_min + vec3<f32>(cc) * cell_size;

    let tx = lid.x;
    let ty = lid.y;
    let tz = lid.z;
    let x0 = tx * 4u;

    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let lx = x0 + j;
        let p = brick_min + vec3<f32>(f32(lx), f32(ty), f32(tz)) * h;
        if (params.bake_info.x == 3u) {
            samples[lx + 8u * (ty + 8u * tz)] =
                eval_job_fold(p, ref_first, ref_count, params.bake_info.w);
        } else {
            samples[lx + 8u * (ty + 8u * tz)] = eval_brick_tape(p, slot);
        }
    }
    workgroupBarrier();

    if (all(lid == vec3<u32>(0u))) {
        var dmin = 1e30;
        var dmax = -1e30;
        for (var i: u32 = 0u; i < 512u; i = i + 1u) {
            dmin = min(dmin, samples[i]);
            dmax = max(dmax, samples[i]);
        }
        let scale = max(2.0 * max(abs(dmin), abs(dmax)), 1e-4);
        let flags = select(2u, 1u, dmin <= 0.0 && dmax >= 0.0);
        let bmin = brick_min;
        let bmax = brick_min + vec3<f32>(cell_size);
        brick_meta[slot] = BrickMeta(vec3<f32>(bmin), scale, vec3<f32>(bmax), flags);
        brick_scale = scale;
    }
    workgroupBarrier();

    var packed: u32 = 0u;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let lx = x0 + j;
        let d = samples[lx + 8u * (ty + 8u * tz)];
        let q = clamp(d / brick_scale + 0.5, 0.0, 1.0);
        let b = u32(round(q * 255.0));
        packed = packed | (b << (j * 8u));
    }

    let slice_x = slot % grid;
    let slice_y = (slot / grid) % grid;
    let slice_z = slot / (grid * grid);
    let atlas_x = slice_x * 8u + x0;
    let atlas_y = slice_y * 8u + ty;
    let atlas_z = slice_z * 8u + tz;
    let words_per_row = atlas_width / 4u;
    let word = (atlas_x / 4u) + words_per_row * (atlas_y + atlas_width * atlas_z);
    atlas[word] = packed;
}
