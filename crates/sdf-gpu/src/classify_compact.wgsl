// Compact pass (P4): occupied cells become global bake jobs and map writes.
//
// `ordinal` is the exclusive scan of the occupied flags, which is deterministic
// in candidate order. `lookup_run` walks the CPU-reserved run table, so the
// atlas slot needs no atomic and no readback.

struct Params {
    candidate_count: u32,
    run_count: u32,
    pad0: u32,
    pad1: u32,
};

struct LevelDesc {
    origin: vec3<f32>,
    brick_size: f32,
    cell_start: u32,
    cell_count: u32,
    grid: u32,
    pad: u32,
};

struct Run {
    base: u32,
    len: u32,
};

struct Header {
    job_count: u32,
    overflow: atomic<u32>,
    used_slots: u32,
    bad_edit: atomic<u32>,
    total_coarse_occ: u32,
    total_coarse_act: u32,
    total_mid_occ: u32,
    total_mid_act: u32,
    total_cell_occ: u32,
    total_cell_act: u32,
    ref_capacity: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> candidates: array<u32>;
@group(0) @binding(2) var<storage, read> records: array<u32>;
@group(0) @binding(3) var<storage, read> prefix_a: array<u32>;
@group(0) @binding(4) var<storage, read_write> jobs: array<u32>;
@group(0) @binding(5) var<storage, read_write> map_patch: array<u32>;
@group(0) @binding(6) var<storage, read_write> header: Header;
@group(0) @binding(7) var<storage, read> runs: array<Run>;

const EMPTY_SLOT: u32 = 0xFFFFFFFFu;
const CELL_RECORD_BASE: u32 = 1996800u;
// Level headers occupy the first words of the job arena.
const JOB_BASE: u32 = 32u;
const INVALID_SLOT: u32 = 0xFFFFFFFEu;

fn lookup_run(ordinal: u32, run_count: u32) -> u32 {
    var o = ordinal;
    for (var r: u32 = 0u; r < run_count; r = r + 1u) {
        let run = runs[r];
        if (o < run.len) {
            return run.base + o;
        }
        o = o - run.len;
    }
    return INVALID_SLOT;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.candidate_count) {
        return;
    }
    let cell = candidates[i * 4u];
    if (records[CELL_RECORD_BASE + i * 6u + 4u] == 0u) {
        map_patch[i] = EMPTY_SLOT;
        return;
    }
    let ordinal = prefix_a[i];
    let slot = lookup_run(ordinal, params.run_count);
    if (slot == INVALID_SLOT) {
        atomicStore(&header.overflow, 1u);
        map_patch[i] = EMPTY_SLOT;
        return;
    }
    let base = JOB_BASE + ordinal * 4u;
    jobs[base] = slot;
    jobs[base + 1u] = cell;
    jobs[base + 2u] = records[CELL_RECORD_BASE + i * 6u + 2u];
    jobs[base + 3u] = records[CELL_RECORD_BASE + i * 6u + 3u];
    map_patch[i] = slot;
}
