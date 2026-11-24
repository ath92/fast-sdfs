// Per-level job ranges (P4 header).
//
// Candidates are level-major, so a level's jobs are a contiguous ordinal range.
// The scan's sentinel prefix at `candidate_count` lets the last level's count be
// computed without a readback.

struct Params {
    level_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

struct LevelDesc {
    origin: vec3<f32>,
    brick_size: f32,
    cell_start: u32,
    cell_count: u32,
    grid: u32,
    pad: u32,
};

struct LevelJobs {
    job_start: u32,
    job_count: u32,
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
@group(0) @binding(1) var<storage, read> levels: array<LevelDesc>;
@group(0) @binding(2) var<storage, read> prefix_a: array<u32>;
@group(0) @binding(3) var<storage, read_write> job_arena: array<u32>;
@group(0) @binding(4) var<storage, read_write> header: Header;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let level = gid.x;
    if (level >= params.level_count) {
        return;
    }
    let start = levels[level].cell_start;
    let count = levels[level].cell_count;
    let job_start = prefix_a[start];
    job_arena[level * 2u] = job_start;
    job_arena[level * 2u + 1u] = prefix_a[start + count] - job_start;
    if (level == 0u) {
        header.used_slots = header.job_count;
    }
}
