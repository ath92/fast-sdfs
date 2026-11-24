// GPU brick classification: the aligned block passes (P1 coarse, P2 refine).
//
// The module runs twice per stage: a count pass records list lengths and
// survival (no reference writes), the host scans those counts into absolute
// arena offsets and stamps them into the block records, and a write pass
// re-runs the identical fold and stores the references. That is the plan's
// "count, scan, write" discipline: exact offsets, no per-list cap, and no
// atomics in the reference arena.
//
// Unified eight-storage-buffer layout:
//
//   0 uniform  params      [first, count, edit_count, write]
//   1 storage  instrs      edit corpus instruction stream
//   2 storage  consts      edit corpus constant pool
//   3 storage  edits       GpuEdit records
//   4 storage  levels      per-level origin / brick size / candidate range
//   5 storage  entries     global block-record ids (coarse list then mid list)
//   6 storage  records     BlockOut, five words per block
//   7 storage  refs        two-word [edit id, op | k_index << 8] arena
//   8 storage  header      job/overflow/bad-edit counters and arena bases
//
// A block record is `[occ_first, occ_count, act_first, act_count, occupies]`
// indexed by its *global record id*: coarse blocks at `level * 512 + index`,
// refinement blocks at `COARSE_TABLE + level * 32768 + index`. The host's scan
// writes `occ_first`/`act_first`; this pass fills the rest.

struct Params {
    first: u32,
    count: u32,
    edit_count: u32,
    // 0 = count pass (no ref writes), 1 = write pass.
    write: u32,
};

struct LevelDesc {
    origin: vec3<f32>,
    brick_size: f32,
    cell_start: u32,
    cell_count: u32,
    grid: u32,
    pad: u32,
};

struct GpuEdit {
    aabb_min: vec3<f32>,
    // low 8 bits: op kind; bit 8: has_distance_bound; bit 9: interval supported.
    flags: u32,
    aabb_max: vec3<f32>,
    blend: f32,
    instr_offset: u32,
    instr_count: u32,
    const_offset: u32,
    output_reg: u32,
    registers: u32,
    // Packed `op | k_index << 8`, written verbatim into the reference arena.
    opk: u32,
    pad0: u32,
    pad1: u32,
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
@group(0) @binding(3) var<storage, read> edits: array<GpuEdit>;
@group(0) @binding(4) var<storage, read> levels: array<LevelDesc>;
@group(0) @binding(5) var<storage, read> entries: array<u32>;
@group(0) @binding(6) var<storage, read_write> records: array<u32>;
@group(0) @binding(7) var<storage, read_write> refs: array<u32>;
@group(0) @binding(8) var<storage, read_write> header: Header;

const OP_MASK: u32 = 0xFFu;
const FLAG_HAS_DISTANCE: u32 = 0x100u;
const FLAG_INTERVAL_SUPPORTED: u32 = 0x200u;
const FULL_LIST: u32 = 0xFFFFFFFFu;
const COARSE_BRICKS: u32 = 8u;
const MID_BRICKS: u32 = 2u;
const COARSE_BLOCK_COUNT: u32 = 512u;
const MID_BLOCK_COUNT: u32 = 32768u;
const COARSE_TABLE: u32 = 6144u;
/// Word offset of the cell-record region inside the shared record buffer.
const CELL_RECORD_BASE: u32 = 1996800u;
const PRUNE_MARGIN_H: f32 = 5.0;
const ZERO_MARGIN_H: f32 = 1e-3;

struct Box {
    min: vec3<f32>,
    max: vec3<f32>,
};

struct BoxResult {
    occ_acc: vec2<f32>,
    occ_count: u32,
    active_count: u32,
    occupied: bool,
};

fn grid_coords(index: u32, side: u32) -> vec3<u32> {
    return vec3<u32>(index % side, (index / side) % side, index / (side * side));
}

fn grid_index(coords: vec3<u32>, side: u32) -> u32 {
    return coords.x + side * (coords.y + side * coords.z);
}

/// World AABB of a `size`-brick aligned block, rounded outward.
fn block_box(level: LevelDesc, coords: vec3<u32>, size_bricks: u32) -> Box {
    // `coords` are the first brick's coordinates on the level lattice.
    let brick = level.brick_size;
    let min_w = level.origin + vec3<f32>(coords) * brick;
    let max_w = min_w + vec3<f32>(f32(size_bricks) * brick);
    return outward_box(min_w, max_w);
}

/// Outward-convert a world box by one ulp of its largest coordinate, then a
/// directed step. The f32 analogue of the CPU's exact f64 box.
fn outward_box(min_w: vec3<f32>, max_w: vec3<f32>) -> Box {
    let scale = max(
        max(abs(min_w.x), abs(min_w.y)),
        max(abs(min_w.z), max(abs(max_w.x), max(abs(max_w.y), abs(max_w.z)))),
    );
    let ulp = max(scale * 1.1920929e-7, 1.0e-30);
    return Box(
        vec3<f32>(
            next_down(min_w.x - ulp),
            next_down(min_w.y - ulp),
            next_down(min_w.z - ulp),
        ),
        vec3<f32>(
            next_up(max_w.x + ulp),
            next_up(max_w.y + ulp),
            next_up(max_w.z + ulp),
        ),
    );
}

/// Expand a box by `margin` outward, preserving `Q_child ⊆ Q_parent`.
fn expand_box(b: Box, margin: f32) -> Box {
    return Box(
        vec3<f32>(
            next_down(b.min.x - margin),
            next_down(b.min.y - margin),
            next_down(b.min.z - margin),
        ),
        vec3<f32>(
            next_up(b.max.x + margin),
            next_up(b.max.y + margin),
            next_up(b.max.z + margin),
        ),
    );
}

/// Lower bound on the distance between a world AABB and the query box.
fn aabb_distance(edit_min: vec3<f32>, edit_max: vec3<f32>, q: Box) -> f32 {
    let d = max(max(q.min - edit_max, edit_min - q.max), vec3<f32>(0.0));
    // Round down: an overestimate here could drop a live edit.
    return next_down(length(d));
}

/// Threshold below which an edit cannot win the fold, per `undominated_interval`.
fn distance_limit(op: u32, e: GpuEdit, acc: vec2<f32>) -> f32 {
    if (op == 1u || op == 4u) {
        // subtract / smooth_subtract
        return e.blend - acc.x;
    }
    return acc.y + e.blend;
}

struct FoldStep {
    interval: vec2<f32>,
    keep: bool,
};

/// Decide whether an edit can change the fold over `q`, and return its interval.
fn fold_step(e: GpuEdit, acc: vec2<f32>, q: Box, edit_id: u32) -> FoldStep {
    let op = e.flags & OP_MASK;
    let supported = (e.flags & FLAG_INTERVAL_SUPPORTED) != 0u;
    if (op > 18u || !supported) {
        atomicMin(&header.bad_edit, edit_id);
        // Keep the edit with the whole line while the transaction is failed:
        // the classifier must never introduce a hole on its way out.
        return FoldStep(IV_WHOLE, true);
    }

    if (op == 2u || op == 5u) {
        // intersect / smooth_intersect: the CPU applies no distance fast path.
        let interval = eval_edit_interval(e, q);
        return FoldStep(interval, interval.y > acc.x - e.blend);
    }

    // The distance fast path comes first: the interval is the expensive part,
    // and a box that cannot reach the accumulator's threshold can never win.
    let has_bound = (e.flags & FLAG_HAS_DISTANCE) != 0u;
    if (has_bound) {
        let dist = aabb_distance(e.aabb_min, e.aabb_max, q);
        if (dist > 0.0 && dist >= distance_limit(op, e, acc)) {
            return FoldStep(IV_EMPTY, false);
        }
    }
    let interval = eval_edit_interval(e, q);
    return FoldStep(interval, interval.x < distance_limit(op, e, acc));
}

fn eval_edit_interval(e: GpuEdit, q: Box) -> vec2<f32> {
    let box_x = vec2<f32>(q.min.x, q.max.x);
    let box_y = vec2<f32>(q.min.y, q.max.y);
    let box_z = vec2<f32>(q.min.z, q.max.z);
    if (e.registers <= 16u) {
        return eval_tape_interval_small(
            box_x,
            box_y,
            box_z,
            e.instr_offset,
            e.instr_count,
            e.const_offset,
            e.output_reg,
        );
    }
    return eval_tape_interval(
        box_x,
        box_y,
        box_z,
        e.instr_offset,
        e.instr_count,
        e.const_offset,
        e.output_reg,
    );
}

fn fold_interval(acc: vec2<f32>, e: GpuEdit, b: vec2<f32>) -> vec2<f32> {
    let op = e.flags & OP_MASK;
    let k = e.blend;
    if (op == 0u) {
        return vec2<f32>(min(acc.x, b.x), min(acc.y, b.y));
    }
    if (op == 1u) {
        return vec2<f32>(max(acc.x, -b.y), max(acc.y, -b.x));
    }
    if (op == 2u) {
        return vec2<f32>(max(acc.x, b.x), max(acc.y, b.y));
    }
    if (op == 3u) {
        return vec2<f32>(next_down(min(acc.x, b.x) - k * 0.25), min(acc.y, b.y));
    }
    if (op == 4u) {
        return vec2<f32>(max(acc.x, -b.y), next_up(max(acc.y, -b.x) + k * 0.25));
    }
    return vec2<f32>(max(acc.x, b.x), next_up(max(acc.y, b.y) + k * 0.25));
}

fn touches_zero(acc: vec2<f32>, h: f32) -> bool {
    let margin = h * ZERO_MARGIN_H;
    return acc.x <= margin && acc.y >= -margin;
}

/// The two-box fold from the plan's Appendix A.
///
/// `occ_first == FULL_LIST` folds the full ordered edit list, which is how the
/// coarse level seeds both folds. `write` re-runs the identical fold and stores
/// the kept references at the scan-assigned offsets in `out_occ`/`out_act`.
fn classify_box(
    level_index: u32,
    occ_box: Box,
    act_box: Box,
    occ_first: u32,
    occ_count: u32,
    act_first: u32,
    act_count: u32,
    write: bool,
    out_occ: u32,
    out_act: u32,
) -> BoxResult {
    let h = levels[level_index].brick_size / 7.0;
    var result = BoxResult(IV_EMPTY, 0u, 0u, false);
    var acc = IV_EMPTY;
    for (var i: u32 = 0u; i < occ_count; i = i + 1u) {
        var id = i;
        if (occ_first != FULL_LIST) {
            id = refs[(occ_first + i) * 2u];
        }
        let e = edits[id];
        let step = fold_step(e, acc, occ_box, id);
        if (!step.keep) {
            continue;
        }
        if (write && out_occ != FULL_LIST) {
            let at = (out_occ + result.occ_count) * 2u;
            refs[at] = id;
            refs[at + 1u] = e.opk;
        }
        result.occ_count = result.occ_count + 1u;
        acc = fold_interval(acc, e, step.interval);
    }
    result.occ_acc = acc;
    result.occupied = touches_zero(acc, h);
    if (!result.occupied) {
        return result;
    }

    var act_acc = IV_EMPTY;
    for (var i: u32 = 0u; i < act_count; i = i + 1u) {
        var id = i;
        if (act_first != FULL_LIST) {
            id = refs[(act_first + i) * 2u];
        }
        let e = edits[id];
        let step = fold_step(e, act_acc, act_box, id);
        if (!step.keep) {
            continue;
        }
        if (write && out_act != FULL_LIST) {
            let at = (out_act + result.active_count) * 2u;
            refs[at] = id;
            refs[at + 1u] = e.opk;
        }
        result.active_count = result.active_count + 1u;
        act_acc = fold_interval(act_acc, e, step.interval);
    }
    return result;
}

fn write_block(block_id: u32, record: BoxResult) {
    let base = block_id * 5u;
    records[base + 1u] = record.occ_count;
    records[base + 3u] = record.active_count;
    records[base + 4u] = select(0u, 1u, record.occupied);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let block_id = entries[params.first + i];
    var level_index = block_id / COARSE_BLOCK_COUNT;
    var coords = grid_coords(block_id % COARSE_BLOCK_COUNT, 8u) * COARSE_BRICKS;
    var size = COARSE_BRICKS;
    var parent_occ_first = FULL_LIST;
    var parent_occ_count = params.edit_count;
    var parent_act_first = FULL_LIST;
    var parent_act_count = params.edit_count;

    if (block_id >= COARSE_TABLE) {
        // Refinement block: `COARSE_TABLE + level * 32768 + index`.
        let mid = block_id - COARSE_TABLE;
        level_index = mid / MID_BLOCK_COUNT;
        let mid_index = mid % MID_BLOCK_COUNT;
        coords = grid_coords(mid_index, 32u) * MID_BRICKS;
        size = MID_BRICKS;
        let parent_coords = grid_coords(mid_index, 32u) / 4u;
        let parent_id =
            level_index * COARSE_BLOCK_COUNT + grid_index(parent_coords, 8u);
        let parent = parent_id * 5u;
        if (records[parent + 4u] == 0u) {
            write_block(block_id, BoxResult(IV_EMPTY, 0u, 0u, false));
            return;
        }
        parent_occ_first = records[parent];
        parent_occ_count = records[parent + 1u];
        parent_act_first = records[parent + 2u];
        parent_act_count = records[parent + 3u];
    }

    let level = levels[level_index];
    let occ_box = block_box(level, coords, size);
    let act_box = expand_box(occ_box, PRUNE_MARGIN_H * (level.brick_size / 7.0));
    let base = block_id * 5u;
    let result = classify_box(
        level_index,
        occ_box,
        act_box,
        parent_occ_first,
        parent_occ_count,
        parent_act_first,
        parent_act_count,
        params.write == 1u,
        records[base],
        records[base + 2u],
    );
    write_block(block_id, result);
}

// ---------------------------------------------------------------------------
// Brick pass (P3): one invocation per candidate cell.
//
// `params.first` is the global candidate index. Binding 5 is the candidate
// array (`cell, level, 0, 0`) and binding 6 is the cell record array, seven
// words per candidate: `[occ_lo, occ_hi, ref_first, ref_count, occupied, pad]`.
// The scan stamps `ref_first`; this pass supplies the lists, the exact-box
// enclosure the reuse proof publishes, and the occupied flag.
// ---------------------------------------------------------------------------

fn write_cell(index: u32, record: BoxResult) {
    let base = CELL_RECORD_BASE + index * 6u;
    records[base] = bitcast<u32>(record.occ_acc.x);
    records[base + 1u] = bitcast<u32>(record.occ_acc.y);
    records[base + 3u] = record.active_count;
    records[base + 4u] = select(0u, 1u, record.occupied);
}

@compute @workgroup_size(64)
fn cell_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) {
        return;
    }
    let candidate = params.first + i;
    let cell = entries[candidate * 4u];
    let level_index = entries[candidate * 4u + 1u];
    let level = levels[level_index];
    let coords = grid_coords(cell, level.grid);
    let occ_box = block_box(level, coords, 1u);
    let act_box = expand_box(occ_box, PRUNE_MARGIN_H * (level.brick_size / 7.0));

    // Parent refinement block: `2³` bricks, so four per coarse block.
    let parent_index = grid_index(coords / MID_BRICKS, level.grid / MID_BRICKS);
    let parent_id = COARSE_TABLE + level_index * MID_BLOCK_COUNT + parent_index;
    let parent = parent_id * 5u;
    if (records[parent + 4u] == 0u) {
        write_cell(i, BoxResult(IV_EMPTY, 0u, 0u, false));
        return;
    }
    let result = classify_box(
        level_index,
        occ_box,
        act_box,
        records[parent],
        records[parent + 1u],
        records[parent + 2u],
        records[parent + 3u],
        params.write == 1u,
        FULL_LIST,
        records[CELL_RECORD_BASE + i * 6u + 2u],
    );
    write_cell(i, result);
}

// ---------------------------------------------------------------------------
// Debug entry point: evaluate one edit's interval over one cell and store it in
// the reference arena. Exercised by the classifier tests and by
// `SDF_GPU_CLASSIFY_DEBUG` diagnostics; never part of the transaction.
// ---------------------------------------------------------------------------

@compute @workgroup_size(1)
fn debug_interval() {
    let edit_id = params.first;
    let level_index = params.count;
    let cell = params.edit_count;
    let level = levels[level_index];
    let q = block_box(level, grid_coords(cell, level.grid), 1u);
    let interval = eval_edit_interval(edits[edit_id], q);
    refs[0] = bitcast<u32>(interval.x);
    refs[1] = bitcast<u32>(interval.y);
}
