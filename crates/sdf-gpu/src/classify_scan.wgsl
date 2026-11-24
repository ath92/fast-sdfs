// Deterministic exclusive scan for the classifier's block and cell records.
//
// One workgroup scans one stage. Each thread serially sums a contiguous chunk of
// record counts, the 256 chunk sums are scanned in workgroup memory, and each
// thread re-reads its chunk to write absolute prefixes. Two passes over the data
// and no atomics, so the compact ordinal (and therefore every slot assignment)
// is reproducible.
//
// Counts live in the record tables themselves (the count pass wrote them), so
// this pass owns the "count, scan, write" middle step and no separate count
// buffer or clear pass is needed:
//
//   BlockOut: [occ_first, occ_count, act_first, act_count, occupies]
//   CellOut:  [occ_lo, occ_hi, ref_first, ref_count, occupied, pad]
//
// For blocks the prefix is written back into the record's `first` fields. For
// candidates the occupied prefix is the global job ordinal and the active
// prefix is the reference-arena offset; the ordinal goes to `prefix` (read by
// compact and the level-header pass, with a sentinel at `count`).
//
// Bindings:
//   0 uniform  params   [offset, count, stage, ref_capacity]
//   1 storage  entries  global block ids (stages 0/1)
//   2 storage  records  block records followed by cell records
//   3 storage  prefix   candidate ordinals + sentinel (stage 2)
//   4 storage  header   arena bases/totals and overflow

struct Params {
    // Index into `entries` for stages 0/1; zero for the candidate stage.
    offset: u32,
    count: u32,
    // 0 = coarse blocks, 1 = refinement blocks, 2 = candidate cells.
    stage: u32,
    ref_capacity: u32,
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
@group(0) @binding(1) var<storage, read> entries: array<u32>;
@group(0) @binding(2) var<storage, read_write> records: array<u32>;
@group(0) @binding(3) var<storage, read_write> prefix: array<u32>;
@group(0) @binding(4) var<storage, read_write> header: Header;

const THREADS: u32 = 256u;
const CELL_RECORD_BASE: u32 = 1996800u;

var<workgroup> partial_a: array<u32, 256>;
var<workgroup> original_a: array<u32, 256>;
var<workgroup> partial_b: array<u32, 256>;
var<workgroup> original_b: array<u32, 256>;

fn block_id(index: u32) -> u32 {
    return entries[params.offset + index];
}

fn count_a(index: u32) -> u32 {
    if (params.stage == 2u) {
        return records[CELL_RECORD_BASE + index * 6u + 4u];
    }
    return records[block_id(index) * 5u + 1u];
}

fn count_b(index: u32) -> u32 {
    if (params.stage == 2u) {
        return records[CELL_RECORD_BASE + index * 6u + 3u];
    }
    return records[block_id(index) * 5u + 3u];
}

fn write_a(index: u32, value: u32) {
    if (params.stage == 2u) {
        prefix[index] = value;
    } else {
        records[block_id(index) * 5u] = value;
    }
}

fn write_b(index: u32, value: u32) {
    if (params.stage == 2u) {
        records[CELL_RECORD_BASE + index * 6u + 2u] = value;
    } else {
        records[block_id(index) * 5u + 2u] = value;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
    let count = params.count;
    let chunk = (count + THREADS - 1u) / THREADS;
    let start = lid * chunk;
    let end = min(start + chunk, count);

    // Region base for the first array. Coarse occupancy starts the arena; the
    // mid regions follow the coarse ones; cell ordinals start at zero while
    // their references follow the mid ones.
    var base_a = 0u;
    if (params.stage == 1u) {
        // Header totals are absolute arena ends, not counts.
        base_a = header.total_coarse_act;
    }

    var sum_a = 0u;
    for (var j: u32 = start; j < end; j = j + 1u) {
        sum_a = sum_a + count_a(j);
    }
    partial_a[lid] = sum_a;
    original_a[lid] = sum_a;
    workgroupBarrier();
    for (var d: u32 = 1u; d < THREADS; d = d * 2u) {
        var add = 0u;
        if (lid >= d) {
            add = partial_a[lid - d];
        }
        workgroupBarrier();
        partial_a[lid] = partial_a[lid] + add;
        workgroupBarrier();
    }
    let exclusive_a = partial_a[lid] - original_a[lid];
    let total_a = partial_a[THREADS - 1u];
    var run = base_a + exclusive_a;
    for (var j: u32 = start; j < end; j = j + 1u) {
        write_a(j, run);
        run = run + count_a(j);
    }
    workgroupBarrier();

    // Cell references live after the coarse and mid arenas; the write pass
    // must not overlap the parent lists it is still reading.
    var base_b = base_a + total_a;
    if (params.stage == 2u) {
        base_b = header.total_mid_act;
    }
    var sum_b = 0u;
    for (var j: u32 = start; j < end; j = j + 1u) {
        sum_b = sum_b + count_b(j);
    }
    partial_b[lid] = sum_b;
    original_b[lid] = sum_b;
    workgroupBarrier();
    for (var d: u32 = 1u; d < THREADS; d = d * 2u) {
        var add = 0u;
        if (lid >= d) {
            add = partial_b[lid - d];
        }
        workgroupBarrier();
        partial_b[lid] = partial_b[lid] + add;
        workgroupBarrier();
    }
    let exclusive_b = partial_b[lid] - original_b[lid];
    let total_b = partial_b[THREADS - 1u];
    var run_b = base_b + exclusive_b;
    for (var j: u32 = start; j < end; j = j + 1u) {
        write_b(j, run_b);
        run_b = run_b + count_b(j);
    }
    workgroupBarrier();

    if (lid == 0u) {
        if (params.stage == 0u) {
            header.total_coarse_occ = base_a + total_a;
            header.total_coarse_act = base_b + total_b;
        } else if (params.stage == 1u) {
            header.total_mid_occ = base_a + total_a;
            header.total_mid_act = base_b + total_b;
        } else {
            header.total_cell_occ = total_a;
            header.total_cell_act = base_b + total_b;
            header.job_count = total_a;
            prefix[count] = total_a;
        }
        let end_a = base_a + total_a;
        let end_b = base_b + total_b;
        if (end_a > params.ref_capacity || end_b > params.ref_capacity) {
            atomicStore(&header.overflow, 1u);
        }
    }
}
