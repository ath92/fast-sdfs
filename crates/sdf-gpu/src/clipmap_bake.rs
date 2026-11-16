//! Packed bake data for the multi-level clipmap.
//!
//! One compile of the ordered edit list serves every level: the bake shader
//! folds a brick's active edit list from a shared per-edit tape corpus, exactly
//! as the single-cascade active-list path does (PLAN §4.3). The difference is
//! scope: slots are global across the whole stack, so the per-slot range table
//! is level-major and the shader's `slot` indexes it directly.
//!
//! Layout, matching `bake_tape_eval.wgsl`:
//!
//! ```text
//! instrs = [refs][every edit's tape]
//! consts = [every edit's constants][that edit's k]
//! info   = [one range per global slot][per-edit tape info]
//! ```
//!
//! A reference is `[edit id, op | k_index << 8]`. [`ClipmapBake::eval`] is a CPU
//! interpreter over this layout, used as the oracle in tests.

use sdf_core::bake::{ActivePolicy, active_edits_with};
use sdf_core::clipmap::ClipmapPlan;
use sdf_core::{EditIndex, EditList, Tape, compile};

use crate::GpuTapeInfo;
use crate::pack_instr;

/// Words per reference: `[edit id, op | k_index << 8]`.
const REF_WORDS: usize = 2;

/// The clipmap's whole bake input.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
// Fields marked dead are read by the CPU oracle in tests and by the perf report.
pub struct ClipmapBake {
    /// `[refs][tapes]`, two words per instruction and two per reference.
    pub instrs: Vec<u32>,
    pub consts: Vec<f32>,
    /// `[per-slot range][per-edit tape info]`.
    pub info: Vec<GpuTapeInfo>,
    /// Global slots, i.e. where the per-edit region starts in `info`.
    pub slots: usize,
    /// Distinct edits packed.
    pub edits: usize,
    /// Words of the reference region at the front of `instrs`.
    pub ref_words: usize,
    /// Edits referenced by at least one brick.
    pub referenced: usize,
    /// Per-edit fold word `op | k_index << 8`, reused by streaming jobs.
    pub opk: Vec<u32>,
}

impl ClipmapBake {
    /// Pack every level of `plan` against one shared edit corpus.
    pub fn build(list: &EditList, index: &EditIndex, plan: &ClipmapPlan) -> Result<Self, String> {
        let edits = list.edits();

        // 1. Compile every edit's subtree once.
        let mut tape_instrs: Vec<u32> = Vec::new();
        let mut consts: Vec<f32> = Vec::new();
        let mut edit_info: Vec<GpuTapeInfo> = Vec::with_capacity(edits.len());
        let mut k_index: Vec<u32> = Vec::with_capacity(edits.len());
        let mut opk: Vec<u32> = Vec::with_capacity(edits.len());
        for edit in edits {
            let tape: Tape =
                compile(&edit.node).map_err(|error| format!("edit {}: {error}", edit.id))?;
            let instr_offset = (tape_instrs.len() / REF_WORDS) as u32;
            let const_offset = consts.len() as u32;
            for instruction in tape.instrs() {
                tape_instrs.extend_from_slice(&pack_instr(instruction));
            }
            for &constant in tape.constants() {
                consts.push(constant as f32);
            }
            let k = consts.len() as u32;
            k_index.push(k);
            opk.push(u32::from(edit.op.kind()) | (k << 8));
            consts.push(edit.op.blend() as f32);
            edit_info.push(GpuTapeInfo {
                instr_offset,
                instr_count: tape.instruction_count() as u32,
                const_offset,
                output_reg: tape.output() as u32,
                registers: tape.register_count() as u32,
            });
        }

        // 2. Per-brick active lists, level-major, so global slot = range index.
        let mut refs: Vec<u32> = Vec::new();
        let mut ranges: Vec<GpuTapeInfo> = Vec::with_capacity(plan.total_slots);
        let mut referenced = vec![false; edits.len()];
        for (level_index, level_plan) in plan.levels.iter().enumerate() {
            let domain = plan
                .clipmap
                .level(level_index as u32)
                .ok_or_else(|| "plan has more levels than its clipmap".to_string())?
                .domain()
                .map_err(|error| error.to_string())?;
            for &cell in &level_plan.brick_cells {
                let active = active_edits_with(list, index, &domain, cell, ActivePolicy::Interval);
                let first = (refs.len() / REF_WORDS) as u32;
                for id in &active {
                    let edit = &edits[*id as usize];
                    refs.push(*id);
                    refs.push(u32::from(edit.op.kind()) | (k_index[*id as usize] << 8));
                    referenced[*id as usize] = true;
                }
                ranges.push(GpuTapeInfo {
                    instr_offset: first,
                    instr_count: active.len() as u32,
                    const_offset: 0,
                    output_reg: 0,
                    registers: 0,
                });
            }
        }
        debug_assert_eq!(ranges.len(), plan.total_slots);

        // 3. Lay the reference region in front of the tapes and shift offsets.
        let ref_words = refs.len();
        let mut instrs = refs;
        instrs.extend_from_slice(&tape_instrs);
        let shift = (ref_words / REF_WORDS) as u32;
        for info in &mut edit_info {
            info.instr_offset += shift;
        }
        let mut info = ranges;
        info.extend_from_slice(&edit_info);

        // Core objects have no zero-sized GPU buffers.
        if instrs.is_empty() {
            instrs.push(0);
        }
        if consts.is_empty() {
            consts.push(0.0);
        }
        if info.is_empty() {
            info.push(GpuTapeInfo {
                instr_offset: 0,
                instr_count: 0,
                const_offset: 0,
                output_reg: 0,
                registers: 1,
            });
        }

        Ok(Self {
            instrs,
            consts,
            info,
            slots: plan.total_slots,
            edits: edits.len(),
            ref_words,
            referenced: referenced.iter().filter(|used| **used).count(),
            opk,
        })
    }

    /// CPU interpreter over the packed layout: the reference the WGSL must match.
    #[allow(dead_code)]
    pub fn eval(&self, slot: usize, p: sdf_core::Vec3) -> f32 {
        let range = self.info[slot];
        let mut acc = 1e30f32;
        for i in 0..range.instr_count as usize {
            let base = (range.instr_offset as usize + i) * REF_WORDS;
            let id = self.instrs[base] as usize;
            let opk = self.instrs[base + 1];
            let op = (opk & 0xFF) as u8;
            let k = self.consts[(opk >> 8) as usize];
            let d = self.eval_edit(id, p);
            acc = fold(acc, d, op, k);
        }
        acc
    }

    #[allow(dead_code)]
    fn eval_edit(&self, id: usize, p: sdf_core::Vec3) -> f32 {
        let info = self.info[self.slots + id];
        let mut regs = [0.0f32; 128];
        let first = info.instr_offset as usize;
        for i in first..first + info.instr_count as usize {
            let word = self.instrs[i * 2];
            let imm = self.instrs[i * 2 + 1] as usize;
            let op = (word & 0xFF) as u8;
            let dst = ((word >> 8) & 0xFF) as usize;
            let a = ((word >> 16) & 0xFF) as usize;
            let b = ((word >> 24) & 0xFF) as usize;
            regs[dst] = match op {
                0 => p.x as f32,
                1 => p.y as f32,
                2 => p.z as f32,
                3 => self.consts[info.const_offset as usize + imm],
                4 => regs[a] + regs[b],
                5 => regs[a] - regs[b],
                6 => regs[a] * regs[b],
                7 => regs[a] / regs[b],
                8 => -regs[a],
                9 => regs[a].abs(),
                10 => regs[a].max(0.0).sqrt(),
                11 => regs[a] * regs[a],
                12 => regs[a].min(regs[b]),
                13 => regs[a].max(regs[b]),
                14 => smooth_min(
                    regs[a],
                    regs[b],
                    self.consts[info.const_offset as usize + imm],
                ),
                15 => smooth_max(
                    regs[a],
                    regs[b],
                    self.consts[info.const_offset as usize + imm],
                ),
                16 => regs[a],
                17 => regs[a].floor(),
                _ => 0.0,
            };
        }
        regs[info.output_reg as usize]
    }
}

#[allow(dead_code)]
fn fold(acc: f32, d: f32, op: u8, k: f32) -> f32 {
    match op {
        0 => acc.min(d),
        1 => acc.max(-d),
        2 => acc.max(d),
        3 => smooth_min(acc, d, k),
        4 => smooth_max(acc, -d, k),
        _ => smooth_max(acc, d, k),
    }
}

#[allow(dead_code)]
fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[allow(dead_code)]
fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
    if k <= 0.0 {
        return a.max(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.max(b) + h * h * k * 0.25
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdf_core::brickmap::BRICK_GRID;
    use sdf_core::clipmap::{Clipmap, ClipmapConfig, atlas_capacity};
    use sdf_core::{EditList, Node, Vec3};

    fn fixture() -> (EditList, EditIndex, ClipmapPlan) {
        let scene = Node::smooth_union(
            Node::sphere(0.9),
            Node::translate(Vec3::new(0.6, 0.1, -0.2), Node::cuboid(Vec3::splat(0.4))),
            0.15,
        );
        let scene = Node::difference(
            scene,
            Node::translate(Vec3::new(0.0, -0.8, 0.0), Node::sphere(0.3)),
        );
        let list = EditList::from_node(&scene).expect("flatten");
        let index = EditIndex::build(&list);
        let clipmap = Clipmap::around(
            ClipmapConfig {
                base_extent: 4.0,
                levels: 2,
                grid: BRICK_GRID,
                ..ClipmapConfig::default()
            },
            Vec3::ZERO,
        )
        .expect("clipmap");
        let plan = ClipmapPlan::plan(&scene, clipmap, atlas_capacity(512)).expect("plan");
        (list, index, plan)
    }

    #[test]
    fn packed_clipmap_bake_matches_the_edit_list_oracle() {
        let (list, index, plan) = fixture();
        let bake = ClipmapBake::build(&list, &index, &plan).expect("pack");
        assert_eq!(bake.slots, plan.total_slots);
        assert_eq!(bake.info.len(), bake.slots + bake.edits);

        let mut state = 0x5EEDu64;
        let mut next = |lo: f64, hi: f64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            lo + (hi - lo) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        };

        let mut checked = 0usize;
        for (level, level_plan) in plan.levels.iter().enumerate() {
            let domain = plan.clipmap.level(level as u32).expect("level").domain();
            let domain = domain.expect("domain");
            for local in 0..level_plan.slots().min(16) {
                let cell = level_plan.brick_cells[local];
                let active =
                    active_edits_with(&list, &index, &domain, cell, ActivePolicy::Interval);
                let slot = plan.slot_base[level] as usize + local;
                for _ in 0..16 {
                    let p = Vec3::new(next(-2.0, 2.0), next(-2.0, 2.0), next(-2.0, 2.0));
                    let expected = sdf_core::bake::fold_active(&list, &active, p) as f32;
                    let actual = bake.eval(slot, p);
                    assert!(
                        (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                        "level {level} slot {slot} at {p:?}: packed {actual} vs oracle {expected}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn refs_and_offsets_cover_every_slot() {
        let (list, index, plan) = fixture();
        let bake = ClipmapBake::build(&list, &index, &plan).expect("pack");
        assert_eq!(bake.ref_words % REF_WORDS, 0);
        let mut total = 0usize;
        for slot in 0..bake.slots {
            let range = bake.info[slot];
            total += range.instr_count as usize;
            if range.instr_count > 0 {
                assert!((range.instr_offset as usize) * REF_WORDS < bake.ref_words);
            }
        }
        assert_eq!(total * REF_WORDS, bake.ref_words);
        assert!(bake.referenced > 0 && bake.referenced <= bake.edits);
    }
}
