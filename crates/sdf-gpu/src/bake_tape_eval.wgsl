// Per-brick pruned tape interpreter for the brick bake.
// Opcode numbers match `sdf_core::tape::Op`; smooth helpers come from tape_eval.

struct PrunedTapeInfo {
    instr_offset: u32,
    instr_count: u32,
    const_offset: u32,
    output_reg: u32,
    registers: u32,
};

@group(0) @binding(10) var<storage, read> pruned_instrs: array<u32>;
@group(0) @binding(11) var<storage, read> pruned_consts: array<f32>;
@group(0) @binding(12) var<storage, read> pruned_info: array<PrunedTapeInfo>;

fn eval_pruned_tape(p: vec3<f32>, index: u32) -> f32 {
    var regs: array<f32, MAX_REGS>;
    let info = pruned_info[index];
    let first = info.instr_offset;
    let end = first + info.instr_count;
    for (var pc: u32 = first; pc < end; pc = pc + 1u) {
        let word = pruned_instrs[pc * 2u];
        let imm = pruned_instrs[pc * 2u + 1u];
        let op = word & 0xFFu;
        let dst = (word >> 8u) & 0xFFu;
        let a = (word >> 16u) & 0xFFu;
        let b = (word >> 24u) & 0xFFu;
        switch op {
            case 0u: { regs[dst] = p.x; }
            case 1u: { regs[dst] = p.y; }
            case 2u: { regs[dst] = p.z; }
            case 3u: { regs[dst] = pruned_consts[info.const_offset + imm]; }
            case 4u: { regs[dst] = regs[a] + regs[b]; }
            case 5u: { regs[dst] = regs[a] - regs[b]; }
            case 6u: { regs[dst] = regs[a] * regs[b]; }
            case 7u: { regs[dst] = regs[a] / regs[b]; }
            case 8u: { regs[dst] = -regs[a]; }
            case 9u: { regs[dst] = abs(regs[a]); }
            case 10u: { regs[dst] = sqrt(max(regs[a], 0.0)); }
            case 11u: { let v = regs[a]; regs[dst] = v * v; }
            case 12u: { regs[dst] = min(regs[a], regs[b]); }
            case 13u: { regs[dst] = max(regs[a], regs[b]); }
            case 14u: { regs[dst] = smooth_min(regs[a], regs[b], pruned_consts[info.const_offset + imm]); }
            case 15u: { regs[dst] = smooth_max(regs[a], regs[b], pruned_consts[info.const_offset + imm]); }
            case 16u: { regs[dst] = regs[a]; }
            case 17u: { regs[dst] = floor(regs[a]); }
            default: {}
        }
    }
    return regs[info.output_reg];
}
