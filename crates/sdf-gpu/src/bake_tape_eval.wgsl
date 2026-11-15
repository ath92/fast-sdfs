// Per-brick pruned tape interpreter for the brick bake.
// Opcode numbers match `sdf_core::tape::Op`; smooth helpers come from tape_eval.

struct PrunedInstr {
    op: u32,
    dst: u32,
    a: u32,
    b: u32,
    imm: u32,
};

struct PrunedTapeInfo {
    instr_offset: u32,
    instr_count: u32,
    const_offset: u32,
    output_reg: u32,
    registers: u32,
};

@group(0) @binding(10) var<storage, read> pruned_instrs: array<PrunedInstr>;
@group(0) @binding(11) var<storage, read> pruned_consts: array<f32>;
@group(0) @binding(12) var<storage, read> pruned_info: array<PrunedTapeInfo>;

fn eval_pruned_tape(p: vec3<f32>, index: u32) -> f32 {
    var regs: array<f32, MAX_REGS>;
    let info = pruned_info[index];
    let first = info.instr_offset;
    let end = first + info.instr_count;
    for (var pc: u32 = first; pc < end; pc = pc + 1u) {
        let ins = pruned_instrs[pc];
        switch ins.op {
            case 0u: { regs[ins.dst] = p.x; }
            case 1u: { regs[ins.dst] = p.y; }
            case 2u: { regs[ins.dst] = p.z; }
            case 3u: { regs[ins.dst] = pruned_consts[info.const_offset + ins.imm]; }
            case 4u: { regs[ins.dst] = regs[ins.a] + regs[ins.b]; }
            case 5u: { regs[ins.dst] = regs[ins.a] - regs[ins.b]; }
            case 6u: { regs[ins.dst] = regs[ins.a] * regs[ins.b]; }
            case 7u: { regs[ins.dst] = regs[ins.a] / regs[ins.b]; }
            case 8u: { regs[ins.dst] = -regs[ins.a]; }
            case 9u: { regs[ins.dst] = abs(regs[ins.a]); }
            case 10u: { regs[ins.dst] = sqrt(max(regs[ins.a], 0.0)); }
            case 11u: { let v = regs[ins.a]; regs[ins.dst] = v * v; }
            case 12u: { regs[ins.dst] = min(regs[ins.a], regs[ins.b]); }
            case 13u: { regs[ins.dst] = max(regs[ins.a], regs[ins.b]); }
            case 14u: { regs[ins.dst] = smooth_min(regs[ins.a], regs[ins.b], pruned_consts[info.const_offset + ins.imm]); }
            case 15u: { regs[ins.dst] = smooth_max(regs[ins.a], regs[ins.b], pruned_consts[info.const_offset + ins.imm]); }
            case 16u: { regs[ins.dst] = regs[ins.a]; }
            case 17u: { regs[ins.dst] = floor(regs[ins.a]); }
            default: {}
        }
    }
    return regs[info.output_reg];
}
