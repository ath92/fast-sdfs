// Shared scalar tape interpreter.
//
// Opcode numbers must match `sdf_core::tape::Op`:
//   0 InputX, 1 InputY, 2 InputZ, 3 Const,
//   4 Add, 5 Sub, 6 Mul, 7 Div, 8 Neg, 9 Abs, 10 Sqrt, 11 Square,
//   12 Min, 13 Max, 14 SmoothMin, 15 SmoothMax, 16 Copy, 17 Floor.

const MAX_REGS: u32 = 128u;

struct Instr {
    op: u32,
    dst: u32,
    a: u32,
    b: u32,
    imm: u32,
};

@group(0) @binding(1) var<storage, read> instrs: array<Instr>;
@group(0) @binding(2) var<storage, read> constants: array<f32>;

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

fn eval_tape(p: vec3<f32>, output_reg: u32) -> f32 {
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

    return regs[output_reg];
}
