//! Stable FNV-1a hashes for baseline manifests.
//!
//! These hashes are intentionally simple and deterministic; they are change
//! detectors, not cryptographic digests.

use sdf_core::{GBuffer, Image, Tape};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy, Default)]
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(FNV_OFFSET)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = Fnv::new();
    h.write(bytes);
    h.finish()
}

pub fn hash_image(image: &Image) -> u64 {
    let mut h = Fnv::new();
    h.write(&(image.width as u64).to_le_bytes());
    h.write(&(image.height as u64).to_le_bytes());
    h.write(&image.pixels);
    h.finish()
}

/// Hash the hit mask and the depth values.
pub fn hash_depth(gbuffer: &GBuffer) -> u64 {
    let mut h = Fnv::new();
    h.write(&(gbuffer.width as u64).to_le_bytes());
    h.write(&(gbuffer.height as u64).to_le_bytes());
    h.write(&gbuffer.hit);
    for &depth in &gbuffer.depth {
        h.write(&depth.to_bits().to_le_bytes());
    }
    h.finish()
}

pub fn hash_normal(gbuffer: &GBuffer) -> u64 {
    let mut h = Fnv::new();
    h.write(&(gbuffer.width as u64).to_le_bytes());
    h.write(&(gbuffer.height as u64).to_le_bytes());
    for normal in &gbuffer.normal {
        for channel in normal {
            h.write(&channel.to_bits().to_le_bytes());
        }
    }
    h.finish()
}

pub fn hash_tape(tape: &Tape) -> u64 {
    let mut h = Fnv::new();
    h.write(&(tape.instruction_count() as u64).to_le_bytes());
    for instr in tape.instrs() {
        h.write(&(instr.op as u16).to_le_bytes());
        h.write(&instr.dst.to_le_bytes());
        h.write(&instr.a.to_le_bytes());
        h.write(&instr.b.to_le_bytes());
        h.write(&instr.imm.to_le_bytes());
    }
    h.write(&(tape.constants().len() as u64).to_le_bytes());
    for constant in tape.constants() {
        h.write(&constant.to_bits().to_le_bytes());
    }
    h.finish()
}

pub fn hex(hash: u64) -> String {
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_is_stable_and_sensitive() {
        let a = hash_bytes(b"sdf");
        let b = hash_bytes(b"sdf");
        let c = hash_bytes(b"sdg");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(hex(a).len(), 16);
    }

    #[test]
    fn gbuffer_hashes_cover_depth_and_normals() {
        let mut g = GBuffer::new(2, 2);
        let depth = hash_depth(&g);
        let normal = hash_normal(&g);
        g.depth[0] = 1.0;
        assert_ne!(depth, hash_depth(&g));
        g.normal[0] = [0.0, 1.0, 0.0];
        assert_ne!(normal, hash_normal(&g));
    }
}
