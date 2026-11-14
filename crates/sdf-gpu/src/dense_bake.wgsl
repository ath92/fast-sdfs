// Dense SDF bake: one invocation per voxel, into an R32F 3D texture.
// The tape interpreter and its bindings (1/2) are prepended by the host.

struct BakeParams {
    grid_min: vec4<f32>,
    grid_extent: vec4<f32>,
    resolution: vec4<u32>,
    // output register, 0, 0, 0
    info: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: BakeParams;
@group(0) @binding(3) var grid: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = params.resolution.xyz;
    if (any(gid >= res)) {
        return;
    }

    let denom = max(vec3<f32>(res) - vec3<f32>(1.0), vec3<f32>(1.0));
    let uvw = vec3<f32>(gid) / denom;
    let p = params.grid_min.xyz + uvw * params.grid_extent.xyz;
    let d = eval_tape(p, params.info.x);
    textureStore(grid, vec3<i32>(gid), vec4<f32>(d, 0.0, 0.0, 0.0));
}
