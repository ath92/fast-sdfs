struct CutPipeUniform {
    center: vec4<f32>,
    axis: vec4<f32>,
};

// The uniform stores the center/radius and unit axis/half-spine. A zero
// radius disables the cutter.
fn pipe_radial_offset(p: vec3<f32>) -> vec3<f32> {
    let offset = p - params.pipe.center.xyz;
    let half_spine = params.pipe.axis.w;
    let along = clamp(dot(offset, params.pipe.axis.xyz), -half_spine, half_spine);
    return offset - params.pipe.axis.xyz * along;
}

fn subtract_pipe(p: vec3<f32>, scene_distance: f32) -> f32 {
    if (params.pipe.center.w == 0.0) { return scene_distance; }
    return max(scene_distance, params.pipe.center.w - length(pipe_radial_offset(p)));
}

const NO_PIPE_HIT: vec2<f32> = vec2<f32>(1e30, -1e30);

// Intersect the radial quadratic with the axial slab to get the interval
// occupied by the middle section of the capsule.
fn pipe_body_interval(offset: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
    let axis = params.pipe.axis.xyz;
    let axial_origin = dot(offset, axis);
    let axial_dir = dot(rd, axis);
    let radial_origin = offset - axis * axial_origin;
    let radial_dir = rd - axis * axial_dir;
    let a = dot(radial_dir, radial_dir);
    let b = dot(radial_origin, radial_dir);
    let c = dot(radial_origin, radial_origin) - params.pipe.center.w * params.pipe.center.w;
    var bounds = vec2<f32>(-1e30, 1e30);
    if (a > 1e-12) {
        let desc = b * b - a * c;
        if (desc <= 0.0) { return NO_PIPE_HIT; }
        bounds = (vec2<f32>(-b) + vec2<f32>(-1.0, 1.0) * sqrt(desc)) / a;
    } else if (c >= 0.0) {
        return NO_PIPE_HIT;
    }
    let half_spine = params.pipe.axis.w;
    if (abs(axial_dir) > 1e-8) {
        let caps = (vec2<f32>(-half_spine, half_spine) - axial_origin) / axial_dir;
        bounds = vec2<f32>(max(bounds.x, min(caps.x, caps.y)), min(bounds.y, max(caps.x, caps.y)));
    } else if (abs(axial_origin) >= half_spine) {
        return NO_PIPE_HIT;
    }
    return select(NO_PIPE_HIT, bounds, bounds.x < bounds.y);
}

fn pipe_cap_interval(offset: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
    let nearest = -dot(offset, rd);
    let radial = offset + rd * nearest;
    let radius = params.pipe.center.w;
    let span = radius * radius - dot(radial, radial);
    if (span <= 0.0) { return NO_PIPE_HIT; }
    return vec2<f32>(nearest) + vec2<f32>(-1.0, 1.0) * sqrt(span);
}

// The capsule is convex, so the three intersections share one ray interval.
fn pipe_interval(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
    let offset = ro - params.pipe.center.xyz;
    let half_spine = params.pipe.axis.xyz * params.pipe.axis.w;
    let body = pipe_body_interval(offset, rd);
    let rear = pipe_cap_interval(offset + half_spine, rd);
    let front = pipe_cap_interval(offset - half_spine, rd);
    return vec2<f32>(min(body.x, min(rear.x, front.x)), max(body.y, max(rear.y, front.y)));
}

// The cut surface faces into the removed capsule.
fn pipe_normal(p: vec3<f32>) -> vec3<f32> {
    return -normalize(pipe_radial_offset(p));
}
