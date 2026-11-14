//! Editable CSG scene graph.
//!
//! This is the authoring representation. The tape compiler lowers this graph to
//! straight-line SSA code; both the tree evaluator and the tape evaluator are
//! kept in lockstep by the parity tests.

use crate::error::SceneError;
use crate::math::{Aabb, Transform, Vec3};
use crate::ops::{smooth_max, smooth_min};
use crate::primitive::Primitive;

pub const MAX_DEPTH: usize = 1024;

#[derive(Clone, Debug)]
pub enum Node {
    Primitive(Primitive),
    Transform {
        transform: Transform,
        child: Box<Node>,
    },
    Union(Vec<Node>),
    Intersection(Vec<Node>),
    Difference {
        a: Box<Node>,
        b: Box<Node>,
    },
    SmoothUnion {
        a: Box<Node>,
        b: Box<Node>,
        k: f64,
    },
    SmoothIntersection {
        a: Box<Node>,
        b: Box<Node>,
        k: f64,
    },
    SmoothDifference {
        a: Box<Node>,
        b: Box<Node>,
        k: f64,
    },
    Offset {
        child: Box<Node>,
        distance: f64,
    },
    Shell {
        child: Box<Node>,
        thickness: f64,
    },
    /// A finite grid of copies, centered on the origin.
    ///
    /// The child must fit inside `±cell/2` on every axis when any count is
    /// greater than one, so the nearest-copy lookup is exact.
    Repeat {
        cell: Vec3,
        count: [u32; 3],
        child: Box<Node>,
    },
}

impl Node {
    pub fn sphere(radius: f64) -> Self {
        Self::Primitive(Primitive::sphere(radius))
    }

    pub fn rounded_box(half_extents: Vec3, rounding: f64) -> Self {
        Self::Primitive(Primitive::rounded_box(half_extents, rounding))
    }

    pub fn cuboid(half_extents: Vec3) -> Self {
        Self::Primitive(Primitive::cuboid(half_extents))
    }

    pub fn cylinder(radius: f64, half_height: f64) -> Self {
        Self::Primitive(Primitive::cylinder(radius, half_height))
    }

    pub fn torus(major: f64, minor: f64) -> Self {
        Self::Primitive(Primitive::torus(major, minor))
    }

    pub fn plane(normal: Vec3, offset: f64) -> Self {
        Self::Primitive(Primitive::plane(normal, offset))
    }

    pub fn union(children: impl IntoIterator<Item = Node>) -> Self {
        Self::Union(children.into_iter().collect())
    }

    pub fn intersection(children: impl IntoIterator<Item = Node>) -> Self {
        Self::Intersection(children.into_iter().collect())
    }

    pub fn difference(a: Node, b: Node) -> Self {
        Self::Difference {
            a: Box::new(a),
            b: Box::new(b),
        }
    }

    pub fn smooth_union(a: Node, b: Node, k: f64) -> Self {
        Self::SmoothUnion {
            a: Box::new(a),
            b: Box::new(b),
            k,
        }
    }

    pub fn smooth_intersection(a: Node, b: Node, k: f64) -> Self {
        Self::SmoothIntersection {
            a: Box::new(a),
            b: Box::new(b),
            k,
        }
    }

    pub fn smooth_difference(a: Node, b: Node, k: f64) -> Self {
        Self::SmoothDifference {
            a: Box::new(a),
            b: Box::new(b),
            k,
        }
    }

    pub fn transform(transform: Transform, child: Node) -> Self {
        Self::Transform {
            transform,
            child: Box::new(child),
        }
    }

    pub fn translate(offset: Vec3, child: Node) -> Self {
        Self::transform(Transform::from_translation(offset), child)
    }

    pub fn rotate(rotation: crate::math::Quat, child: Node) -> Self {
        Self::transform(Transform::from_rotation(rotation), child)
    }

    pub fn rotate_x(angle: f64, child: Node) -> Self {
        Self::rotate(crate::math::Quat::from_rotation_x(angle), child)
    }

    pub fn rotate_y(angle: f64, child: Node) -> Self {
        Self::rotate(crate::math::Quat::from_rotation_y(angle), child)
    }

    pub fn rotate_z(angle: f64, child: Node) -> Self {
        Self::rotate(crate::math::Quat::from_rotation_z(angle), child)
    }

    pub fn scale(scale: Vec3, child: Node) -> Self {
        Self::transform(Transform::from_scale(scale), child)
    }

    pub fn offset(child: Node, distance: f64) -> Self {
        Self::Offset {
            child: Box::new(child),
            distance,
        }
    }

    pub fn shell(child: Node, thickness: f64) -> Self {
        Self::Shell {
            child: Box::new(child),
            thickness,
        }
    }

    pub fn repeat(cell: Vec3, count: [u32; 3], child: Node) -> Self {
        Self::Repeat {
            cell,
            count,
            child: Box::new(child),
        }
    }

    pub fn eval(&self, p: Vec3) -> f64 {
        match self {
            Self::Primitive(primitive) => primitive.eval(p),
            Self::Transform { transform, child } => child.eval(transform.world_to_local_point(p)),
            Self::Union(children) => children
                .iter()
                .map(|n| n.eval(p))
                .fold(f64::INFINITY, f64::min),
            Self::Intersection(children) => children
                .iter()
                .map(|n| n.eval(p))
                .fold(f64::NEG_INFINITY, f64::max),
            Self::Difference { a, b } => a.eval(p).max(-b.eval(p)),
            Self::SmoothUnion { a, b, k } => smooth_min(a.eval(p), b.eval(p), *k),
            Self::SmoothIntersection { a, b, k } => smooth_max(a.eval(p), b.eval(p), *k),
            Self::SmoothDifference { a, b, k } => smooth_max(a.eval(p), -b.eval(p), *k),
            Self::Offset { child, distance } => child.eval(p) - distance,
            Self::Shell { child, thickness } => child.eval(p).abs() - thickness,
            Self::Repeat { cell, count, child } => child.eval(Vec3::new(
                repeat_coordinate(p.x, cell.x, count[0]),
                repeat_coordinate(p.y, cell.y, count[1]),
                repeat_coordinate(p.z, cell.z, count[2]),
            )),
        }
    }

    pub fn aabb(&self) -> Aabb {
        // Expand once by the largest blend radius in the subtree. Expanding at
        // every nested smooth-union level accumulates O(number of children * k)
        // and makes bounds useless for baking.
        self.aabb_no_smooth().expand(self.max_blend_radius())
    }

    fn max_blend_radius(&self) -> f64 {
        match self {
            Self::Primitive(_) => 0.0,
            Self::Transform { child, .. }
            | Self::Offset { child, .. }
            | Self::Shell { child, .. }
            | Self::Repeat { child, .. } => child.max_blend_radius(),
            Self::Union(children) | Self::Intersection(children) => children
                .iter()
                .map(Node::max_blend_radius)
                .fold(0.0, f64::max),
            Self::Difference { a, b } => a.max_blend_radius().max(b.max_blend_radius()),
            Self::SmoothUnion { a, b, k }
            | Self::SmoothIntersection { a, b, k }
            | Self::SmoothDifference { a, b, k } => {
                k.max(a.max_blend_radius()).max(b.max_blend_radius())
            }
        }
    }

    fn aabb_no_smooth(&self) -> Aabb {
        match self {
            Self::Primitive(primitive) => primitive.aabb(),
            Self::Transform { transform, child } => {
                child.aabb_no_smooth().transform(&transform.to_mat4())
            }
            Self::Union(children) => children
                .iter()
                .map(Node::aabb_no_smooth)
                .fold(Aabb::empty(), |acc, b| acc.union(&b)),
            Self::Intersection(children) => children
                .iter()
                .map(Node::aabb_no_smooth)
                .fold(Aabb::infinite(), |acc, b| acc.intersection(&b)),
            Self::Difference { a, .. } => a.aabb_no_smooth(),
            Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => a.aabb_no_smooth().union(&b.aabb_no_smooth()),
            Self::Offset { child, distance } => {
                if *distance > 0.0 {
                    child.aabb_no_smooth().expand(*distance)
                } else {
                    child.aabb_no_smooth()
                }
            }
            Self::Shell { child, thickness } => child.aabb_no_smooth().expand(*thickness),
            Self::Repeat { cell, count, child } => {
                let child = child.aabb_no_smooth();
                let half = Vec3::new(
                    (count[0] as f64 - 1.0) * 0.5,
                    (count[1] as f64 - 1.0) * 0.5,
                    (count[2] as f64 - 1.0) * 0.5,
                );
                let offset = Vec3::new(half.x * cell.x, half.y * cell.y, half.z * cell.z);
                Aabb {
                    min: child.min - offset,
                    max: child.max + offset,
                }
            }
        }
    }

    /// Conservative bound on `|grad f|` for the world-space field.
    ///
    /// Transforms evaluate the child at `world_to_local_point`, which divides
    /// by the scale, so a scale `(sx, sy, sz)` can grow the world-space
    /// gradient by `1 / min(|sx|, |sy|, |sz|)`. Scaling *down* therefore
    /// raises the bound; scaling up lowers it.
    pub fn lipschitz(&self) -> f64 {
        match self {
            Self::Primitive(primitive) => primitive.lipschitz(),
            Self::Transform { transform, child } => {
                child.lipschitz() / transform.scale.abs().min_element()
            }
            Self::Union(children) | Self::Intersection(children) => {
                children.iter().map(Node::lipschitz).fold(1.0, f64::max)
            }
            Self::Difference { a, b } => a.lipschitz().max(b.lipschitz()),
            Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => a.lipschitz().max(b.lipschitz()),
            Self::Offset { child, .. } | Self::Shell { child, .. } => child.lipschitz(),
            Self::Repeat { child, .. } => child.lipschitz(),
        }
    }

    pub fn validate(&self) -> Result<(), SceneError> {
        self.validate_depth(0)
    }

    fn validate_depth(&self, depth: usize) -> Result<(), SceneError> {
        if depth > MAX_DEPTH {
            return Err(SceneError::TooDeep(MAX_DEPTH));
        }
        match self {
            Self::Primitive(primitive) => primitive.validate(),
            Self::Transform { transform, child } => {
                if !transform.is_finite() {
                    return Err(SceneError::NonFinite("transform"));
                }
                let abs_scale = transform.scale.abs();
                if abs_scale.min_element() <= 1e-12 {
                    return Err(SceneError::TransformScale(transform.scale));
                }
                let rotation_len_sq: f64 =
                    transform.rotation.to_array().iter().map(|v| v * v).sum();
                if (rotation_len_sq - 1.0).abs() > 1e-8 {
                    return Err(SceneError::TransformRotation);
                }
                child.validate_depth(depth + 1)
            }
            Self::Union(children) | Self::Intersection(children) => {
                if children.is_empty() {
                    return Err(SceneError::EmptyCsg(match self {
                        Self::Union(_) => "union",
                        Self::Intersection(_) => "intersection",
                        _ => "csg",
                    }));
                }
                for child in children {
                    child.validate_depth(depth + 1)?;
                }
                Ok(())
            }
            Self::Difference { a, b } => {
                a.validate_depth(depth + 1)?;
                b.validate_depth(depth + 1)
            }
            Self::SmoothUnion { a, b, k }
            | Self::SmoothIntersection { a, b, k }
            | Self::SmoothDifference { a, b, k } => {
                if !k.is_finite() || *k <= 0.0 {
                    return Err(SceneError::BlendRadius(*k));
                }
                a.validate_depth(depth + 1)?;
                b.validate_depth(depth + 1)
            }
            Self::Offset { child, distance } => {
                if !distance.is_finite() {
                    return Err(SceneError::Offset(*distance));
                }
                child.validate_depth(depth + 1)
            }
            Self::Shell { child, thickness } => {
                if !thickness.is_finite() || *thickness <= 0.0 {
                    return Err(SceneError::ShellThickness(*thickness));
                }
                child.validate_depth(depth + 1)
            }
            Self::Repeat { cell, count, child } => {
                if !cell.is_finite() || cell.min_element() <= 0.0 {
                    return Err(SceneError::RepeatCell(*cell));
                }
                if count.contains(&0) {
                    return Err(SceneError::RepeatCount(*count));
                }
                child.validate_depth(depth + 1)?;

                // The nearest-copy lookup is exact only when a copy cannot
                // cross into a neighboring cell.
                if count.iter().any(|&n| n > 1) {
                    let half = *cell * 0.5;
                    let bounds = child.aabb();
                    let fits = bounds.is_finite()
                        && bounds.min.x >= -half.x - 1e-9
                        && bounds.min.y >= -half.y - 1e-9
                        && bounds.min.z >= -half.z - 1e-9
                        && bounds.max.x <= half.x + 1e-9
                        && bounds.max.y <= half.y + 1e-9
                        && bounds.max.z <= half.z + 1e-9;
                    if !fits {
                        return Err(SceneError::RepeatBounds(*cell));
                    }
                }
                Ok(())
            }
        }
    }

    pub fn node_count(&self) -> usize {
        match self {
            Self::Primitive(_) => 1,
            Self::Transform { child, .. } => 1 + child.node_count(),
            Self::Union(children) | Self::Intersection(children) => {
                1 + children.iter().map(Node::node_count).sum::<usize>()
            }
            Self::Difference { a, b }
            | Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => 1 + a.node_count() + b.node_count(),
            Self::Offset { child, .. } | Self::Shell { child, .. } => 1 + child.node_count(),
            Self::Repeat { child, .. } => 1 + child.node_count(),
        }
    }

    pub fn primitive_count(&self) -> usize {
        match self {
            Self::Primitive(_) => 1,
            Self::Transform { child, .. } => child.primitive_count(),
            Self::Union(children) | Self::Intersection(children) => {
                children.iter().map(Node::primitive_count).sum()
            }
            Self::Difference { a, b }
            | Self::SmoothUnion { a, b, .. }
            | Self::SmoothIntersection { a, b, .. }
            | Self::SmoothDifference { a, b, .. } => a.primitive_count() + b.primitive_count(),
            Self::Offset { child, .. } | Self::Shell { child, .. } => child.primitive_count(),
            Self::Repeat { count, child, .. } => {
                let copies = count
                    .iter()
                    .fold(1usize, |acc, &n| acc.saturating_mul(n as usize));
                child.primitive_count().saturating_mul(copies)
            }
        }
    }
}

/// Map a world coordinate onto the nearest copy of a finite repeat.
fn repeat_coordinate(value: f64, cell: f64, count: u32) -> f64 {
    if count <= 1 {
        return value;
    }
    let half = (count as f64 - 1.0) * 0.5;
    let nearest = ((value / cell) + 0.5).floor().clamp(-half, half);
    value - nearest * cell
}
