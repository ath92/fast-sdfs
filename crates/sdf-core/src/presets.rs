//! Small scene presets shared by the CLI, the app shell, and tests.

use crate::math::Vec3;
use crate::scene::Node;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Sphere,
    Box,
    Torus,
    Csg,
    Smooth,
}

impl Preset {
    pub const ALL: [Self; 5] = [
        Self::Sphere,
        Self::Box,
        Self::Torus,
        Self::Csg,
        Self::Smooth,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Sphere => "sphere",
            Self::Box => "box",
            Self::Torus => "torus",
            Self::Csg => "csg",
            Self::Smooth => "smooth",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Sphere => "Sphere",
            Self::Box => "Rounded box",
            Self::Torus => "Torus",
            Self::Csg => "CSG (sphere + box - cylinder)",
            Self::Smooth => "Smooth union",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "sphere" => Some(Self::Sphere),
            "box" => Some(Self::Box),
            "torus" => Some(Self::Torus),
            "csg" => Some(Self::Csg),
            "smooth" => Some(Self::Smooth),
            _ => None,
        }
    }

    pub fn build(self) -> Node {
        match self {
            Self::Sphere => Node::sphere(1.0),
            Self::Box => Node::rounded_box(Vec3::new(0.9, 0.7, 0.5), 0.12),
            Self::Torus => Node::rotate_x(0.9, Node::torus(0.9, 0.3)),
            Self::Csg => {
                let body = Node::union(vec![
                    Node::sphere(0.9),
                    Node::translate(
                        Vec3::new(1.05, 0.05, 0.0),
                        Node::rounded_box(Vec3::new(0.7, 0.5, 0.5), 0.1),
                    ),
                ]);
                let cut = Node::translate(
                    Vec3::new(0.45, 0.0, 0.0),
                    Node::rotate_z(0.55, Node::cylinder(0.35, 2.0)),
                );
                Node::difference(body, cut)
            }
            Self::Smooth => {
                let a = Node::translate(Vec3::new(-0.65, 0.0, 0.0), Node::sphere(0.65));
                let b = Node::sphere(0.75);
                let c = Node::translate(Vec3::new(0.85, 0.1, 0.0), Node::sphere(0.55));
                Node::smooth_union(Node::smooth_union(a, b, 0.35), c, 0.35)
            }
        }
    }
}
