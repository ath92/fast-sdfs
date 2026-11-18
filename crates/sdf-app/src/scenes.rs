//! Scene catalog for the viewer: the five small presets plus all committed
//! golden scenes used by the parity/perf harness.

use std::sync::OnceLock;

use sdf_core::large_world::{LargeWorld, LargeWorldParams};
use sdf_core::{EditList, Node, Preset, example_scenes, golden_scenes};

static WORLD: OnceLock<LargeWorld> = OnceLock::new();

/// The generated benchmark world. It is not a fixed scene: it is rebuilt from a
/// seed, and the viewer renders a *crop* of it because one 64³ brick grid cannot
/// cover 2 km at useful detail.
///
/// Generated once: rebuilding it on every renderer change costs seconds and the
/// ordered edit list is the authoritative base for live editing.
pub fn large_world() -> &'static LargeWorld {
    WORLD.get_or_init(|| LargeWorld::generate(LargeWorldParams::default()))
}

/// The world's ordered edit list. This is the product representation; the
/// viewer keeps it as the session base so a build never re-flattens the scene.
pub fn large_world_edit_list() -> &'static EditList {
    &large_world().edits
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneId {
    Preset(Preset),
    Golden(&'static str),
    Example(&'static str),
    /// `large_world_2km`, generated rather than stored.
    LargeWorld,
}

#[derive(Clone, Copy, Debug)]
pub struct SceneEntry {
    pub id: SceneId,
    pub label: &'static str,
}

/// Flat catalog in display order: presets first, then golden scenes.
pub fn catalog() -> Vec<SceneEntry> {
    // The benchmark world goes first: it is the scene the renderer is being
    // built for, and everything else in the list is a small oracle case.
    let mut entries: Vec<SceneEntry> = vec![SceneEntry {
        id: SceneId::LargeWorld,
        label: "large_world_2km",
    }];
    entries.extend(Preset::ALL.iter().map(|&preset| SceneEntry {
        id: SceneId::Preset(preset),
        label: preset.label(),
    }));
    for name in golden_names() {
        entries.push(SceneEntry {
            id: SceneId::Golden(name),
            label: name,
        });
    }
    for name in example_names() {
        entries.push(SceneEntry {
            id: SceneId::Example(name),
            label: name,
        });
    }
    entries
}

/// Example scenes (`sdf_core::example_scenes`): not golden, not baselined.
pub fn example_names() -> Vec<&'static str> {
    example_scenes().into_iter().map(|(name, _)| name).collect()
}

/// Golden scene names, without rebuilding the scenes.
pub fn golden_names() -> Vec<&'static str> {
    golden_scenes().into_iter().map(|(name, _)| name).collect()
}

impl SceneId {
    pub fn label(self) -> &'static str {
        match self {
            SceneId::Preset(preset) => preset.label(),
            SceneId::Golden(name) => name,
            SceneId::Example(name) => name,
            SceneId::LargeWorld => "large_world_2km",
        }
    }
}

pub fn build(id: SceneId) -> Result<Node, String> {
    match id {
        SceneId::Preset(preset) => Ok(preset.build()),
        SceneId::Golden(name) => golden_scenes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown golden scene '{name}'")),
        SceneId::Example(name) => example_scenes()
            .into_iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, scene)| scene)
            .ok_or_else(|| format!("unknown example scene '{name}'")),
        // The product path evaluates the ordered edit list; the folded node is
        // what the current single-cascade planner and tape compiler consume.
        SceneId::LargeWorld => Ok(large_world().edits.to_node()),
    }
}

#[cfg(test)]
mod tests {
    use super::{SceneId, build, catalog, golden_names};
    use sdf_core::GOLDEN_COUNT;

    #[test]
    fn catalog_covers_presets_and_goldens() {
        let entries = catalog();
        assert_eq!(
            entries.len(),
            1 + 5 + GOLDEN_COUNT + super::example_names().len()
        );
        assert_eq!(golden_names().len(), GOLDEN_COUNT);
    }

    #[test]
    fn every_entry_builds_a_valid_scene() {
        for entry in catalog() {
            let scene = build(entry.id).unwrap_or_else(|e| panic!("{}: {e}", entry.label));
            scene
                .validate()
                .unwrap_or_else(|e| panic!("{}: {e}", entry.label));
        }
    }

    #[test]
    fn known_ids_round_trip() {
        assert!(build(SceneId::Golden("menger2")).is_ok());
        assert!(build(SceneId::Golden("does_not_exist")).is_err());
    }
}
