//! Plan admitted local edits in a host that exchanges messages with its worker.

use super::*;
use crate::brickmap::BrickmapDomain;
use crate::platform::Panicked;

pub type EditPlanTarget = (usize, BrickmapDomain, Vec<u32>);

pub struct EditPlanRequest {
    pub revision: RevisionRef,
    pub targets: Vec<EditPlanTarget>,
    pub alias_duplicates: bool,
}

impl ClipmapStream {
    /// When enabled, callers must take and complete the request or disable
    /// offloading to resume the serial planner.
    pub fn set_external_edit_planning(&mut self, enabled: bool) {
        self.external_edit_planning =
            enabled && !self.gpu_classify && self.platform.executor().is_none();
        if !self.external_edit_planning {
            if let Some(update) = self.pending.as_mut() {
                update.external_plan_requested = false;
            }
        }
    }

    pub fn waiting_for_edit_plan(&self) -> bool {
        self.external_edit_planning
            && self
                .pending
                .as_ref()
                .is_some_and(|update| update.external_plan_requested)
    }

    pub fn take_edit_plan_request(&mut self) -> Option<EditPlanRequest> {
        if !self.external_edit_planning {
            return None;
        }
        let update = self.pending.as_mut()?;
        if update.external_plan_requested || !update.can_offload_edit() {
            return None;
        }
        let revision = update.revision.clone()?;
        let targets = update
            .levels
            .iter()
            .enumerate()
            .filter(|(_, level)| !level.direct_cells.is_empty())
            .map(|(index, level)| {
                let domain = update.clipmap.level(index as u32)?.domain().ok()?;
                Some((index, domain, level.direct_cells.clone()))
            })
            .collect::<Option<Vec<_>>>()?;
        update.external_plan_requested = true;
        Some(EditPlanRequest {
            revision,
            targets,
            alias_duplicates: self.edit_alias_coincident,
        })
    }

    /// Only the stream assigns slots and mutates the pending or published grid.
    pub fn complete_edit_plan(&mut self, revision: u64, bricks: Vec<PreparedBrick>) -> bool {
        if !self.external_edit_planning {
            return false;
        }
        let Some(update) = self
            .pending
            .as_mut()
            .filter(|update| update.external_plan_requested && update.revision_number == revision)
        else {
            return false;
        };
        let dirty: BTreeSet<_> = update
            .levels
            .iter()
            .enumerate()
            .flat_map(|(level, pending)| {
                pending.direct_cells.iter().map(move |&cell| (level, cell))
            })
            .collect();
        let edit_count = update
            .revision
            .as_ref()
            .map_or(0, |revision| revision.list.len());
        let mut seen = BTreeSet::new();
        let mut sources = BTreeSet::new();
        for brick in &bricks {
            if !dirty.contains(&(brick.level, brick.cell))
                || !seen.insert((brick.level, brick.cell))
                || brick.active.iter().any(|&id| id as usize >= edit_count)
                || brick
                    .bounds
                    .0
                    .partial_cmp(&brick.bounds.1)
                    .is_none_or(|order| order.is_gt())
            {
                return false;
            }
            let Some(domain) = update
                .clipmap
                .level(brick.level as u32)
                .and_then(|level| level.domain().ok())
            else {
                return false;
            };
            let key = world_brick(&domain, brick.cell);
            if let Some(source) = brick.alias_of {
                if source != key || !sources.contains(&source) {
                    return false;
                }
            } else {
                sources.insert(key);
            }
        }
        self.stats.empty += dirty.len().saturating_sub(bricks.len()) as u64;
        update.external_plan_requested = false;
        for level in &mut update.levels {
            level.direct_cells.clear();
        }
        update.prepared_edit = bricks.into();
        true
    }
}

/// A warm planner and memoized base-active lists owned by a single worker.
#[derive(Default)]
pub struct EditPlanner {
    planner: Option<CellPlanner>,
    base_active: HashMap<BaseActiveKey, BaseActiveEntry>,
}

impl EditPlanner {
    pub fn plan(&mut self, request: EditPlanRequest) -> Result<Vec<PreparedBrick>, ClipmapError> {
        // This method is already running off the viewer thread. Use the same
        // planning path as native with one worker and a retained cache.
        let result = prepare_local_edit(
            self.planner.take(),
            std::mem::take(&mut self.base_active),
            request.revision,
            request.targets,
            &AtomicBool::new(false),
            request.alias_duplicates,
            1,
            &Inline,
            None,
        )?
        .expect("the worker cannot be cancelled inside this call");
        self.planner = Some(result.planner);
        self.base_active = result.base_active;
        Ok(result.bricks.into())
    }
}

struct Inline;

impl Executor for Inline {
    fn available_parallelism(&self) -> usize {
        1
    }

    fn run_workers(&self, count: usize, task: &(dyn Fn(usize) + Sync)) -> Result<(), Panicked> {
        for index in 0..count {
            task(index);
        }
        Ok(())
    }

    fn spawn(&self, _name: &str, _task: Box<dyn FnOnce() + Send>) -> Result<Box<dyn Task>, String> {
        Err("edit worker already runs in its own browser thread".into())
    }
}
