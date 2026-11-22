# Independent review brief: capsule milestone implementation

This brief is self-contained. You do not need the author's conversation history.
Read the repository, the two design documents, and the working-tree diff, then
audit the implementation. **Review only: do not edit, revert, commit, or delete
anything.**

## State of the tree

- Repository: this checkout.
- `HEAD` is `6497233` (`feat: continuous animation streaming and default atlas
  normals`). The milestone is **uncommitted** in the working tree: roughly 16
  modified tracked files and 20+ untracked docs, artifacts, and harness files.
- Do **not** run `git checkout`, `git reset`, `git clean`, or `git stash`. The
  uncommitted state is the implementation under review. If you need a pristine
  comparison, use `git show HEAD:path` or a temporary copy under `/tmp`.
- Start with:
  ```sh
  git status --short
  git diff --stat
  git diff
  ```
  Read the untracked docs directly (they do not appear in `git diff`).

## Documents to read first

1. [`interactive-world-performance-plan.md`](interactive-world-performance-plan.md)
   — especially §4 first milestone, §4C, §4D, and §5.
2. [`capsule-milestone-1.md`](capsule-milestone-1.md) — the implementation
   report, the "Review status" and "Review fixes" sections, the 60 s gate
   evidence, transaction latency, and next experiments.
3. The archived pre-review artifacts under
   `harness/perf/experiments/pre_review/` and the gate runs under
   `harness/perf/gate/`.

## What to audit

Treat the report's claims as hypotheses to falsify. The most important claim is
that the edit-invalidation proof is conservative. It was **not** in the first
draft; the report lists the fixes. Verify the fixes actually close the holes,
and look for new ones.

### A. Coarse invalidation proof (`crates/sdf-core`)

Files: `src/clipmap_stream.rs`, `src/revision.rs`, `src/bounds.rs`,
`src/bake.rs`, and their tests.

Questions:

1. **Surface-free rule.** `proof_edge_clean` returns clean for a brick with no
   resident surface only when every changed node is wholly outside it
   (`interval.lo > 0`). Is that conservative for both the **old** and **new**
   node of a replacement, for add, remove, and operator changes? Construct a
   counterexample if one exists. Pay particular attention to an old subtract or
   union that dominated a brick and hid a base surface that a move/removal
   exposes.
2. **Built-in vs. per-node operator.** Each old/new node is tested with its own
   `EditOp` (subtract uses `min C > -min F`, union uses `min C > max F`). Check
   the dominance algebra against the actual fold order, including a replacement
   that changes operator.
3. **AABB prefilter.** The 2-brick influence cutoff may only skip blocks with
   no resident brick. Is `block_bounds == None` a reliable "no resident brick"
   signal after recenters and pending updates? Could cached block bounds be
   stale for a moved level? Are the influence AABBs (`influence_boxes`) a
   conservative bound on the negative region for scaled/transformed nodes?
4. **Unknown resident bounds.** A resident slot with no recorded interval is
   dirty. Trace `slot_bounds` across allocation, rebake, retirement, reuse, and
   recenters; can a resident brick ever be treated as surface-free?
5. **`bounds_known == false`.** The fallback dirties the whole level. Is it
   reachable in the GPU/viewer path, and does it interact correctly with the
   atlas capacity/rejection path?
6. **Rounded-box interval.** Check `Primitive::RoundedBox` in
   `src/bounds.rs` for general extents/rounding, not just the capsule's
   `rounding == min half extent`, and against `Node::rounded_box` evaluation.
7. **Test coverage.** The plan §4D.1 asks for: small work batches with
   unchanged publication until ready; a replacement entering a previously
   unallocated solid cell; two disjoint old/new boxes with no dirty seed
   between them; an overlapping move across a brick face; a level-seam +
   fine-patch footprint; proof-added cells independent of geometric seeds;
   failure/stop rebase and slot reclaim. Identify which are genuinely covered,
   which are only incidentally covered, and which are missing. In particular,
   is there an explicit "overlapping move across a brick face" fixture?

### B. Fine-detail proof (`crates/sdf-core/src/detail.rs`, `crates/sdf-gpu/src/clipmap.rs`)

1. The one-tile second pass uses `proof_edits` (published + target nodes) and
   `proof_edge_clean`. Is the one-tile slack justified for every resident fine
   brick, given fine brick size and the scene Lipschitz constant? What if a
   fine brick's published bounds are very loose (large `-lo`)?
2. `proof_edits_for` derives old/new nodes from the published and target
   revisions' authored suffixes. Check add/remove/replace and merged changes;
   are the handles/positions right?
3. Empty fine cells, aliases, `cells_by_tile`, and `slot_bounds`: can a changed
   fine cell outside the geometric seed be missed? Compare with the coarse
   proof's empty-brick rule.
4. The GPU call site passes `published_revision()` and the pending revision.
   Is that the correct baseline when a camera-only transaction is also in
   flight?

### C. Viewer lifecycle (`crates/sdf-app`)

Files: `src/animation.rs`, `src/main.rs`, `src/camera.rs`, `src/renderer.rs`.

1. The demo now owns a forked `EditSession`. Verify that starting, failing,
   stopping, and switching scenarios never mutate the user's session or undo
   history, and that the demo's final removal restores the authored scene.
2. Check the shared revision namespace (`revision_generation`) across authored
   edits, demo revisions, renderer adoption, and rebuilds. Can a revision
   collision cause a false publication acknowledgement or a missed removal?
3. Check the gating: scene, backend, authored edits, undo, clear, recenter, and
   keyboard/tool paths while a demo runs. Are there ways to switch the scene or
   backend, or mutate the user session, that bypass the gates?
4. Autostart: `SDF_ANIM_SCENARIO` must be read before `SDF_ANIM_AUTOSTART`.
   Verify the documented `SDF_ANIM_SCENARIO=capsule_fixed
   SDF_ANIM_AUTOSTART=1` route starts the capsule, switches to
   `large_world_2km`, and does not start the default scenario.
5. Camera: does the scenario FOV apply? Does the frame clock advance before
   the camera and cutter sample? Does unchecking "Camera path" leave the camera
   free while the cutter keeps running?

### D. Harness and measurement (`crates/sdf-gpu/examples/clipmap_animation.rs`)

1. Cutter advancement is now counted from the revision **the render uses**,
   not from admission. Check the ordering of `published_cutter_sequence`,
   `render_cutter_sequence`, `displayed_cutter_sequence`, and the publication
   acknowledgement. Can a camera-only publication advance or miss a cutter
   pose?
2. Pose age is source-sample-to-render-completion. Verify the sample time used
   for `published_wall_times` is the source sample, not the application time,
   in both replay and realtime.
3. Warm-up/measurement: `SDF_ANIM_WARMUP_S` / `SDF_ANIM_MEASURE_S`. Are the
   warm-up frames excluded from all statistics and denominators? Does the
   measured `frames` / `nominal_60hz_refreshes` proxy match the wall interval?
4. The final removal is a separate transaction after the drain. Is it excluded
   from the measured interval, acknowledged, and validated?
5. `SDF_ANIM_FLYTHROUGH=1`: it freezes the cutter and follows the capsule axis.
   Check the path is deterministic, stays on the axis, does not affect normal
   runs, and that its summary fields are clearly not a cadence measurement.
6. Does the JSON/JSONL contain the fields the report and plan claim? Check
   `timing_mode`, `presentation_measured`, `world_fingerprint`,
   `cutter_removal_revision`, `nominal_60hz_*`, and the stage fields. Look for
   fields that are silently zero, mislabeled, or double-counted (e.g. `plan_ms`
   vs `bake_ms`).

### E. Report and evidence

1. Compare the 60 s table in the report with
   `harness/perf/gate/capsule_*_60s_run{1,2,3}.json` and
   `python3 harness/perf/gate/summarize.py`. Check the per-run values, the
   60 Hz proxy, the age percentiles, and the transaction table.
2. Check the A/B claims: `capsule_walk_60s_combine1.json`,
   `capsule_walk_control_60s_budget1024.json`,
   `capsule_walk_60s_budget1024.json`,
   `capsule_walk_60s_combine1_budget1024.json`. Are the conclusions supported?
3. Look for overclaims: the live presentation gate is still outstanding; the
   milestone is a quantified miss. Any statement that sounds like a pass should
   be challenged.

## Commands

CPU / library:

```sh
cargo test --offline -p sdf-core
cargo test --offline -p sdf-app
cargo test --offline -p sdf-gpu --example clipmap_animation
cargo clippy --offline --workspace --all-targets
cargo fmt --all --check
```

Metal (focused, one test thread; this is a GPU suite, run it once if you run
it at all):

```sh
cargo test --offline --release -p sdf-gpu --test clipmap_edits --test selective_detail -- --test-threads=1
```

Evidence:

```sh
python3 harness/perf/gate/summarize.py
```

Do **not** rerun the 60 s benchmarks or the flythrough capture unless the user
asks; the evidence is already committed in the working tree.

## Known limitations, not bugs to rediscover

- The live display/presentation timing claim has not been measured; the 60 s
  runs are headless render-completion diagnostics.
- The edit-first and smaller-commit A/Bs are one 60 s run each; they are
  exploratory, not a three-run final A/B.
- The viewer UI gating was reviewed by reading code and unit tests; it has not
  been interactively exercised in this session.
- The 300-frame table is a quick diagnostic; the 60 s table is the gate run.
- The worktree is uncommitted by design.

## Deliverable

Return a concise review with:

- **Findings** — severity (blocker / correctness / measurement / test-gap /
  nit), file and line, the reasoning, and a concrete counterexample or test
  that would expose it.
- **Confirmed** — the claims you checked and believe are correct.
- **Open questions** — anything you could not settle by reading and testing.
- **No code changes.** If you find a bug, describe the fix and the regression
  test; do not apply it.
