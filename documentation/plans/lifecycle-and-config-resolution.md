# Align planning, recovery and publication

Use the same evidence for each decision in preview and execution. A fresh
publication records the settings that produced it. A phase extension compares
only the completed work. Reuse requires the requested files to be present
and current under the selected comparison mode.

## What reproduces today

These cases were reproduced in temporary projects at `9f8bcff5`.

| Issue | Change after a successful run | Observed result |
| --- | --- | --- |
| 7 | Simulate a change in the default for `normalize_real_columns` from false to true, then run preprocessing with `--apply-new-defaults`. | The receipt keeps the old producer and effective value, records true under `resolved` and schedules another rebuild. |
| 8 | Append a supervised phase that first evaluates `observations.validation`, an existing part. | The CLI previews a resume. Supervised and coordinated recovery both reject the added `split_paths.validation` key. |
| 9 | Delete the second prediction shard while leaving the first shard and directory intact. | Ordinary and strict global previews both report `no work`. |
| 11 | Complete a policy or mixed run with a terminal checkpoint and PT output, then enable ONNX through Python. | Both calls return successfully with the previous publication ID and no graph. |

## Implementation order

Start each change with its failing regression in the companion
`sequifier-test/local/unit/` suite. Land 7 and 9 independently. Implement 8
before 11 so the completed-run shortcut can be tested against a real extension.
Keep the current receipt, checkpoint and catalog formats.

### 1. Record the settings used for preprocessing (7)

In [preprocessing reconciliation](../../src/sequifier/planning/preprocessing.py#L402),
remove the [warning-based assignment](../../src/sequifier/planning/preprocessing.py#L504)
that replaces the current snapshot with the previous one.
[Comparison](../../src/sequifier/planning/artifacts.py#L247) already separates
upgrade warnings from reasons to rebuild. A warning alone still permits reuse.
When an input change, authored edit or missing output forces execution, the
worker uses the current config even without the flag.

Keep the current producer, authored and effective settings, origins and runtime
fields together. Capture the resolved configuration after seed binding. A
requested random seed stays `random` in the effective settings and the actual
seed appears in the resolved config and receipt. Preserve earlier publications
on preview, skip or failure. An affected project that still reports drift can
refresh its receipt with one successful `--apply-new-defaults` rebuild.

**Acceptance.** Extend `test_command_plans.py` for window and indexed storage.
Simulate an omitted default across two producers. Check that warning-only reuse
leaves the catalog and outputs untouched. Exercise explicit adoption and an
independently forced rebuild during drift. Read `current_receipt`, compare it
with the worker configuration, then verify a clean skip with and without the
flag. Retain the comparator tests in `test_state_tracking.py`.

### 2. Verify every recorded inference output (9)

In [the global preview](../../src/sequifier/io/inference_workspace.py#L326),
after settings and inputs match, compare `previous["outputs"]` with
`project.inventory(previous["outputs"])` using
[`differences`](../../src/sequifier/planning/artifacts.py#L168). Use the same
comparison as [preprocessing](../../src/sequifier/planning/preprocessing.py#L279).
Check only recorded members, including secondary tables, probability files and
rollout members. Ordinary comparison checks presence and kind. Strict comparison
also checks file observations using the existing project-copy rules.

Require a recorded primary output, a matching inventory, an existing destination
and no replacement request before choosing `skip`. Express this condition
directly instead of testing the text of the fallback reason. On a mismatch,
name the affected paths with `brief`, pass the decision through `lineage.check`
and keep the `--replace` hint when the destination remains. Preserve explicit
replacement, local CLI collision checks and ownership checks.

**Acceptance.** Extend `test_global_plan.py` and `test_project_plan.py`.
Check intact results, a deleted non-primary shard, a missing rollout member,
a file replaced by a directory and an in-place size change. Only the size
change should require strict mode for detection. Verify both global preview
and project overview are read-only, unchanged producers still skip and
replacement restores a clean preview. Keep `test_inference_idempotency.py`
as coverage for explicit invocations.

### 3. Compare the completed prefix before accepting an append (8)

1. **Derive the prefix once.** Keep the terminal-boundary checks in
   [`extension_size`](../../src/sequifier/artifacts/extension.py#L60). For a real
   append, build a comparison-only copy of the current resolved configuration.
   Reuse the [resolver's role and ordering rules](../../src/sequifier/config/train_config.py#L925)
   over the completed phases' `part_roles()`. For each existing dataset, retain
   its parts, including unused parts with empty role maps. Keep the current
   paths for prefix roles and reject missing required roles. Exclude datasets
   and roles introduced solely by appended phases. Start from the current view
   declaration order and stably sort training parts first, followed by validation
   and unused parts. Loader seeds
   [depend on part positions](../../src/sequifier/training/runtime.py#L156).
2. **Use that copy in both comparisons.** Apply it before
   [supervised restore](../../src/sequifier/training/checkpoint_service.py#L61)
   and [coordinated prefix comparison](../../src/sequifier/training/coordinator.py#L305).
   Extend [`prefix_settings`](../../src/sequifier/artifacts/extension.py#L34)
   beyond filtering top-level dataset names. When a native group spans the
   old boundary, retain roles from earlier completed groups in the parent plan.
   Keep checking part membership, view bindings, storage, model, seed,
   budgets and dependencies. Use the full configuration for suffix
   preflight, loaders, execution and new checkpoints.
3. **Make preview and execution agree.** Run the same read-only compatibility
   check before [returning a resume plan](../../src/sequifier/planning/training.py#L858)
   and under the writer lock before [pinning a handoff](../../src/sequifier/artifacts/extension.py#L122).
   Adapt the runner-specific checks in
   [`checkpoint_mismatch`](../../src/sequifier/planning/training.py#L515)
   with prefix budgets, saved backbone dependencies and the existing
   [native-to-coordinated transition](../../src/sequifier/artifacts/extension.py#L149).
   Preserve the ordinary recovery path for an interrupted extension whose
   checkpoint already contains the longer plan.

**Acceptance.** In `test_phase_extension.py`, use `prepared_values`, `append`
and `check_prefix` to cover CLI and Python, including mixed plans. Verify only
the suffix runs, validation actually reads its split, the run ID and selected
handoff weights survive, and an unchanged Python retry reuses the publication.
Include a role promotion that changes part order. Reject a changed prefix
path, phase budget or seed, and a missing suffix input. Check that rejection
leaves the rolling checkpoint and handoffs untouched. Retain interrupted
extension and `test_onecycle_extension.py` coverage.

### 4. Reconcile exports on completed Python runs (11)

Keep the run ID, selected checkpoint, committed phases and model destination
guards in [`completed_run_report`](../../src/sequifier/artifacts/reports.py#L184).
Once they pass, replace the prior-file existence check with the existing
[`publication_plan`](../../src/sequifier/planning/training.py#L957) using the
canonical resolved config. Pass `config.parent` from the
[policy runner](../../src/sequifier/rl/learner.py#L311). The
[coordinator](../../src/sequifier/training/coordinator.py#L574) already has it.
In the [supervised shortcut](../../src/sequifier/runtime/builder.py#L279),
retain the destination check and compare exports against the latest receipt.
The checkpoint's original export request can predate a successful re-export.

The planner compares `computation.export`, the paths requested for each weight
selection and the graph's external tensor files. Return the existing report
on `skip`. For `restore`, `publish` or `export`,
use [`repair_publication`](../../src/sequifier/planning/training.py#L1007)
and reload the report before returning. Use [`on_writer`](../../src/sequifier/training/distributed_strategy.py#L65)
under the existing run lock so all ranks observe success or failure. Preserve
the selected checkpoint, weight selections, original training observations
and CLI replacement rules. Keep export choices outside numerical training
identity. The portable-only completion path already uses this planner.

In both the policy and mixed reproductions, calling `publication_plan` and
`repair_publication` directly created the ONNX graphs and preserved checkpoint
and PT modification times. The next comparison returned `skip`.

**Acceptance.** Extend `test_terminal_publication.py` with final checkpoint
saving enabled. Start with PT, enable ONNX, repeat, change graph options at
the same path, remove a sidecar, then disable ONNX. Check the actual graphs,
per-selection paths, output inventory and recorded export settings. An
ONNX-only change must leave run ID, phase clocks, checkpoint, unaffected PT
files and backbone revision intact. An identical retry must keep the same
publication. A failed exporter must surface the error and allow retry.
Retain CLI and selected-backup coverage in `test_training_idempotency.py`
and `test_terminal_checkpoint_recovery.py`.

## End-to-end checks

- **CLI lineage.** Adapt the pipeline in `test_global_plan.py` to write multiple
  shards. Adopt a changed preprocessing default. Verify that global preview
  marks consumers stale while preprocessing skips. Refresh training and
  inference with `--replace`. Delete one shard and check that only inference
  needs work. Replace the forecast and require clean ordinary and strict
  global previews. Snapshot files and catalog state around each preview.
- **Python recovery.** Start with `mixed_policy_values`, append a supervised
  phase that first uses validation, then enable ONNX on the completed plan.
  Check that export uses the extended run's terminal selections, preserves
  all phase results and leaves the earlier handoff untouched. Repeat the
  request and confirm no further publication.
