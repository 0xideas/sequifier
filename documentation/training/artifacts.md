# Training artifacts

Supervised learning, imitation learning, IQL, PPO, DPO, GRPO and mixed plans use the
same output, checkpoint, report and scalar metric formats. Sequifier checks
generated artifact formats when it loads them.

## Configuration and layout

All paths are relative to `run.project_root` unless absolute.

| Setting | Default |
| --- | --- |
| `run.outputs.model_path` | `models/<model_name>.pt` |
| Rolling checkpoint for automatic resume | `checkpoints/<model_name>/<model_name>-latest.pt` |
| `run.recovery.resume.checkpoint_path` | Unset. Select a specific recovery input with `policy: required`. |
| Run manifest | `checkpoints/<model_name>.json` |

The final model and recovery checkpoint paths use the `.pt` extension. Each runner
publishes the canonical model selected by the final executed phase’s
`model_selection.handoff`. The backbone repository uses that selection too.
When best and last identify different updates, Sequifier publishes the other
model beside the selected one. For example, with `handoff: best`, a selected
`weather.pt` is accompanied by `weather-last.pt`. With `handoff: last`, the
alternative is `weather-best.pt`. A single update or an unavailable best needs
only one file. Every configured graph uses the same rule, for example
`weather.exports/weather-prediction-main.onnx` and
`weather.exports/weather-last-prediction-main.onnx`. The manifest maps
equivalent roles to the same files.

When `model.backbone.repository` is configured, the project stores the
latest pointer and immutable revisions in `backbones/<backbone_id>/`.
All runs using that ID share the repository, including runs in different
studies. Both `train --replace` and `purge` preserve it, so a new run can
still load a revision published by a replaced or purged producer.

When replacing or retiring a graph directory, Sequifier checks that the previous
run report for the same configuration and model path lists every graph and
external tensor file. Unrelated entries and symlinks block replacement. A
PT-only update leaves an unrelated graph directory untouched.

### Recovery and handoff

All three runners write active progress to `<model>-latest.pt`. At phase completion the checkpoint records the chosen model, its origin phase and transaction, and the runner's recovery state. With a best handoff, the next phase receives the best weights even when the last optimizer update used different weights. A compatible successor can carry the best candidate even across an optimizer reset. Exact recovery preserves the last update's optimizer and weights together. A historical best needs only its weights, metric and origin.

Under `checkpoints/<model>/`, Sequifier uses the following paths. Study trials insert `<study>/` before `<model>/`.

| Path | Contents |
| --- | --- |
| `<model>-latest.pt` | Rolling recovery point, including the terminal handoff when enabled |
| `runs/<run-id>/<phase>/handoff-<session-id>.pt` | Completed intermediate phase and its selected executable model |
| `runs/<run-id>/<phase>/epoch-000005.pt` | Retained supervised epoch 5 |
| `runs/<run-id>/<phase>/batch-001000.pt` | Retained supervised batch 1000 |
| `runs/<run-id>/<phase>/iteration-000025.pt` | Retained policy iteration 25 |

The writer serializes each recovery point once. A named checkpoint and the rolling name share the file through a hard link. Subsequent saves atomically replace the rolling name. Replaying a retained position preserves the first snapshot at that name. Each session that completes an intermediate phase gets its own handoff, so older checkpoints can still refer to the handoff they consumed. This layout requires hard-link support in the checkpoint directory.

By default `run.recovery.save_final_checkpoint` commits the final recovery
state to the rolling path. Set it to false to publish the portable models
without an extra recovery save. The manifest then records a null
`checkpoint_path`, and the final phase points to the main PT. Earlier
retained checkpoints and handoffs stay resumable. Keep the published PT
files for re-export if there is no final checkpoint.

To append work, add new phase names to the end of the completed plan and
run the original training configuration again. This requires the terminal
checkpoint. Sequifier preserves that boundary as an intermediate handoff
before advancing the rolling file. The successor receives the configured
selection. A compatible optimizer can continue only from a last handoff.
A stop in the last scheduled phase permits extension. If stopping skipped
later scheduled phases, start a new run from the selected PT instead.
A portable PT alone can initialize an independent run with fresh optimizer
state.

### Keeping specific updates

Set `checkpoints.keep` on a phase. Positions start at one and reset for each phase. For example, a supervised phase can request these snapshots.

```yaml
checkpoints:
  latest: {epochs: 2, minutes: 15}
  keep:
    epochs: [5, 10]
    batches: [1000, 2500]
```

Batches accumulate across epochs in the phase. A retained batch must close an optimizer update under the phase's batching and accumulation settings. Sequifier validates the requested positions before executing the phase. The epoch snapshot includes end-of-epoch evaluation, scheduler progress and the stopping decision. When a batch ends an epoch, requesting both positions captures the two distinct recovery states. Policy phases use `checkpoints.keep.iterations`, for example `[25, 100]`, to keep completed policy transactions. Early stopping can end a phase before a requested position.

Select a retained file or an intermediate handoff with `run.recovery.resume.checkpoint_path` and `policy: required`. Recovery uses the recorded run identity, original training inputs and any committed rollout data. Metric logs remain independent of checkpoints. During training, later saves continue updating the rolling path. Training with `--replace` preserves checkpoint history. A pin during collection or a handoff that can restart a consumer keeps the whole collection, including any parts needed by alternate replays. A pin before the producer starts does not by itself keep that producer’s rows. An explicit `sequifier purge` removes owned outputs, including retained checkpoints, while respecting other live users of a collection.

If publication was interrupted after the final checkpoint, you can select a
backup of that checkpoint to finish publication. When no training remains,
Sequifier reads the selected file and leaves the rolling checkpoint untouched.
The run manifest points to the selected file. Keep it available for later
re-export or plan extension.

The run manifest identifies the public model, each phase handoff, dependencies and exports. The project catalog stores the manifest and its publication ID. It can restore a missing manifest at the same path. The terminal checkpoint holds the executable model used to restore a missing public model.

Logging directories and collection output directories are reserved
output namespaces. Model, report, checkpoint and manifest files must be distinct
and cannot overlap reserved namespaces or source data. Validation runs before
publication, including generated handoff and collection destinations and symlink escapes.

## Portable models and recovery

Portable models use the `sequifier_model` artifact type.
Their execution contract embeds interfaces, codecs, normalization, policy
bindings and units. Policy execution reads units from the selected interface;
provenance is not a second source of execution configuration.

All newly written run checkpoints have the same envelope:

```text
artifact_type: sequifier_run_checkpoint
model: <portable model payload, or null before the first model exists>
recovery_type: supervised | policy | learning
recovery: <runner-owned recovery state>
```

The recovery payload retains optimizer, scheduler, sampler, RNG, selection and
algorithm-specific state. Exact recovery validates the runner type as well as
the required fields and update settings of the selected runner. A completed
native plan can become the prefix of a mixed plan when you append phases.
Inference, initialization and analysis use the common embedded `model`, without
having to parse recovery state or supply training YAML. Loading a checkpoint
that precedes the first executable model raises an explicit error. A mixed-plan
envelope embeds the last committed incoming phase model; its recovery payload includes the active native runner state for in-phase progress.

## Changing settings on resume

An exact resume restores weights, optimizer and scheduler state, random state,
and data-loader progress. The following edits are supported on an active run.

| Setting | Resume rule |
| --- | --- |
| Logging intervals, class-share columns, rolling and retained checkpoint schedules, final export formats | The new settings govern future publications. |
| Epoch, iteration, batch and timed saves | Scheduling does not force evaluation or change optimizer timing. Supervised integration callbacks retain checkpoint timing because they receive checkpoint events. |
| Evaluation timing | May change for observational evaluation. Early stopping, best-model handoff (including a candidate carried into a later phase), and metric-driven scheduling retain their evaluation timing. Changing observational evaluation can change reported metrics and the best metric seen. |
| Active phase budget | May extend an unfinished phase or shorten it to a boundary still ahead of saved progress. The applicable clock is epochs, iterations, environment steps, or groups. A OneCycleLR phase retains its budget. Completed and future phases retain theirs. |
| Loader and cache settings | The RAM limit and offline episode cache size may change. The prepared loader treats zero and one worker as one sample partition. Other worker-count changes alter partitioning. Folder datasets retain their eager or streaming mode. Single-file and indexed datasets use the same loader when the RAM-loading flag changes. |

The checkpoint records the settings and state needed to validate a requested continuation.

To change the optimizer, learning rate, batch size, loss, or data intentionally,
start a separate run with a new model name and set `initialize_from` to a
compatible saved model or checkpoint. That starts fresh optimizer, scheduler,
and sampling state and records the initialization source.

## Reports and discovery

Standalone runs publish `checkpoints/<model_name>.json`. Study trials publish
`checkpoints/<study>/<trial>.json`. The manifest identifies the logical run,
session, status, completion reason, model, checkpoint and exports.

Each entry in `phases` identifies the phase index, name, algorithm and handoff.
Its `model_path` locates the selected checkpoint or the final portable model. The entry records the monitor
and direction, selected metric, `selected_phase_index`, selected transaction,
final clocks, provenance and stop scope. Ordinary budget completion uses
`completion_reason: normal_completion`. Unavailable measurements are null. The Python policy and mixed-run APIs expose
these same summaries as `PhaseResult` objects in the returned `phases` tuple.

A policy model carries its run ID, selected handoff, initialization source and
transfer details. Its embedded execution contract supports inference independently
of the manifest and logs.

## Logging and scalar metrics

All phases share one text log per rank. Dataset messages carry a dataset tag.
Rank zero appends measurements to model-level tables as they arrive. The default
`run.logging.metric_tables: [full]` writes `*-training-full.csv` and
`*-validation-full.csv` on first use. Add `condensed` to request
`*-training.csv` and `*-validation.csv`, or use `[]` to disable scalar tables.
Search with built-in scoring or pruning and training visualization need full tables.
Each row identifies its session, run, dataset, part, phase, algorithm and step
where applicable. Resuming starts a new session. Steps can recur across sessions.
Full tables also include UTC timestamps. Named scalar
observations use `metric`, `target`, `value` and `is_primary`; aggregate observations use `target: __total__` and action-field observations name their target. Policy rows name the dataset and view in `dataset` and
`part` when the observation can be attributed to each. Online observations leave
both empty. Multi-source offline evaluations write each source to the full table and the pooled monitor to both tables. Per-source rows have an evaluation kind prefixed with `source_`. The phase summary records the policy interface in `provenance.model_interface`. Imitation learning rows record the sampler epoch (zero at initial evaluation, then one-based).
Within a `run_id`, `global_step` advances once per supervised training batch or
completed policy iteration. It carries across phase transitions, optimizer resets,
and checkpoint recovery. Metrics from the same training position share a step,
including an evaluation before the next update. Sparse logging can skip step
numbers. Phase summaries record the final value in `clocks.global_step`, alongside
the algorithm's own training counters.

Each supervised training window records the batch and global step of its
dataset's last batch. Rolling checkpoints, retained checkpoints and epoch ends
close every open window, even before the logging interval elapses. Windows
written together can therefore have different steps. On a single-process
interruption, the session also records observations from any partial update
that recovery will replay. A target with no valid labels in the
window has an empty loss cell. The total sums the weighted losses of observed
targets and stays empty when no positive-weight target has labels. Validation
requires labels for every positive-weight target.

Run `python tools/extract_validation_losses_to_table.py <model-validation-full.csv>`
to write a sibling `-wide.csv` with one row per evaluation. It keeps the run,
phase, algorithm, dataset, progress and timing fields. Each recorded metric and
target has a column. The primary metric, target and value also appear together.

| Phase | Validation measures available in the wide table |
|---|---|
| Supervised | Total and per-target loss and baseline loss, plus accuracy for each categorical target with valid labels |
| Imitation learning | Joint and per-field action loss, categorical accuracy, and persistence loss for regression fields with previous-action inputs |
| IQL | Joint and per-field action negative log likelihood, categorical accuracy, Bellman residual, value estimate and minimum Q estimate |
| DPO | Preference accuracy, margin, DPO loss and chosen/rejected sequence lengths |
| PPO and GRPO | Completed return and length, return spread and range, censoring, timeouts, success rate when available, and GRPO score when evaluated |

An evaluation with an unavailable policy monitor retains its diagnostics and
leaves the primary value empty. An empty metric cell in a mixed run means the
evaluation has no recorded value for that measure.

Iteration-budgeted policy phases leave `epoch` empty. Policy plots use the
committed iteration for progress.

`run.logging.log_interval_batches` controls supervised training observations;
`run.logging.log_interval_iterations` controls policy training observations and
defaults to 10. Mixed plans may configure both. Evaluations are written whenever
the phase evaluation schedule runs, and final policy training progress is always
written. Policy training losses average all scored items since the previous observation.
Imitation and IQL count decisions, DPO counts pairs, PPO counts scored decisions across
optimization passes, and GRPO counts scored trajectories. The full CSV reports the
window size as `window_iterations`. Each field loss has its own valid-action count.
Component timings and `seconds_per_iteration` are means per iteration. Other
iteration diagnostics, including optimizer clocks, describe the last iteration.
The full tables include the observation count for each offline policy target metric.

Training rows record the learning rate in force at the final batch or policy
optimizer update in the window, before the step scheduler advances it.
Validation rows record the rate at evaluation time. Categorical policy accuracy
and predicted shares condition on the recorded prefix and exclude inactive
fields and invalid horizons. Persistence compares a real action with its
visible previous-action feedback in the configured loss coordinates.

Supervised, imitation and IQL validation write predicted shares for the categorical
fields selected in `run.logging.class_share_log_columns`. Keys name model
interfaces. For example, this requests one field on the `controller` interface.

```yaml
run:
  logging:
    class_share_log_columns:
      controller: [action]
```

The default is an empty mapping. Omitted interfaces and empty field lists
disable share collection. The writer creates `*-validation-class-shares.csv`
on the first selected distribution. Categorical accuracy is measured independently.

With `run.logging.rollout_diagnostics: true`, online policy runs write `*-rollout-diagnostics.csv` when an event occurs. Each
row identifies the run, session, phase, algorithm, iteration and global step.
The `event` column distinguishes collection, evaluation and continuation.
Its JSON `payload` holds completed PPO episodes, GRPO trajectory lengths,
cutoffs and group start tokens, evaluation episodes and selection settings, or
restart details. These events follow the rollout lifecycle even when scalar
training observations span several iterations.

Policy rows use `iteration` and `iterations_total`
for progress. Their batch fields are empty. Supervised training rows use
`seconds_per_batch`, `batch`, `batches_total` and `window_batches`.
Validation `elapsed_seconds` measures the
evaluation itself. Condensed policy tables contain the primary training metric or evaluation monitor and any total baseline loss. Full tables include secondary metrics, numeric
status flags and non-actor optimizer learning rates. An unavailable evaluation
monitor is identified in the operational log. Policy iteration clocks count committed updates, even when an iteration
contains several optimizer steps. Policy visualizations display the actual
monitor names on a linear scale and do not invent baseline measurements.

Hyperparameter search reads the selected metric from the final phase summary in the run manifest for
supervised, policy, and mixed plans. The monitor supplies the default optimization
direction. Each sampled run has its own training outputs, including any rollout
collection manifests. See the [hyperparameter search guide](../configs/hyperparameter-search.md).

## Inference and collection outputs

Forecast and policy tables contain `sequenceId`, `itemPosition` and named
predictions. For one-step forecasts and policy decisions, history through
position 7 predicts the target at position 8. BERT predictions use the
reconstructed item's position. Embeddings use numbered vector columns and
label the input position, or the target position on a prediction-aligned split.

Sequifier chooses forecast and embedding identifiers from the window settings
before writing any rows. Every part has the same columns, even for short
sequences where the configured windows never overlap. Rows stay in their
original order.

| Window placement | Identifiers beyond `sequenceId` and `itemPosition` |
| --- | --- |
| Prediction-aligned split or fresh right-edge prediction | None |
| Fresh observed positions | `subsequenceId` when a window emits more positions than the stride (default `context_length`) |
| Unaligned prepared split | `subsequenceId` when a window emits multiple positions or `input.window_stride` fits multiple model windows inside a stored window |
| Autoregressive generation from a single prepared CSV or Parquet file | No `subsequenceId`, since only the first stored window seeds each sequence |

For prepared inputs, `windowStartOffset` also identifies the model input start
within a stored window when multiple starts fit and their stride is shorter
than the number of emitted positions. This count is `generation_steps` for
autoregression and `prediction_length` otherwise. Unaligned preprocessing
can place stored windows just one item apart to cover the end of a sequence.

With `output.output_probabilities` enabled, each categorical target has a
separate table under
`outputs/predictions/<model>/probabilities/<target>/part-NNN.<format>`.
Columns use class labels by default. Forecasts with `output.decode_categories: false`
use global category IDs in decoder order. For a categorical policy, sum the logs of
the selected actions' conditional probabilities to recover the joint log
probability. Policies with any real action also write `action_log_probability`
in the prediction table to include the continuous density terms.

All table inference routes accept `output.path` for one model. A relative path resolves
under `run.project_root`. An absolute path is used directly. Each prediction or embedding part appends
`-part-NNN` to the stem inside the result directory. For example, `actions.csv` produces
`actions/actions-part-000.csv` and subsequent parts as needed. Its probability
files appear under `actions/probabilities/<target>/`. All tasks stream one file per nonempty table by default. Set `output.shard_size`
to cap the number of rows per file.
Every categorical probability part follows its prediction part’s row order.
The inference batch size controls model execution independently of file boundaries.

Forecast and policy rollout use the shared validated trajectory record.
PPO and GRPO write a collection when a later phase consumes the rows or you
request `collection.output`. Internal collections live under `checkpoints/`.
Explicitly published collections live under `rollouts/` and can also serve
later phases. Read the ordered Parquet parts through the collection manifest.
See [Reusing rollout data](../rollout.md#reusing-rollout-data). When you enable `collection.output.include_scores`, the `__collection` struct holds algorithm-specific diagnostics.
The manifest, supervised preprocessing and policy import share the same row
coordinates.
