# Local rollouts

Forecast and policy rollout share trajectory recording but retain distinct adapter
protocols. Both execute one local episode/fragment, own adapter cleanup, and atomically
publish the observation table and sequence metadata at `rollout.output.manifest_path`. Omit the top-level `output` block.
A forecast rollout also excludes `generation_steps`. A retry can repeat
environment interactions even when no manifest was published.

## Forecast configuration and protocol

Forecast rollout supports CPU, real scalar temporal/static inputs, and one-step
`causal`/`final_value` models with `target_offset: 1`, using PT or schema-bearing ONNX.
The example assumes a model with inputs `x` and `disturbance`, a prediction
for `x`, and a recorded `test` split. Replace `application.adapters:make_environment`
with an importable factory implementing the protocol below.

```yaml
task: forecast
rollout:
  max_steps: 100
  seed_window_index: 0
  output: {manifest_path: outputs/trajectory/manifest.json}
  environment:
    factory: application.adapters:make_environment
    config: {}
  bindings:
  - input: x
    source: prediction
    key: x
  - input: disturbance
    source: environment
    key: disturbance
artifact:
  paths: [models/forecast.pt]
input:
  split: test
```

Run `sequifier infer configs/infer.yaml`. `seed_window_index` selects
one prepared window in dataset/chunk order, following normal stride/window rules
before first-subsequence filtering. Its final input observation is the seed. Both
selectors use the same split and history rules. An aligned window can end its
input in the previous split to predict the first item of this split. Selecting
that window fails because the seed belongs to the previous split. Window numbers
stay unchanged. Each temporal input needs exactly one producer;
static inputs cannot have bindings. Extra/missing environment fields fail validation.

Forecast adapters subclass `ForecastRolloutAdapterBase` from
`sequifier.rollout_api`. They implement `reset(ResetRequest)`,
`step(StepRequest) -> StepResult`, and `close()`. The same module exports the
request and result types.
Factories receive `environment.config` as keyword arguments. Reset initializes from
the supplied history without executing a transition; step receives copied current
observations, forecasts and static values. It returns external inputs, a finite reward
and separate Python boolean `terminated`/`truncated` flags. Adapters must not autoreset.

Adapters and trajectories use input units. Both seed selectors decode observations and
static inputs from the selected indexed view. Fresh input uses the same projection with
frozen training metadata. Normalized numbers are inverted at stored precision.
Forecast reset receives the entire seed history and its attention mask. If a valid row
contains a discarded observation, seed selection reports the sequence, position and
field before reset. Left padding has no corresponding observation.
When the model uses `incomingActionPresent`, each seed row marked present must
include a recorded action for every forecast target. Sequifier uses those actions
to reconstruct the flag when reading the rollout.

## Policy rollout

The adapter receives the selected current observation and static inputs. With
`input.layout: raw`, Sequifier preserves their original values before applying
the policy's frozen transforms. An indexed source must retain enough information
to recover these inputs. Discretization bins, hash buckets and fallback tokens
alone cannot supply a concrete value. A masked current observation, including an
image-only observation, also prevents reset. Earlier masked rows
retain their history positions and incoming actions. The model sees masked
feature values, zero pixels and no valid frames for these rows. Static inputs
remain available. Depth masks restore empty slots, and action presence distinguishes
absent feedback from a recorded zero even on a masked row.

Policy rollout uses the [online policy adapter](policy-learning.md#online-adapters),
matching `units` and seeded `reset_from_observation`. It selects
a row with `seed_row_index` from the same input as policy prediction, including
a named indexed split. The seed coordinate identifies the last observation available to the policy. It executes
named policy actions. By default `seed_history: available` uses preceding observations from the selected sequence
up to the artifact’s context length, with recorded action feedback and return budgets.
This includes saved history preceding the first row of a continuation.
The policy applies its frozen codecs and input mask to the seed history.
Earlier indexed observations can retain fitted hash buckets and fallback
tokens in the rollout manifest. Replay these with the same fitted vocabulary.
A feedback policy reads the incoming action on each observation. A policy that uses only
`incomingActionPresent` still needs the actual actions for a replayable rollout
history after reset. Set `seed_history: current`
to start with the selected observation and its incoming action. See
[inference options](configs/infer.md#policy-model-interfaces) and the
[Python example](example_inputs/ppo_toy_control.py) which accepts a PPO config path.

Both modes accept a physical seed coordinate in the selected input split. Use exactly
one selector. Ordinal selection uses a zero-based `seed_window_index`
for forecasts or `seed_row_index` for policies. Coordinate selection stays stable
when the same items are repacked into different shards. In an indexed split, a
seed must belong to the split and fall within a covered window. Forecasts use
the same window width as inference, including any widening to fit the model.
Policies use the coverage recorded during preprocessing. If a sparse stride
leaves a gap, history starts again at the first covered item after the gap.
Aligned windows can retain context from before the split.

```yaml
rollout:
  seed: {sequenceId: 42, itemPosition: 17}
  output: {manifest_path: data/simulation/manifest.json}
  # Keep the existing environment, max_steps and any forecast bindings here.
```

## Reusing rollout data

A sequence with `N` actions has `N + 1` observation rows. Each sequence starts at
`itemPosition = 0`. After each action the collector appends its resulting
observation, executed action, raw reward and termination flags at the next
position. Reset has no incoming action. A seeded rollout can have an incoming
action at position zero, which supplies context only. Sequifier includes
recorded seed actions when fitting vocabularies and normalization statistics
and skips missing reset actions. Supervised training
excludes position zero from action targets while keeping the observation
available. A policy forecast needs a real decision row before the action.

| Position | Observation | Incoming action | Incoming reward |
|---|---|---|---|
| 0 | O0 | empty at reset | empty |
| 1 | O1 | A0 | R0 |
| 2 | O2 | A1 | R1 |

Set `output.manifest_path` for inference. For PPO and GRPO training, set
`collection.output: {}` on each phase whose trajectories you want to publish.
A single run stores its rollouts under `rollouts/<model-name>/`. A search trial
uses `rollouts/<study-name>/<trial-model-name>/`. Both paths start at the project root.

The phase report names the published `collections/<phase>/<run-id>/manifest.json`
in `sequence_manifest`. Read the Parquet parts listed in the manifest in order.
An episode can span several parts. After a resume the directory may also contain
files needed only by older checkpoints. The manifest selects the current dataset.

Training closes a part at a recovery save, at the size limit or at phase completion.
Distributed runs can write separate parts per rank and update. Resuming from a
checkpoint reuses its recorded parts and writes new ones for subsequent rows.
The new manifest becomes visible in one atomic replacement.

A small scalar static record for a single sequence fits directly in the manifest.
Larger static inputs use the Parquet file named in `sequence_metadata`, with one row per sequence.
Both forms include `sequenceName` and `groupId`. Inference rollouts store these
fields once per episode even without static inputs. Training collections without
static inputs keep them in the decision table. The manifest declares action
aliases and the observation mask column. An inference rollout with no masked
observations and no configured mask omits that column and records
`mask_column: null`. Collection diagnostics on row 1 describe the
choice of A0 at O0. At a PPO chunk boundary the next chunk appends only the
arrivals produced by its own actions.

Use the manifest as `preprocessing_data_path` for supervised learning. History
through position `i` predicts the action on row `i+1`. The final row supplies
the last target. A split owns a label by its target coordinate. In policy and
one-step forecast prediction files, `itemPosition` identifies that target row.
Rollout seed coordinates identify the observation where the decision starts. The derived
numeric feature `incomingActionPresent` distinguishes reset from a recorded zero
action. Forecast rollouts populate this feature automatically when it is a model input.
An observation mask hides sensor features while retaining recorded action feedback.

For policy learning, set the sequence source's `manifest_path` or pass it to
`prepare_policy`. Forecast predictions used as actions require
`action_semantics: executed_predictions` and matching policy action names.

A later phase in the same training plan can refer to an earlier PPO or GRPO
phase by name. Omit `collection.output` when only the training plan needs these
rows. Sequifier keeps the collection under
`checkpoints/<model-name>/collections/<phase>/<run-id>/` for the consumer and
for recovery. Search trials also include the study name before the model name.
If you request a public collection, later phases use that same dataset.
Without a scheduled consumer or a publication request, training writes no collection.

```yaml
datasets:
  simulations:
    model_interface: actor
    sources:
      recorded:
        type: rollout
        phase: collect
        preprocessing_config_path: configs/preprocess-simulations.yaml
```

The preprocessing config supplies the feature roles and named splits. The consumer
builds its indexed view in a temporary directory. Equivalent recipes can share
this view during the training invocation. Sequifier removes it on exit. Its dependencies are the collected data, recipe and external
inputs such as frozen metadata, ID maps and media. To retain an indexed dataset
for another command, request a public collection and run preprocessing against its manifest.

An omitted seed uses the standalone preprocessing default. An explicit integer
fixes the split assignment in both routes. In a training plan, `random` uses
the resolved run seed so recovery can reproduce the split. Explicit views can select existing
parts before collection and the produced part after collection. A generated
partition uses all its source parts to assign membership. For direct policy
consumption, omit `preprocessing_config_path` and select the whole source or use
the dataset's `partition` settings. Supervised phases consume prepared splits.
Use the normal phase source references, such as `simulations.train`, to select
the resulting view.

## Boundaries and trajectory API

Each invocation starts a new episode. A completed inference publishes its trajectory
once. An interrupted attempt can be run again from the seed. True termination disables bootstrap and
truncation retains the final pre-reset successor. `max_steps` is a collection budget:
exhaustion sets `collection_cutoff` without inventing a boundary. Optional
`max_episode_steps` imposes a truncation. For return-conditioned policies with a
finite return horizon, that horizon ends the episode without bootstrap. It is
used automatically, and an explicit `max_episode_steps` must match it.
Every policy step must return its actual successor observation, including
the terminal step. Supply that observation before resetting the environment.
The collector closes adapters on success/failure; construction failures remain the
factory's cleanup responsibility.

Trajectories record seed/mask/static values, bindings, ordered transitions, original
unit predictions/actions/rewards, successors, boundary flags, total return and provenance.
Validation checks continuity, producer coverage, IDs, totals, finite values and boundary
semantics. Policy records also retain joint execution metadata and transform latents.

`sequifier.rollout_api` exposes `collect_rollout`, `save_trajectory`, `load_trajectory`
and `validate_trajectory`. Direct forecast predictors consume a copied `SeedHistory`
and return named forecasts; optional `history_validator` checks the initial and every
successor history. `sequifier.rl_api.collect_policy_rollout` provides policy collection.
Standalone trajectories do not imply simulator snapshots or exact resumability.
