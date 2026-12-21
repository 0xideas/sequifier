# Configuration naming reference

Sequifier accepts one canonical spelling and location for each authored setting.
See [configuration ownership](ownership.md) for the supported locations.

## Named structures and fixed shapes

Training uses named `model.interfaces`, `datasets`, `policy_bindings`,
`environments` and `phases`. The `plan` lists phase names. A phase source
selects a `dataset.view`. Supervised evaluation declares `sources` and an
optional `monitor`. Optimizers and schedulers use `{name, arguments}`.

The names `dependencies`, `data_identity` and `deferred_dependencies` are reserved
for checkpoint inventories. Choose other names for datasets and views. If a
metadata split has a reserved name, declare an explicit view with a different name.

Preprocessing declares a width and a fraction or cutoff for each named split.
The generated metadata records those names alongside physical split paths.

## Dimensions, counts, and selection

| Setting |
| --- |
| `model_dim` |
| `feed_forward.hidden_dim` |
| `num_heads` / `num_kv_heads` |
| `total_embedding_dim` |
| `position_encoding_scope` |
| `post_conv_normalization` |
| `frame_pooling` / `image_frame_pooling` |
| `pooling` |
| `support_length` |
| `decoder_support_length` |
| `max_depth_length` |
| `max_concat_tensors` |
| `run.execution.supervised.data_loading.num_workers` |
| `selection_weight` |
| `batches_per_selection` |

`model_dim`, `hidden_dim`, `output_dim`, `cell_dim`, `hidden_dims`, and
`feature_embedding_dims` describe different representation widths.
`total_embedding_dim` allocates aggregate static feature width. `context_length`
is temporal model input length; `max_context_length` is backbone capacity;
`max_depth_length` is child-collection capacity. `support_length` counts temporal
representations consumed by a decoder; `prediction_length` counts decoded positions.

`run.execution.supervised.max_concat_tensors` limits the number of feature tensors joined in
one operation. It defaults to 12 and must be at least 2.

In an interleaved supervised phase, `batches_per_selection` limits the
microbatches taken in one turn. With `selection: weighted_random`, a source's
`selection_weight` changes how often it is chosen until all sources run out.
With [`selection: proportional`](train.md#proportional-source-mixing), the
weight sets its share of the epoch's microbatches. Class and loss weights
control loss scaling independently.

## Training clocks and optimization

A batch is one forward/backward microbatch. An optimizer step applies gradients
for a role. An iteration is a complete policy transaction: imitation learning, IQL, and
DPO perform one optimizer step per role; PPO and GRPO may perform several.
An epoch is one pass through the applicable data, except in proportional
supervised phases where it lasts `budget.batches_per_epoch` microbatches.
Environment steps count transitions and generation steps count temporal
autoregressive output steps.

| Setting |
| --- |
| `accumulation_batches` |
| `batch_size` |
| `budget.epochs` |
| `budget.batches_per_epoch` |
| `budget.iterations` |
| `collection.groups_per_iteration` |
| `collection.env_steps_per_iteration` |
| `evaluation.cadence.epochs` |
| `evaluation.cadence.iterations` |
| `checkpoints.latest.epochs` |
| `checkpoints.latest.iterations` |
| `checkpoints.latest.batches` |
| `checkpoints.latest.minutes` |
| `checkpoints.keep.epochs` |
| `checkpoints.keep.batches` |
| `checkpoints.keep.iterations` |
| `log_interval_batches` |
| `stopping.patience` (evaluation observations) |
| `scheduler_step_on: optimizer_step` |
| `gradient_clip_norm` |
| `value_clip_delta` |
| `old_policy_target_kl` |
| `reference_kl_coefficient` |
| `max_advantage_weight` |

Budgets use `budget.epochs`, `budget.iterations`, `budget.env_steps` or
`budget.groups`. GRPO can also set `budget.max_env_steps`.
`batch_size` always describes a microbatch; its elements are examples,
transitions, preference pairs, or trajectories depending on the algorithm.

Keep optimizer roles `model`, `actor`, `value`, and `critic`. Third-party
constructor names and arguments remain unchanged under `arguments`.
`learning_rate` is Sequifier-owned; optimizer constructor `lr` is forbidden.
Scheduler `total_steps` remains an assertion against the resolved scheduler budget.

## Freezing, checkpoints, and direction

Freezing now belongs to `phase.trainability.roles.<role>` for all algorithms;
source-dependent supervised masks use `phase.trainability.by_dataset`.
`freeze`/`freeze_except` contain catalog selector objects, shared with optimizer
routing. Explicit module selectors and semantic scopes share the same selection language.

The run owns `recovery.resume` and `recovery.save_final_checkpoint`. Phase
checkpoint settings separate `checkpoints.latest` from `checkpoints.keep`.
Evaluation uses `before_phase`, `cadence` and, for supervised diagnostics,
`interval_batches` independently of checkpoint timing.
Handoff is `phase.model_selection.handoff`; source scheduling retains `selection`.
See [ownership](ownership.md) for the complete structure and stopping units.

## Inference, sources, and seeds

Inference selects a task with `task: forecast`, `task: policy` or
`task: embedding`. `artifact.paths` takes a list. Every request selects exactly one artifact. `input` describes rows or an indexed view. `output` configures
the table. Forecast and policy requests can select `rollout` for a trajectory.
Use `assertions` for checks against the artifact contract.

`run.reproducibility.seed` accepts an integer from 0 through 4294967295 or `random`. Random seeds resolve once to an integer
recorded in the effective configuration. `sampler_seed` controls an independent
search stream. Initialization and hash seeds stay scoped integer declarations.
`enforce_determinism`, `action_selection`, and `seed` remain independent controls.

Forecast rollout selects a window with `seed_window_index`. Policy rollout selects
a row with `seed_row_index`. Both accept a physical coordinate in `rollout.seed`.
The model declares its lagged inputs in `policy_bindings.<interface>.feedback`. Sequence tables
use fixed column names for [recorded actions and transitions](../policy-learning.md#offline-data).
Policy `scale` can use the model distribution or a fixed value.

## Search expressions

| Setting |
| --- |
| `sampler_seed` |
| `method: random` |
| `run.study_name` |
| `evaluation_script_path` |
| `evaluation_inference_config_path` |
| `$choices` |
| `$fixed` |
| `$variants` |
| `$range: {low, high, step?, log?, type?}` |

Primitive scalars are fixed replacements; ordinary mappings recursively patch.
`$fixed` replaces a complete mapping or list. `$choices` samples any complete
value. `$variants` patches with selected partial mappings and may have sampled
siblings. Integer list keys patch indexed entries. Bare lists are rejected.
Search operators reserve `$` and never depend on the base field's type.

`evaluation_metric_directions` uses `min` and `max`, matching monitor `direction`.
Training parameter paths are exactly the canonical training paths.

## Cardinality, initialization, and dtype values

| Setting |
| --- |
| `num_buckets` |
| `min_count` |
| `max_categories` |
| `column_data_types` |
| `xavier_uniform` |
| `xavier_normal` |
| `std` |

Use `Float32`, `Int64`, etc. for numeric storage. Preprocessing normalizes
case in `column_data_types`, so `float32` also resolves to `Float32`. Compute dtypes remain PyTorch-style `float32`, `bfloat16`, etc.
Standard methods such as `zeros`, `ones`, and `constant` remain separate methods,
even when some parameterizations are mathematically equivalent.

Probability types describe their unchanged mathematics:

| Previous type | Canonical type | Definition |
| --- | --- | --- |
| `normal_discretized_floor` | `clipped_rounded_normal_plus_one` | `max(round(Normal(mean, std)), 0) + 1` |
| `log_normal_discretized_floor` | `rounded_log_normal_plus_one` | `round(exp(Normal(mean, std))) + 1` |
| `poisson_floor` | `poisson_plus_one` | `Poisson(rate) + 1` |

## CLI

Use `sequifier COMMAND --help` for the supported overrides. Flags use
hyphens and require the full spelling. Some set nested fields.

| Commands | Flag | YAML field |
| --- | --- | --- |
| preprocess, train, infer | `--seed` | `run.reproducibility.seed` |
| preprocess, train, infer | `--run` | `run` mapping |
| preprocess | `--preprocessing-data-path` | `preprocessing_data_path` or the operation's source |
| train | `--model-name` | `run.model_name` |
| train | `--plan`, `--phases` | `plan` list and `phases` mapping |
| infer | `--model-paths`, `--model-interface` | `artifact.paths` and `artifact.interface` |
| infer | `--enforce-determinism` | `run.reproducibility.enforce_determinism` |

Use `--seed random` to request a random seed. Boolean configuration overrides
take explicit `true` or `false`, including `--enforce-determinism false`.
Command switches such as `--strict` and `--replace` take no value.
