# Configuration ownership

Training defines named resources and executes the phase names in `plan`.
A shared fragment can supply phases to several entry files. Each entry file selects
its own order and uses each selected phase once. Search parameters and CLI patches address a phase by name.

| Owner | Settings |
| --- | --- |
| `run` | Identity, resources, seed, recovery, logging, outputs and artifact publication |
| `model` | Backbone, named interfaces, input contracts and durable prediction geometry |
| `datasets.<name>` | Model interface reference, physical sources, optional partition and named views |
| `policy_bindings.<interface>` | Actions, feedback, units and return interpretation |
| `environments.<name>` | Environment factory, configuration and units |
| `phases.<name>` | Algorithm, inputs, objective, budget, collection, optimization and lifecycle |
| `plan` | Phase names in execution order |

## Datasets and views

Phases address `dataset.view`. Each view selects a set of source parts and,
where applicable, a split. The same reference selects the same rows in
training, evaluation and metadata fitting.

* A `prepared` source points to a preprocessing metadata file. With no explicit
  views, the dataset exposes the named splits common to its sources.
* An `indexed_sequence` source selects a named split, for example `dataset.json#train`. Each
  source is available as a view under its own name.
* A `sequence` source supplies episode data. A `preferences` source supplies
  a preference manifest whose spans refer to episode sources or recorded splits.
  Separate physical sources can serve as presplit views.
* Set `partition.validation_fraction` on a sequence or preferences dataset to
  generate `train` and `validation` views. Sequifier partitions the entire
  dataset using the run seed and keeps connected episodes, groups and duplicate
  content together. Restricting a view to particular parts preserves partition
  membership. Offline phases select training views and, when evaluation is enabled,
  the views to score.

This dataset combines both feeds for training and evaluates on recent customers.

```yaml
datasets:
  customers:
    sources:
      historical: {type: prepared, metadata_config_path: configs/historical.json}
      recent: {type: prepared, metadata_config_path: configs/recent.json}
    views:
      fit: {split: train}
      recent_holdout: {parts: [recent], split: validation}
```

## Model and phase settings

`model.execution.context_length` selects the temporal view. Backbone capacity
defaults to that length plus any static prefix. A phase selects its supervised
objective in `learning.objective`, including masking settings for BERT or the
trigger for next-occurrence training. The shared model has one durable
prediction view, inherited from an initialization artifact, inferred from the final supervised phase, or declared in
`model.execution.prediction_view`. Causal, final-value and next-occurrence objectives can follow one another because they share forward prediction geometry. A forward phase defaults to causal loss. BERT phases declare their masking settings. Each supervised dataset declares one
`learning.datasets.<dataset>.losses.<target>` entry with its criterion and
optional weight and class weights. A policy declares each lagged input under
`feedback.<input>` with its action and optional episode-start value.

| Algorithm | Phase budget | Input or collection |
| --- | --- | --- |
| Supervised | `budget.epochs`, plus `budget.batches_per_epoch` for proportional selection only | `sources` |
| Imitation learning | `budget.epochs` | `sources` |
| IQL, DPO | `budget.iterations` | Episode or preference `sources` |
| PPO | `budget.env_steps` | `collection.environment`, `collection.env_steps_per_iteration` |
| GRPO | `budget.groups`, optional `budget.max_env_steps` | `collection.environment`, `collection.group_size`, `collection.max_steps` |

Online phases reference named environments separately in collection and evaluation.
Evaluation owns its episode seeds, monitor and cadence.

## Run settings

`run.execution.device` and `run.execution.distribution` apply throughout training. Distribution selects
`local`, `ddp` or `fsdp`. FSDP also requires `cpu_offload`.
Supervised phases consume `run.execution.supervised` for compilation, data
loading and concatenation limits. See the [training precision reference](train.md#training-precision).
Both runners default to eager execution. Policy phases select `none`, `inner`, or `outer` with
`run.execution.policy.compilation.torch_compile`.
In a mixed plan, explicit layer storage dtypes, custom training integrations and
semantic optimizer groups apply to supervised phases. Offline policy phases
consume `run.execution.offline.episode_cache_size`.
Batch and iteration logging have separate intervals. A random run seed resolves
once and is recorded for recovery. See [training resource controls](../training/resource-controls.md).

By default training publishes a portable prediction model. A supervised run
can select multiple artifact formats and give each graph its own options.

```yaml
run:
  model_name: demand
  export:
    prediction:
      pt: {}
      onnx: {batch_size: 8}
    embedding:
      layers: [backbone.final_norm]
      onnx: {batch_size: 1, with_dropout: true}
```

Policy plans publish the portable prediction actor. Inference has its own
execution settings for device and batch size. Preprocessing workers are set
under `run.execution.data_loading.num_workers`. The YAML-based commands accept
`run.project_root`. Visualization, the plan overview and catalog queries use
`--project-root`.

## Phase settings

This fragment assumes an existing run, model and `events` dataset with a
categorical `event` target and train and validation views.

```yaml
phases:
  fit:
    algorithm: supervised
    mode: sequential
    sources:
    - source: events.train
    learning:
      datasets:
        events:
          losses:
            event:
              criterion: CrossEntropyLoss
              weight: 1.0
    trainability:
      roles:
        model:
          freeze:
          - component: backbone
            semantic_groups:
            - attention.qkv
    evaluation:
      sources:
      - source: events.validation
      monitor:
        source: events.validation
        metric: loss
        direction: min
      cadence:
        epochs: 1
      batch_size: 64
      before_phase: false
    model_selection:
      handoff: best
    stopping:
      patience: 3
      min_delta: 0.001
      on_trigger: end_phase
    checkpoints:
      latest:
        epochs: 2
        minutes: 30
      keep:
        epochs: [5, 10]
    budget:
      epochs: 10
plan:
- fit
```

Declare phase learning losses for all training and evaluation datasets.
Interleaved supervised phases use `selection` to choose `round_robin`,
`weighted_random` or [`proportional`](train.md#proportional-source-mixing).
Set `selection_weight` on each training entry in the phase's `sources` for
proportional selection. The same view can have different weights in different
phases. Use `model_selection` for model handoff, `curriculum.column` for
curriculum ordering and `learning.window_stride` for sampling stride.

Evaluation runs on its own cadence and at the final update. Supervised initial
and batch evaluations are diagnostic. Only scheduled epoch-end evaluation
selects best weights or consumes stopping patience. Policy initial evaluation
can select best weights without consuming patience. Stopping state is persisted
so resume cannot count an observation twice.

Each phase refreshes its rolling checkpoint according to `checkpoints.latest`
and retains specific positions in `checkpoints.keep`. Supervised phases use
epochs and batches. Policy phases use iterations, each a complete algorithm
transaction that can contain multiple optimizer steps. Imitation also supports
epochs. All phases accept elapsed minutes in `latest`. A retained save also
refreshes the rolling checkpoint. Neither schedule changes gradient accumulation
or triggers evaluation. By default, `run.recovery.save_final_checkpoint`
records the completed run in the rolling checkpoint.

## Parameter selection

Freezing and optimizer routing use the same catalog selectors: `component`,
`semantic_groups` (glob patterns), `parameter_kind`, `ndim`, named `interface`,
`branch_path`, or a `module` subtree. Conditions in a selector are conjunctive;
selector lists form a union. `exclude_modules` and `exclude_semantic_groups`
express explicit subtractions, for nested component policies.
Unknown or empty selections fail preflight. Every `semantic_groups` pattern must
match at least one eligible parameter within the selector's structural scope;
every `exclude_semantic_groups` pattern must match the positively selected scope
before exclusions are applied. Patterns are case-sensitive and are never
corrected or ignored. A valid alternative does not hide an unmatched pattern.
Overlapping and repeated matching patterns remain valid union selections.

For a shared parameter, each selector must cover all its structural aliases
or leave the parameter unselected. For example, when two image branches share
an encoder, selecting one branch alone fails preflight. Select their common
parent to include the encoder, or narrow the selector to private parameters
such as a branch's view embedding.

One parameter can have several semantic roles. With tied decoder embeddings,
both `embedding.input` and `decoder.output` select the same weight. Freezing
either role freezes the weight for both uses. An exclusion removes the whole
weight from that selector. Put both roles in a single optimizer group if they
should follow the same schedule. Assigning the weight to two groups is an error.

Initialization and `layer_type_dtypes` also resolve shared weights once. An
explicit setting on either role takes precedence over a default. Explicit
settings on both roles must agree. For example, a tied table and projection
cannot store their shared weight in two different dtypes.

For policy value and Q networks, `component: backbone` selects the history
backbone. Scalar value and Q heads belong to `decoder`, and the Q action
encoders belong to `ingestion`.

Each role accepts either `freeze` or `freeze_except`. Empty `freeze` masks nothing;
empty `freeze_except` masks everything and fails if an update has no trainable
parameters. Structural constraints remain: fixed Gaussian scales and frozen image
encoders cannot be enabled by a phase mask. Gradient freezing leaves model mode
semantics intact.

Supervised `trainability.by_dataset.<name>.roles.model` uses exactly the same
policy shape. A supplied role policy replaces the phase policy for that dataset;
absence inherits it. Only training datasets can have update overrides. Policy
algorithms reject source-dependent masks, and support their own declared role set.
Frozen gradients are removed before AMP handling and stepping, so momentum and
weight decay do not update them. Masks are recalculated at phase boundaries.

## Recovery

Run checkpoints contain the current resolved settings, phase state and input
identities. Recovery requires these to agree with the requested run. Portable
model artifacts contain only the facts needed to reconstruct model execution.
