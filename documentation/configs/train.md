# Train Command Guide

Training publishes the selected PT at `run.outputs.model_path`. If best and last come from different updates, the other PT sits beside it with a `-best` or `-last` suffix. Configured ONNX graphs follow the same selection rule in the sibling `<model-stem>.exports` directory. Changing only `run.export` and running the original training config again refreshes the graphs without further training.

For imitation learning, IQL, DPO, PPO and GRPO, see [policy learning](../policy-learning.md) or run `sequifier docs policy`.

`sequifier train` trains one shared transformer backbone through one or more
named model interfaces. An interface is an ingestion module, its generated
adapter, and a decoder. Phases own batching, learning, trainability and lifecycle controls; datasets own sources; `model` owns architecture and execution contracts. See the [ownership reference](ownership.md) for the complete field map.

```console
sequifier train configs/train.yaml
```

Run `sequifier plan train` to check the default config and prepared inputs.
For example, preview a one-epoch experiment with the generated `fit` phase.

```bash
sequifier plan train --model-name pilot --phases '{fit: {budget: {epochs: 1}}}'
```

Remove `plan` to execute. The YAML mapping updates the named phase and
preserves its other fields. A list such as `--plan '[fit]'` replaces the
entire phase order. Choose distinct output paths if the config sets them explicitly.

## Training precision

`run.execution.precision` controls precision across supervised and policy
phases. See [autocast and matrix precision](../training/resource-controls.md#autocast-and-matrix-precision).

## Minimal named configuration

This example trains a causal model for one epoch on a preprocessed categorical
column named `event`. The metadata file supplies its vocabulary and split paths.
For this example, preprocess `data/events.csv` with `categorical_columns: [event]`
and a `train` split of width at least 129 for 128 inputs and one future item.
The `sequifier make` example uses a different column (`value`) and width (49).

This first example is a complete training config. Later blocks that show only
selected fields illustrate edits to a larger config. Keep its `run`, model,
datasets, phase sources, budgets and losses when applying those edits.

```yaml
run:
  model_name: event-model
model:
  execution:
    context_length: 128
    prediction_view: causal
  backbone:
    architecture:
      model_dim: 64
      num_layers: 2
      attention:
        num_heads: 4
      feed_forward:
        hidden_dim: 128
  interfaces:
    event_prediction:
      input_columns:
      - event
      target_columns:
      - event
      ingestion:
        type: embedding
        output_dim: 64
      decoder:
        type: linear
        prediction_length: 1
datasets:
  events:
    sources:
      original:
        metadata_config_path: data/events/metadata.json
        type: prepared
phases:
  train_events:
    mode: sequential
    learning:
      datasets:
        events:
          losses:
            event:
              criterion: CrossEntropyLoss
    algorithm: supervised
    budget:
      epochs: 1
    sources:
    - source: events.train
plan:
- train_events
```

Define a model or load one with `initialize_from`. Dataset-backed phases
refer to `dataset.view` in `sources`. An unambiguous interface can be inferred.
Online policy phases use `collection.environment` instead. See the [naming reference](naming.md).

To condition every model window on features from a separate per-sequence
table, preprocess with `static_data_path` and configure the interface:

```yaml
model:
  interfaces:
    default:
      input_columns:
      - event
      static_conditioning:
        columns:
        - account_type
        - account_age
        feature_embedding_dims:
          account_type: 16
          account_age: 8
      target_columns:
      - event
      ingestion:
        type: embedding
        output_dim: 128
      decoder:
        type: linear
        prediction_length: 1
        support_length: 1
```

The static columns are separate from temporal `input_columns` and targets.
They are looked up by `sequenceId` for every sampled window, including windows
from the middle of a sequence.
`feature_embedding_dims` assigns a width to each static feature; real features
with width greater than one use a learned projection. Alternatively,
`total_embedding_dim` distributes a total width automatically when all static
features are categorical or all are real. For mixed types, specify
`feature_embedding_dims`. If neither option is set, categorical widths use
the existing cardinality-based default and real features use one channel.
The concatenated features are projected to the backbone `model_dim`.
The model creates one prefix token at runtime and removes its output before
decoding. Include one extra token in the backbone's `max_context_length`,
even when using [horizontal groups](#horizontal-feature-groups).

## Canonical configuration

This CUDA example needs two prepared datasets with matching feature meanings,
split names and storage formats. Prepare the increment with
`metadata_config_path: data/events/metadata.json` to reuse the original transforms.
The two parts share one interface. The `increment_train` view restricts a phase
to the new part, while `train` and `validation` include both.

```yaml
model:
  backbone:
    architecture:
      model_dim: 128
      max_context_length: 512
      num_layers: 6
      attention:
        type: mha
        num_heads: 8
        num_kv_heads: 8
        output_projection: true
      feed_forward:
        activation: swiglu
        hidden_dim: 512
      normalization:
        type: rmsnorm
        norm_first: true
      position_encoding:
        type: rope
        theta: 10000
      dropout: 0.1
      shared_layer_groups: []
  interfaces:
    event_prediction:
      input_columns:
      - event
      target_columns:
      - event
      categorical_decoder_special_tokens:
        event:
        - other
      ingestion:
        type: embedding
        output_dim: 128
      decoder:
        type: linear
        prediction_length: 1
        support_length: 1
  execution:
    context_length: 128
    target_offset: 1
    prediction_view: causal
run:
  project_root: .
  model_name: event-model
  reproducibility:
    seed: 1010
    enforce_determinism: false
  execution:
    device: cuda
    distribution:
      strategy: local
    supervised:
      data_loading: {}
      compilation:
        torch_compile: outer
  recovery: {}
  logging: {}
  outputs: {}
  export:
    prediction:
      onnx:
        batch_size: 256
        with_dropout: false
datasets:
  events:
    model_interface: event_prediction
    sources:
      original:
        metadata_config_path: data/events/metadata.json
        read_format: parquet
        type: prepared
      increment:
        metadata_config_path: data/events-increment/metadata.json
        read_format: parquet
        type: prepared
    views:
      increment_train:
        parts:
        - increment
        split: train
      train:
        split: train
      validation:
        split: validation
phases:
  incremental_finetuning:
    mode: sequential
    sources:
    - source: events.increment_train
    batch_size: 64
    accumulation_batches: 4
    optimization:
      model:
        learning_rate: 0.0001
        optimizer:
          name: AdamW
          arguments:
            weight_decay: 0.01
        scheduler:
          name: StepLR
          arguments:
            step_size: 1
            gamma: 0.99
        scheduler_step_on: epoch
        gradient_clip_norm: 1.0
    optimizer_state: reset
    evaluation:
      sources:
      - source: events.validation
      cadence:
        epochs: 1
      batch_size: 64
      before_phase: true
    algorithm: supervised
    model_selection:
      handoff: last
    checkpoints:
      latest:
        epochs: 1
    learning:
      window_stride: 1
      datasets:
        events:
          losses:
            event:
              criterion: CrossEntropyLoss
              weight: 1.0
    trainability:
      by_dataset:
        events:
          roles:
            model: &id001
              freeze:
              - component: backbone
                exclude_modules: []
                semantic_groups:
                - attention.qkv
    budget:
      epochs: 2
  complete_retraining:
    mode: interleaved
    selection: round_robin
    sources:
    - source: events.train
      batches_per_selection: 4
    batch_size: 64
    accumulation_batches: 4
    optimization:
      model:
        learning_rate: 0.0001
        optimizer:
          name: AdamW
          arguments:
            weight_decay: 0.01
        scheduler:
          name: StepLR
          arguments:
            step_size: 1
            gamma: 0.99
        scheduler_step_on: epoch
        gradient_clip_norm: 1.0
    optimizer_state: reset
    evaluation:
      sources:
      - source: events.validation
      cadence:
        epochs: 1
      batch_size: 64
      before_phase: false
    algorithm: supervised
    model_selection:
      handoff: last
    checkpoints:
      latest:
        epochs: 1
    learning:
      window_stride: 1
      datasets:
        events:
          losses:
            event:
              criterion: CrossEntropyLoss
              weight: 1.0
    trainability:
      by_dataset:
        events:
          roles:
            model: *id001
    budget:
      epochs: 5
plan:
- incremental_finetuning
- complete_retraining
```


For a causal objective, `target_offset` sets the target item relative to
each input item. With `target_offset: 1`, every decoded position predicts
its next item. A decoder `prediction_length` greater than 1 selects several
consecutive positions for inference. Each prediction uses the history ending
at its own input position. Training computes loss over all valid decoded
positions, regardless of `prediction_length`. Forward prediction phases
require causal attention to keep future inputs out of these predictions.

BERT predicts the item at the same position as its input. It defaults to
`model.execution.target_offset: 0` and rejects any other value. The masking
budget is `floor(valid_positions * masking_probability)` per example. Sequifier
compares each fraction `k / valid_positions` with the configured probability,
so a probability of `1 / context_length` masks exactly one position in a full
context. A full context must allow at least one masked position. Shorter
examples can still have a zero budget. If `replacement_distribution.random`
is positive, each categorical input needs at least one non-special token
after vocabulary fitting.

Each supervised phase must score at least one valid training label for a
positive-weight target across all batches and ranks. Sequifier records this
in checkpoints so the requirement applies across interruptions and resumes.

The policy objective requires `target_offset: 1`. A stored window gathers the
action from the next row. An episode-based learner receives that same action
already paired with its decision history.

To train a next-occurrence objective, declare the trigger
in each supervised phase's `learning` settings:

```yaml
learning:
  objective:
    type: next_occurrence
    column_name: event_type
    target_values:
    - purchase
```

The trigger column must be a categorical target in every dataset used by that
phase, and its values must exist in that dataset's preprocessing metadata.
For integer labels, use the original numbers in `target_values` even though
the keys in the metadata JSON are strings.
For a depth column, a match in any occupied slot selects the whole item.
Different phases may use different triggers. Only training and evaluation
use these settings.

## Horizontal feature groups

Use `type: horizontal` at the root of an interface's `ingestion` to represent
each `itemPosition` with multiple tokens. The outer list sets prediction order.
The model concatenates the embeddings in each inner list to form one token.
For example, with `model_dim: 16`, an interface can predict the event first,
the two coordinates together, and then a value.

```yaml
input_columns: [event, dx, dy, value]
target_columns: [event, dx, dy, value]
ingestion:
  type: horizontal
  groups: [[event], [dx, dy], [value]]
  feature_embedding_dims: {event: 16, dx: 6, dy: 10, value: 16}
decoder: {type: linear, prediction_length: 1}
```

The [complete training example](../example_inputs/configs/train-horizontal.yaml)
uses this interface. Each group must be nonempty and columns must be unique
across groups. Each group can be a list of scalar columns or an ingestion
component, and the two forms can be mixed. Each token has width `model_dim`.
For column lists, the optional outer `feature_embedding_dims` covers exactly
the columns in those lists and must sum to `model_dim` within each list.
Supply it if any list mixes real and categorical values. Explicit components
use their own settings. A single group uses the ordinary component path.
Static conditioning uses its own prefix.

With causal next-item training, the last token of item `t` predicts the event
at `t+1`. The recorded event at `t+1` then conditions both coordinate
predictions. The recorded coordinates condition the value prediction.
If noise or lookback changes one of these inputs, training uses the original
target values to condition later groups at every prediction position.
Generation feeds back the model's earlier predictions in the same order and
advances the window after the full item. Each temporal target uses its input
group. An input without a prediction before a later target group needs a
`generation_inputs` behavior. Keep the targets of each `joint_targets`,
`autoregressive_transformer` or `depth_layout` decoder branch together in one
group. A depth branch predicts one shared occupancy mask for all its targets.

Preprocessing, `context_length`, `target_offset`, decoder `support_length`,
`prediction_length`, and generation steps all count items. Loss weights
apply per target and the denominator counts valid items. BERT masks whole
items and reconstructs each group at its original position.

The decoder's `support_groups` setting determines which backbone outputs it
receives for a support length of `S` items with `G` groups per item.

| Setting | Decoder input |
| --- | --- |
| `aligned` (default) | One representation at the same group offset in each of the `S` items. |
| `all` | All `S × G` consecutive representations in token order. |

For causal prediction, both windows end immediately before the group being
predicted. With `all`, the first group sees every token of the last `S` complete
items. Each subsequent group sees the window advance one token to include the
newly supplied prefix. For BERT, `all` includes the complete corrupted item.
Static prefixes and unused prediction slots stay outside decoder support.

For `T` context items and `G` groups, the backbone needs `T × G + G − 1`
tokens for forward prediction. The last `G − 1` slots hold earlier groups
of the final predicted item. BERT needs `T × G` tokens. Add one slot if
the interface uses static conditioning or a preconditioning image. With
`T = 16` and the three groups above, this gives 50 tokens for causal training
or 48 for BERT before any prefix. Omit `max_context_length` to let Sequifier
reserve enough space for the largest interface.

The training log records group order and the physical token count separately
from scored items. Ordinary validation measures predictions with recorded
prefixes. Generated training and validation use the model's own prefixes.
For offset, final-value or next-occurrence labels that do not overlap the
next input, each forecast origin gets a separate masked history.

The policy equivalent orders action feedback before the next observation,
for example `[[previous_move], [previous_size], [observation]]`. Bind the first
two columns to the corresponding actions in the policy feedback mapping.
Choose both fields before advancing the environment once. Any prefix needed
before the decision must be available from executed actions.

For a policy that predicts a plan jointly, observations can supply **all** the
input groups. This example uses a backbone of width 128, at least three history
items, a `camera` image source and four real policy actions. Each of the two
command queries can attend directly to six representations, alternating
between images and pusher positions. A new environment observation is needed
only when the policy replans.

```yaml
input_columns: [current_x, current_y]
target_columns: [target_0_x, target_0_y, target_1_x, target_1_y]
ingestion:
  type: horizontal
  groups:
    - type: images
      views: [camera]
      output_dim: 128
      encoder: {type: pretrained, model: resnet18, weights: IMAGENET1K_V1}
    - type: passthrough
      columns: [current_x, current_y]
      output_dim: 128
decoder:
  type: joint_targets
  support_length: 3
  support_groups: all
  prediction_length: 1
  num_layers: 2
  num_heads: 8
  feedforward_dim: 512
  slots: [[target_0_x, target_0_y], [target_1_x, target_1_y]]
```

Set `model.backbone.architecture.num_layers: 0` to feed positioned input tokens
directly to the readout. This skips backbone attention, feed-forward layers
and final normalization. Use learned or sinusoidal positions when token order
matters. RoPE operates inside attention. Static conditioning prefixes require
at least one backbone layer. A `joint_targets` decoder can prepend its own
learned vectors to the cross-attention memory with `memory_prefix_tokens`
(default zero). They do not occupy history positions.

With backbone attention, PPO and IQL critics read the last token of the complete
history. With zero backbone layers, they read every group from the start of
the actor's support window through the current observation. In this example
that includes three camera frames and three pairs of coordinates.

To share the same linear projection across `passthrough` groups, set
`shared_encoder` to the same name on each group. Use matching input widths
and the same `output_dim`, different from the input width. Column order
determines which values use the same weights.

An explicit group can also be a `composite` with its own branches and merge.
Its output width defaults to `model_dim`. Only the root can be horizontal.
In supervised generation, use `hold_last` or `observed_history` for image
views needed before a later target. For a non-embedding group, cache all its
inputs together when using `observed_history`. A generated `temporal_conv`
group replays its causal history at each forecast origin. A `depth_transformer`
needs slot masks, so use it in observed history or as the final generated group.

For analysis, `group.1.decoder.input` selects the second group's decoder
context. A group-qualified backbone site such as `group.1.backbone.final_norm`
selects that pass during free generation. Its batch contains the requested
origins for each sample and its time axis counts physical tokens. Unqualified
repeated captures select the first pass.

## Training input augmentation

Configure `augmentation` on a `supervised` or `policy_imitation` phase.
Both transforms are optional. The example uses destination names on the left
and source names on the right.

```yaml
augmentation:
  lookback:
    min_steps: 5
    max_steps: 15
    columns: {distant_x: current_x, distant_y: current_y}
    views: {distant: current}
  noise:
    columns: [distant_x, distant_y, current_x, current_y]
    amplitude: 0.01
    decay: 0.999995
```

Each training minibatch draws one integer lag uniformly from the inclusive
range. The same lag applies to every mapped column, image and frame mask.
In distributed training, each rank draws its own lag and noise from a
reproducible stream that resumes with the checkpoint.
Use real temporal columns in the same units and image views of matching shape.
When real columns use different normalization statistics, lookback converts
the source value to its original units and applies the destination's normalization.
Supervised batches read within each input window. Imitation batches can read
back to the first decision of the episode even with a one-row context.
Earlier requests repeat the first available observation.

After lookback, each selected scalar gets independent uniform noise in
`[-a, a]`, where `a = amplitude * decay ** completed_optimizer_steps`.
The default decay is 1. Lookback skips hidden observations, padding and BERT
prediction positions as both sources and destinations. Noise skips those
positions too. Recorded action feedback remains available when observations
are hidden. Validation and inference do not sample either transform.
For action labels that follow the same lag, see
[policy horizons](../policy-learning.md).

## Autoregressive generation during supervised training

Set the horizon under the supervised phase's learning settings.

```yaml
learning:
  autoregressive_generation:
    steps: 3
  datasets:
    events:
      losses:
        value: {criterion: MSELoss}
```

With a seed ending at position `t`, the model predicts `t+1`, appends that
prediction to the sliding context, and repeats through `t+3`. Training and
validation score each generated step against the recorded target at that position.
The loss averages over valid sample-step pairs using the configured target
criteria and weights. An explicit `steps: 1` scores only the next item at the
right edge. Omitting the block uses ordinary supervised training.

Use a causal objective, `model.execution.target_offset: 1`, and an interface
with `decoder.prediction_length: 1`. Temporal columns are scalar real or
categorical values. Additional scalar targets can contribute loss, and static
conditioning stays fixed. Set `model.interfaces.<name>.generation_inputs` to
choose how each column or temporal image view participates.

| Behavior | Input available during generation |
| --- | --- |
| `prediction` (default) | Append the preceding prediction. The input must also be a target. Real feedback retains gradients across steps. Categorical feedback uses the most likely class mapped to its input vocabulary ID. |
| `hold_last` | Append the last available value of each input on every step. Skip hidden measurements and padding. Recorded actions remain available on hidden rows. For an image view, carry the last observed frames and their frame-slot mask. An input with no observations stays masked. |
| `observed_history` | Encode the selected seed observations together once. Their ordered, padding-masked tokens are added to the rolling input representation before the backbone at every step. |

For example, a PushT interface can forecast chronological actions from episode
rows using `context_length: 2` and the following interface fields. Its ingestion
must consume the four numeric columns and the `camera` image view.

```yaml
input_columns: [agent_x, agent_y, action_x, action_y]
target_columns: [action_x, action_y]
generation_inputs:
  camera: observed_history
  agent_x: observed_history
  agent_y: observed_history
```

With `steps: 16`, the two observed frames and pusher positions condition all
16 action pairs. At each step the model feeds back its own x/y action, and
the corresponding later episode row supplies the x/y loss labels. A stored
window of 18 rows accommodates the two-item seed and 16 labels.

Each seed needs at least one observed item and a complete horizon in the same
target split. The stored window width must be at least
`context_length + max(max_target_offset, steps)`. For example, a context of 48,
a stored maximum offset of 1 and three generation steps require 51 rows. A null
inner `window_stride` selects the rightmost eligible seed per stored window.
A positive stride selects eligible seeds on the right-aligned stride grid.
Increasing the horizon can reduce the number of eligible seeds.

## Ownership and resolution

- `run` owns execution resources, reproducibility, recovery, logging, outputs and export.
- `model.execution` owns immutable window/objective/attention facts; named interfaces own architecture and input contracts.
- `datasets` owns sources, interface references and split policy.
- Phases own losses, trainability, optimization, scheduling, evaluation, model selection, stopping and snapshots.
- Preprocessing metadata owns frozen storage, codec and normalization facts; explicit assertions must agree.

For categorical hard-label targets, set a target's criterion to
`AccurateCrossEntropyLoss` to preserve small loss values and target-logit
gradients at high confidence. `CrossEntropyLoss` retains the existing PyTorch
behavior. Categorical `NLLLoss` applies log-softmax to the decoder logits before scoring the label. For example:

```yaml
phases:
  fit:
    learning:
      datasets:
        events:
          losses:
            event:
              criterion: AccurateCrossEntropyLoss
    algorithm: supervised
plan:
- fit
```

The choice is per target and is checked when resuming a run. Class
weights and per-target `weight` retain their usual meaning: the target class weight
multiplies each example's loss, then the target loss weight scales the masked
sum divided by the number of valid positions. The criterion also works with
hashed target heads, which divide the target loss weight among their heads;
class weights remain unsupported for hashed targets.

For `PoissonNLLLoss`, use nonnegative counts stored as unnormalized real
values. The model predicts log rates. The persistence baseline uses the
previous count as its rate and applies a floor of `1e-8` before taking the
logarithm so that a previous count of zero gives a finite score.

When a prediction becomes an input, Sequifier converts it to the units of
the training label. It exponentiates log rates from `PoissonNLLLoss` and
applies the sigmoid function to `BCEWithLogitsLoss` logits. For
`SoftMarginLoss`, use unnormalized real labels of `-1` and `+1`. Feedback
uses the expected signed label, `tanh(score / 2)`. These conversions apply
across time steps and within a prediction when later fields depend on
earlier ones. Losses receive the original scores.

The model stores this conversion for each target, so
positive-weight losses on the same head must agree on its output units
across datasets and phases. A real policy action requires a head that
directly predicts values in target units.

Every part of a dataset must resolve to the same schema, categorical semantics,
normalization contract, per-split window widths, alignment settings, and
file/folder storage form. Training validates the model view against each
selected training or evaluation split width. A source selects a view using
`dataset.view`, such as `events.train`. A prepared dataset's split views
include all parts in declaration order by default. To select a subset,
declare a view with `split` and `parts`. Only parts selected by
`evaluation.sources` require a validation split.

### Categorical multi-hash embeddings and targets

Add `categorical_hashing` to a model interface, keyed by categorical column
name. The setting applies to an input column's embedding and, if the column is
also a target, to its prediction heads. For example, add these fields to a
training config with a backbone and dataset part:

```yaml
model:
  interfaces:
    default:
      input_columns:
      - accountId
      - merchantId
      target_columns:
      - accountId
      categorical_hashing:
        accountId:
          type: multi_hash
          num_buckets: 50000
          num_hashes: 4
          seed: 1010
        merchantId:
          type: qr
          num_buckets: 1000
      ingestion:
        type: embedding
        output_dim: 128
      decoder:
        type: linear
        prediction_length: 1
        support_length: 1
phases:
  fit:
    learning:
      datasets:
        default:
          losses:
            accountId:
              criterion: CrossEntropyLoss
              weight: 1.0
datasets:
  default:
    model_interface: default
    sources:
      observations: {type: prepared, metadata_config_path: data/events/metadata.json}
```

Here `accountId` uses both hashed input embeddings and hashed target heads;
`merchantId` uses hashed input embeddings only. `multi_hash` creates
`num_hashes` independently seeded tables of `num_buckets` rows and adds their
outputs. `num_hashes` must be positive; `seed` defaults to 0. `qr` uses the
quotient and remainder of the category ID as two table indices and multiplies
their embeddings. Its hash count is always two. Do not add `hashing` under
`ingestion`: the embedding ingestion reads the interface setting, including
when used by `temporal_conv` with `base_ingestion: embedding`.

When `feature_embedding_dims` is omitted for a categorical-only embedding
ingestion, each column receives at least two dimensions. The remaining
`output_dim` positions are split in proportion to the logarithm of each
column's cardinality, rounding down first and assigning leftover positions
by largest fractional remainder (ties follow column order). For
`multi_hash`, the effective cardinality is the smaller of the original
cardinality and `num_buckets` per table. Other categorical columns use their
original cardinality. The output width must be at least twice the number of
categorical columns. Explicit `feature_embedding_dims` still controls each
column's width directly.

A hashed target requires `CrossEntropyLoss` or `AccurateCrossEntropyLoss`. Its
loss weight is divided equally across the hash heads; `class_weights` cannot be
used for that target. The
stored data still contains the original categorical IDs, without extra hash
columns. Hash codes for classes eligible for prediction must be unique; config
resolution reports a collision if the chosen bucket count and hash count do
not distinguish them.

In an `autoregressive_transformer` decoder branch, a hashed target must be the
last target in that branch's `target_columns` order. Earlier targets use a
full-size feedback embedding inside the decoder.

Set `curriculum.column` on the phase to visit lower values first within each
training file. Sequifier reshuffles equal-valued samples each epoch by
default. With [proportional mixing](#proportional-source-mixing), it
reshuffles each view when that view starts a new pass. The same timing
applies to file and chunk shuffling. For folders, `file_order: shuffled`
(the default) reshuffles file blocks and `file_order: name` sorts files by
lexicographic path. Without a curriculum, eager `shuffled` loading keeps the
ordinary global sample shuffle.

Indexed datasets use chunks of up to 256 stored windows in index order,
even when all rows come from one file. Each rank receives its chunks before
ordering them. `file_order: name` preserves their index order and
`file_order: shuffled` reshuffles them. Curriculum sorting applies
to the samples expanded from each chunk, so values can decrease at a chunk
boundary. Validation retains its usual order.

Without a curriculum, `file_order` controls the order before workers divide
the samples. With multiple loader workers, batches from different files or
chunks can interleave. For strict file or chunk order, use `file_order: name`
and set `run.execution.supervised.data_loading.num_workers` to 0 or 1.

```yaml
run:
  project_root: .
  model_name: training
  reproducibility:
    seed: 1010
    enforce_determinism: false
  execution:
    device: cpu
    distribution:
      strategy: local
    supervised:
      data_loading: {}
      compilation:
        torch_compile: none
  recovery: {}
  logging: {}
  outputs: {}
  export:
    prediction:
      pt: {}
datasets:
  default:
    sources:
      default:
        metadata_config_path: data/events/metadata.json
        file_order: name
        read_format: parquet
        type: prepared
phases:
  train:
    mode: sequential
    algorithm: supervised
    model_selection:
      handoff: last
    checkpoints:
      latest:
        epochs: 1
    learning:
      datasets:
        default:
          losses:
            event: {criterion: CrossEntropyLoss}
    curriculum:
      column: difficulty
    budget:
      epochs: 5
    sources:
    - source: default.train
plan:
- train
```

Each target's `losses.<target>.weight` scales its contribution to training and
reported loss. A weight of `0.0` excludes a target from backpropagation and
aggregate metrics even if its raw loss is nonfinite. Sequifier retains the
target's output and unweighted loss sums for per-target accounting. At least one
target in each dataset must have a positive weight. Each evaluation source
must supply at least one valid label for every positive-weight target across
all batches and ranks. Individual batches and ranks may lack labels.

## Optimizer plans

The single-optimizer form applies one optimizer to all
parameters and uses the role’s `learning_rate`. To select parameters or
use multiple optimizers, replace it with an ordered plan. Each group has its
own learning rate; use each group’s `learning_rate` in this form:

```yaml
phases:
  supervised:
    algorithm: supervised
    optimization:
      model:
        optimizer:
          groups:
          - id: hidden_matrices
            select:
              semantic_groups:
              - attention.*
              - feed_forward.*
              component: backbone
              parameter_kind: weight
              ndim: 2
            optimizer:
              name: Muon
              arguments:
                momentum: 0.95
            learning_rate: 0.02
          - id: remainder
            select: otherwise
            optimizer:
              name: AdamW
              arguments:
                weight_decay: 0.01
            learning_rate: 0.0003
plan:
- supervised
```

Each supplied selector condition must match. `semantic_groups` matches the
parameter catalog's semantic names using shell-style `*` patterns; a parameter
matches the list if it matches any pattern. Other available conditions are
`component` (`ingestion`, `backbone`, or `decoder`), `parameter_kind` (`weight`,
`bias`, or `other`), and `ndim`. At least one condition is required. The final
group must be `otherwise`, which receives every parameter not selected above.
Routes must be disjoint, all groups must receive parameters, and each trainable
parameter is assigned once. Group IDs are available to integration directives.

The plan also supports different settings for one optimizer, for example two
AdamW groups with different weight decay. The named optimizer must be available
in Sequifier's optimizer registry. Sequifier rejects `LBFGS` in both single
and grouped configurations because its updates require a closure.
Muon availability depends on the installed
PyTorch version. The configured scheduler applies to every group; training
metrics report the first group's learning rate. With `OneCycleLR`, each group's
`learning_rate` is its peak rate. Omit `scheduler.max_lr` in plan mode;
Sequifier supplies the group rates in plan order. `OneCycleLR` derives the
starting rates from those peaks and `div_factor`.

With `CyclicLR`, each group's `learning_rate` is also its peak rate. Add a
`base_learning_rate` below that peak to every optimizer group, and omit
`scheduler.base_lr` and `scheduler.max_lr`. For the plan above, the two base
rates could be `0.002` and `0.00003`, respectively. Configure the scheduler
with `name: CyclicLR`, `step_size_up: 2000`, and `scheduler_step_on: optimizer_step`.
Momentum cycling defaults to off for both cycle schedulers in plan mode;
explicit `cycle_momentum: true` is unsupported. `base_learning_rate` is only
valid with `CyclicLR`.

## Canonical training settings

Batching, role-keyed optimization and trainability belong to phases. Evaluation
uses `evaluation.cadence: {epochs: N}` for supervised phases and
`{iterations: N}` for policy phases. Imitation also accepts epochs. Enabled
evaluation runs at the final update. Checkpoint scheduling is independent.

Evaluation owns `before_phase` and `batch_size`. Supervised phases also accept
`evaluation.interval_batches` for diagnostic evaluation. For supervised
phases, an omitted or null evaluation `batch_size` inherits the phase training
batch size. An explicit positive value overrides it. Model selection
uses `model_selection.handoff: best | last` (default `last`); stopping uses
`stopping: {patience: N, min_delta: 0, on_trigger: end_phase | end_plan}`.
Patience counts scheduled finite observations. In supervised training, initial
and batch evaluations are diagnostic. They do not select best weights or
consume stopping patience. The initial evaluation is recorded as complete in
checkpoints, so resuming does not repeat it. Best weights are selected from
scheduled epoch-end evaluations, even if the initial loss was better. Adjacent supervised
phases preserve best weights when their resolved evaluation contracts match,
including across optimizer resets in a mixed supervised and policy plan.
The contract includes validation sources, model interfaces, loss definitions,
window views, effective evaluation batch size and precision. Optimizer settings,
freezing and training duration do not affect compatibility. BERT phases have
different evaluation-mask seeds and therefore start separate histories. Set
`model_selection.scope: phase` to explicitly start a new history; the default is
`compatible_phases`. Stopping patience remains phase-local.
Policy phases use the same scope settings with their own
[evaluation compatibility rules](../policy-learning.md#authoring-and-optimization).
Best handoff, stopping and plateau
scheduling require an evaluation monitor. One supervised evaluation source
automatically monitors its loss with direction `min`. With multiple sources,
select one explicitly, for example
`monitor: {source: events.validation, metric: loss, direction: min}`. See [ownership](ownership.md#phase-settings).

For BERT validation, set `phases.<name>.learning.objective.evaluation_mask_seed`
to an integer from 0 through 4294967295 to choose an independent masking seed.
The default mask seed is `0`. Use `run` to derive
the masks from the phase seed, including when `run.reproducibility.seed` is
`random`. Rank zero uses the configured seed. Other ranks derive their own
seeds from it. Each validation batch adds offsets for its phase, epoch, and
batch index. BERT evaluation recomputes its previous-input baseline from the
corrupted inputs on the same selected positions. Training masks use the
checkpointed training random stream, with independent draws per rank.

When a BERT decoder includes `mask`, validation excludes that class before
choosing the prediction for accuracy and predicted class shares, just as
forecasting does. Training and validation loss use the full decoder vocabulary.

Frozen normalization is an interface input contract or inherited artifact fact.
To extend a completed run, append uniquely named phases to `plan` in the
original config. Keep the completed phases unchanged and retain the final
checkpoint. Appended phases can use new views of an existing dataset as long
as the completed phases keep their original inputs. The new phase receives
the preceding phase's selected model.
If the completed phase used an epoch-based OneCycleLR schedule, use
`optimizer_state: reset` for the first appended phase. To share a single cycle
across phases, declare the full continuation chain before starting training.
Use a new name to repeat a phase's settings. To train independently, choose
a new model name and set `initialize_from` to a portable PT or checkpoint.
If you also declare the model, preserve the order of branches, groups and
feature layout axes and columns. That order determines which inputs the
saved weights act on.

When the finished model already exists, an ordinary rerun of the same training
request stops and prints its path. Run `sequifier train CONFIG_PATH --replace` to replace
the finished run and start training again. Retained checkpoint history and
shared backbone revisions survive replacement. Use
`sequifier plan train CONFIG_PATH --replace` to preview those steps.

An unfinished run resumes the latest compatible checkpoint by default.
Set `run.retrain: true` to start an unfinished run again from scratch.
The legacy `resume.policy: never` setting alone uses the default
resume behavior. Use `run.recovery.resume.policy: required` with an explicit
checkpoint path to fail if the checkpoint is missing.

Online recovery defaults to `exact`, which requires a snapshot-capable PPO
adapter or reproducible GRPO group starts. Explicitly choosing
`run.recovery.resume.mode: reset_environments` allows a different trajectory
after an interruption. Recovery starts at a durable training boundary. An
interrupted, uncommitted interaction can be issued again.
Phase snapshots belong to `checkpoints`.

## Model prediction parameters and policy actions

Model interfaces own prediction parameters. Policy bindings select targets as
actions and define their support, transforms, conditional activity and scale use.
They never create, overwrite or remove model parameter declarations.

```yaml
model:
  interfaces:
    actor:
      prediction_distributions:
        throttle:
          scale:
            initial: 0.2
            trainable: true
            min: 0.0001
            max: 100
policy_bindings:
  actor:
    actions:
      throttle:
        type: real
        scale: model
        lower: 0
        upper: 1
```

A real action must explicitly choose `scale: model` or `scale: {fixed: 0.1}`.
The latter bypasses the model scale for that policy without deleting its learned
parameter. A fixed policy scale does not require a model distribution entry.
For bounded real actions, `location_space: latent` uses the decoder output
directly as the Gaussian location before applying the bound transform. The
default, `location_space: target`, first applies the stored target mean and
standard deviation when target normalization is enabled. Existing policy
artifacts use this default. Both modes score actions in physical units and
interpret the Gaussian scale in latent units. Observation and feedback
normalization are independent of this setting.

Categorical actions declare `values` and cannot configure real scales or bounds.
`GaussianNLLLoss` uses the model's unbounded Gaussian distribution. Supervised
and policy training keep learned scales within their configured bounds after
each update so a later gradient can move them back into the interval. Policy
action bounds and activity conditions govern recorded and executed commands.
Policy likelihoods also account for any declared point masses.

When initializing from an artifact, a full `model` declaration may add prediction
distribution entries. The architecture and existing distribution declarations
must match; only newly declared scale parameters receive fresh initialization.

## Optimization across phases

Each phase owns `batch_size` (32 by default), `accumulation_batches` (1), and
`optimization.<role>`. Supervised phases have the single role `model`, meaning
the trainable model parameters. Imitation learning, DPO and GRPO have `actor`; PPO also
has `value`; IQL has `actor`, `value`, and `critic`. Unknown roles fail validation.
Omitted roles use Adam with learning rate 0.0003. Supervised training leaves
gradients unclipped by default. Policy roles default to `gradient_clip_norm: 1.0`.
Set `gradient_clip_norm: null` to disable clipping. Optimizer plans take their rates from
their groups. Supervised roles default to StepLR (`step_size: 1`, `gamma: 0.99`);
policy roles default to ConstantLR (`factor: 1`, `total_iters: 1`).

With trainable `float16` parameters, the default epsilon rounds to zero in
unfused Adam, AdamW and Adagrad, and in Adamax, AdamP, NAdam, RMSprop and AdEMAMix.
Even an embedding row with a zero gradient can then become NaN. Sequifier
checks the epsilon at the precision used for the denominator. A positive
initial accumulator in Adagrad can also prevent division by zero. Set
`optimizer.arguments.eps` to a representable positive value such as `1e-4`
for each affected optimizer, or keep those parameters in `float32`.
Using FP16 autocast alone leaves FP32 parameters unaffected.

Supervised training stops before an unscaled update if an active gradient
is nonfinite. With automatic loss scaling, an overflow skips the update
and reduces the scale. Sequifier checks the model weights for finite values
before retaining a best model or writing a checkpoint or final model.

```yaml
phases:
  supervised:
    algorithm: supervised
    mode: sequential
    sources:
    - source: observations.train
    batch_size: 64
    accumulation_batches: 1
    optimizer_state: reset
    optimization:
      model:
        optimizer:
          name: Adam
          arguments: {}
        learning_rate: 0.001
        scheduler:
          name: StepLR
          arguments:
            step_size: 1
            gamma: 0.99
        scheduler_step_on: epoch
        gradient_clip_norm: 1.0
    budget:
      epochs: 10
plan:
- supervised
```

`optimizer_state` controls the transition **into** each phase. The default,
`reset`, creates new optimizer, scheduler and scaler state. Use `continue` to
preserve these states from the preceding phase. That phase must use
`model_selection.handoff: last`. Both phases must use the same algorithm,
role configurations and parameter ownership. The first phase cannot continue.

Supervised continuation requires the same training datasets. Each dataset may
keep its freeze selections or unfreeze parameters, including in an appended
phase. Previously trained parameters keep their optimizer state. Newly trainable
parameters start with fresh state at the current learning rate. Use `reset` to
freeze additional parameters. Policy continuation requires the same interface
and freeze selections and does not support OneCycleLR.

Native checkpoints restore training state in either mode. For supervised phases,
`model_selection.handoff: best` requires an evaluation monitor. With the default
`model_selection.scope: compatible_phases`, the best weights carry over across
consecutive [compatible phases](#canonical-training-settings), even when the
optimizer resets.
Use `model_selection.scope: phase` to consider only the current phase's weights.
Stopping patience resets at each phase boundary.

Supervised `scheduler_step_on: epoch` advances once after a completed phase epoch;
ReduceLROnPlateau receives the configured evaluation monitor at that boundary
and requires the phase's `evaluation.monitor` and `evaluation.cadence: {epochs: 1}`. `optimizer_step` advances once per applied optimizer
update, after accumulation, rather than once per microbatch. Policy roles only
accept `scheduler_step_on: optimizer_step`, their default. Policy plateau and
compound schedulers are unsupported. Constructor arguments are validated before
training; the shared optimizer shape does not imply shared scheduler capabilities.

For epoch OneCycleLR, the resolved `total_steps` is the phase's epoch count, or
the sum of epochs in its contiguous continuation chain. An explicit value must
match. For batch OneCycleLR, an explicit `total_steps` is used as configured
without checking it against the number of optimizer updates. If omitted, preflight
derives the value using the same source schedule, phase seeds and accumulation
rules as training, including proportional quotas and partial updates flushed
at dataset boundaries and epoch ends.
The derived budget sums over a contiguous continuation chain. Every phase in the
chain must resolve to the same `total_steps`. Resuming supervised training also
requires the same effective budget. Counting batches preserves the loader's
sample order and RNG state. Early stopping and explicitly skipped updates may consume fewer steps. If an
explicit budget is shorter than the updates performed, subsequent updates use
the final scheduled learning rate and momentum.
Policy OneCycleLR derives the maximum optimizer-update budget below. An explicit
`total_steps` must match it:

| Algorithm | Optimizer updates per role |
| --- | --- |
| Imitation learning | epochs × ceil(training examples / (batch_size × accumulation_batches)) |
| IQL / DPO | iterations |
| PPO | optimization_epochs × sum(ceil(rollout size / (batch_size × accumulation_batches))) |
| GRPO | optimization_epochs × sum(ceil(group trajectories / (batch_size × accumulation_batches))) |

PPO `collection.env_steps_per_iteration` counts collected transitions; `batch_size` counts
transitions in each optimization microbatch. They are distinct budgets. IQL
uses `batch_size: 64` by default and one update per sampled batch; it does not
accept accumulation. DPO counts preference pairs; GRPO counts trajectories.
PPO defaults to `batch_size: 64`; other batched algorithms default to 32.
Early stopping, skipped updates or KL limits can consume less than the maximum.

The authored schema is separate from resolved training phases. Checkpoints and
checkpoint settings contain resolved roles, batching and scheduler budgets;
reproduction does not depend on global optimizer values. Run execution policy and
durable model execution facts have separate owners; see [ownership](ownership.md).

## Training plans

A supervised phase defaults to `mode: sequential`. It reads each listed
source to exhaustion in order, allowing repeated entries. With
`mode: interleaved`, list each `dataset.view` once. Each selection takes
up to that source's `batches_per_selection`, which defaults to the phase's
`accumulation_batches`.

| Interleaved selection | How sources are mixed | End of epoch |
| --- | --- | --- |
| `round_robin` (default) | Take turns in list order, skipping exhausted sources | One full pass per view |
| `weighted_random` | Draw among remaining sources using `selection_weight` (default 1) | One full pass per view |
| `proportional` | Spread each view's share of batches across the epoch | Exactly `budget.batches_per_epoch` batches |

### Proportional source mixing

Use `selection: proportional` to control how much training data comes from
each view. This phase takes **700 batches from events and 300 from telemetry**
in each completed epoch. It assumes a categorical `event` target for
`events` and a real `value` target for `telemetry`.

```yaml
phases:
  mixed:
    algorithm: supervised
    mode: interleaved
    selection: proportional
    budget: {epochs: 3, batches_per_epoch: 1000}
    sources:
      - {source: events.train, selection_weight: 70}
      - {source: telemetry.train, selection_weight: 30}
    learning:
      datasets:
        events:
          losses:
            event: {criterion: CrossEntropyLoss}
        telemetry:
          losses:
            value: {criterion: MSELoss}
plan: [mixed]
```

Only proportional selection accepts `budget.batches_per_epoch`. Set it to
a positive integer and give every training view a finite, positive
`selection_weight`. Weights are relative. The same mix works with 7 and 3,
or 0.7 and 0.3. Add as many views as needed. For example, weights 5, 3 and
2 give 500, 300 and 200 batches at the same epoch size.

Each view continues from its previous position across epochs. If the example
views contain 900 and 100 batches, the first epoch reads 700 batches of
`events.train` and makes three passes through `telemetry.train`. The next
epoch finishes the remaining 200 event batches before taking 500 from the
next pass. Each pass visits all parts of the view in order. A new phase
starts each view from the beginning.

Sequifier assigns whole microbatches to each view in proportion to its weight.
It carries fractional rounding across epochs, breaking ties in source order.
Three equally weighted views sharing ten batches get `4/3/3`, then `3/4/3`,
then `3/3/4`. A small share can round to zero for an epoch. The scheduler
spreads selections deterministically through the epoch and shortens the last
selection for each view to fit its quota. Changing `batches_per_selection`
preserves these totals.

The training preview shows the next epoch's quotas and the totals for the
full phase. At phase startup, Sequifier reports how many batches each
view will contribute from repeat passes and warns if a view receives no
batches across the phase. The epoch log records actual counts by view.

Even a short final batch counts once. The shares of examples, valid tokens
and optimizer updates can therefore differ from the batch shares. Source
weights leave loss scaling and evaluation unchanged. Evaluation reads each
selected view in full. Exact resume requires the same source order, weights
and epoch size.

### Dataset interfaces and gradient accumulation

Every batch uses its dataset's interface, losses and trainability settings.
For separate ingestion modules and decoders on a shared backbone, set
`datasets.<name>.model_interface` to a different entry under
`model.interfaces` for each dataset. Compatible datasets can share a named
interface and its weights. All parts and views of a dataset use the same
interface.

Supervised gradient accumulation pools the valid positions for temporal targets
and the eligible windows for static targets across all microbatches and ranks.
With both target types, the trainer buffers one accumulation group of inputs
to determine both counts before backpropagation. Gradient accumulation may
cross part or source boundaries only while the dataset stays the same.
A dataset transition or the end of an epoch flushes a partial group using
its actual counts. An interruption discards unfinished gradients. Recovery
replays the entire unfinished group from the last saved optimizer boundary.
Dataset-specific frozen gradients are removed before
the optimizer step, preventing momentum and weight decay from changing frozen
parameters.

### Evaluation and checkpoints

With several evaluation sources, configure an explicit monitor when
validation-based saving or early stopping is enabled:

```yaml
evaluation:
  sources:
  - source: events.validation
  - source: telemetry.main
  monitor:
    source: events.validation
    metric: loss
    direction: min
```

Each phase can independently schedule rolling recovery and permanent saves.
For example, this supervised phase refreshes the rolling checkpoint every two
epochs or after ten minutes at a safe update. It also retains named positions.

```yaml
checkpoints:
  latest: {epochs: 2, minutes: 10}
  keep: {epochs: [3, 5], batches: [1000]}
```

Supervised phases use epochs and batches. Policy phases use committed
iterations. Imitation can also use epochs. For `keep` in imitation, choose
one of epochs or iterations. Positions start at one in each phase. A retained
batch must end an optimizer update. This includes the last batch of a partial
accumulation group before a dataset change. A rolling batch or minute interval waits
for a safe boundary without changing gradient accumulation. Every retained save
also advances the rolling checkpoint.

Omitting `latest` schedules a save each supervised or imitation epoch and
every ten iterations for other policy phases. Set `latest: {}` to turn off
scheduled rolling saves. Intermediate handoffs are always resumable.
`run.recovery.save_final_checkpoint` defaults to true. Set it to false to
leave the last scheduled save or handoff in place when training finishes.

## Composable YAML files

An entry file may declare complementary fragments with
`additional_config_paths`. Relative paths resolve against the entry file's
`run.project_root`. Fragments can contribute disjoint children under containers
such as `run`, `model.interfaces`, and
`datasets`; duplicate fields are rejected. CLI overrides are
applied after composition and before metadata resolution.

Fragments use the same named paths as the entry file. Components use only
`{name, arguments}`; constructor arguments must be nested under `arguments`.
Initialization methods use mappings such as `{method: zeros}`.

Training accepts `--model-name` and `--seed` as scalar overrides and
`--run`, `--plan`, and `--phases` as YAML overrides. Both `train` and
`plan train` resolve prepared metadata from the configured sources.
Python callers can supply inline metadata to `load_train_config` with
`skip_metadata=True`.

## Artifacts

See [Training artifacts](../training/artifacts.md) for the shared output paths,
checkpoint envelopes, reports, logging and collection schemas across algorithms.

Every run publishes one canonical PT for the final phase’s selected weights.
It supports both ordinary inference and embeddings. If the run publishes a
backbone revision, that revision uses the same weights. See
[reusing a backbone](../supervised-policy-learning.md#reuse-a-backbone-with-new-inputs-and-targets)
for the project-wide `model.backbone.repository` settings.

The last executed phase's `model_selection.handoff` chooses `best` or `last`.
The other selection is exported automatically if it exists and has a different
origin phase or transaction. If no evaluation produced a best, only last is
available. Configured ONNX graphs are produced for the same distinct selections.

```yaml
run:
  recovery:
    save_final_checkpoint: true
  export:
    prediction: {pt: {}, onnx: {}}
    embedding: {onnx: {}, layers: [backbone.final_norm]}
```

The run manifest's `export_paths_by_selection` maps each available role to
its files. Roles denoting the same update share their files.
ONNX graphs are specific to their interface and purpose. Datasets using the
same forecast interface share a prediction graph. Mixed runs export both
forecast and policy graphs by default. To export only one purpose, set
`run.export.prediction.onnx_task` to `forecast` or `policy` alongside `onnx`.
This setting leaves PT and embedding exports unchanged. An embedding graph or a
policy action graph has its own outputs and file. All graphs live in
`<model>.exports/` next to the canonical PT.

The PT inference bundle contains `artifact_type`, `format_version`,
`model_state_dict`, an execution-only `model_config`, and export metadata
(trace-site names and provenance). Optimizer state, dataset parts, and evaluation runtime state remain outside
the execution contract. Optional provenance may include resolved training plans
and source paths.
`run.export.<artifact>.onnx.with_dropout` affects ONNX export only: enabling it exports
the ONNX graph in training mode and disables constant folding so dropout remains
active.

## Image ingestion

Image views are declared during preprocessing and selected by name in an
ingestion branch. They can be the only temporal inputs (`input_columns: []`) or
can be merged with tabular branches. Each configured view is required for every
sequence. An image encoder returns one embedding per source image; its frame
pool reduces the images assigned to one `itemPosition` to one embedding.

```yaml
model:
  interfaces:
    prediction:
      input_columns:
      - temperature
      target_columns:
      - nextAction
      preconditioning_image_encoder:
        type: frozen
        model: resnet18
        weights: IMAGENET1K_V1
      ingestion:
        type: composite
        branches:
          measurements:
            type: embedding
            columns:
            - temperature
            output_dim: 32
          cameras:
            type: images
            views:
            - front
            - side
            output_dim: 128
            encoder:
              type: resnet
              depth: 18
            frame_pooling: attention
            view_merge: concat
        merge:
          type: concat
      decoder:
        type: linear
        prediction_length: 1
```

Bind the selected views to their original folders in each dataset part. The
preprocessing metadata deliberately omits folder paths. `image_paths` is always
a view-to-folder mapping, including runs with a single selected view.
Preconditioning images use `preconditioning_image_paths` in the same way:

```yaml
phases:
  fit:
    learning:
      datasets:
        camera_data:
          losses:
            nextAction:
              criterion: CrossEntropyLoss
datasets:
  camera_data:
    model_interface: prediction
    sources:
      main:
        metadata_config_path: data/camera_data/metadata.json
        image_paths:
          front: data/front_images
          side: data/side_videos
        preconditioning_image_paths:
          front: data/sequence_front_images
          side: data/sequence_side_images
        type: prepared
```

Image view names and structured image cell names cannot be target columns. For BERT training, temporal
image frames at selected positions receive the configured masked, random, or
unchanged replacement. Masked frames become black and random frames receive
random pixel values; frame validity stays the same. Sequence preconditioning
images remain available as static context.

The trainable `resnet` supports depths 18, 34, 50, 101, and 152, or a custom
`block` (`basic` or `bottleneck`) with four `layers` depths. Bottleneck models
also support `groups`, `width_per_group`, and `replace_stride_with_dilation`.
These networks start from scratch with per-image group normalization so later frames cannot
affect earlier image embeddings during causal training.

Use `encoder: {type: pretrained, model: resnet18, weights: IMAGENET1K_V1}`
to fine-tune TorchVision weights. This trains the convolutions, BatchNorm
affine parameters and output projection. BatchNorm uses the published running
statistics to keep each frame independent. The image source controls resize
and crop, including 96 × 96 inputs. Both `resnet18` and `resnet50` support
V1 weights, and `resnet50` also supports `IMAGENET1K_V2`.

Add `lora_rank: 20` to a `pretrained` encoder to adapt every convolution
with a rank-20 update to its flattened kernel. The update starts at zero by default. Set `lora_init_std: 0.02` to initialize
both factors with independent zero-mean normal draws of that standard deviation.
The original kernels, BatchNorm parameters and running statistics stay
fixed. The two factors and the output projection train. Checkpoints and
exports contain the base weights and adapters together.

To share a backbone and projection across multiple `images` components in
one interface, give them the same `shared_encoder` name, `encoder` settings
and `output_dim`. Each component retains its own view embeddings, frame
pooling and merge. Omitting `shared_encoder` creates independent encoders.

The `frozen` encoder supports TorchVision `resnet18` and `resnet50` with
an explicit weight version. Its backbone stays frozen and in evaluation mode;
its output projection trains. The default image size and normalization match
the V1 ImageNet weight transforms. ResNet-50 V2 requires `resize_size: 232`
on its source; model resolution checks this. `frame_pooling` is `mean` (default) or
`attention`; `view_merge` is `concat` (default) or `mean`.

`encoder.microbatch_size` (default `16`) limits the number of frames in each
backbone call independently of policy scoring batches. Valid frames are gathered
one microbatch at a time. This bounds transient backbone memory for frozen
encoders; trainable encoders still retain activations for backward. ONNX export
uses the unsplit encoder path.

During imitation learning, a microbatch with no valid frames for an encoder
leaves its accumulated gradients unchanged. If the entire update has no valid
frames for that encoder, the optimizer skips its parameters, including weight
decay.

`phases.<name>.collection.image_feature_cache_bytes` defaults to `0` (disabled).
A positive value opts frozen image encoders into GRPO phase-scoped feature caching
on the model device. This is a runtime option, not a portable-model setting.
The limit counts retained feature tensor storage per distinct cache, in addition
to rollout buffers, model activations, allocator reservations and Python metadata.
The trainable projection is always recomputed with autograd enabled. Trainable
backbones always bypass caching. Outside GRPO's cache scope, encoding follows
the ordinary microbatched path.

While caching is active, each rank assigns unique frame IDs from a disjoint
set of values so replayed frames keep their identity on other ranks.
Sequifier never hashes pixels or saves these IDs in model artifacts or checkpoints.
Entries are discarded when encoder tensor versions, normalization, device or
dtype change. Inference tensors without version counters bypass caching.
External code that mutates frozen weights using `.data` must call
`encoder.clear_feature_cache()`; ordinary weight loading/in-place updates are
tracked automatically. Entries are released after each iteration and on phase
exit; consumed GRPO trajectories do not keep unused features resident. Actor and
reference share entries only when their frozen encoder states, devices, dtypes,
normalization and budgets match exactly; either owner detaches on invalidation.

Caching avoids repeated CNN computation, but currently still materializes and
transfers raw image windows. Its benefit is workload-dependent. Keep the default
disabled path for workloads without repeated frames or without VRAM headroom.

Image embeddings may also occupy cells in an existing structured layout. The
cell names are part of `feature_layout`; `image_cells` maps those names to image
view names. The usual structured processing blocks then combine image and
tabular cells:

```yaml
feature_layout:
  sensors:
    axes:
      source:
      - camera
      - measurement
    columns:
      camera_cell:
        source: camera
      temperature:
        source: measurement
ingestion:
  type: structured
  layout: sensors
  output_dim: 128
  image_cells:
    camera_cell: front
  image_encoder:
    type: frozen
    model: resnet50
    weights: IMAGENET1K_V1
  processing_blocks:
  - type: axis_pool
    axes:
    - source
    pooling: mean
```

The preconditioning source is independent of temporal views. One or more
preconditioning views are encoded and merged into a single sequence prefix
embedding. When scalar static conditioning is also set, both are fused into
that one prefix position.

## Depth encoders and nested composites

Use `read_format: pt` on every prepared part for preprocessed depth inputs. Layout
capacities come from dataset metadata. The following named model fragment
combines one shallow branch with a depth encoder; its metadata comes from the
preprocessing example in [preprocess.md](preprocess.md#named-depth-layouts).

At every outer time step, a `depth_transformer` branch embeds the valid child
slots from its named layout, applies a masked transformer across the child
dimension, and uses the CLS output as that collection's single temporal token.
The shared backbone then models relationships across outer time steps.

```yaml
model:
  backbone:
    initialization_seed: 20260910
    architecture:
      model_dim: 128
      max_context_length: 128
      num_layers: 4
      attention:
        type: mha
        num_heads: 8
      feed_forward:
        activation: swiglu
        hidden_dim: 512
      position_encoding:
        type: rope
  interfaces:
    default:
      input_columns:
      - accountType
      - subitemType
      - subitemAmount
      target_columns:
      - nextAction
      ingestion:
        type: composite
        branches:
          item:
            type: embedding
            columns:
            - accountType
            output_dim: 32
          subitems:
            type: depth_transformer
            layout: subitems
            columns:
            - subitemType
            - subitemAmount
            feature_embedding_dims:
              subitemType: 48
              subitemAmount: 16
            output_dim: 96
            dropout: 0.1
            initialization_seed: 12345
            initialization:
              attention.qkv:
                weight:
                  method: xavier_uniform
                  gain: 1.0
              free_parameter:
                weight:
                  method: normal
                  mean: 0.0
                  std: 0.02
            architecture:
              model_dim: 64
              num_layers: 2
              attention:
                type: gqa
                num_heads: 4
                num_kv_heads: 2
              feed_forward:
                activation: swiglu
                hidden_dim: 256
              normalization:
                type: rmsnorm
                norm_first: true
              position_encoding:
                type: learned
              dropout: 0.1
        merge:
          type: concat
      decoder:
        type: linear
        prediction_length: 1
```

For a `gated` or `attention` merge, `merge.softmax` accepts `standard`
(the default) or `max_excluding`. The latter uses the [max-excluding softmax](https://arxiv.org/abs/2610.31642)
to retain small gradients when one branch score dominates, at additional
compute cost. Set it independently for each composite, including nested ones.
`concat` and `sum` merges require `standard`.

Depth encoders support learned, sinusoidal, or rotary positions; MHA, MQA, or
GQA; LayerNorm or RMSNorm; the shared feed-forward activations and layer-sharing
configuration. `architecture.dropout` controls depth position and transformer
sites. The ingestion-level `dropout` controls the pooled output. Mixed
categorical/real features require explicit feature widths; homogeneous features
can divide `architecture.model_dim` using the ordinary ingestion width rules.

For categorical-only depth features, automatic allocation gives each column at
least two dimensions, so `architecture.model_dim` must be at least twice the
number of columns. To use smaller shares, set positive widths for every column
in `feature_embedding_dims`. For example, with two categorical columns,
`feature_embedding_dims: {first: 1, second: 1}` permits one dimension each.
Explicit widths may sum to a value different from `architecture.model_dim`;
the depth input projection handles the difference. The pooled projection handles
differences between `architecture.model_dim` and `output_dim`.

CLS occupies position zero, and physical slot `s` occupies position `s+1`.
Empty collections have a learnable CLS-only representation. Use a
`depth_layout` decoder to predict child columns and physical slot occupancy.
When BERT reconstructs a depth layout, masked and random replacements cover
every physical slot at that time step, including empty slots. The encoder sees
a full set of replacement slots. The original slot mask supplies the occupancy
labels and selects the child values for the loss. Identical replacements retain
the original collection. For layouts used only as inputs, BERT replaces values
in occupied slots and preserves the slot mask.
For autoregressive forecasting, predict each depth input with a `depth_layout`
decoder for its layout. Its predicted occupancy supplies the next slot-validity mask.

A composite branch may itself be a composite. Every nested composite requires
`output_dim`; an omitted root composite width retains the existing backbone
input width. Child widths resolve recursively before merge projections are
built. `allow_shared_columns` applies to the immediate children of the node
where it appears, including overlaps between their descendant features.
`allow_unused_input_columns` and `auxiliary_input_columns` belong at the root;
non-default child policies are rejected. Temporal per-feature positions occur
at leaf outputs only, and global temporal positions occur in the backbone.
Composite merges do not add another temporal position stage.

## Feature decoder branches

These types can be used as the interface decoder or as named branches of a
`composite` decoder. The interface owns `prediction_length`, `support_length`
and [`support_groups`](#horizontal-feature-groups).

| Type | Settings | Output |
| --- | --- | --- |
| `mlp` | `hidden_dims`, optional `activation`, `dropout`, `hidden_weight_l2` | A shared MLP reads the flattened support window and feeds a separate head per target. |
| `feature_pool` | `token_dim` | One learned token per target conditions a shared context projection. Each token has its own categorical or real head. |
| `grouped` | `token_dim`, `groups` | Each named group has an independent feature-token readout. Groups partition the branch targets. |
| `siamese` | `token_dim` | Target tokens distinguish entities. Output heads are shared between targets with the same type and output dimensions. |
| `temporal_conv` | `channels`, `kernel_size`, optional `dilation` | A 1-D convolution reads the latest support states. Provide at least `1 + dilation * (kernel_size - 1)` support tokens, counting each group when `support_groups: all`. |
| `static_readout` | `token_dim` | One prediction per target per sampled sequence window, using its final contextualized state. Training looks up the label by `sequenceId` in the prepared static table. Keep the target out of the conditioning inputs. |
| `depth_layout` | `layout`, `architecture` | Learned physical-slot queries and a transformer produce one prediction per child column and slot. One additional `depth_occupancy:<layout>` output holds the occupancy logits. |

For an `mlp` decoder or branch, `hidden_weight_l2` defaults to zero. A positive
value adds the coefficient times the sum of squared hidden weights to the
supervised training objective. Biases and output heads are excluded. Every
interface used by a policy training phase must leave this setting at zero.
A separate supervised interface in the same plan may still use the penalty.

When an interface mixes static and temporal targets, each eligible window
contributes once to the static loss and accuracy, regardless of its length.
Temporal targets still contribute once per valid position.

For depth targets the training window gathers slot validity at the **target**
offset. Each valid outer position contributes the mean loss over its occupied
children and the mean binary occupancy loss across its slots. An empty
collection contributes occupancy loss alone. A layout without gaps models a
distribution over collection lengths, so occupancy decreases across slots. Forecast tables use the layout's position base
for slot columns such as `amount[0]`. Unoccupied slots have null predicted
values. Check any target in the slot for a non-null value to recover occupancy.

## Ordered autoregressive target decoding

Use `type: autoregressive_transformer` when outputs at the same temporal
position depend on one another. `target_columns` is an ordered contract: each
target is conditioned on the backbone state and all targets before it. Training
and validation use parallel teacher forcing; inference generates that prefix
greedily inside the decoder. Categorical and real targets can be mixed.

```yaml
decoder:
  type: autoregressive_transformer
  prediction_length: 1
  target_columns:
  - patch_length
  - byte_0
  - byte_1
  - magnitude
  architecture:
    model_dim: 256
    num_layers: 2
    attention:
      type: mha
      num_heads: 4
    feed_forward:
      activation: swiglu
      hidden_dim: 768
    normalization:
      type: rmsnorm
      norm_first: true
    position_encoding:
      type: rope
      theta: 10000
    dropout: 0.0
  shared_categorical_target_groups:
  - - byte_0
    - byte_1
  tie_input_output_embeddings: true
  support_length: 1
```

Shared groups must contain categorical targets with identical decoder-ID
mappings. Weight tying aliases each categorical input table with its output
projection. The two roles share initialization, storage dtype, trainability
and optimizer assignment. See [parameter selection](ownership.md#parameter-selection)
for how Sequifier resolves settings on tied weights.
A composite decoder may mix this branch with ordinary linear or
MLP branches. For variable-length byte patches, predict length first and encode
unused slots with an explicit padding category.

For BERT objectives, autoregressive transformer targets must not include `mask`
in `categorical_decoder_special_tokens`. Inference excludes mask predictions,
which would invalidate the prefix used to generate later targets. The default
decoder vocabulary includes `other` and excludes `mask`. For
[discretized targets](preprocess.md#discretizing-numeric-features), the
default vocabulary contains only the bins because they cover every finite
value. An explicit special-token list overrides either default.

The `embedding.position` group includes learned image positions. The
`attention.output` group includes the self-attention and cross-attention
output projections of `joint_targets` decoders. These groups apply to both
initialization and parameter selection.

Initialization overrides inherit per semantic group and per weight/bias target.
A child overrides only the targets it specifies; `preserve` keeps the constructed
value. Parameters are initialized once per identity. The ingestion adapter
inherits the root ingestion policy. Branch overrides that older versions ignored
now take effect; exact resume of those older runs is rejected.

`initialization_seed` accepts integers from zero through `2**63-1`, excluding
booleans. An explicit seed isolates constructor and custom-initializer randomness
from the run stream. Descendants derive seeds from the namespace seed, relative
branch path, and phase. The ingestion seed also covers the adapter, static
conditioning encoder, preconditioning image encoder and combined prefix projection.
Explicit child seeds start a new namespace. Omitted seeds preserve the existing
RNG stream and initialization traversal. Runtime dropout continues using the
run RNG and checkpointed per-rank state.

Trainability belongs to the phase for every algorithm. Both supervised and policy
roles use catalog selectors; supervised source-dependent updates use
`trainability.by_dataset.<dataset>.roles.model` with the same shape.

```yaml
phases:
  adapt:
    trainability:
      roles:
        model:
          freeze:
          - component: backbone
            semantic_groups:
            - attention.qkv
          - module: interfaces.default.ingestion.branches.subitems
            exclude_semantic_groups:
            - free_parameter
            - ingestion.output_projection
    algorithm: supervised
plan:
- adapt
```

Role overrides replace the phase policy for that dataset; absence inherits it.
`freeze: []` masks nothing and `freeze_except: []` masks everything. Selectors
are strict and shared with optimizer routing. Fixed model capabilities cannot be
unfrozen by a phase mask. Gradients still traverse masked modules; their gradients
are removed before AMP checks and stepping, preventing momentum/weight decay
updates. See [parameter selection](ownership.md#parameter-selection).


## Policy and mixed plans

All algorithms use `phases`. Declare policy sequence/preference
parts in `datasets`, and attach actions with `policy_bindings` keyed by interface. Run-wide settings remain in
`run` and `model.execution`; no alternate run discriminator is needed.

Supervised and policy phases both default to eager execution (`none`).
Set `run.execution.policy.compilation.torch_compile` for policy phases, including
online collection and offline updates. In a mixed plan, supervised phases use
their own `run.execution.supervised.compilation.torch_compile` setting.

```yaml
run:
  execution:
    device: cuda
    policy:
      compilation:
        torch_compile: inner
```

The default, `none`, runs eagerly. `inner` compiles each distinct transformer
encoder layer, including layers in the actor, reference, and critics. `outer`
compiles the actor and reference history encoder and action-decoding calls, plus
the full value and Q prediction from normalized inputs. Environment interaction,
action sampling, and phase orchestration run eagerly. Checkpoints and exported
actors use the same weight format across modes.

See the complete [supervised template](../../src/sequifier/templates/train-supervised.yaml) and
[supervised-to-policy template](../../src/sequifier/templates/train-supervised-to-policy.yaml).
The [policy guide](../policy-learning.md) describes algorithm budgets and
[the mixed-plan guide](../supervised-policy-learning.md) describes artifact handoffs.

## Indexed sequence parts

Both training modes can select the same prepared store. Name a part for each
split the plan consumes.

```yaml
datasets:
  events:
    model_interface: main
    sources:
      train:
        type: indexed_sequence
        path: data/events-indexed/dataset.json#train
      validation:
        type: indexed_sequence
        path: data/events-indexed/dataset.json#validation
```

Reference `events.train` in phase `sources`. To evaluate, reference `events.validation`
in `evaluation.sources`. The default `last` handoff supports training alone. A best
handoff, best export or validation-based stopping rule requires an evaluation monitor. Within a supervised phase, training and evaluation views
from the same store must have disjoint target ranges. They may use different
positions in the same sequence. Leave `normalize_on_all_data` disabled when
preparing a store for held-out evaluation. A validation split used to fit
transforms is ineligible even if selected through a different metadata path.
For indexed offline imitation learning and IQL, select the recorded
evaluation view explicitly. Use episode-group splits when policy evaluation
measures performance on unseen episodes. For mixed plans, exclude the policy
holdout from supervised training and feature fitting. The indexed loader builds
batches from the recorded split coordinates and the selected model view.

## Training on collected sequences

A later phase can consume PPO or GRPO sequences by declaring a dataset source with `type: rollout` and the producer’s `phase` name. By default these rows stay in the checkpoint area. Set `collection.output: {}` on the producer to publish them under `rollouts/` for use outside the plan. Set `preprocessing_config_path` on the source to prepare named splits for supervised training. [Rollout configuration and examples](../rollout.md#reusing-rollout-data)
