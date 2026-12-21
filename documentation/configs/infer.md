# Infer Command Guide

## Start with a trained model

After the CPU example in `sequifier docs workflows`, save this request as
`configs/infer.yaml`. Run `sequifier plan infer` to preview it and
`sequifier infer` to write `outputs/predictions/forecast/part-000.csv`.

```yaml
task: forecast
artifact: {paths: [models/forecast.pt]}
input: {split: test}
```

Each request requires `task`, exactly one path in `artifact.paths`, and an
`input` mapping. Choose a recorded split, a training route, or a direct path.
For a fresh CSV, replace the split with `input: {layout: raw, path: data/new.csv}`.
A raw forward forecast predicts beyond the newest row by default.
To extract activations from the same PT model and test split, run
`sequifier infer --task embedding` with the original config. For decisions from
a policy-bound model use `task: policy` and see the policy section below.

For CPU numeric inference with externally calculated next-step inputs, see
[local forecast rollouts](../rollout.md). An explicit `rollout` configuration
selects a single seed window and saves a versioned trajectory through the
existing inference command.

Models with `static_conditioning` read the processed static feature table
named in the preprocessing metadata. Each inference window receives the
configured static values for its `sequenceId`.
Autoregressive generation retains these values while temporal inputs slide
forward.

Models with image ingestion need `input.image_paths` for the original image or video
folders selected by the model. Use a mapping from each temporal view name to its folder, even for one view. When the model has a preconditioning
image encoder, also set `input.preconditioning_image_paths` to a view-to-folder mapping, including a `default` key for an unnamed view. Preprocessing metadata records view
contracts and signatures, but omits folder paths. The folders must remain
available and unchanged after preprocessing. The inference loader applies the
same frame-to-`itemPosition` or time-column alignment and image transform used
during training. Each fresh image or video view must retain its fitted timing
mode (untimed, relative or absolute). Timed sources also require the item-time
index written by preprocessing.
PT and ONNX model execution accept image tensors and frame-valid masks; media
decoding stays outside the exported model.

```yaml
input:
  image_paths:
    front: data/front_images
    side: data/side_videos
  preconditioning_image_paths:
    front: data/sequence_front_images
    side: data/sequence_side_images
```

`sequifier infer` produces predictions, probabilities, or embeddings from a
PyTorch (`.pt`) or ONNX (`.onnx`) model.

```console
sequifier infer configs/infer.yaml
```

## Parallel offline inference

Set `run.execution.parallel.devices` to allocate one worker process per device slot.
For example, the following configuration uses two GPUs. Repeating `cpu` allocates
multiple CPU processes.

```yaml
run:
  execution:
    parallel:
      devices: [cuda:0, cuda:1]
    batch_size: 32
```

Each slot loads the same model. PT inference runs eagerly for every task. Forecast and embedding workers score consecutive
input batches round-robin. The parent writes results in source order. Keep the
model path, device list, batch size and seed fixed to replay sampling or dropout.
Forecast and embedding workers derive their seeds from the run seed, model path
and slot index. Each process seeds PyTorch and ONNX Runtime before model execution.

For offline policy inference, each device slot loads the selected actor. The
coordinator builds complete decision histories and distributes consecutive batches
round-robin. Predictions and categorical probabilities retain their input order
and output part boundaries. Policy sampling derives a stream from the run seed
and batch index, so changing worker count preserves the draws for a fixed batch
size and device type. A rollout from a single seed executes sequentially.

## Using ONNX

> **GPU ONNX inference requires `onnxruntime-gpu`.** If you set `run.execution.device: cuda`,
> install a build compatible with your CUDA and cuDNN versions. The CPU-only
> `onnxruntime` package does not provide `CUDAExecutionProvider`; setting
> `run.execution.device: cuda` alone does not enable GPU inference. See the
> [ONNX Runtime CUDA compatibility guide](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

Training exports a PT model for inference. If ONNX is enabled, each graph uses
the same model stem followed by the purpose and interface. For example, when
`event-model.pt` holds the best weights and the last update was different,
`event-model-last.pt` has a matching graph at
`event-model.exports/event-model-last-prediction-main.onnx`. When the best
and last updates coincide, only the unqualified model and its graphs exist.

Both formats embed the execution contract and fitted preprocessing metadata.
For direct ONNX Runtime calls, follow the input types in the graph's
`sequifier.execution_schema` metadata. Temporal and static real features
fitted as Float64 use Float64 inputs. Other real features use Float32 inputs,
and categorical features use Int64 IDs.

Select an existing dataset view with an optional training route.

```yaml
task: forecast
run:
  project_root: .
  execution:
    device: cuda
artifact:
  paths:
  - models/event-model.exports/event-model-prediction-main.onnx
input:
  training_route:
    config_path: configs/train.yaml
    dataset: events
    view: test
```

The training route selects the input data. You can omit `dataset` when the
training config has a single dataset and `view` when that dataset has a
single view. Setting `artifact.interface` checks the selected route's
interface and leaves the data selection unchanged. To use an input file
directly, set `input.path` and omit the route.

All table routes accept `output.path` for one selected model. Its filename stem names the result directory and each prediction or embedding part. For example, `reports/scores.csv` publishes `reports/scores/scores-part-000.csv`.
Prediction identity and probability-file layouts are described in
[Training artifacts](../training/artifacts.md#inference-and-collection-outputs).

## ONNX or PT?

| | ONNX | PT (default) |
| --- | --- | --- |
| Best fit | Portable, deployment-oriented inference. | Python/PyTorch workflows and easier configuration. |
| Runtime | ONNX Runtime on CPU or CUDA (with a CUDA-enabled ONNX Runtime installation). | PyTorch on CPU, CUDA, or MPS. |
| Configuration | Embeds the contract and fitted metadata for the exported interface. | Embeds the contract and fitted metadata for each interface. |
| Behavior | Runs the exported graph; dropout requires a dropout-preserving export. | Retains PyTorch behavior and supports self-describing, multi-interface bundles. |

Benchmark the target workload rather than assuming either runtime is faster.
A forecast from a PT artifact can use the following configuration.

```yaml
task: forecast
run:
  project_root: .
  execution:
    device: cuda
artifact:
  paths:
  - models/event-model.pt
input:
  path: data/events-test.parquet
```

For multi-interface PT, set `artifact.interface` unless the selected training
route already identifies the interface. Inference rejects ambiguous requests.
Each ONNX graph supports one task. A PT bundle can support several tasks.
`run.project_root` defaults to `.`, and `run.execution.batch_size` defaults
to `1`.

## Effective configuration and validation

Sequifier resolves inference configuration in this order:

1. Compose `additional_config_paths`, then apply CLI overrides.
2. Load the selected interface and its fitted preprocessing metadata from the selected model.
3. Resolve the input path or dataset view and validate its recorded metadata when available.
4. Check authored assertions against the selected model.

Explicit values are assertions, not silent overrides. If an authored column,
type, objective, context, prediction length, interface, or metadata value
disagrees with its training config or portable artifact, inference stops and names the
conflicting field and source.

Relative model and data paths resolve under `run.project_root`.
`additional_config_paths` also resolve there; fragments cannot include further
fragments or define the same field twice.

## Fields

### Model, data, and routing

| Field | Default | Purpose |
| --- | --- | --- |
| `artifact.paths` | Required | A list containing exactly one model path. |
| `task` | Required | `forecast`, `policy`, or `embedding`. |
| `run.execution.device` | `cpu` | ONNX: `cpu` or `cuda`; PT also supports `mps`. ONNX CUDA requires an installed runtime exposing `CUDAExecutionProvider`. |
| `run.project_root` | `.` | Base for project paths; normally `.`. |
| `run.inference_name` | null | Optional suffix for generated inference output directories. |
| `input.path` | `null` | Path to an input file, folder, or indexed manifest. Required for raw input. |
| `input.split` | Implicit when unique | Select a named split recorded in the model. Omit the path and training route. |
| `input.layout` | `auto` | Set `raw` to apply the model's preprocessing to fresh input, or `indexed` to require an indexed manifest. |
| `input.image_paths` | `null` | View-to-folder mapping for every selected temporal view. Required when the model consumes temporal images. |
| `input.preconditioning_image_paths` | `null` | View-to-folder mapping for all preconditioning views. Required when the model uses preconditioning images. |
| `input.training_route.config_path` | `null` | Training config used to resolve a route. |
| `input.training_route.dataset` / `input.training_route.view` | `null` | Select a dataset and named view from the training config. |
| `artifact.interface` | Implicit when unique | Select the model interface. It must match any selected training dataset. |
| `input.read_format` | File suffix for a single raw file, otherwise `parquet` | `csv`, `parquet`, folder-based `pt`, or `sequence` for raw sequence manifests. |
| `output.write_format` | `csv` | `csv` or `parquet`. |
| `run.execution.batch_size` | `1` | Sequences processed per batch. |

### Model contract

Both model formats supply the following fields. You can assert their values with `assertions.input_columns`, `assertions.target_columns`,
`assertions.column_data_types`, `assertions.target_column_types`, `assertions.training_objective`,
`assertions.context_length`, `assertions.target_offset`, and `assertions.prediction_length`.

Preprocessing metadata may contain a Date/Datetime split column retained for
traceability. Inference ignores temporal metadata columns when `assertions.input_columns`
is omitted and rejects them if they are explicitly selected as model inputs or
targets. Other numeric columns from the same dataset remain usable normally.

`input.window_stride` optionally evaluates several model windows inside each
stored preprocessing row. `null` uses the legacy right-aligned view.
Only stored windows and indexed splits accept `assertions.prediction_alignment_steps`.
It verifies the alignment recorded for the dataset. On aligned splits, the
recorded value determines how many consecutive prediction groups Sequifier
evaluates per stored window. Aligned inference requires
`input.window_stride: null` and a window width of at least `context_length +
target_offset + (prediction_alignment_steps - 1) × prediction_length`.
Indexed inputs widen their windows to fit the model. Materialized windows
must already meet this minimum.
With `task: embedding`, aligned splits label each embedding by its target
`itemPosition` and omit positions outside the split. For causal models, the
embedding represents the context used to predict that row. Other splits label
embeddings by the input activation position.

Keep merged CSV and Parquet splits beside the `metadata.json` produced by
preprocessing. Inference matches the file against `split_paths`, checks the
selected feature meanings against the model, and uses that split's window
width, prediction alignment, static table and media indexes. Labels may be
omitted when they are not model inputs.

For a standalone file outside the recorded splits, supply any required
prepared static table through `input.static_features_path`. Recorded splits,
folders and indexed datasets supply their own static features and reject
this override. Only `input.layout: raw` accepts `input.static_data_path`.
If the model requires time or video indexes, use a recorded split with its
own metadata.

Prepared PT and Parquet folders must carry their own `metadata.json`. Like merged
splits, each folder supplies its own split number, window width and prediction
alignment. A new dataset can have different splits and widths from the training
dataset. Its windows must fit the model, and the selected feature meanings,
tensor payload kind and `max_target_offset` must match.

Inference reads the shards listed in `batch_files` in order and ignores unlisted
files. Each shard must match `input.read_format` and contain the declared number
of stored windows.

### Output and runtime options

| Field | Default | Purpose |
| --- | --- | --- |
| `output.shard_size` | `null` | Maximum rows per part for predictions, embeddings and matching probabilities. Each table defaults to one file. |
| `output.output_probabilities` | `false` | Write full distributions for categorical targets. Invalid for embeddings. |
| `output.decode_categories` | `true` | Use class labels for categorical predictions and probability headers. Set to `false` to use global category IDs for both. [Discretized features](preprocess.md#discretizing-numeric-features) decode to bin labels such as `[bin:1]`. |
| `sample_from_distribution_columns` | `null` | Sample the listed categorical targets instead of using argmax. Unknown names, input-only columns and real-valued targets raise a configuration error. |
| `infer_with_dropout` | `false` | Enable dropout at inference; ONNX also requires dropout-preserving export. |
| `run.reproducibility.enforce_determinism` | `false` | Request deterministic PyTorch algorithms. |
| `run.reproducibility.seed` | `1010` | Random seed. |
| `generation_steps` | `null` | Positive step count. Setting it enables autoregressive forecasting. |

For an `autoregressive_transformer` decoder branch, same-position targets are
generated greedily in configured `assertions.target_columns` order. Returned categorical
probabilities are conditional on the preceding greedy predictions; they are not
independent marginals that can be resampled into a coherent joint result.
Consequently, `sample_from_distribution_columns` must not include a target from
an autoregressive transformer branch. External sampling remains available for
ordinary decoder branches.

For [horizontal groups](train.md#horizontal-feature-groups), each forecast
origin generates a complete item independently. A later group receives the
actual sampled or greedy values of the earlier groups. The probabilities in
the output are conditional on those choices. BERT reconstructs the groups in
parallel. Saved backbone embeddings concatenate the group states in order,
giving `G × model_dim` channels per layer. MLP embeddings concatenate one
activation per group using that branch.

When calling a horizontal ONNX forecast directly, consult the execution
schema. A model with categorical feedback takes `__group_draws` of shape
`[batch, prediction_length, K]` in feedback-column order. K counts categorical
fields used before a later prediction. Supply a negative value for greedy
selection or a uniform draw in `[0, 1)` for sampling. `__group_choices`
returns the selected global IDs in `[prediction_length, batch, K]` order.
The CLI supplies the draws and writes the usual item-level files.

Autoregressive inference requires a forward-looking generative model,
`target_offset: 1` and `prediction_length: 1`. PT and ONNX forecasts use the
model interface's `generation_inputs` settings. Each temporal input defaults
to prediction feedback and requires a matching target. Columns and image
views can instead hold their last observed value or condition every step on
the encoded seed history. See [autoregressive training](train.md#autoregressive-generation-during-supervised-training).

Forecast files retain log rates for `PoissonNLLLoss`, logits for
`BCEWithLogitsLoss` and raw scores for `SoftMarginLoss`. When feeding
predictions back into history or passing them to a numeric rollout adapter,
Sequifier converts these scores to rates, probabilities and expected signed
labels, respectively.

For horizontal ONNX graphs, each scalar `hold_last` input used before a later
prediction has a boolean mask of shape `[batch, context_length]`. Its schema key
is `input_observation_mask:<column>`. True marks hidden measurements. The CLI
supplies the masks and uses all false for fully observed inputs.
Additional targets can be reported. For each depth layout, the forecast appends one frame
of child values and uses predicted occupancy to mark its valid slots. Static
conditioning stays fixed. A static readout appears on the final generated row
of each seed window.

### Which windows start autoregressive forecasts?

Setting `generation_steps` selects forecast origins according to the **prepared
input format**. The choice of PyTorch or ONNX model does not affect this rule.

| Prepared input | Stored windows used for each `sequenceId` |
| --- | --- |
| CSV or Parquet | Only the smallest `subsequenceId`, regardless of row or curriculum order |
| PT or indexed split | Every eligible stored window |

By default, each selected stored window contributes its rightmost model window.
`input.window_stride` can select several model windows within it. Each model
window starts an independent forecast of `generation_steps` steps.

For example, suppose a sequence has three eligible stored windows, each
contributing one model window. With `generation_steps: 4`, CSV or Parquet generates
four predictions from the earliest window. PT or an indexed split generates
twelve predictions from three origins. When comparing forecasts across formats,
match the sequence and forecast origin first. Overlapping forecasts can predict
the same item from different histories.

## CLI overrides

| Flag | Effect |
| --- | --- |
| `--model-paths PATH`, `--model-interface NAME` | Set `artifact.paths` (one path) and `artifact.interface`. |
| `--task` | Choose `forecast`, `embedding` or `policy`. Remove any YAML options incompatible with the new task. |
| `--data-path`, `--input-layout` | Set `input.path` and `input.layout`. A path override clears `input.split`. Use `raw` for fresh observations. |
| `--input-columns` | Assert the input column list in order. Use `None` to clear the assertion. |
| `--dataset`, `--view` | Select a dataset and view within `input.training_route`. Supply its `config_path` in YAML. |
| `--run` | Merge a YAML mapping into `run`, for example `--run '{execution: {batch_size: 32}}'`. |
| `--action-selection` | Choose `deterministic` or `stochastic` for a policy. |
| `--output-path` | Set `output.path` for tables or `rollout.output.manifest_path` for a rollout. |
| `--seed` | Set `run.reproducibility.seed` to an integer or `random`. The resolved configuration records the integer. |
| `--enforce-determinism` | Set `run.reproducibility.enforce_determinism` to `true` or `false`. |

## Outputs

- Generative predictions: `outputs/predictions/<model>/part-NNN.<format>`.
- Categorical probabilities, when enabled:
  `outputs/predictions/<model>/probabilities/<target-column>/part-NNN.<format>`.
- Embeddings: `outputs/embeddings/<model>/part-NNN.<format>`.

`<model>` is the model artifact filename without its extension. Set
`run.inference_name: holdout` to append `-holdout` to each selected model's
output directory. For example, `models/demand.pt` writes predictions to
`outputs/predictions/demand-holdout/part-000.csv`. An explicit
`output.path` takes precedence for the whole result directory. Probability files
are stored under `probabilities/<target>/` inside it.

Each inference operation stages and publishes a complete result directory per
model. If no valid rows remain across all batches, inference fails and leaves
any previous result in place. Replacing a table result replaces everything in
its directory. Rollout uses its manifest as the publication point. Use
`sequifier plan infer CONFIG_PATH --replace` to preview a new invocation and
`sequifier infer CONFIG_PATH --replace` to publish a replacement. A failed
invocation leaves the previous result visible. An explicit retry starts fresh.

Prediction and embedding outputs include `sequenceId` and `itemPosition`.
The [window settings](../training/artifacts.md#inference-and-collection-outputs)
determine when `subsequenceId` and `windowStartOffset` are needed. Probability files
contain one column per class in decoder order. Forecast and policy Parquet
probability files store these columns as Float64. With `output.decode_categories`
enabled, forecast IDs missing from a fitted map decode to `other`. The `other`
column sums the probabilities of all IDs with that label, separately from
the reserved `[other]` token. Disable decoding to retain individual IDs and
probabilities. Normalized real predictions are restored to their original
scale. Every input writes one or more numbered parts.

## Portable depth models and dropout modes

New ONNX artifacts embed the selected interface, vocabulary/normalization
metadata, layouts, input name mapping, output descriptors, and fixed capacities.
They can resolve inference without the training YAML. Inference requires a Sequifier model contract in the graph.

The `depth_transformer` ingestion branch is part of the saved model contract;
inference does not configure it again. Inference supplies the matching named
layout tensors and masks through the preprocessed PT input.

```yaml
infer_with_dropout: false
task: forecast
run:
  project_root: .
  execution:
    device: cpu
  reproducibility:
    seed: 1010
artifact:
  paths:
  - models/item-model.exports/item-model-prediction-main.onnx
input:
  path: data/raw-items/raw-items-split2
  read_format: pt
```

Each ONNX graph supports one task. Sequifier checks the requested task against
the graph before inference. Use the embedding artifact with `task: embedding`, or change
`artifact.paths` to a portable PT model. `input.read_format: pt` describes preprocessed
input; it is independent of the model artifact extension. Deep inputs retain
`[B,T,D]` and explicit boolean depth masks through batching. New graphs accept
symbolic batch size with fixed temporal/depth capacities, including a partial
last batch. Legacy static graphs repeat features and masks together and trim
synthetic outputs. Empty input chunks do not invoke ONNX Runtime.

Depth forecasts produce one column per slot, starting at `position_base`.
For example, a two-slot target `price` with a zero base produces `price[0]`
and `price[1]`. Sequifier rejects a scalar target with either of those names
in the same forecast.

New ONNX graphs have a fixed dropout mode:

| `run.export.<artifact>.onnx.with_dropout` | `infer_with_dropout` | Behavior |
| --- | --- | --- |
| false | false | Evaluation graph; deterministic dropout behavior. |
| false | true | Error: export a stochastic graph. |
| true | true | Stochastic graph; runtime dropout remains enabled. |
| true | false | Error: export an evaluation graph. |

PT artifacts retain executable modules and can switch either way at inference.
Stochastic ONNX CLI inference seeds ORT once before session creation, then lets
successive calls advance the session RNG. Separate processes with the same seed,
provider, toolchain, graph, and call/batch ordering define the intended
repeatability boundary. Cross-provider identity and PT/ORT matching random draws
are not promised. The direct `Inferer` API never reseeds the process-global ORT
RNG. Legacy ONNX graphs lacking mode metadata cannot make this guarantee and
emit a warning when stochastic inference is requested.

Selected metadata must match layout names, selected deep membership, capacity,
position column/base, and gap policy. Input validation rejects missing masks,
incorrect ranks/capacities, forbidden gaps, illegal categories, and non-finite
values. Legal masked values are sanitized before narrowing and inside the graph.
The declared provider must be available; CUDA inference requires a CUDA-enabled
ORT installation. Outputs stay indexed by outer item coordinates.


## Policy model interfaces

`task` explicitly selects the operation. `task: policy` requires one
policy ONNX graph, portable PT model, or executable run checkpoint with a policy-bound interface. `task: forecast` requests ordinary predictions,
including from a policy-bound interface with a supported forecast contract.
`task: embedding` extracts representations. Select `artifact.interface` when ambiguous.
The artifact validates task support; it never chooses the operation implicitly.
The CLI uses `--task forecast|policy|embedding`.

Policy input accepts observation rows, indexed views, and stored preprocessing splits. History alignment, codecs and
normalization come from the artifact. Common fields cover model/interface/data
selection, read/write formats, device, seed, `enforce_determinism` and batch size.

| Policy field | Default / meaning |
| --- | --- |
| `output.path` | null; override the generated prediction destination |
| `action_selection` | `deterministic`; sequential mode/location choices, or `stochastic` sampling |
| `desired_return` | null; fixed budget for return-conditioned policies |
| `input.desired_return_column` | `desired_return`; per-row budget when no fixed budget is supplied |
| `input.action_columns` | {}; recorded incoming-action column mappings |
| `output.output_probabilities` | false. Write a probability file per categorical action. Policies with real actions also include the joint log probability in the prediction table. |
| `rollout` | null; execute in an online policy environment instead of writing prediction rows |

Policy prediction and rollout group rows by `sequenceId` and order them by
`itemPosition`, using the same coordinates as preprocessing. Sequence IDs must
be non-null integers. If your source uses `episode` and `step` for these roles,
map them to `sequenceId` and `itemPosition` before preprocessing.
For both supervised and policy indexed datasets, predictions and rollouts
use available history across temporal split boundaries up to the model's
context length. A split owns a prediction by its target row and a rollout seed
by its observation row. For example, if the split starts at position 80,
the prediction for 80 uses history ending at 79. A gap between sparse windows
starts a new history. Use `rollout.seed_history: current` for a fresh
one-observation reset.

When the source or producing policy declares `units`, each recorded mapping
must match the selected policy's units. An explicit empty mapping also counts
as a declaration.

Optional assertions `assertions.input_columns`, `assertions.static_columns`,
`assertions.target_columns`, `assertions.column_data_types`, `assertions.target_column_types`, `assertions.training_objective`,
`assertions.context_length`, `assertions.target_offset`, `assertions.prediction_length` and `assertions.decoder_support_length` must
match the selected policy contract. For policy prediction, the action target offset is always 1. Unknown/cross-route options fail even at default values.
Policy rejects external per-column sampling, dropout, category decoding,
autoregression and `generation_steps`. Policy accepts `input.training_route` to select an
indexed dataset view. Generated training and validation partitions share
the same source files. For these views, provide the selected rows explicitly
with `input.path` and `input.layout: raw`.
Forecast rejects policy-only output/return/action/history options; embeddings also
reject generative sampling, decoding, probabilities, autoregression and rollout.

Policy rollout requires an environment and `max_steps`. With `input.layout: raw`,
the adapter receives the original observation and static values, including
labels that the policy hashes and numbers that it discretizes. With indexed
input, Sequifier decodes these features at stored precision. A reset requires
concrete current and static inputs. Supply raw data if the index contains only
a bin, bucket or fallback token for one of them. Earlier masked observations
can remain in the model context. Policy feedback uses the recorded command
before feature normalization and rounding.

Forecast rollout also requires bindings for temporal inputs. It decodes the
entire valid seed history at stored precision for both raw and indexed input.
Both routes accept `rollout.seed` with
`sequenceId` and `itemPosition`. As an alternative, policies accept a zero-based
`seed_row_index` and forecasts accept a zero-based `seed_window_index`.
Policy rollouts store action log probabilities only when `rollout.output.include_scores` is enabled.

Set `rollout.output.manifest_path` to publish the trajectory dataset. The seed origin
records the selected coordinates. [Rollout guide](../rollout.md)

Execution determinism, action selection and seed are independent. A seeded
stochastic policy can reproduce its actions under the same supported runtime,
device and input ordering. Online evaluation uses the same action-selection
meaning and the training run's execution-determinism setting.

## Indexed splits and fresh raw data

Select a split by appending its name to the dataset manifest path.
For example, use `data/events-indexed/dataset.json#test` for the split named `test`. The
manifest resolves its sequence shards and preprocessing metadata. Forecast, embedding,
policy prediction, and both rollout routes also accept a preprocessing split by name:

```yaml
input:
  split: validation
```

With a named split, the model supplies the path. After training with
`initialize_from`, each interface with new prepared data records the new
dataset’s split paths. If an interface uses several datasets, the first
supervised dataset in declaration order supplies its paths. With only policy
data, the first active indexed view supplies them. Interfaces without new
prepared data retain their original paths.

If the model records several splits, select one explicitly, including
`input.split: test` for the test split. Only a sole recorded split is selected
automatically.

Inference checks the indexed view’s recorded transforms against the model. A policy prediction on
a named split uses each covered target with an available predecessor. A policy
decision from row 7 emits `itemPosition=8`, matching a one-step forecast.
Join predictions to recorded actions on `sequenceId` and `itemPosition`.
A fresh prediction view can request the next action at every observation,
including the final one. Its target coordinate can extend beyond the input.
Use `input.action_columns` to map policy actions to distinct physical columns.
When a training route supplies the data, inference inherits the sequence
source's `action_columns`. Explicit entries for those actions must agree.
Omitted entries keep their recorded aliases, or default to their policy names
on plain tables. The [same mapping rules](../policy-learning.md) apply during
training and prediction. Feedback at a decision
uses the incoming action recorded alongside the observation at that position.
For table predictions using only `incomingActionPresent`, Sequifier can use
the recorded flag alone. With neither a flag nor action columns, position zero
is a reset and all later positions are arrivals. Supply the flag or incoming
actions for a continuation that starts at position zero.

An explicit `incomingActionPresent` flag takes precedence over placeholders in
the recorded columns. Indexed views with encoded actions must store this flag
separately. A real action equal to the training mean and a reset slot can
both encode to zero.

Return-conditioned predictions interpret `input.desired_return_column` in the
same units as `desired_return`. Sequifier decodes a normalized input column
before applying the policy's return scale. A raw passthrough column preserves
the budget when an observation is masked.

To infer directly from fresh data in the original preprocessing input layout,
select the raw input layout. Sequifier uses the selected model’s category maps, hashing rules, discretization thresholds, normalization statistics, and mask and time-alignment settings.

```yaml
input:
  path: data/new-events.parquet
  layout: raw
```

Alternatively run `sequifier preprocess` with `operation: prepare_inference` and
the same original metadata, then use the prediction manifest.

```yaml
input: {path: data/new-events-indexed/dataset.json#predict}
```

Both paths apply the same fitted maps, casting rules and statistics. For CSV
inputs, recorded categorical label types guide parsing so a text label like
`001` keeps its leading zeros even when every label in the file looks numeric.
The prepared dataset records how it encoded the columns present in the new data.
Inference checks those transforms against the selected model, which supplies
the output vocabulary even when the new data omits the target column.
You can omit ground-truth labels for both temporal and static predictions.
If a target is also a model input, supply its observed values. Prepared data
that includes labels must use the model's fitted transforms for those labels.

If training used an observation mask, include the same column in fresh data.
Sequifier applies it automatically. If training used no mask, you can add one
with `input.mask_column` for direct inference using `input.layout: raw` or
`mask_column` when running `prepare_inference`. The prediction manifest records
the mask. The `auto` and `indexed` layouts reject an `input.mask_column` override.
On a hidden row, Sequifier masks the observations and keeps recorded action
inputs and their presence flag. Plain CSV and Parquet tables inherit these
roles from the fitted metadata.
For forecasts and embeddings, a reset uses the same initial feedback value
and feature transform as the prepared training data.

One-shot raw inference keeps encoded rows in bounded buffers and spills larger
tables to temporary shards. Only explicit preparation writes a reusable dataset
manifest. Ordered rollout shards can supply episodes directly. External media
alignment and unordered inputs may require temporary indexes or sorted tables.

Rollout manifests also work with `input.layout: raw`.
Use `input.read_format: sequence` for a manifest without a `.json` suffix.
Every sequence includes its final observation.

For policy prediction, the direct and prepared paths use the same categorical
lookup and numeric normalization. An unseen category in an ordinary vocabulary
maps to `[other]` (ID 1). For a CSV with a recorded column `incoming_action` for
the action `move`, set `input.action_columns: {move: incoming_action}` for
direct prediction. For `prepare_inference`, set `action_columns: {move: incoming_action}`
at the top level. Both routes parse the recorded values using the action’s
label type. Indexed prediction inherits the prepared mapping by default.
With a rollout manifest, policy inference uses the manifest's action column
mapping to read the incoming action at the current position.
Forecast prediction also accepts materialized windows. Fresh rows require integer
`sequenceId` and `itemPosition`. Supply `input.static_data_path` for a separate raw
table when the selected model uses static conditioning inputs. A recorded rollout can supply these
columns and an inline preconditioning image from its recorded static data.
For repeated inference, [prepare the inputs](preprocess.md) with
`operation: prepare_inference` and `model_path`. Add `model_interface` to
choose the actor on a multi-interface model.

For a single raw file, `input.read_format` takes precedence over the suffix.
When omitted, `.csv`, `.parquet` and `.json` select CSV, Parquet and a sequence
manifest respectively. For a folder of raw files, set `input.read_format`
to their source format.
Only raw inputs and prepared `#predict` views accept `input.fresh_prediction_positions`.
Fresh forward forecasts default to the right edge of each sequence. Set
`input.fresh_prediction_positions: observed` to select predictions within the supplied
data. Supply prior items when a new batch contains only a sequence fragment.

Fresh BERT predictions and embeddings default to observed positions. The last
window ends at the newest observation, even for embeddings from a forward-looking
model. Sequifier left-pads a partial first window and omits the padding from
the output. With the default stride of one context length and full-length
predictions, each observation appears once. A shorter prediction length emits
only the final positions of each window. Set `input.window_stride` to change
the spacing or select `right_edge` for just the last window.

## Repeating an inference command

Each invocation samples a fresh seed for `seed: random`. A failed inference
can be repeated as a new invocation. Supplying the same numeric seed gives a
repeatable starting point. Published results and their input dependencies are
recorded in the project catalog. Rollout publishes a finished manifest once
all its members are present. An interrupted rollout can already have affected
its external environment.
